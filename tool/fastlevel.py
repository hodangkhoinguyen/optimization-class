"""Cheap target-level bundle method (run 3): no QP/LP solver calls in the inner loop.

Run 2's TargetLevel solved an OSQP projection (+ HiGHS LP) every step: ~4x per-evaluation overhead, which lost
the end-to-end comparison at equal wall time. Here:

* Step: x = Pi_C(beta_k) with C = {beta : a_i + s_i^T beta >= t, i in bundle} (cuts only, B dropped), computed
  through its m-dimensional dual  min_{lam >= 0} 1/2 ||S^T lam||^2 - r^T lam,  r = (t - a) - S beta_k, solved
  exactly by NNLS on the Cholesky factor (scipy, Fortran; ~40 us at m <= 3);
  then beta_{k+1} = Pi_B(x) (clamp).
  Guarantee (T5, notes/proof_attempts.md): for any beta_hat in B with g(beta_hat) >= t (so beta_hat in C),
  ||beta_{k+1} - beta_hat||^2 <= ||beta_k - beta_hat||^2 - (t - g_k)^2/||s_k||^2, i.e. the Polyak/T1 bound.
* Certificate (numpy, every step): for concave g with valid supergradients and B = R_+^n, any convex combination
  mu of cuts with sum_i mu_i s_i <= 0 gives g* <= sum_i mu_i a_i  (a_i = g_i - s_i^T beta_i). We search all pairs
  (i, j) of the bundle in closed form ("pair cut", contains the single cut). U < tau - margin => futile.
  Optionally the exact bundle LP every ``lp_every`` steps.
* Target: t = tau + delta |g0 - tau|; lowered to tau + level (U - tau) when a finite U < t is known, and halved
  (t <- tau + (t - tau)/2) after ``stall`` non-improving steps.
"""
from __future__ import annotations

import itertools
import math
from typing import Optional

import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import nnls

from benchmark.betabench.harness import StopOptimization


def project_halfspaces(b: np.ndarray, S: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Euclidean projection of b onto {x : S x >= c} (assumes the set is nonempty)."""
    r = c - S @ b
    if np.all(r <= 0):
        return b.copy()
    m = S.shape[0]
    G = S @ S.T
    if m == 1:
        lam = np.array([max(r[0], 0.0) / G[0, 0]])
        return b + S.T @ lam
    if False:  # active-set enumeration: exact but slower in Python than NNLS (kept for reference)
        best = None
        for k in range(1, m + 1):
            for A in itertools.combinations(range(m), k):
                A = list(A)
                try:
                    lamA = np.linalg.solve(G[np.ix_(A, A)], r[A])
                except np.linalg.LinAlgError:
                    continue
                if np.any(lamA < -1e-12):
                    continue
                lam = np.zeros(m)
                lam[A] = np.maximum(lamA, 0)
                x = b + S.T @ lam
                if np.all(S @ x >= c - 1e-9 * (1 + np.abs(c))):
                    obj = float((x - b) @ (x - b))
                    if best is None or obj < best[0]:
                        best = (obj, x)
        if best is not None:
            return best[1]
    # general case: NNLS on the Cholesky factor of G (+ tiny ridge for rank-deficient bundles)
    ridge = 1e-12 * max(np.trace(G), 1e-300)
    L = np.linalg.cholesky(G + ridge * np.eye(m))  # G = L L^T
    y = solve_triangular(L, r, lower=True)          # 1/2||L^T lam||^2 - r^T lam = 1/2||L^T lam - y||^2 - const
    lam, _ = nnls(L.T, y)
    return b + S.T @ lam


def pair_certificate(S: np.ndarray, a: np.ndarray) -> float:
    """min over pairs (i, j), mu in [0,1] with mu s_i + (1-mu) s_j <= 0 of mu a_i + (1-mu) a_j (inf if none)."""
    m = S.shape[0]
    best = math.inf
    single = np.all(S <= 0, axis=1)
    if single.any():
        best = float(a[single].min())
    if m < 2:
        return best
    I, J = np.triu_indices(m, 1)
    si, sj = S[I], S[J]                       # (p, n)
    d = si - sj
    with np.errstate(divide="ignore", invalid="ignore"):
        bnd = -sj / d
    hi = np.where(d > 0, bnd, np.inf).min(1)
    lo = np.where(d < 0, bnd, -np.inf).max(1)
    zero_ok = np.all((d != 0) | (sj <= 0), axis=1)
    lo, hi = np.maximum(lo, 0.0), np.minimum(hi, 1.0)
    ok = zero_ok & (lo <= hi)
    if not ok.any():
        return best
    ai, aj = a[I][ok], a[J][ok]
    mu = np.where(ai < aj, hi[ok], lo[ok])
    return min(best, float((mu * ai + (1 - mu) * aj).min()))


class FastLevel:
    def __init__(self, delta: float = 1.0, bundle_size: int = 3, level: float = 0.5, stall: Optional[int] = 3,
                 lp_every: Optional[int] = None, futility: bool = True, margin: float = 1e-9, name: str = "fastlevel"):
        self.delta, self.m, self.level, self.stall, self.lp_every = delta, bundle_size, level, stall, lp_every
        self.futility, self.margin, self.name = futility, margin, name
        self.config = dict(delta=delta, bundle_size=bundle_size, level=level, stall=stall, lp_every=lp_every,
                           futility=futility, margin=margin)

    def run(self, tr, beta):
        p = tr.problem
        concave = p.meta.concave is True
        lo = p.lower.cpu().numpy()
        hi = p.upper.cpu().numpy()
        Ss, As, cuts = [], [], []
        t = None
        best, since = -math.inf, 0
        for k in itertools.count():
            g, s = tr.eval(beta)
            if t is None:
                t = tr.tau + self.delta * abs(g - tr.tau)
            sn = s.detach().cpu().numpy().astype(np.float64)
            bn = beta.detach().cpu().numpy().astype(np.float64)
            if not np.any(sn):
                raise StopOptimization("zero_supergradient")
            Ss.append(sn); As.append(g - float(sn @ bn)); cuts.append((g, s.detach().clone(), beta.detach().clone()))
            Ss, As, cuts = Ss[-self.m:], As[-self.m:], cuts[-self.m:]
            S, a = np.stack(Ss), np.array(As)
            if g > best:
                best, since = g, 0
            else:
                since += 1
            U = math.inf
            if concave:
                U = pair_certificate(S, a)
                if self.lp_every and (k + 1) % self.lp_every == 0:
                    from tool.futility import bundle
                    U = min(U, bundle(cuts, p.lower, p.upper, (), tr.tau).U)
                if math.isfinite(U):
                    tr.log(kind="futility", status="futile" if U + self.margin * (1 + abs(U)) < tr.tau else "unknown",
                           U=U, method="pair_cut", seconds=0.0)
                    if self.futility and U + self.margin * (1 + abs(U)) < tr.tau:
                        raise StopOptimization("futile")
                    if U < t:
                        t = tr.tau + self.level * max(U - tr.tau, 0.0)
            if self.stall is not None and since >= self.stall:
                t, since = tr.tau + 0.5 * (t - tr.tau), 0
            x = project_halfspaces(bn, S, t - a)
            x = np.minimum(np.maximum(x, lo), hi)
            beta = torch.as_tensor(x, dtype=beta.dtype, device=beta.device)


def project_box_halfspaces(b, S, c, lo, hi, max_it: int = 60, tol: float = 1e-12):
    """Exact Euclidean projection of b onto {x : S x >= c, lo <= x <= hi} via projected Newton on the dual.

    Dual: max_{lam >= 0} phi(lam), phi(lam) = 1/2||x(lam) - b||^2 - lam^T (S x(lam) - c), x(lam) = clip(b + S^T lam).
    phi is concave, piecewise quadratic, grad = c - S x(lam), generalized Hessian -S_F S_F^T (F = unclipped coords).
    Returns (x, status) with status 'ok' or 'empty' (dual unbounded => the set is empty) or 'maxit'.
    """
    m = S.shape[0]
    lam = np.zeros(m)

    def xs(l):
        return np.clip(b + S.T @ l, lo, hi)

    def phi(l, x):
        return 0.5 * float((x - b) @ (x - b)) - float(l @ (S @ x - c))

    x = xs(lam)
    f = phi(lam, x)
    scale = 1.0 + float(np.abs(c).max()) + float(np.abs(S).max()) * (1.0 + float(np.abs(b).max()))
    for _ in range(max_it):
        grad = c - S @ x
        # projected-gradient optimality residual for max over lam >= 0
        res = lam - np.maximum(lam + grad, 0.0)
        if np.abs(res).max() <= tol * scale:
            return x, "ok"
        free_x = (b + S.T @ lam > lo) & (b + S.T @ lam < hi)
        act = (lam <= 1e-14) & (grad <= 0)        # bound-active dual coordinates
        Fl = ~act
        d = np.zeros(m)
        if Fl.any():
            SF = S[Fl][:, free_x]
            H = SF @ SF.T
            gF = grad[Fl]
            try:
                d[Fl] = np.linalg.solve(H + 1e-14 * (np.trace(H) + 1e-300) * np.eye(H.shape[0]), gF)
            except np.linalg.LinAlgError:
                d[Fl] = gF
            if not np.all(np.isfinite(d)) or float(d @ grad) <= 0:
                d = np.where(Fl, grad, 0.0)  # fall back to projected gradient ascent
        else:
            return x, "ok"
        # Armijo backtracking on the projected arc
        alpha, improved = 1.0, False
        for _ in range(40):
            ln = np.maximum(lam + alpha * d, 0.0)
            xn = xs(ln)
            fn = phi(ln, xn)
            if fn >= f + 1e-4 * float(grad @ (ln - lam)) - 1e-15 * abs(f):
                improved = True
                break
            alpha *= 0.5
        if not improved:
            return x, "maxit"
        # unbounded dual (empty primal set): phi keeps growing along a ray with no curvature
        if np.abs(ln).max() > 1e12 * scale or fn > 1e24 * scale:
            return xn, "empty"
        lam, x, f = ln, xn, fn
    # many steps without convergence: test emptiness by a Farkas-type check on the direction of lam
    return x, "maxit"


class ExactFastLevel(FastLevel):  # noqa: E303
    """FastLevel with the exact projection onto the cuts intersected with B (projected Newton on the dual).

    An empty level set (dual unbounded) triggers the bundle LP like run 2's TargetLevel, which either certifies
    futility (concave problems) or lowers the target; the pair certificate is checked every step for free.

    assume_concave=True trusts the cuts even when concavity is not guaranteed (heuristic futility, for
    measuring how often non-concavity would make a stop wrong; never sound by itself).
    """

    def __init__(self, *args, assume_concave: bool = False, center: str = "last", **kw):
        super().__init__(*args, **kw)
        self.assume_concave = assume_concave
        self.center = center  # "last": project the latest iterate; "best": project the best point (stability center)
        self.config["assume_concave"] = assume_concave
        self.config["center"] = center

    def run(self, tr, beta):
        from tool.futility import bundle
        p = tr.problem
        concave = p.meta.concave is True or self.assume_concave
        lo = p.lower.cpu().numpy()
        hi = p.upper.cpu().numpy()
        Ss, As, cuts = [], [], []
        t = None
        best, since = -math.inf, 0
        for k in itertools.count():
            g, s = tr.eval(beta)
            if t is None:
                t = tr.tau + self.delta * abs(g - tr.tau)
            sn = s.detach().cpu().numpy().astype(np.float64)
            bn = beta.detach().cpu().numpy().astype(np.float64)
            if not np.any(sn):
                raise StopOptimization("zero_supergradient")
            Ss.append(sn); As.append(g - float(sn @ bn)); cuts.append((g, s.detach().clone(), beta.detach().clone()))
            Ss, As, cuts = Ss[-self.m:], As[-self.m:], cuts[-self.m:]
            S, a = np.stack(Ss), np.array(As)
            if g > best:
                best, since = g, 0
                best_x = bn.copy()
            else:
                since += 1
            if self.center == "best":
                bn = best_x
            if concave:
                U = pair_certificate(S, a)
                if math.isfinite(U) and U + self.margin * (1 + abs(U)) < tr.tau:
                    tr.log(kind="futility", status="futile", U=U, method="pair_cut", seconds=0.0)
                    if self.futility:
                        raise StopOptimization("futile")
                if math.isfinite(U) and U < t:
                    t = tr.tau + self.level * max(U - tr.tau, 0.0)
            if self.stall is not None and since >= self.stall:
                t, since = tr.tau + 0.5 * (t - tr.tau), 0
            while True:
                x, st = project_box_halfspaces(bn, S, t - a, lo, hi)
                if st == "maxit" or (st == "ok" and not np.all(S @ x >= (t - a) - 1e-9 * (1 + np.abs(t - a)))):
                    # Newton did not certify the projection (degenerate or empty set): exact OSQP fallback
                    from tool.level import _project_qp
                    tr.log(kind="qp_fallback")
                    x, ok = _project_qp(bn, S, t - a, lo, hi)
                    st = "ok" if ok else "empty"
                if st != "empty":
                    break
                res = bundle(cuts, p.lower, p.upper, (), tr.tau)
                tr.log(kind="futility", status=res.status if concave else "unknown", U=res.U, method="level_bundle",
                       seconds=res.seconds)
                if self.futility and concave and res.status == "futile":
                    raise StopOptimization("futile")
                U = res.U if math.isfinite(res.U) else t
                new_t = tr.tau + self.level * max(U - tr.tau, 0.0)
                if new_t >= t - 1e-15 * max(1.0, abs(t)) or new_t <= tr.tau:
                    x = None
                    break
                t = new_t
            if x is None:  # cannot lower the target: plain Polyak step on the latest cut
                gc = best if self.center == "best" else g
                x = np.clip(bn + max(0.0, t - gc) / float(sn @ sn) * sn, lo, hi)
            beta = torch.as_tensor(x, dtype=beta.dtype, device=beta.device)
