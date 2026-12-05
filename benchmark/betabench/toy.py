"""Stage-0 analytic concave objectives with known optima (README sec. 5 and 9)."""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np
import torch
from scipy.optimize import linprog
from torch import Tensor

from .problem import BetaProblem, ProblemMeta


def _t(x, dtype=torch.float64):
    return torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=dtype)


def huber(v: Tensor, mu: float) -> Tensor:
    a = v.abs()
    return torch.where(a <= mu, v * v / (2 * mu), a - mu / 2)


def huber_grad(v: Tensor, mu: float) -> Tensor:
    return torch.clamp(v / mu, -1.0, 1.0)


class AffineMinusL1(BetaProblem):
    """g(beta) = c + q^T beta - sum_i w_i |(A beta + d)_i|, beta in [lo, hi].

    Covers m - |beta - b|, c - ||A beta + d||_1 and the README's one-hidden-layer form
    -eps ||a + P beta||_1 + (P^T x0 + q0)^T beta + a^T x0 + c (with w = eps).
    """

    def __init__(self, c, q, A, d, w=None, lo=None, hi=None, meta=None):
        A = _t(A)
        n = A.shape[1]
        super().__init__(n, None if lo is None else _t(lo), None if hi is None else _t(hi), meta=meta)
        self.c = float(c)
        self.q = _t(q) if q is not None else torch.zeros(n, dtype=torch.float64)
        self.A, self.d = A, _t(d)
        self.w = _t(w) if w is not None else torch.ones(A.shape[0], dtype=torch.float64)

    def value_grad(self, beta):
        r = self.A @ beta + self.d
        g = self.c + self.q @ beta - self.w @ r.abs()
        s = self.q - self.A.T @ (self.w * torch.sign(r))  # sign(0)=0: convex comb. of +/-1, valid
        return float(g), s

    def smoothed_value_grad(self, beta, mu):
        r = self.A @ beta + self.d
        g = self.c + self.q @ beta - self.w @ r.abs()
        gm = self.c + self.q @ beta - self.w @ huber(r, mu)
        s = self.q - self.A.T @ (self.w * huber_grad(r, mu))
        return float(g), float(gm), s

    def smoothing_bias(self, mu):
        return float(self.w.sum()) * mu / 2  # 0 <= |v| - huber_mu(v) <= mu/2

    def smoothness_constant(self, mu):
        """Lipschitz constant of grad g_mu: ||diag(sqrt w) A||_2^2 / mu."""
        return float(torch.linalg.matrix_norm(self.A * self.w.sqrt()[:, None], 2) ** 2) / mu

    def level_set_majorant(self):
        # -w_i|r_i| <= -w_i sigma_i r_i for any sigma in [-1,1]^m gives an affine majorant;
        # we try sigma = sign(row sums of A) and accept it only if the slope is strictly negative.
        A, w, q, d = self.A, self.w, self.q, self.d
        sigma = torch.sign(A.sum(1))
        slope = q - A.T @ (w * sigma)
        if bool((slope < 0).all()):
            return -slope, self.c - float(w @ (sigma * d))
        return None

    def solve_lp(self):
        n, m = self.dim, self.A.shape[0]
        A, d, w, q = (x.numpy() for x in (self.A, self.d, self.w, self.q))
        # variables [beta (n), e (m)]; maximize q^T beta - w^T e  <=> minimize -q^T beta + w^T e
        cost = np.concatenate([-q, w])
        A_ub = np.block([[A, -np.eye(m)], [-A, -np.eye(m)]])
        b_ub = np.concatenate([-d, d])
        lo, hi = self.lower.numpy(), self.upper.numpy()
        bounds = [(lo[i], None if math.isinf(hi[i]) else hi[i]) for i in range(n)] + [(0, None)] * m
        res = linprog(cost, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if res.status == 3:
            return math.inf, None
        assert res.status == 0, res.message
        return self.c - res.fun, torch.as_tensor(res.x[:n])


class MinAffine(BetaProblem):
    """g(beta) = min_i (a_i^T beta + b_i), beta in [lo, hi]. Supergradient: a_{argmin}."""

    def __init__(self, Amat, bvec, lo=None, hi=None, meta=None):
        A = _t(Amat)
        super().__init__(A.shape[1], None if lo is None else _t(lo), None if hi is None else _t(hi), meta=meta)
        self.A, self.b = A, _t(bvec)

    def value_grad(self, beta):
        v = self.A @ beta + self.b
        i = int(torch.argmin(v))
        return float(v[i]), self.A[i].clone()

    def smoothed_value_grad(self, beta, mu):
        v = self.A @ beta + self.b
        g = v.min()
        z = -(v - g) / mu
        p = torch.softmax(z, 0)
        gm = g - mu * torch.logsumexp(z, 0)  # softmin <= min, min - softmin <= mu log m
        return float(g), float(gm), self.A.T @ p

    def smoothing_bias(self, mu):
        return mu * math.log(self.A.shape[0])

    def smoothness_constant(self, mu):
        return float((self.A ** 2).sum(1).max()) / mu

    def level_set_majorant(self):
        neg = (self.A < 0).all(1)
        if bool(neg.any()):
            i = int(torch.nonzero(neg)[0])
            return -self.A[i].clone(), float(self.b[i])
        return None

    def solve_lp(self):
        n, m = self.dim, self.A.shape[0]
        cost = np.zeros(n + 1)
        cost[-1] = -1.0  # maximize t
        A_ub = np.hstack([-self.A.numpy(), np.ones((m, 1))])
        b_ub = self.b.numpy()
        lo, hi = self.lower.numpy(), self.upper.numpy()
        bounds = [(lo[i], None if math.isinf(hi[i]) else hi[i]) for i in range(n)] + [(None, None)]
        res = linprog(cost, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if res.status == 3:
            return math.inf, None
        assert res.status == 0, res.message
        return -res.fun, torch.as_tensor(res.x[:n])


class Scaled(BetaProblem):
    """g'(beta) = scale * g(beta / beta_scale): tests scale (in)variance of optimizers."""

    def __init__(self, base: BetaProblem, scale: float = 1.0, beta_scale: float = 1.0, meta=None):
        super().__init__(base.dim, base.lower * beta_scale, base.upper * beta_scale, meta=meta)
        self.base, self.scale, self.bs = base, scale, beta_scale

    def value_grad(self, beta):
        g, s = self.base.value_grad(beta / self.bs)
        return self.scale * g, s * (self.scale / self.bs)

    def smoothed_value_grad(self, beta, mu):
        g, gm, s = self.base.smoothed_value_grad(beta / self.bs, mu / self.scale)
        return self.scale * g, self.scale * gm, s * (self.scale / self.bs)

    def smoothing_bias(self, mu):
        return self.scale * self.base.smoothing_bias(mu / self.scale)

    def smoothness_constant(self, mu):
        f = getattr(self.base, "smoothness_constant", None)
        return None if f is None else self.scale / self.bs ** 2 * f(mu / self.scale)

    def level_set_majorant(self):
        m = self.base.level_set_majorant()
        if m is None:
            return None
        w, r = m
        return w * self.scale / self.bs, r * self.scale


def _finish(p: BetaProblem, name, family, split):
    gs, bstar = p.solve_lp() if hasattr(p, "solve_lp") else p.base.solve_lp()
    if isinstance(p, Scaled):
        gs = gs * p.scale if not math.isinf(gs) else gs
        bstar = None if bstar is None else bstar * p.bs
    p.meta = ProblemMeta(name=name, family=family, g_star=float(gs), beta_star=bstar, concave=True, split=split)
    return p


def toy_suite(seed: int = 0, n_random: int = 12) -> List[BetaProblem]:
    """Deterministic Stage-0 suite. Train/val/test split is assigned per instance."""
    rng = np.random.default_rng(seed)
    probs: List[BetaProblem] = []
    # 1-D m - |beta - b|
    for m, b, tag in [(1.0, 2.0, "reach"), (-0.5, 2.0, "unreach"), (1e-6, 2.0, "border+"),
                      (-1e-6, 2.0, "border-"), (0.5, -1.0, "boundary_opt_unreach"), (1.5, -1.0, "boundary_opt_reach")]:
        probs.append(_finish(AffineMinusL1(m, None, [[1.0]], [-b]), f"abs1d_{tag}", "abs1d", "test"))
    # kink at the start: b=0 coordinate gives s_1 = 0 at beta0 = 0
    probs.append(_finish(AffineMinusL1(0.5, None, np.eye(2), [0.0, -3.0]), "abs2d_kink_start", "abs2d", "test"))
    # huge / tiny gradient scale (same geometry)
    base = AffineMinusL1(1.0, None, [[1.0], [0.3]], [-2.0, -0.2])
    for sc, bsc in [(1e6, 1.0), (1e-6, 1.0), (1.0, 1e3), (1.0, 1e-3)]:
        probs.append(_finish(Scaled(AffineMinusL1(1.0, None, [[1.0], [0.3]], [-2.0, -0.2]), sc, bsc),
                             f"abs_scaled_g{sc:g}_b{bsc:g}", "scaled", "test"))
    # unbounded optimum (g* = +inf): every piece increases along e_1
    probs.append(_finish(MinAffine([[1.0, 0.0], [0.5, -1.0]], [-5.0, -1.0]), "minaff_unbounded", "min_affine", "test"))
    # box-constrained variant (finite support-function certificate available)
    probs.append(_finish(MinAffine([[1.0, -1.0], [-1.0, 0.5], [0.2, 0.2]], [-1.0, 0.5, -0.8],
                                   lo=[0, 0], hi=[3, 3]), "minaff_box", "min_affine", "test"))
    # random min-affine and affine-minus-L1 (README crown form) with reachable/unreachable targets
    for k in range(n_random):
        split = "val" if k % 3 == 0 else "test"
        n, m = int(rng.integers(2, 12)), int(rng.integers(3, 20))
        Am = rng.normal(size=(m, n))
        Am[0] = -np.abs(Am[0]) - 0.1  # one decreasing piece => bounded level sets, finite g*
        bv = rng.normal(size=m)
        p = MinAffine(Am, bv)
        gs, _ = p.solve_lp()
        shift = [-(gs) + 0.5 * abs(gs) + 0.1, -(gs) - 0.3, -(gs) + 1e-4][k % 3]
        probs.append(_finish(MinAffine(Am, bv + shift), f"minaff_rand{k}", "min_affine", split))
    for k in range(n_random):
        split = "val" if k % 3 == 0 else "test"
        n_in, n_b = int(rng.integers(2, 20)), int(rng.integers(1, 10))
        eps = float(rng.uniform(0.01, 0.2))
        P = rng.normal(size=(n_in, n_b))
        a = rng.normal(size=n_in)
        x0 = rng.uniform(0, 1, size=n_in)
        q0 = rng.normal(size=n_b)
        lin = P.T @ x0 + q0
        p = AffineMinusL1(a @ x0, lin, P, a, w=np.full(n_in, eps))
        gs, _ = p.solve_lp()
        if math.isinf(gs):
            continue
        shift = [-(gs) + 0.3 * abs(gs) + 0.05, -(gs) - 0.2 * abs(gs) - 0.05, -(gs) + 1e-5][k % 3]
        probs.append(_finish(AffineMinusL1(a @ x0 + shift, lin, P, a, w=np.full(n_in, eps)),
                             f"crownform_rand{k}", "crown_form", split))
    return probs
