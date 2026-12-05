"""Batched (GPU) beta optimisers over many subdomains at once, as BaB verifiers run them.

BatchedAdam   abcrown/NeuralSAT-style Adam on dense per-neuron betas, with per-subdomain best tracking,
              in-iteration pruning of closed subdomains and per-subdomain patience.
BatchedXLevel the run-3 ``xlevel`` method (multi-cut level method, target = verification threshold),
              batched: exact model maximum by vertex enumeration of the tiny dual LP (m <= 3 cuts, one
              constraint per split neuron), target update, futility stop, and the exact projection onto
              {cuts >= t} intersected with beta >= 0 by batched projected Newton on the m-dim dual.

Variables are beta >= 0 on split neurons (dense layout, zero elsewhere). Problems must be concave
(Prop. 1) for the futility stop to be a certificate; pass assume_concave=True otherwise (heuristic).
"""
from __future__ import annotations

import itertools
import math
import time
from typing import Dict

import torch
from torch import Tensor

from benchmark.betabench.batched import SubdomainBatch, batched_value_grad, value_grad_tensors


class _Result:
    def __init__(self, B, device, dtype):
        self.best_g = torch.full((B,), -math.inf, device=device, dtype=dtype)
        self.best_beta = None
        self.closed = torch.zeros(B, dtype=torch.bool, device=device)
        self.futile = torch.zeros(B, dtype=torch.bool, device=device)
        self.evals = torch.zeros(B, dtype=torch.long, device=device)
        self.U = torch.full((B,), math.inf, device=device, dtype=torch.float64)

    def as_dict(self, seconds, iters) -> Dict:
        return dict(best_g=self.best_g.cpu(), closed=self.closed.cpu(), futile=self.futile.cpu(),
                    evals=self.evals.cpu(), U=self.U.cpu(), seconds=seconds, iterations=iters,
                    subdomain_evals=int(self.evals.sum()), best_beta_t=self.best_beta)


class BatchedAdam:
    def __init__(self, lr=0.1, lr_decay=0.98, iterations=20, patience=10, betas=(0.9, 0.999), eps=1e-8,
                 eval_compiled=False, name="badam"):
        self.lr, self.decay, self.iterations, self.patience = lr, lr_decay, iterations, patience
        self.b1, self.b2, self.eps, self.name = betas[0], betas[1], eps, name
        self.eval_compiled = eval_compiled  # bound + supergradient as one CUDA graph (see run_value_grad)

    def run(self, batch: SubdomainBatch, beta0: Tensor, tau=0.0, cert_margin=1e-9, timing=None) -> Dict:
        dev, dt = beta0.device, beta0.dtype
        B = batch.B
        res = _Result(B, dev, dt)
        res.best_beta = beta0.clone()
        mask = batch.split_mask().to(dt)
        active = torch.arange(B, device=dev)
        beta = beta0.clone()
        m = torch.zeros_like(beta)
        v = torch.zeros_like(beta)
        since = torch.zeros(B, dtype=torch.long, device=dev)
        torch.cuda.synchronize() if dev.type == "cuda" else None
        t0 = time.perf_counter()
        it = 0
        n_it = 0  # iterations actually executed
        for it in range(self.iterations):
            if len(active) == 0:
                break
            n_it += 1
            if timing is not None:
                torch.cuda.synchronize() if dev.type == "cuda" else None
                te0 = time.perf_counter()
            sub = batch.index(active)
            g, s = run_value_grad(sub, beta[active], self.eval_compiled)
            if timing is not None:
                torch.cuda.synchronize() if dev.type == "cuda" else None
                timing.append([len(active), time.perf_counter() - te0, te0])
            res.evals[active] += 1
            imp = g > res.best_g[active]
            res.best_g[active] = torch.where(imp, g, res.best_g[active])
            res.best_beta[active] = torch.where(imp[:, None], beta[active], res.best_beta[active])
            since[active] = torch.where(imp, 0, since[active] + 1)
            done = g >= tau + cert_margin
            res.closed[active] |= done
            stop = done | (since[active] >= self.patience)
            # Adam ascent step (manual, so the state can follow the shrinking active set)
            k = it + 1
            gr = s
            m[active] = self.b1 * m[active] + (1 - self.b1) * gr
            v[active] = self.b2 * v[active] + (1 - self.b2) * gr * gr
            mh = m[active] / (1 - self.b1 ** k)
            vh = v[active] / (1 - self.b2 ** k)
            lr = self.lr * self.decay ** it
            beta[active] = ((beta[active] + lr * mh / (vh.sqrt() + self.eps)).clamp(min=0)) * mask[active]
            active = active[~stop]
        torch.cuda.synchronize() if dev.type == "cuda" else None
        return res.as_dict(time.perf_counter() - t0, n_it)


# ------------------------------------------------------------------------------------------------
# Exact model maximum of m <= 3 cuts over beta >= 0, by vertex enumeration of the dual LP
# ------------------------------------------------------------------------------------------------
def _prune(P: Tensor, valid: Tensor):
    """Constraints with no positive slope hold on the whole simplex: drop them, keep the rest compact."""
    B, _, K = P.shape
    nonred = valid & (P > 0).any(1)
    K2 = max(int(nonred.sum(1).max()) if B else 0, 1)
    if K2 >= K:
        return P, valid
    o = torch.argsort((~nonred).to(torch.int8), dim=1, stable=True)[:, :K2]
    return torch.gather(P, 2, o[:, None, :].expand(-1, 3, -1)), torch.gather(nonred, 1, o)


def model_max(a: Tensor, P: Tensor, valid: Tensor, tol: float = None, budget: float = 5e7) -> Tensor:
    """U = max_{x >= 0} min_i (a_i + P_i x) for 3 cuts (duplicates allowed).

    Dual: U = min { mu^T a : mu in simplex, mu^T P <= 0 }, +inf if infeasible. P: (B, 3, K) slopes on the
    split coordinates (padded with zeros where ``valid`` is False). Every vertex of the dual polygon is the
    intersection of two of the lines {simplex edges, mu^T P_j = 0}; we enumerate all pairs.
    """
    P, valid = _prune(P, valid)
    B, K = P.shape[0], P.shape[2]
    n_lines = K + 3
    per = max(1, int(budget // (n_lines ** 3 / 2 + 1)))  # chunk: the vertex table is (B, ~n^2/2, n)
    return torch.cat([_model_max_core(a[i:i + per], P[i:i + per], valid[i:i + per], tol)
                      for i in range(0, B, per)]) if B else a[:, 0]


def _model_max_core(a: Tensor, P: Tensor, valid: Tensor, tol: float = None) -> Tensor:
    B, m, K = P.shape
    assert m == 3
    dt = P.dtype
    f64 = dt == torch.float64
    tol = (1e-10 if f64 else 1e-5) if tol is None else tol
    rdet = 1e-14 if f64 else 1e-6
    # mu = (u, v, 1-u-v); constraint j: u (P1-P3) + v (P2-P3) <= -P3
    A1 = P[:, 0] - P[:, 2]
    A2 = P[:, 1] - P[:, 2]
    rhs = -P[:, 2]
    ok = valid & ((A1 != 0) | (A2 != 0))
    # simplex lines: -u <= 0, -v <= 0, u + v <= 1
    one = torch.ones(B, 1, dtype=dt, device=P.device)
    L1 = torch.cat([A1, -one, 0 * one, one], 1)
    L2 = torch.cat([A2, 0 * one, -one, one], 1)
    R = torch.cat([rhs, 0 * one, 0 * one, one], 1)
    lok = torch.cat([ok, torch.ones(B, 3, dtype=torch.bool, device=P.device)], 1)       # usable as vertex lines
    lval = torch.cat([valid, torch.ones(B, 3, dtype=torch.bool, device=P.device)], 1)   # must hold (not padding)
    n = L1.shape[1]
    I, J = torch.triu_indices(n, n, 1, device=P.device)
    a11, a12, r1 = L1[:, I], L2[:, I], R[:, I]
    a21, a22, r2 = L1[:, J], L2[:, J], R[:, J]
    det = a11 * a22 - a12 * a21
    good = lok[:, I] & lok[:, J] & (det.abs() > rdet * (a11.abs() + a12.abs()) * (a21.abs() + a22.abs()) + torch.finfo(dt).tiny)
    sdet = torch.where(good, det, torch.ones_like(det))
    u = (r1 * a22 - a12 * r2) / sdet
    w = (a11 * r2 - r1 * a21) / sdet
    # feasibility of all constraints at each candidate vertex
    scale = 1 + P.abs().amax(dim=(1, 2))[:, None]
    lhs = u[:, :, None] * L1[:, None, :] + w[:, :, None] * L2[:, None, :] - R[:, None, :]  # (B, V, n)
    feas = ((lhs <= tol * scale[:, :, None]) | ~lval[:, None, :]).all(-1) & good
    mu3 = 1 - u - w
    val = u * a[:, 0:1] + w * a[:, 1:2] + mu3 * a[:, 2:3]
    val = torch.where(feas, val, torch.full_like(val, math.inf))
    return val.min(1).values


def _model_max_lines(a: Tensor, P: Tensor, valid: Tensor, tol: float = None) -> Tensor:
    """Same U as ``_model_max_core`` in O(K^2) instead of O(K^3) per problem (run 6).

    The dual feasible set is a polygon in (u, v) inside the simplex triangle, so the optimum is an endpoint of
    the feasible segment of some constraint line. For each line i we intersect it with every other half-plane
    to get its segment [t_lo, t_hi], then keep the two endpoints that satisfy all constraints (same tolerance
    rule as the vertex enumeration) and evaluate the objective there.
    """
    B, m, K = P.shape
    assert m == 3
    dt = P.dtype
    f64 = dt == torch.float64
    tol = (1e-10 if f64 else 1e-5) if tol is None else tol
    rpar = 1e-14 if f64 else 1e-6
    A1 = P[:, 0] - P[:, 2]
    A2 = P[:, 1] - P[:, 2]
    rhs = -P[:, 2]
    one = torch.ones(B, 1, dtype=dt, device=P.device)
    L1 = torch.cat([A1, -one, 0 * one, one], 1)                                  # (B, n)
    L2 = torch.cat([A2, 0 * one, -one, one], 1)
    R = torch.cat([rhs, 0 * one, 0 * one, one], 1)
    lval = torch.cat([valid, torch.ones(B, 3, dtype=torch.bool, device=P.device)], 1)  # must hold
    nrm2 = L1 * L1 + L2 * L2
    usable = lval & (nrm2 > torch.finfo(dt).tiny)
    sn = torch.where(usable, nrm2, torch.ones_like(nrm2))
    p0u, p0v = R * L1 / sn, R * L2 / sn                                           # foot of line i
    du, dv = -L2, L1                                                              # direction of line i
    Ld = du[:, :, None] * L1[:, None, :] + dv[:, :, None] * L2[:, None, :]       # (B, i, j)
    slack = R[:, None, :] - (p0u[:, :, None] * L1[:, None, :] + p0v[:, :, None] * L2[:, None, :])
    big = rpar * torch.sqrt(nrm2[:, :, None] * nrm2[:, None, :])
    ok = lval[:, None, :]
    ratio = slack / torch.where(Ld.abs() > big, Ld, torch.ones_like(Ld))
    t_hi = torch.where(ok & (Ld > big), ratio, torch.full_like(ratio, math.inf)).amin(-1)
    t_lo = torch.where(ok & (Ld < -big), ratio, torch.full_like(ratio, -math.inf)).amax(-1)
    scale = (1 + P.abs().amax(dim=(1, 2)))[:, None, None]
    c1, c2 = a[:, 0] - a[:, 2], a[:, 1] - a[:, 2]
    best = torch.full((B,), math.inf, dtype=dt, device=P.device)
    for t in (t_lo, t_hi):
        fin = torch.isfinite(t) & usable
        tt = torch.where(fin, t, torch.zeros_like(t))
        u, v = p0u + tt * du, p0v + tt * dv                                      # (B, n) candidate points
        lhs = u[:, :, None] * L1[:, None, :] + v[:, :, None] * L2[:, None, :] - R[:, None, :]
        feas = ((lhs <= tol * scale) | ~ok).all(-1) & fin
        val = a[:, 2:3] + c1[:, None] * u + c2[:, None] * v
        best = torch.minimum(best, torch.where(feas, val, torch.full_like(val, math.inf)).amin(1))
    return best


def project_level(b: Tensor, S: Tensor, c: Tensor, hi_mask: Tensor, iters: int = 40, early_exit: bool = True
                  ) -> Tensor:
    """Batched exact projection of b onto {x >= 0 on hi_mask, x = 0 elsewhere, S x >= c} (m <= 3 rows),
    by projected Newton on the concave dual (as tool.fastlevel.project_box_halfspaces). The set must be
    non-empty. The line search tries Newton steps and guaranteed-ascent gradient steps (step 1/L with
    L >= ||S S^T||) together, so a kink of the clipping at lambda = 0 cannot stall it."""
    B, m, D = S.shape
    dt = b.dtype
    hm = hi_mask.to(dt)
    lam = torch.zeros(B, m, dtype=dt, device=b.device)
    eye = torch.eye(m, dtype=dt, device=b.device)
    th_n = torch.tensor([2.0 ** -k for k in range(8)], dtype=dt, device=b.device)
    th_g = torch.tensor([2.0 ** k for k in range(6)], dtype=dt, device=b.device)
    Lip = (S * S * hm[:, None, :]).sum((1, 2)) + torch.finfo(dt).tiny
    f64 = dt == torch.float64
    damp = torch.tensor([1e-12, 1e-6, 1e-3, 1e-1] if f64 else [1e-6, 1e-4, 1e-3, 1e-1], dtype=dt, device=b.device)
    rel = 1e-15 if f64 else 1e-7

    def phi_many(L):  # L: (B, T, m) -> (B, T)
        x = (b[:, None, :] + torch.einsum("btm,bmd->btd", L, S)).clamp(min=0) * hm[:, None, :]
        Sx = torch.einsum("bmd,btd->btm", S, x)
        return 0.5 * ((x - b[:, None, :]) ** 2).sum(-1) - (L * (Sx - c[:, None, :])).sum(-1)

    f = phi_many(lam[:, None, :])[:, 0]
    for _ in range(iters):
        z = b + torch.einsum("bm,bmd->bd", lam, S)
        x = z.clamp(min=0) * hm
        grad = c - torch.einsum("bmd,bd->bm", S, x)
        free = ((z >= 0) & hi_mask).to(dt)  # boundary counted as free: over-estimates curvature (safe)
        keep = (~((lam <= 0) & (grad <= 0))).to(dt)
        H = torch.einsum("bmd,bd,bnd->bmn", S, free, S)
        tr = (1 + H.diagonal(dim1=1, dim2=2).sum(-1))[:, None, None, None]
        Hr = H * keep[:, :, None] * keep[:, None, :] + eye * (1 - keep)[:, None, :]
        # damped Newton directions (Levenberg-Marquardt): rank-deficient H when < m coordinates are free
        Hd = Hr[:, None] + damp[None, :, None, None] * tr * eye                       # (B, nd, m, m)
        dN = torch.linalg.solve(Hd, (grad * keep)[:, None, :, None].expand(-1, len(damp), -1, -1)).squeeze(-1)
        dG = grad * keep / Lip[:, None]
        candN = lam[:, None, None, :] + th_n[None, None, :, None] * dN[:, :, None, :]   # (B, nd, T, m)
        cand = torch.cat([candN.reshape(B, -1, m),
                          lam[:, None, :] + th_g[None, :, None] * dG[:, None, :]], 1).clamp(min=0)
        fc = torch.nan_to_num(phi_many(cand), nan=-math.inf)  # a near-singular solve must not mask the others
        fb, best = fc.max(1)
        better = fb > f + rel * (1 + f.abs())
        lam = torch.where(better[:, None], cand[torch.arange(B, device=b.device), best], lam)
        f = torch.where(better, fb, f)
        if early_exit and not bool(better.any()):  # a host sync; disable for asynchronous GPU execution
            break
    return (b + torch.einsum("bm,bmd->bd", lam, S)).clamp(min=0) * hm


_COMPILED = {}
# one graph per (batch bucket, width bucket, bundle size): far more than dynamo's default limit of 8
torch._dynamo.config.recompile_limit = 512
torch._dynamo.config.accumulated_recompile_limit = 4096


def _bucket(n: int, lo: int = 64) -> int:
    return max(lo, 1 << (max(n, 1) - 1).bit_length())


def _compiled(name):
    if name not in _COMPILED:
        f = {"project": lambda b, S, c, m, it: project_level(b, S, c, m, it, early_exit=False),
             "model_max": _model_max_core, "model_max_lines": _model_max_lines,
             "value_grad": value_grad_tensors}[name]
        _COMPILED[name] = torch.compile(f, dynamic=False, mode="reduce-overhead")
    return _COMPILED[name]


def _pad_rows(n_to: int, *ts):
    out = []
    for t in ts:
        pad = torch.zeros((n_to - t.shape[0],) + tuple(t.shape[1:]), dtype=t.dtype, device=t.device)
        out.append(torch.cat([t, pad]))
    return out


K_COMPILED = 32           # split-coordinate width of the compiled model-max graphs (after pruning)
K_PROJ_BUCKETS = (16, 32, 64, 96)  # widths of the compiled projection graphs (cost linear in K)
K_COMPILED_PROJ = K_PROJ_BUCKETS[-1]
K_PROJ_BUCKETS_WIDE = (16, 32, 64, 96, 128, 192, 256)  # run 6: deep BaB trees have > 96 splits per domain
K_MM_BUCKETS = (32, 64, 128, 256)  # widths of the compiled O(K^2) model-max graphs (no pruning, no host sync)
N_COMPILED = 4096         # largest compiled batch bucket


def _pad_cols(K, *ts):
    out = []
    for t in ts:
        pad = torch.zeros(tuple(t.shape[:-1]) + (K - t.shape[-1],), dtype=t.dtype, device=t.device)
        out.append(torch.cat([t, pad], -1))
    return out


def _use_compiled(compiled, n, K, cap=None):
    return compiled and K <= (K_COMPILED if cap is None else cap) and n <= N_COMPILED


def precompile(device="cuda", iters=10, bundles=(3,), dtypes=(torch.float64,), mm=("vertex",),
               proj_buckets=K_PROJ_BUCKETS, max_n=N_COMPILED):
    """Compile every (batch bucket, width bucket) graph once, outside any timed region."""
    for dt in dtypes:
        N = 64
        while N <= max_n:
            S = torch.zeros(N, 3, K_COMPILED, dtype=dt, device=device)
            v = torch.ones(N, K_COMPILED, dtype=torch.bool, device=device)
            for _ in range(3):  # cudagraph trees record on the 2nd/3rd call
                for Kp in proj_buckets:
                    for mb in bundles:
                        Sp = torch.zeros(N, mb, Kp, dtype=dt, device=device)
                        vp = torch.ones(N, Kp, dtype=torch.bool, device=device)
                        _compiled("project")(torch.zeros(N, Kp, dtype=dt, device=device), Sp,
                                             -torch.ones(N, mb, dtype=dt, device=device), vp, iters)
                if "vertex" in mm:
                    _compiled("model_max")(torch.zeros(N, 3, dtype=dt, device=device), S, v)
                if "lines" in mm:
                    for Km in K_MM_BUCKETS:
                        _compiled("model_max_lines")(torch.zeros(N, 3, dtype=dt, device=device),
                                                     torch.zeros(N, 3, Km, dtype=dt, device=device),
                                                     torch.ones(N, Km, dtype=torch.bool, device=device))
            N *= 2
    torch.cuda.synchronize()


def precompile_value_grad(Ws, bs, n_in, dtype=torch.float32, device="cuda", max_n=N_COMPILED):
    """Compile the bound + supergradient graph of one network for every batch bucket (outside timing)."""
    Ws = [w.to(device, dtype) for w in Ws]
    bs = [b.to(device, dtype) for b in bs]
    sizes = [w.shape[0] for w in Ws]
    N = 64
    while N <= max_n:
        z = lambda n: torch.zeros(N, n, dtype=dtype, device=device)  # noqa: E731
        args = (Ws, bs, z(sizes[-1]), torch.zeros(N, dtype=dtype, device=device), [z(n) - 1 for n in sizes],
                [z(n) + 1 for n in sizes], [z(n) for n in sizes],
                [torch.zeros(N, n, dtype=torch.long, device=device) for n in sizes], z(n_in), z(n_in) + 1,
                z(sum(sizes)))
        for _ in range(3):
            _compiled("value_grad")(*args)
        N *= 2
    torch.cuda.synchronize()


def run_value_grad(b: SubdomainBatch, beta: Tensor, compiled: bool):
    """(g, supergradient) of a batch; compiled: one CUDA graph per batch bucket (rows zero-padded)."""
    if not compiled:
        return batched_value_grad(b, beta)
    n = b.B
    N = _bucket(n)
    L = len(b.Ws)
    if N > N_COMPILED:
        return value_grad_tensors(b.Ws, b.bs, b.c, b.c0, b.lowers, b.uppers, b.alphas, b.signs, b.x_l, b.x_u, beta)
    r = _pad_rows(N, b.c, b.c0, *b.lowers, *b.uppers, *b.alphas, *b.signs, b.x_l, b.x_u, beta)
    g, s = _compiled("value_grad")(b.Ws, b.bs, r[0], r[1], r[2:2 + L], r[2 + L:2 + 2 * L], r[2 + 2 * L:2 + 3 * L],
                                   r[2 + 3 * L:2 + 4 * L], r[-3], r[-2], r[-1])
    return g[:n].clone(), s[:n].clone()


def run_project(bk, S, c, valid, iters, compiled, buckets=K_PROJ_BUCKETS):
    n, K = bk.shape[0], bk.shape[1]
    if not _use_compiled(compiled, n, K, buckets[-1]):
        return project_level(bk, S, c, valid, iters)
    Kp = next(k for k in buckets if k >= K)
    bk, S, valid = _pad_cols(Kp, bk, S, valid)
    N = _bucket(n)
    bp, Sp, cp, vp = _pad_rows(N, bk, S, c, valid)
    cp[n:] = -1.0  # padded rows: 0 >= -1, trivially feasible
    return _compiled("project")(bp, Sp, cp, vp, iters)[:n, :K].clone()


def run_model_max(a, S, valid, compiled, method="vertex"):
    if method == "lines":
        n, K = a.shape[0], S.shape[-1]
        if compiled and n <= N_COMPILED and K <= K_MM_BUCKETS[-1]:
            Km = next(k for k in K_MM_BUCKETS if k >= K)
            S, valid = _pad_cols(Km, S, valid)
            N = _bucket(n)
            ap, Sp, vp = _pad_rows(N, a, S, valid)
            return _compiled("model_max_lines")(ap, Sp, vp)[:n].clone()
        per = max(1, int(5e7 // ((K + 3) ** 2)))
        return torch.cat([_model_max_lines(a[i:i + per], S[i:i + per], valid[i:i + per]) for i in range(0, n, per)]) \
            if n else a[:, 0]
    if not compiled:
        return model_max(a, S, valid)
    if S.shape[-1] > K_COMPILED:  # prune only when needed (it costs a host sync)
        S, valid = _prune(S, valid)
    n, K = a.shape[0], S.shape[-1]
    if not _use_compiled(compiled, n, K):
        return model_max(a, S, valid)
    S, valid = _pad_cols(K_COMPILED, S, valid)
    N = _bucket(n)
    ap, Sp, vp = _pad_rows(N, a, S, valid)
    return _compiled("model_max")(ap, Sp, vp)[:n].clone()


class BatchedXLevel:
    def __init__(self, delta=1.0, level=0.5, iterations=20, margin=1e-9, assume_concave=False,
                 newton_iters=10, compiled=False, bundle=3, center="last", eval_compiled=False,
                 solve_dtype=torch.float64, model_max="vertex", proj_buckets=K_PROJ_BUCKETS, name="bxlevel"):
        self.delta, self.level, self.iterations, self.margin = delta, level, iterations, margin
        self.assume_concave, self.newton_iters, self.name = assume_concave, newton_iters, name
        self.compiled = compiled  # torch.compile + CUDA graphs for the small per-iteration solves
        self.m = bundle           # cuts kept for the projection; the certificate uses the newest 3 (a subset bound)
        self.center = center      # "last": project the latest iterate; "best": the best point (stability center)
        self.eval_compiled = eval_compiled  # bound + supergradient as one CUDA graph
        self.mm = model_max       # "vertex": O(K^3) enumeration (pruned, capped at K_COMPILED); "lines": O(K^2)
        self.proj_buckets = proj_buckets
        self.sdt = solve_dtype    # dtype of the cut model, model maximum and projection (float32: ~64x faster
                                  # on consumer GPUs; the futility test only stops optimisation, so it stays sound)

    def run(self, batch: SubdomainBatch, beta0: Tensor, tau=0.0, cert_margin=1e-9, concave=None,
            trace=None, timing=None) -> Dict:
        dev, dt = beta0.device, beta0.dtype
        B = batch.B
        res = _Result(B, dev, dt)
        res.best_beta = beta0.clone()
        mask = batch.split_mask()
        concave = torch.ones(B, dtype=torch.bool, device=dev) if concave is None else concave.to(dev)
        concave = concave | self.assume_concave
        # gather the split coordinates of each subdomain (padded) for the dual LP
        K = int(mask.sum(1).max())
        order = torch.argsort((~mask).to(torch.int8), dim=1, stable=True)[:, :K]   # split coords first
        valid = torch.gather(mask, 1, order)
        # cuts are stored on the split coordinates only: (B, m, K), newest last
        m = self.m
        sdt = self.sdt
        S = torch.zeros(B, m, K, dtype=sdt, device=dev)
        a = torch.zeros(B, m, dtype=sdt, device=dev)
        t = torch.zeros(B, dtype=sdt, device=dev)
        beta = beta0.clone()
        active = torch.arange(B, device=dev)
        torch.cuda.synchronize() if dev.type == "cuda" else None
        t0 = time.perf_counter()
        it = 0
        n_it = 0  # iterations actually executed
        for it in range(self.iterations):
            if len(active) == 0:
                break
            n_it += 1
            if timing is not None:
                torch.cuda.synchronize() if dev.type == "cuda" else None
                te0 = time.perf_counter()
            sub = batch.index(active)
            g, s = run_value_grad(sub, beta[active], self.eval_compiled)
            if timing is not None:
                torch.cuda.synchronize() if dev.type == "cuda" else None
                timing.append([len(active), time.perf_counter() - te0, te0])
            res.evals[active] += 1
            imp = g > res.best_g[active]
            res.best_g[active] = torch.where(imp, g, res.best_g[active])
            res.best_beta[active] = torch.where(imp[:, None], beta[active], res.best_beta[active])
            done = g >= tau + cert_margin
            res.closed[active] |= done
            o = order[active]
            g64 = g.to(sdt)
            sk = torch.gather(s, 1, o).to(sdt) * valid[active]
            bk = torch.gather(beta[active], 1, o).to(sdt) * valid[active]
            ai = g64 - (sk * bk).sum(-1)
            if it == 0:  # fill the cut buffer with copies of the first cut
                S[active] = sk[:, None, :].expand(-1, m, -1)
                a[active] = ai[:, None].expand(-1, m)
                t[active] = tau + self.delta * (g64 - tau).abs()
            else:
                S[active] = torch.cat([S[active][:, 1:], sk[:, None]], 1)
                a[active] = torch.cat([a[active][:, 1:], ai[:, None]], 1)
            # exact model maximum -> futility certificate and target update
            U = run_model_max(a[active][:, -3:], S[active][:, -3:], valid[active], self.compiled, self.mm)
            res.U[active] = torch.minimum(res.U[active], U.double())
            U = U.to(sdt)
            # futile: no beta can reach tau + cert_margin (certificate only when g is concave)
            fut = concave[active] & (U + self.margin * (1 + U.abs()) < tau + cert_margin) & ~done
            res.futile[active] |= fut
            ta = t[active]
            lower = torch.isfinite(U) & (U < ta)
            ta = torch.where(lower, tau + self.level * (U - tau).clamp(min=0), ta)
            t[active] = ta
            if trace is not None:
                trace.append(dict(active=active.tolist(), g=g.tolist(), t=ta.tolist(), U=U.tolist()))
            stop = done | fut
            keep = ~stop
            if bool(keep.any()):
                idx = active[keep]
                # exact projection in the compact space of split coordinates (cost independent of width)
                base = bk[keep]
                if self.center == "best":
                    base = torch.gather(res.best_beta[idx], 1, order[idx]).to(sdt) * valid[idx]
                xk = run_project(base, S[idx], ta[keep][:, None] - a[idx], valid[idx], self.newton_iters,
                                 self.compiled, self.proj_buckets)
                beta[idx] = torch.zeros_like(beta[idx]).scatter(1, order[idx], xk.to(dt))
            active = active[keep]
        torch.cuda.synchronize() if dev.type == "cuda" else None
        return res.as_dict(time.perf_counter() - t0, n_it)


class BatchedHybrid:
    """xlevel on the subdomains Prop. 1 proves concave in beta, Adam on the rest (run 9).

    The BaB passes the per-subdomain Prop. 1 mask as ``concave`` (it does so for any optimiser that has
    ``assume_concave``). Each part runs as its own batch; results are scattered back in input order.
    """
    assume_concave = False

    def __init__(self, xlevel, adam, name="bhybrid"):
        self.xlevel, self.adam, self.name = xlevel, adam, name

    def run(self, batch: SubdomainBatch, beta0: Tensor, tau=0.0, cert_margin=1e-9, concave=None, timing=None) -> Dict:
        dev, dt = beta0.device, beta0.dtype
        B = batch.B
        concave = torch.ones(B, dtype=torch.bool, device=dev) if concave is None else concave.to(dev)
        res = _Result(B, dev, dt)
        res.best_beta = beta0.clone()
        seconds, iters = 0.0, 0
        for idx, opt in ((concave.nonzero().squeeze(1), self.xlevel), ((~concave).nonzero().squeeze(1), self.adam)):
            if len(idx) == 0:
                continue
            kw = dict(concave=torch.ones(len(idx), dtype=torch.bool, device=dev)) if opt is self.xlevel else {}
            r = opt.run(batch.index(idx), beta0[idx], tau=tau, cert_margin=cert_margin, **kw)
            res.best_g[idx] = r["best_g"].to(dev, dt)
            res.closed[idx] = r["closed"].to(dev)
            res.futile[idx] = r["futile"].to(dev)
            res.evals[idx] = r["evals"].to(dev)
            res.U[idx] = r["U"].to(dev)
            if r["best_beta_t"] is not None:
                res.best_beta[idx] = r["best_beta_t"].to(dev, dt)
            seconds += r["seconds"]
            iters += r["iterations"]
        return res.as_dict(seconds, iters)


class BatchedSelect:
    """Choose xlevel or Adam per instance from measured Adam headroom (run 14, experiment 4).

    E35-E37 showed that xlevel gains exactly where Adam's 20-step bound is far from the optimum. On some calls
    (the first ``warm`` and then every ``period``-th) a random subset of ``rows`` pieces is solved with the default
    Adam and with a long Adam (100 iterations, no early stop); the headroom is the median bound improvement of the
    long run. If the median headroom over the last ``window`` probes exceeds ``thr``, xlevel solves the batch,
    otherwise the default Adam does. The probe's time and evaluations are charged to the method.

    The BaB creates one optimiser per round, so the caller must reuse one instance for a whole BaB run
    (``run_gpu_bab.py`` does this for methods marked ``stateful``).
    """
    assume_concave = False
    stateful = True

    def __init__(self, xlevel, adam, adam_long, thr=1e-3, rows=64, warm=3, period=10, window=5, name="bselect"):
        self.xlevel, self.adam, self.adam_long = xlevel, adam, adam_long
        self.thr, self.rows, self.warm, self.period, self.window, self.name = thr, rows, warm, period, window, name
        self.calls, self.hist, self.log = 0, [], []

    def run(self, batch: SubdomainBatch, beta0: Tensor, tau=0.0, cert_margin=1e-9, concave=None, timing=None) -> Dict:
        self.calls += 1
        probe_s, probe_evals = 0.0, 0
        if self.calls <= self.warm or self.calls % self.period == 0:
            n = min(self.rows, batch.B)
            idx = torch.randperm(batch.B, device=beta0.device)[:n]
            sub, b0 = batch.index(idx), beta0[idx]
            r1 = self.adam.run(sub, b0, tau=tau, cert_margin=cert_margin)
            r2 = self.adam_long.run(sub, b0, tau=tau, cert_margin=cert_margin)
            d = (r2["best_g"] - r1["best_g"]).double()
            d = d[torch.isfinite(d)]
            self.hist.append(float(d.median()) if d.numel() else 0.0)
            probe_s = r1["seconds"] + r2["seconds"]
            probe_evals = r1["subdomain_evals"] + r2["subdomain_evals"]
        recent = sorted(self.hist[-self.window:])
        use_x = bool(recent) and recent[len(recent) // 2] > self.thr
        if probe_s:
            self.log.append((self.calls, round(self.hist[-1], 8), use_x))
        opt = self.xlevel if use_x else self.adam
        kw = dict(concave=concave) if (use_x and concave is not None) else {}
        r = opt.run(batch, beta0, tau=tau, cert_margin=cert_margin, **kw)
        r["seconds"] += probe_s
        r["subdomain_evals"] += probe_evals
        return r
