"""Batched (GPU-style) bounds and optimisers agree with the per-subdomain reference implementations."""
import math

import numpy as np
import torch

from benchmark.betabench.batched import batched_value_grad, stack_subdomains
from benchmark.betabench.nets import random_net
from benchmark.betabench.subdomain import CrownBetaProblem, make_subdomain
from benchmark.betabench.crown import compute_interm_bounds
from tool.batched import BatchedXLevel, model_max, project_level
from tool.futility import bundle
from tool.level import _project_qp


def _same_net_subdomains(n=24, seed=0):
    net = random_net((4, 12, 12, 1), seed=seed)
    g = torch.Generator().manual_seed(seed)
    out = []
    while len(out) < n:
        x0 = torch.rand(4, generator=g, dtype=torch.float64) - 0.5
        xl, xu = x0 - 0.8, x0 + 0.8
        rb = compute_interm_bounds(net, xl, xu)
        unst = [(i, j) for i, (l, u) in enumerate(zip(rb.lowers, rb.uppers)) for j in range(len(l)) if l[j] < 0 < u[j]]
        if len(unst) < 2:
            continue
        perm = torch.randperm(len(unst), generator=g)[:2]
        splits = {unst[int(k)]: (1 if torch.rand(1, generator=g) > 0.5 else -1) for k in perm}
        out.append(make_subdomain(net, xl, xu, splits, interm="recompute", alpha="crown", root_bounds=rb))
    return out


def test_batched_bound_matches_reference():
    sds = _same_net_subdomains()
    b = stack_subdomains(sds)
    D = sum(b.sizes)
    beta = torch.zeros(len(sds), D, dtype=torch.float64)
    probs = [CrownBetaProblem(sd) for sd in sds]
    xs = []
    for k, p in enumerate(probs):
        x = torch.rand(p.dim, dtype=torch.float64) * 2
        xs.append(x)
        beta[k] = torch.cat([t[0] for t in p.unflatten(x)])
    g, s = batched_value_grad(b, beta)
    for k, p in enumerate(probs):
        gr, sr = p.value_grad(xs[k])
        m = torch.cat([sg != 0 for sg in p.sd.signs])
        assert abs(gr - float(g[k])) < 1e-12
        assert torch.allclose(sr, s[k][m], atol=1e-12)


def test_model_max_matches_bundle_lp():
    torch.manual_seed(0)
    B, K = 200, 5
    P = torch.randn(B, 3, K, dtype=torch.float64)
    a = torch.randn(B, 3, dtype=torch.float64)
    P[:60, 1], a[:60, 1] = P[:60, 0], a[:60, 0]
    P[60:100] = -P[60:100].abs()
    valid = torch.ones(B, K, dtype=torch.bool)
    U = model_max(a, P, valid)
    for i in range(B):
        cuts = [(float(a[i, k]), P[i, k].clone(), torch.zeros(K, dtype=torch.float64)) for k in range(3)]
        ref = bundle(cuts, torch.zeros(K, dtype=torch.float64), torch.full((K,), math.inf, dtype=torch.float64),
                     (), 0.0).U
        if math.isinf(ref):
            assert math.isinf(float(U[i]))
        else:
            assert abs(ref - float(U[i])) <= 1e-7 * (1 + abs(ref))


def test_projection_matches_qp():
    torch.manual_seed(1)
    B, D = 200, 6
    S = torch.randn(B, 3, D, dtype=torch.float64)
    b = torch.rand(B, D, dtype=torch.float64) * (torch.rand(B, D) > 0.5)
    mask = torch.ones(B, D, dtype=torch.bool)
    y = torch.rand(B, D, dtype=torch.float64) * 2
    c = torch.einsum("bmd,bd->bm", S, y) - torch.rand(B, 3, dtype=torch.float64) * 0.5
    x = project_level(b, S, c, mask, iters=20)
    assert float((c - torch.einsum("bmd,bd->bm", S, x)).max()) < 1e-6
    for i in range(B):
        xr, ok = _project_qp(b[i].numpy(), S[i].numpy(), c[i].numpy(), np.zeros(D), np.full(D, np.inf))
        assert float(((x[i] - b[i]) ** 2).sum()) <= float(((torch.tensor(xr) - b[i]) ** 2).sum()) + 1e-6


def test_batched_xlevel_futility_is_sound():
    """Every futile stop has max_beta g < 0 (fixed-alpha LP, exact for these 2-hidden-layer nets)."""
    from benchmark.betabench.oracle import relaxation_lp
    sds = _same_net_subdomains(n=40, seed=3)
    b = stack_subdomains(sds)
    beta0 = torch.zeros(len(sds), sum(b.sizes), dtype=torch.float64)
    conc = torch.tensor([sd.structurally_concave() for sd in sds])
    r = BatchedXLevel(iterations=30).run(b, beta0, concave=conc)
    n = 0
    for k, sd in enumerate(sds):
        if bool(r["futile"][k]):
            lp = relaxation_lp(sd)
            assert lp["exact"] and lp["value"] < 1e-9
            n += 1
        if bool(r["closed"][k]):
            assert float(r["best_g"][k]) >= 1e-9
    assert n > 0
