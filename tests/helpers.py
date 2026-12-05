import torch

from benchmark.betabench.crown import compute_interm_bounds
from benchmark.betabench.nets import random_net
from benchmark.betabench.subdomain import CrownBetaProblem, make_subdomain


def random_subdomain(sizes, seed, n_splits=3, alpha="opt_root", interm="recompute", eps=1.0):
    net = random_net(sizes, seed=seed)
    n0 = sizes[0]
    g = torch.Generator().manual_seed(seed)
    x0 = torch.rand(n0, generator=g, dtype=torch.float64) - 0.5
    xl, xu = x0 - eps, x0 + eps
    rb = compute_interm_bounds(net, xl, xu)
    unst = [(i, j) for i, (l, u) in enumerate(zip(rb.lowers, rb.uppers)) for j in range(len(l)) if l[j] < 0 < u[j]]
    if not unst:
        return None
    perm = torch.randperm(len(unst), generator=g)[:n_splits]
    splits = {unst[int(k)]: (1 if torch.rand(1, generator=g) > 0.5 else -1) for k in perm}
    sd = make_subdomain(net, xl, xu, splits, interm=interm, alpha=alpha, root_bounds=rb)
    return sd


def random_feasible_betas(p, n, seed=0, scale=2.0):
    g = torch.Generator().manual_seed(seed)
    b = torch.rand(n, p.dim, generator=g, dtype=torch.float64) * scale
    b[torch.rand(n, p.dim, generator=g) < 0.3] = 0.0
    return b
