"""Minimal best-first BaB over ReLU splits for one scalar spec (our own mini-verifier, NOT alpha-beta-CROWN).

Used (1) to harvest realistic frozen subdomains (alpha inherited from root alpha-CROWN, intermediate
bounds recomputed per subdomain then frozen, beta warm-started from the parent) and (2) as a small
end-to-end harness where only the beta optimizer changes. Closure rule: best certified g >= tau + margin.
A futility certificate only stops the inner optimization; the domain is still branched.
interm='root' freezes the root bounds (split neurons clipped at 0) like alpha-beta-CROWN's default BaB
(fix_interm_bounds, children inherit parent bounds); interm='recompute' re-runs CROWN per subdomain.
"""
from __future__ import annotations

import heapq
import itertools
import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import torch

from .crown import FCNet, _relax_params, compute_interm_bounds, optimize_alpha
from .harness import Budget, run_optimizer
from .problem import ProblemMeta
from .subdomain import CrownAlphaBetaProblem, CrownBetaProblem, Subdomain, make_subdomain


def babsr_scores(sd: Subdomain) -> List[Tuple[float, int, int]]:
    """BaBSR-like score |A_j| * u(-l)/(u-l) at beta = 0 for unstable unsplit neurons."""
    from .crown import backward_bound
    rec: list = []
    backward_bound(sd.net.weights, sd.net.biases, sd.bounds.lowers, sd.bounds.uppers, sd.alphas, sd.signs,
                   sd.x_l, sd.x_u, record=rec)
    out = []
    for i, A in enumerate(rec):
        l, u, sg = sd.bounds.lowers[i], sd.bounds.uppers[i], sd.signs[i]
        _, _, unst, _ = _relax_params(l, u, sg)
        sc = A[0, 0].abs() * (u * (-l)) / (u - l).clamp(min=1e-12)
        for j in torch.nonzero(unst).flatten().tolist():
            out.append((float(sc[j]), i, j))
    out.sort(reverse=True)
    return out


@dataclass(order=True)
class _Node:
    lb: float
    tie: int
    splits: Dict = field(compare=False)
    beta: Optional[Dict] = field(compare=False)  # {(i,j): value}
    alphas: Optional[List] = field(compare=False, default=None)  # per-layer alphas inherited by the children


def run_bab(net: FCNet, x_l, x_u, make_opt: Callable, tau: float = 0.0, per_domain: Budget = Budget(20),
            max_domains: int = 200, time_limit: float = 60.0, cert_margin: float = 1e-9,
            on_domain: Optional[Callable] = None, warm_start: bool = True, name: str = "inst",
            interm: str = "recompute", variables: str = "beta") -> Dict:
    """variables: "beta" (alphas frozen at the root's alpha-CROWN optimum), "alpha_top" (beta and the top
    hidden layer's alphas, a concave block) or "alpha_all" (beta and every alpha, abcrown-style). With alpha
    variables, each child starts from its parent's optimised alphas, as in abcrown."""
    t0 = time.perf_counter()
    rb = compute_interm_bounds(net, x_l, x_u)
    zs = [torch.zeros(n, dtype=torch.long) for n in net.hidden_sizes]
    root_alphas = [a[0] for a in optimize_alpha(net, x_l, x_u, rb, zs)]
    root = make_subdomain(net, x_l, x_u, {}, interm=interm, alpha="opt_root", root_bounds=rb, root_alphas=root_alphas)
    root_lb = float(root.bound()[0, 0])
    stats = dict(instance=name, root_lb=root_lb, domains=0, closed=0, futile_stops=0, opt_time=0.0, opt_evals=0,
                 leaves_open=0, infeasible=0)
    if root_lb >= tau + cert_margin:
        stats.update(result="verified", time=time.perf_counter() - t0)
        return stats
    tie = itertools.count()
    heap = [_Node(root_lb, next(tie), {}, {}, root_alphas)]
    result = "verified"
    while heap:
        if stats["domains"] >= max_domains or time.perf_counter() - t0 > time_limit:
            result = "timeout"
            break
        node = heapq.heappop(heap)
        node_alphas = node.alphas if node.alphas is not None else root_alphas
        parent = make_subdomain(net, x_l, x_u, node.splits, interm=interm, alpha="opt_root", root_bounds=rb,
                                root_alphas=node_alphas)
        cand = babsr_scores(parent)
        if not cand:
            stats["leaves_open"] += 1  # fully split leaf with lb < tau: needs LP/attack (not handled here)
            result = "unknown"
            continue
        _, i, j = cand[0]
        for sgn in (1, -1):
            splits = dict(node.splits)
            splits[(i, j)] = sgn
            sd = make_subdomain(net, x_l, x_u, splits, interm=interm, alpha="opt_root", root_bounds=rb,
                                root_alphas=node_alphas, info=dict(name=f"{name}_d{stats['domains']}", family="bab"))
            stats["domains"] += 1
            if any(bool((l > u + 1e-12).any()) for l, u in zip(sd.bounds.lowers, sd.bounds.uppers)):
                stats["infeasible"] += 1
                stats["closed"] += 1
                continue
            meta = ProblemMeta(name=sd.info["name"], family="bab", concave=sd.structurally_concave())
            if variables == "beta":
                p = CrownBetaProblem(sd, meta=meta)
            else:
                p = CrownAlphaBetaProblem(sd, meta=meta, alpha_layers=variables.split("_", 1)[1])
            nb = getattr(p, "n_beta", p.dim)
            beta0 = torch.zeros(nb, dtype=torch.float64)
            if warm_start and node.beta:
                for k, key in enumerate(sorted(splits.keys())):
                    beta0[k] = node.beta.get(key, 0.0)
            if variables != "beta":
                beta0 = torch.cat([beta0, p.alpha0().to(beta0.dtype)])
            if on_domain is not None:
                on_domain(sd, beta0, node)
            r = run_optimizer(make_opt(), p, tau=tau, budget=per_domain, beta0=beta0, cert_margin=cert_margin,
                              record_trace=False)
            stats["opt_time"] += r["time_seconds"]
            stats["opt_evals"] += r["num_objective_evals"]
            if r["stop_reason"] == "futile":
                stats["futile_stops"] += 1
            g = r["best_certified_g"]
            if g >= tau + cert_margin:
                stats["closed"] += 1
                continue
            idx = sorted(splits.keys())
            best_x = r.get("best_beta")
            child_alphas = sd.alphas
            if variables != "beta" and best_x is not None:
                child_alphas = [a.detach().clone() for a in p.alphas(best_x.to(torch.float64))]
            heapq.heappush(heap, _Node(g, next(tie), splits, {k: 0.0 for k in idx} if best_x is None else
                                       {k: float(v) for k, v in zip(idx, best_x[:nb])}, child_alphas))
    stats.update(result=result if heap or result != "verified" else "verified", open=len(heap),
                 time=time.perf_counter() - t0)
    if result == "verified" and heap:
        stats["result"] = "timeout"
    return stats
