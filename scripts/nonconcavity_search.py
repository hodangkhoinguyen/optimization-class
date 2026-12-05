"""Targeted search for non-concavity of the fixed-alpha g(beta) in deeper nets (Prop. 1 is only sufficient).

Splits are placed in the deepest hidden layer so beta-dependent coefficients pass through >= 2 unstable
relaxation layers. Writes the worst counterexample to results/raw/nonconcave_counterexample.pt.
  python scripts/nonconcavity_search.py
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark.betabench.crown import compute_interm_bounds  # noqa: E402
from benchmark.betabench.nets import random_net  # noqa: E402
from benchmark.betabench.subdomain import CrownBetaProblem, make_subdomain  # noqa: E402

best = (0.0, None)
stats = {}
for depth in (2, 3, 4):
    for interm in ("root", "recompute"):
        for alpha in ("crown", "opt_sub"):
            found = 0
            for seed in range(40):
                net = random_net([3] + [8] * depth + [1], seed=1000 * depth + seed)
                xl, xu = -torch.ones(3, dtype=torch.float64), torch.ones(3, dtype=torch.float64)
                rb = compute_interm_bounds(net, xl, xu)
                deep = [(depth - 1, j) for j in range(8) if rb.lowers[-1][j] < 0 < rb.uppers[-1][j]]
                if not deep:
                    continue
                splits = {deep[k]: (1 if k % 2 == 0 else -1) for k in range(min(3, len(deep)))}
                sd = make_subdomain(net, xl, xu, splits, interm=interm, alpha=alpha, root_bounds=rb)
                p = CrownBetaProblem(sd)
                g = torch.Generator().manual_seed(seed)
                worst = 0.0
                for _ in range(150):
                    u = torch.rand(p.dim, generator=g, dtype=torch.float64) * 3
                    v = torch.rand(p.dim, generator=g, dtype=torch.float64) * 3
                    w = (u + v) / 2
                    viol = (p.value(u) + p.value(v)) / 2 - p.value(w)
                    if viol > worst:
                        worst = viol
                    if viol > best[0]:
                        best = (viol, dict(sd=sd.state_dict(), u=u, v=v, depth=depth, interm=interm, alpha=alpha,
                                           structural=sd.structurally_concave()))
                found += worst > 1e-9
            stats[(depth, interm, alpha)] = found
            print(f"hidden layers={depth} interm={interm:9s} alpha={alpha:7s}: nets with midpoint-concavity violation > 1e-9: {found}/40", flush=True)
print("worst violation", best[0], "structural flag of worst:", best[1]["structural"] if best[1] else None)
if best[1] is not None:
    torch.save(best[1], ROOT / "results" / "raw" / "nonconcave_counterexample.pt")
