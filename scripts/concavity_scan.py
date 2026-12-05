"""Numerically test concavity of g(beta) on frozen subdomains (README sec. 4 obligatory test).

For each problem: random feasible pairs (u, v), t in {0.25, 0.5, 0.75}; report the max violation
t g(u) + (1-t) g(v) - g(t u + (1-t) v) (> tol => NOT concave) and the max supergradient-inequality
violation g(v) - g(u) - s(u)^T (v - u). Also reports the structural flag (Prop. 1).
  python scripts/concavity_scan.py tiny
"""
import json
import sys
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark.betabench.suites import load_suite  # noqa: E402


def scan(p, n_pairs=200, seed=0, scale=None):
    g = torch.Generator().manual_seed(seed)
    if scale is None:
        bs = p.meta.beta_star
        scale = 2.0 * float(bs.abs().max()) + 1.0 if bs is not None and bs.numel() else 2.0
    worst_c, worst_s, ex = 0.0, 0.0, None
    for _ in range(n_pairs):
        u = torch.rand(p.dim, generator=g, dtype=torch.float64) * scale
        v = torch.rand(p.dim, generator=g, dtype=torch.float64) * scale
        u[torch.rand(p.dim, generator=g) < 0.3] = 0
        gu, su = p.value_grad(u)
        gv, _ = p.value_grad(v)
        for t in (0.25, 0.5, 0.75):
            w = t * u + (1 - t) * v
            viol = t * gu + (1 - t) * gv - p.value(w)
            if viol > worst_c:
                worst_c, ex = viol, dict(u=u.tolist(), v=v.tolist(), t=t, gu=gu, gv=gv, gw=p.value(w))
        worst_s = max(worst_s, gv - gu - float(su @ (v - u)))
    return worst_c, worst_s, ex


if __name__ == "__main__":
    suite = sys.argv[1] if len(sys.argv) > 1 else "tiny"
    rows = []
    cnt = Counter()
    for p, b0, e in load_suite(suite):
        c, s, ex = scan(p)
        scale = 1 + abs(p.value(b0))
        noncon = c > 1e-9 * scale
        cnt[(p.meta.concave, noncon)] += 1
        rows.append(dict(name=p.meta.name, structural=p.meta.concave, dim=p.dim, max_concavity_violation=c,
                         max_supergrad_violation=s, nonconcave=noncon, example=ex if noncon else None))
    out = ROOT / "results" / "raw" / f"concavity_{suite}.json"
    out.write_text(json.dumps(rows, indent=1))
    print("(structurally_concave, numerically_nonconcave): count")
    for k, v in sorted(cnt.items(), key=str):
        print(k, v)
    bad = [r for r in rows if r["structural"] and r["nonconcave"]]
    print("structurally-concave but violated (would contradict Prop. 1):", len(bad))
    worst = sorted([r for r in rows if r["nonconcave"]], key=lambda r: -r["max_concavity_violation"])[:5]
    for r in worst:
        print(r["name"], r["dim"], f"viol={r['max_concavity_violation']:.3g}", f"sg_viol={r['max_supergrad_violation']:.3g}")
