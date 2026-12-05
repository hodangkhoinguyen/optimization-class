"""How wrong are supergradient cuts on real BaB subdomains? (run 10; explains xlevel on 256x4 vs oval21)

xlevel's model assumes every cut g(b1) + s1.(b - b1) lies above g. For concave g this always holds; Prop. 1 only
certifies concavity for some subdomains. For subdomains taken from a GPU BaB run (Adam abcrown), this measures
cut violations  v = g(b2) - [g(b1) + s1.(b2 - b1)]  for random pairs (b1, b2) around Adam's optimised beta.

  python scripts/concavity_probe.py --instances-json benchmark/instances/mnist_256x4.json --tag mnist_256x4
Writes results/raw/concavity_probe_<tag>.json and prints a summary.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from benchmark.betabench.batched import batched_value_grad_fast  # noqa: E402
from benchmark.betabench.batched_bab import run_batched_bab  # noqa: E402
from run_bab import instances  # noqa: E402
from run_gpu_bab import load  # noqa: E402
from tool.batched import BatchedAdam  # noqa: E402


def probe(sub, beta0, n_pairs, gen):
    """Per-row max relative cut violation over n_pairs random pairs, in float64."""
    sub = sub.to(torch.float64, "cuda")
    beta0 = beta0.to("cuda", torch.float64)
    mask = sub.split_mask().to(torch.float64)
    r = BatchedAdam(lr=0.03, iterations=50, patience=50).run(sub, beta0)  # anchor: a well-optimised beta
    anchor = r["best_beta_t"].to(torch.float64)
    n_split = mask.sum(1).clamp(min=1)
    scale = ((anchor * mask).sum(1) / n_split).clamp(min=0.05)[:, None]
    worst = torch.full((sub.B,), -float("inf"), dtype=torch.float64, device="cuda")
    wide = [False]
    for _ in range(n_pairs):
        pts = []
        for _ in range(2):
            # half the pairs near the anchor (log-normal factors), half spread over [0, 10 * mean beta]
            if len(pts) == 0 and torch.rand(1, generator=gen, device="cuda") < 0.5 or wide[0]:
                wide[0] = True
                pts.append(10 * scale * torch.rand(anchor.shape, generator=gen, device="cuda",
                                                   dtype=torch.float64) * mask)
                continue
            mult = torch.exp(torch.randn(anchor.shape, generator=gen, device="cuda", dtype=torch.float64))
            add = scale * torch.rand(anchor.shape, generator=gen, device="cuda", dtype=torch.float64)
            pts.append(((anchor * mult + add).clamp(min=0)) * mask)
        wide[0] = False
        b1, b2 = pts
        g1, s1 = batched_value_grad_fast(sub, b1)
        g2, _ = batched_value_grad_fast(sub, b2)
        v = (g2 - (g1 + (s1 * mask * (b2 - b1)).sum(1))) / (1 + g1.abs())
        worst = torch.maximum(worst, v)
    return worst.cpu(), r["best_g"].cpu(), n_split.cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances-json", default=None)
    ap.add_argument("--suite", default="mnist_256x2")
    ap.add_argument("--max-instances", type=int, default=12)
    ap.add_argument("--time-limit", type=float, default=8)
    ap.add_argument("--rows", type=int, default=64, help="subdomains sampled per child batch")
    ap.add_argument("--max-batches", type=int, default=12, help="child batches sampled per instance")
    ap.add_argument("--pairs", type=int, default=8)
    ap.add_argument("--interm", default="alpha", choices=["crown", "alpha"])
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    insts = json.load(open(a.instances_json)) if a.instances_json else instances(a.suite, "test")
    insts = insts[:a.max_instances]
    base = ROOT / "benchmark/vnncomp/mnist_fc"
    gen = torch.Generator(device="cuda").manual_seed(0)
    rows = []
    t0 = time.time()
    for inst in insts:
        name, ns, xl, xu = load(inst, base)
        got, seen = [], [0]

        def sink(bt, beta0, conc, got=got, seen=seen):
            # reservoir sample of child batches over the whole run, so deep rounds are represented
            seen[0] += 1
            k = len(got) if len(got) < a.max_batches else int(torch.randint(seen[0], (1,)))
            if k < a.max_batches:
                idx = torch.randperm(bt.B, device=beta0.device)[:a.rows]
                item = (bt.index(idx), beta0[idx].clone(), conc[idx].clone())
                got.append(item) if k == len(got) else got.__setitem__(k, item)

        run_batched_bab(ns, xl, xu, lambda: BatchedAdam(lr=0.03, iterations=20, patience=10), time_limit=a.time_limit, name=name,
                        interm=a.interm, batch_sink=sink)
        for k, (sub, b0, conc) in enumerate(got):
            worst, best_g, n_split = probe(sub, b0, a.pairs, gen)
            for i in range(sub.B):
                rows.append(dict(instance=name, batch=k, prop1=bool(conc[i]), viol=float(worst[i]),
                                 best_g=float(best_g[i]), n_split=int(n_split[i])))
        print(f"{name}: {len(got)} batches, {sum(len(g[1]) for g in got)} subdomains ({time.time() - t0:.0f}s)",
              flush=True)
    out = ROOT / "results" / "raw" / f"concavity_probe_{a.tag}.json"
    out.write_text(json.dumps(dict(args=vars(a), rows=rows)))
    summarize(rows, a.tag)
    print("wrote", out)


def summarize(rows, tag):
    import statistics as stt
    print(f"\n{tag}: {len(rows)} subdomains, Prop. 1 holds for {sum(r['prop1'] for r in rows)}")
    for label, sel in (("Prop. 1 holds", [r for r in rows if r["prop1"]]),
                       ("Prop. 1 fails", [r for r in rows if not r["prop1"]])):
        if not sel:
            continue
        vs = sorted(r["viol"] for r in sel)
        frac = {thr: sum(v > thr for v in vs) / len(vs) for thr in (1e-9, 1e-6, 1e-3, 1e-2, 1e-1)}
        pos = [v for v in vs if v > 1e-9]
        print(f"  {label:14s} n={len(sel):6d}  any violation >1e-9: {frac[1e-9]:.3f}  >1e-6: {frac[1e-6]:.3f}  "
              f">1e-3: {frac[1e-3]:.3f}  >1e-2: {frac[1e-2]:.3f}  >1e-1: {frac[1e-1]:.3f}  "
              f"median violation (violating): {stt.median(pos) if pos else 0:.2e}")


if __name__ == "__main__":
    main()
