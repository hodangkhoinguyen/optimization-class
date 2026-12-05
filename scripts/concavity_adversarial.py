"""Adversarial search for non-concavity of g(beta) on real BaB pieces (run 14, experiment 2).

The random probe (scripts/concavity_probe.py) found one tiny cut violation in 38,722 pieces although Prop. 1 certifies
concavity for only 3,917 of them. Random pairs may simply miss violations, so here we *maximise* them.

For each sampled piece, starting from several (b1, b2) pairs, projected Adam ascends the midpoint gap
    phi(b1, b2) = (g(b1) + g(b2)) / 2 - g((b1 + b2) / 2)          (> 0  <=>  g is not concave on [b1, b2])
using the a.e. gradients d phi / d b1 = (s(b1) - s(m)) / 2, d phi / d b2 = (s(b2) - s(m)) / 2, where s is the gradient of
the active linear piece of g (sign mask detached). Along the way it also records the cut violation
    v = g(b2) - [g(b1) + s(b1).(b2 - b1)]   (> 0 means the cut at b1 is not an upper bound at b2).
Both are reported relative to 1 + |g|. Everything is in float64.

  python scripts/concavity_adversarial.py --instances-json benchmark/instances/oval21_base.json --interm crown --tag oval21_base
Writes results/raw/concavity_adv_<tag>.json (+ .pt with the worst pairs) and prints a summary.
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


def search(sub, beta0, starts, steps, lr, gen):
    """Per-row max relative midpoint gap and max relative cut violation over all starts and steps."""
    sub = sub.to(torch.float64, "cuda")
    beta0 = beta0.to("cuda", torch.float64)
    mask = sub.split_mask().to(torch.float64)
    r = BatchedAdam(lr=0.03, iterations=50, patience=50).run(sub, beta0)
    anchor = r["best_beta_t"].to(torch.float64)
    n_split = mask.sum(1).clamp(min=1)
    scale = ((anchor * mask).sum(1) / n_split).clamp(min=0.05)[:, None]
    B = sub.B
    best_mid = torch.full((B,), -float("inf"), dtype=torch.float64, device="cuda")
    best_cut = best_mid.clone()
    arg = [None] * B
    for k in range(starts):
        if k % 2 == 0:  # near the optimised beta
            b1 = (anchor * torch.exp(torch.randn(anchor.shape, generator=gen, device="cuda", dtype=torch.float64))
                  + scale * torch.rand(anchor.shape, generator=gen, device="cuda", dtype=torch.float64)) * mask
            b2 = (anchor * torch.exp(torch.randn(anchor.shape, generator=gen, device="cuda", dtype=torch.float64))
                  + scale * torch.rand(anchor.shape, generator=gen, device="cuda", dtype=torch.float64)) * mask
        else:  # spread over [0, 10 * mean beta]
            b1 = 10 * scale * torch.rand(anchor.shape, generator=gen, device="cuda", dtype=torch.float64) * mask
            b2 = 10 * scale * torch.rand(anchor.shape, generator=gen, device="cuda", dtype=torch.float64) * mask
        m1, v1 = torch.zeros_like(b1), torch.zeros_like(b1)
        m2, v2 = torch.zeros_like(b2), torch.zeros_like(b2)
        step = lr * scale
        for t in range(1, steps + 1):
            g1, s1 = batched_value_grad_fast(sub, b1)
            g2, s2 = batched_value_grad_fast(sub, b2)
            gm, sm = batched_value_grad_fast(sub, (b1 + b2) / 2)
            mid = ((g1 + g2) / 2 - gm) / (1 + gm.abs())
            cut = torch.maximum(g2 - (g1 + (s1 * mask * (b2 - b1)).sum(1)),
                                g1 - (g2 + (s2 * mask * (b1 - b2)).sum(1))) / (1 + torch.minimum(g1.abs(), g2.abs()))
            imp = mid > best_mid
            for i in imp.nonzero().squeeze(1).tolist():
                arg[i] = (b1[i].cpu(), b2[i].cpu())
            best_mid = torch.maximum(best_mid, mid)
            best_cut = torch.maximum(best_cut, cut)
            # Adam ascent on phi, projected onto beta >= 0
            d1, d2 = (s1 - sm) / 2 * mask, (s2 - sm) / 2 * mask
            m1.mul_(0.9).add_(0.1 * d1); v1.mul_(0.999).add_(0.001 * d1 * d1)
            m2.mul_(0.9).add_(0.1 * d2); v2.mul_(0.999).add_(0.001 * d2 * d2)
            c1, c2 = 1 - 0.9 ** t, 1 - 0.999 ** t
            b1 = (b1 + step * (m1 / c1) / ((v1 / c2).sqrt() + 1e-12)).clamp(min=0) * mask
            b2 = (b2 + step * (m2 / c1) / ((v2 / c2).sqrt() + 1e-12)).clamp(min=0) * mask
    return best_mid.cpu(), best_cut.cpu(), n_split.cpu(), arg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances-json", default=None)
    ap.add_argument("--suite", default="mnist_256x2")
    ap.add_argument("--max-instances", type=int, default=12)
    ap.add_argument("--time-limit", type=float, default=8)
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--max-batches", type=int, default=4)
    ap.add_argument("--starts", type=int, default=4)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--lr", type=float, default=0.05, help="Adam step, relative to the piece's mean beta")
    ap.add_argument("--interm", default="alpha", choices=["crown", "alpha"])
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    insts = json.load(open(a.instances_json)) if a.instances_json else instances(a.suite, "test")
    insts = insts[:a.max_instances]
    base = ROOT / "benchmark/vnncomp/mnist_fc"
    gen = torch.Generator(device="cuda").manual_seed(0)
    torch.manual_seed(0)
    rows, worst = [], []
    t0 = time.time()
    for inst in insts:
        name, ns, xl, xu = load(inst, base)
        got, seen = [], [0]

        def sink(bt, beta0, conc, got=got, seen=seen):  # reservoir sample over the whole run (as concavity_probe)
            seen[0] += 1
            k = len(got) if len(got) < a.max_batches else int(torch.randint(seen[0], (1,)))
            if k < a.max_batches:
                idx = torch.randperm(bt.B, device=beta0.device)[:a.rows]
                item = (bt.index(idx), beta0[idx].clone(), conc[idx].clone())
                got.append(item) if k == len(got) else got.__setitem__(k, item)

        run_batched_bab(ns, xl, xu, lambda: BatchedAdam(lr=0.03, iterations=20, patience=10), time_limit=a.time_limit,
                        name=name, interm=a.interm, batch_sink=sink)
        for k, (sub, b0, conc) in enumerate(got):
            mid, cut, n_split, arg = search(sub, b0, a.starts, a.steps, a.lr, gen)
            for i in range(sub.B):
                rows.append(dict(instance=name, batch=k, prop1=bool(conc[i]), mid=float(mid[i]), cut=float(cut[i]),
                                 n_split=int(n_split[i])))
                if mid[i] > 1e-6:
                    worst.append(dict(instance=name, batch=k, row=i, mid=float(mid[i]), b1=arg[i][0], b2=arg[i][1]))
        print(f"{name}: {len(got)} batches ({time.time() - t0:.0f}s)", flush=True)
    out = ROOT / "results" / "raw" / f"concavity_adv_{a.tag}.json"
    out.write_text(json.dumps(dict(args=vars(a), rows=rows)))
    worst.sort(key=lambda w: -w["mid"])
    torch.save(worst[:200], out.with_suffix(".pt"))
    summarize(rows, a.tag)
    print("wrote", out)


def summarize(rows, tag):
    import statistics as stt
    print(f"\n{tag}: {len(rows)} pieces, Prop. 1 holds for {sum(r['prop1'] for r in rows)}")
    for label, sel in (("Prop. 1 holds", [r for r in rows if r["prop1"]]),
                       ("Prop. 1 fails", [r for r in rows if not r["prop1"]])):
        if not sel:
            continue
        for key in ("mid", "cut"):
            vs = [r[key] for r in sel]
            frac = {thr: sum(v > thr for v in vs) / len(vs) for thr in (1e-9, 1e-6, 1e-3, 1e-2)}
            pos = [v for v in vs if v > 1e-9]
            print(f"  {label:14s} {key:4s} n={len(sel):6d}  >1e-9: {frac[1e-9]:.3f}  >1e-6: {frac[1e-6]:.3f}  "
                  f">1e-3: {frac[1e-3]:.3f}  >1e-2: {frac[1e-2]:.3f}  max: {max(vs):.2e}  "
                  f"median (violating): {stt.median(pos) if pos else 0:.2e}")


if __name__ == "__main__":
    main()
