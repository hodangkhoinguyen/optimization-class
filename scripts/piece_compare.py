"""Optimisers on identical frozen subdomains taken from a GPU BaB run, per network (run 10).

Pieces are reservoir-sampled child batches from an Adam (abcrown settings) BaB, so deep rounds are included.
Every optimiser then runs on exactly the same pieces and warm starts; no timing is reported (shared GPU).

  python scripts/piece_compare.py --instances-json benchmark/instances/oval21_base.json --interm crown --tag oval21
Writes results/raw/piece_compare_<tag>.json and prints closed counts and best-bound comparisons.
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

from benchmark.betabench.batched_bab import run_batched_bab  # noqa: E402
from run_bab import instances  # noqa: E402
from run_gpu_bab import load  # noqa: E402
from tool.batched import BatchedAdam, BatchedXLevel  # noqa: E402

METHODS = {
    "adam_abcrown": lambda: BatchedAdam(lr=0.03, iterations=20, patience=10),
    "adam_neuralsat": lambda: BatchedAdam(lr=0.1, iterations=20, patience=10),
    "adam_abcrown_it50": lambda: BatchedAdam(lr=0.03, iterations=50, patience=10),
    "adam_abcrown_it100_nopat": lambda: BatchedAdam(lr=0.03, iterations=100, patience=100),
    "xlevel_f32": lambda: BatchedXLevel(iterations=20, margin=1e-5, bundle=10, center="best",
                                        solve_dtype=torch.float32, model_max="lines"),
    "xlevel_f64": lambda: BatchedXLevel(iterations=20, margin=1e-9, bundle=10, center="best",
                                        solve_dtype=torch.float64, model_max="lines"),
    "xlevel_f64_it50": lambda: BatchedXLevel(iterations=50, margin=1e-9, bundle=10, center="best",
                                             solve_dtype=torch.float64, model_max="lines"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances-json", default=None)
    ap.add_argument("--suite", default="mnist_256x2")
    ap.add_argument("--max-instances", type=int, default=12)
    ap.add_argument("--time-limit", type=float, default=8)
    ap.add_argument("--rows", type=int, default=128)
    ap.add_argument("--max-batches", type=int, default=8)
    ap.add_argument("--interm", default="alpha", choices=["crown", "alpha"])
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    insts = json.load(open(a.instances_json)) if a.instances_json else instances(a.suite, "test")
    insts = insts[:a.max_instances]
    base = ROOT / "benchmark/vnncomp/mnist_fc"
    methods = a.methods.split(",")
    torch.manual_seed(0)
    rows = []
    t0 = time.time()
    for inst in insts:
        name, ns, xl, xu = load(inst, base)
        got, seen = [], [0]

        def sink(bt, beta0, conc, got=got, seen=seen):
            seen[0] += 1
            k = len(got) if len(got) < a.max_batches else int(torch.randint(seen[0], (1,)))
            if k < a.max_batches:
                idx = torch.randperm(bt.B, device=beta0.device)[:a.rows]
                item = (bt.index(idx), beta0[idx].clone(), conc[idx].clone())
                got.append(item) if k == len(got) else got.__setitem__(k, item)

        run_batched_bab(ns, xl, xu, METHODS["adam_abcrown"], time_limit=a.time_limit, name=name, interm=a.interm,
                        batch_sink=sink)
        for k, (sub, b0, conc) in enumerate(got):
            res = {}
            for m in methods:
                opt = METHODS[m]()
                kw = dict(concave=conc) if isinstance(opt, BatchedXLevel) else {}
                r = opt.run(sub, b0, tau=0.0, cert_margin=1e-9, **kw)
                res[m] = r
            n_split = sub.split_mask().sum(1).cpu()
            for i in range(sub.B):
                row = dict(instance=name, batch=k, n_split=int(n_split[i]), prop1=bool(conc[i]))
                for m in methods:
                    row[m] = dict(closed=bool(res[m]["closed"][i]), best_g=float(res[m]["best_g"][i]),
                                  futile=bool(res[m]["futile"][i]), evals=int(res[m]["evals"][i]))
                rows.append(row)
        print(f"{name}: {len(got)} batches ({time.time() - t0:.0f}s)", flush=True)
    out = ROOT / "results" / "raw" / f"piece_compare_{a.tag}.json"
    out.write_text(json.dumps(dict(args=vars(a), rows=rows)))
    summarize(rows, methods, a.tag)
    print("wrote", out)


def summarize(rows, methods, tag):
    import statistics as stt
    n = len(rows)
    print(f"\n{tag}: {n} pieces from {len({r['instance'] for r in rows})} instances, "
          f"median splits {stt.median(r['n_split'] for r in rows)}, Prop. 1 holds for {sum(r['prop1'] for r in rows)}")
    ref = "adam_abcrown"
    print(f"{'method':26s} {'closed':>7s} {'futile':>7s} {'evals':>6s} {'best_g > ref':>12s} {'< ref':>6s} "
          f"{'median (g - ref)':>16s}")
    for m in methods:
        cl = sum(r[m]["closed"] for r in rows)
        fu = sum(r[m]["futile"] for r in rows)
        ev = sum(r[m]["evals"] for r in rows) / n
        d = [r[m]["best_g"] - r[ref]["best_g"] for r in rows]
        print(f"{m:26s} {cl:7d} {fu:7d} {ev:6.1f} {sum(x > 1e-6 for x in d):12d} {sum(x < -1e-6 for x in d):6d} "
              f"{stt.median(d):16.2e}")


if __name__ == "__main__":
    main()
