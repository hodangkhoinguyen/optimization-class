"""Are the fully split leaves a BaB run leaves open real counterexamples, or optimiser failures?

  python scripts/leaf_lp.py --instance mnist256x2_prop_12_0.05_y1 --method bxlevel_best_m10_f32 --device cpu
Runs the batched BaB with a leaf sink, then for (a sample of) the open leaves solves the exact leaf LP: with
every root-unstable neuron split, the network is affine on the leaf, so min of the margin over
{x in box, split constraints} is exact. LP min < 0 at x* -> x* is checked on the real network (a
counterexample); LP infeasible -> empty leaf (dual unbounded; closable); LP min >= 0 -> closable, so the
optimiser failed. Writes results/raw/leaflp_<instance>_<method>_<device>.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from benchmark.betabench.batched_bab import run_batched_bab  # noqa: E402
from benchmark.betabench.crown import compute_interm_bounds  # noqa: E402
from run_bab import instances  # noqa: E402
from run_gpu_bab import MAKE, load  # noqa: E402
from benchmark.betabench.leaf import leaf_lp  # noqa: E402
from tool.batched import BatchedXLevel  # noqa: E402

EXTRA = {  # uncompiled variants usable on CPU
    "bxlevel_best_m10_f32": lambda: BatchedXLevel(iterations=20, margin=1e-5, bundle=10, center="best",
                                                  solve_dtype=torch.float32, name="bxlevel_best_m10_f32"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", required=True)
    ap.add_argument("--method", default="bxlevel_best_m10_f32")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--time-limit", type=float, default=600)
    ap.add_argument("--max-leaves", type=int, default=300)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    pool = {i[0]: i for i in instances("mnist_256x2", "test")}
    name, ns, xl, xu = load(pool[a.instance], ROOT / "benchmark/vnncomp/mnist_fc")
    make = EXTRA.get(a.method) or MAKE[a.method]
    leaves = []
    t0 = time.time()
    st = run_batched_bab(ns, xl, xu, make, time_limit=a.time_limit, device=a.device, name=name, leaf_sink=leaves)
    print(f"BaB: {st['result']} in {st['time']:.1f}s, domains {st['domains']}, open leaves {len(leaves)}", flush=True)
    net64 = ns.to(torch.float64, "cpu")
    xl64, xu64 = xl.double().flatten(), xu.double().flatten()
    rb = compute_interm_bounds(net64, xl64, xu64)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(leaves), size=min(a.max_leaves, len(leaves)), replace=False) if leaves else []
    out, counts = [], {}
    for j in pick:
        sg = leaves[j][0].numpy().astype(np.int64)
        r = leaf_lp(net64, rb, sg, xl64, xu64)
        r.pop("x", None)
        r["n_splits"] = int((sg != 0).sum())
        out.append(r)
        counts[r["kind"]] = counts.get(r["kind"], 0) + 1
    print(f"leaf LPs ({len(pick)} of {len(leaves)}): {counts}; total {time.time() - t0:.0f}s", flush=True)
    neg = [r["real_margin"] for r in out if r["kind"] == "counterexample"]
    if neg:
        print(f"most violating counterexample margin {min(neg):+.5f}")
    p = ROOT / "results/raw" / f"leaflp_{a.instance}_{a.method}_{a.device}.json"
    p.write_text(json.dumps(dict(bab=st, counts=counts, leaves=out), indent=1))
    print("wrote", p)


if __name__ == "__main__":
    main()
