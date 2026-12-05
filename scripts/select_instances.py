"""Select (property, label) pairs of a VNN-COMP benchmark whose root alpha-CROWN bound (our mini-verifier:
plain CROWN intermediate bounds, alpha optimised for the final spec) lies in [lo, hi).

  python scripts/select_instances.py --benchmark oval21 --net base_kw --lo -3 --hi 0 --out benchmark/instances/oval21_base.json
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.betabench.crown import alpha_interm_bounds, backward_bound, compute_interm_bounds, optimize_alpha  # noqa: E402
from benchmark.betabench.nets import load_onnx_dense, margin_spec, parse_vnnlib_robustness  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="oval21")
    ap.add_argument("--net", default="")
    ap.add_argument("--lo", type=float, default=-3.0)
    ap.add_argument("--hi", type=float, default=0.0)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out", required=True)
    ap.add_argument("--net-exact", action="store_true", help="--net must equal the onnx stem")
    ap.add_argument("--name-net", action="store_true", help="prefix instance names with the onnx stem")
    ap.add_argument("--interm", default="crown", choices=["crown", "alpha"],
                    help="root intermediate bounds; 'alpha' matches run_gpu_bab.py --interm alpha (run 9b)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    base = ROOT / "benchmark/vnncomp" / a.benchmark
    rows = list(csv.reader(open(base / "instances.csv")))
    out, cache = [], {}
    for onnx_p, vnn, _ in rows:
        if a.net not in onnx_p or (a.net_exact and Path(onnx_p).stem != a.net):
            continue
        if onnx_p not in cache:
            cache[onnx_p] = load_onnx_dense(base / onnx_p)
        net = cache[onnx_p]
        xl, xu, pairs = parse_vnnlib_robustness(base / vnn)
        t0 = time.time()
        if a.interm == "alpha":  # as batched_bab: float64, alpha-refined intermediate bounds
            net, xl, xu = net.to(torch.float64, "cpu"), xl.to(torch.float64), xu.to(torch.float64)
            rb = alpha_interm_bounds(net, xl, xu, iters=30)
        else:
            rb = compute_interm_bounds(net, xl, xu)
        for t, j in pairs:
            ns = net.with_spec(margin_spec(10, t, j).to(net.weights[0].dtype))
            zs = [torch.zeros(n, dtype=torch.long) for n in ns.hidden_sizes]
            al = optimize_alpha(ns, xl, xu, rb, zs, iters=30)
            lb = float(backward_bound(ns.weights, ns.biases, rb.lowers, rb.uppers, al, zs, xl, xu)[0, 0])
            keep = a.lo <= lb < a.hi
            print(f"{Path(vnn).stem} y{j} root={lb:.3f} {'keep' if keep else ''} ({time.time() - t0:.0f}s)", flush=True)
            if keep:
                out.append(dict(name=(f"{Path(onnx_p).stem}_" if a.name_net else "") + f"{Path(vnn).stem}_y{j}", onnx=onnx_p, vnnlib=vnn, t=t, j=j, root_lb=lb,
                                benchmark=a.benchmark, interm=a.interm))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"kept {len(out)} pairs -> {a.out}")


if __name__ == "__main__":
    main()
