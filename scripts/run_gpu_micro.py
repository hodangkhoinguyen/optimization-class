"""Batched optimisers on a whole suite split at once (GPU or CPU), as a BaB verifier would run one batch.

  python scripts/run_gpu_micro.py --suite mnist_256x2 --split test --device cuda --dtype float32
Writes results/raw/gpu_micro_<suite>_<split>_<device>_<dtype>_<tag>.json and prints a per-stratum table.
"""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.betabench.batched import stack_subdomains  # noqa: E402
from benchmark.betabench.suites import load_suite  # noqa: E402
from tool.batched import K_PROJ_BUCKETS_WIDE, BatchedAdam, BatchedXLevel  # noqa: E402

METHODS = {
    "badam_neuralsat": lambda a: BatchedAdam(lr=0.1, iterations=a.iters, patience=10, name="badam_neuralsat"),
    "badam_abcrown_mnistfc": lambda a: BatchedAdam(lr=0.03, iterations=a.iters, patience=10,
                                                   name="badam_abcrown_mnistfc"),
    "bxlevel": lambda a: BatchedXLevel(iterations=a.iters, margin=a.fut_margin, name="bxlevel"),
    "bxlevel_compiled": lambda a: BatchedXLevel(iterations=a.iters, margin=a.fut_margin, compiled=True,
                                                name="bxlevel_compiled"),
    "bxlevel_best_m10_compiled": lambda a: BatchedXLevel(iterations=a.iters, margin=a.fut_margin, compiled=True,
                                                         bundle=10, center="best", name="bxlevel_best_m10_compiled"),
    "bxlevel_m10_compiled": lambda a: BatchedXLevel(iterations=a.iters, margin=a.fut_margin, compiled=True,
                                                    bundle=10, name="bxlevel_m10_compiled"),
    "bxlevel_assume": lambda a: BatchedXLevel(iterations=a.iters, margin=a.fut_margin, assume_concave=True,
                                              name="bxlevel_assume"),
    # run 6: float32 cut model / projection, compiled bound + supergradient (eval_compiled)
    "bxlevel_best_m10": lambda a: BatchedXLevel(iterations=a.iters, margin=a.fut_margin, bundle=10, center="best",
                                                name="bxlevel_best_m10"),
    "bxlevel_best_m10_f32": lambda a: BatchedXLevel(iterations=a.iters, margin=1e-5, bundle=10, center="best",
                                                    solve_dtype=torch.float32, name="bxlevel_best_m10_f32"),
    "badam_abcrown_mnistfc_cg": lambda a: BatchedAdam(lr=0.03, iterations=a.iters, patience=10, eval_compiled=True,
                                                      name="badam_abcrown_mnistfc_cg"),
    "bxlevel_best_m10_cg": lambda a: BatchedXLevel(iterations=a.iters, margin=a.fut_margin, compiled=True, bundle=10,
                                                   center="best", eval_compiled=True, name="bxlevel_best_m10_cg"),
    "bxlevel_best_m10_f32_cg": lambda a: BatchedXLevel(iterations=a.iters, margin=1e-5, compiled=True, bundle=10,
                                                       center="best", eval_compiled=True, solve_dtype=torch.float32,
                                                       name="bxlevel_best_m10_f32_cg"),
    "bxlevel_best_m10_f32_lines": lambda a: BatchedXLevel(iterations=a.iters, margin=1e-5, bundle=10, center="best",
                                                          solve_dtype=torch.float32, model_max="lines",
                                                          name="bxlevel_best_m10_f32_lines"),
    "bxlevel_best_m10_f32_lines_cg": lambda a: BatchedXLevel(iterations=a.iters, margin=1e-5, compiled=True,
                                                             bundle=10, center="best", eval_compiled=True,
                                                             solve_dtype=torch.float32, model_max="lines",
                                                             proj_buckets=K_PROJ_BUCKETS_WIDE,
                                                             name="bxlevel_best_m10_f32_lines_cg"),
}


def dense_beta(p, b0):
    full = p.unflatten(b0.to(torch.float64))
    return torch.cat([t[0] for t in full])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="mnist_256x2")
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--methods", default="badam_neuralsat,badam_abcrown_mnistfc,bxlevel")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    dt = getattr(torch, a.dtype)
    a.fut_margin = 1e-5 if dt == torch.float32 else 1e-9
    cert_margin = 1e-9
    items = load_suite(a.suite, None if a.split == "all" else a.split)
    batch = stack_subdomains([p.sd for p, _, _ in items]).to(dt, a.device)
    beta0 = torch.stack([dense_beta(p, b0) for p, b0, _ in items]).to(a.device, dt)
    status = [p.meta.status(0.0, g0=p.value(b0)) for p, b0, _ in items]
    concave = torch.tensor([bool(p.meta.concave) for p, _, _ in items])
    out = dict(args={k: v for k, v in vars(a).items()}, n=len(items), status=status, runs={})
    print(f"{a.suite}/{a.split}: {len(items)} subdomains, {a.device} {a.dtype}, concave {int(concave.sum())}")
    print(f"{'method':24s} {'stratum':12s} {'n':>5s} {'closed':>7s} {'futile':>7s} {'evals/sd':>9s}")
    for name in a.methods.split(","):
        times = []
        for rep in range(a.repeats):  # first repeat includes warm-up / allocation
            opt = METHODS[name](a)
            kw = dict(concave=concave) if isinstance(opt, BatchedXLevel) else {}
            r = opt.run(batch, beta0, tau=0.0, cert_margin=cert_margin, **kw)
            times.append(r["seconds"])
        rows = defaultdict(lambda: [0, 0, 0, 0])
        for i, st in enumerate(status):
            for key in (st, "ALL"):
                rows[key][0] += 1
                rows[key][1] += int(r["closed"][i])
                rows[key][2] += int(r["futile"][i])
                rows[key][3] += int(r["evals"][i])
        wrong = sum(int(r["futile"][i]) for i, st in enumerate(status) if st in ("reachable", "unbounded", "trivial"))
        for key in ["ALL", "reachable", "unbounded", "unreachable", "trivial"]:
            if key in rows:
                n, c, f, e = rows[key]
                print(f"{name:24s} {key:12s} {n:5d} {c / n:7.3f} {f:7d} {e / n:9.2f}")
        print(f"{name:24s} time {min(times[1:] or times):.3f}s (repeats {['%.3f' % x for x in times]}), "
              f"subdomain-evals {r['subdomain_evals']}, FALSE futile {wrong}")
        out["runs"][name] = dict(seconds=times, closed=r["closed"].tolist(), futile=r["futile"].tolist(),
                                 evals=r["evals"].tolist(), best_g=r["best_g"].tolist(), wrong_futile=wrong)
    f = ROOT / "results" / "raw" / f"gpu_micro_{a.suite}_{a.split}_{a.device}_{a.dtype}_{a.tag}.json"
    f.write_text(json.dumps(out))
    print("wrote", f)


if __name__ == "__main__":
    main()
