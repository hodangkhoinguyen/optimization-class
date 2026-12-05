"""Frozen-objective optimizer microbenchmarks (README sec. 10A).

Example:
  python scripts/run_micro.py --suite toy --split test --methods all --max-evals 200 --tag main
  python scripts/run_micro.py --suite mnist_256x2 --split test --methods adam_abcrown_mnistfc,polyak_d0.5 --max-evals 50

Each (method, problem) run gets the same frozen problem, the same beta0, the same budget and the same
certification rule (g >= tau + cert_margin, true g only). Results: results/raw/micro_<suite>_<split>_<tag>.jsonl
plus a manifest JSON with environment/commit information.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from benchmark.betabench.harness import Budget, environment_manifest, run_optimizer, write_jsonl  # noqa: E402
from methods import BASELINES, TOOL, build  # noqa: E402

_PROBS = None


def load_problems(suite: str, split: str, beta0: str, variables: str = "beta"):
    if suite == "toy":
        from benchmark.betabench.toy import toy_suite
        ps = toy_suite()
        return [(p, p.init_beta()) for p in ps if split == "all" or p.meta.split == split]
    from benchmark.betabench.suites import load_suite
    return [(p, b0) for p, b0, _ in load_suite(suite, None if split == "all" else split, beta0=beta0,
                                               variables=variables)]


def _init(suite, split, beta0, variables="beta"):
    global _PROBS
    torch.set_num_threads(1)
    _PROBS = load_problems(suite, split, beta0, variables)


def _job(args):
    method, idx, budget, tau, cert_margin, tuned_suite, keep_trace = args
    p, b0 = _PROBS[idx]
    opt = build(method, suite=tuned_suite)
    r = run_optimizer(opt, p, tau=tau, budget=budget, beta0=b0, cert_margin=cert_margin, record_trace=keep_trace)
    r.pop("best_beta", None)
    r.pop("step_events", None)
    r["problem_index"] = idx
    r["depth"] = p.meta.extra.get("depth")
    r["instance"] = p.meta.extra.get("instance", p.meta.name)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="toy")
    ap.add_argument("--split", default="test")
    ap.add_argument("--methods", default="all")
    ap.add_argument("--max-evals", type=int, default=200)
    ap.add_argument("--max-time", type=float, default=math.inf)
    ap.add_argument("--tau", type=float, default=0.0)
    ap.add_argument("--cert-margin", type=float, default=1e-9)
    ap.add_argument("--beta0", default="warm", choices=["warm", "zero"])
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--variables", default="beta", choices=["beta", "alpha_top"],
                    help="alpha_top: optimise beta and the top hidden layer's alpha jointly")
    a = ap.parse_args()
    methods = BASELINES + TOOL if a.methods == "all" else a.methods.split(",")
    probs = load_problems(a.suite, a.split, a.beta0, a.variables)
    tuned_suite = "toy" if a.suite == "toy" else a.suite
    budget = Budget(max_evals=a.max_evals, max_time=a.max_time)
    jobs = [(m, i, budget, a.tau, a.cert_margin, tuned_suite, a.trace) for m in methods for i in range(len(probs))]
    out = ROOT / "results" / "raw" / f"micro_{a.suite}_{a.split}_{a.tag}.jsonl"
    if out.exists():
        out.unlink()
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers, initializer=_init, initargs=(a.suite, a.split, a.beta0, a.variables)) as pool:
        recs = pool.map(_job, jobs, chunksize=4)
    write_jsonl(recs, out)
    manifest = dict(command=" ".join(sys.argv), suite=a.suite, split=a.split, methods=methods, budget=vars(budget),
                    tau=a.tau, cert_margin=a.cert_margin, beta0=a.beta0, variables=a.variables, n_problems=len(probs), workers=a.workers,
                    wall_seconds=time.time() - t0, env=environment_manifest(),
                    upstream=dict(alpha_beta_crown="b58d83ccb32469fc7ae9304fa1d33568ea76b00e",
                                  auto_LiRPA="e3930353a3589f7d10879f1e71223d1eefb57196",
                                  neuralsat="c5097698a32a6dc04d176dcf72b61a931b89cdac"))
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    print(f"wrote {len(recs)} records to {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
