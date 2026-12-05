"""Grid-search tuning on the *val* split only (README fairness checklist).

Criterion: maximise the number of val problems certified within the budget, tie-break by the mean
censored evaluations-to-certificate. Writes results/tables/tuned_<suite>_<key>.json and a cost report.
  python scripts/tune.py --suite toy --max-evals 200
"""
from __future__ import annotations

import argparse
import itertools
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

from baselines.optimizers import AdamBeta, ProjectedSubgradient  # noqa: E402
from benchmark.betabench.harness import Budget, run_optimizer  # noqa: E402
from run_micro import load_problems  # noqa: E402
from tool.polyak import Polyak  # noqa: E402

GRIDS = {
    "adam": (AdamBeta, [dict(lr=lr, lr_decay=d) for lr, d in itertools.product(
        [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0], [0.9, 0.98, 1.0])]),
    "subgrad": (ProjectedSubgradient, [dict(c=c, normalize=nz) for c, nz in itertools.product(
        [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0], [True])]),
    "polyak": (Polyak, [dict(delta=d, lam=l) for d, l in itertools.product(
        [0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0], [0.5, 1.0, 1.5, 1.9])]),
    "polyak_cfm": (Polyak, [dict(delta=d, lam=l, deflect=1.5) for d, l in itertools.product(
        [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0], [0.5, 1.0, 1.5, 1.9])]),
}
_PROBS = None


def _init(suite, beta0):
    global _PROBS
    torch.set_num_threads(1)
    _PROBS = load_problems(suite, "val", beta0)


def _job(args):
    key, cfg, idx, budget = args
    cls = GRIDS[key][0]
    p, b0 = _PROBS[idx]
    r = run_optimizer(cls(**cfg), p, budget=budget, beta0=b0, record_trace=False)
    return key, json.dumps(cfg), r["outcome"] == "certified", (r["first_positive_eval"] + 1) if r["outcome"] == "certified" else budget.max_evals, r["time_seconds"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="toy")
    ap.add_argument("--max-evals", type=int, default=200)
    ap.add_argument("--beta0", default="warm")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--keys", default="adam,subgrad,polyak,polyak_cfm")
    a = ap.parse_args()
    probs = load_problems(a.suite, "val", a.beta0)
    budget = Budget(max_evals=a.max_evals)
    keys = a.keys.split(",")
    jobs = [(k, cfg, i, budget) for k in keys for cfg in GRIDS[k][1] for i in range(len(probs))]
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers, initializer=_init, initargs=(a.suite, a.beta0)) as pool:
        res = pool.map(_job, jobs, chunksize=8)
    report = {}
    for k in keys:
        agg = {}
        for kk, cfg, ok, ev, t in res:
            if kk != k:
                continue
            c = agg.setdefault(cfg, [0, 0.0, 0.0, 0])
            c[0] += ok; c[1] += ev; c[2] += t; c[3] += 1
        best = max(agg.items(), key=lambda kv: (kv[1][0], -kv[1][1]))
        cfg = json.loads(best[0])
        (ROOT / "results" / "tables" / f"tuned_{a.suite}_{k}.json").write_text(json.dumps(cfg))
        report[k] = dict(best=cfg, certified=best[1][0], n_val=len(probs), mean_censored_evals=best[1][1] / best[1][3],
                         grid_size=len(agg), search_runs=sum(v[3] for v in agg.values()),
                         search_evals=sum(v[1] for v in agg.values()), search_cpu_seconds=sum(v[2] for v in agg.values()),
                         all={c: dict(certified=v[0], mean_evals=v[1] / v[3]) for c, v in agg.items()})
        print(k, report[k]["best"], f"cert {best[1][0]}/{len(probs)}", f"evals {best[1][1] / best[1][3]:.1f}")
    (ROOT / "results" / "tables" / f"tuning_report_{a.suite}.json").write_text(json.dumps(report, indent=1))
    print(f"tuning wall {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
