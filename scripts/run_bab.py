"""End-to-end comparison on our mini-BaB (Stage 4-lite; NOT alpha-beta-CROWN): only the beta optimizer changes.

  python scripts/run_bab.py --methods adam_abcrown_mnistfc,adam_neuralsat_default+single_cut --max-domains 400
  python scripts/run_bab.py --methods adam_abcrown_mnistfc_joint@alpha_all,xlevel_d1_m3@alpha_top ...
A method may carry "@beta" (default; alphas frozen at the root), "@alpha_top" or "@alpha_all" (alphas re-optimised
per subdomain, inherited from the parent, as in abcrown).
Instances: mnist_fc 256x2 (property, target label) pairs of the suite's *test* split. Writes
results/raw/bab_<tag>.jsonl.
"""
import argparse
import csv
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from benchmark.betabench.bab import run_bab  # noqa: E402
from benchmark.betabench.harness import Budget, environment_manifest  # noqa: E402
from benchmark.betabench.nets import load_onnx_fc, margin_spec, parse_vnnlib_robustness  # noqa: E402
from methods import build  # noqa: E402


def instances(suite="mnist_256x2", split="test"):
    blob = torch.load(ROOT / "benchmark" / "suites" / f"{suite}.pt", weights_only=False)
    names = sorted({e["instance"] for e in blob["entries"] if e["split"] == split})
    out = []
    for n in names:  # e.g. mnist256x2_prop_1_0.03_y5
        net_tag, rest = n.split("_", 1)
        prop, y = rest.rsplit("_y", 1)
        out.append((n, f"onnx/mnist-net_{net_tag[5:]}.onnx", f"vnnlib/{prop}.vnnlib", int(y)))
    return out


def job(args):
    method, (name, onnx_p, vnn, j), max_domains, time_limit, per_domain, interm = args
    opt_name, variables = (method.split("@") + ["beta"])[:2]  # "xlevel_d1_m3@alpha_top"
    torch.set_num_threads(1)
    base = ROOT / "benchmark/vnncomp/mnist_fc"
    net = load_onnx_fc(base / onnx_p)
    xl, xu, pairs = parse_vnnlib_robustness(base / vnn)
    t = [a for a, b in pairs if b == j][0]
    ns = net.with_spec(margin_spec(10, t, j))
    st = run_bab(ns, xl, xu, lambda: build(opt_name, suite="mnist_256x2"), per_domain=Budget(per_domain),
                 max_domains=max_domains, time_limit=time_limit, name=name, interm=interm, variables=variables)
    st["method"] = method
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", required=True)
    ap.add_argument("--max-domains", type=int, default=400)
    ap.add_argument("--time-limit", type=float, default=120)
    ap.add_argument("--per-domain", type=int, default=20)
    ap.add_argument("--interm", default="recompute")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--suite", default="mnist_256x2", help="instances = (property, label) pairs of this suite")
    ap.add_argument("--split", default="test")
    ap.add_argument("--only-unsolved-from", default=None,
                    help="restrict to instances that no method verified in this earlier bab_*.jsonl")
    a = ap.parse_args()
    insts = instances(a.suite, a.split)
    if a.only_unsolved_from:
        prev = [json.loads(l) for l in open(a.only_unsolved_from)]
        solved = {r["instance"] for r in prev if r["result"] == "verified"}
        insts = [i for i in insts if i[0] not in solved]
    # instance-major order: all methods of one instance run side by side, so machine load is shared fairly
    jobs = [(m, i, a.max_domains, a.time_limit, a.per_domain, a.interm) for i in insts for m in a.methods.split(",")]
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers) as pool:
        res = pool.map(job, jobs, chunksize=1)
    out = ROOT / "results" / "raw" / f"bab_{a.tag}.jsonl"
    with open(out, "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    (out.with_suffix(".manifest.json")).write_text(json.dumps(dict(command=" ".join(sys.argv), env=environment_manifest(),
                                                                 n_instances=len(insts), wall=time.time() - t0), indent=1))
    # summary
    import statistics as stt
    by = {}
    for r in res:
        by.setdefault(r["method"], []).append(r)
    ref = None
    print(f"{'method':42s} verified  timeout  sum_domains  sum_time  sum_opt_time  futile_stops")
    for m, rs in by.items():
        print(f"{m:42s} {sum(r['result'] == 'verified' for r in rs):8d} {sum(r['result'] != 'verified' for r in rs):8d} "
              f"{sum(r['domains'] for r in rs):12d} {sum(r['time'] for r in rs):9.1f} {sum(r['opt_time'] for r in rs):13.1f} "
              f"{sum(r['futile_stops'] for r in rs):12d}")
    print(f"wrote {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
