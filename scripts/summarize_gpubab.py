"""Summarise results/raw/gpubab_<tag>.jsonl: per method verified count, time, domains, evaluations, and the
geometric-mean time ratio against a reference method on instances both verified.

  python scripts/summarize_gpubab.py results/raw/gpubab_gpu_e2e_v3.jsonl --ref badam_neuralsat
"""
import argparse
import collections
import json
import math
import statistics as st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--ref", default="badam_neuralsat")
    ap.add_argument("--min-ref-time", type=float, default=1.0, help="ratio only over instances where ref took >= this")
    a = ap.parse_args()
    R = [json.loads(l) for l in open(a.jsonl)]
    by = collections.defaultdict(dict)
    for r in R:
        by[r["instance"]][r["method"]] = r
    methods = list(dict.fromkeys(r["method"] for r in R))
    full = [i for i, d in by.items() if all(m in d for m in methods)]
    print(f"{len(full)} instances with all of {methods}\n")
    print("| method | verified | falsified | sum time (s) | domains | subdomain evals | futile stops | "
          f"median open (unsolved) | gmean time / {a.ref} (both verified, ref >= {a.min_ref_time:g}s) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for m in methods:
        rs = [by[i][m] for i in full]
        ver = sum(r["result"] == "verified" for r in rs)
        fal = sum(r["result"] == "falsified" for r in rs)
        uns = [r["open"] for r in rs if r["result"] not in ("verified", "falsified")]
        both = [i for i in full if by[i][m]["result"] == "verified" and by[i][a.ref]["result"] == "verified"
                and by[i][a.ref]["time"] >= a.min_ref_time]
        g = math.exp(st.mean([math.log(by[i][m]["time"] / by[i][a.ref]["time"]) for i in both])) if both else float("nan")
        print(f"| {m} | {ver}/{len(rs)} | {fal} | {sum(r['time'] for r in rs):.0f} | {sum(r['domains'] for r in rs)} | "
              f"{sum(r['subdomain_evals'] for r in rs)} | {sum(r['futile_stops'] for r in rs)} | "
              f"{st.median(uns) if uns else 0:.0f} | {g:.2f} (n={len(both)}) |")
    only = collections.Counter()
    for i in full:
        ver = {m for m in methods if by[i][m]["result"] == "verified"}
        if 0 < len(ver) < len(methods):
            only[tuple(sorted(ver))] += 1
    if only:
        print("\nInstances verified by a strict subset of methods:")
        for k, v in only.items():
            print(f"- {', '.join(k)}: {v}")


if __name__ == "__main__":
    main()
