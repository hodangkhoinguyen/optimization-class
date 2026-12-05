"""Summarize microbenchmark JSONL into markdown tables (results/tables/).

Per method and per g*-stratum (reachable / unreachable / borderline / unknown):
  n, certified fraction, median evals-to-first-certificate (certified runs), mean evals with censoring at
  the budget (all reachable runs), median time-to-certificate, total evals/time spent, futility stops,
  false-futility count (futile stop while g* >= tau: must be 0), mean optimality gap g* - best g.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return [json.loads(l) for l in open(path)]


def _f(x, nd=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    if isinstance(x, float):
        return f"{x:.{nd}g}"
    return str(x)


def summarize(recs, budget=None):
    rows = defaultdict(list)
    for r in recs:
        rows[(r["optimizer"], r["status"])].append(r)
        rows[(r["optimizer"], "ALL")].append(r)
    table = []
    for (m, s), rs in sorted(rows.items()):
        cert = [r for r in rs if r["outcome"] == "certified"]
        ev = [r["first_positive_eval"] + 1 for r in cert]
        tt = [r["first_positive_time_seconds"] for r in cert]
        bud = budget or max(r["num_objective_evals"] for r in rs)
        cens = [(r["first_positive_eval"] + 1) if r["outcome"] == "certified" else bud for r in rs]
        fut = [r for r in rs if r.get("stop_reason") == "futile"]
        false_fut = [r for r in fut if r.get("g_star") is not None and r["g_star"] >= r["tau"]]
        gaps = [r["g_star"] - r["best_certified_g"] for r in rs if r.get("g_star") is not None
                and isinstance(r["g_star"], (int, float)) and math.isfinite(r["g_star"])
                and isinstance(r["best_certified_g"], (int, float)) and math.isfinite(r["best_certified_g"])]
        rel = [(r["g_star"] - r["best_certified_g"]) / max(abs(r["g_star"] - r["initial_g"]), 1e-12) for r in rs
               if isinstance(r.get("g_star"), (int, float)) and math.isfinite(r["g_star"])
               and isinstance(r["initial_g"], (int, float)) and math.isfinite(r["initial_g"])
               and isinstance(r["best_certified_g"], (int, float)) and math.isfinite(r["best_certified_g"])]
        table.append(dict(method=m, stratum=s, n=len(rs), cert=len(cert) / len(rs),
                          med_evals=st.median(ev) if ev else None, cens_mean_evals=st.mean(cens),
                          med_time_ms=1e3 * st.median(tt) if tt else None,
                          tot_evals=sum(r["num_objective_evals"] for r in rs),
                          mean_spent=st.mean(r["num_objective_evals"] for r in rs),
                          tot_time_s=sum(r["time_seconds"] for r in rs), futile=len(fut), false_futile=len(false_fut),
                          rel_gap=st.median(rel) if rel else None))
    return table


def to_markdown(table, strata=("ALL", "reachable", "unbounded", "borderline", "unreachable", "trivial", "unknown")):
    hdr = ("| method | stratum | n | cert. frac | median evals→cert | mean evals (censored) | median ms→cert | "
           "mean evals spent | total s | futile stops | FALSE futile | median rel. gap |")
    lines = [hdr, "|" + "---|" * 12]
    for s in strata:
        for r in table:
            if r["stratum"] != s:
                continue
            lines.append(f"| {r['method']} | {s} | {r['n']} | {r['cert']:.2f} | {_f(r['med_evals'])} | "
                         f"{_f(r['cens_mean_evals'])} | {_f(r['med_time_ms'])} | {_f(r['mean_spent'])} | "
                         f"{r['tot_time_s']:.2f} | {r['futile']} | {r['false_futile']} | {_f(r['rel_gap'])} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    recs = load(a.jsonl)
    man = Path(a.jsonl).with_suffix(".manifest.json")
    budget = json.loads(man.read_text())["budget"]["max_evals"] if man.exists() else None
    md = to_markdown(summarize(recs, budget))
    out = Path(a.out) if a.out else ROOT / "results" / "tables" / (Path(a.jsonl).stem + ".md")
    out.write_text(f"Source: `{a.jsonl}`\n\n" + md + "\n")
    print(md)


if __name__ == "__main__":
    main()
