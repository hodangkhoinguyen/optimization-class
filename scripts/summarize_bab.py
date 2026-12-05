"""Paired per-instance summary of mini-BaB runs: solved counts, geometric-mean time/domain ratios on
mutually verified instances vs a reference method, and per-domain optimizer cost."""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

path, ref = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "adam_abcrown_mnistfc")
recs = [json.loads(l) for l in open(path)]
by = defaultdict(dict)
for r in recs:
    by[r["method"]][r["instance"]] = r
R = by[ref]
lines = [f"Reference: `{ref}`; ratios < 1 mean faster/fewer than reference (geometric mean over instances verified by both).", "",
         "| method | verified | timeout/unknown | both verified | gmean time ratio | gmean domains ratio | opt-time share | ms opt per domain | futile stops |",
         "|---|---|---|---|---|---|---|---|---|"]
for m, d in by.items():
    both = [i for i in d if d[i]["result"] == "verified" and R.get(i, {}).get("result") == "verified"]
    tr = math.exp(sum(math.log(d[i]["time"] / R[i]["time"]) for i in both) / len(both)) if both else float("nan")
    dr = math.exp(sum(math.log(max(d[i]["domains"], 1) / max(R[i]["domains"], 1)) for i in both) / len(both)) if both else float("nan")
    ver = sum(r["result"] == "verified" for r in d.values())
    share = sum(r["opt_time"] for r in d.values()) / sum(r["time"] for r in d.values())
    per = 1e3 * sum(r["opt_time"] for r in d.values()) / max(sum(r["domains"] for r in d.values()), 1)
    lines.append(f"| {m} | {ver} | {len(d) - ver} | {len(both)} | {tr:.3f} | {dr:.3f} | {share:.2f} | {per:.1f} | "
                 f"{sum(r['futile_stops'] for r in d.values())} |")
md = "\n".join(lines)
Path("results/tables", Path(path).stem + ".md").write_text(f"Source: `{path}`\n\n" + md + "\n")
print(md)
