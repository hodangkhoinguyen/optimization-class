"""How much does freezing alpha cost, and is g concave in (alpha, beta)?

  lp SUITE          triangle LPs (alpha free on the top hidden layer / on all layers) vs the fixed-alpha
                    optimum stored in the suite. Every alpha line is implied by the triangle, so these LP
                    values upper-bound g(alpha, beta) over the freed alphas and all beta >= 0.
  concavity SUITE   midpoint test of g in (alpha_free, beta) for three variable sets:
                    beta only, (alpha of the top hidden layer, beta), (all alpha, beta).

  python scripts/alpha_headroom.py lp mnist_256x2 [--workers 32] [--limit N]
  python scripts/alpha_headroom.py concavity tiny [--pairs 20]
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.betabench.crown import backward_bound  # noqa: E402
from benchmark.betabench.oracle import relaxation_lp  # noqa: E402
from benchmark.betabench.subdomain import Subdomain  # noqa: E402

RAW = ROOT / "results" / "raw"
TAB = ROOT / "results" / "tables"
_E = None


def _load(suite):
    blob = torch.load(ROOT / "benchmark" / "suites" / f"{suite}.pt", weights_only=False)
    out = []
    for e in blob["entries"]:
        W, b = blob["nets"][e["sd"]["net_key"]]
        out.append((e, Subdomain.from_state_dict({**e["sd"], "W": W, "b": b}).to(torch.float64, "cpu")))
    return out


def _init(suite):
    global _E
    torch.set_num_threads(1)
    _E = _load(suite)


def _cls(v, tau=0.0):
    if v is None:
        return "fail"
    if math.isinf(v):
        return "inf"
    return "pos" if v >= tau + 1e-9 else "neg"


# ------------------------------------------------------------------------------------------------
# LP headroom
# ------------------------------------------------------------------------------------------------
def _job_lp(i):
    e, sd = _E[i]
    L = sd.net.num_hidden
    t = relaxation_lp(sd, free_alpha_layers=(L - 1,))
    a = relaxation_lp(sd, free_alpha_layers=tuple(range(L)))
    return dict(name=e["name"], instance=e["instance"], split=e["split"], depth=e.get("depth"), L=L,
                fixed=e.get("lp_value"), fixed_exact=bool(e.get("lp_exact")), top=t["value"], top_exact=bool(t["exact"]),
                all=a["value"],
                t_top=t["time"], t_all=a["time"])


def cmd_lp(args):
    entries = _load(args.suite)
    idx = list(range(len(entries)))[: args.limit] if args.limit else list(range(len(entries)))
    rows = []
    t0 = time.time()
    raw = RAW / f"alpha_headroom_{args.suite}.jsonl"
    with mp.get_context("spawn").Pool(args.workers, initializer=_init, initargs=(args.suite,)) as pool, \
            open(raw, "w") as f:
        for k, r in enumerate(pool.imap_unordered(_job_lp, idx, chunksize=4)):
            rows.append(r)
            f.write(json.dumps(r) + "\n")
            if (k + 1) % 500 == 0:
                print(f"{k + 1}/{len(idx)} {time.time() - t0:.0f}s", flush=True)
    render_lp(args.suite, rows)


def render_lp(suite, rows):
    lines = [f"# Alpha headroom on `{suite}` ({len(rows)} subdomains)", "",
             "Columns: class of the best bound with alpha frozen at the suite's alpha (exact fixed-alpha LP),",
             "with alpha of the top hidden layer free, and with all alphas free (triangle LPs; upper bounds on",
             "g over the freed alphas, any depth). pos = closable (>= 1e-9), neg = cannot reach 0, inf = relaxation",
             "infeasible.", ""]
    for split in ("all", "val", "test"):
        rs = [r for r in rows if split == "all" or r["split"] == split]
        if not rs:
            continue
        lines += [f"## split = {split} (n = {len(rs)})", "", "| fixed alpha | top alpha free | all alpha free | count | share |",
                  "|---|---|---|---|---|"]
        c = Counter((_cls(r["fixed"]), _cls(r["top"]), _cls(r["all"])) for r in rs)
        for key, n in sorted(c.items(), key=lambda kv: -kv[1]):
            lines.append(f"| {key[0]} | {key[1]} | {key[2]} | {n} | {n / len(rs):.3f} |")
        neg = [r for r in rs if _cls(r["fixed"]) == "neg"]
        if neg:
            ft = sum(_cls(r["top"]) != "neg" for r in neg)
            fa = sum(_cls(r["all"]) != "neg" for r in neg)
            gt = sorted(r["top"] - r["fixed"] for r in neg if _cls(r["top"]) == "neg")
            ga = sorted(r["all"] - r["fixed"] for r in neg if _cls(r["all"]) == "neg")
            med = lambda v: v[len(v) // 2] if v else float("nan")  # noqa: E731
            lines += ["", f"- fixed-alpha `g* < 0`: {len(neg)}. Closable with top-layer alpha free: {ft} "
                          f"({ft / len(neg):.3f}); with all alpha free: {fa} ({fa / len(neg):.3f}).",
                      f"- Median gain of the LP bound on those that stay negative: top {med(gt):.4f}, all {med(ga):.4f}.",
                      ""]
        tt = sorted(r["t_top"] for r in rs)
        lines += [f"- LP time median {tt[len(tt) // 2]:.2f}s (top-free).", ""]
    (TAB / f"alpha_headroom_{suite}.md").write_text("\n".join(lines))
    print("\n".join(lines))
    if all("top_exact" in r for r in rows):  # g* sidecar for load_suite(variables="alpha_top")
        side = {r["name"]: [r["top"], r["top_exact"]] for r in rows}
        (ROOT / "benchmark" / "suites" / f"{suite}.alpha_top.json").write_text(json.dumps(side))


# ------------------------------------------------------------------------------------------------
# Midpoint concavity in (alpha, beta)
# ------------------------------------------------------------------------------------------------
def _g(sd, alphas, betas):
    return float(backward_bound(sd.net.weights, sd.net.biases, sd.bounds.lowers, sd.bounds.uppers, alphas,
                                sd.signs, sd.x_l, sd.x_u, betas=betas)[0, 0])


def _job_conc(arg):
    i, pairs, seed = arg
    e, sd = _E[i]
    gen = torch.Generator().manual_seed(seed)
    L = sd.net.num_hidden
    modes = {"beta": (), "top_alpha+beta": (L - 1,), "all_alpha+beta": tuple(range(L))}
    out = dict(name=e["name"], L=L, concave_beta=bool(e.get("concave")))
    for mode, free in modes.items():
        worst, viol = 0.0, 0
        for _ in range(pairs):
            pts = []
            for _ in range(2):
                s = 10 ** float(torch.empty(1).uniform_(-1, 1, generator=gen))
                al = [torch.rand(a.shape, generator=gen, dtype=a.dtype) if k in free else a.clone()
                      for k, a in enumerate(sd.alphas)]
                be = [(torch.distributions.Exponential(1.0).sample(sg.shape) * s).to(sg.device, torch.float64)
                      [None] * (sg != 0) for sg in sd.signs]
                pts.append((al, be))
            (a1, b1), (a2, b2) = pts
            am = [(x + y) / 2 for x, y in zip(a1, a2)]
            bm = [(x + y) / 2 for x, y in zip(b1, b2)]
            g1, g2, gm = _g(sd, a1, b1), _g(sd, a2, b2), _g(sd, am, bm)
            gap = (g1 + g2) / 2 - gm  # > 0 means a concavity violation
            tol = 1e-9 * (1 + abs(g1) + abs(g2))
            if gap > tol:
                viol += 1
                worst = max(worst, gap / (1 + abs(g1) + abs(g2)))
        out[mode] = dict(viol=viol, worst_rel=worst)
    return out


def cmd_concavity(args):
    entries = _load(args.suite)
    idx = list(range(len(entries)))[: args.limit] if args.limit else list(range(len(entries)))
    rows = []
    with mp.get_context("spawn").Pool(args.workers, initializer=_init, initargs=(args.suite,)) as pool:
        for r in pool.imap_unordered(_job_conc, [(i, args.pairs, 1000 + i) for i in idx], chunksize=4):
            rows.append(r)
    with open(RAW / f"alpha_concavity_{args.suite}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    lines = [f"# Midpoint concavity of g in (alpha, beta) on `{args.suite}`", "",
             f"{args.pairs} random pairs per subdomain; alpha ~ U[0,1] on freed layers, beta ~ Exp * 10^U(-1,1).",
             "A violation is `(g(a)+g(b))/2 - g((a+b)/2) > 1e-9 (1+|g(a)|+|g(b)|)`; worst is relative to the same scale.",
             "", "| hidden layers | variables | subdomains | subdomains with a violation | violating pairs | worst rel. |",
             "|---|---|---|---|---|---|"]
    for L in sorted({r["L"] for r in rows}):
        rs = [r for r in rows if r["L"] == L]
        for mode in ("beta", "top_alpha+beta", "all_alpha+beta"):
            nd = sum(r[mode]["viol"] > 0 for r in rs)
            npair = sum(r[mode]["viol"] for r in rs)
            w = max(r[mode]["worst_rel"] for r in rs)
            lines.append(f"| {L} | {mode} | {len(rs)} | {nd} | {npair}/{len(rs) * args.pairs} | {w:.2e} |")
    (TAB / f"alpha_concavity_{args.suite}.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["lp", "concavity", "render"])
    ap.add_argument("suite")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pairs", type=int, default=20)
    a = ap.parse_args()
    if a.cmd == "lp":
        cmd_lp(a)
    elif a.cmd == "concavity":
        cmd_concavity(a)
    else:
        render_lp(a.suite, [json.loads(x) for x in open(RAW / f"alpha_headroom_{a.suite}.jsonl")])
