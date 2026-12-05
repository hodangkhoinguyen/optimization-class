"""Joint (all alpha, beta) Adam vs the concave (top alpha, beta) block on frozen subdomains.

For each sampled subdomain:
  fixed      max_beta g with alpha frozen at the suite's alpha (exact fixed-alpha LP, stored in the suite)
  top_lp     max over (top-layer alpha, beta) with lower-layer alphas frozen (exact LP; concave block)
  all_lp     triangle LP: upper bound on g over all alpha in [0,1] and beta >= 0
  adam_K     best g of Adam on (all alpha, beta), abcrown BaB style (separate lr for alpha and beta,
             decay 0.98, start at the suite's alpha and the warm-start beta), K iterations
  block      alternating maximisation: exact top block (by LP duals is not available, so long Adam on the
             concave block) then alpha of the lower layers by Adam, repeated

  python scripts/alpha_compare.py mnist_256x2 --n 300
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

from benchmark.betabench.crown import backward_bound  # noqa: E402
from benchmark.betabench.oracle import relaxation_lp  # noqa: E402
from benchmark.betabench.suites import load_suite  # noqa: E402

RAW = ROOT / "results" / "raw"
TAB = ROOT / "results" / "tables"
_P = None


def _init(suite, split):
    global _P
    torch.set_num_threads(1)
    _P = load_suite(suite, split)


def joint_adam(p, b0, iters, lr_alpha, lr_beta, decay=0.98, free_layers=None, alphas0=None):
    """Projected Adam on (alphas of free_layers, beta); returns (best g, best alphas, best beta)."""
    sd = p.sd
    L = sd.net.num_hidden
    free_layers = range(L) if free_layers is None else free_layers
    al = [a.clone() for a in (alphas0 or sd.alphas)]
    vars_a = [al[i].clone().requires_grad_(True) for i in free_layers]
    beta = b0.clone().requires_grad_(True)
    groups = [{"params": [beta], "lr": lr_beta}]
    if vars_a:
        groups.append({"params": vars_a, "lr": lr_alpha})
    opt = torch.optim.Adam(groups)
    sch = torch.optim.lr_scheduler.ExponentialLR(opt, decay)
    best, best_state = -math.inf, None
    for _ in range(iters):
        cur = list(al)
        for k, i in enumerate(free_layers):
            cur[i] = vars_a[k]
        g = backward_bound(sd.net.weights, sd.net.biases, sd.bounds.lowers, sd.bounds.uppers, cur, sd.signs,
                           sd.x_l, sd.x_u, betas=p.unflatten(beta))[0, 0]
        if float(g) > best:
            best = float(g)
            best_state = ([c.detach().clone() for c in cur], beta.detach().clone())
        opt.zero_grad()
        (-g).backward()
        opt.step()
        sch.step()
        with torch.no_grad():
            beta.clamp_(min=0)
            for v in vars_a:
                v.clamp_(0, 1)
    return best, best_state


def _job(i):
    p, b0, e = _P[i]
    sd = p.sd
    L = sd.net.num_hidden
    t0 = time.perf_counter()
    r = dict(name=e["name"], split=e["split"], fixed=e.get("lp_value"))
    tl = relaxation_lp(sd, free_alpha_layers=(L - 1,))
    al = relaxation_lp(sd, free_alpha_layers=tuple(range(L)))
    r.update(top_lp=tl["value"], top_exact=bool(tl["exact"]), all_lp=al["value"])
    r["adam20_abcrown"] = joint_adam(p, b0, 20, 0.01, 0.03)[0]       # abcrown mnist_fc BaB settings
    r["adam20_neuralsat"] = joint_adam(p, b0, 20, 0.1, 0.1)[0]       # NeuralSAT settings
    r["adam20_beta_only"] = joint_adam(p, b0, 20, 0.0, 0.1, free_layers=[])[0]
    r["adam20_top+beta"] = joint_adam(p, b0, 20, 0.1, 0.1, free_layers=[L - 1])[0]
    r["adam500_all"] = joint_adam(p, b0, 500, 0.1, 0.1, decay=0.995)[0]
    # alternating: concave top block (long Adam), then lower-layer alphas, 3 rounds
    alphas, beta, best = None, b0, -math.inf
    for _ in range(3):
        g1, (alphas, beta) = joint_adam(p, beta, 300, 0.1, 0.1, decay=0.99, free_layers=[L - 1], alphas0=alphas)
        g2, (alphas, beta) = joint_adam(p, beta, 300, 0.1, 0.0, decay=0.99, free_layers=list(range(L - 1)),
                                        alphas0=alphas)
        best = max(best, g1, g2)
    r["block3"] = best
    r["seconds"] = time.perf_counter() - t0
    return r


def _cls(v):
    if v is None:
        return "fail"
    if math.isinf(v):
        return "inf"
    return "pos" if v >= 1e-9 else "neg"


def render(suite, rows):
    keys = ["fixed", "adam20_beta_only", "adam20_abcrown", "adam20_neuralsat", "adam20_top+beta", "top_lp",
            "adam500_all", "block3", "all_lp"]
    desc = {"fixed": "alpha frozen, beta exact (fixed-alpha LP)",
            "adam20_beta_only": "Adam on beta only, 20 its (lr 0.1)",
            "adam20_abcrown": "Adam on all alpha + beta, 20 its (abcrown mnist_fc: lr_a 0.01, lr_b 0.03)",
            "adam20_neuralsat": "Adam on all alpha + beta, 20 its (NeuralSAT: lr 0.1 / 0.1)",
            "adam20_top+beta": "Adam on top alpha + beta, 20 its (lr 0.1)",
            "top_lp": "top alpha + beta, exact optimum (LP)",
            "adam500_all": "Adam on all alpha + beta, 500 its",
            "block3": "alternating: top block then lower alphas, 3 rounds x 2 x 300 its",
            "all_lp": "upper bound over all alpha + beta (triangle LP)"}
    n = len(rows)
    lines = [f"# Alpha optimisation on `{suite}` ({n} sampled subdomains)", "",
             "Share of subdomains where the bound is closable (>= 1e-9 or relaxation infeasible), and the mean",
             "bound over subdomains where every column is finite.", "",
             "| bound | closable | mean (finite rows) |", "|---|---|---|"]
    fin = [r for r in rows if all(r[k] is not None and math.isfinite(r[k]) for k in keys)]
    for k in keys:
        c = sum(_cls(r[k]) in ("pos", "inf") for r in rows)
        m = sum(r[k] for r in fin) / max(len(fin), 1)
        lines.append(f"| {desc[k]} | {c}/{n} ({c / n:.3f}) | {m:+.4f} |")
    neg = [r for r in rows if _cls(r["fixed"]) == "neg"]
    lines += ["", f"Among the {len(neg)} subdomains with fixed-alpha `g* < 0`:"]
    for k in keys[1:]:
        c = sum(_cls(r[k]) in ("pos", "inf") for r in neg)
        lines.append(f"- {desc[k]}: {c} closable ({c / max(len(neg), 1):.3f})")
    viol = sum(1 for r in rows for k in ("adam20_top+beta",)
               if r["top_exact"] and r["top_lp"] is not None and r[k] > r["top_lp"] + 1e-7 * (1 + abs(r[k])))
    lines += ["", f"- Sanity: Adam on the top block above the exact top LP: {viol} (must be 0).",
              f"- Exact top LP (structurally concave): {sum(r['top_exact'] for r in rows)}/{n}.", ""]
    (TAB / f"alpha_compare_{suite}.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("suite")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--render", action="store_true")
    a = ap.parse_args()
    out = RAW / f"alpha_compare_{a.suite}_{a.split}.jsonl"
    if a.render:
        render(a.suite, [json.loads(x) for x in open(out)])
        sys.exit()
    N = len(load_suite(a.suite, a.split))
    step = max(1, N // a.n)
    idx = list(range(0, N, step))[: a.n]
    rows = []
    with mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(a.suite, a.split)) as pool, \
            open(out, "w") as f:
        for r in pool.imap_unordered(_job, idx):
            rows.append(r)
            f.write(json.dumps(r) + "\n")
            f.flush()
    render(a.suite, rows)
