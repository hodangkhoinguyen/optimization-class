"""Numerical checks of three proposal claims (notes/claims_check.md).

  claim1: "the Polyak-target method reaches a positive bound within a guaranteed number of iterations whenever one exists"
  claim2: "the early-stopping test is sound"
  claim3: "the accelerated method improves the rate from 1/sqrt(k) to 1/k for one-hidden-layer"

  python scripts/check_claims.py claim1 | claim2 | claim3
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from benchmark.betabench.crown import compute_interm_bounds  # noqa: E402
from benchmark.betabench.harness import Budget, run_optimizer  # noqa: E402
from benchmark.betabench.nets import random_net  # noqa: E402
from benchmark.betabench.oracle import relaxation_lp  # noqa: E402
from benchmark.betabench.problem import ProblemMeta  # noqa: E402
from benchmark.betabench.subdomain import CrownBetaProblem, make_subdomain  # noqa: E402
from benchmark.betabench.suites import load_suite  # noqa: E402

OUT = ROOT / "results" / "raw"
_P = None


# ------------------------------------------------------------------------------------------------
# Claim 1: window hitting-time theorem (T1b) on real concave objectives
# ------------------------------------------------------------------------------------------------
def _finite_reachable(suite):
    out = []
    for p, b0, e in load_suite(suite):
        if p.meta.g_star is None or not math.isfinite(p.meta.g_star) or p.meta.beta_star is None:
            continue
        if not p.meta.concave:
            continue
        g0 = p.value(b0)
        bh = p.meta.beta_star.to(torch.float64)
        gh = p.value(bh)  # value actually attained by the reference point beta_hat
        if gh > 1e-6 and g0 <= 0:
            out.append((p, b0, bh, gh))
    return out


def _init1(suite):
    global _P
    torch.set_num_threads(1)
    _P = _finite_reachable(suite)


FRACS = [0.1, 0.5, 1.0, 1.5, 1.9, 2.0, 2.5, 4.0]
CAP = 3000


def _job1(args):
    from tool.polyak import Polyak
    idx, frac = args
    p, b0, bh, gh = _P[idx]
    Dh = gh - 1e-9  # Delta measured from tau_eff = tau + cert_margin
    delta = frac * Dh + 1e-9  # Polyak target 0 + delta = tau_eff + frac * Dh
    R2 = float((b0 - bh).pow(2).sum())
    r = run_optimizer(Polyak(delta=delta, delta_mode="abs"), p, budget=Budget(CAP), beta0=b0, record_trace=True)
    hit = r["first_positive_eval"]
    # G over visited points up to the hit (the proof only uses visited supergradients)
    ks = [e for e in r.get("step_events", [])]
    G2 = max((e["s_norm"] ** 2 for e in ks), default=float("nan"))
    de = delta - 1e-9
    bound = G2 * R2 / (de * (2 * Dh - de)) if frac < 2 else math.inf
    n_bad = hit if hit is not None else None  # iterations with g <= tau before the hit (evals are 0-indexed)
    return dict(idx=idx, name=p.meta.name, frac=frac, Delta=Dh, R2=R2, G2_visited=G2, bound=bound, hit=hit,
                within_cap=hit is not None, violated=(hit is not None and frac < 2 and n_bad > bound + 1e-9) or
                (hit is None and frac < 2 and bound < CAP - 1))


def claim1(suite="mnist_256x2", workers=64, rerender=False):
    probs = _finite_reachable(suite)
    if rerender:
        res = json.loads((OUT / f"claim1_{suite}.json").read_text())
    else:
        jobs = [(i, f) for i in range(len(probs)) for f in FRACS]
        with mp.get_context("spawn").Pool(workers, initializer=_init1, initargs=(suite,)) as pool:
            res = pool.map(_job1, jobs, chunksize=2)
        (OUT / f"claim1_{suite}.json").write_text(json.dumps(res))
    lines = [f"Suite `{suite}`: {len(probs)} concave subdomains with finite g* > 0 (beta_hat = LP dual, Delta = g(beta_hat) - tau).",
             f"Polyak with absolute target tau + frac*Delta, cap {CAP} evaluations.", "",
             "| frac = delta/Delta | hit within cap | median evals to hit | theorem applies | bound violations | median hit/bound |",
             "|---|---|---|---|---|---|"]
    for f in FRACS:
        rs = [r for r in res if r["frac"] == f]
        hits = [r["hit"] + 1 for r in rs if r["hit"] is not None]
        ratio = [r["hit"] / r["bound"] for r in rs if r["hit"] is not None and math.isfinite(r["bound"]) and r["bound"] > 0]
        rat = f"{st.median(ratio):.3g}" if ratio else "-"
        lines.append(f"| {f} | {len(hits)}/{len(rs)} | {st.median(hits) if hits else '-'} | {'yes' if f < 2 else 'no'} | "
                     f"{sum(r['violated'] for r in rs)} | {rat} |")
    md = "\n".join(lines)
    (ROOT / "results" / "tables" / f"claim1_{suite}.md").write_text(md + "\n")
    print(md)


# ------------------------------------------------------------------------------------------------
# Claim 2: soundness of the early-stopping (futility) tests under adversarial targets
# ------------------------------------------------------------------------------------------------
def _certs_along(p, betas, tau, use_guard=True, dtype=torch.float64):
    """Evaluate every certificate at the given points; return list of (method, status, U)."""
    from tool.futility import bundle, region_cut, single_cut
    out = []
    q = p if dtype == torch.float64 else CrownBetaProblem(p.sd, meta=p.meta, dtype=dtype)
    cuts = []
    maj = p.level_set_majorants() if hasattr(p, "level_set_majorants") else []
    for b in betas:
        g, s = q.value_grad(b.to(dtype))
        g, s, bb = float(g), s.to(torch.float64), b.to(torch.float64)
        cuts.append((g, s, bb))
        if use_guard and p.meta.concave is not True:
            continue
        out.append(("single_cut",) + _rs(single_cut(g, s, bb, p.lower, p.upper, tau)))
        if maj:
            out.append(("region_cut",) + _rs(region_cut(g, s, bb, maj, tau)))
    if not (use_guard and p.meta.concave is not True):
        out.append(("bundle",) + _rs(bundle(cuts[-20:], p.lower, p.upper, maj, tau)))
    return out


def _rs(r):
    return (r.status, r.U)


def _deep_problems(n=40):
    out = []
    for depth in (3, 4):
        for seed in range(n):
            net = random_net([3] + [8] * depth + [1], seed=1000 * depth + seed)
            xl, xu = -torch.ones(3, dtype=torch.float64), torch.ones(3, dtype=torch.float64)
            rb = compute_interm_bounds(net, xl, xu)
            deep = [(depth - 1, j) for j in range(8) if rb.lowers[-1][j] < 0 < rb.uppers[-1][j]]
            if not deep:
                continue
            splits = {deep[k]: (1 if k % 2 == 0 else -1) for k in range(min(3, len(deep)))}
            sd = make_subdomain(net, xl, xu, splits, interm="root", alpha="opt_sub", root_bounds=rb)
            p = CrownBetaProblem(sd, meta=ProblemMeta(name=f"deep{depth}_{seed}", family="deep",
                                                     concave=sd.structurally_concave()))
            out.append((p, torch.zeros(p.dim, dtype=torch.float64)))
    return out


def _init2(kind):
    global _P
    torch.set_num_threads(1)
    if kind == "mnist":
        items = load_suite("mnist_256x2", "test")
        rng = np.random.default_rng(0)
        keep = rng.permutation(len(items))[:800]
        _P = [(items[i][0], items[i][1]) for i in sorted(keep)]
    else:
        _P = _deep_problems()


def _job2(args):
    from baselines.optimizers import neuralsat_default
    from tool.polyak import Polyak
    kind, idx = args
    p, b0 = _P[idx]
    CrownBetaProblem.slater_starts, CrownBetaProblem.slater_iters = 1, 25
    rows = []
    for opt in (neuralsat_default(iterations=50, early_stop_patience=None), Polyak(delta=0.5)):
        betas, best = _record_iterates(opt, p, b0)
        # adversarial target: provably reachable (tau' <= g*)
        gs = p.meta.g_star
        if gs is not None and math.isfinite(gs):
            tau_adv = gs - 1e-6 * (1 + abs(gs))
            source = "exact_lp"
        elif gs is not None and gs == math.inf:
            tau_adv = best + 1.0
            source = "unbounded"
        else:
            tau_adv = best - 1e-9
            source = "best_found"
        for dtype in ((torch.float64, torch.float32) if kind == "mnist" else (torch.float64,)):
            for guard in ((True,) if kind == "mnist" else (True, False)):
                for m, status, U in _certs_along(p, betas, tau_adv, use_guard=guard, dtype=dtype):
                    rows.append(dict(kind=kind, name=p.meta.name, opt=opt.name, dtype=str(dtype)[6:], guard=guard,
                                     method=m, status=status, U=U, tau_adv=tau_adv, source=source,
                                     concave=p.meta.concave))
    return rows


def _record_iterates(opt, p, b0, n=50):
    """Run the optimizer for n evaluations (no target stop) and return its iterates and best g."""
    from benchmark.betabench.harness import BudgetExhausted, StopOptimization, Tracker
    betas = []

    class Rec(Tracker):
        def eval(self, beta):
            betas.append(beta.detach().clone())
            return super().eval(beta)

    tr = Rec(p, 0.0, Budget(n), 1e-9, False, False)
    try:
        opt.run(tr, b0.clone())
    except (BudgetExhausted, StopOptimization):
        pass
    return betas[:n], tr.best_g


def claim2(workers=64):
    rows = []
    for kind in ("mnist", "deep"):
        _init2(kind)
        n = len(_P)
        with mp.get_context("spawn").Pool(workers, initializer=_init2, initargs=(kind,)) as pool:
            for rr in pool.imap_unordered(_job2, [(kind, i) for i in range(n)], chunksize=2):
                rows.extend(rr)
    (OUT / "claim2_rows.json").write_text(json.dumps(rows))
    # summary: any 'futile' at an adversarial reachable target is a FALSE futility
    from collections import Counter
    c = Counter()
    for r in rows:
        key = (r["kind"], r["dtype"], "guard" if r["guard"] else "NO guard", r["method"])
        c[key + ("checks",)] += 1
        c[key + ("false_futile",)] += r["status"] == "futile"
    lines = ["Adversarial target tau' <= g* (exact LP g* minus 1e-6 rel. for mnist; best-found value for deep nets);",
             "every 'futile' verdict is therefore a false futility.", "",
             "| problems | dtype | concavity guard | certificate | checks | false futility |", "|---|---|---|---|---|---|"]
    keys = sorted({k[:4] for k in c})
    for k in keys:
        lines.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {c[k + ('checks',)]} | {c[k + ('false_futile',)]} |")
    md = "\n".join(lines)
    (ROOT / "results" / "tables" / "claim2.md").write_text(md + "\n")
    print(md)


def claim2_lp(n=150):
    """LP tolerance: HiGHS LP value vs Gurobi (tight tolerances) and vs g(beta_LP)."""
    import gurobipy  # noqa: F401
    items = load_suite("mnist_256x2", "test")
    rng = np.random.default_rng(1)
    diffs, gaps = [], []
    for i in rng.permutation(len(items))[:n]:
        p, b0, e = items[i]
        lp = relaxation_lp(p.sd)
        if lp["value"] is None or not math.isfinite(lp["value"]):
            continue
        gb = p.value(lp["beta"]) if lp["beta"] is not None else None
        gaps.append(lp["value"] - gb if gb is not None else float("nan"))
        diffs.append(_gurobi_lp(p.sd) - lp["value"])
    out = dict(n=len(diffs), max_abs_highs_vs_gurobi=max(abs(d) for d in diffs),
               max_lp_minus_g_at_dual=max(gaps), min_lp_minus_g_at_dual=min(gaps))
    (ROOT / "results" / "tables" / "claim2_lp.json").write_text(json.dumps(out, indent=1))
    print(out)


def _gurobi_lp(sd):
    """Same LP as relaxation_lp(sides='needed') solved by Gurobi with 1e-9 tolerances."""
    import gurobipy as gp
    from benchmark.betabench.crown import _relax_params
    from benchmark.betabench.oracle import _fixed_coeff_signs
    m = gp.Model()
    m.setParam("OutputFlag", 0)
    for prm in ("FeasibilityTol", "OptimalityTol"):
        m.setParam(prm, 1e-9)
    x = m.addMVar(sd.x_l.shape[0], lb=sd.x_l.numpy(), ub=sd.x_u.numpy())
    fixed = _fixed_coeff_signs(sd, sd.deepest_split_layer())
    h = x
    for i in range(sd.net.num_hidden):
        W, b = sd.net.weights[i].numpy(), sd.net.biases[i].numpy()
        l, u, sg = sd.bounds.lowers[i], sd.bounds.uppers[i], sd.signs[i]
        act, ina, unst, s_up = (t.numpy() for t in _relax_params(l, u, sg))
        al = sd.alphas[i].numpy()
        z = m.addMVar(W.shape[0], lb=-gp.GRB.INFINITY)
        m.addConstr(z == W @ h + b)
        hn = m.addMVar(W.shape[0], lb=-gp.GRB.INFINITY)
        for j in range(W.shape[0]):
            if act[j]:
                m.addConstr(hn[j] == z[j])
            elif ina[j]:
                m.addConstr(hn[j] == 0)
            else:
                lo_, up_ = True, True
                if i in fixed:
                    lo_, up_ = bool(fixed[i][j]), not bool(fixed[i][j])
                if lo_:
                    m.addConstr(hn[j] >= al[j] * z[j])
                if up_:
                    m.addConstr(hn[j] <= s_up[j] * (z[j] - l[j].item()))
            if sg[j] != 0:
                m.addConstr(float(sg[j]) * z[j] >= 0)
        h = hn
    m.setObjective(sd.net.weights[-1][0].numpy() @ h + float(sd.net.biases[-1][0]), gp.GRB.MINIMIZE)
    m.optimize()
    return float(m.ObjVal)


# ------------------------------------------------------------------------------------------------
# Claim 3: rates on one-hidden-layer objectives with known optimum
# ------------------------------------------------------------------------------------------------
def onelayer_problems(n=48, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    k = 0
    while len(out) < n and k < 20 * n:
        k += 1
        n0, h = [(10, 32), (50, 64), (100, 128)][k % 3]
        net = random_net([n0, h, 1], seed=5000 + k)
        x0 = torch.rand(n0, generator=g, dtype=torch.float64)
        eps = 0.05 + 0.3 * float(torch.rand(1, generator=g))
        xl, xu = x0 - eps, x0 + eps
        rb = compute_interm_bounds(net, xl, xu)
        unst = [j for j in range(h) if rb.lowers[0][j] < 0 < rb.uppers[0][j]]
        if len(unst) < 4:
            continue
        perm = torch.randperm(len(unst), generator=g)[: int(torch.randint(3, min(12, len(unst)) + 1, (1,), generator=g))]
        splits = {(0, unst[int(i)]): (1 if float(torch.rand(1, generator=g)) > 0.5 else -1) for i in perm}
        sd = make_subdomain(net, xl, xu, splits, interm="root", alpha="opt_root", root_bounds=rb)
        lp = relaxation_lp(sd)
        if lp["value"] is None or not math.isfinite(lp["value"]) or lp["beta"] is None:
            continue
        p = CrownBetaProblem(sd, meta=ProblemMeta(name=f"onelayer_{k}", family="onelayer", g_star=lp["value"],
                                                  beta_star=lp["beta"], concave=True))
        b0 = torch.zeros(p.dim, dtype=torch.float64)
        g0 = p.value(b0)
        gstar = p.value(lp["beta"])
        if gstar - g0 < 1e-3:
            continue
        p.meta.g_star = gstar
        out.append(p)
    return out


def _tseng(p, K, mu, L, b0):
    """Theory version of T3: x-sequence of the accelerated method, true g evaluated at x_k (not via tracker)."""
    x = z = b0.clone()
    best = -math.inf
    for k in range(K):
        a = 2.0 / (k + 2)
        y = (1 - a) * x + a * z
        _, _, grad = p.smoothed_value_grad(y, mu)
        z = p.project(z + grad / (a * L))
        x = (1 - a) * x + a * z
        best = max(best, p.value(x))
    return best


KS = [10, 30, 100, 300, 1000]


def _init3():
    global _P
    torch.set_num_threads(1)
    _P = onelayer_problems()


def _job3(idx):
    from baselines.optimizers import ProjectedSubgradient, neuralsat_default
    from tool.polyak import Polyak
    p = _P[idx]
    b0 = torch.zeros(p.dim, dtype=torch.float64)
    gs = p.meta.g_star
    R = float((b0 - p.meta.beta_star).norm())
    sd = p.sd
    xr = (sd.x_u - sd.x_l) / 2
    D = float(xr.sum()) / 2  # Huber bias: 0 <= g_mu - g <= mu * D
    Pn = float(torch.linalg.matrix_norm(sd.net.weights[0][sd.signs[0] != 0], 2))
    rows = []
    for K in KS:
        # theory smoothing for horizon K
        mu = math.sqrt(2 * float(xr.max())) * Pn * R / ((K + 1) * math.sqrt(D))
        L = p.smoothness_constant(mu)
        best = _tseng(p, K, mu, L, b0)
        bound = 2 * math.sqrt(2 * float(xr.max()) * D) * Pn * R / (K + 1)
        rows.append(dict(idx=idx, K=K, method="smooth_agd_theory", gap=gs - best, bound=bound))
        best_gd = _smooth_gd(p, K, mu, L, b0)
        rows.append(dict(idx=idx, K=K, method="smooth_gd_same_mu", gap=gs - best_gd))
    # anytime methods: one run of length max(KS), read best-so-far at each K
    for name, opt in [("subgrad_oracle_c", ProjectedSubgradient(c=max(R, 1e-6), name="sg")),
                      ("polyak_oracle_target", Polyak(delta=gs, delta_mode="abs", name="po")),
                      ("polyak_d1", Polyak(delta=1.0)),
                      ("adam_neuralsat_uncapped", neuralsat_default(iterations=None, early_stop_patience=None))]:
        r = run_optimizer(opt, p, tau=0.0, budget=Budget(max(KS)), beta0=b0, stop_on_cert=False, record_trace=True)
        tr = r["trace"]
        for K in KS:
            best = max(t[2] for t in tr[:K])
            rows.append(dict(idx=idx, K=K, method=name, gap=gs - best))
    return rows


def _smooth_gd(p, K, mu, L, b0):
    x = b0.clone()
    best = -math.inf
    for _ in range(K):
        _, _, grad = p.smoothed_value_grad(x, mu)
        x = p.project(x + grad / L)
        best = max(best, p.value(x))
    return best


def claim3(workers=48):
    _init3()
    n = len(_P)
    with mp.get_context("spawn").Pool(workers, initializer=_init3) as pool:
        rows = [r for rr in pool.map(_job3, range(n)) for r in rr]
    (OUT / "claim3_rows.json").write_text(json.dumps(rows))
    methods = sorted({r["method"] for r in rows})
    lines = [f"{n} one-hidden-layer subdomains (inputs 10/50/100, hidden 32/64/128, 3-12 splits), exact g* by LP.",
             "Median relative gap (g* - best g up to K) / (g* - g(0)); slope = least-squares log-log slope over K.", "",
             "| method | " + " | ".join(f"K={K}" for K in KS) + " | slope |", "|---|" + "---|" * (len(KS) + 1)]
    for m in methods:
        meds = []
        for K in KS:
            vals = []
            for r in rows:
                if r["method"] == m and r["K"] == K:
                    p0 = _P[r["idx"]]
                    gap0 = p0.meta.g_star - p0.value(torch.zeros(p0.dim, dtype=torch.float64))
                    vals.append(max(r["gap"], 0.0) / gap0)
            meds.append(st.median(vals))
        xs = np.log(KS)
        ys = np.log(np.maximum(meds, 1e-16))
        slope = float(np.polyfit(xs, ys, 1)[0])
        lines.append(f"| {m} | " + " | ".join(f"{v:.2e}" for v in meds) + f" | {slope:.2f} |")
    viol = [r for r in rows if r["method"] == "smooth_agd_theory" and r["gap"] > r["bound"] * (1 + 1e-9) + 1e-12]
    lines.append("")
    lines.append(f"T3 explicit bound g* - g(x_K) <= 2 sqrt(2 max(x_r) D) ||P|| R/(K+1): "
                 f"{len(viol)} violations out of {sum(r['method'] == 'smooth_agd_theory' for r in rows)} (problem, K) pairs; "
                 f"median gap/bound = {st.median([r['gap'] / r['bound'] for r in rows if r['method'] == 'smooth_agd_theory']):.3g}")
    md = "\n".join(lines)
    (ROOT / "results" / "tables" / "claim3.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    which = sys.argv[1]
    t0 = time.time()
    {"claim1": claim1, "claim2": claim2, "claim2_lp": claim2_lp, "claim3": claim3}[which]()
    print(f"[{which}] {time.time() - t0:.0f}s")
