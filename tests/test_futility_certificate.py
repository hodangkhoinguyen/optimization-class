"""Certified futility: zero false-futility, U >= g along trajectories, and an 'unknown' example."""
import math

import torch

from benchmark.betabench.harness import Budget, run_optimizer
from benchmark.betabench.subdomain import CrownBetaProblem
from benchmark.betabench.oracle import relaxation_lp
from benchmark.betabench.toy import AffineMinusL1, toy_suite
from tool.futility import FutilityMonitor, bundle, region_cut, single_cut
from tool.polyak import Polyak
from helpers import random_feasible_betas, random_subdomain


def test_single_cut_infinite_on_unbounded_domain():
    p = AffineMinusL1(-1.0, None, [[1.0]], [-2.0])  # g = -1 - |beta - 2|, g* = -1 < 0
    b = p.init_beta()
    g, s = p.value_grad(b)  # s = +1 > 0 at beta = 0
    r = single_cut(g, s, b, p.lower, p.upper)
    assert r.status == "unknown" and math.isinf(r.U)
    # with the proved region from the affine majorant g <= m + |b| - |beta| it becomes finite
    maj = p.level_set_majorant()
    assert maj is not None
    r2 = region_cut(g, s, b, [maj])
    assert r2.status == "futile" and math.isfinite(r2.U) and r2.U >= -1.0 - 1e-12
    # U_region bounds g only on the proved region {beta <= 1}; the maximiser beta* = 2 lies outside it
    assert r2.U_region < -1.0


def test_zero_false_futility_on_toys():
    for p in toy_suite():
        for m in ("single_cut", "region_cut", "bundle"):
            r = run_optimizer(Polyak(delta=0.5, futility=FutilityMonitor(m, every=1)), p, budget=Budget(max_evals=100))
            fut = [e for e in r["events"] if e.get("kind") == "futility"]
            for e in fut:
                assert e["U"] >= r["best_certified_g"] - 1e-9  # U upper-bounds every evaluated g
                if p.meta.g_star is not None:
                    if math.isinf(p.meta.g_star):
                        assert math.isinf(e["U"]) and e["status"] == "unknown"
                    else:
                        assert e["U"] >= p.meta.g_star - 1e-7 * (1 + abs(p.meta.g_star)), (p.meta.name, m, e)
            if r["stop_reason"] == "futile":
                assert p.meta.g_star < 0, (p.meta.name, m)


def test_network_certificates_upper_bound_g_star():
    hits = 0
    for seed in range(12):
        for sizes in ([3, 8, 1], [3, 6, 6, 1]):
            sd = random_subdomain(sizes, seed, n_splits=3)
            if sd is None:
                continue
            p = CrownBetaProblem(sd)
            p.meta.concave = sd.structurally_concave()
            lp = relaxation_lp(sd)
            if lp["value"] is None or not math.isfinite(lp["value"]):
                continue
            gstar = lp["value"]  # exact (structurally concave)
            maj = p.level_set_majorants()
            for b in random_feasible_betas(p, 5, seed):
                g, s = p.value_grad(b)
                for tau in (gstar - 0.1, gstar + 0.1, 0.0):
                    for r in (region_cut(g, s, b, maj, tau), single_cut(g, s, b, p.lower, p.upper, tau)):
                        assert r.U >= gstar - 1e-7 * (1 + abs(gstar))
                        if r.status == "futile":
                            assert gstar < tau
                            hits += 1
    assert hits > 0
