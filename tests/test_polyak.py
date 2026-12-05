"""Projected Polyak: feasibility, hitting-time bound (Thm 1), and behaviour on unreachable targets."""
import math

import torch

from benchmark.betabench.harness import Budget, run_optimizer
from benchmark.betabench.toy import AffineMinusL1, MinAffine, toy_suite
from tool.polyak import Polyak


def test_iterates_feasible_and_never_certify_unreachable():
    for p in toy_suite():
        for opt in (Polyak(delta=0.0), Polyak(delta=0.5), Polyak(delta=0.5, lam=1.5)):
            r = run_optimizer(opt, p, budget=Budget(max_evals=150))
            assert r["feasibility_violations"] == 0
            if p.meta.g_star < 0:
                assert r["outcome"] != "certified", p.meta.name


def test_hitting_time_bound_min_affine():
    """Thm 1: with target t = tau + delta <= g*, #iterations with g < tau <= G^2 ||beta0 - beta_hat||^2 / delta^2,
    where beta_hat is any point with g(beta_hat) >= t (we use the LP maximiser, g(beta_hat) = g* >= t)."""
    rng = torch.Generator().manual_seed(0)
    checked = 0
    for k in range(30):
        A = torch.randn(8, 5, generator=rng, dtype=torch.float64)
        A[0] = -A[0].abs() - 0.1
        b = torch.randn(8, generator=rng, dtype=torch.float64)
        gs, bstar = MinAffine(A, b).solve_lp()
        g0 = MinAffine(A, b).value(torch.zeros(5, dtype=torch.float64))
        if not math.isfinite(gs) or gs - g0 < 1e-6:
            continue
        b = b - (gs + g0) / 2  # shift so that g* = -g0 = (g* - g0)/2 > 0
        p = MinAffine(A, b)
        gs, bstar = p.solve_lp()
        delta_abs = 0.5 * gs  # target tau + delta = gs/2 <= g*
        G = float(A.norm(dim=1).max())
        R2 = float((bstar - p.init_beta()).pow(2).sum())
        bound = G * G * R2 / delta_abs ** 2
        r = run_optimizer(Polyak(delta=delta_abs, delta_mode="abs"), p, budget=Budget(max_evals=int(bound) + 50))
        assert r["outcome"] == "certified"
        assert r["first_positive_eval"] <= bound + 1e-9, (r["first_positive_eval"], bound)
        checked += 1
    assert checked >= 5


def test_pure_target_zero_can_stall_below_zero():
    """README caveat: with t = tau = 0 exactly, Polyak approaches 0 from below; on m - |beta - b| with
    m > 0 it reaches 0 in one step but never strictly crosses (eta*s lands exactly on g = 0)."""
    p = AffineMinusL1(1.0, None, [[1.0]], [-2.0])  # g = 1 - |beta - 2|, g(0) = -1
    r = run_optimizer(Polyak(delta=0.0), p, budget=Budget(max_evals=50))
    assert r["outcome"] != "certified"
    assert abs(r["best_certified_g"]) < 1e-12
    r = run_optimizer(Polyak(delta=0.1), p, budget=Budget(max_evals=50))
    assert r["outcome"] == "certified"


def test_target_window_is_tight():
    """T1b: Polyak with target tau + delta hits g > tau for every delta in (0, 2 g*) (here g* = m), and the
    window is tight: on g = m - |beta - b| with delta >= 2m the iterates oscillate at b -/+ (delta - m) with
    g = 2m - delta <= 0 forever."""
    m, b = 0.5, 3.0
    p = AffineMinusL1(m, None, [[1.0]], [-b])
    for frac in (0.1, 0.5, 1.0, 1.5, 1.9):
        r = run_optimizer(Polyak(delta=frac * m, delta_mode="abs"), p, budget=Budget(max_evals=500))
        assert r["outcome"] == "certified", frac
    for frac in (2.0, 2.5, 4.0):
        r = run_optimizer(Polyak(delta=frac * m, delta_mode="abs"), p, budget=Budget(max_evals=500))
        assert r["outcome"] != "certified", frac
        assert r["best_certified_g"] <= 2 * m - frac * m + 1e-12


def test_restart_schedule_hits_when_fixed_target_fails():
    """T1c: halving targets with growing phases reach g > 0 even when the initial margin is outside the window."""
    from tool.polyak import PolyakRestart
    m, b = 0.5, 3.0
    p = AffineMinusL1(m, None, [[1.0]], [-b])
    # g(0) = m - b = -2.5; delta0 = 1.0 * 2.5 = 5 m  (outside the window (0, 2m))
    r = run_optimizer(Polyak(delta=1.0), p, budget=Budget(max_evals=500))
    assert r["outcome"] != "certified"
    for mode in ("theory", "best"):
        r = run_optimizer(PolyakRestart(delta0=1.0, N0=2, restart_from=mode), p, budget=Budget(max_evals=500))
        assert r["outcome"] == "certified", mode


def test_level_method_keeps_polyak_bound_and_certifies_futility():
    """T4: multi-cut projection never does worse than the Polyak hitting-time bound; empty level sets give
    certified futility only when g* < tau."""
    from tool.level import TargetLevel
    rng = torch.Generator().manual_seed(1)
    checked = 0
    for k in range(25):
        A = torch.randn(8, 5, generator=rng, dtype=torch.float64)
        A[0] = -A[0].abs() - 0.1
        b = torch.randn(8, generator=rng, dtype=torch.float64)
        gs, _ = MinAffine(A, b).solve_lp()
        g0 = MinAffine(A, b).value(torch.zeros(5, dtype=torch.float64))
        if not math.isfinite(gs) or gs - g0 < 1e-6:
            continue
        for shift, reach in ((-(gs + g0) / 2, True), (-gs - 0.3 * (gs - g0), False)):
            p = MinAffine(A, b + shift)
            p.meta.concave = True
            gs2, bstar = p.solve_lp()
            r = run_optimizer(TargetLevel(delta=0.5 * gs2 / max(abs(p.value(p.init_beta())), 1e-12) if reach else 1.0),
                              p, budget=Budget(max_evals=400))
            if reach:
                delta_abs = 0.5 * gs2
                G = float(A.norm(dim=1).max())
                bound = G * G * float(bstar.pow(2).sum()) / delta_abs ** 2
                assert r["outcome"] == "certified" and r["first_positive_eval"] <= bound + 1e-9
            else:
                assert r["outcome"] != "certified"
                if r["stop_reason"] == "futile":
                    assert gs2 < 0
            checked += 1
    assert checked >= 10
