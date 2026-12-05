"""Run-3 cheap level method: exact half-space projection, sound pair certificate, Polyak hitting bound."""
import math

import numpy as np
import torch

from benchmark.betabench.harness import Budget, run_optimizer
from benchmark.betabench.toy import MinAffine, toy_suite
from tool.fastlevel import FastLevel, pair_certificate, project_halfspaces
from tool.futility import bundle


def _osqp_project(b, S, c):
    import osqp
    import scipy.sparse as sp
    n = b.shape[0]
    pr = osqp.OSQP()
    pr.setup(sp.eye(n, format="csc"), -b, sp.csc_matrix(S), c, np.full(len(c), np.inf), verbose=False,
             eps_abs=1e-12, eps_rel=1e-12, polish=True, max_iter=100000)
    return pr.solve().x


def test_projection_matches_osqp():
    rng = np.random.default_rng(0)
    for _ in range(300):
        n, m = int(rng.integers(2, 20)), int(rng.integers(1, 8))
        m = min(m, n)
        S = rng.normal(size=(m, n))
        b = rng.normal(size=n)
        c = S @ b + rng.normal(size=m)  # some cuts violated, some not
        x = project_halfspaces(b, S, c)
        assert np.all(S @ x >= c - 1e-8)
        y = _osqp_project(b, S, c)
        assert np.linalg.norm(x - y) <= 1e-6 * (1 + np.linalg.norm(y)), (n, m, np.linalg.norm(x - y))


def test_pair_certificate_sound_and_weaker_than_lp():
    rng = np.random.default_rng(1)
    for _ in range(300):
        n, m = int(rng.integers(1, 8)), int(rng.integers(1, 6))
        A = rng.normal(size=(6, n)); bb = rng.normal(size=6)
        A[0] = -np.abs(A[0]) - 0.05
        p = MinAffine(A, bb)
        gs, _ = p.solve_lp()
        cuts, S, a = [], [], []
        for _ in range(m):
            beta = torch.as_tensor(rng.uniform(0, 3, size=n))
            g, s = p.value_grad(beta)
            cuts.append((g, s, beta)); S.append(s.numpy()); a.append(g - float(s @ beta))
        U = pair_certificate(np.stack(S), np.array(a))
        U_lp = bundle(cuts, p.lower, p.upper, (), -math.inf).U
        assert U >= gs - 1e-9
        if math.isfinite(U):
            assert U >= U_lp - 1e-7


def test_fastlevel_hitting_bound_and_no_false_futility():
    rng = torch.Generator().manual_seed(2)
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
            g0b = p.value(p.init_beta())
            if reach:
                delta_abs = 0.5 * gs2
                G = float(A.norm(dim=1).max())
                bound = G * G * float(bstar.pow(2).sum()) / delta_abs ** 2
                if bound > 20000:
                    continue
                r = run_optimizer(FastLevel(delta=delta_abs / abs(g0b), stall=None), p, budget=Budget(int(bound) + 50))
                assert r["outcome"] == "certified" and r["first_positive_eval"] <= bound + 1e-9
            else:
                r = run_optimizer(FastLevel(), p, budget=Budget(400))
                assert r["outcome"] != "certified"
            checked += 1
    assert checked >= 10
    for p in toy_suite():
        r = run_optimizer(FastLevel(), p, budget=Budget(200))
        if r["stop_reason"] == "futile":
            assert p.meta.g_star < 0, p.meta.name
        if r["outcome"] == "certified":
            assert p.meta.g_star >= 0


def test_exact_box_projection_matches_osqp_when_accepted():
    """project_box_halfspaces: whenever it reports 'ok' and the cuts hold, it equals the OSQP projection."""
    from tool.fastlevel import project_box_halfspaces
    from tool.level import _project_qp
    rng = np.random.default_rng(3)
    accepted = 0
    for _ in range(400):
        n, m = int(rng.integers(2, 28)), int(rng.integers(1, 11))
        S = rng.normal(size=(m, n))
        b = np.abs(rng.normal(size=n)) * (rng.uniform(size=n) < 0.6)
        c = S @ b + rng.normal(size=m) * 2
        lo, hi = np.zeros(n), np.full(n, np.inf)
        x, st = project_box_halfspaces(b, S, c, lo, hi)
        y, ok = _project_qp(b, S, c, lo, hi)
        if st == "ok" and np.all(S @ x >= c - 1e-9 * (1 + np.abs(c))):
            assert ok
            assert np.linalg.norm(x - y) <= 1e-5 * (1 + np.linalg.norm(y))
            accepted += 1
    assert accepted > 250


def test_exact_fast_level_no_false_futility_on_toys():
    from tool.fastlevel import ExactFastLevel
    for p in toy_suite():
        r = run_optimizer(ExactFastLevel(stall=None), p, budget=Budget(200))
        if r["stop_reason"] == "futile":
            assert p.meta.g_star < 0, p.meta.name
        if r["outcome"] == "certified":
            assert p.meta.g_star >= 0
