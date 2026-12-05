"""Smoothing: uniform bias bound, gradient correctness, and that only true g certifies."""
import torch

from benchmark.betabench.harness import Budget, run_optimizer
from benchmark.betabench.subdomain import CrownBetaProblem
from benchmark.betabench.toy import toy_suite
from tool.smoothing import SmoothAGD
from helpers import random_feasible_betas, random_subdomain


def _check(p, mu, betas):
    bias = p.smoothing_bias(mu)
    for b in betas:
        g, gm, s = p.smoothed_value_grad(b, mu)
        assert abs(gm - g) <= bias * (1 + 1e-9) + 1e-12
        # finite-difference check of grad g_mu along a random direction
        d = torch.randn(p.dim, dtype=torch.float64)
        h = 1e-6
        _, gp, _ = p.smoothed_value_grad(b + h * d, mu)
        _, gn, _ = p.smoothed_value_grad(b - h * d, mu)
        fd = (gp - gn) / (2 * h)
        assert abs(fd - float(s @ d)) <= 1e-4 * (1 + abs(fd))


def test_toy_smoothing_bias_and_grad():
    for p in toy_suite():
        if not hasattr(p, "smoothed_value_grad"):
            continue
        betas = torch.minimum(random_feasible_betas(p, 5) + 0.05, p.upper)
        _check(p, 0.05 * (1 + abs(p.value(p.init_beta()))), betas)


def test_network_smoothing_bias_and_grad():
    for seed in range(4):
        sd = random_subdomain([3, 8, 1], seed, n_splits=3)
        p = CrownBetaProblem(sd)
        _check(p, 0.05, random_feasible_betas(p, 5, seed) + 0.01)


def test_smoothed_runs_certify_only_on_true_g():
    for p in toy_suite():
        r = run_optimizer(SmoothAGD(rho=0.05), p, budget=Budget(max_evals=100))
        if r["outcome"] == "certified":
            assert r["best_certified_g"] >= 0
        if p.meta.g_star < 0:
            assert r["outcome"] != "certified"
