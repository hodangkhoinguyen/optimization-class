"""g(beta) is a sound lower bound: below the exact MILP minimum over F and below sampled points of F;
and below the fixed-alpha relaxation LP (Prop. 2) for every depth."""
import math

import pytest
import torch

from benchmark.betabench.oracle import relaxation_lp, true_min_milp
from benchmark.betabench.subdomain import CrownBetaProblem
from helpers import random_feasible_betas, random_subdomain

CASES = [([2, 4, 1], s) for s in range(4)] + [([3, 8, 1], s) for s in range(4)] + \
        [([3, 6, 6, 1], s) for s in range(4)] + [([3, 5, 5, 5, 1], s) for s in range(4)]


@pytest.mark.parametrize("sizes,seed", CASES)
def test_bound_below_true_min_and_lp(sizes, seed):
    sd = random_subdomain(sizes, seed, n_splits=3)
    if sd is None:
        pytest.skip("no unstable neurons")
    p = CrownBetaProblem(sd)
    mi = true_min_milp(sd)
    lp = relaxation_lp(sd)
    betas = random_feasible_betas(p, 30, seed)
    for b in betas:
        g = p.value(b)
        if mi["value"] is not None and math.isfinite(mi["value"]):
            assert g <= mi["value"] + 1e-7, (g, mi)
        if lp["value"] is not None:
            assert g <= lp["value"] + 1e-6 * (1 + abs(lp["value"])), (g, lp["value"])
    # sampled points of F
    x = sd.x_l + (sd.x_u - sd.x_l) * torch.rand(20000, sd.x_l.shape[0], dtype=torch.float64)
    f, slack = sd.true_margins(x)
    feas = (slack >= 0).all(1)
    if feas.any():
        gmax = max(p.value(b) for b in betas)
        assert gmax <= float(f[feas].min()) + 1e-9


@pytest.mark.parametrize("sizes,seed", CASES)
def test_lp_exact_when_structurally_concave(sizes, seed):
    sd = random_subdomain(sizes, seed, n_splits=3)
    if sd is None or not sd.structurally_concave():
        pytest.skip("not structurally concave")
    p = CrownBetaProblem(sd)
    lp = relaxation_lp(sd)
    if lp["value"] is None or not math.isfinite(lp["value"]):
        pytest.skip("infeasible relaxation (g unbounded)")
    g_at_dual = p.value(lp["beta"])
    assert abs(g_at_dual - lp["value"]) <= 1e-6 * (1 + abs(lp["value"]))


def test_piece_modes_agree_in_value():
    sd = random_subdomain([3, 6, 6, 1], 1, n_splits=4)
    p1, p2 = CrownBetaProblem(sd, piece="select"), CrownBetaProblem(sd, piece="clamp")
    for b in random_feasible_betas(p1, 20):
        assert abs(p1.value(b) - p2.value(b)) < 1e-10
