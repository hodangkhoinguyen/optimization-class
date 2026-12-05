"""Concavity and supergradient validity (README sec. 4 obligatory tests)."""
import pytest
import torch

from benchmark.betabench.crown import FCNet, compute_interm_bounds
from benchmark.betabench.subdomain import CrownBetaProblem, make_subdomain
from benchmark.betabench.toy import toy_suite
from helpers import random_feasible_betas, random_subdomain

TOL = 1e-9


def _check_concave_and_supergrad(p, betas, tol=TOL):
    worst_conc, worst_sg = 0.0, 0.0
    vals = [p.value_grad(b) for b in betas]
    for i in range(len(betas) - 1):
        u, v = betas[i], betas[i + 1]
        gu, su = vals[i]
        gv, _ = vals[i + 1]
        for t in (0.25, 0.5, 0.75):
            gt = p.value(t * u + (1 - t) * v)
            worst_conc = max(worst_conc, t * gu + (1 - t) * gv - gt)
        worst_sg = max(worst_sg, gv - (gu + float(su @ (v - u))))
    return worst_conc, worst_sg


def test_toys_concave_and_supergradients_valid():
    for p in toy_suite():
        betas = random_feasible_betas(p, 12, seed=3)
        if not torch.isfinite(p.upper).all():
            pass
        betas = torch.minimum(betas, p.upper)
        c, s = _check_concave_and_supergrad(p, betas, tol=1e-9)
        scale = 1 + abs(p.value(betas[0]))
        assert c <= 1e-9 * scale and s <= 1e-9 * scale, (p.meta.name, c, s)


@pytest.mark.parametrize("sizes,seed", [([3, 8, 1], s) for s in range(5)] + [([3, 6, 6, 1], s) for s in range(5)])
def test_structurally_concave_nets(sizes, seed):
    sd = random_subdomain(sizes, seed, n_splits=4)
    if sd is None:
        pytest.skip()
    assert sd.structurally_concave()  # 1- and 2-hidden-layer nets always satisfy Prop. 1
    p = CrownBetaProblem(sd)
    betas = random_feasible_betas(p, 40, seed)
    c, s = _check_concave_and_supergrad(p, betas)
    scale = 1 + max(abs(p.value(b)) for b in betas)
    assert c <= 1e-9 * scale and s <= 1e-9 * scale


def _tie_instance():
    """2-hidden-layer net; layer-1 neuron 0 is split active and is the only path from layer 0 to the output,
    so the layer-0 coefficients are v(beta) = (1 - beta) * W1[0] and both cross 0 exactly at beta = 1."""
    W0 = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float64)
    b0 = torch.tensor([0.0, 0.2], dtype=torch.float64)
    W1 = torch.tensor([[1.0, 0.5], [0.0, 0.0]], dtype=torch.float64)
    b1 = torch.tensor([0.1, 0.0], dtype=torch.float64)
    W2 = torch.tensor([[1.0, -1.0]], dtype=torch.float64)
    b2 = torch.tensor([0.0], dtype=torch.float64)
    net = FCNet([W0, W1, W2], [b0, b1, b2])
    # intermediate bounds from the box [-1,1]^2 stay valid on the small box [-0.01,0.01]^2 used for the
    # subdomain; the small box makes the superdifferential at the tie narrow: [-M_up, -m_low] ~ [-1.65, -0.2]
    rb = compute_interm_bounds(net, -torch.ones(2, dtype=torch.float64), torch.ones(2, dtype=torch.float64))
    xl, xu = -0.01 * torch.ones(2, dtype=torch.float64), 0.01 * torch.ones(2, dtype=torch.float64)
    sd = make_subdomain(net, xl, xu, {(1, 0): 1}, interm="root", alpha="crown", root_bounds=rb)
    return sd


def test_autodiff_clamp_supergradient_invalid_at_tie():
    """At beta = 1 every layer-0 coefficient is exactly 0. The detached-mask 'select' rule returns the
    gradient of one active piece (valid supergradient); auto_LiRPA-style clamp() adds both one-sided
    slopes, which is not a supergradient here."""
    sd = _tie_instance()
    assert sd.structurally_concave()
    ps, pc = CrownBetaProblem(sd, piece="select"), CrownBetaProblem(sd, piece="clamp")
    b = torch.ones(1, dtype=torch.float64)
    g, ss = ps.value_grad(b)
    gc, sc = pc.value_grad(b)
    assert abs(g - gc) < 1e-12
    grid = torch.linspace(0, 3, 301, dtype=torch.float64)
    viol_s = max(ps.value(v.reshape(1)) - (g + float(ss @ (v.reshape(1) - b))) for v in grid)
    viol_c = max(ps.value(v.reshape(1)) - (g + float(sc @ (v.reshape(1) - b))) for v in grid)
    print("select grad", ss.tolist(), "clamp grad", sc.tolist(), "violations", viol_s, viol_c)
    assert viol_s <= 1e-12
    assert viol_c > 1e-6
