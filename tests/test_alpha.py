"""Joint optimisation of beta and the top hidden layer's alpha (CrownAlphaBetaProblem)."""
import math

import pytest
import torch

from benchmark.betabench.crown import backward_bound
from benchmark.betabench.oracle import relaxation_lp
from benchmark.betabench.subdomain import CrownAlphaBetaProblem, CrownBetaProblem
from helpers import random_subdomain

CASES = [((4, 12, 1), s) for s in range(4)] + [((4, 10, 10, 1), s) for s in range(4)]


def _problems():
    out = []
    for sizes, seed in CASES:
        sd = random_subdomain(sizes, seed, n_splits=2)
        if sd is None:
            continue
        q = CrownAlphaBetaProblem(sd)
        if q.n_alpha == 0:
            continue
        out.append((CrownBetaProblem(sd), q))
    assert len(out) >= 4
    return out


def _random_point(q, g):
    return torch.cat([torch.rand(q.n_beta, generator=g, dtype=torch.float64) * 3,
                      torch.rand(q.n_alpha, generator=g, dtype=torch.float64)])


def test_joint_problem_matches_beta_problem_at_frozen_alpha():
    for p, q in _problems():
        b = torch.rand(p.dim, dtype=torch.float64)
        assert q.value(torch.cat([b, q.alpha0()])) == pytest.approx(p.value(b), abs=1e-12)


def test_joint_concave_and_supergradient_valid_up_to_two_hidden_layers():
    g = torch.Generator().manual_seed(0)
    for _, q in _problems():
        assert q.meta.concave  # 1-2 hidden layers satisfy the top-alpha Prop. 1 condition
        for _ in range(20):
            x, y = _random_point(q, g), _random_point(q, g)
            gx, sx = q.value_grad(x)
            gy = q.value(y)
            assert gy <= gx + float(sx @ (y - x)) + 1e-9 * (1 + abs(gx) + abs(gy))
            gm = q.value((x + y) / 2)
            assert gm >= (gx + gy) / 2 - 1e-9 * (1 + abs(gx) + abs(gy))


def test_triangle_lps_upper_bound_g():
    g = torch.Generator().manual_seed(1)
    for _, q in _problems():
        sd = q.sd
        L = sd.net.num_hidden
        top = relaxation_lp(sd, free_alpha_layers=(L - 1,))["value"]
        allv = relaxation_lp(sd, free_alpha_layers=tuple(range(L)))["value"]
        for _ in range(20):
            x = _random_point(q, g)
            gx = q.value(x)
            assert gx <= top + 1e-7 * (1 + abs(gx))
            # every alpha random (not only the top layer): only the all-free LP bounds it
            al = [torch.rand(a.shape, generator=g, dtype=a.dtype) for a in sd.alphas]
            ga = float(backward_bound(sd.net.weights, sd.net.biases, sd.bounds.lowers, sd.bounds.uppers, al,
                                      sd.signs, sd.x_l, sd.x_u, betas=q.unflatten(x[:q.n_beta]))[0, 0])
            assert ga <= allv + 1e-7 * (1 + abs(ga))


def test_top_lp_is_attained():
    """The exact top-free LP equals max over (top alpha, beta): a long projected Adam run reaches it."""
    checked = 0
    for _, q in _problems():
        lp = relaxation_lp(q.sd, free_alpha_layers=(q.top,))
        if not lp["exact"] or lp["value"] is None or not math.isfinite(lp["value"]):
            continue
        x = torch.cat([torch.zeros(q.n_beta, dtype=torch.float64), q.alpha0()]).requires_grad_(True)
        opt = torch.optim.Adam([x], lr=0.05)
        sch = torch.optim.lr_scheduler.ExponentialLR(opt, 0.995)
        best = -math.inf
        for _ in range(1500):
            v, s = q.value_grad(x.detach())
            best = max(best, v)
            opt.zero_grad()
            x.grad = -s
            opt.step()
            sch.step()
            with torch.no_grad():
                x.copy_(q.project(x))
        assert best <= lp["value"] + 1e-7 * (1 + abs(best))
        assert best >= lp["value"] - 1e-4 * (1 + abs(lp["value"]))
        checked += 1
    assert checked >= 2
