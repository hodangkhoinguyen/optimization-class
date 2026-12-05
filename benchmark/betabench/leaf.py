"""Fully split BaB leaves: exact leaf LP and counterexample checks.

With every root-unstable neuron split (and the frozen root bounds deciding the stable ones), the network is
affine on the leaf, so min of the margin over {x in box, split constraints} is an LP whose value is exact.
LP min < 0 at x* means x* is a counterexample, which we confirm on the real network in float64.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import linprog


def margin(net, x):
    """Real network margin (spec row in the last layer) at inputs x: (B, n0) -> (B,)."""
    h = x
    L = net.num_hidden
    for i in range(L):
        h = torch.relu(h @ net.weights[i].T + net.biases[i])
    return (h @ net.weights[L].T + net.biases[L])[:, 0]


def leaf_lp(net, rb, signs, xl, xu):
    """net, rb (root bounds), xl, xu in float64 on CPU; signs: flat int array over all hidden neurons."""
    L = net.num_hidden
    n0 = xl.numel()
    M, m = np.eye(n0), np.zeros(n0)
    A_ub, b_ub = [], []
    k = 0
    for i in range(L):
        W, b = net.weights[i].numpy(), net.biases[i].numpy()
        Z, zc = W @ M, W @ m + b
        n = W.shape[0]
        s = signs[k:k + n]
        k += n
        l, u = rb.lowers[i].numpy(), rb.uppers[i].numpy()
        act = (s > 0) | ((s == 0) & (l >= 0))
        ina = (s < 0) | ((s == 0) & (u <= 0))
        assert not (~(act | ina)).any(), "not a fully split leaf"
        A_ub += [-Z[s > 0], Z[s < 0]]
        b_ub += [zc[s > 0], -zc[s < 0]]
        M, m = Z * act[:, None], zc * act
    c = net.weights[L].numpy()[0]
    obj, obj0 = c @ M, c @ m + net.biases[L].numpy()[0]
    r = linprog(obj, A_ub=np.concatenate(A_ub), b_ub=np.concatenate(b_ub),
                bounds=list(zip(xl.numpy(), xu.numpy())), method="highs")
    if r.status == 2:
        return dict(kind="infeasible")
    assert r.status == 0, r.message
    x = torch.tensor(r.x).clamp(xl, xu)
    real = float(margin(net, x[None])[0])
    kind = "counterexample" if real < 0 else ("closable" if r.fun + obj0 >= 0 else "lp_neg_not_real")
    return dict(kind=kind, lp_min=float(r.fun + obj0), real_margin=real, x=x)
