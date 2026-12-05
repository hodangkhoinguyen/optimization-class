"""LP/MILP oracles for frozen subdomains.

* ``relaxation_lp``: primal LP of the *fixed-alpha* relaxation with the split constraints.
  For every beta >= 0, g(beta) <= LP value (weak duality; Prop. 2 in notes), with no concavity
  assumption. When ``Subdomain.structurally_concave()`` holds the LP value equals max_beta g
  and its split-constraint duals give beta*.
* ``true_min_milp``: exact min of the network margin over F (Gurobi, big-M with bounds valid on F).
  Used only as a soundness oracle on small networks.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import torch
from scipy.optimize import linprog

from .crown import _relax_params
from .subdomain import Subdomain


def _fixed_coeff_signs(sd: Subdomain, j_max: int):
    """Coefficient sign on h_i (beta-independent) for layers i >= j_max, from the output down."""
    W, b = sd.net.weights, sd.net.biases
    L = sd.net.num_hidden
    A = W[-1][0].clone()
    signs = {}
    for i in range(L - 1, max(j_max, 0) - 1, -1):
        signs[i] = (A >= 0)
        act, ina, unst, s_up = _relax_params(sd.bounds.lowers[i], sd.bounds.uppers[i], sd.signs[i])
        coef = torch.where(unst, torch.where(A >= 0, A * sd.alphas[i], A * s_up), torch.where(act, A, torch.zeros_like(A)))
        A = coef @ W[i]
    return signs


def relaxation_lp(sd: Subdomain, sides: str = "needed", time_limit: float = 60.0, free_alpha_layers=()):
    """Solve min margin over the fixed-alpha relaxation of F. Returns dict(value, beta, status, time).

    ``free_alpha_layers``: hidden layers whose unstable neurons use the triangle lower relaxation
    (h >= 0, h >= z) instead of the frozen alpha line. Every alpha line in [0, 1] is implied by the
    triangle, so the value upper-bounds g(alpha, beta) for all alpha in [0, 1] on those layers and all
    beta >= 0 (weak duality, any depth). With ``sides="needed"``, layers above every split and freed
    layer keep only the side CROWN uses (their coefficient signs are fixed); the value then equals
    max over (freed alpha, beta) of g when that joint problem satisfies Prop. 1 (e.g. top layer freed)."""
    import time
    t0 = time.perf_counter()
    sd = sd.to(torch.float64, "cpu")
    W = [w.numpy() for w in sd.net.weights]
    bvec = [b.numpy() for b in sd.net.biases]
    L = sd.net.num_hidden
    n0 = W[0].shape[1]
    sizes = sd.net.hidden_sizes
    # variable layout: x | z_0 h_0 | z_1 h_1 | ...
    off_x = 0
    off_z, off_h = [], []
    k = n0
    for n in sizes:
        off_z.append(k); k += n
        off_h.append(k); k += n
    nv = k
    j_max = sd.deepest_split_layer()
    free_alpha_layers = set(free_alpha_layers)
    # coefficient signs are variable-independent only above every split and every freed alpha layer
    j_eff = max([j_max, *free_alpha_layers])
    fixed = _fixed_coeff_signs(sd, j_eff) if sides == "needed" else {}
    eq_r, eq_c, eq_v, eq_b = [], [], [], []
    ub_r, ub_c, ub_v, ub_b = [], [], [], []
    split_rows = []
    lb = np.full(nv, -np.inf)
    ub = np.full(nv, np.inf)
    lb[:n0] = sd.x_l.numpy()
    ub[:n0] = sd.x_u.numpy()
    neq = nub = 0
    for i in range(L):
        Wi = W[i]
        prev = off_x if i == 0 else off_h[i - 1]
        n = sizes[i]
        # z_i - W_i h_{i-1} = b_i
        rows, cols = np.nonzero(Wi)
        eq_r += list(neq + np.arange(n)); eq_c += list(off_z[i] + np.arange(n)); eq_v += [1.0] * n
        eq_r += list(neq + rows); eq_c += list(prev + cols); eq_v += list(-Wi[rows, cols])
        eq_b += list(bvec[i]); neq += n
        l, u, sg = sd.bounds.lowers[i], sd.bounds.uppers[i], sd.signs[i]
        act, ina, unst, s_up = (t.numpy() for t in _relax_params(l, u, sg))
        l, al, sgn = l.numpy(), sd.alphas[i].numpy(), sg.numpy()
        for j in range(n):
            zi, hi = off_z[i] + j, off_h[i] + j
            if act[j]:
                eq_r += [neq, neq]; eq_c += [hi, zi]; eq_v += [1.0, -1.0]; eq_b.append(0.0); neq += 1
            elif ina[j]:
                lb[hi] = ub[hi] = 0.0
            else:
                use_lo = use_up = True
                if i in fixed:
                    use_lo, use_up = bool(fixed[i][j]), not bool(fixed[i][j])
                if use_lo and i in free_alpha_layers:  # triangle lower part: h >= 0 and z - h <= 0
                    lb[hi] = 0.0
                    ub_r += [nub, nub]; ub_c += [zi, hi]; ub_v += [1.0, -1.0]; ub_b.append(0.0); nub += 1
                elif use_lo:  # alpha z - h <= 0
                    ub_r += [nub, nub]; ub_c += [zi, hi]; ub_v += [al[j], -1.0]; ub_b.append(0.0); nub += 1
                if use_up:  # h - s z <= -s l
                    ub_r += [nub, nub]; ub_c += [hi, zi]; ub_v += [1.0, -s_up[j]]; ub_b.append(-s_up[j] * l[j]); nub += 1
            if sgn[j] != 0:  # sgn z >= 0  ->  -sgn z <= 0
                ub_r.append(nub); ub_c.append(zi); ub_v.append(-float(sgn[j])); ub_b.append(0.0)
                split_rows.append(nub); nub += 1
    cost = np.zeros(nv)
    prev = off_x if L == 0 else off_h[L - 1]
    cost[prev:prev + W[-1].shape[1]] = W[-1][0]
    A_eq = sp.csr_matrix((eq_v, (eq_r, eq_c)), shape=(neq, nv))
    A_ub = sp.csr_matrix((ub_v, (ub_r, ub_c)), shape=(nub, nv)) if nub else None
    res = linprog(cost, A_ub=A_ub, b_ub=np.array(ub_b) if nub else None, A_eq=A_eq, b_eq=np.array(eq_b),
                  bounds=list(zip(lb, ub)), method="highs", options={"time_limit": time_limit})
    out = dict(time=time.perf_counter() - t0, status=int(res.status), message=res.message,
               exact=sides == "needed" and (sd.structurally_concave() if not free_alpha_layers else
                                            (free_alpha_layers == {L - 1} and sd.structurally_concave(top_alpha=True))))
    if res.status == 2:  # infeasible relaxation => g unbounded above
        out.update(value=math.inf, beta=None)
    elif res.status == 0:
        val = float(res.fun + bvec[-1][0])
        beta = None
        if split_rows:
            beta = torch.as_tensor(-res.ineqlin.marginals[split_rows]).clamp(min=0)
        out.update(value=val, beta=beta, x=torch.as_tensor(res.x[:n0]))
    else:
        out.update(value=None, beta=None)
    return out


def true_min_milp(sd: Subdomain, time_limit: float = 60.0) -> Dict:
    """Exact min_{x in F} margin(x) via Gurobi MILP (small networks only)."""
    import gurobipy as gp
    sd = sd.to(torch.float64, "cpu")
    m = gp.Model()
    m.setParam("OutputFlag", 0)
    m.setParam("TimeLimit", time_limit)
    m.setParam("FeasibilityTol", 1e-9)
    m.setParam("IntFeasTol", 1e-9)
    m.setParam("MIPGap", 1e-9)
    m.setParam("MIPGapAbs", 1e-9)
    x = m.addMVar(sd.x_l.shape[0], lb=sd.x_l.numpy(), ub=sd.x_u.numpy())
    h = x
    for i in range(sd.net.num_hidden):
        W, b = sd.net.weights[i].numpy(), sd.net.biases[i].numpy()
        l, u = sd.bounds.lowers[i].numpy(), sd.bounds.uppers[i].numpy()
        sg = sd.signs[i].numpy()
        n = W.shape[0]
        z = m.addMVar(n, lb=l - 1e-7, ub=u + 1e-7)
        m.addConstr(z == W @ h + b)
        hn = m.addMVar(n, lb=0.0, ub=np.maximum(u, 0) + 1e-7)
        for j in range(n):
            if sg[j] > 0 or (sg[j] == 0 and l[j] >= 0):
                m.addConstr(hn[j] == z[j])
                if sg[j] > 0:
                    m.addConstr(z[j] >= 0)
            elif sg[j] < 0 or u[j] <= 0:
                m.addConstr(hn[j] == 0)
                if sg[j] < 0:
                    m.addConstr(z[j] <= 0)
            else:
                a = m.addVar(vtype=gp.GRB.BINARY)
                m.addConstr(hn[j] >= z[j])
                m.addConstr(hn[j] <= z[j] - l[j] * (1 - a))
                m.addConstr(hn[j] <= u[j] * a)
        h = hn
    Wl, bl = sd.net.weights[-1].numpy(), sd.net.biases[-1].numpy()
    m.setObjective(Wl[0] @ h + bl[0], gp.GRB.MINIMIZE)
    m.optimize()
    if m.Status == gp.GRB.INFEASIBLE:
        return dict(value=math.inf, status="infeasible")
    if m.SolCount == 0:
        return dict(value=None, status=f"gurobi_{m.Status}")
    return dict(value=float(m.ObjVal), bound=float(m.ObjBound), status="optimal" if m.Status == 2 else f"gurobi_{m.Status}",
                x=torch.as_tensor(x.X))
