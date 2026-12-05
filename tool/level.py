"""Target-level bundle method ("multi-cut Polyak").

A Polyak step is the Euclidean projection of beta_k onto the half-space of the latest cut,
{beta : g_k + s_k^T (beta - beta_k) >= t}. Here we project onto the intersection of the last m cuts and B:

    beta_{k+1} = argmin ||beta - beta_k||^2  s.t.  g_i + s_i^T (beta - beta_i) >= t  (i in bundle),  beta in B.

Properties (notes/proof_attempts.md, T4):
  * if g is concave and some beta_hat in B has g(beta_hat) >= t, beta_hat lies in the feasible set of the QP, so
    ||beta_{k+1} - beta_hat||^2 <= ||beta_k - beta_hat||^2 - ||beta_{k+1} - beta_k||^2, and ||beta_{k+1} - beta_k|| is at
    least the distance to the latest half-space: the Polyak hitting-time bound (T1) holds unchanged;
  * if the QP is infeasible, the cutting-plane model is < t everywhere on B, so g* < t. The method then computes
    U = max_B model (LP); U < tau is a certified futility stop (concavity needed), otherwise the target is lowered
    to tau + level * (U - tau) > tau (level-method target correction, which plain Polyak lacks).
"""
from __future__ import annotations

import itertools
import math
from typing import List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import torch

from benchmark.betabench.harness import StopOptimization
from tool.futility import bundle as bundle_certificate


def _project_qp(center: np.ndarray, S: np.ndarray, c: np.ndarray, lo: np.ndarray, hi: np.ndarray):
    """argmin ||x - center||^2 s.t. S x >= c, lo <= x <= hi. Returns (x, feasible)."""
    import osqp
    n = center.shape[0]
    P = sp.eye(n, format="csc")
    A = sp.vstack([sp.csc_matrix(S), sp.eye(n, format="csc")], format="csc")
    l = np.concatenate([c, lo])
    u = np.concatenate([np.full(len(c), np.inf), hi])
    pr = osqp.OSQP()
    pr.setup(P, -center, A, l, u, verbose=False, eps_abs=1e-10, eps_rel=1e-10, polish=True, max_iter=20000)
    r = pr.solve()
    st = r.info.status
    if "infeasible" in st:
        return None, False
    if r.x is None or not np.all(np.isfinite(r.x)):
        return None, False
    return r.x, True


class TargetLevel:
    def __init__(self, delta: float = 1.0, bundle_size: int = 10, level: float = 0.5, futility: bool = True,
                 name: str = "level"):
        self.delta, self.m, self.level, self.futility, self.name = delta, bundle_size, level, futility, name
        self.config = dict(delta=delta, bundle_size=bundle_size, level=level, futility=futility)

    def run(self, tr, beta):
        p = tr.problem
        lo, hi = p.lower.cpu().numpy(), p.upper.cpu().numpy()
        cuts: List[Tuple[float, torch.Tensor, torch.Tensor]] = []
        t = None
        for k in itertools.count():
            g, s = tr.eval(beta)
            if t is None:
                t = tr.tau + self.delta * abs(g - tr.tau)
            cuts.append((g, s.detach().clone(), beta.detach().clone()))
            cuts = cuts[-self.m:]
            if float(s @ s) == 0.0:
                raise StopOptimization("zero_supergradient")
            S = np.stack([c[1].cpu().numpy() for c in cuts])
            rhs = np.array([t - c[0] + float(c[1] @ c[2]) for c in cuts])  # s_i^T beta >= t - g_i + s_i^T beta_i
            while True:
                x, ok = _project_qp(beta.cpu().numpy(), S, rhs, lo, hi)
                if ok:
                    break
                # model < t on all of B: certified upper bound from the cuts (valid only if g is concave)
                res = bundle_certificate(cuts, p.lower, p.upper, (), tr.tau)
                tr.log(kind="futility", status=res.status if p.meta.concave else "unknown", U=res.U,
                       method="level_bundle", seconds=res.seconds)
                if self.futility and p.meta.concave is True and res.status == "futile":
                    raise StopOptimization("futile")
                U = res.U if math.isfinite(res.U) else t
                new_t = tr.tau + self.level * max(U - tr.tau, 0.0)
                if new_t >= t - 1e-15 * max(1.0, abs(t)) or new_t <= tr.tau:
                    # cannot lower the target meaningfully: fall back to a plain Polyak step on the last cut
                    x = None
                    break
                t = new_t
                rhs = np.array([t - c[0] + float(c[1] @ c[2]) for c in cuts])
            if x is None:
                eta = max(0.0, t - g) / float(s @ s)
                beta = p.project(beta + eta * s)
            else:
                beta = p.project(torch.as_tensor(x, dtype=beta.dtype, device=beta.device))
