"""Smoothing + (accelerated) projected gradient ascent (README sec. 7).

The problem supplies g_mu with |g_mu - g| <= bias(mu) uniformly (Huber smoothing of the input-box
term -|A|.x_r for network problems; Huber / soft-min for the toys). The optimizer ascends g_mu but
only the *true* g returned by the same evaluation can certify (enforced by the Tracker).

Scheme ("similar triangles" / Tseng 2008 variant, every evaluated point is feasible):
    y_k     = (1 - a_k) x_k + a_k z_k
    z_{k+1} = Pi_B(z_k + grad g_mu(y_k) / (a_k L))
    x_{k+1} = (1 - a_k) x_k + a_k z_{k+1},       a_k = 2/(k+2)
For concave L-smooth g_mu: g_mu* - g_mu(x_k) <= 2 L ||x_0 - x*||^2 / (k+1)^2 (one gradient per step).
With ``accelerate=False`` it is projected gradient ascent with step 1/L.

mu selection (mu_mode):
  'rel'   : bias(mu) = rho * |g(beta_0) - tau|   (rho = ``rho``)
  'cont'  : rho_k = rho / (1 + k / k0) continuation (restart momentum when mu changes)
L: problem.smoothness_constant(mu) if available, else backtracking (doubling; extra evaluations counted).
"""
from __future__ import annotations

import itertools
import math

import torch

from benchmark.betabench.harness import StopOptimization


class SmoothAGD:
    def __init__(self, rho: float = 0.05, mu_mode: str = "rel", k0: int = 20, accelerate: bool = True,
                 restart: bool = True, L0: float = 1.0, name: str = "smooth_agd"):
        self.rho, self.mu_mode, self.k0, self.accelerate, self.restart, self.L0 = rho, mu_mode, k0, accelerate, restart, L0
        self.name = name
        self.config = dict(rho=rho, mu_mode=mu_mode, k0=k0, accelerate=accelerate, restart=restart)

    def _mu_for(self, p, gap, rho):
        unit = p.smoothing_bias(1.0)  # bias is linear in mu for Huber and soft-min
        return max(rho * max(gap, 1e-12) / max(unit, 1e-300), 1e-300)

    def run(self, tr, beta):
        p = tr.problem
        g0, s0 = tr.eval(beta)
        gap = abs(g0 - tr.tau)
        mu = self._mu_for(p, gap, self.rho)
        Lfun = getattr(p, "smoothness_constant", None)
        L = Lfun(mu) if Lfun is not None else None
        backtrack = L is None
        if backtrack:
            L = self.L0 * max(float(s0.norm()), 1e-12) / max(float(beta.norm()), 1.0)
        x = z = beta.clone()
        gm_prev, k = None, 0
        for it in itertools.count():
            if self.mu_mode == "cont" and it > 0 and it % self.k0 == 0:
                mu *= 0.5
                L = Lfun(mu) if not backtrack else 2.0 * L
                z, k, gm_prev = x.clone(), 0, None
            a = 2.0 / (k + 2) if self.accelerate else 1.0
            y = (1 - a) * x + a * z
            g_y, gm_y, grad = tr.eval_smoothed(y, mu)
            if self.accelerate and self.restart and gm_prev is not None and gm_y < gm_prev:
                x, z, k, a = y, y.clone(), 0, 1.0  # function-value restart (O'Donoghue & Candes)
            while True:
                z_new = p.project(z + grad / (a * L))
                x_new = (1 - a) * x + a * z_new
                if not backtrack:
                    break
                g_n, gm_n, _ = tr.eval_smoothed(x_new, mu)  # sufficient-ascent test (counted)
                d = x_new - y
                if gm_n >= gm_y + float(grad @ d) - 0.5 * L * float(d @ d) - 1e-12 * abs(gm_y):
                    break
                L *= 2.0
            x, z, gm_prev, k = x_new, z_new, gm_y, k + 1
            if backtrack:
                L *= 0.9
