"""Target-aware projected Polyak ascent (README sec. 5).

    beta_{k+1} = Pi_B(beta_k + lam * eta_k * s_k),  eta_k = max(0, t_k - g(beta_k)) / (||s_k||^2 + eps_num)

with step target t_k = tau + delta_k. ``delta`` > 0 is the margin that the hitting-time bound
(notes/proof_attempts.md, Thm 1) needs: if some beta_hat has g(beta_hat) >= tau + delta, the number of
iterations with g < tau is at most ||beta_0 - beta_hat||^2 G^2 / delta^2 (exact arithmetic, lam = 1).

Options (original vs practical variants are named explicitly in tool/registry.py):
  delta_mode   'abs' (delta absolute) or 'rel' (delta * |g(beta_0) - tau|, scale-free)
  lam          damping in (0, 2)
  eps_num      numerical safeguard in the denominator
  max_step     optional clip on ||beta_{k+1} - beta_k|| (relative to ||beta_k|| + 1 if clip_rel)
  stall        halve lam after `stall` evaluations without best-value improvement (practical guard
               for unreachable targets; voids the Thm-1 constants)
  futility     optional FutilityMonitor; stops the run when a certificate proves max g < tau
"""
from __future__ import annotations

import itertools
import math
from typing import Optional

import torch

from benchmark.betabench.harness import StopOptimization


class Polyak:
    def __init__(self, delta: float = 0.0, delta_mode: str = "rel", lam: float = 1.0, eps_num: float = 1e-30,
                 max_step: Optional[float] = None, stall: Optional[int] = None, futility=None,
                 deflect: Optional[float] = None, precond: Optional[str] = None, name: str = "polyak"):
        self.delta, self.delta_mode, self.lam, self.eps_num = delta, delta_mode, lam, eps_num
        self.max_step, self.stall, self.futility, self.name = max_step, stall, futility, name
        self.deflect, self.precond = deflect, precond
        self.config = dict(delta=delta, delta_mode=delta_mode, lam=lam, eps_num=eps_num, max_step=max_step,
                           stall=stall, deflect=deflect, precond=precond,
                           futility=None if futility is None else futility.config)

    def run(self, tr, beta):
        p = tr.problem
        if self.futility is not None:
            self.futility.reset()
        lam = self.lam
        best, since = -math.inf, 0
        delta = None
        d_prev = None
        v = None  # running second moment for precond='adam'
        for k in itertools.count():
            g, s = tr.eval(beta)
            if delta is None:
                delta = self.delta * (abs(g - tr.tau) if self.delta_mode == "rel" else 1.0)
            if self.futility is not None:
                res = self.futility.observe(tr, g, s, beta, k)
                if res is not None and res.status == "futile":
                    raise StopOptimization("futile")
            if g > best:
                best, since = g, 0
            else:
                since += 1
                if self.stall is not None and since >= self.stall:
                    lam, since = lam * 0.5, 0
            ns = float(s @ s)
            if ns == 0.0:
                # 0 is a supergradient => beta is a maximiser of concave g on R^n (and on B); g* = g < tau
                tr.log(kind="zero_supergradient", g=g)
                raise StopOptimization("zero_supergradient")
            target = tr.tau + delta
            d = s
            if self.deflect is not None and d_prev is not None:
                # Camerini-Fratta-Maffioli deflection: d = s + gamma d_prev when s and d_prev form an obtuse angle,
                # gamma = -deflect * s^T d_prev / ||d_prev||^2 (deflect in [0, 2]); damps the two-piece zigzag.
                sd_ = float(s @ d_prev)
                if sd_ < 0:
                    d = s - self.deflect * sd_ / float(d_prev @ d_prev) * d_prev
            if self.precond == "adam":
                # Polyak step in the metric D^{-1}, D = diag(1/(sqrt(v_hat)+eps)) from Adam's second moment:
                # beta += lam (t - g)/(s^T D s) D s. Exact projection theory needs a fixed D (practical variant).
                v = (1 - 0.999) * s * s if v is None else 0.999 * v + (1 - 0.999) * s * s
                D = 1.0 / ((v / (1 - 0.999 ** (k + 1))).sqrt() + 1e-12)
                d = D * s
                nd = float(s @ d)
            else:
                nd = float(d @ d)
            eta = lam * max(0.0, target - g) / (nd + self.eps_num)
            step = eta * d
            d_prev = d
            if self.max_step is not None:
                lim = self.max_step * (float(beta.norm()) + 1.0)
                nrm = float(step.norm())
                if nrm > lim:
                    step = step * (lim / nrm)
            new = p.project(beta + step)
            if tr.record_trace and k < 5000:
                tr.log(kind="step", g=g, s_norm=ns ** 0.5, eta=eta, disp=float((new - beta).norm()))
            beta = new


class PolyakRestart:
    """Polyak with a halving target margin and growing phases (finite hitting time whenever g* > tau, Thm T1c).

    Phase j uses target tau + delta_j, delta_j = delta0 * |g(beta0) - tau| * 2^-j, for N_j = N0 * 4^j iterations,
    restarting from beta0 ('theory', as in the proof) or from the best point so far ('best', practical).
    """

    def __init__(self, delta0: float = 1.0, N0: int = 4, restart_from: str = "theory", name: str = "polyak_restart"):
        self.delta0, self.N0, self.restart_from, self.name = delta0, N0, restart_from, name
        self.config = dict(delta0=delta0, N0=N0, restart_from=restart_from)

    def run(self, tr, beta0):
        p = tr.problem
        g0 = None
        beta = beta0
        for j in itertools.count():
            if j > 0:
                beta = beta0.clone() if self.restart_from == "theory" else tr.best_beta.clone()
            for _ in range(self.N0 * 4 ** j):
                g, s = tr.eval(beta)
                if g0 is None:
                    g0 = g
                delta = self.delta0 * abs(g0 - tr.tau) * 2.0 ** (-j)
                ns = float(s @ s)
                if ns == 0.0:
                    raise StopOptimization("zero_supergradient")
                beta = p.project(beta + max(0.0, tr.tau + delta - g) / ns * s)
