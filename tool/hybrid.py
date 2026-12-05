"""Hybrid schedules (README sec. 8): Polyak -> Adam on stagnation, Adam warm-up -> Polyak."""
from __future__ import annotations

import itertools
import math

import torch

from benchmark.betabench.harness import StopOptimization


class PolyakThenAdam:
    """Polyak steps while they make progress; after ``patience`` non-improving steps switch to Adam
    (lr set relative to the current beta scale) for the remaining budget."""

    def __init__(self, delta: float = 0.1, patience: int = 5, adam_lr_rel: float = 0.1, lr_decay: float = 0.98,
                 futility=None, name: str = "polyak_then_adam"):
        self.delta, self.patience, self.adam_lr_rel, self.lr_decay = delta, patience, adam_lr_rel, lr_decay
        self.futility, self.name = futility, name
        self.config = dict(delta=delta, patience=patience, adam_lr_rel=adam_lr_rel, lr_decay=lr_decay,
                           futility=None if futility is None else futility.config)

    def run(self, tr, beta):
        p = tr.problem
        if self.futility is not None:
            self.futility.reset()
        best, since, delta = -math.inf, 0, None
        k = 0
        while True:
            g, s = tr.eval(beta)
            if delta is None:
                delta = self.delta * abs(g - tr.tau)
            if self.futility is not None:
                r = self.futility.observe(tr, g, s, beta, k)
                if r is not None and r.status == "futile":
                    raise StopOptimization("futile")
            k += 1
            if g > best:
                best, since = g, 0
            else:
                since += 1
            ns = float(s @ s)
            if ns == 0.0:
                raise StopOptimization("zero_supergradient")
            if since >= self.patience:
                break
            beta = p.project(beta + max(0.0, tr.tau + delta - g) / ns * s)
        tr.log(kind="switch", to="adam", at=tr.n_evals)
        b = tr.best_beta.clone().requires_grad_(True) if tr.best_beta is not None else beta.clone().requires_grad_(True)
        lr = self.adam_lr_rel * max(float(b.detach().abs().max()), 1e-3)
        opt = torch.optim.Adam([b], lr=lr)
        sched = torch.optim.lr_scheduler.ExponentialLR(opt, self.lr_decay)
        while True:
            g, s = tr.eval(b.detach())
            opt.zero_grad()
            b.grad = -s
            opt.step()
            sched.step()
            with torch.no_grad():
                b.copy_(p.project(b))


class AdamThenPolyak:
    """``warmup`` Adam steps (upstream defaults) followed by Polyak steps from the best point."""

    def __init__(self, warmup: int = 5, lr: float = 0.05, delta: float = 0.1, name: str = "adam_then_polyak"):
        self.warmup, self.lr, self.delta, self.name = warmup, lr, delta, name
        self.config = dict(warmup=warmup, lr=lr, delta=delta)

    def run(self, tr, beta):
        p = tr.problem
        b = beta.clone().requires_grad_(True)
        opt = torch.optim.Adam([b], lr=self.lr)
        g0 = None
        for _ in range(self.warmup):
            g, s = tr.eval(b.detach())
            g0 = g if g0 is None else g0
            opt.zero_grad()
            b.grad = -s
            opt.step()
            with torch.no_grad():
                b.copy_(p.project(b))
        delta = self.delta * abs(g0 - tr.tau)
        beta = tr.best_beta.clone()
        while True:
            g, s = tr.eval(beta)
            ns = float(s @ s)
            if ns == 0.0:
                raise StopOptimization("zero_supergradient")
            beta = p.project(beta + max(0.0, tr.tau + delta - g) / ns * s)
