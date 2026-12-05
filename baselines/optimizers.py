"""Baseline beta optimizers on the shared frozen-problem interface (README sec. 3.2).

* ``AdamBeta``: projected Adam ascent that mirrors the upstream verifiers' beta loop
  (Adam, ExponentialLR decay, clamp beta >= 0 after each step, keep-best via the tracker,
  optional patience-based early stop and an iteration cap). Presets reproduce the defaults found in
  alpha-beta-CROWN and NeuralSAT (see notes/code_map_*.md); only beta is optimized (alpha frozen).
* ``ProjectedSubgradient``: beta <- Pi_B(beta + eta_k d_k), eta_k = c/(k+1)^p, d = s or s/||s||.
"""
from __future__ import annotations

import itertools
import math
from typing import Optional

import torch

from benchmark.betabench.harness import StopOptimization


class AdamBeta:
    def __init__(self, lr: float = 0.05, lr_decay: float = 0.98, betas=(0.9, 0.999), iterations: Optional[int] = None,
                 early_stop_patience: Optional[int] = None, name: str = "adam"):
        self.lr, self.lr_decay, self.betas = lr, lr_decay, tuple(betas)
        self.iterations, self.patience = iterations, early_stop_patience
        self.name = name
        self.config = dict(lr=lr, lr_decay=lr_decay, betas=list(self.betas), iterations=iterations,
                           early_stop_patience=early_stop_patience)

    def run(self, tr, beta):
        p = tr.problem
        beta = beta.clone().requires_grad_(True)
        opt = torch.optim.Adam([beta], lr=self.lr, betas=self.betas)
        sched = torch.optim.lr_scheduler.ExponentialLR(opt, self.lr_decay)
        best, since = -math.inf, 0
        for it in itertools.count():
            if self.iterations is not None and it >= self.iterations:
                raise StopOptimization("iteration_cap")
            g, s = tr.eval(beta.detach())
            if g > best:
                best, since = g, 0
            else:
                since += 1
                if self.patience is not None and since >= self.patience:
                    raise StopOptimization("patience")
            opt.zero_grad()
            beta.grad = -s.to(beta.dtype)  # ascent on g == descent on -g
            opt.step()
            sched.step()
            with torch.no_grad():
                beta.copy_(p.project(beta))


class AdamAlphaBeta(AdamBeta):
    """abcrown/NeuralSAT-style joint Adam: one optimizer, separate learning rates for the beta block and the
    alpha block of a problem with ``n_beta`` (variables = [beta | alpha]). Equals AdamBeta on beta-only problems."""

    def __init__(self, lr: float = 0.05, lr_alpha: float = 0.01, **kw):
        super().__init__(lr=lr, **kw)
        self.lr_alpha = lr_alpha
        self.config["lr_alpha"] = lr_alpha

    def run(self, tr, beta):
        p = tr.problem
        nb = getattr(p, "n_beta", p.dim)
        if nb == p.dim:
            return super().run(tr, beta)
        xb = beta[:nb].clone().requires_grad_(True)
        xa = beta[nb:].clone().requires_grad_(True)
        opt = torch.optim.Adam([{"params": [xb], "lr": self.lr}, {"params": [xa], "lr": self.lr_alpha}],
                               betas=self.betas)
        sched = torch.optim.lr_scheduler.ExponentialLR(opt, self.lr_decay)
        best, since = -math.inf, 0
        for it in itertools.count():
            if self.iterations is not None and it >= self.iterations:
                raise StopOptimization("iteration_cap")
            x = torch.cat([xb.detach(), xa.detach()])
            g, s = tr.eval(x)
            if g > best:
                best, since = g, 0
            else:
                since += 1
                if self.patience is not None and since >= self.patience:
                    raise StopOptimization("patience")
            opt.zero_grad()
            xb.grad, xa.grad = -s[:nb].to(xb.dtype), -s[nb:].to(xa.dtype)
            opt.step()
            sched.step()
            with torch.no_grad():
                x = p.project(torch.cat([xb, xa]))
                xb.copy_(x[:nb])
                xa.copy_(x[nb:])


class ProjectedSubgradient:
    def __init__(self, c: float = 1.0, power: float = 0.5, normalize: bool = True, name: str = "subgrad"):
        self.c, self.power, self.normalize, self.name = c, power, normalize, name
        self.config = dict(c=c, power=power, normalize=normalize)

    def run(self, tr, beta):
        p = tr.problem
        for k in itertools.count():
            g, s = tr.eval(beta)
            ns = float(s.norm())
            if ns == 0.0:
                raise StopOptimization("zero_supergradient")
            d = s / ns if self.normalize else s
            beta = p.project(beta + self.c / (k + 1) ** self.power * d)


# Presets ---------------------------------------------------------------------------------------
# Upstream defaults for the *beta* parameter group during BaB (alpha frozen here).
# alpha-beta-CROWN: solver.beta-crown {lr_beta: 0.05, lr_decay: 0.98, iteration: 50 (default arg)};
# NeuralSAT: abstractor/params.py {lr_beta: 0.1, lr_decay: 0.98, iteration: 20, early_stop_patience: 10}.
# The exact values are re-checked in notes/code_map_abcrown.md / code_map_neuralsat.md.
def abcrown_default(**kw):
    cfg = dict(lr=0.05, lr_decay=0.98, iterations=50, name="adam_abcrown_default")
    cfg.update(kw)
    return AdamBeta(**cfg)


def abcrown_mnistfc(**kw):
    """Settings actually printed by stock abcrown with exp_configs/vnncomp22/mnistfc.yaml
    (baselines/abcrown_stock/README.md): adam, lr_beta 0.03, iteration 20, lr_decay 0.98, early_stop_patience 10."""
    cfg = dict(lr=0.03, lr_decay=0.98, iterations=20, early_stop_patience=10, name="adam_abcrown_mnistfc")
    cfg.update(kw)
    return AdamBeta(**cfg)


def abcrown_mnistfc_joint(**kw):
    """abcrown mnist_fc BaB settings with alpha optimised too (lr_alpha 0.01, printed by stock abcrown)."""
    cfg = dict(lr=0.03, lr_alpha=0.01, lr_decay=0.98, iterations=20, early_stop_patience=10,
               name="adam_abcrown_mnistfc_joint")
    cfg.update(kw)
    return AdamAlphaBeta(**cfg)


def neuralsat_default(**kw):
    cfg = dict(lr=0.1, lr_decay=0.98, iterations=20, early_stop_patience=10, name="adam_neuralsat_default")
    cfg.update(kw)
    return AdamBeta(**cfg)
