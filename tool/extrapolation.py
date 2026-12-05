"""Step-size extrapolation ("bold driver") for subdomains whose relaxation is infeasible (g* = +inf).

Run-1 finding: 24% of BaB subdomains have g* = +inf. They are closed fastest by huge steps (Adam lr 30: 88%),
but huge steps break the finite-g* stratum (9%). An accept/reject multiplier adapts per subdomain:
  propose beta' = Pi_B(beta + m * d(beta));  if g(beta') > g(beta): accept, m *= up  else: reject, m *= down.
Along a ray of unboundedness g grows linearly, so m grows geometrically and the target is reached in
O(log) evaluations. Directions d: 'adam' (Adam update with lr 1), 'polyak' (target step), 'normalized'
(s/||s|| * scale). Monotone acceptance can stall at kinks of a nonsmooth g; after ``max_reject`` consecutive
rejections the step is accepted anyway and m is reset (non-monotone fallback).
"""
from __future__ import annotations

import itertools
import math

import torch

from benchmark.betabench.harness import StopOptimization


class BoldDriver:
    def __init__(self, direction: str = "adam", m0: float = 0.1, up: float = 2.0, down: float = 0.5,
                 max_reject: int = 4, delta: float = 0.5, betas=(0.9, 0.999), name: str = "bold"):
        self.direction, self.m0, self.up, self.down = direction, m0, up, down
        self.max_reject, self.delta, self.b1, self.b2 = max_reject, delta, betas[0], betas[1]
        self.name = name
        self.config = dict(direction=direction, m0=m0, up=up, down=down, max_reject=max_reject, delta=delta)

    def run(self, tr, beta):
        p = tr.problem
        g, s = tr.eval(beta)
        t = tr.tau + self.delta * abs(g - tr.tau)
        m1 = torch.zeros_like(beta)
        v = torch.zeros_like(beta)
        k = 0
        mult, rejects = self.m0, 0

        def direction(s):
            nonlocal m1, v, k
            if self.direction == "adam":
                k += 1
                m1 = self.b1 * m1 + (1 - self.b1) * s
                v = self.b2 * v + (1 - self.b2) * s * s
                mh, vh = m1 / (1 - self.b1 ** k), v / (1 - self.b2 ** k)
                return mh / (vh.sqrt() + 1e-8)
            ns = float(s @ s)
            if ns == 0.0:
                raise StopOptimization("zero_supergradient")
            if self.direction == "polyak":
                return max(0.0, t - g) / ns * s
            return s / ns ** 0.5

        d = direction(s)
        for _ in itertools.count():
            cand = p.project(beta + mult * d)
            g2, s2 = tr.eval(cand)
            if g2 > g or rejects >= self.max_reject:
                if g2 <= g:
                    mult = self.m0  # forced non-monotone acceptance after repeated rejections
                else:
                    mult *= self.up
                beta, g, s, rejects = cand, g2, s2, 0
                d = direction(s)
            else:
                mult *= self.down
                rejects += 1
