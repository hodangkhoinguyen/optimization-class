"""Frozen beta-optimization problems: max_{beta in B} g(beta), target tau.

Every optimizer (baselines/ and tool/) sees a problem only through this interface, so all methods
share one reference implementation of g, one feasible set, and one evaluation counter.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import torch
from torch import Tensor


@dataclass
class ProblemMeta:
    name: str
    family: str
    g_star: Optional[float] = None          # max_B g if known (oracle); +inf allowed
    g_star_upper: Optional[float] = None    # certified/LP upper bracket if g_star unknown
    beta_star: Optional[Tensor] = None
    concave: Optional[bool] = None          # structurally guaranteed concave (None = unknown)
    split: str = "test"                     # train/val/test
    extra: Dict[str, Any] = field(default_factory=dict)

    def status(self, tau: float = 0.0, g0: Optional[float] = None, rel_border: float = 1e-2) -> str:
        """'trivial' (g(beta0) >= tau already), 'unbounded' (g* = +inf: infeasible relaxation),
        'reachable' (tau < g* < inf), 'unreachable' (g* < tau), 'borderline' (|g* - tau| small) or 'unknown'."""
        gs = self.g_star
        if g0 is not None and math.isfinite(g0) and g0 >= tau:
            return "trivial"
        if gs is not None and math.isinf(gs) and gs > 0:
            return "unbounded"
        if gs is None:
            if self.g_star_upper is not None and self.g_star_upper < tau:
                return "unreachable"
            return "unknown"
        if math.isinf(gs):
            return "reachable" if gs > 0 else "unreachable"
        scale = abs(g0 - gs) if g0 is not None else 1.0
        if abs(gs - tau) <= rel_border * max(scale, 1e-12):
            return "borderline"
        return "reachable" if gs > tau else "unreachable"


class BetaProblem:
    """Base class. Subclasses implement ``_value_grad(beta) -> (g, s)`` for beta of shape (n,)."""

    dim: int
    lower: Tensor
    upper: Tensor
    meta: ProblemMeta

    def __init__(self, dim: int, lower: Optional[Tensor] = None, upper: Optional[Tensor] = None,
                 dtype=torch.float64, device="cpu", meta: Optional[ProblemMeta] = None):
        self.dim = dim
        self.dtype, self.device = dtype, device
        self.lower = torch.zeros(dim, dtype=dtype, device=device) if lower is None else lower.to(dtype=dtype, device=device)
        self.upper = torch.full((dim,), math.inf, dtype=dtype, device=device) if upper is None else upper.to(dtype=dtype, device=device)
        self.meta = meta or ProblemMeta(name="unnamed", family="unknown")

    # -- feasible set -------------------------------------------------------------------------
    def project(self, beta: Tensor) -> Tensor:
        return torch.maximum(torch.minimum(beta, self.upper), self.lower)

    def is_feasible(self, beta: Tensor, tol: float = 0.0) -> bool:
        return bool(((beta >= self.lower - tol) & (beta <= self.upper + tol)).all())

    @property
    def bounded(self) -> bool:
        return bool(torch.isfinite(self.upper).all() and torch.isfinite(self.lower).all())

    def init_beta(self) -> Tensor:
        return self.project(torch.zeros(self.dim, dtype=self.dtype, device=self.device))

    # -- objective ----------------------------------------------------------------------------
    def value_grad(self, beta: Tensor) -> Tuple[float, Tensor]:
        """Certified lower bound g(beta) and a supergradient s. beta must be feasible."""
        raise NotImplementedError

    def value(self, beta: Tensor) -> float:
        return self.value_grad(beta)[0]

    # Optional structure used by some methods -------------------------------------------------
    def smoothed_value_grad(self, beta: Tensor, mu: float) -> Tuple[float, float, Tensor]:
        """(g(beta), g_mu(beta), grad g_mu(beta)) with |g_mu - g| <= smoothing_bias(mu) uniformly.

        g_mu is never used as a certificate: only the returned g(beta) may close a subdomain.
        """
        raise NotImplementedError

    def smoothing_bias(self, mu: float) -> float:
        raise NotImplementedError

    def level_set_majorant(self) -> Optional[Tuple[Tensor, float]]:
        """(w, r) with w > 0 such that g(beta) <= r - w^T beta for all feasible beta, or None.

        Any such affine majorant bounds every level set {g >= t} inside {w^T beta <= r - t}.
        """
        return None

    def __repr__(self):
        return f"{type(self).__name__}({self.meta.name}, dim={self.dim})"
