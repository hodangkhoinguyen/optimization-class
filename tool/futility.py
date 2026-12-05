"""Certified optimization-futility tests (README sec. 6).

A futility certificate is a computable U with U >= max_{beta in B} g(beta). If U < tau - margin,
*this fixed relaxation* cannot certify the subdomain, so the inner optimizer may stop. It never
marks the subdomain unsafe; the verifier must branch / use a stronger method.

Methods (each returns ``FutilityResult``):
  * ``single_cut``     : U = g_k + sup_{beta in B} s_k^T (beta - beta_k)  (README 6.1; needs concavity).
                         Infinite on B = R_+^n unless s_k <= 0  -> status 'unknown'.
  * ``region_cut``     : same supporting hyperplane, sup taken over B intersected with a *proved* level-set
                         region {w^T beta <= r - tau} from an affine majorant g <= r - w^T beta (Prop. 3,
                         Slater point of the subdomain). Needs concavity for the cut, not for the region.
  * ``bundle``         : max over the region of the min of all stored cuts (LP; README 6.4).
  * ``relaxation_lp``  : primal LP of the fixed-alpha relaxation (Prop. 2). Valid without concavity.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.optimize import linprog
from torch import Tensor


@dataclass
class FutilityResult:
    """``U`` is always a sound upper bound on g* = max_B g. Region methods bound g only on the proved
    region R_tau = {w^T beta <= r - tau} (outside it g < tau), so for them U = max(U_region, tau)."""
    status: str            # 'futile' | 'unknown'
    U: float               # sound upper bound on max_B g (inf if none)
    method: str
    seconds: float = 0.0
    assumption: str = ""   # e.g. 'concave', 'none'
    U_region: float = math.nan


def _margin(U: float, abs_m: float, rel_m: float) -> float:
    return abs_m + rel_m * abs(U)


def single_cut(g: float, s: Tensor, beta: Tensor, lo: Tensor, hi: Tensor, tau: float = 0.0,
               abs_margin: float = 1e-9, rel_margin: float = 1e-9) -> FutilityResult:
    t0 = time.perf_counter()
    # sup over the box [lo, hi] of s^T (beta' - beta), coordinate-wise
    up = torch.where(s > 0, s * (hi - beta), s * (lo - beta))
    up = torch.where(s == 0, torch.zeros_like(up), up)
    U = g + float(up.sum()) if bool(torch.isfinite(up).all()) else math.inf
    st = "futile" if U + _margin(U, abs_margin, rel_margin) < tau else "unknown"
    return FutilityResult(st, U, "single_cut", time.perf_counter() - t0, "concave+valid supergradient")


def region_cut(g: float, s: Tensor, beta: Tensor, majorants: Sequence[Tuple[Tensor, float]], tau: float = 0.0,
               abs_margin: float = 1e-9, rel_margin: float = 1e-9) -> FutilityResult:
    """B = R_+^n intersected with {w^T beta <= r - tau}; closed form for one majorant (w > 0)."""
    t0 = time.perf_counter()
    best_global, best_region = math.inf, math.inf
    for w, r in majorants:
        rho = r - tau
        if not bool((w >= 0).all()):
            continue
        if rho < 0:  # g(beta) <= r - w^T beta <= r < tau for all beta >= 0: a global bound
            best_global = min(best_global, r)
            continue
        if not bool((w > 0).all()):
            continue
        ratio = float((s / w).max().clamp(min=0))
        best_region = min(best_region, g - float(s @ beta) + rho * ratio)
    dec = min(best_global, best_region)
    if math.isinf(dec):
        return FutilityResult("unknown", math.inf, "region_cut", time.perf_counter() - t0, "concave+valid supergradient")
    U = min(best_global, max(best_region, tau))
    st = "futile" if dec + _margin(dec, abs_margin, rel_margin) < tau else "unknown"
    return FutilityResult(st, U, "region_cut", time.perf_counter() - t0, "concave+valid supergradient", best_region)


def bundle(cuts: Sequence[Tuple[float, Tensor, Tensor]], lo: Tensor, hi: Tensor,
           majorants: Sequence[Tuple[Tensor, float]] = (), tau: float = 0.0,
           abs_margin: float = 1e-7, rel_margin: float = 1e-7) -> FutilityResult:
    """U = max_{beta in B, w_m^T beta <= r_m - tau} min_i g_i + s_i^T(beta - beta_i)  (LP, HiGHS).

    The LP tolerance (~1e-7) is covered by the larger default margin; not rigorously rounded.
    """
    t0 = time.perf_counter()
    n = lo.shape[0]
    for w, r in majorants:
        if r - tau < 0 and bool((w >= 0).all()):
            st = "futile" if r + _margin(r, abs_margin, rel_margin) < tau else "unknown"
            return FutilityResult(st, r, "bundle", time.perf_counter() - t0, "concave+valid supergradient")
    # variables [beta (n), t]; maximize t s.t. t - s_i^T beta <= g_i - s_i^T beta_i
    A_ub, b_ub = [], []
    for g, s, b in cuts:
        s_np = s.detach().cpu().numpy()
        A_ub.append(np.concatenate([-s_np, [1.0]]))
        b_ub.append(g - float(s_np @ b.detach().cpu().numpy()))
    for w, r in majorants:
        A_ub.append(np.concatenate([w.detach().cpu().numpy(), [0.0]]))
        b_ub.append(r - tau)
    lo_np, hi_np = lo.cpu().numpy(), hi.cpu().numpy()
    bounds = [(lo_np[i], None if math.isinf(hi_np[i]) else hi_np[i]) for i in range(n)] + [(None, None)]
    c = np.zeros(n + 1)
    c[-1] = -1.0
    res = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub), bounds=bounds, method="highs")
    if res.status == 3 or res.status != 0:
        return FutilityResult("unknown", math.inf, "bundle", time.perf_counter() - t0, "concave+valid supergradient")
    Ureg = -float(res.fun)
    U = max(Ureg, tau) if len(majorants) else Ureg
    st = "futile" if Ureg + _margin(Ureg, abs_margin, rel_margin) < tau else "unknown"
    return FutilityResult(st, U, "bundle", time.perf_counter() - t0, "concave+valid supergradient", Ureg)


def relaxation_lp_certificate(problem, tau: float = 0.0, abs_margin: float = 1e-6, rel_margin: float = 1e-6) -> FutilityResult:
    """Prop. 2: U = LP value of the fixed-alpha relaxation. Needs no concavity (network problems only)."""
    from benchmark.betabench.oracle import relaxation_lp
    t0 = time.perf_counter()
    if hasattr(problem, "sd"):
        U = relaxation_lp(problem.sd)["value"]
    elif hasattr(problem, "solve_lp"):  # toy objectives are themselves LP-representable (exact)
        U = problem.solve_lp()[0]
    else:
        U = None
    if U is None:
        return FutilityResult("unknown", math.inf, "relaxation_lp", time.perf_counter() - t0, "none")
    st = "futile" if U + _margin(U, abs_margin, rel_margin) < tau else "unknown"
    return FutilityResult(st, U, "relaxation_lp", time.perf_counter() - t0, "none")


class FutilityMonitor:
    """Runs a chosen certificate every ``every`` evaluations inside an optimizer loop.

    method in {'single_cut', 'region_cut', 'bundle', 'relaxation_lp'}.
    Cut-based methods are only *used* when the problem is structurally concave (meta.concave is True);
    otherwise they report 'unknown' (assumption not met) instead of a possibly unsound answer.
    """

    def __init__(self, method: str = "region_cut", every: int = 5, max_cuts: int = 20, first: int = 1,
                 slater=None):
        self.method, self.every, self.max_cuts, self.first = method, every, max_cuts, first
        self.slater = slater  # optional (n_starts, iters) for the Slater-point search
        self.cuts: List[Tuple[float, Tensor, Tensor]] = []
        self.done_lp = False
        self.config = dict(method=method, every=every, max_cuts=max_cuts, slater=slater)

    def reset(self):
        self.cuts, self.done_lp = [], False

    def observe(self, tr, g: float, s: Tensor, beta: Tensor, k: int):
        p = tr.problem
        if self.method == "bundle":
            self.cuts.append((g, s.detach().clone(), beta.detach().clone()))
            self.cuts = self.cuts[-self.max_cuts:]
        if k + 1 < self.first or (k + 1 - self.first) % self.every != 0:
            return None
        if self.method != "relaxation_lp" and p.meta.concave is not True:
            res = FutilityResult("unknown", math.inf, self.method, 0.0, "concavity not established")
        elif self.method == "single_cut":
            res = single_cut(g, s, beta, p.lower, p.upper, tr.tau)
        elif self.method == "region_cut":
            if self.slater is not None and hasattr(p, "slater_starts"):
                p.slater_starts, p.slater_iters = self.slater
            maj = _majorants(p)
            res = region_cut(g, s, beta, maj, tr.tau) if maj else single_cut(g, s, beta, p.lower, p.upper, tr.tau)
        elif self.method == "bundle":
            res = bundle(self.cuts, p.lower, p.upper, _majorants(p), tr.tau)
        elif self.method == "relaxation_lp":
            if self.done_lp:
                return None
            self.done_lp = True
            res = relaxation_lp_certificate(p, tr.tau)
        else:
            raise ValueError(self.method)
        tr.log(kind="futility", status=res.status, U=res.U, method=res.method, seconds=res.seconds)
        return res


def _majorants(p):
    if hasattr(p, "level_set_majorants"):
        return p.level_set_majorants()
    m = p.level_set_majorant()
    return [m] if m is not None else []


class _TrackerProxy:
    """Forwards to the real Tracker and runs the futility monitor after every true evaluation."""

    def __init__(self, tr, monitor):
        self._tr, self._m, self._k = tr, monitor, 0

    def __getattr__(self, name):
        return getattr(self._tr, name)

    def eval(self, beta):
        g, s = self._tr.eval(beta)
        res = self._m.observe(self._tr, g, s, beta, self._k)
        self._k += 1
        if res is not None and res.status == "futile":
            raise _Futile()
        return g, s


class _Futile(Exception):
    pass


class WithFutility:
    """Attach a FutilityMonitor to any optimizer (e.g. upstream-default Adam) without changing its steps."""

    def __init__(self, inner, monitor: FutilityMonitor, name: Optional[str] = None):
        self.inner, self.monitor = inner, monitor
        self.name = name or f"{inner.name}+{monitor.method}"
        self.config = dict(inner=getattr(inner, "config", {}), futility=monitor.config)

    def run(self, tr, beta):
        from benchmark.betabench.harness import StopOptimization
        self.monitor.reset()
        try:
            self.inner.run(_TrackerProxy(tr, self.monitor), beta)
        except _Futile:
            raise StopOptimization("futile")
