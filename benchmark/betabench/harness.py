"""Shared timing/evaluation harness (README sec. 10A).

All optimizers access the objective through ``Tracker``; it counts every objective/gradient
evaluation (true or smoothed), timestamps it, keeps the best *certified* value (only true g counts),
and enforces the budget. The first time g(beta) >= tau + cert_margin is recorded as the
certification event; with ``stop_on_cert`` the run ends there (target-aware stopping for every method).
"""
from __future__ import annotations

import json
import math
import platform
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import torch
from torch import Tensor

from .problem import BetaProblem


class BudgetExhausted(Exception):
    pass


class Certified(Exception):
    pass


class StopOptimization(Exception):
    """Raised by an optimizer that decides to stop (e.g. certified futility, own iteration cap)."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass
class Budget:
    max_evals: int = 200
    max_time: float = math.inf


@dataclass
class Tracker:
    problem: BetaProblem
    tau: float = 0.0
    budget: Budget = field(default_factory=Budget)
    cert_margin: float = 1e-9
    stop_on_cert: bool = True
    record_trace: bool = True

    def __post_init__(self):
        self.n_evals = 0
        self.n_smooth_evals = 0
        self.best_g = -math.inf
        self.best_beta: Optional[Tensor] = None
        self.first_cert_time: Optional[float] = None
        self.first_cert_eval: Optional[int] = None
        self.initial_g: Optional[float] = None
        self.trace: List[tuple] = []  # (eval_idx, t, g_true or nan, kind)
        self.events: List[Dict[str, Any]] = []
        self.feasibility_violations = 0
        self.nonfinite = 0
        self.t0 = time.perf_counter()

    # ---------------------------------------------------------------------------------------
    def elapsed(self) -> float:
        if self.problem.device != "cpu" and torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.perf_counter() - self.t0

    def _check_budget(self):
        if self.n_evals >= self.budget.max_evals or self.elapsed() >= self.budget.max_time:
            raise BudgetExhausted()

    def _register(self, beta: Tensor, g: float, kind: str):
        if not self.problem.is_feasible(beta, tol=0.0):
            self.feasibility_violations += 1
            g = -math.inf  # infeasible multipliers never certify
        if not math.isfinite(g) and not (g == math.inf):
            self.nonfinite += 1
            g = -math.inf
        t = self.elapsed()
        if self.initial_g is None:
            self.initial_g = g
        if g > self.best_g:
            self.best_g, self.best_beta = g, beta.detach().clone()
        if self.record_trace:
            self.trace.append((self.n_evals, t, g, kind))
        if self.first_cert_time is None and g >= self.tau + self.cert_margin:
            self.first_cert_time, self.first_cert_eval = t, self.n_evals
            if self.stop_on_cert:
                raise Certified()

    def eval(self, beta: Tensor):
        """True certified g(beta) and supergradient. Counts one evaluation."""
        self._check_budget()
        g, s = self.problem.value_grad(beta)
        self.n_evals += 1
        if not bool(torch.isfinite(s).all()):
            self.nonfinite += 1
        self._register(beta, g, "true")
        return g, s

    def eval_smoothed(self, beta: Tensor, mu: float):
        """(g, g_mu, grad g_mu) in one pass. Counts one evaluation; only g can certify."""
        self._check_budget()
        g, gm, s = self.problem.smoothed_value_grad(beta, mu)
        self.n_evals += 1
        self.n_smooth_evals += 1
        self._register(beta, g, "smooth")
        return g, gm, s

    def log(self, **kw):
        kw["eval"] = self.n_evals
        self.events.append(kw)


def run_optimizer(opt, problem: BetaProblem, tau: float = 0.0, budget: Optional[Budget] = None,
                  beta0: Optional[Tensor] = None, cert_margin: float = 1e-9, stop_on_cert: bool = True,
                  seed: int = 0, record_trace: bool = True) -> Dict[str, Any]:
    """Run ``opt.run(tracker, beta0)`` and return a README-style experiment record."""
    torch.manual_seed(seed)
    if hasattr(problem, "reset_cache"):
        problem.reset_cache()
    budget = budget or Budget()
    beta0 = problem.init_beta() if beta0 is None else problem.project(beta0)
    tr = Tracker(problem, tau, budget, cert_margin, stop_on_cert, record_trace)
    outcome, reason = "budget", None
    try:
        opt.run(tr, beta0.clone())
        outcome = "stopped"
    except Certified:
        outcome = "certified"
    except BudgetExhausted:
        outcome = "budget"
    except StopOptimization as e:
        outcome, reason = "stopped", e.reason
    total_time = tr.elapsed()
    if outcome != "certified" and tr.first_cert_time is not None:
        outcome = "certified"
    meta = problem.meta
    g0 = tr.initial_g
    rec = dict(
        optimizer=opt.name, optimizer_config=getattr(opt, "config", {}), instance_id=meta.name,
        family=meta.family, split=meta.split, seed=seed, device=str(problem.device),
        dtype=str(problem.dtype).replace("torch.", ""), dim=problem.dim, tau=tau,
        num_objective_evals=tr.n_evals, num_smoothed_evals=tr.n_smooth_evals,
        time_seconds=total_time, initial_g=g0, best_certified_g=tr.best_g,
        first_positive_time_seconds=tr.first_cert_time, first_positive_eval=tr.first_cert_eval,
        outcome=outcome, stop_reason=reason, g_star=meta.g_star, g_star_upper=meta.g_star_upper,
        status=meta.status(tau, g0), concave_structural=meta.concave,
        feasibility_violations=tr.feasibility_violations, nonfinite=tr.nonfinite,
        events=tr.events,
    )
    fut = [e for e in tr.events if e.get("kind") == "futility"]
    rec["futility_certificate_status"] = fut[-1]["status"] if fut else "not_run"
    rec["futility_upper_bound"] = fut[-1].get("U") if fut else None
    rec["events"] = [e for e in tr.events if e.get("kind") != "step"]
    if record_trace:
        rec["trace"] = [(i, round(t, 7), g) for i, t, g, _ in tr.trace]
        rec["step_events"] = [e for e in tr.events if e.get("kind") == "step"]
    rec["best_beta"] = tr.best_beta  # tensor; dropped by scripts before writing JSONL
    return rec


def environment_manifest() -> Dict[str, Any]:
    import numpy, scipy
    m = dict(python=platform.python_version(), platform=platform.platform(), torch=torch.__version__,
             numpy=numpy.__version__, scipy=scipy.__version__, cpu=platform.processor() or platform.machine(),
             cuda=torch.version.cuda, time=time.strftime("%Y-%m-%d %H:%M:%S"))
    if torch.cuda.is_available():
        m["gpu"] = torch.cuda.get_device_name(0)
    return m


def write_jsonl(records, path):
    with open(path, "a") as f:
        for r in records:
            f.write(json.dumps(r, default=_json_default) + "\n")


def _json_default(o):
    if isinstance(o, Tensor):
        return o.tolist()
    if isinstance(o, float) and not math.isfinite(o):
        return str(o)
    return str(o)
