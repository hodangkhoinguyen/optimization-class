"""Named optimizer configurations shared by all experiment scripts.

Baselines live in baselines/optimizers.py, candidate methods in tool/. Tuned entries are filled in by
scripts/tune.py on the *val* split (results/tables/tuned_*.json) and fall back to defaults otherwise.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines.optimizers import AdamBeta, ProjectedSubgradient, abcrown_default, abcrown_mnistfc, abcrown_mnistfc_joint, neuralsat_default  # noqa: E402
from tool.futility import FutilityMonitor, WithFutility  # noqa: E402
from tool.hybrid import AdamThenPolyak, PolyakThenAdam  # noqa: E402
from tool.polyak import Polyak, PolyakRestart  # noqa: E402
from tool.level import TargetLevel  # noqa: E402
from tool.extrapolation import BoldDriver  # noqa: E402
from tool.fastlevel import ExactFastLevel, FastLevel  # noqa: E402
from tool.smoothing import SmoothAGD  # noqa: E402


def _tuned(key, default):
    f = ROOT / "results" / "tables" / f"tuned_{key}.json"
    if f.exists():
        return json.loads(f.read_text())
    return default


def build(name: str, suite: str = "toy"):
    """Return a fresh optimizer instance for ``name``."""
    t = lambda k, d: _tuned(f"{suite}_{k}", d)
    table = {
        # ---- baselines --------------------------------------------------------------------
        "adam_abcrown_default": lambda: abcrown_default(),
        "adam_abcrown_uncapped": lambda: abcrown_default(iterations=None, name="adam_abcrown_uncapped"),
        "adam_neuralsat_default": lambda: neuralsat_default(),
        "adam_abcrown_mnistfc": lambda: abcrown_mnistfc(),
        "adam_abcrown_mnistfc_joint": lambda: abcrown_mnistfc_joint(),
        "adam_abcrown_mnistfc_uncapped": lambda: abcrown_mnistfc(iterations=None, early_stop_patience=None,
                                                                 name="adam_abcrown_mnistfc_uncapped"),
        "adam_tuned": lambda: AdamBeta(**{**t("adam", dict(lr=0.05, lr_decay=0.98)), "name": "adam_tuned"}),
        "subgrad_sqrt": lambda: ProjectedSubgradient(c=1.0, name="subgrad_sqrt"),
        "subgrad_tuned": lambda: ProjectedSubgradient(**{**t("subgrad", dict(c=1.0)), "name": "subgrad_tuned"}),
        # ---- tool: Polyak -----------------------------------------------------------------
        "polyak_t0": lambda: Polyak(delta=0.0, name="polyak_t0"),                       # README formula
        "polyak_d0.1": lambda: Polyak(delta=0.1, name="polyak_d0.1"),                   # margin target
        "polyak_d0.5": lambda: Polyak(delta=0.5, name="polyak_d0.5"),
        "polyak_d1": lambda: Polyak(delta=1.0, name="polyak_d1"),
        "polyak_d0.5_lam1.5": lambda: Polyak(delta=0.5, lam=1.5, name="polyak_d0.5_lam1.5"),
        "polyak_d0.5_lam0.5": lambda: Polyak(delta=0.5, lam=0.5, name="polyak_d0.5_lam0.5"),
        "polyak_d0.5_stall": lambda: Polyak(delta=0.5, stall=5, name="polyak_d0.5_stall"),
        "polyak_tuned": lambda: Polyak(**{**t("polyak", dict(delta=0.5)), "name": "polyak_tuned"}),
        "polyak_cfm_d0.5": lambda: Polyak(delta=0.5, deflect=1.5, name="polyak_cfm_d0.5"),
        "polyak_cfm_tuned": lambda: Polyak(**{**t("polyak_cfm", dict(delta=0.5, deflect=1.5)), "name": "polyak_cfm_tuned"}),
        # ---- tool: Polyak + certified futility ----------------------------------------------
        "polyak_d0.5+single_cut": lambda: Polyak(delta=0.5, futility=FutilityMonitor("single_cut", every=1),
                                                 name="polyak_d0.5+single_cut"),
        "polyak_d0.5+region_cut": lambda: Polyak(delta=0.5, futility=FutilityMonitor("region_cut", every=1),
                                                 name="polyak_d0.5+region_cut"),
        "polyak_d0.5+bundle": lambda: Polyak(delta=0.5, futility=FutilityMonitor("bundle", every=5),
                                             name="polyak_d0.5+bundle"),
        "polyak_d0.5+lp": lambda: Polyak(delta=0.5, futility=FutilityMonitor("relaxation_lp", every=10 ** 9, first=1),
                                         name="polyak_d0.5+lp"),
        "polyak_d0.5+region_cut_fast": lambda: Polyak(delta=0.5, futility=FutilityMonitor(
            "region_cut", every=1, slater=(1, 25)), name="polyak_d0.5+region_cut_fast"),
        "adam_abcrown_mnistfc+single_cut": lambda: WithFutility(abcrown_mnistfc(), FutilityMonitor("single_cut", every=1)),
        "adam_neuralsat_default+single_cut": lambda: WithFutility(neuralsat_default(), FutilityMonitor("single_cut", every=1)),
        "adam_neuralsat_default+region_cut_fast": lambda: WithFutility(
            neuralsat_default(), FutilityMonitor("region_cut", every=1, slater=(1, 25)),
            name="adam_neuralsat_default+region_cut_fast"),
        # ---- tool: run-2 candidates ----------------------------------------------------------
        "level_d1_m10": lambda: TargetLevel(delta=1.0, bundle_size=10, name="level_d1_m10"),
        "level_d0.5_m10": lambda: TargetLevel(delta=0.5, bundle_size=10, name="level_d0.5_m10"),
        "level_d1_m3": lambda: TargetLevel(delta=1.0, bundle_size=3, name="level_d1_m3"),
        "bold_adam": lambda: BoldDriver(direction="adam", m0=0.1, name="bold_adam"),
        "bold_polyak": lambda: BoldDriver(direction="polyak", m0=1.0, name="bold_polyak"),
        "polyak_d1_adamprec": lambda: Polyak(delta=1.0, precond="adam", name="polyak_d1_adamprec"),
        "polyak_d0.5_adamprec": lambda: Polyak(delta=0.5, precond="adam", name="polyak_d0.5_adamprec"),
        "polyak_restart": lambda: PolyakRestart(delta0=1.0, N0=4, restart_from="theory", name="polyak_restart"),
        "polyak_restart_best": lambda: PolyakRestart(delta0=1.0, N0=4, restart_from="best", name="polyak_restart_best"),
        "bold_adam+single_cut": lambda: WithFutility(BoldDriver(direction="adam", m0=0.1, name="bold_adam"),
                                                     FutilityMonitor("single_cut", every=1)),
        # ---- tool: run-3 cheap level method -------------------------------------------------
        "fastlevel_d1_m3": lambda: FastLevel(delta=1.0, bundle_size=3, name="fastlevel_d1_m3"),
        "fastlevel_d1_m5": lambda: FastLevel(delta=1.0, bundle_size=5, name="fastlevel_d1_m5"),
        "fastlevel_d1_m10": lambda: FastLevel(delta=1.0, bundle_size=10, name="fastlevel_d1_m10"),
        "fastlevel_d1_m3_nostall": lambda: FastLevel(delta=1.0, bundle_size=3, stall=None, name="fastlevel_d1_m3_nostall"),
        "fastlevel_d1_m3_lp5": lambda: FastLevel(delta=1.0, bundle_size=3, lp_every=5, name="fastlevel_d1_m3_lp5"),
        "fastlevel_d0.5_m3": lambda: FastLevel(delta=0.5, bundle_size=3, name="fastlevel_d0.5_m3"),
        "fastlevel_d2_m3": lambda: FastLevel(delta=2.0, bundle_size=3, name="fastlevel_d2_m3"),
        "fastlevel_d1_m3_nofut": lambda: FastLevel(delta=1.0, bundle_size=3, futility=False, name="fastlevel_d1_m3_nofut"),
        "xlevel_d1_m3": lambda: ExactFastLevel(delta=1.0, bundle_size=3, stall=None, name="xlevel_d1_m3"),
        "xlevel_d1_m10": lambda: ExactFastLevel(delta=1.0, bundle_size=10, stall=None, name="xlevel_d1_m10"),
        "xlevel_best_m3": lambda: ExactFastLevel(delta=1.0, bundle_size=3, stall=None, center="best",
                                                 name="xlevel_best_m3"),
        "xlevel_best_m10": lambda: ExactFastLevel(delta=1.0, bundle_size=10, stall=None, center="best",
                                                  name="xlevel_best_m10"),
        "xlevel_d1_m3_assume": lambda: ExactFastLevel(delta=1.0, bundle_size=3, stall=None, assume_concave=True,
                                                      name="xlevel_d1_m3_assume"),
        "xlevel_d2_m3": lambda: ExactFastLevel(delta=2.0, bundle_size=3, stall=None, name="xlevel_d2_m3"),
        "xlevel_d1_m3_stall": lambda: ExactFastLevel(delta=1.0, bundle_size=3, stall=3, name="xlevel_d1_m3_stall"),
        # ---- tool: smoothing ----------------------------------------------------------------
        "smooth_agd_r0.05": lambda: SmoothAGD(rho=0.05, name="smooth_agd_r0.05"),
        "smooth_agd_r0.01": lambda: SmoothAGD(rho=0.01, name="smooth_agd_r0.01"),
        "smooth_agd_cont": lambda: SmoothAGD(rho=0.2, mu_mode="cont", k0=15, name="smooth_agd_cont"),
        "smooth_gd_r0.05": lambda: SmoothAGD(rho=0.05, accelerate=False, name="smooth_gd_r0.05"),
        # ---- tool: hybrids ------------------------------------------------------------------
        "polyak_then_adam": lambda: PolyakThenAdam(delta=0.5, name="polyak_then_adam"),
        "adam_then_polyak": lambda: AdamThenPolyak(delta=0.5, name="adam_then_polyak"),
    }
    return table[name]()


BASELINES = ["adam_abcrown_default", "adam_abcrown_uncapped", "adam_neuralsat_default", "adam_abcrown_mnistfc",
             "adam_abcrown_mnistfc_uncapped", "adam_tuned",
             "subgrad_sqrt", "subgrad_tuned"]
TOOL = ["polyak_t0", "polyak_d0.1", "polyak_d0.5", "polyak_d1", "polyak_d0.5_lam1.5", "polyak_d0.5_lam0.5",
        "polyak_d0.5_stall", "polyak_tuned", "polyak_cfm_d0.5", "polyak_cfm_tuned", "polyak_d0.5+single_cut", "polyak_d0.5+region_cut", "polyak_d0.5+bundle",
        "polyak_d0.5+lp", "smooth_agd_r0.05", "smooth_agd_r0.01", "smooth_agd_cont", "smooth_gd_r0.05",
        "polyak_then_adam", "adam_then_polyak"]
