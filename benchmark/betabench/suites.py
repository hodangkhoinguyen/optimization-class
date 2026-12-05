"""Load frozen suites written by scripts/make_suites.py into BetaProblem objects."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List, Optional, Tuple

import torch

from .problem import ProblemMeta
from .subdomain import CrownAlphaBetaProblem, CrownBetaProblem, Subdomain

SUITES = Path(__file__).resolve().parents[1] / "suites"


def load_suite(name: str, split: Optional[str] = None, beta0: str = "warm", device="cpu", dtype=torch.float64,
               variables: str = "beta") -> List[Tuple[CrownBetaProblem, torch.Tensor, dict]]:
    """Returns [(problem, beta0, entry)]. beta0='warm' uses the BaB warm start, 'zero' uses 0.

    variables='alpha_top': optimise (beta, alpha of the top hidden layer) jointly (CrownAlphaBetaProblem),
    starting from the suite's alpha. g* comes from the sidecar ``<name>.alpha_top.json`` written by
    ``scripts/alpha_headroom.py`` (exact top-layer-free LP), if present."""
    blob = torch.load(SUITES / f"{name}.pt", weights_only=False)
    side = {}
    if variables == "alpha_top" and (SUITES / f"{name}.alpha_top.json").exists():
        side = json.loads((SUITES / f"{name}.alpha_top.json").read_text())
    nets = blob["nets"]
    out = []
    for e in blob["entries"]:
        if split is not None and e["split"] != split:
            continue
        W, b = nets[e["sd"]["net_key"]]
        sd = Subdomain.from_state_dict({**e["sd"], "W": W, "b": b})
        lpv = e.get("lp_value")
        exact = bool(e.get("lp_exact"))
        if variables == "alpha_top":
            lpv, exact = side.get(e["name"], (None, False))
        meta = ProblemMeta(name=e["name"], family=e["family"], g_star=lpv if exact else None,
                           g_star_upper=None if exact else lpv, beta_star=e.get("beta_star"),
                           concave=bool(e.get("concave")), split=e["split"],
                           extra=dict(instance=e["instance"], depth=e.get("depth", sd.num_splits)))
        if variables == "alpha_top":
            p = CrownAlphaBetaProblem(sd, meta=meta, device=device, dtype=dtype)
            b = e["beta0"] if beta0 == "warm" else torch.zeros(p.n_beta, dtype=dtype)
            b0 = torch.cat([b.to(dtype), p.alpha0().cpu().to(dtype)])
        else:
            p = CrownBetaProblem(sd, meta=meta, device=device, dtype=dtype)
            b0 = e["beta0"] if beta0 == "warm" else torch.zeros(p.dim, dtype=dtype)
        out.append((p, b0.to(device=device, dtype=dtype), e))
    return out
