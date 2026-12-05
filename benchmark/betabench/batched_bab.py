"""Batched GPU BaB (our own mini-verifier, abcrown-style; NOT alpha-beta-CROWN).

Like alpha-beta-CROWN's default BaB on fully connected nets:
- intermediate bounds are the root's, clipped at split neurons (fix_interm_bounds; interm="root");
- alphas are the root alpha-CROWN optimum (frozen);
- each round pops the ``batch`` worst-bound domains, branches each on its BaBSR-best neuron, and bounds
  all children at once with a batched beta optimiser (children warm-start from the parent's beta);
- children with best bound >= tau + margin are closed; the rest go back to the frontier.
Only the beta optimiser differs between runs.
check_leaves=True (run 6): a fully split leaf left open is checked for a counterexample, first at beta-CROWN's
primal input x* of its best beta (batched, on the real network), then by the exact leaf LP (CPU, up to
``leaf_lp_budget`` per run). A confirmed counterexample ends the run as "falsified".
lp_close_leaves=True (run 7c): a leaf whose exact LP is infeasible or has min >= tau + 1e-6 is closed (as a
verifier with an LP/MIP leaf solver would); leaves left unresolved make the result "unknown".
"""
from __future__ import annotations

import math
import time
from typing import Dict

import torch

from .batched import SubdomainBatch, value_grad_tensors
from .crown import FCNet, _relax_params, alpha_interm_bounds, compute_interm_bounds, optimize_alpha, backward_bound
from .leaf import leaf_lp, margin


def _clip_bounds(rl, ru, signs):
    lo = [torch.where(s > 0, l.clamp(min=0), l) for l, s in zip(rl, signs)]
    up = [torch.where(s < 0, u.clamp(max=0), u) for u, s in zip(ru, signs)]
    return lo, up


def _babsr(Ws, bs, c, lowers, uppers, alphas, signs, x_l, x_u):
    """BaBSR-like score |A_j| u(-l)/(u-l) at beta = 0 for unstable unsplit neurons; (B, D) with -inf elsewhere."""
    A = c
    scores = []
    for i in range(len(Ws) - 1, -1, -1):
        l, u, sgn = lowers[i], uppers[i], signs[i]
        act, ina, unst, s_up = _relax_params(l, u, sgn)
        sc = A.abs() * (u * (-l)) / (u - l).clamp(min=1e-12)
        scores.insert(0, torch.where(unst, sc, torch.full_like(sc, -math.inf)))
        pos = A >= 0
        coef = torch.where(unst, A * torch.where(pos, alphas[i], s_up), torch.where(act, A, torch.zeros_like(A)))
        A = coef @ Ws[i]
    return torch.cat(scores, 1)


def _concave(signs, lowers, uppers):
    """Prop. 1 per domain (batched)."""
    L = len(signs)
    B = signs[0].shape[0]
    dev = signs[0].device
    has_split = torch.stack([(s != 0).any(1) for s in signs], 1)                     # (B, L)
    unst = torch.stack([(_relax_params(l, u, s)[2]).any(1) for l, u, s in zip(lowers, uppers, signs)], 1)
    idx = torch.arange(L, device=dev)
    j = torch.where(has_split, idx, torch.full_like(idx, -1)).max(1).values           # deepest split layer
    below = idx[None, :] < j[:, None]
    lay = unst & below                                                                  # unstable unsplit below j
    n = lay.sum(1)
    istar = torch.where(lay, idx, torch.full_like(idx, L)).min(1).values
    lower_than_istar = idx[None, :] < istar[:, None]
    clean = ~((has_split | unst) & lower_than_istar).any(1)
    return (n == 0) | ((n == 1) & clean)


def run_batched_bab(net: FCNet, x_l, x_u, make_opt, tau: float = 0.0, batch: int = 1024, time_limit: float = 60.0,
                    device="cuda", dtype=torch.float32, cert_margin: float = 1e-9, name: str = "inst",
                    max_domains: int = 10 ** 9, leaf_sink: list = None, check_leaves: bool = False,
                    leaf_lp_budget: int = 0, lp_close_leaves: bool = False, interm: str = "crown",
                    batch_sink=None) -> Dict:
    """batch_sink: optional callable(batch, beta0, concave_mask) given every child batch before it is optimised
    (run 10 concavity probe); it must not modify its arguments."""
    t0 = time.perf_counter()
    net64 = net.to(torch.float64, "cpu")
    xl64, xu64 = x_l.double().cpu(), x_u.double().cpu()
    # root intermediate bounds: plain CROWN, or alpha-CROWN refined as in alpha-beta-CROWN (interm="alpha", run 7)
    rb = compute_interm_bounds(net64, xl64, xu64) if interm == "crown" else alpha_interm_bounds(net64, xl64, xu64,
                                                                                                iters=30)
    L = net64.num_hidden
    zs = [torch.zeros(n, dtype=torch.long) for n in net64.hidden_sizes]
    ra = [a[0] for a in optimize_alpha(net64, xl64, xu64, rb, zs)]
    root_lb = float(backward_bound(net64.weights, net64.biases, rb.lowers, rb.uppers, ra, zs, xl64, xu64)[0, 0])
    st = dict(instance=name, root_lb=root_lb, domains=0, closed=0, futile_stops=0, rounds=0, opt_time=0.0,
              subdomain_evals=0, leaves_open=0, max_frontier=1, opt_iters=0, first_leaf_time=None, leaf_lps=0,
              leaf_lp_closed=0)
    if root_lb >= tau + cert_margin:
        st.update(result="verified", time=time.perf_counter() - t0)
        return st
    f = lambda t: t.to(device=device, dtype=dtype)  # noqa: E731
    Ws, bs = [f(w) for w in net64.weights[:L]], [f(b) for b in net64.biases[:L]]
    c, c0 = f(net64.weights[L][0]), f(net64.biases[L][0])
    rl, ru, al = [f(t) for t in rb.lowers], [f(t) for t in rb.uppers], [f(a) for a in ra]
    xl, xu = f(xl64), f(xu64)
    sizes = net64.hidden_sizes
    D = sum(sizes)
    # frontier: signs (N, D) int8, beta on the split coordinates only (N, Kf; see _compact), lb (N,)
    F_sign = torch.zeros(1, D, dtype=torch.int8, device=device)
    F_beta = torch.zeros(1, 1, dtype=dtype, device=device)
    F_lb = torch.tensor([root_lb], dtype=dtype, device=device)
    result = "verified"
    try:
        while F_lb.numel() > 0:
            if time.perf_counter() - t0 > time_limit or st["domains"] >= max_domains:
                result = "timeout"
                break
            st["rounds"] += 1
            k = min(batch, F_lb.numel())
            sel = torch.topk(-F_lb, k).indices                     # worst bounds first
            keep = torch.ones(F_lb.numel(), dtype=torch.bool, device=device)
            keep[sel] = False
            P_sign, P_beta = F_sign[sel], _dense(F_sign[sel], F_beta[sel], D)
            F_sign, F_beta, F_lb = F_sign[keep], F_beta[keep], F_lb[keep]
            psg = list(torch.split(P_sign.long(), sizes, 1))
            plo, pup = _clip_bounds([l.expand(k, -1) for l in rl], [u.expand(k, -1) for u in ru], psg)
            sc = _babsr(Ws, bs, c.expand(k, -1), plo, pup, [a.expand(k, -1) for a in al], psg, xl, xu)
            best, j = sc.max(1)
            leaf = torch.isinf(best)
            if bool(leaf.any()):
                st["leaves_open"] += int(leaf.sum())
                if st["first_leaf_time"] is None:
                    st["first_leaf_time"] = time.perf_counter() - t0
                if leaf_sink is not None:  # debugging: keep the unclosed fully split leaves
                    leaf_sink.extend(zip(P_sign[leaf].cpu(), P_beta[leaf].cpu()))
                unresolved = int(leaf.sum())
                if check_leaves:
                    cex, n_closed = _check_leaves(st, net64, rb, Ws, bs, c, c0, rl, ru, al, xl, xu, xl64, xu64,
                                                  sizes, P_sign[leaf], P_beta[leaf], leaf_lp_budget, tau,
                                                  lp_close_leaves)
                    if cex is not None:
                        st.update(cex_via=cex[0], cex_margin=cex[1], cex_time=time.perf_counter() - t0,
                                  cex_x=cex[2])  # witness input (float64 list), checked by scripts/check_cex.py
                        result = "falsified"
                        break
                    unresolved -= n_closed
                    st["leaf_lp_closed"] += n_closed
                if unresolved > 0:
                    result = "unknown"
                P_sign, P_beta, j = P_sign[~leaf], P_beta[~leaf], j[~leaf]
                k = int((~leaf).sum())
                if k == 0:
                    continue
            C_sign = P_sign.repeat(2, 1)
            C_sign[torch.arange(2 * k, device=device), j.repeat(2)] = torch.cat(
                [torch.ones(k, dtype=torch.int8, device=device), -torch.ones(k, dtype=torch.int8, device=device)])
            C_beta = P_beta.repeat(2, 1)
            C_beta[torch.arange(2 * k, device=device), j.repeat(2)] = 0
            csg = list(torch.split(C_sign.long(), sizes, 1))
            clo, cup = _clip_bounds([l.expand(2 * k, -1) for l in rl], [u.expand(2 * k, -1) for u in ru], csg)
            bt = SubdomainBatch(Ws, bs, c.expand(2 * k, -1), c0.expand(2 * k), clo, cup,
                                [a.expand(2 * k, -1) for a in al], csg, xl.expand(2 * k, -1), xu.expand(2 * k, -1),
                                [""] * (2 * k))
            opt = make_opt()
            if batch_sink is not None:
                batch_sink(bt, C_beta, _concave(csg, clo, cup))
            kw = {"concave": _concave(csg, clo, cup)} if hasattr(opt, "assume_concave") else {}
            r = opt.run(bt, C_beta, tau=tau, cert_margin=cert_margin, **kw)
            st["domains"] += 2 * k
            st["opt_time"] += r["seconds"]
            st["subdomain_evals"] += r["subdomain_evals"]
            st["opt_iters"] += r["iterations"]  # batched iterations (a round costs ~ iterations on a launch-bound GPU)
            closed = r["closed"].to(device)
            st["closed"] += int(closed.sum())
            st["futile_stops"] += int(r["futile"].sum())
            open_ = ~closed
            bb = r["best_g"].to(device=device, dtype=dtype)
            F_sign = torch.cat([F_sign, C_sign[open_]])
            new = _compact(C_sign[open_], r_best_beta(r, C_beta)[open_].to(dtype))
            Kf = max(F_beta.shape[1], new.shape[1])
            F_beta = torch.cat([_pad_cols(F_beta, Kf), _pad_cols(new, Kf)])
            F_lb = torch.cat([F_lb, bb[open_]])
            st["max_frontier"] = max(st["max_frontier"], F_lb.numel())
    except torch.OutOfMemoryError:
        result = "oom"
        F_sign = F_beta = None
        torch.cuda.empty_cache()
    if result in ("verified", "unknown") and F_lb.numel() > 0:
        result = "timeout"
    st.update(result=result, open=int(F_lb.numel()), time=time.perf_counter() - t0)
    return st


def _check_leaves(st, net64, rb, Ws, bs, c, c0, rl, ru, al, xl, xu, xl64, xu64, sizes, lsign, lbeta, budget,
                  tau=0.0, lp_close=False):
    """Counterexample search on open fully split leaves: primal inputs first, then exact LPs (budgeted).
    Returns ((via, margin) or None, number of leaves the LP closed (only with lp_close))."""
    n = lsign.shape[0]
    sg = list(torch.split(lsign.long(), sizes, 1))
    lo, up = _clip_bounds([l.expand(n, -1) for l in rl], [u.expand(n, -1) for u in ru], sg)
    _, _, xs = value_grad_tensors(Ws, bs, c.expand(n, -1), c0.expand(n), lo, up, [a.expand(n, -1) for a in al], sg,
                                  xl.expand(n, -1), xu.expand(n, -1), lbeta, primal=True)
    x64 = torch.max(torch.min(xs.double().cpu(), xu64.flatten()), xl64.flatten())
    mg = margin(net64, x64)
    if bool((mg < 0).any()):
        k = int(mg.argmin())
        return ("primal", float(mg[k]), x64[k].tolist()), 0
    closed = 0
    for row in lsign[: max(0, budget - st["leaf_lps"])].cpu().numpy().astype("int64"):
        st["leaf_lps"] += 1
        r = leaf_lp(net64, rb, row, xl64.flatten(), xu64.flatten())
        if r["kind"] == "counterexample":
            return ("lp", r["real_margin"], r["x"].tolist()), closed
        if lp_close and (r["kind"] == "infeasible" or r["lp_min"] >= tau + 1e-6):
            closed += 1
    return None, closed


def _split_order(sign):
    """(N, D) int8 split signs -> column order with the split coordinates first (ascending, stable)."""
    return torch.argsort((sign == 0).to(torch.int8), dim=1, stable=True)


def _compact(sign, beta):
    """Dense beta (zero off the splits) -> values on the split coordinates, (N, max #splits)."""
    K = max(int((sign != 0).sum(1).max()) if sign.shape[0] else 0, 1)
    return torch.gather(beta, 1, _split_order(sign)[:, :K])


def _dense(sign, vals, D):
    """Inverse of _compact (exact)."""
    o = _split_order(sign)[:, :vals.shape[1]]
    return torch.zeros(sign.shape[0], D, dtype=vals.dtype, device=vals.device).scatter(1, o, vals)


def _pad_cols(t, K):
    return t if t.shape[1] == K else torch.cat([t, t.new_zeros(t.shape[0], K - t.shape[1])], 1)


def r_best_beta(r, fallback):
    b = r.get("best_beta_t")
    return fallback if b is None else b
