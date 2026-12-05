"""Reference implementation of the fixed-alpha beta-CROWN lower bound g(beta).

Setting (README sec. 1): sequential fully connected ReLU network, box input region
[x_l, x_u], scalar (or a few) linear output specs, *frozen* intermediate pre-activation
bounds, *frozen* lower-relaxation slopes alpha, and per-neuron split constraints.
Only the split multipliers beta >= 0 vary.

Convention (ours, documented in notes/mathematical_assumptions.md):
  * hidden layer i (0-based, i = 0..L-1) has pre-activation z_i = W_i h_{i-1} + b_i, h_i = relu(z_i),
    h_{-1} = x. The output layer is W_L h_{L-1} + b_L; specs are rows of C, margin m = C y + c0.
  * split sign sgn_i[j] in {+1 (active: z>=0), -1 (inactive: z<=0), 0 (unsplit)}.
  * Lagrangian:  m(x) - sum_j beta_j * sgn_j * z_j(x)   <=  m(x)   for every x in the subdomain F.
  * g(beta) = min over the box of the CROWN linear relaxation of that Lagrangian.

Any beta >= 0 gives a valid lower bound on min_{x in F} m(x), provided the intermediate
bounds are valid on F and alpha in [0, 1].

Supergradients: with ``piece="select"`` the relaxation side for unstable neurons is chosen with a
*detached* sign mask, so autograd returns the gradient of one active affine piece (a valid
supergradient whenever g is concave and equals the min over pieces, see notes). With
``piece="clamp"`` the bound is written as auto_LiRPA does (lA.clamp(min=0)*d_l + lA.clamp(max=0)*d_u);
same value, but at exact ties autograd sums both one-sided slopes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import torch
from torch import Tensor


@dataclass
class FCNet:
    """Sequential FC ReLU network: hidden layers 0..L-1 followed by an output layer."""

    weights: List[Tensor]  # W_0..W_L, W_i: (n_i, n_{i-1})
    biases: List[Tensor]

    @property
    def num_hidden(self) -> int:
        return len(self.weights) - 1

    @property
    def hidden_sizes(self) -> List[int]:
        return [w.shape[0] for w in self.weights[:-1]]

    def to(self, dtype=None, device=None) -> "FCNet":
        return FCNet([w.to(dtype=dtype, device=device) for w in self.weights],
                     [b.to(dtype=dtype, device=device) for b in self.biases])

    def forward(self, x: Tensor, return_pre: bool = False):
        pre = []
        h = x
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            z = h @ w.T + b
            pre.append(z)
            h = torch.relu(z)
        y = h @ self.weights[-1].T + self.biases[-1]
        return (y, pre) if return_pre else y

    def with_spec(self, C: Tensor, c0: Optional[Tensor] = None) -> "FCNet":
        """Merge the linear spec m = C y + c0 into the output layer."""
        W = C @ self.weights[-1]
        b = C @ self.biases[-1] + (0 if c0 is None else c0)
        return FCNet(list(self.weights[:-1]) + [W], list(self.biases[:-1]) + [b])


def _relax_params(l: Tensor, u: Tensor, sgn: Tensor):
    """Masks and upper-relaxation slope/intercept per neuron."""
    act = (sgn > 0) | ((sgn == 0) & (l >= 0))
    ina = (sgn < 0) | ((sgn == 0) & (u <= 0))
    ina = ina & ~act
    unst = ~(act | ina)
    denom = torch.where(unst, u - l, torch.ones_like(u))
    s_up = torch.where(unst, u / denom, torch.zeros_like(u))
    return act, ina, unst, s_up


def backward_bound(
    Ws: Sequence[Tensor],
    bs: Sequence[Tensor],
    lowers: Sequence[Tensor],
    uppers: Sequence[Tensor],
    alphas: Sequence[Tensor],
    signs: Sequence[Tensor],
    x_l: Tensor,
    x_u: Tensor,
    betas: Optional[Sequence[Optional[Tensor]]] = None,
    batch: int = 1,
    piece: str = "select",
    return_A: bool = False,
    record: Optional[list] = None,
):
    """Lower bound of the last layer outputs (all rows of Ws[-1]) over the relaxed region.

    Ws/bs: layers 0..K; layers 0..K-1 are ReLU layers with bounds lowers/uppers[i] (n_i,),
    alphas[i] (n_i,) or (S, n_i), signs[i] (n_i,), betas[i] (B, S, n_i) or (B, n_i) or None.
    Returns lb of shape (B, S).
    """
    K = len(Ws) - 1
    W_out, b_out = Ws[-1], bs[-1]
    S = W_out.shape[0]
    A = W_out.unsqueeze(0).expand(batch, S, -1)  # coefficient on h_{K-1}
    const = b_out.unsqueeze(0).expand(batch, S)
    for i in range(K - 1, -1, -1):
        if record is not None:
            record.insert(0, A.detach())  # coefficient on h_i
        l, u, sgn = lowers[i], uppers[i], signs[i]
        act, ina, unst, s_up = _relax_params(l, u, sgn)
        alpha = alphas[i]
        if piece == "select":
            pos = (A.detach() >= 0)
            slope = torch.where(pos, alpha.expand_as(A), s_up.expand_as(A))
            coef = torch.where(unst, A * slope, torch.where(act, A, torch.zeros_like(A)))
            up_used = unst & ~pos
            const = const - (torch.where(up_used, A, torch.zeros_like(A)) * (s_up * l)).sum(-1)
        elif piece == "clamp":
            Ap, An = A.clamp(min=0), A.clamp(max=0)
            coef = torch.where(unst, Ap * alpha + An * s_up, torch.where(act, A, torch.zeros_like(A)))
            const = const - (torch.where(unst, An, torch.zeros_like(A)) * (s_up * l)).sum(-1)
        else:
            raise ValueError(piece)
        if betas is not None and betas[i] is not None:
            bt = betas[i]
            if bt.dim() == 2:
                bt = bt.unsqueeze(1)
            coef = coef - bt * sgn.to(coef.dtype)
        const = const + coef @ bs[i]
        A = coef @ Ws[i]
    xc, xr = (x_u + x_l) / 2, (x_u - x_l) / 2
    lb = const + A @ xc - A.abs() @ xr
    if return_A:
        return lb, A, const
    return lb


def crown_adaptive_alpha(l: Tensor, u: Tensor) -> Tensor:
    """CROWN default lower slope: 1 if u >= -l else 0."""
    return (u >= -l).to(l.dtype)


@dataclass
class Bounds:
    lowers: List[Tensor]
    uppers: List[Tensor]


def compute_interm_bounds(net: FCNet, x_l: Tensor, x_u: Tensor, signs: Optional[Sequence[Tensor]] = None,
                          method: str = "crown") -> Bounds:
    """Layer-by-layer CROWN (or IBP) pre-activation bounds, valid on the subdomain F.

    Split neurons in earlier layers are relaxed as identity/zero (valid on F) and the split layer's
    own bounds are clipped at 0. beta = 0 for intermediate layers (no intermediate beta).
    """
    L = net.num_hidden
    if signs is None:
        signs = [torch.zeros(n, dtype=torch.long, device=x_l.device) for n in net.hidden_sizes]
    lowers, uppers = [], []
    for i in range(L):
        W, b = net.weights[i], net.biases[i]
        if method == "ibp" or i == 0:
            if i == 0:
                hl, hu = x_l, x_u
            else:
                hl, hu = lowers[-1].clamp(min=0), uppers[-1].clamp(min=0)
                hl = torch.where(signs[i - 1] < 0, torch.zeros_like(hl), hl)
                hu = torch.where(signs[i - 1] < 0, torch.zeros_like(hu), hu)
            c, r = (hu + hl) / 2, (hu - hl) / 2
            lo, up = W @ c + b - W.abs() @ r, W @ c + b + W.abs() @ r
        else:
            Ws = list(net.weights[:i]) + [torch.cat([W, -W], 0)]
            bs_ = list(net.biases[:i]) + [torch.cat([b, -b], 0)]
            alphas = [crown_adaptive_alpha(lowers[k], uppers[k]) for k in range(i)]
            lb = backward_bound(Ws, bs_, lowers, uppers, alphas, signs[:i], x_l, x_u)[0]
            n = W.shape[0]
            lo, up = lb[:n], -lb[n:]
            if method == "crown+ibp":
                hl, hu = lowers[-1].clamp(min=0), uppers[-1].clamp(min=0)
                hl = torch.where(signs[i - 1] < 0, torch.zeros_like(hl), hl)
                hu = torch.where(signs[i - 1] < 0, torch.zeros_like(hu), hu)
                c, r = (hu + hl) / 2, (hu - hl) / 2
                lo = torch.maximum(lo, W @ c + b - W.abs() @ r)
                up = torch.minimum(up, W @ c + b + W.abs() @ r)
        sg = signs[i]
        lo = torch.where(sg > 0, lo.clamp(min=0), lo)
        up = torch.where(sg < 0, up.clamp(max=0), up)
        lowers.append(lo)
        uppers.append(up)
    return Bounds(lowers, uppers)


def optimize_alpha(net: FCNet, x_l: Tensor, x_u: Tensor, bounds: Bounds, signs: Sequence[Tensor],
                   iters: int = 100, lr: float = 0.1, betas: Optional[Sequence[Optional[Tensor]]] = None):
    """alpha-CROWN for the final spec(s) with frozen intermediate bounds (Adam, clamp to [0,1]).

    Returns per-layer alpha of shape (S, n_i). Used only to *produce* frozen snapshots.
    """
    S = net.weights[-1].shape[0]
    alphas = [crown_adaptive_alpha(l, u).unsqueeze(0).repeat(S, 1).requires_grad_(True)
              for l, u in zip(bounds.lowers, bounds.uppers)]
    opt = torch.optim.Adam(alphas, lr=lr)
    best = None
    best_alpha = [a.detach().clone() for a in alphas]
    for _ in range(iters):
        lb = backward_bound(net.weights, net.biases, bounds.lowers, bounds.uppers, alphas, signs, x_l, x_u,
                            betas=betas)[0]
        if best is None:
            best = lb.detach().clone()
        improved = lb.detach() > best
        best = torch.where(improved, lb.detach(), best)
        for a, ba in zip(alphas, best_alpha):
            ba[improved] = a.detach()[improved]
        opt.zero_grad()
        (-lb.sum()).backward()
        opt.step()
        with torch.no_grad():
            for a in alphas:
                a.clamp_(0, 1)
    return best_alpha


def alpha_interm_bounds(net: FCNet, x_l: Tensor, x_u: Tensor, iters: int = 20, lr: float = 0.1) -> Bounds:
    """alpha-CROWN intermediate bounds (run 7): for each hidden layer i >= 1, optimise alpha separately for the
    2 n_i specs +-z_i on the truncated network, layer by layer (as alpha-beta-CROWN refines its root bounds).
    Starts from CROWN and only ever tightens."""
    rb = compute_interm_bounds(net, x_l, x_u)
    lowers, uppers = list(rb.lowers), list(rb.uppers)
    zs = [torch.zeros(n, dtype=torch.long, device=x_l.device) for n in net.hidden_sizes]
    for i in range(1, net.num_hidden):
        W, b = net.weights[i], net.biases[i]
        sub = FCNet(list(net.weights[:i]) + [torch.cat([W, -W], 0)], list(net.biases[:i]) + [torch.cat([b, -b], 0)])
        bi = Bounds(lowers[:i], uppers[:i])
        al = optimize_alpha(sub, x_l, x_u, bi, zs[:i], iters=iters, lr=lr)
        with torch.no_grad():
            lb = backward_bound(sub.weights, sub.biases, lowers[:i], uppers[:i], al, zs[:i], x_l, x_u)[0]
        n = W.shape[0]
        lowers[i] = torch.maximum(lowers[i], lb[:n])
        uppers[i] = torch.minimum(uppers[i], -lb[n:])
    return Bounds(lowers, uppers)
