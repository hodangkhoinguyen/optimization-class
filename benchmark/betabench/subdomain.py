"""Frozen BaB subdomains for FC ReLU networks and the beta-problem built on them."""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

from .crown import (Bounds, FCNet, backward_bound, compute_interm_bounds, crown_adaptive_alpha,
                    optimize_alpha, _relax_params)
from .problem import BetaProblem, ProblemMeta
from .toy import huber, huber_grad


@dataclass
class Subdomain:
    """Everything needed to evaluate g(beta) for one subdomain and one scalar spec (frozen)."""

    net: FCNet                    # spec already merged: last layer has a single row
    x_l: Tensor
    x_u: Tensor
    signs: List[Tensor]           # per hidden layer, int in {-1,0,1}
    bounds: Bounds                # frozen pre-activation bounds valid on F
    alphas: List[Tensor]          # per hidden layer (n_i,), frozen lower slopes in [0,1]
    info: Dict = field(default_factory=dict)

    @property
    def split_index(self) -> List[Tuple[int, int]]:
        return [(i, int(j)) for i, s in enumerate(self.signs) for j in torch.nonzero(s).flatten()]

    @property
    def num_splits(self) -> int:
        return sum(int((s != 0).sum()) for s in self.signs)

    def deepest_split_layer(self) -> int:
        d = -1
        for i, s in enumerate(self.signs):
            if bool((s != 0).any()):
                d = i
        return d

    def unstable_unsplit(self, i: int) -> Tensor:
        _, _, unst, _ = _relax_params(self.bounds.lowers[i], self.bounds.uppers[i], self.signs[i])
        return unst

    def top_alpha_index(self) -> Tensor:
        """Top-hidden-layer neurons whose alpha matters: unstable, unsplit, positive (fixed) output coefficient."""
        top = self.net.num_hidden - 1
        return torch.nonzero(self.unstable_unsplit(top) & (self.net.weights[-1][0] > 0)).flatten()

    def structurally_concave(self, top_alpha: bool = False) -> bool:
        """Sufficient condition (notes/mathematical_assumptions.md, Prop. 1) for concavity of g in beta.

        beta enters the coefficients of layers below the deepest split layer j. g is concave if at
        most one such layer i* has unstable unsplit neurons (beta-dependent relaxation choice) and every
        layer below i* has neither splits nor unstable neurons (so z_{i*} is affine in x and its bounds
        hold on the whole box).

        ``top_alpha``: the condition for joint concavity in (beta, alpha of the top hidden layer). Those
        alphas enter the coefficient of z_top affinely (its sign is fixed by the output row), exactly like
        a split at the top layer, so j becomes the top layer.
        """
        j = self.deepest_split_layer()
        if top_alpha and len(self.top_alpha_index()):
            j = self.net.num_hidden - 1
        layers = [i for i in range(j) if bool(self.unstable_unsplit(i).any())]
        if len(layers) == 0:
            return True
        if len(layers) > 1:
            return False
        i_star = layers[0]
        for k in range(i_star):
            if bool((self.signs[k] != 0).any()) or bool(self.unstable_unsplit(k).any()):
                return False
        return True

    def to(self, dtype=None, device=None) -> "Subdomain":
        f = lambda t: t.to(dtype=dtype, device=device) if t.is_floating_point() else t.to(device=device)
        return Subdomain(self.net.to(dtype, device), f(self.x_l), f(self.x_u), [s.to(device) for s in self.signs],
                         Bounds([f(t) for t in self.bounds.lowers], [f(t) for t in self.bounds.uppers]),
                         [f(a) for a in self.alphas], dict(self.info))

    def state_dict(self):
        return dict(W=self.net.weights, b=self.net.biases, x_l=self.x_l, x_u=self.x_u, signs=self.signs,
                    lowers=self.bounds.lowers, uppers=self.bounds.uppers, alphas=self.alphas, info=self.info)

    @staticmethod
    def from_state_dict(d) -> "Subdomain":
        return Subdomain(FCNet(list(d["W"]), list(d["b"])), d["x_l"], d["x_u"], list(d["signs"]),
                         Bounds(list(d["lowers"]), list(d["uppers"])), list(d["alphas"]), dict(d["info"]))

    def digest(self) -> str:
        h = hashlib.sha1()
        for t in (*self.net.weights, *self.net.biases, self.x_l, self.x_u, *self.signs, *self.bounds.lowers,
                  *self.bounds.uppers, *self.alphas):
            h.update(t.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()[:12]

    # ---------------------------------------------------------------------------------------
    def bound(self, betas: Optional[Sequence[Optional[Tensor]]] = None, piece="select", return_A=False):
        return backward_bound(self.net.weights, self.net.biases, self.bounds.lowers, self.bounds.uppers,
                              self.alphas, self.signs, self.x_l, self.x_u, betas=betas, piece=piece,
                              return_A=return_A)

    def true_margins(self, x: Tensor):
        """Network output (spec margin) and split slacks sgn_j z_j(x) at concrete inputs x (N, n0)."""
        y, pre = self.net.forward(x, return_pre=True)
        slack = [p[:, s != 0] * s[s != 0].to(p.dtype) for p, s in zip(pre, self.signs)]
        return y[:, 0], torch.cat(slack, 1) if slack else torch.zeros(x.shape[0], 0, dtype=x.dtype)


def make_subdomain(net: FCNet, x_l: Tensor, x_u: Tensor, splits: Dict[Tuple[int, int], int],
                   interm: str = "recompute", alpha: str = "opt_root", root_bounds: Optional[Bounds] = None,
                   root_alphas: Optional[List[Tensor]] = None, info: Optional[Dict] = None) -> Subdomain:
    """Build a frozen subdomain. ``net`` must already have the scalar spec merged."""
    signs = [torch.zeros(n, dtype=torch.long, device=x_l.device) for n in net.hidden_sizes]
    for (i, j), s in splits.items():
        signs[i][j] = s
    if root_bounds is None:
        root_bounds = compute_interm_bounds(net, x_l, x_u)
    if interm == "root":
        lo = [torch.where(sg > 0, l.clamp(min=0), l) for l, sg in zip(root_bounds.lowers, signs)]
        up = [torch.where(sg < 0, u.clamp(max=0), u) for u, sg in zip(root_bounds.uppers, signs)]
        bounds = Bounds(lo, up)
    elif interm == "recompute":
        b = compute_interm_bounds(net, x_l, x_u, signs)
        bounds = Bounds([torch.maximum(a, c) for a, c in zip(b.lowers, root_bounds.lowers)],
                        [torch.minimum(a, c) for a, c in zip(b.uppers, root_bounds.uppers)])
        bounds = Bounds([torch.where(sg > 0, l.clamp(min=0), l) for l, sg in zip(bounds.lowers, signs)],
                        [torch.where(sg < 0, u.clamp(max=0), u) for u, sg in zip(bounds.uppers, signs)])
    else:
        raise ValueError(interm)
    if alpha == "crown":
        alphas = [crown_adaptive_alpha(l, u) for l, u in zip(bounds.lowers, bounds.uppers)]
    elif alpha == "opt_root":
        if root_alphas is None:
            zs = [torch.zeros_like(s) for s in signs]
            root_alphas = [a[0] for a in optimize_alpha(net, x_l, x_u, root_bounds, zs)]
        alphas = [a.clone() for a in root_alphas]
    elif alpha == "opt_sub":
        alphas = [a[0] for a in optimize_alpha(net, x_l, x_u, bounds, signs)]
    else:
        raise ValueError(alpha)
    d = dict(info or {})
    d.update(interm=interm, alpha=alpha, splits=[(int(i), int(j), int(s)) for (i, j), s in splits.items()])
    return Subdomain(net, x_l, x_u, signs, bounds, [a.detach() for a in alphas], d)


class CrownBetaProblem(BetaProblem):
    """max_{beta >= 0} g(beta) for a frozen subdomain; beta has one entry per split neuron."""

    slater_starts, slater_iters = 8, 200  # Slater-point search effort (certificate overhead, counted in time)

    def __init__(self, sd: Subdomain, meta: Optional[ProblemMeta] = None, piece: str = "select",
                 dtype=torch.float64, device="cpu"):
        sd = sd.to(dtype, device)
        self.sd = sd
        self.piece = piece
        self._idx = [(i, torch.nonzero(s).flatten()) for i, s in enumerate(sd.signs)]
        super().__init__(sd.num_splits, dtype=dtype, device=device,
                         meta=meta or ProblemMeta(name=sd.info.get("name", "sd"), family=sd.info.get("family", "net")))
        self.xr_sum = float(((sd.x_u - sd.x_l) / 2).sum())
        self._cache = {}

    def reset_cache(self):
        self._cache = {}

    def unflatten(self, beta: Tensor) -> List[Optional[Tensor]]:
        out, k = [], 0
        for i, idx in self._idx:
            n = self.sd.signs[i].shape[0]
            full = torch.zeros(1, n, dtype=beta.dtype, device=beta.device)
            if len(idx):
                full = full.index_put((torch.zeros_like(idx), idx), beta[k:k + len(idx)])
                k += len(idx)
            out.append(full)
        return out

    def value_grad(self, beta):
        b = beta.detach().clone().requires_grad_(True)
        lb = self.sd.bound(self.unflatten(b), piece=self.piece)[0, 0]
        (s,) = torch.autograd.grad(lb, b)
        return float(lb.detach()), s

    def smoothed_value_grad(self, beta, mu):
        """Huber-smooth the input-box term -|A|.x_r (exact smoothing for one hidden layer)."""
        b = beta.detach().clone().requires_grad_(True)
        _, A, const = self.sd.bound(self.unflatten(b), piece=self.piece, return_A=True)
        xc, xr = (self.sd.x_u + self.sd.x_l) / 2, (self.sd.x_u - self.sd.x_l) / 2
        base = const + A @ xc
        g = (base - A.abs() @ xr)[0, 0]
        gm = (base - huber(A, mu) @ xr)[0, 0]
        (s,) = torch.autograd.grad(gm, b)
        return float(g.detach()), float(gm.detach()), s

    def smoothing_bias(self, mu):
        return mu / 2 * self.xr_sum

    def smoothness_constant(self, mu):
        """Exact-structure L for grad g_mu when A_x(beta) is affine in beta (all splits in layer 0):
        A_x = a - sum_j beta_j sgn_j W_0[j], so L = max_i x_r[i] * ||W_0[S]||_2^2 / mu. Else None."""
        if any(bool((s != 0).any()) for s in self.sd.signs[1:]):
            return None
        S = self.sd.signs[0] != 0
        if not bool(S.any()):
            return None
        xr = (self.sd.x_u - self.sd.x_l) / 2
        P = self.sd.net.weights[0][S]
        return float(xr.max()) * float(torch.linalg.matrix_norm(P, 2)) ** 2 / mu

    # ---------------------------------------------------------------------------------------
    def slater_points(self, n_starts: Optional[int] = None, iters: Optional[int] = None, seed: int = 0
                      ) -> List[Tuple[Tensor, float, Tensor]]:
        """Points x in F with strictly positive split slacks, found by projected gradient ascent on the
        *true* network (cheap; its soundness does not depend on the search, only on the final check)."""
        if "slater" in self._cache:
            return self._cache["slater"]
        n_starts = self.slater_starts if n_starts is None else n_starts
        iters = self.slater_iters if iters is None else iters
        sd = self.sd
        g = torch.Generator(device="cpu").manual_seed(seed)
        x0 = sd.x_l + (sd.x_u - sd.x_l) * torch.rand(n_starts, sd.x_l.shape[0], generator=g, dtype=sd.x_l.dtype).to(sd.x_l.device)
        x0[0] = (sd.x_l + sd.x_u) / 2
        x = x0.clone().requires_grad_(True)
        opt = torch.optim.Adam([x], lr=0.05 * float((sd.x_u - sd.x_l).max()))
        for _ in range(iters):
            f, slack = sd.true_margins(x)
            # maximize the smallest slack, mildly prefer small output (tighter majorant)
            obj = -torch.logsumexp(-slack / 1e-2, 1) * 1e-2 if slack.shape[1] else -f
            opt.zero_grad()
            (-obj.sum()).backward()
            opt.step()
            with torch.no_grad():
                x.data = torch.maximum(torch.minimum(x.data, sd.x_u), sd.x_l)
        with torch.no_grad():
            f, slack = sd.true_margins(x.detach())
            # the intermediate bounds hold on F only; verify z(x) within them as a sanity check
            _, pre = sd.net.forward(x.detach(), return_pre=True)
            inb = torch.ones(x.shape[0], dtype=torch.bool, device=x.device)
            for p, l, u in zip(pre, sd.bounds.lowers, sd.bounds.uppers):
                inb &= ((p >= l - 1e-9) & (p <= u + 1e-9)).all(1)
        pts = [(x[k].detach(), float(f[k]), slack[k]) for k in range(x.shape[0])
               if bool((slack[k] > 0).all()) and bool(inb[k])]
        self._cache["slater"] = pts
        return pts

    def level_set_majorants(self) -> List[Tuple[Tensor, float]]:
        """g(beta) <= f(xbar) - sum_j beta_j * slack_j(xbar) for every xbar in F (Prop. 3)."""
        return [(slack.clone(), f) for _, f, slack in self.slater_points()]

    def level_set_majorant(self):
        m = self.level_set_majorants()
        return m[0] if m else None


class CrownAlphaBetaProblem(CrownBetaProblem):
    """max g over (beta >= 0, alpha in [0, 1]): variables = [beta | alphas that matter].

    alpha_layers="top": alphas of the top hidden layer's unstable unsplit neurons with positive output
    coefficient; all other alphas stay frozen. The top layer's relaxation choice is fixed by the output
    row, so these alphas enter the coefficient of z_top affinely, like top-layer betas: g is jointly
    concave whenever ``sd.structurally_concave(top_alpha=True)`` (all 1-2 hidden-layer nets), and the
    select-rule autograd gradient is a valid joint supergradient.

    alpha_layers="all": additionally every unstable unsplit neuron of the lower layers (abcrown-style
    joint optimisation). Not concave for >= 2 hidden layers (meta.concave False), so cut-based
    certificates are disabled; Adam-type methods do not need concavity.
    """

    def __init__(self, sd: Subdomain, meta: Optional[ProblemMeta] = None, piece: str = "select",
                 dtype=torch.float64, device="cpu", alpha_layers: str = "top"):
        super().__init__(sd, meta=meta, piece=piece, dtype=dtype, device=device)
        L = self.sd.net.num_hidden
        self.top = L - 1
        self.aidx = self.sd.top_alpha_index()
        self._alpha_idx = [(self.top, self.aidx)]
        if alpha_layers == "all":
            self._alpha_idx = [(i, torch.nonzero(self.sd.unstable_unsplit(i)).flatten()) for i in range(L - 1)
                               ] + self._alpha_idx
        elif alpha_layers != "top":
            raise ValueError(alpha_layers)
        self.alpha_layers = alpha_layers
        self.n_beta, self.n_alpha = self.dim, sum(len(ix) for _, ix in self._alpha_idx)
        self.dim = self.n_beta + self.n_alpha
        self.lower = torch.zeros(self.dim, dtype=dtype, device=device)
        self.upper = torch.cat([torch.full((self.n_beta,), math.inf, dtype=dtype, device=device),
                                torch.ones(self.n_alpha, dtype=dtype, device=device)])
        lower_free = any(len(ix) for i, ix in self._alpha_idx if i != self.top)
        self.meta.concave = self.sd.structurally_concave(top_alpha=True) and not lower_free

    def alpha0(self) -> Tensor:
        """The subdomain's current alphas at the free coordinates: the natural warm start."""
        return torch.cat([self.sd.alphas[i][ix] for i, ix in self._alpha_idx]).clone()

    def alphas(self, x: Tensor) -> List[Tensor]:
        al = list(self.sd.alphas)
        k = self.n_beta
        for i, ix in self._alpha_idx:
            al[i] = al[i].to(x.dtype).index_put((ix,), x[k:k + len(ix)])
            k += len(ix)
        return al

    def value_grad(self, x):
        b = x.detach().clone().requires_grad_(True)
        sd = self.sd
        lb = backward_bound(sd.net.weights, sd.net.biases, sd.bounds.lowers, sd.bounds.uppers, self.alphas(b),
                            sd.signs, sd.x_l, sd.x_u, betas=self.unflatten(b[:self.n_beta]), piece=self.piece)[0, 0]
        (s,) = torch.autograd.grad(lb, b)
        return float(lb.detach()), s

    def smoothed_value_grad(self, beta, mu):
        raise NotImplementedError("smoothing is implemented for beta-only problems")

    def smoothness_constant(self, mu):
        return None

    def level_set_majorants(self) -> List[Tuple[Tensor, float]]:
        """Prop. 3 holds for every alpha: the majorant has zero weight on the alpha coordinates."""
        z = torch.zeros(self.n_alpha, dtype=self.dtype, device=self.device)
        return [(torch.cat([w, z]), r) for w, r in super().level_set_majorants()]
