"""Batched beta-CROWN bounds over many subdomains of the same network (GPU-friendly).

All subdomains share the hidden layers' weights; each has its own spec row (last layer), input box,
frozen intermediate bounds, alphas, split signs and dense per-neuron betas (zero off the split neurons).
This mirrors how BaB verifiers batch subdomains; ``backward_bound`` in crown.py handles one subdomain.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import torch
from torch import Tensor

from .crown import _relax_params


@dataclass
class SubdomainBatch:
    Ws: List[Tensor]          # shared hidden weights W_0..W_{L-1}
    bs: List[Tensor]          # shared hidden biases
    c: Tensor                 # (B, n_{L-1}) spec row of each subdomain
    c0: Tensor                # (B,) spec bias
    lowers: List[Tensor]      # (B, n_i)
    uppers: List[Tensor]
    alphas: List[Tensor]      # (B, n_i)
    signs: List[Tensor]       # (B, n_i) in {-1, 0, 1}
    x_l: Tensor               # (B, n0)
    x_u: Tensor
    names: List[str]

    @property
    def B(self):
        return self.c.shape[0]

    @property
    def sizes(self):
        return [w.shape[0] for w in self.Ws]

    def split_mask(self) -> Tensor:
        """(B, D) mask of split neurons in the flattened (layer-major) beta vector."""
        return torch.cat([s != 0 for s in self.signs], 1)

    def index(self, idx: Tensor) -> "SubdomainBatch":
        f = lambda ts: [t[idx] for t in ts]  # noqa: E731
        return SubdomainBatch(self.Ws, self.bs, self.c[idx], self.c0[idx], f(self.lowers), f(self.uppers),
                              f(self.alphas), f(self.signs), self.x_l[idx], self.x_u[idx],
                              [self.names[i] for i in idx.tolist()])  # one host sync, not one per element

    def to(self, dtype, device) -> "SubdomainBatch":
        f = lambda ts: [t.to(device=device, dtype=dtype) for t in ts]  # noqa: E731
        return SubdomainBatch(f(self.Ws), f(self.bs), self.c.to(device, dtype), self.c0.to(device, dtype),
                              f(self.lowers), f(self.uppers), f(self.alphas),
                              [s.to(device) for s in self.signs], self.x_l.to(device, dtype),
                              self.x_u.to(device, dtype), self.names)


def stack_subdomains(sds: Sequence) -> SubdomainBatch:
    """Stack frozen Subdomains whose hidden layers are identical (same network, any spec/box)."""
    sd0 = sds[0]
    L = sd0.net.num_hidden
    for sd in sds[1:]:
        assert all(torch.equal(a, b) for a, b in zip(sd.net.weights[:L], sd0.net.weights[:L])), "different nets"
    c = torch.stack([sd.net.weights[L][0] for sd in sds])
    c0 = torch.stack([sd.net.biases[L][0] for sd in sds])
    st = lambda f: [torch.stack([f(sd)[i] for sd in sds]) for i in range(L)]  # noqa: E731
    return SubdomainBatch(list(sd0.net.weights[:L]), list(sd0.net.biases[:L]), c, c0,
                          st(lambda s: s.bounds.lowers), st(lambda s: s.bounds.uppers), st(lambda s: s.alphas),
                          st(lambda s: s.signs), torch.stack([sd.x_l for sd in sds]),
                          torch.stack([sd.x_u for sd in sds]), [sd.info.get("name", "") for sd in sds])


def unflatten(b: SubdomainBatch, beta: Tensor) -> List[Tensor]:
    out, k = [], 0
    for n in b.sizes:
        out.append(beta[:, k:k + n])
        k += n
    return out


def batched_bound(b: SubdomainBatch, beta: Tensor) -> Tensor:
    """Select-rule beta-CROWN lower bound for every subdomain. beta: (B, D) dense, zero off the splits."""
    betas = unflatten(b, beta)
    A = b.c
    const = b.c0.clone()
    for i in range(len(b.Ws) - 1, -1, -1):
        l, u, sgn = b.lowers[i], b.uppers[i], b.signs[i]
        act, ina, unst, s_up = _relax_params(l, u, sgn)
        pos = A.detach() >= 0
        slope = torch.where(pos, b.alphas[i], s_up)
        coef = torch.where(unst, A * slope, torch.where(act, A, torch.zeros_like(A)))
        const = const - (torch.where(unst & ~pos, A, torch.zeros_like(A)) * (s_up * l)).sum(-1)
        coef = coef - betas[i] * sgn.to(coef.dtype)
        const = const + coef @ b.bs[i]
        A = coef @ b.Ws[i]
    xc, xr = (b.x_u + b.x_l) / 2, (b.x_u - b.x_l) / 2
    return const + (A * xc).sum(-1) - (A.abs() * xr).sum(-1)


def batched_value_grad(b: SubdomainBatch, beta: Tensor):
    """(g (B,), supergradient (B, D)); the select rule makes the autograd gradient a valid supergradient."""
    x = beta.detach().requires_grad_(True)
    g = batched_bound(b, x)
    (s,) = torch.autograd.grad(g.sum(), x)
    return g.detach(), s * b.split_mask().to(s.dtype)


def value_grad_tensors(Ws, bs, c, c0, lowers, uppers, alphas, signs, x_l, x_u, beta, primal=False):
    """Same (g, supergradient) as ``batched_value_grad`` without autograd (so it compiles into one CUDA graph).

    With the relaxation choices (sign of A) fixed by the select rule, g is affine in beta along the backward
    pass. Its gradient is a forward pass of the relaxed network at the minimising input corner
    x* = xc - sign(A_in) xr: zhat_i = W_i hhat_{i-1} + b_i is dg/dcoef_i, so dg/dbeta_i = -sign_i * zhat_i,
    and hhat_i = d_i zhat_i - [unstable, A_i < 0] s_up l (the relaxed activation at that point).
    primal=True also returns x* (beta-CROWN's primal input, used to look for counterexamples).
    """
    L = len(Ws)
    A = c
    const = c0
    ds, offs, k = [], [], 0
    betas = []
    for n in [w.shape[0] for w in Ws]:
        betas.append(beta[:, k:k + n])
        k += n
    for i in range(L - 1, -1, -1):
        l, u, sgn = lowers[i], uppers[i], signs[i]
        act, ina, unst, s_up = _relax_params(l, u, sgn)
        pos = A >= 0
        d = torch.where(unst, torch.where(pos, alphas[i], s_up), act.to(A.dtype))
        off = torch.where(unst & ~pos, -s_up * l, torch.zeros_like(l))
        const = const + (A * off).sum(-1)
        coef = A * d - betas[i] * sgn.to(A.dtype)
        const = const + coef @ bs[i]
        A = coef @ Ws[i]
        ds.insert(0, d)
        offs.insert(0, off)
    xc, xr = (x_u + x_l) / 2, (x_u - x_l) / 2
    g = const + (A * xc).sum(-1) - (A.abs() * xr).sum(-1)
    h = xc - torch.sign(A) * xr
    x_star = h
    grads = []
    for i in range(L):
        z = h @ Ws[i].T + bs[i]
        grads.append(-signs[i].to(z.dtype) * z)
        h = ds[i] * z + offs[i]
    if primal:
        return g, torch.cat(grads, 1), x_star
    return g, torch.cat(grads, 1)


def batched_value_grad_fast(b: SubdomainBatch, beta: Tensor):
    return value_grad_tensors(b.Ws, b.bs, b.c, b.c0, b.lowers, b.uppers, b.alphas, b.signs, b.x_l, b.x_u, beta)
