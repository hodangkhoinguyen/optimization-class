"""Networks and specs: hand-built tiny nets, seeded random nets, and VNN-COMP mnist_fc (ONNX+VNNLIB)."""
from __future__ import annotations

import re
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from torch import Tensor

from .crown import FCNet

ROOT = Path(__file__).resolve().parents[1]
VNNCOMP = ROOT / "vnncomp"


def _fc(layers, dtype=torch.float64) -> FCNet:
    return FCNet([torch.tensor(w, dtype=dtype) for w, _ in layers], [torch.tensor(b, dtype=dtype) for _, b in layers])


def tiny_nets() -> dict:
    """Hand-built 2-1-1, 2-2-1, 2-4-1 networks (README Stage 1). Output is the margin directly."""
    nets = {
        "2-1-1": _fc([([[1.0, 1.0]], [0.0]), ([[-1.0]], [0.5])]),
        "2-2-1": _fc([([[1.0, 1.0], [1.0, -1.0]], [0.0, 0.0]), ([[-1.0, 1.0]], [0.3])]),
        "2-4-1": _fc([([[1.0, 1.0], [1.0, -1.0], [-1.0, 0.5], [0.5, -1.0]], [0.1, 0.0, -0.1, 0.2]),
                      ([[-1.0, 1.0, -0.7, 0.4]], [0.4])]),
    }
    return nets


def random_net(sizes: List[int], seed: int, dtype=torch.float64, bias_scale: float = 0.3) -> FCNet:
    """He-initialised random ReLU net; last size is the number of outputs."""
    g = torch.Generator().manual_seed(seed)
    Ws, bs = [], []
    for a, b in zip(sizes[:-1], sizes[1:]):
        Ws.append(torch.randn(b, a, generator=g, dtype=dtype) * (2.0 / a) ** 0.5)
        bs.append(torch.randn(b, generator=g, dtype=dtype) * bias_scale)
    return FCNet(Ws, bs)


def load_onnx_fc(path: str | Path, dtype=torch.float64) -> FCNet:
    """Load a Gemm/MatMul+Add/Relu/Flatten ONNX chain into FCNet (mnist_fc)."""
    import onnx
    from onnx import numpy_helper
    model = onnx.load(str(path))
    init = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    Ws, bs = [], []
    pending_W = None
    for node in model.graph.node:
        if node.op_type == "Gemm":
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            W = init[node.input[1]]
            if attrs.get("transB", 0) == 0:
                W = W.T
            W = W * attrs.get("alpha", 1.0)
            b = init[node.input[2]] * attrs.get("beta", 1.0) if len(node.input) > 2 else np.zeros(W.shape[0])
            Ws.append(W); bs.append(b)
        elif node.op_type == "MatMul":
            pending_W = init[node.input[1]].T
        elif node.op_type == "Add" and pending_W is not None:
            Ws.append(pending_W); bs.append(init[node.input[1]]); pending_W = None
        elif node.op_type in ("Relu", "Flatten", "Reshape", "Identity"):
            continue
        else:
            raise ValueError(f"unsupported op {node.op_type} in {path}")
    return FCNet([torch.tensor(np.array(w), dtype=dtype) for w in Ws], [torch.tensor(np.array(b), dtype=dtype) for b in bs])


def load_onnx_dense(path: str | Path, dtype=torch.float64) -> FCNet:
    """Load a Conv/Gemm/Relu/Flatten ONNX chain (e.g. oval21 CIFAR CNNs) as an equivalent FCNet: every conv
    layer becomes its dense matrix (computed by applying the conv to the identity basis), so the same
    bound code handles it. Input is the flattened NCHW tensor."""
    import onnx
    import torch.nn.functional as Fn
    from onnx import numpy_helper
    model = onnx.load(str(path))
    init = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    shp = [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim][1:]   # (C, H, W)
    Ws, bs = [], []
    pre_scale, pre_shift = np.ones(1), np.zeros(1)  # input normalisation (Mul/Add/Sub/Div before the first layer)
    last_linear = False
    for node in model.graph.node:
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        if node.op_type == "Conv":
            w = torch.tensor(init[node.input[1]], dtype=torch.float64)
            b = torch.tensor(init[node.input[2]], dtype=torch.float64) if len(node.input) > 2 else None
            st, pd = list(attrs.get("strides", [1, 1])), list(attrs.get("pads", [0, 0, 0, 0]))
            assert pd[0] == pd[2] and pd[1] == pd[3] and attrs.get("group", 1) in (1, [])
            n_in = int(np.prod(shp))
            basis = torch.eye(n_in, dtype=torch.float64).reshape(n_in, *shp)
            out = Fn.conv2d(basis, w, None, stride=st, padding=pd[:2])
            out_shape = list(out.shape[1:])
            Ws.append(out.reshape(n_in, -1).T.contiguous())
            bias = torch.zeros(out_shape, dtype=torch.float64) if b is None else b[:, None, None].expand(out_shape)
            bs.append(bias.reshape(-1).clone())
            shp = out_shape
        elif node.op_type == "Gemm":
            W = init[node.input[1]]
            if attrs.get("transB", 0) == 0:
                W = W.T
            W = W * attrs.get("alpha", 1.0)
            b = init[node.input[2]] * attrs.get("beta", 1.0) if len(node.input) > 2 else np.zeros(W.shape[0])
            Ws.append(torch.tensor(np.array(W), dtype=torch.float64))
            bs.append(torch.tensor(np.array(b), dtype=torch.float64))
            shp = [W.shape[0]]
        elif node.op_type == "MatMul":  # x @ W (VNN-COMP 2026 cora_2024); the bias comes in a following Add
            W = init[node.input[1]].T
            Ws.append(torch.tensor(np.array(W), dtype=torch.float64))
            bs.append(torch.zeros(W.shape[0], dtype=torch.float64))
            shp = [W.shape[0]]
            last_linear = True
            continue
        elif node.op_type in ("Add", "Sub", "Mul", "Div"):
            c = [init[i] for i in node.input if i in init]
            assert len(c) == 1, f"{node.op_type} needs one constant operand in {path}"
            c = np.array(c[0], dtype=np.float64).reshape(-1)
            if node.op_type == "Add" and last_linear:  # bias of the preceding MatMul
                bs[-1] = bs[-1] + torch.tensor(c, dtype=torch.float64)
            elif not Ws:  # input normalisation x -> x * scale + shift, folded into the first layer below
                if node.op_type in ("Add", "Sub"):
                    assert node.op_type == "Add" or node.input[1] in init, "Sub with constant first operand"
                    pre_shift = pre_shift + (c if node.op_type == "Add" else -c)
                else:
                    assert node.op_type == "Mul" or node.input[1] in init, "Div with constant first operand"
                    f = c if node.op_type == "Mul" else 1.0 / c
                    pre_scale, pre_shift = pre_scale * f, pre_shift * f
            else:
                raise ValueError(f"unsupported {node.op_type} between layers in {path}")
        elif node.op_type in ("Relu", "Flatten", "Reshape", "Identity", "Constant"):
            if node.op_type == "Constant" and node.output[0] in {i for n in model.graph.node for i in n.input
                                                                 if n.op_type not in ("Reshape",)}:
                raise ValueError(f"Constant used by a non-Reshape node in {path}")
            pass
        else:
            raise ValueError(f"unsupported op {node.op_type} in {path}")
        last_linear = False
    if Ws and (np.any(pre_scale != 1.0) or np.any(pre_shift != 0.0)):
        sc = torch.tensor(np.broadcast_to(pre_scale, (Ws[0].shape[1],)).copy(), dtype=torch.float64)
        sh = torch.tensor(np.broadcast_to(pre_shift, (Ws[0].shape[1],)).copy(), dtype=torch.float64)
        bs[0] = bs[0] + Ws[0] @ sh
        Ws[0] = Ws[0] * sc[None, :]
    return FCNet([w.to(dtype) for w in Ws], [b.to(dtype) for b in bs])


def parse_vnnlib_robustness(path: str | Path) -> Tuple[Tensor, Tensor, List[Tuple[int, int]]]:
    """Parse a classic VNN-COMP robustness vnnlib: box on X_i, disjunction of (Y_j >= Y_t) clauses.

    Returns (x_l, x_u, pairs) where each pair (t, j) means the property requires Y_t - Y_j > 0.
    """
    txt = Path(path).read_text()
    lo, up = {}, {}
    txt = re.sub(r"([XY])\[0,(\d+)\]", r"\1_\2", txt)  # vnnlib 2.0 indexing (VNN-COMP 2026)
    for op, i, v in re.findall(r"\(assert \((<=|>=) X_(\d+) ([-+0-9.eE]+)\)\)", txt):
        (up if op == "<=" else lo)[int(i)] = float(v)
    n = max(lo) + 1
    x_l = torch.tensor([lo[i] for i in range(n)], dtype=torch.float64)
    x_u = torch.tensor([up[i] for i in range(n)], dtype=torch.float64)
    pairs = []
    for a, b in re.findall(r"\(<= Y_(\d+) Y_(\d+)\)", txt):  # unsafe if Y_a <= Y_b  => need Y_a - Y_b > 0
        pairs.append((int(a), int(b)))
    for a, b in re.findall(r"\(>= Y_(\d+) Y_(\d+)\)", txt):  # unsafe if Y_a >= Y_b => need Y_b - Y_a > 0
        pairs.append((int(b), int(a)))
    return x_l, x_u, pairs


def margin_spec(n_out: int, t: int, j: int, dtype=torch.float64) -> Tensor:
    C = torch.zeros(1, n_out, dtype=dtype)
    C[0, t], C[0, j] = 1.0, -1.0
    return C
