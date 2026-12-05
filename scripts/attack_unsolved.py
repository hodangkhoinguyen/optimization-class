"""PGD (random restarts) on (property, label) pairs, to tell falsifiable instances from hard-to-verify ones.

  python scripts/attack_unsolved.py --from results/raw/gpubab_gpu_e2e_v4_long180.jsonl
Instances whose margin goes below 0 at some input in the box are falsifiable: BaB can never verify them,
and a fully split leaf left open by a bound optimiser may be a genuine counterexample region.
Writes results/raw/attack_<stem>.json.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_bab import instances  # noqa: E402
from run_gpu_bab import load  # noqa: E402


def margin(net, x):
    h = x
    L = net.num_hidden
    for i in range(L):
        h = torch.relu(h @ net.weights[i].T + net.biases[i])
    return (h @ net.weights[L].T + net.biases[L])[:, 0]


def pgd(net, xl, xu, restarts=256, steps=200, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = xl + (xu - xl) * torch.rand(restarts, xl.numel(), generator=g, dtype=xl.dtype)
    x = torch.cat([x, ((xl + xu) / 2)[None]])
    step = (xu - xl).max() / 4
    best = torch.tensor(float("inf"), dtype=xl.dtype)
    best_x = None
    for k in range(steps):
        x = x.detach().requires_grad_(True)
        f = margin(net, x)
        i = int(f.argmin())
        if f[i] < best:
            best, best_x = f[i].detach(), x[i].detach().clone()
        (gr,) = torch.autograd.grad(f.sum(), x)
        a = step * (1 - k / steps) + 1e-4
        x = torch.max(torch.min(x - a * gr.sign(), xu), xl)
    return float(best), best_x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src", required=True, help="gpubab jsonl; attacks every instance in it")
    ap.add_argument("--instances-json", default=None)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    names = list(dict.fromkeys(json.loads(l)["instance"] for l in open(a.src)))
    pool = json.load(open(a.instances_json)) if a.instances_json else instances("mnist_256x2", "test")
    key = lambda i: i["name"] if isinstance(i, dict) else i[0]  # noqa: E731
    pool = {key(i): i for i in pool}
    out = []
    for n in names:
        name, ns, xl, xu = load(pool[n], ROOT / "benchmark/vnncomp/mnist_fc")
        ns = ns.to(torch.float64, "cpu")
        xl, xu = xl.double().flatten(), xu.double().flatten()
        f, x = pgd(ns, xl, xu)
        # confirm the witness with an independent float64 forward pass
        conf = float(margin(ns, x[None])[0]) if x is not None else float("nan")
        out.append(dict(instance=name, pgd_min=f, confirmed=conf, falsified=conf < 0))
        print(f"{name:40s} pgd min margin {f:+.5f} confirmed {conf:+.5f} {'FALSIFIED' if conf < 0 else ''}", flush=True)
    p = ROOT / "results/raw" / f"attack_{Path(a.src).stem}.json"
    p.write_text(json.dumps(out, indent=1))
    print("wrote", p)


if __name__ == "__main__":
    main()
