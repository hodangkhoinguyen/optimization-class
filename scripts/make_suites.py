"""Build frozen problem suites under benchmark/suites/ (deterministic; see benchmark/README.md).

  tiny   : hand-built 2-1-1/2-2-1/2-4-1 + seeded random 1/2/3-hidden-layer nets, random split sets
  mnist  : subdomains harvested from our mini-BaB (abcrown-mnistfc Adam settings) on mnist_fc 256x2
           (and optionally 256x4) properties whose root alpha-CROWN bound is negative
Each entry stores the frozen subdomain, the warm-start beta0 used by BaB, and LP oracle values.
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from benchmark.betabench.bab import run_bab  # noqa: E402
from benchmark.betabench.crown import compute_interm_bounds  # noqa: E402
from benchmark.betabench.harness import Budget  # noqa: E402
from benchmark.betabench.nets import load_onnx_fc, margin_spec, parse_vnnlib_robustness, random_net, tiny_nets  # noqa: E402
from benchmark.betabench.oracle import relaxation_lp  # noqa: E402
from benchmark.betabench.subdomain import Subdomain, make_subdomain  # noqa: E402

SUITES = ROOT / "benchmark" / "suites"


NETS = {}


def _pack(sd: Subdomain, net_key: str):
    d = sd.to(torch.float64, "cpu").state_dict()
    NETS.setdefault(net_key, (d.pop("W"), d.pop("b")))
    d.pop("W", None), d.pop("b", None)
    d["net_key"] = net_key
    return d


def _unpack(d):
    W, b = NETS[d["net_key"]]
    return Subdomain.from_state_dict({**d, "W": W, "b": b})


def _oracle(entry):
    sd = _unpack(entry["sd"])
    lp = relaxation_lp(sd, time_limit=120)
    entry["lp_value"] = lp["value"]
    entry["lp_exact"] = lp["exact"]
    entry["lp_time"] = lp["time"]
    entry["beta_star"] = lp["beta"]
    entry["concave"] = sd.structurally_concave()
    return entry


def tiny_suite(seed=0):
    out = []
    g = torch.Generator().manual_seed(seed)
    specs = []
    for name, net in tiny_nets().items():
        specs.append((name, net, 2))
    for k in range(8):
        specs.append((f"r1_{k}", random_net([4, 16, 1], seed=100 + k), 4))
        specs.append((f"r2_{k}", random_net([4, 12, 12, 1], seed=200 + k), 4))
        specs.append((f"r3_{k}", random_net([4, 10, 10, 10, 1], seed=300 + k), 4))
    for name, net, n0 in specs:
        for rep in range(4 if name.startswith("r") else 6):
            x0 = torch.rand(n0, generator=g, dtype=torch.float64) - 0.5
            eps = float(torch.rand(1, generator=g)) * 0.8 + 0.2
            xl, xu = x0 - eps, x0 + eps
            rb = compute_interm_bounds(net, xl, xu)
            unst = [(i, j) for i, (l, u) in enumerate(zip(rb.lowers, rb.uppers)) for j in range(len(l)) if l[j] < 0 < u[j]]
            if not unst:
                continue
            # bias splits toward deep layers for 3-layer nets (where concavity can fail)
            n_sp = int(torch.randint(1, min(6, len(unst)) + 1, (1,), generator=g))
            perm = torch.randperm(len(unst), generator=g)[:n_sp]
            splits = {unst[int(k)]: (1 if float(torch.rand(1, generator=g)) > 0.5 else -1) for k in perm}
            for alpha in ("crown", "opt_root"):
                sd = make_subdomain(net, xl, xu, splits, interm="recompute", alpha=alpha, root_bounds=rb,
                                    info=dict(name=f"tiny_{name}_{rep}_{alpha}", family=f"tiny_{name.split('_')[0]}"))
                if any(bool((l > u).any()) for l, u in zip(sd.bounds.lowers, sd.bounds.uppers)):
                    continue
                out.append(dict(name=sd.info["name"], family=sd.info["family"], sd=_pack(sd, name),
                                beta0=torch.zeros(sd.num_splits, dtype=torch.float64), instance=name,
                                split="val" if (hash(name) % 3 == 0 and False) else None))
    # val/test split by network (disjoint instances): every third network family member is validation
    names = sorted({e["instance"] for e in out})
    val = set(names[::3])
    for e in out:
        e["split"] = "val" if e["instance"] in val else "test"
    return out


def mnist_suite(nets=("256x2",), max_root=-0.0, min_root=-2.6, max_domains=60, per_domain=20, limit_props=None,
                interm="recompute"):
    import csv
    rows = list(csv.reader(open(ROOT / "benchmark/vnncomp/mnist_fc/instances.csv")))
    out = []
    sys.path.insert(0, str(ROOT / "scripts"))
    from methods import build
    from benchmark.betabench.crown import backward_bound, optimize_alpha
    count = 0
    for r_i, (onnx_p, vnn, _) in enumerate(rows):
        if not any(n in onnx_p for n in nets):
            continue
        net = load_onnx_fc(ROOT / "benchmark/vnncomp/mnist_fc" / onnx_p)
        xl, xu, pairs = parse_vnnlib_robustness(ROOT / "benchmark/vnncomp/mnist_fc" / vnn)
        rb = compute_interm_bounds(net, xl, xu)
        for (t, j) in pairs:
            ns = net.with_spec(margin_spec(10, t, j))
            zs = [torch.zeros(n, dtype=torch.long) for n in ns.hidden_sizes]
            al = optimize_alpha(ns, xl, xu, rb, zs, iters=30)
            lb = float(backward_bound(ns.weights, ns.biases, rb.lowers, rb.uppers, al, zs, xl, xu)[0, 0])
            if not (min_root <= lb < max_root):
                continue
            inst = f"mnist{onnx_p.split('_')[-1][:-5]}_{Path(vnn).stem}_y{j}"
            got = []

            def on_domain(sd, beta0, node, inst=inst):
                got.append(dict(name=f"{inst}_d{len(got)}", family="mnist_" + inst.split("_")[0][5:],
                                sd=_pack(sd, inst), beta0=beta0.clone(), instance=inst,
                                depth=len(sd.info["splits"])))

            st = run_bab(ns, xl, xu, lambda: build("adam_abcrown_mnistfc"), per_domain=Budget(per_domain),
                         max_domains=max_domains, time_limit=300, on_domain=on_domain, name=inst,
                         interm=interm)
            print(inst, f"root={lb:.3f}", {k: st[k] for k in ("result", "domains", "closed", "time")}, flush=True)
            for e in got:
                e["bab_result"] = st["result"]
            out.extend(got)
            count += 1
            if limit_props and count >= limit_props:
                return out
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("suite", choices=["tiny", "mnist"])
    ap.add_argument("--nets", default="256x2")
    ap.add_argument("--max-domains", type=int, default=60)
    ap.add_argument("--limit-props", type=int, default=None)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--interm", default="recompute", choices=["recompute", "root"])
    a = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(4)
    if a.suite == "tiny":
        entries = tiny_suite()
    else:
        entries = mnist_suite(nets=tuple(a.nets.split(",")), max_domains=a.max_domains, limit_props=a.limit_props,
                              interm=a.interm)
        # instance-level val/test split (disjoint properties): sorted instances, every third -> val
        names = sorted({e["instance"] for e in entries})
        val = set(names[::3])
        for e in entries:
            e["split"] = "val" if e["instance"] in val else "test"
    print(f"{len(entries)} entries generated in {time.time() - t0:.0f}s; solving LP oracles ...", flush=True)
    with mp.get_context("fork").Pool(a.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        entries = pool.map(_oracle, entries, chunksize=1)
    tag = "" if a.suite == "tiny" else "_" + a.nets.replace(",", "_") + ("_root" if a.interm == "root" else "")
    out = SUITES / f"{a.suite}{tag}.pt"
    torch.save(dict(nets=NETS, entries=entries), out)
    n_exact = sum(e["lp_exact"] for e in entries)
    print(f"saved {out} ({len(entries)} entries, {n_exact} with exact LP g*) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
