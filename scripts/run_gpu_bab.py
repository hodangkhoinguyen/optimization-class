"""End-to-end comparison on the batched GPU mini-BaB (abcrown-style frozen root bounds; NOT alpha-beta-CROWN).

  python scripts/run_gpu_bab.py --methods badam_neuralsat,badam_abcrown_mnistfc,bxlevel_compiled --time-limit 60
Instances: (property, label) pairs of a suite split, run one after another on one GPU, methods interleaved
per instance. A warm-up instance runs first so compilation is not timed. Writes results/raw/gpubab_<tag>.jsonl.
"""
import argparse
import json
import statistics as stt
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from benchmark.betabench.batched_bab import run_batched_bab  # noqa: E402
from benchmark.betabench.harness import environment_manifest  # noqa: E402
from benchmark.betabench.nets import load_onnx_dense, load_onnx_fc, margin_spec, parse_vnnlib_robustness  # noqa: E402
from run_bab import instances  # noqa: E402
from tool.batched import K_PROJ_BUCKETS, K_PROJ_BUCKETS_WIDE, BatchedAdam, BatchedHybrid, BatchedSelect, BatchedXLevel  # noqa: E402

MAKE = {
    "badam_neuralsat": lambda: BatchedAdam(lr=0.1, iterations=20, patience=10, name="badam_neuralsat"),
    "badam_abcrown_mnistfc": lambda: BatchedAdam(lr=0.03, iterations=20, patience=10, name="badam_abcrown_mnistfc"),
    "bxlevel": lambda: BatchedXLevel(iterations=20, margin=1e-5),
    "bxlevel_compiled": lambda: BatchedXLevel(iterations=20, margin=1e-5, compiled=True, name="bxlevel_compiled"),
    "bxlevel_best_m10_compiled": lambda: BatchedXLevel(iterations=20, margin=1e-5, compiled=True, bundle=10,
                                                       center="best", name="bxlevel_best_m10_compiled"),
    "bxlevel_m10_compiled": lambda: BatchedXLevel(iterations=20, margin=1e-5, compiled=True, bundle=10,
                                                  name="bxlevel_m10_compiled"),
    "bxlevel_best_m10_assume_compiled": lambda: BatchedXLevel(iterations=20, margin=1e-5, compiled=True, bundle=10,
                                                              center="best", assume_concave=True,
                                                              name="bxlevel_best_m10_assume_compiled"),
    "bxlevel_assume_compiled": lambda: BatchedXLevel(iterations=20, margin=1e-5, compiled=True, assume_concave=True,
                                                     name="bxlevel_assume_compiled"),
    # run 6 ("_cg"): bound + supergradient compiled into one CUDA graph per batch bucket, for every optimiser;
    # "f32": xlevel's cut model, model maximum and projection in float32
    "badam_neuralsat_cg": lambda: BatchedAdam(lr=0.1, iterations=20, patience=10, eval_compiled=True,
                                              name="badam_neuralsat_cg"),
    "badam_abcrown_mnistfc_cg": lambda: BatchedAdam(lr=0.03, iterations=20, patience=10, eval_compiled=True,
                                                    name="badam_abcrown_mnistfc_cg"),
    "bxlevel_best_m10_cg": lambda: BatchedXLevel(iterations=20, margin=1e-5, compiled=True, bundle=10, center="best",
                                                 eval_compiled=True, name="bxlevel_best_m10_cg"),
    "bxlevel_best_m10_f32_cg": lambda: BatchedXLevel(iterations=20, margin=1e-5, compiled=True, bundle=10,
                                                     center="best", eval_compiled=True, solve_dtype=torch.float32,
                                                     name="bxlevel_best_m10_f32_cg"),
    "bxlevel_best_m10_assume_f32_cg": lambda: BatchedXLevel(iterations=20, margin=1e-5, compiled=True, bundle=10,
                                                            center="best", eval_compiled=True, assume_concave=True,
                                                            solve_dtype=torch.float32,
                                                            name="bxlevel_best_m10_assume_f32_cg"),
    # run 7c: O(K^2) model maximum (no pruning sync, compiled up to 128 splits), projection graphs up to 256 splits
    "bxlevel_best_m10_f32_lines_cg": lambda: BatchedXLevel(iterations=20, margin=1e-5, compiled=True, bundle=10,
                                                           center="best", eval_compiled=True,
                                                           solve_dtype=torch.float32, model_max="lines",
                                                           proj_buckets=K_PROJ_BUCKETS_WIDE,
                                                           name="bxlevel_best_m10_f32_lines_cg"),
    # run 10: Adam with more iterations per call (does xlevel win only because it does more work per call?)
    "badam_abcrown_mnistfc_it50_cg": lambda: BatchedAdam(lr=0.03, iterations=50, patience=10, eval_compiled=True,
                                                         name="badam_abcrown_mnistfc_it50_cg"),
    "badam_neuralsat_it50_cg": lambda: BatchedAdam(lr=0.1, iterations=50, patience=10, eval_compiled=True,
                                                   name="badam_neuralsat_it50_cg"),
    "badam_abcrown_mnistfc_it100_nopat_cg": lambda: BatchedAdam(lr=0.03, iterations=100, patience=100,
                                                                eval_compiled=True,
                                                                name="badam_abcrown_mnistfc_it100_nopat_cg"),
    # run 9: fallback - xlevel where Prop. 1 proves g concave in beta, abcrown-style Adam elsewhere
    "bhybrid_lines_cg": lambda: BatchedHybrid(MAKE["bxlevel_best_m10_f32_lines_cg"](), MAKE["badam_abcrown_mnistfc_cg"](),
                                              name="bhybrid_lines_cg"),
    # run 14: xlevel or Adam per instance, from Adam's measured headroom (tool.batched.BatchedSelect)
    "bselect_lines_cg": lambda: BatchedSelect(MAKE["bxlevel_best_m10_f32_lines_cg"](), MAKE["badam_abcrown_mnistfc_cg"](),
                                              MAKE["badam_abcrown_mnistfc_it100_nopat_cg"](), name="bselect_lines_cg"),
}


def factory(m):
    """Optimiser factory for one BaB run. The BaB calls it every round; stateful optimisers (BatchedSelect) must
    keep their state for the whole run, so one object is reused."""
    if not getattr(MAKE[m](), "stateful", False):
        return MAKE[m], None
    obj = MAKE[m]()
    return (lambda: obj), obj


_NETS = {}


def load(inst, base):
    if isinstance(inst, dict):  # from --instances-json (any benchmark; conv layers become dense)
        b = ROOT / "benchmark/vnncomp" / inst["benchmark"]
        key = str(b / inst["onnx"])
        if key not in _NETS:
            _NETS[key] = load_onnx_dense(b / inst["onnx"])
        xl, xu, _ = parse_vnnlib_robustness(b / inst["vnnlib"])
        return inst["name"], _NETS[key].with_spec(margin_spec(10, inst["t"], inst["j"])), xl, xu
    name, onnx_p, vnn, j = inst
    net = load_onnx_fc(base / onnx_p)
    xl, xu, pairs = parse_vnnlib_robustness(base / vnn)
    t = [a for a, b in pairs if b == j][0]
    return name, net.with_spec(margin_spec(10, t, j)), xl, xu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="badam_neuralsat,badam_abcrown_mnistfc,bxlevel_compiled,bxlevel")
    ap.add_argument("--suite", default="mnist_256x2")
    ap.add_argument("--split", default="test")
    ap.add_argument("--time-limit", type=float, default=60)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--instances-json", default=None, help="list of dicts from scripts/select_instances.py")
    ap.add_argument("--only-unsolved-from", default=None, help="skip instances any method verified or falsified in this jsonl")
    ap.add_argument("--check-leaves", action="store_true", help="look for counterexamples in open fully split leaves")
    ap.add_argument("--leaf-lp-budget", type=int, default=20, help="exact leaf LPs per run (with --check-leaves)")
    ap.add_argument("--lp-close-leaves", action="store_true", help="close leaves whose exact LP proves them (with --check-leaves)")
    ap.add_argument("--interm", default="crown", choices=["crown", "alpha"], help="root intermediate bounds")
    ap.add_argument("--only-falsified-from", default=None, help="run only instances falsified in this jsonl")
    a = ap.parse_args()
    dt = getattr(torch, a.dtype)
    base = ROOT / "benchmark/vnncomp/mnist_fc"
    insts = json.load(open(a.instances_json)) if a.instances_json else instances(a.suite, a.split)
    if a.only_unsolved_from:
        prev = [json.loads(l) for l in open(a.only_unsolved_from)]
        solved = {r["instance"] for r in prev if r["result"] in ("verified", "falsified")}
        insts = [i for i in insts if (i["name"] if isinstance(i, dict) else i[0]) not in solved]
        print(f"{len(insts)} instances unsolved by every method in {a.only_unsolved_from}", flush=True)
    if a.only_falsified_from:
        fal = {json.loads(l)["instance"] for l in open(a.only_falsified_from) if json.loads(l)["result"] == "falsified"}
        insts = [i for i in insts if (i["name"] if isinstance(i, dict) else i[0]) in fal]
        print(f"{len(insts)} instances falsified in {a.only_falsified_from}", flush=True)
    if not insts:
        print("no instances left to run", flush=True)
        return
    methods = a.methods.split(",")
    # warm-up (compilation of every graph, CUDA context) before any timed run
    # the hybrid runs bxlevel_best_m10_f32_lines_cg inside, so it needs the same compiled solves
    solves = [("bxlevel_best_m10_f32_lines_cg" if ("hybrid" in m or "select" in m) else m) for m in methods]
    solves = [m for m in solves if "compiled" in m or ("xlevel" in m and m.endswith("_cg"))]
    if solves:
        from tool.batched import precompile
        tc = time.time()
        lines = [m for m in solves if "lines" in m]
        precompile(bundles=tuple(sorted({10 if "m10" in m else 3 for m in solves})),
                   dtypes=tuple(sorted({torch.float32 if "f32" in m else torch.float64 for m in solves}, key=str)),
                   mm=("vertex",) + (("lines",) if lines else ()),
                   proj_buckets=K_PROJ_BUCKETS_WIDE if lines else K_PROJ_BUCKETS, max_n=2 * a.batch)
        print(f"precompiled in {time.time() - tc:.0f}s", flush=True)
    name, ns, xl, xu = load(insts[0], base)
    if any(m.endswith("_cg") for m in methods):  # one network per run (all instances share it)
        from tool.batched import precompile_value_grad
        tc = time.time()
        L = ns.num_hidden
        precompile_value_grad(ns.weights[:L], ns.biases[:L], xl.numel(), dtype=dt, max_n=2 * a.batch)
        print(f"precompiled bound graphs in {time.time() - tc:.0f}s", flush=True)
    for m in methods:
        run_batched_bab(ns, xl, xu, factory(m)[0], time_limit=min(30, a.time_limit), batch=a.batch, dtype=dt,
                        check_leaves=a.check_leaves, leaf_lp_budget=a.leaf_lp_budget,
                        lp_close_leaves=a.lp_close_leaves, interm=a.interm)
    out = ROOT / "results" / "raw" / f"gpubab_{a.tag}.jsonl"
    res = []
    t0 = time.time()
    with open(out, "w") as f:
        for inst in insts:
            name, ns, xl, xu = load(inst, base)
            for m in methods:
                mk, obj = factory(m)
                st = run_batched_bab(ns, xl, xu, mk, time_limit=a.time_limit, batch=a.batch, dtype=dt, name=name,
                                     check_leaves=a.check_leaves, leaf_lp_budget=a.leaf_lp_budget,
                        lp_close_leaves=a.lp_close_leaves, interm=a.interm)
                st["method"] = m
                if obj is not None:
                    st["select_log"] = obj.log
                res.append(st)
                f.write(json.dumps(st) + "\n")
                f.flush()
                print(f"{name:32s} {m:26s} {st['result']:8s} {st['time']:7.2f}s domains {st['domains']:7d} "
                      f"evals {st['subdomain_evals']:8d} futile {st['futile_stops']:6d}", flush=True)
    (out.with_suffix(".manifest.json")).write_text(json.dumps(dict(command=" ".join(sys.argv), env=environment_manifest(),
                                                                 gpu=torch.cuda.get_device_name(0),
                                                                 n_instances=len(insts), wall=time.time() - t0), indent=1))
    by = {}
    for r in res:
        by.setdefault(r["method"], []).append(r)
    print(f"{'method':26s} verified  sum_time  sum_domains  sum_evals  median_open_unsolved")
    for m, rs in by.items():
        uns = [r["open"] for r in rs if r["result"] != "verified"]
        print(f"{m:26s} {sum(r['result'] == 'verified' for r in rs):8d} {sum(r['time'] for r in rs):9.1f} "
              f"{sum(r['domains'] for r in rs):12d} {sum(r['subdomain_evals'] for r in rs):10d} "
              f"{stt.median(uns) if uns else 0:10.0f}")


if __name__ == "__main__":
    main()
