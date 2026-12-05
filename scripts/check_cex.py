"""Independently confirm every counterexample in a gpubab jsonl with onnxruntime (float32, the ONNX model's own
precision): the witness must lie in the vnnlib box and give Y_j > Y_t (margin < 0).

  python scripts/check_cex.py results/raw/gpubab_<tag>.jsonl
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from benchmark.betabench.nets import parse_vnnlib_robustness  # noqa: E402
from run_bab import instances  # noqa: E402


def main():
    base = ROOT / "benchmark/vnncomp/mnist_fc"
    pool = {i[0]: i for i in instances("mnist_256x2", "test")}
    sess = {}
    n_ok = n_bad = n_nox = 0
    for line in open(sys.argv[1]):
        r = json.loads(line)
        if r["result"] != "falsified":
            continue
        if "cex_x" not in r:
            n_nox += 1
            continue
        name, onnx_p, vnn, j = pool[r["instance"]]
        xl, xu, pairs = parse_vnnlib_robustness(base / vnn)
        t = [a for a, b in pairs if b == j][0]
        if onnx_p not in sess:
            sess[onnx_p] = ort.InferenceSession(str(base / onnx_p))
        s = sess[onnx_p]
        inp = s.get_inputs()[0]
        x = np.asarray(r["cex_x"], dtype=np.float64)
        inside = bool(((x >= xl.numpy().reshape(-1) - 1e-12) & (x <= xu.numpy().reshape(-1) + 1e-12)).all())
        shape = [d if isinstance(d, int) else 1 for d in inp.shape]
        y = s.run(None, {inp.name: x.astype(np.float32).reshape(shape)})[0].reshape(-1)
        m = float(y[t] - y[j])
        ok = inside and m < 0
        n_ok += ok
        n_bad += not ok
        print(f"{r['instance']:30s} {r['method']:30s} in box {inside} onnx margin {m:+.3e} {'OK' if ok else 'NOT CONFIRMED'}")
    print(f"confirmed {n_ok}, not confirmed {n_bad}, without witness {n_nox}")


if __name__ == "__main__":
    main()
