# benchmark/

Benchmark assets plus the shared problem definitions that every optimizer is evaluated on.

| path | what |
|---|---|
| `vnncomp/mnist_fc`, `vnncomp/oval21`, `vnncomp/cifar2020` | Decompressed ONNX and VNNLIB (v1 format) with `instances.csv`. Sparse checkouts of [VNNLIB/Benchmarks_fc](https://github.com/VNNLIB/Benchmarks_fc) @ `2de02c9a` and [VNNLIB/Benchmarks_conv](https://github.com/VNNLIB/Benchmarks_conv) @ `3812a607` (`vnncomp/SOURCES.txt`). Raw checkouts are kept in `vnncomp/src_*`. Only mnist_fc is used so far; oval21/cifar2020 are convolutional and need a conv-capable reference g. |
| `betabench/` | Python package: reference g(β) (`crown.py`), frozen subdomains (`subdomain.py`), toy objectives (`toy.py`), LP/MILP oracles (`oracle.py`), timing harness (`harness.py`), mini-BaB (`bab.py`), suite loader (`suites.py`), ONNX/VNNLIB loaders (`nets.py`). |
| `suites/tiny.pt` | 226 frozen subdomains on hand-built 2-1-1/2-2-1/2-4-1 nets and seeded random 1/2/3-hidden-layer nets, with LP `g*` (exact for 176 structurally concave ones). |
| `suites/mnist_256x2.pt` | 5658 subdomains harvested by our mini-BaB on 82 (property, label) pairs of mnist_fc 256x2 whose root bound is in [-2.6, 0). Intermediate bounds are recomputed per subdomain. Exact LP `g*` for every entry; warm-start β₀ from the parent. |
| `suites/mnist_256x2_root.pt` | Same harvesting, but with alpha-beta-CROWN-style frozen bounds (root bounds, split neurons clipped). 5840 entries. |

Suites are split train/val/test **by (property, label) instance**: every third instance in sorted order is validation, the rest test. Tuning only ever reads `val`.

Rebuild (deterministic, CPU):
```bash
python scripts/make_suites.py tiny
python scripts/make_suites.py mnist --max-domains 100                 # ~5 min
python scripts/make_suites.py mnist --max-domains 100 --interm root   # ~11 min
```
Re-download the VNN-COMP assets with `benchmark/setup.sh`.
