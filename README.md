# Target-Aware Optimization for Neural Network Verification

Code, data and paper for **TargetLevel**, a target-aware optimizer for the Lagrange multipliers β in
branch-and-bound (BaB) neural network verification. The report is `paper/main.tex`.

## Idea

β-CROWN-style verifiers bound each subdomain (branch) with a lower bound g(β), and the subdomain is proved
once g(β) > 0. Verifiers such as αβ-CROWN and NeuralSAT choose β with about 20 Adam steps. Adam ignores that
only g > 0 is needed, so provable subdomains are missed and hopeless ones use all 20 steps.

Each evaluation of g gives a *cut*, a line that lies above g; together the cuts form a *roof*. TargetLevel
moves to the closest β where the roof reaches a positive target, and stops as soon as the roof is below 0
everywhere, which proves that no β can work (the *hopeless certificate*). The certificate is proven where g is
concave, which holds under a per-subdomain structural condition (e.g., every network with two hidden layers).

## Results (from the paper)

- On the same subdomains, TargetLevel proves 3–9× more subdomains than Adam on the MNIST networks and ties
  on oval21 and ReLUSplitter.
- It stops 99.7% of hopeless subdomains after 3.1 tries on MNIST 256×2, with no false stops.
- End to end on MNIST 256×2, it solves 54/54 instances in 105 s; Adam solves 42 in about 745 s, and Adam with
  100 steps solves 52 and is 3.3× slower.
- The gain tracks how far Adam stops from the best β (its headroom). Where Adam is already optimal,
  TargetLevel ties and is slightly slower.

## Layout

| path | contents |
|---|---|
| `paper/` | report (`main.tex`, `refs.bib`, `toolname.tex`, `figures/`) |
| `tool/batched.py` | `BatchedXLevel` (TargetLevel, GPU-batched) and `BatchedAdam` (baseline) |
| `tool/` | earlier CPU variants and explored methods |
| `benchmark/betabench/` | bound computation g(β), subdomains, batched GPU BaB verifier |
| `benchmark/instances/` | instance lists for the ten networks |
| `scripts/` | experiment, summary and figure scripts (`methods.py` lists named configurations) |
| `results/tables/` | summarized results; raw logs in `results/raw/` are not tracked |
| `notes/` | experiment log and code maps |
| `slide/` | talk slides |

In the code, TargetLevel is called `xlevel`; the paper's configuration is `bxlevel_best_m10_f32_lines_cg`.

## Reproduce

Requires PyTorch with CUDA (we used one RTX 5090) and the VNN-COMP assets (`benchmark/setup.sh`).

```bash
python -m pytest tests -q

# same subdomains (Fig. 1), per network
python scripts/piece_compare.py --suite mnist_256x2 --tag mnist_256x2   # other nets: --instances-json benchmark/instances/<net>.json

# end to end (Tab. 2), 60 s per instance; use --instances-json for the other networks
python scripts/run_gpu_bab.py --time-limit 60 --interm alpha --check-leaves --lp-close-leaves --leaf-lp-budget 50 \
  --methods badam_abcrown_mnistfc_cg,badam_abcrown_mnistfc_it100_nopat_cg,bxlevel_best_m10_f32_lines_cg \
  --tag gpu_e2e_mnist_256x2

# paper figures (reads results/raw/)
python scripts/make_paper_figures.py
```

Upstream verifiers used for reference settings: [αβ-CROWN](https://github.com/Verified-Intelligence/alpha-beta-CROWN)
and [NeuralSAT](https://github.com/dynaroars/neuralsat).
