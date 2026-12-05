# Code map

## Upstream verifiers (read-only clones in `baselines/upstream/`)

| verifier | commit | detailed map |
|---|---|---|
| alpha-beta-CROWN | `b58d83ccb32469fc7ae9304fa1d33568ea76b00e` (submodule auto_LiRPA `e3930353a3589f7d10879f1e71223d1eefb57196`, v0.8.0) | `notes/code_map_abcrown.md` |
| NeuralSAT | `c5097698a32a6dc04d176dcf72b61a931b89cdac` (vendored auto_LiRPA 0.6.0 fork) | `notes/code_map_neuralsat.md` |

Key facts, verified by reading or running the code; see the detailed maps for file:line references.

- **Where g is computed.**
  - abcrown: `update_bounds_core` → `compute_bounds(method='CROWN-optimized')` → `_get_optimized_bounds`
    (`auto_LiRPA/optimized_bounds.py:471-1149`). Beta enters at the pre-activation split nodes through
    `beta_crown_backward_bound` (`auto_LiRPA/beta_crown.py:242`).
  - NeuralSAT: the same code path in its vendored copy, via `NetworkAbstractor._forward_hidden`
    (`abstractor/abstractor.py:338-443`).
- **Beta sign convention.** Both bound `m(x) − Σ β_j sgn_j z_j` with `β >= 0`, where sgn = +1 means active. Our
  reference uses the same convention.
- **BaB defaults.**
  - Adam with torch defaults, recreated for every bound call, with `ExponentialLR(0.98)`.
  - Beta and alpha are optimized **jointly**.
  - Beta is projected with `clamp(min=0)`; alpha with `clamp(0, 1)`.
  - Keep-best on the bound.
  - Early stop when all domains pass the threshold or after patience 10.
  - Closure is **strict**: `lb > rhs`.
- **Beta-optimizer defaults.**

  | source | lr_beta | lr_alpha | iterations | batch | stored alpha |
  |---|---|---|---|---|---|
  | abcrown `arguments.py` | 0.05 | 0.01 | 50 | | |
  | abcrown `vnncomp22/mnistfc.yaml` (printed by a stock run) | 0.03 | 0.01 | 20 | 4096 | float16 |
  | NeuralSAT `params.py` | 0.1 | 0.1 | 20 | 1000 | float16 |

- **Intermediate bounds in BaB.** Frozen and inherited from the parent; the split neuron is clipped at 0
  (abcrown: `fix_interm_bounds=True` hard-coded at `stage_solve.py:54`). Our `interm="root"` suite variant reproduces
  this.
- **Freezing alpha.** Use `lr_alpha=0`. Setting `enable_alpha_crown=False` silently changes g.
- **Keep-best mismatch.** Parameters are snapshotted less often than the bound, so the returned beta may not reproduce
  the returned bound. abcrown re-evaluation differed at the 1e-6 level.
- **Integration points for a custom beta step.** `optimized_bounds.py` at the optimizer construction, the step, the
  projection and the scheduler. The NeuralSAT map names the exact lines. The `decision_thresh` already reaches the
  optimizer (unused in NeuralSAT).

## This repository

| path | content |
|---|---|
| `benchmark/vnncomp/{mnist_fc,oval21,cifar2020}` | Decompressed ONNX + VNNLIB (v1). Sources and commits in `benchmark/vnncomp/SOURCES.txt`. |
| `benchmark/betabench/crown.py` | **Reference g(β)**: fixed-alpha beta-CROWN backward bound for FC ReLU nets; intermediate-bound computation (CROWN/IBP); alpha-CROWN for producing snapshots. |
| `benchmark/betabench/subdomain.py` | `Subdomain` (frozen snapshot) and `CrownBetaProblem` (value, supergradient, Huber smoothing, Slater majorants, structural concavity flag). |
| `benchmark/betabench/toy.py` | Stage-0 analytic objectives with exact LP optima. |
| `benchmark/betabench/oracle.py` | Relaxation LP (Prop. 2, exact `g*` and `β*` under Prop. 1), Gurobi MILP for the true min over F. |
| `benchmark/betabench/harness.py` | `Tracker` (evaluation counting, budget, certification rule, keep-best) and `run_optimizer` (record schema per README §11). |
| `benchmark/betabench/bab.py` | Minimal best-first BaB (BaBSR-like branching, warm-started β). Used to harvest subdomains and for end-to-end comparisons. |
| `benchmark/suites/*.pt` | Frozen suites (`tiny`, `mnist_256x2` with recomputed bounds, `mnist_256x2_root` with abcrown-style frozen bounds). |
| `baselines/optimizers.py` | Projected Adam with upstream presets, projected subgradient. |
| `baselines/abcrown_stock/` | Stock alpha-beta-CROWN runs on mnist_fc (unmodified upstream). |
| `tool/polyak.py` | Target-aware projected Polyak (margin target, damping, CFM deflection, stall guard, optional futility monitor). |
| `tool/futility.py` | Certificates (single cut, Slater region cut, bundle LP, relaxation LP), `FutilityMonitor`, and `WithFutility` (wraps any optimizer). |
| `tool/smoothing.py` | Huber smoothing + accelerated projected gradient (Tseng), continuation, backtracking. |
| `tool/hybrid.py` | Polyak→Adam and Adam→Polyak schedules. |
| `scripts/` | `methods.py` (named configs), `make_suites.py`, `tune.py` (val only), `run_micro.py`, `summarize.py`, `run_bab.py`, `summarize_bab.py`, `concavity_scan.py`, `nonconcavity_search.py`. |
| `tests/` | 51 tests: soundness (MILP/LP/sampling), concavity/supergradients (incl. autodiff tie bug), Polyak hitting time, futility (zero false-futility), smoothing bias/gradients. |
