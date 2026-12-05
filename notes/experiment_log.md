# Experiment log

Environment:
- conda env `abcrown26`: Python 3.11.14, torch 2.8.0+cu128, numpy 1.26.4, scipy 1.16.3 (HiGHS), gurobipy 12.0.0 (academic license).
- CPU only, float64. The RTX 5090 was unavailable (F8).
- Every `results/raw/*.jsonl` has a `.manifest.json` with the command and environment.

## 2026-11-05: run 1 (setup and first comparisons)

### E0. Upstream baselines
- Stock alpha-beta-CROWN, unmodified, CPU, `vnncomp22/mnistfc.yaml`: 7/7 mnist_fc instances verified (`baselines/abcrown_stock/results/summary.csv`).
- In the stock config, BaB is a small share of runtime. For example, 256x4 prop_6 spent 0.39 s in BaB vs 85.7 s in MIP refinement.
- A plain-BaB variant (MIP refinement off) explores up to 126k domains. That variant is the relevant workload for beta optimization.
- Command: `cd baselines/abcrown_stock && DEVICE=cpu ./run_stock.sh`.

### E1. Tests
- Command: `python -m pytest tests -q` gives 51 passed, 3 skipped (the skips are subdomains without unstable neurons or infeasible relaxations).

### E2. Concavity
- `python scripts/concavity_scan.py tiny`: 0 violations on 226 tiny subdomains, of which 176 are structurally concave.
- `python scripts/nonconcavity_search.py`: violations ≤ 5.2e-5, only at 4 hidden layers with `opt_sub` alpha (F5).

### E3. Toy microbenchmark (Stage 0)
- Commands:
  - `python scripts/tune.py --suite toy --max-evals 200`
  - `python scripts/run_micro.py --suite toy --split test --max-evals 200 --tag main`
  - `python scripts/summarize.py results/raw/micro_toy_test_main.jsonl`
- Results on the 9 reachable test toys:

  | method | certified | median evals |
  |---|---|---|
  | Polyak δ=0.1 | 9/9 | 3 |
  | smoothing AGD | 9/9 | 7–27 |
  | abcrown-default Adam | 6/9 | 32 |
  | pure target-0 Polyak | 2/9 | – |

- Unreachable toys: no method certified any. Region-cut and bundle certificates stopped 6/8 and 8/8 respectively, with zero false futility.
- The toy validation split (5 problems) is too small: `polyak_tuned` overfit and certified only 4/9.

### E4. mnist_fc 256x2 frozen subdomains, 20 evaluations (abcrown mnistfc cap)
- Commands:
  - `python scripts/make_suites.py mnist --max-domains 100`
  - `python scripts/tune.py --suite mnist_256x2 --max-evals 20 --workers 64`
  - `python scripts/run_micro.py --suite mnist_256x2 --split test --max-evals 20 --workers 64 --tag e20`
  - `... --tag e20_fut --methods <futility combos>`
- Table: `results/tables/micro_mnist_256x2_test_e20.md` and `..._e20_fut.md`.
- Test strata (n = 3762), from the exact LP `g*`:

  | stratum | count | note |
  |---|---|---|
  | `g* < 0` | 2594 | uncertifiable with this relaxation |
  | `g* = +∞` | 892 | relaxation-infeasible split set |
  | finite `g* > 0` | 103 | |
  | already positive at warm start | 167 | |
  | LP failed (unknown) | 5 | |
  | borderline | 1 | |

- Results (fraction certified, or futility detection):

  | method | finite g*>0 (103) | g*=+∞ (892) | g*<0: futile stops / mean evals spent |
  |---|---|---|---|
  | Adam abcrown-mnistfc (lr .03, 20 it, patience 10) | 0.54 | 0.07 | 0 / 18.3 |
  | Adam abcrown default (lr .05) | 0.71 | 0.16 | 0 / 20 |
  | Adam NeuralSAT default (lr .1) | **0.81** | 0.23 | 0 / 16.6 |
  | Adam tuned on val (lr 30, no decay) | 0.09 | **0.88** | 0 / 20 |
  | projected subgradient c/sqrt(k+1), c=1 | 0.76 | 0.26 | 0 / 20 |
  | Polyak target 0 (README formula) | 0.00 | 0.00 | 0 / 20 |
  | Polyak δ=1·\|g0\| | 0.63 | 0.27 | 0 / 20 |
  | Polyak δ=0.5 + CFM deflection | 0.57 | 0.26 | 0 / 20 |
  | smoothing + AGD (ρ=0.05) | 0.68 | 0.12 | 0 / 20 |
  | **Adam NeuralSAT + single-cut futility** | 0.81 | 0.23 | **1594 (61%) / 9.9** |
  | Polyak δ=0.5 + single-cut futility | 0.57 | 0.21 | 1190 (46%) / 13.0 |
  | Polyak δ=0.5 + relaxation-LP futility | 0.57 | 0.21 | 2594 (100%) / 1, but +3189 s of LP time |

- False futility: 0 in every configuration.
- The abcrown-faithful suite (`mnist_256x2_root`, frozen root bounds) gives the same ordering:

  | method | finite g*>0 (102) |
  |---|---|
  | NeuralSAT Adam | 0.77 |
  | subgradient | 0.73 |
  | Polyak δ=1 | 0.64 |
  | smoothing | 0.63 |
  | abcrown-mnistfc Adam | 0.36 |

  Single-cut futility with Adam stops 1910/2802 (68%) of the `g* < 0` subdomains; mean evaluations drop from 16.2 to 8.7.

### E5. End-to-end mini-BaB (our verifier, not abcrown)
- Setup: 54 test (property, label) instances; up to 300 domains or 90 s; 20 evaluations per domain.
- Command: `python scripts/run_bab.py --methods ... --max-domains 300 --time-limit 90 --workers 24 --tag e2e_v2`.
- Summary: `python scripts/summarize_bab.py results/raw/bab_e2e_v2.jsonl adam_neuralsat_default` → `results/tables/bab_e2e_v2.md`.
- Verified counts:

  | methods | verified |
  |---|---|
  | NeuralSAT Adam, + single cut, subgradient, smoothing | 23/54 |
  | abcrown-mnistfc Adam, Polyak δ=1 | 22/54 |
  | Polyak + single cut | 21/54 |

  Every timeout hit the 300-domain cap.
- Geometric-mean time ratio on mutually verified instances, vs NeuralSAT Adam:

  | method | time ratio |
  |---|---|
  | + single cut | 0.95 |
  | Polyak + single cut | 0.94 |
  | Polyak δ=1 | 1.02 |
  | subgradient | 1.04 |
  | abcrown-mnistfc Adam | 1.05 |
  | smoothing | 1.07 |

- Domain ratios are within 1.00–1.02. The optimizer is only about 40% of mini-BaB time, so the single cut's 15% per-domain optimizer saving becomes about 5% end to end.
- The first attempt (`bab_e2e_v1`, method-major job order, 100 workers on a loaded machine) produced confounded timings. Do not use it.

## 2026-11-06: run 2 (alternatives to Polyak; checks of the proposal claims)

### E6. New methods on frozen mnist 256x2 subdomains (test split, 20 evaluations)
- Command: `python scripts/run_micro.py --suite mnist_256x2 --split test --max-evals 20 --workers 40 --tag e20_run2 --methods ...`
  (same on `mnist_256x2_root`).
- Tables: `results/tables/micro_mnist_256x2*_test_e20_run2.md`.
- Results, recompute suite (root suite in parentheses):

  | method | finite g*>0 | g*=+∞ | g*<0: futile stops / mean evals |
  |---|---|---|---|
  | Adam NeuralSAT (reference) | 0.81 (0.77) | 0.23 (0.23) | 0 / 16.6 |
  | Adam NeuralSAT + single cut | 0.81 (0.77) | 0.23 (0.23) | 1594 / 9.9 (1910 / 8.7) |
  | **target-level bundle, δ=1, m=10** | **0.98 (1.00)** | **0.99 (1.00)** | **2585 / 3.1 (2794 / 2.8)** |
  | target-level bundle, δ=1, m=3 | 0.96 (0.95) | 0.99 (0.99) | 2491 / 3.9 (2762 / 3.2) |
  | bold-driver Adam | 0.89 (0.87) | 0.54 (0.65) | 0 / 20 |
  | Polyak in Adam's metric, δ=1 | 0.78 (0.75) | 0.35 (0.37) | 0 / 20 |
  | Polyak restart (T1c, theory) | 0.46 | 0.17 | 0 / 20 |

- False futility: 0 everywhere.
- **Wall-time caveat:** the level method's QP/LP overhead (OSQP and HiGHS from Python, ~1–5 ms per call) makes it
  *slower per uncertifiable subdomain* than Adam + single cut (24 vs 15 ms/subdomain on the root suite) despite 3×
  fewer evaluations. On GPU-batched verifiers the evaluation is cheaper still, so a batched/closed-form projection is
  required before porting.

### E7. Claim checks
- Commands: `python scripts/check_claims.py claim1|claim2|claim2_lp|claim3`.
- See `notes/claims_check.md`. Summary:
  - (1) false as stated; the window/restart versions are proved, with 0 violations on 143 real subdomains.
  - (2) sound in float64 (0/254,960 adversarial false futility); float32 needs a margin of ~1e-6.
  - (3) the O(1/k) theorem holds (0/240 violations), but subgradient (slope −1.25) and Adam (−4.55) are not slower
    in practice.

### E8. Polyak restart / window tests
- `tests/test_polyak.py`: window tightness, restart fix, level-method bound.
- Full suite: 54 passed, 3 skipped.

### E9. End to end at equal wall time (mini-BaB, 180 s per instance, no domain cap, 54 test instances)
- Command: `python scripts/run_bab.py --methods adam_neuralsat_default,adam_neuralsat_default+single_cut,level_d1_m3,bold_adam+single_cut --max-domains 1000000 --time-limit 180 --workers 32 --tag e2e_run2_time`.
- Table: `results/tables/bab_e2e_run2_time.md`.

  | method | verified | evals/domain | ms per eval incl. overhead | ms optimizer/domain |
  |---|---|---|---|---|
  | Adam NeuralSAT | 33 | 13.6 | 1.83 | 24.8 |
  | Adam + single cut | 33 | 12.4 | 1.99 | 24.7 |
  | bold Adam + single cut | 33 | 14.0 | 1.60 | 22.4 |
  | level (δ=1, m=3) | **31** | **8.9** | **7.34** | 65.0 |

- **On mutually verified instances:** domains 0.97×, time 1.10× vs Adam. The two instances lost were solved by
  Adam with 2.7k domains; level got through only 1.7–1.8k in 180 s.
- **On the 21 instances neither solved:** level leaves 5–15× fewer open domains (for example prop_12_0.03_y0: 119
  open vs 1158) and closes 30–45% of explored domains vs 0–36%. **Its tree is far smaller, but the Python QP/LP
  overhead (4× per evaluation) wastes the advantage.**
- **Decision:** before any port to a verifier, make the projection cheap. Use a closed form for m ≤ 2, a batched
  active-set or GPU QP, and the LP only every few steps. Then rerun E9.
- The earlier 300-domain-cap comparison (`bab_e2e_run2`) hid both effects; do not use it.

## 2026-11-06: run 3 (making the level method cheap)

### E10. Cuts-only projection + clip (`tool/fastlevel.py::FastLevel`): NEGATIVE
- Command: `python scripts/run_micro.py --suite mnist_256x2 --split test --max-evals 20 --workers 40 --tag e20_run3 --methods ...`
- Table: `results/tables/micro_mnist_256x2_test_e20_run3.md`.
- Per-step overhead drops from ~5 ms (OSQP + LP) to ~0.1 ms (NNLS-dual + numpy pair certificate). The theory (T5)
  still holds.
- But accuracy collapses:

  | stratum | fast level | exact level | Adam |
  |---|---|---|---|
  | finite g*>0 | 0.71–0.77 | 0.96 | 0.81 |
  | g*=+∞ | 0.40–0.47 | 0.99 | – |
  | g*<0 futility detection | 82–85% | 96% | – |

- **Conclusion:** the β >= 0 bounds must be inside the projection.

### E11. Exact projection by projected Newton on the dual (`ExactFastLevel`, "xlevel"): POSITIVE (microbenchmark)
- **Solver.** Projected Newton on the m-dimensional dual of the projection onto (cuts ∩ β >= 0). The result is
  accepted only if it reports convergence and satisfies all cuts; otherwise it falls back to OSQP. Validation vs OSQP:
  accepted solutions agree to ≤ 6e-7 relative; median 230 µs per projection.
- Command: `... --tag e20_run3b --methods ...xlevel...`
- Table: `results/tables/micro_mnist_256x2_test_e20_run3b.md`.
- Results:

  | method | finite g*>0 | g*=+∞ | g*<0: futile / mean evals | total s |
  |---|---|---|---|---|
  | Adam NeuralSAT | 0.81 | 0.23 | 0 / 16.6 | 143 |
  | Adam + single cut | 0.81 | 0.23 | 1594 / 9.9 | 64 |
  | level (OSQP), m=3 | 0.96 | 0.99 | 2491 / 3.9 | 67 |
  | **xlevel, m=3** | **0.95** | **0.99** | **2496 / 3.9** | **33** |
  | xlevel, m=10 | 0.97 | 1.00 | 2590 / 3.1 | 40 |

- OSQP fallbacks: 6% of evaluations at m=3, 15% at m=10. Zero false futility everywhere.

### E12. End to end at equal wall time with xlevel (run 3; 180 s per instance, 54 test instances)
- Command: `python scripts/run_bab.py --methods adam_neuralsat_default,adam_neuralsat_default+single_cut,xlevel_d1_m3,xlevel_d2_m3,level_d1_m3 --max-domains 1000000 --time-limit 180 --workers 32 --tag e2e_run3_time`.
- Table: `results/tables/bab_e2e_run3_time.md`.

  | method | verified | gmean time vs Adam (both verified) | summed time, both verified | median open domains on unsolved | ms optimizer/domain |
  |---|---|---|---|---|---|
  | Adam NeuralSAT | 33 | 1.00 | 906 s | 1179 | 21.4 |
  | Adam + single cut | 33 | 0.96 | 837 s | 1074 | 20.5 |
  | **xlevel δ=1, m=3** | **34** | **0.81** | **827 s** | **311** | 23.7 |
  | xlevel δ=2, m=3 | 32 | 0.90 | 850 s (vs 834) | 161 | 25.2 |
  | level (OSQP) δ=1, m=3 | 34 | 0.93 | 986 s | 152 | 56.7 |

- **Noise warning.** `level_d1_m3` verified 31 in run 2 (E9) but 34 here with identical code. Instance counts at the
  time limit move by ±2–3 with machine load, so single runs cannot separate methods by 1–2 instances.
- Repetitions `e2e_run3_time_rep2` and `_rep3` (Adam vs xlevel only) quantify this noise.

### E13. Repetitions of E12 (Adam vs xlevel δ=1, m=3; tags `e2e_run3_time_rep2`, `_rep3`)

| run | verified (Adam / xlevel) | gmean time ratio (both verified) | summed time, both verified (xlevel / Adam) | median open domains on unsolved (xlevel / Adam) |
|---|---|---|---|---|
| E12 | 33 / 34 | 0.81 | 827 / 906 s | 298 / 1176 |
| rep2 | 35 / 35 | 0.88 | 1056 / 1168 s | 266 / 1138 |
| rep3 | 35 / 35 | 0.92 | 1035 / 1206 s | 271 / 1141 |

- Pooled over the 3 runs, instances with ≥ 50 domains (n = 52): gmean time ratio 0.855 (range 0.34–1.68).
- Flaky instances: Adam `prop_1_0.03_y0` and `prop_5_0.05_y0`; xlevel `prop_5_0.05_y0`. Both methods verify the
  same 33–35 instances; the counts differ only by timing noise.
- **Conclusion:** a consistent but modest end-to-end gain. 9–14% less time on solved instances, and about 4× fewer
  open domains left on unsolved ones. The number of instances solved within 180 s does not change.

### E14. xlevel on the abcrown-style suite (`mnist_256x2_root`, test, 20 evaluations; tag `e20_run3b`)

| method | finite g*>0 | g*=+∞ | g*<0: futile / mean evals | total s |
|---|---|---|---|---|
| Adam NeuralSAT | 0.77 | 0.23 | 0 / 16.2 | 125 |
| Adam + single cut | 0.77 | 0.23 | 1910 / 8.7 | 65 |
| level (OSQP) m=3 | 0.95 | 0.99 | 2762 / 3.2 | 70 |
| **xlevel m=3** | **0.94** | **0.99** | **2761 / 3.2** | **31** |
| xlevel m=10 | 1.00 | 0.99 | 2800 / 2.7 | 38 |

### E15. Longer budget on the hard instances (600 s; the 20 instances unsolved in E12; tag `e2e_run3_long600`)
- Command: `python scripts/run_bab.py --methods adam_neuralsat_default,xlevel_d1_m3 --time-limit 600 --max-domains 1000000 --workers 40 --only-unsolved-from results/raw/bab_e2e_run3_time.jsonl --tag e2e_run3_long600`.
- Verified: Adam 2/20, xlevel 3/20. xlevel additionally solves `prop_5_0.05_y7` in 540 s.
- Still unsolved: median open domains 499 (xlevel) vs 2038 (Adam).
- `prop_2_0.03_y9` ends `unknown` for both. The mini-BaB reached fully-split leaves with lb < 0; it has no
  LP/attack leaf handling (a limitation of our verifier, not of the optimizer).
- **Takeaway:** the smaller frontier converts into solved instances only slowly. At this scale, branching dominates
  and the inner optimizer gives about +1 instance.

## 2026-11-06: run 4 (can the method optimise alpha?)

Code:
- `CrownAlphaBetaProblem` (`benchmark/betabench/subdomain.py`): variables are β plus the top hidden layer's alphas
  that matter, box [0, 1].
- `relaxation_lp(free_alpha_layers=...)` (`oracle.py`): a triangle lower relaxation on the freed layers.
- `load_suite(variables="alpha_top")` and `run_micro.py --variables alpha_top`.
- `AdamAlphaBeta` / `adam_abcrown_mnistfc_joint` (lr_beta 0.03, lr_alpha 0.01).
- `scripts/alpha_headroom.py` and `scripts/alpha_compare.py`. Tests: `tests/test_alpha.py` (63 passed, 3 skipped
  overall).

### E16. Concavity in (alpha, β)

Midpoint tests (`results/tables/alpha_concavity_{tiny,mnist_256x2}.md`):

| hidden layers | β only | (top-layer alpha, β) | (all alpha, β) |
|---|---|---|---|
| 1 (tiny) | 0/2000 | 0/2000 | 0/2000 |
| 2 (tiny) | 0/1280 | 0/1280 | 221/1280, worst rel. 0.18 |
| 3 (tiny) | 0/1240 | 0/1240 | 176/1240, worst rel. 0.16 |
| 2 (mnist, 600 subdomains) | 0/6000 | 0/6000 | 913/6000, worst rel. 0.23 |

- **Concave block.** The top-layer alphas enter like top-layer betas, so (top alpha, β) is a concave block under
  the Prop. 1 condition (Prop. 1' in `mathematical_assumptions.md`).
- **Non-concave jointly.** All alphas together are not jointly concave once there are ≥ 2 hidden layers.

### E17. How much do the alphas add? (exact LPs, all subdomains)

Tables: `results/tables/alpha_headroom_{mnist_256x2,mnist_256x2_root}.md`.

| suite | fixed-alpha g* < 0 | closable with top alpha free | closable with all alpha free (upper bound) |
|---|---|---|---|
| recompute (5658) | 3861 | 40 (1.0%) | 70 (1.8%) |
| root / abcrown-style (5840) | 4244 | 44 (1.0%) | 76 (1.8%) |

- **Exactness check.** The top-free LP is the exact optimum of the concave block: 2500-iteration Adam reaches it to
  ≤ 1.2e-7 relative on 10 sampled subdomains (test `test_top_lp_is_attained`).
- **The headroom is concentrated at shallow depth.** Example: `prop_1_0.03_y0_d0` (the first child) goes from −0.232
  to +0.057. There the root alpha (frozen in our suites) is badly matched to the child's recomputed intermediate
  bounds. abcrown instead re-optimises alpha per subdomain, starting from the parent's alpha.

### E18. 300 sampled test subdomains: optimiser vs relaxation

Tables: `results/tables/alpha_compare_*.md`. Values are the fraction closable.

| bound | recompute | root |
|---|---|---|
| alpha frozen, β exact | 0.310 | 0.357 |
| Adam β only, 20 iterations | 0.120 | 0.137 |
| Adam all alpha + β, 20 iterations (abcrown lr) | 0.063 | 0.050 |
| Adam all alpha + β, 20 iterations (NeuralSAT lr) | 0.137 | 0.157 |
| top alpha + β exact (LP) | 0.317 | 0.370 |
| Adam all alpha + β, 500 iterations | 0.243 | 0.303 |
| alternating blocks, 3 rounds | 0.267 | 0.337 |
| all-alpha upper bound (triangle LP) | 0.320 | 0.393 |

The root sample over-represents the alpha gain: its sample has 6.2% of g* < 0 become closable, against 1.8% on the
full suite.

### E19. xlevel on the joint (top alpha, β) problem

Setup: test split, 20 evaluations. Tags: `e20_alphatop` (joint) and `e20_betaref` (β only, same subdomains).

| method | variables | reachable cert. | g*=+∞ cert. | g*<0 futile / evals | overall cert. | total s |
|---|---|---|---|---|---|---|
| Adam abcrown mnist_fc | β | 0.54 (n=103) | 0.07 | 0 / 18.3 | 0.08 | 425 |
| Adam abcrown mnist_fc joint | top alpha + β | 0.44 (n=132) | 0.07 | 0 / 19.2 | 0.08 | 458 |
| Adam NeuralSAT | β | 0.81 | 0.23 | 0 / 16.6 | 0.12 | 307 |
| Adam NeuralSAT (joint, lr 0.1) | top alpha + β | 0.76 | 0.24 | 0 / 18.0 | 0.13 | 405 |
| xlevel m=3 | β | 0.95 | 0.99 | 2496/2594 / 3.9 | 0.31 | 150 |
| xlevel m=3 | top alpha + β | 0.95 | 0.99 | 2465/2564 / 3.9 | 0.31 | 235 |
| xlevel m=10 | top alpha + β | 0.98 | 1.00 | 2559/2564 / 3.1 | 0.32 | 215 |

- 0 false futility. The pair certificate stays sound with α ≤ 1, because it bounds over β ≥ 0, which contains the
  box; it is only weaker there. The bundle LP and the single cut use the box exactly.
- **Conclusion:**
  - The method extends to the top-layer alphas unchanged and keeps its advantage over joint Adam.
  - The extra subdomains closed by alpha are about 1% here; the optimiser gap (Adam 8–13% vs about 31% possible) is
    far larger than the relaxation gap from freezing alpha.
  - The joint problem costs about 1.5× more time per run on CPU, since its dimension grows from about 1–10 to
    about 20–40.

## 2026-11-07: run 5 (deeper nets, alpha end to end, literature, batched GPU)

### E20. Deeper networks (`mnist_256x4`, 540 subdomains, 11 instances; 20 evaluations; tag `e20_deep`)

- **Suites.** `mnist_256x6` has only 32 subdomains and is not used.
  - With our plain-CROWN intermediate bounds, root bounds are very loose. The median root bound is −9 for 256x4
    and −1,445 for 256x6.
  - Only 11 (256x4) and 8 (256x6) of 270 property/label pairs have a root bound in [−2.6, 0).
  - So in our mini-verifier the intermediate bounds, not β, are the bottleneck on deep nets. abcrown optimises
    intermediate alphas there.
- **Concavity.** No 256x4 subdomain satisfies Prop. 1, so the futility certificates switch off automatically.
- **Stop correctness.** The fixed-alpha LP (an upper bound, valid without concavity) gives the ground truth for
  hopeless subdomains.

| method | closed | futile stops (all on LP < 0) | wrong stops | total s |
|---|---|---|---|---|
| Adam NeuralSAT | 71 | 0 | – | 27 |
| Adam abcrown mnist_fc | 51 | 0 | – | 102 (timing noise) |
| xlevel m=3 (sound: no stops) | 266 | 0 | – | 68 |
| xlevel m=3, `assume_concave` (heuristic stop) | 266 | 274/274 | **0** | **4.6** |

- **Fast closing holds without concavity.** xlevel closes all 251 subdomains that are LP-infeasible or LP-positive,
  against 22% for Adam.
- **Making the stop sound on deep nets is too expensive.** Confirming each heuristic stop with the LP costs about
  0.9 s, roughly 270 evaluations. The heuristic stop is the practical choice, and it cannot make the verifier
  unsound: a wrong stop only causes extra branching.

### E21. End to end with alpha re-optimised per subdomain (CPU mini-BaB, 180 s, 54 test instances; tag `e2e_run4_alpha`)

- **Setup.** Children inherit the parent's optimised alphas, as in abcrown.
- **Noise.** The machine was heavily loaded (load 40+), so differences of ±2 instances are noise.

| method | verified | median open domains on unsolved |
|---|---|---|
| Adam β only (alpha frozen at the root) | 33 | 921 |
| Adam all alpha + β (NeuralSAT lr) | 31 | 697 |
| Adam all alpha + β (abcrown lr 0.01/0.03) | 31 | 631 |
| xlevel β only | 30 | 195 |
| xlevel top alpha + β | 32 | 206 |

- Per-subdomain alpha brings no end-to-end gain here, which is consistent with E17's ~1% headroom.
- **Why per-subdomain gains don't carry over on CPU** (`bab_e2e_run3_time`):
  - The optimiser is only ~35–44% of BaB time.
  - xlevel costs 2.35 ms per evaluation against Adam's 1.54 ms (projection, OSQP fallback and bundle-LP overhead).
  - So xlevel's optimiser time per domain (23.7 ms) is not below Adam's (21.4 ms), despite 27% fewer evaluations.

### E22. Batched GPU optimisers (RTX 5090; whole test split of `mnist_256x2` as one batch, 3,762 subdomains)

- **Code:**
  - `benchmark/betabench/batched.py`: the batched bound, which matches `backward_bound` to 1e-14.
  - `tool/batched.py`:
    - `BatchedAdam`: manual Adam, pruning of closed subdomains, per-subdomain patience.
    - `BatchedXLevel`:
      - exact model maximum by vertex enumeration of the 3-cut dual LP, matching HiGHS on 120/120 cases;
      - exact projection by batched damped projected Newton, matching OSQP to within its tolerance;
      - optional `torch.compile` with CUDA graphs and shape bucketing.
  - `scripts/run_gpu_micro.py`; `tests/test_batched.py` (4 tests).
- **First version (negative, kept).** β never moved. All coordinates started at the β = 0 kink, so the Newton
  Hessian was empty. Fixed by counting boundary coordinates as free, adding gradient-step candidates and
  Levenberg–Marquardt damping. The CPU version had hidden the same issue behind its OSQP fallback.
- **Results (float32; float64 identical):**

| method | closable | g*=+∞ | hopeless: futile / evals | subdomain evals | GPU s |
|---|---|---|---|---|---|
| Adam NeuralSAT | 0.806 | 0.232 | 0 / 16.7 | 60,217 | 0.58–0.91 |
| Adam abcrown | 0.544 | 0.072 | 0 / 18.3 | 66,358 | 0.96–0.98 |
| xlevel batched (eager) | 0.961 | 0.991 | 2497/2594 / 3.9 | 15,759 | 0.48–0.73 |
| xlevel batched (compiled) | 0.961 | 0.991 | 2497/2594 / 3.9 | 15,759 | **0.27** |

- **Agreement and soundness.** The batched Adam reproduces the CPU Adam numbers exactly. The batched xlevel matches
  or exceeds the CPU xlevel, with 0 false futility.
- **Cost breakdown (eager, 20 iterations).**

  | | evaluation | overhead | overhead per iteration |
  |---|---|---|---|
  | Adam | 0.68 s | 0.02 s | 1 ms |
  | xlevel | 0.23 s | 0.41 s | 20 ms (eager), about 1–3 ms (compiled) |

  - The overhead is mostly projection kernel launches.
  - Capping Newton at 8–15 iterations changes no result.
  - Compilation is a one-off cost of about 90 s per process.

### E23. Batched GPU BaB, end to end (`benchmark/betabench/batched_bab.py`, `scripts/run_gpu_bab.py`)

- **Setup:** abcrown-style frozen root intermediate bounds (clipped at splits) and frozen root alpha. Each round
  pops the 1,024 worst-bound domains, branches each on its BaBSR-best neuron, and bounds the 2,048 children in one
  batch (warm-started from the parent's β). Only the β optimiser differs between runs.
- **Speed:** on mnist 256x2 the GPU BaB is far faster than the CPU mini-BaB (`prop_1_0.03_y0`: 4.5 s vs > 60 s).
- **Compilation.** Compiled xlevel needs pre-compiled graphs (`tool.batched.precompile`). Otherwise new shapes
  compile inside the timed region; the first attempt was aborted for this reason
  (`gpubab_gpu_e2e_v1_aborted_compile_in_timing.log`).
- **Memory.** Deep BaB subdomains have up to ~80 splits. The vertex enumeration then needs O(K³) memory per
  subdomain, and v2 ran out of GPU memory (`gpubab_gpu_e2e_v2_partial_oom.*`).
  - Fix: drop constraints with no positive slope (they hold on the whole simplex), and chunk over the batch.
- **Partial v2 result (11 instances; Adam / Adam abcrown / xlevel compiled / xlevel eager):**
  - Verified: 10/10/10/10 of 11.
  - Time: 73.5 / 74.2 / 76.6 / 95.0 s.
  - Domains: 389k / 349k / 180k / 176k.
  - Evaluations: 5.6M / 6.1M / 1.7M / 1.6M.
  - Geometric-mean time ratio of compiled xlevel to Adam on instances both verified: 0.97.
- **Hard instances (all time out at 60 s).** Adam processes about 400k domains and xlevel 145–178k: xlevel costs
  about 0.34 ms per domain against Adam's 0.15 ms. On a 256x2 net, evaluation is so cheap that xlevel's
  per-iteration solves (model maximum and projection), even compiled, outweigh its 3× fewer evaluations.
- **Timing noise.** On ~2 s instances, Adam's own time varies by up to 30% between runs with identical domain
  counts (shared machine, CPU-bound kernel launching).
- **Full v3 result (54 test instances, 60 s, RTX 5090; `results/tables/gpubab_gpu_e2e_v3.md`).** Negative for
  xlevel.

  | method | verified | domains | evaluations | median open (unsolved) | time / Adam on both verified |
  |---|---|---|---|---|---|
  | Adam NeuralSAT (lr 0.1) | 38 | 6.56M | 81.5M | 112,061 | 1.00 |
  | **Adam abcrown (lr 0.03)** | **41** | 5.40M | 76.1M | 148,703 | 1.05 |
  | xlevel m=3 compiled | 36 | 2.59M | 30.1M | 8,091 | 1.20 |
  | xlevel m=3 eager | 36 | 2.31M | 26.2M | 7,094 | 2.92 |

  - **Tree size and throughput.** On instances everyone verified, xlevel's tree is 0.74–0.87× Adam's, but its
    throughput is 1,241 vs 1,863 domains/s, so its time is 1.26×.
  - **Closing.** xlevel closes 43% of bounded domains, against 16–17% for Adam.
  - **The 5 instances only Adam verified** (all `prop_5_0.05`) end `unknown` under xlevel: fully split leaves (123
    splits) with lb < 0.
    - The exact LP shows these leaves are closable (g* = +0.22…+0.34).
    - It is not a soundness problem (no futile stop, U = +∞).
    - It is an optimisation failure (F14). Adam fails on these leaves too (0/12) but never creates them.
- **Fix candidate.** A larger bundle (m = 10) projected from the best point (stability center, as in proximal level
  bundle methods) closes 9/12 such leaves, against 0/12 for m = 3 or Adam.
  - On the shallow suite, m = 10 is as good or better: CPU 0.99/0.99/2585; GPU 0.981/0.982–0.999/2444–2448.
  - GPU batch time 0.33 s vs Adam 0.64 s.
  - Running as v4 (`gpubab_gpu_e2e_v4`).

### E24. GPU BaB with the fixed xlevel (m = 10 cuts, best-point center; tag `gpu_e2e_v4`, `results/tables/gpubab_gpu_e2e_v4.md`)

Setup: 54 mnist 256x2 test instances, 60 s, RTX 5090, float32. All graphs are precompiled (378 s, not timed).

| method | verified | sum time | domains | evaluations | median open (unsolved) | gmean time / Adam abcrown (both verified, ≥1 s) |
|---|---|---|---|---|---|---|
| Adam NeuralSAT (lr 0.1) | 38 | 981 s | 6.58M | 81.8M | 113,560 | 0.92 (n=20) |
| Adam abcrown (lr 0.03) | 41 | 916 s | 5.50M | 77.6M | 150,404 | 1.00 |
| xlevel m=3 | 36 | 956 s | 2.68M | 31.4M | 8,958 | 0.93 (n=18) |
| **xlevel m=10, best center** | **41** | **808 s** | 2.78M | **21.4M** | **3,552** | **0.82 (n=23)**; 0.59 for Adam ≥ 5 s |

- **Same instances.** xlevel m=10 verifies exactly the instances Adam abcrown verifies. It fixes all 5 F14 failures
  with no open leaves.
- **Gains grow with difficulty:**

  | Adam's time | xlevel / Adam |
  |---|---|
  | < 2 s | 1.0–1.3 (overhead) |
  | 2–10 s | 0.70–0.87 |
  | > 10 s | `prop_5_0.05` y3/y9/y2: 0.66 / 0.37 / 0.31 (11.1 vs 16.8 s, 17.6 vs 47.6 s, 17.9 vs 57.1 s) |

  - Summed over instances both verified: 99 s vs 182 s.
- **Evaluations and frontier.** 3.6× fewer evaluations than Adam abcrown; median open frontier on unsolved
  instances 42× smaller.
- **Caveats:**
  - Our mini-verifier: frozen root intermediate bounds and frozen root alpha, no attacks, no LP leaf handling.
  - mnist 256x2 only.
  - A single run (timing noise up to ±30% on ~2 s instances).
- **Queued:** a 180 s limit on the 13 unsolved instances, then oval21 `cifar_base_kw` (22 pairs).

### E25. 180 s on the 13 mnist instances unsolved in E24 (tag `gpu_e2e_v4_long180`, `results/tables/gpubab_gpu_e2e_v4_long180.md`)

**Wall-clock caveat:** these times include the F16 sync bug, so domain counts here understate Adam's throughput.

| method | verified | domains | evaluations | closed / children | median open (unsolved) |
|---|---|---|---|---|---|
| Adam abcrown | 0/13 | 13.2M | 189M | 0.07 | 394,954 |
| xlevel m=10, best center | 0/13 | 3.9M | 33M | 0.49 | 3,433 |

- **Nothing verified.** Neither method verifies anything in 180 s.
  - `prop_12_0.03` (6 labels): both time out. Adam's frontier grows by about one domain per parent (it closes
    almost nothing); xlevel's stays at 2.7–4.5k.
  - xlevel finishes the search on `prop_12_0.05` y1/y4/y6/y7 in 47–137 s (frontier empty) and returns `unknown`,
    with 8–1,590 fully split leaves it could not close. Adam is still searching at 180 s, with 52k–362k open
    domains and 124k–331k open leaves.
  - `prop_2_0.03_y9`: both `unknown` within 4 s.
- **PGD attack** (`scripts/attack_unsolved.py`, 257 starts × 200 steps, float64; `results/raw/attack_gpubab_gpu_e2e_v4_long180.json`):
  - `prop_12` y6 is **falsified** at both ε: margin −0.0086, confirmed with onnxruntime.
  - The net (mnist 256x2) has a flat region for bright inputs: every first-layer ReLU is off, and the output is
    constant at class 8. PGD stops there, so its margins on the other `prop_12` labels (+0.0008 … +0.015) are
    upper bounds on the true minimum, not proofs.
  - Whether xlevel's open leaves on y1/y4/y7 contain counterexamples (falsifiable instances) or are optimiser
    failures (as in F14) is not settled yet. Exact LPs on those leaves are the next check.
- **PGD is unreliable here** (`scripts/leaf_lp.py`, `benchmark/betabench/leaf.py`).
  - On `prop_2_0.03_y9`, PGD's best margin is +0.94, yet 141 of xlevel's 143 open leaves contain real
    counterexamples: the exact leaf LP minimum is negative, and the real network at the minimiser confirms it
    (margin down to −0.55; onnxruntime: class 9 at 0.739 against true class 4 at 0.235, inside the ε = 0.03 box).
  - Of the other two leaves, 1 is closable (g* ≥ 0) and 1 is infeasible.
  - Around the image the margin is nearly flat (about 0.97, per-pixel gradient ≤ 0.007), and the counterexample
    lies in a distant linear region. So `unknown` with open leaves can mean a falsifiable instance, and PGD's
    positive margins on the `prop_12` labels prove nothing.
- **Follow-up (run 6/7).** `run_batched_bab(check_leaves=True)` checks each open leaf for a counterexample, the way
  β-CROWN does:
  1. β-CROWN's primal input x* = xc − sign(A)·xr at the leaf's best β, on the real network (batched);
  2. then the exact leaf LP (budgeted).

  A confirmed counterexample ends the run as `falsified`. On CPU, both Adam and xlevel falsify `prop_2_0.03_y9`
  at their first leaf round (via the primal input: margin −0.55 and −0.45).

### E26. oval21 `cifar_base_kw` on the GPU (22 pairs with root bound in [−3, 0), 60 s; tag `gpu_oval21_base`)

**Wall-clock caveat:** these times include the F16 sync bug.

- **Setup.** Conv layers are converted to dense matrices: hidden sizes [2048, 1024, 100], input 3072.
- **Results** (`results/tables/gpubab_gpu_oval21_base.md`):

  | method | verified | domains | evaluations | closed / children | median open (unsolved) | gmean time / Adam abcrown (n=18) |
  |---|---|---|---|---|---|---|
  | Adam NeuralSAT | 18 | 1.98M | 22.4M | 0.21 | 144,895 | 1.05 |
  | Adam abcrown | 18 | 1.85M | 22.7M | 0.21 | 138,224 | 1.00 |
  | xlevel m=10, best center (sound) | 18 | 1.14M | 17.4M | 0.26 | 69,777 | 1.33 |
  | xlevel m=10, best center, assume_concave | 18 | 1.29M | 15.0M | 0.24 | 88,148 | 0.99 |

- **Same verified set.** All four methods verify the same 18 instances.
- **On solved instances**, the trees are almost identical in size for all methods. This is unlike mnist, where
  xlevel's trees were smaller.
- **On the 4 unsolved instances**, xlevel processes half as many domains in 60 s. Its frontier is about half
  Adam's, but only because it processed half as many domains, not because it closes more of them.
- **Futility certificates never fire.** Prop 1 fails with 3 hidden layers once splits sit below the top layer. The
  sound xlevel therefore runs more evaluations per domain than Adam (15.3 vs 12.3).
  - The heuristic futility test (`assume_concave`) brings evaluations to 11.7 per domain and time to parity.
- **Conclusion: negative** for xlevel on oval21 base. "Expensive evaluations" did not hold on an RTX 5090: an
  oval21 evaluation costs about the same per subdomain as an mnist one (13 vs 11 µs), because both are dominated
  by launch overhead.

## 2026-11-07: run 6 (fair GPU timing) and run 7 (everything compiled, counterexample checks)

### E27. Rerun of E24 after the F16 fix (tag `gpu_e2e_v5_indexfix`, `results/tables/gpubab_gpu_e2e_v5_indexfix.md`)

Same 54 instances, methods and limit as E24. Only `SubdomainBatch.index` changed.

| method | verified | sum time | domains | evaluations | median open (unsolved) | gmean time / Adam abcrown |
|---|---|---|---|---|---|---|
| Adam NeuralSAT | 38 | 944 s | 24.2M | 297M | 319,800 | 1.04 (n=20) |
| Adam abcrown | 41 | 797 s | 15.8M | 229M | 376,493 | 1.00 |
| xlevel m=3 | 36 | 902 s | 3.0M | 36.5M | 9,972 | 1.26 (n=18) |
| xlevel m=10, best center | 41 | 755 s | 3.1M | 24.1M | 3,577 | **1.21 (n=23)** |

- **Same tree sizes as E24.** Domain counts on verified instances are identical (e.g. 472,228 vs 92,210 on
  `prop_5_0.05_y2`).
- **Throughput:**

  | method | E24 (bug) | E27 (fixed) |
  |---|---|---|
  | Adam | 167 µs/domain | **50 µs/domain** |
  | xlevel | 291 µs/domain | 247 µs/domain |

- **The time advantage of E24 disappears:**

  | Adam's time | E24 xlevel / Adam | E27 xlevel / Adam |
  |---|---|---|
  | < 2 s | 0.84 | 1.00 |
  | 2–10 s | 0.84 | 1.15 |
  | > 10 s | 0.42 | 0.73 (`prop_5_0.05_y2` 10.9 vs 13.0 s; `y9` 11.3 vs 17.8 s) |

- **Verdict: negative on wall clock.** E24's gain came from the bug. xlevel still builds 5× smaller trees on the
  hard instances and uses 9.5× fewer evaluations, but its float64 per-iteration solves now dominate.
- **oval21 rerun** (`gpu_oval21_base_v2_indexfix_partial_oom`) crashed out of GPU memory on instance 21 of 22.
  - Cause: the dense frontier β (N × 3,172 float32) plus allocator fragmentation.
  - Over the 20 complete instances, all methods verify 17/20. Time vs Adam abcrown: sound xlevel 1.35×,
    assume_concave 1.07×.
  - Fix for run 7: the frontier stores β only on split coordinates (`_compact`/`_dense`, exact). It is checked on
    CPU to give identical runs. An out-of-memory error now ends a run as `oom` instead of crashing the script.

### E28. Everything compiled (GPU micro, `results/raw/gpu_micro_mnist_256x2_test_cuda_float32_run7_cg.*`)

- **Setup:** the 3,762-subdomain `mnist_256x2` test batch, one optimiser call each, best of repeats 2–3.
- **New options:**
  - `_cg`: bound and supergradient computed without autograd (`value_grad_tensors`, identical to autograd) and
    compiled into one CUDA graph per batch bucket, for both optimisers.
  - `f32`: xlevel's cut model, model maximum and projection in float32. The RTX 5090 has about 1/64 of fp32
    throughput in fp64.

| method | time | closed | evaluations | false futile |
|---|---|---|---|---|
| Adam abcrown | 90 ms | 0.077 | 66,358 | 0 |
| Adam abcrown `_cg` | **28 ms** | 0.077 | 66,316 | 0 |
| xlevel m=10 best (float64, compiled solves) | 187 ms | 0.305 | 16,688 | 0 |
| xlevel m=10 best `_cg` | 149 ms | 0.306 | 16,741 | 0 |
| xlevel m=10 best `f32_cg` | **67 ms** | 0.306 | 16,778 | 0 |

- **float32 solves cost no quality:** closed 0.306, reachable 0.971 vs 0.981, no false futile stops.
- **Per call, xlevel is still 2.4× Adam's time, but it closes 4× as many subdomains.** The end-to-end run
  (`gpu_e2e_v6_cg`, with `--check-leaves`) decides which matters.

### E29. GPU BaB with everything compiled and counterexample checks (tag `gpu_e2e_v6_cg`, `results/tables/gpubab_gpu_e2e_v6_cg.md`)

- **Setup:** 54 mnist 256x2 test instances, 60 s, RTX 5090.
  - Every optimiser uses the compiled bound graph (`_cg`).
  - `--check-leaves`: the primal input of each open leaf is tested, plus up to 20 exact leaf LPs per run.
  - Precompile (not timed): 320 s for the solves, 8 s for the bound graphs.

| method | verified | falsified | solved | sum time | domains | evaluations | µs / domain | ms / round | closed / children |
|---|---|---|---|---|---|---|---|---|---|
| Adam NeuralSAT `_cg` | 38 | 2 | 40 | 882 s | 48.7M | 595M | 18.1 | 30.0 | 0.13 |
| Adam abcrown `_cg` | 40 | 1 | 41 | 757 s | 40.0M | 577M | 18.9 | 32.2 | 0.06 |
| xlevel m=10 best `_cg` (float64 solves) | 41 | 6 | 47 | 619 s | 2.85M | 21.7M | 216.8 | 258.7 | 0.48 |
| **xlevel m=10 best `f32_cg`** | **41** | **6** | **47** | **521 s** | 3.15M | 24.4M | 165.4 | 204.4 | 0.49 |

- **Positive overall** (+6 solved instances, 31% less total time), but the gain comes only from hard instances.
  - xlevel falsifies 5 `prop_12_0.05` labels (y0, y3, y4, y6, y7) in 15–20 s (float32) or 30–36 s (float64),
    each by the primal input of an open leaf. Neither Adam variant falsifies them in 60 s.
  - Why: xlevel closes about half of all children, so its tree goes deep fast and reaches fully split leaves.
    Adam closes 6–13%, so its frontier grows by about one domain per parent and stays shallow.
  - Two of these labels (y0, y3) had PGD minima of +0.015 and +0.008 (E25). PGD was wrong there too.
  - xlevel also verifies `prop_5_0.05_y2`. Adam abcrown `_cg` ends `unknown` there: it left open leaves that
    are not counterexamples (an F14-type optimiser failure). In E27 (autograd evaluation) Adam verified it, so
    float32 rounding changes the tree.
  - Adam NeuralSAT falsifies `prop_12_0.03_y6` (19.4 s); no other method does in 60 s.
- **Easy instances are slower.** On the 38 instances where Adam takes < 2 s, xlevel f32 takes 1.23× Adam's time.
  A round costs 204 ms against 32 ms, much more than the 2.4× of the micro (E28).
  - Suspected cause: deep batches have K > 32 split coordinates. The vertex-enumeration model maximum then
    prunes (a host sync) and runs eagerly, and projections with K > 96 run eagerly.
  - Fix in progress (run 7c): an O(K²) model maximum (below) and projection graphs up to K = 256.
- **O(K²) model maximum** (`tool/batched.py::_model_max_lines`).
  - The dual is a 2-D LP over a polygon in the simplex, so the optimum is an endpoint of some constraint
    line's feasible segment.
  - For each of the K + 3 lines, intersect it with all half-planes, then check the two endpoints against every
    constraint (the same tolerance rule as vertex enumeration).
  - float64: matches vertex enumeration to 4e-15 relative on 6,000 random problems (5,278 finite).
  - float32: max error 2.3e-4 relative, the same as float32 vertex enumeration.
  - Inside xlevel on the CPU micro suite: closed 0.307 vs 0.306, no false futile stops.
- **Also added: `lp_close_leaves`.** A leaf whose exact LP is infeasible, or has min ≥ τ + 1e-6, is closed (within
  the LP budget), as a verifier with an LP leaf solver would do.

### E30. oval21 again, a deep-batch profile, and stock α,β-CROWN on the GPU (run 7)

- **oval21 `cifar_base_kw`, everything compiled** (tag `gpu_oval21_base_v3_cg`, 22 pairs, 60 s, `--check-leaves`;
  `results/tables/gpubab_gpu_oval21_base_v3_cg.md`). Negative again.

  | method | verified | sum time | domains | µs / domain | closed / children | gmean time / Adam (n) |
  |---|---|---|---|---|---|---|
  | Adam abcrown `_cg` | **19** | 271 s | 8.8M | 30.7 | **0.29** | 1.00 (19) |
  | xlevel m=10 best `f32_cg` (sound) | 18 | 292 s | 4.0M | 72.1 | 0.19 | 1.34 (18) |
  | xlevel m=10 best `assume_f32_cg` | 18 | 286 s | 4.1M | 70.1 | 0.19 | 1.13 (18) |

  - Unlike on mnist, xlevel closes *fewer* children than Adam here.
  - Likely reason: with 3 hidden layers, g is not concave in β once splits lie below the top layer (Prop 1
    fails). The cuts are then not global upper bounds, so the cutting-plane model that sets the level and
    the projection is wrong. Adam does not rely on a model.
  - Conclusion: the method needs the concavity it was built on.
- **Deep-batch profile** (mnist 256x2 `prop_12_0.03_y0`, 2,048 children from round ≥ 25; K = 204 split
  coordinates, 131 on average; one optimiser call of 20 iterations, machine load < 30):

  | method | total | evaluation | model max | projection | other | closed |
  |---|---|---|---|---|---|---|
  | Adam abcrown `_cg` | 28 ms | 11 ms | – | – | 17 ms | 172 |
  | xlevel `f32_cg` (vertex model max) | 1,303 ms | 11 ms | 1,018 ms | 245 ms | 29 ms | 1,008 |
  | xlevel `f32_lines_cg` (O(K²) model max, graphs to K = 256) | **89 ms** | 11 ms | 14 ms | 36 ms | 29 ms | 1,009 |

  - This explains v6's 204 ms rounds: deep batches pushed both solves out of their compiled graphs.
  - Run 7c (`gpu_e2e_v7_lines`) uses the fixed version.
- **Machine load.** During the first profile attempt, other jobs on the machine (same account: many short `scip`
  processes) pushed the load average to 649 on 128 cores. The same Adam call then took 496 ms instead of 28 ms,
  because kernel launching is CPU-bound. Timed runs now log `/proc/loadavg` every 30 s
  (`results/raw/load_run7c.log`).
- **Stock α,β-CROWN on the GPU** (unmodified; `mnistfc_bab_variant.yaml`, i.e. plain BaB without MIP; 120 s).
  - **Whole properties** (`baselines/abcrown_stock/results_gpu_bab_variant/`): `prop_5_0.05` and `prop_12_0.05`
    are both `unsafe-pgd` in 1.7 s. Its attack falsifies other labels: 7 of `prop_5_0.05`, and 2, 5, 6, 8 of
    `prop_12_0.05`.
    - Its PGD margins on the labels in our suite match our PGD exactly: y0 +0.0154, y1 +0.0086, y3 +0.0076,
      y4 +0.0008, y7 +0.0011, the flat-region values of E25.
    - So the counterexamples xlevel's BaB found for y0/y3/y4/y7 (E29) are beyond abcrown's attack.
  - **Single-label specs** (`benchmark/derived/mnist_fc_single_label/`: the same box with one output disjunct, so
    BaB has to run; `baselines/abcrown_stock/results_gpu_single_label/`):

    | spec | α,β-CROWN | our xlevel (E29) | our Adam (E29) |
    |---|---|---|---|
    | `prop_5_0.05_y2` | safe, 6.3 s, **1,600 domains** | verified 5.8 s, 92k domains | `unknown` 8.3 s |
    | `prop_5_0.05_y9` | safe, 6.0 s, 1,024 domains | verified 5.1 s | verified 5.8 s |
    | `prop_12_0.05_y0` | **timeout** 120 s, 516k domains | **falsified** 15 s | timeout |
    | `prop_12_0.03_y0` | timeout 131 s, 517k domains | timeout | timeout |

    - abcrown needs about 50× fewer domains on `prop_5`. Its root intermediate bounds are α-CROWN-refined
      ("build_with_refined_bounds"), and it re-optimises alpha per subdomain. Our mini-verifier uses plain CROWN
      intermediate bounds. So the β problems in abcrown's tree are closer to the threshold than ours, and our
      tree-size ratios need not transfer.
    - abcrown does not falsify `prop_12_0.05_y0`: it has no leaf-primal check, and its tree (Adam, lr 0.03)
      stays wide.
  - **Where abcrown's time goes** (`prop_12_0.05_y0`, 101 s of BaB, 37 rounds of 2–7k parents):
    - β/α optimisation ("bound"): **6.4 s**, about 8.6 ms per iteration.
    - Branching-decision precompute: 39 s.
    - Result extraction: 43 s.
    - Prepare / set bounds: 24 s each.
    - Finalize: 12 s.

    (These timers are nested.) A domain costs about 196 µs, of which about 12 µs is optimisation. In that
    setting, xlevel's per-iteration overhead (about 3× Adam's in our compiled verifier) would add roughly
    15–20% per domain, while its closing rate decides tree size. Whether the closing advantage survives
    abcrown's tighter bounds and alpha re-optimisation can only be tested by integration, which the user has
    not asked for.

### E31. GPU BaB with the O(K²) model maximum (tag `gpu_e2e_v7_lines`, `results/tables/gpubab_gpu_e2e_v7_lines.md`)

- **Setup:** 54 mnist 256x2 test instances, 60 s, RTX 5090, machine load ≤ 34 throughout
  (`results/raw/load_run7c.log`).
  - Every optimiser uses the compiled bound graph.
  - `--check-leaves --lp-close-leaves --leaf-lp-budget 50`: open leaves are checked for counterexamples (primal
    input, then exact LP), and a leaf whose LP proves it (or is infeasible) is closed. Same rules for all methods.

| method | verified | falsified | **solved** | sum time | domains | evaluations | µs / domain | closed / children |
|---|---|---|---|---|---|---|---|---|
| Adam NeuralSAT `_cg` | 38 | 2 | 40 | 881 s | 49.7M | 606M | 17.7 | 0.14 |
| Adam abcrown `_cg` | 40 | 1 | 41 | 757 s | 40.8M | 587M | 18.6 | 0.06 |
| **xlevel m=10 best `f32_lines_cg`** | **43** | **11** | **54** | **172 s** | 3.6M | 28M | 48.2 | 0.49 |

- **Every instance solved.** xlevel solves all 54; the 13 that Adam abcrown leaves unsolved take 4.3–15.8 s.
  - **Verified that no method had verified before:** `prop_12_0.03_y1` (15.8 s) and `prop_12_0.05_y1` (8.6 s;
    24 leaves closed by their LP).
  - **Verified where Adam ends `unknown`:** `prop_5_0.05_y2` (4.3 s). Adam's open leaves there are all LP-closable,
    and the LP budget runs out.
  - **Falsified:** every `prop_12` label except y1, at both ε (6.7–14.2 s; margins −1.2e-4 … −0.34). Nine were
    found by the leaf primal input and two by the leaf LP (`prop_12_0.03` y3 and y4).
- **Easy instances are still slower**: 1.23× Adam abcrown on the 38 under 2 s, from per-round overhead
  (62.5 ms vs 31.6 ms per round).
- **Adam's leaves are optimiser failures, not counterexamples.** On every unsolved `prop_12_0.05` label and on
  `prop_5`, Adam spent its whole LP budget (50/50) on leaves the LP proves closable. With 20 Adam iterations at
  lr 0.03, β does not reach the leaf's (exact) optimum, as in F14, and there are 10^5 such leaves.
- **Compared with E29** (the same method with the vertex model maximum): +2 verified, +5 falsified, and total time
  521 → 172 s. The algorithm is the same; only the cost of the model maximum on deep batches changed.
- **Pending checks:**
  - every witness confirmed independently with onnxruntime in float32 (run 8b, `scripts/check_cex.py`;
    E31 itself did not save the witnesses);
  - the α-CROWN root-bound rerun (run 8).
- **Housekeeping:** the queued 180 s follow-up (`--only-unsolved-from`) had no instances left and crashed on an
  empty list. Log renamed `..._long180_noinstances_crash.log`; the script now exits cleanly.

### E32. With α-CROWN-refined root bounds (tag `gpu_e2e_v8_alpha_interm`, `results/tables/gpubab_gpu_e2e_v8_alpha_interm.md`)

- **Setup:** as E31, plus `--interm alpha`. The root intermediate bounds are α-CROWN-optimised per layer
  (`crown.alpha_interm_bounds`, 30 iterations), which reproduces α,β-CROWN's root bounds and unstable counts (E30).
  The refinement is inside the timed run for every method. Machine load ≤ 30.

| method | verified | falsified | **solved** | sum time | domains | evaluations | closed / children |
|---|---|---|---|---|---|---|---|
| Adam NeuralSAT `_cg` | 40 | 2 | 42 | 748 s | 34.4M | 403M | 0.21 |
| Adam abcrown `_cg` | 41 | 1 | 42 | 742 s | 32.9M | 410M | 0.22 |
| **xlevel `f32_lines_cg`** | **43** | **11** | **54** | **105 s** | 1.26M | 11.5M | 0.48 |

- **The advantage survives tighter bounds.** Both Adam variants close more children with the tighter roots
  (0.06–0.14 → 0.21–0.22), but xlevel still closes about twice as many and solves all 54.
  - `prop_12` is solved by xlevel in 3.7–7.8 s. Both Adams time out (except NeuralSAT on `prop_12_0.05_y6`) after
    2.1–3.6M domains, having spent the whole leaf-LP budget on leaves the LP proves closable.
  - Example: on `prop_12_0.03_y1` xlevel verifies with 4,938 domains in 3.7 s. Adam abcrown processes 2.98M
    domains and times out.
- **Easy instances** (41 under 2 s): xlevel is 1.10× Adam abcrown's time (1.23× in E31).
- **Against stock α,β-CROWN** (E30, same root bounds; it also re-optimises alpha per subdomain):

  | spec | α,β-CROWN | our xlevel (E32) | our Adam (E32) |
  |---|---|---|---|
  | `prop_12_0.03_y0` | timeout, 517k domains in 131 s | falsified, 6.1 s, 81k domains | timeout, 3.0M domains |
  | `prop_12_0.05_y0` | timeout, 516k domains | falsified, 6.9 s | timeout |
  | `prop_5_0.05_y2` | safe, 6.3 s, 1.6k domains | 2.7 s, 8.5k domains | 1.5 s, 10.5k domains |

### E33. Counterexample witnesses confirmed (tag `gpu_v7_cex_witness`, `results/raw/check_cex_gpu_v7_cex_witness.txt`)

- **Setup:** the 12 instances falsified in E31 were rerun (xlevel `f32_lines_cg` and Adam NeuralSAT `_cg`, same
  settings) with witnesses saved. `scripts/check_cex.py` evaluates each witness with onnxruntime in float32, the
  ONNX model's own precision.
- **Result: 13/13 confirmed.** Every witness lies inside the vnnlib box, and every margin y_t − y_j is negative:
  −1.2e-4 (`prop_12_0.03_y3`, found by the leaf LP) to −0.55.
- **Reproducibility:** xlevel's times reproduce E31 to within 0.1 s (e.g. 13.4 / 14.1 / 6.7 s).
- **Adam on the same instances:** Adam NeuralSAT again times out on 10 of them after 2.4–4.1M domains.

**Run 7–8 conclusion.** On mnist 256x2, with fair engineering (both optimisers compiled), the same leaf handling,
and abcrown-quality root bounds, target-aware xlevel solves 54/54 instances against Adam's 42. Its trees are
small enough to reach and resolve fully split leaves, and it costs 1.10× Adam on easy instances. The gain does
not appear on oval21 (non-concave in β, E30).

**Open:**
- the deeper mnist nets (256x4/256x6, also non-concave) on the GPU BaB;
- per-subdomain alpha re-optimisation as abcrown does it;
- the real test, integration into α,β-CROWN, which is not started (needs the user's go-ahead).

## 2026-11-20: run 9 (deeper mnist nets; fallback optimiser)

### E34. mnist 256x4 / 256x6 on the GPU BaB, and the Prop. 1 fallback (`bhybrid_lines_cg`)
- **Instances.** `scripts/select_instances.py --benchmark mnist_fc --net 256x4|256x6 --lo -2.6 --hi 0` (the window of
  the 256x2 suites; plain CROWN root bound). Kept 11/270 pairs on 256x4 and 8/270 on 256x6. Most pairs are safe at
  the root (106 / 91) or hopelessly loose (< −10: 132 / 169). Files: `benchmark/instances/mnist_256x{4,6}.json`.
- **New optimiser.** `BatchedHybrid` (`tool/batched.py`): xlevel (`bxlevel_best_m10_f32_lines_cg`) on the subdomains
  that satisfy Prop. 1 (the BaB's per-domain `_concave` mask), abcrown-style Adam on the rest. On 256x2 every
  subdomain satisfies Prop. 1, so it equals xlevel there (smoke test: identical domains and evaluations on 2
  instances; not rerun on the 54).
- **Queue.** `results/raw/run_gpu_queue_run9.sh`; v8 settings (60 s, `--interm alpha`, leaf checks, LP budget 50) on
  the mnist nets; v3 settings (`--interm crown`, `--check-leaves`) on oval21 base. Load 37–87 (median 42).
- **256x6** (`gpubab_gpu_e2e_v9_mnist_256x6`): all 8 pairs are verified at the root by every method once the root
  bounds are α-refined (0 domains). **Uninformative**; the CROWN-based selection window is too loose for this net.
- **256x4** (`results/tables/gpubab_gpu_e2e_v9_mnist_256x4.md`): every method verifies 11/11 (2 at the root).

  | method | verified | sum time | domains | evals | optimiser time | gmean time / Adam abcrown |
  |---|---|---|---|---|---|---|
  | Adam NeuralSAT | 11 | 57 s | 202,900 | 1.66M | 14.8 s | 0.95 |
  | Adam abcrown | 11 | 60 s | 250,456 | 2.40M | 17.7 s | 1.00 |
  | xlevel | 11 | 85 s | **4,056** | **47.8k** | 38.1 s | 1.38 |
  | hybrid | 11 | 61 s | 250,456 | 2.40M | 17.7 s | 1.01 |

  - **xlevel needs 50–100× fewer domains even though 256x4 is not concave** (e.g. 730 vs 61,058 on
    `prop_3_0.05_y2`). Its futility test never fires (no subdomain satisfies Prop. 1), so the gain is from closing.
    The oval21 result (E30) therefore does not mean "non-concave ⇒ no gain".
  - It is still 1.38× slower: every instance is easy (≤ 11 s, of which ~4 s is the root α refinement), and xlevel's
    call costs about 2× Adam's here, so the smaller tree does not pay off.
  - **The hybrid is exactly Adam on 256x4** (identical domains and evaluations): no 256x4 subdomain satisfies
    Prop. 1. The fallback is safe but, because Prop. 1 is only sufficient, it throws away xlevel's closing gain.
- **oval21 base** (`results/tables/gpubab_gpu_oval21_base_v4_hybrid.md`):

  | method | verified | sum time | domains | optimiser time |
  |---|---|---|---|---|
  | Adam abcrown | 18 | 298 s | 8.34M | 212 s |
  | xlevel (lines) | 18 | 314 s | 4.42M | 247 s |
  | hybrid | 18 | 297 s | 7.76M | 206 s |

  - **All three verify the same 18 pairs.** In v3 Adam verified 19, so the 19 vs 18 gap of E30 was run-to-run
    noise on an instance near the time limit; oval21 is a tie in solved count.
  - The hybrid matches Adam in time (297 vs 298 s) with 7% fewer domains (some subdomains satisfy Prop. 1).
- **Conclusion.**
  - The fallback works as designed: never worse than Adam, and identical to xlevel (54/54) on 256x2.
  - The deeper-net picture is more nuanced than E30 suggested: on 256x4 xlevel still closes far more subdomains
    without concavity, but on easy instances its higher per-call cost makes it slower.
  - Open: a cheaper or less conservative concavity test, and harder 256x4/256x6 instances (selection by α-refined
    root bound).

## 2026-11-21: run 10 (explaining the results)

### E35. Cut validity and optimiser comparison on identical frozen pieces, per network (no timing)
- **Pieces.** Child batches reservoir-sampled over a GPU BaB run with abcrown-style Adam (8 s per instance, up to
  12 instances per network). Scripts: `scripts/concavity_probe.py`, `scripts/piece_compare.py`; hook
  `run_batched_bab(batch_sink=...)`; queue `results/raw/run_gpu_queue_run10.sh` (phase A).
- **Cut validity** (`results/raw/concavity_probe_run10_*`). For each piece, 16 random pairs (b1, b2): half around
  a 50-iteration Adam optimum (log-normal factors), half uniform in [0, 10·mean β]. Violation
  v = g(b2) − [g(b1) + s1·(b2 − b1)], relative to 1 + |g(b1)|, float64.

  | network | pieces | Prop. 1 holds | pieces with any violation > 1e-9 |
  |---|---|---|---|
  | mnist 256x2 | 1,858 | 1,858 | 0 |
  | mnist 256x4 | 8,398 | 0 | 0 |
  | mnist 256x6 | 5,304 | 0 | 0 |
  | oval21 base | 5,986 | 0 | 0 |
  | oval21 wide | 5,020 | 0 | 0 |
  | oval21 deep | 5,180 | 0 | 0 |

  - The probe does see curvature: on an oval21 batch (31 splits per row) the cut residuals were −0.003 to −0.40
    (cuts strictly above g), never positive.
  - **No cut violation in 31,746 pieces where Prop. 1 fails.** In practice g behaves as concave on all six
    networks; Prop. 1 is far stronger than needed. (Random sampling, not a proof; F5's tiny-net violations ≤ 5.2e-5
    show it can fail.)
  - **This refutes the E30 explanation** ("oval21 is negative because g is not concave"). See F17.
- **Closed pieces on identical pieces and warm starts** (`results/raw/piece_compare_run10_*`); Adam abcrown =
  lr 0.03, 20 iterations, patience 10:

  | network (pieces) | Adam 20 it | Adam NeuralSAT | Adam 50 it | Adam 100 it, no patience | xlevel 20 it | xlevel 50 it |
  |---|---|---|---|---|---|---|
  | mnist 256x2 (2,394) | 606 | 488 | 741 | 1,581 | **2,076** | 2,080 |
  | mnist 256x4 (10,944) | 650 | 1,319 | 1,202 | 2,536 | **6,123** | 6,267 |
  | mnist 256x6 (5,988) | 438 | 485 | 492 | 616 | **1,833** | 1,912 |
  | oval21 base (7,178) | 2,651 | 2,750 | 2,738 | 2,765 | 2,754 | 2,769 |
  | oval21 wide (6,016) | 2,240 | 2,774 | 2,592 | 2,709 | 2,845 | 2,861 |
  | oval21 deep (5,704) | 2,158 | 2,372 | 2,376 | 2,430 | 2,402 | 2,412 |

  - Mean evaluations per piece: Adam 20 it 11–15, Adam 100 it 50–92, xlevel 20 it 4.4–16.
  - **MNIST (all depths): xlevel closes 3–9× more pieces than Adam, and more than Adam with 100 iterations (5× the
    budget) on every MNIST net.** So the gain is not "more work per call".
  - **oval21: every optimiser closes about the same.** Adam's 100-iteration run improves the median best bound by
    only 1.5e-5–4.3e-5 over 20 iterations (MNIST: 0.03–0.14). Adam is already near the optimum on oval21 pieces;
    there is no optimisation headroom for xlevel to exploit. Its higher per-call cost then makes it slightly slower
    end to end (E30, E34).
  - xlevel float32 and float64 solves close the same pieces (within 0.1%).
- **Adam's closing rate vs depth** (offline, mnist 256x2 test suite, run 7 micro data;
  `results/tables/adam_gap_vs_depth_mnist_256x2.txt`), closable pieces only:

  | splits | n | Adam closed | xlevel closed |
  |---|---|---|---|
  | 0–3 | 8 | 8 | 8 |
  | 4–7 | 31 | 22 | 31 |
  | 8–11 | 55 | 20 | 53 |
  | 12+ | 9 | 6 | 8 |

- **Conclusion.** The deciding factor is not concavity (it holds in practice everywhere tested) but **how far Adam
  stays from the optimum**: large on the MNIST nets and growing with depth, negligible on oval21.

## E36 — run 10 phase B: timed BaB, stronger Adam and deeper/wider nets (2026-11-21)

Timed, 60 s per instance, `--interm alpha`, leaf LP budget 50, GPU used only by this queue (host load1 median 14,
max 40 of 128 cores; `results/raw/load_run10.log`). Tables in `results/tables/gpubab_gpu_e2e_v10_*.md`,
`gpubab_gpu_oval21_{wide,deep}_v10.md`.

- **More Adam iterations, mnist 256x2 (54 instances):**

  | method | solved (V + F) | sum time | domains |
  |---|---|---|---|
  | Adam abcrown 20 it (run 8) | 42 | 742 s | — |
  | Adam abcrown 50 it, patience 10 | 43 (41 + 2) | 767 s | 24.7M |
  | Adam NeuralSAT 50 it | 41 (40 + 1) | 790 s | 28.8M |
  | Adam abcrown 100 it, no patience | 52 (43 + 9) | 405 s | 4.3M |
  | xlevel 20 it | **54 (43 + 11)** | **123 s** | 1.3M |

  Early-stop patience, not the iteration count, is what cripples default Adam (50 it with patience = 20 it).
  Without it, Adam closes most of the gap. xlevel is still 3.3× faster in total, 0.47× Adam-100's time on the 24
  co-verified instances (gmean), and uses 28× fewer bound evaluations.
- **mnist 256x4, 30 α-selected instances:** xlevel 14/30, both Adams 8/30. xlevel verifies 6 instances that
  Adam times out on (6.7–21.7 s). On the 8 both verify (all easy, ≤ 11 s), xlevel is 1.35× slower (gmean).
  Prop. 1 holds for no subdomain here, so this gain comes entirely from the non-certified regime.
- **mnist 256x6, 15 α-selected:** 2/2/2 tie. xlevel leaves 6.5× fewer open domains on the unsolved instances
  (0.20M vs 1.29M median) but does not finish within 60 s.
- **oval21 wide / deep (24 each):** ties, 16/16 and 20/20. xlevel is 1.16× / 1.14× slower on co-verified instances
  and leaves about 30–40% fewer open domains. This is consistent with E35: no optimisation headroom on oval21.
- **Takeaway:** the end-to-end gain tracks Adam's optimisation gap from E35: large on MNIST 256x2/256x4, present
  but not yet decisive at 60 s on 256x6, and absent on oval21.

## E37 — run 11 phase A: VNN-COMP 2026 cora_2024 and relusplitter_2026 (2026-11-21)

Same protocol as E35 (`--interm alpha`, reservoir-sampled pieces from an Adam BaB, 16 cut pairs per piece).
Logs: `results/raw/{concavity_probe,piece_compare}_run11_*.log`.

- **Cut violations:** none on cora cifar10-set (2,716 pieces, 2,041 Prop. 1-certified), relusplitter 4-layer
  (2,084), or relusplitter 5-layer (1,508). On cora mnist-set, 0.2% of the 650 uncertified pieces violate a cut,
  by about 1.5e-6 relative (the first nonzero violation measured anywhere; tiny).
- **Pieces closed** (Adam 20 it / Adam 100 it, no patience / xlevel 20 it, f32):
  - cora mnist-set (714): 42 / 48 / **301**.
  - cora cifar10-set (1,014): 4 / 4 / 1 (xlevel_f64_it50: 4). Nearly every piece is hopeless. xlevel certifies 964
    as futile at 3.8 evals per piece vs Adam's 17.6. It misses 3 pieces Adam closes by margins of 1e-5 to 1e-3.
  - relusplitter 4-layer (2,226): 1,043 / 1,129 / 1,113; Adam 100 it improves the median bound by only 1.7e-5.
  - relusplitter 5-layer (1,640): 695 / 775 / 806; Adam 100 it improves the median bound by only 1.1e-5.
- **Futility soundness check:** no piece declared futile by any xlevel variant was closed by any Adam variant
  (cora cifar10 and mnist).
- Same pattern as E35: a large gain where Adam has headroom (cora mnist), a tie where it doesn't (relusplitter).

## E38 — run 11 phase B: timed BaB on VNN-COMP 2026 nets (2026-11-21)

60 s per instance, `--interm alpha`, leaf LP 50; GPU used only by this queue, host load1 median 9.6 (max 33) of
128 cores. Tables: `results/tables/gpubab_gpu_e2e_v11_*.md`.

| set | Adam NeuralSAT | Adam abcrown | xlevel | xlevel time / Adam abcrown (co-verified) |
|---|---|---|---|---|
| relusplitter 4-layer (10) | 10 | 10 | 10 | 1.19× |
| relusplitter 5-layer (6) | 6 | 6 | 6 | 1.11× |
| cora mnist-set (2) | 1 + 1F | 1 (other times out) | 1 + 1F | 0.96× |
| cora cifar10-set (49) | 12 + 2F | 12 + 2F | 12 + 2F | 1.06× |

- The relusplitter instances are all easy (about 1 s each), so xlevel's per-call overhead shows; this is a tie.
- cora cifar10: a tie in solved count. xlevel leaves 2.5× fewer open domains on unsolved instances (0.41M vs 1.0M median)
  and uses 772k futility stops, but none of the extra pruning turns into a solve within 60 s.
- cora mnist: one instance falsified by xlevel and by Adam NeuralSAT; Adam abcrown times out on it.
- Conclusion: on these external benchmarks xlevel is neutral (never solves fewer, ≤ 1.2× slower on easy instances).
  The large gains remain confined to nets where Adam leaves an optimisation gap (E35–E37).

## E39 — runs 12–13: 600 s reruns of instances unsolved at 60 s (2026-11-23)

Instances unsolved by some method at 60 s (`benchmark/instances/*_unsolved60.json`), 600 s limit, same flags as E36/E38.
GPU used only by these queues; host load1 median about 10–28 of 128. Tables: `results/tables/gpubab_gpu_*v1[23]_600s_*.md`.
Solved = verified + falsified.

| set | Adam 20 it | Adam 100 it, no patience | xlevel |
|---|---|---|---|
| mnist 256x2 (13) | 4 | 13 (549 s total) | 13 (78 s total; gmean time 0.27×) |
| mnist 256x4 α-30 (23) | 3 (7 OOM) | 8 | 8 (xlevel faster on 7/8, gmean ~0.63×) |
| mnist 256x6 (13) | 0 (9 OOM) | 0 | 0 |
| oval21 base (4) | 2 | 2 (4.4× slower) | 2 (1.95× slower) |
| oval21 wide (8) | 0 | 0 | 0 |
| oval21 deep (4) | 1 | 1 | 1 |
| cora mnist (1) | 1 (57 s) | 1 (40 s) | 1 (20 s) |
| cora cifar10 (35) | 1 (33 OOM) | not run | 2 (1 V + 1 F; 5 OOM) |

- With 10× time the strong Adam matches xlevel's solved counts everywhere, but xlevel is several times faster on the
  headroom nets (256x2, 256x4, cora mnist). On oval21 it is slower but less than the strong Adam.
- Default Adam's frontier overflows the 32 GB GPU on many hard instances; the hard sets are memory/time-bound.
- Paper table (`paper/main.tex`, "Longer runs") filled in.

## E40 — run 14 part A: adversarial concavity search (experiment 2, 2026-11-23)

`scripts/concavity_adversarial.py`: pieces reservoir-sampled from an 8 s Adam BaB (12 instances, 4 batches × 64 rows),
then 4 starts × 60 projected-Adam steps maximising the relative midpoint gap; the two-sided cut violation is tracked too.
float64. Raw: `results/raw/concavity_adv_run14_*.json` (+ `.pt` with the worst pairs).

- 13,732 pieces across 10 networks; Prop. 1 holds for 1,962 (256x2 all, cora cifar10 1,180, cora mnist 8).
- **Control:** where Prop. 1 holds, max gap ≤ 2e-14 (float64 round-off); no violation.
- **Prop. 1 fails (11,770 pieces):** violations > 1e-6 on only 39 pieces (0.33%), in 3 networks:
  - mnist 256x6: 36 / 1,754 pieces (6 of 12 instances); max midpoint gap 2.3e-4, max cut violation 1.5e-3 relative,
    median among violators 4e-5 / 1.1e-4.
  - cora mnist: 2 / 262; about 1.5e-6 / 5e-6 (same magnitude as the random probe, E37).
  - mnist 256x4: 1 / 2,826; a cut violation of 6.3e-4 with no midpoint gap found.
  - oval21 (3 nets), relusplitter (2), cora cifar10 (212 without Prop. 1): none, max ≤ 3e-14 even under maximisation.
- Conclusion: maximising instead of sampling finds non-concavity, but it is rare and small (≤ 1.5e-3 relative), and
  absent on the conv/relusplitter nets. In practice g behaves as concave far beyond what Prop. 1 certifies, which
  supports applying xlevel's cuts outside Prop. 1 (with futility kept behind Prop. 1).

## E41 — run 14 part B: headroom-based optimizer selection (experiment 4, 2026-11-23)

`bselect_lines_cg` (`tool/batched.py: BatchedSelect`): on calls 1–3 and every 10th call, probe 64 random pieces with
Adam 20 it and Adam 100 it (no patience); use xlevel if the median of the last 5 probe headrooms > 1e-3, else Adam 20 it.
Probe time counts. 60 s timed, methods interleaved per instance. Tables: `results/tables/gpubab_*v14_select_*.md`.
Solved = verified + falsified; time ratios are gmeans over co-solved instances (ref ≥ 1 s).

| set | Adam 20 | Adam 100 | xlevel | select | select/xlevel | select/Adam 20 | probes → xlevel |
|---|---|---|---|---|---|---|---|
| mnist 256x2 (54) | 42 | 52 | 54 | 54 | 1.20 | 1.72 | 18% |
| mnist 256x4 α-30 (30) | 8 | **15** | 14 | 14 | 1.05 | 1.30 | 60% |
| mnist 256x6 (15) | 2 | 2 | 2 | 2 | 1.00 | 0.99 | 67% |
| cora mnist (2) | 2 | 2 | 2 | 2 | 1.23 | 0.72 | 42% |
| cora cifar10 (49) | 14 | 13 | 14 | 14 | 1.11 | 1.18 | 7% |
| relusplitter 4L (10) | 10 | 10 | 10 | 10 | 1.21 | 1.50 | 0% |
| relusplitter 5L (6) | 6 | 6 | 6 | 6 | 1.22 | 1.38 | 3% |
| oval21 base (22) | 19 | 18 | 18 | 18 | 1.07 | 1.40 | 6% |
| oval21 wide (24) | 16 | 15 | 16 | 16 | 1.04 | 1.22 | 2% |
| oval21 deep (24) | 20 | 20 | 20 | 20 | 1.09 | 1.13 | 6% |

- The headroom signal classifies the nets as predicted: it picks xlevel mostly on MNIST nets and almost never on
  oval21/relusplitter/cora cifar10.
- But selection buys nothing: it always solves exactly what xlevel solves, and is 1.04–1.23× slower than xlevel
  (probe cost). Where it picks Adam it is still 1.1–1.5× slower than Adam alone, because the probes (Adam 100 it on
  64 pieces) are expensive relative to these easy instances. On MNIST 256x2 the late switch (round ~40) costs 1.2×.
- Run-to-run noise at the 60 s cutoff: oval21 base Adam 19 (18 in E36), 256x4 strong Adam 15 vs xlevel 14
  (strong Adam was not in the E36 256x4 run).
- Conclusion: negative. xlevel alone is never worse in solved count than the selector, so per-instance selection
  is not worth its overhead; headroom is useful as an explanation, not as a switch.
- mnist 256x4 detail (first 60 s run with strong Adam on this set): xlevel is about 2× faster than strong Adam on all
  14 co-solved instances, but times out on prop_14_0.05_y7, which strong Adam verifies in 22.1 s.
