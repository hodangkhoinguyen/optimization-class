# Failures, negative results and counterexamples

## F1. Pure target-0 Polyak (README formula) does not certify

- **Toy example:** `g = 1 − |β − 2|`, `β_0 = 0`. The first step lands exactly on `g = 0`, and the step size is then 0.
  - Never certifies: `tests/test_polyak.py::test_pure_target_zero_can_stall_below_zero`.
- **mnist_fc 256x2 frozen subdomains** (20 evaluations):
  - 0/103 finite-reachable certified (`results/tables/micro_mnist_256x2_test_e20.md`, `polyak_t0`).
  - 0/892 relaxation-infeasible certified.
- **Fix:** a positive margin `δ` in the target. Theorem T1 needs one.

## F2. Polyak (margin target) does not beat Adam on real subdomains

**Setup:** held-out test split, 20 evaluations, finite `g* > 0` stratum (n = 103 recompute / 102 root).

| method | recompute | root (abcrown-style) |
|---|---|---|
| Adam, NeuralSAT presets (lr 0.1) | 0.81 | 0.77 |
| projected subgradient `c/sqrt(k+1)`, c = 1 | 0.76 | 0.73 |
| Adam, abcrown default (lr 0.05, 50 iterations) | 0.71 | – |
| smoothing + AGD | 0.68 | 0.63 |
| Polyak δ = 1 | 0.63 | 0.64 |
| Polyak δ = 0.5 | 0.57 | 0.51 |
| Polyak δ = 0.5 + CFM deflection | 0.57 | 0.52 |

- **Mechanism:** the traces show zigzag between two pieces whose gradient norms differ ~3×. Polyak's steps then
  alternate between overshoot and tiny moves.
- **Hypothesis H1** (Polyak faster than tuned/default Adam) is **not supported** on this stratum.

## F3. Bug found by the tests: region-cut U reported as a bound on g*

- **Symptom:** the region certificate bounds g only on the proved region `R_τ`.
- **What went wrong:** the first implementation reported `U_region` as an upper bound on `g*`. That value can be below
  `g*`; for example `g = −1 − |β − 2|` gives `U_region = −2` while `g* = −1`.
- **Impact:** the futility *decision* (`U_region < τ` ⇒ `g* < τ`) was correct; only the reported number was wrong.
- **Fix:** report `max(U_region, τ)`. The test now asserts `U >= g*` everywhere.

## F4. auto_LiRPA-style autodiff gives an invalid supergradient at exact ties

- `clamp(min=0)` and `clamp(max=0)` both pass gradient at 0, so the two one-sided slopes are **summed**.
- On a constructed 2-hidden-layer instance this violates the supergradient inequality by 0.18. The detached-mask rule
  returns a valid one.
- **Matters for:** cut-based certificates and Polyak theory. Not observed to matter for optimization at generic β.

## F5. Concavity fails beyond Prop. 1

- Midpoint violations up to 5.2e-5 with 4 hidden layers and subdomain-optimized alpha (`scripts/nonconcavity_search.py`,
  `results/raw/nonconcavity_search.log`).
- The upstream auto_LiRPA objective violates concavity at 3-4 hidden layers (agent run, `notes/code_map_abcrown.md`).
- **Consequence:** for those nets, T1/T2a-b/T3 do not apply; only the LP certificate (T2c) remains sound.
- In our random 3-hidden-layer tiny suite (50 non-structural subdomains), **no** violation was detected.

## F6. Expensive certificates cost more than they save (as implemented)

| certificate | detection on test `g* < 0` | total time vs no certificate |
|---|---|---|
| Slater region cut (8 PGD starts × 200 its) | 69% | 7439 s vs 133 s |
| fast Slater (1 × 25) | 75% (with Adam) | 170 s vs 122 s |
| bundle LP | 88% | 6679 s vs 133 s |
| relaxation LP | 100% (exact for 2 hidden layers) | 3322 s vs 133 s |

- Times are total optimizer seconds on the test split at budget 20 (`micro_mnist_256x2_test_e20*.md`).
- **Only the single cut is cheaper than optimizing.**
- Possible remedies (untested): share the Slater point across siblings and parents (the same `x̄` remains in F for
  children whose splits it satisfies); batch the LPs; run the LP only at depth ≥ d.

## F7. Tuning on mixed strata picks degenerate configurations

- On mnist val, every tuned method chose the grid edge (Adam lr = 30, subgradient c = 100, Polyak δ = 8).
- **Cause:** the 482/1896 relaxation-infeasible (`g* = +∞`) subdomains reward huge steps, while only 141 have finite
  `g* > 0`.
- **Effect on test:**

  | stratum | tuned Adam | default (lr 0.1) |
  |---|---|---|
  | unbounded | 0.88 | 0.23 |
  | finite reachable | 0.09 | 0.81 |

- "Tuned Adam" must therefore be reported per stratum, or tuned with a stratified criterion. A practical system would
  detect infeasible subdomains separately (an LP feasibility check) instead of tuning step sizes for them.

## F8. Environment

- The RTX 5090 became unavailable during this session ("CUDA unknown error"; `nvidia-smi`: "No devices were
  found"). All results are CPU float64.
- The machine is shared (load average 45–70). The first end-to-end timing run used method-major job order and
  100 workers, so its wall-time ratios are confounded. Rerun: `bab_e2e_v2`, instance-major, 24 workers.

## F9. Polyak target window (run 2)

- **Counterexample:** a fixed target margin `δ >= 2(g* − τ)` on `g = m − |β − b|` never yields `g > τ`. The iterates
  oscillate at `b ± (δ − m)` (`test_target_window_is_tight`).
- **Consequence:** "reaches a positive bound whenever one exists" is false for fixed targets.
- **Mitigations:**
  - the restart schedule (T1c) is provable but certified only 46% at 20 evaluations;
  - the level method's target correction is empirically best.

## F10. float32 futility margins (run 2)

- Certificates computed from float32 bounds fall up to 7.6e-7 below the exact `g*`.
- With the float64 margin (1e-9), targets within 1e-7 of `g*` produce false futility: 159/54,467 checks
  (3,902/54,467 at 1e-8).
- **Fix:** a margin of ~1e-6 relative in float32. A false futility only causes extra branching, never a wrong
  verification result.

## F11. Acceleration is not faster in practice on one-hidden-layer objectives (run 2)

- The O(1/k) bound holds.
- Projected subgradient already decays at about k^−1.25, and Adam's geometric step decay converges faster than both
  (the objectives are polyhedral with sharp maxima).
- Smoothing without acceleration stalls at a horizon-tuned μ.

## F12. Polyak in Adam's metric and bold driver: partial gains only (run 2)

- Polyak in Adam's metric: 0.78 vs Adam 0.81 on finite g*.
- Bold-driver Adam: 0.89 finite and 0.54 on g* = +∞. Better than Adam, dominated by the level method.

## F13. Cheap projection without the bounds loses the level method's advantage (run 3)

- Projecting onto the cut half-spaces and clipping to β >= 0 afterwards keeps the Polyak guarantee (T5), but
  performs much worse:

  | stratum | clipped (cuts-only) | exact projection onto cuts ∩ B |
  |---|---|---|
  | finite g*>0 certified | 0.71 | 0.95 |
  | g*=+∞ certified | 0.40 | 0.99 |

- The exact projection, by projected Newton on the dual, is needed. It needs an OSQP fallback in about 6% of calls
  (degenerate active sets or empty level sets that Newton cannot certify).

## F14. Deep BaB leaves: 3-cut xlevel overshoots and never recovers (run 5)

- **Where.** In the GPU BaB, xlevel created fully split leaves (123 splits) that it could not close in 20
  evaluations. Their exact g* is +0.22…+0.34, starting from g(β_parent) ≈ −1.0.
- **Mechanism.**
  - The target τ + δ|g0 − τ| = 1.0 lies outside the T1b window (> 2g*), the F9 oscillation regime.
  - With only 3 cuts in 123 dimensions the model maximum stays +∞, so the target is never lowered.
  - The first projection jumps to g = −14.8, and every later step starts from that bad point.
- **Effect.** 5 mnist instances end "unknown" for xlevel but are verified by Adam (abcrown lr). Adam fails on these
  leaves too (0/12), but its tree never reaches them.
- **Tried:**

  | variant | leaves closed |
  |---|---|
  | stall-halving of the target | 1/12 |
  | δ = 0.25 | 1/12 |
  | best-point center with m = 3 | 0/12 |
  | **m = 10 with best-point center** | **9/12** |
  | m = 10 with stall halving | 2–4/12 |

- **Lesson.** The microbenchmark suites (depth ≤ ~10, from 60-domain BaB) never covered high-dimensional
  warm-started subdomains.

## F15. Engineering pitfalls of the GPU version (run 5)

- **β never moved in the first batched xlevel.** Every coordinate started at the β = 0 kink, so the Newton
  Hessian was empty. The CPU version had hidden this behind its OSQP fallback.
- **Compilation inside timed runs.** New shapes compile mid-run unless precompiled; the first GPU BaB attempt was
  discarded for this reason.
- **Out of GPU memory.** Vertex enumeration with up to 80 splits ran out of memory; fixed by pruning redundant
  constraints and chunking.
- **Silent fallback to eager mode.** `torch._dynamo` stops compiling after 8 shapes per function (the default
  limit), and later shapes run eagerly without error. The limit is now raised to 512.

## F16. A per-element host sync inflated every GPU timing (run 6)

- **Where.** `SubdomainBatch.index` built the batch's name list with `[names[int(i)] for i in idx]`, and each
  `int()` on a CUDA tensor is a host sync. With 2,048 active subdomains that is 2,048 syncs per optimiser
  iteration.
- **Size of the effect.** Measured on a captured 2,048-subdomain batch (mnist 256x2, 12 splits):

  | | `index` | one bound + supergradient | Adam call (20 iterations) | xlevel m=10 call |
  |---|---|---|---|---|
  | before | 18.0 ms | 2.1 ms | 407 ms | 194 ms |
  | after (`idx.tolist()`, one sync) | 0.36 ms | 2.1–2.9 ms | 63 ms | 128 ms |

  - Adam calls `index` once per iteration and runs more iterations, so the bug slowed Adam more than xlevel.
- **Consequence.** Every GPU wall-clock comparison before the fix (E23, E24, E25, E26) overstated xlevel's speed
  relative to Adam. Domain counts, evaluation counts, closing rates and verified sets do not depend on the bug.
  E24 and E26 were rerun with the fix (run 6).
- **Lesson.** Profile the evaluation alone before comparing optimisers on wall clock. A 2 ms evaluation inside a
  20 ms iteration should have been caught by the `timing` hook in E22.

## F17. Wrong explanation for oval21: non-concavity (E30, corrected in E35)

- **Claim (E30, E34, progress reports):** xlevel gives no gain on oval21 because g is not concave in β there
  (Prop. 1 fails), so the cut model is wrong.
- **Test (E35):** no cut violation in 17,186 oval21 pieces (base, wide, deep) or in 13,702 deep-MNIST pieces,
  although Prop. 1 fails on all of them. The concavity flag only switches the futility test; the step is the same.
- **Actual cause (E35):** on oval21, 20 Adam iterations already reach the optimum to within ~1e-5, so no optimiser
  can close more pieces; xlevel's higher per-call cost then makes it slightly slower.
- **Status:** E30's "likely reason" is wrong; E30 and E34 numbers stand.
