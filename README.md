# Target-Aware Optimization for Neural Network Verification

> **Research-agent instructions.** This repository is an experimental workspace for studying target-aware optimization of certified lower bounds in neural network verification. Work autonomously: inspect the available code, implement minimal reproducible experiments, compare multiple approaches, record negative results, and make decisions from evidence. Do **not** assume that the proposed claims are true. Prefer small, decisive experiments over costly runs.

## 1. Research question

Can knowledge of the verification threshold (typically **0**) make bound optimization faster than fixed-schedule Adam in branch-and-bound (BaB) neural network verifiers, while preserving soundness?

Verifiers such as [alpha-beta-CROWN](https://github.com/Verified-Intelligence/alpha-beta-CROWN) and [NeuralSAT](https://github.com/dynaroars/neuralsat) compute certified lower bounds for subdomains. For a scalar verification margin, a subdomain can be discharged when its **sound** lower bound is strictly positive (or nonnegative if the property and implementation convention permit it). Their optimization routines may optimize relaxation parameters `alpha` and split multipliers `beta`, often with preset iteration budgets and learning-rate schedules.

**Primary setting:** hold `alpha`, intermediate neuron bounds, network weights, the input region, and the subdomain's split constraints fixed. Optimize `beta` only. Study the concave, potentially nonsmooth certified lower-bound objective

\[
\max_{\beta \in B} g(\beta), \qquad \text{target: } g(\beta) \ge 0.
\]

Here `B` must match the *actual* feasible multiplier domain in the implementation (often `beta >= 0`, not necessarily bounded). Any *feasible* multiplier value produces a valid lower bound **provided the bound computation and other relaxation parameters remain sound**. Optimization performance must never be confused with correctness of the bound.

### Research hypotheses (to test, not presume)

1. **Target-aware Polyak-type projected ascent** reduces iterations/time to reach a positive bound compared with default/tuned Adam and projected subgradient ascent.
2. **Certified optimization futility detection** can safely stop spending optimization iterations on a subdomain if an independently justified upper bound on `max_B g` lies below the target.
3. **Smoothing with acceleration** can improve convergence of the *bound-optimization objective* on a useful structured subclass, potentially obtaining an `O(1/k)` approximation rate under explicit assumptions.
4. Improvements at the inner optimization level may or may not translate into faster end-to-end BaB verification; measure both.

**Important distinction:** `max_B g < 0` only means this **particular fixed relaxation family cannot certify the subdomain**. It does *not* mean that the subdomain contains a counterexample or that the property is false. When the optimizer declares futility, the verifier must continue via another sound method (branching, stronger bounds, LP, etc.), not mark the subdomain unsafe or discard it as verified.

## 2. Agent operating principles

- Start by reading the existing repository and documenting what is implemented. Do not assume file names, APIs, default optimizer behavior, or supported datasets until verified.
- Use a **single reference implementation of `g(beta)`** and exactly the same frozen subdomains/initializations for all inner-optimizer comparisons.
- Preserve all verifier proof obligations. Only a validated bound value may close a subdomain; an approximate optimizer objective, extrapolated iterate, smoothed surrogate, or numerically invalid value must **not** be accepted as a certificate.
- Work in stages: analytic toy objectives -> extracted real bound objectives -> tiny neural networks -> selected MNIST instances -> selected VNN-COMP instances -> broader evaluation **only if earlier stages are promising**.
- Explore alternatives and ablations; the three headline methods are *candidate approaches*, not mandatory successes. Report failures and counterexamples.
- Keep experiments reproducible: pinned upstream commits, scripts, exact commands, seeds, hardware/software details, structured logs, and saved configurations.
- Implement CPU/toy modes first; add GPU batching only when it can materially change results. Stop runaway jobs using explicit runtime/iteration limits.
- Do not silently modify upstream verifier semantics or claim a speedup from reducing its work/accuracy. Retain unmodified baseline results.

## 3. First task: repository reconnaissance and baseline setup

### 3.1 Examine upstream verifiers

Inspect at least:

- [alpha-beta-CROWN](https://github.com/Verified-Intelligence/alpha-beta-CROWN) and its `auto_LiRPA` dependency;
- [NeuralSAT](https://github.com/dynaroars/neuralsat), **if** an accessible optimizer path is usable without substantial reengineering;
- [beta-CROWN paper (NeurIPS 2021)](https://papers.neurips.cc/paper_files/paper/2021/hash/fac7fead96dafceaf80c1daffeae82a4-Abstract.html) for the split-constraint formulation.

For each implementation, identify: (a) the function computing a certified `g`, (b) locations of `beta`, `alpha`, intermediate bounds and masks, (c) optimization/projection and warm-start logic, (d) the way bound signs decide subdomain closure, (e) batching and numerical precision, (f) existing optimizer hyperparameters, and (g) profiler hooks. Record exact paths, symbols, and commit hashes in `notes/code_map.md`.

**Start with one verifier** (prefer the simpler beta-optimization integration); a second integration is a portability/robustness experiment, not a prerequisite to establish a proof of concept.

### 3.2 Capture genuinely comparable baselines

Use the following comparison matrix on exactly identical saved subdomains, input bounds, `alpha`, initial `beta`, and budget definitions:

| Baseline | Requirements |
| --- | --- |
| **Default Adam** | Use the selected verifier's actual unmodified optimizer, defaults, stopping rules, and warm starts. |
| **Tuned Adam** | Tune learning rate, schedule, iteration cap and relevant momentum settings on a **disjoint** validation set; report search cost. |
| **Projected subgradient ascent** | Implement an explicit step-size policy (`c/sqrt(k+1)` and optionally a tuned constant/decay), with projection onto the true feasible set. |
| **Optional strong baseline** | Adam + threshold-aware stopping and/or learning-rate search, to separate the benefit of the new method from simple engineering. |

First reproduce a few stock verification results without modifications. Then add tracing/instrumentation. Save unmodified baseline outputs for later regression tests. Do not treat default Adam as necessarily suboptimal until measured.

## 4. Mathematical formulation and assumption checks

The paper gives a useful fixed-relaxation representation for a norm-ball input region:

\[
 g(\beta) = -\epsilon \|a+P\beta\|_q + (P^\top x_0+q_0)^\top\beta + a^\top x_0+c,
 \qquad \beta \ge 0,
\]

where symbols are derived from fixed network relaxation/bounds and split constraints; `q_0` is a coefficient vector and `q` in the norm denotes the dual norm index. **Verify the actual objective in the selected implementation before specializing proofs or code.** General box/polytope input sets can be modeled as a minimum of affine functions in `beta` and may admit a different implementation.

The paper's fixed-relaxation form is concave in `beta`; do not assume concavity if `alpha`, intermediate bounds, optimizable cuts, or other coupled variables are simultaneously updated. Establish (or test) the precise conditions under which the selected implementation is concave and Lipschitz. Unbounded feasible `beta >= 0` means a global diameter argument is unavailable until an appropriate bounded level set, bounded optimum, or valid truncation is justified.

### Obligatory mathematical tests

- On toy instances, numerically test concavity: `g(t*u+(1-t)*v) >= t*g(u)+(1-t)*g(v)` within a documented tolerance, for feasible `u,v` and `t in [0,1]`.
- Test the supergradient inequality `g(v) <= g(u) + s(u)^T (v-u)`, including at kinks; clarify how autodiff chooses subgradients and whether the resulting vector is valid.
- Show that projected updates preserve feasibility and returned `g` remains a certified lower bound. Compare tiny instances with exact enumeration or an LP/MILP when feasible.
- Track floating-point violations; use solver tolerances and conservative soundness margins rather than declaring success at a rounded value close to zero.

## 5. Candidate method A: target-aware Polyak steps

For concave maximization, explore a projected update while `g(beta_k) < tau`:

\[
 \beta_{k+1}=\Pi_B\!\left(\beta_k + \eta_k s_k\right),\qquad
 \eta_k=\frac{\max(0,\tau-g(\beta_k))}{\|s_k\|_2^2+\varepsilon_{\rm num}},\qquad \tau=0,
\]

where `s_k` is a **valid supergradient** of concave `g`. The `epsilon_num` term is a numerical safeguard and can affect theoretical guarantees; analyze the ideal formula separately. For sign/normalization choices, validate on simple closed-form concave problems. Log `||s||`, step size, projected displacement, objective change, and threshold crossing.

Investigate *safe and explicit* variants: damping `lambda*eta` (`0 < lambda < 2` under appropriate assumptions), clipping, normalization, adaptive target, restarts, and fallback for tiny gradients. A clipped/damped method is not truly hyperparameter-free; distinguish original and practical variants.

**Crucial theoretical caveat:** A target `tau=0` is not known to be at or below `g* = max_B g` on every subdomain. If `g* < 0`, naive target-Polyak steps can oscillate, stagnate, or expend the whole budget. Isolate feasible-target instances, infeasible-target instances, and borderline instances. For convergence proofs, explicitly state conditions such as existence of `beta*` with `g(beta*) >= delta > 0`, bounded distance from initialization, bounded supergradients, valid projection, and any damping constraints. Derive a finite hitting-time guarantee **under proven assumptions**; do not promise one for all inputs or when `g* = 0` without a strict margin.

Suggested toy objectives: `g(beta)=m-|beta-b|`, `g(beta)=min_i (a_i^T beta+b_i)`, `g(beta)=c-||A beta+d||_1` on nonnegative/box-constrained sets, with both reachable and unreachable zero targets.

## 6. Candidate method B: certified futility / early optimization stopping

Goal: certify `U >= max_{beta in B} g(beta)` and stop inner optimization if `U < tau` (with a conservative floating-point margin). **This is an upper bound on the best achievable *lower-bound objective***, not an upper bound on the true neural-network minimum and not a proof of unsafety.

Potential directions for the agent to explore:

1. **Supergradient supporting-hyperplane bound.** For concave `g` with a valid supergradient `s` at `beta_k`, `g(beta) <= g(beta_k)+s^T(beta-beta_k)`. Thus `U_k=g(beta_k)+sup_{beta in B} s^T(beta-beta_k)` is a valid upper bound *if the supremum is computed soundly*. If `B=[l,u]`, evaluate the support function directly. If `B=R_+^n`, this simple bound is infinite whenever some `s_i>0`; it is finite only with the appropriate sign pattern, so **do not invent an arbitrary beta cap**.
2. **Valid bounding region.** Try to prove a finite beta-optimality region or derive a bound for a specified beta level set. Any truncation used for a global futility certificate needs proof that it cannot exclude a better beta.
3. **Primal/dual certificates or structure.** Consider a tractable relaxation of the `max g` problem that supplies a *certified* upper bound. In small instances solve the relevant optimization exactly or with certified tolerances and compare certificate tightness.
4. **Multiple cuts.** Accumulate globally valid supporting hyperplanes and optimize their pointwise minimum over `B` to tighten an upper bound; account for LP overhead and exact feasible-domain assumptions.
5. **Heuristic vs certified detection.** If a predictor of futility is useful but lacks a proof, label it **heuristic**. It may reallocate optimization effort, but must never change the verifier's proof semantics.

Test the certificate on cases with `g* < 0`, `g* > 0`, and `g* ~ 0`. Measure false-futility classifications (required: **zero** for a certified method), proportion detected, number of iterations saved, and certificate overhead. An absent/loose upper certificate should return `unknown`, not a guessed negative answer.

## 7. Candidate method C: smoothing plus acceleration

Investigate the precise max-min/norm structure in `g`; find a justified smooth approximation `g_mu` and bound the approximation error **uniformly on the relevant feasible set**. For example, when a norm can be expressed through a compact dual domain, a strongly-convex prox penalty in that dual representation may yield a smooth concave surrogate. Establish the sign of the approximation error and evaluate the **original** certified objective `g`, not just `g_mu`, to decide threshold crossing.

Apply an appropriate *projected accelerated gradient-ascent* method to the concave smooth surrogate. Compare against non-accelerated smoothing, standard projected subgradient, Adam, and Polyak. Explore smoothing strength, acceleration schedule, gradient/backprop cost, numerical stability, and projection overhead.

**Do not assume an `O(1/k)` rate automatically.** Standard nonsmooth Lipschitz black-box optimization typically has `O(1/sqrt(k))` rates; acceleration for a fixed smooth surrogate gives `O(1/k^2)` **for that surrogate**, while a smoothing bias must also be paid to recover accuracy on the original objective. An `O(1/k)` rate for the original problem may be possible with suitable max-structure, compact dual prox diameter, and regularity assumptions. Work through the rate with constants (and dimension dependence). The one-hidden-layer case is a proposed restricted theorem setting, **not itself sufficient**: specify the network, input set, split constraints, `alpha` fixation, and all smoothability/compactness hypotheses.

Validate theory on synthetic one-hidden-layer ReLU networks against known/LP-computed optima. Report both the gap `g* - g(beta_k)` (when a trustworthy optimum is known) and time-to-threshold.

## 8. Exploration beyond the three proposed methods

Maintain an experiment notebook of ideas, including discarded ones. Promising avenues:

- Hybrid Polyak -> Adam or Adam -> Polyak; trigger switching using progress or the bound gap.
- Target-aware line search/backtracking with objective reevaluation (measure added GPU kernel cost).
- Bundle/cutting-plane optimization of the concave piecewise-linear objective; compare certificate quality with optimization cost.
- Small-dimensional exact LP reformulation for toy beta problems; use it as a correctness oracle rather than a scalable baseline.
- Warm-starting from parent/sibling BaB subdomains, subject to feasibility and consistent multiplier indexing.
- Per-subdomain budget allocation based on estimated threshold proximity, active constraints, or empirical progress.
- Batched optimizers with per-subdomain early stopping and masked updates (ensure speed gains survive GPU scheduling overhead).
- Separate `alpha` tuning followed by beta optimization; optionally compare alternating updates, but treat them outside any fixed-alpha concavity guarantee.

For each idea record: motivation, assumptions, implementation cost, expected advantage, possible failure mode, ablation, and accept/reject decision based on evidence. Try simpler methods first.

## 9. Experimental ladder

### Stage 0: Analytical and numeric unit tests (mandatory)

Build 1D/2D concave objectives with known `g*`, constraints, and subgradients. Include positive-target attainable, unattainable, very-close-to-zero, kink, zero-supergradient, huge-gradient, and unbounded-domain cases. Test no-op/stagnation logic and the futility proof separately. Plot objective versus iteration and wall-clock time.

### Stage 1: Small real ReLU networks

Use hand-built 2-1-1, 2-2-1, 2-4-1, and small one-hidden-layer networks with box inputs; vary unstable ReLUs and split constraints. Cross-check raw bounds with exact enumeration or an LP/MILP oracle where practical. Save representative **real beta objectives** and rerun every optimizer on identical snapshots.

### Stage 2: Small MNIST fully connected networks

Use small, reproducible MNIST ReLU networks and selected robustness properties (either existing benchmark assets or explicitly documented locally trained toy models). Aim for multiple easy, borderline, difficult, and target-unattainable subdomains; train/test separation matters more than instance count initially. Capture sufficient subdomains to study heterogeneity, not just a handful of easy successes.

### Stage 3: Public VNN-COMP benchmarks

Candidate families: `oval21`, `mnist_fc` / `mnistfc` (confirm exact source naming), and `cifar2020`. Source version matters: these are historically used benchmark names, not a promise that all appear unchanged in any particular competition year. Use the [VNN-COMP repository](https://github.com/VNN-COMP), [VNNLIB reorganized benchmarks](https://github.com/VNNLIB/Benchmarks), and/or the chosen official year's assets. Record repository commit, network/property path, pre-processing, and timeout. Start with **2-5 selected instances per family** where the chosen verifier actually exercises beta optimization; expand only after diagnosing results.

### Stage 4: End-to-end verifier comparison

Run complete BaB with the same model/property, hardware, verifier commit, bound settings, branching heuristic, batch size, precision, timeout, initialization, and random seeds; change only the proposed optimizer behavior. Use a second verifier only if Stage 3 suggests robust benefits or architecture-specific issues worth examining. Report when an approach worsens outcomes.

## 10. Experimental design and metrics

Conduct **two separate comparisons** so an inner-loop improvement is not mistaken for a verifier speedup.

**A. Frozen-objective optimizer microbenchmarks** (identical saved `g`, input, alpha, intermediate bounds, beta initialization, precision, and optimization budget):

- Primary: `time_to_first_certified_positive_bound` (censored when unsuccessful), fraction crossing threshold under fixed time, and **total time including certificate/smoothing overhead**.
- Secondary: iterations to cross, `g(best feasible beta)`, oracle optimality gap, per-iteration time, GPU memory, gradient norm, certificate value/gap, variance across seeds.
- Stratify by `g* > 0`, `g* < 0`, and `g* ~= 0` wherever an oracle or certified bracket allows such classification; otherwise mark true status unknown.
- Compare under both equal *wall-clock budgets* and equal *objective/gradient evaluation budgets*, not iteration counts alone.

**B. End-to-end BaB experiments:**

- Primary: verified instances and total solver wall time under identical per-instance timeouts.
- Secondary: number of closed subdomains, total explored subdomains, time spent in bound optimization, number of bound evaluations, branching work, overhead of acceleration/certificates, wrong/unknown result counts, memory.
- Use paired comparisons by instance, multiple seeds where randomness matters (start with 3, scale to 5+), geometric mean speedup on mutually solved cases **and** solved-count/timeouts, with per-instance scatterplots and censored-runtime plots. Do not summarize only successful examples.
- Separate verification outcomes `verified`, `counterexample`, `unknown`, `timeout`, and `error`. Validate any reported counterexample independently. Correctness takes priority over runtime.

### Fairness checklist

- [ ] Same networks, specifications, subdomains, frozen alpha/bounds, and beta initialization for microbenchmarks.
- [ ] Same device, batch size, precision and warm-start policy; synchronized GPU timing where necessary.
- [ ] Default Adam untouched; tuned Adam receives a documented and fair tuning budget.
- [ ] Validation/test separation for hyperparameters and example selection.
- [ ] Shared wall-time limits; include optimizer setup and futility-certificate overhead.
- [ ] Same global verifier configuration except the optimizer under test.
- [ ] Identical soundness check and threshold tolerance for all methods.
- [ ] Every result records whether a claimed mathematical assumption actually held.

## 11. Expected repository layout (adapt to existing files)

```text
README.md
requirements.txt                    # if needed; pin versions
configs/                            # experiment configs, tracked
scripts/
  reproduce_baseline.sh
  run_toy.sh
  run_mnist.sh
  run_vnncomp_subset.sh
  summarize_results.py
src/
  objectives/                       # toy objectives + frozen beta-CROWN adapter
  optimizers/                       # baseline, polyak, smoothing, hybrids
  certificates/                     # futility upper-bound methods
  integration/                      # minimal verifier adapters / hooks
  evaluation/                       # tracing, timing, summaries
 tests/
  test_objective_soundness.py
  test_supergradients.py
  test_polyak.py
  test_futility_certificate.py
  test_smoothing.py
  test_regression.py
notes/
  code_map.md
  mathematical_assumptions.md
  proof_attempts.md
  experiment_log.md
  failures_and_counterexamples.md
results/
  raw/                               # CSV/JSONL; include seeds and config hashes
  tables/
  figures/
```

Suggested experiment record fields:

```json
{
  "experiment_id": "toy_polyak_001",
  "verifier": "standalone",
  "verifier_commit": null,
  "benchmark": "toy_min_affine",
  "instance_id": "case_01",
  "subdomain_id": "root",
  "optimizer": "polyak_target_0",
  "optimizer_config": {"target": 0.0},
  "seed": 0,
  "device": "cpu",
  "dtype": "float64",
  "num_objective_evals": 0,
  "num_gradient_evals": 0,
  "iterations": 0,
  "time_seconds": 0.0,
  "initial_g": null,
  "best_certified_g": null,
  "first_positive_time_seconds": null,
  "futility_upper_bound": null,
  "futility_certificate_status": "unknown",
  "outcome": "unknown"
}
```

Do not use placeholder values as reported results; compute measured values at runtime. Include git commits, OS, CUDA/PyTorch versions, GPU/CPU information, benchmark hashes, and timeout in an accompanying manifest.

## 12. Incremental implementation and evaluation plan

**Milestone M1 — Confirm the objective.** Deliver `notes/code_map.md`, fixed-alpha and beta-feasible-set description, a simple way to call `g(beta)`, and regression tests against the upstream bound optimizer.

**M2 — Reproducible baselines.** Reproduce default Adam, implement tuned Adam and projected subgradient, and create a shared frozen-subdomain dataset. Do not proceed until baselines return correct bounds and a fair timing harness exists.

**M3 — Polyak exploration.** Implement target-0 projected Polyak and small variants. Find success *and* failure cases. Attempt a hitting-time proof with explicit margin and step-size assumptions. Compare against all baselines.

**M4 — Certified futility.** Implement at least one mathematically validated upper-certificate attempt. If the unrestricted beta domain defeats practical certificates, document the obstruction; test restricted/LP approaches without claiming unrestricted soundness.

**M5 — Smoothing/acceleration.** Derive valid surrogate/error formulas and rate assumptions; implement a prototype and compare smoothing bias, gradients, time, and threshold success. Include the one-hidden-layer subclass.

**M6 — Small real experiments.** Confirm improvements on extracted subdomains and MNIST toy networks. Use ablations (`Polyak`, `certificate`, `smooth`, each combination), and compare with baselines.

**M7 — VNN-COMP subset / end-to-end.** Only after M6 passes, run selected `oval21`, `mnistfc`, `cifar2020` instances under uniform time budgets, analyze BaB interaction, and consider expansion.

**M8 — Research summary.** Create tables/plots, describe negative results and assumptions, produce a concise candidate paper outline, and distinguish proved results, numerically supported observations, and speculative ideas.

### Decision gates

- If the current implementation is not concave in beta under frozen settings, find the source of coupling and isolate a valid restricted objective before pursuing the proofs.
- If Polyak is unstable near unreachable targets, prioritize the certificate/fallback or a proven guarded variant; keep the failures visible.
- If futility certificates are overwhelmingly `unknown` or too costly, report that clearly and pursue cheap safe alternatives rather than manufacturing positive results.
- If the smoothing bias or per-step expense dominates, compare on smaller structures and suspend costly VNN-COMP integration.
- If gains appear only at fixed iteration count but disappear in wall time, do not claim practical speedups.
- If an inner-loop improvement increases BaB node count or overall runtime, investigate interactions and report the tradeoff.

## 13. Theory deliverables

Create `notes/proof_attempts.md` with rigorously stated results (or failed attempts):

1. **Polyak hitting-time result:** specify concavity, feasible set/projection, bounded supergradient norm, an attainable positive margin, initialization distance, numerical/exact arithmetic assumptions, and derive an actual bound on the number of steps needed to obtain `g >= 0`. Clarify whether each iterate or best-so-far iterate is used. State what fails when the target is unreachable.
2. **Certified optimization-futility theorem:** state a computable `U >= max_B g`, the admissible beta domain, how each inequality is certified, floating-point handling, and why `U < 0` allows *skipping optimization only*.
3. **Smoothing/acceleration theorem:** state the class of one-hidden-layer networks/input sets/split constraints, the max-structure, compactness, prox function, smoothness constant, smoothing bias, proof steps, and a final bound on the *original* objective. Prove or reject the proposed `O(1/k)` rate and carefully distinguish objective-gap and threshold-hitting rates.

If a desired claim cannot be proved, construct a counterexample or state the missing assumption; do not write a proof sketch as an established theorem.

## 14. Definition of done

The project is ready for a research decision when it has:

- A traceable and regression-tested extraction of a **sound** fixed-alpha beta objective.
- Correct implementations of default Adam, tuned Adam, and projected subgradient benchmarks.
- At least one tested implementation of each feasible headline idea, or a documented mathematical/engineering obstruction.
- Unit tests on reachable/unreachable targets and independent certificate validation.
- Comparable microbenchmark results with timings, threshold rates, and failure cases.
- At least a small end-to-end benchmark comparison **if** integration is justified.
- A clear proof-status table: *proved under assumptions / conjecture / empirically supported / contradicted*.
- Reproduction commands, raw logs, plots, summary tables, and an honest recommendation about which ideas deserve further investment.

## 15. First autonomous agent run

Without requesting clarification, perform the following now:

1. Inspect the workspace, identify existing verifier source/data, and write `notes/code_map.md`.
2. If no verifier is present, initialize a reproducible setup (pin commits); prefer a narrow adapter over forking large amounts of code.
3. Build 2-3 analytic concave toy objectives with known optima and an initial default-Adam/projected-subgradient/Polyak comparison.
4. Add a small test suite validating objective concavity, supergradients, projection, and threshold checks.
5. Prototype one mathematically justified futility upper bound, including an example where it is infinite/unknown.
6. Report an initial table with honest measured data, the most significant failure mode, and the **next experiment chosen based on those results**.
7. Continue to real beta-CROWN objectives only if the extracted objective and its bound validity are understood.

When reporting progress, use: **What was implemented / What was tested / Results with exact commands / What failed / What remains uncertain / Next experiment.** Avoid unsupported claims of novelty, proof, or superiority.

## References and upstream assets

- [beta-CROWN: Efficient Bound Propagation with Per-neuron Split Constraints for Neural Network Robustness Verification (NeurIPS 2021)](https://papers.neurips.cc/paper/2021/hash/fac7fead96dafceaf80c1daffeae82a4-Abstract.html)
- [alpha-beta-CROWN GitHub](https://github.com/Verified-Intelligence/alpha-beta-CROWN)
- [NeuralSAT GitHub](https://github.com/dynaroars/neuralsat)
- [VNN-COMP](https://vnn-comp.github.io/)
- [VNNLIB benchmarks repository](https://github.com/VNNLIB/Benchmarks)
- [VNNLIB convolutional benchmarks (`oval21`, `cifar2020`)](https://github.com/VNNLIB/Benchmarks_conv)
