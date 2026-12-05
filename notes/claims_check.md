# Check of three proposal claims (run 2, 2026-11-06)

> "(1) the Polyak-target method reaches a positive bound within a guaranteed number of iterations whenever one
> exists, (2) the early-stopping test is sound, and (3) the accelerated method improves the rate from 1/sqrt(k) to
> 1/k for one-hidden-layer"

Commands: `python scripts/check_claims.py claim1 | claim2 | claim2_lp | claim3`. Tables are in
`results/tables/claim*.md` and raw rows in `results/raw/claim*`. Proofs are in `notes/proof_attempts.md`
(T1, T1b, T1c, T2, T3, T4).

## Verdict summary

| claim | as stated | defensible version | evidence |
|---|---|---|---|
| (1) guaranteed hitting time whenever a positive bound exists | **False** for any *fixed* target. The method stalls with target exactly 0 and can oscillate forever when `δ >= 2(g* − τ)`. | **T1b:** for any `β̂` with `g(β̂) > τ` and `0 < δ < 2(g(β̂) − τ)`, the hit comes within `G²‖β₀ − β̂‖²/(δ(2(g(β̂) − τ) − δ))` iterations. **T1c:** halving-margin restarts give a finite (but worse) bound whenever `g* > τ`, without knowing `g*`. Both need concavity, valid supergradients and exact arithmetic. | Counterexamples in `tests/test_polyak.py`. On 143 real concave subdomains: 0 bound violations, and hits came 25–200× earlier than the bound. |
| (2) the early-stopping test is sound | **True in float64** with the stated assumptions (concavity, select-rule supergradients, small margin). **Needs a dtype-aware margin in float32.** | T2a–d. Only the relaxation LP needs no concavity. | 254,960 adversarial checks with the target just below `g*`: 0 false futility (float64 and float32 at a 1e-6 offset; deep non-concave nets without the guard). With the target within 1e-7 of `g*`, float32 plus the float64 margin gives 159/54,467 false futility. HiGHS vs Gurobi differ by ≤ 1.6e-15. |
| (3) acceleration improves 1/√k to 1/k for one hidden layer | **The rate statement is true** (T3: `O(1/k)` gap on the original g, horizon-tuned μ, a maximiser must exist). **The improvement claim is misleading in practice.** | State it as a worst-case guarantee versus the black-box nonsmooth lower bound. Do not claim faster convergence than subgradient or Adam on these objectives. | 48 one-hidden-layer problems, exact `g*`: 0/240 bound violations, observed slope −1.41. But projected subgradient shows slope −1.25 (not −0.5), and Adam reaches a relative gap of 1e-11 by K = 1000. |

## (1) Details

- **Counterexample, target 0.** `g = 1 − |β − 2|`, `β₀ = 0`. The first step lands on `g = 0` and the step is then 0
  forever.
- **Counterexample, target outside the window.** `g = m − |β − b|`, target margin `δ >= 2m`. The iterates alternate
  between `b ± (δ − m)` with `g = 2m − δ <= 0`.
- **The window is exactly `(0, 2Δ)`** with `Δ = g* − τ`. That is tight, and `Δ` is unknown at run time, so "whenever
  one exists" cannot hold for a fixed target.
- **The adaptive fix (T1c) is provable but weak in practice.** It certified 46% of the finite-g* mnist subdomains,
  vs 63% for fixed δ = 1 (20 evaluations).
- **Real subdomains are kinder than the worst case** (`results/tables/claim1_mnist_256x2.md`). On mnist with oracle
  Δ, even δ ≥ 2Δ hit on all 143 subdomains, with median 7–10 evaluations.
- **Assumptions that fail in practice:**
  - concavity fails for ≥ 3 hidden layers (rarely, ≤ 5e-5);
  - auto_LiRPA-style autodiff yields invalid supergradients at exact ties;
  - verifiers run in float32;
  - `‖β₀ − β̂‖` is unbounded a priori, and for relaxation-infeasible subdomains (`g* = +∞`) the bound depends on δ.
- **The multi-cut level method (T4)** inherits T1 and adds a target correction. It is the empirically best method
  (98–100% of finite-g* subdomains in a median of 4 evaluations).

## (2) Details

**What "sound" means here.** "Futile" means `g* < τ` for *this fixed relaxation*. A false futility costs only extra
branching; it can never make the verifier return a wrong answer, because the domain is still split. Soundness of the
*verification* never depends on the test.

**Results by condition.**

| condition | false futility |
|---|---|
| float64 and float32 (target 1e-6 rel. below g*), select-rule supergradients, concave (2-hidden-layer) problems | 0 / 244,200 checks (single cut, Slater region cut, bundle) |
| deep (3–4 hidden layers), concavity guard **disabled** | 0 / 10,760 |

- The deep case is not covered by the theory, so absence of failures there is only empirical. The guard stays on by
  default.
- **float32:**
  - certificate values computed from float32 bounds fall up to 7.6e-7 below the exact `g*`;
  - the default margin (1e-9) is therefore too small in float32;
  - **use ≥ 1e-6·(1 + |U|) for float32 integrations** (abcrown/NeuralSAT run in float32 and store alpha in float16,
    so the margin may need to be larger there; not tested).
- **LP certificate:** HiGHS and Gurobi (1e-9 tolerances) agree to 1.6e-15, and `LP* − g(β_LP)` lies in
  [−8e-15, 3e-15]. The 1e-6 margin is very conservative for these sizes.
- **Not proved:** rigorous rounding (interval arithmetic) for any certificate.

## (3) Details

**Results** (`results/tables/claim3.md`). Median relative gap `(g* − best g)/(g* − g(0))` on 48 problems:

| method | K = 10 | K = 100 | K = 1000 | slope |
|---|---|---|---|---|
| smoothing + Tseng acceleration, μ tuned for horizon K (theory) | 5.9e-2 | 1.7e-3 | 1.0e-4 | −1.41 |
| same μ, no acceleration | 1.8e-1 | 1.8e-1 | 1.8e-1 | −0.01 |
| projected subgradient, oracle step `c = ‖β₀ − β*‖` | 1.9e-2 | 5.9e-4 | 8.7e-5 | −1.25 |
| Polyak, exact `g*` target | 1.9e-1 | 3.0e-2 | 3.9e-3 | −0.84 |
| Adam (NeuralSAT presets, lr decay 0.98, uncapped) | 6.8e-2 | 4.8e-4 | 1.1e-11 | −4.55 |

- The smoothed methods use 2 evaluations per iteration (gradient at y, value at x).
- **The theorem holds:** the explicit T3 bound was violated in 0/240 (problem, K) pairs, at a median of 2.6% of the
  bound.
- **Acceleration is necessary for the smoothing approach:** without it, the horizon-tuned μ makes plain gradient
  ascent stall.
- **Why the "improvement" framing is misleading:**
  - One-hidden-layer `g` is polyhedral concave, with weak sharp maxima.
  - On such functions subgradient methods with geometrically decaying steps converge linearly. Adam's ExponentialLR
    schedule is an instance of this.
  - So `1/√k` is a worst-case black-box bound that this class does not exhibit. The `O(1/k)` guarantee is real but
    not an empirical speed-up.
  - The bound also needs `R = ‖β₀ − β*‖` to set μ, which is unknown in practice, and `β*` does not exist for the 24%
    of BaB subdomains with `g* = +∞`.
- **Suggested rewording:** "under explicit assumptions, smoothing with acceleration attains an `O(1/k)` worst-case gap
  for one-hidden-layer subdomains, improving on the `O(1/√k)` black-box subgradient guarantee". Report the empirical
  comparison alongside it.
