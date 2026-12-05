# Progress Report: Verification-Aware First-Order Optimization for Bound Tightening

**Name:** Nguyen Ho

---

## 1. Summary

The proposal planned three target-aware methods for the β subproblem of branch-and-bound (BaB) neural network verifiers, with a theoretical claim for each:

1. a Polyak step size with target zero;
2. a certified early-stopping (futility) test;
3. smoothing plus Nesterov acceleration.

All three methods are implemented, and each claim has been checked by proof and experiment:

| Proposed claim | Status |
|---|---|
| (1) Polyak-target reaches a positive bound within a guaranteed number of iterations whenever one exists | **False as stated.** A corrected version is proved (Section 3.1). |
| (2) The early-stopping test is sound | **Proved**, under concavity; floating-point rounding needs a small margin (Section 3.2). |
| (3) Acceleration improves the rate from 1/√k to 1/k for one hidden layer | **Proved as a worst-case rate**, but it gives no practical speed-up (Section 3.3). |

**Empirically,** the Polyak step and smoothing + acceleration do **not** beat Adam. The futility test does help.

The negative Polyak result led to a fourth method that was not in the proposal: a **target-aware level bundle method** (called *xlevel*). It combines the Polyak idea (aim at the target) with the futility test, but keeps a bundle of past cuts. In a GPU branch-and-bound verifier on mnist_fc 256x2, xlevel solves **54/54** instances in 105 s, while Adam solves **42/54** in about 745 s. It does **not** help on the deeper oval21 network, where the concavity it relies on does not hold.

## 2. Problem Recap

For a subdomain with fixed α and fixed intermediate bounds, the β-CROWN bound g(β) is a nonsmooth function of the split multipliers β ≥ 0. A subdomain is verified once g(β) ≥ τ = 0. Verifiers choose β with about 20 Adam iterations at a preset learning rate. They use the target τ only to stop early, so subdomains that can never reach τ use up the full budget.

**Correction to the proposal's assumption.** The proposal stated that g is concave in β whenever α and the intermediate bounds are fixed. This is not true in general.

- We proved a sufficient condition for concavity. It covers all networks with two hidden layers, including mnist_fc 256x2: all 11,498 subdomains in our test suites satisfy it.
- For deeper networks, concavity can fail. A search found violations on 4-hidden-layer MNIST networks. They were small (up to 5×10⁻⁵ relative), but all of the theory below needs concavity.

## 3. Theoretical Results

### 3.1 Claim 1: Polyak step with target zero

The method is β ← max(0, β + (τ_t − g(β)) / ‖s‖² · s), where s is a supergradient of g at β.

**Claim 1 is false as stated.** We found two counterexamples:

- **Target exactly τ = 0.** On g(β) = 1 − |β − 2| starting from β₀ = 0, the first step lands exactly on g = 0. The step size is then zero forever, so the method never passes the threshold.
- **Target with a fixed margin δ.** Take g(β) = m − |β − b| with δ ≥ 2m. The iterates oscillate between b ± (δ − m), where g = 2m − δ ≤ 0. The admissible window δ ∈ (0, 2(g* − τ)) is tight. Because g* is unknown at run time, no fixed target satisfies "whenever one exists".

**Corrected results (proved):**

- **Fixed margin (T1b).** Suppose g(β̂) > τ for some β̂ and 0 < δ < 2(g(β̂) − τ). Then the target is hit within G²‖β₀ − β̂‖² / (δ(2(g(β̂) − τ) − δ)) iterations, where G bounds the supergradient norms.
- **Halving-margin restarts (T1c).** Restarting with a halved margin gives a finite bound whenever g* > τ, without knowing g*. The bound is worse than T1b's.

**Empirical check.** On 143 real concave subdomains, the bound was never violated, and the actual hits came 25–200× earlier than the bound.

### 3.2 Claim 2: Soundness of the early-stopping (futility) test

When g is concave, every supergradient cut g(β_k) + s_kᵀ(β − β_k) is an upper bound on g. If the maximum over β ≥ 0 of the minimum of the collected cuts is below τ, then g* < τ, and the subdomain can be split immediately.

- **Proved** for three variants: a single cut, a region cut and a bundle of cuts. A fourth test based on the LP of the relaxation needs no concavity at all.
- **Tested adversarially** with targets placed just below the true optimum g*: 0 false stops in 244,200 checks on concave problems, in both float64 and float32.
- **Floating point.** float32 certificates can fall up to 7.6×10⁻⁷ below the exact g*. A relative margin of about 10⁻⁶ is needed in float32, and practical verifiers run in float32.
- **Soundness of verification is never at risk.** A false futility stop only causes extra branching; the subdomain is still split, never declared verified.

### 3.3 Claim 3: Smoothing + Nesterov acceleration for one hidden layer

- **Proved.** With smoothing parameter μ tuned for the horizon K (Nesterov 2005), the gap on the original g is O(1/k), assuming a maximizer exists.
- **Validated:** the explicit bound held in all 240 (problem, K) pairs tested, on 48 one-hidden-layer problems with exact g*.
- **The "improvement" is misleading in practice.** One-hidden-layer g is polyhedral with sharp maxima, so the 1/√k black-box rate is not what simple methods actually achieve. Median relative gap:

| Method | K = 10 | K = 100 | K = 1000 | Empirical slope |
|---|---|---|---|---|
| Smoothing + acceleration (theory μ) | 5.9e-2 | 1.7e-3 | 1.0e-4 | −1.41 |
| Same μ, no acceleration | 1.8e-1 | 1.8e-1 | 1.8e-1 | −0.01 |
| Projected subgradient | 1.9e-2 | 5.9e-4 | 8.7e-5 | −1.25 |
| Polyak, exact g* target | 1.9e-1 | 3.0e-2 | 3.9e-3 | −0.84 |
| Adam (NeuralSAT settings) | 6.8e-2 | 4.8e-4 | 1.1e-11 | −4.55 |

- Projected subgradient already decays like k^−1.25, not k^−0.5.
- Adam's decaying step schedule converges roughly linearly, reaching 10⁻¹¹ by K = 1000.
- The theory also needs ‖β₀ − β*‖ to set μ, which is unknown in practice.
- β* does not exist for the 24% of subdomains where g* = +∞.
- **Fair statement:** acceleration gives a better *worst-case guarantee*, but no empirical speed-up on these objectives.

## 4. Empirical Results

### 4.1 Setup

- **Data:** subdomains collected from real BaB trees on mnist_fc 256x2 (VNN-COMP) and frozen, so all methods solve identical problems. An exact LP gives each subdomain's true optimum g*, which identifies closable and unclosable subdomains.
- **Baselines (as proposed):**
  - Adam with NeuralSAT's preset (lr 0.1);
  - Adam with α,β-CROWN's presets (lr 0.03 for mnist_fc, lr 0.05 default);
  - Adam tuned on a validation split;
  - projected subgradient ascent.
- **Budget:** 20 bound evaluations per subdomain.

### 4.2 Optimizer comparison on frozen subdomains (test split)

| Method | Certified (finite g* > 0, n = 103) | Certified (g* = +∞, n = 892) | Futility stops on g* < 0 (n = 2,594) / mean evaluations |
|---|---|---|---|
| Adam, NeuralSAT preset | 0.81 | 0.23 | 0 / 16.6 |
| Adam, α,β-CROWN default | 0.71 | 0.16 | 0 / 20 |
| Adam, tuned (lr 30) | 0.09 | 0.88 | 0 / 20 |
| Projected subgradient | 0.76 | 0.26 | 0 / 20 |
| (1) Polyak, target 0 | 0.00 | 0.00 | 0 / 20 |
| (1) Polyak, margin δ = 1 | 0.63 | 0.27 | 0 / 20 |
| (3) Smoothing + acceleration | 0.68 | 0.12 | 0 / 20 |
| (2) Adam + single-cut futility test | 0.81 | 0.23 | 1,594 (61%) / 9.9 |
| **xlevel (new, 10 cuts)** | **0.98** | **0.99** | **2,585 (99.7%) / 3.1** |

- No configuration produced a false futility stop.
- **Polyak (1) is worse than Adam.** g is piecewise linear, and Polyak uses only the current cut. Our traces show it zigzagging between two linear pieces whose gradient norms differ by about 3×, alternately overshooting and taking tiny steps.
- **Smoothing + acceleration (3) is worse than Adam.** This is consistent with Section 3.3.
- **The futility test (2) works.** Added to Adam, it stops 61% of the hopeless subdomains early, halving their evaluations without losing any certificates.
- **Tuned Adam overfits.** Tuning on validation picked an extreme learning rate. It helps on unbounded subdomains but ruins the finite ones, so no single Adam learning rate is good for both.

### 4.3 New method: target-aware level bundle method (xlevel)

The Polyak failure suggested the fix: keep the target, but use more than one cut. xlevel follows the level method of Lemaréchal, Nemirovskii and Nesterov (1995):

1. **Model.** Keep the last 10 supergradient cuts. Under concavity, their minimum is an upper model of g.
2. **Step.** Set a level slightly above τ. Project the best point so far, exactly, onto the set where the model reaches the level and β ≥ 0. There is no learning rate.
3. **Futility.** If the model's maximum is below τ, stop (the test of Claim 2, applied to the whole bundle).

**Results.** xlevel certifies 98% of the closable finite subdomains and 99% of the unbounded ones, and stops 99.7% of the hopeless ones after about 3 evaluations (Section 4.2). Its hitting-time guarantee follows from T1b.

**Two ablations:**
- Keeping only 3 cuts lowers the result to 96%.
- Projecting only onto the cuts and then clipping to β ≥ 0, instead of projecting exactly, drops it to 71%.

### 4.4 End-to-end verification

**CPU branch and bound** (54 mnist 256x2 instances, capped at 300 subdomains):
- Polyak verified 22/54 and Adam 22–23/54.
- Adding the futility test to Adam made it about 5% faster. The optimizer is only about 40% of the run time there.

**GPU branch and bound** (54 instances, 60 s each, both optimizers with identical engineering and root bounds matched to α,β-CROWN's):

| Optimizer | Verified | Counterexamples | Solved | Total time |
|---|---|---|---|---|
| Adam (NeuralSAT preset) | 40 | 2 | 42 / 54 | 748 s |
| Adam (α,β-CROWN preset) | 41 | 1 | 42 / 54 | 742 s |
| **xlevel** | **43** | **11** | **54 / 54** | **105 s** |

- **Why xlevel wins.** On the same batch of 3,762 subdomains it closes 30.6%, against Adam's 7.7%.
  - Deep in the tree the β problem has many coordinates and is badly scaled, and 20 Adam steps at a fixed learning rate no longer reach the optimum.
  - Subdomains that could be closed get split again, and on the hard instances Adam's tree grows to about 3 million subdomains before timing out. An exact LP confirms that almost all of Adam's unresolved fully split leaves were closable: the bottleneck is the optimizer, not the bound.
  - xlevel solves each of these instances in under 8 s.
- **Cost on easy instances.** xlevel is about 10% slower there, because each of its iterations costs more than an Adam step.
- **Counterexamples.** All 13 were confirmed independently with onnxruntime. α,β-CROWN's attack misses them.

**oval21** (VNN-COMP, 3 hidden layers, 22 instances): **negative.** Adam verifies 19 and xlevel 18, and xlevel closes fewer subdomains per call than Adam. The likely reason is that g is not concave in β here: the cuts are then not upper bounds, so the model misdirects the step and the futility test cannot be used safely.

## 5. Deviations from the Proposal

- **No integration into auto_LiRPA yet.** We built our own CROWN/β-CROWN bound computation and branch-and-bound verifiers (CPU and GPU). This gave full control and fair comparisons, and our root bounds reproduce α,β-CROWN's. Integration into α,β-CROWN remains to be done.
- **A fourth method (xlevel) was added** after the Polyak results were negative. It is now the main contribution.
- **cifar2020 has not been evaluated yet.** oval21 and mnist_fc have.
- **The fallback was partly carried out:** we reproduced and analyzed the β-CROWN inner optimization, including why Adam converges fast on one-hidden-layer problems (Section 3.3).

## 6. Plan for Nov 16 – Dec 6

1. **Deeper networks.** Run mnist_fc 256x4 and 256x6 to test whether the oval21 failure holds generally for non-concave bounds.
2. **α,β-CROWN integration.** Replace Adam with xlevel and the futility test inside α,β-CROWN, to test whether the gain transfers to a state-of-the-art verifier, which also re-optimizes α.
3. **Non-concave extension.** Develop a variant for deeper networks, for example a local concavity check with a fallback to Adam.
4. **Robustness.** Repeat runs to measure variance, and add cifar2020.
5. **Final report.**

## References

- B. T. Polyak. *Introduction to Optimization.* Optimization Software, 1987.
- Y. Nesterov. Smooth Minimization of Non-smooth Functions. *Mathematical Programming*, 103(1):127–152, 2005.
- C. Lemaréchal, A. Nemirovskii, Y. Nesterov. New Variants of Bundle Methods. *Mathematical Programming*, 69:111–147, 1995.
- J. E. Kelley. The Cutting-Plane Method for Solving Convex Programs. *Journal of the SIAM*, 8(4):703–712, 1960.
- D. P. Kingma, J. Ba. Adam: A Method for Stochastic Optimization. ICLR 2015.
- S. Wang, H. Zhang, K. Xu, X. Lin, S. Jana, C.-J. Hsieh, J. Z. Kolter. Beta-CROWN: Efficient Bound Propagation with Per-neuron Split Constraints for Neural Network Robustness Verification. NeurIPS 2021.
- K. Xu, H. Zhang, S. Wang, Y. Wang, S. Jana, X. Lin, C.-J. Hsieh. Fast and Complete: Enabling Complete Neural Network Verification with Rapid and Massively Parallel Incomplete Verifiers. ICLR 2021.
- H. Duong, D. Xu, T. Nguyen, M. B. Dwyer. Harnessing Neuron Stability to Improve DNN Verification. FSE 2024.
- D. Zhou, J. Chavez, H. Chen, G. A. Hanasusanto, H. Zhang. Clip-and-Verify: Linear Constraint-Driven Domain Clipping for Accelerating Neural Network Verification. NeurIPS 2025.
