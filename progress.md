# Progress Update: Target-Aware β Optimization for BaB Neural-Network Verifiers

## Goal

Branch-and-bound (BaB) verifiers such as α,β-CROWN split a verification problem into many subdomains. For each subdomain they optimize the β multipliers (Lagrange multipliers for the ReLU splits) to get a lower bound g(β). A subdomain is closed once g(β) ≥ τ, the verification threshold (0). Current tools run a fixed number of Adam steps (about 20) to *maximize* g(β).

Our idea: closing a subdomain does not need the maximum, only g(β) ≥ τ. An optimizer that **aims at the target** and **recognizes hopeless subdomains early** should close more subdomains and waste less work.

## What we did

1. **Tried a target-aware Polyak step**, the original proposal. It did not beat Adam (details below).
2. **Replaced it with a target-aware level method, "xlevel"** (exact level method). It builds on the level bundle method of Lemaréchal, Nemirovskii and Nesterov (1995) and is a different algorithm from Adam, not built on top of it:
   - **Cut model.** Each bound evaluation gives a supergradient, which defines a linear cut. Because g is concave in β, the minimum of the last 10 cuts is an upper model of g.
   - **Target step.** It sets a level slightly above τ and moves from the best point so far to the closest point where the model reaches that level, using an exact projection. There is no learning rate.
   - **Futility certificate.** If the model's maximum is below τ, no β can close the subdomain. It stops immediately and the verifier branches.
3. **Tested both optimizers on thousands of frozen subdomains** taken from real BaB trees, then **end to end in a GPU branch-and-bound verifier**. Both optimizers got identical engineering, branching rule, leaf handling and root bounds (matched to α,β-CROWN's).
4. **Checked our own results:**
   - We used an exact LP to confirm that no futility stop was wrong.
   - We confirmed every counterexample independently with onnxruntime.
   - We found and corrected a timing bug that had made an early result look better than it was.

## Main result (mnist 256x2, 54 instances, 60 s limit each)

| Optimizer | Verified | Counterexamples found | Solved | Total time |
|---|---|---|---|---|
| Adam (NeuralSAT settings) | 40 | 2 | 42 | 748 s |
| Adam (α,β-CROWN settings) | 41 | 1 | 42 | 742 s |
| **xlevel (ours)** | **43** | **11** | **54 / 54** | **105 s** |

- **Coverage and speed:** xlevel solves every instance, in about 7× less total time.
- **Hard instances:** Adam times out after about 3 million subdomains, while xlevel needs a few thousand. For example, on one instance xlevel used 4,938 subdomains.
- **Easy instances:** xlevel is about 10% slower, because each of its iterations costs more.
- **Counterexamples:** all 13 are real. Stock α,β-CROWN's attack misses them.

## Why it works

- **It closes more subdomains per call.** On the same batch of 3,762 subdomains, xlevel closes 30.6% and Adam 7.7%. On frozen subdomains it certifies 98% of the closable ones within 20 evaluations, against Adam's 81%.
- **Adam's fixed learning rate breaks down deep in the tree.** After many splits, the β problem is large and badly scaled, and 20 Adam steps no longer reach the optimum.
  - Subdomains that could be closed get split again, so Adam's tree explodes to millions of subdomains.
  - An exact LP shows that almost all of Adam's unresolved leaves were closable. Adam's failure is in optimization, not in the bound.
- **xlevel adapts its step to the problem.** The cut model and the target set the step size, so no tuning is needed and the step adapts to each subdomain. Its trees stay small enough to finish, including the deepest leaves, which is where the counterexamples were.
- **It doesn't waste work on hopeless subdomains.** The futility certificate stops them early and saves about 9.5× of the bound evaluations.

## Why it does not work (negative results)

### Polyak step size, the original proposal

The update is β ← β + (τ_target − g(β)) / ‖s‖² · s. It aims at the threshold and needs no learning rate, but it failed:

- **With a target of exactly τ = 0, it never certifies.** The step lands on g = 0 and the step size becomes 0. It certified 0 of 103 closable real subdomains.
- **The guarantee is false for any fixed target margin.** If the margin is too large, the iterates oscillate forever. A provable restart version certified only 46%.
- **It is worse than Adam.** It certified 57–63% of closable subdomains, against Adam's 81%. End to end it verified 22/54 instances, the same as Adam, with no speed-up.
- **Why:** g(β) is piecewise linear. Polyak uses only the current cut, so it zigzags between two pieces, alternating between overshooting and taking tiny steps.
- **Lesson:** aiming at the target is right, but a single cut is too short-sighted. Keeping a bundle of cuts and projecting exactly fixes the zigzag (Polyak 63% → xlevel 98%).
  - Approximating the projection (projecting onto the cuts and then clipping β ≥ 0) drops it back to 71%. The exact projection matters.

### Deeper networks (oval21, 3 hidden layers)

- **No gain:** Adam verifies 19/22 instances and xlevel 18/22.
- **Why:** with more than 2 hidden layers, g(β) is no longer concave in β. The cuts are then not true upper bounds, so the model can be wrong, steps can be misdirected, and the futility certificate is no longer guaranteed. The method's advantage depends on concavity.

### Other things that did not work

- **Fewer cuts (3 instead of 10):** it failed on deep subdomains, where too few cuts make a poor model.
- **Other alternatives to Adam:**
  - Smoothing with acceleration was worse than Adam (68% vs 81%).
  - An adaptive "bold driver" learning rate beat Adam modestly (89%) but stayed well behind xlevel (98%).
- **Optimizing α together with β:** only about 1–2% more subdomains closed. The optimizer gap dominates.
- **Early speed-up claim (corrected):** we reported xlevel at 0.82× Adam's time. A bug that slowed Adam more than xlevel caused it. After the fix, xlevel was slower until we made its own computations faster.

## Limitations

- The results come from our own simplified verifier, not α,β-CROWN itself. For example, it does not re-optimize α per subdomain.
- Each configuration was run once, mainly on one network family.

## Next steps

1. Deeper MNIST networks (256x4, 256x6), to test whether the oval21 failure holds generally.
2. Integrate xlevel into α,β-CROWN, to test whether the gain carries over to a full verifier.
3. Extend the method to non-concave bounds, for example with a local concavity check or a fallback to Adam.
