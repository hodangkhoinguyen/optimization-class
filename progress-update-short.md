# Progress Report: Verification-Aware First-Order Optimization for Bound Tightening
**Nguyen Ho**

## Background
A verifier proves a property of a neural network, for example "the predicted digit does not change under small input noise". It splits the input space into many pieces called *subdomains*. For each piece it computes a lower bound g(β) on the network's margin. **If g(β) ≥ 0, the piece is proved safe and done; otherwise it is split again.**

The bound depends on parameters β, and any β ≥ 0 gives a valid bound. Current verifiers pick β by running 20 steps of Adam to make g(β) as large as possible. **Fewer pieces proved safe means more splitting and a slower verifier.**

## Methods compared
All methods only choose β; the bound g(β) and the verifier stay the same. Each method gets the value of g and its gradient (supergradient) at the current β.
- **Adam (baseline):** the current practice. It steps along a running average of past gradients, with a hand-tuned learning rate, and aims to make g as large as possible.
- **(1) Polyak step (proposed):** it steps along the current gradient, with step length (target − g(β)) / ‖gradient‖². The target is slightly above 0. The farther g is from the target, the bigger the step, so no learning rate is needed.
- **(2) Early-stop test (proposed):** not an optimizer but an add-on. Each gradient gives a linear upper bound on g, because g is concave. If these upper bounds prove that g can never reach 0, it stops optimizing so the verifier can split the piece right away.
- **(3) Smoothing + Nesterov acceleration (proposed):** g has kinks, because it is piecewise linear. This method replaces g with a smooth approximation (smoothing parameter μ) and runs Nesterov's accelerated gradient on it. In theory this improves the worst-case rate from 1/√k to 1/k.
- **xlevel (new, added after (1) failed):** like Polyak it aims at the target, but it keeps the last 10 gradients and uses them as a piecewise-linear model of g. Each step jumps to the nearest point where the model reaches the target, with no learning rate. If the model shows 0 is unreachable, it stops; this is test (2) built in.

## Experiment 1: the three proposed methods
**Test.** We used one network, the VNN-COMP MNIST network mnist_fc 256x2 (2 hidden layers of 256 neurons), with 13 of its robustness properties (an image plus a noise radius). Checking each wrong output label separately gives 54 verification problems. We ran the verifier on each and saved the pieces it created: 3,762 pieces. For each piece, an exact LP computes the best bound any β can reach. **103 of the pieces can be proved safe with the right β but are not safe at the start**; they come from 21 of the 54 problems. These are the pieces where the optimizer matters. Of the other pieces:
- 167 are already safe at the start.
- 2,594 can never be proved safe; this is where the early-stop test applies.
- 892 are empty, because their splits contradict each other, so a large enough β proves them safe.
- 6 are unclear.

Each method gets 20 evaluations of g. **We count how many of the 103 pieces it proves safe (reaches g(β) ≥ 0).**

| Method | Pieces proved safe (out of 103) |
|---|---|
| Adam (current practice, NeuralSAT settings) | 83 |
| (1) Polyak step size (proposed) | 65 |
| (3) Smoothing + Nesterov acceleration (proposed) | 70 |
| **xlevel (new)** | **101** |

- **(1) and (3) are worse than Adam.** Polyak zigzags: g is piecewise linear, and one gradient at a time cannot see the kink, so it alternately overshoots and takes tiny steps. Smoothing removes the kinks but also blurs g, and its better rate is only a worst-case guarantee; in practice Adam is already faster.
- **xlevel fixes Polyak's zigzag.** Its 10-gradient model sees the kinks.
- **(2), the early-stop test, helps.** It detects pieces that can *never* reach g ≥ 0, so the verifier splits them immediately instead of wasting 20 steps on them. Added to Adam, it caught 1,594 of 2,594 hopeless pieces (61%) and cut the evaluations spent on them by 40%. It never wrongly stopped a piece that could be proved safe.

## Experiment 2: full verification
**Test.** We used the same network and the same 54 verification problems, and ran the full verifier on each, swapping only the β optimizer, with a 60-second limit per problem. **"Solved" means the problem was either proved true or disproved with a concrete counterexample input.**

| Optimizer | Problems solved (out of 54) | Total time |
|---|---|---|
| Adam (α,β-CROWN settings) | 42 | 742 s |
| **xlevel** | **54** | **105 s** |

- **Why xlevel wins.** On hard problems Adam fails to prove pieces that could be proved, so it keeps splitting and reaches about 3 million pieces before the time limit. xlevel needs a few thousand.
- **Cost.** On easy problems, xlevel is about 10% slower.

## Experiment 3: deeper networks and a safe fallback
xlevel's theory assumes g is concave in β. We proved a condition that guarantees this, and it holds on every piece of the 2-layer network but generally fails on deeper ones. We added a **fallback** that uses xlevel on pieces the condition proves concave and Adam on all others.

| Network (problems) | Adam | xlevel | Fallback |
|---|---|---|---|
| MNIST 256x2 (54) | 42 solved | **54 solved** | = xlevel (every piece passes the condition, so it runs xlevel everywhere; checked on 2 problems) |
| MNIST 256x4 (11) | 11 solved, 60 s, 250,456 pieces | 11 solved, 85 s, **4,056 pieces** | same as Adam (no piece passes the condition) |
| oval21 CIFAR, 3 layers (22) | 18 solved, 298 s | 18 solved, 314 s | 18 solved, 297 s |

- **The fallback is never worse than Adam** and keeps xlevel's full gain on the 2-layer network.
- **On 256x4, xlevel still proves far more pieces per call even without concavity** (about 60× fewer pieces). It is 1.4× slower overall, because these problems are easy (about 5 s each) and each xlevel call costs about 2× an Adam call.
- **On oval21 all methods tie.** An earlier run gave Adam 19; that difference was run-to-run noise.
- **Not informative:** the 8 problems we picked on MNIST 256x6 were all proved at the start without splitting, so they don't compare the optimizers.
- **Takeaway:** the concavity condition is too strict. It is safe, but it switches off xlevel on 256x4, where xlevel still proves far more pieces per call.

## Next steps
1. Put xlevel into α,β-CROWN, the state-of-the-art verifier, to see whether the gain holds there.
2. Test cifar2020.
3. Use a looser concavity test, so the fallback keeps xlevel where it still helps (as on 256x4).
4. Test harder problems on the deeper networks.
5. Repeat runs to measure variance.
