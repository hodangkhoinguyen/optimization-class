# Talk guide: target-aware optimization for neural network verification

This folder holds the class presentation for the CS 690 final project.

- `slide.tex`: the whole deck in one file (the GMU theme from the comprehensive-exam deck is copied into it).
- `slide.pdf`: compiled deck, 25 pages = title + 23 numbered slides + thank-you.
- `README.md`: this guide. It assumes you are new to neural network verification and explains everything on
  the slides, especially the optimization part, plus the numbers behind each claim and likely questions.

The full write-up is `../paper/main.tex` (`../paper/main.pdf`). Every number below comes from it or from
`../notes/experiment_log.md`.

---

## 0. Compiling

```bash
cd /storage/nguyenho/optimization/slide
latexmk -pdf slide.tex      # produces slide.pdf
latexmk -c slide.tex        # optional: remove aux files
```

The deck loads images by relative path:

- `../paper/figures/` holds the result plots (`pieces_closed.pdf`, `cactus_mnist256x2.pdf`, `headroom.pdf`,
  `level_sketch.pdf`). They are made by `scripts/make_paper_figures.py`.
- `../../comprehensive_slide/figures/` holds the motivation photos and the GMU logo, shared with your exam deck.

If you copy `slide.tex` somewhere else, copy those images too, or the build fails.

---

## 1. The talk in one paragraph

A verifier proves that a neural network behaves correctly for *every* input in a region. It does this by
cutting the problem into many small **pieces** (branch-and-bound) and computing a lower bound on each piece.
On every piece there is a small optimization problem: choose numbers **β ≥ 0** (Lagrange multipliers) so that
the bound **g(β)** becomes positive, which proves that piece safe. Verifiers solve this problem millions of
times, about 20 steps each, with Adam, which tries to make g as large as possible and ignores that we only need
**g > 0**.

We use that known target:

1. A **Polyak step** aims directly at the target. It provably fails in its naive form, and we prove the correct
   version.
2. **xlevel**, our new method, is a *level bundle method*. It remembers several *cuts* (linear upper bounds on
   g) and jumps to where all of them reach a level just above 0. The same cuts also **certify that a piece is
   hopeless**, so the verifier can stop working on it early.
3. **Results:** xlevel closes many more pieces exactly on networks where Adam is far from the optimum, and ties
   elsewhere. The explanation is Adam's "headroom", not concavity.

---

## 2. Talk plan and timing (25 minutes)

The footer slide number is shown in brackets. The title slide has no number.

| Slides | Part | Time | What to get across |
|---|---|---|---|
| title, [1]–[3] | Motivation | 2 min | DNNs are everywhere and can be fooled (shadow attack); testing samples inputs, verification covers all of them. |
| [4]–[5] | DNN + verification | 2.5 min | Introduce the **running example** network and the property y₁ > y₂. "Proved" means min f > 0. |
| [6]–[7] | Bound propagation | 3 min | Intervals; stable vs unstable neurons; replace the unstable ReLU by a line; the bound is −0.5, so the answer is "unknown". |
| [8]–[10] | Branch-and-bound and pieces | 4 min | BaB in general (branch, bound, repeat; the tree; millions of pieces). Then on the toy: split the unstable neuron. Each case is a piece, and the network is linear on it, **yet neither piece closes**. Reason: the bound looks at the whole box, including inputs outside the piece. |
| [11]–[12] | Lagrange multipliers (β) | 3.5 min | The Lagrangian as a "tilt" of f (raises points outside the piece, lowers points inside), shown on the toy edge x₂ = −1; then the toy computation: β = 1 closes piece A and β = 0.5 closes piece B, so the network is proved. |
| [13]–[14] | The problem | 2 min | Each piece is "find β with g(β) > 0 or show none exists"; Adam's two kinds of waste; then say aloud: we want an optimizer that aims at 0 and can tell when 0 is out of reach. |
| [15] | A cut | 1.5 min | Each try gives a cut (a straight line with the slope found); g is concave, so cuts lie above g and together form a "roof"; the roof shows where to try next and when a piece is hopeless. |
| [16]–[17] | Methods | 3 min | xlevel shown step by step (try 1, try 2, try 3: proved) on a smooth example; the futility certificate (roof peaks below 0, so hopeless). |
| [18]–[23] | Results | 4 min | Same-pieces bar chart; hopeless pieces stopped early (99.7% after 3.1 tries on MNIST 256×2); MNIST 256×2 end to end; all ten networks end to end (table: wins on MNIST 256×2/256×4, ties elsewhere); headroom explains when xlevel helps. |

**If you run long:** skip [18] (Setup; say one sentence instead) and speed through [1]–[3].
**Do not rush [8]–[12]**: everything after depends on the audience understanding pieces and β.

---

## 3. Background, from zero

### 3.1 Neural network and ReLU

A neuron computes **z = wᵀx + b** (a weighted sum plus a bias), then applies **ReLU: h = max(0, z)**.

- If z < 0, the neuron is **inactive** and h = 0.
- If z ≥ 0, the neuron is **active** and h = z.

A network stacks layers of such neurons. The final layer produces one score per class.

### 3.2 Verification

We are given a network, an input region X (for example, all images within a small distance ε of a test image),
and a property (for example, "the class stays the same").

- The property is written as one number **f(x)**, for example f = score(correct class) − score(other class).
- The property holds **iff min over x ∈ X of f(x) > 0**.
- A verifier either *proves* this or finds a *counterexample* x* with f(x*) ≤ 0.

Computing the minimum exactly is NP-hard, because each ReLU has two cases, so there are 2^(#neurons)
combinations. Verifiers therefore compute **lower bounds** instead.

### 3.3 Bound propagation

1. Push the input box through the network to get an interval **[l, u]** for every neuron's z.
2. Each neuron then falls into one of three kinds:
   - **stable inactive** (u ≤ 0): the output is exactly 0;
   - **stable active** (l ≥ 0): the output is exactly z;
   - **unstable** (l < 0 < u): it could be either.
3. Replace each unstable ReLU by a **straight line** that is guaranteed to lie below (or above) it, as the sign
   of its weight requires. The network becomes linear, so its minimum over the box is easy to compute: put each
   input at its worst end.

This gives a **sound** lower bound: if it is > 0, the property is proved. It is fast (one GPU pass) but
**loose**, because the line is wrong for part of [l, u]. If the bound is ≤ 0, the answer is "unknown".
This is CROWN / auto_LiRPA, the engine inside α,β-CROWN.

### 3.4 Branch-and-bound (BaB) and pieces

When the bound is too loose, pick an unstable neuron z_j and **split**:

- **case A:** consider only inputs with z_j(x) ≥ 0. There ReLU(z_j) = z_j exactly.
- **case B:** consider only inputs with z_j(x) ≤ 0. There ReLU(z_j) = 0 exactly.

Every input belongs to A or B, so the network is safe on X iff it is safe on A and safe on B. Each case is a
subset of the inputs, called a **piece** (the paper also says "domain" or "subproblem").

- Bound each piece. If the bound is > 0, the piece is **closed**; otherwise split it again.
- All leaves closed means proved.
- The tree can grow like 2^k. Real verifiers process **millions of pieces** per instance; one of our 600 s runs
  processed 24 million.

### 3.5 What σ_j z_j(x) ≥ 0 means (the question you asked)

A piece is defined by the sign it assumes for each split neuron. To write both cases with one formula, use
σ_j = +1 for the active case and σ_j = −1 for the inactive case:

| case | condition | σ_j | written as |
|---|---|---|---|
| active | z_j(x) ≥ 0 | +1 | σ_j z_j(x) ≥ 0 |
| inactive | z_j(x) ≤ 0 | −1 | σ_j z_j(x) ≥ 0 |

So **F = { x ∈ X : σ_j z_j(x) ≥ 0 for every split neuron j }**. Here σ_j z_j ≥ 0 is just
**shorthand** for both cases: σ_j = +1 gives z_j ≥ 0, and σ_j = −1 gives −z_j ≥ 0, i.e. z_j ≤ 0. It adds no
new condition; it is the piece's own condition written so that every case has the same "≥ 0" form, which lets
one penalty term −β_j σ_j z_j handle active and inactive neurons alike (Section 3.7).

### 3.6 The catch: bound propagation only handles boxes

Bound propagation can only minimize over a **box** (each input between a low and a high value). A piece is not
a box: it is the box cut by the surfaces z_j(x) = 0. These are straight lines in the first hidden layer and
curved surfaces deeper in the network.

If we just bound the piece's formula over the whole box, the minimum can come from an input **outside** the
piece, one that violates the very sign we assumed. That bound is too pessimistic, so a safe piece may not close.

### 3.7 Lagrange multipliers (β), the core idea

Pick any numbers β_j ≥ 0, one per split neuron.

1. **Inside the piece**, σ_j z_j(x) ≥ 0, so β_j σ_j z_j(x) ≥ 0, and therefore
   f(x) ≥ f(x) − Σ_j β_j σ_j z_j(x) for every x in F.
2. **Minimize both sides over the piece:** min_F f ≥ min_F [f − Σ β σ z].
3. **Minimize over the whole box instead.** It is a bigger set, so the minimum can only go down:
   ≥ min_X [f − Σ β σ z].
4. **That is a box problem**, so bound propagation can compute a lower bound on it. Call it **g(β)**.

**Result: min over the piece of f(x) ≥ g(β) for every β ≥ 0.** Every choice of β is sound; a good choice is
tight. (In optimization language: β are Lagrange multipliers for the constraints σ_j z_j ≥ 0, g is the
Lagrangian **dual function**, and step 2's inequality is **weak duality**. This is exactly β-CROWN.)

**Intuition: β is a price.**

- Outside the piece σz < 0, so −βσz > 0: a **penalty** that pushes the fake (outside) minimum up.
- Inside the piece σz ≥ 0, so −βσz ≤ 0: the same term pulls values *down*.
- With β too small, the fake minimum still wins. With β too large, we lose too much inside.
- The best β lies in between. That is why the graph of g(β) rises, peaks, and falls.

---

## 4. The running example (slides [4]–[12])

**Network (2 inputs → 2 hidden ReLUs → 2 outputs):**

```
z1 = x1 + x2 + 1        h1 = ReLU(z1)
z2 = x1 - x2 + 3        h2 = ReLU(z2)
y1 = 1.5*h1 + 2.5
y2 = 0.5*h2
```

**Property:** for all x ∈ [−1, 1]², y₁ > y₂. Margin: **f = y₁ − y₂ = 1.5h₁ − 0.5h₂ + 2.5**.
The true minimum is **0.5**, so the network is safe. (Checked by brute force on a fine grid.)

**Bound propagation (slides [6]–[7]):**

- Intervals: z₁ ∈ [−1, 3] is **unstable**; z₂ ∈ [1, 5] is **stable active**, so h₂ = z₂ exactly.
- h₁ has weight +1.5 in f, so we need a line *below* ReLU: **h₁ ≥ z₁**. Substituting:
  f ≥ 1.5z₁ − 0.5z₂ + 2.5 = x₁ + 2x₂ + 2.5.
- The minimum over the box is at x = (−1, −1): **−0.5**, so the answer is "unknown".
- The other standard line, h₁ ≥ 0, gives f ≥ 2.5 − 0.5z₂ = 1 − 0.5x₁ + 0.5x₂, with minimum **0**. That is not
  > 0 either.

**Branching on z₁ (slide [9]):**

| piece | assumption | network on the piece | bound over the box | closed? |
|---|---|---|---|---|
| A | z₁ ≥ 0 (σ = +1) | f = x₁ + 2x₂ + 2.5 | −0.5 at (−1, −1) | no |
| B | z₁ ≤ 0 (σ = −1) | f = 1 − 0.5x₁ + 0.5x₂ | 0 at (1, −1) | no |

Both pieces are now *exactly linear*, yet neither closes. Each bound comes from an input **outside** its piece:

- piece A's minimizer (−1, −1) has z₁ = −1 < 0;
- piece B's minimizer (1, −1) has z₁ = +1 > 0.

The true minimum on both pieces is 0.5, at (0, −1), which lies on the boundary z₁ = 0.

**With β (slide [12]):**

- **Piece A:** f − βz₁ = (1 − β)x₁ + (2 − β)x₂ + 2.5 − β, so
  **g_A(β) = 2.5 − β − |1 − β| − |2 − β|**.

  | β | 0 | 0.5 | 1 | 1.5 | 2 |
  |---|---|---|---|---|---|
  | g_A(β) | −0.5 | 0 | **0.5** | 0 | −0.5 |

  Its graph rises and falls, peaking at β = 1 with value 0.5 (equal to the true minimum on A). Any β ∈ (0.5, 1.5) closes A.

- **Piece B** (σ = −1, so we *add* βz₁): **g_B(β) = 1 + β − |β − 0.5| − |β + 0.5|**, which peaks at β = 0.5
  with value 0.5. Any β ∈ (0, 1) closes B.

- Both pieces are closed, so **y₁ > y₂ is proved for every input**.

> **Caveat to know (in case an expert asks).** In a network this small, a cleverer line for h₁ (slope 1/3
> instead of the standard 0 or 1; α-CROWN optimizes this slope) already proves the property at the root,
> without splitting. The slides honestly say "both *standard* lines fail". β becomes essential in deeper
> networks, where a split neuron feeds later layers and no single line can express "this neuron is positive".
> The toy is meant to teach the mechanism, not to show that β is strictly needed in one-hidden-layer networks.

---

## 5. The optimization problem we study

For each piece:

> **find β ≥ 0 with g(β) > 0 (close the piece), or decide that max over β ≥ 0 of g(β) ≤ 0
> (hopeless: split further).**

Facts about the real problem:

- There is one β_j per split neuron, so a deep piece has many coordinates (on our sampled MNIST 256×2 pieces: median 7 splits, range 1–27).
- One evaluation of g(β) is one bound-propagation pass on the GPU. It also returns a **supergradient** s, the
  slope of the linear piece of g we are on (computed by autodiff with the relaxation choices held fixed).
- The budget is about **20 evaluations per piece**, and the problem is solved **millions of times**, batched on
  the GPU.
- **We do not need the maximum.** Any β with g(β) > 0 is enough. This is the key difference from ordinary
  optimization.

**Two kinds of waste with Adam (slide [14]):**

1. **A closable piece that is not closed.** Adam stops below 0 after its 20 steps, so the piece is split again
   and its subtree grows exponentially, although a good β existed.
2. **A hopeless piece optimized anyway.** No β can close it, yet Adam spends the full budget on it before the
   verifier splits it.

**Adam** is gradient ascent with an adaptive step size per coordinate (it divides by a running average of past
squared gradients) and momentum. It is a general-purpose method for smooth, noisy problems. Here g is
deterministic, nonsmooth (it has kinks), and we know the target value 0. Adam uses none of that; the target is
only used to stop early once g > 0. The verifiers' presets are: α,β-CROWN uses learning rate 0.03 with
learning-rate decay 0.98 and early stop after 10 non-improving steps; NeuralSAT uses learning rate 0.1.

---

## 6. Optimization primer (slide [15])

### 6.1 Convex and concave

- **Convex function** (∪ shape): the chord between any two points on the graph lies *above* the graph.
  Example: x².
- **Concave function** (∩ shape): every chord lies *below* the graph. Example: −x², or the graph of g_A.
- Maximizing a concave function is the same as minimizing a convex one (flip the sign).
- **Why concave is nice to maximize:** every local maximum is the global maximum, so a method cannot get stuck
  at a wrong peak. Convex optimization theory (rates, certificates, duality) applies.

### 6.2 Nonsmooth functions, supergradients, and cuts

g is **piecewise linear**: it is made of flat linear pieces glued at **kinks**, and at a kink there is no single
slope (derivative).

For a concave function, a **supergradient** at β is any slope s such that the line through (β, g(β)) with slope
s lies **above the whole graph**:

  g(β′) ≤ g(β) + s·(β′ − β) for all β′.

- At a smooth point the only supergradient is the gradient.
- At a kink, any slope between the left and right slopes works.
- The line (in many dimensions, the hyperplane) is called a **cut**: c_k(β) = g(β_k) + s_kᵀ(β − β_k).
  Think of it as a ceiling line, or a note written after each try. It has nothing to do with splitting the inputs
  (that is a ReLU split, done by branch-and-bound); the name comes from "cutting plane" in optimization.
- "Supergradient" is the concave counterpart of "subgradient", which is the term for convex functions.

### 6.3 Why concavity matters for this project

1. **Cuts are upper bounds.** For a concave g, every cut lies above g. So the **minimum of several cuts** is a
   **model** that sits above g everywhere (a "roof" over g).
2. **The model gives a certificate.** The model's maximum U is ≥ the best value any β can reach. If U < 0, no β
   can close the piece, and that is *proved*, not guessed. This is the futility test.
3. **Convergence theorems** for Polyak and level methods assume concavity.

Without concavity a "cut" could cut through g. A futility claim could then be wrong, which would throw away a
piece that some β could have closed. For a verifier that would cost speed only, never soundness (a split piece
is still verified later), but we still only use futility where concavity is proved.

### 6.4 Is g actually concave?

- **Our Proposition 1 (proved):** g is concave if there is at most one layer of relaxed (unstable, unsplit)
  neurons below the deepest split. In particular, g is concave for **every network with ≤ 2 hidden layers**.
  - **Why:** each relaxed ReLU contributes min(two linear functions of β), which is concave. The coefficients
    feeding it are linear in β under the condition, and a minimum of concave functions is concave.
  - **What breaks it in deeper networks:** a relaxation choice at one layer changes which side is chosen at a
    lower layer, so the composition can stop being concave.
- **In practice it is almost always concave.** A random test on 38,722 real pieces found one tiny violation. An
  **adversarial search** (actively maximizing violations) on 13,732 pieces found violations on only 0.33% of
  the pieces outside Proposition 1, all ≤ 1.5×10⁻³ relative, mostly on MNIST 256×6, and **none** on oval21 or
  ReLUSplitter.

---

## 7. Polyak step with a target (not on the slides; background for questions)

**Idea.** If you know the value t you want to reach, take the cut at the current point (your best linear
guess of g) and jump to where that line reaches t:

  β_{k+1} = Proj_{β≥0}( β_k + (t − g(β_k)) / ‖s_k‖² · s_k ).

In 1-D this is just β + (t − g)/s: "how far up I still need to go, divided by the slope". It is classical
(Polyak 1969), and it is used inside branch-and-bound for Lagrangian relaxation in integer programming (Held,
Wolfe and Crowder 1974; Fisher 1981). Its main appeal is that it needs **no learning rate**: the target sets
the step.

**The proposal claimed** that with target t = 0 it reaches g > 0 within a guaranteed number of steps whenever
a positive bound exists. **This is false.** On the toy piece A (g_A peaks at 0.5, slope +1 left of 1 and −1
right of 1), start at β = 0, where g = −0.5:

| target | what happens |
|---|---|
| t = 0 | Jump to β = 0.5, where g = 0 **exactly**. The next step is (0 − 0)/s = 0, so it **stalls forever** at g = 0, never > 0. |
| t = 1 (too high) | Jump to 1.5 (g = 0, slope −1), back to 0.5, to 1.5, ... It **oscillates forever** between two linear pieces. |
| t = 0.25 | Jump to 0.75, where g = 0.25 > 0. **Closed.** |

**Our corrected theorem (window theorem).** Write g* for the best achievable value, Δ = g* − 0, and target
t = δ. If **0 < δ < 2Δ**, the number of steps with g ≤ 0 is at most G²‖β₀ − β̂‖² / (δ(2Δ − δ)), where G bounds
the slope size. For the toy, Δ = 0.5, so δ must lie in (0, 1). The window is **tight**: t = 0 is the stalling
boundary and t = 2Δ is the oscillating one.

- **Proof idea:** each step moves strictly closer to any point β̂ that reaches the target. Squared distance
  cannot go below zero, so the number of steps is bounded.
- **The catch:** g* is unknown, so we cannot pick δ safely.
- **The restart theorem** fixes this by trying δ, δ/2, δ/4, ... with growing step budgets. It always works, but
  it is slower in the worst case.

**Why Polyak is still not good enough in practice:** it remembers only the **newest cut**. On a piecewise-linear
g it zigzags between two linear pieces whose slopes differ (we saw this in traces), wasting the tiny budget.

---

## 8. xlevel, our method (slide [16])

xlevel is a **target-aware level bundle method** (level methods: Lemaréchal, Nemirovskii and Nesterov 1995;
proximal variant: Kiwiel 1995). It keeps Polyak's "aim at a level" idea but fixes its two problems.

### 8.1 Ingredients

1. **Bundle:** keep the last m = 10 cuts.
2. **Model:** M(β) = min over the bundle of c_i(β). Under concavity M ≥ g everywhere: a piecewise-linear roof.
3. **Level t:** start at t = 0 + |g(β₀) − 0| (as far above 0 as the start is below). Aim to reach t, not just 0.
   Aiming strictly above 0 avoids Polyak's stall.
4. **Step = exact projection:** the next β is the point **closest to the best β so far** among all β ≥ 0 where
   **every** cut is ≥ t. This is a small quadratic program (at most 10 linear constraints plus β ≥ 0). We solve
   it exactly by Newton's method on its dual, batched for thousands of pieces on the GPU.
5. **Level correction:** compute U = max of the model (using the newest 3 cuts). If U < t, the level is
   unreachable according to the model, so lower it: t ← 0 + 0.5·U. The model tells us how ambitious to be.
6. **Futility:** if U < 0 (with a small float margin) and Proposition 1 holds, stop: the piece is hopeless.
7. **Stop** as soon as g > 0 (closed), or after 20 evaluations.

### 8.2 The toy walkthrough (not on the slides; use it if asked), with the level deliberately too high (t = 1)

1. β = 0: g = −0.5, slope +1, so the cut is c₀ = β − 0.5. Requiring c₀ ≥ 1 gives β = 1.5.
2. β = 1.5: g = 0, slope −1, so the cut is c₁ = 1.5 − β. The model min(c₀, c₁) peaks at β = 1 with
   U = 0.5 < t = 1, so lower the level to t = 0.25.
3. Requiring c₀ ≥ 0.25 **and** c₁ ≥ 0.25 gives β ∈ [0.75, 1.25]. The point closest to the best so far (1.5) is
   1.25, where g = 0.25 > 0. **Closed in 3 evaluations.**

Polyak with the same t = 1 zigzags forever. xlevel keeps **both** cuts, so it knows the peak lies between
them, and it corrects the level from the model instead of guessing. With the default starting level
t = |g₀| = 0.5, it closes in **one** step: project 0 onto {c₀ ≥ 0.5}, giving β = 1, where g = 0.5.

### 8.3 Theory

**Fejér decrease (our Theorem 4):** if some β̂ has g(β̂) ≥ t, each step satisfies
‖β_{k+1} − β̂‖² ≤ ‖β_k − β̂‖² − ‖β_{k+1} − β_k‖². So it moves closer to every good point, by at least
(t − g_k)/‖s_k‖ per step, and Polyak's step bound carries over.

**Proof idea:** β̂ satisfies every cut ≥ t (cuts lie above g), so β̂ is in the set we project onto; projecting
onto a convex set never moves you away from points inside it.

### 8.4 Design choices that mattered in experiments

- **Exact projection, not "project then clip to β ≥ 0".** The theory covers both, but clipping closed 71% of
  closable pieces versus 95% for the exact version.
- **Project the best point so far, not the latest point** (proximal-level style). With the latest point and only
  3 cuts it failed deep in the tree.
- **Futility only when Proposition 1 holds.** The step itself runs everywhere, because concavity holds in
  practice.
- **Same GPU engineering as Adam:** the same compiled bound computation, float32 for the small solves. The
  comparison is fair.

---

## 9. Certified futility (slide [17]; results on slide [20])

**Theorem:** if g is concave and some set of cuts has max over β ≥ 0 of min_i c_i(β) = U < 0, then no β ≥ 0
gives g(β) ≥ 0. The reason: g ≤ min of cuts ≤ U < 0 everywhere.

- With one cut, U is +∞ unless the slope is ≤ 0 in every coordinate.
- With several cuts, U is a tiny linear program.

**Floating point:** float32 rounding made the computed U fall up to 7.6×10⁻⁷ below the exact value, so we
require U to be below 0 by a relative margin of 10⁻⁶. With that margin the certificate never fired wrongly.

**Effect:**

- Added to Adam, futility stops 61% of hopeless pieces and cuts their cost by 40% (16.6 to 9.9 evaluations).
- Inside xlevel on CORA CIFAR-10, where nearly every piece is hopeless, it stopped 964 of 1,014 sampled pieces
  after 3.8 evaluations, versus Adam's 17.6.
- **Soundness check:** no piece declared futile was ever closed by any Adam variant.

**Toy:** if piece A's graph were 1 lower (peak −0.5), the two cuts c₀ and c₁ would give U = −0.5 < 0 after two
evaluations, so we stop immediately.

---

## 10. The third claim: smoothing + acceleration (not on the slides; README only)

For one hidden layer, g(β) = c + qᵀβ − Σ_i r_i |a_i + P_iᵀβ|. The absolute values make it nonsmooth. Replacing
|·| by a smooth Huber function with parameter μ gives a smooth function that an **accelerated gradient method**
(Nesterov / Tseng) can maximize at an O(1/k) rate instead of the usual nonsmooth O(1/√k).

- **Proved:** yes, the O(1/k) rate holds, and the bound was never violated on 48 test problems.
- **But not practical:** g is polyhedral with sharp maxima, where simple methods already converge fast, and the
  smoothing error eats the gain. This is a negative result.

---

## 11. Results (slides [18]–[23])

### 11.1 Setup

- Our own GPU branch-and-bound verifier (RTX 5090). All optimizers use the same compiled bound computation.
- Ten networks: MNIST fully connected (256×2, 256×4, 256×6), oval21 (base, wide, deep), and VNN-COMP 2026
  CORA (MNIST, CIFAR-10) and ReLUSplitter (2 nets).
- Baselines:
  - Adam with the α,β-CROWN and NeuralSAT presets (20 iterations);
  - **strong Adam** (100 iterations, no early stop), a fairer baseline we added.

### 11.2 Same pieces (slides [19]–[20])

We sampled pieces from real BaB trees and ran every optimizer on **identical** pieces and starting points.

- On the MNIST nets and CORA MNIST, xlevel closes **3–9× more** pieces than Adam. On MNIST 256×4: 6,123 vs 650
  of 10,944; even strong Adam closes only 2,536.
- On oval21 and ReLUSplitter, all methods tie.

### 11.3 End to end (slides [21]–[22]), MNIST 256×2, 54 instances, 60 s each

- xlevel solves **54/54 in 105 s total**.
- Adam with either preset solves **42/54 in about 745 s**.
- Strong Adam solves 52/54 and is **3.3× slower** in total than xlevel.

Other end-to-end results (in the paper; good for questions):

- **MNIST 256×4 (60 s):** xlevel 14, Adam 8, strong Adam 15. xlevel is about 2× faster on the 14 that both
  solve, but misses one instance that strong Adam verifies in 22 s.
- **Other sets:** solved counts tie (oval21, ReLUSplitter, CORA). xlevel is ≤ 1.2× slower than Adam and 1.3–2.6×
  faster than strong Adam.
- **600 s reruns of the hard instances:** strong Adam catches up in solved count, but xlevel is several times
  faster where Adam has headroom (0.27× the time on MNIST 256×2). The hardest instances run out of GPU memory
  or time for every method.

### 11.4 Why it helps where it helps (slide [23])

- **Hypothesis 1, concavity: rejected.** g is almost always concave everywhere, including oval21 where xlevel
  does *not* help.
- **Hypothesis 2, Adam's headroom: supported.** Headroom = how much 100 Adam steps improve the bound over the
  default 20.
  - MNIST nets and CORA MNIST: median headroom 0.03–0.14. Adam is far from the optimum, so xlevel wins big.
  - oval21, ReLUSplitter: headroom ≤ 4×10⁻⁵. Adam is already optimal, nothing is left to gain, and xlevel costs
    about 10–20% extra time.
- **Adam's gap grows deeper in the tree.** More splits mean more β coordinates with very different scales, and
  a single learning rate copes badly. xlevel's projection adapts to the scales automatically.

### 11.5 Negative results (you can get a good grade with these, so mention them)

1. **Polyak with target 0:** it provably stalls.
2. **Smoothing + acceleration:** correct rate, no practical gain.
3. **Running xlevel only where Proposition 1 holds:** identical to Adam on deep nets, because no deep piece
   qualifies.
4. **A per-instance selector** that measures Adam's headroom online and switches to xlevel: it chose correctly,
   but never solved more than xlevel alone and cost 4–23% probe overhead.

---

## 12. Likely questions and short answers

**Q: Why not just shrink the input box to the piece?**
A: A piece is not a box. Its boundary z_j(x) = 0 is a line (first layer) or a curved surface (deeper layers),
and bound propagation only handles boxes. The β terms are how we bring the constraint in.

**Q: Is the result still sound if β is bad?**
A: Yes. Every β ≥ 0 gives a valid lower bound (weak duality). A bad β only makes the bound loose; it never
makes it wrong.

**Q: Why is g concave? Is it always?**
A: For ≤ 2 hidden layers we prove it: it is a minimum of concave pieces. For deeper networks it is not
guaranteed, but our adversarial search found violations on only 0.33% of pieces, all tiny. We use the
hopeless-piece certificate only where it is proved.

**Q: What is a supergradient, and how do you compute it?**
A: It is a slope whose line stays above g, the concave version of a subgradient. We get it by automatic
differentiation of the bound with the relaxation choices held fixed. Differentiating "through" the clamps
naively can return an invalid slope at exact ties; we built an example where it violates the inequality by
0.18.

**Q: Why not just run Adam longer?**
A: That is the "strong Adam" baseline. It closes most of the gap in solved instances, but it is 1.3–3.3× slower
than xlevel, and it still has a learning rate to tune.

**Q: How is xlevel different from Polyak?**
A: Polyak remembers one cut and aims at a fixed target. xlevel remembers ten cuts, aims at a level above the
target, corrects the level using the model, and projects exactly onto where *all* cuts reach the level. That
removes the stall and the zigzag.

**Q: What does the projection cost?**
A: A small QP with at most 10 constraints, solved exactly by a few Newton steps on its dual, batched on the GPU.
It is cheap next to one bound evaluation.

**Q: Where does xlevel not help, and why?**
A: On oval21 and ReLUSplitter, Adam already reaches the optimum in 20 steps (headroom ≤ 4×10⁻⁵). Nothing is
left to gain, and xlevel's more expensive step costs 10–20% time.

**Q: Did you integrate it into α,β-CROWN?**
A: Not yet; that is future work. Everything was evaluated in our own GPU verifier, with identical engineering
for every optimizer. α,β-CROWN also optimizes the relaxation slopes α per piece, which we did not.

**Q: In your toy, couldn't a better line prove it without splitting?**
A: Yes: slope 1/3 for h₁ works. The slides say the *standard* lines fail. The toy shows the mechanism. In deeper
networks, β is what lets a split neuron's sign constraint influence the bound on later layers.

**Q: What is the theoretical guarantee for xlevel?**
A: Fejér decrease: each step gets closer to every β that reaches the level, which gives the same hitting-time
bound as Polyak's step with a good target. We run a stability-center variant (projecting the best point) that
this theorem does not fully cover; that is stated in the paper's limitations.

---

## 13. Glossary

| term | meaning |
|---|---|
| verification | proving a property holds for **all** inputs in a region |
| margin f(x) | one number whose positivity means the property holds (e.g. y₁ − y₂) |
| bound propagation (CROWN) | fast computation of a lower bound on min f by replacing ReLUs with lines |
| stable / unstable neuron | sign of z fixed on the region / sign can change |
| relaxation | replacing ReLU by linear lines that bound it |
| branch-and-bound (BaB) | split unstable neurons into cases, bound each case, repeat |
| piece (domain, subproblem) | set of inputs consistent with all assumed neuron signs |
| σ_j | +1 if the piece assumes neuron j active, −1 if inactive |
| closed piece | its lower bound is > 0, so it is proved safe |
| hopeless piece | no β can make its bound > 0, so it must be split |
| β (Lagrange multipliers) | prices for violating the piece's sign constraints |
| g(β) | the lower bound on the piece for a given β (the Lagrangian dual function) |
| weak duality | g(β) ≤ true minimum for every β ≥ 0 |
| concave / convex | ∩-shaped (chords below) / ∪-shaped (chords above) |
| supergradient | a slope whose line stays above a concave function |
| cut | that line (hyperplane): a "ceiling line" over g(β) built from one try. **Not** a ReLU split: a split divides the inputs into pieces (outer loop); a cut is a note about g(β) for one piece (inner loop). |
| model | minimum of several cuts, an upper roof over g |
| level | the value xlevel aims for, slightly above the target 0 |
| projection | the closest point in a set |
| futility certificate | the model's maximum is < 0, which proves the piece hopeless |
| headroom | how much more Adam would gain with 5× more steps |
| Adam | adaptive gradient method, the default β optimizer in verifiers |

---

## 14. Where things are in the project

| what | where |
|---|---|
| report | `../paper/main.tex`, `../paper/main.pdf`, `../paper/refs.bib` |
| figures | `../paper/figures/` (made by `../scripts/make_paper_figures.py`) |
| xlevel, Adam and selector implementations | `../tool/batched.py` |
| GPU BaB runs | `../scripts/run_gpu_bab.py` |
| concavity probes | `../scripts/concavity_probe.py`, `../scripts/concavity_adversarial.py` |
| every experiment with its numbers | `../notes/experiment_log.md` (E1–E41) |
| result tables | `../results/tables/` |
