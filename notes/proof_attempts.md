# Proof attempts

Notation and conventions follow `notes/mathematical_assumptions.md`.

## Status table

| # | Statement | Status |
|---|---|---|
| T1 | Projected Polyak with target `t = τ + δ` reaches `g > τ` within `G²‖β₀ − β̂‖²/δ²` iterations | **Proved** under assumptions A1–A4. Bound checked numerically (`test_hitting_time_bound_min_affine`). |
| T1' | Pure target `t = τ = 0` reaches a strictly positive bound in finite time | **False.** A counterexample shows it can land exactly on `g = 0` (`test_pure_target_zero_can_stall_below_zero`). Empirically it never certifies on mnist subdomains (0/103). |
| T1b | Window version: any target `t = τ + δ` with `0 < δ < 2(ĝ − τ)` hits within `G²‖β₀ − β̂‖²/(δ(2(ĝ − τ) − δ))` | **Proved** (A1, A2, A4, any reference point `β̂` with `ĝ = g(β̂) > τ`). **Tight:** δ ≥ 2(g* − τ) can fail forever (`test_target_window_is_tight`). Checked on real subdomains (`scripts/check_claims.py claim1`). |
| T1c | Halving-margin restarts reach `g > τ` in finite time whenever `g* > τ`, with no knowledge of `g*` | **Proved** (A1, A2, A4). Constants are worse than the oracle-target bound (see below), and it is poor in practice (46% vs 63% for fixed δ). |
| T4 | The multi-cut target-level method satisfies the same hitting bound as T1, and an empty level set certifies `g* < t` | **Proved** (A1, A2). Empirically the best method on mnist (98–100% certified, 99.7% futility detection). |
| T5 | Cuts-only projection followed by clipping to B keeps the T1 bound | **Proved** (A1, A2). Empirically much weaker than the exact projection (run 3, F13). |
| T6 | Pair certificate: a convex combination μ of two cuts with `Σ μ_i s_i <= 0` gives `g* <= Σ μ_i a_i` on `B = R_+^n` | **Proved** (A1, A2). It is never below the bundle-LP bound (tested). |
| T2a | Single-cut futility: `U = g_k + sup_B s_kᵀ(β − β_k)`; `U < τ` ⇒ `g* < τ` | **Proved** (concavity + valid supergradient). On `R_+` it is finite iff `s_k <= 0`. |
| T2b | Region-cut futility with Slater region (Prop. 3) | **Proved** (concavity for the cut, none for the region). Empirically sound: 0 false futility. |
| T2c | Relaxation-LP futility (Prop. 2) | **Proved without concavity.** Sound up to LP tolerance (margin 1e-6, not rigorously rounded). |
| T3 | Huber smoothing + accelerated projected gradient gives an `O(1/k)` gap on the original g for one hidden layer | **Proved under assumption A5** (`β*` exists with known `R`). Constants below. Not empirically superior at our budgets. |
| C1 | `g` is concave for ≥ 3 hidden layers | **Contradicted.** Counterexamples exist (ours and upstream), but they are rare and small in random tests. |

## T1. Hitting time of target-aware projected Polyak

**Assumptions.**
- (A1) g is concave on a convex closed set `B ⊆ R^n`, and `Π_B` is the Euclidean projection.
- (A2) `s_k ∈ ∂g(β_k)` (a valid supergradient) and `‖s_k‖ <= G`.
- (A3) There is a `β̂ ∈ B` with `g(β̂) >= τ + δ` for some `δ > 0`.
- (A4) Exact arithmetic, `ε_num = 0`, damping `λ = 1`.

**Iteration.** `β_{k+1} = Π_B(β_k + η_k s_k)` with `η_k = (t − g(β_k))_+ / ‖s_k‖²` and `t = τ + δ`.

**Claim.** The number of iterations k with `g(β_k) < τ` is at most `G² ‖β_0 − β̂‖² / δ²`. In particular, some iterate
with index at most that number has `g >= τ`. Hitting `g > τ` strictly requires `g(β̂) > τ + δ'`; we certify with
`g >= τ + 10⁻⁹`.

**Proof.**
- Take any k with `g_k < t`.
- Projection is nonexpansive and `β̂ ∈ B`, so
  `‖β_{k+1} − β̂‖² <= ‖β_k + η_k s_k − β̂‖² = ‖β_k − β̂‖² + 2η_k s_kᵀ(β_k − β̂) + η_k² ‖s_k‖²`.
- Concavity gives `s_kᵀ(β̂ − β_k) >= g(β̂) − g_k >= t − g_k`, hence
  `‖β_{k+1} − β̂‖² <= ‖β_k − β̂‖² − 2η_k (t − g_k) + η_k² ‖s_k‖² = ‖β_k − β̂‖² − (t − g_k)²/‖s_k‖²`.
- If `g_k < τ`, then `t − g_k > δ`, so each such step decreases `‖β − β̂‖²` by more than `δ²/G²`. Steps with
  `τ <= g_k < t` decrease it too.
- So there are at most `G² ‖β_0 − β̂‖² / δ²` such steps. ∎
- With damping `λ ∈ (0, 2)`, the decrease is `λ(2 − λ)(t − g_k)²/‖s_k‖²`, which gives the bound
  `G²R²/(λ(2 − λ)δ²)`.

**What fails.**
- (i) If `g* < t` (target unreachable), the step never vanishes: `η_k >= (t − g*)/G²`. The iterates do not converge
  and oscillate around the optimal set (seen on toys: best-g gap stays > 0).
- (ii) If `δ = 0` (pure target 0 with `g* > 0`), the decrease is `(−g_k)(2g* − g_k)/G²`. This forces `Σ (−g_k) < ∞`,
  but not a finite crossing.
- (iii) Without concavity (≥ 3 hidden layers), the key inequality can fail.
- (iv) `‖β_0 − β̂‖` can be arbitrarily large on `R_+`. For relaxation-infeasible subdomains (`g* = +∞`), any `δ` works
  but R grows with `δ`.

**Practical choice.** `δ = c · |g(β_0) − τ|` (scale-free). It satisfies A3 only if `g* >= τ + δ`, which is unknown at
run time. That is why `δ` is a hyperparameter of the practical method.

## T1b. Target window (strengthens T1)

**Claim.** Let `β̂ ∈ B` with `ĝ = g(β̂) > τ`, write `Δ̂ = ĝ − τ`, and take `t = τ + δ` with `0 < δ < 2Δ̂`. Then the
number of iterations with `g_k <= τ` is at most `G²‖β_0 − β̂‖² / (δ(2Δ̂ − δ))`.

**Proof.**
- As in T1, but bound `s_kᵀ(β̂ − β_k) >= ĝ − g_k` without assuming `ĝ >= t`. This gives
  `‖β_{k+1} − β̂‖² <= ‖β_k − β̂‖² − (t − g_k)(2ĝ − g_k − t)/‖s_k‖²`.
- If `g_k <= τ`, both factors are at least `δ` and `2Δ̂ − δ`. ∎

**Remarks.**
- At `δ = Δ̂` the bound is `G²R²/Δ̂²`, the classic Polyak bound with known optimum.
- `β̂` need not be a maximiser, so in the numerical check we use the LP dual point and its evaluated value.
- **Tightness:** take `g = m − |β − b|` with `b > m`, start at `β_0 = 0`, and `δ >= 2m`. The iterates alternate between
  `b ± (δ − m)` with `g = 2m − δ <= 0` forever.
- **Corollary:** a positive bound is guaranteed only if the margin is below twice the (unknown) achievable margin.
  This is the precise sense in which "reaches a positive bound whenever one exists" is false for any fixed target.

## T1c. Unknown g*: halving targets with restarts

- **Schedule:** in phase j, run `N_j = N_0 4^j` steps from `β_0` with `δ_j = δ_0 2^{−j}`.
- **When it hits:** phase j hits once `δ_j <= Δ` and `N_j >= G²R²/(δ_j Δ)` (T1b with `δ <= Δ`). That happens by
  `j* = ⌈log₂ max(δ_0/Δ, G²R²/(N_0 δ_0 Δ), 1)⌉`.
- **Total cost:** at most `(16/3) N_0 max(δ_0/Δ, G²R²/(N_0 δ_0 Δ), 1)²` iterations. That is finite whenever `Δ > 0`,
  but quadratically worse than the oracle bound in the second argument.
- **Assumptions:** A1, A2 and A4 on every phase. `R` is the distance from `β_0` to some point with `g >= τ + Δ`.
- **In practice** (mnist, 20 evaluations) it certified 46% of the finite-g* subdomains; restarting from the best
  point gave 57%. Plain δ = 1 gave 63%. The guarantee costs performance.

## T4. Target-level bundle (multi-cut Polyak)

**Update.** `β_{k+1} = Π_{Q_k}(β_k)` with `Q_k = {β ∈ B : g_i + s_iᵀ(β − β_i) >= t, i ∈ bundle}`, where the bundle
always contains the latest cut.

**Claim (a).** If g is concave and some `β̂ ∈ B` has `g(β̂) >= t`, then
`‖β_{k+1} − β̂‖² <= ‖β_k − β̂‖² − ‖β_{k+1} − β_k‖²` and `‖β_{k+1} − β_k‖ >= (t − g_k)/‖s_k‖`.
- **Proof:** every cut over-estimates g, so `β̂ ∈ Q_k`. The first inequality is the projection inequality onto the
  convex set `Q_k`. The second holds because `Q_k` lies inside the latest half-space, whose distance from `β_k` is
  `(t − g_k)/‖s_k‖`.
- **Consequence:** T1's hitting-time bound holds verbatim, and the window version T1b also holds with `β̂ = β*`
  whenever `t <= g*`.

**Claim (b).** If `Q_k = ∅`, the cutting-plane model is below t on B, so `g* < t`.
- The method then computes `U = max_B model` (an LP).
- `U < τ` (with margin) certifies futility.
- Otherwise it lowers the target to `τ + level·(U − τ)`, which stays above τ. This is the classical level-method
  target correction, and plain Polyak lacks it.
- When `t > g*` and the iterates oscillate, cuts accumulate until `Q_k` becomes empty. So the method corrects an
  overshooting target in finitely many cuts if the bundle is not truncated. **Not proved** with our bundle cap m.

**Cost.** One small QP per step (OSQP, about 1 ms at n ≤ 27, m ≤ 10). The LP is solved only when `Q_k` is empty.

## T5. Projection onto the cuts only, then clip

- **Update:** `x = Π_C(β_k)` with `C` the intersection of the cut half-spaces at level t, then `β_{k+1} = Π_B(x)`.
- **Claim:** if `β̂ ∈ B` and `g(β̂) >= t`, then `β̂ ∈ C ∩ B` and
  `‖β_{k+1} − β̂‖ <= ‖x − β̂‖` (Π_B is nonexpansive and fixes β̂).
- Also `‖x − β̂‖² <= ‖β_k − β̂‖² − ‖x − β_k‖²` with `‖x − β_k‖ >= (t − g_k)/‖s_k‖`. So T1 holds. ∎
- **Practice:** the guarantee holds but the steps are much worse than the exact projection onto `C ∩ B`. Many β
  coordinates sit at 0, and clipping after the projection loses the coupling (run 3: 0.71 vs 0.95 on finite g*).

## T6. Pair certificate

- For concave g with valid cuts, `g(β) <= a_i + s_iᵀβ` for every i. So `g(β) <= Σ μ_i a_i + (Σ μ_i s_i)ᵀβ` for
  every convex combination μ.
- If `Σ μ_i s_i <= 0` componentwise and `β >= 0`, then `g(β) <= Σ μ_i a_i`.
- Restricting μ to pairs gives a closed form per pair: an interval of feasible μ and a linear objective. Restricting
  μ can only make the bound weaker than the LP over all μ, which is the dual of the bundle LP.

## T2. Certified futility

- **(a) Single cut.** Concavity gives `g(β) <= g_k + s_kᵀ(β − β_k)`. Over `B = R_+^n`,
  `sup s_kᵀ(β − β_k) = −s_kᵀβ_k` if `s_k <= 0`, and `+∞` otherwise. So `U = g_k − s_kᵀβ_k` when `s_k <= 0`. Then
  `U + margin < τ` ⇒ `g* < τ`.
  - Floating point: g and s are computed in float64; we add `1e-9 (1 + |U|)`.
  - Interpretation: the support function is finite only when every split's Lagrangian slope is non-positive, i.e.
    increasing any β cannot help locally.
- **(b) Region cut.**
  - Prop. 3 gives `L_τ = {g >= τ} ⊆ R_τ = {β >= 0, wᵀβ <= r − τ}` (with `w > 0`).
  - If `max_{R_τ} [g_k + s_kᵀ(β − β_k)] = g_k − s_kᵀβ_k + (r − τ) · max_j (s_j/w_j)^+ < τ`, then no β in `R_τ` reaches τ,
    and outside `R_τ` g is below τ. So `g* < τ`.
  - The number `U_region` is only a bound on g over `R_τ`. The reported certified bound on g* is `max(U_region, τ)`.
    An early version reported `U_region` itself; the tests caught it (`notes/failures_and_counterexamples.md` F3).
- **(c) Bundle.** The same argument applies with `min_i` of several cuts over `R_τ` (an LP).
- **(d) Relaxation LP.** Prop. 2: `g(β) <= LP*` for all β. So `LP* + margin < τ` ⇒ `g* < τ`. No concavity is needed.
- **Semantics.** In every case `g* < τ` only means *this fixed relaxation (alpha and intermediate bounds) cannot
  certify the subdomain*. The verifier must branch. Our mini-BaB does so (`bab.py`); a futile stop never closes a
  domain.

## T3. Smoothing and acceleration (one hidden layer)

**Setting.**
- One hidden layer: `L = 1`, box `X = x_c ± x_r`, frozen α, splits on layer 0.
- Then `g(β) = c + qᵀβ − Σ_i x_{r,i} |a_i + P_iᵀβ|`, where `A_x(β) = a + Pβ` and P has columns `−sgn_j W_0[j, :]`.
- This is exactly the README form with `ε‖·‖₁` replaced by the `x_r`-weighted ℓ1 norm.

**Smoothing.**
- Use the dual representation `|v| = max_{|u| <= 1} uv` with the prox function `u²/2`. This gives Huber:
  `g_μ = c + qᵀβ − Σ x_{r,i} H_μ(a_i + P_iᵀβ)`, with `0 <= g_μ − g <= μ Σ x_{r,i}/2 =: μD`.
- **The error has a fixed sign:** `g_μ` over-estimates g, so `g_μ` must never certify. The tracker only accepts g.
- `∇g_μ` is Lipschitz with `L_μ = max_i x_{r,i} · ‖P‖₂² / μ`. This is implemented as `CrownBetaProblem.smoothness_constant`.

**Assumption.**
- (A5) A maximiser `β* ∈ R_+^n` of g exists, and `R = ‖β_0 − β*‖` is finite. This fails when `g* = +∞` (infeasible
  relaxation).
- Under (A5), `g_μ` has a maximiser `β*_μ`. The rate below bounds the gap against `g_μ(β*)`, which needs only the
  existence of `β*`.

**Rate.**
- Tseng's "similar triangles" accelerated projected gradient with step `1/L_μ` gives
  `g_μ(β*) − g_μ(x_k) <= 2 L_μ R²/(k+1)²`.
- Hence `g* − g(x_k) <= g_μ(β*) − g_μ(x_k) + μD <= 2 max(x_r) ‖P‖² R² / (μ (k+1)²) + μD`.
- Choosing `μ = (2 max(x_r))^{1/2} ‖P‖ R / ((k+1) D^{1/2})` gives
  `g* − g(x_k) <= 2 (2 max(x_r) D)^{1/2} ‖P‖ R / (k+1) = O(1/k)`.
- The constants depend on dimension through `D = Σ_i x_{r,i}` (input dimension × radius) and `‖P‖₂`.
- **Proved under (A5)** for one hidden layer.

**Limits.**
- A threshold-hitting time follows only if `g* > τ` with margin: `k >= C/(g* − τ)`. When `g* = τ`, no finite
  guarantee.
- For two hidden layers, g is still concave (Prop. 1), but the β-dependent relaxation selection adds nonsmooth terms
  `T(v, z)` that we do not smooth. The Huber smoothing of the box term alone does not make g smooth, so T3 does not
  apply; it is used there only as a heuristic.
- Not tested yet: smoothing the selection via `T(v, z) = min_{θ ∈ [0,1]} [θ vαz + (1−θ) vs(z−l)]` with an entropy prox
  on θ. It is the natural next step for two hidden layers.
