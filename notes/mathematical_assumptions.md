# Mathematical setting, conventions and assumption checks

Reference implementation: `benchmark/betabench/crown.py::backward_bound`, wrapped by
`benchmark/betabench/subdomain.py::CrownBetaProblem`. Everything below refers to that code.

## Setting

- Network: a sequential fully connected ReLU net with hidden layers `i = 0..L-1`. The pre-activation is
  `z_i = W_i h_{i-1} + b_i`, with `h_i = relu(z_i)` and `h_{-1} = x`. A linear spec is merged into the last layer, so the
  output is a scalar margin `m(x)`.
- Input set: a box `X = [x_l, x_u]`. All VNN-COMP mnist_fc properties are boxes.
- Splits: `sgn_j ∈ {+1, -1}` per split neuron. +1 means active (`z_j >= 0`) and -1 means inactive (`z_j <= 0`). The
  subdomain is `F = {x ∈ X : sgn_j z_j(x) >= 0 for all splits j}`.
- Frozen data:
  - intermediate bounds `l_i <= z_i(x) <= u_i`, valid **on F**;
  - lower slopes `alpha ∈ [0,1]` for unstable unsplit neurons.
  - The upper relaxation is `s(z - l)` with `s = u/(u-l)`.
- Lagrangian (our sign convention matches auto_LiRPA, see `notes/code_map_abcrown.md` (d)):
  `m(x) - Σ_j β_j sgn_j z_j(x) <= m(x)` on F, for every `β >= 0`.
- `g(β)` is the CROWN backward relaxation of this Lagrangian minimised over the box. The relaxation side for an
  unstable neuron is chosen by the sign of its propagated coefficient. The feasible set is `B = R_+^{#splits}`.
- **Soundness:** `g(β) <= min_{x∈F} m(x)` for every `β >= 0`, by the standard chain of inequalities. Tested against
  the Gurobi MILP and against samples (`tests/test_objective_soundness.py`).

## Proposition 1 (sufficient condition for concavity)

Let `j*` be the deepest layer that contains a split. The coefficients of layers `>= j*` do not depend on β. For layers
`i < j*`, the coefficients are functions of β, and the relaxation side of unstable unsplit neurons there is chosen by
sign.

**Claim.** `g` is concave on `R^n` if at most one layer `i* < j*` contains unstable unsplit neurons, and every layer below
`i*` contains neither splits nor unstable neurons.

**Proof sketch.** Write `T(v, z) = v^+ α z + v^- s (z - l)`. For `z ∈ [l, u]` we have `α z <= s(z - l)`, so
`T(v, z) = min(vαz, vs(z-l))`, which is concave in v.

Under the hypothesis:
- `z_{i*}` is an affine function of x (the layers below it are exact);
- its bounds hold on all of X;
- the coefficient `v(β)` on `h_{i*}` is affine in β.

So for every fixed x, `ℓ(β, x) = affine(β) + Σ_k T_k(v_k(β), z_{i*,k}(x))` is concave in β, and
`g(β) = min_x ℓ(β, x)` is concave. If no layer `< j*` has unstable unsplit neurons, `ℓ(·, x)` is affine and the claim is
immediate.

- **Consequences.**
  - Every one- and two-hidden-layer network satisfies the condition.
  - This includes mnist_fc `256x2`: all 11,498 frozen subdomains in our suites are concave by construction.
- **Implementation:** `Subdomain.structurally_concave()`.
- **Numerical check:**
  - `scripts/concavity_scan.py`: 0 violations on 176 structurally concave tiny subdomains.
  - `tests/test_supergradients.py` covers the same property.
- **The converse fails, but only rarely in our random tests.**
  - `scripts/nonconcavity_search.py` found midpoint-concavity violations of up to `5.2e-5` (relative to `|g| ~ 1`).
    They appeared only with 4 hidden layers and subdomain-optimized alpha (1/40 nets per setting). The counterexample
    is saved in `results/raw/nonconcave_counterexample.pt`.
  - The upstream auto_LiRPA objective also showed violations at 3-4 hidden layers (`notes/code_map_abcrown.md`,
    concavity section).
  - Without concavity, Polyak / cutting-plane theory does not apply. Our certificates then refuse to use cuts
    (`FutilityMonitor` returns `unknown`).

## Proposition 1' (joint concavity in beta and the top layer's alpha)

- **Setting:** the output row `c^T W_L` fixes the relaxation choice of every top-hidden-layer neuron.
  - Lower line `α_j z_j` if the coefficient is > 0, upper line otherwise.
- **How the alphas enter:** a free top-layer alpha enters the coefficient of `z_top` affinely, exactly like a β of
  a top-layer split.
- **Claim:** Prop. 1 with `j* = L-1` gives joint concavity of `g` in (β, `α_top`).
  - With `j* = L-1`, the condition requires at most one layer `< L-1` to have unstable unsplit neurons.
  - This holds for all 1–2-hidden-layer nets.
- **Code:** `Subdomain.structurally_concave(top_alpha=True)`, `CrownAlphaBetaProblem`.
- **Not concave in all alphas:**
  - `α_i` for `i < L-1` multiplies coefficients that depend on higher alphas (products of alphas).
  - Midpoint violations up to 0.23 relative on mnist 256x2 (`results/tables/alpha_concavity_mnist_256x2.md`).
- **Each lower block is concave on its own.** For fixed higher alphas and β, `g` is concave in `α_i`: for each x
  the bound is affine in `α_i`, then a min over x. So block-coordinate ascent has concave blocks, but no joint
  certificate.
- **LP upper bounds** (`relaxation_lp(free_alpha_layers=...)`):
  - Replacing the alpha line by the triangle lower part (`h >= 0`, `h >= z`) on freed layers bounds `g` over every
    alpha in [0, 1] on those layers (weak duality, any depth).
  - With only the top layer freed and the Prop. 1' condition, the value equals `max g` over the block.
    - This was checked numerically: `tests/test_alpha.py::test_top_lp_is_attained`.
  - With all layers freed, the value is an upper bound only (the problem is non-concave). It is the full-alpha
    futility test: if it is < τ, no (α, β) closes the subdomain.

## Proposition 2 (relaxation LP upper bound; no concavity needed)

Let P be the LP that minimises the output over these constraints:
- `x ∈ X`;
- `z_i = W_i h_{i-1} + b_i`;
- `h = z` (active/split-active), `h = 0` (inactive/split-inactive);
- for unstable unsplit neurons, `h >= αz` and/or `h <= s(z - l)`;
- `sgn_j z_j >= 0`.

For neurons whose coefficient is β-independent, only the side CROWN uses is kept. Then:
- `g(β) <= LP*` for every `β >= 0`. Weak duality: the CROWN derivation uses only P's constraints.
- `LP* = max_β g(β)` under Prop. 1. Minimax holds because the inner set is a polytope and the problem is bilinear.
- The split-constraint duals of the LP give `β*`.
- Code: `oracle.py::relaxation_lp`. Test: `g(β_LP) = LP*` to 1e-6 (`test_lp_exact_when_structurally_concave`).
- LP infeasible ⇒ `g* = +∞`, meaning the subdomain is infeasible under the relaxation. **24% of the mnist BaB
  subdomains are in this class.**

## Proposition 3 (proved level-set region from a Slater point)

For any `x̄ ∈ F`, the CROWN chain evaluated at the true activations of `x̄` gives
`g(β) <= m(x̄) - Σ_j β_j sgn_j z_j(x̄)` for all `β >= 0`. If every slack `w_j = sgn_j z_j(x̄)` is strictly positive, then
`{β >= 0 : g(β) >= τ} ⊆ {β >= 0 : wᵀβ <= m(x̄) - τ}`. This gives a bounded region without any arbitrary cap on β.
- **Concavity:** not required.
- **Validity:** only `x̄ ∈ F`, checked by a forward pass in float64. Found by PGD (`slater_points`).

## Supergradients and autodiff

- `piece="select"` (default) chooses the relaxation side with a *detached* sign mask, and `|A|` uses
  `sign(0) = 0`. Autograd then returns the gradient of one active affine piece. That gradient is a valid supergradient
  whenever g equals the min over pieces, which holds under Prop. 1.
- `piece="clamp"` reproduces auto_LiRPA's `lA.clamp(min=0)*d_l + lA.clamp(max=0)*d_u`. It gives the same value, but
  at an exact tie `v = 0` torch passes gradient through **both** clamps and **adds** the two one-sided slopes.
- `test_autodiff_clamp_supergradient_invalid_at_tie` builds an instance where this sum lies outside the
  superdifferential. The supergradient inequality is then violated by 0.18, while `select` gives 0 violation.
- Ties are measure-zero for generic β. They matter for certificates (cuts) and for structured or initial points.

## Floating point

- All microbenchmarks use float64 on CPU.
- Certification needs `g >= τ + 1e-9`.
- Futility certificates need `U + margin < τ`:
  - margin = 1e-9 abs + 1e-9 rel for closed forms;
  - margin = 1e-7 for the cut LP;
  - margin = 1e-6 for the relaxation LP. These cover HiGHS tolerances; they are **not** rigorously rounded.
- The verifiers run in float32 (and store alpha in float16; see the code maps). Porting needs a float32-aware margin.
