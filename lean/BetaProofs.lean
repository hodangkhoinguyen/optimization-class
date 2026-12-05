/-
  Lean 4 / Mathlib cross-check of the claims in paper/main.tex.

  What is formalized (section numbers refer to the paper):
  * §1  running example: intervals, relaxed bounds, true minimum, g_A, g_B, weak duality on piece A.
  * §2  Prop. 1 core: the ReLU relaxation term T is a valid lower bound; each l(., x) is concave
        (affine + sum of minima of two affine functions); a pointwise minimum that is attained is concave.
        The reduction "network with this layer structure -> l has this form" stays informal (paper proof).
  * §4  Lemma (cuts lie above g), Thm 3 (hopeless certificate, bundle and single-cut forms),
        Thm 4 (level step: Fejer decrease and hitting-time count),
        Examples 5/6 (Polyak stall and oscillation), Thm 7 (Polyak target window, step + count),
        restart arithmetic, Thm 8 algebra (Huber sandwich, combination, choice of mu).
  * Not formalized: Tseng's accelerated rate (used as a hypothesis), Lipschitz constant of grad g_mu,
    existence of the metric projection (Mathlib has it; we use its variational characterization).
-/
import Mathlib

open scoped RealInnerProductSpace
open Finset

noncomputable section

namespace BetaProofs

/-! ## §1 Running example -/

def relu (z : ℝ) : ℝ := max z 0

/-- margin f = y1 - y2 = 1.5 h1 - 0.5 h2 + 2.5 -/
def f (x1 x2 : ℝ) : ℝ := 3/2 * relu (x1 + x2 + 1) - 1/2 * relu (x1 - x2 + 3) + 5/2

section toy
variable {x1 x2 : ℝ}

theorem z1_range (h1 : -1 ≤ x1) (h1' : x1 ≤ 1) (h2 : -1 ≤ x2) (h2' : x2 ≤ 1) :
    -1 ≤ x1 + x2 + 1 ∧ x1 + x2 + 1 ≤ 3 := ⟨by linarith, by linarith⟩

theorem z2_range (h1 : -1 ≤ x1) (h1' : x1 ≤ 1) (h2 : -1 ≤ x2) (h2' : x2 ≤ 1) :
    1 ≤ x1 - x2 + 3 ∧ x1 - x2 + 3 ≤ 5 := ⟨by linarith, by linarith⟩

/-- True minimum: f ≥ 0.5 on the box ... -/
theorem toy_min (h1 : -1 ≤ x1) (h1' : x1 ≤ 1) (h2 : -1 ≤ x2) (h2' : x2 ≤ 1) :
    1/2 ≤ f x1 x2 := by
  unfold f relu
  rw [max_eq_left (by linarith : (0:ℝ) ≤ x1 - x2 + 3)]
  rcases le_total 0 (x1 + x2 + 1) with h | h
  · rw [max_eq_left h]; linarith
  · rw [max_eq_right h]; linarith

/-- ... attained at (0, -1). -/
theorem toy_min_attained : f 0 (-1) = 1/2 := by norm_num [f, relu]

/-- Relaxed bound with h1 ≥ z1: f ≥ x1 + 2 x2 + 2.5 ≥ -0.5, attained at (-1,-1), which lies in piece B. -/
theorem relax_lower1 (h1 : -1 ≤ x1) (h1' : x1 ≤ 1) (h2 : -1 ≤ x2) (h2' : x2 ≤ 1) :
    -1/2 ≤ x1 + 2*x2 + 5/2 := by linarith
theorem relax_lower1_attained : (-1:ℝ) + 2*(-1) + 5/2 = -1/2 ∧ (-1:ℝ) + (-1) + 1 < 0 := by norm_num

/-- Relaxed bound with h1 ≥ 0: f ≥ 1 - 0.5 x1 + 0.5 x2 ≥ 0, attained at (1,-1), which lies in piece A. -/
theorem relax_lower2 (h1 : -1 ≤ x1) (h1' : x1 ≤ 1) (h2 : -1 ≤ x2) (h2' : x2 ≤ 1) :
    0 ≤ 1 - 1/2*x1 + 1/2*x2 := by linarith
theorem relax_lower2_attained : (1:ℝ) - 1/2*1 + 1/2*(-1) = 0 ∧ 0 < (1:ℝ) + (-1) + 1 := by norm_num

/-- f is exactly linear on each piece. -/
theorem f_on_A (hA : 0 ≤ x1 + x2 + 1) (hz2 : 0 ≤ x1 - x2 + 3) : f x1 x2 = x1 + 2*x2 + 5/2 := by
  unfold f relu; rw [max_eq_left hA, max_eq_left hz2]; ring
theorem f_on_B (hB : x1 + x2 + 1 ≤ 0) (hz2 : 0 ≤ x1 - x2 + 3) : f x1 x2 = 1 - 1/2*x1 + 1/2*x2 := by
  unfold f relu; rw [max_eq_right hB, max_eq_left hz2]; ring

end toy

/-- min of a*x over x ∈ [-1,1] is -|a|. -/
lemma neg_abs_le_mul (a x : ℝ) (hx1 : -1 ≤ x) (hx2 : x ≤ 1) : -|a| ≤ a * x := by
  rcases le_total 0 a with ha | ha
  · rw [abs_of_nonneg ha]; nlinarith
  · rw [abs_of_nonpos ha]; nlinarith

def gA (β : ℝ) : ℝ := 5/2 - β - |1 - β| - |2 - β|
def gB (β : ℝ) : ℝ := 1 + β - |β - 1/2| - |β + 1/2|

/-- g_A is a lower bound on the Lagrangian over the box ... -/
theorem gA_le_lagrangian (β x1 x2 : ℝ) (h1 : -1 ≤ x1) (h1' : x1 ≤ 1) (h2 : -1 ≤ x2) (h2' : x2 ≤ 1) :
    gA β ≤ (1 - β)*x1 + (2 - β)*x2 + 5/2 - β := by
  unfold gA
  linarith [neg_abs_le_mul (1 - β) x1 h1 h1', neg_abs_le_mul (2 - β) x2 h2 h2']

/-- ... and it is attained, so g_A is exactly the box minimum of the Lagrangian. -/
theorem gA_attained (β : ℝ) : ∃ x1 x2 : ℝ, -1 ≤ x1 ∧ x1 ≤ 1 ∧ -1 ≤ x2 ∧ x2 ≤ 1 ∧
    (1 - β)*x1 + (2 - β)*x2 + 5/2 - β = gA β := by
  unfold gA
  rcases le_total 0 (1 - β) with ha | ha <;> rcases le_total 0 (2 - β) with hb | hb
  · exact ⟨-1, -1, by norm_num, by norm_num, by norm_num, by norm_num,
      by rw [abs_of_nonneg ha, abs_of_nonneg hb]; ring⟩
  · exact ⟨-1, 1, by norm_num, by norm_num, by norm_num, by norm_num,
      by rw [abs_of_nonneg ha, abs_of_nonpos hb]; ring⟩
  · exact ⟨1, -1, by norm_num, by norm_num, by norm_num, by norm_num,
      by rw [abs_of_nonpos ha, abs_of_nonneg hb]; ring⟩
  · exact ⟨1, 1, by norm_num, by norm_num, by norm_num, by norm_num,
      by rw [abs_of_nonpos ha, abs_of_nonpos hb]; ring⟩

/-- Weak duality on piece A: g_A(β) ≤ f(x) for every β ≥ 0 and every x in piece A. -/
theorem weak_duality_A (β x1 x2 : ℝ) (hβ : 0 ≤ β) (h1 : -1 ≤ x1) (h1' : x1 ≤ 1) (h2 : -1 ≤ x2)
    (h2' : x2 ≤ 1) (hA : 0 ≤ x1 + x2 + 1) : gA β ≤ f x1 x2 := by
  rw [f_on_A hA (by linarith)]
  have := gA_le_lagrangian β x1 x2 h1 h1' h2 h2'
  nlinarith [mul_nonneg hβ hA]

theorem gA_one : gA 1 = 1/2 := by norm_num [gA]
theorem gA_zero : gA 0 = -1/2 := by norm_num [gA]

/-- g_A > 0 exactly on (0.5, 1.5). -/
theorem gA_pos_iff (β : ℝ) : 0 < gA β ↔ 1/2 < β ∧ β < 3/2 := by
  unfold gA
  rcases le_total β 1 with h1 | h1
  · rw [abs_of_nonneg (by linarith : (0:ℝ) ≤ 1 - β), abs_of_nonneg (by linarith : (0:ℝ) ≤ 2 - β)]
    constructor
    · intro h; constructor <;> linarith
    · rintro ⟨h3, h4⟩; linarith
  · rw [abs_of_nonpos (by linarith : 1 - β ≤ 0)]
    rcases le_total β 2 with h2 | h2
    · rw [abs_of_nonneg (by linarith : (0:ℝ) ≤ 2 - β)]
      constructor
      · intro h; constructor <;> linarith
      · rintro ⟨h3, h4⟩; linarith
    · rw [abs_of_nonpos (by linarith : 2 - β ≤ 0)]
      constructor
      · intro h; constructor <;> linarith
      · rintro ⟨h3, h4⟩; linarith

theorem gB_half : gB (1/2) = 1/2 := by norm_num [gB]

/-- g_B > 0 on (0, 1). -/
theorem gB_pos (β : ℝ) (h0 : 0 < β) (h1 : β < 1) : 0 < gB β := by
  unfold gB
  rw [abs_of_pos (by linarith : (0:ℝ) < β + 1/2)]
  rcases le_total β (1/2) with h | h
  · rw [abs_of_nonpos (by linarith : β - 1/2 ≤ 0)]; linarith
  · rw [abs_of_nonneg (by linarith : (0:ℝ) ≤ β - 1/2)]; linarith

/-! ## §2 Proposition 1 (concavity) -/

/-- Lower line α z ≤ ReLU(z) for α ∈ [0,1]. -/
lemma relu_ge_alpha (α z : ℝ) (h0 : 0 ≤ α) (h1 : α ≤ 1) : α * z ≤ relu z := by
  unfold relu
  rcases le_total 0 z with hz | hz
  · rw [max_eq_left hz]; nlinarith
  · rw [max_eq_right hz]; nlinarith

/-- Upper chord ReLU(z) ≤ u/(u-l) (z - l) on [l,u] with l < 0 < u. -/
lemma relu_le_chord (l u z : ℝ) (hl : l < 0) (hu : 0 < u) (hzl : l ≤ z) (hzu : z ≤ u) :
    relu z ≤ u / (u - l) * (z - l) := by
  have hul : 0 < u - l := by linarith
  rw [div_mul_eq_mul_div, le_div_iff₀ hul]
  unfold relu
  rcases le_total 0 z with hz | hz
  · rw [max_eq_left hz]
    nlinarith [mul_nonneg (by linarith : (0:ℝ) ≤ -l) (by linarith : (0:ℝ) ≤ u - z)]
  · rw [max_eq_right hz]
    nlinarith [mul_nonneg hu.le (by linarith : (0:ℝ) ≤ z - l)]

/-- The relaxation term T(v,z) = min{v α z, v s (z - l)} of eq. (2). -/
def T (α s l v z : ℝ) : ℝ := min (v * (α * z)) (v * (s * (z - l)))

/-- T is a valid lower bound on v·ReLU(z): the relaxation is sound. -/
theorem T_valid (α l u v z : ℝ) (h0 : 0 ≤ α) (h1 : α ≤ 1) (hl : l < 0) (hu : 0 < u)
    (hzl : l ≤ z) (hzu : z ≤ u) : T α (u / (u - l)) l v z ≤ v * relu z := by
  unfold T
  rcases le_total 0 v with hv | hv
  · exact (min_le_left _ _).trans (mul_le_mul_of_nonneg_left (relu_ge_alpha α z h0 h1) hv)
  · exact (min_le_right _ _).trans
      (mul_le_mul_of_nonpos_left (relu_le_chord l u z hl hu hzl hzu) hv)

section concavity
variable {E : Type*} [AddCommGroup E] [Module ℝ E]

/-- min of two affine functions of β (T with an affine coefficient v(β)). -/
def affMin (p q : E →ₗ[ℝ] ℝ) (c d : ℝ) (β : E) : ℝ := min (p β + c) (q β + d)

theorem concaveOn_affMin (p q : E →ₗ[ℝ] ℝ) (c d : ℝ) :
    ConcaveOn ℝ Set.univ (affMin p q c d) := by
  refine ⟨convex_univ, ?_⟩
  intro x _ y _ a b ha hb hab
  simp only [affMin, smul_eq_mul, map_add, map_smul]
  have hc : a * c + b * c = c := by rw [← add_mul, hab, one_mul]
  have hd : a * d + b * d = d := by rw [← add_mul, hab, one_mul]
  apply le_min
  · nlinarith [mul_le_mul_of_nonneg_left (min_le_left (p x + c) (q x + d)) ha,
               mul_le_mul_of_nonneg_left (min_le_left (p y + c) (q y + d)) hb]
  · nlinarith [mul_le_mul_of_nonneg_left (min_le_right (p x + c) (q x + d)) ha,
               mul_le_mul_of_nonneg_left (min_le_right (p y + c) (q y + d)) hb]

/-- For fixed x, l(β,x) = L β + c0 + Σ_k T(v_k(β), z_k(x)) is concave in β. -/
theorem concaveOn_layer {ι : Type*} (s : Finset ι) (L : E →ₗ[ℝ] ℝ) (c0 : ℝ)
    (p q : ι → E →ₗ[ℝ] ℝ) (c d : ι → ℝ) :
    ConcaveOn ℝ Set.univ (fun β => L β + c0 + ∑ k ∈ s, affMin (p k) (q k) (c k) (d k) β) := by
  refine ⟨convex_univ, ?_⟩
  intro x _ y _ a b ha hb hab
  have hk : ∀ k ∈ s, a • affMin (p k) (q k) (c k) (d k) x + b • affMin (p k) (q k) (c k) (d k) y
      ≤ affMin (p k) (q k) (c k) (d k) (a • x + b • y) := fun k _ =>
    (concaveOn_affMin (p k) (q k) (c k) (d k)).2 (Set.mem_univ _) (Set.mem_univ _) ha hb hab
  have hs := Finset.sum_le_sum hk
  rw [Finset.sum_add_distrib, ← Finset.smul_sum, ← Finset.smul_sum] at hs
  simp only [smul_eq_mul] at hs ⊢
  simp only [map_add, map_smul, smul_eq_mul]
  have hc : a * c0 + b * c0 = c0 := by rw [← add_mul, hab, one_mul]
  nlinarith [hs, hc]

/-- A pointwise minimum of concave functions that is attained is concave:
    g(β) = min_x l(β,x) with each l(., x) concave ⇒ g concave. -/
theorem concave_of_min_attained {X : Type*} (ℓ : E → X → ℝ) (g : E → ℝ)
    (hconc : ∀ x, ConcaveOn ℝ Set.univ (fun β => ℓ β x))
    (hle : ∀ β x, g β ≤ ℓ β x) (hatt : ∀ β, ∃ x, g β = ℓ β x) :
    ConcaveOn ℝ Set.univ g := by
  refine ⟨convex_univ, ?_⟩
  intro β _ β' _ a b ha hb hab
  obtain ⟨x, hx⟩ := hatt (a • β + b • β')
  have h := (hconc x).2 (Set.mem_univ β) (Set.mem_univ β') ha hb hab
  simp only [smul_eq_mul] at h ⊢
  rw [hx]
  nlinarith [mul_le_mul_of_nonneg_left (hle β x) ha, mul_le_mul_of_nonneg_left (hle β' x) hb]

end concavity

/-! ## §4 Proofs -/

/-! ### Cuts and the hopeless certificate (Lemma 2, Theorem 3) -/

/-- Theorem 3 (bundle form): if every cut lies above g on B and at every β some cut is ≤ U
    (i.e. the roof min_i c_i is ≤ U), then g ≤ U on B. -/
theorem roof_bound {X ι : Type*} (g : X → ℝ) (B : Set X) (c : ι → X → ℝ) (I : Set ι)
    (hcut : ∀ i ∈ I, ∀ β ∈ B, g β ≤ c i β) (U : ℝ)
    (hU : ∀ β ∈ B, ∃ i ∈ I, c i β ≤ U) : ∀ β ∈ B, g β ≤ U := by
  intro β hβ
  obtain ⟨i, hi, hci⟩ := hU β hβ
  exact (hcut i hi β hβ).trans hci

theorem hopeless {X ι : Type*} (g : X → ℝ) (B : Set X) (c : ι → X → ℝ) (I : Set ι)
    (hcut : ∀ i ∈ I, ∀ β ∈ B, g β ≤ c i β) (U : ℝ)
    (hU : ∀ β ∈ B, ∃ i ∈ I, c i β ≤ U) (hneg : U < 0) : ∀ β ∈ B, g β < 0 :=
  fun β hβ => (roof_bound g B c I hcut U hU β hβ).trans_lt hneg

/-- Theorem 3 (single cut): with s ≤ 0, the cut's maximum over β ≥ 0 is g_k - s·β_k,
    attained at β = 0. -/
theorem single_cut_peak {n : ℕ} (gk : ℝ) (s βk β : Fin n → ℝ) (hs : ∀ i, s i ≤ 0)
    (hβ : ∀ i, 0 ≤ β i) : gk + ∑ i, s i * (β i - βk i) ≤ gk - ∑ i, s i * βk i := by
  have h : ∑ i, s i * β i ≤ 0 := Finset.sum_nonpos (fun i _ => by nlinarith [hs i, hβ i])
  have e : ∑ i, s i * (β i - βk i) = ∑ i, s i * β i - ∑ i, s i * βk i := by
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl (fun i _ => by ring)
  linarith

theorem single_cut_peak_attained {n : ℕ} (gk : ℝ) (s βk : Fin n → ℝ) :
    gk + ∑ i, s i * ((0 : Fin n → ℝ) i - βk i) = gk - ∑ i, s i * βk i := by
  simp [Finset.sum_neg_distrib, sub_eq_add_neg]

section hilbert
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- If c_i(β̂) ≥ g(β̂) ≥ t for all cuts, then β̂ lies in Q = {c_i ≥ t}: used in Theorems 4 and 7. -/
theorem bh_mem_Q {ι : Type*} (g : E → ℝ) (gi : ι → ℝ) (si βi : ι → E) (bh : E) (t : ℝ)
    (hsup : ∀ i, g bh ≤ gi i + ⟪si i, bh - βi i⟫_ℝ) (ht : t ≤ g bh) :
    ∀ i, t ≤ gi i + ⟪si i, bh - βi i⟫_ℝ := fun i => ht.trans (hsup i)

/-! ### Counting lemma -/

/-- If d ≥ 0 decreases by ε at each of the first n steps, then n ε ≤ d 0. -/
theorem count_bound (d : ℕ → ℝ) (ε : ℝ) (n : ℕ) (hd : ∀ k, 0 ≤ d k)
    (hstep : ∀ k < n, d (k+1) ≤ d k - ε) : (n:ℝ) * ε ≤ d 0 := by
  have key : ∀ k, k ≤ n → d k ≤ d 0 - k * ε := by
    intro k
    induction k with
    | zero => intro _; simp
    | succ k ih =>
      intro hk
      have h1 := hstep k (by omega)
      have h2 := ih (by omega)
      push_cast
      linarith
  have := key n le_rfl
  have := hd n
  linarith

/-! ### Theorem 4: the level step -/

/-- Fejér decrease from the projection's variational inequality ⟨β_k - β_{k+1}, β̂ - β_{k+1}⟩ ≤ 0
    (Mathlib: `norm_eq_iInf_iff_real_inner_le_zero` characterizes the projection this way). -/
theorem fejer {βk βn bh : E} (h : ⟪βk - βn, bh - βn⟫_ℝ ≤ 0) :
    ‖βn - bh‖ ^ 2 ≤ ‖βk - bh‖ ^ 2 - ‖βn - βk‖ ^ 2 := by
  have e : βk - bh = (βk - βn) + (βn - bh) := by abel
  have h2 : ⟪βk - βn, βn - bh⟫_ℝ = -⟪βk - βn, bh - βn⟫_ℝ := by
    rw [← inner_neg_right, neg_sub]
  have h3 : ‖βn - βk‖ = ‖βk - βn‖ := norm_sub_rev _ _
  rw [e, norm_add_sq_real, h2, h3]
  linarith

/-- Theorem 4: at most G²‖β₀ - β̂‖²/t² level steps have g_k ≤ 0. -/
theorem level_hitting (β : ℕ → E) (g : ℕ → ℝ) (s : ℕ → E) (bh : E) (t G : ℝ) (n : ℕ)
    (ht : 0 < t) (hs : ∀ k, ‖s k‖ ≤ G)
    (hproj : ∀ k < n, ⟪β k - β (k+1), bh - β (k+1)⟫_ℝ ≤ 0)      -- β̂ ∈ Q_k, β_{k+1} = Π_{Q_k} β_k
    (hcut : ∀ k < n, t ≤ g k + ⟪s k, β (k+1) - β k⟫_ℝ)          -- β_{k+1} ∈ Q_k ⊆ {c_k ≥ t}
    (hbad : ∀ k < n, g k ≤ 0) :
    (n:ℝ) * t^2 ≤ G^2 * ‖β 0 - bh‖^2 := by
  refine count_bound (fun k => G^2 * ‖β k - bh‖^2) (t^2) n (fun k => by positivity) ?_
  intro k hk
  show G^2 * ‖β (k+1) - bh‖^2 ≤ G^2 * ‖β k - bh‖^2 - t^2
  have hF := fejer (hproj k hk)
  have h1 : t ≤ ⟪s k, β (k+1) - β k⟫_ℝ := by linarith [hcut k hk, hbad k hk]
  have h2 : ⟪s k, β (k+1) - β k⟫_ℝ ≤ G * ‖β (k+1) - β k‖ :=
    (real_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_right (hs k) (norm_nonneg _))
  have h12 : t ≤ G * ‖β (k+1) - β k‖ := h1.trans h2
  have h3 : t^2 ≤ G^2 * ‖β (k+1) - β k‖^2 := by
    nlinarith [mul_le_mul h12 h12 ht.le (by linarith)]
  nlinarith [mul_le_mul_of_nonneg_left hF (sq_nonneg G)]

/-! ### Theorem 7: Polyak step inside the target window -/

/-- One Polyak step with target t = δ ∈ (0, 2Δ), Δ = g(β̂), at an iterate with g_k ≤ 0:
    G²‖β_{k+1} - β̂‖² ≤ G²‖β_k - β̂‖² - δ(2Δ - δ). The step size η satisfies η‖s‖² = δ - g_k,
    and P (projection onto B ∋ β̂) is nonexpansive: ‖β_{k+1} - β̂‖ ≤ ‖β_k + η s - β̂‖. -/
theorem polyak_step (βk βn s bh : E) (gk Δ δ G η : ℝ)
    (hδ : 0 < δ) (hδΔ : δ < 2*Δ) (hG : ‖s‖ ≤ G)
    (hsup : Δ ≤ gk + ⟪s, bh - βk⟫_ℝ) (hbad : gk ≤ 0)
    (hη : η * ‖s‖^2 = δ - gk)
    (hP : ‖βn - bh‖ ≤ ‖βk + η • s - bh‖) :
    G^2 * ‖βn - bh‖^2 ≤ G^2 * ‖βk - bh‖^2 - δ * (2*Δ - δ) := by
  have hs2pos : 0 < ‖s‖^2 := by
    rcases (sq_nonneg ‖s‖).lt_or_eq with h | h
    · exact h
    · exfalso; rw [← h, mul_zero] at hη; linarith
  have hηpos : 0 < η := by nlinarith
  have e1 : βk + η • s - bh = (βk - bh) + η • s := by abel
  have e2 : ⟪βk - bh, η • s⟫_ℝ = -η * ⟪s, bh - βk⟫_ℝ := by
    have : βk - bh = -(bh - βk) := (neg_sub bh βk).symm
    rw [this, inner_neg_left, real_inner_smul_right, real_inner_comm]; ring
  have e3 : ‖η • s‖^2 = η^2 * ‖s‖^2 := by
    rw [norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
  have hy : ‖βk + η • s - bh‖^2 = ‖βk - bh‖^2 + 2 * (-η * ⟪s, bh - βk⟫_ℝ) + η^2 * ‖s‖^2 := by
    rw [e1, norm_add_sq_real, e2, e3]
  have hI : Δ - gk ≤ ⟪s, bh - βk⟫_ℝ := by linarith
  have hy2 : ‖βk + η • s - bh‖^2 ≤ ‖βk - bh‖^2 - η * (2*Δ - gk - δ) := by
    rw [hy]
    have h4 : η^2 * ‖s‖^2 = η * (δ - gk) := by rw [← hη]; ring
    rw [h4]
    nlinarith [mul_le_mul_of_nonneg_left hI hηpos.le]
  have hn2 : ‖βn - bh‖^2 ≤ ‖βk + η • s - bh‖^2 := by
    nlinarith [norm_nonneg (βn - bh), norm_nonneg (βk + η • s - bh)]
  have hsG : ‖s‖^2 ≤ G^2 := by nlinarith [norm_nonneg s]
  have hA : δ ≤ G^2 * η := by nlinarith [mul_le_mul_of_nonneg_left hsG hηpos.le]
  have hprod : δ * (2*Δ - δ) ≤ (G^2 * η) * (2*Δ - gk - δ) :=
    mul_le_mul hA (by linarith) (by linarith) (by linarith)
  nlinarith [mul_le_mul_of_nonneg_left hn2 (sq_nonneg G),
             mul_le_mul_of_nonneg_left hy2 (sq_nonneg G)]

/-- Theorem 7: at most N(δ) = G²‖β₀ - β̂‖²/(δ(2Δ - δ)) Polyak iterations have g_k ≤ 0. -/
theorem polyak_window (β : ℕ → E) (g η : ℕ → ℝ) (s : ℕ → E) (bh : E) (Δ δ G : ℝ) (n : ℕ)
    (hδ : 0 < δ) (hδΔ : δ < 2*Δ) (hG : ∀ k, ‖s k‖ ≤ G)
    (hsup : ∀ k, Δ ≤ g k + ⟪s k, bh - β k⟫_ℝ)
    (hη : ∀ k, η k * ‖s k‖^2 = δ - g k)
    (hP : ∀ k, ‖β (k+1) - bh‖ ≤ ‖β k + η k • s k - bh‖)
    (hbad : ∀ k < n, g k ≤ 0) :
    (n:ℝ) * (δ * (2*Δ - δ)) ≤ G^2 * ‖β 0 - bh‖^2 :=
  count_bound (fun k => G^2 * ‖β k - bh‖^2) _ n (fun k => by positivity)
    (fun k hk => polyak_step (β k) (β (k+1)) (s k) bh (g k) Δ δ G (η k) hδ hδΔ (hG k)
      (hsup k) (hbad k hk) (hη k) (hP k))

/-- N(δ) ≤ G²R²/(δΔ) once δ ≤ Δ (used for the restart phases). -/
theorem window_vs_simple (Δ δ : ℝ) (hδ : 0 < δ) (hδΔ : δ ≤ Δ) :
    δ * Δ ≤ δ * (2*Δ - δ) := by nlinarith

end hilbert

/-! ### Examples 5 and 6 (1-D Polyak) -/

/-- Projected Polyak step on ℝ₊ with target t and slope function sl. -/
def polyakStep (g sl : ℝ → ℝ) (t β : ℝ) : ℝ := max 0 (β + max (t - g β) 0 / (sl β)^2 * sl β)

/-- Example 5: g(β) = 1 - |β - 2| (written with max), slope 1 left of 2, target 0. -/
def gStall (β : ℝ) : ℝ := 1 - max (β - 2) (2 - β)
def slStall (β : ℝ) : ℝ := if β < 2 then 1 else -1

theorem stall_first : polyakStep gStall slStall 0 0 = 1 := by
  norm_num [polyakStep, gStall, slStall]
theorem stall_fixed : polyakStep gStall slStall 0 1 = 1 := by
  norm_num [polyakStep, gStall, slStall]
theorem stall_value : gStall 1 = 0 ∧ gStall 2 = 1 := by norm_num [gStall]

/-- The iterates stay at 1 forever, where g = 0 is never > 0, although max g = 1. -/
theorem stall_forever : ∀ k : ℕ, (polyakStep gStall slStall 0)^[k+1] 0 = 1 := by
  intro k
  induction k with
  | zero => simpa using stall_first
  | succ k ih => rw [Function.iterate_succ_apply', ih, stall_fixed]

/-- slStall is a valid supergradient of gStall. -/
theorem stall_supergrad (β β' : ℝ) : gStall β' ≤ gStall β + slStall β * (β' - β) := by
  unfold gStall slStall
  split_ifs with h
  · rw [max_eq_right (by linarith : β - 2 ≤ 2 - β)]
    have := le_max_left (β' - 2) (2 - β'); linarith
  · rw [max_eq_left (by linarith : 2 - β ≤ β - 2)]
    have := le_max_right (β' - 2) (2 - β'); linarith

section oscillate
variable (μ b δ : ℝ)

def gOsc (β : ℝ) : ℝ := μ - |β - b|
def slOsc (β : ℝ) : ℝ := if β < b then 1 else -1

/-- Example 6: from b - (δ - μ) the step lands at b + (δ - μ) ... -/
theorem osc_up (hμ : 0 < μ) (hδ : 2*μ ≤ δ) (hb : δ - μ ≤ b) :
    polyakStep (gOsc μ b) (slOsc b) δ (b - (δ - μ)) = b + (δ - μ) := by
  have hpos : 0 < δ - μ := by linarith
  have hlt : b - (δ - μ) < b := by linarith
  simp only [polyakStep, gOsc, slOsc, if_pos hlt]
  have habs : |b - (δ - μ) - b| = δ - μ := by
    rw [show b - (δ - μ) - b = -(δ - μ) by ring, abs_neg, abs_of_pos hpos]
  rw [habs, max_eq_left (by linarith : (0:ℝ) ≤ δ - (μ - (δ - μ)))]
  rw [show b - (δ - μ) + (δ - (μ - (δ - μ))) / (1:ℝ)^2 * 1 = b + (δ - μ) by ring]
  exact max_eq_right (by linarith)

/-- ... and from b + (δ - μ) it lands back at b - (δ - μ). -/
theorem osc_down (hμ : 0 < μ) (hδ : 2*μ ≤ δ) (hb : δ - μ ≤ b) :
    polyakStep (gOsc μ b) (slOsc b) δ (b + (δ - μ)) = b - (δ - μ) := by
  have hpos : 0 < δ - μ := by linarith
  have hnlt : ¬ (b + (δ - μ) < b) := by linarith
  simp only [polyakStep, gOsc, slOsc, if_neg hnlt]
  have habs : |b + (δ - μ) - b| = δ - μ := by
    rw [show b + (δ - μ) - b = δ - μ by ring, abs_of_pos hpos]
  rw [habs, max_eq_left (by linarith : (0:ℝ) ≤ δ - (μ - (δ - μ)))]
  rw [show b + (δ - μ) + (δ - (μ - (δ - μ))) / (-1:ℝ)^2 * -1 = b - (δ - μ) by ring]
  exact max_eq_right (by linarith)

/-- At both points g = 2μ - δ ≤ 0, so the method never certifies, although g(b) = μ > 0. -/
theorem osc_values (hδ : 2*μ ≤ δ) (hμ : 0 < μ) :
    gOsc μ b (b - (δ - μ)) ≤ 0 ∧ gOsc μ b (b + (δ - μ)) ≤ 0 ∧ gOsc μ b b = μ := by
  have hpos : 0 < δ - μ := by linarith
  refine ⟨?_, ?_, ?_⟩
  · unfold gOsc
    rw [show b - (δ - μ) - b = -(δ - μ) by ring, abs_neg, abs_of_pos hpos]; linarith
  · unfold gOsc
    rw [show b + (δ - μ) - b = δ - μ by ring, abs_of_pos hpos]; linarith
  · simp [gOsc]

/-- slOsc is a valid supergradient of gOsc. -/
theorem osc_supergrad (β β' : ℝ) : gOsc μ b β' ≤ gOsc μ b β + slOsc b β * (β' - β) := by
  unfold gOsc slOsc
  split_ifs with h
  · rw [abs_of_neg (by linarith : β - b < 0)]
    have := neg_abs_le (β' - b); linarith
  · rw [abs_of_nonneg (by linarith : 0 ≤ β - b)]
    have := neg_abs_le (β' - b)
    have := le_abs_self (β' - b)
    linarith

/-- The roof of the two cuts peaks at μ < t = δ, so xlevel would lower its target. -/
theorem osc_roof (β : ℝ) :
    min ((2*μ - δ) + 1 * (β - (b - (δ - μ)))) ((2*μ - δ) + (-1) * (β - (b + (δ - μ)))) ≤ μ := by
  rcases le_total β b with h | h
  · exact (min_le_left _ _).trans (by linarith)
  · exact (min_le_right _ _).trans (by linarith)

end oscillate

/-! ### Restarts (corollary of Theorem 7) -/

theorem geom_sum (J : ℕ) : ∑ j ∈ range (J+1), (4:ℝ)^j = (4^(J+1) - 1) / 3 := by
  induction J with
  | zero => norm_num
  | succ n ih => rw [Finset.sum_range_succ, ih]; ring

/-- Total budget of the phases 0..J is at most (16/3) N₀ M² when 2^J ≤ 2M. -/
theorem restart_total (N0 M : ℝ) (hN0 : 0 ≤ N0) (J : ℕ) (hM : 0 ≤ M) (hJ : (2:ℝ)^J ≤ 2*M) :
    ∑ j ∈ range (J+1), N0 * 4^j ≤ 16/3 * N0 * M^2 := by
  rw [← Finset.mul_sum, geom_sum]
  have h4 : (4:ℝ)^J = ((2:ℝ)^J)^2 := by
    rw [← pow_mul, mul_comm J 2, pow_mul]; norm_num
  have h2 : ((2:ℝ)^J)^2 ≤ (2*M)^2 := by
    have : (0:ℝ) ≤ 2^J := by positivity
    nlinarith
  have : (4:ℝ)^(J+1) = 4 * 4^J := by ring
  rw [this]
  nlinarith

/-- In phase j with 2^j ≥ M: δ_j = δ₀/2^j ≤ Δ and N_j δ_j Δ = N₀ 2^j δ₀ Δ ≥ G²R². -/
theorem phase_ok (δ0 Δ N0 GR2 M : ℝ) (j : ℕ) (hΔ : 0 < Δ) (hN0 : 0 < N0) (hδ0 : 0 < δ0)
    (hM1 : δ0 ≤ M * Δ) (hM2 : GR2 ≤ M * (N0 * δ0 * Δ)) (hj : M ≤ (2:ℝ)^j) :
    δ0 ≤ 2^j * Δ ∧ GR2 ≤ N0 * 2^j * δ0 * Δ := by
  constructor
  · nlinarith [mul_le_mul_of_nonneg_right hj hΔ.le]
  · have hp : 0 ≤ N0 * δ0 * Δ := by positivity
    nlinarith [mul_le_mul_of_nonneg_right hj hp]

/-! ### Theorem 8 (smoothing) — algebraic part -/

/-- Huber function H_μ(v) = max_{|u|≤1} (u v - μ u²/2), written in closed form. -/
def huber (μ v : ℝ) : ℝ := if |v| ≤ μ then v^2 / (2*μ) else |v| - μ/2

/-- |v| - μ/2 ≤ H_μ(v) ≤ |v|, i.e. 0 ≤ |v| - H_μ(v) ≤ μ/2. -/
theorem huber_sandwich (μ v : ℝ) (hμ : 0 < μ) :
    0 ≤ |v| - huber μ v ∧ |v| - huber μ v ≤ μ/2 := by
  unfold huber
  have hv2 : v^2 = |v|^2 := (sq_abs v).symm
  have ha := abs_nonneg v
  split_ifs with h
  · rw [hv2]
    have h2μ : 0 < 2*μ := by linarith
    constructor
    · rw [sub_nonneg, div_le_iff₀ h2μ]; nlinarith
    · rw [sub_le_iff_le_add, ← sub_le_iff_le_add', le_div_iff₀ h2μ]
      nlinarith [sq_nonneg (μ - |v|)]
  · constructor <;> linarith

/-- Summing over the input coordinates: 0 ≤ g_μ - g ≤ μ D with D = Σ r_i / 2. -/
theorem smooth_gap {ι : Type*} (s : Finset ι) (r v : ι → ℝ) (μ : ℝ) (hμ : 0 < μ)
    (hr : ∀ i, 0 ≤ r i) :
    0 ≤ ∑ i ∈ s, r i * (|v i| - huber μ (v i)) ∧
    ∑ i ∈ s, r i * (|v i| - huber μ (v i)) ≤ μ * ((∑ i ∈ s, r i) / 2) := by
  constructor
  · exact Finset.sum_nonneg (fun i _ => mul_nonneg (hr i) (huber_sandwich μ (v i) hμ).1)
  · have : ∀ i ∈ s, r i * (|v i| - huber μ (v i)) ≤ r i * (μ/2) :=
      fun i _ => mul_le_mul_of_nonneg_left (huber_sandwich μ (v i) hμ).2 (hr i)
    calc ∑ i ∈ s, r i * (|v i| - huber μ (v i)) ≤ ∑ i ∈ s, r i * (μ/2) := Finset.sum_le_sum this
      _ = μ * ((∑ i ∈ s, r i) / 2) := by rw [← Finset.sum_mul]; ring

/-- Combination step: g ≤ g_μ ≤ g + μD and Tseng's rate g_μ(β*) - g_μ(x_k) ≤ A/μ
    (A = 2 max r_i ‖P‖² R²/(k+1)², taken as a hypothesis) give g* - g(x_k) ≤ A/μ + μD. -/
theorem smoothing_bound {X : Type*} (g gμ : X → ℝ) (μ D A : ℝ) (βs x : X)
    (hle : ∀ β, g β ≤ gμ β) (hge : ∀ β, gμ β ≤ g β + μ * D)
    (htseng : gμ βs - gμ x ≤ A / μ) :
    g βs - g x ≤ A / μ + μ * D := by
  linarith [hle βs, hge x]

/-- With μ² D = A the bound A/μ + μD equals 2 μ D (the minimum over μ). -/
theorem smoothing_opt (μ D A : ℝ) (hμ : 0 < μ) (hA : μ^2 * D = A) :
    A / μ + μ * D = 2 * (μ * D) := by
  rw [← hA]; field_simp; ring

/-- AM-GM: A/μ + μD ≥ 2√(AD)-type optimality: for every μ' > 0, the chosen μ is no worse. -/
theorem smoothing_opt_min (μ μ' D A : ℝ) (hμ : 0 < μ) (hμ' : 0 < μ') (hD : 0 ≤ D)
    (hA : μ^2 * D = A) : A / μ + μ * D ≤ A / μ' + μ' * D := by
  rw [← hA]
  rw [div_add' _ _ _ hμ.ne', div_add' _ _ _ hμ'.ne', div_le_div_iff₀ hμ hμ']
  nlinarith [mul_nonneg hD (sq_nonneg (μ - μ')), mul_nonneg (mul_nonneg hD hμ.le) (sq_nonneg (μ - μ')),
             mul_nonneg (mul_nonneg hD hμ'.le) (sq_nonneg (μ - μ'))]

/-- The paper's μ = √(2m)‖P‖R/((k+1)√D) satisfies μ² D = A = 2 m ‖P‖² R²/(k+1)². -/
theorem mu_choice (m D P R k : ℝ) (hm : 0 ≤ m) (hD : 0 < D) (hk : 0 < k + 1) :
    (Real.sqrt (2*m) * P * R / ((k+1) * Real.sqrt D))^2 * D = 2*m*P^2*R^2 / (k+1)^2 := by
  have hsD : Real.sqrt D ^ 2 = D := Real.sq_sqrt hD.le
  have hsm : Real.sqrt (2*m) ^ 2 = 2*m := Real.sq_sqrt (by linarith)
  have hsDpos : 0 < Real.sqrt D := Real.sqrt_pos.mpr hD
  rw [div_pow, mul_pow, mul_pow, mul_pow, hsD, hsm]
  field_simp

end BetaProofs
