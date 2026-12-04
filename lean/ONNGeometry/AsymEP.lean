import Mathlib.Analysis.Calculus.FDeriv.Basic
import Mathlib.Analysis.Calculus.FDeriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Calculus.ContDiff.Basic
import Mathlib.Analysis.Calculus.ContDiff.Deriv
import Mathlib.Analysis.InnerProductSpace.Adjoint
import Mathlib.Analysis.Asymptotics.Defs

/-!
# Module 3: Exact Implicit Differentiation & Centered Asymmetric Equilibrium Propagation

Kernel-checked proofs for Fixes F1 and F2 from `00-critical-review-and-fixes.md`:
11. `ift_adjoint_gradient`: Exact IFT adjoint rule for non-conservative equilibria `F(s*, θ) = 0`.
12. `asymep_nudged_jacobian_is_transpose` & `asymep_tangent_solves_adjoint`:
    Under `G(s, β) = F(s) + (J^T - J)(s - s*) - β g = 0`, zero loss gives `s(β) = s*` and
    `J^T (s'(0)) = g`.
13. `centered_difference_cubic_remainder` & `centered_difference_second_order`:
    Centered `(s(+β) - s(-β)) / (2β)` cancels `O(β)` bias and achieves `O(β^2)` precision on `𝓝[≠] 0`.
14. `constant_curl_fix_breaks_zero_loss` & `half_antisym_gives_symm_not_transpose`:
    Formalizes both bugs in source note L996-1002.
-/

namespace ONNGeometry.AsymEP

variable {E P : Type*}
  [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E] [FiniteDimensional ℝ E]
  [NormedAddCommGroup P] [InnerProductSpace ℝ P] [CompleteSpace P] [FiniteDimensional ℝ P]

/-- Theorem 14a (Counterexample to F1): Injecting a non-zero constant `curl_fix` into
    `F(s) + curl_fix - β g = 0` violates equilibrium at `s*` even when `β = 0` or `g = 0`. -/
theorem constant_curl_fix_breaks_zero_loss
    (F : E → E) (s_star curl_fix : E)
    (hfree : F s_star = 0) (hcurl : curl_fix ≠ 0) :
    F s_star + curl_fix ≠ 0 := by
  rw [hfree, zero_add]
  exact hcurl

/-- Theorem 14b (Counterexample to F1): Adding `-0.5 (J - J^T)` to `J` yields
    the symmetric part `0.5 (J + J^T)`, which differs from `J^T` whenever `J ≠ J^T`. -/
theorem half_antisym_gives_symm_not_transpose
    (J : E →L[ℝ] E) (h_asym : J ≠ ContinuousLinearMap.adjoint J) :
    J - (1 / 2 : ℝ) • (J - ContinuousLinearMap.adjoint J) ≠ ContinuousLinearMap.adjoint J := by
  intro h
  have h1 : (1 / 2 : ℝ) • (J - ContinuousLinearMap.adjoint J) = 0 := by
    have hsub : (J - (1 / 2 : ℝ) • (J - ContinuousLinearMap.adjoint J)) -
        ContinuousLinearMap.adjoint J = 0 := sub_eq_zero.mpr h
    have hrew : (J - (1 / 2 : ℝ) • (J - ContinuousLinearMap.adjoint J)) -
        ContinuousLinearMap.adjoint J = (1 / 2 : ℝ) • (J - ContinuousLinearMap.adjoint J) := by
      ext x
      simp only [ContinuousLinearMap.coe_sub', ContinuousLinearMap.coe_smul', Pi.sub_apply, Pi.smul_apply]
      module
    rwa [hrew] at hsub
  have h2 : J - ContinuousLinearMap.adjoint J = 0 :=
    (smul_eq_zero.mp h1).resolve_left (by norm_num : (1 / 2 : ℝ) ≠ 0)
  exact h_asym (sub_eq_zero.mp h2)

/-- Theorem 11 (Exact IFT Adjoint Gradient Rule):
    Along any equilibrium manifold `J_s (D_s Δθ) + J_θ Δθ = 0`, if `λ` solves the adjoint
    equation `J_s† λ = g`, then `⟨g, D_s Δθ⟩ = ⟨-(J_θ† λ), Δθ⟩`. -/
theorem ift_adjoint_gradient
    (J_s : E →L[ℝ] E) (J_θ : P →L[ℝ] E) (D_s : P →L[ℝ] E)
    (g lam : E) (h_adj : ContinuousLinearMap.adjoint J_s lam = g)
    (h_imp : ∀ dθ : P, J_s (D_s dθ) + J_θ dθ = 0)
    (dθ : P) :
    inner ℝ g (D_s dθ) = inner ℝ (-(ContinuousLinearMap.adjoint J_θ lam)) dθ := by
  have h0 : J_s (D_s dθ) = -(J_θ dθ) := eq_neg_of_add_eq_zero_left (h_imp dθ)
  calc inner ℝ g (D_s dθ)
      = inner ℝ (ContinuousLinearMap.adjoint J_s lam) (D_s dθ) := by rw [h_adj]
    _ = inner ℝ lam (J_s (D_s dθ)) := ContinuousLinearMap.adjoint_inner_left J_s (D_s dθ) lam
    _ = inner ℝ lam (-(J_θ dθ)) := by rw [h0]
    _ = -inner ℝ lam (J_θ dθ) := inner_neg_right _ _
    _ = -inner ℝ (ContinuousLinearMap.adjoint J_θ lam) dθ := by
        rw [ContinuousLinearMap.adjoint_inner_left]
    _ = inner ℝ (-(ContinuousLinearMap.adjoint J_θ lam)) dθ := (inner_neg_left _ _).symm

/-- Theorem 12a: With exact local correction `(J^T - J)(s - s*)`, the nudged residual
    vanishes identically at `s*` and its s-derivative at `s*` is `J^T`. -/
theorem asymep_nudged_jacobian_is_transpose
    (F : E → E) (s_star : E) (J : E →L[ℝ] E)
    (hfree : F s_star = 0) (hF : HasFDerivAt F J s_star) :
    let G (s : E) : E := F s + (ContinuousLinearMap.adjoint J - J) (s - s_star)
    G s_star = 0 ∧ HasFDerivAt G (ContinuousLinearMap.adjoint J) s_star := by
  intro G
  constructor
  · simp [G, hfree]
  · have hsub : HasFDerivAt (fun s : E => s - s_star) (ContinuousLinearMap.id ℝ E) s_star := by
      simpa using (hasFDerivAt_id (𝕜 := ℝ) s_star).fun_sub (hasFDerivAt_const s_star s_star)
    have hlin : HasFDerivAt (fun s : E => (ContinuousLinearMap.adjoint J - J) (s - s_star))
        (ContinuousLinearMap.adjoint J - J) s_star := by
      simpa [Function.comp_def] using
        (ContinuousLinearMap.adjoint J - J).hasFDerivAt.comp s_star hsub
    have hadd := hF.fun_add hlin
    simpa [G, add_sub_cancel] using hadd

/-- Theorem 12b (Exact First-Order AsymEP Gradient Recovery):
    Along any C¹ nudged curve `s(β)` satisfying `F(s(β)) + (J^T - J)(s(β) - s*) = β g`
    with `s(0) = s*`, the tangent vector satisfies `J^T (s'(0)) = g`. -/
theorem asymep_tangent_solves_adjoint
    (F : E → E) (s : ℝ → E) (s_star v g : E) (J : E →L[ℝ] E)
    (hs0 : s 0 = s_star)
    (hs_deriv : HasDerivAt s v 0)
    (hF : HasFDerivAt F J s_star)
    (heq : ∀ β, F (s β) + (ContinuousLinearMap.adjoint J - J) (s β - s_star) = β • g) :
    ContinuousLinearMap.adjoint J v = g := by
  let G : E → E := fun y => F y + (ContinuousLinearMap.adjoint J - J) (y - s_star)
  have hG : HasFDerivAt G (ContinuousLinearMap.adjoint J) s_star := by
    have hsub : HasFDerivAt (fun y : E => y - s_star) (ContinuousLinearMap.id ℝ E) s_star := by
      simpa using (hasFDerivAt_id (𝕜 := ℝ) s_star).fun_sub (hasFDerivAt_const s_star s_star)
    have hlin : HasFDerivAt (fun y : E => (ContinuousLinearMap.adjoint J - J) (y - s_star))
        (ContinuousLinearMap.adjoint J - J) s_star := by
      simpa [Function.comp_def] using
        (ContinuousLinearMap.adjoint J - J).hasFDerivAt.comp s_star hsub
    simpa [G, add_sub_cancel] using hF.fun_add hlin
  have hcomp : HasDerivAt (fun β : ℝ => G (s β)) (ContinuousLinearMap.adjoint J v) 0 := by
    rw [← hs0] at hG
    exact hG.comp_hasDerivAt 0 hs_deriv
  have hrhs : HasDerivAt (fun β : ℝ => β • g) g 0 := by
    simpa using (hasDerivAt_id (0 : ℝ)).smul_const g
  have hfun : (fun β : ℝ => G (s β)) = (fun β : ℝ => β • g) := funext heq
  rw [hfun] at hcomp
  exact hcomp.unique hrhs

/-- Theorem 13a: For any `C³` curve `s : ℝ → E` with `s'(0) = v`, the odd symmetric remainder
    `s(β) - s(-β) - 2β v` vanishes to cubic order `O(β^3)` near `0`. -/
theorem centered_difference_cubic_remainder
    (s : ℝ → E) (v : E)
    (hs : ContDiffAt ℝ 3 s 0) (hd : HasDerivAt s v 0) :
    Asymptotics.IsBigO (nhds 0)
      (fun β : ℝ => (s β - s (-β)) - (2 * β) • v)
      (fun β : ℝ => β ^ 3) := by
  let s1 : ℝ → E := deriv s
  let s2 : ℝ → E := deriv s1
  let s3 : ℝ → E := deriv s2
  have hs1_0 : ContDiffAt ℝ 2 s1 0 := hs.derivWithin (m := 2) (by norm_num)
  have hs2_0 : ContDiffAt ℝ 1 s2 0 := hs1_0.derivWithin (m := 1) (by norm_num)
  have hs3_0 : ContDiffAt ℝ 0 s3 0 := hs2_0.derivWithin (m := 0) (by norm_num)
  have hcont3 : ContinuousAt s3 0 := hs3_0.continuousAt
  have hev_c3 : ∀ᶠ x in nhds (0 : ℝ), ContDiffAt ℝ 3 s x :=
    hs.eventually (by decide)
  have hev_bdd : ∀ᶠ x in nhds (0 : ℝ), ‖s3 x‖ ≤ ‖s3 0‖ + 1 :=
    hcont3.norm.eventually (ge_mem_nhds (by linarith))
  obtain ⟨δ, hδ_pos, hball⟩ := Metric.eventually_nhds_iff.mp (hev_c3.and hev_bdd)
  set C : ℝ := ‖s3 0‖ + 1 with hC_def
  have hC_nn : 0 ≤ C := by positivity
  let g : ℝ → E := fun t => (s t - s (-t)) - (2 * t) • v
  let g1 : ℝ → E := fun t => s1 t + s1 (-t) - (2 : ℝ) • v
  let g2 : ℝ → E := fun t => s2 t - s2 (-t)
  let g3 : ℝ → E := fun t => s3 t + s3 (-t)
  have hmem_neg : ∀ {x : ℝ}, x ∈ Metric.ball (0 : ℝ) δ → -x ∈ Metric.ball (0 : ℝ) δ := by
    intro x hx
    simpa [Metric.mem_ball, dist_zero_right] using hx
  have hsub_ball : ∀ {t u : ℝ}, t ∈ Metric.ball (0 : ℝ) δ → u ∈ Set.uIcc (0 : ℝ) t →
      u ∈ Metric.ball (0 : ℝ) δ := by
    intro t u ht hu
    rw [Metric.mem_ball, dist_zero_right, Real.norm_eq_abs] at ht ⊢
    rw [Set.mem_uIcc] at hu
    rcases hu with ⟨h0, h1⟩ | ⟨h1, h0⟩
    · rw [abs_of_nonneg h0]
      exact lt_of_le_of_lt h1 (lt_of_le_of_lt (le_abs_self t) ht)
    · rw [abs_of_nonpos h0]
      have : -t ≤ |t| := neg_le_abs t
      linarith
  have hd_g : ∀ u ∈ Metric.ball (0 : ℝ) δ, HasDerivAt g (g1 u) u := by
    intro u hu
    have hc1 : ContDiffAt ℝ 3 s u := (hball hu).1
    have hc2 : ContDiffAt ℝ 3 s (-u) := (hball (hmem_neg hu)).1
    have hdu : HasDerivAt s (s1 u) u := (hc1.differentiableAt (by norm_num)).hasDerivAt
    have hdnu : HasDerivAt (fun t : ℝ => s (-t)) (-(s1 (-u))) u := by
      have h1 : HasDerivAt s (s1 (-u)) (-u) := (hc2.differentiableAt (by norm_num)).hasDerivAt
      simpa [Function.comp_def] using h1.scomp u (hasDerivAt_neg u)
    have hlin : HasDerivAt (fun t : ℝ => (2 * t) • v) ((2 : ℝ) • v) u := by
      have h2t : HasDerivAt (fun t : ℝ => 2 * t) 2 u := by
        simpa using (hasDerivAt_id u).const_mul (2 : ℝ)
      exact h2t.smul_const v
    simpa [g, g1, sub_neg_eq_add] using (hdu.fun_sub hdnu).fun_sub hlin
  have hd_g1 : ∀ u ∈ Metric.ball (0 : ℝ) δ, HasDerivAt g1 (g2 u) u := by
    intro u hu
    have hc1 : ContDiffAt ℝ 2 s1 u := ((hball hu).1).derivWithin (m := 2) (by norm_num)
    have hc2 : ContDiffAt ℝ 2 s1 (-u) := ((hball (hmem_neg hu)).1).derivWithin (m := 2) (by norm_num)
    have hdu : HasDerivAt s1 (s2 u) u := (hc1.differentiableAt (by norm_num)).hasDerivAt
    have hdnu : HasDerivAt (fun t : ℝ => s1 (-t)) (-(s2 (-u))) u := by
      have h1 : HasDerivAt s1 (s2 (-u)) (-u) := (hc2.differentiableAt (by norm_num)).hasDerivAt
      simpa [Function.comp_def] using h1.scomp u (hasDerivAt_neg u)
    simpa [g1, g2, sub_eq_add_neg, sub_zero] using
      (hdu.fun_add hdnu).fun_sub (hasDerivAt_const u ((2 : ℝ) • v))
  have hd_g2 : ∀ u ∈ Metric.ball (0 : ℝ) δ, HasDerivAt g2 (g3 u) u := by
    intro u hu
    have hc1 : ContDiffAt ℝ 1 s2 u :=
      (((hball hu).1).derivWithin (m := 2) (by norm_num)).derivWithin (m := 1) (by norm_num)
    have hc2 : ContDiffAt ℝ 1 s2 (-u) :=
      (((hball (hmem_neg hu)).1).derivWithin (m := 2) (by norm_num)).derivWithin (m := 1) (by norm_num)
    have hdu : HasDerivAt s2 (s3 u) u := (hc1.differentiableAt (by norm_num)).hasDerivAt
    have hdnu : HasDerivAt (fun t : ℝ => s2 (-t)) (-(s3 (-u))) u := by
      have h1 : HasDerivAt s2 (s3 (-u)) (-u) := (hc2.differentiableAt (by norm_num)).hasDerivAt
      simpa [Function.comp_def] using h1.scomp u (hasDerivAt_neg u)
    simpa [g2, g3, sub_neg_eq_add] using hdu.fun_sub hdnu
  have hg0 : g 0 = 0 := by simp [g]
  have hg1_0 : g1 0 = 0 := by
    have hdv : s1 0 = v := hd.deriv
    simp [g1, hdv, two_smul]
  have hg2_0 : g2 0 = 0 := by simp [g2]
  rw [Asymptotics.isBigO_iff]
  refine ⟨2 * C, Metric.eventually_nhds_iff.mpr ⟨δ, hδ_pos, fun t ht => ?_⟩⟩
  have hb_g2 : ∀ u ∈ Set.uIcc (0 : ℝ) t, ‖g2 u‖ ≤ (2 * C) * |t| := by
    intro u hu
    have hu_ball : u ∈ Metric.ball (0 : ℝ) δ := hsub_ball ht hu
    have hbd : ∀ x ∈ Set.uIcc (0 : ℝ) u, ‖g3 x‖ ≤ 2 * C := by
      intro x hx
      have hx_ball : x ∈ Metric.ball (0 : ℝ) δ := hsub_ball hu_ball hx
      calc ‖g3 x‖
          ≤ ‖s3 x‖ + ‖s3 (-x)‖ := norm_add_le _ _
        _ ≤ C + C := add_le_add (hball hx_ball).2 (hball (hmem_neg hx_ball)).2
        _ = 2 * C := by ring
    have hmvt := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
      (f := g2) (f' := g3) (s := Set.uIcc (0 : ℝ) u) (C := 2 * C)
      (fun x hx => (hd_g2 x (hsub_ball hu_ball hx)).hasDerivWithinAt)
      hbd (convex_uIcc 0 u) Set.left_mem_uIcc Set.right_mem_uIcc
    rw [hg2_0, sub_zero, sub_zero, Real.norm_eq_abs] at hmvt
    have hu_le : |u| ≤ |t| := by
      rw [Set.mem_uIcc] at hu
      rcases hu with ⟨h0, h1⟩ | ⟨h1, h0⟩
      · rw [abs_of_nonneg h0]; exact le_trans h1 (le_abs_self t)
      · rw [abs_of_nonpos h0]; have := neg_le_abs t; linarith
    exact le_trans hmvt (mul_le_mul_of_nonneg_left hu_le (by positivity))
  have hb_g1 : ∀ u ∈ Set.uIcc (0 : ℝ) t, ‖g1 u‖ ≤ (2 * C) * |t| ^ 2 := by
    intro u hu
    have hu_ball : u ∈ Metric.ball (0 : ℝ) δ := hsub_ball ht hu
    have hbd : ∀ x ∈ Set.uIcc (0 : ℝ) u, ‖g2 x‖ ≤ (2 * C) * |t| := by
      intro x hx
      have hx_in : x ∈ Set.uIcc (0 : ℝ) t :=
        Set.uIcc_subset_uIcc Set.left_mem_uIcc hu hx
      exact hb_g2 x hx_in
    have hmvt := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
      (f := g1) (f' := g2) (s := Set.uIcc (0 : ℝ) u) (C := (2 * C) * |t|)
      (fun x hx => (hd_g1 x (hsub_ball hu_ball hx)).hasDerivWithinAt)
      hbd (convex_uIcc 0 u) Set.left_mem_uIcc Set.right_mem_uIcc
    rw [hg1_0, sub_zero, sub_zero, Real.norm_eq_abs] at hmvt
    have hu_le : |u| ≤ |t| := by
      rw [Set.mem_uIcc] at hu
      rcases hu with ⟨h0, h1⟩ | ⟨h1, h0⟩
      · rw [abs_of_nonneg h0]; exact le_trans h1 (le_abs_self t)
      · rw [abs_of_nonpos h0]; have := neg_le_abs t; linarith
    calc ‖g1 u‖ ≤ (2 * C * |t|) * |u| := hmvt
      _ ≤ (2 * C * |t|) * |t| := mul_le_mul_of_nonneg_left hu_le (by positivity)
      _ = (2 * C) * |t| ^ 2 := by ring
  have hmvt := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
    (f := g) (f' := g1) (s := Set.uIcc (0 : ℝ) t) (C := (2 * C) * |t| ^ 2)
    (fun x hx => (hd_g x (hsub_ball ht hx)).hasDerivWithinAt)
    hb_g1 (convex_uIcc 0 t) Set.left_mem_uIcc Set.right_mem_uIcc
  rw [hg0, sub_zero, sub_zero, Real.norm_eq_abs] at hmvt
  calc ‖(s t - s (-t)) - (2 * t) • v‖
      = ‖g t‖ := rfl
    _ ≤ (2 * C * |t| ^ 2) * |t| := hmvt
    _ = 2 * C * ‖t ^ 3‖ := by
        rw [Real.norm_eq_abs, abs_pow]
        ring

/-- Theorem 13b (Second-Order Precision of Centered `±β` AsymEP):
    For any `C³` curve `s : ℝ → E` with derivative `v` at `0`,
    `(s(β) - s(-β)) / (2β) - v = O(β^2)` as `β → 0, β ≠ 0`. -/
theorem centered_difference_second_order
    (s : ℝ → E) (v : E)
    (hs : ContDiffAt ℝ 3 s 0) (hd : HasDerivAt s v 0) :
    Asymptotics.IsBigO (nhdsWithin 0 {(0 : ℝ)}ᶜ)
      (fun β : ℝ => ((2 * β)⁻¹ • (s β - s (-β))) - v)
      (fun β : ℝ => β ^ 2) := by
  obtain ⟨C, hC⟩ := (centered_difference_cubic_remainder s v hs hd).bound
  rw [Asymptotics.isBigO_iff]
  refine ⟨C / 2, ?_⟩
  have h1 : ∀ᶠ β in nhdsWithin (0 : ℝ) {(0 : ℝ)}ᶜ,
      ‖(s β - s (-β)) - (2 * β) • v‖ ≤ C * ‖β ^ 3‖ :=
    nhdsWithin_le_nhds hC
  have h2 : ∀ᶠ β in nhdsWithin (0 : ℝ) {(0 : ℝ)}ᶜ, β ≠ 0 :=
    self_mem_nhdsWithin
  filter_upwards [h1, h2] with β hβ hne
  have h2ne : (2 * β) ≠ 0 := mul_ne_zero two_ne_zero hne
  have hrew : ((2 * β)⁻¹ • (s β - s (-β))) - v =
      (2 * β)⁻¹ • ((s β - s (-β)) - (2 * β) • v) := by
    symm
    rw [smul_sub, smul_smul, inv_mul_cancel₀ h2ne, one_smul]
  rw [hrew, norm_smul, Real.norm_eq_abs, abs_inv, abs_mul, abs_of_pos two_pos]
  have hpos : 0 < 2 * |β| := by positivity
  calc (2 * |β|)⁻¹ * ‖(s β - s (-β)) - (2 * β) • v‖
      ≤ (2 * |β|)⁻¹ * (C * ‖β ^ 3‖) :=
        mul_le_mul_of_nonneg_left hβ (by positivity)
    _ = C / 2 * ‖β ^ 2‖ := by
        rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_pow, abs_pow]
        have habs : |β| ≠ 0 := abs_ne_zero.mpr hne
        field_simp [habs]

end ONNGeometry.AsymEP
