import Mathlib.Analysis.Normed.Operator.Basic
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.Real.Sqrt

/-!
# Module 6: Infinite-Horizon Stability of Online Fast-Weight Plasticity (Pathway 4)

Kernel-checked proofs for Fix F10 from `00-critical-review-and-fixes.md`:
21a. `homeostatic_norm_invariant`: Leak-anchored fast weights
     `W_{t+1} = (1 - λ) W_t + λ W_0 + ΔW_t` satisfy `‖W_t‖ ≤ M_0 + δ_max / λ` for ALL `t : ℕ`.
21b. `rls_rank1_scalar_bound`: RLS-normalized rank-1 step `(η / (r^2 + ε)) * L * r` is
     uniformly bounded by `(η / (2 * √ε)) * L`, independent of oscillator count `N`.
-/

namespace ONNGeometry.OnlinePlasticity

/-- Recursive leak-anchored online fast-weight trajectory
    `W_{t+1} = (1 - λ) W_t + λ W_0 + ΔW_t`. -/
def fastWeightSeq {V : Type*} [AddCommGroup V] [Module ℝ V]
    (lam : ℝ) (W0 : V) (dW : ℕ → V) : ℕ → V
  | 0 => W0
  | t + 1 => (1 - lam) • fastWeightSeq lam W0 dW t + lam • W0 + dW t

/-- Theorem 21a (Infinite-Horizon Operator-Norm Certificate for Pathway 4):
    If `0 < λ ≤ 1`, `‖W_0‖ ≤ M_0`, and `‖ΔW_t‖ ≤ δ_max` for all `t`, then
    `‖W_t‖ ≤ M_0 + δ_max / λ` holds uniformly for all `t : ℕ` (arbitrary context length). -/
theorem homeostatic_norm_invariant
    {V : Type*} [SeminormedAddCommGroup V] [NormedSpace ℝ V]
    (lam M0 δ_max : ℝ) (hlam_pos : 0 < lam) (hlam_le : lam ≤ 1)
    (_hM0 : 0 ≤ M0) (hδ : 0 ≤ δ_max)
    (W0 : V) (hW0 : ‖W0‖ ≤ M0)
    (dW : ℕ → V) (hdW : ∀ t, ‖dW t‖ ≤ δ_max) :
    ∀ t : ℕ, ‖fastWeightSeq lam W0 dW t‖ ≤ M0 + δ_max / lam := by
  intro t
  induction t with
  | zero =>
    simp only [fastWeightSeq]
    have hdiv : 0 ≤ δ_max / lam := div_nonneg hδ hlam_pos.le
    linarith
  | succ t ih =>
    simp only [fastWeightSeq]
    have h1 : ‖(1 - lam) • fastWeightSeq lam W0 dW t + lam • W0 + dW t‖ ≤
        ‖(1 - lam) • fastWeightSeq lam W0 dW t‖ + ‖lam • W0‖ + ‖dW t‖ := by
      calc ‖(1 - lam) • fastWeightSeq lam W0 dW t + lam • W0 + dW t‖
          ≤ ‖(1 - lam) • fastWeightSeq lam W0 dW t + lam • W0‖ + ‖dW t‖ := norm_add_le _ _
        _ ≤ ‖(1 - lam) • fastWeightSeq lam W0 dW t‖ + ‖lam • W0‖ + ‖dW t‖ := by
            gcongr; exact norm_add_le _ _
    rw [norm_smul, norm_smul, Real.norm_of_nonneg (sub_nonneg.mpr hlam_le),
      Real.norm_of_nonneg hlam_pos.le] at h1
    have h2 : (1 - lam) * ‖fastWeightSeq lam W0 dW t‖ + lam * ‖W0‖ + ‖dW t‖ ≤
        (1 - lam) * (M0 + δ_max / lam) + lam * M0 + δ_max := by
      have h_a : (1 - lam) * ‖fastWeightSeq lam W0 dW t‖ ≤ (1 - lam) * (M0 + δ_max / lam) :=
        mul_le_mul_of_nonneg_left ih (sub_nonneg.mpr hlam_le)
      have h_b : lam * ‖W0‖ ≤ lam * M0 := mul_le_mul_of_nonneg_left hW0 hlam_pos.le
      have h_c : ‖dW t‖ ≤ δ_max := hdW t
      linarith
    have h_alg : (1 - lam) * (M0 + δ_max / lam) + lam * M0 + δ_max = M0 + δ_max / lam := by
      have hne : lam ≠ 0 := hlam_pos.ne'
      field_simp [hne]
      ring
    linarith

/-- Theorem 21b (RLS Normalization Eliminates √N Spectral Blowup):
    For any `r ≥ 0`, `ε > 0`, `η ≥ 0`, `L ≥ 0`,
    `(η / (r^2 + ε)) * L * r ≤ (η / (2 * √ε)) * L`. -/
theorem rls_rank1_scalar_bound
    (r ε η L : ℝ) (_hr : 0 ≤ r) (hε : 0 < ε) (hη : 0 ≤ η) (hL : 0 ≤ L) :
    (η / (r ^ 2 + ε)) * L * r ≤ (η / (2 * Real.sqrt ε)) * L := by
  have hsqrt_pos : 0 < Real.sqrt ε := Real.sqrt_pos.mpr hε
  have hden1 : 0 < r ^ 2 + ε := by positivity
  have hden2 : 0 < 2 * Real.sqrt ε := by positivity
  have hfrac : r / (r ^ 2 + ε) ≤ 1 / (2 * Real.sqrt ε) := by
    rw [div_le_div_iff₀ hden1 hden2]
    have hsq : 0 ≤ (r - Real.sqrt ε) ^ 2 := sq_nonneg _
    have hsq_eps : Real.sqrt ε ^ 2 = ε := Real.sq_sqrt hε.le
    nlinarith
  have hmul : (η * L) * (r / (r ^ 2 + ε)) ≤ (η * L) * (1 / (2 * Real.sqrt ε)) :=
    mul_le_mul_of_nonneg_left hfrac (mul_nonneg hη hL)
  calc (η / (r ^ 2 + ε)) * L * r
      = (η * L) * (r / (r ^ 2 + ε)) := by ring
    _ ≤ (η * L) * (1 / (2 * Real.sqrt ε)) := hmul
    _ = (η / (2 * Real.sqrt ε)) * L := by ring

end ONNGeometry.OnlinePlasticity
