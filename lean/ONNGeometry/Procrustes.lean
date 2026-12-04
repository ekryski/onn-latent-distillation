import Mathlib.Data.Matrix.Basic
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset

/-!
# Module 4: Orthogonal / Stiefel Procrustes & Isometric Scaling (Pathway 1)

Kernel-checked proofs for Fixes F9a, F9b, and Stage 1->2 basis conjugation:
15. `procrustes_frobenius_expansion` & `forward_reverse_scale_product_le_one`:
    Proves `s_fwd * s_rev ≤ 1`, proving `1 / s_fwd` strictly over-amplifies under noise (F9a).
16. `stiefel_preserves_dot_product` & `isometric_bridge_roundtrip`:
    Semi-orthogonal `R * R^T = I` is strictly isometric without zero-padding (F9b).
17. `basis_conjugation_iff`: Rotating inputs/outputs by `R` requires conjugating `W ↦ R^T W R`.
-/

namespace ONNGeometry.Procrustes

open Matrix

variable {m k d : Type*} [Fintype m] [Fintype k] [Fintype d] [DecidableEq k] [DecidableEq d]

/-- Frobenius inner product `⟨A, B⟩_F = tr(A^T B)`. -/
def frobInner (A B : Matrix m d ℝ) : ℝ :=
  (A.transpose * B).trace

/-- Squared Frobenius norm `‖A‖_F^2 = tr(A^T A)`. -/
def frobNormSq (A : Matrix m d ℝ) : ℝ :=
  frobInner A A

lemma frobInner_eq_sum (A B : Matrix m d ℝ) :
    frobInner A B = ∑ i : m, ∑ j : d, A i j * B i j := by
  simp only [frobInner, Matrix.trace, Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply]
  rw [Finset.sum_comm]

lemma frobNormSq_eq_sum (A : Matrix m d ℝ) :
    frobNormSq A = ∑ i : m, ∑ j : d, (A i j) ^ 2 := by
  rw [frobNormSq, frobInner_eq_sum]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  ring

lemma frobInner_comm (A B : Matrix m d ℝ) : frobInner A B = frobInner B A := by
  rw [frobInner_eq_sum, frobInner_eq_sum]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => mul_comm _ _

lemma frobNormSq_mul_stiefel (X : Matrix m k ℝ) (R : Matrix k d ℝ)
    (hR : R * R.transpose = 1) :
    frobNormSq (X * R) = frobNormSq X := by
  simp only [frobNormSq, frobInner, Matrix.transpose_mul]
  calc (R.transpose * X.transpose * (X * R)).trace
      = (R.transpose * (X.transpose * X * R)).trace := by simp [Matrix.mul_assoc]
    _ = ((X.transpose * X * R) * R.transpose).trace := Matrix.trace_mul_comm _ _
    _ = (X.transpose * X * (R * R.transpose)).trace := by simp [Matrix.mul_assoc]
    _ = (X.transpose * X).trace := by rw [hR, Matrix.mul_one]

/-- Theorem 15a: Under semi-orthogonal `R * R^T = 1` (`k ≤ d`),
    `‖s X R - H‖_F^2 = s^2 ‖X‖_F^2 - 2 s tr(R^T X^T H) + ‖H‖_F^2`. -/
theorem procrustes_frobenius_expansion
    (X : Matrix m k ℝ) (H : Matrix m d ℝ) (R : Matrix k d ℝ)
    (hR : R * R.transpose = 1) (s : ℝ) :
    frobNormSq (s • (X * R) - H) =
      s ^ 2 * frobNormSq X - 2 * s * (R.transpose * (X.transpose * H)).trace + frobNormSq H := by
  have h1 : frobNormSq (s • (X * R) - H) =
      s ^ 2 * frobNormSq (X * R) - 2 * s * frobInner (X * R) H + frobNormSq H := by
    simp only [frobNormSq_eq_sum, frobInner_eq_sum, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]
    have hsum : ∀ i : m,
        ∑ j : d, (s * (X * R) i j - H i j) ^ 2 =
        s ^ 2 * ∑ j : d, ((X * R) i j) ^ 2 -
        2 * s * ∑ j : d, (X * R) i j * H i j +
        ∑ j : d, (H i j) ^ 2 := by
      intro i
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun j _ => ?_
      ring
    simp_rw [hsum]
    rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
  rw [h1, frobNormSq_mul_stiefel X R hR]
  have htr : frobInner (X * R) H = (R.transpose * (X.transpose * H)).trace := by
    simp [frobInner, Matrix.transpose_mul, Matrix.mul_assoc]
  rw [htr]

lemma frobInner_sq_le (A B : Matrix m d ℝ) :
    (frobInner A B) ^ 2 ≤ frobNormSq A * frobNormSq B := by
  rw [frobInner_eq_sum, frobNormSq_eq_sum, frobNormSq_eq_sum]
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq
    (Finset.univ : Finset (m × d)) (fun p => A p.1 p.2) (fun p => B p.1 p.2)
  simpa only [Fintype.sum_prod_type] using hcs

/-- Theorem 15b (Proves F9a Inverse Scale Blowup):
    With optimal regression scales `s_fwd = tr(R^T X^T H) / ‖X‖_F^2` and
    `s_rev = tr(R^T X^T H) / ‖H‖_F^2`, we always have `s_fwd * s_rev ≤ 1`. -/
theorem forward_reverse_scale_product_le_one
    (X : Matrix m k ℝ) (H : Matrix m d ℝ) (R : Matrix k d ℝ)
    (hR : R * R.transpose = 1)
    (hX : 0 < frobNormSq X) (hH : 0 < frobNormSq H) :
    let t := (R.transpose * (X.transpose * H)).trace
    (t / frobNormSq X) * (t / frobNormSq H) ≤ 1 := by
  intro t
  have ht : t = frobInner (X * R) H := by
    simp [t, frobInner, Matrix.transpose_mul, Matrix.mul_assoc]
  have hcs : t ^ 2 ≤ frobNormSq X * frobNormSq H := by
    rw [ht, ← frobNormSq_mul_stiefel X R hR]
    exact frobInner_sq_le (X * R) H
  have hden : 0 < frobNormSq X * frobNormSq H := mul_pos hX hH
  calc (t / frobNormSq X) * (t / frobNormSq H)
      = t ^ 2 / (frobNormSq X * frobNormSq H) := by ring
    _ ≤ (frobNormSq X * frobNormSq H) / (frobNormSq X * frobNormSq H) :=
        div_le_div_of_nonneg_right hcs hden.le
    _ = 1 := div_self hden.ne'

/-- Theorem 16a (Certifies F9b Stiefel Isometry):
    If `R * R^T = 1`, embedding row vectors `x₁, x₂ ∈ ℝ^k` via `x ↦ x R` preserves
    all Euclidean inner products identically without zero-padding. -/
theorem stiefel_preserves_dot_product
    (R : Matrix k d ℝ) (hR : R * R.transpose = 1) (x₁ x₂ : k → ℝ) :
    dotProduct (vecMul x₁ R) (vecMul x₂ R) = dotProduct x₁ x₂ := by
  have h1 : ∀ y : d → ℝ, dotProduct (vecMul x₁ R) y = dotProduct x₁ (mulVec R y) := by
    intro y
    simp only [dotProduct, Matrix.vecMul, Matrix.mulVec, Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    ring
  calc dotProduct (vecMul x₁ R) (vecMul x₂ R)
      = dotProduct x₁ (mulVec R (vecMul x₂ R)) := h1 (vecMul x₂ R)
    _ = dotProduct x₁ (mulVec R (mulVec R.transpose x₂)) := by rw [Matrix.mulVec_transpose]
    _ = dotProduct x₁ (mulVec (R * R.transpose) x₂) := by rw [Matrix.mulVec_mulVec]
    _ = dotProduct x₁ x₂ := by rw [hR, Matrix.one_mulVec]

/-- Theorem 16b: Isometric centered bridge round-trip (`d = k`, `R` orthogonal, `s ≠ 0`). -/
theorem isometric_bridge_roundtrip
    (R : Matrix d d ℝ) (hR₁ : R * R.transpose = 1) (hR₂ : R.transpose * R = 1)
    (s : ℝ) (hs : s ≠ 0) (X_mean H_mean h : d → ℝ) :
    let x_hat := (s⁻¹) • vecMul (h - H_mean) R.transpose + X_mean
    s • vecMul (x_hat - X_mean) R + H_mean = h := by
  intro x_hat
  dsimp only [x_hat]
  rw [add_sub_cancel_right, Matrix.smul_vecMul, Matrix.vecMul_vecMul, hR₂, Matrix.vecMul_one,
    smul_smul, mul_inv_cancel₀ hs, one_smul, sub_add_cancel]

/-- Theorem 17 (Certifies F9 Stage 1 -> Stage 2 coordinate-frame clash):
    For orthogonal `R`, `R * W' * R^T = W` iff `W' = R^T * W * R`. -/
theorem basis_conjugation_iff
    (W W' R : Matrix d d ℝ) (hR₁ : R * R.transpose = 1) (hR₂ : R.transpose * R = 1) :
    R * W' * R.transpose = W ↔ W' = R.transpose * W * R := by
  constructor
  · intro h
    calc W' = 1 * W' * 1 := by simp
      _ = (R.transpose * R) * W' * (R.transpose * R) := by rw [hR₂]
      _ = R.transpose * (R * W' * R.transpose) * R := by simp [Matrix.mul_assoc]
      _ = R.transpose * W * R := by rw [h]
  · intro h
    rw [h]
    calc R * (R.transpose * W * R) * R.transpose
        = (R * R.transpose) * W * (R * R.transpose) := by simp [Matrix.mul_assoc]
      _ = W := by rw [hR₁, Matrix.one_mul, Matrix.mul_one]

end ONNGeometry.Procrustes
