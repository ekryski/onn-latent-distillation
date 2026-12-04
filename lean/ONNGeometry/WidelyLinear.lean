import Mathlib.Basic.Complex.Basic
import Mathlib.Data.Matrix.Basic
import Mathlib.LinearAlgebra.Matrix.ConjTranspose
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic

/-!
# Module 1: Widely-Linear Complex <-> Real Isomorphism & Symmetry Invariants

Kernel-checked proofs for Fixes F2, F12, and F13 from `00-critical-review-and-fixes.md`:
1. `widely_linear_equiv_real`: Exact identity between `A z + B conj(z)` and real 2N x 2N matmul.
2. `widely_linear_roundtrip`: Lossless bijection between `(W_uu, W_uv, W_vu, W_vv)` and `(A, B)`.
3. `u1_equivariance_iff_B_zero`: Global U(1) phase equivariance holds iff `B = 0` (refutes F13).
4. `hermitian_outer_diff_is_hermitian` & `symmetric_outer_diff_is_symmetric`:
   Source note's `pn pn^H - pf pf^H` is strictly Hermitian and `pn pn^T - pf pf^T` is strictly
   complex-symmetric (refutes F2: cannot learn asymmetric couplings).
-/

namespace ONNGeometry.WidelyLinear

open Matrix

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- Construct complex coupling `A` from real quadrant blocks `(W_uu, W_uv, W_vu, W_vv)`. -/
noncomputable def toComplexA
    (W_uu W_uv W_vu W_vv : Matrix n n ℝ) : Matrix n n ℂ :=
  fun i j =>
    ⟨(W_uu i j + W_vv i j) / 2, (W_vu i j - W_uv i j) / 2⟩

/-- Construct conjugate coupling `B` from real quadrant blocks `(W_uu, W_uv, W_vu, W_vv)`. -/
noncomputable def toComplexB
    (W_uu W_uv W_vu W_vv : Matrix n n ℝ) : Matrix n n ℂ :=
  fun i j =>
    ⟨(W_uu i j - W_vv i j) / 2, (W_vu i j + W_uv i j) / 2⟩

/-- Widely-linear complex coupling action `z ↦ A *ᵥ z + B *ᵥ conj(z)`. -/
noncomputable def widelyLinearAct
    (A B : Matrix n n ℂ) (z : n → ℂ) : n → ℂ :=
  A.mulVec z + B.mulVec (fun j => starRingEnd ℂ (z j))

/-- Theorem 1 (Certifies F12 & Pathway 3 algebra): Real and imaginary parts of
    `A z + B conj(z)` match the real block multiplication identically. -/
theorem widely_linear_equiv_real
    (W_uu W_uv W_vu W_vv : Matrix n n ℝ) (u v : n → ℝ) :
    let A := toComplexA W_uu W_uv W_vu W_vv
    let B := toComplexB W_uu W_uv W_vu W_vv
    let z : n → ℂ := fun j => ⟨u j, v j⟩
    (fun i => (widelyLinearAct A B z i).re) = W_uu.mulVec u + W_uv.mulVec v ∧
    (fun i => (widelyLinearAct A B z i).im) = W_vu.mulVec u + W_vv.mulVec v := by
  constructor
  · ext i
    simp only [widelyLinearAct, Pi.add_apply, Matrix.mulVec, dotProduct, Complex.add_re,
      Complex.re_sum, Complex.mul_re, Complex.conj_re, Complex.conj_im, toComplexA, toComplexB]
    rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  · ext i
    simp only [widelyLinearAct, Pi.add_apply, Matrix.mulVec, dotProduct, Complex.add_im,
      Complex.im_sum, Complex.mul_im, Complex.conj_re, Complex.conj_im, toComplexA, toComplexB]
    rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring

/-- Theorem 2: Exact round-trip reconstruction of real blocks from `(A, B)`. -/
theorem widely_linear_roundtrip
    (W_uu W_uv W_vu W_vv : Matrix n n ℝ) :
    let A := toComplexA W_uu W_uv W_vu W_vv
    let B := toComplexB W_uu W_uv W_vu W_vv
    (fun i j => (A i j).re + (B i j).re) = W_uu ∧
    (fun i j => (B i j).im - (A i j).im) = W_uv ∧
    (fun i j => (A i j).im + (B i j).im) = W_vu ∧
    (fun i j => (A i j).re - (B i j).re) = W_vv := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> (ext i j; simp [toComplexA, toComplexB]; ring)

/-- Theorem 3 (Refutes F13 RoPE-via-ω with B ≠ 0):
    Widely-linear coupling commutes with global U(1) phase rotation iff `B = 0`. -/
theorem u1_equivariance_iff_B_zero
    (A B : Matrix n n ℂ) :
    (∀ (θ : ℝ) (z : n → ℂ),
      let phase : ℂ := Complex.exp (θ * Complex.I)
      widelyLinearAct A B (fun j => phase * z j) =
        fun i => phase * widelyLinearAct A B z i) ↔ B = 0 := by
  constructor
  · intro h
    ext i j
    let e_j : n → ℂ := Pi.single j (1 : ℂ)
    have hpi := h (Real.pi / 2) e_j
    have hexp : Complex.exp (((Real.pi / 2 : ℝ) : ℂ) * Complex.I) = Complex.I := by
      simpa [mul_comm] using Complex.exp_pi_div_two_mul_I
    have hi := congrFun hpi i
    simp only [widelyLinearAct, Pi.add_apply, Matrix.mulVec, dotProduct, hexp, map_mul,
      Complex.conj_I] at hi
    have hsum1 : ∑ k : n, A i k * (Complex.I * e_j k) = Complex.I * A i j := by
      simp [e_j, Pi.single_apply, mul_comm, mul_left_comm]
    have hsum2 : ∑ k : n, B i k * (-Complex.I * (starRingEnd ℂ) (e_j k)) = -(Complex.I * B i j) := by
      simp [e_j, Pi.single_apply, mul_comm, mul_left_comm]
    have hsum3 : ∑ k : n, A i k * e_j k = A i j := by
      simp [e_j, Pi.single_apply]
    have hsum4 : ∑ k : n, B i k * (starRingEnd ℂ) (e_j k) = B i j := by
      simp [e_j, Pi.single_apply]
    rw [hsum1, hsum2, hsum3, hsum4] at hi
    have h2 : (2 : ℂ) * Complex.I * B i j = 0 := by
      linear_combination -hi
    have h2I : (2 : ℂ) * Complex.I ≠ 0 := mul_ne_zero two_ne_zero Complex.I_ne_zero
    exact (mul_eq_zero.mp h2).resolve_left h2I
  · intro hB θ z
    ext i
    simp only [widelyLinearAct, hB, Matrix.zero_mulVec, Pi.add_apply, Pi.zero_apply, add_zero,
      Matrix.mulVec, dotProduct, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring

/-- Theorem 4a (Counterexample to F2): `pn pn^H - pf pf^H` is always Hermitian. -/
theorem hermitian_outer_diff_is_hermitian
    (pn pf : n → ℂ) :
    let dA : Matrix n n ℂ :=
      Matrix.of (fun i j => pn i * starRingEnd ℂ (pn j) - pf i * starRingEnd ℂ (pf j))
    dA.conjTranspose = dA := by
  ext i j
  simp [Matrix.conjTranspose_apply]
  ring

/-- Theorem 4b (Counterexample to F2): `pn pn^T - pf pf^T` is always complex-symmetric. -/
theorem symmetric_outer_diff_is_symmetric
    (pn pf : n → ℂ) :
    let dB : Matrix n n ℂ :=
      Matrix.of (fun i j => pn i * pn j - pf i * pf j)
    dB.transpose = dB := by
  ext i j
  simp [Matrix.transpose_apply]
  ring

end ONNGeometry.WidelyLinear
