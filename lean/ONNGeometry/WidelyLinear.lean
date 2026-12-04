import Mathlib.Data.Complex.Basic
import Mathlib.Data.Matrix.Basic
import Mathlib.LinearAlgebra.Matrix.ConjTranspose

/-!
# Module 1: Widely-Linear Complex <-> Real Isomorphism & Symmetry Invariants

Formalizes Fixes F2, F12, and F13 from `00-critical-review-and-fixes.md`:
1. `widely_linear_equiv_real`: Exact identity between `A z + B conj(z)` and real 2N x 2N matmul.
2. `widely_linear_roundtrip`: Lossless bijection between `(W_uu, W_uv, W_vu, W_vv)` and `(A, B)`.
3. `u1_equivariance_iff_B_zero`: Global U(1) phase equivariance holds iff `B = 0` (refutes F13).
4. `hermitian_outer_diff_is_hermitian`: Source note's `pn pn^H - pf pf^H` is strictly Hermitian
   (refutes F2: cannot learn asymmetric weights).

Status: Specification scaffold (uncompiled pending `elan` / `lake exe cache get`).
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
  sorry

/-- Theorem 2: Exact round-trip reconstruction of real blocks from `(A, B)`. -/
theorem widely_linear_roundtrip
    (W_uu W_uv W_vu W_vv : Matrix n n ℝ) :
    let A := toComplexA W_uu W_uv W_vu W_vv
    let B := toComplexB W_uu W_uv W_vu W_vv
    (fun i j => (A i j).re + (B i j).re) = W_uu ∧
    (fun i j => (B i j).im - (A i j).im) = W_uv ∧
    (fun i j => (A i j).im + (B i j).im) = W_vu ∧
    (fun i j => (A i j).re - (B i j).re) = W_vv := by
  sorry

/-- Theorem 3 (Refutes F13 RoPE-via-ω with B ≠ 0):
    Widely-linear coupling commutes with global U(1) phase rotation iff `B = 0`. -/
theorem u1_equivariance_iff_B_zero
    (A B : Matrix n n ℂ) :
    (∀ (θ : ℝ) (z : n → ℂ),
      let phase : ℂ := Complex.exp (θ * Complex.I)
      widelyLinearAct A B (fun j => phase * z j) =
        fun i => phase * widelyLinearAct A B z i) ↔ B = 0 := by
  sorry

/-- Theorem 4a (Counterexample to F2): `pn pn^H - pf pf^H` is always Hermitian. -/
theorem hermitian_outer_diff_is_hermitian
    (pn pf : n → ℂ) :
    let dA : Matrix n n ℂ :=
      Matrix.of (fun i j => pn i * starRingEnd ℂ (pn j) - pf i * starRingEnd ℂ (pf j))
    dA.conjTranspose = dA := by
  sorry

/-- Theorem 4b (Counterexample to F2): `pn pn^T - pf pf^T` is always complex-symmetric. -/
theorem symmetric_outer_diff_is_symmetric
    (pn pf : n → ℂ) :
    let dB : Matrix n n ℂ :=
      Matrix.of (fun i j => pn i * pn j - pf i * pf j)
    dB.transpose = dB := by
  sorry

end ONNGeometry.WidelyLinear
