import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.FDeriv.Basic
import Mathlib.Analysis.Calculus.FDeriv.Mul
import Mathlib.Analysis.Calculus.FDeriv.Comp
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Normed.Module.FiniteDimension
import Mathlib.Topology.Algebra.Module.FiniteDimension
import Mathlib.Data.Matrix.Basic

/-!
# Module 5: SwiGLU Linearization, Bipartite Exactness, & DEQ Resolvent Identity (Pathway 3)

Kernel-checked proofs for Fixes F5 and F6 from `00-critical-review-and-fixes.md`:
18. `silu_zero_and_deriv` & `swiglu_fderiv_at_zero_is_zero`:
    Refutes source note's `0.5 * W_down @ W_up` zero-data fold (`J_SwiGLU(0) = 0`, not `0.5 W_down W_up`).
19. `bipartite_swiglu_exact_equilibrium`: Proves Formulation 3B reproduces `x + SwiGLU(x)` identically.
20. `deq_resolvent_exact_inversion` & `naive_deq_resolvent_error`:
    Proves `W_DEQ = 1 - (1 + W_eff)⁻¹` yields `(1 - W_DEQ)⁻¹ = 1 + W_eff`, whereas naive `W_DEQ = W_eff`
    incurs error `W_eff^2 * (1 - W_eff)⁻¹` (F6a).
-/

namespace ONNGeometry.SwiGLUAndResolvent

open Matrix

/-- Sigmoid `σ(u) = (1 + exp(-u))⁻¹`. -/
noncomputable def sigmoid (u : ℝ) : ℝ :=
  (1 + Real.exp (-u))⁻¹

/-- SiLU / Swish activation `SiLU(u) = u * σ(u)`. -/
noncomputable def silu (u : ℝ) : ℝ :=
  u * sigmoid u

lemma hasDerivAt_sigmoid (u : ℝ) :
    HasDerivAt sigmoid (Real.exp (-u) / (1 + Real.exp (-u)) ^ 2) u := by
  have hpos : 1 + Real.exp (-u) ≠ 0 := by positivity
  have h1 : HasDerivAt (fun t : ℝ => 1 + Real.exp (-t)) (-Real.exp (-u)) u := by
    have he : HasDerivAt (fun t : ℝ => Real.exp (-t)) (Real.exp (-u) * (-1)) u :=
      (hasDerivAt_neg u).exp
    simpa using he.const_add (1 : ℝ)
  have h2 : HasDerivAt (fun t : ℝ => (1 + Real.exp (-t))⁻¹)
      (-(-Real.exp (-u)) / (1 + Real.exp (-u)) ^ 2) u := h1.fun_inv hpos
  change HasDerivAt (fun t : ℝ => (1 + Real.exp (-t))⁻¹) (Real.exp (-u) / (1 + Real.exp (-u)) ^ 2) u
  simpa [neg_neg] using h2

/-- Theorem 18a: `SiLU(0) = 0` and `SiLU'(0) = 1/2` (source note confused these two!). -/
theorem silu_zero_and_deriv :
    silu 0 = 0 ∧ HasDerivAt silu (1 / 2 : ℝ) 0 := by
  constructor
  · simp [silu]
  · have hmul : HasDerivAt (fun t : ℝ => t * sigmoid t)
        (1 * sigmoid 0 + 0 * (Real.exp (-0) / (1 + Real.exp (-0)) ^ 2)) 0 :=
      (hasDerivAt_id (0 : ℝ)).fun_mul (hasDerivAt_sigmoid 0)
    have hval : (1 : ℝ) * sigmoid 0 + 0 * (Real.exp (-0) / (1 + Real.exp (-0)) ^ 2) = 1 / 2 := by
      simp [sigmoid]
      norm_num
    rw [hval] at hmul
    exact hmul

/-- SwiGLU layer on `ℝ^d` with hidden dimension `m`:
    `SwiGLU(x) = W_down (SiLU(W_gate x) ⊙ (W_up x))`. -/
noncomputable def swiglu {d m : Type*} [Fintype d] [Fintype m]
    (W_gate W_up : Matrix m d ℝ) (W_down : Matrix d m ℝ) (x : d → ℝ) : d → ℝ :=
  W_down.mulVec (fun j => silu (W_gate.mulVec x j) * (W_up.mulVec x j))

/-- Theorem 18b (Counterexample to F5a): The Fréchet derivative of SwiGLU at `x = 0`
    is identically `0` (NOT `0.5 * W_down * W_up`). -/
theorem swiglu_fderiv_at_zero_is_zero
    {d m : Type*} [Fintype d] [Fintype m]
    (W_gate W_up : Matrix m d ℝ) (W_down : Matrix d m ℝ) :
    HasFDerivAt (swiglu W_gate W_up W_down) (0 : (d → ℝ) →L[ℝ] (d → ℝ)) 0 := by
  -- Show each hidden coordinate h_j(x) = silu((W_gate *ᵥ x) j) * ((W_up *ᵥ x) j) has derivative 0 at 0.
  let L_gate : (d → ℝ) →L[ℝ] (m → ℝ) := (Matrix.mulVecLin W_gate).toContinuousLinearMap
  let L_up : (d → ℝ) →L[ℝ] (m → ℝ) := (Matrix.mulVecLin W_up).toContinuousLinearMap
  let L_down : (m → ℝ) →L[ℝ] (d → ℝ) := (Matrix.mulVecLin W_down).toContinuousLinearMap
  have h_hid : HasFDerivAt
      (fun x : d → ℝ => fun j : m => silu (L_gate x j) * L_up x j)
      (0 : (d → ℝ) →L[ℝ] (m → ℝ)) 0 := by
    have h0pi : (0 : (d → ℝ) →L[ℝ] (m → ℝ)) = ContinuousLinearMap.pi (fun _ => 0) := by
      ext x j
      simp
    rw [h0pi, hasFDerivAt_pi]
    intro j
    let proj_j : (m → ℝ) →L[ℝ] ℝ := ContinuousLinearMap.proj j
    have hg : HasFDerivAt (fun x : d → ℝ => L_gate x j) (proj_j.comp L_gate) 0 :=
      (proj_j.comp L_gate).hasFDerivAt
    have hu : HasFDerivAt (fun x : d → ℝ => L_up x j) (proj_j.comp L_up) 0 :=
      (proj_j.comp L_up).hasFDerivAt
    have h0 : L_gate 0 j = 0 := by simp
    have hsilu : HasDerivAt silu (1 / 2 : ℝ) (L_gate 0 j) := by
      rw [h0]
      exact silu_zero_and_deriv.2
    have hcomp : HasFDerivAt (fun x : d → ℝ => silu (L_gate x j))
        ((1 / 2 : ℝ) • (proj_j.comp L_gate)) 0 := by
      have h := hsilu.comp_hasFDerivAt (0 : d → ℝ) hg
      simpa [Function.comp_def] using h
    have hprod := hcomp.fun_mul hu
    have h0g : silu (L_gate 0 j) = 0 := by simp [h0, silu]
    have h0u : L_up 0 j = 0 := by simp
    simpa [h0, silu_zero_and_deriv.1, h0u] using hprod
  have h_all := (L_down.hasFDerivAt).comp 0 h_hid
  simpa [swiglu, L_gate, L_up, L_down] using h_all

/-- Theorem 19 (Certifies Formulation 3B — Lossless Bipartite SwiGLU Equilibrium):
    If `-s_hid + SiLU(W_gate x) ⊙ (W_up x) = 0` and `-s_vis + W_down s_hid + x = 0`,
    then `s_vis = x + SwiGLU(x)` identically. -/
theorem bipartite_swiglu_exact_equilibrium
    {d m : Type*} [Fintype d] [Fintype m]
    (W_gate W_up : Matrix m d ℝ) (W_down : Matrix d m ℝ)
    (x s_vis : d → ℝ) (s_hid : m → ℝ)
    (h_hid : -s_hid + (fun j => silu (W_gate.mulVec x j) * (W_up.mulVec x j)) = 0)
    (h_vis : -s_vis + W_down.mulVec s_hid + x = 0) :
    s_vis = x + swiglu W_gate W_up W_down x := by
  have hs_hid : s_hid = fun j => silu (W_gate.mulVec x j) * (W_up.mulVec x j) := by
    have := eq_of_sub_eq_zero (by simpa [sub_eq_add_neg, add_comm] using h_hid)
    exact this.symm
  have hs_vis : s_vis = W_down.mulVec s_hid + x := by
    have h1 : -s_vis + (W_down.mulVec s_hid + x) = 0 := by simpa [add_assoc] using h_vis
    exact (eq_of_sub_eq_zero (by simpa [sub_eq_add_neg, add_comm] using h1)).symm
  rw [hs_vis, hs_hid, add_comm]
  rfl

/-- Theorem 20a (Certifies F6a — Exact DEQ Resolvent Inversion):
    If `1 + W_eff` has two-sided inverse `Inv`, setting `W_DEQ := 1 - Inv` gives
    `(1 - W_DEQ) * (1 + W_eff) = 1` and `(1 + W_eff) * (1 - W_DEQ) = 1`. -/
theorem deq_resolvent_exact_inversion
    {d : Type*} [Fintype d] [DecidableEq d]
    (W_eff Inv : Matrix d d ℝ)
    (hL : Inv * (1 + W_eff) = 1) (hR : (1 + W_eff) * Inv = 1) :
    let W_DEQ := (1 : Matrix d d ℝ) - Inv
    (1 - W_DEQ) * (1 + W_eff) = 1 ∧ (1 + W_eff) * (1 - W_DEQ) = 1 := by
  simp only [sub_sub_cancel]
  exact ⟨hL, hR⟩

/-- Theorem 20b (Quantifies Naive DEQ Resolvent Mismatch):
    If `(1 - W_eff) * R = 1`, then the discrepancy between DEQ equilibrium `R` and
    explicit residual `1 + W_eff` is `R - (1 + W_eff) = (W_eff * W_eff) * R`. -/
theorem naive_deq_resolvent_error
    {d : Type*} [Fintype d] [DecidableEq d]
    (W_eff R : Matrix d d ℝ)
    (hL : (1 - W_eff) * R = 1) :
    R - (1 + W_eff) = (W_eff * W_eff) * R := by
  have h1 : R - W_eff * R = 1 := by simpa [sub_mul, one_mul] using hL
  have hR : R = 1 + W_eff * R := by
    calc R = (R - W_eff * R) + W_eff * R := by abel
      _ = 1 + W_eff * R := by rw [h1]
  calc R - (1 + W_eff)
      = (1 + W_eff * R) - (1 + W_eff) := by rw [← hR]
    _ = W_eff * R - W_eff := by abel
    _ = W_eff * (1 + W_eff * R) - W_eff := by rw [← hR]
    _ = (W_eff * 1 + W_eff * (W_eff * R)) - W_eff := by rw [mul_add]
    _ = (W_eff + (W_eff * W_eff) * R) - W_eff := by rw [mul_one, Matrix.mul_assoc]
    _ = (W_eff * W_eff) * R := by abel

end ONNGeometry.SwiGLUAndResolvent
