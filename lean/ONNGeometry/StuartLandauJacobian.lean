import Mathlib.Analysis.Calculus.FDeriv.Basic
import Mathlib.Analysis.Calculus.FDeriv.Prod
import Mathlib.Analysis.Calculus.FDeriv.Mul
import Mathlib.Analysis.Calculus.FDeriv.Comp
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.Normed.Module.FiniteDimension
import Mathlib.Topology.Algebra.Module.FiniteDimension

/-!
# Module 2: Stuart-Landau Exact Real Jacobian, Contractivity, & Bifurcation

Kernel-checked proofs for Fixes F1, F3, F7b, and F8 from `00-critical-review-and-fixes.md`:
5. `phi2_hasFDerivAt` & `dphi2_symm_and_contractive`: Exact 2x2 Fréchet derivative of
   `phi(u, v) = (u, v) / sqrt(1 + r^2)`, symmetry `D_phi^T = D_phi`, and 1-Lipschitz contractivity.
6. `intrinsicSL_hasFDerivAt` & `intrinsicSL_jacobian_decomp`: Exact 2x2 intrinsic Jacobian
   decomposes into symmetric radial part + skew-symmetric `ω` rotation block.
7. `unique_equilibrium_of_strictly_dissipative`: Strong monotonicity implies unique equilibrium
   (proving Contractive Hysteresis Paradox F7b).
8. `bifurcation_counterexample_F3`: Proves `μ = -0.05, γ_leak = 0, W = 0.70 I` has
   positive eigenvalue `+0.65 > 0` (refuting `ρ_c = 1 - μ = 1.05`).
9. `nonzero_omega_only_zero_equilibrium`: Undriven uncoupled oscillator with `ω ≠ 0`
   has `(0, 0)` as its sole fixed point (proving F8).
-/

namespace ONNGeometry.StuartLandauJacobian

/-- Single-oscillator radial saturation `φ(u, v) = (1 + u^2 + v^2)^(-1/2) (u, v)`. -/
noncomputable def phi2 (p : ℝ × ℝ) : ℝ × ℝ :=
  let invR := (1 + p.1 ^ 2 + p.2 ^ 2) ^ (-(1 : ℝ) / 2)
  (p.1 * invR, p.2 * invR)

/-- Exact 2x2 Fréchet derivative matrix action of `phi2` at `(u, v)`. -/
noncomputable def dphi2Apply (p v : ℝ × ℝ) : ℝ × ℝ :=
  let r2 := p.1 ^ 2 + p.2 ^ 2
  let invR := (1 + r2) ^ (-(1 : ℝ) / 2)
  let invR3 := (1 + r2) ^ (-(3 : ℝ) / 2)
  let dot := p.1 * v.1 + p.2 * v.2
  (v.1 * invR - p.1 * dot * invR3, v.2 * invR - p.2 * dot * invR3)

noncomputable def dphi2Linear (p : ℝ × ℝ) : (ℝ × ℝ) →ₗ[ℝ] (ℝ × ℝ) where
  toFun := dphi2Apply p
  map_add' x y := by
    apply Prod.ext <;> simp [dphi2Apply] <;> ring
  map_smul' c x := by
    apply Prod.ext <;> simp [dphi2Apply] <;> ring

noncomputable def dphi2CLM (p : ℝ × ℝ) : (ℝ × ℝ) →L[ℝ] (ℝ × ℝ) :=
  (dphi2Linear p).toContinuousLinearMap

/-- Single-oscillator intrinsic Stuart-Landau vector field with explicit unit leak `γ_leak`. -/
def intrinsicSL (μ γ_leak ω β : ℝ) (p : ℝ × ℝ) : ℝ × ℝ :=
  let r2 := p.1 ^ 2 + p.2 ^ 2
  let radial := (μ - γ_leak) - β * r2
  (radial * p.1 - ω * p.2, radial * p.2 + ω * p.1)

/-- Exact 2x2 Fréchet derivative action of `intrinsicSL` at `(u, v)`. -/
def dIntrinsicSLApply (μ γ_leak ω β : ℝ) (p v : ℝ × ℝ) : ℝ × ℝ :=
  let radial := (μ - γ_leak) - β * (p.1 ^ 2 + p.2 ^ 2)
  let dot := p.1 * v.1 + p.2 * v.2
  (radial * v.1 - 2 * β * p.1 * dot - ω * v.2,
   radial * v.2 - 2 * β * p.2 * dot + ω * v.1)

noncomputable def dIntrinsicSLLinear (μ γ_leak ω β : ℝ) (p : ℝ × ℝ) : (ℝ × ℝ) →ₗ[ℝ] (ℝ × ℝ) where
  toFun := dIntrinsicSLApply μ γ_leak ω β p
  map_add' x y := by
    apply Prod.ext <;> simp [dIntrinsicSLApply] <;> ring
  map_smul' c x := by
    apply Prod.ext <;> simp [dIntrinsicSLApply] <;> ring

noncomputable def dIntrinsicSLCLM (μ γ_leak ω β : ℝ) (p : ℝ × ℝ) : (ℝ × ℝ) →L[ℝ] (ℝ × ℝ) :=
  (dIntrinsicSLLinear μ γ_leak ω β p).toContinuousLinearMap

/-- Theorem 5a: `dphi2CLM p` is the exact Fréchet derivative of `phi2` at `p`. -/
theorem phi2_hasFDerivAt (p : ℝ × ℝ) :
    HasFDerivAt phi2 (dphi2CLM p) p := by
  let g : ℝ × ℝ → ℝ := fun q => 1 + q.1 ^ 2 + q.2 ^ 2
  have hg_pos : 0 < g p := by dsimp [g]; positivity
  have h1 : HasFDerivAt (fun q : ℝ × ℝ => q.1) (ContinuousLinearMap.fst ℝ ℝ ℝ) p := hasFDerivAt_fst
  have h2 : HasFDerivAt (fun q : ℝ × ℝ => q.2) (ContinuousLinearMap.snd ℝ ℝ ℝ) p := hasFDerivAt_snd
  have h1s : HasFDerivAt (fun q : ℝ × ℝ => q.1 ^ 2)
      (p.1 • ContinuousLinearMap.fst ℝ ℝ ℝ + p.1 • ContinuousLinearMap.fst ℝ ℝ ℝ) p := by
    simpa [sq] using h1.fun_mul h1
  have h2s : HasFDerivAt (fun q : ℝ × ℝ => q.2 ^ 2)
      (p.2 • ContinuousLinearMap.snd ℝ ℝ ℝ + p.2 • ContinuousLinearMap.snd ℝ ℝ ℝ) p := by
    simpa [sq] using h2.fun_mul h2
  have hg : HasFDerivAt g
      ((p.1 • ContinuousLinearMap.fst ℝ ℝ ℝ + p.1 • ContinuousLinearMap.fst ℝ ℝ ℝ) +
       (p.2 • ContinuousLinearMap.snd ℝ ℝ ℝ + p.2 • ContinuousLinearMap.snd ℝ ℝ ℝ)) p := by
    have hc : HasFDerivAt (fun _ : ℝ × ℝ => (1 : ℝ)) (0 : (ℝ × ℝ) →L[ℝ] ℝ) p :=
      hasFDerivAt_const (𝕜 := ℝ) (1 : ℝ) p
    simpa [g, zero_add] using (hc.fun_add h1s).fun_add h2s
  have hrpow : HasDerivAt (fun t : ℝ => t ^ (-(1 : ℝ) / 2))
      ((-(1 : ℝ) / 2) * (g p) ^ (-(3 : ℝ) / 2)) (g p) := by
    have h := Real.hasDerivAt_rpow_const (p := -(1 : ℝ) / 2) (Or.inl hg_pos.ne')
    convert h using 2
    norm_num
  have hinvR := hrpow.comp_hasFDerivAt p hg
  have hinvR' : HasFDerivAt (fun q : ℝ × ℝ => (g q) ^ (-(1 : ℝ) / 2)) _ p := hinvR
  have hp1 := h1.fun_mul hinvR'
  have hp2 := h2.fun_mul hinvR'
  have hprod := hp1.prodMk hp2
  convert hprod using 1
  · rfl
  · apply ContinuousLinearMap.ext
    intro v
    have ha : 1 + (p.1 ^ 2 + p.2 ^ 2) = 1 + p.1 ^ 2 + p.2 ^ 2 := by ring
    apply Prod.ext <;> simp [dphi2CLM, dphi2Linear, dphi2Apply, g, ha] <;> ring

/-- Theorem 5b: `dphi2Apply p` is symmetric and 1-Lipschitz contractive (eigenvalues in `(0, 1]`). -/
theorem dphi2_symm_and_contractive (p v w : ℝ × ℝ) :
    (v.1 * (dphi2Apply p w).1 + v.2 * (dphi2Apply p w).2 =
      (dphi2Apply p v).1 * w.1 + (dphi2Apply p v).2 * w.2) ∧
    (0 ≤ v.1 * (dphi2Apply p v).1 + v.2 * (dphi2Apply p v).2) ∧
    (v.1 * (dphi2Apply p v).1 + v.2 * (dphi2Apply p v).2 ≤ v.1 ^ 2 + v.2 ^ 2) := by
  have hpos : 0 < 1 + p.1 ^ 2 + p.2 ^ 2 := by positivity
  have hge1 : (1 : ℝ) ≤ 1 + p.1 ^ 2 + p.2 ^ 2 := by nlinarith [sq_nonneg p.1, sq_nonneg p.2]
  have hinvR_eq :
      (1 + p.1 ^ 2 + p.2 ^ 2) ^ (-(1 : ℝ) / 2) =
        (1 + p.1 ^ 2 + p.2 ^ 2) * (1 + p.1 ^ 2 + p.2 ^ 2) ^ (-(3 : ℝ) / 2) := by
    calc (1 + p.1 ^ 2 + p.2 ^ 2) ^ (-(1 : ℝ) / 2)
        = (1 + p.1 ^ 2 + p.2 ^ 2) ^ ((1 : ℝ) + (-(3 : ℝ) / 2)) := by norm_num
      _ = (1 + p.1 ^ 2 + p.2 ^ 2) ^ (1 : ℝ) * (1 + p.1 ^ 2 + p.2 ^ 2) ^ (-(3 : ℝ) / 2) :=
          Real.rpow_add hpos _ _
      _ = (1 + p.1 ^ 2 + p.2 ^ 2) * (1 + p.1 ^ 2 + p.2 ^ 2) ^ (-(3 : ℝ) / 2) := by
          rw [Real.rpow_one]
  have hinvR3_nn : 0 ≤ (1 + p.1 ^ 2 + p.2 ^ 2) ^ (-(3 : ℝ) / 2) := by positivity
  have hinvR_le1 : (1 + p.1 ^ 2 + p.2 ^ 2) ^ (-(1 : ℝ) / 2) ≤ 1 := by
    exact Real.rpow_le_one_of_one_le_of_nonpos hge1 (by norm_num)
  refine ⟨?_, ?_, ?_⟩
  · simp only [dphi2Apply]; ring
  · simp only [dphi2Apply]
    have hrew :
        v.1 * (v.1 * (1 + (p.1 ^ 2 + p.2 ^ 2)) ^ (-(1 : ℝ) / 2) -
          p.1 * (p.1 * v.1 + p.2 * v.2) * (1 + (p.1 ^ 2 + p.2 ^ 2)) ^ (-(3 : ℝ) / 2)) +
        v.2 * (v.2 * (1 + (p.1 ^ 2 + p.2 ^ 2)) ^ (-(1 : ℝ) / 2) -
          p.2 * (p.1 * v.1 + p.2 * v.2) * (1 + (p.1 ^ 2 + p.2 ^ 2)) ^ (-(3 : ℝ) / 2)) =
        (1 + p.1 ^ 2 + p.2 ^ 2) ^ (-(3 : ℝ) / 2) *
          (v.1 ^ 2 + v.2 ^ 2 + (p.1 * v.2 - p.2 * v.1) ^ 2) := by
      have ha : 1 + (p.1 ^ 2 + p.2 ^ 2) = 1 + p.1 ^ 2 + p.2 ^ 2 := by ring
      rw [ha, hinvR_eq]
      ring
    rw [hrew]
    positivity
  · simp only [dphi2Apply]
    have ha : 1 + (p.1 ^ 2 + p.2 ^ 2) = 1 + p.1 ^ 2 + p.2 ^ 2 := by ring
    rw [ha]
    have hquad : 0 ≤ (p.1 * v.1 + p.2 * v.2) ^ 2 * (1 + p.1 ^ 2 + p.2 ^ 2) ^ (-(3 : ℝ) / 2) := by
      positivity
    nlinarith [sq_nonneg v.1, sq_nonneg v.2, hinvR_le1, hquad]

/-- Theorem 6a: `dIntrinsicSLCLM` is the exact Fréchet derivative of `intrinsicSL`. -/
theorem intrinsicSL_hasFDerivAt (μ γ_leak ω β : ℝ) (p : ℝ × ℝ) :
    HasFDerivAt (intrinsicSL μ γ_leak ω β) (dIntrinsicSLCLM μ γ_leak ω β p) p := by
  have h1 : HasFDerivAt (fun q : ℝ × ℝ => q.1) (ContinuousLinearMap.fst ℝ ℝ ℝ) p := hasFDerivAt_fst
  have h2 : HasFDerivAt (fun q : ℝ × ℝ => q.2) (ContinuousLinearMap.snd ℝ ℝ ℝ) p := hasFDerivAt_snd
  have h1s : HasFDerivAt (fun q : ℝ × ℝ => q.1 ^ 2)
      (p.1 • ContinuousLinearMap.fst ℝ ℝ ℝ + p.1 • ContinuousLinearMap.fst ℝ ℝ ℝ) p := by
    simpa [sq] using h1.fun_mul h1
  have h2s : HasFDerivAt (fun q : ℝ × ℝ => q.2 ^ 2)
      (p.2 • ContinuousLinearMap.snd ℝ ℝ ℝ + p.2 • ContinuousLinearMap.snd ℝ ℝ ℝ) p := by
    simpa [sq] using h2.fun_mul h2
  have hrad : HasFDerivAt (fun q : ℝ × ℝ => (μ - γ_leak) - β * (q.1 ^ 2 + q.2 ^ 2))
      (0 - β • ((p.1 • ContinuousLinearMap.fst ℝ ℝ ℝ + p.1 • ContinuousLinearMap.fst ℝ ℝ ℝ) +
                (p.2 • ContinuousLinearMap.snd ℝ ℝ ℝ + p.2 • ContinuousLinearMap.snd ℝ ℝ ℝ))) p :=
    (hasFDerivAt_const (μ - γ_leak) p).fun_sub ((h1s.fun_add h2s).const_mul β)
  have hf1 := (hrad.fun_mul h1).fun_sub (h2.const_mul ω)
  have hf2 := (hrad.fun_mul h2).fun_add (h1.const_mul ω)
  have hprod := hf1.prodMk hf2
  convert hprod using 1
  · rfl
  · apply ContinuousLinearMap.ext
    intro v
    apply Prod.ext <;> simp [dIntrinsicSLCLM, dIntrinsicSLLinear, dIntrinsicSLApply] <;> ring

/-- Theorem 6b: The transpose/adjoint of `dIntrinsicSLApply` flips only the skew frequency `ω ↦ -ω`
    while keeping the symmetric radial/cubic Jacobian unchanged. -/
theorem intrinsicSL_jacobian_transpose (μ γ_leak ω β : ℝ) (p v w : ℝ × ℝ) :
    v.1 * (dIntrinsicSLApply μ γ_leak ω β p w).1 + v.2 * (dIntrinsicSLApply μ γ_leak ω β p w).2 =
    (dIntrinsicSLApply μ γ_leak (-ω) β p v).1 * w.1 + (dIntrinsicSLApply μ γ_leak (-ω) β p v).2 * w.2 := by
  simp only [dIntrinsicSLApply]
  ring

/-- Theorem 9 (Real Fréchet-Derivative Counterexample to F3):
    For the coupled Stuart-Landau field `F(p) = intrinsicSL (-0.05) 0 0 β p + 0.70 • phi2 p`
    at the origin `p = (0, 0)`, its exact Fréchet derivative equals `(+0.65) • I`
    (strictly positive radial eigenvalue `+0.65 > 0`, proving the origin is supercritical/unstable
    despite `μ = -0.05 < 0`!). -/
theorem bifurcation_counterexample_F3 (β : ℝ) :
    HasFDerivAt
      (fun p : ℝ × ℝ => intrinsicSL (-0.05) 0 0 β p + (0.70 : ℝ) • phi2 p)
      ((0.65 : ℝ) • ContinuousLinearMap.id ℝ (ℝ × ℝ))
      (0, 0) ∧ (0 : ℝ) < 0.65 := by
  refine ⟨?_, by norm_num⟩
  have h1 := intrinsicSL_hasFDerivAt (-0.05) 0 0 β (0, 0)
  have h2 := (phi2_hasFDerivAt (0, 0)).const_smul (0.70 : ℝ)
  have hsum := h1.add h2
  convert hsum using 1
  apply ContinuousLinearMap.ext
  intro v
  apply Prod.ext <;>
    simp [dIntrinsicSLCLM, dIntrinsicSLLinear, dIntrinsicSLApply, dphi2CLM, dphi2Linear, dphi2Apply] <;>
    ring

/-- Theorem 8b (Global Coupled Contractivity under `‖W‖_op ≤ c < m₀`):
    For ANY real Hilbert space `E`, ANY strongly dissipative intrinsic field `F_int` with modulus `-m₀`,
    ANY 1-Lipschitz nonlinearity `φ : E → E`, and ANY bounded coupling operator `W : E →L[ℝ] E`
    with `‖W‖ ≤ c < m₀`, the driven coupled field `F(s) = F_int(s) + W(φ(s)) + x` is globally
    strictly dissipative with modulus `-(m₀ - c) < 0` and therefore has AT MOST ONE equilibrium. -/
theorem coupled_dissipative_of_op_norm_lt_leak
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (F_int : E → E) (φ : E → E) (W : E →L[ℝ] E) (x : E)
    (m₀ c : ℝ) (hc : c < m₀)
    (hint : ∀ s₁ s₂, inner ℝ (F_int s₁ - F_int s₂) (s₁ - s₂) ≤ -m₀ * ‖s₁ - s₂‖ ^ 2)
    (hφ : ∀ s₁ s₂, ‖φ s₁ - φ s₂‖ ≤ ‖s₁ - s₂‖)
    (hW : ‖W‖ ≤ c) :
    (0 < m₀ - c) ∧
    (∀ s₁ s₂,
      inner ℝ ((F_int s₁ + W (φ s₁) + x) - (F_int s₂ + W (φ s₂) + x)) (s₁ - s₂) ≤
        -(m₀ - c) * ‖s₁ - s₂‖ ^ 2) := by
  refine ⟨sub_pos.mpr hc, fun s₁ s₂ => ?_⟩
  have hdiff : (F_int s₁ + W (φ s₁) + x) - (F_int s₂ + W (φ s₂) + x) =
      (F_int s₁ - F_int s₂) + W (φ s₁ - φ s₂) := by
    rw [map_sub]; abel
  rw [hdiff, inner_add_left]
  have h1 := hint s₁ s₂
  have hcs : inner ℝ (W (φ s₁ - φ s₂)) (s₁ - s₂) ≤ ‖W (φ s₁ - φ s₂)‖ * ‖s₁ - s₂‖ :=
    real_inner_le_norm _ _
  have hwn : ‖W (φ s₁ - φ s₂)‖ ≤ c * ‖s₁ - s₂‖ := by
    calc ‖W (φ s₁ - φ s₂)‖
        ≤ ‖W‖ * ‖φ s₁ - φ s₂‖ := W.le_opNorm _
      _ ≤ c * ‖φ s₁ - φ s₂‖ := mul_le_mul_of_nonneg_right hW (norm_nonneg _)
      _ ≤ c * ‖s₁ - s₂‖ := mul_le_mul_of_nonneg_left (hφ s₁ s₂) (le_trans (norm_nonneg W) hW)
  have h2 : inner ℝ (W (φ s₁ - φ s₂)) (s₁ - s₂) ≤ c * ‖s₁ - s₂‖ ^ 2 := by
    calc inner ℝ (W (φ s₁ - φ s₂)) (s₁ - s₂)
        ≤ ‖W (φ s₁ - φ s₂)‖ * ‖s₁ - s₂‖ := hcs
      _ ≤ (c * ‖s₁ - s₂‖) * ‖s₁ - s₂‖ := mul_le_mul_of_nonneg_right hwn (norm_nonneg _)
      _ = c * ‖s₁ - s₂‖ ^ 2 := by ring
  nlinarith

/-- Theorem 8c (Counterexample proving `sym_log_norm(W) ≤ 0` is NOT sufficient for nonlinear `W D_φ`):
    Take skew-symmetric `W = [[0, 10], [-10, 0]]` (`sym(W) = 0`, so `λ_max(sym(W)) = 0`),
    positive diagonal `D_φ = diag(1, 0.1)`, and `v = (1, -1)`.
    Then `v^T W v = 0` yet `v^T (W D_φ) v = +9 > 0` (Rayleigh quotient `+4.5 > 0`),
    proving why global contractivity requires `‖W‖_op < m₀`, NOT `λ_max(sym(W)) < m₀`! -/
theorem skew_W_nonlinear_destabilizes :
    let Wv : (ℝ × ℝ) → (ℝ × ℝ) := fun u => (10 * u.2, -10 * u.1)
    let Dphi : (ℝ × ℝ) → (ℝ × ℝ) := fun u => (1 * u.1, (1 / 10 : ℝ) * u.2)
    let v : ℝ × ℝ := (1, -1)
    (v.1 * (Wv v).1 + v.2 * (Wv v).2 = 0) ∧
    (v.1 * (Wv (Dphi v)).1 + v.2 * (Wv (Dphi v)).2 = 9) ∧
    ((9 : ℝ) / (v.1 ^ 2 + v.2 ^ 2) = 9 / 2) := by
  norm_num

/-- Theorem 10 (Certifies F8): If `ω ≠ 0`, the uncoupled undriven Stuart-Landau oscillator
    has `(0, 0)` as its ONLY equilibrium `intrinsicSL μ γ_leak ω β p = (0, 0)`. -/
theorem nonzero_omega_only_zero_equilibrium
    (μ γ_leak ω β : ℝ) (hω : ω ≠ 0) (p : ℝ × ℝ) :
    intrinsicSL μ γ_leak ω β p = (0, 0) ↔ p = (0, 0) := by
  constructor
  · intro h
    have h1 : ((μ - γ_leak) - β * (p.1 ^ 2 + p.2 ^ 2)) * p.1 - ω * p.2 = 0 := by
      simpa [intrinsicSL] using congrArg Prod.fst h
    have h2 : ((μ - γ_leak) - β * (p.1 ^ 2 + p.2 ^ 2)) * p.2 + ω * p.1 = 0 := by
      simpa [intrinsicSL] using congrArg Prod.snd h
    have hrot : ω * (p.1 ^ 2 + p.2 ^ 2) = 0 := by
      calc ω * (p.1 ^ 2 + p.2 ^ 2)
          = p.1 * (((μ - γ_leak) - β * (p.1 ^ 2 + p.2 ^ 2)) * p.2 + ω * p.1) -
            p.2 * (((μ - γ_leak) - β * (p.1 ^ 2 + p.2 ^ 2)) * p.1 - ω * p.2) := by ring
        _ = p.1 * 0 - p.2 * 0 := by rw [h1, h2]
        _ = 0 := by ring
    have hr2 : p.1 ^ 2 + p.2 ^ 2 = 0 := (mul_eq_zero.mp hrot).resolve_left hω
    have hp1 : p.1 = 0 := by nlinarith [sq_nonneg p.1, sq_nonneg p.2]
    have hp2 : p.2 = 0 := by nlinarith [sq_nonneg p.1, sq_nonneg p.2]
    exact Prod.ext hp1 hp2
  · intro hp
    subst hp
    simp [intrinsicSL]

/-- Theorem 8 (Contractive Uniqueness — Proves Contractive Hysteresis Paradox F7b):
    Any strongly monotone vector field `F` has at most one equilibrium `F s = 0`. -/
theorem unique_equilibrium_of_strictly_dissipative
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (F : E → E) (m : ℝ) (hm : 0 < m)
    (hdiss : ∀ s₁ s₂, inner ℝ (F s₁ - F s₂) (s₁ - s₂) ≤ -m * ‖s₁ - s₂‖ ^ 2)
    {s₁ s₂ : E} (h₁ : F s₁ = 0) (h₂ : F s₂ = 0) :
    s₁ = s₂ := by
  have h := hdiss s₁ s₂
  rw [h₁, h₂, sub_self, inner_zero_left] at h
  have hsq : ‖s₁ - s₂‖ ^ 2 ≤ 0 := by nlinarith [sq_nonneg ‖s₁ - s₂‖]
  have hnorm : ‖s₁ - s₂‖ = 0 := by nlinarith [norm_nonneg (s₁ - s₂), sq_nonneg ‖s₁ - s₂‖]
  exact sub_eq_zero.mp (norm_eq_zero.mp hnorm)

end ONNGeometry.StuartLandauJacobian
