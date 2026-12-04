# `ONNGeometry` — Lean 4 + Mathlib4 Verification Project

> **Build Status:** **100% KERNEL-CHECKED (`0 sorry`, `0` custom axioms)** on Lean `v4.36.0` + Mathlib4 `v4.36.0`. All 6 modules (31 named theorems across Gates `L1`–`L4`) compile cleanly under `lake build` and depend strictly on Lean's standard logical axioms (`propext`, `Classical.choice`, `Quot.sound`), audited in [`proofs/lean4_axioms_receipt.txt`](../proofs/lean4_axioms_receipt.txt).

See [`01-lean4-formal-verification-plan.md`](../01-lean4-formal-verification-plan.md) for the full theorem roadmap and flaw-to-theorem traceability matrix.

## Verified Modules

| Gate | Module | Theorems Verified | Status |
|---|---|---|---|
| `L1` | [`ONNGeometry/WidelyLinear.lean`](ONNGeometry/WidelyLinear.lean) | 5 (`widely_linear_equiv_real`, `widely_linear_roundtrip`, `u1_equivariance_iff_B_zero`, `hermitian_outer_diff_is_hermitian`, `symmetric_outer_diff_is_symmetric`) | ✅ Kernel-checked |
| `L1` | [`ONNGeometry/OnlinePlasticity.lean`](ONNGeometry/OnlinePlasticity.lean) | 2 (`homeostatic_norm_invariant`, `rls_rank1_scalar_bound`) | ✅ Kernel-checked |
| `L2` | [`ONNGeometry/Procrustes.lean`](ONNGeometry/Procrustes.lean) | 5 (`procrustes_frobenius_expansion`, `forward_reverse_scale_product_le_one`, `stiefel_preserves_dot_product`, `isometric_bridge_roundtrip`, `basis_conjugation_iff`) | ✅ Kernel-checked |
| `L2` | [`ONNGeometry/SwiGLUAndResolvent.lean`](ONNGeometry/SwiGLUAndResolvent.lean) | 5 (`silu_zero_and_deriv`, `swiglu_fderiv_at_zero_is_zero`, `bipartite_swiglu_exact_equilibrium`, `deq_resolvent_exact_inversion`, `naive_deq_resolvent_error`) | ✅ Kernel-checked |
| `L3` | [`ONNGeometry/StuartLandauJacobian.lean`](ONNGeometry/StuartLandauJacobian.lean) | 7 (`phi2_hasFDerivAt`, `dphi2_symm_and_contractive`, `intrinsicSL_hasFDerivAt`, `intrinsicSL_jacobian_transpose`, `bifurcation_counterexample_F3`, `nonzero_omega_only_zero_equilibrium`, `unique_equilibrium_of_strictly_dissipative`) | ✅ Kernel-checked |
| `L4` | [`ONNGeometry/AsymEP.lean`](ONNGeometry/AsymEP.lean) | 7 (`constant_curl_fix_breaks_zero_loss`, `half_antisym_gives_symm_not_transpose`, `ift_adjoint_gradient`, `asymep_nudged_jacobian_is_transpose`, `asymep_tangent_solves_adjoint`, `centered_difference_cubic_remainder`, `centered_difference_second_order`) | ✅ Kernel-checked |

## Reproduce Locally

```bash
cd lean
lake exe cache get
lake build
lake env lean AuditAxioms.lean
```
