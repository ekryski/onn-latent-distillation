import ONNGeometry

-- Gate L1: Widely-Linear Algebra & Online Plasticity
#print axioms ONNGeometry.WidelyLinear.widely_linear_equiv_real
#print axioms ONNGeometry.WidelyLinear.widely_linear_roundtrip
#print axioms ONNGeometry.WidelyLinear.u1_equivariance_iff_B_zero
#print axioms ONNGeometry.WidelyLinear.hermitian_outer_diff_is_hermitian
#print axioms ONNGeometry.WidelyLinear.symmetric_outer_diff_is_symmetric
#print axioms ONNGeometry.OnlinePlasticity.homeostatic_norm_invariant
#print axioms ONNGeometry.OnlinePlasticity.rls_rank1_scalar_bound

-- Gate L2: Procrustes, Stiefel, SwiGLU, Bipartite, & DEQ Resolvent
#print axioms ONNGeometry.Procrustes.procrustes_frobenius_expansion
#print axioms ONNGeometry.Procrustes.forward_reverse_scale_product_le_one
#print axioms ONNGeometry.Procrustes.stiefel_preserves_dot_product
#print axioms ONNGeometry.Procrustes.isometric_bridge_roundtrip
#print axioms ONNGeometry.Procrustes.basis_conjugation_iff
#print axioms ONNGeometry.SwiGLUAndResolvent.silu_zero_and_deriv
#print axioms ONNGeometry.SwiGLUAndResolvent.swiglu_fderiv_at_zero_is_zero
#print axioms ONNGeometry.SwiGLUAndResolvent.bipartite_swiglu_exact_equilibrium
#print axioms ONNGeometry.SwiGLUAndResolvent.deq_resolvent_exact_inversion
#print axioms ONNGeometry.SwiGLUAndResolvent.naive_deq_resolvent_error

-- Gate L3: Stuart-Landau Exact Jacobian, Contractivity, & Bifurcation
#print axioms ONNGeometry.StuartLandauJacobian.phi2_hasFDerivAt
#print axioms ONNGeometry.StuartLandauJacobian.dphi2_symm_and_contractive
#print axioms ONNGeometry.StuartLandauJacobian.intrinsicSL_hasFDerivAt
#print axioms ONNGeometry.StuartLandauJacobian.intrinsicSL_jacobian_transpose
#print axioms ONNGeometry.StuartLandauJacobian.bifurcation_counterexample_F3
#print axioms ONNGeometry.StuartLandauJacobian.coupled_dissipative_of_op_norm_lt_leak
#print axioms ONNGeometry.StuartLandauJacobian.skew_W_nonlinear_destabilizes
#print axioms ONNGeometry.StuartLandauJacobian.nonzero_omega_only_zero_equilibrium
#print axioms ONNGeometry.StuartLandauJacobian.unique_equilibrium_of_strictly_dissipative

-- Gate L4: Exact IFT Adjoint & Centered AsymEP
#print axioms ONNGeometry.AsymEP.constant_curl_fix_breaks_zero_loss
#print axioms ONNGeometry.AsymEP.half_antisym_gives_symm_not_transpose
#print axioms ONNGeometry.AsymEP.ift_adjoint_gradient
#print axioms ONNGeometry.AsymEP.asymep_nudged_jacobian_is_transpose
#print axioms ONNGeometry.AsymEP.asymep_tangent_solves_adjoint
#print axioms ONNGeometry.AsymEP.centered_difference_cubic_remainder
#print axioms ONNGeometry.AsymEP.centered_difference_second_order
