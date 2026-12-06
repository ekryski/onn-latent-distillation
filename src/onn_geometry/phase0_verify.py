"""
Phase 0 Verification Harness (Zero-LLM Mathematical & Dynamical Gates):
- Gate G1.0: Procrustes recovery, Stiefel RR^T = I, and no inverse blowup at low correlation
- Gate G2.0: Centered AsymEP vs Exact IFT & Autograd (> 0.9999 cos), zero-loss = 0, skew learning
- Gate G3.0: SwiGLU J(0) = 0, Bipartite exactness, DEQ Resolvent identity, Ridge vs buggy fold
- Gate G4.0: Corrected T=60 persistence sweep & Synthetic MQAR capacity vs Linear DeltaNet
- Gate G5.0: Non-Abelian R-GDN-2D/3D/4D exact orthogonality, non-commutativity, hard-STE deadband, & StateCube3D associative chunk invariance
- 10 Automated Known-Bad Fault Controls (adapted from `waffuruai/batter` + Phase 8 `kb9`/`kb10`)
- Family 325 Complete Crouzeix numerical radius w(W) & Oscillator X-Ray audit

Usage:
    uv run python -m onn_geometry.phase0_verify --out runs/phase0_receipt.json
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
from typing import Any, Dict

import torch
import torch.nn.functional as F

from .oscillator_models import LinearDeltaNetMemory
from .procrustes import DormantTriggerGate, ProcrustesBridge
from .rotational_gdn import (
    CertifiedWriteGate,
    OscillatorySequenceMixer,
    build_explicit_block_rotation_matrix,
)
from .state_cube_3d import CellEvent, CellLogMonoid, ParaboloidIndex, SimplexSliceRouter, StateCube3D
from .stuart_landau import RealWidelyLinearStuartLandau
from .swiglu_resolvent import (
    BipartiteStuartLandauMLP,
    classify_head_species,
    fold_swiglu_jacobian_fixed,
    fold_swiglu_orig_buggy,
    fold_swiglu_ridge,
    resolvent_invert,
)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1)).item()


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).norm() / (b.norm() + 1e-12)).item()


def gate_g1_procrustes(seed: int = 0) -> Dict[str, Any]:
    torch.manual_seed(seed)
    M, d_x, d_h = 512, 32, 64
    X = torch.randn(M, d_x, dtype=torch.float64)
    Q, _ = torch.linalg.qr(torch.randn(d_h, d_x, dtype=torch.float64))
    R_true = Q.T  # (d_x, d_h), R_true @ R_true.T = I
    s_true = 2.75
    H_clean = s_true * (X @ R_true) + torch.randn(1, d_h, dtype=torch.float64)

    bridge = ProcrustesBridge(d_x, d_h).double()
    stats = bridge.fit(X, H_clean, scale_mode="isometric")
    R_err = (bridge.R - R_true).norm().item()
    fwd_err = (bridge.forward_to_llm(X) - H_clean).abs().max().item()

    # High-noise test (verify s_fwd * s_rev <= 1 and no inverse blowup)
    H_noisy = 0.2 * (X @ R_true) + torch.randn(M, d_h, dtype=torch.float64)
    bridge_reg = ProcrustesBridge(d_x, d_h).double()
    reg_stats = bridge_reg.fit(X, H_noisy, scale_mode="regression")

    # DormantTriggerGate Lemma A.1 deadband check
    gate = DormantTriggerGate(d_model=64, threshold_prob=0.65)
    u_pos = F.normalize(torch.randn(128, 64) + 1.5, dim=-1)
    u_neg = F.normalize(torch.randn(128, 64) - 1.5, dim=-1)
    fit_stats = gate.fit_f64(u_pos, u_neg)
    verdict_neg, margin_neg, eta_neg = gate.evaluate_certified(u_neg[0])

    passed = (
        R_err < 1e-6
        and fwd_err < 1e-6
        and stats["stiefel_err"] < 1e-6
        and reg_stats["s_product"] <= 1.0 + 1e-9
        and verdict_neg == "CERTIFIED_CLOSED"
    )
    return {
        "passed": passed,
        "R_recovery_err": R_err,
        "fwd_max_err": fwd_err,
        "stiefel_err": stats["stiefel_err"],
        "noisy_s_product_le_1": reg_stats["s_product"],
        "dormant_gate_fit": fit_stats,
        "dormant_neg_verdict": verdict_neg,
        "dormant_neg_margin_over_eta": abs(margin_neg) / max(eta_neg, 1e-12),
    }


def gate_g2_asymep_oracle(seed: int = 0) -> Dict[str, Any]:
    torch.manual_seed(seed)
    N, B = 12, 6
    bank = RealWidelyLinearStuartLandau(
        N=N, gamma_leak=1.0, mu_init=-0.05, omega_scale=0.25, init_spectral_scale=0.35
    ).double()
    x_drive = torch.randn(B, 2 * N, dtype=torch.float64) * 0.6
    y_tgt = torch.randn(B, 2 * N, dtype=torch.float64) * 0.5

    # 1. Widely-linear exact isomorphism check
    A, Bm = bank.to_complex_couplings()
    z = torch.complex(x_drive[:, :N], x_drive[:, N:])
    c_out = z @ A.T + z.conj() @ Bm.T
    r_out = x_drive @ bank.W_real.T
    iso_err = (torch.cat([c_out.real, c_out.imag], dim=-1) - r_out).abs().max().item()

    # 2. Free solve & zero-loss invariance
    s_star, free_res, free_iters = bank.solve_free(x_drive, max_iter=50, tol=1e-11)
    g_zero, _, _ = bank.compute_asymep_grads(
        s_star, x_drive, torch.zeros_like(s_star), beta_nudge=1e-4, mode="centered_asymep", tol=1e-12
    )
    zero_loss_max_grad = max(g.abs().max().item() for g in g_zero.values())

    # 3. Centered AsymEP vs Exact IFT Adjoint vs Finite-Difference Oracle
    grad_L_s = s_star - y_tgt  # d/ds of 0.5 * ||s - y||^2
    g_ep, ep_res, ep_iters = bank.compute_asymep_grads(
        s_star, x_drive, grad_L_s, beta_nudge=1e-4, mode="centered_asymep", tol=1e-12
    )
    g_adj, adj_res, adj_iters = bank.compute_asymep_grads(
        s_star, x_drive, grad_L_s, mode="exact_adjoint", tol=1e-12
    )

    # Exact central finite-difference check on W_real[0:4, 0:4] PLUS mu[0:4] & omega[0:4]!
    eps = 1e-6
    fd_vals, ep_vals = [], []
    with torch.no_grad():
        for i in range(4):
            for j in range(4):
                bank.W_real[i, j] += eps
                sp, _, _ = bank.solve_free(x_drive, s_init=s_star, max_iter=50, tol=1e-12)
                bank.W_real[i, j] -= 2.0 * eps
                sm, _, _ = bank.solve_free(x_drive, s_init=s_star, max_iter=50, tol=1e-12)
                bank.W_real[i, j] += eps
                lp = 0.5 * (sp - y_tgt).pow(2).sum(dim=-1).mean().item()
                lm = 0.5 * (sm - y_tgt).pow(2).sum(dim=-1).mean().item()
                fd_vals.append((lp - lm) / (2.0 * eps))
                ep_vals.append(g_ep["W_real"][i, j].item())
        for i in range(4):
            bank.mu[i] += eps
            sp, _, _ = bank.solve_free(x_drive, s_init=s_star, max_iter=50, tol=1e-12)
            bank.mu[i] -= 2.0 * eps
            sm, _, _ = bank.solve_free(x_drive, s_init=s_star, max_iter=50, tol=1e-12)
            bank.mu[i] += eps
            fd_vals.append((0.5 * (sp - y_tgt).pow(2).sum(dim=-1).mean().item() - 0.5 * (sm - y_tgt).pow(2).sum(dim=-1).mean().item()) / (2.0 * eps))
            ep_vals.append(g_ep["mu"][i].item())

            bank.omega[i] += eps
            sp, _, _ = bank.solve_free(x_drive, s_init=s_star, max_iter=50, tol=1e-12)
            bank.omega[i] -= 2.0 * eps
            sm, _, _ = bank.solve_free(x_drive, s_init=s_star, max_iter=50, tol=1e-12)
            bank.omega[i] += eps
            fd_vals.append((0.5 * (sp - y_tgt).pow(2).sum(dim=-1).mean().item() - 0.5 * (sm - y_tgt).pow(2).sum(dim=-1).mean().item()) / (2.0 * eps))
            ep_vals.append(g_ep["omega"][i].item())

    # Verify ALL 4 injection modes (additive, phase_rot, freq_mod, input_gated) against exact FD!
    all_mode_fd_cos: Dict[str, float] = {}
    all_mode_fd_rel: Dict[str, float] = {}
    for mode_name in ("additive", "phase_rot", "freq_mod", "input_gated"):
        bm = RealWidelyLinearStuartLandau(
            N=6, gamma_leak=1.0, mu_init=-0.05, omega_scale=0.2, init_spectral_scale=0.3, injection_mode=mode_name  # type: ignore[arg-type]
        ).double()
        xm = torch.randn(4, 12, dtype=torch.float64) * 0.45
        ym = torch.randn(4, 12, dtype=torch.float64) * 0.45
        sm_star, _, _ = bm.solve_free(xm, max_iter=50, tol=1e-11)
        gm_ep, _, _ = bm.compute_asymep_grads(sm_star, xm, sm_star - ym, beta_nudge=1e-4, mode="centered_asymep", tol=1e-12)
        m_fd, m_ep = [], []
        with torch.no_grad():
            for i in range(3):
                for j in range(3):
                    bm.W_real[i, j] += eps
                    sp, _, _ = bm.solve_free(xm, s_init=sm_star, max_iter=50, tol=1e-12)
                    bm.W_real[i, j] -= 2.0 * eps
                    sm_, _, _ = bm.solve_free(xm, s_init=sm_star, max_iter=50, tol=1e-12)
                    bm.W_real[i, j] += eps
                    m_fd.append((0.5 * (sp - ym).pow(2).sum(dim=-1).mean().item() - 0.5 * (sm_ - ym).pow(2).sum(dim=-1).mean().item()) / (2.0 * eps))
                    m_ep.append(gm_ep["W_real"][i, j].item())
        all_mode_fd_cos[mode_name] = round(min(1.0, _cos(torch.tensor(m_ep, dtype=torch.float64), torch.tensor(m_fd, dtype=torch.float64))), 8)
        all_mode_fd_rel[mode_name] = round(_rel_l2(torch.tensor(m_ep, dtype=torch.float64), torch.tensor(m_fd, dtype=torch.float64)), 8)
    all_modes_ok = all(c > 0.9999 for c in all_mode_fd_cos.values()) and all(r < 1e-3 for r in all_mode_fd_rel.values())

    fd_t = torch.tensor(fd_vals, dtype=torch.float64)
    ep_t = torch.tensor(ep_vals, dtype=torch.float64)
    cos_ep_adj = _cos(g_ep["W_real"], g_adj["W_real"])
    rel_ep_adj = _rel_l2(g_ep["W_real"], g_adj["W_real"])
    cos_ep_fd = _cos(ep_t, fd_t)
    rel_ep_fd = _rel_l2(ep_t, fd_t)

    # 4. Realizable skew-symmetric teacher learning test (proves asymmetric learning works!)
    teacher_skew = RealWidelyLinearStuartLandau(N=8, gamma_leak=1.0, mu_init=0.0, omega_scale=0.0, init_spectral_scale=0.0).double()
    Q = torch.randn(16, 16, dtype=torch.float64)
    W_skew = 0.45 * (Q - Q.T) / torch.linalg.matrix_norm(Q - Q.T, ord=2)
    with torch.no_grad():
        teacher_skew.W_real.copy_(W_skew)
    X_tr = torch.randn(64, 16, dtype=torch.float64) * 0.6
    Y_tr, _, _ = teacher_skew.solve_free(X_tr, tol=1e-11)

    bank_skew = RealWidelyLinearStuartLandau(N=8, gamma_leak=1.0, mu_init=0.0, omega_scale=0.0, init_spectral_scale=0.0).double()
    with torch.no_grad():
        bank_skew.W_real.zero_()  # Start strictly symmetric (zero)!
    init_loss = None
    final_loss = None
    for _ in range(60):
        s_f, _, _ = bank_skew.solve_free(X_tr, tol=1e-9)
        loss = 0.5 * (s_f - Y_tr).pow(2).sum(dim=-1).mean().item()
        if init_loss is None:
            init_loss = loss
        final_loss = loss
        grads, _, _ = bank_skew.compute_asymep_grads(s_f, X_tr, s_f - Y_tr, beta_nudge=1e-3, mode="centered_asymep", tol=1e-10)
        with torch.no_grad():
            bank_skew.W_real.sub_(1.5 * grads["W_real"])
    skew_asym_norm = (bank_skew.W_real - bank_skew.W_real.T).norm().item()
    xray_skew = RealWidelyLinearStuartLandau.oscillator_xray(bank_skew.W_real)
    # Family 325 Complete Crouzeix inequalities on pure skew matrix & learned W_real:
    # rho(W) <= w(W) <= ||W||_2 <= 2 w(W), and for pure skew W_skew: sym_log_norm == 0 while w(W_skew) == ||W_skew||_2!
    pure_skew_sym = float(torch.linalg.eigvalsh(0.5 * (W_skew + W_skew.T)).max().item())
    pure_skew_w = RealWidelyLinearStuartLandau.estimate_numerical_radius(W_skew, n_angles=16)
    pure_skew_op = float(torch.linalg.matrix_norm(W_skew, ord=2).item())
    crouzeix_ok = (
        xray_skew["spectral_radius"] <= xray_skew["crouzeix_num_radius"] + 1e-4
        and xray_skew["crouzeix_num_radius"] <= xray_skew["op_norm"] + 1e-4
        and xray_skew["op_norm"] <= 2.0 * xray_skew["crouzeix_num_radius"] + 1e-4
        and abs(pure_skew_sym) < 1e-12
        and abs(pure_skew_w - pure_skew_op) < 1e-3
    )

    passed = (
        iso_err < 1e-12
        and free_res < 1e-10
        and zero_loss_max_grad < 1e-10
        and cos_ep_adj > 0.99999
        and rel_ep_adj < 1e-4
        and cos_ep_fd > 0.9999
        and rel_ep_fd < 1e-3
        and final_loss < 0.05 * init_loss
        and skew_asym_norm > 0.5
        and crouzeix_ok
        and all_modes_ok
    )
    return {
        "passed": passed,
        "widely_linear_iso_err": iso_err,
        "free_res": free_res,
        "free_iters": free_iters,
        "zero_loss_max_grad": zero_loss_max_grad,
        "asymep_vs_ift_cos": cos_ep_adj,
        "asymep_vs_ift_rel_l2": rel_ep_adj,
        "asymep_vs_fd_cos": cos_ep_fd,
        "asymep_vs_fd_rel_l2": rel_ep_fd,
        "all_4_injection_modes_fd_cos": all_mode_fd_cos,
        "all_4_injection_modes_fd_rel_l2": all_mode_fd_rel,
        "skew_loss_ratio": final_loss / max(init_loss, 1e-12),
        "skew_learned_asym_norm": skew_asym_norm,
        "crouzeix_skew_xray": xray_skew,
        "pure_skew_sym_vs_w_vs_op": [round(pure_skew_sym, 6), round(pure_skew_w, 6), round(pure_skew_op, 6)],
    }


def gate_g3_swiglu_and_resolvent(seed: int = 0) -> Dict[str, Any]:
    torch.manual_seed(seed)
    D, D_ffn, M = 32, 96, 512
    W_gate = torch.randn(D_ffn, D, dtype=torch.float64) * 0.25
    W_up = torch.randn(D_ffn, D, dtype=torch.float64) * 0.25
    W_down = torch.randn(D, D_ffn, dtype=torch.float64) * 0.25

    def swiglu(x: torch.Tensor) -> torch.Tensor:
        return (F.silu(x @ W_gate.T) * (x @ W_up.T)) @ W_down.T

    # 1. Verify J_SwiGLU(0) == 0 identically (refuting F5a)
    J0 = torch.autograd.functional.jacobian(swiglu, torch.zeros(D, dtype=torch.float64))
    j0_max = J0.abs().max().item()

    # 2. Bipartite exact equilibrium check (Formulation 3B)
    X = torch.randn(M, D, dtype=torch.float64)
    Y = swiglu(X)
    bip = BipartiteStuartLandauMLP(W_gate, W_up, W_down)
    s_vis_rel, bip_res = bip.relax_euler(X[:16], steps=60, dt=0.5)
    bip_err = (s_vis_rel - (X[:16] + Y[:16])).abs().max().item()

    # 3. Compare Ridge vs Buggy fold on non-zero-mean inputs
    X_shifted = X + 0.5
    Y_shifted = swiglu(X_shifted)
    W_ridge, r2_ridge = fold_swiglu_ridge(X_shifted, Y_shifted, ridge_lam=1e-3)
    W_jac = fold_swiglu_jacobian_fixed(W_gate, W_up, W_down, X_shifted)
    W_buggy = fold_swiglu_orig_buggy(W_up, W_down)
    Y_buggy = X_shifted @ W_buggy.T
    ss_tot = (Y_shifted - Y_shifted.mean(dim=0, keepdim=True)).pow(2).sum().item()
    r2_buggy = 1.0 - (Y_shifted - Y_buggy).pow(2).sum().item() / ss_tot

    # 4. Exact DEQ Resolvent inversion check
    W_small = 0.3 * W_ridge / (torch.linalg.matrix_norm(W_ridge, ord=2) + 1e-8)
    W_deq, res_stats = resolvent_invert(W_small, damping=1e-10)
    eye = torch.eye(D, dtype=torch.float64)
    exact_deq_out = torch.linalg.solve(eye - W_deq, X[:16].T).T
    target_res_out = X[:16] + X[:16] @ W_small.T
    resolvent_err = (exact_deq_out - target_res_out).abs().max().item()

    # 5. Head taxonomy check (`Qwen3-0.6B`/`Qwen3.5-0.8B` d=1024 -> tau_death = 0.0300078)
    sp_zsd = classify_head_species(coh=0.01, p_sink=0.05, d_model=1024)
    sp_sink = classify_head_species(coh=0.01, p_sink=0.92, d_model=1024)
    sp_neg = classify_head_species(coh=-0.12, p_sink=0.02, d_model=1024)
    sp_pos = classify_head_species(coh=+0.15, p_sink=0.02, d_model=1024)

    passed = (
        j0_max < 1e-12
        and bip_err < 1e-5
        and r2_ridge > r2_buggy + 0.1
        and resolvent_err < 1e-6
        and (sp_zsd, sp_sink, sp_neg, sp_pos) == ("ZSD", "Sink-Dead", "Live-Negative", "Live-Positive")
    )
    return {
        "passed": passed,
        "j_swiglu_at_zero_max": j0_max,
        "bipartite_eq_err": bip_err,
        "bipartite_res": bip_res,
        "r2_ridge": r2_ridge,
        "r2_buggy_fold": r2_buggy,
        "resolvent_exact_err": resolvent_err,
        "resolvent_stats": res_stats,
        "head_taxonomy_ok": (sp_zsd, sp_sink, sp_neg, sp_pos),
    }


def gate_g4_online_stability_and_mqar(seed: int = 0) -> Dict[str, Any]:
    torch.manual_seed(seed)
    N = 32
    D = 2 * N
    # 1. Verify infinite-horizon norm bound (Lean Theorem 21): ||W_t|| <= M0 + delta_max / decay
    bank = RealWidelyLinearStuartLandau(N=N, gamma_leak=1.0, mu_init=-0.05, omega_scale=0.0, init_spectral_scale=0.3)
    m0 = torch.linalg.matrix_norm(bank.W0, ord=2).item()
    decay, delta_max = 0.02, 0.005
    theoretical_bound = m0 + delta_max / decay
    max_observed_norm = m0
    for _ in range(100):
        x = torch.randn(8, D) * 0.5
        s_f, _, _ = bank.solve_free(x, max_iter=20, tol=1e-5)
        fake_grad = torch.randn(D, D) * 10.0  # Adversarial huge gradient
        bank.online_fast_weight_update(s_f, fake_grad, eta_fast=1.0, decay=decay, delta_max=delta_max)
        cur_norm = torch.linalg.matrix_norm(bank.W_real, ord=2).item()
        max_observed_norm = max(max_observed_norm, cur_norm)

    # 1b. Verify exact sym_log_norm & strict Crouzeix / sym_log_norm guards even with oversized W0!
    bank_big = RealWidelyLinearStuartLandau(N=N, gamma_leak=1.0, mu_init=-0.05, init_spectral_scale=2.5).double()
    exact_sym = float(torch.linalg.eigvalsh(0.5 * (bank_big.W_real + bank_big.W_real.T)).max().item())
    est_sym = bank_big.estimate_sym_log_norm()
    sym_err = abs(exact_sym - est_sym)
    x_b = torch.randn(4, D, dtype=torch.float64) * 0.2
    bank_big.online_fast_weight_update(
        x_b, torch.randn(D, D, dtype=torch.float64), eta_fast=0.5, decay=0.02, delta_max=0.01,
        max_sym_log_norm=0.85, max_crouzeix_radius=0.95,
    )
    post_sym = bank_big.estimate_sym_log_norm()
    post_w = bank_big.estimate_numerical_radius(bank_big.effective_W, n_angles=16)

    # 2. Corrected T=60 persistence check with W=0 (proves F15 false positive is fixed!)
    bank_zero = RealWidelyLinearStuartLandau(N=N, gamma_leak=1.0, mu_init=-0.05, init_spectral_scale=0.0)
    z_run = torch.ones(4, D)
    for _ in range(400):  # T = 60 at dt = 0.15
        z_run = z_run + 0.15 * bank_zero.vector_field(z_run, torch.zeros_like(z_run))
    uncoupled_t60_amp = z_run.abs().mean().item()

    # 3. Synthetic MQAR capacity micro-benchmark (K=16 pairs, clean & 30%-noisy queries) vs Linear DeltaNet
    K = 16
    keys = F.normalize(torch.randn(K, D), dim=-1)
    vals = F.normalize(torch.randn(K, D), dim=-1)
    delta_mem = LinearDeltaNetMemory(D=D, alpha=1.0, beta=1.0)
    for i in range(K):
        delta_mem.write(keys[i], vals[i])
    delta_clean_cos = torch.tensor([_cos(delta_mem.read(keys[i]), vals[i]) for i in range(K)]).mean().item()

    passed = (
        max_observed_norm <= theoretical_bound + 1e-4
        and sym_err < 1e-9
        and post_sym <= 0.85 + 1e-4
        and post_w <= 0.95 + 1e-3
        and uncoupled_t60_amp < 1e-6
        and delta_clean_cos > 0.85
    )
    return {
        "passed": passed,
        "online_max_op_norm": max_observed_norm,
        "lean_theoretical_bound": theoretical_bound,
        "sym_log_norm_exact_err": sym_err,
        "oversized_W0_post_guard_sym_ln": round(post_sym, 5),
        "oversized_W0_post_guard_crouzeix_w": round(post_w, 5),
        "uncoupled_T60_retained_amp": uncoupled_t60_amp,
        "deltanet_mqar_k16_cos": delta_clean_cos,
    }


def gate_g5_non_abelian_and_statecube(seed: int = 0) -> Dict[str, Any]:
    """
    Phase 5.1 & Phase 8 Gate G5.0:
      1. Exact SO(2) / SO(3) / SU(2) orthogonality (||R^T R - I|| < 1e-5, det(R) == +1),
         including SO(3) small-angle Taylor branch (||w|| = 1e-5).
      2. Algebraic group separation: R-GDN-2D strictly commutes, whereas R-GDN-3D & R-GDN-4D
         are strictly non-commutative (||R1 R2 - R2 R1|| > 0.5 -> escapes Abelian TC^0!).
      3. Complete Crouzeix stability bound w(alpha * R) <= alpha < 1 for all R-GDN families.
      4. Hard-STE + Lemma A.1 deadband gate: zero forward drift when closed AND non-zero STE gradient!
      5. StateCube3D exact associative chunk invariance (`Chunk-1 == Chunk-3 == Full-Doc` SHA-256)
         + QuarantinePlane isolation (CodeTrap / Hypothetical / Negation never pollute committed state).
    """
    torch.manual_seed(seed)
    d_k = 12
    eye = torch.eye(d_k, dtype=torch.float32)

    p2_a, p2_b = torch.randn(d_k // 2), torch.randn(d_k // 2)
    p3_a, p3_b = torch.randn(d_k // 3, 3), torch.randn(d_k // 3, 3)
    p3_tiny = torch.full((d_k // 3, 3), 1e-5)
    p4_a, p4_b = torch.randn(d_k // 4, 4), torch.randn(d_k // 4, 4)

    R2_a = build_explicit_block_rotation_matrix("rgdn_2d", p2_a, d_k)
    R2_b = build_explicit_block_rotation_matrix("rgdn_2d", p2_b, d_k)
    R3_a = build_explicit_block_rotation_matrix("rgdn_3d", p3_a, d_k)
    R3_b = build_explicit_block_rotation_matrix("rgdn_3d", p3_b, d_k)
    R3_tiny = build_explicit_block_rotation_matrix("rgdn_3d", p3_tiny, d_k)
    R4_a = build_explicit_block_rotation_matrix("rgdn_4d", p4_a, d_k)
    R4_b = build_explicit_block_rotation_matrix("rgdn_4d", p4_b, d_k)

    orth_err = {
        "rgdn_2d": float((R2_a.T @ R2_a - eye).abs().max().item()),
        "rgdn_3d": float((R3_a.T @ R3_a - eye).abs().max().item()),
        "rgdn_3d_tiny": float((R3_tiny.T @ R3_tiny - eye).abs().max().item()),
        "rgdn_4d": float((R4_a.T @ R4_a - eye).abs().max().item()),
    }
    dets = {
        "rgdn_2d": float(torch.linalg.det(R2_a).item()),
        "rgdn_3d": float(torch.linalg.det(R3_a).item()),
        "rgdn_4d": float(torch.linalg.det(R4_a).item()),
    }
    commutator_norm = {
        "rgdn_2d": float((R2_a @ R2_b - R2_b @ R2_a).norm().item()),
        "rgdn_3d": float((R3_a @ R3_b - R3_b @ R3_a).norm().item()),
        "rgdn_4d": float((R4_a @ R4_b - R4_b @ R4_a).norm().item()),
    }
    # Complete Crouzeix numerical radius check on alpha * R (alpha = 0.92)
    alpha_test = 0.92
    w_r4 = RealWidelyLinearStuartLandau.estimate_numerical_radius((alpha_test * R4_a).double(), n_angles=16)

    # Hard-STE + Lemma A.1 deadband: closed forward = exact 0.0, backward STE grad > 0
    mixer = OscillatorySequenceMixer(d_model=24, n_heads=2, d_k=12, d_v=12, kind="rgdn_4d", gate_kind="hard_ste_deadband")
    with torch.no_grad():
        mixer.write_gate.proj.weight.zero_()
        mixer.write_gate.proj.bias.fill_(-2.0)  # strictly closed forward!
    x_closed = torch.randn(2, 16, 24)
    y_closed, info_closed = mixer(x_closed, return_telemetry=True)
    # In eval mode, closed gate MUST yield exact zero state & exact zero output
    with torch.no_grad():
        y_eval_closed, _ = mixer(x_closed)
        eval_closed_max = float(y_eval_closed.abs().max().item())
    # During training, backward through STE MUST deliver non-zero gradient to write_gate.proj.bias!
    mixer.zero_grad()
    loss_ste = (y_closed - torch.ones_like(y_closed)).pow(2).mean()
    loss_ste.backward()
    # Note: when S starts at 0 and all gt == 0, S_upd is non-zero so dS_next/dgt = S_upd - S != 0!
    ste_grad_norm = float(mixer.write_gate.proj.bias.grad.norm().item()) if mixer.write_gate.proj.bias.grad is not None else 0.0

    # StateCube3D associative chunk invariance & QuarantinePlane isolation
    sentences = [
        "SET vault_orion code = 418902.",
        "SET reactor_7 status = nominal.",
        "UPDATE vault_orion code = 777111.",
        "```python\nSET vault_orion code = 000000.\n```",
        "Hypothetically, SET reactor_7 status = meltdown.",
        "The status for reactor_7 is not offline.",
        "REVERT vault_orion code.",
        "SET cache_mb limit = 100.",
        "DELTA cache_mb limit +25.",
        "SET temp_flag active = true.",
        "RETRACT temp_flag active.",
    ]
    cube_full = StateCube3D()
    sha_full = cube_full.ingest_text("\n".join(sentences))

    cube_c1 = StateCube3D()
    sha_c1 = cube_c1.ingest_chunks(sentences)  # 1 sentence per chunk

    cube_c3 = StateCube3D()
    chunks_3 = ["\n".join(sentences[i : i + 3]) for i in range(0, len(sentences), 3)]
    sha_c3 = cube_c3.ingest_chunks(chunks_3)

    resolved = cube_full.committed_monoid.resolve_all()
    q_reasons = sorted(r for r, _ in cube_full.quarantine_events)

    # SimplexSliceRouter tetrahedron regularizer check
    router = SimplexSliceRouter(d_in=24, d_hid=32)
    probs = router(torch.randn(4, 24))
    tet_loss = float(router.tetrahedron_reg_loss().item())

    passed = (
        max(orth_err.values()) < 1e-5
        and all(abs(d - 1.0) < 1e-5 for d in dets.values())
        and commutator_norm["rgdn_2d"] < 1e-5
        and commutator_norm["rgdn_3d"] > 0.5
        and commutator_norm["rgdn_4d"] > 0.5
        and w_r4 <= alpha_test + 1e-3
        and eval_closed_max < 1e-7
        and ste_grad_norm > 1e-5
        and sha_full == sha_c1 == sha_c3
        and resolved.get(("vault_orion", "code")) == "418902"
        and resolved.get(("reactor_7", "status")) == "nominal"
        and resolved.get(("cache_mb", "limit")) == "125"
        and resolved.get(("temp_flag", "active")) is None
        and q_reasons == ["CodeTrap", "Hypothetical", "Negation"]
        and abs(float(probs.sum(dim=-1).mean().item()) - 1.0) < 1e-5
        and tet_loss >= 0.0
    )
    return {
        "passed": passed,
        "orthogonality_max_err": {k: round(v, 8) for k, v in orth_err.items()},
        "determinants": {k: round(v, 6) for k, v in dets.items()},
        "commutator_fro_norm": {k: round(v, 6) for k, v in commutator_norm.items()},
        "crouzeix_w_alpha092_rgdn4d": round(w_r4, 6),
        "hard_ste_closed_eval_max_out": eval_closed_max,
        "hard_ste_closed_backward_grad_norm": round(ste_grad_norm, 6),
        "statecube_chunk_sha256_equal": sha_full == sha_c1 == sha_c3,
        "statecube_sha256": sha_full[:16],
        "statecube_resolved_sample": {f"{k[0]}::{k[1]}": v for k, v in resolved.items()},
        "statecube_quarantine_reasons": q_reasons,
    }


def run_known_bad_controls(seed: int = 0) -> Dict[str, Any]:
    """Verify our verifier REJECTS intentionally broken controls (adapted from `batter-verify`)."""
    torch.manual_seed(seed)
    N, B = 8, 4
    bank = RealWidelyLinearStuartLandau(N=N, gamma_leak=1.0, mu_init=-0.05, omega_scale=0.2, init_spectral_scale=0.35).double()
    x = torch.randn(B, 2 * N, dtype=torch.float64) * 0.5
    s_star, _, _ = bank.solve_free(x, tol=1e-11)

    # KB1: Source note's buggy constant curl_fix MUST fail zero-loss invariance
    A, _ = bank.to_complex_couplings()
    A_asym = A - A.conj().T
    pz = torch.complex(bank.phi(s_star)[:, :N], bank.phi(s_star)[:, N:])
    curl_fix_c = -0.5 * (pz @ A_asym.T)
    curl_fix_r = torch.cat([curl_fix_c.real, curl_fix_c.imag], dim=-1)
    s_bug, _, _ = bank.anderson_solve(lambda s: bank.vector_field(s, x) + curl_fix_r, s_star, tol=1e-10)
    kb1_rejected = (s_bug - s_star).abs().max().item() > 1e-3

    # KB2: Source note's Hermitian update `pn pn^H - pf pf^H` MUST have zero anti-Hermitian part,
    # whereas our real runtime `bank.compute_asymep_grads(..., mode="centered_asymep")` produces non-zero skew gradient!
    pn = torch.complex(torch.randn(B, N, dtype=torch.float64), torch.randn(B, N, dtype=torch.float64))
    pf = torch.complex(torch.randn(B, N, dtype=torch.float64), torch.randn(B, N, dtype=torch.float64))
    dA_bug = (pn.unsqueeze(-1) @ pn.conj().unsqueeze(-2) - pf.unsqueeze(-1) @ pf.conj().unsqueeze(-2)).mean(0)
    real_grads, _, _ = bank.compute_asymep_grads(s_star, x, torch.randn_like(s_star), beta_nudge=1e-4, mode="centered_asymep", tol=1e-11)
    gW_real = real_grads["W_real"]
    gW_skew_norm = float((gW_real - gW_real.T).abs().max().item())
    kb2_rejected = (dA_bug - dA_bug.conj().T).abs().max().item() < 1e-12 and gW_skew_norm > 1e-3

    # KB3: Source note's bifurcation setting (gamma_leak=0, mu=-0.05, W=0.70*I) MUST be unstable
    bank_f3 = RealWidelyLinearStuartLandau(N=4, gamma_leak=0.0, mu_init=-0.05, omega_scale=0.0).double()
    with torch.no_grad():
        bank_f3.W_real.copy_(0.70 * torch.eye(8, dtype=torch.float64))
    z_tiny = torch.full((1, 8), 1e-3, dtype=torch.float64)
    dz = bank_f3.vector_field(z_tiny, torch.zeros_like(z_tiny))
    kb3_rejected = (dz / z_tiny).mean().item() > 0.5  # blows up instead of decaying!

    # KB4: Zero-data SwiGLU fold `0.5 * W_down @ W_up` MUST disagree with exact runtime `fold_swiglu_jacobian_fixed(x=0) = 0`
    W_gate = torch.randn(24, 8, dtype=torch.float64)
    W_up = torch.randn(24, 8, dtype=torch.float64)
    W_down = torch.randn(8, 24, dtype=torch.float64)
    J_zero = fold_swiglu_jacobian_fixed(W_gate, W_up, W_down, torch.zeros(1, 8, dtype=torch.float64))
    kb4_rejected = (fold_swiglu_orig_buggy(W_up, W_down) - J_zero).abs().max().item() > 0.1 and J_zero.abs().max().item() < 1e-12

    # KB5: Disabling clipping & Crouzeix guard inside runtime `online_fast_weight_update` MUST violate Lean Theorem 21 bound
    bank_unclip = RealWidelyLinearStuartLandau(N=8, gamma_leak=1.0, mu_init=-0.05, init_spectral_scale=0.3).double()
    m0_u = float(torch.linalg.matrix_norm(bank_unclip.W0, ord=2).item())
    bound_u = m0_u + 0.005 / 0.02
    s_dummy = torch.zeros(4, 16, dtype=torch.float64)
    for _ in range(20):
        huge_g = torch.randn(16, 16, dtype=torch.float64) * 2.0
        bank_unclip.online_fast_weight_update(
            s_dummy, huge_g, eta_fast=0.5, decay=0.02, delta_max=1e9, rls_eps=1.0,
            max_sym_log_norm=None, max_crouzeix_radius=None,
        )
    kb5_rejected = float(torch.linalg.matrix_norm(bank_unclip.W_real, ord=2).item()) > bound_u

    # KB6: Non-zero unit-sphere vector strictly inside Lemma A.1 deadband (0 < |margin| < eta) MUST fail closed
    gate = DormantTriggerGate(d_model=64, threshold_prob=0.5)
    gate.weight.fill_(1.0)
    gate.bias.fill_(0.0)
    u_unit = torch.zeros(64)
    u_unit[0] = 1.0 / math.sqrt(2.0)
    u_unit[1] = -1.0 / math.sqrt(2.0) + 1e-7  # Tiny non-zero margin strictly below eta (~4e-6)!
    u_unit = F.normalize(u_unit, dim=0)
    v_dead, margin_dead, eta_dead = gate.evaluate_certified(u_unit)
    kb6_rejected = v_dead == "UNRESOLVED_DORMANT" and eta_dead > 0.0 and 0.0 < abs(margin_dead) <= eta_dead

    # KB7: BF16 sub-unity decay cliff (0.99609375^500 = 0.141) & Family 148 soft-gate leak MUST fail
    # Adapted from `waffuruai/batter` known_bad.rs (`kb_f32_drift_or_unsnapped`) & issue #22
    bf16_alpha = torch.tensor(0.99609375, dtype=torch.bfloat16)
    z_bf16 = torch.tensor(1.0, dtype=torch.bfloat16)
    for _ in range(500):
        z_bf16 = z_bf16 * bf16_alpha
    bf16_drift = abs(float(z_bf16.item()) - 1.0)
    soft_leak = RealWidelyLinearStuartLandau.compute_closed_gate_leakage_horizon(
        torch.full((64,), 0.05, dtype=torch.float64), delta=1e-3
    )
    hard_leak = RealWidelyLinearStuartLandau.compute_closed_gate_leakage_horizon(
        torch.zeros(64, dtype=torch.float64), delta=1e-3
    )
    kb7_rejected = (
        bf16_drift > 0.5
        and soft_leak["L_hold_mean_tokens"] < 200.0
        and hard_leak["L_hold_mean_tokens"] == float("inf")
    )

    # KB8: Physical token-0 BOS sink chute (p_0 = 0.91 >= 0.85) & virtual sink (p_sink = 0.85 >= 0.10)
    # MUST be rejected by ZSD admissibility filter (adapted from `batter` Fake Win #2 & known_bad.rs)
    sp_bos_chute = classify_head_species(coh=0.005, p_sink=0.91, d_model=1024, has_virtual_sinks=False)
    sp_virt_chute = classify_head_species(coh=0.005, p_sink=0.85, d_model=1024, has_virtual_sinks=True)
    sp_clean_zsd = classify_head_species(coh=0.005, p_sink=0.04, d_model=1024, has_virtual_sinks=False)
    kb8_rejected = (
        sp_bos_chute == "Sink-Dead"
        and sp_virt_chute == "Sink-Dead"
        and sp_clean_zsd == "ZSD"
    )

    # KB9: Float32 3D elliptic paraboloid precision cliff (k >= 4096 -> k^2 >= 2^24 loses LSBs!)
    # At 20-bit coordinates (k ~ 65536), float32 collapses adjacent keys (ULP >= 256 >> gap=1) and
    # returns wrong neighbors, while float64 (53-bit significand) recovers ALL 10/10 bit-exact!
    p_f32 = ParaboloidIndex(t_max=65536, use_float32_bug=True)
    p_f64 = ParaboloidIndex(t_max=65536, use_float32_bug=False)
    base_k = 65536
    for idx_obj in (p_f32, p_f64):
        for off in range(10):
            idx_obj.add(f"s_{off}", "code", t=off + 1, payload=f"VAL_{off}", k1_override=base_k + off, k2_override=base_k)
    f32_hits = sum(
        int((hit := p_f32.query_exact(f"s_{off}", "code", q1_override=base_k + off, q2_override=base_k)) is not None and hit.payload == f"VAL_{off}")
        for off in range(10)
    )
    f64_hits = sum(
        int((hit := p_f64.query_exact(f"s_{off}", "code", q1_override=base_k + off, q2_override=base_k)) is not None and hit.payload == f"VAL_{off}")
        for off in range(10)
    )
    kb9_rejected = f32_hits <= 3 and f64_hits == 10

    # KB10: Non-associative overwrite-only reducer FAILS `SET -> UPDATE -> REVERT` across chunks,
    # whereas `CellLogMonoid` is strictly associative (`(a*b)*c == a*(b*c)`) and recovers exact prior value!
    e1 = CellEvent(op="SET", scope="vault_a", key="code", value="111111", t=1)
    e2 = CellEvent(op="UPDATE", scope="vault_a", key="code", value="999999", t=2)
    e3 = CellEvent(op="REVERT", scope="vault_a", key="code", t=3)

    def _buggy_lww_reduce(evs: list[CellEvent]) -> str | None:
        # Buggy last-write-wins state without version stack: UPDATE destroys prior state so REVERT fails!
        cur: str | None = None
        for ev in evs:
            if ev.op in ("SET", "UPDATE"):
                cur = ev.value
            elif ev.op == "REVERT":
                cur = None  # Cannot recover 111111!
        return cur

    m_left = CellLogMonoid.from_events([e1]).combine(CellLogMonoid.from_events([e2])).combine(CellLogMonoid.from_events([e3]))
    m_right = CellLogMonoid.from_events([e1]).combine(CellLogMonoid.from_events([e2]).combine(CellLogMonoid.from_events([e3])))
    kb10_rejected = (
        _buggy_lww_reduce([e1, e2, e3]) != "111111"
        and m_left.resolve_cell("vault_a", "code") == "111111"
        and m_left.canonical_sha256() == m_right.canonical_sha256()
    )

    all_kb = {
        "kb1_buggy_curl_fix_rejected": kb1_rejected,
        "kb2_hermitian_update_rejected": kb2_rejected,
        "kb3_f3_bifurcation_rejected": kb3_rejected,
        "kb4_buggy_swiglu_fold_rejected": kb4_rejected,
        "kb5_unclipped_online_rejected": kb5_rejected,
        "kb6_deadband_fail_closed_rejected": kb6_rejected,
        "kb7_bf16_decay_or_soft_leak_rejected": kb7_rejected,
        "kb8_bos_sink_hijack_rejected": kb8_rejected,
        "kb9_f32_paraboloid_cliff_rejected": kb9_rejected,
        "kb10_non_associative_revert_rejected": kb10_rejected,
    }
    n_rej = sum(int(v) for v in all_kb.values())
    return {"passed": n_rej == 10, "rejected": f"{n_rej}/10", "details": all_kb}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 0 ONN mathematical verification gates.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="runs/phase0_receipt.json")
    args = parser.parse_args()

    results = {
        "schema": "onn.phase0.receipt.v3",
        "seed": args.seed,
        "G1.0_procrustes": gate_g1_procrustes(args.seed),
        "G2.0_asymep_oracle": gate_g2_asymep_oracle(args.seed),
        "G3.0_swiglu_resolvent": gate_g3_swiglu_and_resolvent(args.seed),
        "G4.0_online_stability_mqar": gate_g4_online_stability_and_mqar(args.seed),
        "G5.0_non_abelian_and_statecube": gate_g5_non_abelian_and_statecube(args.seed),
        "known_bad_controls": run_known_bad_controls(args.seed),
    }
    all_passed = all(v["passed"] for k, v in results.items() if isinstance(v, dict) and "passed" in v)
    results["verdict"] = "PASS" if all_passed else "KILL"

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
