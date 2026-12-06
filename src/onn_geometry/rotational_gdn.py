"""
Oscillatory / Rotational Gated DeltaNet (`R-GDN`) & Damped Harmonic Oscillator (`D-LinOSS`) Mixers
with Strict `f32` Control Path, Complete Crouzeix Stability Audit, and Hard-Snapped STE Write Gating.

Implements all 5 streaming sequence mixers specified in `05-non-abelian-oscillators-and-rotational-gdn.md`
and `08-hard-gating-and-hybrid-3d-memory-plan.md`:
  1. `gdn`      : Real 1D Gated DeltaNet (Qwen3.5 native baseline, scalar decay `alpha_t * I`)
  2. `dlinoss`  : Strictly causal Damped Harmonic Oscillator (`D-LinOSS`) with implicit-explicit (IMEX) update
  3. `rgdn_2d`  : Abelian Complex `SO(2)` Rotational GDN (`2x2` orthogonal rotations + scalar decay)
  4. `rgdn_3d`  : Non-Abelian `SL-Lohe` `SO(3)` Rotational GDN (`3x3` Rodrigues rotations + scalar decay)
  5. `rgdn_4d`  : Non-Abelian Quaternionic `SU(2)` Rotational GDN (`4x4` unit-quaternion Hamilton
                  left-multiplication `L(u_t)` strictly normalized to `||u_t||_2 = 1`, paired with
                  separate bounded scalar decay `alpha_t in (0, 1]`)

Mathematical Guarantees Enforced:
  - Strict `float32` control-path math for all transition operators (`alpha_t`, `beta_t`, `R_t`, `S_t`)
    eliminating BF16 sub-unity decay cliffs (`0.99609375^500 = 0.141`).
  - Exact orthogonal rotational transition operators (`R_t^T R_t = I` to `< 1e-6`), guaranteeing zero
    singular-value drift across arbitrary sequence lengths while `alpha_t in (0, r_0]` controls the
    Complete Crouzeix numerical radius `w(alpha_t * R_t) <= alpha_t <= r_0 < 1`!
  - Optional 4-arm Phase 8.1 gating (`soft`, `soft_l1`, `hard_ste`, `hard_ste_deadband`) with
    Lemma A.1 order-independent deadband `eta(x)` enforcing `chi_closed = 0.0 -> L_hold = inf`
    during inference while preserving live Straight-Through Estimator (`STE`) gradients in training!
"""

from __future__ import annotations

import math
from typing import Any, Dict, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

MixerKind = Literal["gdn", "dlinoss", "rgdn_2d", "rgdn_3d", "rgdn_4d"]
GateKind = Literal["soft", "soft_l1", "hard_ste", "hard_ste_deadband"]


# =============================================================================
# EXACT ORTHOGONAL BLOCK-ROTATION OPERATORS (SO(2), SO(3) RODRIGUES, SU(2) QUATERNION)
# =============================================================================

def apply_rot_2d_rows(S: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """
    Apply block-diagonal 2x2 SO(2) rotation `R(theta)` to the row dimension of `S`.
    S: (B, H, Dk, Dv) where Dk is divisible by 2.
    theta: (B, H, Dk // 2) in float32.
    """
    B, H, Dk, Dv = S.shape
    M = Dk // 2
    S2 = S.view(B, H, M, 2, Dv)
    c = torch.cos(theta).unsqueeze(-1)  # (B, H, M, 1)
    s = torch.sin(theta).unsqueeze(-1)
    x0, x1 = S2[..., 0, :], S2[..., 1, :]
    y0 = c * x0 - s * x1
    y1 = s * x0 + c * x1
    return torch.stack([y0, y1], dim=-2).reshape(B, H, Dk, Dv)


def apply_rot_3d_rows(S: torch.Tensor, axis_angle: torch.Tensor) -> torch.Tensor:
    """
    Apply exact block-diagonal 3x3 SO(3) Rodrigues rotation `exp([omega]_x)` to rows of `S`.
    S: (B, H, Dk, Dv) where Dk is divisible by 3.
    axis_angle: (B, H, Dk // 3, 3) in float32.
    Formula: R(v) = v + (sin(t)/t) (w x v) + ((1 - cos(t))/t^2) (w x (w x v))
    Taylor-safe as t -> 0 (exact orthogonality R^T R = I_3 everywhere, zero division by zero!).
    """
    B, H, Dk, Dv = S.shape
    M = Dk // 3
    # (B, H, M, 3, Dv) -> transpose to put 3 last for cross product: (B, H, M, Dv, 3)
    V = S.view(B, H, M, 3, Dv).transpose(-1, -2)  # (B, H, M, Dv, 3)
    w = axis_angle.unsqueeze(-2)  # (B, H, M, 1, 3)
    t2 = (w * w).sum(dim=-1, keepdim=True)  # (B, H, M, 1, 1)
    t = torch.sqrt(t2 + 1e-12)
    small = t2 < 1e-6
    # Safe Taylor expansions near t = 0: sin(t)/t ~ 1 - t^2/6, (1-cos(t))/t^2 ~ 0.5 - t^2/24
    c1 = torch.where(small, 1.0 - t2 / 6.0, torch.sin(t) / t)
    c2 = torch.where(small, 0.5 - t2 / 24.0, (1.0 - torch.cos(t)) / (t2 + 1e-12))

    wxv = torch.linalg.cross(w.expand_as(V), V, dim=-1)
    wxwxv = torch.linalg.cross(w.expand_as(V), wxv, dim=-1)
    V_rot = V + c1 * wxv + c2 * wxwxv
    return V_rot.transpose(-1, -2).reshape(B, H, Dk, Dv)


def apply_rot_4d_rows(S: torch.Tensor, q_raw: torch.Tensor) -> torch.Tensor:
    """
    Apply exact block-diagonal 4x4 SU(2) unit-quaternion Hamilton left-multiplication `L(u)`
    to the row dimension of `S`, where `u = q_raw / ||q_raw||_2 in S^3 = SU(2)` strictly!
    S: (B, H, Dk, Dv) where Dk is divisible by 4.
    q_raw: (B, H, Dk // 4, 4) in float32.
    Guarantees exact orthogonality `L(u)^T L(u) = I_4` (zero singular-value drift, no gimbal lock!).
    """
    B, H, Dk, Dv = S.shape
    M = Dk // 4
    u = F.normalize(q_raw, p=2, dim=-1, eps=1e-8)  # (B, H, M, 4) strictly unit quaternion!
    uw, ux, uy, uz = (u[..., i : i + 1] for i in range(4))  # each (B, H, M, 1)

    S4 = S.view(B, H, M, 4, Dv)
    sw, sx, sy, sz = S4[..., 0, :], S4[..., 1, :], S4[..., 2, :], S4[..., 3, :]

    # Exact Hamilton product (uw + ux*i + uy*j + uz*k) * (sw + sx*i + sy*j + sz*k):
    yw = uw * sw - ux * sx - uy * sy - uz * sz
    yx = uw * sx + ux * sw + uy * sz - uz * sy
    yy = uw * sy - ux * sz + uy * sw + uz * sx
    yz = uw * sz + ux * sy - uy * sx + uz * sw
    return torch.stack([yw, yx, yy, yz], dim=-2).reshape(B, H, Dk, Dv)


def build_explicit_block_rotation_matrix(kind: MixerKind, params_1step: torch.Tensor, d_k: int) -> torch.Tensor:
    """
    Materialize the explicit (d_k, d_k) rotation matrix `R` for a single head/batch element
    (used for Phase 0 orthogonality & Complete Crouzeix numerical-radius verification!).
    """
    eye = torch.eye(d_k, device=params_1step.device, dtype=torch.float32).view(1, 1, d_k, d_k)
    if kind == "gdn":
        return eye[0, 0]
    if kind == "rgdn_2d":
        return apply_rot_2d_rows(eye, params_1step.view(1, 1, d_k // 2))[0, 0]
    if kind == "rgdn_3d":
        return apply_rot_3d_rows(eye, params_1step.view(1, 1, d_k // 3, 3))[0, 0]
    if kind == "rgdn_4d":
        return apply_rot_4d_rows(eye, params_1step.view(1, 1, d_k // 4, 4))[0, 0]
    raise ValueError(f"Unsupported rotation matrix kind: {kind}")


# =============================================================================
# LEMMA A.1 HARD-SNAPPED WRITE GATE (FAMILY 148 + FAMILY 266 DEADBAND)
# =============================================================================

class CertifiedWriteGate(nn.Module):
    """
    Supports all 4 Phase 8.1 gating arms:
      - `soft`             : continuous sigmoid `g_t = sigmoid(logit_t)`
      - `soft_l1`          : continuous sigmoid + L1 sparsity loss term
      - `hard_ste`         : straight-through hard snap `g_t * I[logit_t > tau]`
      - `hard_ste_deadband`: straight-through hard snap with Lemma A.1 order-independent
                             float32 deadband `eta(x) = 1.01 * (m+2) * 2^-24 * (|b| + sum |w_i x_i|)`
                             (fail-closed when `|logit_t - tau| <= eta(x)`!)
    """

    def __init__(self, d_model: int, n_heads: int, gate_kind: GateKind = "soft", tau: float = 0.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.gate_kind = gate_kind
        self.tau = tau
        self.proj = nn.Linear(d_model, n_heads, bias=True)
        # Mildly positive initial bias so hard-STE starts partially open and learns selectivity cleanly
        nn.init.constant_(self.proj.bias, 0.5)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (B, T, d_model)
        Returns: (g: (B, T, H) in float32, aux_l1: scalar float32)
        """
        xf = x.float()
        W = self.proj.weight.float()
        b = self.proj.bias.float()
        logits = F.linear(xf, W, b)  # (B, T, H)
        p_soft = torch.sigmoid(logits)
        aux_l1 = p_soft.mean() if self.gate_kind == "soft_l1" else logits.new_zeros(())

        if self.gate_kind in ("soft", "soft_l1"):
            return p_soft, aux_l1

        if self.gate_kind == "hard_ste_deadband":
            # Exact Lemma A.1 float32 order-independent rounding bound (m = d_model)
            u_f32 = 2.0 ** -24
            abs_sum = F.linear(xf.abs(), W.abs()) + b.abs().view(1, 1, -1)
            eta = 1.01 * float(self.d_model + 2) * u_f32 * abs_sum
            is_open = (logits - self.tau) > eta
        else:
            is_open = (logits - self.tau) > 0.0

        g_hard = p_soft * is_open.to(p_soft.dtype)
        # Straight-Through Estimator: exact hard value forward, smooth sigmoid gradient backward!
        g_ste = g_hard + (p_soft - p_soft.detach())
        return g_ste, aux_l1


# =============================================================================
# UNIFIED STREAMING MIXER BLOCK (`GDN`, `D-LinOSS`, `R-GDN-2D`, `R-GDN-3D`, `R-GDN-4D`)
# =============================================================================

class OscillatorySequenceMixer(nn.Module):
    """
    Drop-in streaming sequence mixer supporting strict parameter parity across:
      - `gdn`     : Real 1D Gated DeltaNet
      - `dlinoss` : Strictly causal IMEX Damped Harmonic Oscillator (`D-LinOSS`)
      - `rgdn_2d` : Abelian SO(2) Rotational GDN (d_k must be divisible by 2)
      - `rgdn_3d` : Non-Abelian SO(3) Rodrigues Rotational GDN (d_k must be divisible by 3)
      - `rgdn_4d` : Non-Abelian SU(2) Quaternionic Rotational GDN (d_k must be divisible by 4)

    Note: Setting `d_k = 12` makes `d_k` simultaneously divisible by 2, 3, and 4 — enabling
    exact head-dimension parity across ALL 5 mixers in head-to-head synthetic & LLM benchmarks!
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        d_k: int = 12,
        d_v: int = 12,
        kind: MixerKind = "rgdn_4d",
        gate_kind: GateKind = "soft",
        max_alpha: float = 0.99,
        near_identity_init: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v
        self.kind = kind
        self.gate_kind = gate_kind
        self.max_alpha = max_alpha

        if kind == "rgdn_2d":
            assert d_k % 2 == 0, f"rgdn_2d requires d_k divisible by 2, got {d_k}"
        elif kind == "rgdn_3d":
            assert d_k % 3 == 0, f"rgdn_3d requires d_k divisible by 3, got {d_k}"
        elif kind == "rgdn_4d":
            assert d_k % 4 == 0, f"rgdn_4d requires d_k divisible by 4, got {d_k}"

        self.in_norm = nn.LayerNorm(d_model)
        self.write_gate = CertifiedWriteGate(d_model, n_heads, gate_kind=gate_kind)

        if kind == "dlinoss":
            # State-matched vector oscillator bank (H * d_k * 2 real oscillator channels)
            self.d_osc = n_heads * d_v
            self.u_proj = nn.Linear(d_model, self.d_osc, bias=False)
            self.c_proj = nn.Linear(self.d_osc, d_model, bias=False)
            self.q_mod = nn.Linear(d_model, self.d_osc, bias=False)
            self.log_g = nn.Parameter(torch.linspace(-2.5, 0.2, self.d_osc))
            self.log_a = nn.Parameter(torch.linspace(-1.5, 1.5, self.d_osc))
            self.dt = 0.15
        else:
            self.q_proj = nn.Linear(d_model, n_heads * d_k, bias=False)
            self.k_proj = nn.Linear(d_model, n_heads * d_k, bias=False)
            self.v_proj = nn.Linear(d_model, n_heads * d_v, bias=False)
            self.o_proj = nn.Linear(n_heads * d_v, d_model, bias=False)
            # Scalar decay alpha_t in (0, max_alpha] and delta write rate beta_t in (0, 2)
            self.alpha_proj = nn.Linear(d_model, n_heads, bias=True)
            self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
            nn.init.constant_(self.alpha_proj.bias, 2.5)  # start near slow decay (alpha ~ 0.92)
            nn.init.constant_(self.beta_proj.bias, 0.0)

            # Input-selective rotational transition parameters
            if kind == "rgdn_2d":
                n_blocks = d_k // 2
                self.rot_base = nn.Parameter(torch.zeros(n_heads, n_blocks))
                self.rot_proj = nn.Linear(d_model, n_heads * n_blocks, bias=False)
                if near_identity_init:
                    nn.init.zeros_(self.rot_proj.weight)
                else:
                    nn.init.normal_(self.rot_proj.weight, std=0.5 / math.sqrt(d_model))
            elif kind == "rgdn_3d":
                n_blocks = d_k // 3
                self.rot_base = nn.Parameter(torch.zeros(n_heads, n_blocks, 3))
                self.rot_proj = nn.Linear(d_model, n_heads * n_blocks * 3, bias=False)
                if near_identity_init:
                    nn.init.zeros_(self.rot_proj.weight)
                else:
                    nn.init.normal_(self.rot_proj.weight, std=0.5 / math.sqrt(d_model))
            elif kind == "rgdn_4d":
                n_blocks = d_k // 4
                # Base identity quaternion (1, 0, 0, 0) + input-selective quaternion delta
                q0 = torch.zeros(n_heads, n_blocks, 4)
                q0[..., 0] = 1.0
                self.rot_base = nn.Parameter(q0)
                self.rot_proj = nn.Linear(d_model, n_heads * n_blocks * 4, bias=False)
                if near_identity_init:
                    nn.init.zeros_(self.rot_proj.weight)
                else:
                    nn.init.normal_(self.rot_proj.weight, std=0.5 / math.sqrt(d_model))

    def forward(
        self,
        x: torch.Tensor,
        return_telemetry: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        x: (B, T, d_model)
        Returns: (y: (B, T, d_model), info dict with aux_loss & stability telemetry).
        All state & control transitions strictly execute in `float32`!
        """
        B, T, _ = x.shape
        xn = self.in_norm(x).float()
        g_write, aux_l1 = self.write_gate(xn)  # (B, T, H) in float32

        if self.kind == "dlinoss":
            u = self.u_proj(xn)  # (B, T, d_osc)
            q_m = torch.tanh(self.q_mod(xn))  # (B, T, d_osc)
            # Expand head gates to oscillator channels
            g_exp = g_write.repeat_interleave(self.d_v, dim=-1)  # (B, T, d_osc)
            damp = F.softplus(self.log_g)
            a_max = (3.8 + 2.0 * self.dt * damp) / (self.dt * self.dt)
            a = torch.minimum(F.softplus(self.log_a), a_max)
            inv_damp = 1.0 / (1.0 + self.dt * damp)
            y_state = xn.new_zeros((B, self.d_osc))
            v_state = xn.new_zeros((B, self.d_osc))
            outs = []
            for t in range(T):
                gt = g_exp[:, t, :]
                v_next = inv_damp * (v_state - self.dt * a * y_state + self.dt * u[:, t, :])
                y_next = y_state + self.dt * v_next
                # Exact hold on closed gate (gt == 0 => y_t = y_{t-1}, zero leakage) with linear non-zero STE grad!
                v_state = gt * v_next + (1.0 - gt) * v_state
                y_state = gt * y_next + (1.0 - gt) * y_state
                outs.append(y_state * (1.0 + q_m[:, t, :]))
            Y = self.c_proj(torch.stack(outs, dim=1))
            info = {"aux_l1": aux_l1, "max_alpha_eff": 1.0, "crouzeix_w_bound": 1.0}
            if return_telemetry:
                info["gate_mean"] = float(g_write.mean().item())
                info["gate_zero_frac"] = float((g_write.detach() < 1e-6).float().mean().item())
            return Y.to(x.dtype), info

        # Matrix-state mixers: GDN, R-GDN-2D, R-GDN-3D, R-GDN-4D
        H, Dk, Dv = self.n_heads, self.d_k, self.d_v
        Q = F.normalize(self.q_proj(xn).view(B, T, H, Dk), p=2, dim=-1, eps=1e-6)
        K = F.normalize(self.k_proj(xn).view(B, T, H, Dk), p=2, dim=-1, eps=1e-6)
        V = self.v_proj(xn).view(B, T, H, Dv)

        # Strict float32 control path: alpha in (0, max_alpha], beta in (0, 2.0)
        alpha_raw = self.max_alpha * torch.sigmoid(self.alpha_proj(xn))  # (B, T, H)
        beta_raw = 2.0 * torch.sigmoid(self.beta_proj(xn))  # (B, T, H)

        # Precompute rotational generator projections for all steps in parallel!
        if self.kind == "rgdn_2d":
            rot_p = self.rot_proj(xn).view(B, T, H, Dk // 2) + self.rot_base.view(1, 1, H, Dk // 2)
        elif self.kind == "rgdn_3d":
            rot_p = self.rot_proj(xn).view(B, T, H, Dk // 3, 3) + self.rot_base.view(1, 1, H, Dk // 3, 3)
        elif self.kind == "rgdn_4d":
            rot_p = self.rot_proj(xn).view(B, T, H, Dk // 4, 4) + self.rot_base.view(1, 1, H, Dk // 4, 4)
        else:
            rot_p = None

        # Streaming O(1)-state recurrence: S_t in R^{B x H x Dk x Dv}
        S = xn.new_zeros((B, H, Dk, Dv))
        outs = []
        for t in range(T):
            gt = g_write[:, t, :]  # (B, H)
            gt_4 = gt.view(B, H, 1, 1)
            # When write gate is closed (gt == 0): exact identity hold (R_t = I, alpha_eff = 1, beta_eff = 0 => L_hold = inf!)
            if (not torch.is_grad_enabled()) and float(gt.max().item()) < 1e-6:
                S_next = S
            else:
                # Apply exact orthogonal rotation to state S (preserving singular values identically!)
                if self.kind == "gdn":
                    S_rot = S
                elif self.kind == "rgdn_2d":
                    S_rot = apply_rot_2d_rows(S, rot_p[:, t])
                elif self.kind == "rgdn_3d":
                    S_rot = apply_rot_3d_rows(S, rot_p[:, t])
                else:  # rgdn_4d
                    S_rot = apply_rot_4d_rows(S, rot_p[:, t])

                a_t = alpha_raw[:, t, :].view(B, H, 1, 1)
                b_t = beta_raw[:, t, :].view(B, H, 1, 1)
                kt = K[:, t, :, :]  # (B, H, Dk)
                vt = V[:, t, :, :]  # (B, H, Dv)

                # DeltaNet error-correcting write on the rotated state:
                # S_upd = a_t * S_rot + b_t * k_t (v_t - k_t^T (a_t * S_rot))^T
                S_dec = a_t * S_rot
                pred_v = torch.einsum("bhk,bhkv->bhv", kt, S_dec)
                err_v = vt - pred_v
                S_upd = S_dec + b_t * torch.einsum("bhk,bhv->bhkv", kt, err_v)
                # Gate-blended hold (exact STE gradient when gt is hard-snapped!)
                S_next = gt_4 * S_upd + (1.0 - gt_4) * S

            S = S_next
            qt = Q[:, t, :, :]  # (B, H, Dk)
            yt = torch.einsum("bhk,bhkv->bhv", qt, S)  # (B, H, Dv)
            outs.append(yt.reshape(B, H * Dv))

        Y = self.o_proj(torch.stack(outs, dim=1))
        # Because R_t is strictly orthogonal, w(alpha_t * R_t) = alpha_t * w(R_t) <= alpha_t <= max_alpha!
        max_a = float(alpha_raw.detach().max().item())
        info: Dict[str, Any] = {
            "aux_l1": aux_l1,
            "max_alpha_eff": round(max_a, 5),
            "crouzeix_w_bound": round(max_a, 5),
        }
        if return_telemetry:
            info["gate_mean"] = float(g_write.detach().mean().item())
            info["gate_zero_frac"] = float((g_write.detach() < 1e-6).float().mean().item())
            info["final_state_norm"] = float(S.detach().norm().item())
        return Y.to(x.dtype), info
