"""
Pathway 3 analytical conversion & head-anatomy utilities:
- Exact SwiGLU Ridge optimal folding & bug-fixed empirical mean Jacobian (fixes F5)
- Original buggy zero-data fold control (for Phase 0 ablation)
- Exact DEQ resolvent inversion W_DEQ = I - (I + W_eff)^{-1} (fixes F6a)
- Lossless Bipartite Stuart-Landau SwiGLU MLP (Formulation 3B)
- `batter`-compatible universal tau_death(d) = 0.96025 / sqrt(d) 4-bucket head taxonomy
"""

from __future__ import annotations

import math
from typing import Dict, Literal, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Empirical Stage-1 ~1/sqrt(d) random-projection screening pre-filter (inherited as 0.96025
# for compatibility with prior runs; NOT a physical BKT phase-transition constant!).
# Safe head certification ALWAYS requires mandatory multi-domain zero-ablation (see Doc 09).
CHI_C = 0.96025
HeadSpecies = Literal["ZSD", "Sink-Dead", "Live-Negative", "Live-Positive"]


def tau_death(d_model: int) -> float:
    return CHI_C / math.sqrt(d_model)


def classify_head_species(
    coh: float,
    p_sink: float,
    d_model: int,
    has_virtual_sinks: bool = False,
) -> HeadSpecies:
    """
    4-bucket head taxonomy combining `batter`'s universal tau_death 3-species rule
    with McDougall et al. (2023) Negative / Copy-Suppression head protection.
    """
    t_death = tau_death(d_model)
    t_sink = 0.10 if has_virtual_sinks else 0.85
    if abs(coh) >= t_death:
        return "Live-Negative" if coh < 0.0 else "Live-Positive"
    if p_sink >= t_sink:
        return "Sink-Dead"
    return "ZSD"


@torch.no_grad()
def fold_swiglu_orig_buggy(W_up: torch.Tensor, W_down: torch.Tensor) -> torch.Tensor:
    """Original source note zero-data fold (0.5 * W_down @ W_up) — kept as ablation control."""
    return 0.5 * (W_down @ W_up)


@torch.no_grad()
def fold_swiglu_jacobian_fixed(
    W_gate: torch.Tensor,
    W_up: torch.Tensor,
    W_down: torch.Tensor,
    calib_h: torch.Tensor,
) -> torch.Tensor:
    """
    Bug-fixed empirical mean Jacobian of SwiGLU(h) = W_down (SiLU(W_gate h) * (W_up h)):
        E[J(h)] = W_down diag(E[SiLU(g)]) W_up + W_down diag(E[u * SiLU'(g)]) W_gate
    Computes u * SiLU'(g) INSIDE the sample mean (fixing F5b).
    """
    g = calib_h @ W_gate.T
    u = calib_h @ W_up.T
    sig = torch.sigmoid(g)
    silu_g = g * sig
    dsilu_g = sig * (1.0 + g * (1.0 - sig))

    mean_silu = silu_g.mean(dim=0)
    mean_u_dsilu = (u * dsilu_g).mean(dim=0)
    return (W_down * mean_silu.unsqueeze(0)) @ W_up + (W_down * mean_u_dsilu.unsqueeze(0)) @ W_gate


@torch.no_grad()
def fold_swiglu_ridge(
    X: torch.Tensor,
    Y: torch.Tensor,
    ridge_lam: float = 1e-2,
) -> Tuple[torch.Tensor, float]:
    """
    Exact Ridge-optimal D x D linear operator minimizing ||X W^T - Y||_F^2 + lam ||W||_F^2.
    Returns (W_eff of shape (D, D), explained variance R^2 on calibration batch).
    """
    D = X.shape[-1]
    XtX = X.T @ X + ridge_lam * torch.eye(D, device=X.device, dtype=X.dtype)
    XtY = X.T @ Y
    W_T = torch.linalg.solve(XtX, XtY)
    W_eff = W_T.T
    Y_hat = X @ W_eff.T
    ss_res = (Y - Y_hat).pow(2).sum().item()
    ss_tot = (Y - Y.mean(dim=0, keepdim=True)).pow(2).sum().item() + 1e-12
    r2 = 1.0 - ss_res / ss_tot
    return W_eff, r2


@torch.no_grad()
def resolvent_invert(W_eff: torch.Tensor, damping: float = 1e-3) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Exact DEQ resolvent conversion (Lean Theorem 20):
    Given residual map y = (I + W_eff) x, computes W_DEQ = I - (I + W_eff)^{-1}
    so the linear leaky DEQ equilibrium (I - W_DEQ)^{-1} x reproduces (I + W_eff) x identically.
    """
    D = W_eff.shape[0]
    eye = torch.eye(D, device=W_eff.device, dtype=W_eff.dtype)
    A = eye + W_eff
    # Damped Tikhonov inverse: (A^T A + lam I)^{-1} A^T
    inv_A = torch.linalg.solve(A.T @ A + damping * eye, A.T)
    W_deq = eye - inv_A

    eigvals = torch.linalg.eigvals(W_deq)
    max_real = eigvals.real.max().item()
    # Residual check: ||(I - W_deq)^{-1} - (I + W_eff)||_F / ||I + W_eff||_F
    recon_err = ((eye - W_deq) @ A - eye).norm().item() / (eye.norm().item() + 1e-12)
    return W_deq, {"max_real_eig_W_deq": max_real, "resolvent_identity_err": recon_err}


class BipartiteStuartLandauMLP(nn.Module):
    """
    Lossless Bipartite Visible-Hidden Dynamical SwiGLU MLP (Formulation 3B, Lean Theorem 19):
        ds_hid/dt = -s_hid + SiLU(W_gate x) * (W_up x)
        ds_vis/dt = -s_vis + W_down s_hid + x
    At equilibrium, s_vis* = x + SwiGLU(x) identically (zero rank loss, 3-body interaction).
    """

    def __init__(self, W_gate: torch.Tensor, W_up: torch.Tensor, W_down: torch.Tensor):
        super().__init__()
        self.W_gate = nn.Parameter(W_gate.detach().clone())
        self.W_up = nn.Parameter(W_up.detach().clone())
        self.W_down = nn.Parameter(W_down.detach().clone())

    def equilibrium_exact(self, x: torch.Tensor) -> torch.Tensor:
        s_hid = F.silu(x @ self.W_gate.T) * (x @ self.W_up.T)
        return x + s_hid @ self.W_down.T

    @torch.no_grad()
    def relax_euler(self, x: torch.Tensor, steps: int = 30, dt: float = 0.5) -> Tuple[torch.Tensor, float]:
        s_hid = torch.zeros(x.shape[:-1] + (self.W_gate.shape[0],), device=x.device, dtype=x.dtype)
        s_vis = x.clone()
        drive_hid = F.silu(x @ self.W_gate.T) * (x @ self.W_up.T)
        res = float("inf")
        for _ in range(steps):
            dh = -s_hid + drive_hid
            dv = -s_vis + s_hid @ self.W_down.T + x
            s_hid = s_hid + dt * dh
            s_vis = s_vis + dt * dv
            res = max(dh.abs().max().item(), dv.abs().max().item())
            if res < 1e-6:
                break
        return s_vis, res
