"""
Pathway 1 geometric bridge primitives:
- Semi-orthogonal (Stiefel) & Orthogonal Procrustes without zero-padding (fixes F9b)
- Isometric norm-preserving vs asymmetric regression scaling (fixes F9a)
- Non-anisotropic geometry metrics: centered cosine, linear CKA, kNN@k, effective rank,
  anisotropy, and massive-activation ratio (fixes F9d)
- `batter`-style DormantTriggerGate with Lemma A.1 certified f32 deadband (0-HURT bypass)
"""

from __future__ import annotations

from typing import Dict, Literal, Optional, Tuple

import torch
import torch.nn as nn

ScaleMode = Literal["isometric", "regression"]
GateVerdict = Literal["CERTIFIED_OPEN", "CERTIFIED_CLOSED", "UNRESOLVED_DORMANT"]


def centered_cosine(X: torch.Tensor, Y: torch.Tensor, eps: float = 1e-8) -> float:
    Xc = X - X.mean(dim=0, keepdim=True)
    Yc = Y - Y.mean(dim=0, keepdim=True)
    num = (Xc * Yc).sum(dim=-1)
    den = Xc.norm(dim=-1) * Yc.norm(dim=-1) + eps
    return (num / den).mean().item()


def linear_cka(X: torch.Tensor, Y: torch.Tensor, eps: float = 1e-12) -> float:
    Xc = X - X.mean(dim=0, keepdim=True)
    Yc = Y - Y.mean(dim=0, keepdim=True)
    hsic_xy = (Xc.T @ Yc).pow(2).sum()
    hsic_xx = (Xc.T @ Xc).pow(2).sum()
    hsic_yy = (Yc.T @ Yc).pow(2).sum()
    return (hsic_xy / (torch.sqrt(hsic_xx * hsic_yy) + eps)).item()


def knn_overlap(X: torch.Tensor, Y: torch.Tensor, k: int = 10) -> float:
    Xc = X - X.mean(dim=0, keepdim=True)
    Yc = Y - Y.mean(dim=0, keepdim=True)
    Xn = Xc / (Xc.norm(dim=-1, keepdim=True) + 1e-8)
    Yn = Yc / (Yc.norm(dim=-1, keepdim=True) + 1e-8)
    sim_x = Xn @ Xn.T
    sim_y = Yn @ Yn.T
    n = X.shape[0]
    eye = torch.eye(n, device=X.device, dtype=torch.bool)
    sim_x = sim_x.masked_fill(eye, -1e9)
    sim_y = sim_y.masked_fill(eye, -1e9)
    top_x = sim_x.topk(k=min(k, n - 1), dim=-1).indices
    top_y = sim_y.topk(k=min(k, n - 1), dim=-1).indices
    matches = (top_x.unsqueeze(-1) == top_y.unsqueeze(-2)).any(dim=-1).float().mean()
    return matches.item()


def effective_rank(H: torch.Tensor, eps: float = 1e-12) -> Tuple[float, Dict[str, int]]:
    Hc = H - H.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(Hc)
    p = (s * s) / ((s * s).sum() + eps)
    p = p.clamp_min(eps)
    erank = float(torch.exp(-(p * p.log()).sum()).item())
    cum = torch.cumsum(p, dim=0)
    pcs = {
        "pc90": int((cum < 0.90).sum().item() + 1),
        "pc95": int((cum < 0.95).sum().item() + 1),
        "pc99": int((cum < 0.99).sum().item() + 1),
    }
    return erank, pcs


def anisotropy(H: torch.Tensor, max_samples: int = 512) -> float:
    Hs = H[:max_samples]
    Hn = Hs / (Hs.norm(dim=-1, keepdim=True) + 1e-8)
    sim = Hn @ Hn.T
    n = sim.shape[0]
    mask = ~torch.eye(n, device=H.device, dtype=torch.bool)
    return sim[mask].mean().item()


def massive_activation_ratio(H: torch.Tensor, eps: float = 1e-8) -> float:
    abs_h = H.abs()
    return (abs_h.max(dim=-1).values / (abs_h.median(dim=-1).values + eps)).mean().item()


class ProcrustesBridge(nn.Module):
    """Stiefel / Orthogonal Procrustes bridge mapping ONN R^{d_x} <-> LLM R^{d_h}."""

    def __init__(self, d_x: int, d_h: int):
        super().__init__()
        assert d_x <= d_h, "Require d_x <= d_h for Stiefel semi-orthogonal Procrustes"
        self.d_x = d_x
        self.d_h = d_h
        self.register_buffer("R", torch.eye(d_x, d_h))
        self.register_buffer("s_fwd", torch.tensor(1.0))
        self.register_buffer("s_rev", torch.tensor(1.0))
        self.register_buffer("X_mean", torch.zeros(1, d_x))
        self.register_buffer("H_mean", torch.zeros(1, d_h))

    @torch.no_grad()
    def fit(
        self,
        X: torch.Tensor,
        H: torch.Tensor,
        scale_mode: ScaleMode = "isometric",
        clip_quantile: Optional[float] = None,
        proper_rotation: bool = False,
    ) -> Dict[str, float]:
        if clip_quantile is not None:
            # Exclude massive-activation outliers before computing SVD
            norms = H.norm(dim=-1)
            thresh = torch.quantile(norms, clip_quantile)
            keep = norms <= thresh
            X, H = X[keep], H[keep]

        self.X_mean.copy_(X.mean(dim=0, keepdim=True))
        self.H_mean.copy_(H.mean(dim=0, keepdim=True))
        Xc = X - self.X_mean
        Hc = H - self.H_mean

        U, S, Vt = torch.linalg.svd(Xc.T @ Hc, full_matrices=False)
        if proper_rotation and self.d_x == self.d_h:
            R_cand = U @ Vt
            if torch.linalg.det(R_cand) < 0:
                U[:, -1] = -U[:, -1]
                S[-1] = -S[-1]
        self.R.copy_(U @ Vt)

        x_norm_sq = Xc.pow(2).sum() + 1e-12
        h_norm_sq = Hc.pow(2).sum() + 1e-12
        if scale_mode == "isometric":
            s_iso = torch.sqrt(h_norm_sq / x_norm_sq)
            self.s_fwd.copy_(s_iso)
            self.s_rev.copy_(1.0 / s_iso)
        elif scale_mode == "regression":
            tr = S.sum()
            self.s_fwd.copy_(tr / x_norm_sq)
            self.s_rev.copy_(tr / h_norm_sq)
        else:
            raise ValueError(f"Unknown scale_mode: {scale_mode}")

        stiefel_err = (self.R @ self.R.T - torch.eye(self.d_x, device=X.device, dtype=X.dtype)).abs().max().item()
        return {
            "s_fwd": self.s_fwd.item(),
            "s_rev": self.s_rev.item(),
            "s_product": (self.s_fwd * self.s_rev).item(),
            "stiefel_err": stiefel_err,
        }

    def forward_to_llm(self, x: torch.Tensor) -> torch.Tensor:
        return self.s_fwd * ((x - self.X_mean) @ self.R) + self.H_mean

    def inverse_to_onn(self, h: torch.Tensor) -> torch.Tensor:
        return self.s_rev * ((h - self.H_mean) @ self.R.T) + self.X_mean


class DormantTriggerGate(nn.Module):
    """
    `batter`-style unit-sphere prefix gate with Lemma A.1 certified f32 deadband.
    Fails closed (`UNRESOLVED_DORMANT`) inside floating-point summation uncertainty eta(x),
    guaranteeing exact 0.000000 off-task logit drift when bypassed.
    """

    U_F32 = 2.0 ** -24  # 5.960464477539063e-8

    def __init__(self, d_model: int, threshold_prob: float = 0.65):
        super().__init__()
        self.d_model = d_model
        self.register_buffer("weight", torch.zeros(d_model))
        self.register_buffer("bias", torch.tensor(-5.0))
        self.threshold_prob = threshold_prob

    @staticmethod
    def unit_sphere_pool(H: torch.Tensor) -> torch.Tensor:
        """H: (..., T, D) -> unit-norm mean vector (..., D)."""
        mean_h = H.mean(dim=-2)
        return mean_h / mean_h.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    def fit_f64(
        self,
        U_pos: torch.Tensor,
        U_neg: torch.Tensor,
        l2_reg: float = 5e-4,
        steps: int = 400,
        lr: float = 0.5,
    ) -> Dict[str, float]:
        """Deterministic f64 convex L2-regularized logistic fit."""
        u_pos = U_pos.detach().to(torch.float64)
        u_neg = U_neg.detach().to(torch.float64)
        w = torch.zeros(self.d_model, dtype=torch.float64, device=u_pos.device, requires_grad=True)
        b = torch.zeros(1, dtype=torch.float64, device=u_pos.device, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], lr=lr, max_iter=steps, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss_pos = torch.nn.functional.softplus(-(u_pos @ w + b)).mean()
            loss_neg = torch.nn.functional.softplus(+(u_neg @ w + b)).mean()
            loss = loss_pos + loss_neg + 0.5 * l2_reg * (w * w).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            self.weight.copy_(w.to(self.weight.dtype))
            self.bias.copy_(b.squeeze(0).to(self.bias.dtype))
            pos_acc = (torch.sigmoid(u_pos @ w + b) >= self.threshold_prob).float().mean().item()
            neg_fpr = (torch.sigmoid(u_neg @ w + b) >= self.threshold_prob).float().mean().item()
        return {"pos_recall": pos_acc, "neg_fpr": neg_fpr}

    @torch.no_grad()
    def evaluate_certified(self, u: torch.Tensor) -> Tuple[GateVerdict, float, float]:
        """
        Evaluate single unit-sphere feature vector u in R^D against Lemma A.1 deadband:
            eta(u) = 1.01 * (m + 2) * u_f32 * (|b| + sum_i |w_i * u_i|)
        Returns (verdict, margin, eta).
        """
        w = self.weight.to(torch.float32)
        b = self.bias.to(torch.float32)
        x = u.to(torch.float32)
        z = (w * x).sum().item() + b.item()
        tau_logit = float(torch.logit(torch.tensor(self.threshold_prob)).item())
        margin = z - tau_logit
        eta = 1.01 * (self.d_model + 2) * self.U_F32 * (abs(b.item()) + (w * x).abs().sum().item())
        if abs(margin) <= eta:
            return "UNRESOLVED_DORMANT", margin, eta
        return ("CERTIFIED_OPEN" if margin > 0.0 else "CERTIFIED_CLOSED"), margin, eta
