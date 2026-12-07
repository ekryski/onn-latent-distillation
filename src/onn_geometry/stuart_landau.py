"""
Real-coordinate widely-linear Complex Stuart-Landau oscillator bank with:
- Exact W_real <-> (A, B) isomorphism (0.5x FLOPs vs separate complex matmuls)
- Explicit unit linear leak gamma_leak = 1.0 (fixes 20x continuous-time bifurcation bug F3)
- Exact 2x2 block-diagonal JVP / VJP (fixes F1)
- True Type-II Anderson Acceleration with scale-invariant Tikhonov ridge (fixes F7)
- Exact centered (+/- beta) AsymEP & exact IFT adjoint oracle (fixes F1 & F2)
- Exact Cardano radial + exact rotation operator-split integrator (oscillator-research Paper 2)
- RLS-normalized homeostatic online fast-weight update with Lyapunov norm bound (fixes F10)
- 4 input-injection modes and modular/random static sparsity masks (oscillator-research Paper 1)
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Literal, Optional, Tuple

import torch
import torch.nn as nn

InjectionMode = Literal["additive", "phase_rot", "freq_mod", "input_gated"]
GradMode = Literal["centered_asymep", "onesided_asymep", "exact_adjoint"]


def _cardano_cubic_radial_step(r: torch.Tensor, dt: float, mu_eff: torch.Tensor, beta: float) -> torch.Tensor:
    """
    Exact backward-Euler positive root r' of:
        dt * beta * r'^3 + (1 - dt * mu_eff) * r' = r
    for dr/dt = mu_eff * r - beta * r^3 (beta > 0, r >= 0).
    Unconditionally stable without arbitrary clamping (oscillator-research Paper 2, App. E).
    """
    if beta <= 0.0:
        return r / torch.clamp(1.0 - dt * mu_eff, min=1e-6)

    a = dt * beta
    p = (1.0 - dt * mu_eff) / a
    q = -r / a
    half_q = 0.5 * q
    p_over_3 = p / 3.0
    disc = half_q * half_q + p_over_3 * p_over_3 * p_over_3

    # Handle disc >= 0 (always true whenever 1 - dt * mu_eff >= 0, which holds for mu_eff <= 0)
    disc_pos = torch.clamp(disc, min=0.0)
    sqrt_disc = torch.sqrt(disc_pos)
    u_term = -half_q + sqrt_disc
    v_term = -half_q - sqrt_disc
    cbrt_u = torch.sign(u_term) * torch.abs(u_term).clamp_min(0.0).pow(1.0 / 3.0)
    cbrt_v = torch.sign(v_term) * torch.abs(v_term).clamp_min(0.0).pow(1.0 / 3.0)
    r_real = cbrt_u + cbrt_v

    # Trigonometric branch if disc < 0 (three real roots; take largest positive root)
    if (disc < 0).any():
        neg_p_over_3 = torch.clamp(-p_over_3, min=1e-12)
        m = 2.0 * torch.sqrt(neg_p_over_3)
        cos_arg = torch.clamp((-half_q) / (neg_p_over_3.pow(1.5)), -1.0, 1.0)
        theta = torch.acos(cos_arg) / 3.0
        r_trig = m * torch.cos(theta)
        r_out = torch.where(disc >= 0, r_real, r_trig)
    else:
        r_out = r_real
    return torch.clamp(r_out, min=0.0)


class RealWidelyLinearStuartLandau(nn.Module):
    """Exact R^{2N} representation of N widely-linear complex Stuart-Landau oscillators."""

    def __init__(
        self,
        N: int = 512,
        gamma_leak: float = 1.0,
        mu_init: float = -0.05,
        omega_scale: float = 0.0,
        beta_cubic: float = 1.0,
        kappa: float = 1.0,
        injection_mode: InjectionMode = "additive",
        init_spectral_scale: float = 0.4,
    ):
        super().__init__()
        self.N = N
        self.D = 2 * N
        self.gamma_leak = float(gamma_leak)
        self.beta_cubic = float(beta_cubic)
        self.kappa = float(kappa)
        self.injection_mode: InjectionMode = injection_mode

        self.mu = nn.Parameter(torch.full((N,), float(mu_init)))
        if omega_scale > 0.0:
            self.omega = nn.Parameter(torch.linspace(-omega_scale, omega_scale, N))
        else:
            self.omega = nn.Parameter(torch.zeros(N))

        W = torch.randn(self.D, self.D) * (init_spectral_scale / math.sqrt(self.D))
        self.W_real = nn.Parameter(W)
        self.register_buffer("W0", W.detach().clone())
        self.register_buffer("coupling_mask", torch.ones(self.D, self.D))

    # --- Sparsity / Modularity Control (oscillator-research Paper 1) ---
    @torch.no_grad()
    def set_sparsity_mask(
        self,
        density: float = 1.0,
        mode: Literal["dense", "modular", "random", "uncoupled"] = "dense",
        n_modules: int = 8,
        seed: int = 0,
    ) -> None:
        """Apply static mask to W_real (enabling modular vs randomized twin ablations)."""
        if mode == "uncoupled":
            # Only self-oscillator 2x2 blocks remain (zero inter-oscillator coupling)
            mask = torch.zeros_like(self.W_real)
            idx = torch.arange(self.N, device=self.W_real.device)
            mask[idx, idx] = 1.0
            mask[idx, idx + self.N] = 1.0
            mask[idx + self.N, idx] = 1.0
            mask[idx + self.N, idx + self.N] = 1.0
        elif mode == "dense" or density >= 1.0:
            mask = torch.ones_like(self.W_real)
        elif mode == "modular":
            # Block-diagonal modules in oscillator space + tiny inter-module bridge to match density
            osc_mask = torch.zeros(self.N, self.N, device=self.W_real.device)
            blk = max(1, self.N // n_modules)
            for m in range(n_modules):
                s = m * blk
                e = self.N if m == n_modules - 1 else min(self.N, (m + 1) * blk)
                osc_mask[s:e, s:e] = 1.0
            cur_density = osc_mask.mean().item()
            gen = torch.Generator(device=self.W_real.device).manual_seed(seed)
            if cur_density > density:
                drop = (torch.rand(self.N, self.N, generator=gen, device=self.W_real.device) < (density / cur_density)).float()
                osc_mask = osc_mask * drop
            elif cur_density < density:
                need = (density - cur_density) / max(1e-8, 1.0 - cur_density)
                extra = (torch.rand(self.N, self.N, generator=gen, device=self.W_real.device) < need).float()
                osc_mask = torch.clamp(osc_mask + (1.0 - osc_mask) * extra, 0.0, 1.0)
            mask = osc_mask.repeat(2, 2)
        elif mode == "random":
            gen = torch.Generator(device=self.W_real.device).manual_seed(seed)
            osc_mask = (torch.rand(self.N, self.N, generator=gen, device=self.W_real.device) < density).float()
            mask = osc_mask.repeat(2, 2)
        else:
            raise ValueError(f"Unknown sparsity mode: {mode}")

        self.coupling_mask.copy_(mask)
        self.W_real.mul_(self.coupling_mask)
        self.W0.mul_(self.coupling_mask)

    @property
    def effective_W(self) -> torch.Tensor:
        return self.W_real * self.coupling_mask

    # --- Exact W_real <-> (A, B) Conversions (Lean Module 1) ---
    @torch.no_grad()
    def to_complex_couplings(self) -> Tuple[torch.Tensor, torch.Tensor]:
        N = self.N
        W = self.effective_W
        W_uu, W_uv = W[:N, :N], W[:N, N:]
        W_vu, W_vv = W[N:, :N], W[N:, N:]
        A = 0.5 * torch.complex(W_uu + W_vv, W_vu - W_uv)
        B = 0.5 * torch.complex(W_uu - W_vv, W_vu + W_uv)
        return A, B

    @torch.no_grad()
    def from_complex_couplings(self, A: torch.Tensor, B: torch.Tensor) -> None:
        W_uu = A.real + B.real
        W_uv = B.imag - A.imag
        W_vu = A.imag + B.imag
        W_vv = A.real - B.real
        W = torch.cat([torch.cat([W_uu, W_uv], dim=1), torch.cat([W_vu, W_vv], dim=1)], dim=0)
        self.W_real.copy_(W * self.coupling_mask)
        self.W0.copy_(self.W_real)

    # --- Core Dynamics & Exact Local Jacobian Ops (Lean Module 2) ---
    def phi(self, s: torch.Tensor) -> torch.Tensor:
        u, v = s[..., : self.N], s[..., self.N :]
        inv_r = torch.rsqrt(1.0 + u * u + v * v)
        return torch.cat([u * inv_r, v * inv_r], dim=-1)

    def vector_field(self, s: torch.Tensor, x_drive: torch.Tensor) -> torch.Tensor:
        u, v = s[..., : self.N], s[..., self.N :]
        r2 = u * u + v * v
        radial = (self.mu - self.gamma_leak) - self.beta_cubic * r2
        W = self.effective_W
        coupling = self.phi(s) @ W.T

        if self.injection_mode == "additive":
            du = radial * u - self.omega * v
            dv = radial * v + self.omega * u
            return torch.cat([du, dv], dim=-1) + coupling + self.kappa * x_drive
        elif self.injection_mode == "freq_mod":
            # Input modulates instantaneous oscillator frequency (WONN-style)
            xu = x_drive[..., : self.N]
            xv = x_drive[..., self.N :]
            w_eff = self.omega + self.kappa * xu
            du = radial * u - w_eff * v + self.kappa * xv
            dv = radial * v + w_eff * u
            return torch.cat([du, dv], dim=-1) + coupling
        elif self.injection_mode == "input_gated":
            # Input gates coupling receptivity (KomplexNet / Winfree sensitivity-style)
            gate = torch.sigmoid(self.kappa * x_drive)
            du = radial * u - self.omega * v
            dv = radial * v + self.omega * u
            return torch.cat([du, dv], dim=-1) + gate * coupling + 0.25 * self.kappa * x_drive
        elif self.injection_mode == "phase_rot":
            # Phase-pulling forcing: pulls state tangentially/radially toward x_drive
            du = radial * u - self.omega * v
            dv = radial * v + self.omega * u
            return torch.cat([du, dv], dim=-1) + coupling + self.kappa * (x_drive - s)
        else:
            raise ValueError(f"Unknown injection_mode: {self.injection_mode}")

    def _dphi_apply(self, s_star: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        u, v = s_star[..., : self.N], s_star[..., self.N :]
        vu, vv = vec[..., : self.N], vec[..., self.N :]
        inv_r = torch.rsqrt(1.0 + u * u + v * v)
        inv_r3 = inv_r * inv_r * inv_r
        dot = u * vu + v * vv
        return torch.cat([vu * inv_r - u * dot * inv_r3, vv * inv_r - v * dot * inv_r3], dim=-1)

    def jvp_at(self, s_star: torch.Tensor, delta: torch.Tensor, x_drive: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Exact analytical J(s*) @ delta in O(N^2) for all 4 injection modes (zero autograd)."""
        u, v = s_star[..., : self.N], s_star[..., self.N :]
        du, dv = delta[..., : self.N], delta[..., self.N :]
        mu_eff = self.mu - self.gamma_leak
        if self.injection_mode == "phase_rot":
            mu_eff = mu_eff - self.kappa
        w_eff = self.omega
        if self.injection_mode == "freq_mod":
            assert x_drive is not None
            w_eff = self.omega + self.kappa * x_drive[..., : self.N]
        b = self.beta_cubic
        j_int_u = (mu_eff - b * (3.0 * u * u + v * v)) * du + (-2.0 * b * u * v - w_eff) * dv
        j_int_v = (-2.0 * b * u * v + w_eff) * du + (mu_eff - b * (u * u + 3.0 * v * v)) * dv
        j_coup = self._dphi_apply(s_star, delta) @ self.effective_W.T
        if self.injection_mode == "input_gated":
            assert x_drive is not None
            j_coup = torch.sigmoid(self.kappa * x_drive) * j_coup
        return torch.cat([j_int_u, j_int_v], dim=-1) + j_coup

    def vjp_at(self, s_star: torch.Tensor, delta: torch.Tensor, x_drive: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Exact analytical J(s*)^T @ delta in O(N^2) for all 4 injection modes (zero autograd)."""
        u, v = s_star[..., : self.N], s_star[..., self.N :]
        du, dv = delta[..., : self.N], delta[..., self.N :]
        mu_eff = self.mu - self.gamma_leak
        if self.injection_mode == "phase_rot":
            mu_eff = mu_eff - self.kappa
        w_eff = self.omega
        if self.injection_mode == "freq_mod":
            assert x_drive is not None
            w_eff = self.omega + self.kappa * x_drive[..., : self.N]
        b = self.beta_cubic
        jt_int_u = (mu_eff - b * (3.0 * u * u + v * v)) * du + (-2.0 * b * u * v + w_eff) * dv
        jt_int_v = (-2.0 * b * u * v - w_eff) * du + (mu_eff - b * (u * u + 3.0 * v * v)) * dv
        d_in = delta
        if self.injection_mode == "input_gated":
            assert x_drive is not None
            d_in = torch.sigmoid(self.kappa * x_drive) * delta
        jt_coup = self._dphi_apply(s_star, d_in @ self.effective_W)
        return torch.cat([jt_int_u, jt_int_v], dim=-1) + jt_coup

    # --- Exact Operator-Split Cardano + Exact Rotation Step (Paper 2 App. E) ---
    @torch.no_grad()
    def step_operator_split(self, s: torch.Tensor, x_drive: torch.Tensor, dt: float = 0.1) -> torch.Tensor:
        """Three-stage operator split: coupling+drive -> exact Cardano cubic radial -> exact rotation."""
        W = self.effective_W
        s1 = s + dt * (self.phi(s) @ W.T + self.kappa * x_drive)
        u1, v1 = s1[..., : self.N], s1[..., self.N :]
        r = torch.sqrt(u1 * u1 + v1 * v1 + 1e-12)
        r_new = _cardano_cubic_radial_step(r, dt, self.mu - self.gamma_leak, self.beta_cubic)
        scale = r_new / r
        u2, v2 = u1 * scale, v1 * scale
        cos_w = torch.cos(dt * self.omega)
        sin_w = torch.sin(dt * self.omega)
        u3 = u2 * cos_w - v2 * sin_w
        v3 = u2 * sin_w + v2 * cos_w
        return torch.cat([u3, v3], dim=-1)

    def _radial_precond(
        self, s_ref: torch.Tensor, dt_base: float = 0.8, x_ref: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Per-oscillator strictly positive radial Newton preconditioner:
            h_i(s) = dt_base / (1 + dt_base * (max(0, gamma_leak - mu_i + 3*beta*r_i^2) + |w_eff_i|))
        Preserves fixed points F(s*) = 0 identically (h_i > 0) while eliminating cubic and
        frequency-modulated explicit-Euler stiffness on massive-activation outliers.
        """
        u, v = s_ref[..., : self.N], s_ref[..., self.N :]
        r2 = u * u + v * v
        extra = self.kappa if self.injection_mode == "phase_rot" else 0.0
        w_eff = self.omega
        if self.injection_mode == "freq_mod" and x_ref is not None:
            w_eff = self.omega + self.kappa * x_ref[..., : self.N]
        damp = (self.gamma_leak + extra - self.mu + 3.0 * self.beta_cubic * r2).clamp_min(0.0) + w_eff.abs()
        h = dt_base / (1.0 + dt_base * damp)
        return torch.cat([h, h], dim=-1)

    # --- True Type-II Anderson Acceleration Solver ---
    @torch.no_grad()
    def anderson_solve(
        self,
        f_residual: Callable[[torch.Tensor], torch.Tensor],
        s0: torch.Tensor,
        max_iter: int = 35,
        m: int = 6,
        dt: float = 0.35,
        lam: float = 1e-6,
        tol: float = 1e-5,
        warmup_steps: int = 2,
        precond_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, float, int]:
        orig_shape = s0.shape
        s = s0.reshape(-1, self.D).clone()
        B = s.shape[0]

        def _step_delta(s_cur: torch.Tensor, r_cur: torch.Tensor) -> torch.Tensor:
            if precond_fn is not None:
                return precond_fn(s_cur) * r_cur
            return dt * r_cur

        for _ in range(warmup_steps):
            r = f_residual(s)
            res_norm = r.abs().max().item()
            if res_norm < tol:
                return s.reshape(orig_shape), res_norm, 0
            s = s + _step_delta(s, r)

        X_hist = torch.zeros(B, m, self.D, device=s.device, dtype=s.dtype)
        F_hist = torch.zeros(B, m, self.D, device=s.device, dtype=s.dtype)
        eye_m = torch.eye(m, device=s.device, dtype=s.dtype)

        res_norm = float("inf")
        iters_done = 0
        for k in range(max_iter):
            iters_done = k + 1
            r = f_residual(s)
            res_norm = r.abs().max().item()
            if res_norm < tol:
                break

            delta = _step_delta(s, r)
            g = s + delta
            idx = k % m
            X_hist[:, idx] = s
            F_hist[:, idx] = delta

            hist_len = min(k + 1, m)
            if hist_len == 1:
                s = g
                continue

            Fh = F_hist[:, :hist_len]
            Xh = X_hist[:, :hist_len]
            gram = torch.bmm(Fh, Fh.transpose(1, 2))
            scale = gram.diagonal(dim1=1, dim2=2).mean(dim=1, keepdim=True).unsqueeze(-1)
            eps_floor = 1e-24 if s.dtype == torch.float64 else 1e-12
            gram = gram + (lam * scale + eps_floor) * eye_m[:hist_len, :hist_len].unsqueeze(0)
            ones = torch.ones(B, hist_len, 1, device=s.device, dtype=s.dtype)
            try:
                w = torch.linalg.solve(gram, ones)
                alpha = w / (w.sum(dim=1, keepdim=True) + 1e-12)
                s_aa = (alpha * (Xh + Fh)).sum(dim=1)
                r_aa = f_residual(s_aa)
                finite_aa = torch.isfinite(r_aa).all(dim=-1)
                use_aa = (finite_aa & (r_aa.norm(dim=-1) <= 2.0 * r.norm(dim=-1))).unsqueeze(-1)
                s = torch.where(use_aa, s_aa, g)
            except RuntimeError:
                s = g

        return s.reshape(orig_shape), res_norm, iters_done

    @torch.no_grad()
    def solve_free(
        self,
        x_drive: torch.Tensor,
        s_init: Optional[torch.Tensor] = None,
        max_iter: int = 35,
        tol: float = 1e-5,
    ) -> Tuple[torch.Tensor, float, int]:
        x_flat = x_drive.reshape(-1, self.D)
        if s_init is None:
            # Smooth cubic-aware warm start: linear for small |x|, cube-root for large |x|
            xu, xv = x_flat[:, : self.N], x_flat[:, self.N :]
            xr2 = (self.kappa * self.kappa) * (xu * xu + xv * xv)
            inv_scale = (1.0 + self.beta_cubic * xr2).pow(-1.0 / 3.0) / max(0.5, self.gamma_leak)
            s0 = (self.kappa * x_flat) * torch.cat([inv_scale, inv_scale], dim=-1)
            s0 = s0.reshape(x_drive.shape)
        else:
            s0 = s_init
        return self.anderson_solve(
            lambda s: self.vector_field(s, x_flat),
            s0,
            max_iter=max_iter,
            tol=tol,
            precond_fn=lambda s_c: self._radial_precond(s_c, x_ref=x_flat),
        )

    # --- Exact Centered AsymEP & Exact IFT Adjoint Oracle (Lean Module 3) ---
    @torch.no_grad()
    def compute_asymep_grads(
        self,
        s_star: torch.Tensor,
        x_drive: torch.Tensor,
        grad_L_s: torch.Tensor,
        beta_nudge: float = 1e-3,
        mode: GradMode = "centered_asymep",
        tol: float = 1e-7,
    ) -> Tuple[Dict[str, torch.Tensor], float, int]:
        """
        Backprop-free exact gradients wrt (W_real, mu, omega) for non-conservative equilibria.
        grad_L_s must be the per-sample loss gradient dL_sample/ds* (averaging across batch B
        is applied here so loss = mean_b L_sample(s*_b)).
        """
        s_flat = s_star.reshape(-1, self.D)
        x_flat = x_drive.reshape(-1, self.D)
        g_flat = grad_L_s.reshape(-1, self.D)
        B = s_flat.shape[0]
        h_star = self._radial_precond(s_flat, x_ref=x_flat)

        if mode == "exact_adjoint":
            f_adj = lambda lam: self.vjp_at(s_flat, lam, x_flat) - g_flat
            lam_hat, adj_res, adj_iters = self.anderson_solve(
                f_adj,
                torch.zeros_like(s_flat),
                max_iter=35,
                warmup_steps=1,
                tol=tol,
                precond_fn=lambda _lam: h_star,
            )
        else:
            def f_nudged(s: torch.Tensor, sign: float) -> torch.Tensor:
                delta = s - s_flat
                corr = self.vjp_at(s_flat, delta, x_flat) - self.jvp_at(s_flat, delta, x_flat)
                return self.vector_field(s, x_flat) + corr - (sign * beta_nudge) * g_flat

            precond_nudge = lambda s: torch.minimum(self._radial_precond(s, x_ref=x_flat), h_star)
            s_pos, res_p, it_p = self.anderson_solve(
                lambda s: f_nudged(s, +1.0),
                s_flat,
                max_iter=30,
                warmup_steps=1,
                tol=tol,
                precond_fn=precond_nudge,
            )
            if mode == "onesided_asymep":
                lam_hat = (s_pos - s_flat) / beta_nudge
                adj_res, adj_iters = res_p, it_p
            else:
                s_neg, res_n, it_n = self.anderson_solve(
                    lambda s: f_nudged(s, -1.0),
                    s_flat,
                    max_iter=30,
                    warmup_steps=1,
                    tol=tol,
                    precond_fn=precond_nudge,
                )
                lam_hat = (s_pos - s_neg) / (2.0 * beta_nudge)
                adj_res, adj_iters = max(res_p, res_n), it_p + it_n

        phi_star = self.phi(s_flat)
        lam_for_W = lam_hat
        if self.injection_mode == "input_gated":
            lam_for_W = torch.sigmoid(self.kappa * x_flat) * lam_hat
        grad_W = (-(lam_for_W.T @ phi_star) / B) * self.coupling_mask

        u, v = s_flat[:, : self.N], s_flat[:, self.N :]
        lu, lv = lam_hat[:, : self.N], lam_hat[:, self.N :]
        grad_mu = -(lu * u + lv * v).mean(dim=0)
        grad_omega = -(-lu * v + lv * u).mean(dim=0)

        return {"W_real": grad_W, "mu": grad_mu, "omega": grad_omega}, adj_res, adj_iters

    # --- Stability Diagnostics & RLS Homeostatic Online Update (Lean Module 6) ---
    @torch.no_grad()
    def estimate_sym_log_norm(self, n_power_iters: int = 8) -> float:
        """
        Exact lambda_max((W + W^T)/2) via float64 eigvalsh on CPU.
        NOTE (2026-12-07 Lean self-audit): certifies LOCAL s=0 stability where D_phi(0) = I.
        For GLOBAL contractivity with nonlinear phi(s), W and D_phi(s) need not commute
        (e.g. skew W with sym(W)=0 can yield positive Rayleigh quotient on W D_phi), so
        global contractivity requires ||W||_op < m_0 (use `estimate_exact_op_norm`).
        """
        W_cpu = self.effective_W.detach().cpu().to(torch.float64)
        if float(W_cpu.norm().item()) < 1e-12:
            return 0.0
        W_sym = 0.5 * (W_cpu + W_cpu.T)
        return float(torch.linalg.eigvalsh(W_sym).max().item())

    @torch.no_grad()
    def estimate_exact_op_norm(self) -> float:
        """Exact spectral norm ||W||_2 via float64 SVD on CPU — certified sufficient global contractivity bound (||W||_op < m_0)."""
        W_cpu = self.effective_W.detach().cpu().to(torch.float64)
        if float(W_cpu.norm().item()) < 1e-12:
            return 0.0
        return float(torch.linalg.matrix_norm(W_cpu, ord=2).item())

    @staticmethod
    @torch.no_grad()
    def estimate_op_norm(M: torch.Tensor, n_iters: int = 12) -> float:
        """Fast, rank-deficiency-safe spectral norm ||M||_2 via power iteration (MPS-native)."""
        frob = M.norm().item()
        if not math.isfinite(frob) or frob < 1e-12:
            return 0.0
        v = torch.ones(M.shape[1], device=M.device, dtype=M.dtype)
        # Mix deterministic non-uniform start so repeated columns don't cancel
        idx = torch.arange(M.shape[1], device=M.device, dtype=M.dtype)
        v = torch.sin(idx * 1.6180339 + 0.5)
        v = v / (v.norm() + 1e-12)
        sigma = 0.0
        for _ in range(n_iters):
            u = M @ v
            u_norm = u.norm().item()
            if u_norm < 1e-12:
                return 0.0
            u = u / u_norm
            v = M.T @ u
            sigma = v.norm().item()
            if sigma < 1e-12:
                return 0.0
            v = v / sigma
        return min(sigma, frob)

    @staticmethod
    @torch.no_grad()
    def estimate_numerical_radius(M: torch.Tensor, n_angles: int = 16) -> float:
        """
        Family 325 Complete Crouzeix numerical radius:
            w(M) = max_{theta in [0, 2*pi)} lambda_max(Re(e^{i*theta} M))
        For real M, Re(e^{i*theta} M) = cos(theta)*(M + M^T)/2 + i*sin(theta)*(M - M^T)/2.
        Evaluated in float64 on CPU via batched Hermitian eigvalsh; bounds every k-step
        non-normal matrix polynomial via ||P[M]||_2 <= 2 sup_{|z| <= w(M)} ||P(z)||_2.
        """
        M_cpu = M.detach().cpu().to(torch.float64)
        frob = M_cpu.norm().item()
        if not math.isfinite(frob) or frob < 1e-12:
            return 0.0
        sym = 0.5 * (M_cpu + M_cpu.T)
        skew = 0.5 * (M_cpu - M_cpu.T)
        thetas = torch.linspace(0.0, math.pi, steps=n_angles + 1, dtype=torch.float64)[:-1]
        c = torch.cos(thetas).view(-1, 1, 1)
        s = torch.sin(thetas).view(-1, 1, 1)
        H = torch.complex(c * sym.unsqueeze(0), s * skew.unsqueeze(0))
        eigs = torch.linalg.eigvalsh(H)
        return float(eigs.abs().max().item())

    @staticmethod
    @torch.no_grad()
    def compute_closed_gate_leakage_horizon(gates: torch.Tensor, delta: float = 1e-3) -> Dict[str, float]:
        """
        Family 148 closed-gate leakage horizon under soft gating Theta_t = (1 - g_t) Theta_{t-1} + g_t v_t:
            chi_closed = -E[log(1 - g_t)],   L_hold(delta) = log(1 / delta) / chi_closed.
        Returns finite L_hold for soft gates and math.inf when chi_closed == 0 (hard zero-bypass).
        """
        g = gates.detach().cpu().to(torch.float64).clamp(0.0, 1.0 - 1e-12)
        chi_mean = float((-torch.log1p(-g)).mean().item())
        chi_max = float((-torch.log1p(-g)).max().item())
        log_inv_d = math.log(1.0 / max(delta, 1e-15))
        l_mean = float("inf") if chi_mean <= 1e-15 else log_inv_d / chi_mean
        l_worst = float("inf") if chi_max <= 1e-15 else log_inv_d / chi_max
        return {
            "chi_closed_mean": chi_mean,
            "chi_closed_max": chi_max,
            "L_hold_mean_tokens": l_mean,
            "L_hold_worst_tokens": l_worst,
        }

    @staticmethod
    @torch.no_grad()
    def oscillator_xray(
        W: torch.Tensor,
        s_traj: Optional[torch.Tensor] = None,
        W0: Optional[torch.Tensor] = None,
        n_angles: int = 16,
    ) -> Dict[str, Any]:
        """
        6-point Oscillator X-Ray spectral, asymmetry, effective-rank, Crouzeix, and PLV audit.
        Proves whether the oscillator's learned couplings W carry structured non-reciprocal dynamics
        rather than collapsing to symmetric, rank-1, or incoherent noise.
        """
        W_cpu = W.detach().cpu().to(torch.float64)
        frob = float(W_cpu.norm().item())
        sym = 0.5 * (W_cpu + W_cpu.T)
        skew = 0.5 * (W_cpu - W_cpu.T)
        skew_ratio = float(skew.norm().item() / (frob + 1e-12))

        sym_log_norm = float(torch.linalg.eigvalsh(sym).max().item()) if frob > 1e-12 else 0.0
        w_crouzeix = RealWidelyLinearStuartLandau.estimate_numerical_radius(W_cpu, n_angles=n_angles)

        eigs = torch.linalg.eigvals(W_cpu) if frob > 1e-12 else torch.zeros(1, dtype=torch.complex128)
        spec_radius = float(eigs.abs().max().item())
        max_real_eig = float(eigs.real.max().item())
        max_imag_eig = float(eigs.imag.abs().max().item())

        svals = torch.linalg.svdvals(W_cpu)
        op_norm = float(svals[0].item()) if svals.numel() > 0 else 0.0
        p = (svals * svals) / (svals.pow(2).sum() + 1e-18)
        eff_rank = float(torch.exp(-(p * (p.clamp_min(1e-18)).log()).sum()).item()) if frob > 1e-12 else 0.0

        report: Dict[str, Any] = {
            "op_norm": round(op_norm, 5),
            "frob_norm": round(frob, 5),
            "sym_log_norm": round(sym_log_norm, 5),
            "crouzeix_num_radius": round(w_crouzeix, 5),
            "crouzeix_2w_bound": round(2.0 * w_crouzeix, 5),
            "spectral_radius": round(spec_radius, 5),
            "max_real_eig": round(max_real_eig, 5),
            "max_imag_eig": round(max_imag_eig, 5),
            "skew_ratio": round(skew_ratio, 5),
            "effective_rank": round(eff_rank, 3),
            "top5_singular_vals": [round(float(x), 4) for x in svals[:5].tolist()],
        }

        if W0 is not None:
            dW = W_cpu - W0.detach().cpu().to(torch.float64)
            dsvals = torch.linalg.svdvals(dW)
            dfrob = float(dW.norm().item())
            dp = (dsvals * dsvals) / (dsvals.pow(2).sum() + 1e-18)
            deff_rank = float(torch.exp(-(dp * (dp.clamp_min(1e-18)).log()).sum()).item()) if dfrob > 1e-12 else 0.0
            dskew_ratio = float((0.5 * (dW - dW.T)).norm().item() / (dfrob + 1e-12))
            report["delta_W_op_norm"] = round(float(dsvals[0].item()), 5)
            report["delta_W_frob_norm"] = round(dfrob, 5)
            report["delta_W_effective_rank"] = round(deff_rank, 3)
            report["delta_W_skew_ratio"] = round(dskew_ratio, 5)

        if s_traj is not None and s_traj.ndim == 2 and s_traj.shape[0] >= 2:
            S_cpu = s_traj.detach().cpu().to(torch.float64)
            N_osc = S_cpu.shape[1] // 2
            u, v = S_cpu[:, :N_osc], S_cpu[:, N_osc:]
            phases = torch.atan2(v, u)  # (T, N_osc)
            unit_z = torch.complex(torch.cos(phases), torch.sin(phases))  # (T, N_osc)
            # Pairwise PLV matrix: |mean_t exp(i (phi_j(t) - phi_k(t)))| = |Z^H Z| / T
            plv_mat = (unit_z.conj().T @ unit_z).abs() / float(S_cpu.shape[0])
            mask = ~torch.eye(N_osc, dtype=torch.bool)
            off_diag = plv_mat[mask]
            amp = torch.sqrt(u * u + v * v)
            report["plv_mean"] = round(float(off_diag.mean().item()), 5) if off_diag.numel() > 0 else 0.0
            report["plv_p90"] = round(float(torch.quantile(off_diag, 0.90).item()), 5) if off_diag.numel() > 0 else 0.0
            report["mean_osc_amp"] = round(float(amp.mean().item()), 5)
            report["max_osc_amp"] = round(float(amp.max().item()), 5)

        return report

    @torch.no_grad()
    def online_fast_weight_update(
        self,
        s_star: torch.Tensor,
        grad_W: torch.Tensor,
        eta_fast: float = 0.05,
        decay: float = 0.01,
        delta_max: float = 0.005,
        rls_eps: float = 1.0,
        max_sym_log_norm: Optional[float] = None,
        max_crouzeix_radius: Optional[float] = None,
        max_op_norm: Optional[float] = None,
    ) -> float:
        """
        RLS-normalized, norm-clipped, leak-anchored fast-weight update (Lean Theorem 21):
            W_{t+1} = (1 - decay) W_t + decay W_0 + clip(-eta / (mean ||phi||^2 + eps) * grad_W, delta_max)
        Guarantees ||W_t||_op <= ||W_0||_op + delta_max / decay for all t >= 0.
        Optionally enforces:
          - Global contractivity (Lean `coupled_dissipative_of_op_norm_lt_leak`): ||W||_op <= max_op_norm < m_0
          - Local s=0 log-norm clamp: lambda_max((W + W^T)/2) <= max_sym_log_norm
          - Crouzeix numerical radius: w(W) <= max_crouzeix_radius
        """
        phi_sq = self.phi(s_star.reshape(-1, self.D)).pow(2).sum(dim=-1).mean().item()
        # Apply coupling mask BEFORE exact spectral-norm clipping so masking never increases ||step||_2!
        step = (-(eta_fast / (phi_sq + rls_eps)) * grad_W) * self.coupling_mask
        step_norm = float(torch.linalg.matrix_norm(step.detach().cpu().to(torch.float64), ord=2).item())
        if step_norm > delta_max:
            step = step * (delta_max / (step_norm + 1e-12))

        self.W_real.mul_(1.0 - decay).add_(decay * self.W0).add_(step)
        self.W_real.mul_(self.coupling_mask)

        # Enforce certified global contractivity ||W||_op <= max_op_norm (Lean Theorem 8b),
        # local s=0 log-norm clamp, and optional Crouzeix radius by contracting toward 0.
        if max_op_norm is not None:
            op_n = self.estimate_exact_op_norm()
            if op_n > max_op_norm:
                self.W_real.mul_(max_op_norm / (op_n + 1e-12))
        sym_ln = self.estimate_sym_log_norm()
        if max_sym_log_norm is not None and sym_ln > max_sym_log_norm:
            self.W_real.mul_(max_sym_log_norm / (sym_ln + 1e-12))
            sym_ln = self.estimate_sym_log_norm()
        if max_crouzeix_radius is not None:
            w_rad = self.estimate_numerical_radius(self.effective_W, n_angles=12)
            if w_rad > max_crouzeix_radius:
                self.W_real.mul_(max_crouzeix_radius / (w_rad + 1e-12))
                sym_ln = self.estimate_sym_log_norm()
        return sym_ln
