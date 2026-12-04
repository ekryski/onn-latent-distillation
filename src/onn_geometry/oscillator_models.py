"""
Alternative oscillator physics models and Paper 1 mandatory attribution controls:
- LeakyIntegratorBank (oscillator-research Paper 2 mandatory integration control)
- DLinOSSLayer (Damped Linear Oscillatory SSM — Boyer et al. 2025, O(log T) scannable)
- HigherOrderTriadicSL (3-body low-rank multiplicative coupling — Tanaka-Aoyagi / Skardal-Arenas)
- InertialStuartLandau (2nd-order Ermentrout-style inertia for genuine physical hysteresis)
- DelayCoupledSL (multi-lag Schuster-Wagner / FSN discrete token delay bank)
- LinearDeltaNetMemory (exact 1-step delta-rule fast-weight memory — Pathway 4 control)
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .stuart_landau import RealWidelyLinearStuartLandau


class LeakyIntegratorBank(nn.Module):
    """
    State-matched log-spaced leaky integrator bank (oscillator-research Paper 2, App. E):
        x_t = (1 - a) * x_{t-1} + a * tanh(g * u_t)
    Mandatory control separating plain leaky integration from coupled oscillation.
    """

    def __init__(self, D: int = 1024, tau_min: float = 1.0, tau_max: float = 64.0):
        super().__init__()
        self.D = D
        taus = torch.logspace(math.log10(tau_min), math.log10(tau_max), D)
        a = 1.0 - torch.exp(-1.0 / taus)
        self.register_buffer("a", a)
        self.gain = nn.Parameter(torch.ones(D))

    def forward_sequence(self, U: torch.Tensor) -> torch.Tensor:
        """U: (B, T, D) -> (B, T, D)."""
        B, T, D = U.shape
        x = torch.zeros(B, D, device=U.device, dtype=U.dtype)
        outs = []
        for t in range(T):
            x = (1.0 - self.a) * x + self.a * torch.tanh(self.gain * U[:, t])
            outs.append(x)
        return torch.stack(outs, dim=1)


class DLinOSSLayer(nn.Module):
    """
    Damped Linear Oscillatory State-Space Model (Boyer et al., 2025 / Rusch & Rus, 2025):
        v_{t+1} = (1 / (1 + dt * g)) * (v_t - dt * a * y_t + dt * B u_t)
        y_{t+1} = y_t + dt * v_{t+1}
    Uses implicit-explicit (IMEX) damped discretization with eigenvalues constrained inside
    the unit disk (a > 0, g >= 0, dt small). Linear recurrence supports O(log T) parallel scan.
    """

    def __init__(self, d_state: int = 512, d_in: int = 1024, dt: float = 0.1):
        super().__init__()
        self.d_state = d_state
        self.d_in = d_in
        self.dt = dt
        # Parameterize damping g > 0 and stiffness a > 0 via softplus for unit-disk stability
        self.log_g = nn.Parameter(torch.linspace(-2.5, 0.5, d_state))
        self.log_a = nn.Parameter(torch.linspace(-2.0, 1.5, d_state))
        self.B_in = nn.Linear(d_in, d_state, bias=False)
        self.C_out = nn.Linear(d_state, d_in, bias=False)

    def step_params(self) -> Tuple[torch.Tensor, torch.Tensor]:
        g = F.softplus(self.log_g)
        # Keep eigenvalues inside unit disk: dt^2 * a <= 4 + 2 * dt * g
        a_max = (3.8 + 2.0 * self.dt * g) / (self.dt * self.dt)
        a = torch.minimum(F.softplus(self.log_a), a_max)
        return g, a

    def forward_sequence(self, U: torch.Tensor) -> torch.Tensor:
        """U: (B, T, d_in) -> (B, T, d_in)."""
        B, T, _ = U.shape
        g, a = self.step_params()
        inv_damp = 1.0 / (1.0 + self.dt * g)
        Bu = self.B_in(U)
        y = torch.zeros(B, self.d_state, device=U.device, dtype=U.dtype)
        v = torch.zeros(B, self.d_state, device=U.device, dtype=U.dtype)
        ys = []
        for t in range(T):
            v = inv_damp * (v - self.dt * a * y + self.dt * Bu[:, t])
            y = y + self.dt * v
            ys.append(y)
        Y = torch.stack(ys, dim=1)
        return self.C_out(Y)


class HigherOrderTriadicSL(RealWidelyLinearStuartLandau):
    """
    Higher-Order (3-body) Stuart-Landau bank (Tanaka-Aoyagi 2011 / Skardal-Arenas 2019):
        F_triadic(s) = F_SL(s) + C ( (U phi(s)) * (V phi(s)) )
    Low-rank rank-R multiplicative coupling breaks O(N) pairwise capacity limits and mirrors
    SwiGLU's 3-body interaction without full O(N^3) tensor cost.
    """

    def __init__(self, N: int = 512, triadic_rank: int = 128, triadic_scale: float = 0.25, **kwargs):
        super().__init__(N=N, **kwargs)
        self.triadic_rank = triadic_rank
        scale = triadic_scale / math.sqrt(self.D)
        self.U_tri = nn.Parameter(torch.randn(triadic_rank, self.D) * scale)
        self.V_tri = nn.Parameter(torch.randn(triadic_rank, self.D) * scale)
        self.C_tri = nn.Parameter(torch.randn(self.D, triadic_rank) * (1.0 / math.sqrt(triadic_rank)))

    def vector_field(self, s: torch.Tensor, x_drive: torch.Tensor) -> torch.Tensor:
        base = super().vector_field(s, x_drive)
        p = self.phi(s)
        tri = ((p @ self.U_tri.T) * (p @ self.V_tri.T)) @ self.C_tri.T
        return base + tri


class InertialStuartLandau(nn.Module):
    """
    Second-order inertial Stuart-Landau bank (Ermentrout 1991-inspired):
        ds/dt = v
        m * dv/dt = -gamma_v * v + F_SL(s, x_drive)
    Introduces genuine physical hysteresis (momentum-retained state across quiet spans).
    """

    def __init__(self, core: RealWidelyLinearStuartLandau, mass: float = 0.5, gamma_v: float = 1.2):
        super().__init__()
        self.core = core
        self.mass = mass
        self.gamma_v = gamma_v

    @torch.no_grad()
    def step(
        self, s: torch.Tensor, v: torch.Tensor, x_drive: torch.Tensor, dt: float = 0.1
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Symplectic-damped semi-implicit Euler
        force = self.core.vector_field(s, x_drive)
        v_next = (v + (dt / self.mass) * force) / (1.0 + (dt * self.gamma_v) / self.mass)
        s_next = s + dt * v_next
        return s_next, v_next


class DelayCoupledSL(nn.Module):
    """
    Multi-lag delay-coupled Stuart-Landau bank (Schuster-Wagner 1989 / FSN):
        ds/dt = F_SL(s(t), x(t)) + sum_{tau in lags} W_tau phi(s(t - tau))
    """

    def __init__(self, core: RealWidelyLinearStuartLandau, lags: Sequence[int] = (1, 2, 4)):
        super().__init__()
        self.core = core
        self.lags = tuple(lags)
        scale = 0.15 / math.sqrt(core.D * max(1, len(self.lags)))
        self.W_lags = nn.ParameterList(
            [nn.Parameter(torch.randn(core.D, core.D) * scale) for _ in self.lags]
        )

    def delayed_drive(self, history: Sequence[torch.Tensor]) -> torch.Tensor:
        """history[-1] is s(t-1), history[-tau] is s(t-tau)."""
        acc = torch.zeros_like(history[-1])
        for lag, W_lag in zip(self.lags, self.W_lags):
            if len(history) >= lag:
                acc = acc + self.core.phi(history[-lag]) @ W_lag.T
        return acc


class LinearDeltaNetMemory(nn.Module):
    """
    Exact 1-step Gated Delta-Rule fast-weight memory (Pathway 4 primary non-ONN control):
        S_t = alpha * S_{t-1} (I - beta k_t k_t^T) + beta v_t k_t^T
        y_t = S_t q_t
    """

    def __init__(self, D: int = 512, alpha: float = 0.99, beta: float = 1.0):
        super().__init__()
        self.D = D
        self.alpha = alpha
        self.beta = beta
        self.register_buffer("S", torch.zeros(D, D))

    @torch.no_grad()
    def reset(self) -> None:
        self.S.zero_()

    @torch.no_grad()
    def write(self, k: torch.Tensor, v: torch.Tensor) -> None:
        """k, v: (D,) unit-normalized key and value vector."""
        kn = k / (k.norm() + 1e-8)
        pred = self.S @ kn
        err = v - pred
        self.S.mul_(self.alpha).add_(self.beta * torch.outer(err, kn))

    @torch.no_grad()
    def read(self, q: torch.Tensor) -> torch.Tensor:
        qn = q / (q.norm() + 1e-8)
        return self.S @ qn
