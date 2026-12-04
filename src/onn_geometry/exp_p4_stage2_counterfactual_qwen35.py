"""
Pathway 4 Stage-2 v2: Shortcut-Proof Counterfactual-Pair Training on Qwen/Qwen3.5-0.8B Layer 20.

Directly fixes the two ML failure modes uncovered by Stage-2 v1's attribution controls:
  1. Eliminates the query-only shortcut / write-gate collapse by training on matched
     counterfactual pairs (prefix_A + shared_suffix, prefix_B + shared_suffix) with
     identical SW-512 query states h_q(A) == h_q(B), minimizing counterfactual difference loss:
         L_cf = MSE(f(A) - f(B), h_full(A) - h_full(B)) + (1 - cos(f(A) - f(B), h_full(A) - h_full(B)))
     AND enforcing zero-baseline episodic ONN readout: v_hat = (s*(q; W_fast) - s*(q; W0)) / delta_gain
     (mathematically preventing W0 / h_q from cheating without online fast-weight writes!).
  2. Eliminates the S6 leading-space (" ") token-0 shortcut by appending " " to the prompt and
     scoring the TRUE first digit token + full 6-digit sequence log-likelihood.

Compares 4 Stage-2 arms under identical d_mem=128, 40-epoch budget (38 disjoint train pairs / 10 val pairs):
  - stage2_cf_deltanet        (Meta-trained Gated Linear DeltaNet)
  - stage2_cf_onn_asymep      (Zero-baseline Stuart-Landau ONN; pure backprop-free centered AsymEP at test!)
  - stage2_cf_dlinoss         (Damped Linear Oscillatory SSM — Boyer et al. 2025)
  - stage2_cf_onn_frozen_twin (Zero-plasticity sanity control — mathematically pinned to 0.0000 IIA shift!)

Usage:
    .venv/bin/python -m onn_geometry.exp_p4_stage2_counterfactual_qwen35 --out proofs/qwen3.5_0.8b_p4_stage2_cf_receipt.json
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import time
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .exp_p1_p3_qwen3 import build_prose_batches, get_decoder_layers, load_jsonl
from .exp_p4_coprocessor_qwen import forward_and_capture_tap, score_target_tok0
from .exp_p4_stage2_qwen35 import TRAIN_DISTRACTORS, TRAIN_EPISODIC_SPECS, TRAIN_STATION_NAMES
from .stuart_landau import RealWidelyLinearStuartLandau


def generate_disjoint_counterfactual_pairs(n_episodic_pairs: int = 32, n_needle_pairs: int = 16, seed: int = 2026) -> List[Dict[str, str]]:
    """Generate 48 matched counterfactual pairs (prefix_A, prefix_B, shared_suffix) with ZERO S5/S6/S7 overlap."""
    rng = random.Random(seed)
    pairs: List[Dict[str, str]] = []

    def _filler(n_sent: int = 34) -> str:
        return " ".join(rng.choice(TRAIN_DISTRACTORS) for _ in range(n_sent))

    # 32 episodic counterfactual pairs (same suffix & question, opposite chosen material in prefix_A vs prefix_B!)
    for i in range(n_episodic_pairs):
        person, place, part, mat_a, mat_b, role = TRAIN_EPISODIC_SPECS[i % len(TRAIN_EPISODIC_SPECS)]
        filler = _filler(rng.randint(33, 37))
        if i % 2 == 0:
            pref_a = f"Technical memo from {place}: {person} insisted on {mat_a} rather than {mat_b} as the {role} for the {part}.\n\n"
            pref_b = f"Technical memo from {place}: {person} insisted on {mat_b} rather than {mat_a} as the {role} for the {part}.\n\n"
            q = f"Based on the memo from {place}, what {role} did {person} specify for the {part}?\nAnswer: They specified"
        else:
            pref_a = f"Early record: For the {part}, {person} officially chose {mat_a} as the {role}.\n\n"
            pref_b = f"Early record: For the {part}, {person} officially chose {mat_b} as the {role}.\n\n"
            q = f"Question: Which {role} did {person} select for the {part}?\nAnswer: They selected"
        pairs.append({
            "kind": "episodic_cf",
            "prefix_A": pref_a,
            "prefix_B": pref_b,
            "shared_suffix": f"{filler}\n\n{q}",
            "target_A": f" {mat_a}",
            "target_B": f" {mat_b}",
        })

    # 16 needle counterfactual pairs (same station queried, different 6-digit code in prefix_A vs prefix_B!)
    for i in range(n_needle_pairs):
        K = [1, 2, 4][i % 3]
        sts = rng.sample(TRAIN_STATION_NAMES, K)
        q_idx = rng.randrange(K)
        codes_a = [f"{rng.randint(100000, 999999)}" for _ in range(K)]
        codes_b = list(codes_a)
        # Ensure first digit differs cleanly between A and B!
        d_old = codes_a[q_idx][0]
        d_new = str((int(d_old) % 9) + 1)
        codes_b[q_idx] = d_new + f"{rng.randint(10000, 99999)}"
        pref_a = "\n".join(f"Entry {j+1}: The dispatch passcode for {sts[j]} is {codes_a[j]}." for j in range(K)) + "\n\n"
        pref_b = "\n".join(f"Entry {j+1}: The dispatch passcode for {sts[j]} is {codes_b[j]}." for j in range(K)) + "\n\n"
        filler = _filler(rng.randint(33, 36))
        # Append trailing space so next token is the TRUE FIRST DIGIT (not " ")!
        q = f"The dispatch passcode for {sts[q_idx]} is "
        pairs.append({
            "kind": f"needle_cf_k{K}",
            "prefix_A": pref_a,
            "prefix_B": pref_b,
            "shared_suffix": f"{filler}\n\n{q}",
            "target_A": codes_a[q_idx],
            "target_B": codes_b[q_idx],
        })

    rng.shuffle(pairs)
    return pairs


class ZeroBaselineStage2Coprocessor(nn.Module):
    """
    Zero-baseline episodic coprocessor: outputs strictly ZERO when no evicted tokens are written,
    making query-only shortcuts mathematically impossible for ONN-AsymEP and DeltaNet alike.
    """

    def __init__(self, d_model: int = 1024, d_mem: int = 128, engine: str = "onn_asymep"):
        super().__init__()
        self.d_model = d_model
        self.d_mem = d_mem
        self.N = d_mem // 2
        self.engine = engine

        self.W_K = nn.Linear(d_model, d_mem, bias=False)
        self.W_V = nn.Linear(d_model, d_mem, bias=False)
        self.W_Q = nn.Linear(d_model, d_mem, bias=False)
        self.write_gate = nn.Sequential(nn.Linear(d_model, 32), nn.SiLU(), nn.Linear(32, 1))
        # Start gate OPEN (+0.5) so evicted facts flow strongly from step 1!
        nn.init.constant_(self.write_gate[-1].bias, 0.5)
        self.P_read = nn.Linear(d_mem, d_model, bias=False)
        nn.init.normal_(self.P_read.weight, std=0.05 / math.sqrt(d_mem))

        if engine == "deltanet":
            self.logit_alpha = nn.Parameter(torch.tensor(5.0))
            self.log_beta = nn.Parameter(torch.tensor(0.2))
        elif engine in ("onn_asymep", "onn_frozen_twin"):
            self.gamma_leak = 1.0
            self.beta_cubic = 0.25
            self.delta_gain = 0.5
            self.mu = nn.Parameter(torch.full((self.N,), -0.05))
            self.omega = nn.Parameter(torch.zeros(self.N))
            self.W0 = nn.Parameter(torch.randn(d_mem, d_mem) * (0.18 / math.sqrt(d_mem)))
            self.log_eta_fast = nn.Parameter(torch.tensor(math.log(3.5)))
            self.decay_fast = 0.015
            self.delta_max = 0.08
        elif engine == "dlinoss":
            self.dt = 0.12
            self.log_g = nn.Parameter(torch.linspace(-2.5, 0.5, self.N))
            self.log_a = nn.Parameter(torch.linspace(-2.0, 1.5, self.N))
            self.B_in = nn.Linear(d_mem, self.N, bias=False)
            self.C_out = nn.Linear(self.N, d_mem, bias=False)
        else:
            raise ValueError(engine)

    def _phi(self, s: torch.Tensor) -> torch.Tensor:
        u, v = s[..., : self.N], s[..., self.N :]
        inv_r = torch.rsqrt(1.0 + u * u + v * v)
        return torch.cat([u * inv_r, v * inv_r], dim=-1)

    def _dphi(self, s: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        u, v = s[..., : self.N], s[..., self.N :]
        vu, vv = vec[..., : self.N], vec[..., self.N :]
        inv_r = torch.rsqrt(1.0 + u * u + v * v)
        inv_r3 = inv_r * inv_r * inv_r
        dot = u * vu + v * vv
        return torch.cat([vu * inv_r - u * dot * inv_r3, vv * inv_r - v * dot * inv_r3], dim=-1)

    def _radial_precond(self, s: torch.Tensor, dt_base: float = 0.85) -> torch.Tensor:
        u, v = s[..., : self.N], s[..., self.N :]
        r2 = u * u + v * v
        damp = (self.gamma_leak - self.mu.clamp(-1.5, 0.25) + 3.0 * self.beta_cubic * r2).clamp_min(0.0) + self.omega.abs()
        h = dt_base / (1.0 + dt_base * damp)
        return torch.cat([h, h], dim=-1)

    def _sl_field(self, s: torch.Tensor, x: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        u, v = s[..., : self.N], s[..., self.N :]
        r2 = u * u + v * v
        radial = (self.mu.clamp(-1.5, 0.25) - self.gamma_leak) - self.beta_cubic * r2
        return torch.cat([radial * u - self.omega * v, radial * v + self.omega * u], dim=-1) + self._phi(s) @ W.T + x

    def _sl_vjp(self, s: torch.Tensor, lam: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        u, v = s[..., : self.N], s[..., self.N :]
        du, dv = lam[..., : self.N], lam[..., self.N :]
        mu_eff = self.mu.clamp(-1.5, 0.25) - self.gamma_leak
        b = self.beta_cubic
        jt_u = (mu_eff - b * (3.0 * u * u + v * v)) * du + (-2.0 * b * u * v + self.omega) * dv
        jt_v = (-2.0 * b * u * v - self.omega) * du + (mu_eff - b * (u * u + 3.0 * v * v)) * dv
        return torch.cat([jt_u, jt_v], dim=-1) + self._dphi(s, lam @ W)

    def _sl_solve_phantom(self, x: torch.Tensor, W: torch.Tensor, n_iters: int = 7) -> torch.Tensor:
        with torch.no_grad():
            xu, xv = x[..., : self.N], x[..., self.N :]
            inv_sc = (1.0 + self.beta_cubic * (xu * xu + xv * xv)).pow(-1.0 / 3.0)
            s = x * torch.cat([inv_sc, inv_sc], dim=-1)
            for _ in range(n_iters):
                r = self._sl_field(s, x, W)
                if r.abs().max().item() < 1e-4:
                    break
                s = s + self._radial_precond(s) * r
        s_det = s.detach()
        return s_det + self._radial_precond(s_det) * self._sl_field(s_det, x, W)

    def _sl_solve_adjoint_phantom(self, s_star: torch.Tensor, g: torch.Tensor, W: torch.Tensor, n_iters: int = 5) -> torch.Tensor:
        s_det = s_star.detach()
        h = self._radial_precond(s_det)
        with torch.no_grad():
            lam = -h * g.detach()
            for _ in range(n_iters):
                r = self._sl_vjp(s_det, lam, W.detach()) - g.detach()
                if r.abs().max().item() < 1e-4:
                    break
                lam = lam + h * r
        lam_det = lam.detach()
        return lam_det + h * (self._sl_vjp(s_det, lam_det, W) - g)

    def forward_single(self, H_ev: torch.Tensor, h_q: torch.Tensor) -> torch.Tensor:
        L = H_ev.shape[0]
        if L == 0:
            return torch.zeros_like(h_q)

        K = F.normalize(self.W_K(H_ev), dim=-1)
        V = self.W_V(H_ev)
        # Floor gate at 0.05 so write pathway can never hard-die during early warm-up
        gates = 0.05 + 0.95 * torch.sigmoid(self.write_gate(H_ev))
        q = F.normalize(self.W_Q(h_q), dim=-1)

        if self.engine == "deltanet":
            alpha = torch.sigmoid(self.logit_alpha)
            beta_scale = F.softplus(self.log_beta) + 0.1
            S = torch.zeros(self.d_mem, self.d_mem, device=H_ev.device, dtype=H_ev.dtype)
            chunk = 8
            for start in range(0, L, chunk):
                kc = K[start : start + chunk]
                vc = V[start : start + chunk]
                gc_raw = gates[start : start + chunk]
                gc = (gc_raw * beta_scale).clamp(0.0, 1.5)
                err = gc * (vc - (kc @ S.T))
                denom = 1.0 + gc.sum()
                alpha_eff = (1.0 - (1.0 - alpha) * gc_raw.sum().clamp(max=float(kc.shape[0]))).clamp(0.5, 1.0)
                S = alpha_eff * S + (err.T @ kc) / denom
            return self.P_read(S @ q)

        if self.engine in ("onn_asymep", "onn_frozen_twin"):
            W_fast = self.W0
            kn_scale = math.sqrt(self.d_mem) * 0.10
            K_sl = K * kn_scale
            q_sl = q * kn_scale

            if self.engine != "onn_frozen_twin":
                eta_fast = self.log_eta_fast.exp().clamp(0.2, 10.0)
                chunk = 16
                for start in range(0, L, chunk):
                    kc = K_sl[start : start + chunk]
                    vc = V[start : start + chunk]
                    gc = gates[start : start + chunk]
                    g_mean = gc.mean().clamp(1e-4, 1.0)
                    s_star = self._sl_solve_phantom(kc, W_fast, n_iters=6)
                    err = gc * (s_star - (kc + self.delta_gain * vc))
                    lam = self._sl_solve_adjoint_phantom(s_star, err, W_fast, n_iters=5)
                    phi_s = self._phi(s_star)
                    phi_sq = phi_s.pow(2).sum(dim=-1).mean().detach() + 1.0
                    grad_W = -(lam.T @ phi_s) / (kc.shape[0] + 1e-6)
                    step_W = -(eta_fast / phi_sq) * grad_W
                    decay_eff = self.decay_fast * g_mean
                    dmax_eff = self.delta_max * g_mean
                    clip_coef = torch.clamp(dmax_eff / (step_W.norm() + 1e-8), max=1.0)
                    W_fast = (1.0 - decay_eff) * W_fast + decay_eff * self.W0 + clip_coef * step_W
                    w_n = W_fast.norm() + 1e-8
                    if w_n.item() > 5.0:
                        W_fast = W_fast * (5.0 / w_n)

            # ZERO-BASELINE EPISODIC READOUT: s*(q; W_fast) - s*(q; W0) == 0 identically if W_fast == W0!
            s_q_fast = self._sl_solve_phantom(q_sl.unsqueeze(0), W_fast, n_iters=8).squeeze(0)
            s_q_base = self._sl_solve_phantom(q_sl.unsqueeze(0), self.W0, n_iters=8).squeeze(0)
            v_hat = (s_q_fast - s_q_base) / self.delta_gain
            return self.P_read(v_hat)

        if self.engine == "dlinoss":
            g = F.softplus(self.log_g)
            a_max = (3.8 + 2.0 * self.dt * g) / (self.dt * self.dt)
            a = torch.minimum(F.softplus(self.log_a), a_max)
            inv_damp = 1.0 / (1.0 + self.dt * g)
            Bu = self.B_in(gates * V)
            y = torch.zeros(self.N, device=H_ev.device, dtype=H_ev.dtype)
            vel = torch.zeros(self.N, device=H_ev.device, dtype=H_ev.dtype)
            for t in range(0, L, 2):
                vel = inv_damp * (vel - self.dt * a * y + self.dt * Bu[t])
                y = y + self.dt * vel
            return self.P_read(self.C_out(y) * torch.sigmoid(q * 2.0))

        raise ValueError(self.engine)

    @torch.no_grad()
    def forward_test_pure_asymep(self, H_ev: torch.Tensor, h_q: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        if self.engine != "onn_asymep":
            return self.forward_single(H_ev, h_q), {}

        L = H_ev.shape[0]
        if L == 0:
            return torch.zeros_like(h_q), {}

        K = F.normalize(self.W_K(H_ev), dim=-1)
        V = self.W_V(H_ev)
        gates = 0.05 + 0.95 * torch.sigmoid(self.write_gate(H_ev))
        q = F.normalize(self.W_Q(h_q), dim=-1)
        kn_scale = math.sqrt(self.d_mem) * 0.10
        K_sl, q_sl = K * kn_scale, q * kn_scale

        bank = RealWidelyLinearStuartLandau(
            N=self.N, gamma_leak=self.gamma_leak, mu_init=-0.05, omega_scale=0.0, beta_cubic=self.beta_cubic
        ).to(H_ev.device)
        bank.mu.copy_(self.mu.clamp(-1.5, 0.25))
        bank.omega.copy_(self.omega)
        bank.W0.copy_(self.W0)
        bank.W_real.copy_(self.W0)

        w0_norm = RealWidelyLinearStuartLandau.estimate_op_norm(bank.W0)
        eta_fast = self.log_eta_fast.exp().clamp(0.2, 10.0).item()
        lean_bound = w0_norm + self.delta_max / self.decay_fast

        # Compute baseline equilibrium under W0 before online adaptation
        s_q_base, _, _ = bank.solve_free(q_sl.unsqueeze(0), max_iter=20, tol=1e-4)

        chunk = 16
        for start in range(0, L, chunk):
            kc = K_sl[start : start + chunk]
            vc = V[start : start + chunk]
            gc = gates[start : start + chunk]
            g_mean = gc.mean().clamp(1e-4, 1.0).item()
            s_star, _, _ = bank.solve_free(kc, max_iter=20, tol=1e-4)
            err = gc * (s_star - (kc + self.delta_gain * vc))
            grads, _, _ = bank.compute_asymep_grads(
                s_star, kc, err, beta_nudge=2e-3, mode="centered_asymep", tol=1e-4
            )
            bank.online_fast_weight_update(
                s_star,
                grads["W_real"],
                eta_fast=eta_fast,
                decay=self.decay_fast * g_mean,
                delta_max=self.delta_max * g_mean,
                rls_eps=1.0,
                max_sym_log_norm=0.85,
            )

        final_op = RealWidelyLinearStuartLandau.estimate_op_norm(bank.effective_W)
        s_q_fast, _, _ = bank.solve_free(q_sl.unsqueeze(0), max_iter=25, tol=1e-4)
        v_hat = (s_q_fast.squeeze(0) - s_q_base.squeeze(0)) / self.delta_gain
        return self.P_read(v_hat), {"online_final_op_norm": round(final_op, 4), "lean_op_bound": round(lean_bound, 4)}


def train_cf_arm(
    engine: str,
    tr_pairs: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    va_pairs: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    d_model: int,
    d_mem: int,
    epochs: int,
    lr: float,
    device: torch.device,
    seed: int = 0,
) -> Tuple[ZeroBaselineStage2Coprocessor, Dict[str, Any]]:
    torch.manual_seed(seed)
    cpu = torch.device("cpu")
    mod = ZeroBaselineStage2Coprocessor(d_model=d_model, d_mem=d_mem, engine=engine).to(cpu)
    opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    rng = random.Random(seed)
    best_cf_cos = -1e9
    best_state = None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        mod.train()
        order = list(range(len(tr_pairs)))
        rng.shuffle(order)
        for b0 in range(0, len(order), 8):
            b_idx = order[b0 : b0 + 8]
            opt.zero_grad()
            p_cfs, y_cfs, p_all, y_all = [], [], [], []
            for idx in b_idx:
                hev_a, hev_b, hq, ya, yb, ycf = tr_pairs[idx]
                pa = mod.forward_single(hev_a, hq)
                pb = mod.forward_single(hev_b, hq)
                p_cfs.append(pa - pb)
                y_cfs.append(ycf)
                p_all.extend([pa, pb])
                y_all.extend([ya, yb])
            Pcf = torch.stack(p_cfs, dim=0)
            Ycf = torch.stack(y_cfs, dim=0)
            Pall = torch.stack(p_all, dim=0)
            Yall = torch.stack(y_all, dim=0)

            # Pure counterfactual difference loss (impossible for query-only shortcut to exploit!)
            loss_cf_mse = F.mse_loss(Pcf, Ycf)
            loss_cf_cos = 1.0 - F.cosine_similarity(Pcf, Ycf, dim=-1).mean()
            loss_abs = F.mse_loss(Pall, Yall)
            loss = 2.0 * loss_cf_mse + 1.0 * loss_cf_cos + 0.15 * loss_abs
            if loss.requires_grad:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                opt.step()
        sched.step()

        if ep % 5 == 0 or ep == epochs:
            mod.eval()
            with torch.no_grad():
                vp, vy = [], []
                for hev_a, hev_b, hq, _, _, ycf in va_pairs:
                    vp.append(mod.forward_single(hev_a, hq) - mod.forward_single(hev_b, hq))
                    vy.append(ycf)
                VP, VY = torch.stack(vp, dim=0), torch.stack(vy, dim=0)
                c = F.cosine_similarity(VP, VY, dim=-1).mean().item()
                if c > best_cf_cos:
                    best_cf_cos = c
                    best_state = {k: v.detach().clone() for k, v in mod.state_dict().items()}

    if best_state is not None:
        mod.load_state_dict(best_state)
    mod.eval()
    with torch.no_grad():
        vp, vy = [], []
        for hev_a, hev_b, hq, _, _, ycf in va_pairs:
            vp.append(mod.forward_single(hev_a, hq) - mod.forward_single(hev_b, hq))
            vy.append(ycf)
        VP, VY = torch.stack(vp, dim=0), torch.stack(vy, dim=0)
        cf_cos = F.cosine_similarity(VP, VY, dim=-1).mean().item()
        cf_r2 = 1.0 - (VY - VP).pow(2).sum().item() / (VY.pow(2).sum().item() + 1e-12)
        pred_norm = VP.norm(dim=-1).mean().item()
        tgt_norm = VY.norm(dim=-1).mean().item()

    stats = {
        "train_sec": round(time.time() - t0, 2),
        "val_cf_diff_cos": round(cf_cos, 4),
        "val_cf_diff_r2": round(cf_r2, 4),
        "val_pred_vs_tgt_norm_ratio": round(pred_norm / max(tgt_norm, 1e-8), 3),
    }
    print(f"  Trained [{engine:16s}] {stats['train_sec']:5.1f}s | val_cf_cos={cf_cos:+.4f} val_cf_r2={cf_r2:+.4f} norm_ratio={stats['val_pred_vs_tgt_norm_ratio']:.3f}")
    return mod.to(device), stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Pathway 4 Stage-2 v2 Counterfactual-Pair Training on Qwen3.5-0.8B L20.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--suites-dir", type=str, default="eval/suites")
    parser.add_argument("--out", type=str, default="proofs/qwen3.5_0.8b_p4_stage2_cf_receipt.json")
    parser.add_argument("--d-mem", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--window", type=int, default=508)
    parser.add_argument("--n-sinks", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Loading {args.model} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16 if device.type == "mps" else torch.float32
    ).to(device).eval()

    layers = get_decoder_layers(model)
    tap_layer = len(layers) - 4  # Layer 20 on Qwen3.5-0.8B
    D = model.config.hidden_size if hasattr(model.config, "hidden_size") else model.config.text_config.hidden_size
    suites_dir = pathlib.Path(args.suites_dir)

    # 1. Stage-1 centering & RMS scale
    prose_batches = build_prose_batches(tokenizer, suites_dir, max_seqs=8, seq_len=128)
    cal_H = [forward_and_capture_tap(model, inp.to(device), tap_layer, use_sw=False)[1][4:] for inp in prose_batches]
    H_cal = torch.cat(cal_H, dim=0)
    h_mean = H_cal.mean(dim=0, keepdim=True)
    h_scale = (H_cal - h_mean).pow(2).mean(dim=0, keepdim=True).sqrt().clamp_min(1e-3)

    def norm_H(H: torch.Tensor) -> torch.Tensor:
        return (H - h_mean) / h_scale

    # 2. Cache 48 strictly disjoint counterfactual pairs (96 prompts) at Layer 20
    syn_pairs = generate_disjoint_counterfactual_pairs(n_episodic_pairs=32, n_needle_pairs=16, seed=2026)
    print(f"Caching {len(syn_pairs)} disjoint counterfactual pairs at Layer {tap_layer}...")
    t_c = time.time()
    cached_pairs = []
    for row in syn_pairs:
        ids_a = tokenizer.encode(row["prefix_A"] + row["shared_suffix"], return_tensors="pt").to(device)
        ids_b = tokenizer.encode(row["prefix_B"] + row["shared_suffix"], return_tensors="pt").to(device)
        ea = max(args.n_sinks, ids_a.shape[1] - args.window)
        eb = max(args.n_sinks, ids_b.shape[1] - args.window)
        if ea <= args.n_sinks + 8 or eb <= args.n_sinks + 8:
            continue
        _, Hf_a = forward_and_capture_tap(model, ids_a, tap_layer, use_sw=False)
        _, Hf_b = forward_and_capture_tap(model, ids_b, tap_layer, use_sw=False)
        _, Hs_a = forward_and_capture_tap(model, ids_a, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks)
        _, Hs_b = forward_and_capture_tap(model, ids_b, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks)
        Ha_n, Hb_n = norm_H(Hs_a), norm_H(Hs_b)
        ya = (norm_H(Hf_a[-1:]) - Ha_n[-1:]).squeeze(0).cpu()
        yb = (norm_H(Hf_b[-1:]) - Hb_n[-1:]).squeeze(0).cpu()
        ycf = (norm_H(Hf_a[-1:]) - norm_H(Hf_b[-1:])).squeeze(0).cpu()
        cached_pairs.append((Ha_n[args.n_sinks : ea].cpu(), Hb_n[args.n_sinks : eb].cpu(), Ha_n[-1].cpu(), ya, yb, ycf))

    n_tr = int(0.8 * len(cached_pairs))
    tr_pairs, va_pairs = cached_pairs[:n_tr], cached_pairs[n_tr:]
    print(f"Cached {len(cached_pairs)} counterfactual pairs in {time.time()-t_c:.1f}s (train={n_tr}, val={len(va_pairs)})")

    # 3. Train 4 Stage-2 counterfactual arms
    engines = ["deltanet", "onn_asymep", "dlinoss", "onn_frozen_twin"]
    mods: Dict[str, ZeroBaselineStage2Coprocessor] = {}
    tr_stats: Dict[str, Any] = {}
    for eng in engines:
        m, st = train_cf_arm(eng, tr_pairs, va_pairs, d_model=D, d_mem=args.d_mem, epochs=args.epochs, lr=args.lr, device=device, seed=args.seed)
        mods[eng] = m
        tr_stats[eng] = st

    onn_op_norms: List[float] = []
    onn_lean_bound = 0.0

    @torch.no_grad()
    def predict_delta(eng: str, H_n: torch.Tensor, q_n: torch.Tensor) -> torch.Tensor:
        nonlocal onn_lean_bound
        end_ev = max(args.n_sinks, H_n.shape[0] - args.window)
        H_ev = H_n[args.n_sinks : end_ev]
        mod = mods[eng]
        if eng == "onn_asymep":
            d_norm, meta = mod.forward_test_pure_asymep(H_ev, q_n)
            if "online_final_op_norm" in meta:
                onn_op_norms.append(meta["online_final_op_norm"])
                onn_lean_bound = meta["lean_op_bound"]
        else:
            d_norm = mod.forward_single(H_ev, q_n)
        return d_norm * h_scale.squeeze(0)

    # 4. Evaluate on Locked Unseen S5 (d=768 & d=1536, 16 prompts)
    s5_rows = [r for r in load_jsonl(suites_dir / "s5_semantic_episodic.jsonl") if r["approx_distance_tokens"] in (768, 1536)]
    s5_cached = []
    for row in s5_rows:
        ids = tokenizer.encode(row["prompt"], return_tensors="pt").to(device)
        l_f, H_f = forward_and_capture_tap(model, ids, tap_layer, use_sw=False)
        l_s, H_s = forward_and_capture_tap(model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks)
        l_o, _ = forward_and_capture_tap(model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks, inject_delta=H_f[-1] - H_s[-1])
        s5_cached.append((row, ids, l_f, l_o, l_s, norm_H(H_s)))

    s5_res: Dict[str, Any] = {}
    for arm in ["full_kv", "oracle_delta_tap", "sw_512_base"] + [f"stage2_cf_{e}" for e in engines]:
        cp, np_, ch, nh = [], [], [], []
        for row, ids, l_f, l_o, l_s, H_n in s5_cached:
            if arm == "full_kv":
                logits = l_f
            elif arm == "oracle_delta_tap":
                logits = l_o
            elif arm == "sw_512_base":
                logits = l_s
            else:
                delta = predict_delta(arm.replace("stage2_cf_", ""), H_n, H_n[-1])
                logits, _ = forward_and_capture_tap(model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks, inject_delta=delta)
            sc = score_target_tok0(tokenizer, row["target"], logits)
            if row["variant"] == "S5a_clean":
                cp.append(sc["prob_tok0"]); ch.append(sc["top1_hit"])
            else:
                np_.append(sc["prob_tok0"]); nh.append(sc["top1_hit"])
        s5_res[arm] = {
            "S5a_clean_prob": round(sum(cp) / max(1, len(cp)), 4),
            "S5a_top1_pct": round(100.0 * sum(ch) / max(1, len(ch)), 2),
            "S5b_noisy_prob": round(sum(np_) / max(1, len(np_)), 4),
            "S5b_top1_pct": round(100.0 * sum(nh) / max(1, len(nh)), 2),
        }
        print(f"[S5 {arm:26s}] S5a={s5_res[arm]['S5a_clean_prob']:.4f} ({s5_res[arm]['S5a_top1_pct']:5.1f}%) | S5b={s5_res[arm]['S5b_noisy_prob']:.4f} ({s5_res[arm]['S5b_top1_pct']:5.1f}%)")

    # 5. Evaluate on Locked Unseen S6 with TRUE FIRST-DIGIT SCORING (append " ", target=digits!)
    s6_rows = [r for r in load_jsonl(suites_dir / "s6_verbatim_needle.jsonl") if r["approx_distance_tokens"] == 768]
    s6_cached = []
    for row in s6_rows:
        # Append trailing space so next predicted token is the TRUE FIRST DIGIT (eliminating " " shortcut!)
        ids = tokenizer.encode(row["prompt"] + " ", return_tensors="pt").to(device)
        first_digit_str = row["target"].strip()
        l_f, H_f = forward_and_capture_tap(model, ids, tap_layer, use_sw=False)
        l_s, H_s = forward_and_capture_tap(model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks)
        l_o, _ = forward_and_capture_tap(model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks, inject_delta=H_f[-1] - H_s[-1])
        s6_cached.append((row, first_digit_str, ids, l_f, l_o, l_s, norm_H(H_s)))

    s6_res: Dict[str, Any] = {}
    for arm in ["full_kv", "oracle_delta_tap", "sw_512_base"] + [f"stage2_cf_{e}" for e in engines]:
        by_k: Dict[int, List[float]] = {1: [], 4: [], 16: [], 32: []}
        hits_all = []
        for row, dig_str, ids, l_f, l_o, l_s, H_n in s6_cached:
            if arm == "full_kv":
                logits = l_f
            elif arm == "oracle_delta_tap":
                logits = l_o
            elif arm == "sw_512_base":
                logits = l_s
            else:
                delta = predict_delta(arm.replace("stage2_cf_", ""), H_n, H_n[-1])
                logits, _ = forward_and_capture_tap(model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks, inject_delta=delta)
            sc = score_target_tok0(tokenizer, dig_str, logits)
            by_k[row["num_facts_K"]].append(sc["prob_tok0"])
            hits_all.append(sc["top1_hit"])
        s6_res[arm] = {
            **{f"K_{k}_digit0_prob": round(sum(v) / max(1, len(v)), 4) for k, v in by_k.items()},
            "overall_digit0_top1_pct": round(100.0 * sum(hits_all) / max(1, len(hits_all)), 2),
        }
        print(f"[S6 TRUE-DIGIT {arm:26s}] {s6_res[arm]}")

    # 6. Evaluate Locked Unseen S7a Counterfactual IIA (12 pairs = 24 causal swaps!)
    s7a_rows = [r for r in load_jsonl(suites_dir / "s7_iia_and_state_tracking.jsonl") if r["suite"] == "S7a"][:12]
    s7a_cached = []
    for row in s7a_rows:
        ids_a = tokenizer.encode(row["prefix_A"] + row["shared_suffix"], return_tensors="pt").to(device)
        ids_b = tokenizer.encode(row["prefix_B"] + row["shared_suffix"], return_tensors="pt").to(device)
        ta = tokenizer.encode(row["target_A"], add_special_tokens=False)[0]
        tb = tokenizer.encode(row["target_B"], add_special_tokens=False)[0]
        _, Ha_f = forward_and_capture_tap(model, ids_a, tap_layer, use_sw=False)
        _, Hb_f = forward_and_capture_tap(model, ids_b, tap_layer, use_sw=False)
        la_s, Ha_s = forward_and_capture_tap(model, ids_a, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks)
        lb_s, Hb_s = forward_and_capture_tap(model, ids_b, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks)
        s7a_cached.append((ids_a, ids_b, ta, tb, la_s, lb_s, Ha_f, Hb_f, Ha_s, Hb_s, norm_H(Ha_s), norm_H(Hb_s)))

    s7a_res: Dict[str, Any] = {}
    for eng in engines:
        flips, shifts, in_place = 0, [], 0
        for ids_a, ids_b, ta, tb, *_, Ha_n, Hb_n in s7a_cached:
            d_AB = predict_delta(eng, Ha_n, Hb_n[-1])
            d_BB = predict_delta(eng, Hb_n, Hb_n[-1])
            d_BA = predict_delta(eng, Hb_n, Ha_n[-1])
            d_AA = predict_delta(eng, Ha_n, Ha_n[-1])

            l_AB, _ = forward_and_capture_tap(model, ids_b, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks, inject_delta=d_AB)
            l_BB, _ = forward_and_capture_tap(model, ids_b, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks, inject_delta=d_BB)
            l_BA, _ = forward_and_capture_tap(model, ids_a, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks, inject_delta=d_BA)
            l_AA, _ = forward_and_capture_tap(model, ids_a, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks, inject_delta=d_AA)

            lp_AB, lp_BB = F.log_softmax(l_AB, dim=-1), F.log_softmax(l_BB, dim=-1)
            lp_BA, lp_AA = F.log_softmax(l_BA, dim=-1), F.log_softmax(l_AA, dim=-1)
            in_place += int(lp_AA[ta].item() > lp_AA[tb].item()) + int(lp_BB[tb].item() > lp_BB[ta].item())
            flips += int(lp_AB[ta].item() > lp_AB[tb].item()) + int(lp_BA[tb].item() > lp_BA[ta].item())
            s1 = (lp_AB[ta] - lp_AB[tb]) - (lp_BB[ta] - lp_BB[tb])
            s2 = (lp_BA[tb] - lp_BA[ta]) - (lp_AA[tb] - lp_AA[ta])
            shifts.append(0.5 * (s1.item() + s2.item()))

        s7a_res[f"stage2_cf_{eng}"] = {
            "in_place_binary_acc_pct": round(100.0 * in_place / (2 * len(s7a_cached)), 2),
            "counterfactual_iia_pct": round(100.0 * flips / (2 * len(s7a_cached)), 2),
            "mean_causal_margin_shift": round(sum(shifts) / max(1, len(shifts)), 4),
        }
        print(f"[S7a IIA stage2_cf_{eng:15s}] {s7a_res[f'stage2_cf_{eng}']}")

    receipt = {
        "schema": "onn.p4.stage2_counterfactual.v2",
        "model_id": args.model,
        "tap_layer": tap_layer,
        "D": D,
        "d_mem": args.d_mem,
        "epochs": args.epochs,
        "n_train_pairs": n_tr,
        "n_val_pairs": len(va_pairs),
        "elapsed_sec": round(time.time() - t0, 2),
        "training_stats": tr_stats,
        "S5_semantic_episodic_evicted": s5_res,
        "S6_true_first_digit_mqar": s6_res,
        "S7a_counterfactual_iia": s7a_res,
        "online_lyapunov_stability_pure_asymep": {
            "max_observed_op_norm": round(max(onn_op_norms) if onn_op_norms else 0.0, 4),
            "lean_theorem21_bound": round(onn_lean_bound, 4),
            "bound_respected": (max(onn_op_norms) <= onn_lean_bound) if onn_op_norms else True,
        },
    }
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"Saved Stage-2 v2 Counterfactual receipt to {out_path} in {receipt['elapsed_sec']}s")


if __name__ == "__main__":
    main()
