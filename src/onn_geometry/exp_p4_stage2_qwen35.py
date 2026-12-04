"""
Pathway 4 Stage-2 Learned Associative Projections (W_K, W_V, W_Q, g_w, P_read) on Qwen/Qwen3.5-0.8B Layer 20.

Directly targets the lossless single-layer memory injection port discovered at Qwen3.5-0.8B L20
(where oracle_delta_tap achieved 100% S5a / 75% S5b and oracle_delta_swap achieved 100% IIA at +9.03 nats).

Zero train/test leakage:
  - Generates 120 synthetic long-context training prompts (~640-720 tokens, strictly outside SW-512)
    using COMPLETELY DISJOINT entities, materials/attributes, stations, codes, templates, and distractor
    prose from all locked evaluation suites (S3b, S5, S6, S7a, S7b).
  - Trains 6 Stage-2 coprocessor architectures under an IDENTICAL bottleneck width (d_mem=192, N=96),
    identical outer projection interface (W_K, W_V, W_Q, g_w, P_read), identical optimizer & epoch budget
    on cached Layer-20 (H_evict, h_q -> h_full - h_sw512) distillation targets:
      1. stage2_deltanet         (Meta-trained Gated Linear DeltaNet fast weights)
      2. stage2_onn_asymep       (Meta-trained Stuart-Landau ONN; evaluated at test time with pure
                                  backprop-free centered AsymEP + Lean Theorem 21 homeostatic clip!)
      3. stage2_onn_frozen_twin  (Paper 1 Control 1: identical budget, online W_fast plasticity disabled)
      4. stage2_onn_uncoupled    (Paper 1 Control 3: identical budget, W_offdiag = 0)
      5. stage2_dlinoss          (Boyer et al. 2025 damped linear oscillatory SSM, identical budget)
      6. stage2_leaky_bank       (Paper 2 mandatory non-oscillatory leaky integrator control)
  - Evaluates all 6 Stage-2 arms + full_kv + oracle_delta_tap/swap + sw_512_base on locked unseen
    S3b (DormantTriggerGate), S5 (d=1536), S6 (K in {1,4,16,32}), S7a (Counterfactual IIA), and S7b.

Usage:
    .venv/bin/python -m onn_geometry.exp_p4_stage2_qwen35 --out proofs/qwen3.5_0.8b_p4_stage2_receipt.json
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .exp_p1_p3_qwen3 import build_prose_batches, get_decoder_layers, load_jsonl
from .exp_p4_coprocessor_qwen import forward_and_capture_tap, score_target_tok0
from .procrustes import DormantTriggerGate
from .stuart_landau import RealWidelyLinearStuartLandau


# ---------------------------------------------------------------------------
# 1. Strictly Disjoint Synthetic Stage-2 Training Generator (Zero S5/S6/S7 Overlap)
# ---------------------------------------------------------------------------

TRAIN_DISTRACTORS = [
    "Geologists measuring granite boreholes across central Manitoba logged steady crustal heat flux throughout winter.",
    "Astronomers calibrating meridian transit circles recorded subtle atmospheric refraction shifts before dawn.",
    "Meteorologists inspecting alpine snowpack layers noted thin ice crusts formed during brief November thaws.",
    "Agronomists testing irrigated barley plots compared grain moisture percentages across sandy loam trenches.",
    "Glaciologists tracking moraine meltwater streams measured suspended silt loads every second afternoon.",
    "Hydrologists monitoring limestone aquifers charted seasonal drawdown curves around municipal wells.",
    "Entomologists surveying boreal spruce canopies catalogued beetle emergence dates after dry spring weeks.",
    "Seismologists servicing desert borehole arrays checked battery voltages inside insulated aluminum enclosures.",
    "Oceanographers deploying drifting Argo floats calibrated salinity probes against standard seawater ampoules.",
    "Metallurgists annealing rolled brass sheets inspected crystalline grain boundaries under polarized optics.",
    "Cartographers digitizing nineteenth-century railway surveys reconciled elevation benchmarks across river valleys.",
    "Paleontologists sorting shale quarry slabs wrapped delicate trilobite impressions inside dry tissue sleeves.",
]

TRAIN_EPISODIC_SPECS = [
    ("Dr. Priya Nair", "Bangalore cryo-lab", "helium manifold", "polyimide", "rubber", "gasket material"),
    ("Henrik Lindqvist", "Uppsala observatory", "primary mirror mount", "invar", "cast iron", "mounting alloy"),
    ("Sofia Rossi", "Bologna ceramic studio", "kiln shelf wash", "alumina", "kaolin", "protective coating"),
    ("Tariq Al-Mansoor", "Muscat desalination plant", "intake valve", "duplex stainless", "carbon steel", "valve alloy"),
    ("Mei-Ling Chen", "Taipei photonics bench", "optical breadboard", "granite", "plywood", "base material"),
    ("Mateo Morales", "Mendoza vineyard sensor", "soil probe tip", "platinum", "nickel", "electrode metal"),
    ("Claire Beaumont", "Lyon textile loom", "shuttle bearing", "teflon", "nylon", "bearing polymer"),
    ("Viktor Kovalenko", "Lviv railway depot", "brake resistor", "nichrome", "constantan", "wire alloy"),
    ("Amina Diallo", "Dakar solar microgrid", "battery busbar", "tinned copper", "zinc", "conductor bar"),
    ("Lucas Weber", "Graz wind tunnel", "pitot tube strut", "carbon fiber", "fiberglass", "strut composite"),
    ("Nora Al-Farsi", "Amman greenhouse", "roof glazing", "polycarbonate", "acrylic", "glazing sheet"),
    ("Samuel Okafor", "Lagos marine workshop", "hull anode", "magnesium", "lead", "sacrificial metal"),
    ("Hannah Kowalski", "Gdansk acoustic booth", "floor isolation pad", "neoprene", "felt", "damping pad"),
    ("Diego Herrera", "Quito volcano station", "telemetry antenna", "beryllium copper", "brass", "antenna alloy"),
    ("Yuki Takahashi", "Sendai robotics bay", "gearbox grease", "molybdenum", "graphite", "lubricant additive"),
    ("Beatrice Conti", "Turin wind turbine", "blade leading edge", "polyurethane", "epoxy", "erosion shield"),
    ("Omar Farouk", "Alexandria archive", "scroll cylinder", "cedarwood", "cardboard", "storage tube"),
    ("Freja Sorensen", "Aarhus tidal gauge", "pressure diaphragm", "hastelloy", "monel", "diaphragm alloy"),
    ("Kieran Murphy", "Galway wave buoy", "mooring shackle", "galvanized iron", "chrome", "shackle finish"),
    ("Ananya Deshmukh", "Pune battery line", "separator membrane", "polypropylene", "cellulose", "separator film"),
]

TRAIN_STATION_NAMES = [
    "Sector-A1", "Sector-B4", "Sector-C7", "Sector-D2", "Sector-E9", "Sector-F3",
    "Sector-G6", "Sector-H8", "Sector-J5", "Sector-K2", "Sector-M4", "Sector-N7",
    "Sector-P1", "Sector-Q8", "Sector-R3", "Sector-S6", "Sector-T9", "Sector-V2",
]


def generate_disjoint_stage2_prompts(n_episodic: int = 72, n_needle: int = 48, seed: int = 1234) -> List[Dict[str, str]]:
    """Create 120 strictly disjoint synthetic prompts (>620 tokens so facts are evicted by SW-512)."""
    rng = random.Random(seed)
    prompts: List[Dict[str, str]] = []

    def _filler(n_sentences: int = 34) -> str:
        return " ".join(rng.choice(TRAIN_DISTRACTORS) for _ in range(n_sentences))

    # Episodic semantic stories (clean + paraphrased query forms)
    for i in range(n_episodic):
        person, place, part, chosen, rejected, role = TRAIN_EPISODIC_SPECS[i % len(TRAIN_EPISODIC_SPECS)]
        # Also swap chosen/rejected on odd repeats so model cannot memorize a fixed entity->answer mapping!
        if (i // len(TRAIN_EPISODIC_SPECS)) % 2 == 1:
            chosen, rejected = rejected, chosen
        intro_tpls = [
            f"At the {place}, {person} rejected {rejected} for the {part} due to early fatigue and instead specified {chosen}.",
            f"Technical memo from {place}: {person} replaced {rejected} in the {part} with {chosen} after thermal tests.",
            f"During maintenance at {place}, {person} insisted on {chosen} rather than {rejected} as the {role} for the {part}.",
        ]
        q_tpls = [
            (f"Based on the earlier memo from {place}, what {role} did {person} specify for the {part}?\nAnswer: They specified", f" {chosen}"),
            (f"What material replaced {rejected} in the {part} at {place}?\nAnswer: They chose", f" {chosen}"),
            (f"Which {role} was selected by {person} instead of {rejected}?\nAnswer: The selected choice was", f" {chosen}"),
        ]
        intro = intro_tpls[i % len(intro_tpls)]
        q_str, tgt = q_tpls[(i // 3) % len(q_tpls)]
        filler = _filler(rng.randint(33, 39))
        prompts.append({"kind": "episodic", "prompt": f"{intro}\n\n{filler}\n\n{q_str}", "target": tgt})

    # Key-value multi-fact needle prompts (K in {1, 2, 4, 8})
    k_choices = [1, 2, 4, 8]
    for i in range(n_needle):
        K = k_choices[i % len(k_choices)]
        chosen_stations = rng.sample(TRAIN_STATION_NAMES, K)
        pairs = [(st, f"{rng.randint(100000, 999999)}") for st in chosen_stations]
        header = "\n".join(f"Entry {idx+1}: The dispatch passcode for {st} is {code}." for idx, (st, code) in enumerate(pairs))
        q_st, q_code = rng.choice(pairs)
        filler = _filler(rng.randint(33, 38))
        prompts.append({
            "kind": f"needle_k{K}",
            "prompt": f"{header}\n\n{filler}\n\nThe dispatch passcode for {q_st} is",
            "target": f" {q_code}",
        })

    rng.shuffle(prompts)
    return prompts


# ---------------------------------------------------------------------------
# 2. Stage-2 Differentiable Associative Memory Coprocessor Modules
# ---------------------------------------------------------------------------

class Stage2Coprocessor(nn.Module):
    """
    Unified Stage-2 associative memory interface (identical outer projections across all 6 arms):
      - W_K, W_V, W_Q : R^D -> R^d_mem
      - write_gate    : R^D -> (0, 1) scalar write salience per evicted token
      - P_read        : R^d_mem -> R^D residual injection readout
    Supported inner engines:
      - 'deltanet'        : Gated 1-step Linear Delta-Rule fast weights S in R^{d_mem x d_mem}
      - 'onn_asymep'      : Stuart-Landau ONN with chunkwise online RLS Homeostatic AsymEP fast weights
      - 'onn_frozen_twin' : Stuart-Landau ONN with W_fast frozen at W0 (no online plasticity)
      - 'onn_uncoupled'   : Stuart-Landau ONN with W_offdiag = 0 (online diagonal plasticity only)
      - 'dlinoss'         : Damped Linear Oscillatory SSM (Boyer et al. 2025)
      - 'leaky_bank'      : Multi-timescale leaky integrator bank (Paper 2 control)
    """

    def __init__(self, d_model: int = 1024, d_mem: int = 192, engine: str = "onn_asymep"):
        super().__init__()
        assert d_mem % 2 == 0
        self.d_model = d_model
        self.d_mem = d_mem
        self.N = d_mem // 2
        self.engine = engine

        # Shared outer associative projections (exact same parameter count across all 6 arms!)
        self.W_K = nn.Linear(d_model, d_mem, bias=False)
        self.W_V = nn.Linear(d_model, d_mem, bias=False)
        self.W_Q = nn.Linear(d_model, d_mem, bias=False)
        self.write_gate = nn.Sequential(nn.Linear(d_model, 32), nn.SiLU(), nn.Linear(32, 1))
        # Initialize gate bias slightly negative so boilerplate tokens start suppressed
        nn.init.constant_(self.write_gate[-1].bias, -1.5)
        self.P_read = nn.Linear(d_mem, d_model, bias=False)
        nn.init.normal_(self.P_read.weight, std=0.02 / math.sqrt(d_mem))

        # Engine-specific inner parameters
        if engine == "deltanet":
            self.logit_alpha = nn.Parameter(torch.tensor(4.5))  # sigmoid ~ 0.989
            self.log_beta = nn.Parameter(torch.tensor(0.0))
        elif engine in ("onn_asymep", "onn_frozen_twin", "onn_uncoupled"):
            self.gamma_leak = 1.0
            self.beta_cubic = 0.25
            self.delta_gain = 0.5
            self.mu = nn.Parameter(torch.full((self.N,), -0.05))
            self.omega = nn.Parameter(torch.zeros(self.N))
            W0 = torch.randn(d_mem, d_mem) * (0.20 / math.sqrt(d_mem))
            self.W0 = nn.Parameter(W0)
            self.log_eta_fast = nn.Parameter(torch.tensor(math.log(2.5)))
            self.decay_fast = 0.02
            self.delta_max = 0.08
            mask = torch.ones(d_mem, d_mem)
            if engine == "onn_uncoupled":
                mask.zero_()
                idx = torch.arange(self.N)
                mask[idx, idx] = 1.0
                mask[idx, idx + self.N] = 1.0
                mask[idx + self.N, idx] = 1.0
                mask[idx + self.N, idx + self.N] = 1.0
            self.register_buffer("coupling_mask", mask)
        elif engine == "dlinoss":
            self.dt = 0.12
            self.log_g = nn.Parameter(torch.linspace(-2.5, 0.5, self.N))
            self.log_a = nn.Parameter(torch.linspace(-2.0, 1.5, self.N))
            self.B_in = nn.Linear(d_mem, self.N, bias=False)
            self.C_out = nn.Linear(self.N, d_mem, bias=False)
        elif engine == "leaky_bank":
            taus = torch.logspace(math.log10(2.0), math.log10(256.0), d_mem)
            self.register_buffer("a_leak", 1.0 - torch.exp(-1.0 / taus))
            self.gain = nn.Parameter(torch.ones(d_mem))
        else:
            raise ValueError(f"Unknown engine: {engine}")

    # --- Stuart-Landau Batched Helpers ---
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
        """s, x: (..., d_mem), W: (d_mem, d_mem)."""
        u, v = s[..., : self.N], s[..., self.N :]
        r2 = u * u + v * v
        radial = (self.mu.clamp(-1.5, 0.25) - self.gamma_leak) - self.beta_cubic * r2
        du = radial * u - self.omega * v
        dv = radial * v + self.omega * u
        return torch.cat([du, dv], dim=-1) + self._phi(s) @ W.T + x

    def _sl_vjp(self, s: torch.Tensor, lam: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        u, v = s[..., : self.N], s[..., self.N :]
        du, dv = lam[..., : self.N], lam[..., self.N :]
        mu_eff = self.mu.clamp(-1.5, 0.25) - self.gamma_leak
        b = self.beta_cubic
        jt_u = (mu_eff - b * (3.0 * u * u + v * v)) * du + (-2.0 * b * u * v + self.omega) * dv
        jt_v = (-2.0 * b * u * v - self.omega) * du + (mu_eff - b * (u * u + 3.0 * v * v)) * dv
        return torch.cat([jt_u, jt_v], dim=-1) + self._dphi(s, lam @ W)

    def _sl_solve_phantom(self, x: torch.Tensor, W: torch.Tensor, n_iters: int = 8) -> torch.Tensor:
        """Equilibrium solve with stop-grad inner relaxation + 1-step differentiable phantom fixed-point step."""
        with torch.no_grad():
            xu, xv = x[..., : self.N], x[..., self.N :]
            inv_sc = (1.0 + self.beta_cubic * (xu * xu + xv * xv)).pow(-1.0 / 3.0)
            s = x * torch.cat([inv_sc, inv_sc], dim=-1)
            for _ in range(n_iters):
                r = self._sl_field(s, x, W)
                if r.abs().max().item() < 1e-4:
                    break
                s = s + self._radial_precond(s) * r
        # 1 differentiable preconditioned fixed-point step (IFT phantom gradient!)
        s_det = s.detach()
        h = self._radial_precond(s_det)
        return s_det + h * self._sl_field(s_det, x, W)

    def _sl_solve_adjoint_phantom(self, s_star: torch.Tensor, g: torch.Tensor, W: torch.Tensor, n_iters: int = 6) -> torch.Tensor:
        """Solve J(s*)^T lam = g via preconditioned iteration + 1 differentiable adjoint step."""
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

    def _forward_single_train(self, H_ev: torch.Tensor, h_q: torch.Tensor) -> torch.Tensor:
        """Differentiable forward pass for one prompt: H_ev (L, D), h_q (D,) -> delta_hat (D,)."""
        L = H_ev.shape[0]
        if L == 0:
            return torch.zeros_like(h_q)

        K_raw = self.W_K(H_ev)  # (L, d_mem)
        K = F.normalize(K_raw, dim=-1)
        V = self.W_V(H_ev)  # (L, d_mem)
        gates = torch.sigmoid(self.write_gate(H_ev))  # (L, 1)
        q = F.normalize(self.W_Q(h_q), dim=-1)  # (d_mem,)

        if self.engine == "deltanet":
            alpha = torch.sigmoid(self.logit_alpha)
            beta_scale = F.softplus(self.log_beta) + 0.1
            S = torch.zeros(self.d_mem, self.d_mem, device=H_ev.device, dtype=H_ev.dtype)
            chunk = 8
            for start in range(0, L, chunk):
                kc = K[start : start + chunk]  # (c, d)
                vc = V[start : start + chunk]  # (c, d)
                gc_raw = gates[start : start + chunk]  # (c, 1)
                gc = (gc_raw * beta_scale).clamp(0.0, 1.5)
                pred = kc @ S.T
                err = gc * (vc - pred)
                denom = 1.0 + gc.sum()
                # Gate-modulated decay: irrelevant boilerplate chunks (gc_raw ~ 0) preserve prior memory!
                alpha_eff = 1.0 - (1.0 - alpha) * gc_raw.sum().clamp(max=float(kc.shape[0]))
                S = alpha_eff.clamp(0.5, 1.0) * S + (err.T @ kc) / denom
            v_hat = S @ q
            return self.P_read(v_hat)

        if self.engine in ("onn_asymep", "onn_frozen_twin", "onn_uncoupled"):
            W0 = self.W0 * self.coupling_mask
            W_fast = W0
            kn_scale = math.sqrt(self.d_mem) * 0.10  # keeps |k| inside linear-to-nonlinear SL knee
            K_sl = K * kn_scale
            q_sl = q * kn_scale

            if self.engine != "onn_frozen_twin":
                eta_fast = self.log_eta_fast.exp().clamp(0.1, 8.0)
                chunk = 16
                for start in range(0, L, chunk):
                    kc = K_sl[start : start + chunk]
                    vc = V[start : start + chunk]
                    gc = gates[start : start + chunk]  # (c, 1)
                    g_mean = gc.mean().clamp(1e-4, 1.0)
                    s_star = self._sl_solve_phantom(kc, W_fast, n_iters=6)
                    # Association target: (s* - kc) / delta_gain = vc  =>  err = s* - (kc + delta * vc)
                    err = gc * (s_star - (kc + self.delta_gain * vc))
                    lam = self._sl_solve_adjoint_phantom(s_star, err, W_fast, n_iters=5)
                    phi_s = self._phi(s_star)
                    phi_sq = phi_s.pow(2).sum(dim=-1).mean().detach() + 1.0
                    grad_W = -(lam.T @ phi_s) / (kc.shape[0] + 1e-6)
                    step_W = -(eta_fast / phi_sq) * (grad_W * self.coupling_mask)
                    # Gate-modulated homeostatic decay + scaled clip preserves exact Lean Thm 21 ratio!
                    decay_eff = self.decay_fast * g_mean
                    dmax_eff = self.delta_max * g_mean
                    step_norm = step_W.norm() + 1e-8
                    clip_coef = torch.clamp(dmax_eff / step_norm, max=1.0)
                    W_fast = (1.0 - decay_eff) * W_fast + decay_eff * W0 + clip_coef * step_W
                    w_frob_cap = 6.0
                    w_n = W_fast.norm() + 1e-8
                    if w_n.item() > w_frob_cap:
                        W_fast = W_fast * (w_frob_cap / w_n)

            s_q = self._sl_solve_phantom(q_sl.unsqueeze(0), W_fast, n_iters=8).squeeze(0)
            v_hat = (s_q - q_sl) / self.delta_gain
            return self.P_read(v_hat)

        if self.engine == "dlinoss":
            g = F.softplus(self.log_g)
            a_max = (3.8 + 2.0 * self.dt * g) / (self.dt * self.dt)
            a = torch.minimum(F.softplus(self.log_a), a_max)
            inv_damp = 1.0 / (1.0 + self.dt * g)
            gated_v = gates * V
            Bu = self.B_in(gated_v)  # (L, N)
            y = torch.zeros(self.N, device=H_ev.device, dtype=H_ev.dtype)
            vel = torch.zeros(self.N, device=H_ev.device, dtype=H_ev.dtype)
            for t in range(0, L, 2):
                vel = inv_damp * (vel - self.dt * a * y + self.dt * Bu[t])
                y = y + self.dt * vel
            v_hat = self.C_out(y) * torch.sigmoid(q * 2.0)
            return self.P_read(v_hat)

        if self.engine == "leaky_bank":
            x = torch.zeros(self.d_mem, device=H_ev.device, dtype=H_ev.dtype)
            for t in range(0, L, 2):
                a_eff = self.a_leak * gates[t]
                x = (1.0 - a_eff) * x + a_eff * torch.tanh(self.gain * V[t])
            v_hat = x * torch.sigmoid(q * 2.0)
            return self.P_read(v_hat)

        raise ValueError(self.engine)

    @torch.no_grad()
    def forward_test_pure_asymep(self, H_ev: torch.Tensor, h_q: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Evaluation forward pass. For 'onn_asymep' / 'onn_uncoupled', executes 100% PURE BACKPROP-FREE
        RealWidelyLinearStuartLandau centered (+/- beta) AsymEP + online_fast_weight_update
        and audits Lean Theorem 21's operator-norm Lyapunov bound!
        """
        if self.engine not in ("onn_asymep", "onn_uncoupled"):
            return self._forward_single_train(H_ev, h_q), {}

        L = H_ev.shape[0]
        if L == 0:
            return torch.zeros_like(h_q), {}

        K = F.normalize(self.W_K(H_ev), dim=-1)
        V = self.W_V(H_ev)
        gates = torch.sigmoid(self.write_gate(H_ev))
        q = F.normalize(self.W_Q(h_q), dim=-1)

        kn_scale = math.sqrt(self.d_mem) * 0.10
        K_sl = K * kn_scale
        q_sl = q * kn_scale

        # Instantiate pure backprop-free RealWidelyLinearStuartLandau with Stage-2 meta-learned slow weights
        bank = RealWidelyLinearStuartLandau(
            N=self.N, gamma_leak=self.gamma_leak, mu_init=-0.05, omega_scale=0.0, beta_cubic=self.beta_cubic
        ).to(H_ev.device)
        bank.mu.copy_(self.mu.clamp(-1.5, 0.25))
        bank.omega.copy_(self.omega)
        bank.coupling_mask.copy_(self.coupling_mask)
        bank.W0.copy_(self.W0 * self.coupling_mask)
        bank.W_real.copy_(bank.W0)

        w0_norm = RealWidelyLinearStuartLandau.estimate_op_norm(bank.W0)
        eta_fast = self.log_eta_fast.exp().clamp(0.1, 8.0).item()
        lean_bound = w0_norm + self.delta_max / self.decay_fast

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
        s_q, _, _ = bank.solve_free(q_sl.unsqueeze(0), max_iter=25, tol=1e-4)
        v_hat = ((s_q.squeeze(0) - q_sl) / self.delta_gain)
        return self.P_read(v_hat), {"online_final_op_norm": round(final_op, 4), "lean_op_bound": round(lean_bound, 4)}


def train_stage2_arm(
    engine: str,
    train_data: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    val_data: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    d_model: int,
    d_mem: int,
    epochs: int,
    lr: float,
    device: torch.device,
    seed: int = 0,
) -> Tuple[Stage2Coprocessor, Dict[str, Any]]:
    """Train a Stage2Coprocessor arm on cached Layer-20 targets with centered + raw distillation loss."""
    torch.manual_seed(seed)
    # Run recurrent sequence training on CPU float32 for fast small-matrix loops (zero MPS dispatch bottleneck!)
    train_dev = torch.device("cpu")
    mod = Stage2Coprocessor(d_model=d_model, d_mem=d_mem, engine=engine).to(train_dev)
    opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    tr_cpu = [(h_ev.to(train_dev), hq.to(train_dev), yt.to(train_dev)) for h_ev, hq, yt in train_data]
    va_cpu = [(h_ev.to(train_dev), hq.to(train_dev), yt.to(train_dev)) for h_ev, hq, yt in val_data]

    rng = random.Random(seed)
    batch_size = 16
    best_val_cos = -1e9
    best_state = None
    loss_hist = []

    t_start = time.time()
    for ep in range(1, epochs + 1):
        mod.train()
        order = list(range(len(tr_cpu)))
        rng.shuffle(order)
        ep_loss = 0.0
        n_batches = 0

        for b_start in range(0, len(order), batch_size):
            b_idx = order[b_start : b_start + batch_size]
            if len(b_idx) < 4:
                continue
            opt.zero_grad()
            preds, tgts = [], []
            for idx in b_idx:
                h_ev, hq, yt = tr_cpu[idx]
                preds.append(mod._forward_single_train(h_ev, hq))
                tgts.append(yt)
            P = torch.stack(preds, dim=0)  # (B, D)
            Y = torch.stack(tgts, dim=0)   # (B, D)

            # Raw MSE + Batch-Centered MSE + Batch-Centered Cosine (prevents lazy mean-only shortcuts!)
            mse_raw = F.mse_loss(P, Y)
            Pc = P - P.mean(dim=0, keepdim=True)
            Yc = Y - Y.mean(dim=0, keepdim=True)
            mse_cent = F.mse_loss(Pc, Yc)
            cos_cent = 1.0 - F.cosine_similarity(Pc, Yc, dim=-1).mean()
            loss = mse_raw + 1.5 * mse_cent + 0.5 * cos_cent

            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
            opt.step()
            ep_loss += loss.item()
            n_batches += 1

        sched.step()
        if ep in (1, epochs // 2, epochs) or ep % 10 == 0:
            mod.eval()
            with torch.no_grad():
                vp = torch.stack([mod._forward_single_train(h_ev, hq) for h_ev, hq, _ in va_cpu], dim=0)
                vy = torch.stack([yt for _, _, yt in va_cpu], dim=0)
                v_cos = F.cosine_similarity(vp, vy, dim=-1).mean().item()
                vpc, vyc = vp - vp.mean(0, keepdim=True), vy - vy.mean(0, keepdim=True)
                v_ccos = F.cosine_similarity(vpc, vyc, dim=-1).mean().item()
                if v_ccos > best_val_cos:
                    best_val_cos = v_ccos
                    best_state = {k: v.detach().clone() for k, v in mod.state_dict().items()}
            if ep in (1, epochs // 2, epochs):
                loss_hist.append(round(ep_loss / max(1, n_batches), 4))

    if best_state is not None:
        mod.load_state_dict(best_state)
    mod.eval()
    with torch.no_grad():
        vp = torch.stack([mod._forward_single_train(h_ev, hq) for h_ev, hq, _ in va_cpu], dim=0)
        vy = torch.stack([yt for _, _, yt in va_cpu], dim=0)
        val_raw_cos = F.cosine_similarity(vp, vy, dim=-1).mean().item()
        val_cent_cos = F.cosine_similarity(vp - vp.mean(0, keepdim=True), vy - vy.mean(0, keepdim=True), dim=-1).mean().item()
        val_r2 = 1.0 - (vy - vp).pow(2).sum().item() / ((vy - vy.mean(0, keepdim=True)).pow(2).sum().item() + 1e-12)

    stats = {
        "train_sec": round(time.time() - t_start, 2),
        "val_raw_cos": round(val_raw_cos, 4),
        "val_centered_cos": round(val_cent_cos, 4),
        "val_r2": round(val_r2, 4),
        "loss_checkpoints": loss_hist,
    }
    print(f"  Trained [{engine:16s}] {stats['train_sec']:5.1f}s | val_raw_cos={val_raw_cos:+.4f} val_cent_cos={val_cent_cos:+.4f} val_r2={val_r2:+.4f}")
    return mod.to(device), stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Pathway 4 Stage-2 Associative Projections on Qwen3.5-0.8B L20.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--suites-dir", type=str, default="eval/suites")
    parser.add_argument("--out", type=str, default="proofs/qwen3.5_0.8b_p4_stage2_receipt.json")
    parser.add_argument("--d-mem", type=int, default=192)
    parser.add_argument("--epochs", type=int, default=50)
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
    )
    model.to(device)
    model.eval()

    layers = get_decoder_layers(model)
    tap_layer = len(layers) - 4  # Layer 20 on Qwen3.5-0.8B (right after Gated Full-Attn L19!)
    D = model.config.hidden_size if hasattr(model.config, "hidden_size") else model.config.text_config.hidden_size
    suites_dir = pathlib.Path(args.suites_dir)
    print(f"Tap layer: {tap_layer}/{len(layers)} | D={D} | d_mem={args.d_mem} | epochs={args.epochs}")

    # 1. Stage-1 centering & per-channel RMS standardization on prose batches
    prose_batches = build_prose_batches(tokenizer, suites_dir, max_seqs=8, seq_len=128)
    cal_H = []
    for inp in prose_batches:
        _, H_tap = forward_and_capture_tap(model, inp.to(device), tap_layer, use_sw=False)
        if H_tap.shape[0] > 4:
            cal_H.append(H_tap[4:])
    H_cal = torch.cat(cal_H, dim=0)
    h_mean = H_cal.mean(dim=0, keepdim=True)
    h_scale = (H_cal - h_mean).pow(2).mean(dim=0, keepdim=True).sqrt().clamp_min(1e-3)

    def norm_H(H: torch.Tensor) -> torch.Tensor:
        return (H - h_mean) / h_scale

    # 2. Precompute strictly DISJOINT Stage-2 training/val Layer-20 targets (120 prompts: 96 train / 24 val)
    syn_prompts = generate_disjoint_stage2_prompts(n_episodic=72, n_needle=48, seed=1234)
    print(f"Caching Layer-{tap_layer} (H_evict, h_q, h_full - h_sw512) targets for {len(syn_prompts)} disjoint prompts...")
    t_cache = time.time()
    cached_syn: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    syn_full_p, syn_sw_p = [], []
    for row in syn_prompts:
        ids = tokenizer.encode(row["prompt"], return_tensors="pt").to(device)
        end_ev = max(args.n_sinks, ids.shape[1] - args.window)
        if end_ev <= args.n_sinks + 8:
            continue
        l_f, H_f = forward_and_capture_tap(model, ids, tap_layer, use_sw=False)
        l_s, H_s = forward_and_capture_tap(model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks)
        H_sn = norm_H(H_s)
        H_ev = H_sn[args.n_sinks : end_ev].cpu()
        h_q = H_sn[-1].cpu()
        y_tgt = (norm_H(H_f[-1:]) - H_sn[-1:]).squeeze(0).cpu()
        cached_syn.append((H_ev, h_q, y_tgt))
        syn_full_p.append(score_target_tok0(tokenizer, row["target"], l_f)["prob_tok0"])
        syn_sw_p.append(score_target_tok0(tokenizer, row["target"], l_s)["prob_tok0"])

    print(
        f"Cached {len(cached_syn)} prompts in {time.time()-t_cache:.1f}s | "
        f"Train-dist Full-KV P={sum(syn_full_p)/len(syn_full_p):.3f} vs SW-512 P={sum(syn_sw_p)/len(syn_sw_p):.3f}"
    )
    n_tr = int(0.8 * len(cached_syn))
    tr_data, va_data = cached_syn[:n_tr], cached_syn[n_tr:]

    # 3. Train all 6 Stage-2 coprocessor arms under identical budget
    engines = ["deltanet", "onn_asymep", "onn_frozen_twin", "onn_uncoupled", "dlinoss", "leaky_bank"]
    trained_mods: Dict[str, Stage2Coprocessor] = {}
    train_stats: Dict[str, Any] = {}
    print(f"Training {len(engines)} Stage-2 arms ({n_tr} train / {len(va_data)} val, d_mem={args.d_mem}, {args.epochs} epochs)...")
    for eng in engines:
        mod, st = train_stage2_arm(
            eng, tr_data, va_data, d_model=D, d_mem=args.d_mem, epochs=args.epochs, lr=args.lr, device=device, seed=args.seed
        )
        trained_mods[eng] = mod
        train_stats[eng] = st

    # 4. Load ALL locked unseen evaluation suites (ZERO overlap with synthetic train set!)
    s3b_rows = load_jsonl(suites_dir / "s3b_offtask_dormant.jsonl")
    s5_rows = load_jsonl(suites_dir / "s5_semantic_episodic.jsonl")
    s6_rows = load_jsonl(suites_dir / "s6_verbatim_needle.jsonl")
    s7_rows = load_jsonl(suites_dir / "s7_iia_and_state_tracking.jsonl")
    s5_test = [r for r in s5_rows if r["approx_distance_tokens"] in (768, 1536)]  # 16 held-out prompts (8 clean + 8 noisy)!
    s6_test = [r for r in s6_rows if r["approx_distance_tokens"] == 768]          # 12 held-out MQAR prompts (K=1,4,16,32)
    s7a_test = [r for r in s7_rows if r["suite"] == "S7a"][:12]                   # 12 counterfactual IIA pairs (24 swaps)
    s7b_test = [r for r in s7_rows if r["suite"] == "S7b" and r["gap_tokens"] == 600]  # 12 state-tracking prompts

    # 5. Certify DormantTriggerGate on held-out S3b[40:90] (fitted strictly on S3b[:40] vs synthetic train prompts!)
    neg_q = []
    for row in s3b_rows[:40]:
        ids = tokenizer.encode(row["prompt"], return_tensors="pt").to(device)
        _, H_t = forward_and_capture_tap(model, ids, tap_layer, use_sw=False)
        neg_q.append(DormantTriggerGate.unit_sphere_pool(norm_H(H_t)).unsqueeze(0).cpu())
    pos_q = [DormantTriggerGate.unit_sphere_pool(h_ev).unsqueeze(0) for h_ev, _, _ in tr_data[:24]]
    gate = DormantTriggerGate(d_model=D, threshold_prob=0.65)
    gate_fit = gate.fit_f64(torch.cat(pos_q, dim=0), torch.cat(neg_q, dim=0))

    s3b_closed, s3b_max_kl, s3b_max_diff, min_m_eta = 0, 0.0, 0.0, float("inf")
    for row in s3b_rows[40:90]:
        ids = tokenizer.encode(row["prompt"], return_tensors="pt").to(device)
        l_base, H_t = forward_and_capture_tap(model, ids, tap_layer, use_sw=False)
        verdict, margin, eta = gate.evaluate_certified(DormantTriggerGate.unit_sphere_pool(norm_H(H_t)).cpu())
        min_m_eta = min(min_m_eta, abs(margin) / max(eta, 1e-12))
        if verdict != "CERTIFIED_OPEN":
            s3b_closed += 1
            delta = None
        else:
            delta = torch.ones(D, device=device) * 0.1
        l_g, _ = forward_and_capture_tap(model, ids, tap_layer, use_sw=False, inject_delta=delta)
        s3b_max_diff = max(s3b_max_diff, (l_base - l_g).abs().max().item())
        pb = F.softmax(l_base, dim=-1)
        s3b_max_kl = max(s3b_max_kl, (pb * (F.log_softmax(l_base, dim=-1) - F.log_softmax(l_g, dim=-1))).sum().item())
    s3b_report = {
        "n_heldout_prompts": 50,
        "certified_closed_count": s3b_closed,
        "certified_closed_pct": round(100.0 * s3b_closed / 50.0, 2),
        "max_kl": round(s3b_max_kl, 8),
        "max_logit_diff": round(s3b_max_diff, 8),
        "min_margin_over_eta": round(min_m_eta, 1),
        "gate_fit": gate_fit,
    }
    print(f"[S3b Off-Task Certification] closed={s3b_closed}/50 max_KL={s3b_max_kl:.8f} margin/eta={min_m_eta:.1f}x")

    # Helper to run Stage-2 arm prediction on (H_sw_norm) -> delta in raw residual basis
    onn_op_norms: List[float] = []
    onn_lean_bound = 0.0

    @torch.no_grad()
    def predict_delta(eng: str, H_n: torch.Tensor, q_n: torch.Tensor) -> torch.Tensor:
        nonlocal onn_lean_bound
        end_ev = max(args.n_sinks, H_n.shape[0] - args.window)
        H_ev = H_n[args.n_sinks : end_ev]
        mod = trained_mods[eng]
        if eng in ("onn_asymep", "onn_uncoupled"):
            d_norm, meta = mod.forward_test_pure_asymep(H_ev, q_n)
            if eng == "onn_asymep" and "online_final_op_norm" in meta:
                onn_op_norms.append(meta["online_final_op_norm"])
                onn_lean_bound = meta["lean_op_bound"]
        else:
            d_norm = mod._forward_single_train(H_ev, q_n)
        return d_norm * h_scale.squeeze(0)

    # 6. Evaluate ALL ARMS on Unseen Locked S5 (d=768 & d=1536, 16 prompts)
    s5_cached = []
    for row in s5_test:
        ids = tokenizer.encode(row["prompt"], return_tensors="pt").to(device)
        l_f, H_f = forward_and_capture_tap(model, ids, tap_layer, use_sw=False)
        l_s, H_s = forward_and_capture_tap(model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks)
        l_o, _ = forward_and_capture_tap(
            model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks, inject_delta=H_f[-1] - H_s[-1]
        )
        s5_cached.append((row, ids, l_f, l_o, l_s, norm_H(H_s), (H_f[-1] - H_s[-1])))

    s5_results: Dict[str, Any] = {}
    for arm in ["full_kv", "oracle_delta_tap", "sw_512_base"] + [f"stage2_{e}" for e in engines]:
        c_p, n_p, c_h, n_h, cos_list = [], [], [], [], []
        for row, ids, l_f, l_o, l_s, H_n, dh_true in s5_cached:
            if arm == "full_kv":
                logits = l_f
            elif arm == "oracle_delta_tap":
                logits = l_o
            elif arm == "sw_512_base":
                logits = l_s
            else:
                eng = arm.replace("stage2_", "")
                delta = predict_delta(eng, H_n, H_n[-1])
                cos_list.append(F.cosine_similarity(delta.unsqueeze(0), dh_true.unsqueeze(0)).item())
                logits, _ = forward_and_capture_tap(
                    model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks, inject_delta=delta
                )
            sc = score_target_tok0(tokenizer, row["target"], logits)
            if row["variant"] == "S5a_clean":
                c_p.append(sc["prob_tok0"])
                c_h.append(sc["top1_hit"])
            else:
                n_p.append(sc["prob_tok0"])
                n_h.append(sc["top1_hit"])
        s5_results[arm] = {
            "S5a_clean_mean_prob": round(sum(c_p) / max(1, len(c_p)), 4),
            "S5a_clean_top1_pct": round(100.0 * sum(c_h) / max(1, len(c_h)), 2),
            "S5b_noisy_mean_prob": round(sum(n_p) / max(1, len(n_p)), 4),
            "S5b_noisy_top1_pct": round(100.0 * sum(n_h) / max(1, len(n_h)), 2),
            **({"mean_delta_cos_vs_oracle": round(sum(cos_list) / len(cos_list), 4)} if cos_list else {}),
        }
        print(
            f"[S5 {arm:22s}] S5a={s5_results[arm]['S5a_clean_mean_prob']:.4f} ({s5_results[arm]['S5a_clean_top1_pct']:5.1f}%) | "
            f"S5b={s5_results[arm]['S5b_noisy_mean_prob']:.4f} ({s5_results[arm]['S5b_noisy_top1_pct']:5.1f}%)"
            + (f" | cos={s5_results[arm]['mean_delta_cos_vs_oracle']:+.4f}" if cos_list else "")
        )

    # 7. Evaluate Unseen Locked S6 Verbatim Needle / MQAR (K in {1, 4, 16, 32})
    s6_cached = []
    for row in s6_test:
        ids = tokenizer.encode(row["prompt"], return_tensors="pt").to(device)
        l_f, H_f = forward_and_capture_tap(model, ids, tap_layer, use_sw=False)
        l_s, H_s = forward_and_capture_tap(model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks)
        l_o, _ = forward_and_capture_tap(
            model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks, inject_delta=H_f[-1] - H_s[-1]
        )
        s6_cached.append((row, ids, l_f, l_o, l_s, norm_H(H_s)))

    s6_results: Dict[str, Any] = {}
    for arm in ["full_kv", "oracle_delta_tap", "sw_512_base"] + [f"stage2_{e}" for e in engines]:
        by_k: Dict[int, List[float]] = {1: [], 4: [], 16: [], 32: []}
        for row, ids, l_f, l_o, l_s, H_n in s6_cached:
            if arm == "full_kv":
                logits = l_f
            elif arm == "oracle_delta_tap":
                logits = l_o
            elif arm == "sw_512_base":
                logits = l_s
            else:
                delta = predict_delta(arm.replace("stage2_", ""), H_n, H_n[-1])
                logits, _ = forward_and_capture_tap(
                    model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks, inject_delta=delta
                )
            by_k[row["num_facts_K"]].append(score_target_tok0(tokenizer, row["target"], logits)["prob_tok0"])
        s6_results[arm] = {f"K_{k}_mean_prob": round(sum(v) / max(1, len(v)), 4) for k, v in by_k.items()}
        print(f"[S6 {arm:22s}] {s6_results[arm]}")

    # 8. Evaluate Unseen Locked S7a Counterfactual IIA (Swapping Memory State A <-> B!)
    s7a_cached = []
    for row in s7a_test:
        ids_a = tokenizer.encode(row["prefix_A"] + row["shared_suffix"], return_tensors="pt").to(device)
        ids_b = tokenizer.encode(row["prefix_B"] + row["shared_suffix"], return_tensors="pt").to(device)
        ta = tokenizer.encode(row["target_A"], add_special_tokens=False)[0]
        tb = tokenizer.encode(row["target_B"], add_special_tokens=False)[0]
        la_f, Ha_f = forward_and_capture_tap(model, ids_a, tap_layer, use_sw=False)
        lb_f, Hb_f = forward_and_capture_tap(model, ids_b, tap_layer, use_sw=False)
        la_s, Ha_s = forward_and_capture_tap(model, ids_a, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks)
        lb_s, Hb_s = forward_and_capture_tap(model, ids_b, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks)
        s7a_cached.append((ids_a, ids_b, ta, tb, la_f, lb_f, la_s, lb_s, Ha_f, Hb_f, Ha_s, Hb_s, norm_H(Ha_s), norm_H(Hb_s)))

    s7a_results: Dict[str, Any] = {}
    for base_arm, is_full in [("full_kv", True), ("sw_512_base", False)]:
        hits, margins = 0, []
        for _, _, ta, tb, la_f, lb_f, la_s, lb_s, *_ in s7a_cached:
            la, lb = (la_f, lb_f) if is_full else (la_s, lb_s)
            lpa, lpb = F.log_softmax(la, dim=-1), F.log_softmax(lb, dim=-1)
            hits += int(lpa[ta].item() > lpa[tb].item()) + int(lpb[tb].item() > lpb[ta].item())
            margins.append(0.5 * ((lpa[ta] - lpa[tb]).item() + (lpb[tb] - lpb[ta]).item()))
        s7a_results[base_arm] = {
            "binary_pref_acc_pct": round(100.0 * hits / (2 * len(s7a_cached)), 2),
            "mean_log_margin": round(sum(margins) / max(1, len(margins)), 4),
        }

    # Oracle IIA Swap
    o_flips, o_shifts = 0, []
    for ids_a, ids_b, ta, tb, _, _, la_s, lb_s, Ha_f, Hb_f, Ha_s, Hb_s, *_ in s7a_cached:
        l_AB, _ = forward_and_capture_tap(model, ids_b, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks, inject_delta=Ha_f[-1] - Ha_s[-1])
        l_BA, _ = forward_and_capture_tap(model, ids_a, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks, inject_delta=Hb_f[-1] - Hb_s[-1])
        lp_AB, lp_BA = F.log_softmax(l_AB, dim=-1), F.log_softmax(l_BA, dim=-1)
        lp_Bs, lp_As = F.log_softmax(lb_s, dim=-1), F.log_softmax(la_s, dim=-1)
        o_flips += int(lp_AB[ta].item() > lp_AB[tb].item()) + int(lp_BA[tb].item() > lp_BA[ta].item())
        o_shifts.append(0.5 * (((lp_AB[ta] - lp_AB[tb]) - (lp_Bs[ta] - lp_Bs[tb])).item() + ((lp_BA[tb] - lp_BA[ta]) - (lp_As[tb] - lp_As[ta])).item()))
    s7a_results["oracle_delta_swap"] = {
        "counterfactual_iia_pct": round(100.0 * o_flips / (2 * len(s7a_cached)), 2),
        "mean_causal_margin_shift": round(sum(o_shifts) / max(1, len(o_shifts)), 4),
    }
    print(f"[S7a IIA oracle_delta_swap] {s7a_results['oracle_delta_swap']}")

    for eng in engines:
        flips, shifts, self_hits = 0, [], 0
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
            self_hits += int(lp_AA[ta].item() > lp_AA[tb].item()) + int(lp_BB[tb].item() > lp_BB[ta].item())
            flips += int(lp_AB[ta].item() > lp_AB[tb].item()) + int(lp_BA[tb].item() > lp_BA[ta].item())
            s1 = (lp_AB[ta] - lp_AB[tb]) - (lp_BB[ta] - lp_BB[tb])
            s2 = (lp_BA[tb] - lp_BA[ta]) - (lp_AA[tb] - lp_AA[ta])
            shifts.append(0.5 * (s1.item() + s2.item()))

        s7a_results[f"stage2_{eng}"] = {
            "in_place_binary_acc_pct": round(100.0 * self_hits / (2 * len(s7a_cached)), 2),
            "counterfactual_iia_pct": round(100.0 * flips / (2 * len(s7a_cached)), 2),
            "mean_causal_margin_shift": round(sum(shifts) / max(1, len(shifts)), 4),
        }
        print(f"[S7a IIA stage2_{eng:15s}] {s7a_results[f'stage2_{eng}']}")

    # 9. Evaluate Unseen Locked S7b State-Tracking
    tok_open = tokenizer.encode(" OPEN", add_special_tokens=False)[0]
    tok_closed = tokenizer.encode(" CLOSED", add_special_tokens=False)[0]
    s7b_cached = []
    for row in s7b_test:
        ids = tokenizer.encode(row["prompt"], return_tensors="pt").to(device)
        l_f, _ = forward_and_capture_tap(model, ids, tap_layer, use_sw=False)
        l_s, H_s = forward_and_capture_tap(model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks)
        s7b_cached.append((row, ids, l_f, l_s, norm_H(H_s)))

    s7b_results: Dict[str, Any] = {}
    for arm in ["full_kv", "sw_512_base", "stage2_deltanet", "stage2_onn_asymep", "stage2_dlinoss"]:
        hits = 0
        for row, ids, l_f, l_s, H_n in s7b_cached:
            if arm == "full_kv":
                logits = l_f
            elif arm == "sw_512_base":
                logits = l_s
            else:
                delta = predict_delta(arm.replace("stage2_", ""), H_n, H_n[-1])
                logits, _ = forward_and_capture_tap(
                    model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks, inject_delta=delta
                )
            pred_open = logits[tok_open].item() > logits[tok_closed].item()
            hits += int(pred_open == (row["target"].strip() == "OPEN"))
        s7b_results[arm] = {"state_tracking_acc_pct": round(100.0 * hits / max(1, len(s7b_cached)), 2)}
        print(f"[S7b {arm:20s}] {s7b_results[arm]}")

    receipt = {
        "schema": "onn.p4.stage2_associative.v1",
        "model_id": args.model,
        "tap_layer": tap_layer,
        "D": D,
        "d_mem": args.d_mem,
        "epochs": args.epochs,
        "lr": args.lr,
        "seed": args.seed,
        "n_disjoint_train_prompts": n_tr,
        "n_disjoint_val_prompts": len(va_data),
        "train_dist_full_vs_sw_prob": {
            "full_kv": round(sum(syn_full_p) / max(1, len(syn_full_p)), 4),
            "sw_512": round(sum(syn_sw_p) / max(1, len(syn_sw_p)), 4),
        },
        "device": str(device),
        "elapsed_sec": round(time.time() - t0, 2),
        "stage2_training_stats": train_stats,
        "S3b_offtask_dormancy": s3b_report,
        "S5_semantic_episodic_evicted": s5_results,
        "S6_verbatim_needle_mqar": s6_results,
        "S7a_counterfactual_iia": s7a_results,
        "S7b_state_tracking": s7b_results,
        "online_lyapunov_stability_pure_asymep": {
            "max_observed_op_norm": round(max(onn_op_norms) if onn_op_norms else 0.0, 4),
            "lean_theorem21_bound": round(onn_lean_bound, 4),
            "bound_respected": (max(onn_op_norms) <= onn_lean_bound) if onn_op_norms else True,
        },
    }
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"Saved Stage-2 receipt to {out_path} in {receipt['elapsed_sec']}s")


if __name__ == "__main__":
    main()
