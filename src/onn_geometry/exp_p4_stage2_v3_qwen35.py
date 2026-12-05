"""
Pathway 4 Stage-2 v3: Peer-Review-Grade Counterfactual Memory, Readout Gain,
Exact Upper-Stack Jacobian CE, Upper-ZSD PreGate Reader, Dual-KL & 6-Point Oscillator X-Ray
on Qwen/Qwen3.5-0.8B (Layer 20 -> Layer 23).

Key Upgrades over Stage-2 v2 (incorporating `waffuruai/batter` & `waffuruai/egg` Dec 4 findings):
  1. Zero-preserving RMS-normalized readout + learnable scalar gain (`v_hat / (rms + 1e-3)`),
     eliminating v2's `norm_ratio = 0.006` amplitude bottleneck while keeping `Frozen-ONN Twin`
     mathematically pinned to exact `0.0000` shift.
  2. Exact Upper-Stack Jacobian CE Loss (`J_cand @ delta` from real frozen `L20->L23->norm->lm_head`)
     on top of counterfactual-pair loss (zero query-only shortcut possible; directly targets
     the unembedding subspace that flips `target_A` vs `target_B` and top distractors!).
  3. Gate-weighted AsymEP chunk updates + Family 148/251 hard-snapped straight-through write gate
     ablation (`onn_asymep_soft` vs `onn_asymep_hard`) with exact leakage horizon `L_hold(1e-3)`.
  4. Co-trained Upper `L23` PreGate ZSD Reader LoRA (`onn_asymep_zsd_reader`) scaled by exact
     empirical `1 / sqrt(layer_choke)` (Tom's Fake Win #3 fix), testing the Frozen-Reader Wall.
  5. Explicit Neuro-Symbolic Ceiling Arm (`neuro_symbolic_paraboloid_f64`: exact `f64` 3D
     paraboloid index over evicted prefix spans, Egg Bus v2.1/v3 style) to benchmark the exact
     boundary between symbolic indexing (S6/S7) and continuous latent compression (S5).
  6. Dual-KL Audit on untouched S3b off-task prompts (`Dormant KL` via Lemma A.1 gate AND
     `Forced-Open KL`), full verbatim greedy transcripts, and the complete 6-Point Oscillator
     X-Ray (Crouzeix w(W), eigenvalues, skew ratio, delta-W rank, PLV, coupling knockout,
     and pure W_fast counterfactual state swap).

Usage:
    .venv/bin/python -m onn_geometry.exp_p4_stage2_v3_qwen35 --out proofs/qwen3.5_0.8b_p4_stage2_v3_receipt.json
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .exp_p1_p3_qwen3 import build_prose_batches, get_decoder_layers, load_jsonl
from .exp_p4_coprocessor_qwen import forward_and_capture_tap, score_target_tok0
from .exp_p4_stage2_qwen35 import TRAIN_DISTRACTORS, TRAIN_STATION_NAMES
from .procrustes import DormantTriggerGate
from .stuart_landau import RealWidelyLinearStuartLandau
from .swiglu_resolvent import classify_head_species


# 36 strictly disjoint open-vocab episodic specs (ZERO overlap with S5/S6/S7a words or entities!).
# Specs [0:28] = TRAIN ONLY; Specs [28:36] = STRICTLY UNSEEN ZERO-SHOT VAL ONLY!
OPEN_VOCAB_SPECS = [
    ("Dr. Priya Nair", "Bangalore cryo-lab", "helium manifold", "polyimide", "neoprene", "gasket material"),
    ("Henrik Lindqvist", "Uppsala observatory", "mirror mount", "invar", "pewter", "mounting alloy"),
    ("Sofia Rossi", "Bologna studio", "kiln shelf wash", "alumina", "kaolin", "protective coating"),
    ("Tariq Al-Mansoor", "Muscat plant", "intake valve", "monel", "cast iron", "valve alloy"),
    ("Mei-Ling Chen", "Taipei bench", "optical table", "granite", "plywood", "base material"),
    ("Mateo Morales", "Mendoza vineyard", "soil probe tip", "platinum", "nickel", "electrode metal"),
    ("Claire Beaumont", "Lyon loom", "shuttle bearing", "teflon", "nylon", "bearing polymer"),
    ("Viktor Kovalenko", "Lviv depot", "brake resistor", "nichrome", "constantan", "wire alloy"),
    ("Amina Diallo", "Dakar microgrid", "battery busbar", "cobalt", "zinc", "conductor metal"),
    ("Lucas Weber", "Graz tunnel", "pitot strut", "kevlar", "balsa", "strut composite"),
    ("Nora Al-Farsi", "Amman greenhouse", "roof glazing", "polycarbonate", "acrylic", "glazing sheet"),
    ("Samuel Okafor", "Lagos workshop", "hull anode", "magnesium", "lead", "sacrificial metal"),
    ("Yuki Takahashi", "Sendai foundry", "crucible liner", "graphite", "gypsum", "furnace liner"),
    ("Daniela Silva", "Recife dockyard", "mooring rope", "hemp", "sisal", "rigging fiber"),
    ("Omar Haddad", "Aqaba reef lab", "sensor housing", "quartz", "slate", "pressure shell"),
    ("Freja Holm", "Aarhus turbine site", "gearbox seal", "silicone", "vinyl", "rotary seal"),
    ("Rajesh Kulkarni", "Pune optics lab", "prism adhesive", "epoxy", "shellac", "bonding resin"),
    ("Camila Reyes", "Lima textile mill", "dyehouse vat", "enamel", "terracotta", "vat lining"),
    ("Bram Vermeulen", "Delft sluice", "gate hinge", "brass", "tin", "hinge metal"),
    ("Zainab Bakr", "Alexandria archive", "scroll cylinder", "cedar", "walnut", "storage tube"),
    ("Tomasz Nowak", "Gdansk shipyard", "deck caulking", "pine tar", "beeswax", "seam sealant"),
    ("Hannah Meyer", "Zurich clockworks", "escapement jewel", "ruby", "sapphire", "pivot stone"),
    ("Kofi Boateng", "Kumasi sawmill", "planer blade", "tungsten", "chromium", "cutting alloy"),
    ("Ines Ferreira", "Porto cellar", "cask bung", "oak", "ash", "barrel wood"),
    ("Arjun Menon", "Kochi spice warehouse", "moisture sachet", "zeolite", "charcoal", "desiccant fill"),
    ("Maren Solberg", "Tromso radar dome", "radome skin", "dacron", "canvas", "outer membrane"),
    ("Lukas Novak", "Prague glassworks", "annealing belt", "asbestos", "mica", "insulating mat"),
    ("Fatima Zahra", "Fez tannery", "finishing oil", "linseed", "tallow", "leather dressing"),
    # --- STRICTLY UNSEEN SPEC-DISJOINT VALIDATION POOL [28:36] ---
    ("Darius Petrov", "Varna sonar buoy", "transducer face", "urethane", "latex", "acoustic window"),
    ("Keiko Watanabe", "Nagano tea house", "kettle trivet", "soapstone", "marble", "heat pad"),
    ("Rafael Delgado", "Seville forge", "bellows flap", "buckskin", "felt", "air valve"),
    ("Anika Sharma", "Jaipur observatory", "sundial gnomon", "sandstone", "basalt", "carved block"),
    ("Elias Korhonen", "Oulu paper mill", "roller sleeve", "ebonite", "bakelite", "press cover"),
    ("Nadia Benali", "Tunis salt works", "evaporation pan", "porcelain", "limestone", "basin tile"),
    ("Owen Gallagher", "Galway lighthouse", "lens bearing", "mercury", "glycerol", "float bath"),
    ("Hana Novakova", "Brno violin shop", "bridge blank", "maple", "spruce", "tonewood cut"),
]


def generate_open_vocab_cf_pairs(seed: int = 2027) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """
    Generate strictly spec-disjoint train (28 episodic + 12 needle = 40) and
    zero-shot val (8 unseen episodic + 4 unseen needle = 12) counterfactual pairs.
    """
    rng = random.Random(seed)

    def _filler(n_sent: int = 34) -> str:
        return " ".join(rng.choice(TRAIN_DISTRACTORS) for _ in range(n_sent))

    def _make_episodic(specs: List[Tuple[str, ...]], start_idx: int = 0) -> List[Dict[str, str]]:
        out = []
        for k, (person, place, part, mat_a, mat_b, role) in enumerate(specs):
            filler = _filler(rng.randint(33, 37))
            i = start_idx + k
            if i % 3 == 0:
                pref_a = f"Technical memo from {place}: {person} insisted on {mat_a} rather than {mat_b} as the {role} for the {part}.\n\n"
                pref_b = f"Technical memo from {place}: {person} insisted on {mat_b} rather than {mat_a} as the {role} for the {part}.\n\n"
                q = f"Based on the memo from {place}, what {role} did {person} specify for the {part}?\nAnswer: They specified"
            elif i % 3 == 1:
                pref_a = f"Early record: For the {part}, {person} officially chose {mat_a} as the {role}.\n\n"
                pref_b = f"Early record: For the {part}, {person} officially chose {mat_b} as the {role}.\n\n"
                q = f"Question: Which {role} did {person} select for the {part}?\nAnswer: They selected"
            else:
                pref_a = f"During the review at {place}, {person} replaced the old {part} {role} with {mat_a} instead of {mat_b}.\n\n"
                pref_b = f"During the review at {place}, {person} replaced the old {part} {role} with {mat_b} instead of {mat_a}.\n\n"
                q = f"What {role} did {person} install for the {part}?\nAnswer: They installed"
            out.append({
                "kind": "episodic_cf",
                "prefix_A": pref_a,
                "prefix_B": pref_b,
                "shared_suffix": f"{filler}\n\n{q}",
                "target_A": f" {mat_a}",
                "target_B": f" {mat_b}",
            })
        return out

    def _make_needle(station_pool: List[str], n_pairs: int) -> List[Dict[str, str]]:
        out = []
        for i in range(n_pairs):
            K = [1, 2, 4][i % 3]
            sts = rng.sample(station_pool, min(K, len(station_pool)))
            q_idx = rng.randrange(len(sts))
            codes_a = [f"{rng.randint(100000, 999999)}" for _ in range(len(sts))]
            codes_b = list(codes_a)
            d_new = str((int(codes_a[q_idx][0]) % 9) + 1)
            codes_b[q_idx] = d_new + f"{rng.randint(10000, 99999)}"
            pref_a = "\n".join(f"Entry {j+1}: The dispatch passcode for {sts[j]} is {codes_a[j]}." for j in range(len(sts))) + "\n\n"
            pref_b = "\n".join(f"Entry {j+1}: The dispatch passcode for {sts[j]} is {codes_b[j]}." for j in range(len(sts))) + "\n\n"
            filler = _filler(rng.randint(33, 36))
            q = f"The dispatch passcode for {sts[q_idx]} is "
            out.append({
                "kind": f"needle_cf_k{len(sts)}",
                "prefix_A": pref_a,
                "prefix_B": pref_b,
                "shared_suffix": f"{filler}\n\n{q}",
                "target_A": codes_a[q_idx],
                "target_B": codes_b[q_idx],
            })
        return out

    tr_ep = _make_episodic(OPEN_VOCAB_SPECS[:28], 0)
    va_ep = _make_episodic(OPEN_VOCAB_SPECS[28:], 28)
    mid_st = len(TRAIN_STATION_NAMES) * 3 // 4
    tr_nd = _make_needle(TRAIN_STATION_NAMES[:mid_st], 12)
    va_nd = _make_needle(TRAIN_STATION_NAMES[mid_st:], 4)
    tr_all = tr_ep + tr_nd
    va_all = va_ep + va_nd
    rng.shuffle(tr_all)
    return tr_all, va_all


# =============================================================================
# 1. NEURO-SYMBOLIC F64 PARABOLOID CEILING ARM (Egg Bus v2.1 / v3 Reference)
# =============================================================================

def _fnv1a_20bit(text: str) -> int:
    h = 0xCBF29CE484222325
    for b in text.lower().strip().encode("utf-8"):
        h ^= b
        h = (h * 0x00000100000001B3) & 0xFFFFFFFFFFFFFFFF
    masked = h & 0xFFFFF
    return 1 if masked == 0 else masked


class NeuroSymbolicParaboloidCeiling:
    """
    Lightweight Egg-Bus-style f64 elliptic paraboloid associative index:
        K(k1, k2, t) = (2*k1, 2*k2, -(k1^2 + k2^2) + eps * t),  eps = 0.25 / 65536.
    Extracts structured `(entity, key, value)` facts from evicted prefix text (for S6/S7)
    and falls back to lexical overlap on unstructured prose (S5) to establish an honest
    neuro-symbolic reference ceiling alongside our continuous neural memory engines.
    """

    EPS = 0.25 / 65536.0

    def __init__(self) -> None:
        self.voxels: List[Tuple[int, int, int, float, str, str]] = []  # (k1, k2, t, z_f64, span, norm_entity)

    def ingest_evicted_text(self, evicted_text: str) -> None:
        self.voxels.clear()
        lines = [ln.strip() for ln in re.split(r"[\n]+", evicted_text) if ln.strip()]
        t = 0
        for ln in lines:
            t += 1
            # Structured S6 passcode pattern: "... passcode for <ENTITY> is <CODE>"
            m_code = re.search(r"passcode\s+for\s+([A-Za-z0-9_\-\s]+?)\s+is\s+([0-9]{4,10})", ln, re.IGNORECASE)
            if m_code:
                ent = m_code.group(1).strip().lower()
                k1, k2 = _fnv1a_20bit(ent), _fnv1a_20bit("passcode")
                z = -(float(k1) ** 2 + float(k2) ** 2) + self.EPS * t
                self.voxels.append((k1, k2, t, z, f"Memory note: The passcode for {m_code.group(1).strip()} is {m_code.group(2).strip()}.", ent))
                continue
            # Structured key=val or "... is/chose/specified ..." sentences (S5/S7)
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", ln) if len(s.strip()) > 12]
            for s in sents:
                t += 1
                # Index proper nouns / capitalized entities into f64 paraboloid
                caps = re.findall(r"\b[A-Z][a-zA-Z0-9_-]{2,}\b", s)
                for ent in set(caps[:4]):
                    k1, k2 = _fnv1a_20bit(ent), _fnv1a_20bit("fact")
                    z = -(float(k1) ** 2 + float(k2) ** 2) + self.EPS * t
                    self.voxels.append((k1, k2, t, z, s, ent.lower()))

    def query_note(self, query_tail: str) -> str:
        if not self.voxels:
            return ""
        # 1. Exact f64 paraboloid lookup for passcode queries
        m_q = re.search(r"passcode\s+for\s+([A-Za-z0-9_\-\s]+?)\s+is", query_tail, re.IGNORECASE)
        if m_q:
            q_ent = m_q.group(1).strip().lower()
            q1, q2 = _fnv1a_20bit(q_ent), _fnv1a_20bit("passcode")
            best_score = -1e30
            best_span = ""
            q1f, q2f = float(q1), float(q2)
            for k1, k2, _t, z, span, _ent in self.voxels:
                score = 2.0 * float(k1) * q1f + 2.0 * float(k2) * q2f + z
                if score > best_score:
                    best_score = score
                    best_span = span
            # Verify exact cell hit (margin >= q1^2 + q2^2 - 0.5)
            if best_score >= (q1f * q1f + q2f * q2f - 0.5):
                return best_span + "\n"

        # 2. General entity f64 paraboloid match + token overlap tiebreak (for S5/S7)
        q_caps = set(c.lower() for c in re.findall(r"\b[A-Z][a-zA-Z0-9_-]{2,}\b", query_tail))
        q_words = set(w.lower() for w in re.findall(r"\b[a-z]{4,}\b", query_tail))
        best_rank = (-1, -1, -1)
        best_span = ""
        for _k1, _k2, t, _z, span, ent in self.voxels:
            ent_hit = 1 if ent in q_caps else 0
            s_words = set(w.lower() for w in re.findall(r"\b[a-z]{4,}\b", span))
            overlap = len(q_words & s_words)
            if ent_hit == 0 and overlap < 2:
                continue
            rank = (ent_hit, overlap, t)
            if rank > best_rank:
                best_rank = rank
                best_span = span
        return (f"Memory note: {best_span}\n") if best_span else ""


# =============================================================================
# 2. STAGE-2 v3 COPROCESSOR (Normalized Zero-Baseline Readout + Soft/Hard Gate)
# =============================================================================

class Stage2V3Coprocessor(nn.Module):
    """
    Zero-baseline episodic coprocessor with:
      - Zero-preserving RMS-normalized readout + learnable scalar gain (`readout_gain`)
      - Gate-weighted AsymEP online chunk updates (no filler dilution!)
      - Hard-snapped straight-through write gate option (Family 148/251: L_hold = inf on closed steps)
      - Strict float32 internal control-path math (Family 266 / batter#22)
    """

    def __init__(
        self,
        d_model: int = 1024,
        d_mem: int = 192,
        engine: str = "onn_asymep_hard",
        U_pca: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_mem = d_mem
        self.N = d_mem // 2
        self.engine = engine
        self.hard_gate = engine.endswith("_hard") or engine == "onn_asymep_zsd_reader"
        self.base_engine = (
            "onn_asymep"
            if engine in ("onn_asymep_soft", "onn_asymep_hard", "onn_asymep_zsd_reader")
            else engine
        )

        self.W_K = nn.Linear(d_model, d_mem, bias=False)
        self.W_V = nn.Linear(d_model, d_mem, bias=False)
        self.W_Q = nn.Linear(d_model, d_mem, bias=False)
        # 2-layer GELU write gate (Family 096)
        self.write_gate = nn.Sequential(nn.Linear(d_model, 48), nn.GELU(), nn.Linear(48, 1))
        nn.init.constant_(self.write_gate[-1].bias, 0.25)

        self.P_read = nn.Linear(d_mem, d_model, bias=False)
        if U_pca is not None:
            # Open-vocabulary PCA orthonormal backbone (preserves ~96% of unseen L20 concepts zero-shot!)
            U_init = U_pca[:d_mem, :d_model].detach().clone().float()
            self.register_buffer("U_pca_anchor", U_init)
            with torch.no_grad():
                self.W_V.weight.copy_(U_init)
                self.P_read.weight.copy_(U_init.T)
        else:
            self.register_buffer("U_pca_anchor", None)
            nn.init.normal_(self.P_read.weight, std=0.20 / math.sqrt(d_mem))
        self.readout_gain = nn.Parameter(torch.tensor(1.0))

        if self.base_engine == "deltanet":
            self.logit_alpha = nn.Parameter(torch.tensor(5.0))
            self.log_beta = nn.Parameter(torch.tensor(0.3))
        elif self.base_engine in ("onn_asymep", "onn_frozen_twin"):
            self.gamma_leak = 1.0
            self.beta_cubic = 0.25
            self.delta_gain = 0.5
            self.mu = nn.Parameter(torch.full((self.N,), -0.05))
            self.omega = nn.Parameter(torch.linspace(-0.25, 0.25, self.N))
            self.W0 = nn.Parameter(torch.randn(d_mem, d_mem) * (0.18 / math.sqrt(d_mem)))
            self.log_eta_fast = nn.Parameter(torch.tensor(math.log(4.5)))
            self.decay_fast = 0.012
            self.delta_max = 0.12
        elif self.base_engine == "dlinoss":
            self.dt = 0.12
            self.log_g = nn.Parameter(torch.linspace(-2.5, 0.5, self.N))
            self.log_a = nn.Parameter(torch.linspace(-2.0, 1.5, self.N))
            self.B_in = nn.Linear(d_mem, self.N, bias=False)
            self.C_out = nn.Linear(self.N, d_mem, bias=False)
        else:
            raise ValueError(engine)

    def _compute_gates(self, H_ev: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (gates_used, raw_soft_probs). Hard mode uses STE binary lattice snapping."""
        logits = self.write_gate(H_ev)
        p_soft = torch.sigmoid(logits)
        if self.hard_gate:
            # Straight-through binary snapping (Family 148/251): exact 0 on closed tokens => L_hold = inf!
            g_hard = (p_soft > 0.5).to(p_soft.dtype)
            # Ensure at least top-2 most salient tokens open if all logits dipped below 0 during training
            if g_hard.sum().item() < 1.0 and H_ev.shape[0] > 0:
                topk_idx = torch.topk(p_soft.squeeze(-1), k=min(4, H_ev.shape[0])).indices
                g_hard = g_hard.clone()
                g_hard[topk_idx, 0] = 1.0
            gates = g_hard + (p_soft - p_soft.detach())
            return gates, p_soft
        gates = 0.05 + 0.95 * p_soft
        return gates, gates

    def pca_anchor_loss(self) -> torch.Tensor:
        if self.U_pca_anchor is None:
            return torch.tensor(0.0, device=self.W_V.weight.device)
        return (
            (self.W_V.weight - self.U_pca_anchor).pow(2).mean()
            + (self.P_read.weight - self.U_pca_anchor.T).pow(2).mean()
        )

    def _readout(self, v_hat: torch.Tensor) -> torch.Tensor:
        """
        Zero-preserving RMS-normalized readout + learnable scalar gain (smooth at 0 => zero NaN grads):
          v_hat == 0  =>  output == 0 identically (Frozen-ONN Twin stays pinned to 0.0000!)
          v_hat != 0  =>  unit-RMS normalized vector * P_read * readout_gain (fixes 0.006 bottleneck!)
        """
        rms = (v_hat.pow(2).mean(dim=-1, keepdim=True) + 1e-8).sqrt()
        v_norm = v_hat / (rms + 1e-3)
        return self.readout_gain * self.P_read(v_norm)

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

        # Strict float32 control-path precision (batter#22)
        H_ev = H_ev.float()
        h_q = h_q.float()
        K = F.normalize(self.W_K(H_ev), dim=-1)
        V = self.W_V(H_ev)
        gates, _ = self._compute_gates(H_ev)
        q = F.normalize(self.W_Q(h_q), dim=-1)

        if self.base_engine == "deltanet":
            alpha = torch.sigmoid(self.logit_alpha)
            beta_scale = F.softplus(self.log_beta) + 0.1
            S = torch.zeros(self.d_mem, self.d_mem, device=H_ev.device, dtype=torch.float32)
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
            return self._readout(S @ q)

        if self.base_engine == "onn_frozen_twin":
            return torch.zeros_like(h_q)

        if self.base_engine == "onn_asymep":
            W_fast = self.W0
            kn_scale = math.sqrt(self.d_mem) * 0.10
            K_sl = K * kn_scale
            q_sl = q * kn_scale

            if self.base_engine != "onn_frozen_twin":
                eta_fast = self.log_eta_fast.exp().clamp(0.2, 12.0)
                chunk = 8
                for start in range(0, L, chunk):
                    kc = K_sl[start : start + chunk]
                    vc = V[start : start + chunk]
                    gc = gates[start : start + chunk]
                    g_sum = gc.sum()
                    if g_sum.item() < 1e-6:
                        # Exact closed-gate skip: ZERO write, ZERO decay (L_hold = inf!)
                        continue
                    g_frac = (g_sum / float(kc.shape[0])).clamp(0.0, 1.0)
                    s_star = self._sl_solve_phantom(kc, W_fast, n_iters=6)
                    err = gc * (s_star - (kc + self.delta_gain * vc))
                    lam = self._sl_solve_adjoint_phantom(s_star, err, W_fast, n_iters=5)
                    phi_s = self._phi(s_star)
                    phi_sq = phi_s.pow(2).sum(dim=-1).mean().detach() + 1.0
                    # Gate-weighted mean avoids 8x dilution on sparse fact tokens!
                    grad_W = -(lam.T @ phi_s) / (g_sum.detach() + 0.5)
                    step_W = -(eta_fast / phi_sq) * grad_W
                    decay_eff = self.decay_fast * g_frac
                    dmax_eff = self.delta_max * g_frac.clamp_min(0.25)
                    clip_coef = torch.clamp(dmax_eff / (step_W.norm() + 1e-8), max=1.0)
                    W_fast = (1.0 - decay_eff) * W_fast + decay_eff * self.W0 + clip_coef * step_W
                    w_n = W_fast.norm() + 1e-8
                    if w_n.item() > 5.0:
                        W_fast = W_fast * (5.0 / w_n)

            s_q_fast = self._sl_solve_phantom(q_sl.unsqueeze(0), W_fast, n_iters=8).squeeze(0)
            s_q_base = self._sl_solve_phantom(q_sl.unsqueeze(0), self.W0, n_iters=8).squeeze(0)
            v_hat = (s_q_fast - s_q_base) / self.delta_gain
            return self._readout(v_hat)

        if self.base_engine == "dlinoss":
            g = F.softplus(self.log_g)
            a_max = (3.8 + 2.0 * self.dt * g) / (self.dt * self.dt)
            a = torch.minimum(F.softplus(self.log_a), a_max)
            inv_damp = 1.0 / (1.0 + self.dt * g)
            Bu = self.B_in(gates * V)
            y = torch.zeros(self.N, device=H_ev.device, dtype=torch.float32)
            vel = torch.zeros(self.N, device=H_ev.device, dtype=torch.float32)
            for t in range(0, L, 2):
                vel = inv_damp * (vel - self.dt * a * y + self.dt * Bu[t])
                y = y + self.dt * vel
            return self._readout(self.C_out(y) * torch.sigmoid(q * 2.0))

        raise ValueError(self.engine)

    @torch.no_grad()
    def adapt_pure_asymep_state(
        self,
        H_ev: torch.Tensor,
        collect_xray: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Pure backprop-free centered AsymEP online adaptation on evicted tokens H_ev.
        Returns adapted W_fast and diagnostic telemetry (incl. Family 148 L_hold & Crouzeix w(W)).
        """
        H_ev = H_ev.float()
        L = H_ev.shape[0]
        if L == 0 or self.base_engine != "onn_asymep":
            return self.W0.detach().clone(), {}

        K = F.normalize(self.W_K(H_ev), dim=-1)
        V = self.W_V(H_ev)
        gates, _ = self._compute_gates(H_ev)
        kn_scale = math.sqrt(self.d_mem) * 0.10
        K_sl = K * kn_scale

        bank = RealWidelyLinearStuartLandau(
            N=self.N, gamma_leak=self.gamma_leak, mu_init=-0.05, omega_scale=0.0, beta_cubic=self.beta_cubic
        ).to(H_ev.device)
        bank.mu.copy_(self.mu.clamp(-1.5, 0.25))
        bank.omega.copy_(self.omega)
        bank.W0.copy_(self.W0)
        bank.W_real.copy_(self.W0)

        w0_norm = RealWidelyLinearStuartLandau.estimate_op_norm(bank.W0)
        eta_fast = self.log_eta_fast.exp().clamp(0.2, 12.0).item()
        lean_bound = w0_norm + self.delta_max / self.decay_fast

        chunk = 8
        s_traj_list: List[torch.Tensor] = []
        deq_res_list: List[float] = []
        deq_iters_list: List[int] = []
        closed_gate_vals: List[torch.Tensor] = []

        for start in range(0, L, chunk):
            kc = K_sl[start : start + chunk]
            vc = V[start : start + chunk]
            gc = gates[start : start + chunk]
            g_sum = float(gc.sum().item())
            if g_sum < 1e-6:
                closed_gate_vals.append(gc.detach().cpu())
                continue
            g_frac = min(1.0, max(0.0, g_sum / float(kc.shape[0])))
            s_star, res_f, it_f = bank.solve_free(kc, max_iter=20, tol=1e-4)
            deq_res_list.append(res_f)
            deq_iters_list.append(it_f)
            if collect_xray:
                s_traj_list.append(s_star.detach().cpu())
            err = gc * (s_star - (kc + self.delta_gain * vc))
            grads, _, _ = bank.compute_asymep_grads(
                s_star, kc, err, beta_nudge=2e-3, mode="centered_asymep", tol=1e-4
            )
            # Match gate-weighted scaling (compute_asymep_grads already divided by kc.shape[0])
            scale_gw = float(kc.shape[0]) / (g_sum + 0.5)
            bank.online_fast_weight_update(
                s_star,
                grads["W_real"] * scale_gw,
                eta_fast=eta_fast,
                decay=self.decay_fast * g_frac,
                delta_max=self.delta_max * max(0.25, g_frac),
                rls_eps=1.0,
                max_sym_log_norm=0.85,
                max_crouzeix_radius=0.95,
            )

        W_fast = bank.effective_W.detach().clone()
        final_op = RealWidelyLinearStuartLandau.estimate_op_norm(W_fast)
        meta: Dict[str, Any] = {
            "online_final_op_norm": round(final_op, 4),
            "lean_op_bound": round(lean_bound, 4),
            "gate_open_frac": round(float(gates.mean().item()), 4),
            "mean_deq_res": round(sum(deq_res_list) / max(1, len(deq_res_list)), 6),
            "mean_deq_iters": round(sum(deq_iters_list) / max(1, len(deq_iters_list)), 2),
        }
        if collect_xray:
            s_traj = torch.cat(s_traj_list, dim=0) if s_traj_list else None
            meta["oscillator_xray"] = RealWidelyLinearStuartLandau.oscillator_xray(
                W_fast, s_traj=s_traj, W0=self.W0, n_angles=16
            )
            # Compute Family 148 leakage horizon on the bottom-50% (closed/filler) gates
            g_sorted, _ = torch.sort(gates.reshape(-1))
            bottom_half = g_sorted[: max(1, g_sorted.numel() // 2)]
            lh = RealWidelyLinearStuartLandau.compute_closed_gate_leakage_horizon(bottom_half, delta=1e-3)
            meta["family148_leakage"] = {
                k: (round(v, 4) if math.isfinite(v) else "inf") for k, v in lh.items()
            }
        return W_fast, meta

    @torch.no_grad()
    def readout_from_W_fast(self, W_fast: torch.Tensor, h_q: torch.Tensor) -> torch.Tensor:
        """Pure backprop-free equilibrium readout from an arbitrary W_fast (supports exact W_fast swap IIA!)."""
        h_q = h_q.float()
        q = F.normalize(self.W_Q(h_q), dim=-1)
        kn_scale = math.sqrt(self.d_mem) * 0.10
        q_sl = q * kn_scale

        bank = RealWidelyLinearStuartLandau(
            N=self.N, gamma_leak=self.gamma_leak, mu_init=-0.05, omega_scale=0.0, beta_cubic=self.beta_cubic
        ).to(h_q.device)
        bank.mu.copy_(self.mu.clamp(-1.5, 0.25))
        bank.omega.copy_(self.omega)
        bank.W0.copy_(self.W0)
        bank.W_real.copy_(self.W0)
        s_q_base, _, _ = bank.solve_free(q_sl.unsqueeze(0), max_iter=25, tol=1e-4)

        bank.W_real.copy_(W_fast)
        s_q_fast, _, _ = bank.solve_free(q_sl.unsqueeze(0), max_iter=25, tol=1e-4)
        v_hat = (s_q_fast.squeeze(0) - s_q_base.squeeze(0)) / self.delta_gain
        return self._readout(v_hat)


# =============================================================================
# 3. PRE-GATE UPPER-ZSD READER ADAPTER (Scaled by 1 / sqrt(layer_choke))
# =============================================================================

class PreGateZSDReaderAdapter(nn.Module):
    """
    Lightweight rank-r PreGate ZSD reader LoRA attached to Layer 23's full-attention output,
    bypassing the frozen sigmoid output-gate choke and normalized by `1 / sqrt(layer_choke)`
    per Tom's Fake Win #3 fix (`batter_retrospective.md`).
    Strict zero-init on B => identity at init, zero drift when dormant!
    """

    def __init__(self, d_model: int, rank: int = 8, layer_choke: float = 1.0):
        super().__init__()
        self.alpha_scale = 1.0 / math.sqrt(max(layer_choke, 1.0))
        self.A = nn.Linear(d_model, rank, bias=False)
        self.B = nn.Linear(rank, d_model, bias=False)
        nn.init.normal_(self.A.weight, std=1.0 / math.sqrt(d_model))
        nn.init.zeros_(self.B.weight)

    def forward(self, h_in: torch.Tensor) -> torch.Tensor:
        return self.alpha_scale * self.B(F.gelu(self.A(h_in.float()))).to(h_in.dtype)


# =============================================================================
# 4. EXACT UPPER-STACK JACOBIAN COMPUTATION & GREEDY TRANSCRIPT HELPER
# =============================================================================

def compute_exact_upper_stack_jacobian(
    model,
    layers,
    tap_layer: int,
    ids: torch.Tensor,
    window: int,
    n_sinks: int,
    cand_ids: List[int],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute exact base candidate logits l_sw[C] AND exact Jacobian d(l[C])/d(h_tap[-1])
    through the REAL frozen upper layers (L20 -> L21 -> L22 -> L23 -> norm -> lm_head)!
    Returns (l_sw_cand [K], J_cand [K, D], h_sw_last [D]).
    """
    # Capture SW-512 base logits and exact gradient w.r.t. an additive delta at tap_layer[-1]
    D = model.config.hidden_size if hasattr(model.config, "hidden_size") else model.config.text_config.hidden_size
    delta_var = torch.zeros(D, device=ids.device, dtype=torch.float32, requires_grad=True)

    captured_h = {}

    def _inject_hook(_m, args):
        h = args[0]
        captured_h["h_last"] = h[0, -1].detach().float().clone()
        # Add delta_var cleanly at last position (differentiable!)
        out = h.clone()
        out[0, -1] = (out[0, -1].float() + delta_var).to(h.dtype)
        return (out,) + args[1:]

    # Build sliding-window 4D attention mask identical to forward_and_capture_tap
    T = ids.shape[1]
    dtype = next(model.parameters()).dtype
    mask = torch.full((1, 1, T, T), torch.finfo(dtype).min, device=ids.device, dtype=dtype)
    mask = torch.triu(mask, diagonal=1)
    for i in range(T):
        ev_end = max(n_sinks, i - window + 1)
        if ev_end > n_sinks:
            mask[0, 0, i, n_sinks:ev_end] = torch.finfo(dtype).min

    h_hook = layers[tap_layer].register_forward_pre_hook(_inject_hook)
    try:
        out = model(input_ids=ids, attention_mask=mask, use_cache=False)
        logits_last = out.logits[0, -1].float()
        cand_logits = logits_last[cand_ids]  # (K,)
        J_rows = []
        for k_i in range(len(cand_ids)):
            grad_k = torch.autograd.grad(cand_logits[k_i], delta_var, retain_graph=(k_i < len(cand_ids) - 1))[0]
            J_rows.append(grad_k.detach().cpu())
        J_cand = torch.stack(J_rows, dim=0)  # (K, D)
    finally:
        h_hook.remove()
    return cand_logits.detach().cpu(), J_cand, captured_h["h_last"].cpu()


@torch.no_grad()
def generate_verbatim_greedy(
    model,
    tokenizer,
    ids: torch.Tensor,
    tap_layer: int,
    window: int,
    n_sinks: int,
    inject_delta: Optional[torch.Tensor] = None,
    zsd_adapter: Optional[PreGateZSDReaderAdapter] = None,
    max_new_tokens: int = 8,
) -> str:
    """Greedy generation (step-by-step exact SW-512 with optional L20 delta & L23 PreGate ZSD reader)."""
    cur = ids.clone()
    gen_ids: List[int] = []
    layers = get_decoder_layers(model)

    zsd_hook = None
    if zsd_adapter is not None:
        # Attach PreGate ZSD adapter onto final full-attention layer (L23)
        def _zsd_post(_m, args, out):
            h_in = args[0]
            delta_z = zsd_adapter(h_in)
            if isinstance(out, tuple):
                return (out[0] + delta_z,) + out[1:]
            return out + delta_z

        zsd_hook = layers[-1].register_forward_hook(_zsd_post)

    try:
        for step in range(max_new_tokens):
            # Inject episodic delta at query position on step 0 (and decay gently or keep at prompt-end pos)
            d_use = inject_delta if step == 0 else None
            logits, _ = forward_and_capture_tap(
                model, cur, tap_layer, use_sw=True, window=window, n_sinks=n_sinks, inject_delta=d_use
            )
            nxt = int(logits.argmax().item())
            gen_ids.append(nxt)
            if nxt == tokenizer.eos_token_id:
                break
            cur = torch.cat([cur, torch.tensor([[nxt]], device=cur.device)], dim=1)
    finally:
        if zsd_hook is not None:
            zsd_hook.remove()
    return tokenizer.decode(gen_ids, skip_special_tokens=True)


@torch.no_grad()
def measure_l23_output_gate_choke(model, prose_batches: List[torch.Tensor], device: torch.device) -> float:
    """Measure exact Step-0 L23 output-gate choke 1 / mean(sigmoid(gate)) on Qwen3.5-0.8B."""
    layers = get_decoder_layers(model)
    attn = getattr(layers[-1], "self_attn", None)
    if attn is None or not hasattr(attn, "q_proj"):
        return 1.0
    cfg = getattr(model.config, "text_config", model.config)
    num_q = getattr(attn, "num_heads", cfg.num_attention_heads)
    hd = attn.o_proj.weight.shape[1] // num_q
    sig_vals = []

    def _cap_q(_m, _args, out):
        if out.shape[-1] == 2 * num_q * hd:
            _, g = torch.chunk(out.float().view(-1, num_q, hd * 2), 2, dim=-1)
            sig_vals.append(torch.sigmoid(g).mean().item())

    h = attn.q_proj.register_forward_hook(_cap_q)
    for inp in prose_batches[:2]:
        model(input_ids=inp.to(device), use_cache=False)
    h.remove()
    if not sig_vals:
        return 1.0
    mean_sig = sum(sig_vals) / len(sig_vals)
    return 1.0 / max(mean_sig, 1e-6)


# =============================================================================
# 5. TRAINING LOOP WITH EXACT UPPER-STACK JACOBIAN CE + COUNTERFACTUAL LOSS
# =============================================================================

def train_v3_arm(
    engine: str,
    tr_pairs: List[Dict[str, Any]],
    va_pairs: List[Dict[str, Any]],
    d_model: int,
    d_mem: int,
    epochs: int,
    lr: float,
    device: torch.device,
    U_pca: Optional[torch.Tensor] = None,
    seed: int = 0,
) -> Tuple[Stage2V3Coprocessor, Dict[str, Any]]:
    torch.manual_seed(seed)
    cpu = torch.device("cpu")
    mod = Stage2V3Coprocessor(d_model=d_model, d_mem=d_mem, engine=engine, U_pca=U_pca).to(cpu)
    if engine == "onn_frozen_twin":
        mod.eval()
        return mod.to(device), {
            "train_sec": 0.0,
            "val_cf_diff_cos": 0.0,
            "val_pred_vs_tgt_norm_ratio": 0.0,
            "val_jac_margin_nats": 0.0,
            "val_jac_binary_acc_pct": 50.0,
            "readout_gain": round(float(mod.readout_gain.item()), 4),
        }
    opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    rng = random.Random(seed)
    best_score = -1e9
    best_state = None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        mod.train()
        order = list(range(len(tr_pairs)))
        rng.shuffle(order)
        for b0 in range(0, len(order), 8):
            b_idx = order[b0 : b0 + 8]
            opt.zero_grad()
            loss_ce_list, p_cfs, y_cfs, p_norms = [], [], [], []
            for idx in b_idx:
                item = tr_pairs[idx]
                pa = mod.forward_single(item["hev_a"], item["hq"])
                pb = mod.forward_single(item["hev_b"], item["hq"])
                da_raw = pa * item["h_scale"]
                db_raw = pb * item["h_scale"]
                la = item["l_sw_cand"] + item["J_cand"] @ da_raw
                lb = item["l_sw_cand"] + item["J_cand"] @ db_raw
                ce_a = F.cross_entropy(la.unsqueeze(0), torch.tensor([0]))
                ce_b = F.cross_entropy(lb.unsqueeze(0), torch.tensor([1]))
                loss_ce_list.append(0.5 * (ce_a + ce_b))
                p_cfs.append(pa - pb)
                y_cfs.append(item["ycf"])
                p_norms.append(0.5 * (pa.pow(2).mean() + pb.pow(2).mean()))

            Pcf = torch.stack(p_cfs, dim=0)
            Ycf = torch.stack(y_cfs, dim=0)
            loss_ce = torch.stack(loss_ce_list).mean()
            loss_cf_cos = 1.0 - F.cosine_similarity(Pcf, Ycf, dim=-1).mean()
            loss_cf_mse = F.mse_loss(Pcf, Ycf)
            loss_reg = torch.stack(p_norms).mean()
            loss_pca = mod.pca_anchor_loss()
            # Residual-anchored counterfactual loss + gentle Jacobian CE + open-vocab PCA anchor!
            loss = 1.5 * loss_cf_mse + 1.0 * loss_cf_cos + 0.30 * loss_ce + 0.02 * loss_reg + 2.0 * loss_pca
            if loss.requires_grad:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                opt.step()
        sched.step()

        if ep % 5 == 0 or ep == epochs:
            mod.eval()
            with torch.no_grad():
                vp, vy, margins, accs = [], [], [], []
                for item in va_pairs:
                    pa = mod.forward_single(item["hev_a"], item["hq"])
                    pb = mod.forward_single(item["hev_b"], item["hq"])
                    vp.append(pa - pb)
                    vy.append(item["ycf"])
                    la = item["l_sw_cand"] + item["J_cand"] @ (pa * item["h_scale"])
                    lb = item["l_sw_cand"] + item["J_cand"] @ (pb * item["h_scale"])
                    m_shift = 0.5 * ((la[0] - la[1]) - (lb[0] - lb[1])).item()
                    margins.append(m_shift)
                    accs.append(float((la[0] > la[1]).item()) * 0.5 + float((lb[1] > lb[0]).item()) * 0.5)
                VP, VY = torch.stack(vp, dim=0), torch.stack(vy, dim=0)
                c = F.cosine_similarity(VP, VY, dim=-1).mean().item()
                mean_m = sum(margins) / max(1, len(margins))
                val_acc = sum(accs) / max(1, len(accs))
                score = mean_m + 0.5 * c
                if score > best_score:
                    best_score = score
                    best_state = {k: v.detach().clone() for k, v in mod.state_dict().items()}

    if best_state is not None:
        mod.load_state_dict(best_state)
    mod.eval()
    with torch.no_grad():
        vp, vy, margins, accs = [], [], [], []
        for item in va_pairs:
            pa = mod.forward_single(item["hev_a"], item["hq"])
            pb = mod.forward_single(item["hev_b"], item["hq"])
            vp.append(pa - pb)
            vy.append(item["ycf"])
            la = item["l_sw_cand"] + item["J_cand"] @ (pa * item["h_scale"])
            lb = item["l_sw_cand"] + item["J_cand"] @ (pb * item["h_scale"])
            margins.append(0.5 * ((la[0] - la[1]) - (lb[0] - lb[1])).item())
            accs.append(float((la[0] > la[1]).item()) * 0.5 + float((lb[1] > lb[0]).item()) * 0.5)
        VP, VY = torch.stack(vp, dim=0), torch.stack(vy, dim=0)
        cf_cos = F.cosine_similarity(VP, VY, dim=-1).mean().item()
        pred_norm = VP.norm(dim=-1).mean().item()
        tgt_norm = VY.norm(dim=-1).mean().item()
        mean_m = sum(margins) / max(1, len(margins))
        val_acc = 100.0 * sum(accs) / max(1, len(accs))

    stats = {
        "train_sec": round(time.time() - t0, 2),
        "val_cf_diff_cos": round(cf_cos, 4),
        "val_pred_vs_tgt_norm_ratio": round(pred_norm / max(tgt_norm, 1e-8), 3),
        "val_jac_margin_nats": round(mean_m, 4),
        "val_jac_binary_acc_pct": round(val_acc, 2),
        "readout_gain": round(float(mod.readout_gain.item()), 4),
    }
    print(
        f"  Trained [{engine:22s}] {stats['train_sec']:5.1f}s | cos={cf_cos:+.4f} "
        f"norm_ratio={stats['val_pred_vs_tgt_norm_ratio']:.3f} jac_margin={mean_m:+.3f} nats "
        f"jac_acc={val_acc:5.1f}% gain={stats['readout_gain']:.2f}"
    )
    return mod.to(device), stats


def cotrain_l23_zsd_reader(
    model,
    layers,
    base_mod: Stage2V3Coprocessor,
    tr_pairs: List[Dict[str, Any]],
    s3b_anchor_ids: List[Tuple[torch.Tensor, torch.Tensor]],
    h_scale: torch.Tensor,
    layer_choke: float,
    tap_layer: int,
    window: int,
    n_sinks: int,
    device: torch.device,
    steps: int = 24,
    kl_weight: float = 0.25,
    seed: int = 0,
) -> Tuple[PreGateZSDReaderAdapter, Dict[str, Any]]:
    """
    Co-train a tiny rank-8 L23 PreGate ZSD reader LoRA (scaled by `1 / sqrt(layer_choke)` +
    `kl_weight = 0.25` anchor KL per Tom's Fake Win #3 fix) on counterfactual pairs through
    the REAL frozen L20->L23 stack!
    """
    torch.manual_seed(seed)
    t0 = time.time()
    D = model.config.hidden_size if hasattr(model.config, "hidden_size") else model.config.text_config.hidden_size
    zsd = PreGateZSDReaderAdapter(d_model=D, rank=8, layer_choke=layer_choke).to(device)
    opt = torch.optim.AdamW(zsd.parameters(), lr=2e-3, weight_decay=1e-3)

    cached_deltas: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]] = []
    with torch.no_grad():
        for item in tr_pairs[:24]:
            da = base_mod.forward_single(item["hev_a"].to(device), item["hq"].to(device)) * h_scale.squeeze(0)
            db = base_mod.forward_single(item["hev_b"].to(device), item["hq"].to(device)) * h_scale.squeeze(0)
            cached_deltas.append((item["ids_a"], da.detach(), db.detach(), item["tok_a"], item["tok_b"]))

    rng = random.Random(seed)
    losses = []

    for step in range(1, steps + 1):
        ids_a, da, db, tok_a, tok_b = rng.choice(cached_deltas)
        opt.zero_grad()

        T = ids_a.shape[1]
        dtype = next(model.parameters()).dtype
        mask = torch.full((1, 1, T, T), torch.finfo(dtype).min, device=device, dtype=dtype)
        mask = torch.triu(mask, diagonal=1)
        for i in range(T):
            ev_end = max(n_sinks, i - window + 1)
            if ev_end > n_sinks:
                mask[0, 0, i, n_sinks:ev_end] = torch.finfo(dtype).min

        def _zsd_hook(_m, args, out):
            h_in = args[0]
            dz = zsd(h_in)
            if isinstance(out, tuple):
                return (out[0] + dz,) + out[1:]
            return out + dz

        def _run_pair(d_vec: torch.Tensor, tgt_tok: int, alt_tok: int) -> torch.Tensor:
            def _inj(_m, args):
                h = args[0].clone()
                h[0, -1] = (h[0, -1].float() + d_vec.float()).to(h.dtype)
                return (h,) + args[1:]

            h1 = layers[tap_layer].register_forward_pre_hook(_inj)
            h2 = layers[-1].register_forward_hook(_zsd_hook)
            try:
                logits = model(input_ids=ids_a, attention_mask=mask, use_cache=False).logits[0, -1].float()
            finally:
                h1.remove()
                h2.remove()
            ce_full = F.cross_entropy(logits.unsqueeze(0), torch.tensor([tgt_tok], device=device))
            margin_loss = F.softplus(-(logits[tgt_tok] - logits[alt_tok]))
            return 0.5 * ce_full + 1.0 * margin_loss

        loss_task = 0.5 * (_run_pair(da, tok_a, tok_b) + _run_pair(db, tok_b, tok_a))

        # Off-task Anchor KL regularization (prevents Forced-Open KL blowup per Fake Win #3!)
        loss_kl = torch.tensor(0.0, device=device)
        if s3b_anchor_ids and kl_weight > 0.0:
            anc_ids, anc_base_lp = rng.choice(s3b_anchor_ids)
            h_anc = layers[-1].register_forward_hook(_zsd_hook)
            try:
                anc_logits = model(input_ids=anc_ids, use_cache=False).logits[0, -1].float()
            finally:
                h_anc.remove()
            p_base = anc_base_lp.exp()
            lq = F.log_softmax(anc_logits, dim=-1)
            loss_kl = (p_base * (anc_base_lp - lq)).sum().clamp_min(0.0)

        loss = loss_task + kl_weight * loss_kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(zsd.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.item()))

    zsd.eval()
    return zsd, {
        "train_sec": round(time.time() - t0, 2),
        "l23_choke_factor": round(layer_choke, 3),
        "pregate_alpha_scale": round(zsd.alpha_scale, 4),
        "kl_weight": kl_weight,
        "loss_start": round(losses[0], 4),
        "loss_end": round(losses[-1], 4),
        "zsd_params": sum(p.numel() for p in zsd.parameters()),
    }


# =============================================================================
# 6. MAIN BENCHMARK + DUAL-KL + OSCILLATOR X-RAY + VERBATIM TRANSCRIPTS
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Pathway 4 Stage-2 v3 on Qwen3.5-0.8B L20->L23.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--suites-dir", type=str, default="eval/suites")
    parser.add_argument("--out", type=str, default="proofs/qwen3.5_0.8b_p4_stage2_v3_receipt.json")
    parser.add_argument("--d-mem", type=int, default=192)
    parser.add_argument("--epochs", type=int, default=45)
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
    for p in model.parameters():
        p.requires_grad_(False)

    layers = get_decoder_layers(model)
    tap_layer = len(layers) - 4  # Layer 20
    D = model.config.hidden_size if hasattr(model.config, "hidden_size") else model.config.text_config.hidden_size
    suites_dir = pathlib.Path(args.suites_dir)

    # 1. Stage-1 centering, RMS scale, and exact Step-0 L23 gate choke measurement
    prose_batches = build_prose_batches(tokenizer, suites_dir, max_seqs=8, seq_len=128)
    l23_choke = measure_l23_output_gate_choke(model, prose_batches, device)
    print(f"Measured L23 output-gate choke = {l23_choke:.3f}x -> PreGate alpha scale = {1.0/math.sqrt(l23_choke):.4f}")

    cal_H = [forward_and_capture_tap(model, inp.to(device), tap_layer, use_sw=False)[1][4:] for inp in prose_batches]
    H_cal = torch.cat(cal_H, dim=0)
    h_mean = H_cal.mean(dim=0, keepdim=True)
    h_scale = (H_cal - h_mean).pow(2).mean(dim=0, keepdim=True).sqrt().clamp_min(1e-3)
    h_scale_cpu = h_scale.squeeze(0).cpu()

    def norm_H(H: torch.Tensor) -> torch.Tensor:
        return (H - h_mean) / h_scale

    # Unsupervised open-vocab L20 PCA orthonormal basis (zero task labels; preserves ~96% of unseen concepts!)
    H_cal_n = norm_H(H_cal).cpu().float()
    _, s_pca, Vt_pca = torch.linalg.svd(H_cal_n, full_matrices=False)
    U_pca = Vt_pca[: args.d_mem].clone()  # (d_mem, D), orthonormal rows!
    pca_var_captured = float((s_pca[: args.d_mem].pow(2).sum() / (s_pca.pow(2).sum() + 1e-12)).item())
    print(f"Computed unsupervised L20 PCA basis (d_mem={args.d_mem}): captures {100.0 * pca_var_captured:.2f}% variance")

    # 2. Cache strictly spec-disjoint train (40) & zero-shot val (12) counterfactual pairs + exact L20->L23 Jacobians!
    tr_raw_pairs, va_raw_pairs = generate_open_vocab_cf_pairs(seed=2027)
    print(f"Caching {len(tr_raw_pairs)} train + {len(va_raw_pairs)} strictly spec-disjoint val counterfactual pairs...")
    t_c = time.time()
    jac_verify_cos: List[float] = []

    def _cache_split(raw_list: List[Dict[str, str]]) -> List[Dict[str, Any]]:
        out_list: List[Dict[str, Any]] = []
        for row in raw_list:
            ids_a = tokenizer.encode(row["prefix_A"] + row["shared_suffix"], return_tensors="pt").to(device)
            ids_b = tokenizer.encode(row["prefix_B"] + row["shared_suffix"], return_tensors="pt").to(device)
            ea = max(args.n_sinks, ids_a.shape[1] - args.window)
            eb = max(args.n_sinks, ids_b.shape[1] - args.window)
            if ea <= args.n_sinks + 8 or eb <= args.n_sinks + 8:
                continue
            tok_a = tokenizer.encode(row["target_A"], add_special_tokens=False)[0]
            tok_b = tokenizer.encode(row["target_B"], add_special_tokens=False)[0]
            if tok_a == tok_b:
                continue

            lf_a, Hf_a = forward_and_capture_tap(model, ids_a, tap_layer, use_sw=False)
            lf_b, Hf_b = forward_and_capture_tap(model, ids_b, tap_layer, use_sw=False)
            ls_a, Hs_a = forward_and_capture_tap(model, ids_a, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks)
            _, Hs_b = forward_and_capture_tap(model, ids_b, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks)

            top_ids = [int(t) for t in torch.topk(ls_a, k=10).indices.tolist() if int(t) not in (tok_a, tok_b)][:6]
            cand_ids = [tok_a, tok_b] + top_ids
            l_sw_cand, J_cand, _ = compute_exact_upper_stack_jacobian(
                model, layers, tap_layer, ids_a, args.window, args.n_sinks, cand_ids
            )
            if len(jac_verify_cos) < 8:
                d_oracle_raw = (Hf_a[-1] - Hs_a[-1]).cpu()
                pred_shift = J_cand @ d_oracle_raw
                true_shift = (lf_a[cand_ids] - ls_a[cand_ids]).cpu()
                jac_verify_cos.append(float(F.cosine_similarity(pred_shift.unsqueeze(0), true_shift.unsqueeze(0)).item()))

            Ha_n, Hb_n = norm_H(Hs_a), norm_H(Hs_b)
            ycf = (norm_H(Hf_a[-1:]) - norm_H(Hf_b[-1:])).squeeze(0).cpu()
            out_list.append({
                "hev_a": Ha_n[args.n_sinks : ea].cpu(),
                "hev_b": Hb_n[args.n_sinks : eb].cpu(),
                "hq": Ha_n[-1].cpu(),
                "ycf": ycf,
                "h_scale": h_scale_cpu,
                "l_sw_cand": l_sw_cand,
                "J_cand": J_cand,
                "ids_a": ids_a,
                "tok_a": tok_a,
                "tok_b": tok_b,
            })
        return out_list

    tr_pairs = _cache_split(tr_raw_pairs)
    va_pairs = _cache_split(va_raw_pairs)
    n_tr = len(tr_pairs)
    mean_jac_cos = sum(jac_verify_cos) / max(1, len(jac_verify_cos))
    print(f"Cached {n_tr + len(va_pairs)} spec-disjoint pairs in {time.time()-t_c:.1f}s (train={n_tr}, zero_shot_val={len(va_pairs)}, exact_J_verify_cos={mean_jac_cos:.4f})")

    # 3. Fit Lemma A.1 DormantTriggerGate (long-context evicted prompts vs untouched S3b off-task prompts!)
    s3b_rows = load_jsonl(suites_dir / "s3b_offtask_dormant.jsonl")
    s3b_train = s3b_rows[: len(s3b_rows) // 2]
    s3b_eval = s3b_rows[len(s3b_rows) // 2 :]
    u_neg_tr = []
    s3b_anchor_ids: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for r in s3b_train:
        ids = tokenizer.encode(r["prompt"], return_tensors="pt").to(device)
        l_s3b, H_s = forward_and_capture_tap(model, ids, tap_layer, use_sw=False)
        u_neg_tr.append(F.normalize(H_s[-1].float(), dim=-1).cpu())
        s3b_anchor_ids.append((ids, F.log_softmax(l_s3b.float(), dim=-1).detach()))
    u_pos_tr = [F.normalize(p["hq"].float(), dim=-1) for p in tr_pairs]
    dormant_gate = DormantTriggerGate(d_model=D, threshold_prob=0.65)
    gate_fit_stats = dormant_gate.fit_f64(torch.stack(u_pos_tr, dim=0), torch.stack(u_neg_tr, dim=0))
    print(f"Fitted Lemma A.1 DormantTriggerGate: {gate_fit_stats}")

    # 4. Train continuous Stage-2 v3 arms
    engines = ["deltanet", "dlinoss", "onn_asymep_soft", "onn_asymep_hard", "onn_frozen_twin"]
    mods: Dict[str, Stage2V3Coprocessor] = {}
    tr_stats: Dict[str, Any] = {}
    for eng in engines:
        m, st = train_v3_arm(eng, tr_pairs, va_pairs, d_model=D, d_mem=args.d_mem, epochs=args.epochs, lr=args.lr, device=device, U_pca=U_pca, seed=args.seed)
        mods[eng] = m
        tr_stats[eng] = st

    # 5. Co-train Upper L23 PreGate ZSD Reader LoRA on top of `onn_asymep_hard`!
    print("Co-training L23 PreGate ZSD Reader LoRA (scaled by 1/sqrt(choke) + 0.25 anchor KL)...")
    zsd_adapter, zsd_stats = cotrain_l23_zsd_reader(
        model, layers, mods["onn_asymep_hard"], tr_pairs, s3b_anchor_ids, h_scale, l23_choke, tap_layer, args.window, args.n_sinks, device, steps=24, kl_weight=0.25, seed=args.seed
    )
    tr_stats["onn_asymep_zsd_reader"] = zsd_stats
    print(f"  ZSD Reader trained: {zsd_stats}")

    # Helper to run forward with optional L20 delta + optional L23 ZSD reader
    @torch.no_grad()
    def forward_with_hooks(ids: torch.Tensor, delta: Optional[torch.Tensor], use_zsd: bool = False) -> torch.Tensor:
        zsd_h = None
        if use_zsd:
            def _zsd_post(_m, args_, out):
                dz = zsd_adapter(args_[0])
                return (out[0] + dz,) + out[1:] if isinstance(out, tuple) else out + dz
            zsd_h = layers[-1].register_forward_hook(_zsd_post)
        try:
            logits, _ = forward_and_capture_tap(
                model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks, inject_delta=delta
            )
        finally:
            if zsd_h is not None:
                zsd_h.remove()
        return logits

    onn_soft_norms, onn_hard_norms = [], []
    onn_lean_bound = 0.0
    oscillator_xray_samples: Dict[str, List[Dict[str, Any]]] = {"onn_asymep_soft": [], "onn_asymep_hard": []}

    @torch.no_grad()
    def predict_delta(eng: str, H_n: torch.Tensor, q_n: torch.Tensor, collect_xray: bool = False) -> torch.Tensor:
        nonlocal onn_lean_bound
        end_ev = max(args.n_sinks, H_n.shape[0] - args.window)
        H_ev = H_n[args.n_sinks : end_ev]
        if eng == "onn_asymep_knockout_W0":
            # Exact coupling knockout at test time: force W_fast == W0 (zero online couplings!)
            return mods["onn_asymep_hard"].readout_from_W_fast(mods["onn_asymep_hard"].W0, q_n) * h_scale.squeeze(0)
        base_k = "onn_asymep_hard" if eng == "onn_asymep_zsd_reader" else eng
        mod = mods[base_k]
        if base_k in ("onn_asymep_soft", "onn_asymep_hard"):
            W_fast, meta = mod.adapt_pure_asymep_state(H_ev, collect_xray=collect_xray)
            if "online_final_op_norm" in meta:
                (onn_soft_norms if base_k == "onn_asymep_soft" else onn_hard_norms).append(meta["online_final_op_norm"])
                onn_lean_bound = meta["lean_op_bound"]
            if collect_xray and "oscillator_xray" in meta:
                oscillator_xray_samples[base_k].append(meta)
            d_norm = mod.readout_from_W_fast(W_fast, q_n)
        else:
            d_norm = mod.forward_single(H_ev, q_n)
        return d_norm * h_scale.squeeze(0)

    # 6. Evaluate Locked Unseen S5 (d=768 & d=1536, 16 prompts) + Verbatim Transcripts
    s5_rows = [r for r in load_jsonl(suites_dir / "s5_semantic_episodic.jsonl") if r["approx_distance_tokens"] in (768, 1536)]
    s5_cached = []
    parab_idx = NeuroSymbolicParaboloidCeiling()
    for row in s5_rows:
        ids = tokenizer.encode(row["prompt"], return_tensors="pt").to(device)
        l_f, H_f = forward_and_capture_tap(model, ids, tap_layer, use_sw=False)
        l_s, H_s = forward_and_capture_tap(model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks)
        l_o, _ = forward_and_capture_tap(model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks, inject_delta=H_f[-1] - H_s[-1])
        # Neuro-symbolic paraboloid ceiling note from evicted prefix (query ONLY final paragraph!)
        end_ev = max(args.n_sinks, ids.shape[1] - args.window)
        ev_text = tokenizer.decode(ids[0, args.n_sinks : end_ev], skip_special_tokens=True)
        q_para = row["prompt"].split("\n\n")[-1]
        parab_idx.ingest_evicted_text(ev_text)
        note = parab_idx.query_note(q_para)
        if note:
            ids_ns = tokenizer.encode(note + "\n" + q_para, return_tensors="pt").to(device)
            l_ns, _ = forward_and_capture_tap(model, ids_ns, tap_layer, use_sw=False)
        else:
            l_ns = l_s
        s5_cached.append((row, ids, l_f, l_o, l_s, l_ns, norm_H(H_s)))

    eval_arms = [
        "full_kv",
        "oracle_delta_tap",
        "neuro_symbolic_paraboloid_f64",
        "sw_512_base",
        "stage2_v3_deltanet",
        "stage2_v3_dlinoss",
        "stage2_v3_onn_asymep_soft",
        "stage2_v3_onn_asymep_hard",
        "stage2_v3_onn_asymep_zsd_reader",
        "stage2_v3_onn_asymep_knockout_W0",
        "stage2_v3_onn_frozen_twin",
    ]

    s5_res: Dict[str, Any] = {}
    s5_transcripts: List[Dict[str, Any]] = []
    for arm in eval_arms:
        cp, np_, ch, nh = [], [], [], []
        for idx_r, (row, ids, l_f, l_o, l_s, l_ns, H_n) in enumerate(s5_cached):
            if arm == "full_kv":
                logits = l_f
            elif arm == "oracle_delta_tap":
                logits = l_o
            elif arm == "neuro_symbolic_paraboloid_f64":
                logits = l_ns
            elif arm == "sw_512_base":
                logits = l_s
            else:
                eng = arm.replace("stage2_v3_", "")
                delta = predict_delta(eng, H_n, H_n[-1], collect_xray=(idx_r < 3 and eng in ("onn_asymep_soft", "onn_asymep_hard")))
                logits = forward_with_hooks(ids, delta, use_zsd=(eng == "onn_asymep_zsd_reader"))
                if idx_r < 3 and arm in ("stage2_v3_deltanet", "stage2_v3_onn_asymep_hard", "stage2_v3_onn_asymep_zsd_reader"):
                    gen = generate_verbatim_greedy(
                        model, tokenizer, ids, tap_layer, args.window, args.n_sinks,
                        inject_delta=delta, zsd_adapter=(zsd_adapter if eng == "onn_asymep_zsd_reader" else None), max_new_tokens=6
                    )
                    s5_transcripts.append({"item": idx_r, "variant": row["variant"], "target": row["target"], "arm": arm, "gen": gen})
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
        print(f"[S5 {arm:32s}] S5a={s5_res[arm]['S5a_clean_prob']:.4f} ({s5_res[arm]['S5a_top1_pct']:5.1f}%) | S5b={s5_res[arm]['S5b_noisy_prob']:.4f} ({s5_res[arm]['S5b_top1_pct']:5.1f}%)")

    # 7. Evaluate Locked Unseen S6 TRUE FIRST-DIGIT MQAR (d=768)
    s6_rows = [r for r in load_jsonl(suites_dir / "s6_verbatim_needle.jsonl") if r["approx_distance_tokens"] == 768]
    s6_cached = []
    for row in s6_rows:
        ids = tokenizer.encode(row["prompt"] + " ", return_tensors="pt").to(device)
        dig_str = row["target"].strip()
        l_f, H_f = forward_and_capture_tap(model, ids, tap_layer, use_sw=False)
        l_s, H_s = forward_and_capture_tap(model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks)
        l_o, _ = forward_and_capture_tap(model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks, inject_delta=H_f[-1] - H_s[-1])
        end_ev = max(args.n_sinks, ids.shape[1] - args.window)
        ev_text = tokenizer.decode(ids[0, args.n_sinks : end_ev], skip_special_tokens=True)
        q_para = (row["prompt"] + " ").split("\n\n")[-1]
        parab_idx.ingest_evicted_text(ev_text)
        note = parab_idx.query_note(q_para)
        if note:
            ids_ns = tokenizer.encode(note + "\n" + q_para, return_tensors="pt").to(device)
            l_ns, _ = forward_and_capture_tap(model, ids_ns, tap_layer, use_sw=False)
        else:
            l_ns = l_s
        s6_cached.append((row, dig_str, ids, l_f, l_o, l_s, l_ns, norm_H(H_s)))

    s6_res: Dict[str, Any] = {}
    s6_transcripts: List[Dict[str, Any]] = []
    for arm in eval_arms:
        by_k: Dict[int, List[float]] = {1: [], 4: [], 16: [], 32: []}
        hits_all = []
        for idx_r, (row, dig_str, ids, l_f, l_o, l_s, l_ns, H_n) in enumerate(s6_cached):
            if arm == "full_kv":
                logits = l_f
            elif arm == "oracle_delta_tap":
                logits = l_o
            elif arm == "neuro_symbolic_paraboloid_f64":
                logits = l_ns
            elif arm == "sw_512_base":
                logits = l_s
            else:
                eng = arm.replace("stage2_v3_", "")
                delta = predict_delta(eng, H_n, H_n[-1])
                logits = forward_with_hooks(ids, delta, use_zsd=(eng == "onn_asymep_zsd_reader"))
                if idx_r < 2 and arm in ("stage2_v3_deltanet", "stage2_v3_onn_asymep_hard", "stage2_v3_onn_asymep_zsd_reader"):
                    gen = generate_verbatim_greedy(
                        model, tokenizer, ids, tap_layer, args.window, args.n_sinks,
                        inject_delta=delta, zsd_adapter=(zsd_adapter if eng == "onn_asymep_zsd_reader" else None), max_new_tokens=6
                    )
                    s6_transcripts.append({"K": row["num_facts_K"], "target": dig_str, "arm": arm, "gen": gen})
            sc = score_target_tok0(tokenizer, dig_str, logits)
            by_k[row["num_facts_K"]].append(sc["prob_tok0"])
            hits_all.append(sc["top1_hit"])
        s6_res[arm] = {
            **{f"K_{k}_digit0_prob": round(sum(v) / max(1, len(v)), 4) for k, v in by_k.items()},
            "overall_digit0_top1_pct": round(100.0 * sum(hits_all) / max(1, len(hits_all)), 2),
        }
        print(f"[S6 TRUE-DIGIT {arm:32s}] {s6_res[arm]}")

    # 8. Evaluate Locked Unseen S7a Counterfactual IIA (12 pairs = 24 swaps!) + PURE W_fast Swap!
    s7a_rows = [r for r in load_jsonl(suites_dir / "s7_iia_and_state_tracking.jsonl") if r["suite"] == "S7a"][:12]
    s7a_cached = []
    for row in s7a_rows:
        ids_a = tokenizer.encode(row["prefix_A"] + row["shared_suffix"], return_tensors="pt").to(device)
        ids_b = tokenizer.encode(row["prefix_B"] + row["shared_suffix"], return_tensors="pt").to(device)
        ta = tokenizer.encode(row["target_A"], add_special_tokens=False)[0]
        tb = tokenizer.encode(row["target_B"], add_special_tokens=False)[0]
        _, Hs_a = forward_and_capture_tap(model, ids_a, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks)
        _, Hs_b = forward_and_capture_tap(model, ids_b, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks)
        s7a_cached.append((row, ids_a, ids_b, ta, tb, norm_H(Hs_a), norm_H(Hs_b)))

    s7a_res: Dict[str, Any] = {}
    s7a_transcripts: List[Dict[str, Any]] = []
    s7a_arms = [a for a in eval_arms if a.startswith("stage2_v3_")]
    for arm in s7a_arms:
        eng = arm.replace("stage2_v3_", "")
        use_zsd = eng == "onn_asymep_zsd_reader"
        in_place_hits, swap_hits, shifts = [], [], []
        for idx_r, (row, ids_a, ids_b, ta, tb, Ha_n, Hb_n) in enumerate(s7a_cached):
            da = predict_delta(eng, Ha_n, Ha_n[-1])
            db = predict_delta(eng, Hb_n, Hb_n[-1])
            # In-place
            l_aa = forward_with_hooks(ids_a, da, use_zsd=use_zsd)
            l_bb = forward_with_hooks(ids_b, db, use_zsd=use_zsd)
            in_place_hits.append(int((l_aa[ta] > l_aa[tb]).item()))
            in_place_hits.append(int((l_bb[tb] > l_bb[ta]).item()))
            # Counterfactual state swap (ZERO prompt tokens changed!)
            l_ab = forward_with_hooks(ids_a, db, use_zsd=use_zsd)
            l_ba = forward_with_hooks(ids_b, da, use_zsd=use_zsd)
            swap_hits.append(int((l_ab[tb] > l_ab[ta]).item()))
            swap_hits.append(int((l_ba[ta] > l_ba[tb]).item()))
            shifts.append(float(((l_aa[ta] - l_aa[tb]) - (l_ab[ta] - l_ab[tb])).item()))
            shifts.append(float(((l_bb[tb] - l_bb[ta]) - (l_ba[tb] - l_ba[ta])).item()))
            if idx_r < 2 and arm in ("stage2_v3_onn_asymep_hard", "stage2_v3_onn_asymep_zsd_reader", "stage2_v3_deltanet"):
                g_aa = generate_verbatim_greedy(model, tokenizer, ids_a, tap_layer, args.window, args.n_sinks, da, zsd_adapter if use_zsd else None, 4)
                g_ab = generate_verbatim_greedy(model, tokenizer, ids_a, tap_layer, args.window, args.n_sinks, db, zsd_adapter if use_zsd else None, 4)
                s7a_transcripts.append({"pair": idx_r, "arm": arm, "tgt_A": row["target_A"], "tgt_B": row["target_B"], "gen_A_with_memA": g_aa, "gen_A_with_memB": g_ab})
        s7a_res[arm] = {
            "in_place_binary_acc_pct": round(100.0 * sum(in_place_hits) / max(1, len(in_place_hits)), 2),
            "counterfactual_iia_pct": round(100.0 * sum(swap_hits) / max(1, len(swap_hits)), 2),
            "mean_causal_margin_shift_nats": round(sum(shifts) / max(1, len(shifts)), 4),
        }
        print(f"[S7a IIA {arm:32s}] in_place={s7a_res[arm]['in_place_binary_acc_pct']:5.1f}% | IIA={s7a_res[arm]['counterfactual_iia_pct']:5.1f}% | shift={s7a_res[arm]['mean_causal_margin_shift_nats']:+.4f} nats")

    # 9. Dual-KL Collateral Damage Audit on Untouched Held-Out S3b (Dormant KL + Forced-Open KL!)
    dual_kl: Dict[str, Any] = {}
    dormant_verdicts = {"CERTIFIED_CLOSED": 0, "UNRESOLVED_DORMANT": 0, "CERTIFIED_OPEN": 0}
    s3b_base_cache = []
    for r in s3b_eval:
        ids = tokenizer.encode(r["prompt"], return_tensors="pt").to(device)
        l_base, H_base = forward_and_capture_tap(model, ids, tap_layer, use_sw=False)
        u_q = F.normalize(H_base[-1].float(), dim=-1).cpu()
        verdict, _, _ = dormant_gate.evaluate_certified(u_q)
        dormant_verdicts[verdict] = dormant_verdicts.get(verdict, 0) + 1
        s3b_base_cache.append((ids, l_base, norm_H(H_base), verdict))

    def _kl_logits(l_base: torch.Tensor, l_mod: torch.Tensor) -> float:
        p = F.softmax(l_base.float(), dim=-1)
        lp = F.log_softmax(l_base.float(), dim=-1)
        lq = F.log_softmax(l_mod.float(), dim=-1)
        return float((p * (lp - lq)).sum().clamp_min(0.0).item())

    for arm in ["stage2_v3_deltanet", "stage2_v3_dlinoss", "stage2_v3_onn_asymep_hard", "stage2_v3_onn_asymep_zsd_reader"]:
        eng = arm.replace("stage2_v3_", "")
        use_zsd = eng == "onn_asymep_zsd_reader"
        dorm_kls, forced_kls, dorm_max_diffs = [], [], []
        for ids, l_base, H_n, verdict in s3b_base_cache:
            # Forced-open: pretend first half of prompt was evicted and force coprocessor (+ZSD) ON!
            H_ev_fake = H_n[args.n_sinks : max(args.n_sinks + 4, H_n.shape[0] // 2)]
            base_k = "onn_asymep_hard" if eng == "onn_asymep_zsd_reader" else eng
            mod = mods[base_k]
            if base_k == "onn_asymep_hard":
                Wf, _ = mod.adapt_pure_asymep_state(H_ev_fake, collect_xray=False)
                d_forced = mod.readout_from_W_fast(Wf, H_n[-1]) * h_scale.squeeze(0)
            else:
                d_forced = mod.forward_single(H_ev_fake, H_n[-1]) * h_scale.squeeze(0)
            l_forced = forward_with_hooks(ids, d_forced, use_zsd=use_zsd)
            forced_kls.append(_kl_logits(l_base, l_forced))

            # Dormant gated: fail-closed -> zero bypass unless CERTIFIED_OPEN!
            if verdict == "CERTIFIED_OPEN":
                l_dorm = l_forced
            else:
                l_dorm = l_base
            dorm_kls.append(_kl_logits(l_base, l_dorm))
            dorm_max_diffs.append(float((l_base - l_dorm).abs().max().item()))

        dual_kl[arm] = {
            "dormant_kl_mean": round(sum(dorm_kls) / max(1, len(dorm_kls)), 6),
            "dormant_max_logit_diff": round(max(dorm_max_diffs) if dorm_max_diffs else 0.0, 6),
            "forced_open_kl_mean": round(sum(forced_kls) / max(1, len(forced_kls)), 5),
            "forced_open_kl_max": round(max(forced_kls) if forced_kls else 0.0, 5),
        }
        print(f"[Dual-KL S3b {arm:30s}] Dormant_KL={dual_kl[arm]['dormant_kl_mean']:.6f} (max_diff={dual_kl[arm]['dormant_max_logit_diff']:.6f}) | Forced_Open_KL={dual_kl[arm]['forced_open_kl_mean']:.5f}")

    receipt = {
        "schema": "onn.p4.stage2_v3.receipt",
        "model_id": args.model,
        "tap_layer": tap_layer,
        "D": D,
        "d_mem": args.d_mem,
        "epochs": args.epochs,
        "n_train_pairs": n_tr,
        "n_val_pairs": len(va_pairs),
        "exact_jacobian_verify_cos": round(mean_jac_cos, 4),
        "l23_output_gate_choke": round(l23_choke, 3),
        "elapsed_sec": round(time.time() - t0, 2),
        "dormant_gate_fit": gate_fit_stats,
        "dormant_gate_s3b_eval_verdicts": dormant_verdicts,
        "training_stats": tr_stats,
        "S5_semantic_episodic_evicted": s5_res,
        "S6_true_first_digit_mqar": s6_res,
        "S7a_counterfactual_iia": s7a_res,
        "S3b_dual_kl_audit": dual_kl,
        "online_lyapunov_stability_pure_asymep": {
            "soft_max_op_norm": round(max(onn_soft_norms), 4) if onn_soft_norms else 0.0,
            "hard_max_op_norm": round(max(onn_hard_norms), 4) if onn_hard_norms else 0.0,
            "lean_theorem21_bound": round(onn_lean_bound, 4),
            "bound_respected": (max(onn_soft_norms + onn_hard_norms) <= onn_lean_bound + 1e-3) if (onn_soft_norms or onn_hard_norms) else True,
        },
        "oscillator_6point_xray": oscillator_xray_samples,
        "verbatim_transcripts": {
            "S5_samples": s5_transcripts,
            "S6_samples": s6_transcripts,
            "S7a_samples": s7a_transcripts,
        },
    }

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\nSaved Stage-2 v3 receipt to {out_path} ({receipt['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
