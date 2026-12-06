"""
Phase 5.1 + Phase 8.1 Synthetic Shootout:
  Non-Abelian Rotational GDN (`R-GDN-2D`, `R-GDN-3D`, `R-GDN-4D`) vs `GDN` vs `D-LinOSS`
  AND Phase 8.1 4-Arm Hard-Gating Ablation (`soft`, `soft_l1`, `hard_ste`, `hard_ste_deadband`)
  over long distractor horizons (`L_dist in {32, 256, 1024, 4096}`).

All 5 mixers share exact head-dimension parity (`d_model=48, n_heads=4, d_k=12, d_v=12`,
since `12` is divisible by 2, 3, and 4) and strict float32 state/control transitions.

Benchmarks (3 seeds each):
  T1: Mod-N cyclic counting (`N=7`, train `T=24`, extrap `T=96`)
  T2: S_5 non-commutative permutation composition (`120` group states, train `T=10`, extrap `T=24, 48`)
      - Tested BOTH in full DeltaNet+Rotation mode AND in pure-rotation (`beta=0`) group-expressivity mode
  T3: Synthetic MQAR (`K=16` key-value pairs over vocab `64`)
  T4: Phase 8.1 Hard-Gating Retention Horizon (`G1=soft`, `G2=soft_l1`, `G3=hard_ste`, `G4=hard_ste_deadband`)
      trained at `L_dist=32` distractors, zero-shot extrapolated to `L_dist in {32, 256, 1024, 4096}`
      measuring empirical accuracy, distractor leakage `chi_closed`, hard-zero fraction, and state drift.

Usage:
    .venv/bin/python -m onn_geometry.exp_phase5_rgdn_shootout \
        --out proofs/phase5_rgdn_shootout_receipt.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import time
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rotational_gdn import GateKind, MixerKind, OscillatorySequenceMixer, apply_rot_2d_rows, apply_rot_3d_rows, apply_rot_4d_rows


# =============================================================================
# SHARED 2-LAYER SEQUENCE CLASSIFIER SCAFFOLD
# =============================================================================

class MixerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_k: int,
        d_v: int,
        kind: MixerKind,
        gate_kind: GateKind = "soft",
        max_alpha: float = 0.995,
    ) -> None:
        super().__init__()
        self.mixer = OscillatorySequenceMixer(
            d_model=d_model,
            n_heads=n_heads,
            d_k=d_k,
            d_v=d_v,
            kind=kind,
            gate_kind=gate_kind,
            max_alpha=max_alpha,
        )
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(self, x: torch.Tensor, return_telemetry: bool = False) -> Tuple[torch.Tensor, Dict[str, Any]]:
        m_out, info = self.mixer(x, return_telemetry=return_telemetry)
        x = x + m_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, info


class SyntheticSeqModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        out_dim: int,
        d_model: int = 48,
        n_layers: int = 2,
        n_heads: int = 4,
        d_k: int = 12,
        d_v: int = 12,
        kind: MixerKind = "rgdn_4d",
        gate_kind: GateKind = "soft",
        max_alpha: float = 0.995,
    ) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [MixerBlock(d_model, n_heads, d_k, d_v, kind=kind, gate_kind=gate_kind, max_alpha=max_alpha) for _ in range(n_layers)]
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, out_dim)

    def forward(self, tok_ids: torch.Tensor, return_telemetry: bool = False) -> Tuple[torch.Tensor, Dict[str, Any]]:
        x = self.emb(tok_ids)
        aux_l1 = x.new_zeros(())
        telem: Dict[str, Any] = {}
        for idx, blk in enumerate(self.blocks):
            x, info = blk(x, return_telemetry=return_telemetry)
            aux_l1 = aux_l1 + info["aux_l1"]
            if return_telemetry and idx == len(self.blocks) - 1:
                telem = info
        logits = self.head(self.out_norm(x))
        telem["aux_l1"] = aux_l1
        return logits, telem


# =============================================================================
# PURE GROUP-TRANSITION PROBE (ISOLATES SO(2) vs SO(3) vs SU(2) WITHOUT HOUSEHOLDER!)
# =============================================================================

class PureGroupStateTracker(nn.Module):
    """
    Pure left-action state tracker S_t = R(x_t) S_{t-1} with NO Householder write term (beta = 0),
    directly isolating Abelian SO(2) vs Non-Abelian SO(3) vs Non-Abelian SU(2) vs Diagonal Real GDN
    on the non-solvable S_5 word problem (Barrington's Theorem / NC^1 separation).
    """

    def __init__(self, vocab_size: int, out_dim: int, kind: str, n_heads: int = 4, d_k: int = 12) -> None:
        super().__init__()
        self.kind = kind
        self.n_heads = n_heads
        self.d_k = d_k
        self.S0 = nn.Parameter(torch.randn(1, n_heads, d_k, 1) * 0.5)
        if kind == "diag_real":
            self.gen = nn.Embedding(vocab_size, n_heads * d_k)
            nn.init.constant_(self.gen.weight, 2.0)
        elif kind == "rgdn_2d":
            self.gen = nn.Embedding(vocab_size, n_heads * (d_k // 2))
            nn.init.normal_(self.gen.weight, std=1.0)
        elif kind == "rgdn_3d":
            self.gen = nn.Embedding(vocab_size, n_heads * (d_k // 3) * 3)
            nn.init.normal_(self.gen.weight, std=0.8)
        elif kind == "rgdn_4d":
            self.gen = nn.Embedding(vocab_size, n_heads * (d_k // 4) * 4)
            nn.init.normal_(self.gen.weight, std=0.5)
            with torch.no_grad():
                w = self.gen.weight.view(vocab_size, n_heads, d_k // 4, 4)
                w[..., 0] += 1.0
        else:
            raise ValueError(kind)
        self.readout = nn.Sequential(
            nn.Linear(n_heads * d_k, 64),
            nn.GELU(),
            nn.Linear(64, out_dim),
        )

    def forward(self, tok_ids: torch.Tensor) -> torch.Tensor:
        B, T = tok_ids.shape
        H, Dk = self.n_heads, self.d_k
        S = self.S0.expand(B, H, Dk, 1).clone()
        P = self.gen(tok_ids)
        for t in range(T):
            pt = P[:, t]
            if self.kind == "diag_real":
                # Signed diagonal scalar in (-1, 1) (standard diagonal SSM / real decay)
                S = torch.tanh(pt).view(B, H, Dk, 1) * S
            elif self.kind == "rgdn_2d":
                S = apply_rot_2d_rows(S, pt.view(B, H, Dk // 2))
            elif self.kind == "rgdn_3d":
                S = apply_rot_3d_rows(S, pt.view(B, H, Dk // 3, 3))
            elif self.kind == "rgdn_4d":
                S = apply_rot_4d_rows(S, pt.view(B, H, Dk // 4, 4))
        return self.readout(S.reshape(B, H * Dk))


# =============================================================================
# BENCHMARK DATA GENERATORS
# =============================================================================

# 6 generators of S_5: identity, 4 adjacent transpositions, and 5-cycle (generates all 120 elements!)
S5_GENS: List[Tuple[int, ...]] = [
    (0, 1, 2, 3, 4),  # id
    (1, 0, 2, 3, 4),  # (0 1)
    (0, 2, 1, 3, 4),  # (1 2)
    (0, 1, 3, 2, 4),  # (2 3)
    (0, 1, 2, 4, 3),  # (3 4)
    (1, 2, 3, 4, 0),  # (0 1 2 3 4)
]


def sample_mod_n_batch(batch_size: int, seq_len: int, mod_n: int, rng: torch.Generator) -> Tuple[torch.Tensor, torch.Tensor]:
    # Tokens: 0 -> -1, 1 -> 0, 2 -> +1 (vocab=3)
    toks = torch.randint(0, 3, (batch_size, seq_len), generator=rng)
    deltas = toks - 1
    cum = torch.cumsum(deltas, dim=1) % mod_n
    return toks, cum


def sample_s5_batch(batch_size: int, seq_len: int, rng: torch.Generator) -> Tuple[torch.Tensor, torch.Tensor]:
    # Input: sequence of S_5 generator indices in 0..5.
    # Target at final step: full 5-element permutation vector pi_T in {0..4}^5 (120 possible states!).
    toks = torch.randint(0, len(S5_GENS), (batch_size, seq_len), generator=rng)
    gens_t = torch.tensor(S5_GENS, dtype=torch.long)  # (6, 5)
    state = torch.arange(5, dtype=torch.long).unsqueeze(0).expand(batch_size, 5).clone()
    for t in range(seq_len):
        g = gens_t[toks[:, t]]  # (B, 5)
        # Non-commutative composition: state_next[i] = state[g[i]]
        state = torch.gather(state, 1, g)
    return toks, state


def sample_mqar_batch(batch_size: int, num_pairs: int, n_keys: int, n_vals: int, rng: torch.Generator) -> Tuple[torch.Tensor, torch.Tensor]:
    # Vocab layout: keys in [0, n_keys), vals in [n_keys, n_keys + n_vals), QUERY_SEP = n_keys + n_vals
    # Sequence: k_1 v_1 k_2 v_2 ... k_K v_K SEP q_k  -> predict q_v in [0, n_vals)
    sep_tok = n_keys + n_vals
    seq_len = 2 * num_pairs + 2
    seqs = torch.empty((batch_size, seq_len), dtype=torch.long)
    targets = torch.empty((batch_size,), dtype=torch.long)
    for b in range(batch_size):
        ks = torch.randperm(n_keys, generator=rng)[:num_pairs]
        vs = torch.randint(0, n_vals, (num_pairs,), generator=rng)
        seqs[b, 0 : 2 * num_pairs : 2] = ks
        seqs[b, 1 : 2 * num_pairs : 2] = vs + n_keys
        seqs[b, 2 * num_pairs] = sep_tok
        q_idx = int(torch.randint(0, num_pairs, (1,), generator=rng).item())
        seqs[b, 2 * num_pairs + 1] = ks[q_idx]
        targets[b] = vs[q_idx]
    return seqs, targets


def sample_distractor_retention_batch(
    batch_size: int,
    l_dist: int,
    n_keys: int = 8,
    n_vals: int = 8,
    n_dist: int = 16,
    n_pairs: int = 2,
    rng: torch.Generator | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Phase 8.1 Associative Distractor-Horizon Retention Benchmark:
      Sequence of length T = n_pairs + l_dist + 1:
        - Steps 0..n_pairs-1: write pairs `(k_i, v_i)` (with distinct keys per example)
        - Steps n_pairs..n_pairs+l_dist-1: distractor tokens `d_t in [0, n_dist)`
        - Final step `n_pairs + l_dist`: query key `q_k` chosen uniformly from `{k_0, ..., k_{n_pairs-1}}`
      Predict: `q_v in [0, n_vals)`.
      Returns `(key_ids, val_ids, dist_ids, target_val)` where unused slots are `-1` (masked).
    """
    T = n_pairs + l_dist + 1
    key_ids = torch.full((batch_size, T), -1, dtype=torch.long)
    val_ids = torch.full((batch_size, T), -1, dtype=torch.long)
    dist_ids = torch.full((batch_size, T), -1, dtype=torch.long)
    targets = torch.empty((batch_size,), dtype=torch.long)
    for b in range(batch_size):
        ks = torch.randperm(n_keys, generator=rng)[:n_pairs]
        vs = torch.randint(0, n_vals, (n_pairs,), generator=rng)
        key_ids[b, :n_pairs] = ks
        val_ids[b, :n_pairs] = vs
        q_idx = int(torch.randint(0, n_pairs, (1,), generator=rng).item())
        key_ids[b, -1] = ks[q_idx]
        targets[b] = vs[q_idx]
    dist_ids[:, n_pairs : n_pairs + l_dist] = torch.randint(0, n_dist, (batch_size, l_dist), generator=rng)
    return key_ids, val_ids, dist_ids, targets


class AssociativeRetentionModel(nn.Module):
    """Single-layer associative mixer for Phase 8.1 exact distractor-horizon testing."""

    def __init__(
        self,
        n_keys: int,
        n_vals: int,
        n_dist: int,
        d_model: int = 48,
        kind: MixerKind = "rgdn_4d",
        gate_kind: GateKind = "soft",
        max_alpha: float = 0.94,
    ) -> None:
        super().__init__()
        self.emb_key = nn.Embedding(n_keys + 1, d_model, padding_idx=n_keys)
        self.emb_val = nn.Embedding(n_vals + 1, d_model, padding_idx=n_vals)
        self.emb_dist = nn.Embedding(n_dist + 1, d_model, padding_idx=n_dist)
        self.emb_role = nn.Embedding(3, d_model)  # 0=write, 1=distractor, 2=query
        self.n_keys, self.n_vals, self.n_dist = n_keys, n_vals, n_dist
        self.mixer = OscillatorySequenceMixer(
            d_model=d_model,
            n_heads=4,
            d_k=12,
            d_v=12,
            kind=kind,
            gate_kind=gate_kind,
            max_alpha=max_alpha,
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_vals)

    def embed_inputs(self, key_ids: torch.Tensor, val_ids: torch.Tensor, dist_ids: torch.Tensor) -> torch.Tensor:
        k_in = torch.where(key_ids >= 0, key_ids, torch.full_like(key_ids, self.n_keys))
        v_in = torch.where(val_ids >= 0, val_ids, torch.full_like(val_ids, self.n_vals))
        d_in = torch.where(dist_ids >= 0, dist_ids, torch.full_like(dist_ids, self.n_dist))
        role = torch.where(dist_ids >= 0, torch.ones_like(dist_ids), torch.where(val_ids >= 0, torch.zeros_like(val_ids), torch.full_like(val_ids, 2)))
        return self.emb_key(k_in) + self.emb_val(v_in) + self.emb_dist(d_in) + self.emb_role(role)

    def forward(
        self,
        key_ids: torch.Tensor,
        val_ids: torch.Tensor,
        dist_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.embed_inputs(key_ids, val_ids, dist_ids)
        xn = self.mixer.in_norm(x).float()
        g_all, _ = self.mixer.write_gate(xn)
        y, _ = self.mixer(x)
        logits = self.head(self.out_norm(y[:, -1]))
        return logits, g_all


# =============================================================================
# TASK RUNNERS
# =============================================================================

def _stats(vals: Sequence[float]) -> Dict[str, float]:
    n = len(vals)
    m = sum(vals) / max(1, n)
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / max(1, n - 1)) if n > 1 else 0.0
    return {"mean": round(m, 4), "std": round(sd, 4), "per_seed": [round(v, 4) for v in vals]}


def run_t1_mod_n(mixers: Sequence[MixerKind], seeds: Sequence[int], steps: int = 240) -> Dict[str, Any]:
    mod_n = 7
    out: Dict[str, Any] = {"mod_n": mod_n, "T_train": 24, "T_extrap": 96, "arms": {}}
    for kind in mixers:
        acc_in_s, acc_ex_s = [], []
        n_params = 0
        for sd in seeds:
            torch.manual_seed(sd)
            rng = torch.Generator().manual_seed(1000 + sd)
            model = SyntheticSeqModel(vocab_size=3, out_dim=mod_n, d_model=48, n_layers=2, n_heads=4, d_k=12, d_v=12, kind=kind, max_alpha=0.998)
            n_params = sum(p.numel() for p in model.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
            model.train()
            for _ in range(steps):
                x, y = sample_mod_n_batch(64, 24, mod_n, rng)
                logits, _ = model(x)
                loss = F.cross_entropy(logits.reshape(-1, mod_n), y.reshape(-1))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            model.eval()
            ev_rng = torch.Generator().manual_seed(9000 + sd)
            with torch.no_grad():
                x_in, y_in = sample_mod_n_batch(256, 24, mod_n, ev_rng)
                p_in = model(x_in)[0][:, -1].argmax(dim=-1)
                acc_in_s.append(float((p_in == y_in[:, -1]).float().mean().item()))

                x_ex, y_ex = sample_mod_n_batch(256, 96, mod_n, ev_rng)
                p_ex = model(x_ex)[0][:, -1].argmax(dim=-1)
                acc_ex_s.append(float((p_ex == y_ex[:, -1]).float().mean().item()))
        out["arms"][kind] = {
            "n_params": n_params,
            "acc_T24_in_dist": _stats(acc_in_s),
            "acc_T96_extrap": _stats(acc_ex_s),
        }
        print(
            f"[T1 mod-{mod_n}] {kind:8s} params={n_params:6d} | "
            f"T=24: {out['arms'][kind]['acc_T24_in_dist']['mean']:.3f} ± {out['arms'][kind]['acc_T24_in_dist']['std']:.3f} | "
            f"T=96: {out['arms'][kind]['acc_T96_extrap']['mean']:.3f} ± {out['arms'][kind]['acc_T96_extrap']['std']:.3f}",
            flush=True,
        )
    return out


def run_t2_s5_perm(mixers: Sequence[MixerKind], seeds: Sequence[int], steps_pure: int = 450, steps_full: int = 350) -> Dict[str, Any]:
    """
    Runs BOTH:
      (A) Pure group-action tracker (`diag_real`, `rgdn_2d`, `rgdn_3d`, `rgdn_4d` with beta=0)
          directly testing Abelian SO(2) vs Non-Abelian SO(3)/SU(2) on S_5 (120 states, chance = 0.83%!).
      (B) Full 2-layer mixer shootout (`gdn`, `dlinoss`, `rgdn_2d`, `rgdn_3d`, `rgdn_4d`) on S_5.
    """
    pure_res: Dict[str, Any] = {}
    for pkind in ("diag_real", "rgdn_2d", "rgdn_3d", "rgdn_4d"):
        em10_s, em24_s, slot24_s = [], [], []
        n_params = 0
        for sd in seeds:
            torch.manual_seed(sd)
            rng = torch.Generator().manual_seed(2000 + sd)
            mdl = PureGroupStateTracker(vocab_size=len(S5_GENS), out_dim=25, kind=pkind, n_heads=4, d_k=12)
            n_params = sum(p.numel() for p in mdl.parameters())
            opt = torch.optim.AdamW(mdl.parameters(), lr=8e-3, weight_decay=1e-4)
            mdl.train()
            for _ in range(steps_pure):
                T_cur = int(torch.randint(4, 13, (1,), generator=rng).item())
                x, y = sample_s5_batch(128, T_cur, rng)
                logits = mdl(x).view(-1, 5, 5)
                loss = F.cross_entropy(logits.reshape(-1, 5), y.reshape(-1))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
            mdl.eval()
            ev_rng = torch.Generator().manual_seed(9100 + sd)
            with torch.no_grad():
                x10, y10 = sample_s5_batch(512, 10, ev_rng)
                pr10 = mdl(x10).view(-1, 5, 5).argmax(dim=-1)
                em10_s.append(float((pr10 == y10).all(dim=-1).float().mean().item()))

                x24, y24 = sample_s5_batch(512, 24, ev_rng)
                pr24 = mdl(x24).view(-1, 5, 5).argmax(dim=-1)
                em24_s.append(float((pr24 == y24).all(dim=-1).float().mean().item()))
                slot24_s.append(float((pr24 == y24).float().mean().item()))
        pure_res[pkind] = {
            "n_params": n_params,
            "exact_perm_T10": _stats(em10_s),
            "exact_perm_T24_extrap": _stats(em24_s),
            "slot_acc_T24_extrap": _stats(slot24_s),
        }
        print(
            f"[T2a S_5 Pure-Group] {pkind:9s} params={n_params:5d} | "
            f"T=10 EM: {pure_res[pkind]['exact_perm_T10']['mean']:.3f} | "
            f"T=24 EM: {pure_res[pkind]['exact_perm_T24_extrap']['mean']:.3f} (slot {pure_res[pkind]['slot_acc_T24_extrap']['mean']:.3f})",
            flush=True,
        )

    full_res: Dict[str, Any] = {}
    for kind in mixers:
        em10_s, em24_s, slot24_s = [], [], []
        n_params = 0
        for sd in seeds:
            torch.manual_seed(sd)
            rng = torch.Generator().manual_seed(2500 + sd)
            mdl = SyntheticSeqModel(vocab_size=len(S5_GENS), out_dim=25, d_model=48, n_layers=2, n_heads=4, d_k=12, d_v=12, kind=kind, max_alpha=0.998)
            n_params = sum(p.numel() for p in mdl.parameters())
            opt = torch.optim.AdamW(mdl.parameters(), lr=4e-3, weight_decay=1e-4)
            mdl.train()
            for _ in range(steps_full):
                T_cur = int(torch.randint(4, 11, (1,), generator=rng).item())
                x, y = sample_s5_batch(64, T_cur, rng)
                logits = mdl(x)[0][:, -1].view(-1, 5, 5)
                loss = F.cross_entropy(logits.reshape(-1, 5), y.reshape(-1))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
            mdl.eval()
            ev_rng = torch.Generator().manual_seed(9200 + sd)
            with torch.no_grad():
                x10, y10 = sample_s5_batch(256, 10, ev_rng)
                pr10 = mdl(x10)[0][:, -1].view(-1, 5, 5).argmax(dim=-1)
                em10_s.append(float((pr10 == y10).all(dim=-1).float().mean().item()))

                x24, y24 = sample_s5_batch(256, 24, ev_rng)
                pr24 = mdl(x24)[0][:, -1].view(-1, 5, 5).argmax(dim=-1)
                em24_s.append(float((pr24 == y24).all(dim=-1).float().mean().item()))
                slot24_s.append(float((pr24 == y24).float().mean().item()))
        full_res[kind] = {
            "n_params": n_params,
            "exact_perm_T10": _stats(em10_s),
            "exact_perm_T24_extrap": _stats(em24_s),
            "slot_acc_T24_extrap": _stats(slot24_s),
        }
        print(
            f"[T2b S_5 Full-Mixer] {kind:9s} params={n_params:5d} | "
            f"T=10 EM: {full_res[kind]['exact_perm_T10']['mean']:.3f} | "
            f"T=24 EM: {full_res[kind]['exact_perm_T24_extrap']['mean']:.3f} (slot {full_res[kind]['slot_acc_T24_extrap']['mean']:.3f})",
            flush=True,
        )

    return {
        "group": "S_5 (120 states, chance exact_perm=0.0083, chance slot=0.20)",
        "pure_group_action_no_householder": pure_res,
        "full_2layer_mixers": full_res,
    }


def run_t3_mqar(mixers: Sequence[MixerKind], seeds: Sequence[int], steps: int = 320) -> Dict[str, Any]:
    num_pairs, n_keys, n_vals = 16, 32, 32
    vocab_size = n_keys + n_vals + 1
    out: Dict[str, Any] = {"K_pairs": num_pairs, "n_keys": n_keys, "n_vals": n_vals, "arms": {}}
    for kind in mixers:
        acc_s = []
        n_params = 0
        for sd in seeds:
            torch.manual_seed(sd)
            rng = torch.Generator().manual_seed(3000 + sd)
            mdl = SyntheticSeqModel(vocab_size=vocab_size, out_dim=n_vals, d_model=48, n_layers=2, n_heads=4, d_k=12, d_v=12, kind=kind, max_alpha=0.995)
            n_params = sum(p.numel() for p in mdl.parameters())
            opt = torch.optim.AdamW(mdl.parameters(), lr=4e-3, weight_decay=1e-4)
            mdl.train()
            for _ in range(steps):
                x, y = sample_mqar_batch(64, num_pairs, n_keys, n_vals, rng)
                logits = mdl(x)[0][:, -1]
                loss = F.cross_entropy(logits, y)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
            mdl.eval()
            ev_rng = torch.Generator().manual_seed(9300 + sd)
            with torch.no_grad():
                x_ev, y_ev = sample_mqar_batch(512, num_pairs, n_keys, n_vals, ev_rng)
                pr = mdl(x_ev)[0][:, -1].argmax(dim=-1)
                acc_s.append(float((pr == y_ev).float().mean().item()))
        out["arms"][kind] = {"n_params": n_params, "acc_K16": _stats(acc_s)}
        print(
            f"[T3 MQAR K=16] {kind:8s} params={n_params:6d} | "
            f"acc: {out['arms'][kind]['acc_K16']['mean']:.3f} ± {out['arms'][kind]['acc_K16']['std']:.3f}",
            flush=True,
        )
    return out


def run_t4_phase8_hard_gating(seeds: Sequence[int], steps: int = 420) -> Dict[str, Any]:
    """
    Phase 8.1 4-Arm Hard-Gating Ablation (`G1=soft`, `G2=soft_l1`, `G3=hard_ste`, `G4=hard_ste_deadband`)
    on single-layer `rgdn_4d` (with `max_alpha=0.94` so open-gate decay genuinely kills memory over L=256..4096
    unless the write gate actually snaps to `0.0` on distractor tokens!).
    Trained ONLY at `L_dist in [8..32]`, then zero-shot evaluated at `L_dist in {32, 256, 1024, 4096}`!
    Strict fairness: `G2`, `G3`, and `G4` all receive the IDENTICAL sparsity weight `l1_coef = 0.03`.
    """
    n_keys, n_vals, n_dist, n_pairs = 8, 8, 16, 2
    eval_horizons = [32, 256, 1024, 4096]
    gate_arms: List[Tuple[str, GateKind, float]] = [
        ("G1_soft", "soft", 0.0),
        ("G2_soft_l1", "soft_l1", 0.03),
        ("G3_hard_ste", "hard_ste", 0.03),
        ("G4_hard_ste_deadband", "hard_ste_deadband", 0.03),
    ]
    out: Dict[str, Any] = {
        "mixer": "rgdn_4d",
        "K_pairs": n_pairs,
        "max_alpha_open": 0.94,
        "train_L_dist_range": [8, 32],
        "eval_horizons": eval_horizons,
        "l1_sparsity_coef_G2_G3_G4": 0.03,
        "arms": {},
    }

    for arm_name, gkind, l1_coef in gate_arms:
        acc_by_L: Dict[int, List[float]] = {L: [] for L in eval_horizons}
        chi_dist_s: List[float] = []
        zero_frac_s: List[float] = []
        lhold_s: List[float] = []

        for sd in seeds:
            torch.manual_seed(sd)
            rng = torch.Generator().manual_seed(4000 + sd)
            mdl = AssociativeRetentionModel(
                n_keys=n_keys,
                n_vals=n_vals,
                n_dist=n_dist,
                d_model=48,
                kind="rgdn_4d",
                gate_kind=gkind,
                max_alpha=0.94,
            )
            opt = torch.optim.AdamW(mdl.parameters(), lr=5e-3, weight_decay=1e-4)
            mdl.train()
            for _ in range(steps):
                l_cur = int(torch.randint(8, 33, (1,), generator=rng).item())
                k_id, v_id, d_id, y = sample_distractor_retention_batch(64, l_cur, n_keys, n_vals, n_dist, n_pairs, rng)
                logits, g_all = mdl(k_id, v_id, d_id)
                ce_loss = F.cross_entropy(logits, y)
                loss = ce_loss + l1_coef * g_all.mean() if l1_coef > 0.0 else ce_loss
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()

            mdl.eval()
            ev_rng = torch.Generator().manual_seed(9400 + sd)
            with torch.no_grad():
                # Measure empirical distractor chi_closed & exact hard-zero fraction on L=256
                km, vm, dm, _ = sample_distractor_retention_batch(128, 256, n_keys, n_vals, n_dist, n_pairs, ev_rng)
                _, g_m = mdl(km, vm, dm)  # (B, T, H)
                g_dist = g_m[dm >= 0]
                chi_closed = float(g_dist.mean().item())
                zero_frac = float((g_dist == 0.0).float().mean().item())
                chi_dist_s.append(chi_closed)
                zero_frac_s.append(zero_frac)
                eff_leak = 0.06 * chi_closed
                lhold_s.append(float("inf") if eff_leak <= 1e-12 else math.log(100.0) / eff_leak)

                for L in eval_horizons:
                    n_ev = 128 if L <= 1024 else 64
                    ke, ve, de, ye = sample_distractor_retention_batch(n_ev, L, n_keys, n_vals, n_dist, n_pairs, ev_rng)
                    pr = mdl(ke, ve, de)[0].argmax(dim=-1)
                    acc_by_L[L].append(float((pr == ye).float().mean().item()))

        out["arms"][arm_name] = {
            "gate_kind": gkind,
            "chi_closed_distractor": _stats(chi_dist_s),
            "exact_zero_distractor_frac": _stats(zero_frac_s),
            "L_hold_theoretical_tokens": [
                "inf" if math.isinf(v) else round(v, 1) for v in lhold_s
            ],
            "acc_by_L_dist": {f"L_{L}": _stats(acc_by_L[L]) for L in eval_horizons},
        }
        print(
            f"[T4 Phase8-Gate] {arm_name:21s} | chi_dist={out['arms'][arm_name]['chi_closed_distractor']['mean']:.5f} "
            f"(zero={out['arms'][arm_name]['exact_zero_distractor_frac']['mean']*100:5.1f}%) | "
            f"L32={out['arms'][arm_name]['acc_by_L_dist']['L_32']['mean']:.3f} "
            f"L256={out['arms'][arm_name]['acc_by_L_dist']['L_256']['mean']:.3f} "
            f"L1024={out['arms'][arm_name]['acc_by_L_dist']['L_1024']['mean']:.3f} "
            f"L4096={out['arms'][arm_name]['acc_by_L_dist']['L_4096']['mean']:.3f}",
            flush=True,
        )

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5.1 R-GDN 2D/3D/4D & Phase 8.1 Hard-Gating Shootout")
    parser.add_argument("--out", type=str, default="proofs/phase5_rgdn_shootout_receipt.json")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()

    t0 = time.time()
    mixers: List[MixerKind] = ["gdn", "dlinoss", "rgdn_2d", "rgdn_3d", "rgdn_4d"]
    print(f"Running Phase 5.1 + Phase 8.1 synthetic shootout (seeds={args.seeds})...", flush=True)

    t1 = run_t1_mod_n(mixers, args.seeds)
    t2 = run_t2_s5_perm(mixers, args.seeds)
    t3 = run_t3_mqar(mixers, args.seeds)
    t4 = run_t4_phase8_hard_gating(args.seeds)

    payload: Dict[str, Any] = {
        "schema": "onn.phase5_and_phase8_1.shootout.v1",
        "seeds": args.seeds,
        "head_parity": {"d_model": 48, "n_heads": 4, "d_k": 12, "d_v": 12, "control_dtype": "float32"},
        "elapsed_sec": round(time.time() - t0, 2),
        "T1_modN_counting": t1,
        "T2_S5_nonabelian_perm": t2,
        "T3_synthetic_MQAR": t3,
        "T4_phase8_hard_gating_Lhold": t4,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["receipt_sha256"] = hashlib.sha256(raw).hexdigest()

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 5.1 + Phase 8.1 receipt -> {out_path} ({payload['elapsed_sec']}s, sha256={payload['receipt_sha256'][:16]})", flush=True)


if __name__ == "__main__":
    main()
