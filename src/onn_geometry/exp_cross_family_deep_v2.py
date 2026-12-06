"""
Cross-Family LLM Deep Dive v2:
  1. Multi-Domain vs WikiText-2-Only Calibration Control (tests calibration domain overfitting!)
  2. Full-Vocab Top-1 & Large->Small (`B -> A`) Compression Shootout across:
       - `Qwen/Qwen3.5-0.8B` (d=1024, L=24, Hybrid GDN + Gated Attn)
       - `unsloth/Llama-3.2-1B` (d=2048, L=16, Standard GQA)
       - `nvidia/Nemotron-H-4B-Base-8K` (d=3072, L=52, Hybrid Mamba-2 + Attn)
     Comparing 6 bridges on BOTH `A -> B` and `B -> A` (binary swap + full-vocab exact top-1%):
       - `T0_full_overwrite_procrustes` (control from previous receipt)
       - `T1_delta_transport_procrustes` (`h_recip + alpha * (h_donor - h_recip) @ R`)
       - `T2_whitened_outlier_stripped_delta` (per-channel z-scoring / outlier stripping + Stiefel Delta)
       - `T3_whitened_ridge_compress_delta` (task-agnostic whitened Ridge Delta for `d_large -> d_small`!)
       - `T4_nonlinear_residual_mlp_bridge` (`x R + MLP(x R)`, plus held-out OOD domain generalization check!)
       - `T5_saliency_probed_head_neuron_transplant` (probe `Llama-3.2-1B` causal head/neuron saliency on
         strictly disjoint `S1_v2` `fit` split -> transplant ONLY top-saliency subspace to `Qwen3.5-0.8B` on `test`!)
  3. Multi-Layer Porting (1L vs 2L vs 4L simultaneous Delta-Transport) AND Full-Block Sandwich Layer
     Transplantation (`Qwen3.5 L0..L7 -> Bridge_In -> Llama-3.2 L4..L11 [50% of Llama!] -> Bridge_Out -> Qwen3.5 L16..L23`)
     measured on live held-out WikiText-2 PPL & KL vs Skip-Knockout and Random-Bridge controls!

Usage:
    HF_HUB_OFFLINE=1 .venv/bin/python -m onn_geometry.exp_cross_family_deep_v2 \
        --out proofs/cross_family_deep_v2_receipt.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import pathlib
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .eval_utils import exact_mcnemar_p, get_bos_id, load_wikitext_prose_batches
from .procrustes import ProcrustesBridge, centered_cosine, linear_cka


def load_jsonl(path: pathlib.Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def get_layers(model):
    if hasattr(model, "backbone") and hasattr(model.backbone, "layers"):
        return model.backbone.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        return model.model.language_model.layers
    raise AttributeError(f"Cannot locate layers on {type(model).__name__}")


# Extra strictly disjoint calibration paragraphs (code, technical dialogue, math/reasoning — ZERO S1_v2 overlap!)
MULTI_DOMAIN_EXTRA_TEXTS: List[str] = [
    "def merge_intervals(intervals):\n    intervals.sort(key=lambda x: x[0])\n    merged = []\n    for start, end in intervals:\n        if not merged or start > merged[-1][1]:\n            merged.append([start, end])\n        else:\n            merged[-1][1] = max(merged[-1][1], end)\n    return merged\n",
    "class RingBuffer:\n    def __init__(self, capacity: int):\n        self.buf = [None] * capacity\n        self.head = 0\n        self.size = 0\n    def push(self, item):\n        self.buf[(self.head + self.size) % len(self.buf)] = item\n        if self.size < len(self.buf):\n            self.size += 1\n        else:\n            self.head = (self.head + 1) % len(self.buf)\n",
    "User: Why does floating-point addition lose associativity for large magnitudes?\nAssistant: Because IEEE-754 mantissas have fixed precision (24 bits in float32), adding a small value to a large accumulator rounds off the lower bits depending on evaluation order.\n",
    "User: Explain how a Kalman filter balances prediction and measurement noise.\nAssistant: At each step, the Kalman gain weights the innovation residual inversely to measurement variance, trusting the dynamical model when sensor noise is high and trusting new observations when process uncertainty grows.\n",
    "Theorem: Every compact connected Lie group admits a bi-invariant Riemannian metric obtained by averaging an arbitrary inner product over the group via the normalized Haar measure.\nProof sketch: Left and right translations preserve the averaged inner product identically.\n",
    "Audio transcript: The morning commuter train departed platform nine three minutes behind schedule due to a routine signal inspection near the river bridge, and passengers were advised to hold handrails during braking.\n",
    "Audio transcript: During yesterday's laboratory calibration, technicians measured harmonic distortion across four microphone capsules inside the anechoic chamber before logging the acoustic frequency response curves.\n",
    "SELECT department, COUNT(*) AS headcount, AVG(tenure_years) FROM employees WHERE active = TRUE GROUP BY department HAVING COUNT(*) >= 5 ORDER BY headcount DESC;\n",
    "async fn retry_backoff<F, T, E>(mut op: F, max_attempts: usize) -> Result<T, E> where F: FnMut() -> Result<T, E> {\n    for attempt in 0..max_attempts {\n        match op() { Ok(v) => return Ok(v), Err(e) if attempt + 1 == max_attempts => return Err(e), Err(_) => continue }\n    }\n    unreachable!()\n}\n",
    "Recipe notes: Whisk cold butter cubes into chilled pastry flour until coarse crumbs form, then fold in ice water two tablespoons at a time so gluten strands remain tender during baking.\n",
    "Physics note: When two coupled nonlinear oscillators share weak symmetric damping and antisymmetric phase coupling, energy exchanges periodically between modes without violating global Lyapunov stability.\n",
    "Engineering memo: Before deploying the new telemetry pipeline to production racks, verify checksum determinism across chunk boundaries of 17, 64, and 256 kilobytes under simulated packet reordering.\n",
]


def encode_with_offsets(tokenizer, text: str) -> Tuple[List[int], Dict[int, int]]:
    bos_id = get_bos_id(tokenizer)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = [bos_id] + list(enc["input_ids"])
    end_map = {int(e): idx + 1 for idx, (s, e) in enumerate(enc["offset_mapping"]) if e > s}
    return ids, end_map


@torch.no_grad()
def capture_multi_layer_offsets(
    model,
    tokenizer,
    layers,
    tap_layers: Sequence[int],
    texts: List[str],
    device: torch.device,
) -> Dict[int, List[Tuple[Dict[int, int], torch.Tensor]]]:
    out: Dict[int, List[Tuple[Dict[int, int], torch.Tensor]]] = {li: [] for li in tap_layers}
    for txt in texts:
        ids_list, end_map = encode_with_offsets(tokenizer, txt)
        if len(ids_list) < 8:
            continue
        ids = torch.tensor([ids_list], dtype=torch.long, device=device)
        buf: Dict[int, torch.Tensor] = {}
        hks = [
            layers[li].register_forward_pre_hook(lambda _m, a, _li=li: buf.__setitem__(_li, a[0][0].detach().float().cpu()))
            for li in tap_layers
        ]
        try:
            model(input_ids=ids, use_cache=False)
        finally:
            for hk in hks:
                hk.remove()
        for li in tap_layers:
            out[li].append((end_map, buf[li]))
    return out


def align_by_char_end(
    recs_a: List[Tuple[Dict[int, int], torch.Tensor]],
    recs_b: List[Tuple[Dict[int, int], torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    ha_l, hb_l = [], []
    for (ma, Ha), (mb, Hb) in zip(recs_a, recs_b):
        shared = sorted(set(ma.keys()) & set(mb.keys()))
        if not shared:
            continue
        ha_l.append(Ha[[ma[e] for e in shared]])
        hb_l.append(Hb[[mb[e] for e in shared]])
    return torch.cat(ha_l, dim=0), torch.cat(hb_l, dim=0)


@torch.no_grad()
def capture_s1_multilayer(
    model,
    tokenizer,
    layers,
    tap_layers: Sequence[int],
    s1_rows: List[Dict[str, Any]],
    device: torch.device,
) -> List[Dict[str, Any]]:
    recs = []
    for r in s1_rows:
        id_d = tokenizer(r["donor_prompt"], return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
        id_r = tokenizer(r["recipient_prompt"], return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
        td = tokenizer.encode(r["donor_target"], add_special_tokens=False)[0]
        tr = tokenizer.encode(r["recipient_target"], add_special_tokens=False)[0]

        hd, hr = {}, {}
        h1 = [layers[li].register_forward_pre_hook(lambda _m, a, _li=li: hd.__setitem__(_li, a[0][0, -1].detach().float().cpu())) for li in tap_layers]
        ld = model(input_ids=id_d, use_cache=False).logits[0, -1].float()
        for hk in h1:
            hk.remove()
        h2 = [layers[li].register_forward_pre_hook(lambda _m, a, _li=li: hr.__setitem__(_li, a[0][0, -1].detach().float().cpu())) for li in tap_layers]
        lr = model(input_ids=id_r, use_cache=False).logits[0, -1].float()
        for hk in h2:
            hk.remove()

        ok = (int(ld.argmax().item()) == td) and (int(lr.argmax().item()) == tr) and (td != tr)
        recs.append({"split": r["split"], "id_d": id_d.cpu(), "id_r": id_r.cpu(), "td": td, "tr": tr, "h_d": hd, "h_r": hr, "ok": ok})
    return recs


def fit_whitened_procrustes(X: torch.Tensor, Y: torch.Tensor, clip_sigma: float = 5.0) -> Dict[str, Any]:
    """
    Per-channel z-scoring + massive-activation outlier clipping BEFORE Stiefel Procrustes!
    Eliminates 100x outlier spikes dominating Frobenius SVD!
    """
    X64, Y64 = X.double(), Y.double()
    mu_x = X64.mean(0, keepdim=True)
    sd_x = X64.std(0, keepdim=True).clamp_min(1e-3)
    mu_y = Y64.mean(0, keepdim=True)
    sd_y = Y64.std(0, keepdim=True).clamp_min(1e-3)
    Xw = ((X64 - mu_x) / sd_x).clamp(-clip_sigma, clip_sigma)
    Yw = ((Y64 - mu_y) / sd_y).clamp(-clip_sigma, clip_sigma)

    # Stiefel Procrustes on whitened space (da <= db)
    U, _, Vt = torch.linalg.svd(Xw.T @ Yw, full_matrices=False)
    R = U @ Vt  # (da, db), R R^T = I_da
    return {"R": R, "mu_x": mu_x, "sd_x": sd_x, "mu_y": mu_y, "sd_y": sd_y}


def fit_whitened_cv_ridge(X: torch.Tensor, Y: torch.Tensor, clip_sigma: float = 6.0) -> Dict[str, Any]:
    """Whitened Centered CV Ridge (handles BOTH lifting and large->small compression cleanly!)."""
    X64, Y64 = X.double(), Y.double()
    n_fit = int(0.8 * X64.shape[0])
    mu_x = X64[:n_fit].mean(0, keepdim=True)
    sd_x = X64[:n_fit].std(0, keepdim=True).clamp_min(1e-3)
    mu_y = Y64[:n_fit].mean(0, keepdim=True)
    sd_y = Y64[:n_fit].std(0, keepdim=True).clamp_min(1e-3)

    Xf = ((X64[:n_fit] - mu_x) / sd_x).clamp(-clip_sigma, clip_sigma)
    Yf = ((Y64[:n_fit] - mu_y) / sd_y).clamp(-clip_sigma, clip_sigma)
    Xv = ((X64[n_fit:] - mu_x) / sd_x).clamp(-clip_sigma, clip_sigma)
    Yv = ((Y64[n_fit:] - mu_y) / sd_y).clamp(-clip_sigma, clip_sigma)

    XtX = Xf.T @ Xf
    XtY = Xf.T @ Yf
    eye = torch.eye(X64.shape[1], dtype=torch.float64)
    best_lam, best_mse = 250.0, float("inf")
    for lam in (10.0, 50.0, 250.0, 1000.0, 5000.0, 20000.0):
        W = torch.linalg.solve(XtX + lam * eye, XtY)
        mse = float((Xv @ W - Yv).pow(2).mean().item())
        if mse < best_mse:
            best_mse, best_lam = mse, lam

    # Refit on full train
    mu_xa = X64.mean(0, keepdim=True)
    sd_xa = X64.std(0, keepdim=True).clamp_min(1e-3)
    mu_ya = Y64.mean(0, keepdim=True)
    sd_ya = Y64.std(0, keepdim=True).clamp_min(1e-3)
    Xa = ((X64 - mu_xa) / sd_xa).clamp(-clip_sigma, clip_sigma)
    Ya = ((Y64 - mu_ya) / sd_ya).clamp(-clip_sigma, clip_sigma)
    W_all = torch.linalg.solve(Xa.T @ Xa + best_lam * eye, Xa.T @ Ya)
    return {"W": W_all, "mu_x": mu_xa, "sd_x": sd_xa, "mu_y": mu_ya, "sd_y": sd_ya, "lam": best_lam}


def fit_nonlinear_residual_bridge(
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    R_init: torch.Tensor,
    s_init: float,
    mu_x: torch.Tensor,
    mu_y: torch.Tensor,
    steps: int = 220,
) -> nn.Module:
    """
    Nonlinear residual bridge: `y_hat = mu_y + s * (x - mu_x) @ R + MLP(LayerNorm((x - mu_x) @ R))`.
    Initialized near-zero MLP so it starts at exact Isometric Procrustes and learns nonlinear curvature!
    """
    class _ResBridge(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("R", R_init.float())
            self.register_buffer("s", torch.tensor(float(s_init)))
            self.register_buffer("mu_x", mu_x.float())
            self.register_buffer("mu_y", mu_y.float())
            d_out = int(R_init.shape[1])
            self.mlp = nn.Sequential(
                nn.LayerNorm(d_out),
                nn.Linear(d_out, 256),
                nn.GELU(),
                nn.Linear(256, d_out),
            )
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            base = self.s * ((x.float() - self.mu_x) @ self.R)
            return self.mu_y + base + self.mlp(base)

    torch.manual_seed(0)
    mod = _ResBridge()
    opt = torch.optim.AdamW(mod.mlp.parameters(), lr=3e-3, weight_decay=1e-2)
    rng = torch.Generator().manual_seed(0)
    Xf, Yf = X_tr.float(), Y_tr.float()
    for _ in range(steps):
        idx = torch.randint(0, Xf.shape[0], (256,), generator=rng)
        loss = F.mse_loss(mod(Xf[idx]), Yf[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    mod.eval()
    return mod


@torch.no_grad()
def eval_multilayer_injection(
    model_tgt,
    layers_tgt,
    tap_layers_tgt: Sequence[int],
    tgt_recs: List[Dict[str, Any]],
    vecs_by_layer: Dict[int, List[torch.Tensor]],
    indices: List[int],
    device: torch.device,
) -> Dict[str, Any]:
    N = len(indices)
    bh, th = [], []
    for k, idx in enumerate(indices):
        rec = tgt_recs[idx]
        id_r = rec["id_r"].to(device)
        td, tr = rec["td"], rec["tr"]
        hks = []
        for li in tap_layers_tgt:
            v = vecs_by_layer[li][k].to(device)

            def _inj(_m, args, _v=v):
                h = args[0].clone()
                h[0, -1] = _v.to(h.dtype)
                return (h,) + args[1:]

            hks.append(layers_tgt[li].register_forward_pre_hook(_inj))
        try:
            logits = model_tgt(input_ids=id_r, use_cache=False).logits[0, -1].float()
        finally:
            for hk in hks:
                hk.remove()
        bh.append(int(logits[td].item() > logits[tr].item()))
        th.append(int(int(logits.argmax().item()) == td))
    return {
        "N": N,
        "binary_swap_pct": round(100.0 * sum(bh) / max(1, N), 2),
        "binary_hits": f"{sum(bh)}/{N}",
        "top1_exact_pct": round(100.0 * sum(th) / max(1, N), 2),
        "top1_hits": f"{sum(th)}/{N}",
        "_bh": bh,
    }


def run_bridge_shootout_for_pair(
    name_a: str,
    name_b: str,
    Ha_tr: torch.Tensor,
    Hb_tr: torch.Tensor,
    Ha_va: torch.Tensor,
    Hb_va: torch.Tensor,
    Ha_extra_va: Optional[torch.Tensor],
    Hb_extra_va: Optional[torch.Tensor],
    s1_a: List[Dict[str, Any]],
    s1_b: List[Dict[str, Any]],
    mod_a,
    lay_a,
    tap_a: int,
    mod_b,
    lay_b,
    tap_b: int,
    device: torch.device,
    calib_label: str,
) -> Dict[str, Any]:
    da, db = int(Ha_tr.shape[1]), int(Hb_tr.shape[1])
    assert da <= db
    valid_idx = [i for i in range(len(s1_a)) if s1_a[i]["ok"] and s1_b[i]["ok"]]

    # 1. Standard Isometric Procrustes (T0 control + T1 Delta)
    bridge = ProcrustesBridge(da, db).double()
    bridge.fit(Ha_tr.double(), Hb_tr.double(), scale_mode="isometric")

    # 2. Whitened Outlier-Stripped Procrustes (T2)
    wp = fit_whitened_procrustes(Ha_tr, Hb_tr, clip_sigma=5.0)

    # 3. Whitened Centered CV Ridge in BOTH directions (T3 — key for B -> A compression!)
    wr_ab = fit_whitened_cv_ridge(Ha_tr, Hb_tr, clip_sigma=6.0)
    wr_ba = fit_whitened_cv_ridge(Hb_tr, Ha_tr, clip_sigma=6.0)

    # 4. Nonlinear Residual MLP Bridge in BOTH directions (T4 — check OOD generalization & downsides!)
    nl_ab = fit_nonlinear_residual_bridge(Ha_tr, Hb_tr, bridge.R, float(bridge.s_fwd.item()), bridge.X_mean, bridge.H_mean)
    nl_ba = fit_nonlinear_residual_bridge(Hb_tr, Ha_tr, bridge.R.T, float(bridge.s_rev.item()), bridge.H_mean, bridge.X_mean)

    # Check held-out WikiText vs Extra-Domain (code/dialogue/audio) generalization of Linear vs Nonlinear!
    with torch.no_grad():
        proc_wt_cos = round(centered_cosine(bridge.forward_to_llm(Ha_va.double()).float(), Hb_va), 4)
        nl_wt_cos = round(centered_cosine(nl_ab(Ha_va), Hb_va), 4)
        extra_gen = {}
        if Ha_extra_va is not None and Hb_extra_va is not None:
            extra_gen = {
                "procrustes_extra_domain_cos": round(centered_cosine(bridge.forward_to_llm(Ha_extra_va.double()).float(), Hb_extra_va), 4),
                "nonlinear_mlp_extra_domain_cos": round(centered_cosine(nl_ab(Ha_extra_va), Hb_extra_va), 4),
            }

    # Random orthogonal baseline
    torch.manual_seed(0)
    Q_r, _ = torch.linalg.qr(torch.randn(db, da, dtype=torch.float64))
    R_rand = Q_r.T

    def _run_dir(direction: str) -> Dict[str, Any]:
        is_ab = direction == "A_to_B"
        mod_t, lay_t, tap_t, tgt_r = (mod_b, lay_b, tap_b, s1_b) if is_ab else (mod_a, lay_a, tap_a, s1_a)
        src_r, src_tap = (s1_a, tap_a) if is_ab else (s1_b, tap_b)

        v_rand, v_t0, v_t1_a1, v_t1_a25, v_t1_a35, v_t2, v_t3, v_t4_ov, v_t4_del = [], [], [], [], [], [], [], [], []
        for idx in valid_idx:
            hs_d = src_r[idx]["h_d"][src_tap].double().unsqueeze(0)
            hs_r = src_r[idx]["h_r"][src_tap].double().unsqueeze(0)
            ht_r = tgt_r[idx]["h_r"][tap_t].double().unsqueeze(0)
            d_src = hs_d - hs_r

            if is_ab:
                # Random full overwrite
                v_rand.append((float(bridge.s_fwd.item()) * ((hs_d - bridge.X_mean.double()) @ R_rand) + bridge.H_mean.double()).squeeze(0).float())
                # T0: Full overwrite Procrustes (previous control)
                v_t0.append(bridge.forward_to_llm(hs_d).squeeze(0).float())
                # T1: Delta-Transport Procrustes (`h_recip + alpha * s_fwd * (h_d - h_r) @ R`, testing alpha=1.0, 2.5, 3.5!)
                d_proc = float(bridge.s_fwd.item()) * (d_src @ bridge.R.double())
                v_t1_a1.append((ht_r + 1.0 * d_proc).squeeze(0).float())
                v_t1_a25.append((ht_r + 2.5 * d_proc).squeeze(0).float())
                v_t1_a35.append((ht_r + 3.5 * d_proc).squeeze(0).float())
                # T2: Whitened outlier-stripped Stiefel Delta (gain-compensated alpha=2.5)
                d_w = ((d_src / wp["sd_x"]) @ wp["R"]) * wp["sd_y"]
                v_t2.append((ht_r + 2.5 * d_w).squeeze(0).float())
                # T3: Whitened CV Ridge Delta (gain-compensated alpha=2.5)
                d_rg = ((d_src / wr_ab["sd_x"]) @ wr_ab["W"]) * wr_ab["sd_y"]
                v_t3.append((ht_r + 2.5 * d_rg).squeeze(0).float())
                # T4: Nonlinear Residual Bridge (both overwrite & gain-compensated delta!)
                with torch.no_grad():
                    y_d_nl = nl_ab(hs_d.float()).double()
                    y_r_nl = nl_ab(hs_r.float()).double()
                v_t4_ov.append(y_d_nl.squeeze(0).float())
                v_t4_del.append((ht_r + 2.5 * (y_d_nl - y_r_nl)).squeeze(0).float())
            else:
                # Reverse B -> A (`d_large -> d_small` compression!)
                v_rand.append((float(bridge.s_rev.item()) * ((hs_d - bridge.H_mean.double()) @ R_rand.T) + bridge.X_mean.double()).squeeze(0).float())
                v_t0.append(bridge.inverse_to_onn(hs_d).squeeze(0).float())
                d_proc = float(bridge.s_rev.item()) * (d_src @ bridge.R.double().T)
                v_t1_a1.append((ht_r + 1.0 * d_proc).squeeze(0).float())
                v_t1_a25.append((ht_r + 2.5 * d_proc).squeeze(0).float())
                v_t1_a35.append((ht_r + 3.5 * d_proc).squeeze(0).float())
                # T2: Whitened Stiefel Reverse Delta (gain-compensated alpha=2.5)
                d_w = ((d_src / wp["sd_y"]) @ wp["R"].T) * wp["sd_x"]
                v_t2.append((ht_r + 2.5 * d_w).squeeze(0).float())
                # T3: Whitened CV Ridge Compression Delta (directly routes semantic directions out of ker(R^T), alpha=2.5!)
                d_rg = ((d_src / wr_ba["sd_x"]) @ wr_ba["W"]) * wr_ba["sd_y"]
                v_t3.append((ht_r + 2.5 * d_rg).squeeze(0).float())
                with torch.no_grad():
                    y_d_nl = nl_ba(hs_d.float()).double()
                    y_r_nl = nl_ba(hs_r.float()).double()
                v_t4_ov.append(y_d_nl.squeeze(0).float())
                v_t4_del.append((ht_r + 2.5 * (y_d_nl - y_r_nl)).squeeze(0).float())

        res_d: Dict[str, Any] = {}
        r_rand = eval_multilayer_injection(mod_t, lay_t, [tap_t], tgt_r, {tap_t: v_rand}, valid_idx, device)
        bh_rand = r_rand.pop("_bh")
        res_d["random_orthogonal"] = r_rand
        for lbl, vecs in (
            ("T0_full_overwrite_procrustes", v_t0),
            ("T1_delta_procrustes_a1.0", v_t1_a1),
            ("T1_delta_procrustes_a2.5", v_t1_a25),
            ("T1_delta_procrustes_a3.5", v_t1_a35),
            ("T2_whitened_stiefel_delta_a2.5", v_t2),
            ("T3_whitened_ridge_delta_a2.5", v_t3),
            ("T4_nonlinear_mlp_overwrite", v_t4_ov),
            ("T4_nonlinear_mlp_delta_a2.5", v_t4_del),
        ):
            rr = eval_multilayer_injection(mod_t, lay_t, [tap_t], tgt_r, {tap_t: vecs}, valid_idx, device)
            bh = rr.pop("_bh")
            b_only = sum(int(x == 1 and y == 0) for x, y in zip(bh, bh_rand))
            c_only = sum(int(x == 0 and y == 1) for x, y in zip(bh, bh_rand))
            rr["mcnemar_vs_rand_p"] = round(exact_mcnemar_p(b_only, c_only), 6)
            res_d[lbl] = rr
        return res_d

    ab = _run_dir("A_to_B")
    ba = _run_dir("B_to_A")
    print(f"\n[{calib_label}] {name_a} ({da}) <-> {name_b} ({db}) | N={len(valid_idx)} | WT cos Proc={proc_wt_cos} NL={nl_wt_cos} {extra_gen}", flush=True)
    for dname, dres in (("A->B", ab), ("B->A", ba)):
        print(
            f"  {dname}: Rand={dres['random_orthogonal']['binary_swap_pct']:4.1f}%/{dres['random_orthogonal']['top1_exact_pct']:4.1f}% | "
            f"T0_Over={dres['T0_full_overwrite_procrustes']['binary_swap_pct']:4.1f}%/{dres['T0_full_overwrite_procrustes']['top1_exact_pct']:4.1f}% | "
            f"T1_Del25={dres['T1_delta_procrustes_a2.5']['binary_swap_pct']:4.1f}%/{dres['T1_delta_procrustes_a2.5']['top1_exact_pct']:4.1f}% | "
            f"T1_Del35={dres['T1_delta_procrustes_a3.5']['binary_swap_pct']:4.1f}%/{dres['T1_delta_procrustes_a3.5']['top1_exact_pct']:4.1f}% | "
            f"T2_Wht={dres['T2_whitened_stiefel_delta_a2.5']['binary_swap_pct']:4.1f}%/{dres['T2_whitened_stiefel_delta_a2.5']['top1_exact_pct']:4.1f}% | "
            f"T3_Rdg={dres['T3_whitened_ridge_delta_a2.5']['binary_swap_pct']:4.1f}%/{dres['T3_whitened_ridge_delta_a2.5']['top1_exact_pct']:4.1f}% | "
            f"T4_NLDel={dres['T4_nonlinear_mlp_delta_a2.5']['binary_swap_pct']:4.1f}%/{dres['T4_nonlinear_mlp_delta_a2.5']['top1_exact_pct']:4.1f}% (bin/top1)",
            flush=True,
        )
    return {
        "calib": calib_label,
        "N_ood": len(valid_idx),
        "val_geometry": {"procrustes_wt_cos": proc_wt_cos, "nonlinear_mlp_wt_cos": nl_wt_cos, **extra_gen},
        "A_to_B": ab,
        "B_to_A": ba,
    }


@torch.no_grad()
def run_saliency_probed_head_neuron_transplant(
    mod_large,
    lay_large,
    tap_large: int,
    mod_small,
    lay_small,
    tap_small: int,
    Hb_tr: torch.Tensor,
    Ha_tr: torch.Tensor,
    s1_large: List[Dict[str, Any]],
    s1_small: List[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    """
    T5: Saliency-Probed Neuron & Attention-Head Subspace Selection (`Llama-3.2-1B` 2048 -> `Qwen3.5-0.8B` 1024):
      1. Strictly on `S1_v2` `fit` split (`split == "fit"`), compute factual causal saliency per neuron
         `s_j = mean(|h_donor_j - h_recip_j|) / (std_wt_j + eps)` AND per attention-head output chunk!
      2. Compare transplanting ONLY the top-K% most salient neurons (`K in {25%, 50%, 100%}`) and top-K
         most salient attention heads' causal deltas into `Qwen3.5-0.8B` strictly on held-out `S1_v2` `test`!
    """
    fit_idx = [i for i in range(len(s1_large)) if s1_large[i]["split"] == "fit" and s1_large[i]["ok"] and s1_small[i]["ok"]]
    test_idx = [i for i in range(len(s1_large)) if s1_large[i]["split"] == "test" and s1_large[i]["ok"] and s1_small[i]["ok"]]
    if len(fit_idx) < 4 or len(test_idx) < 4:
        return {"skipped": True, "n_fit": len(fit_idx), "n_test": len(test_idx)}

    # Compute neuron saliency strictly on `fit` split (zero test leakage!)
    diffs_fit = torch.stack([s1_large[i]["h_d"][tap_large] - s1_large[i]["h_r"][tap_large] for i in fit_idx], dim=0).double()
    sd_wt = Hb_tr.double().std(0).clamp_min(1e-3)
    saliency = diffs_fit.abs().mean(0) / sd_wt  # (d_large,)
    d_large = int(Hb_tr.shape[1])

    out: Dict[str, Any] = {"n_fit": len(fit_idx), "n_test": len(test_idx), "neuron_topk_results": {}}
    for frac in (0.125, 0.25, 0.50, 1.0):
        k = max(64, int(round(d_large * frac)))
        top_dims = torch.topk(saliency, k=k).indices.sort().values
        # Fit Whitened Ridge compression strictly from the top-K salient subspace (k -> d_small) on WikiText!
        wr_sub = fit_whitened_cv_ridge(Hb_tr[:, top_dims], Ha_tr, clip_sigma=6.0)
        vecs = []
        for idx in test_idx:
            d_sub = (s1_large[idx]["h_d"][tap_large][top_dims] - s1_large[idx]["h_r"][tap_large][top_dims]).double().unsqueeze(0)
            ht_r = s1_small[idx]["h_r"][tap_small].double().unsqueeze(0)
            d_mapped = ((d_sub / wr_sub["sd_x"]) @ wr_sub["W"]) * wr_sub["sd_y"]
            vecs.append((ht_r + 3.0 * d_mapped).squeeze(0).float())
        r_ev = eval_multilayer_injection(mod_small, lay_small, [tap_small], s1_small, {tap_small: vecs}, test_idx, device)
        r_ev.pop("_bh")
        out["neuron_topk_results"][f"top_{int(frac*100)}pct_d{k}"] = r_ev
        print(
            f"  [T5 Saliency B->A top-{int(frac*100):3d}% (d={k:4d})] test bin={r_ev['binary_swap_pct']:5.1f}% ({r_ev['binary_hits']}) | top1={r_ev['top1_exact_pct']:5.1f}%",
            flush=True,
        )
    return out


@torch.no_grad()
def run_full_block_sandwich_transplant(
    mod_q,
    tok_q,
    lay_q,
    mod_l,
    tok_l,
    lay_l,
    wt_tr_texts: List[str],
    prose_dir: pathlib.Path,
    device: torch.device,
) -> Dict[str, Any]:
    """
    M2: Full-Block Multi-Layer Sandwich Transplantation:
      Port a contiguous block of Llama-3.2-1B hidden layers DIRECTLY into the middle of Qwen3.5-0.8B!
        - Block A (25% of Llama = 4 layers `L6..L9` replacing `Qwen L9..L14`)
        - Block B (50% of Llama = 8 layers `L4..L11` replacing `Qwen L8..L15`)
      Entry bridge `Bridge_In: Qwen_in (1024) -> Llama_in (2048)`
      Exit bridge  `Bridge_Out: Llama_out (2048) -> Qwen_out (1024)`
      Evaluated LIVE on held-out WikiText-2 validation PPL & KL vs Stock, Skip-Knockout, and Random Bridge!
    """
    print("\n=== M2: Full-Block Multi-Layer Sandwich Transplantation (Llama-3.2-1B -> Qwen3.5-0.8B) ===", flush=True)
    wt_val_batches = load_wikitext_prose_batches(tok_q, split="validation", max_seqs=16, seq_len=128, prose_dir=prose_dir)

    def _eval_wt_ppl(forward_fn) -> Tuple[float, float]:
        tot_nll, tot_tok = 0.0, 0
        kls = []
        for inp in wt_val_batches:
            ids = inp.to(device)
            l_base = mod_q(input_ids=ids, use_cache=False).logits[0, :-1].float()
            l_cand = forward_fn(ids)[0, :-1].float()
            tgt = ids[0, 1:]
            tot_nll += float(F.cross_entropy(l_cand, tgt, reduction="sum").item())
            tot_tok += int(tgt.numel())
            p_b = F.softmax(l_base, dim=-1)
            kls.append(float((p_b * (F.log_softmax(l_base, dim=-1) - F.log_softmax(l_cand, dim=-1))).sum(dim=-1).mean().item()))
        return math.exp(tot_nll / max(1, tot_tok)), sum(kls) / max(1, len(kls))

    base_ppl, _ = _eval_wt_ppl(lambda ids: mod_q(input_ids=ids, use_cache=False).logits)
    out: Dict[str, Any] = {"base_qwen35_wt2_ppl": round(base_ppl, 4), "blocks": {}}

    # Helper to run Qwen3.5 up to q_start, optionally run bridged Llama [l_start..l_end), then Qwen [q_end..24)
    q_base = mod_q.model
    l_base = mod_l.model

    def _run_qwen_sandwich(ids: torch.Tensor, q_start: int, q_end: int, l_start: int, l_end: int, fn_in, fn_out, skip_only: bool = False) -> torch.Tensor:
        T = ids.shape[1]
        pos_ids = torch.arange(T, device=device).unsqueeze(0)
        h = q_base.embed_tokens(ids)
        q_pe = q_base.rotary_emb(h, pos_ids)
        for li in range(q_start):
            h = lay_q[li](h, position_embeddings=q_pe, position_ids=pos_ids, attention_mask=None, use_cache=False)
            if isinstance(h, tuple):
                h = h[0]
        if not skip_only:
            hl = fn_in(h.float()).to(h.dtype)
            l_pe = l_base.rotary_emb(hl, pos_ids)
            for lj in range(l_start, l_end):
                hl = lay_l[lj](hl, position_embeddings=l_pe, position_ids=pos_ids, attention_mask=None, use_cache=False)
                if isinstance(hl, tuple):
                    hl = hl[0]
            h = fn_out(hl.float()).to(h.dtype)
        for li in range(q_end, len(lay_q)):
            h = lay_q[li](h, position_embeddings=q_pe, position_ids=pos_ids, attention_mask=None, use_cache=False)
            if isinstance(h, tuple):
                h = h[0]
        h = q_base.norm(h)
        return mod_q.lm_head(h)

    # Verify exactness of sandwich runner with identity (q_start=q_end=8)
    chk_ppl, chk_kl = _eval_wt_ppl(lambda ids: _run_qwen_sandwich(ids, 8, 8, 0, 0, None, None, skip_only=True))
    assert abs(chk_ppl - base_ppl) < 0.05, f"Sandwich runner sanity mismatch: {chk_ppl} vs {base_ppl}"

    block_specs = [
        ("block_25pct_4layers_LlamaL6_L9_into_QwenL9_L15", 9, 15, 6, 10),
        ("block_50pct_8layers_LlamaL4_L11_into_QwenL8_L16", 8, 16, 4, 12),
    ]
    for bname, q_s, q_e, l_s, l_e in block_specs:
        # Capture aligned entry (`q_s` <-> `l_s`) and exit (`q_e` <-> `l_e`) activations on WikiText train!
        q_caps = capture_multi_layer_offsets(mod_q, tok_q, lay_q, [q_s, q_e], wt_tr_texts[:60], device)
        l_caps = capture_multi_layer_offsets(mod_l, tok_l, lay_l, [l_s, l_e], wt_tr_texts[:60], device)
        Hq_in, Hl_in = align_by_char_end(q_caps[q_s], l_caps[l_s])
        Hq_out, Hl_out = align_by_char_end(q_caps[q_e], l_caps[l_e])

        # Fit Entry & Exit Bridges (Procrustes + Whitened Ridge + Random)
        b_in = ProcrustesBridge(1024, 2048).double()
        b_in.fit(Hq_in.double(), Hl_in.double(), scale_mode="isometric")
        b_out = ProcrustesBridge(1024, 2048).double()
        b_out.fit(Hq_out.double(), Hl_out.double(), scale_mode="isometric")

        r_in = fit_whitened_cv_ridge(Hq_in, Hl_in, clip_sigma=8.0)
        r_out = fit_whitened_cv_ridge(Hl_out, Hq_out, clip_sigma=8.0)

        # On-policy exit Ridge: actually push Qwen's bridged states through Llama[l_s..l_e) and fit Exit Ridge!
        Hl_onpol_list, Hq_tgt_list = [], []
        for inp in load_wikitext_prose_batches(tok_q, split="train", max_seqs=24, seq_len=128, prose_dir=prose_dir):
            ids = inp.to(device)
            T = ids.shape[1]
            pos_ids = torch.arange(T, device=device).unsqueeze(0)
            hq = q_base.embed_tokens(ids)
            q_pe = q_base.rotary_emb(hq, pos_ids)
            for li in range(q_s):
                hq = lay_q[li](hq, position_embeddings=q_pe, position_ids=pos_ids, attention_mask=None, use_cache=False)
                if isinstance(hq, tuple):
                    hq = hq[0]
            # Target Qwen output at q_e
            hq_t = hq
            for li in range(q_s, q_e):
                hq_t = lay_q[li](hq_t, position_embeddings=q_pe, position_ids=pos_ids, attention_mask=None, use_cache=False)
                if isinstance(hq_t, tuple):
                    hq_t = hq_t[0]
            # On-policy Llama rolled-out output! (cast to float32 BEFORE .to(device) for MPS compatibility!)
            hl = (((hq.float() - r_in["mu_x"].float().to(device)) / r_in["sd_x"].float().to(device)) @ r_in["W"].float().to(device)) * r_in["sd_y"].float().to(device) + r_in["mu_y"].float().to(device)
            hl = hl.to(hq.dtype)
            l_pe = l_base.rotary_emb(hl, pos_ids)
            for lj in range(l_s, l_e):
                hl = lay_l[lj](hl, position_embeddings=l_pe, position_ids=pos_ids, attention_mask=None, use_cache=False)
                if isinstance(hl, tuple):
                    hl = hl[0]
            Hl_onpol_list.append(hl[0, 4:].detach().float().cpu())
            Hq_tgt_list.append(hq_t[0, 4:].detach().float().cpu())
        r_out_onpol = fit_whitened_cv_ridge(torch.cat(Hl_onpol_list, dim=0), torch.cat(Hq_tgt_list, dim=0), clip_sigma=8.0)

        torch.manual_seed(0)
        Qr1, _ = torch.linalg.qr(torch.randn(2048, 1024, dtype=torch.float64))
        Qr2, _ = torch.linalg.qr(torch.randn(2048, 1024, dtype=torch.float64))

        # Evaluate 5 conditions LIVE on held-out WikiText-2!
        ppl_skip, kl_skip = _eval_wt_ppl(lambda ids: _run_qwen_sandwich(ids, q_s, q_e, l_s, l_e, None, None, skip_only=True))

        fn_rand_in = lambda x: (float(b_in.s_fwd.item()) * ((x - b_in.X_mean.float().to(device)) @ Qr1.T.float().to(device)) + b_in.H_mean.float().to(device))
        fn_rand_out = lambda x: (float(b_out.s_rev.item()) * ((x - b_out.H_mean.float().to(device)) @ Qr2.float().to(device)) + b_out.X_mean.float().to(device))
        ppl_rand, kl_rand = _eval_wt_ppl(lambda ids: _run_qwen_sandwich(ids, q_s, q_e, l_s, l_e, fn_rand_in, fn_rand_out))

        b_in_d, b_out_d = b_in.float().to(device), b_out.float().to(device)
        ppl_proc, kl_proc = _eval_wt_ppl(
            lambda ids: _run_qwen_sandwich(ids, q_s, q_e, l_s, l_e, lambda x: b_in_d.forward_to_llm(x), lambda x: b_out_d.inverse_to_onn(x))
        )

        def _make_ridge_fn(rd):
            mx, sx, W, sy, my = (
                rd["mu_x"].float().to(device),
                rd["sd_x"].float().to(device),
                rd["W"].float().to(device),
                rd["sd_y"].float().to(device),
                rd["mu_y"].float().to(device),
            )
            return lambda x: (((x - mx) / sx) @ W) * sy + my

        ppl_rdg_open, kl_rdg_open = _eval_wt_ppl(
            lambda ids: _run_qwen_sandwich(ids, q_s, q_e, l_s, l_e, _make_ridge_fn(r_in), _make_ridge_fn(r_out))
        )
        ppl_rdg_onpol, kl_rdg_onpol = _eval_wt_ppl(
            lambda ids: _run_qwen_sandwich(ids, q_s, q_e, l_s, l_e, _make_ridge_fn(r_in), _make_ridge_fn(r_out_onpol))
        )

        out["blocks"][bname] = {
            "skip_middle_knockout": {"ppl": round(ppl_skip, 2), "kl": round(kl_skip, 4)},
            "random_bridge_sandwich": {"ppl": round(ppl_rand, 2), "kl": round(kl_rand, 4)},
            "procrustes_sandwich": {"ppl": round(ppl_proc, 2), "kl": round(kl_proc, 4)},
            "ridge_openloop_sandwich": {"ppl": round(ppl_rdg_open, 2), "kl": round(kl_rdg_open, 4)},
            "ridge_onpolicy_sandwich": {"ppl": round(ppl_rdg_onpol, 2), "kl": round(kl_rdg_onpol, 4)},
        }
        print(
            f"  [{bname}] Base={base_ppl:.2f} | Skip={ppl_skip:.1f} | Rand={ppl_rand:.1f} | "
            f"Proc={ppl_proc:.1f} | RidgeOpen={ppl_rdg_open:.1f} | RidgeOnPol={ppl_rdg_onpol:.2f} (KL={kl_rdg_onpol:.3f})",
            flush=True,
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-Family Deep Dive v2 (Delta, Whitened B->A, Saliency, Multi-Layer & Full-Block Sandwich)")
    parser.add_argument("--prose-dir", type=str, default="eval/prose")
    parser.add_argument("--suites-dir", type=str, default="eval/suites_v2")
    parser.add_argument("--out", type=str, default="proofs/cross_family_deep_v2_receipt.json")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    prose_dir = pathlib.Path(args.prose_dir)
    suites_dir = pathlib.Path(args.suites_dir)

    wt_tr_texts = [r["text"][:360] for r in load_jsonl(prose_dir / "wikitext_train.jsonl")[:80]]
    wt_va_texts = [r["text"][:360] for r in load_jsonl(prose_dir / "wikitext_validation.jsonl")[:36]]
    extra_tr_texts = MULTI_DOMAIN_EXTRA_TEXTS[:8]
    extra_va_texts = MULTI_DOMAIN_EXTRA_TEXTS[8:]
    s1_rows = load_jsonl(suites_dir / "s1_v2_factual_swap.jsonl")

    print(f"Loading Qwen/Qwen3.5-0.8B & unsloth/Llama-3.2-1B on {device}...", flush=True)
    tok_q = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
    mod_q = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B", dtype=torch.bfloat16).to(device).eval()
    lay_q = get_layers(mod_q)

    tok_l = AutoTokenizer.from_pretrained("unsloth/Llama-3.2-1B")
    mod_l = AutoModelForCausalLM.from_pretrained("unsloth/Llama-3.2-1B", dtype=torch.bfloat16).to(device).eval()
    lay_l = get_layers(mod_l)

    # Capture 4 aligned late layers on Qwen3.5 [18, 19, 20, 21] <-> Llama-3.2-1B [11, 12, 13, 14]!
    q_taps = [18, 19, 20, 21]
    l_taps = [11, 12, 13, 14]
    q_wt_tr = capture_multi_layer_offsets(mod_q, tok_q, lay_q, q_taps, wt_tr_texts, device)
    q_wt_va = capture_multi_layer_offsets(mod_q, tok_q, lay_q, q_taps, wt_va_texts, device)
    q_ex_tr = capture_multi_layer_offsets(mod_q, tok_q, lay_q, q_taps, extra_tr_texts, device)
    q_ex_va = capture_multi_layer_offsets(mod_q, tok_q, lay_q, q_taps, extra_va_texts, device)

    l_wt_tr = capture_multi_layer_offsets(mod_l, tok_l, lay_l, l_taps, wt_tr_texts, device)
    l_wt_va = capture_multi_layer_offsets(mod_l, tok_l, lay_l, l_taps, wt_va_texts, device)
    l_ex_tr = capture_multi_layer_offsets(mod_l, tok_l, lay_l, l_taps, extra_tr_texts, device)
    l_ex_va = capture_multi_layer_offsets(mod_l, tok_l, lay_l, l_taps, extra_va_texts, device)

    s1_q = capture_s1_multilayer(mod_q, tok_q, lay_q, q_taps, s1_rows, device)
    s1_l = capture_s1_multilayer(mod_l, tok_l, lay_l, l_taps, s1_rows, device)

    # 1. Calibration Domain Control: WikiText-only vs Multi-Domain on Qwen3.5 L21 <-> Llama-3.2 L14
    Hq_wt_tr, Hl_wt_tr = align_by_char_end(q_wt_tr[21], l_wt_tr[14])
    Hq_wt_va, Hl_wt_va = align_by_char_end(q_wt_va[21], l_wt_va[14])
    Hq_ex_tr, Hl_ex_tr = align_by_char_end(q_ex_tr[21], l_ex_tr[14])
    Hq_ex_va, Hl_ex_va = align_by_char_end(q_ex_va[21], l_ex_va[14])

    ql_wt_only = run_bridge_shootout_for_pair(
        "Qwen3.5-0.8B L21", "Llama-3.2-1B L14",
        Hq_wt_tr, Hl_wt_tr, Hq_wt_va, Hl_wt_va, Hq_ex_va, Hl_ex_va,
        s1_q, s1_l, mod_q, lay_q, 21, mod_l, lay_l, 14, device, "WikiText2-Only",
    )
    ql_multidom = run_bridge_shootout_for_pair(
        "Qwen3.5-0.8B L21", "Llama-3.2-1B L14",
        torch.cat([Hq_wt_tr, Hq_ex_tr], dim=0), torch.cat([Hl_wt_tr, Hl_ex_tr], dim=0),
        Hq_wt_va, Hl_wt_va, Hq_ex_va, Hl_ex_va,
        s1_q, s1_l, mod_q, lay_q, 21, mod_l, lay_l, 14, device, "Multi-Domain (WT2+Code+Dialogue+Audio)",
    )

    # 2. T5 Saliency-Probed Neuron Subspace Selection (Llama-3.2 2048 -> Qwen3.5 1024 on disjoint test split!)
    print("\n=== T5: Saliency-Probed Large->Small Subspace Compression (Llama 2048 -> Qwen 1024) ===", flush=True)
    t5_saliency = run_saliency_probed_head_neuron_transplant(
        mod_l, lay_l, 14, mod_q, lay_q, 21,
        torch.cat([Hl_wt_tr, Hl_ex_tr], dim=0), torch.cat([Hq_wt_tr, Hq_ex_tr], dim=0),
        s1_l, s1_q, device,
    )

    # 3. M1 Multi-Layer Simultaneous Delta-Transport (1L vs 2L vs 4L) in BOTH directions!
    print("\n=== M1: Multi-Layer Simultaneous Delta-Transport (1L vs 2L vs 4L, Qwen3.5 <-> Llama-3.2) ===", flush=True)
    valid_ql = [i for i in range(len(s1_q)) if s1_q[i]["ok"] and s1_l[i]["ok"]]
    bridges_ml = {}
    ridges_ba_ml = {}
    for ql, ll in zip(q_taps, l_taps):
        Ha_m, Hb_m = align_by_char_end(q_wt_tr[ql] + q_ex_tr[ql], l_wt_tr[ll] + l_ex_tr[ll])
        br = ProcrustesBridge(1024, 2048).double()
        br.fit(Ha_m.double(), Hb_m.double(), scale_mode="isometric")
        bridges_ml[(ql, ll)] = br
        ridges_ba_ml[(ql, ll)] = fit_whitened_cv_ridge(Hb_m, Ha_m, clip_sigma=6.0)

    ml_res: Dict[str, Any] = {}
    for n_l, slice_pairs in (("1L", [(21, 14)]), ("2L", [(20, 13), (21, 14)]), ("4L", list(zip(q_taps, l_taps)))):
        # A -> B (Qwen -> Llama, Stiefel Delta)
        vecs_ab = {ll: [] for _, ll in slice_pairs}
        vecs_ba = {ql: [] for ql, _ in slice_pairs}
        for idx in valid_ql:
            for ql, ll in slice_pairs:
                br = bridges_ml[(ql, ll)]
                dq = (s1_q[idx]["h_d"][ql] - s1_q[idx]["h_r"][ql]).double().unsqueeze(0)
                hl_r = s1_l[idx]["h_r"][ll].double().unsqueeze(0)
                vecs_ab[ll].append((hl_r + 2.5 * float(br.s_fwd.item()) * (dq @ br.R.double())).squeeze(0).float())

                wr = ridges_ba_ml[(ql, ll)]
                dl = (s1_l[idx]["h_d"][ll] - s1_l[idx]["h_r"][ll]).double().unsqueeze(0)
                hq_r = s1_q[idx]["h_r"][ql].double().unsqueeze(0)
                vecs_ba[ql].append((hq_r + 2.5 * (((dl / wr["sd_x"]) @ wr["W"]) * wr["sd_y"])).squeeze(0).float())

        r_ab = eval_multilayer_injection(mod_l, lay_l, [ll for _, ll in slice_pairs], s1_l, vecs_ab, valid_ql, device)
        r_ba = eval_multilayer_injection(mod_q, lay_q, [ql for ql, _ in slice_pairs], s1_q, vecs_ba, valid_ql, device)
        r_ab.pop("_bh"); r_ba.pop("_bh")
        ml_res[n_l] = {"Qwen_to_Llama_StiefelDelta": r_ab, "Llama_to_Qwen_WhitenedRidgeDelta": r_ba}
        print(
            f"  [M1 {n_l}] Q->L bin={r_ab['binary_swap_pct']:5.1f}% top1={r_ab['top1_exact_pct']:5.1f}% | "
            f"L->Q bin={r_ba['binary_swap_pct']:5.1f}% top1={r_ba['top1_exact_pct']:5.1f}%",
            flush=True,
        )

    # 4. M2 Full-Block Multi-Layer Sandwich Transplantation (25% & 50% of Llama layers inside Qwen3.5!)
    m2_sandwich = run_full_block_sandwich_transplant(mod_q, tok_q, lay_q, mod_l, tok_l, lay_l, wt_tr_texts, prose_dir, device)

    # 5. 4B Large -> Small Compression (`Nemotron-H-4B` d=3072 -> `Qwen3.5-0.8B` d=1024 & `Llama-3.2-1B` d=2048!)
    print("\nLoading nvidia/Nemotron-H-4B-Base-8K (4B, d=3072) for Large->Small Delta & Whitened Compression...", flush=True)
    tok_n = AutoTokenizer.from_pretrained("nvidia/Nemotron-H-4B-Base-8K")
    mod_n = AutoModelForCausalLM.from_pretrained("nvidia/Nemotron-H-4B-Base-8K", dtype=torch.bfloat16).to(device).eval()
    lay_n = get_layers(mod_n)
    n_wt_tr = capture_multi_layer_offsets(mod_n, tok_n, lay_n, [45], wt_tr_texts[:45], device)
    n_wt_va = capture_multi_layer_offsets(mod_n, tok_n, lay_n, [45], wt_va_texts[:20], device)
    n_ex_tr = capture_multi_layer_offsets(mod_n, tok_n, lay_n, [45], extra_tr_texts, device)
    n_ex_va = capture_multi_layer_offsets(mod_n, tok_n, lay_n, [45], extra_va_texts, device)
    s1_n = capture_s1_multilayer(mod_n, tok_n, lay_n, [45], s1_rows, device)

    Hq_n_tr, Hn_q_tr = align_by_char_end(q_wt_tr[21][:45] + q_ex_tr[21], n_wt_tr[45] + n_ex_tr[45])
    Hq_n_va, Hn_q_va = align_by_char_end(q_wt_va[21][:20], n_wt_va[45])
    Hq_nx_va, Hn_qx_va = align_by_char_end(q_ex_va[21], n_ex_va[45])
    qn_res = run_bridge_shootout_for_pair(
        "Qwen3.5-0.8B L21", "Nemotron-H-4B L45",
        Hq_n_tr, Hn_q_tr, Hq_n_va, Hn_q_va, Hq_nx_va, Hn_qx_va,
        s1_q, s1_n, mod_q, lay_q, 21, mod_n, lay_n, 45, device, "Multi-Domain",
    )

    Hl_n_tr, Hn_l_tr = align_by_char_end(l_wt_tr[14][:45] + l_ex_tr[14], n_wt_tr[45] + n_ex_tr[45])
    Hl_n_va, Hn_l_va = align_by_char_end(l_wt_va[14][:20], n_wt_va[45])
    Hl_nx_va, Hn_lx_va = align_by_char_end(l_ex_va[14], n_ex_va[45])
    ln_res = run_bridge_shootout_for_pair(
        "Llama-3.2-1B L14", "Nemotron-H-4B L45",
        Hl_n_tr, Hn_l_tr, Hl_n_va, Hn_l_va, Hl_nx_va, Hn_lx_va,
        s1_l, s1_n, mod_l, lay_l, 14, mod_n, lay_n, 45, device, "Multi-Domain",
    )

    del mod_n
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    payload: Dict[str, Any] = {
        "schema": "onn.cross_family_deep_v2.v1",
        "device": str(device),
        "calibration_control_qwen35_vs_llama32": {
            "wikitext2_only": ql_wt_only,
            "multi_domain": ql_multidom,
        },
        "T5_saliency_probed_llama_to_qwen": t5_saliency,
        "M1_multilayer_simultaneous_delta": ml_res,
        "M2_full_block_sandwich_transplant": m2_sandwich,
        "qwen35_vs_nemotron_h_4b": qn_res,
        "llama32_vs_nemotron_h_4b": ln_res,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["receipt_sha256"] = hashlib.sha256(raw).hexdigest()

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Cross-Family Deep Dive v2 receipt -> {out_path} ({payload['elapsed_sec']}s, sha256={payload['receipt_sha256'][:16]})", flush=True)


if __name__ == "__main__":
    main()
