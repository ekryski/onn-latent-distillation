"""
Audio Modality Universality Test on Real Pretrained Audio Transformers
(`openai/whisper-tiny` d=384 & `openai/whisper-base` d=512).

Tests three core hypotheses from text LLMs directly in the acoustic/audio modality:
  1. Audio Pathway 1 (Cross-Model Isometric Procrustes Transport, `whisper-tiny` L2 <-> `whisper-base` L3):
     - Strictly disjoint multi-harmonic formant + FM-chirp waveforms (train/val/OOD test speakers/pitches)
     - Rectangular Stiefel Procrustes (`R in R^{384 x 512}`), Centered Ridge CV, Random Orthogonal
     - Measures OOD Linear CKA, centered cosine, KNN-10 overlap, AND Zero-Shot Cross-Model Acoustic
       Class Transfer (mapping `whisper-tiny` OOD latents into `whisper-base`'s frozen acoustic probe!).
  2. Audio Pathway 2 & 3 (Encoder Layer-2 MLP Replacement in `whisper-tiny`, 3 seeds, 250 steps):
     - `zero_skip_mlp`, `linear_ridge_cv`, `frozen_onn_twin`, `matched_gelu_mlp` (backprop),
       `sl_asymep_dense_crouzeix` (backprop-free), `sl_phase_rot_affine` (backprop-free),
       and `sl_p3_resolvent_crouzeix` (backprop-free DEQ resolvent).
     - Evaluates OOD layer `R^2`, spliced Whisper encoder final-layer cosine, and downstream frozen
       acoustic classification accuracy!
  3. Audio Phase 5 Streaming Oscillator Shootout (`gdn`, `dlinoss`, `rgdn_2d`, `rgdn_3d`, `rgdn_4d`, 3 seeds):
     - Real `whisper-tiny` acoustic frame sequences (`T=64` frames, `d_k=12, d_v=12, n_heads=4` parity)
       predicting multi-class formant timbre + FM chirp slope (rising / flat / falling) causally!

Usage:
    HF_HUB_OFFLINE=1 .venv/bin/python -m onn_geometry.exp_audio_modality_oscillator \
        --out proofs/audio_modality_oscillator_receipt.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import WhisperFeatureExtractor, WhisperModel

from .procrustes import ProcrustesBridge, centered_cosine, knn_overlap, linear_cka
from .rotational_gdn import MixerKind, OscillatorySequenceMixer
from .stuart_landau import RealWidelyLinearStuartLandau
from .swiglu_resolvent import resolvent_invert


# =============================================================================
# 1. SYNTHETIC MULTI-HARMONIC FORMANT + FM-CHIRP ACOUSTIC BENCHMARK (16 kHz)
# =============================================================================

# 4 vowel-like spectral formant profiles (F1, F2, F3 in Hz)
FORMANT_PROFILES: List[Tuple[str, Tuple[float, float, float]]] = [
    ("vowel_a", (730.0, 1090.0, 2440.0)),
    ("vowel_i", (270.0, 2290.0, 3010.0)),
    ("vowel_u", (300.0, 870.0, 2240.0)),
    ("vowel_e", (530.0, 1840.0, 2480.0)),
]

# 3 FM chirp contours (start -> end pitch multiplier) -> 4 x 3 = 12 distinct acoustic states!
CHIRP_MODES: List[Tuple[str, float]] = [
    ("falling", -0.32),
    ("flat", 0.0),
    ("rising", +0.35),
]


def generate_acoustic_dataset(
    n_samples: int,
    seed: int,
    f0_range: Tuple[float, float],
    sr: int = 16000,
    dur_sec: float = 1.6,
) -> Tuple[List[np.ndarray], List[int], List[int], List[int]]:
    """
    Generate rich multi-harmonic formant-filtered + FM-chirp + AM-modulated acoustic waveforms.
    Returns `(waveforms, vowel_labels, chirp_labels, joint_12class_labels)`.
    Using disjoint `f0_range` for train vs OOD test guarantees strict speaker/pitch generalization!
    """
    rng = np.random.default_rng(seed)
    n_t = int(sr * dur_sec)
    t = np.linspace(0.0, dur_sec, n_t, endpoint=False, dtype=np.float64)
    env = np.sin(np.pi * np.clip(t / dur_sec, 0.0, 1.0)) ** 0.35

    waves: List[np.ndarray] = []
    v_lbls, c_lbls, j_lbls = [], [], []
    for i in range(n_samples):
        v_idx = i % len(FORMANT_PROFILES)
        c_idx = (i // len(FORMANT_PROFILES)) % len(CHIRP_MODES)
        _, (f1, f2, f3) = FORMANT_PROFILES[v_idx]
        _, chirp_slope = CHIRP_MODES[c_idx]

        f0 = float(rng.uniform(f0_range[0], f0_range[1]))
        # Instantaneous frequency f(t) = f0 * (1 + chirp_slope * t / dur)
        # Integrated phase phi(t) = 2*pi * f0 * (t + 0.5 * chirp_slope * t^2 / dur)
        phase0 = 2.0 * np.pi * f0 * (t + 0.5 * chirp_slope * (t ** 2) / dur_sec)
        sig = np.zeros_like(t)
        # Sum harmonics 1..14 weighted by Gaussian formant envelopes around (F1, F2, F3)
        for h in range(1, 15):
            fh = h * f0 * (1.0 + 0.5 * chirp_slope)
            w_form = (
                1.0 * math.exp(-0.5 * ((fh - f1) / 140.0) ** 2)
                + 0.75 * math.exp(-0.5 * ((fh - f2) / 210.0) ** 2)
                + 0.45 * math.exp(-0.5 * ((fh - f3) / 280.0) ** 2)
                + 0.04 / h
            )
            ph_off = float(rng.uniform(0.0, 2.0 * np.pi))
            sig += w_form * np.sin(h * phase0 + ph_off)

        # Gentle vibrato & realistic broadband noise
        am = 1.0 + 0.12 * np.sin(2.0 * np.pi * float(rng.uniform(3.0, 6.5)) * t)
        sig = sig * env * am
        sig = sig / (np.max(np.abs(sig)) + 1e-8)
        sig = sig + rng.normal(0.0, 0.04, size=n_t)
        waves.append(sig.astype(np.float32))
        v_lbls.append(v_idx)
        c_lbls.append(c_idx)
        j_lbls.append(v_idx * len(CHIRP_MODES) + c_idx)
    return waves, v_lbls, c_lbls, j_lbls


@torch.no_grad()
def extract_whisper_encoder_states(
    model: WhisperModel,
    fe: WhisperFeatureExtractor,
    waves: List[np.ndarray],
    device: torch.device,
    layer_idx: int,
    n_active_frames: int = 80,
    batch_size: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Run Whisper encoder and capture:
      - `H_layer` : (N, n_active_frames, D) output of `encoder.layers[layer_idx]`
      - `X_mlp`   : (N, n_active_frames, D) input to `encoder.layers[layer_idx]` MLP (`final_layer_norm` output)
      - `Y_mlp`   : (N, n_active_frames, D) output of `encoder.layers[layer_idx]` MLP (`fc2` output)
      - `H_final` : (N, n_active_frames, D) final `encoder.layer_norm` output
    """
    enc = model.encoder
    tgt_layer = enc.layers[layer_idx]
    h_lay_list, x_mlp_list, y_mlp_list, h_fin_list = [], [], [], []

    cap: Dict[str, torch.Tensor] = {}

    def _pre_fc1(_m, args):
        cap["x_mlp"] = args[0][:, :n_active_frames, :].detach().float().cpu()

    def _post_fc2(_m, _args, out):
        cap["y_mlp"] = out[:, :n_active_frames, :].detach().float().cpu()

    def _post_layer(_m, _args, out):
        t_out = out[0] if isinstance(out, tuple) else out
        cap["h_lay"] = t_out[:, :n_active_frames, :].detach().float().cpu()

    h1 = tgt_layer.fc1.register_forward_pre_hook(_pre_fc1)
    h2 = tgt_layer.fc2.register_forward_hook(_post_fc2)
    h3 = tgt_layer.register_forward_hook(_post_layer)
    try:
        for i in range(0, len(waves), batch_size):
            feats = fe(waves[i : i + batch_size], sampling_rate=16000, return_tensors="pt").input_features.to(device)
            enc_out = enc(input_features=feats).last_hidden_state[:, :n_active_frames, :].detach().float().cpu()
            h_lay_list.append(cap["h_lay"])
            x_mlp_list.append(cap["x_mlp"])
            y_mlp_list.append(cap["y_mlp"])
            h_fin_list.append(enc_out)
    finally:
        h1.remove()
        h2.remove()
        h3.remove()

    return (
        torch.cat(h_lay_list, dim=0),
        torch.cat(x_mlp_list, dim=0),
        torch.cat(y_mlp_list, dim=0),
        torch.cat(h_fin_list, dim=0),
    )


def fit_centered_cv_ridge(X_tr: torch.Tensor, Y_tr: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Centered closed-form Ridge with wide 80/20 CV grid over [0.1 .. 5000.0]."""
    X64, Y64 = X_tr.double(), Y_tr.double()
    n = X64.shape[0]
    n_fit = int(0.8 * n)
    Xf, Yf = X64[:n_fit], Y64[:n_fit]
    Xv, Yv = X64[n_fit:], Y64[n_fit:]
    xm, ym = Xf.mean(0, keepdim=True), Yf.mean(0, keepdim=True)
    Xfc, Yfc = Xf - xm, Yf - ym
    XtX = Xfc.T @ Xfc
    XtY = Xfc.T @ Yfc
    eye = torch.eye(X64.shape[1], dtype=torch.float64)

    best_lam, best_mse = 10.0, float("inf")
    for lam in (0.1, 0.5, 2.0, 10.0, 50.0, 250.0, 1000.0, 5000.0):
        W = torch.linalg.solve(XtX + lam * eye, XtY)
        pred = (Xv - xm) @ W + ym
        mse = float((pred - Yv).pow(2).mean().item())
        if mse < best_mse:
            best_mse, best_lam = mse, lam

    # Refit on full train set with best_lam
    xm_a, ym_a = X64.mean(0, keepdim=True), Y64.mean(0, keepdim=True)
    Xac, Yac = X64 - xm_a, Y64 - ym_a
    W_all = torch.linalg.solve(Xac.T @ Xac + best_lam * eye, Xac.T @ Yac)  # (d_in, d_out)
    b_all = (ym_a - xm_a @ W_all).squeeze(0)
    return W_all.T.float(), b_all.float(), best_lam


def fit_linear_probe(X_tr: torch.Tensor, y_tr: torch.Tensor, n_classes: int, steps: int = 250) -> nn.Linear:
    torch.manual_seed(0)
    probe = nn.Linear(X_tr.shape[1], n_classes)
    opt = torch.optim.AdamW(probe.parameters(), lr=2e-2, weight_decay=1e-3)
    for _ in range(steps):
        loss = F.cross_entropy(probe(X_tr), y_tr)
        opt.zero_grad()
        loss.backward()
        opt.step()
    probe.eval()
    return probe


def _stats(vals: Sequence[float]) -> Dict[str, Any]:
    n = len(vals)
    m = sum(vals) / max(1, n)
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / max(1, n - 1)) if n > 1 else 0.0
    return {"mean": round(m, 4), "std": round(sd, 4), "per_seed": [round(v, 4) for v in vals]}


# =============================================================================
# 2. EXPERIMENT A: AUDIO PATHWAY 1 CROSS-MODEL PROCRUSTES (`whisper-tiny` <-> `whisper-base`)
# =============================================================================

def run_audio_pathway1_procrustes(
    H_tiny_tr: torch.Tensor,
    H_base_tr: torch.Tensor,
    H_tiny_te: torch.Tensor,
    H_base_te: torch.Tensor,
    y_tr: torch.Tensor,
    y_te: torch.Tensor,
) -> Dict[str, Any]:
    """
    Rectangular Cross-Model Transport between `whisper-tiny` (d=384) and `whisper-base` (d=512)
    on strictly OOD speaker/pitch range!
    """
    # Pool active audio frames per clip (mean over frames) for utterance-level probe + frame-level Procrustes fit
    X_fr_tr = H_tiny_tr[:, ::4, :].reshape(-1, H_tiny_tr.shape[-1])  # (N*20, 384)
    Y_fr_tr = H_base_tr[:, ::4, :].reshape(-1, H_base_tr.shape[-1])  # (N*20, 512)
    X_fr_te = H_tiny_te[:, ::4, :].reshape(-1, H_tiny_te.shape[-1])
    Y_fr_te = H_base_te[:, ::4, :].reshape(-1, H_base_te.shape[-1])

    # 1. Fit Isometric Procrustes (R in R^{384 x 512}, R R^T = I)
    bridge = ProcrustesBridge(X_fr_tr.shape[1], Y_fr_tr.shape[1]).double()
    fit_stats = bridge.fit(X_fr_tr.double(), Y_fr_tr.double(), scale_mode="isometric")

    # 2. Centered CV Ridge (d=384 -> d=512)
    W_rdg, b_rdg, lam_rdg = fit_centered_cv_ridge(X_fr_tr, Y_fr_tr)

    # 3. Random Orthogonal control (R_rand R_rand^T = I, matched scale & centering)
    torch.manual_seed(42)
    Q_rand, _ = torch.linalg.qr(torch.randn(Y_fr_tr.shape[1], X_fr_tr.shape[1], dtype=torch.float64))
    R_rand = Q_rand.T  # (384, 512)

    def _eval_map(Y_hat_fr: torch.Tensor, Y_hat_clip: torch.Tensor, probe_base: nn.Linear, y_te_t: torch.Tensor) -> Dict[str, Any]:
        # Frame-level geometry metrics on strictly OOD pitch/speaker test set
        sub_n = min(512, Y_fr_te.shape[0])
        cka = float(linear_cka(Y_hat_fr[:sub_n].double(), Y_fr_te[:sub_n].double()))
        ccos = float(centered_cosine(Y_hat_fr.double(), Y_fr_te.double()))
        knn = float(knn_overlap(Y_hat_fr[:sub_n].double(), Y_fr_te[:sub_n].double(), k=10))
        ss_tot = float((Y_fr_te - Y_fr_te.mean(0, keepdim=True)).pow(2).sum().item())
        r2 = 1.0 - float((Y_hat_fr - Y_fr_te).pow(2).sum().item()) / (ss_tot + 1e-12)
        with torch.no_grad():
            acc_12 = float((probe_base(Y_hat_clip.float()).argmax(dim=-1) == y_te_t).float().mean().item())
        return {
            "ood_frame_r2": round(r2, 4),
            "ood_linear_cka": round(cka, 4),
            "ood_centered_cos": round(ccos, 4),
            "ood_knn10_overlap": round(knn, 4),
            "zero_shot_12class_probe_acc_pct": round(100.0 * acc_12, 2),
        }

    # Train a frozen 12-class acoustic probe (4 vowels x 3 FM chirps) STRICTLY on whisper-base train clips!
    U_base_tr = H_base_tr.mean(dim=1)
    U_base_te = H_base_te.mean(dim=1)
    U_tiny_te = H_tiny_te.mean(dim=1)
    probe_base = fit_linear_probe(U_base_tr, y_tr, n_classes=12, steps=300)
    with torch.no_grad():
        oracle_base_acc = float((probe_base(U_base_te).argmax(dim=-1) == y_te).float().mean().item())

    # Evaluate each transport map from whisper-tiny (384) -> whisper-base (512)
    Y_proc_fr = bridge.forward_to_llm(X_fr_te.double()).float()
    Y_proc_clip = bridge.forward_to_llm(U_tiny_te.double()).float()

    Y_rdg_fr = X_fr_te @ W_rdg.T + b_rdg
    Y_rdg_clip = U_tiny_te @ W_rdg.T + b_rdg

    mu_x = bridge.X_mean.double()
    mu_y = bridge.H_mean.double()
    s_fwd = float(bridge.s_fwd.item())
    Y_rand_fr = (s_fwd * ((X_fr_te.double() - mu_x) @ R_rand) + mu_y).float()
    Y_rand_clip = (s_fwd * ((U_tiny_te.double() - mu_x) @ R_rand) + mu_y).float()

    res = {
        "source_model": "openai/whisper-tiny (L2, d=384)",
        "target_model": "openai/whisper-base (L3, d=512)",
        "stiefel_orth_err": fit_stats["stiefel_err"],
        "cv_ridge_lam": lam_rdg,
        "native_whisper_base_probe_oracle_acc_pct": round(100.0 * oracle_base_acc, 2),
        "chance_12class_acc_pct": round(100.0 / 12.0, 2),
        "random_orthogonal": _eval_map(Y_rand_fr, Y_rand_clip, probe_base, y_te),
        "isometric_procrustes": _eval_map(Y_proc_fr, Y_proc_clip, probe_base, y_te),
        "centered_cv_ridge": _eval_map(Y_rdg_fr, Y_rdg_clip, probe_base, y_te),
    }
    print(
        f"[Audio P1 tiny->base] Oracle={res['native_whisper_base_probe_oracle_acc_pct']:.1f}% | "
        f"RandOrth={res['random_orthogonal']['zero_shot_12class_probe_acc_pct']:.1f}% (CKA {res['random_orthogonal']['ood_linear_cka']:.3f}) | "
        f"Procrustes={res['isometric_procrustes']['zero_shot_12class_probe_acc_pct']:.1f}% (CKA {res['isometric_procrustes']['ood_linear_cka']:.3f}) | "
        f"Ridge={res['centered_cv_ridge']['zero_shot_12class_probe_acc_pct']:.1f}% (CKA {res['centered_cv_ridge']['ood_linear_cka']:.3f})",
        flush=True,
    )
    return res


# =============================================================================
# 3. EXPERIMENT B: AUDIO PATHWAY 2 & 3 (`whisper-tiny` L2 MLP REPLACEMENT, 3 SEEDS)
# =============================================================================

def run_audio_pathway2_mlp_replacement(
    model_tiny: WhisperModel,
    fe: WhisperFeatureExtractor,
    waves_te: List[np.ndarray],
    X_tr_raw: torch.Tensor,
    Y_tr_raw: torch.Tensor,
    X_te_raw: torch.Tensor,
    Y_te_raw: torch.Tensor,
    H_fin_tr: torch.Tensor,
    H_fin_te: torch.Tensor,
    y_tr: torch.Tensor,
    y_te: torch.Tensor,
    device: torch.device,
    layer_idx: int = 2,
    seeds: Sequence[int] = (0, 1, 2),
    steps: int = 250,
) -> Dict[str, Any]:
    """
    Replace `whisper-tiny` Encoder Layer-2 GELU MLP (`384 -> 1536 -> 384`) on real audio latents
    and compare matched-parameter backprop MLP, CV Ridge, Frozen-ONN Twin, Backprop-Free AsymEP
    Stuart-Landau (`additive` & `phase_rot` affine), and DEQ Resolvent!
    """
    D = X_tr_raw.shape[-1]  # 384
    N_osc = D // 2  # 192 complex oscillators
    X_tr = X_tr_raw[:, ::2, :].reshape(-1, D)
    Y_tr = Y_tr_raw[:, ::2, :].reshape(-1, D)
    X_te = X_te_raw[:, ::2, :].reshape(-1, D)
    Y_te = Y_te_raw[:, ::2, :].reshape(-1, D)

    x_mu, x_sd = X_tr.mean(0, keepdim=True), X_tr.std(0, keepdim=True).clamp_min(1e-3)
    y_mu, y_sd = Y_tr.mean(0, keepdim=True), Y_tr.std(0, keepdim=True).clamp_min(1e-3)
    Xn_tr, Yn_tr = (X_tr - x_mu) / x_sd, (Y_tr - y_mu) / y_sd
    Xn_te, Yn_te = (X_te - x_mu) / x_sd, (Y_te - y_mu) / y_sd
    ss_tot = float((Y_te - Y_te.mean(0, keepdim=True)).pow(2).sum().item())

    # Frozen downstream 12-class probe on clean `whisper-tiny` final encoder states
    probe_tiny = fit_linear_probe(H_fin_tr.mean(dim=1), y_tr, n_classes=12, steps=300)
    with torch.no_grad():
        base_probe_acc = float((probe_tiny(H_fin_te.mean(dim=1)).argmax(dim=-1) == y_te).float().mean().item())

    # Precompute test input features for fast live splicing into whisper-tiny!
    feats_te = fe(waves_te, sampling_rate=16000, return_tensors="pt").input_features.to(device)
    enc = model_tiny.encoder
    tgt_layer = enc.layers[layer_idx]
    n_fr = H_fin_te.shape[1]

    @torch.no_grad()
    def _eval_spliced(mlp_fn) -> Tuple[float, float]:
        """Splice replacement MLP into whisper-tiny Layer `layer_idx` (active frames) and measure final cosine + probe acc."""
        cap_x: Dict[str, torch.Tensor] = {}

        def _pre(_m, args):
            cap_x["x"] = args[0]

        def _post(_m, _args, out):
            x_in = cap_x["x"]
            # Only replace the active acoustic frames `[:n_fr]` (remaining frames are silent 30s Whisper padding)
            x_act = x_in[:, :n_fr, :]
            B_s, T_s, D_s = x_act.shape
            y_rep = mlp_fn(x_act.reshape(-1, D_s).float().cpu()).to(out.device, out.dtype).view(B_s, T_s, D_s)
            out_new = out.clone()
            out_new[:, :n_fr, :] = y_rep
            return out_new

        h1 = tgt_layer.fc1.register_forward_pre_hook(_pre)
        h2 = tgt_layer.fc2.register_forward_hook(_post)
        try:
            outs = []
            for i in range(0, feats_te.shape[0], 16):
                outs.append(enc(input_features=feats_te[i : i + 16]).last_hidden_state[:, :n_fr, :].float().cpu())
            H_sp = torch.cat(outs, dim=0)
        finally:
            h1.remove()
            h2.remove()
        cos_fin = float(F.cosine_similarity(H_sp.reshape(-1, D), H_fin_te.reshape(-1, D), dim=-1).mean().item())
        acc_sp = float((probe_tiny(H_sp.mean(dim=1)).argmax(dim=-1) == y_te).float().mean().item())
        return cos_fin, 100.0 * acc_sp

    # Deterministic baselines: Zero-Skip & Centered CV Ridge
    r2_zero = 1.0 - float(Y_te.pow(2).sum().item()) / (ss_tot + 1e-12)
    cos_z, acc_z = _eval_spliced(lambda x: torch.zeros_like(x))

    W_rdg, b_rdg, lam_rdg = fit_centered_cv_ridge(X_tr, Y_tr)
    Y_rdg_te = X_te @ W_rdg.T + b_rdg
    r2_rdg = 1.0 - float((Y_rdg_te - Y_te).pow(2).sum().item()) / (ss_tot + 1e-12)
    cos_r, acc_r = _eval_spliced(lambda x: x @ W_rdg.T + b_rdg)

    # 3-Seed learned arms (matched ~147K params = D x D = 384 x 384!)
    arm_names = [
        "frozen_onn_twin",
        "matched_gelu_mlp",
        "sl_asymep_dense_crouzeix",
        "sl_phase_rot_affine",
        "sl_p3_resolvent_crouzeix",
    ]
    rec: Dict[str, Dict[str, List[float]]] = {a: {"r2": [], "cos": [], "acc": []} for a in arm_names}

    # Precompute DEQ resolvent warm-start W_deq from Ridge (scaled safely inside stability disc)
    W_rdg_n, _, _ = fit_centered_cv_ridge(Xn_tr, Yn_tr)
    W_rdg_safe = 0.45 * W_rdg_n / (float(torch.linalg.matrix_norm(W_rdg_n, ord=2).item()) + 1e-8)
    W_deq_init, _ = resolvent_invert(W_rdg_safe.double(), damping=1e-6)
    W_deq_init = W_deq_init.float()

    def _fit_2scalar_affine(S: torch.Tensor, X: torch.Tensor, Y: torch.Tensor) -> Tuple[float, float]:
        s_f, x_f, y_f = S.reshape(-1).double(), X.reshape(-1).double(), Y.reshape(-1).double()
        a11 = float((s_f * s_f).sum().item()) + 1e-6
        a12 = float((s_f * x_f).sum().item())
        a22 = float((x_f * x_f).sum().item()) + 1e-6
        b1 = float((s_f * y_f).sum().item())
        b2 = float((x_f * y_f).sum().item())
        det = a11 * a22 - a12 * a12 + 1e-12
        return (a22 * b1 - a12 * b2) / det, (-a12 * b1 + a11 * b2) / det

    for sd in seeds:
        print(f"  [Audio P2] running seed {sd}...", flush=True)
        rng = torch.Generator().manual_seed(500 + sd)
        # 1. Frozen-ONN Twin
        torch.manual_seed(sd)
        b_fr = RealWidelyLinearStuartLandau(N=N_osc, gamma_leak=1.0, mu_init=-0.05, omega_scale=0.15, beta_cubic=0.25, init_spectral_scale=0.35)
        with torch.no_grad():
            S_tr_f, _, _ = b_fr.solve_free(Xn_tr, max_iter=30, tol=1e-5)
            S_te_f, _, _ = b_fr.solve_free(Xn_te, max_iter=30, tol=1e-5)
            W_fr, bf_c, _ = fit_centered_cv_ridge(S_tr_f, Y_tr)
            r2_f = 1.0 - float((S_te_f @ W_fr.T + bf_c - Y_te).pow(2).sum().item()) / (ss_tot + 1e-12)
        cos_f, acc_f = _eval_spliced(lambda x, _b=b_fr, _W=W_fr, _bc=bf_c: _b.solve_free((x - x_mu) / x_sd, max_iter=25, tol=1e-4)[0] @ _W.T + _bc)
        rec["frozen_onn_twin"]["r2"].append(r2_f)
        rec["frozen_onn_twin"]["cos"].append(cos_f)
        rec["frozen_onn_twin"]["acc"].append(acc_f)

        # 2. Matched-parameter backprop GELU MLP (384 -> 192 -> 384 = 147,840 params ~= 384^2 = 147,456!)
        torch.manual_seed(sd)
        mlp_g = nn.Sequential(nn.Linear(D, D // 2), nn.GELU(), nn.Linear(D // 2, D))
        opt_g = torch.optim.AdamW(mlp_g.parameters(), lr=3e-3, weight_decay=1e-4)
        for _ in range(steps):
            idx = torch.randint(0, Xn_tr.shape[0], (64,), generator=rng)
            loss = F.mse_loss(mlp_g(Xn_tr[idx]), Yn_tr[idx])
            opt_g.zero_grad()
            loss.backward()
            opt_g.step()
        mlp_g.eval()
        with torch.no_grad():
            Yp_g = mlp_g(Xn_te) * y_sd + y_mu
            r2_g = 1.0 - float((Yp_g - Y_te).pow(2).sum().item()) / (ss_tot + 1e-12)
        cos_g, acc_g = _eval_spliced(lambda x, _m=mlp_g: _m((x - x_mu) / x_sd) * y_sd + y_mu)
        rec["matched_gelu_mlp"]["r2"].append(r2_g)
        rec["matched_gelu_mlp"]["cos"].append(cos_g)
        rec["matched_gelu_mlp"]["acc"].append(acc_g)

        # 3, 4, 5. Backprop-Free Centered AsymEP oscillators:
        #   - sl_asymep_dense_crouzeix (`additive`, 2-scalar affine readout)
        #   - sl_phase_rot_affine (`phase_rot`, 2-scalar affine readout)
        #   - sl_p3_resolvent_crouzeix (`additive` + DEQ Resolvent warm-start, 2-scalar affine readout)
        for a_name, inj_mode, use_res in (
            ("sl_asymep_dense_crouzeix", "additive", False),
            ("sl_phase_rot_affine", "phase_rot", False),
            ("sl_p3_resolvent_crouzeix", "additive", True),
        ):
            torch.manual_seed(sd)
            bank = RealWidelyLinearStuartLandau(
                N=N_osc,
                gamma_leak=1.0,
                mu_init=-0.05,
                omega_scale=0.15,
                beta_cubic=0.25,
                init_spectral_scale=0.35,
                injection_mode=inj_mode,  # type: ignore[arg-type]
            )
            if use_res:
                with torch.no_grad():
                    bank.W_real.copy_(W_deq_init)
                    bank.W0.copy_(W_deq_init)

            a_sc, b_sc = 1.0, 0.0
            lr_ep = 0.08
            for st in range(steps):
                idx = torch.randint(0, Xn_tr.shape[0], (64,), generator=rng)
                xb, yb = Xn_tr[idx], Yn_tr[idx]
                s_st, _, _ = bank.solve_free(xb, max_iter=20, tol=1e-4)
                if st % 25 == 0:
                    a_sc, b_sc = _fit_2scalar_affine(s_st, xb, yb)
                pred_b = a_sc * s_st + b_sc * xb
                grad_s = (pred_b - yb) * a_sc / float(xb.shape[0])
                grads, _, _ = bank.compute_asymep_grads(s_st, xb, grad_s, beta_nudge=2e-3, mode="centered_asymep", tol=1e-4)
                with torch.no_grad():
                    bank.W_real.sub_(lr_ep * grads["W_real"])
                    bank.mu.sub_(0.5 * lr_ep * grads["mu"])
                    bank.omega.sub_(0.5 * lr_ep * grads["omega"])
                    # Complete Crouzeix stability cap w(W) <= 0.90 (checked every 10 steps & final step)
                    if (st + 1) % 10 == 0 or st == steps - 1:
                        w_cur = bank.estimate_numerical_radius(bank.W_real.double(), n_angles=12)
                        if w_cur > 0.90:
                            bank.W_real.mul_(0.90 / w_cur)
                    bank.mu.clamp_(-1.5, 0.25)

            with torch.no_grad():
                S_tr_e, _, _ = bank.solve_free(Xn_tr, max_iter=30, tol=1e-5)
                a_sc, b_sc = _fit_2scalar_affine(S_tr_e, Xn_tr, Yn_tr)
                S_te_e, _, _ = bank.solve_free(Xn_te, max_iter=30, tol=1e-5)
                Yp_e = (a_sc * S_te_e + b_sc * Xn_te) * y_sd + y_mu
                r2_e = 1.0 - float((Yp_e - Y_te).pow(2).sum().item()) / (ss_tot + 1e-12)
            cos_e, acc_e = _eval_spliced(
                lambda x, _bk=bank, _a=a_sc, _b=b_sc: (_a * _bk.solve_free((x - x_mu) / x_sd, max_iter=25, tol=1e-4)[0] + _b * ((x - x_mu) / x_sd)) * y_sd + y_mu
            )
            rec[a_name]["r2"].append(r2_e)
            rec[a_name]["cos"].append(cos_e)
            rec[a_name]["acc"].append(acc_e)

    out: Dict[str, Any] = {
        "model": "openai/whisper-tiny",
        "replaced_layer": f"encoder.layers[{layer_idx}].mlp (384 -> 1536 -> 384)",
        "native_whisper_tiny_12class_acc_pct": round(100.0 * base_probe_acc, 2),
        "deterministic_baselines": {
            "zero_skip_mlp": {"ood_r2": round(r2_zero, 4), "spliced_final_cos": round(cos_z, 5), "spliced_12class_acc_pct": round(acc_z, 2)},
            "linear_ridge_cv": {"cv_lam": lam_rdg, "ood_r2": round(r2_rdg, 4), "spliced_final_cos": round(cos_r, 5), "spliced_12class_acc_pct": round(acc_r, 2)},
        },
        "three_seed_arms": {},
    }
    for a_name in arm_names:
        out["three_seed_arms"][a_name] = {
            "ood_r2": _stats(rec[a_name]["r2"]),
            "spliced_final_cos": _stats(rec[a_name]["cos"]),
            "spliced_12class_acc_pct": _stats(rec[a_name]["acc"]),
        }
        print(
            f"[Audio P2 {a_name:24s}] R2={out['three_seed_arms'][a_name]['ood_r2']['mean']:+.4f} ± {out['three_seed_arms'][a_name]['ood_r2']['std']:.4f} | "
            f"cos={out['three_seed_arms'][a_name]['spliced_final_cos']['mean']:.4f} | "
            f"probe={out['three_seed_arms'][a_name]['spliced_12class_acc_pct']['mean']:.1f}%",
            flush=True,
        )
    return out


# =============================================================================
# 4. EXPERIMENT C: AUDIO PHASE 5 STREAMING OSCILLATOR SHOOTOUT ON WHISPER FRAMES
# =============================================================================

def run_audio_phase5_streaming_shootout(
    H_tr: torch.Tensor,
    H_te: torch.Tensor,
    y_tr: torch.Tensor,
    y_te: torch.Tensor,
    seeds: Sequence[int] = (0, 1, 2),
    steps: int = 220,
) -> Dict[str, Any]:
    """
    Causal streaming 12-class acoustic state classification (4 vowels x 3 FM chirps) directly over
    real `whisper-tiny` L2 frame sequences `(N, T=40, d=384)` projected to `d_model=48`, comparing
    `gdn`, `dlinoss`, `rgdn_2d`, `rgdn_3d`, and `rgdn_4d` at strict head parity (`n_heads=4, d_k=12, d_v=12`).
    """
    # Subsample 40 causal frames covering the 1.6s utterance
    X_tr = H_tr[:, :80:2, :]  # (N_tr, 40, 384)
    X_te = H_te[:, :80:2, :]  # (N_te, 40, 384)
    mu, sd = X_tr.mean((0, 1), keepdim=True), X_tr.std((0, 1), keepdim=True).clamp_min(1e-3)
    X_tr, X_te = (X_tr - mu) / sd, (X_te - mu) / sd

    mixers: List[MixerKind] = ["gdn", "dlinoss", "rgdn_2d", "rgdn_3d", "rgdn_4d"]
    out: Dict[str, Any] = {"seq_len_frames": int(X_tr.shape[1]), "n_classes": 12, "arms": {}}

    for kind in mixers:
        accs = []
        n_params = 0
        for sd_i in seeds:
            torch.manual_seed(sd_i)
            in_proj = nn.Linear(X_tr.shape[-1], 48)
            mixer = OscillatorySequenceMixer(d_model=48, n_heads=4, d_k=12, d_v=12, kind=kind, gate_kind="soft", max_alpha=0.995)
            head = nn.Sequential(nn.LayerNorm(48), nn.Linear(48, 12))
            mdl = nn.ModuleList([in_proj, mixer, head])
            n_params = sum(p.numel() for p in mdl.parameters())
            opt = torch.optim.AdamW(mdl.parameters(), lr=4e-3, weight_decay=1e-3)
            rng = torch.Generator().manual_seed(700 + sd_i)
            mdl.train()
            for _ in range(steps):
                idx = torch.randint(0, X_tr.shape[0], (32,), generator=rng)
                z = in_proj(X_tr[idx])
                y_seq, _ = mixer(z)
                logits = head(y_seq[:, -1])
                loss = F.cross_entropy(logits, y_tr[idx])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
            mdl.eval()
            with torch.no_grad():
                y_seq_te, _ = mixer(in_proj(X_te))
                preds = head(y_seq_te[:, -1]).argmax(dim=-1)
                accs.append(100.0 * float((preds == y_te).float().mean().item()))
        out["arms"][kind] = {"n_params": n_params, "ood_12class_acc_pct": _stats(accs)}
        print(
            f"[Audio Phase5 {kind:8s}] params={n_params:5d} | OOD 12-class acc = "
            f"{out['arms'][kind]['ood_12class_acc_pct']['mean']:5.1f}% ± {out['arms'][kind]['ood_12class_acc_pct']['std']:.1f}%",
            flush=True,
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Audio Modality Universality Test on Real Whisper Encoders")
    parser.add_argument("--out", type=str, default="proofs/audio_modality_oscillator_receipt.json")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Loading openai/whisper-tiny & openai/whisper-base on {device}...", flush=True)
    fe = WhisperFeatureExtractor.from_pretrained("openai/whisper-tiny")
    m_tiny = WhisperModel.from_pretrained("openai/whisper-tiny").to(device).eval()
    m_base = WhisperModel.from_pretrained("openai/whisper-base").to(device).eval()

    # Strictly disjoint pitch/speaker ranges between train (130-260 Hz) and OOD test (280-430 Hz)!
    waves_tr, _, _, y_tr_l = generate_acoustic_dataset(n_samples=96, seed=101, f0_range=(130.0, 260.0))
    waves_te, _, _, y_te_l = generate_acoustic_dataset(n_samples=60, seed=202, f0_range=(280.0, 430.0))
    y_tr = torch.tensor(y_tr_l, dtype=torch.long)
    y_te = torch.tensor(y_te_l, dtype=torch.long)

    print("Extracting Whisper-tiny (L2) and Whisper-base (L3) acoustic representations...", flush=True)
    H_t_tr, X_t_tr, Y_t_tr, Hfin_t_tr = extract_whisper_encoder_states(m_tiny, fe, waves_tr, device, layer_idx=2)
    H_t_te, X_t_te, Y_t_te, Hfin_t_te = extract_whisper_encoder_states(m_tiny, fe, waves_te, device, layer_idx=2)
    H_b_tr, _, _, _ = extract_whisper_encoder_states(m_base, fe, waves_tr, device, layer_idx=3)
    H_b_te, _, _, _ = extract_whisper_encoder_states(m_base, fe, waves_te, device, layer_idx=3)

    p1 = run_audio_pathway1_procrustes(H_t_tr, H_b_tr, H_t_te, H_b_te, y_tr, y_te)
    p2 = run_audio_pathway2_mlp_replacement(
        m_tiny, fe, waves_te, X_t_tr, Y_t_tr, X_t_te, Y_t_te, Hfin_t_tr, Hfin_t_te, y_tr, y_te, device, layer_idx=2, seeds=args.seeds
    )
    p5 = run_audio_phase5_streaming_shootout(H_t_tr, H_t_te, y_tr, y_te, seeds=args.seeds)

    payload: Dict[str, Any] = {
        "schema": "onn.audio_modality_universality.v1",
        "device": str(device),
        "seeds": args.seeds,
        "dataset": {
            "n_train_clips": len(waves_tr),
            "n_ood_test_clips": len(waves_te),
            "train_f0_hz_range": [130.0, 260.0],
            "ood_test_f0_hz_range": [280.0, 430.0],
            "classes": "4 vowel formants x 3 FM chirp contours = 12 acoustic states",
        },
        "A_audio_pathway1_cross_model_procrustes": p1,
        "B_audio_pathway2_whisper_mlp_replacement": p2,
        "C_audio_phase5_streaming_oscillator_shootout": p5,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["receipt_sha256"] = hashlib.sha256(raw).hexdigest()

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Audio Modality Universality receipt -> {out_path} ({payload['elapsed_sec']}s, sha256={payload['receipt_sha256'][:16]})", flush=True)


if __name__ == "__main__":
    main()
