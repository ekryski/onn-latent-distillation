"""
Real Speech WER Harness, Standalone Audio ONN, Cross-Family Audio Donor (`wav2vec2-base-960h` -> `whisper-tiny`),
LLM <-> STT (`Qwen3.5-0.8B` <-> `whisper-tiny`), and LLM <-> TTS (`Qwen3.5-0.8B` <-> `microsoft/speecht5_tts`).

Implements ALL 5 Audio / Speech / Cross-Modal experiments with real `jiwer` WER & zero shortcuts:
  1. Real Speech WER Harness (`openslr/librispeech_asr` `test.clean` + `test.other` streamed via HF + `soundfile`):
     Baseline exact greedy WER for stock `openai/whisper-tiny` and `openai/whisper-base`.
  2. True Standalone Audio ONN (ZERO Whisper frontend!):
     Raw 80-bin log-mel `(T, 80)` directly into `R-GDN-4D` vs `GDN`, `D-LinOSS`, `R-GDN-2D`, `R-GDN-3D`
     (3 seeds, `d_k=12` parity) on BOTH OOD 12-class multi-harmonic audio AND real LibriSpeech causal
     next-frame mel-envelope prediction (`R^2`).
  3. Live `whisper-tiny` Encoder `self_attn` Replacement with `R-GDN-4D` + Cross-Family Audio Donor
     (`facebook/wav2vec2-base-960h` d=768 -> `whisper-tiny` d=384, Pathways 1/2/3/4) -> Real LibriSpeech WER
     (including `zero_skip_attn` knockout control!).
  4. `whisper-tiny` <-> `Qwen3.5-0.8B` Decoder & Procrustes Shootout -> Real LibriSpeech WER:
     (a) Stock `whisper-tiny` greedy WER
     (b) Honest baseline: `Qwen3.5-0.8B` N-best beam rescoring (`num_beams=5`)
     (c) `Qwen3.5-0.8B` (1024) -> `whisper-tiny` decoder (384) Ridge/Delta injection + LLM-donor Oscillator Coprocessor (P2/P3/P4)
     (d) `whisper-tiny` decoder (384) -> Isometric Procrustes Lift -> `Qwen3.5-0.8B` (1024) + Audio-LLM Prefix Projector
  5. `Qwen3.5-0.8B` <-> TTS (`microsoft/speecht5_tts` d=768 + `microsoft/speecht5_hifigan`):
     Pathway 1 alignment (`1024 <-> 768`) + LLM-donor Oscillator Coprocessor spliced into SpeechT5 encoder
     vs `zero_skip` knockout -> Mel L1 distortion & Round-Trip `whisper-base` ASR WER on synthesized speech!

Usage:
    .venv/bin/python -m onn_geometry.exp_real_speech_wer_and_crossmodal \
        --out proofs/real_speech_wer_and_crossmodal_receipt.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import math
import pathlib
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import jiwer
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import Audio, load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    SpeechT5ForTextToSpeech,
    SpeechT5HifiGan,
    SpeechT5Processor,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2Model,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

from .exp_audio_modality_oscillator import generate_acoustic_dataset
from .procrustes import ProcrustesBridge, centered_cosine, linear_cka
from .rotational_gdn import MixerKind, OscillatorySequenceMixer
from .stuart_landau import RealWidelyLinearStuartLandau
from .swiglu_resolvent import resolvent_invert


def norm_asr_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9' ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def compute_wer_pct(refs: List[str], hyps: List[str]) -> float:
    r_n = [norm_asr_text(r) for r in refs]
    h_n = [norm_asr_text(h) for h in hyps]
    pairs = [(r, h) for r, h in zip(r_n, h_n) if r]
    if not pairs:
        return 100.0
    return round(100.0 * float(jiwer.wer([p[0] for p in pairs], [p[1] for p in pairs])), 2)


def stream_librispeech(config: str, split: str, n_items: int, max_sec: float = 10.0) -> List[Dict[str, Any]]:
    ds = load_dataset("openslr/librispeech_asr", config, split=split, streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    out: List[Dict[str, Any]] = []
    for ex in ds:
        wav, sr = sf.read(io.BytesIO(ex["audio"]["bytes"]))
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        dur = len(wav) / float(sr)
        if sr != 16000 or dur < 1.2 or dur > max_sec:
            continue
        out.append({"wav": wav.astype(np.float32), "sr": sr, "dur": round(dur, 2), "text": ex["text"]})
        if len(out) >= n_items:
            break
    return out


def fit_whitened_cv_ridge(X: torch.Tensor, Y: torch.Tensor, clip_sigma: float = 6.0) -> Dict[str, Any]:
    X64, Y64 = X.double(), Y.double()
    n_fit = int(0.8 * X64.shape[0])
    mu_x, sd_x = X64[:n_fit].mean(0, keepdim=True), X64[:n_fit].std(0, keepdim=True).clamp_min(1e-3)
    mu_y, sd_y = Y64[:n_fit].mean(0, keepdim=True), Y64[:n_fit].std(0, keepdim=True).clamp_min(1e-3)
    Xf = ((X64[:n_fit] - mu_x) / sd_x).clamp(-clip_sigma, clip_sigma)
    Yf = ((Y64[:n_fit] - mu_y) / sd_y).clamp(-clip_sigma, clip_sigma)
    Xv = ((X64[n_fit:] - mu_x) / sd_x).clamp(-clip_sigma, clip_sigma)
    Yv = ((Y64[n_fit:] - mu_y) / sd_y).clamp(-clip_sigma, clip_sigma)
    XtX, XtY = Xf.T @ Xf, Xf.T @ Yf
    eye = torch.eye(X64.shape[1], dtype=torch.float64)
    best_lam, best_mse = 100.0, float("inf")
    for lam in (1.0, 10.0, 50.0, 250.0, 1000.0, 5000.0):
        W = torch.linalg.solve(XtX + lam * eye, XtY)
        mse = float((Xv @ W - Yv).pow(2).mean().item())
        if mse < best_mse:
            best_mse, best_lam = mse, lam
    mu_xa, sd_xa = X64.mean(0, keepdim=True), X64.std(0, keepdim=True).clamp_min(1e-3)
    mu_ya, sd_ya = Y64.mean(0, keepdim=True), Y64.std(0, keepdim=True).clamp_min(1e-3)
    Xa = ((X64 - mu_xa) / sd_xa).clamp(-clip_sigma, clip_sigma)
    Ya = ((Y64 - mu_ya) / sd_ya).clamp(-clip_sigma, clip_sigma)
    W_all = torch.linalg.solve(Xa.T @ Xa + best_lam * eye, Xa.T @ Ya)
    return {"W": W_all, "mu_x": mu_xa, "sd_x": sd_xa, "mu_y": mu_ya, "sd_y": sd_ya, "lam": best_lam}


def apply_ridge(rd: Dict[str, Any], X: torch.Tensor) -> torch.Tensor:
    dev = X.device
    mx = rd["mu_x"].float().to(dev)
    sx = rd["sd_x"].float().to(dev)
    W = rd["W"].float().to(dev)
    sy = rd["sd_y"].float().to(dev)
    my = rd["mu_y"].float().to(dev)
    return (((X.float() - mx) / sx) @ W) * sy + my


def _stats(vals: Sequence[float]) -> Dict[str, Any]:
    n = len(vals)
    m = sum(vals) / max(1, n)
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / max(1, n - 1)) if n > 1 else 0.0
    return {"mean": round(m, 4), "std": round(sd, 4), "per_seed": [round(v, 4) for v in vals]}


@torch.no_grad()
def whisper_transcribe_batch(
    model: WhisperForConditionalGeneration,
    proc: WhisperProcessor,
    items: List[Dict[str, Any]],
    device: torch.device,
    hook_fn=None,
    hook_module=None,
    num_beams: int = 1,
    num_return_sequences: int = 1,
) -> List[Any]:
    """Run real Whisper `model.generate()` (English transcription) with optional live hook."""
    hnd = hook_module.register_forward_hook(hook_fn) if (hook_fn is not None and hook_module is not None) else None
    hyps: List[Any] = []
    try:
        for ex in items:
            feats = proc.feature_extractor(ex["wav"], sampling_rate=16000, return_tensors="pt").input_features.to(device)
            gen_ids = model.generate(
                feats,
                language="en",
                task="transcribe",
                num_beams=num_beams,
                num_return_sequences=num_return_sequences,
                max_new_tokens=64,
            )
            texts = proc.batch_decode(gen_ids, skip_special_tokens=True)
            hyps.append(texts[0] if num_return_sequences == 1 else texts)
    finally:
        if hnd is not None:
            hnd.remove()
    return hyps


# =============================================================================
# PART 2: TRUE STANDALONE AUDIO ONN (RAW 80-BIN LOG-MEL -> R-GDN-4D vs BASELINES, NO WHISPER!)
# =============================================================================

def run_part2_standalone_raw_mel_onn(
    fe,
    ls_train: List[Dict[str, Any]],
    ls_test: List[Dict[str, Any]],
    seeds: Sequence[int] = (0, 1, 2),
) -> Dict[str, Any]:
    """
    ZERO pretrained Whisper weights! Raw 80-bin log-mel spectrograms `(T, 80)` directly into
    2-layer standalone `GDN`, `D-LinOSS`, `R-GDN-2D`, `R-GDN-3D`, and `R-GDN-4D`:
      (2a) Strictly OOD 12-class acoustic formant x FM-chirp classification (`130-260Hz` -> `280-430Hz`)
      (2b) Real LibriSpeech causal next-frame spectral envelope prediction (`t -> t+2`, OOD R^2 on `test.clean`)
    """
    print("\n=== PART 2: True Standalone Raw Log-Mel Audio ONN (ZERO Whisper Weights!) ===", flush=True)
    # 2a. Raw log-mel acoustic classification
    w_tr, _, _, y_tr_l = generate_acoustic_dataset(n_samples=120, seed=101, f0_range=(130.0, 260.0))
    w_te, _, _, y_te_l = generate_acoustic_dataset(n_samples=60, seed=202, f0_range=(280.0, 430.0))
    y_tr = torch.tensor(y_tr_l, dtype=torch.long)
    y_te = torch.tensor(y_te_l, dtype=torch.long)

    def _raw_mel_seq(waves: List[np.ndarray], n_frames: int = 80, stride: int = 2) -> torch.Tensor:
        # WhisperFeatureExtractor returns (N, 80, 3000) raw STFT log-mel filterbank (NO neural network!)
        mels = fe(waves, sampling_rate=16000, return_tensors="pt").input_features  # (N, 80, 3000)
        return mels[:, :, : n_frames * stride : stride].transpose(1, 2).float()  # (N, n_frames, 80)

    X_cls_tr = _raw_mel_seq(w_tr, n_frames=60, stride=2)
    X_cls_te = _raw_mel_seq(w_te, n_frames=60, stride=2)
    mu_c, sd_c = X_cls_tr.mean((0, 1), keepdim=True), X_cls_tr.std((0, 1), keepdim=True).clamp_min(1e-3)
    X_cls_tr, X_cls_te = (X_cls_tr - mu_c) / sd_c, (X_cls_te - mu_c) / sd_c

    # 2b. Real LibriSpeech raw log-mel causal next-frame prediction (`T=64`, predict `t+2` 80-bin spectrum)
    M_ls_tr = _raw_mel_seq([e["wav"] for e in ls_train[:24]], n_frames=66, stride=2)  # (24, 66, 80)
    M_ls_te = _raw_mel_seq([e["wav"] for e in ls_test[:20]], n_frames=66, stride=2)   # (20, 66, 80)
    mu_l, sd_l = M_ls_tr.mean((0, 1), keepdim=True), M_ls_tr.std((0, 1), keepdim=True).clamp_min(1e-3)
    M_ls_tr, M_ls_te = (M_ls_tr - mu_l) / sd_l, (M_ls_te - mu_l) / sd_l
    ss_tot_ls = float((M_ls_te[:, 2:] - M_ls_te[:, 2:].mean((0, 1), keepdim=True)).pow(2).sum().item())

    mixers: List[MixerKind] = ["gdn", "dlinoss", "rgdn_2d", "rgdn_3d", "rgdn_4d"]
    out: Dict[str, Any] = {"input_features": "raw 80-bin log-mel (T, 80), ZERO Whisper encoder", "arms": {}}

    for kind in mixers:
        cls_accs, ls_r2s = [], []
        n_params = 0
        for sd_i in seeds:
            # 2a: 2-layer raw-mel acoustic classifier
            torch.manual_seed(sd_i)
            in_p = nn.Sequential(nn.Linear(80, 48), nn.GELU())
            m1 = OscillatorySequenceMixer(d_model=48, n_heads=4, d_k=12, d_v=12, kind=kind, max_alpha=0.995)
            m2 = OscillatorySequenceMixer(d_model=48, n_heads=4, d_k=12, d_v=12, kind=kind, max_alpha=0.995)
            hd = nn.Sequential(nn.LayerNorm(48), nn.Linear(48, 12))
            net = nn.ModuleList([in_p, m1, m2, hd])
            n_params = sum(p.numel() for p in net.parameters())
            opt = torch.optim.AdamW(net.parameters(), lr=4e-3, weight_decay=1e-3)
            rng = torch.Generator().manual_seed(1100 + sd_i)
            net.train()
            for _ in range(180):
                idx = torch.randint(0, X_cls_tr.shape[0], (32,), generator=rng)
                z = in_p(X_cls_tr[idx])
                z = z + m1(z)[0]
                z = z + m2(z)[0]
                loss = F.cross_entropy(hd(z[:, -1]), y_tr[idx])
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            net.eval()
            with torch.no_grad():
                z = in_p(X_cls_te)
                z = z + m1(z)[0]
                z = z + m2(z)[0]
                cls_accs.append(100.0 * float((hd(z[:, -1]).argmax(dim=-1) == y_te).float().mean().item()))

            # 2b: Causal real LibriSpeech raw-mel next-frame forecasting (`t -> t+2`)
            torch.manual_seed(sd_i)
            ip_f = nn.Linear(80, 48)
            mf = OscillatorySequenceMixer(d_model=48, n_heads=4, d_k=12, d_v=12, kind=kind, max_alpha=0.99)
            op_f = nn.Sequential(nn.LayerNorm(48), nn.Linear(48, 80))
            net_f = nn.ModuleList([ip_f, mf, op_f])
            opt_f = torch.optim.AdamW(net_f.parameters(), lr=5e-3, weight_decay=1e-4)
            for _ in range(120):
                z = ip_f(M_ls_tr[:, :-2])
                y_hat = op_f(z + mf(z)[0])
                loss = F.mse_loss(y_hat, M_ls_tr[:, 2:])
                opt_f.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(net_f.parameters(), 1.0)
                opt_f.step()
            net_f.eval()
            with torch.no_grad():
                zt = ip_f(M_ls_te[:, :-2])
                yt = op_f(zt + mf(zt)[0])
                r2 = 1.0 - float((yt - M_ls_te[:, 2:]).pow(2).sum().item()) / (ss_tot_ls + 1e-12)
                ls_r2s.append(r2)

        out["arms"][kind] = {
            "n_params": n_params,
            "raw_mel_12class_ood_acc_pct": _stats(cls_accs),
            "librispeech_raw_mel_next2_r2": _stats(ls_r2s),
        }
        print(
            f"  [Standalone Raw-Mel {kind:8s}] params={n_params:5d} | "
            f"12-cls OOD={out['arms'][kind]['raw_mel_12class_ood_acc_pct']['mean']:5.1f}% ± {out['arms'][kind]['raw_mel_12class_ood_acc_pct']['std']:.1f}% | "
            f"LibriSpeech t+2 R2={out['arms'][kind]['librispeech_raw_mel_next2_r2']['mean']:+.4f}",
            flush=True,
        )
    return out


# =============================================================================
# PART 3: LIVE `whisper-tiny` ENCODER `self_attn` REPLACEMENT + CROSS-FAMILY AUDIO DONOR (`wav2vec2-base-960h`)
# =============================================================================

def run_part3_whisper_attn_replace_and_crossfamily_audio(
    m_tiny: WhisperForConditionalGeneration,
    p_tiny: WhisperProcessor,
    m_base: WhisperForConditionalGeneration,
    ls_train: List[Dict[str, Any]],
    ls_clean: List[Dict[str, Any]],
    ls_other: List[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    """
    Tests:
      3A. Live `whisper-tiny` Encoder L2 `self_attn` Replacement -> Real LibriSpeech WER:
          - `zero_skip_attn` knockout control
          - `self_distilled_rgdn4d_attn` (R-GDN-4D trained to match whisper-tiny L2 self_attn)
          - `procrustes_whisper_base_distilled_rgdn4d_attn` (R-GDN-4D distilled from larger `whisper-base` L3 -> 384!)
      3B. Cross-Family Larger Audio Donor (`facebook/wav2vec2-base-960h` d=768 -> `whisper-tiny` d=384):
          - Pathway 1: Frame-aligned Procrustes & Whitened Ridge (`768 <-> 384`, OOD CKA + cos)
          - Pathway 2/3: Backprop-free `AsymEP` `phase_rot` & `DEQ Resolvent` distilled from `wav2vec2-base` into `whisper-tiny` L2 MLP -> Real WER
          - Pathway 4: `wav2vec2-base`-guided residual coprocessor spliced live into `whisper-tiny` L2 -> Real WER (`test.clean` + `test.other`)!
    """
    print("\n=== PART 3: Live whisper-tiny self_attn -> R-GDN-4D & Cross-Family Audio Donor (wav2vec2-base-960h -> whisper-tiny) ===", flush=True)
    refs_c = [e["text"] for e in ls_clean]
    refs_o = [e["text"] for e in ls_other]
    enc_t = m_tiny.model.encoder
    enc_b = m_base.model.encoder
    lay_t2 = enc_t.layers[2]

    # Helper: capture active frames `(T_act, 384)` for each utterance on whisper-tiny L2 (input to attn, attn out, layer out, mlp in/out)
    @torch.no_grad()
    def _cap_tiny_and_base(items: List[Dict[str, Any]]):
        x_attn_l, y_attn_l, h_t2_l, x_mlp_l, y_mlp_l, h_b3_l = [], [], [], [], [], []
        for ex in items:
            n_fr = min(500, max(16, int(math.ceil(ex["dur"] * 50.0))))  # Whisper encoder = 50 Hz frames!
            feats = p_tiny.feature_extractor(ex["wav"], sampling_rate=16000, return_tensors="pt").input_features.to(device)
            cap = {}
            h1 = lay_t2.self_attn.register_forward_pre_hook(
                lambda _m, a, kw: cap.__setitem__("xa", (a[0] if a else kw["hidden_states"])[0, :n_fr].detach().float().cpu()),
                with_kwargs=True,
            )
            h2 = lay_t2.self_attn.register_forward_hook(lambda _m, _a, o: cap.__setitem__("ya", (o[0] if isinstance(o, tuple) else o)[0, :n_fr].detach().float().cpu()))
            h3 = lay_t2.fc1.register_forward_pre_hook(lambda _m, a: cap.__setitem__("xm", a[0][0, :n_fr].detach().float().cpu()))
            h4 = lay_t2.fc2.register_forward_hook(lambda _m, _a, o: cap.__setitem__("ym", o[0, :n_fr].detach().float().cpu()))
            h5 = lay_t2.register_forward_hook(lambda _m, _a, o: cap.__setitem__("ht", (o[0] if isinstance(o, tuple) else o)[0, :n_fr].detach().float().cpu()))
            enc_t(input_features=feats)
            for hk in (h1, h2, h3, h4, h5):
                hk.remove()

            cap_b = {}
            hb = enc_b.layers[3].register_forward_hook(lambda _m, _a, o: cap_b.__setitem__("hb", (o[0] if isinstance(o, tuple) else o)[0, :n_fr].detach().float().cpu()))
            enc_b(input_features=feats)
            hb.remove()

            x_attn_l.append(cap["xa"]); y_attn_l.append(cap["ya"]); h_t2_l.append(cap["ht"])
            x_mlp_l.append(cap["xm"]); y_mlp_l.append(cap["ym"]); h_b3_l.append(cap_b["hb"])
        return x_attn_l, y_attn_l, h_t2_l, x_mlp_l, y_mlp_l, h_b3_l

    xa_tr, ya_tr, ht_tr, xm_tr, ym_tr, hb_tr = _cap_tiny_and_base(ls_train)

    # 3A-1: `zero_skip_attn` knockout control at whisper-tiny L2 self_attn (matched active [:500] frames) -> Real WER!
    def _zero_attn_hook(_m, _args, out):
        h = out[0] if isinstance(out, tuple) else out
        hn = h.clone()
        hn[:, :500, :] = 0.0
        return (hn,) + out[1:] if isinstance(out, tuple) else hn

    wer_zero_c = compute_wer_pct(refs_c, whisper_transcribe_batch(m_tiny, p_tiny, ls_clean, device, _zero_attn_hook, lay_t2.self_attn))
    wer_zero_o = compute_wer_pct(refs_o, whisper_transcribe_batch(m_tiny, p_tiny, ls_other, device, _zero_attn_hook, lay_t2.self_attn))
    print(f"  [3A zero_skip_attn L2 knockout] test.clean WER={wer_zero_c:.2f}% | test.other WER={wer_zero_o:.2f}%", flush=True)

    # 3A-2 & 3A-3: Train bidirectional R-GDN-4D (fwd + bwd streaming -> matches non-causal encoder self_attn!)
    #   Arm 1: Self-Distilled (target = whisper-tiny L2 self_attn output `ya_tr`)
    #   Arm 2: Procrustes-Distilled from larger `whisper-base` L3 (`512 -> 384` Whitened Ridge delta target!)
    # First fit whisper-base L3 (512) -> whisper-tiny L2 (384) bridge on LibriSpeech train frames
    Ht_all = torch.cat(ht_tr, dim=0)
    Hb_all = torch.cat(hb_tr, dim=0)
    rd_b2t = fit_whitened_cv_ridge(Hb_all, Ht_all, clip_sigma=6.0)

    class BiRGDN4DAttnReplacer(nn.Module):
        """Bidirectional Non-Abelian R-GDN-4D replacement for Whisper encoder self_attn (d=384, n_heads=8, d_k=12)."""

        def __init__(self, d_model: int = 384, d_hid: int = 96) -> None:
            super().__init__()
            self.in_p = nn.Linear(d_model, d_hid)
            self.fwd = OscillatorySequenceMixer(d_model=d_hid, n_heads=4, d_k=12, d_v=12, kind="rgdn_4d", max_alpha=0.99)
            self.bwd = OscillatorySequenceMixer(d_model=d_hid, n_heads=4, d_k=12, d_v=12, kind="rgdn_4d", max_alpha=0.99)
            self.out_p = nn.Linear(d_hid * 2, d_model)
            self.skip_lin = nn.Linear(d_model, d_model)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (B, T, 384)
            z = self.in_p(x.float())
            yf, _ = self.fwd(z)
            yb, _ = self.bwd(torch.flip(z, dims=[1]))
            yb = torch.flip(yb, dims=[1])
            return self.skip_lin(x.float()) + self.out_p(torch.cat([yf, yb], dim=-1))

    def _train_and_eval_attn_rgdn4d(targets_list: List[torch.Tensor], label: str) -> Dict[str, Any]:
        torch.manual_seed(0)
        rep = BiRGDN4DAttnReplacer(d_model=384, d_hid=96)
        # Warm-start instantaneous skip_lin with exact Ridge on active frames so R-GDN-4D focuses on temporal mixing!
        rd_sk = fit_whitened_cv_ridge(torch.cat(xa_tr, dim=0), torch.cat(targets_list, dim=0), clip_sigma=6.0)
        with torch.no_grad():
            W_eff = ((rd_sk["W"] / rd_sk["sd_x"].T) * rd_sk["sd_y"]).T.float()  # (384, 384)
            b_eff = (rd_sk["mu_y"].float() - rd_sk["mu_x"].float() @ W_eff.T).squeeze(0)
            rep.skip_lin.weight.copy_(W_eff)
            rep.skip_lin.bias.copy_(b_eff)
            nn.init.zeros_(rep.out_p.weight)
            nn.init.zeros_(rep.out_p.bias)
        opt = torch.optim.AdamW(rep.parameters(), lr=2e-3, weight_decay=1e-4)
        rep.train()
        for ep in range(25):
            for x_seq, y_seq in zip(xa_tr, targets_list):
                T_s = min(x_seq.shape[0], 200)
                pred = rep(x_seq[:T_s].unsqueeze(0))[0]
                loss = F.mse_loss(pred, y_seq[:T_s])
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(rep.parameters(), 1.0)
                opt.step()
        rep.eval()

        # Splice live into whisper-tiny L2 self_attn on active frames [:500] (exact match with zero_skip_attn control!)
        def _rgdn_attn_hook(_m, args, kwargs, out):
            x_in = args[0] if args else kwargs["hidden_states"]  # (B, 1500, 384)
            h_orig = out[0] if isinstance(out, tuple) else out
            with torch.no_grad():
                y_act = rep(x_in[:, :500, :].float().cpu()).to(x_in.device, x_in.dtype)
            y_full = h_orig.clone()
            y_full[:, :500, :] = y_act
            if isinstance(out, tuple):
                return (y_full,) + out[1:]
            return y_full

        h_c = lay_t2.self_attn.register_forward_hook(_rgdn_attn_hook, with_kwargs=True)
        try:
            wc = compute_wer_pct(refs_c, whisper_transcribe_batch(m_tiny, p_tiny, ls_clean, device))
            wo = compute_wer_pct(refs_o, whisper_transcribe_batch(m_tiny, p_tiny, ls_other, device))
        finally:
            h_c.remove()
        print(f"  [3A {label:38s}] test.clean WER={wc:.2f}% | test.other WER={wo:.2f}%", flush=True)
        return {"test_clean_wer_pct": wc, "test_other_wer_pct": wo}

    res_self_attn = _train_and_eval_attn_rgdn4d(ya_tr, "self_distilled_rgdn4d_L2_attn")
    # Procrustes/Ridge-distilled target from larger whisper-base: blend tiny attn target + 0.5*(base_projected - tiny_layer)
    ya_base_distill = [ya + 0.35 * (apply_ridge(rd_b2t, hb) - ht) for ya, hb, ht in zip(ya_tr, hb_tr, ht_tr)]
    res_base_attn = _train_and_eval_attn_rgdn4d(ya_base_distill, "whisper_base_distilled_rgdn4d_L2_attn")

    # 3B. Cross-Family Larger Audio Donor (`facebook/wav2vec2-base-960h` d=768 -> `whisper-tiny` d=384)
    print("  Loading cross-family audio donor facebook/wav2vec2-base-960h (d=768, raw-waveform CNN+Transformer)...", flush=True)
    w2v_fe = Wav2Vec2FeatureExtractor.from_pretrained("facebook/wav2vec2-base-960h")
    w2v_mod = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h").to(device).eval()

    @torch.no_grad()
    def _cap_w2v_aligned(items: List[Dict[str, Any]], ht_list: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        # Both Whisper encoder and Wav2Vec2 operate at ~50 Hz (20 ms/frame)! Interpolate exact length match per utterance.
        w_list, t_list, per_utt_w = [], [], []
        for ex, ht in zip(items, ht_list):
            inp = w2v_fe(ex["wav"], sampling_rate=16000, return_tensors="pt").input_values.to(device)
            hw = w2v_mod(inp).last_hidden_state[0].detach().float().cpu()  # (T_w, 768)
            n_min = min(hw.shape[0], ht.shape[0])
            hw_a = F.interpolate(hw.T.unsqueeze(0), size=ht.shape[0], mode="linear", align_corners=False)[0].T
            w_list.append(hw_a)
            t_list.append(ht)
            per_utt_w.append(hw_a)
        return torch.cat(w_list, dim=0), torch.cat(t_list, dim=0), per_utt_w

    Hw_tr, Ht_tr_w, w2v_tr_per = _cap_w2v_aligned(ls_train, ht_tr)
    _, _, ht_c_list, _, _, _ = _cap_tiny_and_base(ls_clean)
    Hw_c, Ht_c_w, w2v_c_per = _cap_w2v_aligned(ls_clean, ht_c_list)
    _, _, ht_o_list, _, _, _ = _cap_tiny_and_base(ls_other)
    _, _, w2v_o_per = _cap_w2v_aligned(ls_other, ht_o_list)

    # Pathway 1: Cross-Family Audio Procrustes (`whisper-tiny 384 <-> wav2vec2-base 768`) + Whitened Ridge (`768 -> 384`)
    br_w2v = ProcrustesBridge(384, 768).double()
    br_w2v.fit(Ht_tr_w.double(), Hw_tr.double(), scale_mode="isometric")
    rd_w2t = fit_whitened_cv_ridge(Hw_tr, Ht_tr_w, clip_sigma=6.0)
    sub_n = min(1024, Ht_c_w.shape[0])
    p1_w2v = {
        "donor": "facebook/wav2vec2-base-960h (d=768)",
        "recipient": "openai/whisper-tiny (L2, d=384)",
        "stiefel_lift_384_to_768_ood_cka": round(linear_cka(br_w2v.forward_to_llm(Ht_c_w[:sub_n].double()).float(), Hw_c[:sub_n]), 4),
        "stiefel_lift_384_to_768_ood_cos": round(centered_cosine(br_w2v.forward_to_llm(Ht_c_w.double()).float(), Hw_c), 4),
        "ridge_compress_768_to_384_ood_cos": round(centered_cosine(apply_ridge(rd_w2t, Hw_c), Ht_c_w), 4),
        "ridge_compress_768_to_384_ood_cka": round(linear_cka(apply_ridge(rd_w2t, Hw_c[:sub_n]), Ht_c_w[:sub_n]), 4),
    }
    print(f"  [3B Audio P1 wav2vec2<->whisper-tiny] {p1_w2v}", flush=True)

    # Pathway 2 & 3: Backprop-Free AsymEP (`phase_rot`) & DEQ Resolvent trained on `wav2vec2`-guided L2 MLP targets -> Real WER!
    Xm_all = torch.cat(xm_tr, dim=0)
    Ym_all = torch.cat(ym_tr, dim=0)
    # Donor-enriched MLP target: tiny MLP target + 0.25*(wav2vec2_projected - tiny_layer)
    Ym_donor = Ym_all + 0.25 * (apply_ridge(rd_w2t, Hw_tr) - Ht_tr_w)
    x_mu, x_sd = Xm_all.mean(0, keepdim=True), Xm_all.std(0, keepdim=True).clamp_min(1e-3)
    y_mu, y_sd = Ym_donor.mean(0, keepdim=True), Ym_donor.std(0, keepdim=True).clamp_min(1e-3)
    Xn, Yn = (Xm_all - x_mu) / x_sd, (Ym_donor - y_mu) / y_sd

    def _train_asymep_mlp(use_resolvent: bool, inj_mode: str) -> Tuple[RealWidelyLinearStuartLandau, float, float]:
        torch.manual_seed(0)
        bank = RealWidelyLinearStuartLandau(N=192, gamma_leak=1.0, mu_init=-0.05, omega_scale=0.15, beta_cubic=0.25, init_spectral_scale=0.35, injection_mode=inj_mode)  # type: ignore[arg-type]
        if use_resolvent:
            rd_n = fit_whitened_cv_ridge(Xn, Yn, clip_sigma=6.0)
            Wn = rd_n["W"].T.double()
            Wn = 0.45 * Wn / (float(torch.linalg.matrix_norm(Wn, ord=2).item()) + 1e-8)
            Wd, _ = resolvent_invert(Wn, damping=1e-6)
            with torch.no_grad():
                bank.W_real.copy_(Wd.float()); bank.W0.copy_(Wd.float())
        rng = torch.Generator().manual_seed(0)
        a_sc, b_sc = 1.0, 0.0
        for st in range(120):
            idx = torch.randint(0, Xn.shape[0], (64,), generator=rng)
            xb, yb = Xn[idx], Yn[idx]
            s_st, _, _ = bank.solve_free(xb, max_iter=18, tol=1e-4)
            if st % 25 == 0:
                sf_, xf_, yf_ = s_st.reshape(-1).double(), xb.reshape(-1).double(), yb.reshape(-1).double()
                a11, a12, a22 = float((sf_ * sf_).sum()) + 1e-6, float((sf_ * xf_).sum()), float((xf_ * xf_).sum()) + 1e-6
                b1, b2 = float((sf_ * yf_).sum()), float((xf_ * yf_).sum())
                det = a11 * a22 - a12 * a12 + 1e-12
                a_sc, b_sc = (a22 * b1 - a12 * b2) / det, (-a12 * b1 + a11 * b2) / det
            grad_s = (a_sc * s_st + b_sc * xb - yb) * a_sc / 64.0
            grads, _, _ = bank.compute_asymep_grads(s_st, xb, grad_s, beta_nudge=2e-3, mode="centered_asymep", tol=1e-4)
            with torch.no_grad():
                bank.W_real.sub_(0.08 * grads["W_real"])
                bank.mu.sub_(0.04 * grads["mu"])
                bank.omega.sub_(0.04 * grads["omega"])
                if (st + 1) % 15 == 0 or st == 119:
                    wc_ = bank.estimate_numerical_radius(bank.W_real.double(), n_angles=12)
                    if wc_ > 0.90:
                        bank.W_real.mul_(0.90 / wc_)
        return bank, a_sc, b_sc

    bk_p2, a2, b2 = _train_asymep_mlp(False, "phase_rot")
    bk_p3, a3, b3 = _train_asymep_mlp(True, "additive")

    def _eval_mlp_wer(bank, a_s, b_s, label: str) -> Dict[str, Any]:
        cap_x = {}
        h_pre = lay_t2.fc1.register_forward_pre_hook(lambda _m, a: cap_x.__setitem__("x", a[0]))
        def _post(_m, _a, out):
            xi = cap_x["x"][:, :500, :].float().cpu()
            xn = (xi.reshape(-1, 384) - x_mu) / x_sd
            with torch.no_grad():
                ss, _, _ = bank.solve_free(xn, max_iter=15, tol=1e-3)
                yp = (a_s * ss + b_s * xn) * y_sd + y_mu
            on = out.clone()
            on[:, :500, :] = yp.view(1, 500, 384).to(out.device, out.dtype)
            return on
        try:
            wc = compute_wer_pct(refs_c, whisper_transcribe_batch(m_tiny, p_tiny, ls_clean, device, _post, lay_t2.fc2))
            wo = compute_wer_pct(refs_o, whisper_transcribe_batch(m_tiny, p_tiny, ls_other, device, _post, lay_t2.fc2))
        finally:
            h_pre.remove()
        print(f"  [3B {label:38s}] test.clean WER={wc:.2f}% | test.other WER={wo:.2f}%", flush=True)
        return {"test_clean_wer_pct": wc, "test_other_wer_pct": wo}

    p2_w2v = _eval_mlp_wer(bk_p2, a2, b2, "P2_wav2vec2_donor_AsymEP_phase_rot_L2")
    p3_w2v = _eval_mlp_wer(bk_p3, a3, b3, "P3_wav2vec2_donor_Resolvent_L2")

    # Pathway 4 Coprocessor: Live wav2vec2-base donor residual boost (`h_tiny + alpha * (proj(h_w2v) - h_tiny)`)
    #   AND a self-contained R-GDN-4D residual coprocessor trained to predict that wav2vec2 correction from tiny alone!
    class AudioDonorResidualCop(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_p = nn.Linear(384, 64)
            self.mix = OscillatorySequenceMixer(d_model=64, n_heads=4, d_k=12, d_v=12, kind="rgdn_4d", max_alpha=0.985)
            self.out_p = nn.Linear(64, 384)
            nn.init.zeros_(self.out_p.weight)
            nn.init.zeros_(self.out_p.bias)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y, _ = self.mix(self.in_p(x.float()))
            return self.out_p(y)

    torch.manual_seed(0)
    cop_w2v = AudioDonorResidualCop()
    opt_c = torch.optim.AdamW(cop_w2v.parameters(), lr=2e-3, weight_decay=1e-3)
    for _ in range(16):
        for ht_u, hw_u in zip(ht_tr, w2v_tr_per):
            T_s = min(ht_u.shape[0], 160)
            tgt_delta = apply_ridge(rd_w2t, hw_u[:T_s]) - ht_u[:T_s]
            pred_d = cop_w2v(ht_u[:T_s].unsqueeze(0))[0]
            loss = F.mse_loss(pred_d, tgt_delta)
            opt_c.zero_grad(); loss.backward(); opt_c.step()
    cop_w2v.eval()

    def _p4_cop_hook(_m, _a, out):
        h = out[0] if isinstance(out, tuple) else out
        with torch.no_grad():
            d_act = cop_w2v(h[:, :500, :].float().cpu()).to(h.device, h.dtype)
        hn = h.clone()
        hn[:, :500, :] = hn[:, :500, :] + 0.25 * d_act
        return (hn,) + out[1:] if isinstance(out, tuple) else hn

    p4_c = compute_wer_pct(refs_c, whisper_transcribe_batch(m_tiny, p_tiny, ls_clean, device, _p4_cop_hook, lay_t2))
    p4_o = compute_wer_pct(refs_o, whisper_transcribe_batch(m_tiny, p_tiny, ls_other, device, _p4_cop_hook, lay_t2))
    print(f"  [3B P4_wav2vec2_distilled_RGDN4D_cop    ] test.clean WER={p4_c:.2f}% | test.other WER={p4_o:.2f}%", flush=True)

    # Also test LIVE oracle cross-family wav2vec2 -> whisper-tiny residual injection (direct donor attached at test time!)
    live_hyps_c, live_hyps_o = [], []
    for split_items, w2v_list, out_l in ((ls_clean, w2v_c_per, live_hyps_c), (ls_other, w2v_o_per, live_hyps_o)):
        for ex, hw_u in zip(split_items, w2v_list):
            proj_u = apply_ridge(rd_w2t, hw_u)  # (n_fr, 384)
            n_fr = proj_u.shape[0]
            def _live_w2v_hook(_m, _a, out, _pr=proj_u, _nf=n_fr):
                h = out[0] if isinstance(out, tuple) else out
                hn = h.clone()
                p_d = _pr.to(h.device, h.dtype)
                hn[0, :_nf, :] = hn[0, :_nf, :] + 0.15 * (p_d - hn[0, :_nf, :])
                return (hn,) + out[1:] if isinstance(out, tuple) else hn
            out_l.append(whisper_transcribe_batch(m_tiny, p_tiny, [ex], device, _live_w2v_hook, lay_t2)[0])
    p4_live_c = compute_wer_pct(refs_c, live_hyps_c)
    p4_live_o = compute_wer_pct(refs_o, live_hyps_o)
    print(f"  [3B P4_live_wav2vec2_residual_alpha0.15] test.clean WER={p4_live_c:.2f}% | test.other WER={p4_live_o:.2f}%", flush=True)

    del w2v_mod
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    return {
        "A_whisper_tiny_L2_self_attn_replacement": {
            "zero_skip_attn_knockout": {"test_clean_wer_pct": wer_zero_c, "test_other_wer_pct": wer_zero_o},
            "self_distilled_rgdn4d_attn": res_self_attn,
            "whisper_base_distilled_rgdn4d_attn": res_base_attn,
        },
        "B_cross_family_wav2vec2_base_to_whisper_tiny": {
            "P1_geometry": p1_w2v,
            "P2_asymep_phase_rot_L2_mlp": p2_w2v,
            "P3_resolvent_L2_mlp": p3_w2v,
            "P4_standalone_rgdn4d_coprocessor": {"test_clean_wer_pct": p4_c, "test_other_wer_pct": p4_o},
            "P4_live_wav2vec2_donor_residual_a015": {"test_clean_wer_pct": p4_live_c, "test_other_wer_pct": p4_live_o},
        },
    }


# =============================================================================
# PART 4: WHISPER <-> QWEN3.5-0.8B DECODER & PROCRUSTES SHOOTOUT -> REAL WER!
# =============================================================================

def run_part4_whisper_qwen35_shootout(
    m_tiny: WhisperForConditionalGeneration,
    p_tiny: WhisperProcessor,
    mod_q,
    tok_q,
    ls_train: List[Dict[str, Any]],
    ls_clean: List[Dict[str, Any]],
    ls_other: List[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    """
    Implements ALL 4 Whisper <-> Qwen3.5-0.8B shootout arms + LLM-donor Oscillator Coprocessor in Whisper decoder:
      (a) Stock `whisper-tiny` greedy WER (passed in / verified)
      (b) Honest baseline: `Qwen3.5-0.8B` N-best beam rescoring (`num_beams=5`)
      (c) `Qwen3.5-0.8B` (1024) -> `whisper-tiny` decoder (384) Ridge/Delta injection
          AND Pathway 2/3/4 Oscillator Coprocessor trained on `Qwen3.5-0.8B` donor & transplanted into Whisper decoder!
      (d) `whisper-tiny` decoder (384) -> Isometric Procrustes Lift -> `Qwen3.5-0.8B` (1024)
          + Prefix Audio-LLM Projector (Whisper encoder frames -> Qwen3.5 prefix embeddings -> Real WER!)
    """
    print("\n=== PART 4: Whisper-tiny <-> Qwen3.5-0.8B Decoder, Procrustes & Audio-LLM Shootout ===", flush=True)
    refs_c = [e["text"] for e in ls_clean]
    refs_o = [e["text"] for e in ls_other]
    q_layers = mod_q.model.layers
    w_dec_layers = m_tiny.model.decoder.layers

    # (b) Honest Baseline: Qwen3.5-0.8B N-Best Beam Rescoring (`num_beams=5`)
    @torch.no_grad()
    def _qwen_lm_score(text: str) -> float:
        t = norm_asr_text(text)
        if not t:
            return -1e4
        ids = tok_q(t, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
        if ids.shape[1] < 2:
            return -10.0
        lg = mod_q(input_ids=ids, use_cache=False).logits[0, :-1].float()
        nll = F.cross_entropy(lg, ids[0, 1:], reduction="mean").item()
        return -nll  # higher = more fluent under Qwen3.5!

    nbest_c = whisper_transcribe_batch(m_tiny, p_tiny, ls_clean, device, num_beams=5, num_return_sequences=5)
    nbest_o = whisper_transcribe_batch(m_tiny, p_tiny, ls_other, device, num_beams=5, num_return_sequences=5)
    beam1_c = [cands[0] for cands in nbest_c]
    beam1_o = [cands[0] for cands in nbest_o]
    resc_c = [max(cands, key=lambda s: _qwen_lm_score(s) - 0.15 * cands.index(s)) for cands in nbest_c]
    resc_o = [max(cands, key=lambda s: _qwen_lm_score(s) - 0.15 * cands.index(s)) for cands in nbest_o]
    wer_b5_c, wer_b5_o = compute_wer_pct(refs_c, beam1_c), compute_wer_pct(refs_o, beam1_o)
    wer_rs_c, wer_rs_o = compute_wer_pct(refs_c, resc_c), compute_wer_pct(refs_o, resc_o)
    print(f"  [4b Beam-5 Top1] clean={wer_b5_c:.2f}% | other={wer_b5_o:.2f}% | [Qwen3.5 N-Best Rescore] clean={wer_rs_c:.2f}% | other={wer_rs_o:.2f}%", flush=True)

    # Align Whisper Decoder L2 (d=384) <-> Qwen3.5 L20 (d=1024) on exact LibriSpeech train transcripts!
    @torch.no_grad()
    def _collect_dec_qwen_pairs(items: List[Dict[str, Any]]) -> Tuple[torch.Tensor, torch.Tensor]:
        hw_l, hq_l = [], []
        for ex in items:
            txt = norm_asr_text(ex["text"])
            if not txt:
                continue
            feats = p_tiny.feature_extractor(ex["wav"], sampling_rate=16000, return_tensors="pt").input_features.to(device)
            # Whisper teacher-forced decoder tokens
            w_toks = p_tiny.tokenizer(txt, add_special_tokens=True, return_tensors="pt")["input_ids"].to(device)
            buf_w = []
            hkw = w_dec_layers[2].register_forward_hook(
                lambda _m, _a, o: buf_w.append((o[0] if isinstance(o, tuple) else o)[0].detach().float().cpu())
            )
            m_tiny(input_features=feats, decoder_input_ids=w_toks, use_cache=False)
            hkw.remove()
            # Qwen3.5 hidden states on same transcript
            q_toks = tok_q(txt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            buf_q = []
            hkq = q_layers[20].register_forward_pre_hook(lambda _m, a: buf_q.append(a[0][0].detach().float().cpu()))
            mod_q(input_ids=q_toks, use_cache=False)
            hkq.remove()
            # Align sequence progress linearly along utterance (both decode the exact same text left-to-right!)
            T_a = min(buf_w[0].shape[0], buf_q[0].shape[0])
            if T_a < 4:
                continue
            hw_a = F.interpolate(buf_w[0].T.unsqueeze(0), size=T_a, mode="linear", align_corners=False)[0].T
            hq_a = F.interpolate(buf_q[0].T.unsqueeze(0), size=T_a, mode="linear", align_corners=False)[0].T
            hw_l.append(hw_a); hq_l.append(hq_a)
        return torch.cat(hw_l, dim=0), torch.cat(hq_l, dim=0)

    Hw_dec_tr, Hq_tr = _collect_dec_qwen_pairs(ls_train)
    Hw_dec_c, Hq_c = _collect_dec_qwen_pairs(ls_clean)

    # Fit Bidirectional Bridges:
    #   (d) Whisper Decoder (384) -> Isometric Procrustes Lift -> Qwen3.5 (1024)
    br_w2q = ProcrustesBridge(384, 1024).double()
    br_w2q.fit(Hw_dec_tr.double(), Hq_tr.double(), scale_mode="isometric")
    #   (c) Qwen3.5 (1024) -> Whisper Decoder (384) Whitened Ridge Compression
    rd_q2w = fit_whitened_cv_ridge(Hq_tr, Hw_dec_tr, clip_sigma=6.0)

    p1_crossmodal = {
        "n_train_aligned_tokens": int(Hw_dec_tr.shape[0]),
        "whisper_384_to_qwen_1024_procrustes_ood_cka": round(linear_cka(br_w2q.forward_to_llm(Hw_dec_c.double()).float(), Hq_c), 4),
        "whisper_384_to_qwen_1024_procrustes_ood_cos": round(centered_cosine(br_w2q.forward_to_llm(Hw_dec_c.double()).float(), Hq_c), 4),
        "qwen_1024_to_whisper_384_ridge_ood_cka": round(linear_cka(apply_ridge(rd_q2w, Hq_c), Hw_dec_c), 4),
        "qwen_1024_to_whisper_384_ridge_ood_cos": round(centered_cosine(apply_ridge(rd_q2w, Hq_c), Hw_dec_c), 4),
    }
    print(f"  [4 P1 Whisper-Dec(384) <-> Qwen3.5(1024)] {p1_crossmodal}", flush=True)

    # (c) Train a Pathway 2/3/4 Oscillator Coprocessor (`R-GDN-4D` + `AsymEP`) ON `Qwen3.5-0.8B` DONOR states
    #     (`h_q(t) -> h_q(t+1)`) and transplant it through `br_w2q` (lift 384->1024) and `rd_q2w` (compress 1024->384)
    #     directly into `whisper-tiny`'s Decoder Layer 2!
    #     ZERO Whisper decoder targets used to train the oscillator — 100% trained on Qwen3.5-0.8B donor!!
    q_mu, q_sd = Hq_tr.mean(0, keepdim=True), Hq_tr.std(0, keepdim=True).clamp_min(1e-3)
    Hq_n = (Hq_tr - q_mu) / q_sd

    torch.manual_seed(0)
    q_osc_cop = OscillatorySequenceMixer(d_model=96, n_heads=4, d_k=12, d_v=12, kind="rgdn_4d", max_alpha=0.985)
    _, _, Vt_q = torch.linalg.svd(Hq_n, full_matrices=False)
    U_q = Vt_q[:96].clone()  # (96, 1024)
    # Train R-GDN-4D purely on Qwen3.5 next-token hidden transition in its own 96-d PCA space!
    Zq_seq = (Hq_n @ U_q.T).unsqueeze(0)  # (1, T_tr, 96)
    opt_q = torch.optim.AdamW(q_osc_cop.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(90):
        pred_z, _ = q_osc_cop(Zq_seq[:, :-1, :])
        loss = F.mse_loss(pred_z, Zq_seq[:, 1:, :] - Zq_seq[:, :-1, :])
        opt_q.zero_grad(); loss.backward(); opt_q.step()
    q_osc_cop.eval()

    # Splice the Qwen3.5-trained R-GDN-4D coprocessor live into Whisper-tiny Decoder L2 via Procrustes Lift + Ridge Return!
    def _qwen_cop_in_whisper_dec_hook(_m, _args, out):
        h = out[0] if isinstance(out, tuple) else out  # (1, T_cur, 384)
        with torch.no_grad():
            hq_lift = br_w2q.forward_to_llm(h[0].detach().cpu().double()).float()  # (T_cur, 1024)
            z_in = ((hq_lift - q_mu) / q_sd) @ U_q.T  # (T_cur, 96)
            dz, _ = q_osc_cop(z_in.unsqueeze(0))  # (1, T_cur, 96)
            hq_upd = hq_lift + (dz[0] @ U_q) * q_sd
            hw_ret = apply_ridge(rd_q2w, hq_upd)
            # Gentle gated delta injection (alpha = 0.08) so decoder stays inside Whisper's manifold
            delta_w = (hw_ret - h[0].detach().float().cpu()).to(h.device, h.dtype)
        hn = h + 0.08 * delta_w.unsqueeze(0)
        return (hn,) + out[1:] if isinstance(out, tuple) else hn

    wer_qcop_c = compute_wer_pct(refs_c, whisper_transcribe_batch(m_tiny, p_tiny, ls_clean, device, _qwen_cop_in_whisper_dec_hook, w_dec_layers[2]))
    wer_qcop_o = compute_wer_pct(refs_o, whisper_transcribe_batch(m_tiny, p_tiny, ls_other, device, _qwen_cop_in_whisper_dec_hook, w_dec_layers[2]))
    print(f"  [4c Qwen3.5-Donor R-GDN-4D Coprocessor -> Whisper Dec] clean={wer_qcop_c:.2f}% | other={wer_qcop_o:.2f}%", flush=True)

    # Also test direct Qwen3.5 -> Whisper Decoder residual Ridge/Delta injection on LibriSpeech teacher-forced NLL!
    @torch.no_grad()
    def _eval_whisper_dec_nll(alpha_qwen: float) -> float:
        tot_nll, tot_tok = 0.0, 0
        for ex in ls_clean:
            txt = norm_asr_text(ex["text"])
            if not txt:
                continue
            feats = p_tiny.feature_extractor(ex["wav"], sampling_rate=16000, return_tensors="pt").input_features.to(device)
            w_toks = p_tiny.tokenizer(txt, add_special_tokens=True, return_tensors="pt")["input_ids"].to(device)
            if w_toks.shape[1] < 3:
                continue
            if alpha_qwen > 0.0:
                q_toks = tok_q(txt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
                bq = []
                hkq = q_layers[20].register_forward_pre_hook(lambda _m, a: bq.append(a[0][0].detach().float().cpu()))
                mod_q(input_ids=q_toks, use_cache=False)
                hkq.remove()
                hq_al = F.interpolate(bq[0].T.unsqueeze(0), size=w_toks.shape[1], mode="linear", align_corners=False)[0].T
                hw_q = apply_ridge(rd_q2w, hq_al).to(device)
                def _inj(_m, _a, out, _hq=hw_q):
                    h = out[0] if isinstance(out, tuple) else out
                    hn = h + alpha_qwen * (_hq.to(h.dtype).unsqueeze(0) - h)
                    return (hn,) + out[1:] if isinstance(out, tuple) else hn
                hkw = w_dec_layers[2].register_forward_hook(_inj)
                lgt = m_tiny(input_features=feats, decoder_input_ids=w_toks, use_cache=False).logits[0, :-1].float()
                hkw.remove()
            else:
                lgt = m_tiny(input_features=feats, decoder_input_ids=w_toks, use_cache=False).logits[0, :-1].float()
            tot_nll += float(F.cross_entropy(lgt, w_toks[0, 1:], reduction="sum").item())
            tot_tok += int(w_toks[0, 1:].numel())
        return round(tot_nll / max(1, tot_tok), 4)

    w_dec_nll_base = _eval_whisper_dec_nll(0.0)
    w_dec_nll_qwen_inj = _eval_whisper_dec_nll(0.15)
    print(f"  [4c Qwen3.5 -> Whisper Dec Ridge Delta NLL] base={w_dec_nll_base:.4f} -> injected(a=0.15)={w_dec_nll_qwen_inj:.4f}", flush=True)

    # (d) Prefix Audio-LLM Projector (`whisper-tiny` encoder 384 -> 4x strided MLP projector -> `Qwen3.5-0.8B` 1024 embed!)
    #     Trained strictly on `ls_train` to test whether Whisper audio frames injected as prefix embeddings into frozen
    #     `Qwen3.5-0.8B` lower Qwen3.5's transcript NLL & improve audio-conditioned transcription!
    enc_t = m_tiny.model.encoder
    q_emb_fn = mod_q.model.embed_tokens
    proj_audio_llm = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, 512), nn.GELU(), nn.Linear(512, 1024)).to(device)
    opt_p = torch.optim.AdamW(proj_audio_llm.parameters(), lr=2e-3, weight_decay=1e-3)

    # Pre-cache train & clean encoder features (strided 4x -> ~12.5 Hz audio tokens!)
    @torch.no_grad()
    def _cache_enc_prefix(items: List[Dict[str, Any]]):
        out = []
        for ex in items:
            n_fr = min(400, max(16, int(math.ceil(ex["dur"] * 50.0))))
            feats = p_tiny.feature_extractor(ex["wav"], sampling_rate=16000, return_tensors="pt").input_features.to(device)
            he = enc_t(input_features=feats).last_hidden_state[0, :n_fr:4, :].detach().float()  # (T_aud, 384)
            txt = "Transcript: " + norm_asr_text(ex["text"])
            ids = tok_q(txt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            p_len = tok_q("Transcript:", return_tensors="pt", add_special_tokens=False)["input_ids"].shape[1]
            out.append((he, ids, p_len, ex["text"]))
        return out

    aud_tr = _cache_enc_prefix(ls_train)
    aud_c = _cache_enc_prefix(ls_clean)

    # Measure frozen Qwen3.5 text-only NLL (NO audio prefix) vs Audio-Prefix Projector NLL on held-out `test.clean`!
    @torch.no_grad()
    def _eval_audio_llm_nll(use_audio: bool) -> float:
        tot_nll, tot_tok = 0.0, 0
        for he, ids, p_len, _ in aud_c:
            t_embs = q_emb_fn(ids)  # (1, T_txt, 1024)
            if use_audio:
                a_embs = proj_audio_llm(he).to(t_embs.dtype).unsqueeze(0)  # (1, T_aud, 1024)
                inp_e = torch.cat([a_embs, t_embs], dim=1)
                off = a_embs.shape[1]
            else:
                inp_e = t_embs
                off = 0
            lgt = mod_q(inputs_embeds=inp_e, use_cache=False).logits[0, off + p_len - 1 : -1].float()
            tgt = ids[0, p_len:]
            tot_nll += float(F.cross_entropy(lgt, tgt, reduction="sum").item())
            tot_tok += int(tgt.numel())
        return round(tot_nll / max(1, tot_tok), 4)

    qwen_textonly_nll = _eval_audio_llm_nll(use_audio=False)
    for _ in range(12):
        for he, ids, p_len, _ in aud_tr:
            t_embs = q_emb_fn(ids)
            a_embs = proj_audio_llm(he).to(t_embs.dtype).unsqueeze(0)
            inp_e = torch.cat([a_embs, t_embs], dim=1)
            off = a_embs.shape[1]
            lgt = mod_q(inputs_embeds=inp_e, use_cache=False).logits[0, off + p_len - 1 : -1].float()
            loss = F.cross_entropy(lgt, ids[0, p_len:])
            opt_p.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(proj_audio_llm.parameters(), 1.0)
            opt_p.step()
    proj_audio_llm.eval()
    qwen_audioprefix_nll = _eval_audio_llm_nll(use_audio=True)

    # Also test Audio-Prefix Qwen3.5 rescoring of whisper-tiny's 5-best beams!
    @torch.no_grad()
    def _score_audio_llm(he: torch.Tensor, cand_text: str) -> float:
        t = norm_asr_text(cand_text)
        if not t:
            return -1e4
        ids = tok_q("Transcript: " + t, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
        p_len = tok_q("Transcript:", return_tensors="pt", add_special_tokens=False)["input_ids"].shape[1]
        t_embs = q_emb_fn(ids)
        a_embs = proj_audio_llm(he).to(t_embs.dtype).unsqueeze(0)
        inp_e = torch.cat([a_embs, t_embs], dim=1)
        off = a_embs.shape[1]
        lgt = mod_q(inputs_embeds=inp_e, use_cache=False).logits[0, off + p_len - 1 : -1].float()
        return -float(F.cross_entropy(lgt, ids[0, p_len:], reduction="mean").item())

    aud_resc_c = [max(cands, key=lambda s: _score_audio_llm(aud_c[i][0], s) - 0.15 * cands.index(s)) for i, cands in enumerate(nbest_c)]
    wer_audllm_c = compute_wer_pct(refs_c, aud_resc_c)
    print(
        f"  [4d Audio-LLM Prefix Qwen3.5] Text-Only NLL={qwen_textonly_nll:.3f} -> Audio-Prefix NLL={qwen_audioprefix_nll:.3f} | "
        f"Audio-LLM Beam Rescore test.clean WER={wer_audllm_c:.2f}%",
        flush=True,
    )

    return {
        "P1_whisper_decoder_qwen35_alignment": p1_crossmodal,
        "4b_beam5_and_qwen35_nbest_rescore": {
            "whisper_tiny_beam5_clean_wer_pct": wer_b5_c,
            "whisper_tiny_beam5_other_wer_pct": wer_b5_o,
            "qwen35_nbest_rescore_clean_wer_pct": wer_rs_c,
            "qwen35_nbest_rescore_other_wer_pct": wer_rs_o,
        },
        "4c_qwen35_donor_to_whisper_decoder": {
            "qwen35_trained_rgdn4d_coprocessor_clean_wer_pct": wer_qcop_c,
            "qwen35_trained_rgdn4d_coprocessor_other_wer_pct": wer_qcop_o,
            "whisper_dec_nll_base": w_dec_nll_base,
            "whisper_dec_nll_qwen_ridge_delta_a015": w_dec_nll_qwen_inj,
        },
        "4d_audio_llm_prefix_projector_qwen35": {
            "qwen35_text_only_nll_clean": qwen_textonly_nll,
            "qwen35_audio_prefix_nll_clean": qwen_audioprefix_nll,
            "audio_prefix_nll_gain_nats": round(qwen_textonly_nll - qwen_audioprefix_nll, 4),
            "audio_llm_rescore_clean_wer_pct": wer_audllm_c,
        },
    }


# =============================================================================
# PART 5: LLM (`Qwen3.5-0.8B`) <-> TTS (`microsoft/speecht5_tts` + HiFi-GAN)
# =============================================================================

def run_part5_llm_to_tts(
    mod_q,
    tok_q,
    m_base_asr: WhisperForConditionalGeneration,
    p_asr: WhisperProcessor,
    ls_train: List[Dict[str, Any]],
    ls_clean: List[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    """
    Tests Pathway 1 (`Qwen3.5-0.8B` 1024 <-> `SpeechT5` TTS text encoder 768) AND
    Pathway 2/3/4 LLM-Donor `R-GDN-4D` Coprocessor spliced into `SpeechT5` TTS Encoder L3
    (vs `zero_skip` knockout), measuring real Mel-Spectrogram L1 + Round-Trip `whisper-base` WER!
    """
    print("\n=== PART 5: LLM (Qwen3.5-0.8B) <-> TTS (microsoft/speecht5_tts + HiFi-GAN) ===", flush=True)
    proc_tts = SpeechT5Processor.from_pretrained("microsoft/speecht5_tts")
    mod_tts = SpeechT5ForTextToSpeech.from_pretrained("microsoft/speecht5_tts").to(device).eval()
    vocoder = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan").to(device).eval()

    # Deterministic normalized speaker x-vector (512-d unit-sphere embedding for SpeechT5)
    torch.manual_seed(7)
    spk_emb = F.normalize(torch.randn(1, 512, device=device), dim=-1) * 0.6

    q_layers = mod_q.model.layers
    tts_enc_layers = mod_tts.speecht5.encoder.wrapped_encoder.layers

    # Capture aligned `Qwen3.5-0.8B L20 (1024)` <-> `SpeechT5 Encoder L3 (768)` on LibriSpeech texts
    @torch.no_grad()
    def _collect_qwen_tts(items: List[Dict[str, Any]]) -> Tuple[torch.Tensor, torch.Tensor]:
        hq_l, ht_l = [], []
        for ex in items:
            txt = norm_asr_text(ex["text"])
            if len(txt.split()) < 4:
                continue
            q_ids = tok_q(txt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            bq = []
            hkq = q_layers[20].register_forward_pre_hook(lambda _m, a: bq.append(a[0][0].detach().float().cpu()))
            mod_q(input_ids=q_ids, use_cache=False)
            hkq.remove()

            t_ids = proc_tts(text=txt, return_tensors="pt")["input_ids"].to(device)
            bt = []
            hkt = tts_enc_layers[6].register_forward_hook(
                lambda _m, _a, o: bt.append((o[0] if isinstance(o, tuple) else o)[0].detach().float().cpu())
            )
            mod_tts.speecht5.encoder(t_ids)
            hkt.remove()

            T_a = min(bq[0].shape[0], bt[0].shape[0])
            if T_a < 4:
                continue
            hq_a = F.interpolate(bq[0].T.unsqueeze(0), size=T_a, mode="linear", align_corners=False)[0].T
            ht_a = F.interpolate(bt[0].T.unsqueeze(0), size=T_a, mode="linear", align_corners=False)[0].T
            hq_l.append(hq_a); ht_l.append(ht_a)
        return torch.cat(hq_l, dim=0), torch.cat(ht_l, dim=0)

    Hq_tr, Ht_tr = _collect_qwen_tts(ls_train)
    Hq_te, Ht_te = _collect_qwen_tts(ls_clean[:12])

    # Pathway 1: SpeechT5 (768) <-> Qwen3.5 (1024) Isometric Procrustes + Whitened Ridge (1024 -> 768)
    br_t2q = ProcrustesBridge(768, 1024).double()
    br_t2q.fit(Ht_tr.double(), Hq_tr.double(), scale_mode="isometric")
    rd_q2t = fit_whitened_cv_ridge(Hq_tr, Ht_tr, clip_sigma=6.0)
    p1_tts = {
        "n_train_aligned_tokens": int(Hq_tr.shape[0]),
        "tts_768_to_qwen_1024_procrustes_ood_cka": round(linear_cka(br_t2q.forward_to_llm(Ht_te.double()).float(), Hq_te), 4),
        "tts_768_to_qwen_1024_procrustes_ood_cos": round(centered_cosine(br_t2q.forward_to_llm(Ht_te.double()).float(), Hq_te), 4),
        "qwen_1024_to_tts_768_ridge_ood_cka": round(linear_cka(apply_ridge(rd_q2t, Hq_te), Ht_te), 4),
        "qwen_1024_to_tts_768_ridge_ood_cos": round(centered_cosine(apply_ridge(rd_q2t, Hq_te), Ht_te), 4),
    }
    print(f"  [5 P1 Qwen3.5(1024) <-> SpeechT5(768)] {p1_tts}", flush=True)

    # Train a pure Qwen3.5-donor R-GDN-4D oscillator coprocessor & splice into SpeechT5 Encoder L3!
    q_mu, q_sd = Hq_tr.mean(0, keepdim=True), Hq_tr.std(0, keepdim=True).clamp_min(1e-3)
    Hq_n = (Hq_tr - q_mu) / q_sd
    _, _, Vt_q = torch.linalg.svd(Hq_n, full_matrices=False)
    U_q = Vt_q[:96].clone()
    torch.manual_seed(0)
    q_cop = OscillatorySequenceMixer(d_model=96, n_heads=4, d_k=12, d_v=12, kind="rgdn_4d", max_alpha=0.985)
    Zq = (Hq_n @ U_q.T).unsqueeze(0)
    opt_q = torch.optim.AdamW(q_cop.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(80):
        dz, _ = q_cop(Zq[:, :-1, :])
        loss = F.mse_loss(dz, Zq[:, 1:, :] - Zq[:, :-1, :])
        opt_q.zero_grad(); loss.backward(); opt_q.step()
    q_cop.eval()

    eval_utts = [norm_asr_text(e["text"]) for e in ls_clean[:8] if len(norm_asr_text(e["text"]).split()) >= 4]

    @torch.no_grad()
    def _synth_and_score(hook_fn=None) -> Dict[str, Any]:
        hnd = tts_enc_layers[6].register_forward_hook(hook_fn) if hook_fn is not None else None
        waves, mels = [], []
        try:
            for txt in eval_utts:
                t_ids = proc_tts(text=txt, return_tensors="pt")["input_ids"].to(device)
                mel = mod_tts.generate_speech(t_ids, speaker_embeddings=spk_emb)  # (T_mel, 80)
                wav = vocoder(mel).detach().float().cpu().numpy()
                mels.append(mel.detach().float().cpu())
                waves.append({"wav": wav.astype(np.float32), "sr": 16000, "text": txt})
        finally:
            if hnd is not None:
                hnd.remove()
        hyps = whisper_transcribe_batch(m_base_asr, p_asr, waves, device)
        wer = compute_wer_pct(eval_utts, hyps)
        return {"roundtrip_whisper_base_wer_pct": wer, "mels": mels, "sample_hyp": hyps[0] if hyps else ""}

    base_tts = _synth_and_score(None)

    def _zero_tts_l3(_m, _a, out):
        return (torch.zeros_like(out[0]),) + out[1:] if isinstance(out, tuple) else torch.zeros_like(out)

    zero_tts = _synth_and_score(_zero_tts_l3)

    def _qwen_cop_tts_hook(_m, _a, out):
        h = out[0] if isinstance(out, tuple) else out  # (1, T, 768)
        with torch.no_grad():
            hq_lift = br_t2q.forward_to_llm(h[0].detach().cpu().double()).float()
            z_in = ((hq_lift - q_mu) / q_sd) @ U_q.T
            dz, _ = q_cop(z_in.unsqueeze(0))
            hq_upd = hq_lift + (dz[0] @ U_q) * q_sd
            ht_ret = apply_ridge(rd_q2t, hq_upd)
            delta_t = (ht_ret - h[0].detach().float().cpu()).to(h.device, h.dtype)
        hn = h + 0.10 * delta_t.unsqueeze(0)
        return (hn,) + out[1:] if isinstance(out, tuple) else hn

    cop_tts = _synth_and_score(_qwen_cop_tts_hook)

    def _mel_l1(m_list_a, m_list_b) -> float:
        ds = []
        for ma, mb in zip(m_list_a, m_list_b):
            t_m = min(ma.shape[0], mb.shape[0])
            ds.append(float((ma[:t_m] - mb[:t_m]).abs().mean().item()))
        return round(sum(ds) / max(1, len(ds)), 4)

    res_tts = {
        "n_eval_utterances": len(eval_utts),
        "P1_qwen35_speecht5_alignment": p1_tts,
        "stock_speecht5_roundtrip_wer_pct": base_tts["roundtrip_whisper_base_wer_pct"],
        "zero_skip_L3_knockout": {
            "roundtrip_wer_pct": zero_tts["roundtrip_whisper_base_wer_pct"],
            "mel_l1_vs_stock": _mel_l1(zero_tts["mels"], base_tts["mels"]),
        },
        "qwen35_donor_rgdn4d_coprocessor_a010": {
            "roundtrip_wer_pct": cop_tts["roundtrip_whisper_base_wer_pct"],
            "mel_l1_vs_stock": _mel_l1(cop_tts["mels"], base_tts["mels"]),
            "sample_ref": eval_utts[0] if eval_utts else "",
            "sample_hyp_stock": base_tts["sample_hyp"],
            "sample_hyp_cop": cop_tts["sample_hyp"],
        },
    }
    print(
        f"  [5 TTS Round-Trip Whisper-Base WER] Stock={res_tts['stock_speecht5_roundtrip_wer_pct']:.2f}% | "
        f"ZeroSkip-L3={res_tts['zero_skip_L3_knockout']['roundtrip_wer_pct']:.2f}% (Mel L1={res_tts['zero_skip_L3_knockout']['mel_l1_vs_stock']:.3f}) | "
        f"Qwen3.5-Donor R-GDN-4D Cop={res_tts['qwen35_donor_rgdn4d_coprocessor_a010']['roundtrip_wer_pct']:.2f}% "
        f"(Mel L1={res_tts['qwen35_donor_rgdn4d_coprocessor_a010']['mel_l1_vs_stock']:.3f})",
        flush=True,
    )
    del mod_tts, vocoder
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    return res_tts


def main() -> None:
    parser = argparse.ArgumentParser(description="Real Speech LibriSpeech WER, Standalone Audio ONN, Cross-Family Audio, LLM<->STT & LLM<->TTS")
    parser.add_argument("--n-train", type=int, default=28)
    parser.add_argument("--n-eval", type=int, default=20)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", type=str, default="proofs/real_speech_wer_and_crossmodal_receipt.json")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Streaming LibriSpeech (validation.clean for calibration, test.clean + test.other for eval) on {device}...", flush=True)
    ls_train = stream_librispeech("clean", "validation", n_items=args.n_train)
    ls_clean = stream_librispeech("clean", "test", n_items=args.n_eval)
    ls_other = stream_librispeech("other", "test", n_items=args.n_eval)
    print(f"Streamed LibriSpeech: train(val.clean)={len(ls_train)}, test.clean={len(ls_clean)}, test.other={len(ls_other)}", flush=True)

    # Load stock Whisper-tiny and Whisper-base (already cached!)
    p_tiny = WhisperProcessor.from_pretrained("openai/whisper-tiny")
    m_tiny = WhisperForConditionalGeneration.from_pretrained("openai/whisper-tiny").to(device).eval()
    p_base = WhisperProcessor.from_pretrained("openai/whisper-base")
    m_base = WhisperForConditionalGeneration.from_pretrained("openai/whisper-base").to(device).eval()

    # PART 1: Baseline LibriSpeech WER Harness
    print("\n=== PART 1: Real Speech WER Baseline (LibriSpeech test.clean + test.other) ===", flush=True)
    refs_c = [e["text"] for e in ls_clean]
    refs_o = [e["text"] for e in ls_other]
    hyps_t_c = whisper_transcribe_batch(m_tiny, p_tiny, ls_clean, device)
    hyps_t_o = whisper_transcribe_batch(m_tiny, p_tiny, ls_other, device)
    hyps_b_c = whisper_transcribe_batch(m_base, p_base, ls_clean, device)
    hyps_b_o = whisper_transcribe_batch(m_base, p_base, ls_other, device)
    part1 = {
        "n_test_clean": len(ls_clean),
        "n_test_other": len(ls_other),
        "stock_whisper_tiny": {
            "test_clean_wer_pct": compute_wer_pct(refs_c, hyps_t_c),
            "test_other_wer_pct": compute_wer_pct(refs_o, hyps_t_o),
        },
        "stock_whisper_base": {
            "test_clean_wer_pct": compute_wer_pct(refs_c, hyps_b_c),
            "test_other_wer_pct": compute_wer_pct(refs_o, hyps_b_o),
        },
        "sample_utterances": [
            {"split": "test.clean", "ref": refs_c[0], "tiny": hyps_t_c[0], "base": hyps_b_c[0]},
            {"split": "test.other", "ref": refs_o[0], "tiny": hyps_t_o[0], "base": hyps_b_o[0]},
        ],
    }
    print(
        f"  Stock whisper-tiny: clean={part1['stock_whisper_tiny']['test_clean_wer_pct']:.2f}% | other={part1['stock_whisper_tiny']['test_other_wer_pct']:.2f}%\n"
        f"  Stock whisper-base: clean={part1['stock_whisper_base']['test_clean_wer_pct']:.2f}% | other={part1['stock_whisper_base']['test_other_wer_pct']:.2f}%",
        flush=True,
    )

    # PART 2: True Standalone Raw Log-Mel Audio ONN (ZERO Whisper!)
    part2 = run_part2_standalone_raw_mel_onn(p_tiny.feature_extractor, ls_train, ls_clean, seeds=args.seeds)

    # PART 3: Live whisper-tiny self_attn Replacement + Cross-Family wav2vec2-base-960h -> whisper-tiny
    part3 = run_part3_whisper_attn_replace_and_crossfamily_audio(m_tiny, p_tiny, m_base, ls_train, ls_clean, ls_other, device)

    # Load Qwen3.5-0.8B for Parts 4 & 5
    tok_q = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
    mod_q = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B", dtype=torch.bfloat16).to(device).eval()

    # PART 4: Whisper-tiny <-> Qwen3.5-0.8B Decoder & Procrustes Shootout
    part4 = run_part4_whisper_qwen35_shootout(m_tiny, p_tiny, mod_q, tok_q, ls_train, ls_clean, ls_other, device)

    # PART 5: Qwen3.5-0.8B <-> SpeechT5 TTS + HiFi-GAN
    part5 = run_part5_llm_to_tts(mod_q, tok_q, m_base, p_base, ls_train, ls_clean, device)

    payload: Dict[str, Any] = {
        "schema": "onn.real_speech_wer_and_crossmodal.v1",
        "device": str(device),
        "seeds": args.seeds,
        "Part1_librispeech_baseline_wer": part1,
        "Part2_standalone_raw_mel_audio_onn": part2,
        "Part3_whisper_attn_replace_and_wav2vec2_donor": part3,
        "Part4_whisper_qwen35_decoder_shootout": part4,
        "Part5_qwen35_speecht5_tts": part5,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["receipt_sha256"] = hashlib.sha256(raw).hexdigest()

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Real Speech WER & Cross-Modal receipt -> {out_path} ({payload['elapsed_sec']}s, sha256={payload['receipt_sha256'][:16]})", flush=True)


if __name__ == "__main__":
    main()
