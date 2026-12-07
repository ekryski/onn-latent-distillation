"""
Track 3: Butter Production Speech Stack & Statistically Powered WER Scale-Up
  Aligned with `/Users/eric/waffuru/butter/planning/swift-to-rust-parity/SPEECH_MODELS.md`:
    - STT: `nvidia/parakeet-tdt-0.6b-v3` (FastConformer d=1024, L=24 — Butter flagship batch STT),
           `Qwen/Qwen3-ASR-0.6B` (AuT d=896, L=18 + Qwen3 d=1024),
           `Qwen/Qwen3-ASR-1.7B` (AuT d=1024, L=24 + Qwen3 d=2048),
           `openai/whisper-tiny` (d=384, L=4) & `openai/whisper-large-v3-turbo` (d=1280, L=32)
    - TTS: `hexgrad/Kokoro-82M` (`af_heart` — Butter default TTS, 82M Apache 2.0, PL-BERT d=768)
           & `microsoft/speecht5_tts` + `HiFi-GAN` (`N=50` statistically powered follow-up!)

Parts:
  Part 3A — Statistically Powered LibriSpeech Baselines (`N=100 test.clean + N=100 test.other`)
            across Butter's STT Stack (Parakeet v3, Qwen3-ASR-0.6B/1.7B, Whisper-Tiny, Whisper-Large-v3-Turbo).
  Part 3B — Cross-Architecture Butter STT Latent Geometry (`Parakeet v3 <-> Qwen3-ASR <-> Whisper`),
            Live `Parakeet-TDT-0.6B-v3` FastConformer `L16.self_attn -> Bi-R-GDN-4D` Replacement
            (with `zero_skip_attn` knockout control -> real WER!), AND Pathway 4 Cross-Architecture
            Coprocessors (`Parakeet v3` & `Qwen3-ASR-1.7B` donors -> `Qwen3-ASR-0.6B` & `whisper-tiny`).
  Part 3C — Statistically Powered Whisper Streaming `Bi-R-GDN-4D` Encoder (`N_train=250` + End-to-End
            Decoder Logit-KL + `whisper-large-v3-turbo` teacher, evaluated on `N=100 + 100`) AND
            Diagnostic Fix of P2/P3 Whisper L2 MLP Replacement (native target + padding frames + Ridge skip!).
  Part 3D — Statistically Powered TTS Round-Trip WER (`N=50` + 10,000-Permutation Paired p-values):
            (1) `Qwen3.5-2B -> SpeechT5 + HiFi-GAN` (`N=50`),
            (2) `Qwen3.5-2B -> Kokoro-82M (af_heart)` P1 PL-BERT geometry + live P4 `R-GDN-4D` coprocessor (`N=50`).

Usage:
    .venv/bin/python -m onn_geometry.exp_butter_speech_scaleup \
        --out proofs/butter_speech_scaleup_receipt.json
"""

from __future__ import annotations

import argparse
import gc
import glob
import hashlib
import io
import json
import math
import os
import pathlib
import random
import re
import time
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import jiwer
import numpy as np
import scipy.signal
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import Audio, load_dataset
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    ParakeetForTDT,
    ParakeetProcessor,
    Qwen3ASRConfig,
    Qwen3ASRForConditionalGeneration,
    Qwen3ASRProcessor,
    SpeechT5ForTextToSpeech,
    SpeechT5HifiGan,
    SpeechT5Processor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

warnings.filterwarnings("ignore", message="Using the model-agnostic default")

from .procrustes import ProcrustesBridge, centered_cosine, linear_cka
from .rotational_gdn import OscillatorySequenceMixer
from .stuart_landau import RealWidelyLinearStuartLandau
from .swiglu_resolvent import resolvent_invert


# =============================================================================
# 1. NORMALIZED WER, PAIRED PERMUTATION TEST, & STREAMING LIBRISPEECH
# =============================================================================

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


def paired_wer_stats(refs: List[str], hyps_base: List[str], hyps_cand: List[str], n_perm: int = 10000, seed: int = 0) -> Dict[str, Any]:
    """
    Exact utterance-level paired permutation test + bootstrap 95% CI on `ΔWER = WER(cand) - WER(base)`.
    Negative `delta_wer_pp` means `cand` has LOWER (better) error rate than `base`!
    """
    errs_b, errs_c, n_words = [], [], []
    for r, hb, hc in zip(refs, hyps_base, hyps_cand):
        rn = norm_asr_text(r)
        if not rn:
            continue
        nw = len(rn.split())
        wb = jiwer.process_words(rn, norm_asr_text(hb))
        wc = jiwer.process_words(rn, norm_asr_text(hc))
        eb = wb.substitutions + wb.deletions + wb.insertions
        ec = wc.substitutions + wc.deletions + wc.insertions
        errs_b.append(eb)
        errs_c.append(ec)
        n_words.append(nw)

    tot_w = max(1, sum(n_words))
    wer_b = 100.0 * sum(errs_b) / tot_w
    wer_c = 100.0 * sum(errs_c) / tot_w
    obs_diff = wer_c - wer_b  # percentage points

    diffs = np.array([c - b for b, c in zip(errs_b, errs_c)], dtype=np.float64)
    n_u = len(diffs)
    rng = np.random.default_rng(seed)
    # Two-sided paired sign-flip permutation test on total word-error difference
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n_u))
    perm_diffs = (signs @ diffs) * (100.0 / tot_w)
    p_val = float((np.abs(perm_diffs) >= abs(obs_diff) - 1e-12).mean())

    # Paired bootstrap 95% CI on ΔWER
    nw_arr = np.array(n_words, dtype=np.float64)
    idx = rng.integers(0, n_u, size=(2000, n_u))
    boot_d = 100.0 * diffs[idx].sum(axis=1) / np.maximum(1.0, nw_arr[idx].sum(axis=1))
    ci_lo, ci_hi = float(np.percentile(boot_d, 2.5)), float(np.percentile(boot_d, 97.5))

    improved = int((diffs < 0).sum())
    worsened = int((diffs > 0).sum())
    return {
        "n_utterances": n_u,
        "base_wer_pct": round(wer_b, 2),
        "cand_wer_pct": round(wer_c, 2),
        "delta_wer_pp": round(obs_diff, 2),
        "ci95_delta_pp": [round(ci_lo, 2), round(ci_hi, 2)],
        "paired_perm_p": round(p_val, 4),
        "utts_improved_worsened": f"+{improved}/-{worsened}",
    }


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
    n_fit = max(32, int(0.8 * X64.shape[0]))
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
    return {"W": W_all, "mu_x": mu_xa, "sd_x": sd_xa, "mu_y": mu_ya, "sd_y": sd_ya, "lam": best_lam, "clip_sigma": clip_sigma}


def apply_ridge(rd: Dict[str, Any], X: torch.Tensor) -> torch.Tensor:
    dev = X.device
    cs = rd.get("clip_sigma", 6.0)
    Xn = ((X.float() - rd["mu_x"].float().to(dev)) / rd["sd_x"].float().to(dev)).clamp(-cs, cs)
    return (Xn @ rd["W"].float().to(dev)) * rd["sd_y"].float().to(dev) + rd["mu_y"].float().to(dev)


def align_frame_lists(A_list: List[torch.Tensor], B_list: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
    """Linearly interpolate each utterance's A frames `(T_a, D_a)` to match B's exact length `T_b`."""
    a_cat, b_cat, a_aligned = [], [], []
    for ha, hb in zip(A_list, B_list):
        tb = hb.shape[0]
        ha_a = F.interpolate(ha.float().T.unsqueeze(0), size=tb, mode="linear", align_corners=False)[0].T
        a_cat.append(ha_a)
        b_cat.append(hb.float())
        a_aligned.append(ha_a)
    return torch.cat(a_cat, dim=0), torch.cat(b_cat, dim=0), a_aligned


# =============================================================================
# 2. REUSABLE MODULES: BI-R-GDN-4D ATTENTION REPLACER & R-GDN-4D COPROCESSOR
# =============================================================================

class BiRGDN4DAttnReplacer(nn.Module):
    """Bidirectional O(1)-state Non-Abelian R-GDN-4D replacement for encoder self-attention."""

    def __init__(self, d_model: int, d_hid: int = 96, n_heads: int = 4, d_k: int = 16) -> None:
        super().__init__()
        self.in_p = nn.Linear(d_model, d_hid)
        self.fwd = OscillatorySequenceMixer(d_model=d_hid, n_heads=n_heads, d_k=d_k, d_v=d_k, kind="rgdn_4d", max_alpha=0.99)
        self.bwd = OscillatorySequenceMixer(d_model=d_hid, n_heads=n_heads, d_k=d_k, d_v=d_k, kind="rgdn_4d", max_alpha=0.99)
        self.out_p = nn.Linear(d_hid * 2, d_model)
        self.skip_lin = nn.Linear(d_model, d_model)

    def warm_start_ridge(self, X: torch.Tensor, Y: torch.Tensor) -> None:
        rd = fit_whitened_cv_ridge(X, Y, clip_sigma=6.0)
        with torch.no_grad():
            W_eff = ((rd["W"] / rd["sd_x"].T) * rd["sd_y"]).T.float()
            b_eff = (rd["mu_y"].float() - rd["mu_x"].float() @ W_eff.T).squeeze(0)
            self.skip_lin.weight.copy_(W_eff)
            self.skip_lin.bias.copy_(b_eff)
            nn.init.zeros_(self.out_p.weight)
            nn.init.zeros_(self.out_p.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.in_p(x.float())
        yf, _ = self.fwd(z)
        yb, _ = self.bwd(torch.flip(z, dims=[1]))
        yb = torch.flip(yb, dims=[1])
        return self.skip_lin(x.float()) + self.out_p(torch.cat([yf, yb], dim=-1))


class AudioDonorRGDNCop(nn.Module):
    """Lightweight standalone R-GDN-4D residual coprocessor for audio encoders & TTS."""

    def __init__(self, d_model: int, d_hid: int = 96) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.in_p = nn.Linear(d_model, d_hid)
        self.mix = OscillatorySequenceMixer(d_model=d_hid, n_heads=4, d_k=16, d_v=16, kind="rgdn_4d", max_alpha=0.985)
        self.out_p = nn.Linear(d_hid, d_model)
        nn.init.zeros_(self.out_p.weight)
        nn.init.zeros_(self.out_p.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, _ = self.mix(self.in_p(self.norm(x.float())))
        return self.out_p(y)


# =============================================================================
# 3. MODEL TRANSCRIPTION & ENCODER CAPTURE HELPERS
# =============================================================================

@torch.no_grad()
def whisper_transcribe(
    model: WhisperForConditionalGeneration,
    proc: WhisperProcessor,
    items: List[Dict[str, Any]],
    device: torch.device,
    hook_fn=None,
    hook_module=None,
    with_kwargs: bool = False,
) -> List[str]:
    hnd = hook_module.register_forward_hook(hook_fn, with_kwargs=with_kwargs) if (hook_fn is not None and hook_module is not None) else None
    hyps: List[str] = []
    try:
        for ex in items:
            feats = proc.feature_extractor(ex["wav"], sampling_rate=16000, return_tensors="pt").input_features.to(device, dtype=model.dtype)
            gen_ids = model.generate(feats, language="en", task="transcribe", max_new_tokens=96, do_sample=False)
            hyps.append(proc.batch_decode(gen_ids, skip_special_tokens=True)[0].strip())
    finally:
        if hnd is not None:
            hnd.remove()
    return hyps


@torch.no_grad()
def parakeet_transcribe_and_cap(
    model: ParakeetForTDT,
    proc: ParakeetProcessor,
    items: List[Dict[str, Any]],
    device: torch.device,
    tap_layer_idx: Optional[int] = None,
    cap_attn_io: bool = False,
    do_decode: bool = True,
    hook_fn=None,
    hook_module=None,
    with_kwargs: bool = False,
) -> Tuple[List[str], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
    hyps: List[str] = []
    h_out_list, xa_list, ya_list = [], [], []
    hnd = hook_module.register_forward_hook(hook_fn, with_kwargs=with_kwargs) if (hook_fn is not None and hook_module is not None) else None
    try:
        for ex in items:
            inp = proc(ex["wav"], sampling_rate=16000, return_tensors="pt")
            inp = {k: (v.to(device, dtype=model.dtype) if torch.is_floating_point(v) else v.to(device)) for k, v in inp.items()}

            cap: Dict[str, torch.Tensor] = {}
            thks = []
            if tap_layer_idx is not None:
                lay = model.encoder.layers[tap_layer_idx]
                thks.append(lay.register_forward_hook(lambda _m, _a, o: cap.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[0].detach().float().cpu())))
                if cap_attn_io:
                    thks.append(
                        lay.self_attn.register_forward_pre_hook(
                            lambda _m, a, kw: cap.__setitem__("xa", (a[0] if a else kw["hidden_states"])[0].detach().float().cpu()),
                            with_kwargs=True,
                        )
                    )
                    thks.append(
                        lay.self_attn.register_forward_hook(
                            lambda _m, _a, o: cap.__setitem__("ya", (o[0] if isinstance(o, tuple) else o)[0].detach().float().cpu())
                        )
                    )
            try:
                if do_decode:
                    out = model.generate(**inp)
                    seqs = out.sequences if hasattr(out, "sequences") else out
                    hyps.append(proc.batch_decode(seqs, skip_special_tokens=True)[0].strip())
                else:
                    # Encoder-only forward pass for fast training-frame capture!
                    model.encoder(input_features=inp["input_features"], attention_mask=inp.get("attention_mask"))
            finally:
                for hk in thks:
                    hk.remove()

            if tap_layer_idx is not None:
                h_out_list.append(cap["h"])
                if cap_attn_io:
                    xa_list.append(cap["xa"])
                    ya_list.append(cap["ya"])
    finally:
        if hnd is not None:
            hnd.remove()
    return hyps, h_out_list, xa_list, ya_list


QWEN3_ASR_PROMPT = (
    "<|im_start|>system\n<|im_end|>\n"
    "<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n"
    "<|im_start|>assistant\nlanguage English<asr_text>"
)


def load_qwen3_asr_fixed(model_id: str, dtype: torch.dtype, device: torch.device) -> Qwen3ASRForConditionalGeneration:
    """
    Load HF `Qwen/Qwen3-ASR-*` cleanly into `transformers 5.26` `Qwen3ASRForConditionalGeneration`
    (remapping `thinker.*` weight prefixes and reading nested `thinker_config` subconfigs!).
    """
    snap = snapshot_download(model_id)
    raw_cfg = json.load(open(os.path.join(snap, "config.json"), "r", encoding="utf-8"))
    tc = raw_cfg.get("thinker_config", raw_cfg)
    ac = dict(tc["audio_config"])
    ac["model_type"] = "qwen3_asr_encoder"
    tx = dict(tc["text_config"])
    tx["model_type"] = "qwen3"
    cfg = Qwen3ASRConfig(audio_config=ac, text_config=tx, audio_token_id=tc.get("audio_token_id", 151676))
    prev_dt = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        model = Qwen3ASRForConditionalGeneration(cfg)
    finally:
        torch.set_default_dtype(prev_dt)
    sd: Dict[str, torch.Tensor] = {}
    for fn in sorted(glob.glob(os.path.join(snap, "*.safetensors"))):
        for k, v in load_file(fn).items():
            if k.startswith("thinker.audio_tower.proj1."):
                nk = k.replace("thinker.audio_tower.proj1.", "model.multi_modal_projector.linear_1.")
            elif k.startswith("thinker.audio_tower.proj2."):
                nk = k.replace("thinker.audio_tower.proj2.", "model.multi_modal_projector.linear_2.")
            elif k.startswith("thinker.audio_tower."):
                nk = k.replace("thinker.audio_tower.", "model.audio_tower.")
            elif k.startswith("thinker.model."):
                nk = k.replace("thinker.model.", "model.language_model.")
            elif k.startswith("thinker.lm_head."):
                nk = k.replace("thinker.lm_head.", "lm_head.")
            else:
                nk = k
            sd[nk] = v.to(dtype=dtype)
    if "lm_head.weight" not in sd and "model.language_model.embed_tokens.weight" in sd:
        sd["lm_head.weight"] = sd["model.language_model.embed_tokens.weight"]
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    assert len(missing) == 0 and len(unexpected) == 0, f"Qwen3-ASR load mismatch: missing={missing}, unexpected={unexpected}"
    print(f"  Loaded {model_id} cleanly (missing=0, unexpected=0)", flush=True)
    return model.to(device=device, dtype=dtype).eval()


@torch.no_grad()
def qwen3_asr_transcribe_and_cap(
    model: Qwen3ASRForConditionalGeneration,
    proc: Qwen3ASRProcessor,
    items: List[Dict[str, Any]],
    device: torch.device,
    tap_layer_idx: Optional[int] = None,
    do_decode: bool = True,
    hook_fn=None,
    hook_module=None,
) -> Tuple[List[str], List[torch.Tensor]]:
    hyps: List[str] = []
    h_out_list: List[torch.Tensor] = []
    hnd = hook_module.register_forward_hook(hook_fn) if (hook_fn is not None and hook_module is not None) else None
    try:
        for ex in items:
            inp = proc(text=QWEN3_ASR_PROMPT, audio=ex["wav"], return_tensors="pt")
            # Qwen3ASREncoder requires padded_feature_length to be a multiple of n_window*2 = 100!
            t_f = inp["input_features"].shape[-1]
            pad_n = (100 - (t_f % 100)) % 100
            if pad_n > 0:
                inp["input_features"] = F.pad(inp["input_features"], (0, pad_n))
                if "input_features_mask" in inp:
                    inp["input_features_mask"] = F.pad(inp["input_features_mask"], (0, pad_n), value=0)
            inp = {k: (v.to(device, dtype=model.dtype) if torch.is_floating_point(v) else v.to(device)) for k, v in inp.items()}
            cap: Dict[str, torch.Tensor] = {}
            thk = None
            if tap_layer_idx is not None:
                lay = model.model.audio_tower.layers[tap_layer_idx]
                thk = lay.register_forward_hook(
                    lambda _m, _a, o: cap.__setitem__("h", (o[0] if isinstance(o, tuple) else o).detach().float().cpu())
                )
            try:
                if do_decode:
                    p_len = inp["input_ids"].shape[1]
                    out = model.generate(**inp, max_new_tokens=96, do_sample=False)
                    txt = proc.batch_decode(out[:, p_len:], skip_special_tokens=True)[0].strip()
                    if "<asr_text>" in txt:
                        txt = txt.split("<asr_text>")[-1].strip()
                    hyps.append(txt)
                else:
                    # Audio-tower-only forward pass for fast frame capture!
                    model.model.get_audio_features(inp["input_features"], inp.get("input_features_mask"))
            finally:
                if thk is not None:
                    thk.remove()

            if tap_layer_idx is not None:
                t_cap = cap["h"]
                if t_cap.ndim == 3:
                    t_cap = t_cap[0]
                h_out_list.append(t_cap)
    finally:
        if hnd is not None:
            hnd.remove()
    return hyps, h_out_list


# =============================================================================
# 4. MAIN ORCHESTRATOR
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-train", type=int, default=200, help="LibriSpeech train.clean.100 utterances for distillation")
    parser.add_argument("--n-eval", type=int, default=100, help="LibriSpeech test.clean & test.other eval utterances each")
    parser.add_argument("--n-tts", type=int, default=50, help="Utterances for statistically powered TTS round-trip WER")
    parser.add_argument("--out", type=str, default="proofs/butter_speech_scaleup_receipt.json")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[Track 3: Butter Production Speech Stack & Statistically Powered Scale-Up] device={device}", flush=True)

    # Stream strictly disjoint LibriSpeech splits (`validation.clean` + `train.100` for train; `test.clean` & `test.other` for eval)
    print(f"Streaming LibriSpeech: train={args.n_train}, test.clean={args.n_eval}, test.other={args.n_eval}...", flush=True)
    ls_train = stream_librispeech("clean", "train.100", n_items=args.n_train, max_sec=8.5)
    ls_clean = stream_librispeech("clean", "test", n_items=args.n_eval, max_sec=10.0)
    ls_other = stream_librispeech("other", "test", n_items=args.n_eval, max_sec=10.0)
    refs_c = [e["text"] for e in ls_clean]
    refs_o = [e["text"] for e in ls_other]
    print(f"  Loaded train={len(ls_train)}, test.clean={len(ls_clean)}, test.other={len(ls_other)}", flush=True)

    receipt: Dict[str, Any] = {
        "schema": "onn.butter_speech_scaleup.v1",
        "device": str(device),
        "dataset": {
            "source": "openslr/librispeech_asr",
            "n_train": len(ls_train),
            "n_test_clean": len(ls_clean),
            "n_test_other": len(ls_other),
            "n_tts_eval": args.n_tts,
        },
        "Part3A_butter_stt_baselines": {},
        "Part3B_butter_cross_arch_geometry_and_live_wer": {},
        "Part3C_whisper_scaled_rgdn4d_and_fixed_p2_p3": {},
        "Part3D_statistically_powered_tts_N50": {},
    }

    # =========================================================================
    # STAGE 1: `nvidia/parakeet-tdt-0.6b-v3` (Butter Flagship FastConformer STT!)
    #   - Baseline WER (N=100 + 100)
    #   - Capture L16 (d=1024) activations for P1 geometry + P4 distillation
    #   - Live L16.self_attn Replacement (`zero_skip_attn` knockout vs Bi-R-GDN-4D!)
    # =========================================================================
    print("\n=== STAGE 1: nvidia/parakeet-tdt-0.6b-v3 (Butter Flagship FastConformer TDT) ===", flush=True)
    p_pk = ParakeetProcessor.from_pretrained("nvidia/parakeet-tdt-0.6b-v3")
    m_pk = ParakeetForTDT.from_pretrained("nvidia/parakeet-tdt-0.6b-v3", dtype=torch.float32).to(device).eval()
    PK_TAP = 16  # Upper-middle FastConformer block out of 24 (d=1024)

    hyps_pk_c, h_pk_c, _, _ = parakeet_transcribe_and_cap(m_pk, p_pk, ls_clean, device, tap_layer_idx=PK_TAP, do_decode=True)
    hyps_pk_o, h_pk_o, _, _ = parakeet_transcribe_and_cap(m_pk, p_pk, ls_other, device, tap_layer_idx=PK_TAP, do_decode=True)
    wer_pk_c, wer_pk_o = compute_wer_pct(refs_c, hyps_pk_c), compute_wer_pct(refs_o, hyps_pk_o)
    receipt["Part3A_butter_stt_baselines"]["parakeet_tdt_0.6b_v3"] = {
        "model_id": "nvidia/parakeet-tdt-0.6b-v3",
        "arch": "FastConformer (d=1024, L=24) + TDT",
        "test_clean_wer_pct": wer_pk_c,
        "test_other_wer_pct": wer_pk_o,
        "sample_clean_hyp": hyps_pk_c[0],
    }
    print(f"  [Stock Parakeet-TDT-0.6B-v3] test.clean WER={wer_pk_c:.2f}% | test.other WER={wer_pk_o:.2f}% | sample={hyps_pk_c[0]!r}", flush=True)

    # Capture train frames + L16.self_attn IO on Parakeet (encoder-only = super fast!)
    _, h_pk_tr, xa_pk_tr, ya_pk_tr = parakeet_transcribe_and_cap(
        m_pk, p_pk, ls_train, device, tap_layer_idx=PK_TAP, cap_attn_io=True, do_decode=False
    )

    # Live Parakeet v3 L16.self_attn Knockout (`zero_skip_attn`) -> Real WER!
    lay_pk16 = m_pk.encoder.layers[PK_TAP]

    def _pk_zero_attn(_m, _args, _kwargs, out):
        if isinstance(out, tuple):
            return (torch.zeros_like(out[0]),) + out[1:]
        return torch.zeros_like(out)

    hyps_pk_z_c, _, _, _ = parakeet_transcribe_and_cap(m_pk, p_pk, ls_clean, device, do_decode=True, hook_fn=_pk_zero_attn, hook_module=lay_pk16.self_attn, with_kwargs=True)
    hyps_pk_z_o, _, _, _ = parakeet_transcribe_and_cap(m_pk, p_pk, ls_other, device, do_decode=True, hook_fn=_pk_zero_attn, hook_module=lay_pk16.self_attn, with_kwargs=True)
    wer_pk_zc, wer_pk_zo = compute_wer_pct(refs_c, hyps_pk_z_c), compute_wer_pct(refs_o, hyps_pk_z_o)
    print(f"  [Parakeet v3 L16 zero_skip_attn] test.clean WER={wer_pk_zc:.2f}% | test.other WER={wer_pk_zo:.2f}%", flush=True)

    # Also measure 6-layer (25% depth: L14..L19) multi-layer self_attn knockout on Parakeet v3!
    hks_6l = [m_pk.encoder.layers[li].self_attn.register_forward_hook(_pk_zero_attn, with_kwargs=True) for li in range(14, 20)]
    try:
        hyps_pk_z6_c, _, _, _ = parakeet_transcribe_and_cap(m_pk, p_pk, ls_clean, device, do_decode=True)
        hyps_pk_z6_o, _, _, _ = parakeet_transcribe_and_cap(m_pk, p_pk, ls_other, device, do_decode=True)
    finally:
        for hk in hks_6l:
            hk.remove()
    wer_pk_z6c, wer_pk_z6o = compute_wer_pct(refs_c, hyps_pk_z6_c), compute_wer_pct(refs_o, hyps_pk_z6_o)
    print(f"  [Parakeet v3 L14..L19 (6L) zero_skip_attn] test.clean WER={wer_pk_z6c:.2f}% | test.other WER={wer_pk_z6o:.2f}%", flush=True)

    # Train Bidirectional R-GDN-4D Replacement for Parakeet v3 L16.self_attn (d=1024 -> O(1) recurrent attention!)
    print("  Training Bidirectional R-GDN-4D replacement for Parakeet v3 L16.self_attn (200 utts)...", flush=True)
    torch.manual_seed(0)
    rep_pk = BiRGDN4DAttnReplacer(d_model=1024, d_hid=128, n_heads=4, d_k=24)
    rep_pk.warm_start_ridge(torch.cat(xa_pk_tr, dim=0), torch.cat(ya_pk_tr, dim=0))
    rep_pk = rep_pk.to(device)
    opt_pk = torch.optim.AdamW(rep_pk.parameters(), lr=1.5e-3, weight_decay=1e-4)
    rep_pk.train()
    for ep in range(12):
        for xs, ys in zip(xa_pk_tr, ya_pk_tr):
            pred = rep_pk(xs.unsqueeze(0).to(device))[0]
            loss = F.mse_loss(pred, ys.to(device))
            opt_pk.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(rep_pk.parameters(), 1.0)
            opt_pk.step()
    rep_pk.eval()

    def _pk_rgdn_attn(_m, args, kwargs, out):
        x_in = args[0] if args else kwargs["hidden_states"]
        with torch.no_grad():
            y_new = rep_pk(x_in).to(x_in.dtype)
        if isinstance(out, tuple):
            return (y_new,) + out[1:]
        return y_new

    hyps_pk_r_c, _, _, _ = parakeet_transcribe_and_cap(m_pk, p_pk, ls_clean, device, do_decode=True, hook_fn=_pk_rgdn_attn, hook_module=lay_pk16.self_attn, with_kwargs=True)
    hyps_pk_r_o, _, _, _ = parakeet_transcribe_and_cap(m_pk, p_pk, ls_other, device, do_decode=True, hook_fn=_pk_rgdn_attn, hook_module=lay_pk16.self_attn, with_kwargs=True)
    pk_rgdn_c = paired_wer_stats(refs_c, hyps_pk_c, hyps_pk_r_c)
    pk_rgdn_o = paired_wer_stats(refs_o, hyps_pk_o, hyps_pk_r_o)
    print(f"  [Parakeet v3 L16 Bi-R-GDN-4D] test.clean={pk_rgdn_c['cand_wer_pct']:.2f}% (Δ={pk_rgdn_c['delta_wer_pp']:+.2f}pp, p={pk_rgdn_c['paired_perm_p']}) | test.other={pk_rgdn_o['cand_wer_pct']:.2f}% (Δ={pk_rgdn_o['delta_wer_pp']:+.2f}pp, p={pk_rgdn_o['paired_perm_p']})", flush=True)

    receipt["Part3B_butter_cross_arch_geometry_and_live_wer"]["parakeet_v3_L16_self_attn_rgdn4d_replacement"] = {
        "stock_clean_wer_pct": wer_pk_c,
        "stock_other_wer_pct": wer_pk_o,
        "zero_skip_attn_knockout_clean_wer_pct": wer_pk_zc,
        "zero_skip_attn_knockout_other_wer_pct": wer_pk_zo,
        "zero_skip_6L_L14_L19_knockout_clean_wer_pct": wer_pk_z6c,
        "zero_skip_6L_L14_L19_knockout_other_wer_pct": wer_pk_z6o,
        "bi_rgdn4d_n_params": sum(p.numel() for p in rep_pk.parameters()),
        "bi_rgdn4d_clean_stats": pk_rgdn_c,
        "bi_rgdn4d_other_stats": pk_rgdn_o,
    }

    del m_pk, rep_pk, xa_pk_tr, ya_pk_tr
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    # =========================================================================
    # STAGE 2: `Qwen/Qwen3-ASR-1.7B` (Teacher) & `Qwen/Qwen3-ASR-0.6B` (Recipient)
    #   - Baseline WER (N=100 + 100)
    #   - P1 Cross-Arch Geometry (`Parakeet v3 <-> Qwen3-ASR-0.6B`, `Qwen3-ASR-1.7B <-> 0.6B`)
    #   - P4 Standalone `R-GDN-4D` Coprocessors (`Parakeet v3` & `Qwen3-ASR-1.7B` -> `Qwen3-ASR-0.6B`)
    # =========================================================================
    print("\n=== STAGE 2A: Qwen/Qwen3-ASR-1.7B (AuT d=1024 + Qwen3-1.7B) ===", flush=True)
    p_q17 = Qwen3ASRProcessor.from_pretrained("Qwen/Qwen3-ASR-1.7B")
    m_q17 = load_qwen3_asr_fixed("Qwen/Qwen3-ASR-1.7B", dtype=torch.bfloat16, device=device)
    Q17_TAP = 16  # out of 24 audio tower layers (d=1024)
    hyps_q17_c, h_q17_c = qwen3_asr_transcribe_and_cap(m_q17, p_q17, ls_clean, device, tap_layer_idx=Q17_TAP, do_decode=True)
    hyps_q17_o, h_q17_o = qwen3_asr_transcribe_and_cap(m_q17, p_q17, ls_other, device, tap_layer_idx=Q17_TAP, do_decode=True)
    wer_q17_c, wer_q17_o = compute_wer_pct(refs_c, hyps_q17_c), compute_wer_pct(refs_o, hyps_q17_o)
    receipt["Part3A_butter_stt_baselines"]["qwen3_asr_1.7b"] = {
        "model_id": "Qwen/Qwen3-ASR-1.7B",
        "arch": "AuT (d=1024, L=24) + Qwen3 (h=2048, L=28)",
        "test_clean_wer_pct": wer_q17_c,
        "test_other_wer_pct": wer_q17_o,
        "sample_clean_hyp": hyps_q17_c[0],
    }
    print(f"  [Stock Qwen3-ASR-1.7B] test.clean WER={wer_q17_c:.2f}% | test.other WER={wer_q17_o:.2f}% | sample={hyps_q17_c[0]!r}", flush=True)
    _, h_q17_tr = qwen3_asr_transcribe_and_cap(m_q17, p_q17, ls_train[:120], device, tap_layer_idx=Q17_TAP, do_decode=False)

    del m_q17
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    print("\n=== STAGE 2B: Qwen/Qwen3-ASR-0.6B (AuT d=896 + Qwen3-0.6B) + Parakeet/1.7B P1 & P4 ===", flush=True)
    p_q06 = Qwen3ASRProcessor.from_pretrained("Qwen/Qwen3-ASR-0.6B")
    m_q06 = load_qwen3_asr_fixed("Qwen/Qwen3-ASR-0.6B", dtype=torch.bfloat16, device=device)
    Q06_TAP = 12  # out of 18 audio tower layers (d=896)
    hyps_q06_c, h_q06_c = qwen3_asr_transcribe_and_cap(m_q06, p_q06, ls_clean, device, tap_layer_idx=Q06_TAP, do_decode=True)
    hyps_q06_o, h_q06_o = qwen3_asr_transcribe_and_cap(m_q06, p_q06, ls_other, device, tap_layer_idx=Q06_TAP, do_decode=True)
    wer_q06_c, wer_q06_o = compute_wer_pct(refs_c, hyps_q06_c), compute_wer_pct(refs_o, hyps_q06_o)
    receipt["Part3A_butter_stt_baselines"]["qwen3_asr_0.6b"] = {
        "model_id": "Qwen/Qwen3-ASR-0.6B",
        "arch": "AuT (d=896, L=18) + Qwen3 (h=1024, L=28)",
        "test_clean_wer_pct": wer_q06_c,
        "test_other_wer_pct": wer_q06_o,
        "sample_clean_hyp": hyps_q06_c[0],
    }
    print(f"  [Stock Qwen3-ASR-0.6B] test.clean WER={wer_q06_c:.2f}% | test.other WER={wer_q06_o:.2f}% | sample={hyps_q06_c[0]!r}", flush=True)
    _, h_q06_tr = qwen3_asr_transcribe_and_cap(m_q06, p_q06, ls_train[:120], device, tap_layer_idx=Q06_TAP, do_decode=False)

    # P1 Cross-Architecture Geometry: Parakeet v3 (1024) <-> Qwen3-ASR-0.6B (896) AND Qwen3-ASR-1.7B (1024) <-> 0.6B (896)
    p1_audio_pairs: Dict[str, Any] = {}
    for dname, h_d_tr, h_d_c in (
        ("parakeet_v3_fastconformer_1024", h_pk_tr[:120], h_pk_c),
        ("qwen3_asr_1.7b_aut_1024", h_q17_tr, h_q17_c),
    ):
        Xd_tr, Xr_tr, xd_per_tr = align_frame_lists(h_d_tr, h_q06_tr)
        Xd_te, Xr_te, _ = align_frame_lists(h_d_c, h_q06_c)
        rd_d2r = fit_whitened_cv_ridge(Xd_tr, Xr_tr)
        br = ProcrustesBridge(Xr_tr.shape[1], Xd_tr.shape[1]).double()
        br.fit(Xr_tr.double(), Xd_tr.double(), scale_mode="isometric")
        sub = min(2048, Xr_te.shape[0])
        p1_audio_pairs[f"{dname}_to_qwen3_asr_0.6b_896"] = {
            "n_train_frames": int(Xr_tr.shape[0]),
            "stiefel_lift_ood_cos": round(centered_cosine(br.forward_to_llm(Xr_te.double()).float(), Xd_te), 4),
            "stiefel_lift_ood_cka": round(linear_cka(br.forward_to_llm(Xr_te[:sub].double()).float(), Xd_te[:sub]), 4),
            "ridge_compress_ood_cos": round(centered_cosine(apply_ridge(rd_d2r, Xd_te), Xr_te), 4),
            "ridge_compress_ood_cka": round(linear_cka(apply_ridge(rd_d2r, Xd_te[:sub]), Xr_te[:sub]), 4),
        }
        print(f"  [P1 {dname} <-> Qwen3-ASR-0.6B] {p1_audio_pairs[f'{dname}_to_qwen3_asr_0.6b_896']}", flush=True)

        # Train Pathway 4 standalone R-GDN-4D coprocessor on Qwen3-ASR-0.6B Audio Tower L12!
        torch.manual_seed(0)
        cop_q = AudioDonorRGDNCop(d_model=896, d_hid=96).to(device)
        opt_cq = torch.optim.AdamW(cop_q.parameters(), lr=2e-3, weight_decay=1e-3)
        cop_q.train()
        for _ in range(10):
            for hr_u, hd_u in zip(h_q06_tr, xd_per_tr):
                tgt = (apply_ridge(rd_d2r, hd_u) - hr_u).to(device)
                pred = cop_q(hr_u.unsqueeze(0).to(device))[0]
                loss = F.mse_loss(pred, tgt)
                opt_cq.zero_grad(); loss.backward(); opt_cq.step()
        cop_q.eval()

        def _q06_cop_hook(_m, _a, out, _cop=cop_q):
            h = out[0] if isinstance(out, tuple) else out
            is_2d = (h.ndim == 2)
            h3 = h.unsqueeze(0) if is_2d else h
            with torch.no_grad():
                dh = _cop(h3).to(h.dtype)
            hn = h3 + 0.15 * dh
            hn = hn[0] if is_2d else hn
            return (hn,) + out[1:] if isinstance(out, tuple) else hn

        lay_q06 = m_q06.model.audio_tower.layers[Q06_TAP]
        hyps_cq_c, _ = qwen3_asr_transcribe_and_cap(m_q06, p_q06, ls_clean, device, do_decode=True, hook_fn=_q06_cop_hook, hook_module=lay_q06)
        hyps_cq_o, _ = qwen3_asr_transcribe_and_cap(m_q06, p_q06, ls_other, device, do_decode=True, hook_fn=_q06_cop_hook, hook_module=lay_q06)
        st_c = paired_wer_stats(refs_c, hyps_q06_c, hyps_cq_c)
        st_o = paired_wer_stats(refs_o, hyps_q06_o, hyps_cq_o)
        receipt["Part3B_butter_cross_arch_geometry_and_live_wer"][f"P4_{dname}_cop_in_qwen3_asr_0.6b"] = {
            "cop_n_params": sum(p.numel() for p in cop_q.parameters()),
            "test_clean_stats": st_c,
            "test_other_stats": st_o,
        }
        print(f"  [P4 {dname} -> Qwen3-ASR-0.6B] clean={st_c['cand_wer_pct']:.2f}% (Δ={st_c['delta_wer_pp']:+.2f}pp, p={st_c['paired_perm_p']}) | other={st_o['cand_wer_pct']:.2f}% (Δ={st_o['delta_wer_pp']:+.2f}pp, p={st_o['paired_perm_p']})", flush=True)

    receipt["Part3B_butter_cross_arch_geometry_and_live_wer"]["P1_audio_cross_arch_geometry"] = p1_audio_pairs
    del m_q06, h_q06_tr, h_q06_c, h_q06_o, h_q17_tr, h_q17_c, h_q17_o
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    # =========================================================================
    # STAGE 3: `openai/whisper-large-v3-turbo` (Teacher) & `openai/whisper-tiny` (Part 3C!)
    #   - Baselines on N=100 + 100
    #   - P1 `Parakeet v3 <-> Whisper-Tiny` & P4 `Parakeet v3 -> Whisper-Tiny` Coprocessor!
    #   - Scaled Streaming `Bi-R-GDN-4D` L2 `self_attn` (200 utts + End-to-End Logit-KL + Turbo Teacher!)
    #   - Fixed P2/P3 Whisper L2 MLP Diagnostic (native target + padding frames + Ridge skip!)
    # =========================================================================
    print("\n=== STAGE 3A: openai/whisper-large-v3-turbo (Teacher, d=1280) ===", flush=True)
    p_wtb = WhisperProcessor.from_pretrained("openai/whisper-large-v3-turbo")
    m_wtb = WhisperForConditionalGeneration.from_pretrained("openai/whisper-large-v3-turbo", dtype=torch.bfloat16).to(device).eval()
    hyps_wtb_c = whisper_transcribe(m_wtb, p_wtb, ls_clean, device)
    hyps_wtb_o = whisper_transcribe(m_wtb, p_wtb, ls_other, device)
    wer_wtb_c, wer_wtb_o = compute_wer_pct(refs_c, hyps_wtb_c), compute_wer_pct(refs_o, hyps_wtb_o)
    receipt["Part3A_butter_stt_baselines"]["whisper_large_v3_turbo"] = {
        "model_id": "openai/whisper-large-v3-turbo",
        "arch": "Whisper (d=1280, enc=32, dec=4)",
        "test_clean_wer_pct": wer_wtb_c,
        "test_other_wer_pct": wer_wtb_o,
        "sample_clean_hyp": hyps_wtb_c[0],
    }
    print(f"  [Stock Whisper-Large-v3-Turbo] test.clean WER={wer_wtb_c:.2f}% | test.other WER={wer_wtb_o:.2f}%", flush=True)

    # Pre-compute teacher top-K/full decoder logits OR teacher transcripts for turbo-KL distillation on `ls_train`!
    # (Using whisper-large-v3-turbo transcripts as clean pseudo-targets + exact top-64 logit targets for tiny!)
    print("  Capturing whisper-large-v3-turbo teacher decoder logits on 150 train utterances...", flush=True)
    p_tiny = WhisperProcessor.from_pretrained("openai/whisper-tiny")
    m_tiny = WhisperForConditionalGeneration.from_pretrained("openai/whisper-tiny", dtype=torch.float32).to(device).eval()
    for p in m_tiny.parameters():
        p.requires_grad_(False)

    # Whisper-tiny & Whisper-large-v3-turbo have different vocab sizes (51865 vs 51866), so align on shared [:51865]!
    V_SHARED = min(m_tiny.config.vocab_size, m_wtb.config.vocab_size)
    turbo_teacher_pairs: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    # Store (feats_tiny_80mel, dec_inp_ids, topk_idx, topk_logp) for ultra-clean memory-light KL!
    with torch.no_grad():
        for ex in ls_train[:150]:
            f_tb = p_wtb.feature_extractor(ex["wav"], sampling_rate=16000, return_tensors="pt").input_features.to(device, dtype=m_wtb.dtype)
            # Tokenize reference text with whisper-tiny English prompt prefix
            forced = p_tiny.get_decoder_prompt_ids(language="en", task="transcribe")
            prefix_ids = [m_tiny.config.decoder_start_token_id] + [tid for _, tid in forced]
            txt_ids = p_tiny.tokenizer.encode(" " + ex["text"].strip(), add_special_tokens=False)[:64]
            full_ids = prefix_ids + txt_ids + [m_tiny.config.eos_token_id]
            dec_in = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
            dec_tgt = torch.tensor([full_ids[1:]], dtype=torch.long, device=device)

            out_tb = m_wtb(input_features=f_tb, decoder_input_ids=dec_in, use_cache=False)
            logits_tb = out_tb.logits[0, :, :V_SHARED].float()  # (T_dec, V_SHARED)
            lp_tb = F.log_softmax(logits_tb, dim=-1)
            top_v, top_i = lp_tb.topk(64, dim=-1)  # top-64 exact sparse teacher distribution!
            f_tiny = p_tiny.feature_extractor(ex["wav"], sampling_rate=16000, return_tensors="pt").input_features.cpu()
            turbo_teacher_pairs.append((f_tiny, dec_in.cpu(), dec_tgt.cpu(), top_i.cpu(), top_v.cpu()))

    del m_wtb
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    print("\n=== STAGE 3B: openai/whisper-tiny (N=100+100) + Parakeet P1/P4 + Scaled R-GDN-4D Logit-KL + Fixed P2/P3 ===", flush=True)
    hyps_wt_c = whisper_transcribe(m_tiny, p_tiny, ls_clean, device)
    hyps_wt_o = whisper_transcribe(m_tiny, p_tiny, ls_other, device)
    wer_wt_c, wer_wt_o = compute_wer_pct(refs_c, hyps_wt_c), compute_wer_pct(refs_o, hyps_wt_o)
    receipt["Part3A_butter_stt_baselines"]["whisper_tiny"] = {
        "model_id": "openai/whisper-tiny",
        "arch": "Whisper (d=384, enc=4, dec=4)",
        "test_clean_wer_pct": wer_wt_c,
        "test_other_wer_pct": wer_wt_o,
        "sample_clean_hyp": hyps_wt_c[0],
    }
    print(f"  [Stock Whisper-Tiny] test.clean WER={wer_wt_c:.2f}% | test.other WER={wer_wt_o:.2f}%", flush=True)

    # Capture whisper-tiny L2 activations (INCLUDING silent padding frames up to 500 for fixing P2/P3 + attention!)
    lay_t2 = m_tiny.model.encoder.layers[2]

    @torch.no_grad()
    def _cap_wt_l2(items: List[Dict[str, Any]], include_pad_frames: int = 0):
        ht_act, xa_tr, ya_tr, xm_tr, ym_tr = [], [], [], [], []
        for ex in items:
            n_fr = min(500, max(16, int(math.ceil(ex["dur"] * 50.0))))
            n_cap = min(500, n_fr + include_pad_frames)
            f_in = p_tiny.feature_extractor(ex["wav"], sampling_rate=16000, return_tensors="pt").input_features.to(device)
            cap: Dict[str, torch.Tensor] = {}
            h1 = lay_t2.self_attn.register_forward_pre_hook(
                lambda _m, a, kw: cap.__setitem__("xa", (a[0] if a else kw["hidden_states"])[0, :n_cap].detach().float().cpu()),
                with_kwargs=True,
            )
            h2 = lay_t2.self_attn.register_forward_hook(
                lambda _m, _a, o: cap.__setitem__("ya", (o[0] if isinstance(o, tuple) else o)[0, :n_cap].detach().float().cpu())
            )
            h3 = lay_t2.fc1.register_forward_pre_hook(lambda _m, a: cap.__setitem__("xm", a[0][0, :n_cap].detach().float().cpu()))
            h4 = lay_t2.fc2.register_forward_hook(lambda _m, _a, o: cap.__setitem__("ym", o[0, :n_cap].detach().float().cpu()))
            h5 = lay_t2.register_forward_hook(lambda _m, _a, o: cap.__setitem__("ht", (o[0] if isinstance(o, tuple) else o)[0, :n_fr].detach().float().cpu()))
            m_tiny.model.encoder(input_features=f_in)
            for hk in (h1, h2, h3, h4, h5):
                hk.remove()
            ht_act.append(cap["ht"])
            xa_tr.append(cap["xa"]); ya_tr.append(cap["ya"])
            xm_tr.append(cap["xm"]); ym_tr.append(cap["ym"])
        return ht_act, xa_tr, ya_tr, xm_tr, ym_tr

    # Include 60 silent padding frames per utterance in xa/ya/xm/ym so models learn silence cleanly!
    ht_wt_tr, xa_wt_tr, ya_wt_tr, xm_wt_tr, ym_wt_tr = _cap_wt_l2(ls_train, include_pad_frames=60)
    ht_wt_c, _, _, _, _ = _cap_wt_l2(ls_clean, include_pad_frames=0)

    # P1 & P4: Parakeet-TDT-0.6B-v3 (1024) -> Whisper-Tiny (384)
    Xpk_tr, Xwt_tr, pk_al_tr = align_frame_lists(h_pk_tr, ht_wt_tr)
    Xpk_te, Xwt_te, _ = align_frame_lists(h_pk_c, ht_wt_c)
    rd_pk2wt = fit_whitened_cv_ridge(Xpk_tr, Xwt_tr)
    br_wt2pk = ProcrustesBridge(384, 1024).double()
    br_wt2pk.fit(Xwt_tr.double(), Xpk_tr.double(), scale_mode="isometric")
    sub_w = min(2048, Xwt_te.shape[0])
    receipt["Part3B_butter_cross_arch_geometry_and_live_wer"]["P1_audio_cross_arch_geometry"]["parakeet_v3_1024_to_whisper_tiny_384"] = {
        "stiefel_lift_ood_cos": round(centered_cosine(br_wt2pk.forward_to_llm(Xwt_te.double()).float(), Xpk_te), 4),
        "stiefel_lift_ood_cka": round(linear_cka(br_wt2pk.forward_to_llm(Xwt_te[:sub_w].double()).float(), Xpk_te[:sub_w]), 4),
        "ridge_compress_ood_cos": round(centered_cosine(apply_ridge(rd_pk2wt, Xpk_te), Xwt_te), 4),
        "ridge_compress_ood_cka": round(linear_cka(apply_ridge(rd_pk2wt, Xpk_te[:sub_w]), Xwt_te[:sub_w]), 4),
    }
    print(f"  [P1 Parakeet v3 <-> Whisper-Tiny] {receipt['Part3B_butter_cross_arch_geometry_and_live_wer']['P1_audio_cross_arch_geometry']['parakeet_v3_1024_to_whisper_tiny_384']}", flush=True)

    # Train P4 Parakeet-v3-donor R-GDN-4D coprocessor for Whisper-Tiny!
    torch.manual_seed(0)
    cop_pk2wt = AudioDonorRGDNCop(d_model=384, d_hid=96).to(device)
    opt_pw = torch.optim.AdamW(cop_pk2wt.parameters(), lr=2e-3, weight_decay=1e-3)
    cop_pk2wt.train()
    for _ in range(10):
        for hwt_u, hpk_u in zip(ht_wt_tr, pk_al_tr):
            tgt = (apply_ridge(rd_pk2wt, hpk_u) - hwt_u).to(device)
            pred = cop_pk2wt(hwt_u.unsqueeze(0).to(device))[0]
            loss = F.mse_loss(pred, tgt)
            opt_pw.zero_grad(); loss.backward(); opt_pw.step()
    cop_pk2wt.eval()

    def _pk2wt_hook(_m, _a, out):
        h = out[0] if isinstance(out, tuple) else out
        with torch.no_grad():
            dh = cop_pk2wt(h[:, :500, :]).to(h.dtype)
        hn = h.clone()
        hn[:, :500, :] = hn[:, :500, :] + 0.15 * dh
        return (hn,) + out[1:] if isinstance(out, tuple) else hn

    hyps_pw_c = whisper_transcribe(m_tiny, p_tiny, ls_clean, device, hook_fn=_pk2wt_hook, hook_module=lay_t2)
    hyps_pw_o = whisper_transcribe(m_tiny, p_tiny, ls_other, device, hook_fn=_pk2wt_hook, hook_module=lay_t2)
    st_pw_c = paired_wer_stats(refs_c, hyps_wt_c, hyps_pw_c)
    st_pw_o = paired_wer_stats(refs_o, hyps_wt_o, hyps_pw_o)
    receipt["Part3B_butter_cross_arch_geometry_and_live_wer"]["P4_parakeet_v3_cop_in_whisper_tiny"] = {
        "test_clean_stats": st_pw_c,
        "test_other_stats": st_pw_o,
    }
    print(f"  [P4 Parakeet v3 -> Whisper-Tiny] clean={st_pw_c['cand_wer_pct']:.2f}% (Δ={st_pw_c['delta_wer_pp']:+.2f}pp, p={st_pw_c['paired_perm_p']}) | other={st_pw_o['cand_wer_pct']:.2f}% (Δ={st_pw_o['delta_wer_pp']:+.2f}pp, p={st_pw_o['paired_perm_p']})", flush=True)
    del h_pk_tr, h_pk_c, h_pk_o, cop_pk2wt

    # --- PART 3C-1: Scaled Whisper-Tiny L2 `self_attn` -> Bi-R-GDN-4D (200 utts MSE -> End-to-End Logit-KL + Turbo Teacher!) ---
    print("\n=== Part 3C-1: Scaled Whisper-Tiny L2 Bi-R-GDN-4D (200 utts + End-to-End Logit-KL + Turbo Teacher) ===", flush=True)

    def _wt_zero_attn(_m, _a, _kw, out):
        h = out[0] if isinstance(out, tuple) else out
        hn = h.clone(); hn[:, :500, :] = 0.0
        return (hn,) + out[1:] if isinstance(out, tuple) else hn

    hyps_wt_za_c = whisper_transcribe(m_tiny, p_tiny, ls_clean, device, hook_fn=_wt_zero_attn, hook_module=lay_t2.self_attn, with_kwargs=True)
    hyps_wt_za_o = whisper_transcribe(m_tiny, p_tiny, ls_other, device, hook_fn=_wt_zero_attn, hook_module=lay_t2.self_attn, with_kwargs=True)
    print(f"  [3C zero_skip_attn knockout] clean={compute_wer_pct(refs_c, hyps_wt_za_c):.2f}% | other={compute_wer_pct(refs_o, hyps_wt_za_o):.2f}%", flush=True)

    # Stage 1: Feature MSE warm-start on all 200 utterances (including silent padding frames!)
    torch.manual_seed(0)
    rep_wt = BiRGDN4DAttnReplacer(d_model=384, d_hid=128, n_heads=4, d_k=24)
    rep_wt.warm_start_ridge(torch.cat(xa_wt_tr, dim=0), torch.cat(ya_wt_tr, dim=0))
    rep_wt = rep_wt.to(device)
    opt_w1 = torch.optim.AdamW(rep_wt.parameters(), lr=2e-3, weight_decay=1e-4)
    rep_wt.train()
    for ep in range(10):
        for xs, ys in zip(xa_wt_tr, ya_wt_tr):
            pred = rep_wt(xs.unsqueeze(0).to(device))[0]
            loss = F.mse_loss(pred, ys.to(device))
            opt_w1.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(rep_wt.parameters(), 1.0)
            opt_w1.step()
    rep_wt.eval()

    def _make_wt_rgdn_hook(mod_rep):
        def _hk(_m, args, kwargs, out):
            x_in = args[0] if args else kwargs["hidden_states"]
            h_orig = out[0] if isinstance(out, tuple) else out
            y_act = mod_rep(x_in[:, :500, :]).to(h_orig.dtype)
            # Differentiable slice replacement (NO in-place op on graph tensor!)
            y_full = torch.cat([y_act, h_orig[:, 500:, :]], dim=1)
            return (y_full,) + out[1:] if isinstance(out, tuple) else y_full
        return _hk

    hyps_wt_mse_c = whisper_transcribe(m_tiny, p_tiny, ls_clean, device, hook_fn=_make_wt_rgdn_hook(rep_wt), hook_module=lay_t2.self_attn, with_kwargs=True)
    hyps_wt_mse_o = whisper_transcribe(m_tiny, p_tiny, ls_other, device, hook_fn=_make_wt_rgdn_hook(rep_wt), hook_module=lay_t2.self_attn, with_kwargs=True)
    st_mse_c = paired_wer_stats(refs_c, hyps_wt_c, hyps_wt_mse_c)
    st_mse_o = paired_wer_stats(refs_o, hyps_wt_o, hyps_wt_mse_o)
    print(f"  [3C Stage-1 200-utt Feature-MSE Bi-R-GDN-4D] clean={st_mse_c['cand_wer_pct']:.2f}% (Δ={st_mse_c['delta_wer_pp']:+.2f}pp) | other={st_mse_o['cand_wer_pct']:.2f}% (Δ={st_mse_o['delta_wer_pp']:+.2f}pp)", flush=True)

    # Stage 2: End-to-End Whisper Decoder Logit-KL + CE Distillation from `whisper-large-v3-turbo` Teacher!
    #   (Whisper-tiny backbone 100% FROZEN; ONLY `rep_wt` receives gradients through frozen L3 + Decoder!)
    opt_w2 = torch.optim.AdamW(rep_wt.parameters(), lr=5e-4, weight_decay=1e-4)
    hk_train = lay_t2.self_attn.register_forward_hook(_make_wt_rgdn_hook(rep_wt), with_kwargs=True)
    try:
        rep_wt.train()
        for ep in range(3):
            tot_kl = 0.0
            for f_tiny, dec_in, dec_tgt, top_i, top_v in turbo_teacher_pairs:
                out_s = m_tiny(input_features=f_tiny.to(device), decoder_input_ids=dec_in.to(device), use_cache=False)
                logits_s = out_s.logits[0, :, :V_SHARED].float()  # (T_dec, V)
                lp_s = F.log_softmax(logits_s, dim=-1)
                # Sparse top-64 KL against whisper-large-v3-turbo teacher + standard CE on true reference tokens!
                ti = top_i.to(device)
                tv = top_v.to(device)
                p_t = F.softmax(tv, dim=-1)  # normalized top-64 teacher mass
                lp_s_top = torch.gather(lp_s, -1, ti)
                kl_loss = -(p_t * lp_s_top).sum(dim=-1).mean()
                ce_loss = F.cross_entropy(logits_s, dec_tgt[0].to(device))
                loss = 0.5 * kl_loss + 0.5 * ce_loss
                opt_w2.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(rep_wt.parameters(), 1.0)
                opt_w2.step()
                tot_kl += float(loss.item())
            print(f"    [3C Stage-2 Turbo-Logit-KL ep {ep+1}/3] mean_loss={tot_kl/len(turbo_teacher_pairs):.4f}", flush=True)
    finally:
        hk_train.remove()
        rep_wt.eval()

    hyps_wt_kl_c = whisper_transcribe(m_tiny, p_tiny, ls_clean, device, hook_fn=_make_wt_rgdn_hook(rep_wt), hook_module=lay_t2.self_attn, with_kwargs=True)
    hyps_wt_kl_o = whisper_transcribe(m_tiny, p_tiny, ls_other, device, hook_fn=_make_wt_rgdn_hook(rep_wt), hook_module=lay_t2.self_attn, with_kwargs=True)
    st_kl_c = paired_wer_stats(refs_c, hyps_wt_c, hyps_wt_kl_c)
    st_kl_o = paired_wer_stats(refs_o, hyps_wt_o, hyps_wt_kl_o)
    print(f"  [3C Stage-2 Turbo-KL+CE Bi-R-GDN-4D] clean={st_kl_c['cand_wer_pct']:.2f}% (Δ={st_kl_c['delta_wer_pp']:+.2f}pp, p={st_kl_c['paired_perm_p']}) | other={st_kl_o['cand_wer_pct']:.2f}% (Δ={st_kl_o['delta_wer_pp']:+.2f}pp, p={st_kl_o['paired_perm_p']})", flush=True)

    # --- PART 3C-2: Fixed P2/P3 Whisper L2 MLP Diagnostic (Native Target + Padding Frames + Full Ridge Skip!) ---
    print("\n=== Part 3C-2: Fixed P2/P3 Whisper-Tiny L2 MLP Diagnostic (Native + Padding Frames + Ridge Skip) ===", flush=True)
    Xm_w = torch.cat(xm_wt_tr, dim=0)
    Ym_w = torch.cat(ym_wt_tr, dim=0)
    # Subsample 12,000 frames (mix of active + silent padding!) for fast exact Ridge + AsymEP
    if Xm_w.shape[0] > 12000:
        step = Xm_w.shape[0] // 12000
        Xm_w, Ym_w = Xm_w[::step], Ym_w[::step]
    rd_w_mlp = fit_whitened_cv_ridge(Xm_w, Ym_w, clip_sigma=6.0)
    res_w = Ym_w - apply_ridge(rd_w_mlp, Xm_w)
    xw_mu, xw_sd = Xm_w.mean(0, keepdim=True), Xm_w.std(0, keepdim=True).clamp_min(1e-3)
    rw_mu, rw_sd = res_w.mean(0, keepdim=True), res_w.std(0, keepdim=True).clamp_min(1e-3)
    Xwn = (Xm_w - xw_mu) / xw_sd
    Rwn = (res_w - rw_mu) / rw_sd

    def _eval_wt_mlp_fn(fn_cpu) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        cap_x: Dict[str, torch.Tensor] = {}
        h_pre = lay_t2.fc1.register_forward_pre_hook(lambda _m, a: cap_x.__setitem__("x", a[0]))
        def _post(_m, _a, out):
            xi = cap_x["x"][:, :500, :].float().cpu()
            yp = fn_cpu(xi.reshape(-1, 384)).view(1, 500, 384).to(out.device, out.dtype)
            on = out.clone()
            on[:, :500, :] = yp
            return on
        try:
            hc = whisper_transcribe(m_tiny, p_tiny, ls_clean, device, hook_fn=_post, hook_module=lay_t2.fc2)
            ho = whisper_transcribe(m_tiny, p_tiny, ls_other, device, hook_fn=_post, hook_module=lay_t2.fc2)
        finally:
            h_pre.remove()
        return paired_wer_stats(refs_c, hyps_wt_c, hc), paired_wer_stats(refs_o, hyps_wt_o, ho)

    zm_c, zm_o = _eval_wt_mlp_fn(lambda x: torch.zeros_like(x))
    print(f"  [3C-2 zero_skip_L2_mlp] clean={zm_c['cand_wer_pct']:.2f}% | other={zm_o['cand_wer_pct']:.2f}%", flush=True)

    # Train backprop-free AsymEP (`phase_rot`) + P3 DEQ Resolvent on residual above full Ridge skip (400 steps!)
    def _train_fixed_osc(use_resolvent: bool):
        torch.manual_seed(0)
        bk = RealWidelyLinearStuartLandau(N=192, gamma_leak=1.0, mu_init=-0.05, omega_scale=0.15, beta_cubic=0.25, init_spectral_scale=0.35, injection_mode="phase_rot")
        if use_resolvent:
            rd_n = fit_whitened_cv_ridge(Xwn[:4000], Rwn[:4000])
            Wn = rd_n["W"].T.double()
            Wn = 0.45 * Wn / (float(torch.linalg.matrix_norm(Wn, ord=2).item()) + 1e-8)
            Wd, _ = resolvent_invert(Wn, damping=1e-6)
            with torch.no_grad():
                bk.W_real.copy_(Wd.float()); bk.W0.copy_(Wd.float())
        rng = torch.Generator().manual_seed(0)
        a_sc = 1.0
        for st in range(300):
            idx = torch.randint(0, Xwn.shape[0], (64,), generator=rng)
            xb, rb = Xwn[idx], Rwn[idx]
            s_st, _, _ = bk.solve_free(xb, max_iter=18, tol=1e-4)
            if st % 25 == 0:
                a_sc = float((s_st.double() * rb.double()).sum() / (s_st.double().pow(2).sum() + 1e-6))
            grad_s = (a_sc * s_st - rb) * a_sc / 64.0
            grads, _, _ = bk.compute_asymep_grads(s_st, xb, grad_s, beta_nudge=2e-3, mode="centered_asymep", tol=1e-4)
            with torch.no_grad():
                bk.W_real.sub_(0.08 * grads["W_real"])
                bk.mu.sub_(0.04 * grads["mu"])
                bk.omega.sub_(0.04 * grads["omega"])
                if (st + 1) % 25 == 0 or st == 299:
                    wc = bk.estimate_numerical_radius(bk.W_real.double(), n_angles=12)
                    if wc > 0.90:
                        bk.W_real.mul_(0.90 / wc)
        return bk, a_sc

    bk_p2_fix, a2_fix = _train_fixed_osc(False)
    bk_p3_fix, a3_fix = _train_fixed_osc(True)

    def _apply_fixed_osc(bk, a_s):
        def _f(xf):
            xn = (xf - xw_mu) / xw_sd
            with torch.no_grad():
                ss, _, _ = bk.solve_free(xn, max_iter=15, tol=1e-3)
            return apply_ridge(rd_w_mlp, xf) + (a_s * ss) * rw_sd + rw_mu
        return _f

    p2f_c, p2f_o = _eval_wt_mlp_fn(_apply_fixed_osc(bk_p2_fix, a2_fix))
    p3f_c, p3f_o = _eval_wt_mlp_fn(_apply_fixed_osc(bk_p3_fix, a3_fix))
    print(f"  [3C-2 FIXED P2 AsymEP L2 MLP]   clean={p2f_c['cand_wer_pct']:.2f}% | other={p2f_o['cand_wer_pct']:.2f}% (was 95.93% / 106.68%!)", flush=True)
    print(f"  [3C-2 FIXED P3 Resolvent L2 MLP] clean={p3f_c['cand_wer_pct']:.2f}% | other={p3f_o['cand_wer_pct']:.2f}% (was 120.73% / 120.59%!)", flush=True)

    receipt["Part3C_whisper_scaled_rgdn4d_and_fixed_p2_p3"] = {
        "stock_whisper_tiny": {"test_clean_wer_pct": wer_wt_c, "test_other_wer_pct": wer_wt_o},
        "zero_skip_L2_attn_knockout": {"test_clean_wer_pct": compute_wer_pct(refs_c, hyps_wt_za_c), "test_other_wer_pct": compute_wer_pct(refs_o, hyps_wt_za_o)},
        "stage1_200utt_mse_bi_rgdn4d": {"test_clean_stats": st_mse_c, "test_other_stats": st_mse_o},
        "stage2_turbo_logit_kl_bi_rgdn4d": {"test_clean_stats": st_kl_c, "test_other_stats": st_kl_o},
        "fixed_p2_p3_L2_mlp_diagnostic": {
            "zero_skip_L2_mlp_knockout": {"clean": zm_c["cand_wer_pct"], "other": zm_o["cand_wer_pct"]},
            "P2_asymep_fixed_native_pad_ridgeskip": {"test_clean_stats": p2f_c, "test_other_stats": p2f_o},
            "P3_resolvent_fixed_native_pad_ridgeskip": {"test_clean_stats": p3f_c, "test_other_stats": p3f_o},
        },
    }

    del m_tiny, rep_wt, turbo_teacher_pairs, xa_wt_tr, ya_wt_tr, xm_wt_tr, ym_wt_tr
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    # =========================================================================
    # STAGE 4 (Part 3D): STATISTICALLY POWERED TTS ROUND-TRIP WER (`N = 50` + Paired Perm p!)
    #   Donor: `Qwen/Qwen3.5-2B` (d=2048, already cached from Track 1!)
    #   Recipients: (1) `microsoft/speecht5_tts + HiFi-GAN`, (2) Butter default `hexgrad/Kokoro-82M` (`af_heart`)!
    # =========================================================================
    print(f"\n=== PART 3D: Statistically Powered TTS Round-Trip WER (N={args.n_tts}, Qwen3.5-2B Donor) ===", flush=True)
    eval_tts_texts = [norm_asr_text(e["text"]) for e in ls_clean if len(norm_asr_text(e["text"]).split()) >= 5][: args.n_tts]
    train_tts_texts = [norm_asr_text(e["text"]) for e in ls_train[:80] if len(norm_asr_text(e["text"]).split()) >= 5]

    # Load Qwen3.5-2B donor and pre-capture L18 (d=2048) token representations for train + eval texts, then unload!
    tok_q2 = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B")
    mod_q2 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-2B", dtype=torch.bfloat16).to(device).eval()
    q2_layers = mod_q2.model.layers if hasattr(mod_q2.model, "layers") else mod_q2.model.language_model.layers

    @torch.no_grad()
    def _cap_q2_texts(txts: List[str]) -> List[torch.Tensor]:
        out_l = []
        for t in txts:
            ids = tok_q2(t, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            buf = []
            hk = q2_layers[18].register_forward_hook(lambda _m, _a, o: buf.append((o[0] if isinstance(o, tuple) else o)[0].detach().float().cpu()))
            mod_q2(input_ids=ids, use_cache=False)
            hk.remove()
            out_l.append(buf[0])
        return out_l

    hq2_tr_list = _cap_q2_texts(train_tts_texts)
    hq2_te_list = _cap_q2_texts(eval_tts_texts)
    del mod_q2, q2_layers
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    # Load Whisper-base as the independent round-trip ASR scorer (same judge as prior receipt!)
    p_wbase = WhisperProcessor.from_pretrained("openai/whisper-base")
    m_wbase = WhisperForConditionalGeneration.from_pretrained("openai/whisper-base", dtype=torch.float32).to(device).eval()

    # --- 3D-1: `Qwen3.5-2B (2048)` -> `SpeechT5 + HiFi-GAN (768)` at N = 50! ---
    print(f"  [3D-1] SpeechT5 + HiFi-GAN (N={len(eval_tts_texts)}) with Qwen3.5-2B Donor...", flush=True)
    proc_st5 = SpeechT5Processor.from_pretrained("microsoft/speecht5_tts")
    mod_st5 = SpeechT5ForTextToSpeech.from_pretrained("microsoft/speecht5_tts").to(device).eval()
    voc_st5 = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan").to(device).eval()
    torch.manual_seed(7)
    spk_emb = F.normalize(torch.randn(1, 512, device=device), dim=-1) * 0.6
    st5_layers = mod_st5.speecht5.encoder.wrapped_encoder.layers

    @torch.no_grad()
    def _cap_st5(txts: List[str]) -> List[torch.Tensor]:
        out_l = []
        for t in txts:
            t_ids = proc_st5(text=t, return_tensors="pt")["input_ids"].to(device)
            buf = []
            hk = st5_layers[6].register_forward_hook(lambda _m, _a, o: buf.append((o[0] if isinstance(o, tuple) else o)[0].detach().float().cpu()))
            mod_st5.speecht5.encoder(t_ids)
            hk.remove()
            out_l.append(buf[0])
        return out_l

    hst5_tr = _cap_st5(train_tts_texts)
    hst5_te = _cap_st5(eval_tts_texts)
    Xq_st5_tr, Xst5_tr, q2_al_st5 = align_frame_lists(hq2_tr_list, hst5_tr)
    Xq_st5_te, Xst5_te, _ = align_frame_lists(hq2_te_list, hst5_te)

    rd_q2st5 = fit_whitened_cv_ridge(Xq_st5_tr, Xst5_tr)
    br_st5q2 = ProcrustesBridge(768, 2048).double()
    br_st5q2.fit(Xst5_tr.double(), Xq_st5_tr.double(), scale_mode="isometric")
    p1_st5 = {
        "tts_768_to_qwen2b_2048_procrustes_ood_cos": round(centered_cosine(br_st5q2.forward_to_llm(Xst5_te.double()).float(), Xq_st5_te), 4),
        "tts_768_to_qwen2b_2048_procrustes_ood_cka": round(linear_cka(br_st5q2.forward_to_llm(Xst5_te.double()).float(), Xq_st5_te), 4),
        "qwen2b_2048_to_tts_768_ridge_ood_cos": round(centered_cosine(apply_ridge(rd_q2st5, Xq_st5_te), Xst5_te), 4),
        "qwen2b_2048_to_tts_768_ridge_ood_cka": round(linear_cka(apply_ridge(rd_q2st5, Xq_st5_te), Xst5_te), 4),
    }

    # Train standalone Qwen3.5-2B-distilled R-GDN-4D coprocessor for SpeechT5 L6!
    torch.manual_seed(0)
    cop_st5 = AudioDonorRGDNCop(d_model=768, d_hid=96).to(device)
    opt_st5 = torch.optim.AdamW(cop_st5.parameters(), lr=2e-3, weight_decay=1e-3)
    cop_st5.train()
    for _ in range(14):
        for ht_u, hq_u in zip(hst5_tr, q2_al_st5):
            tgt = (apply_ridge(rd_q2st5, hq_u) - ht_u).to(device)
            pred = cop_st5(ht_u.unsqueeze(0).to(device))[0]
            loss = F.mse_loss(pred, tgt)
            opt_st5.zero_grad(); loss.backward(); opt_st5.step()
    cop_st5.eval()

    @torch.no_grad()
    def _run_st5_roundtrip(hook_fn=None) -> Tuple[List[str], List[torch.Tensor]]:
        hnd = st5_layers[6].register_forward_hook(hook_fn) if hook_fn is not None else None
        waves, mels = [], []
        try:
            for t in eval_tts_texts:
                t_ids = proc_st5(text=t, return_tensors="pt")["input_ids"].to(device)
                mel = mod_st5.generate_speech(t_ids, speaker_embeddings=spk_emb)
                wav = voc_st5(mel).detach().float().cpu().numpy()
                mels.append(mel.detach().float().cpu())
                waves.append({"wav": wav.astype(np.float32), "sr": 16000, "text": t})
        finally:
            if hnd is not None:
                hnd.remove()
        return whisper_transcribe(m_wbase, p_wbase, waves, device), mels

    hyps_st5_base, mels_st5_base = _run_st5_roundtrip(None)
    hyps_st5_zero, _ = _run_st5_roundtrip(lambda _m, _a, o: (torch.zeros_like(o[0]),) + o[1:] if isinstance(o, tuple) else torch.zeros_like(o))

    st5_cop_res: Dict[str, Any] = {}
    for alpha_t in (0.10, 0.20):
        def _st5_cop_hk(_m, _a, out, _a_val=alpha_t):
            h = out[0] if isinstance(out, tuple) else out
            with torch.no_grad():
                dh = cop_st5(h).to(h.dtype)
            hn = h + _a_val * dh
            return (hn,) + out[1:] if isinstance(out, tuple) else hn

        hyps_c, _ = _run_st5_roundtrip(_st5_cop_hk)
        st5_cop_res[f"alpha_{alpha_t:.2f}"] = paired_wer_stats(eval_tts_texts, hyps_st5_base, hyps_c)

    receipt["Part3D_statistically_powered_tts_N50"]["speecht5_qwen35_2b_N50"] = {
        "n_eval": len(eval_tts_texts),
        "P1_qwen2b_speecht5": p1_st5,
        "stock_roundtrip_wer_pct": compute_wer_pct(eval_tts_texts, hyps_st5_base),
        "zero_skip_L6_roundtrip_wer_pct": compute_wer_pct(eval_tts_texts, hyps_st5_zero),
        "qwen2b_donor_rgdn4d_coprocessor": st5_cop_res,
    }
    print(f"  [3D-1 SpeechT5 N={len(eval_tts_texts)}] Stock={compute_wer_pct(eval_tts_texts, hyps_st5_base):.2f}% | ZeroSkip={compute_wer_pct(eval_tts_texts, hyps_st5_zero):.2f}% | Cop={st5_cop_res}", flush=True)
    del mod_st5, voc_st5, cop_st5
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    # --- 3D-2: Butter's Default TTS `hexgrad/Kokoro-82M` (`af_heart`, N = 50) + Qwen3.5-2B Donor! ---
    print(f"  [3D-2] Butter Default TTS Kokoro-82M (`af_heart`, N={len(eval_tts_texts)}) with Qwen3.5-2B Donor...", flush=True)
    try:
        from kokoro import KPipeline

        # Kokoro runs cleanest & fastest on CPU (82M params, iSTFTNet ops have MPS quirks)
        k_pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device="cpu")
        k_model = k_pipe.model
        k_model.eval()

        def _kokoro_synth_one(txt: str) -> np.ndarray:
            chunks = []
            for _, _, audio in k_pipe(txt, voice="af_heart", speed=1.0):
                if audio is not None:
                    arr = audio.detach().cpu().numpy() if isinstance(audio, torch.Tensor) else np.asarray(audio)
                    chunks.append(arr.astype(np.float32))
            wav24 = np.concatenate(chunks) if chunks else np.zeros(16000, dtype=np.float32)
            # Resample Kokoro 24 kHz -> 16 kHz for Whisper-Base round-trip WER judge!
            return scipy.signal.resample_poly(wav24, up=2, down=3).astype(np.float32)

        # Capture Kokoro PL-BERT (`k_model.bert`, d=768) activations on train & eval sentences!
        @torch.no_grad()
        def _cap_kokoro_bert(txts: List[str], synth_wavs: bool = False) -> Tuple[List[torch.Tensor], List[Dict[str, Any]]]:
            h_l, waves = [], []
            for t in txts:
                buf: List[torch.Tensor] = []
                hk = k_model.bert.register_forward_hook(lambda _m, _a, o: buf.append((o[0] if isinstance(o, tuple) else o)[0].detach().float().cpu()))
                try:
                    wav16 = _kokoro_synth_one(t)
                finally:
                    hk.remove()
                h_l.append(torch.cat(buf, dim=0) if buf else torch.zeros(4, 768))
                if synth_wavs:
                    waves.append({"wav": wav16, "sr": 16000, "text": t})
            return h_l, waves

        hkok_tr, _ = _cap_kokoro_bert(train_tts_texts[:50], synth_wavs=False)
        hkok_te, kok_base_waves = _cap_kokoro_bert(eval_tts_texts, synth_wavs=True)
        hyps_kok_base = whisper_transcribe(m_wbase, p_wbase, kok_base_waves, device)

        # P1 Geometry: Qwen3.5-2B (2048) <-> Kokoro-82M PL-BERT (768)!
        Xq_k_tr, Xk_tr, q2_al_kok = align_frame_lists(hq2_tr_list[:50], hkok_tr)
        Xq_k_te, Xk_te, _ = align_frame_lists(hq2_te_list, hkok_te)
        rd_q2kok = fit_whitened_cv_ridge(Xq_k_tr, Xk_tr)
        br_kokq2 = ProcrustesBridge(768, 2048).double()
        br_kokq2.fit(Xk_tr.double(), Xq_k_tr.double(), scale_mode="isometric")
        p1_kok = {
            "kokoro_plbert_768_to_qwen2b_2048_procrustes_ood_cos": round(centered_cosine(br_kokq2.forward_to_llm(Xk_te.double()).float(), Xq_k_te), 4),
            "kokoro_plbert_768_to_qwen2b_2048_procrustes_ood_cka": round(linear_cka(br_kokq2.forward_to_llm(Xk_te.double()).float(), Xq_k_te), 4),
            "qwen2b_2048_to_kokoro_plbert_768_ridge_ood_cos": round(centered_cosine(apply_ridge(rd_q2kok, Xq_k_te), Xk_te), 4),
            "qwen2b_2048_to_kokoro_plbert_768_ridge_ood_cka": round(linear_cka(apply_ridge(rd_q2kok, Xq_k_te), Xk_te), 4),
        }

        # Zero-skip knockout on Kokoro PL-BERT -> round-trip WER!
        hk_z = k_model.bert.register_forward_hook(lambda _m, _a, o: (torch.zeros_like(o[0]),) + o[1:] if isinstance(o, tuple) else torch.zeros_like(o))
        try:
            kok_zero_waves = [{"wav": _kokoro_synth_one(t), "sr": 16000, "text": t} for t in eval_tts_texts]
        finally:
            hk_z.remove()
        hyps_kok_zero = whisper_transcribe(m_wbase, p_wbase, kok_zero_waves, device)

        # Train Qwen3.5-2B-donor R-GDN-4D coprocessor for Kokoro-82M PL-BERT (`d=768`)!
        torch.manual_seed(0)
        cop_kok = AudioDonorRGDNCop(d_model=768, d_hid=96)
        opt_kk = torch.optim.AdamW(cop_kok.parameters(), lr=2e-3, weight_decay=1e-3)
        cop_kok.train()
        for _ in range(14):
            for hk_u, hq_u in zip(hkok_tr, q2_al_kok):
                tgt = apply_ridge(rd_q2kok, hq_u) - hk_u
                pred = cop_kok(hk_u.unsqueeze(0))[0]
                loss = F.mse_loss(pred, tgt)
                opt_kk.zero_grad(); loss.backward(); opt_kk.step()
        cop_kok.eval()

        def _kok_cop_hk(_m, _a, out):
            h = out[0] if isinstance(out, tuple) else out
            with torch.no_grad():
                dh = cop_kok(h).to(h.dtype)
            hn = h + 0.15 * dh
            return (hn,) + out[1:] if isinstance(out, tuple) else hn

        hk_c = k_model.bert.register_forward_hook(_kok_cop_hk)
        try:
            kok_cop_waves = [{"wav": _kokoro_synth_one(t), "sr": 16000, "text": t} for t in eval_tts_texts]
        finally:
            hk_c.remove()
        hyps_kok_cop = whisper_transcribe(m_wbase, p_wbase, kok_cop_waves, device)
        st_kok = paired_wer_stats(eval_tts_texts, hyps_kok_base, hyps_kok_cop)

        receipt["Part3D_statistically_powered_tts_N50"]["kokoro_82m_butter_default_qwen35_2b_N50"] = {
            "model_id": "hexgrad/Kokoro-82M (voice=af_heart)",
            "n_eval": len(eval_tts_texts),
            "P1_qwen2b_kokoro_plbert": p1_kok,
            "stock_roundtrip_wer_pct": compute_wer_pct(eval_tts_texts, hyps_kok_base),
            "zero_skip_plbert_roundtrip_wer_pct": compute_wer_pct(eval_tts_texts, hyps_kok_zero),
            "qwen2b_donor_rgdn4d_coprocessor_a015": st_kok,
        }
        print(f"  [3D-2 Kokoro-82M N={len(eval_tts_texts)}] Stock={compute_wer_pct(eval_tts_texts, hyps_kok_base):.2f}% | ZeroSkip={compute_wer_pct(eval_tts_texts, hyps_kok_zero):.2f}% | Cop={st_kok}", flush=True)
    except Exception as e:
        print(f"  [3D-2 Kokoro-82M skipped with error: {e}]", flush=True)
        receipt["Part3D_statistically_powered_tts_N50"]["kokoro_82m_error"] = str(e)

    receipt["elapsed_sec"] = round(time.time() - t0, 2)
    raw = json.dumps(receipt, indent=2)
    receipt["receipt_sha256"] = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out_path} (sha256={receipt['receipt_sha256'][:16]}, elapsed={receipt['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
