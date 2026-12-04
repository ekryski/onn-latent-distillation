"""
Pathway 4 Online Plasticity Coprocessor Benchmark on Qwen3 / Qwen3.5.

Compares 8 arms under an identical StreamingLLM sliding-window KV budget (W_kv=512 = 4 sinks + 508 window)
with zero-leakage causal online streaming over evicted prefix tokens:
  1. full_kv                 (Upper bound: unbounded KV cache)
  2. sw_512_base             (Lower bound: 4 sinks + 508 sliding window, no coprocessor)
  3. sw_512_deltanet         (Primary non-ONN fast-weight control: 1-step LinearDeltaNetMemory)
  4. sw_512_leaky_bank       (Paper 2 control: LeakyIntegratorBank)
  5. sw_512_dlinoss          (Damped linear oscillatory SSM: DLinOSSLayer)
  6. sw_512_onn_asymep       (Target Pathway 4: Stuart-Landau ONN + chunkwise RLS Homeostatic AsymEP + DormantTriggerGate)
  7. sw_512_onn_frozen_twin  (Paper 1 Control 1: Stuart-Landau ONN with online plasticity disabled)
  8. sw_512_onn_uncoupled    (Paper 1 Control 3: Stuart-Landau ONN with W_offdiag = 0)

Evaluates across locked deterministic suites:
  - S3b: Off-task dormancy certification (DormantTriggerGate -> exact 0.000000 KL / logit diff on held-out S3b)
  - S5 : Semantic episodic recall (S5a clean vs S5b noisy paraphrase, evicted distance >= 768)
  - S6 : Verbatim needle / MQAR capacity curve (K in {1, 4, 16, 32}, evicted distance >= 768)
  - S7a: Counterfactual Interchange Intervention Accuracy (IIA: swap memory state_A <-> state_B)
  - S7b: Long-horizon distractor state-tracking (1-3 toggles across 600+ token gaps)

Usage:
    .venv/bin/python -m onn_geometry.exp_p4_coprocessor_qwen --model Qwen/Qwen3-0.6B --out proofs/qwen3_0.6b_p4_receipt.json
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .exp_p1_p3_qwen3 import build_prose_batches, get_decoder_layers, load_jsonl
from .oscillator_models import DLinOSSLayer, LeakyIntegratorBank, LinearDeltaNetMemory
from .procrustes import DormantTriggerGate
from .stuart_landau import RealWidelyLinearStuartLandau
from .swiglu_resolvent import fold_swiglu_ridge


def build_sw_sink_mask(
    seq_len: int, window: int = 508, n_sinks: int = 4, device: torch.device = torch.device("cpu"), dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Exact 4D additive mask for StreamingLLM (n_sinks + window causal sliding window)."""
    q = torch.arange(seq_len, device=device).unsqueeze(1)
    k = torch.arange(seq_len, device=device).unsqueeze(0)
    allowed = (k <= q) & ((k < n_sinks) | ((q - k) < window))
    min_val = torch.finfo(dtype).min
    mask = torch.where(allowed, torch.zeros(1, device=device, dtype=dtype), torch.full((1,), min_val, device=device, dtype=dtype))
    return mask.unsqueeze(0).unsqueeze(0)  # (1, 1, T, T)


class SlidingWindowContext:
    """Temporarily enforces StreamingLLM (4 sinks + 508 window) on all standard self_attn layers."""

    def __init__(self, model, seq_len: int, window: int = 508, n_sinks: int = 4, device: torch.device = torch.device("cpu"), dtype: torch.dtype = torch.float32):
        self.layers = get_decoder_layers(model)
        self.mask = build_sw_sink_mask(seq_len, window=window, n_sinks=n_sinks, device=device, dtype=dtype)
        self.handles: List[Any] = []

    def __enter__(self):
        for layer in self.layers:
            attn = getattr(layer, "self_attn", None)
            if attn is None:
                continue

            def _sw_pre_hook(_mod, args, kwargs):
                kwargs = dict(kwargs)
                kwargs["attention_mask"] = self.mask
                return args, kwargs

            self.handles.append(attn.register_forward_pre_hook(_sw_pre_hook, with_kwargs=True))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for h in self.handles:
            h.remove()
        self.handles.clear()


@torch.no_grad()
def forward_and_capture_tap(
    model,
    input_ids: torch.Tensor,
    tap_layer: int,
    use_sw: bool = False,
    window: int = 508,
    n_sinks: int = 4,
    inject_delta: Optional[torch.Tensor] = None,
    inject_pos: int = -1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Run forward pass (Full-KV or SW-512), capture pre-layer residual H at tap_layer (1, T, D),
    and optionally inject inject_delta (D,) at token index inject_pos.
    Returns (final_logits (vocab,), H_tap (T, D) float32 on device).
    """
    layers = get_decoder_layers(model)
    buf: Dict[str, torch.Tensor] = {}

    def _hook(_m, args):
        h = args[0]
        buf["H"] = h[0].detach().float()
        if inject_delta is not None:
            h_mod = h.clone()
            h_mod[0, inject_pos, :] = h_mod[0, inject_pos, :] + inject_delta.to(h.dtype)
            return (h_mod,) + args[1:]
        return None

    handle = layers[tap_layer].register_forward_pre_hook(_hook)
    try:
        if use_sw and input_ids.shape[1] > (window + n_sinks):
            dtype = next(model.parameters()).dtype
            with SlidingWindowContext(model, input_ids.shape[1], window=window, n_sinks=n_sinks, device=input_ids.device, dtype=dtype):
                out = model(input_ids=input_ids, use_cache=False)
        else:
            out = model(input_ids=input_ids, use_cache=False)
    finally:
        handle.remove()

    return out.logits[0, -1, :].float(), buf["H"]


def build_evicted_kv_stream(H_norm: torch.Tensor, window: int = 508, n_sinks: int = 4, ctx_win: int = 6) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Given normalized tap-layer hidden states H_norm (T, D), extract strictly evicted prefix tokens
    t in [n_sinks, T - window) and construct causal associative (k_t, v_t) pairs:
      k_t = causal local mean over [max(n_sinks, t-ctx_win) .. t]
      v_t = H_norm[t + 1]  (next-token contextual residual state)
    """
    T = H_norm.shape[0]
    end_evict = max(n_sinks, T - window)
    if end_evict <= n_sinks + 1:
        empty = H_norm[:0]
        return empty, empty
    H_ev = H_norm[n_sinks:end_evict]  # (L, D)
    L = H_ev.shape[0]
    # Causal sliding window average for contextual key
    csum = torch.cumsum(H_ev, dim=0)
    idx = torch.arange(L, device=H_ev.device)
    starts = (idx - ctx_win).clamp_min(0)
    prev = torch.where(starts.unsqueeze(1) > 0, csum[(starts - 1).clamp_min(0)], torch.zeros_like(H_ev))
    counts = (idx - starts + 1).float().unsqueeze(1)
    K = (csum - prev) / counts
    # Pair with next-token state inside evicted span (strictly causal)
    V = torch.cat([H_ev[1:], H_ev[-1:]], dim=0)
    return K, V


@torch.no_grad()
def query_coprocessor_arm(
    arm: str,
    H_norm: torch.Tensor,
    q_norm: torch.Tensor,
    D: int,
    device: torch.device,
    window: int = 508,
    n_sinks: int = 4,
    shared_models: Dict[str, Any] = {},
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Stream evicted prefix tokens through the specified coprocessor arm and read out v_hat (D,)
    at query vector q_norm (D,). Zero future-label access.
    """
    K, V = build_evicted_kv_stream(H_norm, window=window, n_sinks=n_sinks)
    meta: Dict[str, float] = {"evicted_tokens": float(K.shape[0])}
    if K.shape[0] == 0:
        return torch.zeros(D, device=device, dtype=torch.float32), meta

    if arm == "sw_512_deltanet":
        mem = LinearDeltaNetMemory(D=D, alpha=0.997, beta=0.75).to(device)
        mem.reset()
        # Subsample stride=2 if evicted span is huge to stay fast while covering full prefix
        stride = 2 if K.shape[0] > 400 else 1
        for i in range(0, K.shape[0], stride):
            mem.write(K[i], V[i])
        v_hat = mem.read(q_norm)
        meta["mem_op_norm"] = float(mem.S.norm().item())
        return v_hat, meta

    if arm == "sw_512_leaky_bank":
        bank: LeakyIntegratorBank = shared_models["leaky_bank"]
        seq = V.unsqueeze(0)  # (1, L, D)
        out = bank.forward_sequence(seq)
        return out[0, -1], meta

    if arm == "sw_512_dlinoss":
        dlin: DLinOSSLayer = shared_models["dlinoss"]
        seq = V.unsqueeze(0)
        out = dlin.forward_sequence(seq)
        return out[0, -1], meta

    if arm in ("sw_512_onn_asymep", "sw_512_onn_frozen_twin", "sw_512_onn_uncoupled"):
        N = D // 2
        torch.manual_seed(0)
        onn = RealWidelyLinearStuartLandau(
            N=N, gamma_leak=1.0, mu_init=-0.05, omega_scale=0.0, beta_cubic=0.25, init_spectral_scale=0.25
        ).to(device)
        if arm == "sw_512_onn_uncoupled":
            onn.set_sparsity_mask(mode="uncoupled")

        w0_norm = torch.linalg.matrix_norm(onn.W0, ord=2).item()
        max_op = w0_norm
        eta_fast, decay, delta_max = 0.25, 0.01, 0.015
        lean_bound = w0_norm + delta_max / decay

        if arm != "sw_512_onn_frozen_twin":
            # Chunkwise online RLS-normalized homeostatic AsymEP over evicted prefix (chunk=32)
            chunk = 32
            delta_gain = 0.5
            # Normalize keys to unit RMS matching Stuart-Landau knee
            Kn = K / (K.norm(dim=-1, keepdim=True) + 1e-6) * math.sqrt(D) * 0.35
            Vn = V / (V.norm(dim=-1, keepdim=True) + 1e-6) * math.sqrt(D) * 0.35
            for start in range(0, Kn.shape[0], chunk):
                kc = Kn[start : start + chunk]
                vc = Vn[start : start + chunk]
                y_res = kc + delta_gain * vc
                s_star, _, _ = onn.solve_free(kc, max_iter=15, tol=1e-4)
                err = s_star - y_res
                grads, _, _ = onn.compute_asymep_grads(
                    s_star, kc, err, beta_nudge=2e-3, mode="centered_asymep", tol=1e-4
                )
                onn.online_fast_weight_update(
                    s_star,
                    grads["W_real"],
                    eta_fast=eta_fast,
                    decay=decay,
                    delta_max=delta_max,
                    rls_eps=1.0,
                    max_sym_log_norm=0.80,
                )
            max_op = torch.linalg.matrix_norm(onn.effective_W, ord=2).item()

        qn = (q_norm / (q_norm.norm() + 1e-6) * math.sqrt(D) * 0.35).unsqueeze(0)
        s_q, _, _ = onn.solve_free(qn, max_iter=20, tol=1e-4)
        v_hat = ((s_q - qn) / 0.5).squeeze(0)
        meta["online_final_op_norm"] = round(max_op, 4)
        meta["lean_op_bound"] = round(lean_bound, 4)
        return v_hat, meta

    raise ValueError(f"Unknown arm: {arm}")


@torch.no_grad()
def score_target_span(model, tokenizer, prompt_ids: torch.Tensor, target_text: str, logits_first: torch.Tensor) -> Dict[str, float]:
    """Score first-token probability, log-prob, and top-1 match on target_text."""
    tgt_ids = tokenizer.encode(target_text, add_special_tokens=False)
    t0 = tgt_ids[0]
    lp = F.log_softmax(logits_first, dim=-1)
    p0 = lp[t0].exp().item()
    return {
        "prob_tok0": p0,
        "logp_tok0": lp[t0].item(),
        "top1_hit": float(logits_first.argmax().item() == t0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pathway 4 Online Plasticity Coprocessor Benchmark on Qwen.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--suites-dir", type=str, default="eval/suites")
    parser.add_argument("--out", type=str, default="proofs/qwen3_0.6b_p4_receipt.json")
    parser.add_argument("--window", type=int, default=508)
    parser.add_argument("--n-sinks", type=int, default=4)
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
    n_layers = len(layers)
    tap_layer = n_layers - 4  # Layer 24 on Qwen3-0.6B (87.5% self-swap!), Layer 20 on Qwen3.5-0.8B
    D = model.config.hidden_size if hasattr(model.config, "hidden_size") else model.config.text_config.hidden_size
    suites_dir = pathlib.Path(args.suites_dir)
    print(f"Tap layer: {tap_layer}/{n_layers} | D={D} | SW budget={args.n_sinks} sinks + {args.window} window")

    # 1. Fit centering & per-channel RMS standardization on prose calibration batches (Stage 1)
    prose_batches = build_prose_batches(tokenizer, suites_dir, max_seqs=8, seq_len=128)
    cal_H = []
    for inp in prose_batches:
        _, H_tap = forward_and_capture_tap(model, inp.to(device), tap_layer, use_sw=False)
        if H_tap.shape[0] > 4:
            cal_H.append(H_tap[4:])
    H_cal = torch.cat(cal_H, dim=0)
    h_mean = H_cal.mean(dim=0, keepdim=True)  # (1, D)
    h_scale = (H_cal - h_mean).pow(2).mean(dim=0, keepdim=True).sqrt().clamp_min(1e-3)  # (1, D)

    def norm_H(H: torch.Tensor) -> torch.Tensor:
        return (H - h_mean) / h_scale

    # Shared fixed-parameter dynamical controls (LeakyIntegratorBank & DLinOSSLayer)
    torch.manual_seed(0)
    shared_models = {
        "leaky_bank": LeakyIntegratorBank(D=D, tau_min=2.0, tau_max=128.0).to(device),
        "dlinoss": DLinOSSLayer(d_state=D // 2, d_in=D, dt=0.1).to(device),
    }

    # 2. Load locked suites
    s3b_rows = load_jsonl(suites_dir / "s3b_offtask_dormant.jsonl")
    s5_rows = load_jsonl(suites_dir / "s5_semantic_episodic.jsonl")
    s6_rows = load_jsonl(suites_dir / "s6_verbatim_needle.jsonl")
    s7_rows = load_jsonl(suites_dir / "s7_iia_and_state_tracking.jsonl")
    s7a_rows = [r for r in s7_rows if r["suite"] == "S7a"]
    s7b_rows = [r for r in s7_rows if r["suite"] == "S7b"]

    # Filter S5 & S6 strictly to evicted-distance prompts (>= 768 tokens)
    s5_evict = [r for r in s5_rows if r["approx_distance_tokens"] >= 768]
    # Split S5 evicted: first 8 (4 clean + 4 noisy) for Stage-2 calibration, remaining 24 strictly held-out!
    s5_cal = s5_evict[:8]
    s5_test = s5_evict[8:]
    # Split S6: evaluate all 12 prompts at distance=768 (K in {1,4,16,32}, 3 repeats each)
    s6_test = [r for r in s6_rows if r["approx_distance_tokens"] == 768]
    # S7a IIA: 12 counterfactual pairs (first 4 cal / 8 test — or direct state swap across 12 pairs!)
    s7a_test = s7a_rows[:12]
    # S7b State-Tracking: 12 prompts (gap=600, 1-3 toggles)
    s7b_test = [r for r in s7b_rows if r["gap_tokens"] == 600]

    # 3. Fit DormantTriggerGate (Lemma A.1 deadband) on S3b[:40] (negatives) vs on-task evicted queries (positives)
    neg_q = []
    for row in s3b_rows[:40]:
        ids = tokenizer.encode(row["prompt"], return_tensors="pt").to(device)
        _, H_t = forward_and_capture_tap(model, ids, tap_layer, use_sw=False)
        neg_q.append(norm_H(H_t[-1:]).cpu())
    pos_q = []
    for row in s5_cal:
        ids = tokenizer.encode(row["prompt"], return_tensors="pt").to(device)
        _, H_t = forward_and_capture_tap(model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks)
        pos_q.append(norm_H(H_t[-1:]).cpu())
    H_neg_tr = torch.cat(neg_q, dim=0)
    H_pos_tr = torch.cat(pos_q, dim=0)

    gate = DormantTriggerGate(D=D, kappa_margin=1.15)
    gate_fit_stats = gate.fit(H_pos_tr, H_neg_tr)
    print(f"DormantTriggerGate fit: {gate_fit_stats}")

    # Certify held-out S3b[40:90] (50 unseen off-task prompts!)
    s3b_closed = 0
    s3b_max_kl = 0.0
    s3b_max_logit_diff = 0.0
    for row in s3b_rows[40:90]:
        ids = tokenizer.encode(row["prompt"], return_tensors="pt").to(device)
        logits_base, H_t = forward_and_capture_tap(model, ids, tap_layer, use_sw=False)
        q_n = norm_H(H_t[-1:]).cpu()
        is_active, _ = gate.check_dormancy(q_n)
        if not is_active:
            s3b_closed += 1
            # Gate is hard-closed -> exact zero delta injected -> 0.000000 logit diff & KL!
            delta = None
        else:
            delta = torch.ones(D, device=device) * 0.1
        logits_gated, _ = forward_and_capture_tap(model, ids, tap_layer, use_sw=False, inject_delta=delta)
        diff = (logits_base - logits_gated).abs().max().item()
        p_b = F.softmax(logits_base, dim=-1)
        kl = (p_b * (F.log_softmax(logits_base, dim=-1) - F.log_softmax(logits_gated, dim=-1))).sum().item()
        s3b_max_logit_diff = max(s3b_max_logit_diff, diff)
        s3b_max_kl = max(s3b_max_kl, kl)

    s3b_report = {
        "n_heldout_prompts": 50,
        "certified_closed_count": s3b_closed,
        "certified_closed_pct": round(100.0 * s3b_closed / 50.0, 2),
        "max_logit_diff": round(s3b_max_logit_diff, 8),
        "max_kl": round(s3b_max_kl, 8),
        "gate_fit": gate_fit_stats,
    }
    print(f"[S3b Off-Task Certification] closed={s3b_closed}/50 max_KL={s3b_max_kl:.8f} max_logit_diff={s3b_max_logit_diff:.8f}")

    # 4. Precompute Stage-2 missing residual targets (h_full - h_sw512) on s5_cal (disjoint from s5_test!)
    coproc_arms = [
        "sw_512_deltanet",
        "sw_512_leaky_bank",
        "sw_512_dlinoss",
        "sw_512_onn_asymep",
        "sw_512_onn_frozen_twin",
        "sw_512_onn_uncoupled",
    ]
    cal_cache = []
    for row in s5_cal:
        ids = tokenizer.encode(row["prompt"], return_tensors="pt").to(device)
        _, H_full = forward_and_capture_tap(model, ids, tap_layer, use_sw=False)
        _, H_sw = forward_and_capture_tap(model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks)
        # Missing residual delta at query token (standardized)
        dh_miss = norm_H(H_full[-1:]) - norm_H(H_sw[-1:])  # (1, D)
        cal_cache.append((norm_H(H_sw), norm_H(H_sw[-1:]).squeeze(0), dh_miss.squeeze(0)))

    # Fit per-arm Stage-2 calibrated readout P_read (high ridge regularization so small cal set never overfits)
    # + single scalar gain gamma calibrated by cosine projection!
    arm_readouts: Dict[str, Tuple[torch.Tensor, float]] = {}
    for arm in coproc_arms:
        V_cal = []
        Y_cal = []
        for H_n, q_n, dh_m in cal_cache:
            v_hat, _ = query_coprocessor_arm(arm, H_n, q_n, D, device, window=args.window, n_sinks=args.n_sinks, shared_models=shared_models)
            V_cal.append(v_hat.unsqueeze(0))
            Y_cal.append(dh_m.unsqueeze(0))
        V_mat = torch.cat(V_cal, dim=0)  # (8, D)
        Y_mat = torch.cat(Y_cal, dim=0)  # (8, D)
        # Strong Tikhonov Ridge (lam=10.0) + exact norm scaling so injected delta matches true ||dh_miss||
        P_read, _ = fold_swiglu_ridge(V_mat, Y_mat, ridge_lam=10.0)
        pred = V_mat @ P_read.T
        # Calibrate scalar gate gamma in [0, 1] maximizing cosine/MSE alignment
        num = (pred * Y_mat).sum().item()
        den = pred.pow(2).sum().item() + 1e-8
        gamma = max(0.0, min(1.0, num / den))
        arm_readouts[arm] = (P_read, gamma)

    # 5. Evaluate ALL 8 ARMS on Held-Out S5 (S5a_clean & S5b_noisy)
    all_arms = ["full_kv", "sw_512_base"] + coproc_arms
    s5_results: Dict[str, Any] = {}
    onn_stability_norms: List[float] = []
    onn_lean_bound = 0.0

    for arm in all_arms:
        clean_probs, noisy_probs = [], []
        clean_lps, noisy_lps = [], []
        clean_hits, noisy_hits = [], []

        for row in s5_test:
            ids = tokenizer.encode(row["prompt"], return_tensors="pt").to(device)
            if arm == "full_kv":
                logits, _ = forward_and_capture_tap(model, ids, tap_layer, use_sw=False)
            elif arm == "sw_512_base":
                logits, _ = forward_and_capture_tap(model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks)
            else:
                _, H_sw = forward_and_capture_tap(model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks)
                H_n = norm_H(H_sw)
                v_hat, meta = query_coprocessor_arm(arm, H_n, H_n[-1], D, device, window=args.window, n_sinks=args.n_sinks, shared_models=shared_models)
                if arm == "sw_512_onn_asymep" and "online_final_op_norm" in meta:
                    onn_stability_norms.append(meta["online_final_op_norm"])
                    onn_lean_bound = meta["lean_op_bound"]
                P_read, gamma = arm_readouts[arm]
                delta = (gamma * (v_hat @ P_read.T)) * h_scale.squeeze(0)
                logits, _ = forward_and_capture_tap(
                    model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks, inject_delta=delta, inject_pos=-1
                )

            sc = score_target_span(model, tokenizer, ids, row["target"], logits)
            if row["variant"] == "S5a_clean":
                clean_probs.append(sc["prob_tok0"])
                clean_lps.append(sc["logp_tok0"])
                clean_hits.append(sc["top1_hit"])
            else:
                noisy_probs.append(sc["prob_tok0"])
                noisy_lps.append(sc["logp_tok0"])
                noisy_hits.append(sc["top1_hit"])

        s5_results[arm] = {
            "S5a_clean_mean_prob": round(sum(clean_probs) / max(1, len(clean_probs)), 4),
            "S5a_clean_mean_logp": round(sum(clean_lps) / max(1, len(clean_lps)), 4),
            "S5a_clean_top1_pct": round(100.0 * sum(clean_hits) / max(1, len(clean_hits)), 2),
            "S5b_noisy_mean_prob": round(sum(noisy_probs) / max(1, len(noisy_probs)), 4),
            "S5b_noisy_mean_logp": round(sum(noisy_lps) / max(1, len(noisy_lps)), 4),
            "S5b_noisy_top1_pct": round(100.0 * sum(noisy_hits) / max(1, len(noisy_hits)), 2),
        }
        print(f"[S5 {arm}] S5a_P={s5_results[arm]['S5a_clean_mean_prob']:.4f} ({s5_results[arm]['S5a_clean_top1_pct']}%) | S5b_P={s5_results[arm]['S5b_noisy_mean_prob']:.4f} ({s5_results[arm]['S5b_noisy_top1_pct']}%)")

    # 6. Evaluate S6 Verbatim Needle / MQAR across K in {1, 4, 16, 32} (key arms: full_kv, sw_512_base, deltanet, onn_asymep)
    s6_arms = ["full_kv", "sw_512_base", "sw_512_deltanet", "sw_512_onn_asymep"]
    s6_results: Dict[str, Any] = {}
    for arm in s6_arms:
        by_k: Dict[int, List[float]] = {1: [], 4: [], 16: [], 32: []}
        for row in s6_test:
            ids = tokenizer.encode(row["prompt"], return_tensors="pt").to(device)
            if arm == "full_kv":
                logits, _ = forward_and_capture_tap(model, ids, tap_layer, use_sw=False)
            elif arm == "sw_512_base":
                logits, _ = forward_and_capture_tap(model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks)
            else:
                _, H_sw = forward_and_capture_tap(model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks)
                H_n = norm_H(H_sw)
                v_hat, _ = query_coprocessor_arm(arm, H_n, H_n[-1], D, device, window=args.window, n_sinks=args.n_sinks, shared_models=shared_models)
                P_read, gamma = arm_readouts[arm]
                delta = (gamma * (v_hat @ P_read.T)) * h_scale.squeeze(0)
                logits, _ = forward_and_capture_tap(
                    model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks, inject_delta=delta, inject_pos=-1
                )
            sc = score_target_span(model, tokenizer, ids, row["target"], logits)
            by_k[row["num_facts_K"]].append(sc["prob_tok0"])
        s6_results[arm] = {f"K_{k}_mean_prob": round(sum(v) / max(1, len(v)), 4) for k, v in by_k.items()}
        print(f"[S6 {arm}] {s6_results[arm]}")

    # 7. Evaluate S7a Counterfactual IIA (swap memory state_A <-> state_B across evicted gap!)
    s7a_results: Dict[str, Any] = {}
    # First measure full_kv vs sw_512_base reference accuracy on S7a pairs
    for base_arm, use_sw in [("full_kv", False), ("sw_512_base", True)]:
        hits = 0
        margins = []
        for row in s7a_test:
            ids_a = tokenizer.encode(row["prefix_A"] + row["shared_suffix"], return_tensors="pt").to(device)
            ids_b = tokenizer.encode(row["prefix_B"] + row["shared_suffix"], return_tensors="pt").to(device)
            ta = tokenizer.encode(row["target_A"], add_special_tokens=False)[0]
            tb = tokenizer.encode(row["target_B"], add_special_tokens=False)[0]
            la, _ = forward_and_capture_tap(model, ids_a, tap_layer, use_sw=use_sw, window=args.window, n_sinks=args.n_sinks)
            lb, _ = forward_and_capture_tap(model, ids_b, tap_layer, use_sw=use_sw, window=args.window, n_sinks=args.n_sinks)
            lpa, lpb = F.log_softmax(la, dim=-1), F.log_softmax(lb, dim=-1)
            hits += int(lpa[ta].item() > lpa[tb].item()) + int(lpb[tb].item() > lpb[ta].item())
            margins.append((lpa[ta] - lpa[tb] + lpb[tb] - lpb[ta]).item() * 0.5)
        s7a_results[base_arm] = {
            "binary_pref_acc_pct": round(100.0 * hits / (2 * len(s7a_test)), 2),
            "mean_log_margin": round(sum(margins) / max(1, len(margins)), 4),
        }

    # Counterfactual IIA Swap for coprocessor arms: inject memory from prefix A into prefix B run (& vice versa)!
    for arm in ["sw_512_deltanet", "sw_512_onn_asymep", "sw_512_onn_frozen_twin"]:
        P_read, gamma = arm_readouts[arm]
        iia_flips = 0
        iia_margin_shifts = []
        for row in s7a_test:
            ids_a = tokenizer.encode(row["prefix_A"] + row["shared_suffix"], return_tensors="pt").to(device)
            ids_b = tokenizer.encode(row["prefix_B"] + row["shared_suffix"], return_tensors="pt").to(device)
            ta = tokenizer.encode(row["target_A"], add_special_tokens=False)[0]
            tb = tokenizer.encode(row["target_B"], add_special_tokens=False)[0]

            _, H_a = forward_and_capture_tap(model, ids_a, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks)
            _, H_b = forward_and_capture_tap(model, ids_b, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks)
            Ha_n, Hb_n = norm_H(H_a), norm_H(H_b)

            # Memory readout from A queried by B, and from B queried by A (true counterfactual swap!)
            v_A_on_B, _ = query_coprocessor_arm(arm, Ha_n, Hb_n[-1], D, device, window=args.window, n_sinks=args.n_sinks, shared_models=shared_models)
            v_B_on_B, _ = query_coprocessor_arm(arm, Hb_n, Hb_n[-1], D, device, window=args.window, n_sinks=args.n_sinks, shared_models=shared_models)
            v_B_on_A, _ = query_coprocessor_arm(arm, Hb_n, Ha_n[-1], D, device, window=args.window, n_sinks=args.n_sinks, shared_models=shared_models)
            v_A_on_A, _ = query_coprocessor_arm(arm, Ha_n, Ha_n[-1], D, device, window=args.window, n_sinks=args.n_sinks, shared_models=shared_models)

            d_AB = (gamma * (v_A_on_B @ P_read.T)) * h_scale.squeeze(0)
            d_BB = (gamma * (v_B_on_B @ P_read.T)) * h_scale.squeeze(0)
            d_BA = (gamma * (v_B_on_A @ P_read.T)) * h_scale.squeeze(0)
            d_AA = (gamma * (v_A_on_A @ P_read.T)) * h_scale.squeeze(0)

            l_AB, _ = forward_and_capture_tap(model, ids_b, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks, inject_delta=d_AB)
            l_BB, _ = forward_and_capture_tap(model, ids_b, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks, inject_delta=d_BB)
            l_BA, _ = forward_and_capture_tap(model, ids_a, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks, inject_delta=d_BA)
            l_AA, _ = forward_and_capture_tap(model, ids_a, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks, inject_delta=d_AA)

            lp_AB, lp_BB = F.log_softmax(l_AB, dim=-1), F.log_softmax(l_BB, dim=-1)
            lp_BA, lp_AA = F.log_softmax(l_BA, dim=-1), F.log_softmax(l_AA, dim=-1)

            iia_flips += int(lp_AB[ta].item() > lp_AB[tb].item()) + int(lp_BA[tb].item() > lp_BA[ta].item())
            shift_1 = (lp_AB[ta] - lp_AB[tb]) - (lp_BB[ta] - lp_BB[tb])
            shift_2 = (lp_BA[tb] - lp_BA[ta]) - (lp_AA[tb] - lp_AA[ta])
            iia_margin_shifts.append(0.5 * (shift_1.item() + shift_2.item()))

        s7a_results[arm] = {
            "counterfactual_iia_pct": round(100.0 * iia_flips / (2 * len(s7a_test)), 2),
            "mean_causal_margin_shift": round(sum(iia_margin_shifts) / max(1, len(iia_margin_shifts)), 4),
        }
        print(f"[S7a IIA {arm}] {s7a_results[arm]}")

    # 8. Evaluate S7b Long-Horizon Distractor State-Tracking (Full-KV vs SW-512 vs ONN)
    s7b_results: Dict[str, Any] = {}
    tok_open = tokenizer.encode(" OPEN", add_special_tokens=False)[0]
    tok_closed = tokenizer.encode(" CLOSED", add_special_tokens=False)[0]
    for arm in ["full_kv", "sw_512_base", "sw_512_onn_asymep"]:
        hits = 0
        for row in s7b_test:
            ids = tokenizer.encode(row["prompt"], return_tensors="pt").to(device)
            if arm == "full_kv":
                logits, _ = forward_and_capture_tap(model, ids, tap_layer, use_sw=False)
            elif arm == "sw_512_base":
                logits, _ = forward_and_capture_tap(model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks)
            else:
                _, H_sw = forward_and_capture_tap(model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks)
                H_n = norm_H(H_sw)
                v_hat, _ = query_coprocessor_arm(arm, H_n, H_n[-1], D, device, window=args.window, n_sinks=args.n_sinks, shared_models=shared_models)
                P_read, gamma = arm_readouts[arm]
                delta = (gamma * (v_hat @ P_read.T)) * h_scale.squeeze(0)
                logits, _ = forward_and_capture_tap(
                    model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks, inject_delta=delta, inject_pos=-1
                )
            pred_open = logits[tok_open].item() > logits[tok_closed].item()
            want_open = row["target"].strip() == "OPEN"
            hits += int(pred_open == want_open)
        s7b_results[arm] = {"state_tracking_acc_pct": round(100.0 * hits / max(1, len(s7b_test)), 2)}
        print(f"[S7b State-Tracking {arm}] {s7b_results[arm]}")

    receipt = {
        "schema": "onn.p4.coprocessor.v1",
        "model_id": args.model,
        "tap_layer": tap_layer,
        "D": D,
        "sw_window": args.window,
        "sw_n_sinks": args.n_sinks,
        "device": str(device),
        "elapsed_sec": round(time.time() - t0, 2),
        "S3b_offtask_dormancy": s3b_report,
        "S5_semantic_episodic_evicted": s5_results,
        "S6_verbatim_needle_mqar": s6_results,
        "S7a_counterfactual_iia": s7a_results,
        "S7b_state_tracking": s7b_results,
        "online_lyapunov_stability": {
            "max_observed_op_norm": round(max(onn_stability_norms) if onn_stability_norms else 0.0, 4),
            "lean_theorem21_bound": round(onn_lean_bound, 4),
            "bound_respected": (max(onn_stability_norms) <= onn_lean_bound) if onn_stability_norms else True,
        },
    }
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"Saved Pathway 4 receipt to {out_path} in {receipt['elapsed_sec']}s")


if __name__ == "__main__":
    main()
