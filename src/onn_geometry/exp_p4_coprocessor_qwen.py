"""
Pathway 4 Online Plasticity Coprocessor Benchmark on Qwen3 / Qwen3.5.

Compares 9 arms under an identical StreamingLLM sliding-window KV budget (W_kv=512 = 4 sinks + 508 window)
with zero-leakage causal online streaming over evicted prefix tokens:
  1. full_kv                  (Upper bound: unbounded KV cache)
  2. oracle_delta_tap         (Upper bound: injecting exact h_full - h_sw512 at tap_layer)
  3. sw_512_base              (Lower bound: 4 sinks + 508 sliding window, no coprocessor)
  4. sw_512_deltanet          (Primary non-ONN fast-weight control: 1-step LinearDeltaNetMemory)
  5. sw_512_leaky_bank        (Paper 2 control: LeakyIntegratorBank)
  6. sw_512_dlinoss           (Damped linear oscillatory SSM: DLinOSSLayer)
  7. sw_512_onn_asymep        (Target Pathway 4: Stuart-Landau ONN + chunkwise RLS Homeostatic AsymEP + DormantTriggerGate)
  8. sw_512_onn_frozen_twin   (Paper 1 Control 1: Stuart-Landau ONN with online plasticity disabled)
  9. sw_512_onn_uncoupled     (Paper 1 Control 3: Stuart-Landau ONN with W_offdiag = 0)

Evaluates across locked deterministic suites:
  - S3b: Off-task dormancy certification (DormantTriggerGate -> exact 0.000000 KL / logit diff on held-out S3b)
  - S5 : Semantic episodic recall (S5a clean vs S5b noisy paraphrase, strictly evicted distances 768-1280)
  - S6 : Verbatim needle / MQAR capacity curve (K in {1, 4, 16, 32}, evicted distance 768)
  - S7a: Counterfactual Interchange Intervention Accuracy (IIA: swap memory state_A <-> state_B)
  - S7b: Long-horizon distractor state-tracking (1-3 toggles across 600-token gaps)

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


def build_sw_sink_mask(
    seq_len: int,
    window: int = 508,
    n_sinks: int = 4,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exact 4D additive mask for StreamingLLM (n_sinks + window causal sliding window)."""
    q = torch.arange(seq_len, device=device).unsqueeze(1)
    k = torch.arange(seq_len, device=device).unsqueeze(0)
    allowed = (k <= q) & ((k < n_sinks) | ((q - k) < window))
    min_val = torch.finfo(dtype).min
    mask = torch.where(
        allowed,
        torch.zeros(1, device=device, dtype=dtype),
        torch.full((1,), min_val, device=device, dtype=dtype),
    )
    return mask.unsqueeze(0).unsqueeze(0)


class SlidingWindowContext:
    """Temporarily enforces StreamingLLM (4 sinks + 508 window) on all standard self_attn layers."""

    def __init__(
        self,
        model,
        seq_len: int,
        window: int = 508,
        n_sinks: int = 4,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float32,
    ):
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
    Run forward pass (Full-KV or SW-512), capture pre-layer residual H at tap_layer (T, D),
    and optionally inject inject_delta (D,) at token index inject_pos.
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
            with SlidingWindowContext(
                model, input_ids.shape[1], window=window, n_sinks=n_sinks, device=input_ids.device, dtype=dtype
            ):
                out = model(input_ids=input_ids, use_cache=False)
        else:
            out = model(input_ids=input_ids, use_cache=False)
    finally:
        handle.remove()

    return out.logits[0, -1, :].float(), buf["H"]


def build_evicted_kv_stream(
    H_norm: torch.Tensor, window: int = 508, n_sinks: int = 4, ctx_win: int = 8
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Extract strictly evicted prefix tokens t in [n_sinks, T - window) and construct
    causal associative (k_t, v_t) pairs with novelty/surprise filtering (prevents repetitive
    boilerplate distractors from drowning early salient facts).
    """
    T = H_norm.shape[0]
    end_evict = max(n_sinks, T - window)
    if end_evict <= n_sinks + 1:
        empty = H_norm[:0]
        return empty, empty
    H_ev = H_norm[n_sinks:end_evict]  # (L, D)
    L = H_ev.shape[0]

    # Causal local-context key (mean over [t - ctx_win .. t])
    csum = torch.cumsum(H_ev, dim=0)
    idx = torch.arange(L, device=H_ev.device)
    starts = (idx - ctx_win).clamp_min(0)
    prev = torch.where(starts.unsqueeze(1) > 0, csum[(starts - 1).clamp_min(0)], torch.zeros_like(H_ev))
    counts = (idx - starts + 1).float().unsqueeze(1)
    K = (csum - prev) / counts
    V = torch.cat([H_ev[1:], H_ev[-1:]], dim=0)

    # Deduplicate / keep high-novelty chunks (salience = distance from running chunk centroid)
    # Stride into 16-token chunks, keep top-salience chunks + early anchor chunks (causal!)
    if L > 192:
        chunk_sz = 16
        kept_K, kept_V = [], []
        seen_centroids: List[torch.Tensor] = []
        for s in range(0, L, chunk_sz):
            kc = K[s : s + chunk_sz]
            vc = V[s : s + chunk_sz]
            c_vec = kc.mean(dim=0)
            c_unit = c_vec / (c_vec.norm() + 1e-8)
            novel = True
            if seen_centroids:
                sims = torch.stack(seen_centroids, dim=0) @ c_unit
                if sims.max().item() > 0.88:
                    novel = False
            if novel:
                seen_centroids.append(c_unit)
                kept_K.append(kc)
                kept_V.append(vc)
        if kept_K:
            K = torch.cat(kept_K, dim=0)
            V = torch.cat(kept_V, dim=0)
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
        # Run 1-step Gated Delta-Rule associative memory on CPU (fast for small-L loops)
        Kc, Vc, qc = K.cpu(), V.cpu(), q_norm.cpu()
        mem = LinearDeltaNetMemory(D=D, alpha=0.998, beta=0.75)
        mem.reset()
        for i in range(Kc.shape[0]):
            mem.write(Kc[i], Vc[i])
        v_hat = mem.read(qc).to(device)
        meta["mem_frob_norm"] = round(float(mem.S.norm().item()), 4)
        return v_hat, meta

    if arm == "sw_512_leaky_bank":
        # Run on CPU (avoids 100us/step MPS dispatch overhead in sequential loop)
        bank: LeakyIntegratorBank = shared_models["leaky_bank_cpu"]
        out = bank.forward_sequence(V.cpu().unsqueeze(0))
        return out[0, -1].to(device), meta

    if arm == "sw_512_dlinoss":
        dlin: DLinOSSLayer = shared_models["dlinoss_cpu"]
        out = dlin.forward_sequence(V.cpu().unsqueeze(0))
        return out[0, -1].to(device), meta

    if arm in ("sw_512_onn_asymep", "sw_512_onn_frozen_twin", "sw_512_onn_uncoupled"):
        N = D // 2
        torch.manual_seed(0)
        onn = RealWidelyLinearStuartLandau(
            N=N, gamma_leak=1.0, mu_init=-0.05, omega_scale=0.0, beta_cubic=0.25, init_spectral_scale=0.25
        ).to(device)
        if arm == "sw_512_onn_uncoupled":
            onn.set_sparsity_mask(mode="uncoupled")

        w0_norm = RealWidelyLinearStuartLandau.estimate_op_norm(onn.W0)
        max_op = w0_norm
        eta_fast, decay, delta_max = 0.35, 0.01, 0.02
        lean_bound = w0_norm + delta_max / decay

        Kn = K / (K.norm(dim=-1, keepdim=True) + 1e-6) * math.sqrt(D) * 0.35
        Vn = V / (V.norm(dim=-1, keepdim=True) + 1e-6) * math.sqrt(D) * 0.35

        if arm != "sw_512_onn_frozen_twin":
            chunk = 32
            delta_gain = 0.5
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
            max_op = RealWidelyLinearStuartLandau.estimate_op_norm(onn.effective_W)

        qn = (q_norm / (q_norm.norm() + 1e-6) * math.sqrt(D) * 0.35).unsqueeze(0)
        s_q, _, _ = onn.solve_free(qn, max_iter=20, tol=1e-4)
        v_hat = ((s_q - qn) / 0.5).squeeze(0)
        meta["online_final_op_norm"] = round(max_op, 4)
        meta["lean_op_bound"] = round(lean_bound, 4)
        return v_hat, meta

    raise ValueError(f"Unknown arm: {arm}")


def score_target_tok0(tokenizer, target_text: str, logits_first: torch.Tensor) -> Dict[str, float]:
    tgt_ids = tokenizer.encode(target_text, add_special_tokens=False)
    t0 = tgt_ids[0]
    lp = F.log_softmax(logits_first, dim=-1)
    return {
        "prob_tok0": lp[t0].exp().item(),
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
    tap_layer = n_layers - 4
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
    h_mean = H_cal.mean(dim=0, keepdim=True)
    h_scale = (H_cal - h_mean).pow(2).mean(dim=0, keepdim=True).sqrt().clamp_min(1e-3)

    def norm_H(H: torch.Tensor) -> torch.Tensor:
        return (H - h_mean) / h_scale

    # Shared fixed-parameter dynamical controls on CPU (instant loop execution!)
    torch.manual_seed(0)
    shared_models = {
        "leaky_bank_cpu": LeakyIntegratorBank(D=D, tau_min=2.0, tau_max=128.0),
        "dlinoss_cpu": DLinOSSLayer(d_state=D // 2, d_in=D, dt=0.1),
    }

    # 2. Load locked suites
    s3b_rows = load_jsonl(suites_dir / "s3b_offtask_dormant.jsonl")
    s5_rows = load_jsonl(suites_dir / "s5_semantic_episodic.jsonl")
    s6_rows = load_jsonl(suites_dir / "s6_verbatim_needle.jsonl")
    s7_rows = load_jsonl(suites_dir / "s7_iia_and_state_tracking.jsonl")
    s7a_rows = [r for r in s7_rows if r["suite"] == "S7a"]
    s7b_rows = [r for r in s7_rows if r["suite"] == "S7b"]

    # Strictly evicted S5 prompts: calibrate scalar gate on d=768 (8 prompts), evaluate held-out on d=1536 (8 prompts)
    s5_cal = [r for r in s5_rows if r["approx_distance_tokens"] == 768]
    s5_test = [r for r in s5_rows if r["approx_distance_tokens"] == 1536]
    assert len(s5_cal) > 0 and len(s5_test) > 0, f"Empty S5 split: cal={len(s5_cal)}, test={len(s5_test)}"
    s6_test = [r for r in s6_rows if r["approx_distance_tokens"] == 768]
    s7a_test = s7a_rows[:12]
    s7b_test = [r for r in s7b_rows if r["gap_tokens"] == 600]

    # 3. Fit DormantTriggerGate (Lemma A.1 deadband) on S3b[:40] vs s5_cal
    neg_q = []
    for row in s3b_rows[:40]:
        ids = tokenizer.encode(row["prompt"], return_tensors="pt").to(device)
        _, H_t = forward_and_capture_tap(model, ids, tap_layer, use_sw=False)
        neg_q.append(DormantTriggerGate.unit_sphere_pool(norm_H(H_t)).unsqueeze(0).cpu())
    pos_q = []
    for row in s5_cal:
        ids = tokenizer.encode(row["prompt"], return_tensors="pt").to(device)
        _, H_t = forward_and_capture_tap(model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks)
        pos_q.append(DormantTriggerGate.unit_sphere_pool(norm_H(H_t)).unsqueeze(0).cpu())

    gate = DormantTriggerGate(d_model=D, threshold_prob=0.65)
    gate_fit_stats = gate.fit_f64(torch.cat(pos_q, dim=0), torch.cat(neg_q, dim=0))
    print(f"DormantTriggerGate fit: {gate_fit_stats}")

    # Certify held-out S3b[40:90] (50 unseen off-task prompts!)
    s3b_closed = 0
    s3b_max_kl = 0.0
    s3b_max_logit_diff = 0.0
    min_margin_over_eta = float("inf")
    for row in s3b_rows[40:90]:
        ids = tokenizer.encode(row["prompt"], return_tensors="pt").to(device)
        logits_base, H_t = forward_and_capture_tap(model, ids, tap_layer, use_sw=False)
        verdict, margin, eta = gate.evaluate_certified(DormantTriggerGate.unit_sphere_pool(norm_H(H_t)).cpu())
        min_margin_over_eta = min(min_margin_over_eta, abs(margin) / max(eta, 1e-12))
        if verdict != "CERTIFIED_OPEN":
            s3b_closed += 1
            delta = None
        else:
            delta = torch.ones(D, device=device) * 0.1
        logits_gated, _ = forward_and_capture_tap(model, ids, tap_layer, use_sw=False, inject_delta=delta)
        s3b_max_logit_diff = max(s3b_max_logit_diff, (logits_base - logits_gated).abs().max().item())
        p_b = F.softmax(logits_base, dim=-1)
        kl = (p_b * (F.log_softmax(logits_base, dim=-1) - F.log_softmax(logits_gated, dim=-1))).sum().item()
        s3b_max_kl = max(s3b_max_kl, kl)

    s3b_report = {
        "n_heldout_prompts": 50,
        "certified_closed_count": s3b_closed,
        "certified_closed_pct": round(100.0 * s3b_closed / 50.0, 2),
        "max_logit_diff": round(s3b_max_logit_diff, 8),
        "max_kl": round(s3b_max_kl, 8),
        "min_margin_over_eta": round(min_margin_over_eta, 1),
        "gate_fit": gate_fit_stats,
    }
    print(f"[S3b Off-Task Certification] closed={s3b_closed}/50 max_KL={s3b_max_kl:.8f} margin/eta={min_margin_over_eta:.1f}x")

    # 4. Calibrate SINGLE scalar injection gain gamma per arm (zero 1M-param overfitting!)
    #    matching retrieved v_hat directly to missing residual (h_full - h_sw512) on s5_cal!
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
        dh_miss = (norm_H(H_full[-1:]) - norm_H(H_sw[-1:])).squeeze(0)
        cal_cache.append((norm_H(H_sw), norm_H(H_sw[-1:]).squeeze(0), dh_miss))

    arm_gamma: Dict[str, float] = {}
    arm_cal_cos: Dict[str, float] = {}
    for arm in coproc_arms:
        vs, ys = [], []
        for H_n, q_n, dh_m in cal_cache:
            v_hat, _ = query_coprocessor_arm(arm, H_n, q_n, D, device, window=args.window, n_sinks=args.n_sinks, shared_models=shared_models)
            vs.append(v_hat)
            ys.append(dh_m)
        V_m = torch.stack(vs, dim=0)
        Y_m = torch.stack(ys, dim=0)
        # Optimal scalar gain gamma minimizing ||gamma * V_m - Y_m||_F^2, clamped to [0.05, 0.50] for fair diagnostic probe
        cos_align = F.cosine_similarity(V_m, Y_m, dim=-1).mean().item()
        raw_g = (V_m * Y_m).sum().item() / (V_m.pow(2).sum().item() + 1e-8)
        # Keep non-zero calibrated scale bounded by 0.25 * rms(Y)/rms(V) so arms cannot blow up residual norm
        max_safe = 0.25 * (Y_m.norm() / (V_m.norm() + 1e-8)).item()
        gamma = max(0.0, min(max_safe, raw_g)) if raw_g > 0 else 0.05 * max_safe
        arm_gamma[arm] = round(gamma, 5)
        arm_cal_cos[arm] = round(cos_align, 4)
        print(f"  Cal [{arm}]: cos(v_hat, h_full-h_sw)={cos_align:+.4f} | gamma={gamma:.5f}")

    # 5. Cache S5 test base forward passes ONCE (6x speedup!) and evaluate ALL 9 ARMS
    s5_cached = []
    for row in s5_test:
        ids = tokenizer.encode(row["prompt"], return_tensors="pt").to(device)
        l_full, H_full = forward_and_capture_tap(model, ids, tap_layer, use_sw=False)
        l_sw, H_sw = forward_and_capture_tap(model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks)
        dh_oracle = H_full[-1] - H_sw[-1]
        l_oracle, _ = forward_and_capture_tap(
            model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks, inject_delta=dh_oracle
        )
        s5_cached.append((row, ids, l_full, l_oracle, l_sw, norm_H(H_sw)))

    s5_results: Dict[str, Any] = {}
    onn_stability_norms: List[float] = []
    onn_lean_bound = 0.0

    for arm in ["full_kv", "oracle_delta_tap", "sw_512_base"] + coproc_arms:
        clean_probs, noisy_probs, clean_hits, noisy_hits = [], [], [], []
        for row, ids, l_full, l_oracle, l_sw, H_n in s5_cached:
            if arm == "full_kv":
                logits = l_full
            elif arm == "oracle_delta_tap":
                logits = l_oracle
            elif arm == "sw_512_base":
                logits = l_sw
            else:
                v_hat, meta = query_coprocessor_arm(
                    arm, H_n, H_n[-1], D, device, window=args.window, n_sinks=args.n_sinks, shared_models=shared_models
                )
                if arm == "sw_512_onn_asymep" and "online_final_op_norm" in meta:
                    onn_stability_norms.append(meta["online_final_op_norm"])
                    onn_lean_bound = meta["lean_op_bound"]
                delta = (arm_gamma[arm] * v_hat) * h_scale.squeeze(0)
                logits, _ = forward_and_capture_tap(
                    model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks, inject_delta=delta
                )

            sc = score_target_tok0(tokenizer, row["target"], logits)
            if row["variant"] == "S5a_clean":
                clean_probs.append(sc["prob_tok0"])
                clean_hits.append(sc["top1_hit"])
            else:
                noisy_probs.append(sc["prob_tok0"])
                noisy_hits.append(sc["top1_hit"])

        s5_results[arm] = {
            "S5a_clean_mean_prob": round(sum(clean_probs) / max(1, len(clean_probs)), 4),
            "S5a_clean_top1_pct": round(100.0 * sum(clean_hits) / max(1, len(clean_hits)), 2),
            "S5b_noisy_mean_prob": round(sum(noisy_probs) / max(1, len(noisy_probs)), 4),
            "S5b_noisy_top1_pct": round(100.0 * sum(noisy_hits) / max(1, len(noisy_hits)), 2),
        }
        print(
            f"[S5 {arm}] S5a_P={s5_results[arm]['S5a_clean_mean_prob']:.4f} ({s5_results[arm]['S5a_clean_top1_pct']}%) | "
            f"S5b_P={s5_results[arm]['S5b_noisy_mean_prob']:.4f} ({s5_results[arm]['S5b_noisy_top1_pct']}%)"
        )

    # 6. Evaluate S6 Verbatim Needle / MQAR across K in {1, 4, 16, 32} (cache base once!)
    s6_cached = []
    for row in s6_test:
        ids = tokenizer.encode(row["prompt"], return_tensors="pt").to(device)
        l_full, _ = forward_and_capture_tap(model, ids, tap_layer, use_sw=False)
        l_sw, H_sw = forward_and_capture_tap(model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks)
        s6_cached.append((row, ids, l_full, l_sw, norm_H(H_sw)))

    s6_results: Dict[str, Any] = {}
    for arm in ["full_kv", "sw_512_base", "sw_512_deltanet", "sw_512_onn_asymep"]:
        by_k: Dict[int, List[float]] = {1: [], 4: [], 16: [], 32: []}
        for row, ids, l_full, l_sw, H_n in s6_cached:
            if arm == "full_kv":
                logits = l_full
            elif arm == "sw_512_base":
                logits = l_sw
            else:
                v_hat, _ = query_coprocessor_arm(
                    arm, H_n, H_n[-1], D, device, window=args.window, n_sinks=args.n_sinks, shared_models=shared_models
                )
                delta = (arm_gamma[arm] * v_hat) * h_scale.squeeze(0)
                logits, _ = forward_and_capture_tap(
                    model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks, inject_delta=delta
                )
            by_k[row["num_facts_K"]].append(score_target_tok0(tokenizer, row["target"], logits)["prob_tok0"])
        s6_results[arm] = {f"K_{k}_mean_prob": round(sum(v) / max(1, len(v)), 4) for k, v in by_k.items()}
        print(f"[S6 {arm}] {s6_results[arm]}")

    # 7. Evaluate S7a Counterfactual IIA (cache base once!)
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
        hits = 0
        margins = []
        for _, _, ta, tb, la_f, lb_f, la_s, lb_s, *_ in s7a_cached:
            la, lb = (la_f, lb_f) if is_full else (la_s, lb_s)
            lpa, lpb = F.log_softmax(la, dim=-1), F.log_softmax(lb, dim=-1)
            hits += int(lpa[ta].item() > lpa[tb].item()) + int(lpb[tb].item() > lpb[ta].item())
            margins.append(0.5 * ((lpa[ta] - lpa[tb]).item() + (lpb[tb] - lpb[ta]).item()))
        s7a_results[base_arm] = {
            "binary_pref_acc_pct": round(100.0 * hits / (2 * len(s7a_cached)), 2),
            "mean_log_margin": round(sum(margins) / max(1, len(margins)), 4),
        }

    # Oracle Counterfactual IIA Swap (inject h_full(A) - h_sw(A) into B and vice versa!)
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

    for arm in ["sw_512_deltanet", "sw_512_onn_asymep", "sw_512_onn_frozen_twin"]:
        iia_flips = 0
        iia_margin_shifts = []
        g = arm_gamma[arm]
        for ids_a, ids_b, ta, tb, *_, Ha_n, Hb_n in s7a_cached:
            v_AB, _ = query_coprocessor_arm(arm, Ha_n, Hb_n[-1], D, device, window=args.window, n_sinks=args.n_sinks, shared_models=shared_models)
            v_BB, _ = query_coprocessor_arm(arm, Hb_n, Hb_n[-1], D, device, window=args.window, n_sinks=args.n_sinks, shared_models=shared_models)
            v_BA, _ = query_coprocessor_arm(arm, Hb_n, Ha_n[-1], D, device, window=args.window, n_sinks=args.n_sinks, shared_models=shared_models)
            v_AA, _ = query_coprocessor_arm(arm, Ha_n, Ha_n[-1], D, device, window=args.window, n_sinks=args.n_sinks, shared_models=shared_models)

            l_AB, _ = forward_and_capture_tap(model, ids_b, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks, inject_delta=(g * v_AB) * h_scale.squeeze(0))
            l_BB, _ = forward_and_capture_tap(model, ids_b, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks, inject_delta=(g * v_BB) * h_scale.squeeze(0))
            l_BA, _ = forward_and_capture_tap(model, ids_a, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks, inject_delta=(g * v_BA) * h_scale.squeeze(0))
            l_AA, _ = forward_and_capture_tap(model, ids_a, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks, inject_delta=(g * v_AA) * h_scale.squeeze(0))

            lp_AB, lp_BB = F.log_softmax(l_AB, dim=-1), F.log_softmax(l_BB, dim=-1)
            lp_BA, lp_AA = F.log_softmax(l_BA, dim=-1), F.log_softmax(l_AA, dim=-1)
            iia_flips += int(lp_AB[ta].item() > lp_AB[tb].item()) + int(lp_BA[tb].item() > lp_BA[ta].item())
            shift_1 = (lp_AB[ta] - lp_AB[tb]) - (lp_BB[ta] - lp_BB[tb])
            shift_2 = (lp_BA[tb] - lp_BA[ta]) - (lp_AA[tb] - lp_AA[ta])
            iia_margin_shifts.append(0.5 * (shift_1.item() + shift_2.item()))

        s7a_results[arm] = {
            "counterfactual_iia_pct": round(100.0 * iia_flips / (2 * len(s7a_cached)), 2),
            "mean_causal_margin_shift": round(sum(iia_margin_shifts) / max(1, len(iia_margin_shifts)), 4),
        }
        print(f"[S7a IIA {arm}] {s7a_results[arm]}")

    # 8. Evaluate S7b Long-Horizon Distractor State-Tracking
    s7b_results: Dict[str, Any] = {}
    tok_open = tokenizer.encode(" OPEN", add_special_tokens=False)[0]
    tok_closed = tokenizer.encode(" CLOSED", add_special_tokens=False)[0]
    s7b_cached = []
    for row in s7b_test:
        ids = tokenizer.encode(row["prompt"], return_tensors="pt").to(device)
        l_full, _ = forward_and_capture_tap(model, ids, tap_layer, use_sw=False)
        l_sw, H_sw = forward_and_capture_tap(model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks)
        s7b_cached.append((row, ids, l_full, l_sw, norm_H(H_sw)))

    for arm in ["full_kv", "sw_512_base", "sw_512_onn_asymep"]:
        hits = 0
        for row, ids, l_full, l_sw, H_n in s7b_cached:
            if arm == "full_kv":
                logits = l_full
            elif arm == "sw_512_base":
                logits = l_sw
            else:
                v_hat, _ = query_coprocessor_arm(
                    arm, H_n, H_n[-1], D, device, window=args.window, n_sinks=args.n_sinks, shared_models=shared_models
                )
                delta = (arm_gamma[arm] * v_hat) * h_scale.squeeze(0)
                logits, _ = forward_and_capture_tap(
                    model, ids, tap_layer, use_sw=True, window=args.window, n_sinks=args.n_sinks, inject_delta=delta
                )
            pred_open = logits[tok_open].item() > logits[tok_closed].item()
            want_open = row["target"].strip() == "OPEN"
            hits += int(pred_open == want_open)
        s7b_results[arm] = {"state_tracking_acc_pct": round(100.0 * hits / max(1, len(s7b_cached)), 2)}
        print(f"[S7b State-Tracking {arm}] {s7b_results[arm]}")

    receipt = {
        "schema": "onn.p4.coprocessor.v2",
        "model_id": args.model,
        "tap_layer": tap_layer,
        "D": D,
        "sw_window": args.window,
        "sw_n_sinks": args.n_sinks,
        "device": str(device),
        "elapsed_sec": round(time.time() - t0, 2),
        "S3b_offtask_dormancy": s3b_report,
        "stage2_scalar_cal": {"arm_gamma": arm_gamma, "arm_cal_cos_with_missing_delta": arm_cal_cos},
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
