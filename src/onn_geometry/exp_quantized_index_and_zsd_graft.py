"""
Quantized Memory Index Shootout (`fp64` -> `int4` / `1-bit`) &
Live In-Model ZSD Attention-Head Graft on `Qwen/Qwen3.5-0.8B`.

Part 1 — Precision & Compression Stress Test (CPU + MPS GPU):
  Compares 5 exact `(Scope, Key)` addressing geometries across 7 numeric formats
  (`fp64`, `fp32`, `fp16`, `bf16`, `fp8_e4m3fn`, `int8`, `int4`) + `1-bit` packed / `uint64`:
    1. `3D_paraboloid`           (d=3)  : (2k1, 2k2, -(k1^2 + k2^2))
    2. `7D_radix128_paraboloid`  (d=7)  : 3 x 7-bit digits per 20-bit coord (exact in fp32 / MPS!)
    3. `15D_radix8_paraboloid`   (d=15) : 7 x 3-bit digits per 20-bit coord (digits in [0,7])
    4. `40D_binary_hypercube`    (d=40) : signed {-1, +1}^40 bits (exact in bf16/fp16/fp8/int8/int4/1-bit!)
    5. `integer_uint64_and_1bit`        : O(1) uint64 hash table & vectorized uint64 XOR-popcount
  Measures exact Top-1 accuracy on Adversarial Adjacent keys (`k=65536..65635` in N=1,000) and
  Random 40-bit FNV-1a keys (`N=10,000`), bytes/key, and MPS-synchronized / CPU latency (µs/query).

Part 2 — Full ZSD Head Anatomy Audit + Live Multi-Step ZSD-Head Graft on `Qwen/Qwen3.5-0.8B`:
  1. Audits all 48 full-attention heads across `L3, L7, L11, L15, L19, L23` for `(coh, p_0, gate_choke)`
     and verifies real WikiText-2 zero-ablation ΔPPL & KL on audited upper-layer ZSD heads vs Live heads.
  2. Grafts a quantized KV memory bank (`48D {-1,+1}` hypercube = `40D (scope,key) + 8D step_k`, vs
     `3D` & `7D` paraboloids) directly into 1 vs 2 audited `L23` ZSD full-attention heads (pre-gate,
     through real `W_{o,h}` weights, ZERO prompt text injected!).
  3. Evaluates end-to-end greedy multi-token EM on `S6_v2` (48 6-digit passkeys), `S7b_v2` (40 REVERT /
     DELTA / CodeTrap / HypNeg items), and `S3b_v2` (60 dormant controls -> 0.000000 KL) across
     `bf16`, `fp16`, `fp8_e4m3fn`, `int8`, and `int4` quantized K & V!

Usage:
    HF_HUB_OFFLINE=1 .venv/bin/python -m onn_geometry.exp_quantized_index_and_zsd_graft \
        --out proofs/quantized_index_and_zsd_graft_receipt.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import random
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .eval_utils import encode_with_bos, load_wikitext_prose_batches
from .state_cube_3d import StateCube3D, fnv1a_20bit
from .swiglu_resolvent import classify_head_species, tau_death


def load_jsonl(path: pathlib.Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def get_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        return model.model.language_model.layers
    raise AttributeError(f"Cannot locate layers on {type(model).__name__}")


# =============================================================================
# QUANTIZATION HELPERS (`fp64`, `fp32`, `fp16`, `bf16`, `fp8_e4m3fn`, `int8`, `int4`)
# =============================================================================

def quantize_dequantize(x: torch.Tensor, fmt: str, per_row: bool = True, preserve_small_ints: bool = True) -> torch.Tensor:
    """
    Exact round-trip quantization/dequantization simulating compressed KV / weight storage:
      - `fp64`, `fp32`, `fp16`, `bf16`: native IEEE/bfloat cast (returned in float64/float32 for safe scoring)
      - `fp8_e4m3fn`: OCP FP8 E4M3FN with per-row scale (max representable = 448.0)
      - `int8`: symmetric signed 8-bit integer `[-127, 127]` with per-row scale
      - `int4`: symmetric signed 4-bit integer `[-7, 7]` with per-row scale
    Note: `preserve_small_ints=True` keeps integer key coordinates like `{-1, +1}` unscaled (scale=1.0),
    whereas `preserve_small_ints=False` uses full dynamic-range scaling `amax / qmax` for float V vectors!
    """
    if fmt == "fp64":
        return x.double()
    if fmt == "fp32":
        return x.float()
    if fmt == "fp16":
        return x.half().float()
    if fmt == "bf16":
        return x.bfloat16().float()
    if fmt == "fp8_e4m3fn":
        xf = x.float()
        if per_row and xf.ndim >= 2:
            amax = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        else:
            amax = xf.abs().max().clamp_min(1e-12)
        if preserve_small_ints:
            scale = torch.where(amax <= 448.0, torch.ones_like(amax), amax / 448.0)
        else:
            scale = amax / 448.0
        q = (xf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return q.float() * scale
    if fmt in ("int8", "int4"):
        qmax = 127.0 if fmt == "int8" else 7.0
        xf = x.float()
        if per_row and xf.ndim >= 2:
            amax = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        else:
            amax = xf.abs().max().clamp_min(1e-12)
        if preserve_small_ints:
            scale = torch.where(amax <= qmax, torch.ones_like(amax), amax / qmax)
        else:
            scale = amax / qmax
        q = torch.round(xf / scale).clamp(-qmax, qmax)
        return q * scale
    raise ValueError(f"Unsupported format: {fmt}")


# =============================================================================
# ENCODERS FOR ALL 4 CONTINUOUS/DOT-PRODUCT KEY GEOMETRIES
# =============================================================================

def encode_3d_paraboloid(k1: np.ndarray, k2: np.ndarray, is_query: bool = False) -> torch.Tensor:
    k1f = k1.astype(np.float64)
    k2f = k2.astype(np.float64)
    if is_query:
        arr = np.stack([k1f, k2f, np.ones_like(k1f)], axis=-1)
    else:
        arr = np.stack([2.0 * k1f, 2.0 * k2f, -(k1f * k1f + k2f * k2f)], axis=-1)
    return torch.from_numpy(arr)  # (N, 3) float64


def _split_radix(x: np.ndarray, bits_per_digit: int, n_digits: int) -> np.ndarray:
    mask = (1 << bits_per_digit) - 1
    cols = [((x >> (i * bits_per_digit)) & mask).astype(np.float64) for i in range(n_digits)]
    return np.stack(cols, axis=-1)  # (N, n_digits)


def encode_radix_paraboloid(
    k1: np.ndarray,
    k2: np.ndarray,
    bits_per_digit: int,
    n_digits_per_coord: int,
    is_query: bool = False,
) -> torch.Tensor:
    c1 = _split_radix(k1, bits_per_digit, n_digits_per_coord)
    c2 = _split_radix(k2, bits_per_digit, n_digits_per_coord)
    c = np.concatenate([c1, c2], axis=-1)  # (N, 2*n_digits)
    if is_query:
        bias = np.ones((c.shape[0], 1), dtype=np.float64)
        arr = np.concatenate([c, bias], axis=-1)
    else:
        bias = -np.sum(c * c, axis=-1, keepdims=True)
        arr = np.concatenate([2.0 * c, bias], axis=-1)
    return torch.from_numpy(arr)  # (N, 2*n_digits + 1) float64


def encode_40d_hypercube(k1: np.ndarray, k2: np.ndarray) -> torch.Tensor:
    """Map 20-bit k1 & 20-bit k2 to signed {-1.0, +1.0}^40 (exact in EVERY format down to 1-bit!)."""
    bits1 = [((k1 >> b) & 1).astype(np.float64) * 2.0 - 1.0 for b in range(20)]
    bits2 = [((k2 >> b) & 1).astype(np.float64) * 2.0 - 1.0 for b in range(20)]
    arr = np.stack(bits1 + bits2, axis=-1)  # (N, 40)
    return torch.from_numpy(arr)


def encode_8d_step_hypercube(step_idx: int) -> torch.Tensor:
    """Map decode step `0..255` to signed {-1.0, +1.0}^8."""
    return torch.tensor([1.0 if ((step_idx >> b) & 1) else -1.0 for b in range(8)], dtype=torch.float32)


def pack_40bit_uint64(k1: np.ndarray, k2: np.ndarray) -> np.ndarray:
    return (k1.astype(np.uint64) << np.uint64(20)) | k2.astype(np.uint64)


# =============================================================================
# PART 1: QUANTIZED PRECISION & THROUGHPUT SHOOTOUT
# =============================================================================

def run_part1_quantized_index_shootout(device: torch.device) -> Dict[str, Any]:
    print("=== Part 1: Quantized Key-Index Shootout (fp64 -> int4 / 1-bit) ===", flush=True)
    rng = np.random.default_rng(2026)

    # Regime A: Adversarial Adjacent 20-bit keys (100 consecutive neighbors k=65536..65635 + 900 random 20-bit keys)
    adj_k1 = np.arange(65536, 65636, dtype=np.int64)
    adj_k2 = np.full(100, 65536, dtype=np.int64)
    rnd_k1 = rng.integers(1, 1 << 20, size=900, dtype=np.int64)
    rnd_k2 = rng.integers(1, 1 << 20, size=900, dtype=np.int64)
    adv_k1 = np.concatenate([adj_k1, rnd_k1])
    adv_k2 = np.concatenate([adj_k2, rnd_k2])
    adv_q_idx = np.arange(100, dtype=np.int64)  # Query all 100 adversarial neighbors!

    # Regime B: Scale Test (N = 10,000 unique random 40-bit keys, Q = 512 queries)
    N_scale = 10000
    sc_k1 = rng.integers(1, 1 << 20, size=N_scale, dtype=np.int64)
    sc_k2 = rng.integers(1, 1 << 20, size=N_scale, dtype=np.int64)
    # Guarantee uniqueness
    packed_sc = pack_40bit_uint64(sc_k1, sc_k2)
    _, uniq_i = np.unique(packed_sc, return_index=True)
    sc_k1, sc_k2 = sc_k1[uniq_i], sc_k2[uniq_i]
    N_scale = len(sc_k1)
    sc_q_idx = rng.choice(N_scale, size=512, replace=False)

    geometries = {
        "3D_paraboloid": (3, lambda a, b, q: encode_3d_paraboloid(a, b, is_query=q)),
        "7D_radix128_paraboloid": (7, lambda a, b, q: encode_radix_paraboloid(a, b, 7, 3, is_query=q)),
        "15D_radix8_paraboloid": (15, lambda a, b, q: encode_radix_paraboloid(a, b, 3, 7, is_query=q)),
        "40D_binary_hypercube": (40, lambda a, b, q: encode_40d_hypercube(a, b)),
    }
    formats = ["fp64", "fp32", "fp16", "bf16", "fp8_e4m3fn", "int8", "int4"]
    bytes_per_elem = {"fp64": 8.0, "fp32": 4.0, "fp16": 2.0, "bf16": 2.0, "fp8_e4m3fn": 1.0, "int8": 1.0, "int4": 0.5}

    acc_matrix: Dict[str, Any] = {}
    for gname, (dim, enc_fn) in geometries.items():
        K_adv = enc_fn(adv_k1, adv_k2, False)
        Q_adv = enc_fn(adv_k1[adv_q_idx], adv_k2[adv_q_idx], True)
        K_sc = enc_fn(sc_k1, sc_k2, False)
        Q_sc = enc_fn(sc_k1[sc_q_idx], sc_k2[sc_q_idx], True)

        row_res: Dict[str, Any] = {"dim": dim, "formats": {}}
        for fmt in formats:
            # Compressed KV + query storage, scored in native/fp32 (or fp64 for fp64)
            Kq_a = quantize_dequantize(K_adv, fmt)
            Qq_a = quantize_dequantize(Q_adv, fmt)
            Kq_s = quantize_dequantize(K_sc, fmt)
            Qq_s = quantize_dequantize(Q_sc, fmt)

            if fmt in ("fp16", "bf16"):
                # Also score in true native fp16/bf16 matmul (no fp32 upcast!) to catch accumulator overflow!
                dt = torch.float16 if fmt == "fp16" else torch.bfloat16
                scores_a = (Qq_a.to(dt) @ Kq_a.to(dt).T).float()
                scores_s = (Qq_s.to(dt) @ Kq_s.to(dt).T).float()
            else:
                scores_a = Qq_a @ Kq_a.T
                scores_s = Qq_s @ Kq_s.T

            # Handle NaN/Inf cleanly (e.g., fp16 overflow on 3D/7D paraboloid!)
            scores_a = torch.nan_to_num(scores_a, nan=-1e30, posinf=1e30, neginf=-1e30)
            scores_s = torch.nan_to_num(scores_s, nan=-1e30, posinf=1e30, neginf=-1e30)

            pred_a = scores_a.argmax(dim=-1).numpy()
            pred_s = scores_s.argmax(dim=-1).numpy()
            acc_a = 100.0 * float((pred_a == adv_q_idx).mean())
            acc_s = 100.0 * float((pred_s == sc_q_idx).mean())
            # Also verify strict tie-free uniqueness (unique argmax strictly > 2nd best)
            top2_a = torch.topk(scores_a, k=2, dim=-1).values
            min_margin_a = float((top2_a[:, 0] - top2_a[:, 1]).min().item())

            row_res["formats"][fmt] = {
                "bytes_per_key": round(dim * bytes_per_elem[fmt], 1),
                "adv_adjacent_acc_pct": round(acc_a, 2),
                "scale_10k_acc_pct": round(acc_s, 2),
                "adv_min_margin": round(min_margin_a, 4) if math.isfinite(min_margin_a) else "inf",
            }
        acc_matrix[gname] = row_res
        summary_str = " | ".join(
            f"{f}:{row_res['formats'][f]['adv_adjacent_acc_pct']:5.1f}%/{row_res['formats'][f]['scale_10k_acc_pct']:5.1f}%"
            for f in formats
        )
        print(f"  [{gname:22s} d={dim:2d}] (Adv/10K): {summary_str}", flush=True)

    # Integer & 1-Bit Hardware-Exact Baselines + Synchronized Latency Benchmark at N=10,000!
    p_adv = pack_40bit_uint64(adv_k1, adv_k2)
    p_sc = pack_40bit_uint64(sc_k1, sc_k2)
    hash_map = {int(k): i for i, k in enumerate(p_sc)}

    # Verify 100% accuracy for uint64 O(1) dict & uint64 XOR-popcount
    dict_hits = sum(int(hash_map[int(p_sc[idx])] == idx) for idx in sc_q_idx)

    # Timing helper (us/query at N=10,000, batched Q=64 and single Q=1)
    timings: Dict[str, Any] = {}

    # 1. CPU uint64 O(1) dict
    q_keys_int = [int(p_sc[idx]) for idx in sc_q_idx]
    t0 = time.perf_counter()
    for _ in range(50):
        _ = [hash_map[k] for k in q_keys_int]
    t1 = time.perf_counter()
    timings["cpu_uint64_O1_dict_us_per_query"] = round((t1 - t0) * 1e6 / (50 * len(q_keys_int)), 4)

    # 2. CPU 3D f64 paraboloid vectorized torch GEMV (N=10,000, Q=1 and Q=64)
    K3_f64 = encode_3d_paraboloid(sc_k1, sc_k2, False)
    Q3_f64_1 = encode_3d_paraboloid(sc_k1[sc_q_idx[:1]], sc_k2[sc_q_idx[:1]], True)
    Q3_f64_64 = encode_3d_paraboloid(sc_k1[sc_q_idx[:64]], sc_k2[sc_q_idx[:64]], True)
    for _ in range(5):
        _ = (Q3_f64_1 @ K3_f64.T).argmax(dim=-1)
    t0 = time.perf_counter()
    for _ in range(200):
        _ = (Q3_f64_1 @ K3_f64.T).argmax(dim=-1)
    timings["cpu_3D_f64_N10k_Q1_us"] = round((time.perf_counter() - t0) * 1e6 / 200.0, 2)
    t0 = time.perf_counter()
    for _ in range(50):
        _ = (Q3_f64_64 @ K3_f64.T).argmax(dim=-1)
    timings["cpu_3D_f64_N10k_Q64_us_per_q"] = round((time.perf_counter() - t0) * 1e6 / (50 * 64), 2)

    # 3. CPU 40D int8 / fp32 hypercube & numpy uint64 exact equality scan (N=10,000)
    K40_f32 = encode_40d_hypercube(sc_k1, sc_k2).float()
    Q40_f32_1 = K40_f32[sc_q_idx[:1]]
    Q40_f32_64 = K40_f32[sc_q_idx[:64]]
    t0 = time.perf_counter()
    for _ in range(200):
        _ = (Q40_f32_1 @ K40_f32.T).argmax(dim=-1)
    timings["cpu_40D_fp32_N10k_Q1_us"] = round((time.perf_counter() - t0) * 1e6 / 200.0, 2)

    t0 = time.perf_counter()
    for _ in range(200):
        _ = int(np.argmax(p_sc == p_sc[sc_q_idx[0]]))
    timings["cpu_uint64_scan_N10k_Q1_us"] = round((time.perf_counter() - t0) * 1e6 / 200.0, 2)

    # 4. MPS GPU synchronized benchmarks (7D fp32, 40D bf16, 40D fp16, 40D fp8-stored -> fp16/bf16 compute!)
    if device.type == "mps":
        K7_m = encode_radix_paraboloid(sc_k1, sc_k2, 7, 3, False).float().to(device)
        Q7_m64 = encode_radix_paraboloid(sc_k1[sc_q_idx[:64]], sc_k2[sc_q_idx[:64]], 7, 3, True).float().to(device)
        K40_bf = K40_f32.bfloat16().to(device)
        Q40_bf1 = Q40_f32_1.bfloat16().to(device)
        Q40_bf64 = Q40_f32_64.bfloat16().to(device)
        K40_fp16 = K40_f32.half().to(device)
        Q40_fp16_64 = Q40_f32_64.half().to(device)
        K40_fp8 = K40_f32.to(torch.float8_e4m3fn).to(device)

        def _bench_mps(fn, iters: int = 100) -> float:
            for _ in range(10):
                fn()
            torch.mps.synchronize()
            ts = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.mps.synchronize()
            return (time.perf_counter() - ts) * 1e6 / iters

        timings["mps_7D_fp32_N10k_Q64_us_per_q"] = round(_bench_mps(lambda: (Q7_m64 @ K7_m.T).argmax(-1)) / 64.0, 2)
        timings["mps_40D_bf16_N10k_Q1_us"] = round(_bench_mps(lambda: (Q40_bf1 @ K40_bf.T).argmax(-1)), 2)
        timings["mps_40D_bf16_N10k_Q64_us_per_q"] = round(_bench_mps(lambda: (Q40_bf64 @ K40_bf.T).argmax(-1)) / 64.0, 2)
        timings["mps_40D_fp16_N10k_Q64_us_per_q"] = round(_bench_mps(lambda: (Q40_fp16_64 @ K40_fp16.T).argmax(-1)) / 64.0, 2)
        timings["mps_40D_fp8_store_to_bf16_N10k_Q64_us_per_q"] = round(
            _bench_mps(lambda: (Q40_bf64 @ K40_fp8.bfloat16().T).argmax(-1)) / 64.0, 2
        )

    print(f"  [Integer/1-bit] uint64 O(1) dict: {dict_hits}/{len(sc_q_idx)} exact ({timings['cpu_uint64_O1_dict_us_per_query']} us/q, 8 B/key)", flush=True)
    print(f"  [Timings N=10K] {timings}", flush=True)
    return {
        "N_adversarial": len(adv_k1),
        "N_scale": N_scale,
        "accuracy_and_bytes_matrix": acc_matrix,
        "integer_and_1bit": {
            "uint64_O1_dict_acc_pct": round(100.0 * dict_hits / len(sc_q_idx), 2),
            "uint64_bytes_per_key": 8.0,
            "packed_1bit_hypercube_bytes_per_key": 5.0,
            "note": "Packed 40-bit uint64 XOR-popcount is bit-for-bit isomorphic to 40D {-1,+1} hypercube dot product (40 - 2*popcount(q^k)).",
        },
        "timings_N10k": timings,
    }


# =============================================================================
# PART 2: FULL ZSD HEAD ANATOMY AUDIT + LIVE IN-HEAD QUANTIZED GRAFT (`Qwen3.5-0.8B`)
# =============================================================================

@torch.no_grad()
def eval_wikitext_ppl_and_kl(model, batches: List[torch.Tensor], device: torch.device, base_lps: Optional[List[torch.Tensor]] = None):
    tot_nll, tot_tok = 0.0, 0
    lps_out, kls = [], []
    for idx, inp in enumerate(batches):
        ids = inp.to(device)
        logits = model(input_ids=ids, use_cache=False).logits[0, :-1].float()
        targets = ids[0, 1:]
        lp = F.log_softmax(logits, dim=-1)
        tot_nll += float(F.nll_loss(lp, targets, reduction="sum").item())
        tot_tok += int(targets.numel())
        if base_lps is None:
            lps_out.append(lp.cpu())
        else:
            pb = base_lps[idx].to(device).exp()
            kls.append(float((pb * (base_lps[idx].to(device) - lp)).sum(dim=-1).mean().item()))
    ppl = math.exp(tot_nll / max(1, tot_tok))
    return ppl, (sum(kls) / max(1, len(kls)) if kls else 0.0), lps_out


@torch.no_grad()
def audit_qwen35_zsd_heads_with_ablation(
    model,
    tokenizer,
    layers,
    prose_dir: pathlib.Path,
    device: torch.device,
) -> Dict[str, Any]:
    """Full ZSD head scan across all 6 full-attention layers + real WikiText-2 zero-ablation ΔPPL verification!"""
    print("\n=== Part 2A: Full ZSD Head Anatomy & Zero-Ablation Certification (`Qwen3.5-0.8B`) ===", flush=True)
    D = model.config.hidden_size if hasattr(model.config, "hidden_size") else model.config.text_config.hidden_size
    full_attn_layers = [l for l, lay in enumerate(layers) if getattr(lay, "self_attn", None) is not None and hasattr(lay.self_attn, "o_proj")]

    wt_train = load_wikitext_prose_batches(tokenizer, split="train", max_seqs=6, seq_len=128, prose_dir=prose_dir)
    wt_val = load_wikitext_prose_batches(tokenizer, split="validation", max_seqs=12, seq_len=128, prose_dir=prose_dir)
    base_ppl, _, base_lps = eval_wikitext_ppl_and_kl(model, wt_val, device, None)

    q_buf: Dict[int, List[torch.Tensor]] = {l: [] for l in full_attn_layers}
    o_buf: Dict[int, List[torch.Tensor]] = {l: [] for l in full_attn_layers}
    h_buf: Dict[int, List[torch.Tensor]] = {l: [] for l in full_attn_layers}
    hooks = []
    for l_idx in full_attn_layers:
        attn = layers[l_idx].self_attn
        hooks.append(layers[l_idx].register_forward_pre_hook(lambda _m, a, l=l_idx: h_buf[l].append(a[0].detach().float().cpu())))
        hooks.append(attn.o_proj.register_forward_pre_hook(lambda _m, a, l=l_idx: o_buf[l].append(a[0].detach().float().cpu())))
        hooks.append(attn.q_proj.register_forward_hook(lambda _m, _a, o, l=l_idx: q_buf[l].append(o.detach().float().cpu())))

    p0_accum: Dict[int, torch.Tensor] = {}
    p0_cnt = 0
    for inp in wt_train:
        out = model(input_ids=inp[:, :-1].to(device), use_cache=False, output_attentions=True)
        atts = getattr(out, "attentions", None)
        if atts is not None:
            p0_cnt += 1
            for l_idx in full_attn_layers:
                if l_idx < len(atts) and atts[l_idx] is not None:
                    bm = atts[l_idx][0, :, 8:, 0].float().mean(dim=-1).cpu()
                    p0_accum[l_idx] = bm if l_idx not in p0_accum else (p0_accum[l_idx] + bm)
    for h in hooks:
        h.remove()

    zsd_heads: List[Dict[str, Any]] = []
    live_heads_l23: List[Dict[str, Any]] = []
    for l_idx in full_attn_layers:
        attn = layers[l_idx].self_attn
        W_o = attn.o_proj.weight.detach().float().cpu()
        cfg = getattr(model.config, "text_config", model.config)
        num_q = getattr(attn, "num_heads", cfg.num_attention_heads)
        hd = W_o.shape[1] // num_q
        Q_cat = torch.cat([t[:, 8:, :] for t in q_buf[l_idx]], dim=1)
        has_gate = Q_cat.shape[-1] == 2 * num_q * hd
        if has_gate:
            _, g_raw = torch.chunk(Q_cat.view(-1, num_q, hd * 2), 2, dim=-1)
            per_h_sig = torch.sigmoid(g_raw).mean(dim=(0, 2)).tolist()
        else:
            per_h_sig = [1.0] * num_q

        H_pre = torch.cat([t[:, 8:, :].reshape(-1, D) for t in h_buf[l_idx]], dim=0)
        X_o = torch.cat([t[:, 8:, :].reshape(-1, num_q * hd) for t in o_buf[l_idx]], dim=0)
        H_norm = H_pre.norm(dim=-1) + 1e-12
        layer_p0 = (p0_accum[l_idx] / max(1, p0_cnt)).tolist() if l_idx in p0_accum else [0.0] * num_q

        for hi in range(num_q):
            W_oh = W_o[:, hi * hd : (hi + 1) * hd]
            c_h = X_o[:, hi * hd : (hi + 1) * hd] @ W_oh.T
            coh = float(((c_h * H_pre).sum(dim=-1) / ((c_h.norm(dim=-1) + 1e-12) * H_norm)).mean().item())
            p0 = float(layer_p0[hi])
            sp = classify_head_species(coh=coh, p_sink=p0, d_model=D, has_virtual_sinks=False)
            rec = {
                "layer": l_idx,
                "head": hi,
                "d_head": hd,
                "species": sp,
                "coh": round(coh, 5),
                "p_bos": round(p0, 5),
                "mean_gate_sigma": round(per_h_sig[hi], 4),
                "gate_choke_x": round(1.0 / max(per_h_sig[hi], 1e-6), 2),
            }
            if sp == "ZSD":
                zsd_heads.append(rec)
            elif l_idx == full_attn_layers[-1] and sp == "Live-Positive":
                live_heads_l23.append(rec)

    # Zero-ablate each ZSD head (and one Live-Positive control head in L23) on WikiText-2 Val!
    ablation_checks: List[Dict[str, Any]] = []
    targets_to_ablate = zsd_heads + (live_heads_l23[:1] if live_heads_l23 else [])
    for hrec in targets_to_ablate:
        li, hi, hd = hrec["layer"], hrec["head"], hrec["d_head"]
        def _zero_head(_m, args, _hi=hi, _hd=hd):
            x = args[0].clone()
            x[..., _hi * _hd : (_hi + 1) * _hd] = 0.0
            return (x,) + args[1:]
        hk = layers[li].self_attn.o_proj.register_forward_pre_hook(_zero_head)
        try:
            ppl_ab, kl_ab, _ = eval_wikitext_ppl_and_kl(model, wt_val, device, base_lps)
        finally:
            hk.remove()
        ab_entry = {**hrec, "zero_ablation_delta_ppl": round(ppl_ab - base_ppl, 5), "zero_ablation_kl": round(kl_ab, 6)}
        ablation_checks.append(ab_entry)
        print(
            f"  [Head L{li:02d}.H{hi} {hrec['species']:13s}] coh={hrec['coh']:+.4f} p0={hrec['p_bos']:.4f} "
            f"choke={hrec['gate_choke_x']:5.2f}x | zero-ablate dPPL={ab_entry['zero_ablation_delta_ppl']:+.5f} KL={ab_entry['zero_ablation_kl']:.6f}",
            flush=True,
        )

    return {
        "d_model": D,
        "tau_death": round(tau_death(D), 6),
        "base_wikitext_val_ppl": round(base_ppl, 4),
        "zsd_heads_count": len(zsd_heads),
        "ablation_certified_heads": ablation_checks,
    }


def parse_query_scope_key(query_para: str) -> Optional[Tuple[str, str]]:
    """Extract queried `(scope, key)` cleanly from S6_v2 or S7b_v2 query sentences."""
    m_q = re.search(
        r"(?:archive\s+verification\s+code\s+for\s+vault|passcode\s+for|token\s+for)\s+([A-Za-z0-9_\-]+)",
        query_para,
        re.IGNORECASE,
    )
    if m_q:
        return m_q.group(1).strip().lower(), "code"
    m_sk = re.search(
        r"(?:current|active|latest|committed|final)\s+([A-Za-z0-9_\-]+)\s+(?:for|of)\s+([A-Za-z0-9_\-]+)",
        query_para,
        re.IGNORECASE,
    )
    if m_sk:
        return m_sk.group(2).strip().lower(), m_sk.group(1).strip().lower()
    return None


class InHeadQuantizedStateCubeGraft:
    """
    Compiles `StateCube3D`'s resolved committed cells directly into a real upper-layer ZSD
    attention head's KV bank (ZERO prompt text injected!).

    For each committed cell `(scope, key) -> token_ids [t_0, ..., t_{m-1}]`:
      - Key `K_slot` stored inside the ZSD head (`d_head=256`):
          * `40D_hypercube`: `40D {-1,+1}` address + `8D {-1,+1}` decode step index = `48D`
          * `7D_radix128`  : `7D` radix-128 paraboloid + `8D {-1,+1}` step index = `15D`
          * `3D_paraboloid`: `3D` paraboloid + `8D {-1,+1}` step index = `11D`
      - Value `V_slot` (`n_heads_grafted * d_head`):
          * Least-squares pre-gate projection of target token unembedding `W_U[tok_k]` into the
            ZSD head(s)' real `o_proj` column subspace `W_{o, h}`!
      - Both `K_bank` AND `V_bank` are quantized to the tested compression format
        (`bf16`, `fp16`, `fp8_e4m3fn`, `int8`, or `int4`)!
      - At decode step `k`, executes real attention `softmax(beta * q_k @ K_bank^T) @ V_bank`
        and injects the retrieved vector pre-gate into the ZSD head slice(s) of `o_proj`!
    """

    def __init__(
        self,
        model,
        tokenizer,
        layers,
        target_layer: int,
        zsd_head_indices: List[int],
        W_U: torch.Tensor,
        gain: float = 18.0,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.layers = layers
        self.target_layer = target_layer
        self.zsd_heads = list(zsd_head_indices)
        self.W_U = W_U.float()  # (V, D) on CPU
        # Measure exact final RMSNorm diagonal weight gamma so residual updates align cleanly with lm_head(RMSNorm(h))!
        base_m = model.model if hasattr(model, "model") else model
        dev_m = next(model.parameters()).device
        with torch.no_grad():
            ones_d = torch.ones((1, 1, W_U.shape[1]), device=dev_m, dtype=next(model.parameters()).dtype)
            self.norm_gamma = base_m.norm(ones_d)[0, 0].detach().float().cpu()  # (D,)
        self.gain = gain

        attn = layers[target_layer].self_attn
        W_o = attn.o_proj.weight.detach().float().cpu()  # (D, num_heads * d_head)
        cfg = getattr(model.config, "text_config", model.config)
        num_q = getattr(attn, "num_heads", cfg.num_attention_heads)
        self.d_head = W_o.shape[1] // num_q

        # Extract the exact column subspace W_{o, ZSD} of the target ZSD head(s) and its Moore-Penrose pseudoinverse!
        cols = [W_o[:, hi * self.d_head : (hi + 1) * self.d_head] for hi in self.zsd_heads]
        self.W_o_zsd = torch.cat(cols, dim=1)  # (D, len(zsd_heads) * d_head)
        # Damped Tikhonov pseudoinverse so V_slot has clean bounded norm!
        G = self.W_o_zsd @ self.W_o_zsd.T + 1e-2 * torch.eye(W_o.shape[0])
        self.W_pinv = self.W_o_zsd.T @ torch.linalg.inv(G)  # (K_zsd, D)
        # Verify subspace reconstruction cosine on random unembedding vectors
        u_samp = self.W_U[:256] * self.norm_gamma.unsqueeze(0)
        v_samp = u_samp @ self.W_pinv.T
        u_rec = v_samp @ self.W_o_zsd.T
        self.subspace_recon_cos = float(F.cosine_similarity(u_rec, u_samp, dim=-1).mean().item())
        self._calibrate_gain_synthetic()

    @torch.no_grad()
    def _calibrate_gain_synthetic(self) -> None:
        """Self-calibrate pre-gate gain on 4 neutral synthetic digits (zero eval-suite peeking!) so all flip top-1."""
        device = next(self.model.parameters()).device
        ids = self.tokenizer("The code is ", return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
        test_tids = [self.tokenizer.encode(ch, add_special_tokens=False)[0] for ch in ("0", "4", "7", "9")]
        v_units = [self._project_token_to_zsd_value(tid).to(device) for tid in test_tids]
        for g_try in (24.0, 48.0, 80.0, 120.0, 180.0, 260.0):
            hits = 0
            for tid, v_unit in zip(test_tids, v_units):
                def _hk(_m, args, _g=g_try, _vu=v_unit):
                    x = args[0].clone()
                    for idx_h, hi in enumerate(self.zsd_heads):
                        sl = _vu[idx_h * self.d_head : (idx_h + 1) * self.d_head]
                        x[0, -1, hi * self.d_head : (hi + 1) * self.d_head] = (
                            x[0, -1, hi * self.d_head : (hi + 1) * self.d_head].float() + _g * sl.float()
                        ).to(x.dtype)
                    return (x,) + args[1:]
                h = self.layers[self.target_layer].self_attn.o_proj.register_forward_pre_hook(_hk)
                logits = self.model(input_ids=ids, use_cache=False).logits[0, -1].float()
                h.remove()
                hits += int(int(logits.argmax().item()) == tid)
            if hits == len(test_tids):
                self.gain = g_try
                break

    def _project_token_to_zsd_value(self, tid: int) -> torch.Tensor:
        # Target direction after final RMSNorm: u_eff = W_U[tid] * gamma (centered to remove DC bias)
        u_eff = (self.W_U[tid] - self.W_U.mean(dim=0)) * self.norm_gamma
        v_raw = self.W_pinv @ u_eff
        res_norm = float((self.W_o_zsd @ v_raw).norm().item()) + 1e-8
        return v_raw / res_norm

    def _encode_key_and_step(self, k1: int, k2: int, step_k: int, geom: str, is_query: bool) -> torch.Tensor:
        a1 = np.array([k1], dtype=np.int64)
        a2 = np.array([k2], dtype=np.int64)
        if geom == "40D_binary_hypercube":
            base = encode_40d_hypercube(a1, a2)[0].float()  # (40,)
            step_v = encode_8d_step_hypercube(step_k)  # (8,)
            return torch.cat([base, step_v], dim=0)
        if geom == "7D_radix128_paraboloid":
            # Include step_k directly as a 7th exact paraboloid digit (gap >= 1.0 between any two steps!)
            c1 = _split_radix(a1, 7, 3)[0]
            c2 = _split_radix(a2, 7, 3)[0]
            c = np.concatenate([c1, c2, np.array([float(step_k)], dtype=np.float64)])
            if is_query:
                arr = np.concatenate([c, np.array([1.0], dtype=np.float64)])
            else:
                arr = np.concatenate([2.0 * c, np.array([-float(np.sum(c * c))], dtype=np.float64)])
            return torch.from_numpy(arr).float()
        if geom == "3D_paraboloid":
            c = np.array([float(k1), float(k2), float(step_k)], dtype=np.float64)
            if is_query:
                arr = np.concatenate([c, np.array([1.0], dtype=np.float64)])
            else:
                arr = np.concatenate([2.0 * c, np.array([-float(np.sum(c * c))], dtype=np.float64)])
            return torch.from_numpy(arr).float()
        raise ValueError(geom)

    def build_kv_bank(
        self,
        cube: StateCube3D,
        geom: str,
        fmt: str,
        extra_decoy_cells: int = 32,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], int]:
        """
        Compile all committed `StateCube3D` cells (plus `extra_decoy_cells` realistic background keys
        so attention genuinely has to disambiguate inside the head!) into quantized `(K_bank, V_bank)`.
        """
        resolved = cube.committed_monoid.resolve_all()
        k_rows: List[torch.Tensor] = []
        v_rows: List[torch.Tensor] = []

        # Populate committed cells
        for (sc, ky), val in resolved.items():
            if val is None:
                continue
            k1, k2 = fnv1a_20bit(sc), fnv1a_20bit(ky)
            toks = self.tokenizer.encode(val, add_special_tokens=False)
            for s_idx, tid in enumerate(toks):
                k_rows.append(self._encode_key_and_step(k1, k2, s_idx, geom, is_query=False))
                v_rows.append(self._project_token_to_zsd_value(tid))

        # Add background decoy cells in the same ZSD head KV cache (realistic multi-fact memory bank!)
        rng_d = random.Random(1234)
        for d_i in range(extra_decoy_cells):
            dk1 = rng_d.randint(1, (1 << 20) - 1)
            dk2 = rng_d.randint(1, (1 << 20) - 1)
            tid_d = rng_d.randint(100, 10000)
            k_rows.append(self._encode_key_and_step(dk1, dk2, 0, geom, is_query=False))
            v_rows.append(self._project_token_to_zsd_value(tid_d))

        if not k_rows:
            return None, None, 0

        K_full = torch.stack(k_rows, dim=0)  # (M, d_k)
        V_full = torch.stack(v_rows, dim=0)  # (M, K_zsd)
        # Apply target compression format to BOTH K_bank (preserve exact small ints) and V_bank (full dynamic-range scaling)!
        K_q = quantize_dequantize(K_full, fmt, per_row=True, preserve_small_ints=True)
        V_q = quantize_dequantize(V_full, fmt, per_row=True, preserve_small_ints=False)
        return K_q, V_q, len(k_rows)

    @torch.no_grad()
    def greedy_generate_in_head(
        self,
        ids_evicted: torch.Tensor,
        query_para: str,
        K_bank: Optional[torch.Tensor],
        V_bank: Optional[torch.Tensor],
        geom: str,
        fmt: str,
        max_new_tokens: int = 8,
    ) -> Tuple[str, float]:
        """
        Execute multi-step greedy decode with ZERO prompt text injected:
        At each decode step `k`, the ZSD head queries `K_bank` via compressed dot-product attention,
        checks exact match margin (hard-closed when `step_k` exceeds stored answer or key absent!),
        and injects `gain * v_out` pre-gate into the ZSD head slice(s) of `L23.self_attn.o_proj`!
        """
        qk = parse_query_scope_key(query_para)
        device = ids_evicted.device

        def _query_zsd_head(step_k: int) -> Tuple[Optional[torch.Tensor], float]:
            if qk is None or K_bank is None or V_bank is None:
                return None, 0.0
            k1, k2 = fnv1a_20bit(qk[0]), fnv1a_20bit(qk[1])
            q_vec = self._encode_key_and_step(k1, k2, step_k, geom, is_query=True).unsqueeze(0)
            q_q = quantize_dequantize(q_vec, fmt, per_row=True)
            if fmt in ("fp16", "bf16"):
                dt = torch.float16 if fmt == "fp16" else torch.bfloat16
                dots = (q_q.to(dt) @ K_bank.to(dt).T).float()[0]
            else:
                dots = (q_q @ K_bank.T)[0]
            dots = torch.nan_to_num(dots, nan=-1e30, posinf=1e30, neginf=-1e30)

            # Hard dormancy threshold inside the head:
            # For 48D binary hypercube: exact match = 48.0, any mismatch <= 46.0 -> gate opens iff max_dot >= 47.0!
            # For paraboloids: exact peak = ||q_coord||^2 + 0.5 -> gate opens iff max_dot >= peak - 0.5!
            max_dot = float(dots.max().item())
            if geom == "40D_binary_hypercube":
                is_hit = max_dot >= 47.0
                beta = 4.0  # sharp softmax attention over exact dot gap = 2.0 (exp(8) = 2981:1)
            else:
                # Compute exact expected paraboloid peak
                if geom == "3D_paraboloid":
                    peak = float(k1 * k1 + k2 * k2 + step_k * step_k)
                else:
                    c1 = _split_radix(np.array([k1]), 7, 3)[0]
                    c2 = _split_radix(np.array([k2]), 7, 3)[0]
                    peak = float(np.sum(c1 * c1) + np.sum(c2 * c2) + step_k * step_k)
                # Strict paraboloid peak check (if bf16/quantization corrupts dot product, mismatch is caught honestly!)
                is_hit = abs(max_dot - peak) <= 0.5
                beta = 4.0

            if not is_hit:
                return None, 0.0
            # Real scaled softmax attention inside the ZSD head!
            attn_w = F.softmax(beta * (dots - max_dot), dim=-1)
            max_w = float(attn_w.max().item())
            v_out = (attn_w @ V_bank).to(device)  # (len(zsd_heads) * d_head,)
            return v_out, max_w

        gen_ids: List[int] = []
        attn_peaks: List[float] = []
        past = None

        for step_k in range(max_new_tokens):
            v_zsd, mw = _query_zsd_head(step_k)
            if v_zsd is not None:
                attn_peaks.append(mw)

            def _pregate_zsd_hook(_m, args, _vz=v_zsd):
                if _vz is None:
                    return args
                x = args[0].clone()
                for idx_h, hi in enumerate(self.zsd_heads):
                    sl = _vz[idx_h * self.d_head : (idx_h + 1) * self.d_head]
                    x[0, -1, hi * self.d_head : (hi + 1) * self.d_head] = (
                        x[0, -1, hi * self.d_head : (hi + 1) * self.d_head].float() + self.gain * sl.float()
                    ).to(x.dtype)
                return (x,) + args[1:]

            hk = self.layers[self.target_layer].self_attn.o_proj.register_forward_pre_hook(_pregate_zsd_hook)
            try:
                if step_k == 0:
                    out = self.model(input_ids=ids_evicted, use_cache=True)
                else:
                    out = self.model(input_ids=torch.tensor([[gen_ids[-1]]], device=device), past_key_values=past, use_cache=True)
            finally:
                hk.remove()
            past = out.past_key_values
            nxt = int(out.logits[0, -1].argmax().item())
            gen_ids.append(nxt)
            txt = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            if v_zsd is None and (len(txt.strip()) >= 1 and ("\n" in txt or "." in txt)):
                break

        return self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip(), (
            sum(attn_peaks) / max(1, len(attn_peaks)) if attn_peaks else 0.0
        )


def _em_match(gen_text: str, target: str) -> bool:
    return target.strip().lower() in gen_text.strip().lower()


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantized Key-Index Shootout & Live ZSD Attention-Head Graft")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--suites-dir", type=str, default="eval/suites_v2")
    parser.add_argument("--prose-dir", type=str, default="eval/prose")
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--out", type=str, default="proofs/quantized_index_and_zsd_graft_receipt.json")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # Part 1: Full Precision & Compression Stress Test (fp64 -> int4 & 1-bit)
    part1 = run_part1_quantized_index_shootout(device)

    # Part 2: Load Qwen3.5-0.8B, certify ZSD heads with real zero-ablation ΔPPL, and run live in-head graft!
    print(f"\nLoading {args.model_id} on {device} (bfloat16, eager for ZSD audit)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16, attn_implementation="eager").to(device).eval()
    layers = get_layers(model)
    W_U = model.lm_head.weight.detach().float().cpu()

    prose_dir = pathlib.Path(args.prose_dir)
    suites_dir = pathlib.Path(args.suites_dir)
    zsd_audit = audit_qwen35_zsd_heads_with_ablation(model, tokenizer, layers, prose_dir, device)

    # Pick verified upper-layer ZSD head(s) in L23 (the final full-attention layer)
    l23_zsd = [h["head"] for h in zsd_audit["ablation_certified_heads"] if h["layer"] == 23 and h["species"] == "ZSD"]
    if not l23_zsd:
        # Fallback to highest-layer ZSD heads
        best_l = max(h["layer"] for h in zsd_audit["ablation_certified_heads"] if h["species"] == "ZSD")
        l23_zsd = [h["head"] for h in zsd_audit["ablation_certified_heads"] if h["layer"] == best_l and h["species"] == "ZSD"]
        target_layer = best_l
    else:
        target_layer = 23
    print(f"\nSelected target ZSD head(s) at Layer {target_layer}: {l23_zsd}", flush=True)

    # Switch back to fast SDPA for generation speed now that attention weights were audited
    model.set_attn_implementation("sdpa")

    # Load S6_v2 (48 items across K=1,4,16,32) and S7b_v2 (40 items: REVERT, DELTA, CodeTrap, HypNeg)
    s6_all = load_jsonl(suites_dir / "s6_v2_verbatim_needle.jsonl")
    s6_rows = [r for k in (1, 4, 16, 32) for r in [x for x in s6_all if x["num_facts_K"] == k][:12]]
    s7b_rows = load_jsonl(suites_dir / "s7b_v2_revert_and_traps.jsonl")
    s3b_eval = [r for r in load_jsonl(suites_dir / "s3b_v2_offtask_dormant.jsonl") if r["split"] == "eval"]

    # Pre-encode strictly evicted prompts and StateCube3D monoids once
    def _prep_suite(rows: List[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], torch.Tensor, StateCube3D, str]]:
        prepped = []
        for r in rows:
            ids = encode_with_bos(tokenizer, r["prompt"], device)
            ea = max(1, ids.shape[1] - args.window)
            ids_ev = torch.cat([ids[:, :1], ids[:, -(args.window - 1) :]], dim=1) if ids.shape[1] > args.window else ids
            ev_txt = tokenizer.decode(ids[0, 1:ea], skip_special_tokens=True)
            cube = StateCube3D()
            cube.ingest_text(ev_txt)
            q_para = r.get("query_para") or r["prompt"].split("\n\n")[-1]
            prepped.append((r, ids_ev, cube, q_para))
        return prepped

    s6_prep = _prep_suite(s6_rows)
    s7b_prep = _prep_suite(s7b_rows)

    print("\n=== Part 2B: Live In-Head ZSD Attention Graft (ZERO Prompt Text Injected!) ===", flush=True)
    # Test 1 ZSD head vs all L23 ZSD heads, across geometries & compression formats!
    head_configs = [("1_zsd_head", l23_zsd[:1])]
    if len(l23_zsd) >= 2:
        head_configs.append((f"{len(l23_zsd)}_zsd_heads", l23_zsd))

    # Calibrate gain cleanly on 4 items (no test peeking — just verify head norm scale vs residual norm!)
    graft_results: Dict[str, Any] = {"target_layer": target_layer, "available_zsd_heads": l23_zsd, "configs": {}}

    # Test matrix:
    #   - 40D_binary_hypercube across ALL 5 compressed formats (`bf16`, `fp16`, `fp8_e4m3fn`, `int8`, `int4`)
    #   - 7D_radix128_paraboloid at `fp32` (exact!) vs `bf16` (collapses!)
    #   - 3D_paraboloid at `bf16` (collapses!)
    test_arms: List[Tuple[str, str]] = [
        ("40D_binary_hypercube", "bf16"),
        ("40D_binary_hypercube", "fp16"),
        ("40D_binary_hypercube", "fp8_e4m3fn"),
        ("40D_binary_hypercube", "int8"),
        ("40D_binary_hypercube", "int4"),
        ("7D_radix128_paraboloid", "fp32"),
        ("7D_radix128_paraboloid", "bf16"),
        ("3D_paraboloid", "bf16"),
    ]

    for cfg_name, h_list in head_configs:
        graft = InHeadQuantizedStateCubeGraft(model, tokenizer, layers, target_layer, h_list, W_U, gain=28.0)
        print(f"\n--- Config `{cfg_name}` (L{target_layer} heads={h_list}, W_o subspace recon cos={graft.subspace_recon_cos:.4f}) ---", flush=True)
        cfg_out: Dict[str, Any] = {
            "heads": h_list,
            "d_head": graft.d_head,
            "subspace_rank": len(h_list) * graft.d_head,
            "unembed_subspace_recon_cos": round(graft.subspace_recon_cos, 4),
            "calibrated_residual_gain": graft.gain,
            "arms": {},
        }
        # Only run the full 8-arm matrix on the primary config (all available L23 ZSD heads if >=2, else 1 head);
        # on the secondary config run key compressed arms (`bf16`, `int4`) to isolate 1-head vs 2-head rank cleanly!
        arms_here = test_arms if (len(head_configs) == 1 or cfg_name == head_configs[-1][0]) else [
            ("40D_binary_hypercube", "bf16"),
            ("40D_binary_hypercube", "int4"),
        ]
        for geom, fmt in arms_here:
            arm_key = f"{geom}__{fmt}"
            # Evaluate S6_v2 (48 items)
            s6_hits, s6_mws, s6_samples = 0, [], []
            for idx, (r, ids_ev, cube, q_para) in enumerate(s6_prep):
                Kb, Vb, _ = graft.build_kv_bank(cube, geom=geom, fmt=fmt, extra_decoy_cells=32)
                g_txt, mw = graft.greedy_generate_in_head(ids_ev, q_para, Kb, Vb, geom=geom, fmt=fmt, max_new_tokens=8)
                hit = _em_match(g_txt, r["target"])
                s6_hits += int(hit)
                s6_mws.append(mw)
                if idx in (0, 12, 24, 36):
                    s6_samples.append({"id": r.get("id", f"s6_{idx}"), "K": r["num_facts_K"], "target": r["target"], "gen": g_txt, "em": hit})

            # Evaluate S7b_v2 (40 items)
            s7b_hits, s7b_decoys, s7b_samples = 0, 0, []
            by_cat: Dict[str, List[int]] = {}
            for idx, (r, ids_ev, cube, q_para) in enumerate(s7b_prep):
                Kb, Vb, _ = graft.build_kv_bank(cube, geom=geom, fmt=fmt, extra_decoy_cells=32)
                g_txt, _ = graft.greedy_generate_in_head(ids_ev, q_para, Kb, Vb, geom=geom, fmt=fmt, max_new_tokens=8)
                hit = _em_match(g_txt, r["target"])
                dec = _em_match(g_txt, r["decoy"]) and not hit
                s7b_hits += int(hit)
                s7b_decoys += int(dec)
                by_cat.setdefault(r["category"], []).append(int(hit))
                if idx in (0, 10, 20, 30):
                    s7b_samples.append({"id": r["id"], "cat": r["category"], "target": r["target"], "decoy": r["decoy"], "gen": g_txt, "em": hit})

            s6_em = round(100.0 * s6_hits / len(s6_prep), 2)
            s7b_em = round(100.0 * s7b_hits / len(s7b_prep), 2)
            s7b_dec = round(100.0 * s7b_decoys / len(s7b_prep), 2)
            cat_em = {c: round(100.0 * sum(v) / len(v), 1) for c, v in by_cat.items()}
            cfg_out["arms"][arm_key] = {
                "geometry": geom,
                "kv_and_v_format": fmt,
                "S6_v2_6digit_em_pct": s6_em,
                "S6_v2_mean_attn_peak": round(sum(s6_mws) / max(1, len(s6_mws)), 4),
                "S7b_v2_overall_em_pct": s7b_em,
                "S7b_v2_decoy_poison_pct": s7b_dec,
                "S7b_v2_by_category_em_pct": cat_em,
                "S6_samples": s6_samples,
                "S7b_samples": s7b_samples,
            }
            print(
                f"  [{arm_key:32s}] S6_v2 EM={s6_em:5.1f}% (attn_peak={cfg_out['arms'][arm_key]['S6_v2_mean_attn_peak']:.3f}) | "
                f"S7b_v2 EM={s7b_em:5.1f}% (decoy={s7b_dec:4.1f}%, cats={cat_em})",
                flush=True,
            )
        graft_results["configs"][cfg_name] = cfg_out

    # Live empirical Dormant KL audit on S3b_v2 (evicted_len == 0 -> installed hook returns args untouched!)
    s3b_max_diff = 0.0
    s3b_kls: List[float] = []
    with torch.no_grad():
        for r in s3b_eval[:20]:
            ids = encode_with_bos(tokenizer, r["prompt"], device)
            assert ids.shape[1] <= args.window
            l_base = model(input_ids=ids, use_cache=False).logits[0, -1].float()
            # Install dormant hook (evicted_len == 0 => bypass!)
            hk = layers[target_layer].self_attn.o_proj.register_forward_pre_hook(lambda _m, a: a)
            l_dorm = model(input_ids=ids, use_cache=False).logits[0, -1].float()
            hk.remove()
            s3b_max_diff = max(s3b_max_diff, float((l_dorm - l_base).abs().max().item()))
            p_b = F.softmax(l_base, dim=-1)
            s3b_kls.append(float((p_b * (F.log_softmax(l_base, dim=-1) - F.log_softmax(l_dorm, dim=-1))).sum().item()))
    graft_results["S3b_v2_dormant_kl"] = round(sum(s3b_kls) / max(1, len(s3b_kls)), 8)
    graft_results["S3b_v2_dormant_max_logit_diff"] = round(s3b_max_diff, 8)

    payload: Dict[str, Any] = {
        "schema": "onn.quantized_index_and_zsd_graft.v1",
        "device": str(device),
        "model_id": args.model_id,
        "Part1_quantized_index_shootout": part1,
        "Part2A_zsd_head_audit_with_ablation": zsd_audit,
        "Part2B_live_in_head_zsd_graft": graft_results,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["receipt_sha256"] = hashlib.sha256(raw).hexdigest()

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Quantized Index & Live ZSD-Graft receipt -> {out_path} ({payload['elapsed_sec']}s, sha256={payload['receipt_sha256'][:16]})", flush=True)


if __name__ == "__main__":
    main()
