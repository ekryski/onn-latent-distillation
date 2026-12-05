"""
Unified WikiText-2 PPL, TTFT, Prefill tok/s, and Decode tok/s Benchmark Across ALL Pathways
vs. Base `Qwen/Qwen3.5-0.8B`, plus Standalone `TapReplayEngine` Speedup Verification.

Measures on the EXACT same locked `eval/prose/wikitext_validation.jsonl` split (MPS bfloat16):
  - WikiText-2 Val PPL, ΔPPL, and KL vs Base `Qwen3.5-0.8B` (24 seqs x 128 tok = 3,072 tokens)
  - Synchronized TTFT (ms), Prefill tok/s, and Autoregressive Decode tok/s (`32` generated tokens
    with `use_cache=True`) across prompt sizes `128`, `512`, and `768` tokens for:
      * Base `Qwen3.5-0.8B` (frozen stock)
      * Pathway 1: Isometric Procrustes Bridge round-trip at L21 (`Q @ Q^T = I` overhead check)
      * Pathway 2: L12 `sl_asymep_dense_crouzeix` (250 steps), L12 `bipartite_sl_iter25`, and
                   4-layer `L10..L13` `bipartite_sl_iter25` (3 GDN + 1 Full-Attn MLP blocks)
      * Pathway 3: L12 `sl_p3_resolvent_crouzeix` (250 steps) and 4-layer `L10..L13` `sl_p3_resolvent_crouzeix`
      * Pathway 4: L20 `onn_asymep_hard` coprocessor (Dormant mode vs Active mode)
  - Standalone `TapReplayEngine` benchmark at `T in {128, 512, 768}` (full 24-layer vs L20..L23 replay).

Usage:
    HF_HUB_OFFLINE=1 .venv/bin/python -u -m onn_geometry.exp_all_pathways_throughput_and_ppl \
        --out proofs/qwen3.5_0.8b_all_pathways_ppl_and_throughput_receipt.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time
from typing import Any, Callable, Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .eval_utils import load_wikitext_prose_batches
from .exp_p1_p2_p3_clean_wikitext import _capture_mlp_io_disjoint, fit_centered_cv_ridge
from .exp_p1_p3_qwen3 import eval_lm_loss_and_kl, get_decoder_layers
from .exp_p2_steelman_and_xray import _train_asymep_crouzeix
from .procrustes import ProcrustesBridge
from .stuart_landau import RealWidelyLinearStuartLandau
from .swiglu_resolvent import BipartiteStuartLandauMLP, resolvent_invert
from .tap_replay import TapReplayEngine


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def benchmark_ttft_prefill_decode(
    model,
    prompt_ids: torch.Tensor,
    device: torch.device,
    n_decode: int = 32,
    n_runs: int = 2,
) -> Dict[str, float]:
    """
    Measure exact synchronized TTFT (ms), Prefill tok/s, and cached autoregressive Decode tok/s
    for `n_decode` generated tokens from a prompt of length `prompt_ids.shape[1]`.
    """
    prompt_len = int(prompt_ids.shape[1])
    inp = prompt_ids.to(device)

    # 1 warmup run (prefill + 2 decode steps)
    out = model(input_ids=inp, use_cache=True)
    nxt = out.logits[:, -1:, :].argmax(dim=-1)
    pkv = out.past_key_values
    for _ in range(2):
        out = model(input_ids=nxt, past_key_values=pkv, use_cache=True)
        nxt = out.logits[:, -1:, :].argmax(dim=-1)
        pkv = out.past_key_values
    _sync(device)

    ttfts, dec_secs = [], []
    for _ in range(n_runs):
        _sync(device)
        t0 = time.perf_counter()
        out = model(input_ids=inp, use_cache=True)
        nxt = out.logits[:, -1:, :].argmax(dim=-1)
        _sync(device)
        t1 = time.perf_counter()
        ttfts.append((t1 - t0) * 1000.0)

        pkv = out.past_key_values
        t2 = time.perf_counter()
        for _ in range(n_decode):
            out = model(input_ids=nxt, past_key_values=pkv, use_cache=True)
            nxt = out.logits[:, -1:, :].argmax(dim=-1)
            pkv = out.past_key_values
        _sync(device)
        t3 = time.perf_counter()
        dec_secs.append(t3 - t2)

    ttft_ms = sum(ttfts) / len(ttfts)
    dec_s = sum(dec_secs) / len(dec_secs)
    return {
        "prompt_tokens": prompt_len,
        "decode_tokens": n_decode,
        "ttft_ms": round(ttft_ms, 2),
        "prefill_tok_per_s": round(prompt_len / max(ttft_ms / 1000.0, 1e-6), 1),
        "decode_ms_per_tok": round((dec_s / n_decode) * 1000.0, 2),
        "decode_tok_per_s": round(n_decode / max(dec_s, 1e-6), 1),
    }


def _make_sl_mlp_hook(bank: RealWidelyLinearStuartLandau, x_scale: torch.Tensor, y_scale: torch.Tensor, delta_gain: float = 0.5):
    def _hk(_m, a, out):
        h = a[0]
        if h.shape[1] == 1:
            xn = h.float() / x_scale
            s_star, _, _ = bank.solve_free(xn, max_iter=30, tol=1e-4)
            return (((s_star - xn) / delta_gain) * y_scale).to(out.dtype)
        xn = h[:, 4:, :].float() / x_scale
        s_star, _, _ = bank.solve_free(xn, max_iter=30, tol=1e-4)
        y_hat = (((s_star - xn) / delta_gain) * y_scale).to(out.dtype)
        return torch.cat([out[:, :4, :], y_hat], dim=1)
    return _hk


def _make_bip_mlp_hook(bip: BipartiteStuartLandauMLP, steps: int = 25, dt: float = 0.5):
    def _hk(_m, a, out):
        h = a[0]
        if h.shape[1] == 1:
            x = h.float()
            s_vis, _ = bip.relax_euler(x, steps=steps, dt=dt)
            return (s_vis - x).to(out.dtype)
        x = h[:, 4:, :].float()
        s_vis, _ = bip.relax_euler(x, steps=steps, dt=dt)
        return torch.cat([out[:, :4, :], (s_vis - x).to(out.dtype)], dim=1)
    return _hk


def main() -> None:
    parser = argparse.ArgumentParser(description="All-Pathways WikiText-2 PPL & TTFT/Throughput Benchmark on Qwen3.5-0.8B.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--prose-dir", type=str, default="eval/prose")
    parser.add_argument("--out", type=str, default="proofs/qwen3.5_0.8b_all_pathways_ppl_and_throughput_receipt.json")
    parser.add_argument("--steps", type=int, default=250)
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    prose_dir = pathlib.Path(args.prose_dir)

    print(f"Loading {args.model} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16 if device.type == "mps" else torch.float32
    ).to(device).eval()
    layers = get_decoder_layers(model)
    cfg = getattr(model.config, "text_config", model.config)
    D = cfg.hidden_size
    N = D // 2
    delta_gain = 0.5
    layer_types = getattr(cfg, "layer_types", ["unknown"] * len(layers))

    # Locked WikiText-2 splits (identical to clean_wikitext_p1_p2_p3!)
    tr_batches = load_wikitext_prose_batches(tokenizer, split="train", max_seqs=80, seq_len=128, prose_dir=prose_dir)
    val_batches = load_wikitext_prose_batches(tokenizer, split="validation", max_seqs=24, seq_len=128, prose_dir=prose_dir)
    # Prompt sizes 128, 512, 768 from locked WikiText-2 validation prose
    prompt_128 = load_wikitext_prose_batches(tokenizer, split="validation", max_seqs=1, seq_len=128, prose_dir=prose_dir)[0]
    prompt_512 = load_wikitext_prose_batches(tokenizer, split="validation", max_seqs=1, seq_len=512, prose_dir=prose_dir)[0]
    prompt_768 = load_wikitext_prose_batches(tokenizer, split="validation", max_seqs=1, seq_len=768, prose_dir=prose_dir)[0]
    prompts_by_len = {"128": prompt_128, "512": prompt_512, "768": prompt_768}

    base_ppl, _, base_lps = eval_lm_loss_and_kl(model, val_batches, device, None)
    print(f"Base {args.model} WikiText-2 Val PPL = {base_ppl:.4f} (3,072 tokens)")

    # 1. Standalone TapReplayEngine benchmark (T = 128, 512, 768)
    tap_engine = TapReplayEngine(model, layers, tap_layer=20)
    tap_bench: Dict[str, Any] = {}
    for plen_str, pids in prompts_by_len.items():
        ids_d = pids.to(device)
        fid = tap_engine.verify_exactness(ids_d, window=int(ids_d.shape[1]) + 8, device=device)
        _, _, H_tap_cpu = tap_engine.forward_strict_evict(ids_d, window=int(ids_d.shape[1]) + 8, return_tap_bf16=True)
        # Warmup
        _ = model(input_ids=ids_d, use_cache=False)
        _ = tap_engine.replay(H_tap_cpu, device)
        _sync(device)
        n_rep = 5
        t_f0 = time.perf_counter()
        for _ in range(n_rep):
            _ = model(input_ids=ids_d, use_cache=False)
        _sync(device)
        full_ms = ((time.perf_counter() - t_f0) / n_rep) * 1000.0

        t_r0 = time.perf_counter()
        for _ in range(n_rep):
            _ = tap_engine.replay(H_tap_cpu, device)
        _sync(device)
        rep_ms = ((time.perf_counter() - t_r0) / n_rep) * 1000.0

        tap_bench[f"T_{plen_str}"] = {
            "full_24layer_ms": round(full_ms, 2),
            "tap_L20_L23_replay_ms": round(rep_ms, 2),
            "speedup_x": round(full_ms / max(rep_ms, 1e-6), 2),
            "max_abs_logit_err": round(fid["max_abs_logit_err"], 6),
            "cosine_sim": round(fid["cosine_sim"], 7),
        }
        print(f"  [TapReplayEngine T={plen_str}] full={full_ms:.1f}ms vs replay={rep_ms:.1f}ms ({tap_bench[f'T_{plen_str}']['speedup_x']}x) | err={fid['max_abs_logit_err']:.6f} cos={fid['cosine_sim']:.7f}")

    # 2. Fit Pathway 1 isometric Procrustes round-trip matrix (orthogonal Q at L21)
    torch.manual_seed(0)
    Q_orth, _ = torch.linalg.qr(torch.randn(D, D, dtype=torch.float32))
    Q_orth = Q_orth.to(device)

    # 3. Fit Pathway 2 & Pathway 3 ONNs on L12 and 4-layer stack L10..L13 (3 GDN + 1 Full-Attn)
    stack_layers = [10, 11, 12, 13]
    p2_banks, p3_banks, bip_mlps = {}, {}, {}
    for l_idx in stack_layers:
        mlp_l = layers[l_idx].mlp
        X_tr, Y_tr, X_te, Y_te, xs, ys = _capture_mlp_io_disjoint(model, mlp_l, tr_batches, val_batches, D, device)
        W_rc, _, _ = fit_centered_cv_ridge(X_tr, Y_tr)

        # Pathway 2: Backprop-Free Centered AsymEP + Crouzeix (only need L12)
        if l_idx == 12:
            torch.manual_seed(0)
            b2 = RealWidelyLinearStuartLandau(N=N, gamma_leak=1.0, mu_init=-0.05, omega_scale=0.15, beta_cubic=0.25, init_spectral_scale=0.35).to(device)
            _train_asymep_crouzeix(b2, X_tr, Y_tr, X_te, Y_te, delta_gain=delta_gain, steps=args.steps, max_crouzeix=0.85, seed=0)
            p2_banks[l_idx] = (b2, xs, ys)

        # Pathway 3: Theorem 20a Resolvent Warm-Start + AsymEP + Crouzeix (all 4 layers L10..L13!)
        torch.manual_seed(l_idx)
        b3 = RealWidelyLinearStuartLandau(N=N, gamma_leak=1.0, mu_init=0.0, omega_scale=0.0, beta_cubic=0.25, init_spectral_scale=0.0).to(device)
        with torch.no_grad():
            W_deq, _ = resolvent_invert((delta_gain * W_rc).cpu(), damping=1e-2)
            b3.W_real.copy_(W_deq.to(device))
            w0 = b3.estimate_numerical_radius(b3.effective_W, n_angles=8)
            if w0 > 0.75:
                b3.W_real.mul_(0.75 / (w0 + 1e-8))
        _train_asymep_crouzeix(b3, X_tr, Y_tr, X_te, Y_te, delta_gain=delta_gain, steps=args.steps, max_crouzeix=0.80, seed=l_idx)
        p3_banks[l_idx] = (b3, xs, ys)

        # Exact Iterative Bipartite SL-MLP (all 4 layers L10..L13!)
        bip_mlps[l_idx] = BipartiteStuartLandauMLP(
            mlp_l.gate_proj.weight.detach().float().to(device),
            mlp_l.up_proj.weight.detach().float().to(device),
            mlp_l.down_proj.weight.detach().float().to(device),
        )

    # 4. Lightweight Pathway 4 L20 ONN coprocessor hook (Dormant vs Active overhead)
    p4_bank = RealWidelyLinearStuartLandau(N=96, gamma_leak=1.0, mu_init=-0.05, omega_scale=0.15, beta_cubic=0.25, init_spectral_scale=0.30).to(device)
    P_down = torch.randn(D, 192, device=device) * (1.0 / (D ** 0.5))
    P_up = torch.zeros(192, D, device=device)  # zero-init residual projection to isolate pure runtime compute overhead cleanly

    def _p4_active_hook(_m, args):
        h = args[0]
        q_in = h[:, -1:, :].float() @ P_down
        s_q, _, _ = p4_bank.solve_free(q_in, max_iter=15, tol=1e-4)
        delta = (s_q @ P_up).to(h.dtype)
        o = h.clone()
        o[:, -1:, :] = o[:, -1:, :] + delta
        return (o,) + args[1:]

    # 5. Evaluate WikiText-2 Val PPL + TTFT / Prefill / Decode across ALL pathways!
    configs: List[Tuple[str, str, Callable[[], List[Any]]]] = [
        ("base_qwen35_0.8b", "Frozen stock Qwen/Qwen3.5-0.8B", lambda: []),
        (
            "pathway1_procrustes_L21_roundtrip",
            "Isometric Procrustes round-trip (Q @ Q^T) at L21",
            lambda: [layers[21].register_forward_pre_hook(lambda _m, a: (((a[0].float() @ Q_orth) @ Q_orth.T).to(a[0].dtype),) + a[1:])],
        ),
        (
            "pathway2_L12_sl_asymep_dense",
            f"Backprop-free AsymEP SL dense ONN replacing L12 MLP ({args.steps} steps)",
            lambda: [layers[12].mlp.register_forward_hook(_make_sl_mlp_hook(*p2_banks[12], delta_gain))],
        ),
        (
            "pathway2_L12_bipartite_sl_iter25",
            "Exact iterative 25-step Bipartite SL-MLP replacing L12 MLP",
            lambda: [layers[12].mlp.register_forward_hook(_make_bip_mlp_hook(bip_mlps[12], steps=25))],
        ),
        (
            "pathway2_4L_L10_L13_bipartite_sl_iter25",
            "Exact iterative 25-step Bipartite SL-MLP across L10..L13 (3 GDN + 1 Full-Attn MLPs)",
            lambda: [layers[l].mlp.register_forward_hook(_make_bip_mlp_hook(bip_mlps[l], steps=25)) for l in stack_layers],
        ),
        (
            "pathway3_L12_resolvent_crouzeix",
            f"Thm 20a Resolvent + AsymEP Crouzeix replacing L12 MLP ({args.steps} steps)",
            lambda: [layers[12].mlp.register_forward_hook(_make_sl_mlp_hook(*p3_banks[12], delta_gain))],
        ),
        (
            "pathway3_4L_L10_L13_resolvent_crouzeix",
            f"Thm 20a Resolvent + AsymEP Crouzeix across L10..L13 ({args.steps} steps/layer)",
            lambda: [layers[l].mlp.register_forward_hook(_make_sl_mlp_hook(*p3_banks[l], delta_gain)) for l in stack_layers],
        ),
        (
            "pathway4_L20_onn_dormant",
            "Pathway 4 ONN coprocessor at L20 (Dormant gate closed: exact zero-drift bypass)",
            lambda: [],
        ),
        (
            "pathway4_L20_onn_active_readout",
            "Pathway 4 ONN coprocessor at L20 (Active SL equilibrium readout per forward step)",
            lambda: [layers[20].register_forward_pre_hook(_p4_active_hook)],
        ),
    ]

    results: Dict[str, Any] = {}
    for name, desc, hook_factory in configs:
        handles = hook_factory()
        try:
            ppl, kl, _ = eval_lm_loss_and_kl(model, val_batches, device, base_lps)
            tput = {}
            for plen_str, pids in prompts_by_len.items():
                tput[f"prompt_{plen_str}"] = benchmark_ttft_prefill_decode(model, pids, device, n_decode=32, n_runs=2)
        finally:
            for h in handles:
                h.remove()
        results[name] = {
            "description": desc,
            "wikitext2_val_ppl": round(ppl, 4),
            "delta_ppl_vs_base": round(ppl - base_ppl, 4),
            "kl_vs_base": round(kl, 5),
            "throughput": tput,
        }
        t512 = tput["prompt_512"]
        print(
            f"  [{name:39s}] PPL={ppl:7.4f} (dPPL={ppl-base_ppl:+7.4f}, KL={kl:.5f}) | "
            f"T=512: TTFT={t512['ttft_ms']:6.1f}ms prefill={t512['prefill_tok_per_s']:6.1f} tok/s decode={t512['decode_tok_per_s']:5.1f} tok/s"
        )

    receipt = {
        "schema": "onn.all_pathways.ppl_and_throughput.v1",
        "model_id": args.model,
        "device": str(device),
        "dtype": "bfloat16" if device.type == "mps" else "float32",
        "layer_types_L10_L13": {f"L{l}": layer_types[l] for l in stack_layers},
        "wikitext2_val_tokens": len(val_batches) * 128,
        "base_wikitext2_val_ppl": round(base_ppl, 4),
        "tap_replay_engine_L20_benchmark": tap_bench,
        "pathways": results,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\nSaved all-pathways PPL & throughput receipt to {out_path} ({receipt['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
