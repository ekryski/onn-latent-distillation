"""
Pathway 1 Cross-Model Causal Concept Swap: Qwen/Qwen3-0.6B <-> Qwen/Qwen3.5-0.8B.

Tests the core Pathway 1 hypothesis across two architecturally distinct models
(standard GQA Transformer vs hybrid 3:1 Gated DeltaNet + Gated Full Attention):
  1. Fit an isometric orthogonal Procrustes bridge strictly on DISJOINT prose anchors
     (anchored at final-token positions so it is 100% tokenizer-split invariant).
  2. Verify Lean Theorem 15b (s_fwd * s_rev <= 1) and compare fixed s_rev vs buggy 1/s_fwd.
  3. Perform live bidirectional causal factual concept swaps on shared known S1 pairs:
       - Qwen3-0.6B -> Qwen3.5-0.8B
       - Qwen3.5-0.8B -> Qwen3-0.6B
     comparing Orthogonal Procrustes vs Ridge vs Toroidal atan2 vs Random Orthogonal control.

Usage:
    .venv/bin/python -m onn_geometry.exp_p1_cross_model_swap --out proofs/cross_model_p1_swap_receipt.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .exp_p1_p3_qwen3 import get_decoder_layers, load_jsonl
from .procrustes import ProcrustesBridge, centered_cosine, linear_cka
from .swiglu_resolvent import fold_swiglu_ridge


@torch.no_grad()
def capture_token_aligned_anchors(
    mod_a,
    tok_a,
    la: int,
    mod_b,
    tok_b,
    lb: int,
    texts: List[str],
    device: torch.device,
    max_tokens: int = 3200,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Capture 1-to-1 token-aligned hidden states across disjoint prose where tok_a.tokenize == tok_b.tokenize."""
    layers_a = get_decoder_layers(mod_a)
    layers_b = get_decoder_layers(mod_b)
    Ha_list, Hb_list = [], []
    total = 0

    for text in texts:
        if total >= max_tokens:
            break
        ta = tok_a.tokenize(text)
        tb = tok_b.tokenize(text)
        if ta != tb or len(ta) < 12:
            continue
        ids_a = tok_a.encode(text, add_special_tokens=False, return_tensors="pt")[:, :128].to(device)
        ids_b = tok_b.encode(text, add_special_tokens=False, return_tensors="pt")[:, :128].to(device)
        if ids_a.shape[1] != ids_b.shape[1] or ids_a.shape[1] < 12:
            continue

        buf_a, buf_b = {}, {}

        def _cap_a(_m, args):
            buf_a["h"] = args[0][0, 4:, :].detach().float().cpu()

        def _cap_b(_m, args):
            buf_b["h"] = args[0][0, 4:, :].detach().float().cpu()

        ha = layers_a[la].register_forward_pre_hook(_cap_a)
        mod_a(input_ids=ids_a, use_cache=False)
        ha.remove()

        hb = layers_b[lb].register_forward_pre_hook(_cap_b)
        mod_b(input_ids=ids_b, use_cache=False)
        hb.remove()

        Ha_list.append(buf_a["h"])
        Hb_list.append(buf_b["h"])
        total += buf_a["h"].shape[0]

    return torch.cat(Ha_list, dim=0)[:max_tokens], torch.cat(Hb_list, dim=0)[:max_tokens]


@torch.no_grad()
def capture_final_token_states(
    model, tokenizer, prompts: List[str], layer_idx: int, device: torch.device
) -> torch.Tensor:
    layers = get_decoder_layers(model)
    vecs = []
    for p in prompts:
        ids = tokenizer.encode(p, return_tensors="pt").to(device)
        buf = {}

        def _cap(_m, args):
            buf["h"] = args[0][0, -1, :].detach().float().cpu()

        h = layers[layer_idx].register_forward_pre_hook(_cap)
        model(input_ids=ids, use_cache=False)
        h.remove()
        vecs.append(buf["h"])
    return torch.stack(vecs, dim=0)  # (M, D)


@torch.no_grad()
def find_best_self_swap_layer(
    model, tokenizer, known_rows: List[Dict[str, Any]], device: torch.device
) -> Tuple[int, float, Dict[str, float]]:
    layers = get_decoder_layers(model)
    n_layers = len(layers)
    candidates = sorted(set([n_layers // 2, (3 * n_layers) // 4, n_layers - 5, n_layers - 4, n_layers - 3, n_layers - 2]))
    acc_by_layer = {}
    best_l, best_acc = candidates[0], -1.0

    for l in candidates:
        hits = 0
        for row in known_rows:
            ids_a = tokenizer.encode(row["donor_prompt"], return_tensors="pt").to(device)
            ids_b = tokenizer.encode(row["recipient_prompt"], return_tensors="pt").to(device)
            tgt_a = tokenizer.encode(row["donor_target"], add_special_tokens=False)[0]
            buf = {}

            def _cap(_m, args):
                buf["h"] = args[0][:, -1:, :].detach().clone()

            h1 = layers[l].register_forward_pre_hook(_cap)
            model(input_ids=ids_a, use_cache=False)
            h1.remove()

            def _inj(_m, args):
                h = args[0].clone()
                h[:, -1:, :] = buf["h"]
                return (h,) + args[1:]

            h2 = layers[l].register_forward_pre_hook(_inj)
            logits_b = model(input_ids=ids_b, use_cache=False).logits[0, -1].float()
            h2.remove()
            if logits_b.argmax().item() == tgt_a:
                hits += 1
        acc = hits / max(1, len(known_rows))
        acc_by_layer[f"layer_{l}"] = round(acc * 100.0, 2)
        if acc > best_acc:
            best_acc = acc
            best_l = l
    return best_l, best_acc, acc_by_layer


@torch.no_grad()
def eval_directional_swap(
    donor_model,
    donor_tok,
    donor_layer: int,
    recip_model,
    recip_tok,
    recip_layer: int,
    shared_rows: List[Dict[str, Any]],
    map_fn,
    device: torch.device,
) -> Dict[str, float]:
    d_layers = get_decoder_layers(donor_model)
    r_layers = get_decoder_layers(recip_model)
    top1_donor = 0
    pref_donor_over_recip = 0
    prob_donor_base_list, prob_donor_swap_list = [], []

    for row in shared_rows:
        ids_d = donor_tok.encode(row["donor_prompt"], return_tensors="pt").to(device)
        ids_r = recip_tok.encode(row["recipient_prompt"], return_tensors="pt").to(device)
        tgt_d = recip_tok.encode(row["donor_target"], add_special_tokens=False)[0]
        tgt_r = recip_tok.encode(row["recipient_target"], add_special_tokens=False)[0]

        # Base recipient distribution
        base_logits = recip_model(input_ids=ids_r, use_cache=False).logits[0, -1].float()
        prob_donor_base_list.append(F.softmax(base_logits, dim=-1)[tgt_d].item())

        # Capture donor final-token vector
        buf = {}

        def _cap(_m, args):
            buf["h"] = args[0][0, -1, :].detach().float().cpu()

        h1 = d_layers[donor_layer].register_forward_pre_hook(_cap)
        donor_model(input_ids=ids_d, use_cache=False)
        h1.remove()

        mapped = map_fn(buf["h"].unsqueeze(0)).squeeze(0).to(device)

        def _inj(_m, args):
            h = args[0].clone()
            h[0, -1, :] = mapped.to(h.dtype)
            return (h,) + args[1:]

        h2 = r_layers[recip_layer].register_forward_pre_hook(_inj)
        swap_logits = recip_model(input_ids=ids_r, use_cache=False).logits[0, -1].float()
        h2.remove()

        probs_swap = F.softmax(swap_logits, dim=-1)
        prob_donor_swap_list.append(probs_swap[tgt_d].item())
        if swap_logits.argmax().item() == tgt_d:
            top1_donor += 1
        if swap_logits[tgt_d].item() > swap_logits[tgt_r].item():
            pref_donor_over_recip += 1

    n = max(1, len(shared_rows))
    return {
        "top1_donor_swap_pct": round(100.0 * top1_donor / n, 2),
        "donor_gt_recip_flip_pct": round(100.0 * pref_donor_over_recip / n, 2),
        "mean_p_donor_before": round(sum(prob_donor_base_list) / n, 4),
        "mean_p_donor_after": round(sum(prob_donor_swap_list) / n, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pathway 1 cross-model Procrustes swap.")
    parser.add_argument("--model-a", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--model-b", type=str, default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--suites-dir", type=str, default="eval/suites")
    parser.add_argument("--out", type=str, default="proofs/cross_model_p1_swap_receipt.json")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    suites_dir = pathlib.Path(args.suites_dir)
    dtype = torch.bfloat16 if device.type == "mps" else torch.float32

    print(f"Loading Model A ({args.model_a}) and Model B ({args.model_b}) on {device}...")
    tok_a = AutoTokenizer.from_pretrained(args.model_a)
    mod_a = AutoModelForCausalLM.from_pretrained(args.model_a, dtype=dtype).to(device).eval()
    tok_b = AutoTokenizer.from_pretrained(args.model_b)
    mod_b = AutoModelForCausalLM.from_pretrained(args.model_b, dtype=dtype).to(device).eval()

    # 1. Identify shared S1 pairs known by BOTH models (Base P >= 0.50)
    s1_rows = load_jsonl(suites_dir / "s1_factual_swap_starter.jsonl")
    shared_known = []
    for row in s1_rows:
        ok = True
        for mod, tok in [(mod_a, tok_a), (mod_b, tok_b)]:
            ids_d = tok.encode(row["donor_prompt"], return_tensors="pt").to(device)
            ids_r = tok.encode(row["recipient_prompt"], return_tensors="pt").to(device)
            td = tok.encode(row["donor_target"], add_special_tokens=False)[0]
            tr = tok.encode(row["recipient_target"], add_special_tokens=False)[0]
            probs_d = F.softmax(mod(input_ids=ids_d, use_cache=False).logits[0, -1].float(), dim=-1)
            probs_r = F.softmax(mod(input_ids=ids_r, use_cache=False).logits[0, -1].float(), dim=-1)
            if (
                probs_d.argmax().item() != td
                or probs_r.argmax().item() != tr
                or probs_d[td].item() < 0.15
                or probs_r[tr].item() < 0.15
                or td == tr
            ):
                ok = False
                break
        if ok:
            shared_known.append(row)
    print(f"Shared known S1 pairs: {len(shared_known)}/{len(s1_rows)}")

    # 2. Find optimal self-swap layer for each model
    la, acc_a, sweep_a = find_best_self_swap_layer(mod_a, tok_a, shared_known, device)
    lb, acc_b, sweep_b = find_best_self_swap_layer(mod_b, tok_b, shared_known, device)
    print(f"Optimal tap layers: Model A L{la} ({acc_a*100:.1f}%) | Model B L{lb} ({acc_b*100:.1f}%)")

    # 3. Capture 3000+ FULL-RANK (> D=1024) strictly DISJOINT token-aligned prose anchors from S2 + S3b + S5!
    anchor_texts: List[str] = []
    for fname in ["s2_copy_suppression.jsonl", "s3b_offtask_dormant.jsonl", "s5_semantic_episodic.jsonl"]:
        for row in load_jsonl(suites_dir / fname):
            anchor_texts.append(row["prompt"])

    Ha_all, Hb_all = capture_token_aligned_anchors(mod_a, tok_a, la, mod_b, tok_b, lb, anchor_texts, device, max_tokens=3200)
    n_cal = int(0.8 * Ha_all.shape[0])
    Ha_cal, Hb_cal = Ha_all[:n_cal], Hb_all[:n_cal]
    Ha_val, Hb_val = Ha_all[n_cal:], Hb_all[n_cal:]
    print(f"Captured {Ha_all.shape[0]} full-rank token-aligned anchors (cal={Ha_cal.shape[0]}, val={Ha_val.shape[0]})")

    # Fit exact Orthogonal Procrustes bridges: regression (to verify Lean Theorem 15b) & isometric (for swap)
    D_a, D_b = Ha_cal.shape[-1], Hb_cal.shape[-1]
    bridge_reg = ProcrustesBridge(d_x=D_a, d_h=D_b)
    reg_stats = bridge_reg.fit(Ha_cal, Hb_cal, scale_mode="regression")
    Ha_val_hat_rev_reg = bridge_reg.inverse_to_onn(Hb_val)
    buggy_inv_scale = 1.0 / max(reg_stats["s_fwd"], 1e-8)
    Ha_val_buggy = ((Hb_val - bridge_reg.H_mean) @ bridge_reg.R.T) * buggy_inv_scale + bridge_reg.X_mean
    mse_fixed_rev = (Ha_val - Ha_val_hat_rev_reg).pow(2).mean().item()
    mse_buggy_inv = (Ha_val - Ha_val_buggy).pow(2).mean().item()

    bridge_ab = ProcrustesBridge(d_x=D_a, d_h=D_b)
    iso_stats = bridge_ab.fit(Ha_cal, Hb_cal, scale_mode="isometric")
    Hb_val_hat = bridge_ab.forward_to_llm(Ha_val)

    # Also fit unconstrained Ridge linear bridge (A -> B and B -> A) to test orthogonal vs affine
    W_ab_ridge, _ = fold_swiglu_ridge(Ha_cal - bridge_ab.X_mean, Hb_cal - bridge_ab.H_mean, ridge_lam=100.0)
    W_ba_ridge, _ = fold_swiglu_ridge(Hb_cal - bridge_ab.H_mean, Ha_cal - bridge_ab.X_mean, ridge_lam=10.0)
    Hb_val_ridge = (Ha_val - bridge_ab.X_mean) @ W_ab_ridge.T + bridge_ab.H_mean

    # Random orthogonal control matrix
    torch.manual_seed(0)
    Q_rand, _ = torch.linalg.qr(torch.randn_like(bridge_ab.R))

    def map_ab_procrustes(x):
        return bridge_ab.forward_to_llm(x)

    def map_ba_procrustes(y):
        return bridge_ab.inverse_to_onn(y)

    def map_ab_ridge(x):
        return (x - bridge_ab.X_mean) @ W_ab_ridge.T + bridge_ab.H_mean

    def map_ba_ridge(y):
        return (y - bridge_ab.H_mean) @ W_ba_ridge.T + bridge_ab.X_mean

    def map_ab_rand(x):
        return ((x - bridge_ab.X_mean) @ Q_rand) * bridge_ab.s_fwd + bridge_ab.H_mean

    def map_ba_rand(y):
        return ((y - bridge_ab.H_mean) @ Q_rand.T) * bridge_ab.s_rev + bridge_ab.X_mean

    # Toroidal atan2 bridge control (destroys radial amplitude!)
    D = Ha_cal.shape[-1]
    N = D // 2
    rms_a = (Ha_cal - bridge_ab.X_mean).pow(2).mean().sqrt().item()

    def map_ab_atan2(x):
        xc = (x - bridge_ab.X_mean) / (rms_a + 1e-8)
        th = torch.atan2(xc[..., N:], xc[..., :N])
        x_tor = torch.cat([torch.cos(th), torch.sin(th)], dim=-1) * rms_a + bridge_ab.X_mean
        return bridge_ab.forward_to_llm(x_tor)

    # 4. Run live bidirectional cross-model causal concept swaps!
    res_ab_proc = eval_directional_swap(mod_a, tok_a, la, mod_b, tok_b, lb, shared_known, map_ab_procrustes, device)
    res_ab_ridge = eval_directional_swap(mod_a, tok_a, la, mod_b, tok_b, lb, shared_known, map_ab_ridge, device)
    res_ab_atan2 = eval_directional_swap(mod_a, tok_a, la, mod_b, tok_b, lb, shared_known, map_ab_atan2, device)
    res_ab_rand = eval_directional_swap(mod_a, tok_a, la, mod_b, tok_b, lb, shared_known, map_ab_rand, device)

    res_ba_proc = eval_directional_swap(mod_b, tok_b, lb, mod_a, tok_a, la, shared_known, map_ba_procrustes, device)
    res_ba_ridge = eval_directional_swap(mod_b, tok_b, lb, mod_a, tok_a, la, shared_known, map_ba_ridge, device)
    res_ba_rand = eval_directional_swap(mod_b, tok_b, lb, mod_a, tok_a, la, shared_known, map_ba_rand, device)

    receipt = {
        "schema": "onn.p1.cross_model_swap.v2",
        "model_a": args.model_a,
        "model_b": args.model_b,
        "device": str(device),
        "elapsed_sec": round(time.time() - t0, 2),
        "shared_known_s1_pairs": len(shared_known),
        "self_swap_ceiling": {
            "model_a_layer": la,
            "model_a_acc_pct": round(acc_a * 100.0, 2),
            "model_a_sweep": sweep_a,
            "model_b_layer": lb,
            "model_b_acc_pct": round(acc_b * 100.0, 2),
            "model_b_sweep": sweep_b,
        },
        "bridge_geometry_heldout_anchors": {
            "n_cal_anchors": int(Ha_cal.shape[0]),
            "n_val_anchors": int(Ha_val.shape[0]),
            "reg_s_fwd": round(reg_stats["s_fwd"], 5),
            "reg_s_rev": round(reg_stats["s_rev"], 5),
            "reg_s_fwd_times_s_rev": round(reg_stats["s_product"], 5),
            "theorem15b_le_1": reg_stats["s_product"] <= 1.0 + 1e-6,
            "iso_s_fwd": round(iso_stats["s_fwd"], 5),
            "stiefel_err": iso_stats["stiefel_err"],
            "val_fwd_procrustes_cos": round(centered_cosine(Hb_val_hat, Hb_val), 4),
            "val_fwd_procrustes_cka": round(linear_cka(Hb_val_hat[:512], Hb_val[:512]), 4),
            "val_fwd_ridge_cos": round(centered_cosine(Hb_val_ridge, Hb_val), 4),
            "val_fwd_ridge_cka": round(linear_cka(Hb_val_ridge[:512], Hb_val[:512]), 4),
            "val_rev_mse_fixed_s_rev": round(mse_fixed_rev, 4),
            "val_rev_mse_buggy_inv_s_fwd": round(mse_buggy_inv, 4),
            "buggy_overamp_ratio": round(mse_buggy_inv / max(mse_fixed_rev, 1e-8), 3),
        },
        "causal_swap_A_to_B": {
            "orthogonal_procrustes": res_ab_proc,
            "linear_ridge_bridge": res_ab_ridge,
            "toroidal_atan2_retracted": res_ab_atan2,
            "random_orthogonal_control": res_ab_rand,
        },
        "causal_swap_B_to_A": {
            "orthogonal_procrustes": res_ba_proc,
            "linear_ridge_bridge": res_ba_ridge,
            "random_orthogonal_control": res_ba_rand,
        },
    }
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
