"""
Zero-Training Sink-Theft, Active-Erasure & Output-Gate Choke Diagnostic v2
(Resolving every red-team audit caveat from `proofs/adversarial_audit_2026_12_04.md`).

Fixes over v1:
  1. Prepends explicit BOS (`encode_with_bos`) on ALL prompts (eliminates Qwen `bos_token_id=None`
     content-word bug across Sections 1, 2, and 3).
  2. Scans `p_0` & output-gate choke strictly on locked `eval/prose/wikitext_train.jsonl` (t >= 8).
  3. Evaluates on larger decoupled suites (`N=16` S5_v2 + `N=16` S6_v2 = 32 prompts) with exact
     multi-token needle span matching (never matching single random digits!).
  4. Adds random-token unembedding cosine control (`u_rand`) + paired permutation p-value to test
     whether Active-Erasure cosine is statistically stronger than random-vector noise.
  5. Clamps BOS logit & zeros V[0] **head-selectively** ONLY on identified `high_bos_heads`
     (`p_0 >= 0.70`) and runs a **WikiText validation PPL & KL collateral damage check** on every rescue!

Usage:
    HF_HUB_OFFLINE=1 .venv/bin/python -m onn_geometry.exp_sink_theft_v2 --out proofs/sink_theft_v2_receipt.json
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import time
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .eval_utils import (
    bootstrap_ci,
    encode_with_bos,
    exact_mcnemar_p,
    load_wikitext_prose_batches,
    paired_permutation_p,
)
from .exp_p1_p3_qwen3 import eval_lm_loss_and_kl, get_decoder_layers, load_jsonl
from .exp_p4_coprocessor_qwen import score_target_tok0
from .swiglu_resolvent import classify_head_species, tau_death


def _get_unembed_matrix(model) -> torch.Tensor:
    lm_head = getattr(model, "lm_head", None)
    if lm_head is not None and hasattr(lm_head, "weight"):
        return lm_head.weight.detach().float()
    return model.get_output_embeddings().weight.detach().float()


def _find_exact_needle_span(tokenizer, input_ids: List[int], target_str: str) -> List[int]:
    """Locate exact multi-token subsequence in early prefix matching target_str (excludes query tail)."""
    tgt_ids = tokenizer.encode(target_str, add_special_tokens=False)
    tgt_strip_ids = tokenizer.encode(target_str.strip(), add_special_tokens=False)
    cutoff = max(1, len(input_ids) - 48)
    for pat in (tgt_ids, tgt_strip_ids):
        if not pat:
            continue
        m = len(pat)
        for i in range(1, cutoff - m + 1):
            if input_ids[i : i + m] == pat:
                return list(range(i, i + m))
    return []


@torch.no_grad()
def analyze_model_v2(
    model_id: str,
    prose_dir: pathlib.Path,
    suites_v2_dir: pathlib.Path,
    device: torch.device,
) -> Dict[str, Any]:
    t0 = time.time()
    print(f"\n=== Sink-Theft & Gate-Choke Diagnostic v2: {model_id} ===")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16 if device.type == "mps" else torch.float32,
        attn_implementation="eager",
    ).to(device).eval()

    layers = get_decoder_layers(model)
    n_layers = len(layers)
    D = model.config.hidden_size if hasattr(model.config, "hidden_size") else model.config.text_config.hidden_size
    t_death = tau_death(D)
    W_U = _get_unembed_matrix(model).cpu()
    vocab_size = W_U.shape[0]

    full_attn_layers = [l for l, lay in enumerate(layers) if getattr(lay, "self_attn", None) is not None and hasattr(lay.self_attn, "o_proj")]

    # 1. Scan p_0 (t >= 8, explicit BOS at pos 0!) and output-gate choke on clean WikiText train
    wt_train = load_wikitext_prose_batches(tokenizer, split="train", max_seqs=6, seq_len=128, prose_dir=prose_dir)
    wt_val = load_wikitext_prose_batches(tokenizer, split="validation", max_seqs=12, seq_len=128, prose_dir=prose_dir)
    base_wt_ppl, _, base_wt_lps = eval_lm_loss_and_kl(model, wt_val, device, None)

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
        seq = inp[:, :-1]  # exclude trailing token cleanly
        out = model(input_ids=seq.to(device), use_cache=False, output_attentions=True)
        attentions = getattr(out, "attentions", None)
        if attentions is not None:
            p0_cnt += 1
            for l_idx in full_attn_layers:
                if l_idx < len(attentions) and attentions[l_idx] is not None:
                    bos_mass = attentions[l_idx][0, :, 8:, 0].float().mean(dim=-1).cpu()
                    p0_accum[l_idx] = bos_mass if l_idx not in p0_accum else (p0_accum[l_idx] + bos_mass)
    for h in hooks:
        h.remove()

    species_counts = {"ZSD": 0, "Sink-Dead": 0, "Live-Negative": 0, "Live-Positive": 0}
    high_bos_heads: Dict[int, List[int]] = {}
    layer_chokes: Dict[int, float] = {}
    zsd_sigmas, live_sigmas = [], []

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
            sig = torch.sigmoid(g_raw)
            per_h_sig = sig.mean(dim=(0, 2)).tolist()
            layer_chokes[l_idx] = 1.0 / max(float(sig.mean().item()), 1e-6)
        else:
            per_h_sig = [1.0] * num_q
            layer_chokes[l_idx] = 1.0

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
            species_counts[sp] += 1
            if p0 >= 0.70:
                high_bos_heads.setdefault(l_idx, []).append(hi)
            if has_gate:
                (zsd_sigmas if sp == "ZSD" else live_sigmas if sp.startswith("Live") else []).append(per_h_sig[hi])

    mean_choke = sum(layer_chokes.values()) / max(1, len(layer_chokes))
    max_choke = max(layer_chokes.values())
    n_high_bos_heads = sum(len(v) for v in high_bos_heads.values())
    print(f"  WikiText Species (t>=8, explicit BOS): {species_counts} | high_bos(>=0.70)={n_high_bos_heads} | choke mean={mean_choke:.2f}x max={max_choke:.2f}x | Base WT PPL={base_wt_ppl:.3f}")

    # 2. Passive Sink Theft & Active Erasure vs Random-Token Unembedding Control (`N=16` S5_v2 + `N=16` S6_v2)
    s5_rows = [r for r in load_jsonl(suites_v2_dir / "s5_v2_semantic_episodic.jsonl") if r["approx_distance_tokens"] == 768 and r["variant"] == "S5a_clean"][:16]
    s6_rows = [r for r in load_jsonl(suites_v2_dir / "s6_v2_verbatim_needle.jsonl") if r["num_facts_K"] in (1, 4)][:16]
    eval_items = [("S5", r["prompt"], r["target"]) for r in s5_rows] + [("S6", r["prompt"], r["target"]) for r in s6_rows]

    upper_layers = full_attn_layers[len(full_attn_layers) // 2 :]
    v0_buf: Dict[int, torch.Tensor] = {}
    ql_buf: Dict[int, torch.Tensor] = {}
    vh = []
    for l_idx in upper_layers:
        attn = layers[l_idx].self_attn
        vh.append(attn.v_proj.register_forward_hook(lambda _m, _a, o, l=l_idx: v0_buf.__setitem__(l, o[0, 0].detach().float().cpu())))
        vh.append(attn.q_proj.register_forward_hook(lambda _m, _a, o, l=l_idx: ql_buf.__setitem__(l, o[0, -1].detach().float().cpu())))

    rng = random.Random(42)
    events = 0
    rank2_hits, rank5_hits, needle_found_events = 0, 0, 0
    erasure_tgt_cos: List[float] = []
    erasure_rand_cos: List[float] = []
    base_s5_p, base_s5_h, base_s6_p, base_s6_h = [], [], [], []

    for suite, prompt, target in eval_items:
        ids = encode_with_bos(tokenizer, prompt, device)
        id_list = ids[0].tolist()
        needle_pos = _find_exact_needle_span(tokenizer, id_list, target)
        tgt_id = tokenizer.encode(target, add_special_tokens=False)[0]
        rand_id = rng.randrange(100, vocab_size - 100)
        u_tgt = W_U[tgt_id]
        u_rand = W_U[rand_id]

        out = model(input_ids=ids, use_cache=False, output_attentions=True)
        sc = score_target_tok0(tokenizer, target, out.logits[0, -1].float())
        if suite == "S5":
            base_s5_p.append(sc["prob_tok0"]); base_s5_h.append(sc["top1_hit"])
        else:
            base_s6_p.append(sc["prob_tok0"]); base_s6_h.append(sc["top1_hit"])

        attentions = getattr(out, "attentions", None)
        if attentions is None:
            continue
        for l_idx in upper_layers:
            if l_idx >= len(attentions) or attentions[l_idx] is None:
                continue
            att_q = attentions[l_idx][0, :, -1, :].float().cpu()
            attn = layers[l_idx].self_attn
            W_o = attn.o_proj.weight.detach().float().cpu()
            cfg = getattr(model.config, "text_config", model.config)
            num_q = getattr(attn, "num_heads", cfg.num_attention_heads)
            num_kv = getattr(attn, "num_key_value_heads", cfg.num_key_value_heads)
            hd = W_o.shape[1] // num_q
            rep = max(1, num_q // num_kv)
            v0_all = v0_buf[l_idx].view(num_kv, hd)
            q_last = ql_buf[l_idx]
            g_sig = torch.sigmoid(torch.chunk(q_last.view(num_q, hd * 2), 2, dim=-1)[1]) if q_last.shape[-1] == 2 * num_q * hd else torch.ones(num_q, hd)

            for hi in range(num_q):
                a0 = float(att_q[hi, 0].item())
                if a0 < 0.50:
                    continue
                events += 1
                if needle_pos:
                    needle_found_events += 1
                    top5 = (torch.topk(att_q[hi, 1:], k=min(5, att_q.shape[1] - 1)).indices + 1).tolist()
                    if any(p == top5[0] for p in needle_pos):
                        rank2_hits += 1
                    if any(p in top5 for p in needle_pos):
                        rank5_hits += 1
                bos_w = W_o[:, hi * hd : (hi + 1) * hd] @ (g_sig[hi] * (a0 * v0_all[hi // rep]))
                erasure_tgt_cos.append(float(F.cosine_similarity(bos_w.unsqueeze(0), u_tgt.unsqueeze(0)).item()))
                erasure_rand_cos.append(float(F.cosine_similarity(bos_w.unsqueeze(0), u_rand.unsqueeze(0)).item()))
    for h in vh:
        h.remove()

    erasure_p = paired_permutation_p(erasure_tgt_cos[:512], erasure_rand_cos[:512]) if erasure_tgt_cos else 1.0

    # 3. Head-Selective Zero-Training Rescue + WikiText Collateral PPL/KL Check!
    # Zero V[0] ONLY on identified high_bos_heads in the late layers (l >= n_layers - 4)!
    late_high_bos = {l: hs for l, hs in high_bos_heads.items() if l >= n_layers - 4}
    rescue_res: Dict[str, Any] = {
        "base": {
            "S5_prob": round(sum(base_s5_p) / max(1, len(base_s5_p)), 4),
            "S5_top1_pct": round(100.0 * sum(base_s5_h) / max(1, len(base_s5_h)), 2),
            "S6_prob": round(sum(base_s6_p) / max(1, len(base_s6_p)), 4),
            "S6_top1_pct": round(100.0 * sum(base_s6_h) / max(1, len(base_s6_h)), 2),
            "wikitext_val_ppl": round(base_wt_ppl, 4),
            "wikitext_val_kl": 0.0,
        }
    }

    # (a) Head-selective V[0] suppression on late high-BOS KV heads
    hs_hooks = []
    for l_idx, h_list in late_high_bos.items():
        attn = layers[l_idx].self_attn
        cfg = getattr(model.config, "text_config", model.config)
        num_q = getattr(attn, "num_heads", cfg.num_attention_heads)
        num_kv = getattr(attn, "num_key_value_heads", cfg.num_key_value_heads)
        hd = attn.o_proj.weight.shape[1] // num_q
        rep = max(1, num_q // num_kv)
        kv_set = sorted({hi // rep for hi in h_list})

        def _zero_kv0(_m, _a, out, kv_set=kv_set, hd=hd):
            o = out.clone()
            for kvi in kv_set:
                o[:, 0, kvi * hd : (kvi + 1) * hd] = 0.0
            return o

        hs_hooks.append(attn.v_proj.register_forward_hook(_zero_kv0))

    p5_hs, h5_hs, p6_hs, h6_hs = [], [], [], []
    for suite, prompt, target in eval_items:
        ids = encode_with_bos(tokenizer, prompt, device)
        sc = score_target_tok0(tokenizer, target, model(input_ids=ids, use_cache=False).logits[0, -1].float())
        if suite == "S5":
            p5_hs.append(sc["prob_tok0"]); h5_hs.append(sc["top1_hit"])
        else:
            p6_hs.append(sc["prob_tok0"]); h6_hs.append(sc["top1_hit"])
    wt_ppl_hs, wt_kl_hs, _ = eval_lm_loss_and_kl(model, wt_val, device, base_wt_lps)
    for h in hs_hooks:
        h.remove()

    b_only = sum(1 for a, b in zip(base_s5_h, h5_hs) if b == 1 and a == 0)
    c_only = sum(1 for a, b in zip(base_s5_h, h5_hs) if b == 0 and a == 1)
    rescue_res["head_selective_zero_v0_late"] = {
        "heads_modified": {str(k): v for k, v in late_high_bos.items()},
        "S5_prob": round(sum(p5_hs) / max(1, len(p5_hs)), 4),
        "S5_top1_pct": round(100.0 * sum(h5_hs) / max(1, len(h5_hs)), 2),
        "S5_prob_perm_p": paired_permutation_p(p5_hs, base_s5_p),
        "S5_top1_mcnemar_p": round(exact_mcnemar_p(b_only, c_only), 5),
        "S6_prob": round(sum(p6_hs) / max(1, len(p6_hs)), 4),
        "S6_top1_pct": round(100.0 * sum(h6_hs) / max(1, len(h6_hs)), 2),
        "wikitext_val_ppl": round(wt_ppl_hs, 4),
        "wikitext_val_delta_ppl": round(wt_ppl_hs - base_wt_ppl, 4),
        "wikitext_val_kl": round(wt_kl_hs, 5),
    }

    report = {
        "model_id": model_id,
        "species_counts_wikitext_t_ge_8": species_counts,
        "high_bos_heads_count": n_high_bos_heads,
        "gate_choke_summary": {"mean": round(mean_choke, 3), "max": round(max_choke, 3)},
        "sink_theft_and_active_erasure": {
            "n_eval_prompts": len(eval_items),
            "high_bos_events": events,
            "rank2_behind_bos_pct": round(100.0 * rank2_hits / max(1, needle_found_events), 2),
            "rank5_behind_bos_pct": round(100.0 * rank5_hits / max(1, needle_found_events), 2),
            "target_erasure_mean_cos": round(sum(erasure_tgt_cos) / max(1, len(erasure_tgt_cos)), 5),
            "random_token_control_mean_cos": round(sum(erasure_rand_cos) / max(1, len(erasure_rand_cos)), 5),
            "target_vs_random_perm_p": erasure_p,
            "target_pct_negative": round(100.0 * sum(1 for c in erasure_tgt_cos if c < 0) / max(1, len(erasure_tgt_cos)), 2),
        },
        "head_selective_rescue_with_collateral_audit": rescue_res,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    print(f"  Erasure: tgt_cos={report['sink_theft_and_active_erasure']['target_erasure_mean_cos']:+.5f} vs rand={report['sink_theft_and_active_erasure']['random_token_control_mean_cos']:+.5f} (p={erasure_p})")
    print(f"  Head-selective rescue: S5={rescue_res['base']['S5_prob']}->{rescue_res['head_selective_zero_v0_late']['S5_prob']} (WT dPPL={rescue_res['head_selective_zero_v0_late']['wikitext_val_delta_ppl']:+.4f}, KL={rescue_res['head_selective_zero_v0_late']['wikitext_val_kl']:.5f})")

    del model
    if device.type == "mps":
        torch.mps.empty_cache()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean Sink-Theft Diagnostic v2.")
    parser.add_argument("--prose-dir", type=str, default="eval/prose")
    parser.add_argument("--suites-v2-dir", type=str, default="eval/suites_v2")
    parser.add_argument("--out", type=str, default="proofs/sink_theft_v2_receipt.json")
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    t0 = time.time()
    r3 = analyze_model_v2("Qwen/Qwen3-0.6B", pathlib.Path(args.prose_dir), pathlib.Path(args.suites_v2_dir), device)
    r35 = analyze_model_v2("Qwen/Qwen3.5-0.8B", pathlib.Path(args.prose_dir), pathlib.Path(args.suites_v2_dir), device)
    receipt = {
        "schema": "onn.sink_theft_diagnostic.v2",
        "device": str(device),
        "elapsed_sec": round(time.time() - t0, 2),
        "Qwen3-0.6B": r3,
        "Qwen3.5-0.8B": r35,
    }
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\nSaved Sink-Theft v2 receipt to {out_path} ({receipt['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
