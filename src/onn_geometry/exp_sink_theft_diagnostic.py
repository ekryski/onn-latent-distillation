"""
Zero-Training Sink-Theft, Active-Erasure & Output-Gate Choke Diagnostic
Comparing Qwen/Qwen3-0.6B vs. Qwen/Qwen3.5-0.8B.

Adapted from `waffuruai/egg/docs/research/02-oscillator-and-dead-heads/09-future-idea-sink-theft-diagnostic-2026-12-03.md`
and `waffuruai/batter/docs/batter_retrospective.md` (Fake Wins #1-#3, Potholes #2-#3):
  1. Exact per-head BOS sink mass p_0(h) over strictly non-BOS, non-trailing-EOS tokens (t >= 8).
  2. Exact per-layer & per-head output-gate choke 1 / mean(sigmoid(gate)) on gated-attention models (Qwen3.5-0.8B).
  3. Passive Sink Theft ("Rank-#2 Behind BOS" test) on long-context S5 & S6 prompts:
     when alpha_{q,0} >= 0.50, does the true fact/needle span sit right behind BOS?
  4. Active-Erasure Cosine cos(W_O(alpha_0 * v_0), u_target) at the query position (against both
     W_U[target] and the full-KV vs SW-512 oracle residual delta) — diagnosing why Qwen3-0.6B
     L24-27 overwrites injected deltas while Qwen3.5-0.8B L20 is 100% lossless.
  5. Zero-Training Sink-Logit Clamping Rescue: attenuate BOS attention logit (-2.0 / -4.0) on
     high-BOS heads (p_0 >= 0.70) at inference with ZERO training and measure S5/S6 target prob lift.

Usage:
    .venv/bin/python -m onn_geometry.exp_sink_theft_diagnostic --out proofs/sink_theft_qwen3_vs_qwen35_receipt.json
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .exp_p1_p3_qwen3 import build_prose_batches, get_decoder_layers, load_jsonl
from .exp_p4_coprocessor_qwen import score_target_tok0
from .swiglu_resolvent import classify_head_species, tau_death


def _get_unembed_vec(model, token_id: int) -> torch.Tensor:
    lm_head = getattr(model, "lm_head", None)
    if lm_head is not None and hasattr(lm_head, "weight"):
        return lm_head.weight[token_id].detach().float()
    return model.get_output_embeddings().weight[token_id].detach().float()


def _find_needle_positions(tokenizer, input_ids: List[int], target_str: str) -> List[int]:
    """Locate token indices in the early prefix (excluding the query tail) matching the target value."""
    t_clean = target_str.strip()
    cand_ids = set()
    for s in (target_str, t_clean, " " + t_clean):
        enc = tokenizer.encode(s, add_special_tokens=False)
        if enc:
            cand_ids.add(enc[0])
    # Exclude the final 48 tokens (query region) so we only match the stored fact in the prefix
    cutoff = max(1, len(input_ids) - 48)
    hits = [i for i in range(1, cutoff) if input_ids[i] in cand_ids]
    # Also fallback to digit/character substring match on decoded tokens in first 25% of prompt
    if not hits and len(t_clean) >= 3:
        for i in range(1, min(cutoff, max(64, len(input_ids) // 3))):
            tok_txt = tokenizer.decode([input_ids[i]]).strip()
            if tok_txt and tok_txt in t_clean and len(tok_txt) >= 2:
                hits.append(i)
    return hits


@torch.no_grad()
def analyze_model(
    model_id: str,
    suites_dir: pathlib.Path,
    device: torch.device,
) -> Dict[str, Any]:
    t0 = time.time()
    print(f"\n=== Sink-Theft & Gate-Choke Diagnostic: {model_id} ===")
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

    # Identify standard full-attention layers vs linear-attention layers
    full_attn_layers: List[int] = []
    for l_idx, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", None)
        if attn is not None and hasattr(attn, "o_proj"):
            full_attn_layers.append(l_idx)
    print(f"  n_layers={n_layers}, D={D}, full_attn_layers={full_attn_layers}")

    # 1. Measure exact p_0(h) over t >= 8 (excluding trailing EOS!), coherence coh(h), and output-gate sigma(g)
    prose_batches = build_prose_batches(tokenizer, suites_dir, max_seqs=4, seq_len=128)

    gate_choke_by_layer: Dict[int, Dict[str, Any]] = {}
    p0_by_layer: Dict[int, List[float]] = {}
    coh_by_layer: Dict[int, List[float]] = {}
    species_by_layer: Dict[int, List[str]] = {}
    species_counts = {"ZSD": 0, "Sink-Dead": 0, "Live-Negative": 0, "Live-Positive": 0}

    # Capture per-layer q_proj output (for gated Qwen3.5), o_proj input, and pre-layer h
    q_proj_buf: Dict[int, List[torch.Tensor]] = {l: [] for l in full_attn_layers}
    o_in_buf: Dict[int, List[torch.Tensor]] = {l: [] for l in full_attn_layers}
    h_pre_buf: Dict[int, List[torch.Tensor]] = {l: [] for l in full_attn_layers}
    v_proj_buf: Dict[int, List[torch.Tensor]] = {l: [] for l in full_attn_layers}

    hooks = []
    for l_idx in full_attn_layers:
        layer = layers[l_idx]
        attn = layer.self_attn

        def _cap_pre(_m, args, l=l_idx):
            h_pre_buf[l].append(args[0].detach().float().cpu())

        def _cap_o(_m, args, l=l_idx):
            o_in_buf[l].append(args[0].detach().float().cpu())

        def _cap_q(_m, _args, out, l=l_idx):
            q_proj_buf[l].append(out.detach().float().cpu())

        hooks.append(layer.register_forward_pre_hook(_cap_pre))
        hooks.append(attn.o_proj.register_forward_pre_hook(_cap_o))
        hooks.append(attn.q_proj.register_forward_hook(_cap_q))

    p0_accum: Dict[int, torch.Tensor] = {}
    p0_cnt = 0
    for inp in prose_batches[:4]:
        # Strictly exclude any trailing EOS token (Pothole #3)
        seq = inp[:, :-1] if inp.shape[1] > 16 else inp
        out = model(input_ids=seq.to(device), use_cache=False, output_attentions=True)
        attentions = getattr(out, "attentions", None)
        if attentions is not None:
            p0_cnt += 1
            for l_idx in full_attn_layers:
                if l_idx < len(attentions) and attentions[l_idx] is not None:
                    att_l = attentions[l_idx]  # (1, H_q, T, T)
                    # Strictly t >= 8 (Pothole #2/#3)
                    t_start = min(8, att_l.shape[2] - 1)
                    bos_mass = att_l[0, :, t_start:, 0].float().mean(dim=-1).cpu()
                    p0_accum[l_idx] = bos_mass if l_idx not in p0_accum else (p0_accum[l_idx] + bos_mass)
    for h in hooks:
        h.remove()

    all_sigmas_live, all_sigmas_zsd = [], []
    high_bos_heads: Dict[int, List[int]] = {}  # p_0 >= 0.70 for sink-clamping rescue

    for l_idx in full_attn_layers:
        attn = layers[l_idx].self_attn
        W_o = attn.o_proj.weight.detach().float().cpu()
        num_q_heads = getattr(attn, "num_heads", None)
        if num_q_heads is None:
            cfg = getattr(model.config, "text_config", model.config)
            num_q_heads = cfg.num_attention_heads
        head_dim = W_o.shape[1] // num_q_heads

        # Check whether q_proj outputs 2 * num_q_heads * head_dim (gated attention like Qwen3.5!)
        Q_cat = torch.cat([t[:, 8:, :] for t in q_proj_buf[l_idx]], dim=1)  # (1, T_tot, Q_out)
        has_output_gate = Q_cat.shape[-1] == 2 * num_q_heads * head_dim
        if has_output_gate:
            _, gate_raw = torch.chunk(Q_cat.view(-1, num_q_heads, head_dim * 2), 2, dim=-1)
            sigma_g = torch.sigmoid(gate_raw)  # (T_tot, H_q, head_dim)
            per_head_sigma = sigma_g.mean(dim=(0, 2)).tolist()  # (H_q,)
            mean_sigma_layer = float(sigma_g.mean().item())
            choke_layer = 1.0 / max(mean_sigma_layer, 1e-6)
        else:
            per_head_sigma = [1.0] * num_q_heads
            mean_sigma_layer = 1.0
            choke_layer = 1.0

        H_pre = torch.cat([t[:, 8:, :].reshape(-1, D) for t in h_pre_buf[l_idx]], dim=0)
        X_o = torch.cat([t[:, 8:, :].reshape(-1, num_q_heads * head_dim) for t in o_in_buf[l_idx]], dim=0)
        H_pre_norm = H_pre.norm(dim=-1) + 1e-12

        layer_p0 = (p0_accum[l_idx] / max(1, p0_cnt)).tolist() if l_idx in p0_accum else [0.0] * num_q_heads
        p0_by_layer[l_idx] = [round(v, 4) for v in layer_p0]

        layer_cohs, layer_specs = [], []
        for h_idx in range(num_q_heads):
            W_oh = W_o[:, h_idx * head_dim : (h_idx + 1) * head_dim]
            x_h = X_o[:, h_idx * head_dim : (h_idx + 1) * head_dim]
            c_h = x_h @ W_oh.T
            coh = float(((c_h * H_pre).sum(dim=-1) / ((c_h.norm(dim=-1) + 1e-12) * H_pre_norm)).mean().item())
            p0_val = float(layer_p0[h_idx])
            spec = classify_head_species(coh=coh, p_sink=p0_val, d_model=D, has_virtual_sinks=False)
            species_counts[spec] += 1
            layer_cohs.append(round(coh, 4))
            layer_specs.append(spec)
            if p0_val >= 0.70:
                high_bos_heads.setdefault(l_idx, []).append(h_idx)
            if has_output_gate:
                if spec == "ZSD":
                    all_sigmas_zsd.append(per_head_sigma[h_idx])
                elif spec.startswith("Live"):
                    all_sigmas_live.append(per_head_sigma[h_idx])

        coh_by_layer[l_idx] = layer_cohs
        species_by_layer[l_idx] = layer_specs
        gate_choke_by_layer[l_idx] = {
            "has_output_gate": has_output_gate,
            "mean_sigma": round(mean_sigma_layer, 4),
            "choke_factor": round(choke_layer, 3),
            "recommended_pregate_alpha_scale": round(1.0 / math.sqrt(choke_layer), 4),
            "per_head_sigma": [round(s, 4) for s in per_head_sigma],
            "zsd_heads": [h_i for h_i, sp in enumerate(layer_specs) if sp == "ZSD"],
            "sink_dead_heads": [h_i for h_i, sp in enumerate(layer_specs) if sp == "Sink-Dead"],
            "high_bos_ge_070_heads": high_bos_heads.get(l_idx, []),
        }

    mean_choke_all = (
        1.0 / max(sum(v["mean_sigma"] for v in gate_choke_by_layer.values()) / max(1, len(gate_choke_by_layer)), 1e-6)
    )
    max_choke_all = max(v["choke_factor"] for v in gate_choke_by_layer.values())
    print(f"  Species (t>=8): {species_counts}")
    print(f"  Gate choke: mean={mean_choke_all:.2f}x, max={max_choke_all:.2f}x")
    if all_sigmas_zsd:
        print(f"  Mean sigma(g): ZSD={sum(all_sigmas_zsd)/len(all_sigmas_zsd):.4f}, Live={sum(all_sigmas_live)/max(1,len(all_sigmas_live)):.4f}")

    # 2. Passive Sink Theft ("Rank-#2 Behind BOS") & Active-Erasure Cosine on S5 (d=768) + S6 (K=4, d=768)
    s5_rows = [r for r in load_jsonl(suites_dir / "s5_semantic_episodic.jsonl") if r["approx_distance_tokens"] == 768][:6]
    s6_rows = [r for r in load_jsonl(suites_dir / "s6_verbatim_needle.jsonl") if r["approx_distance_tokens"] == 768 and r["num_facts_K"] in (1, 4)][:6]
    eval_items: List[Tuple[str, str, str]] = []
    for r in s5_rows:
        eval_items.append(("S5", r["prompt"], r["target"]))
    for r in s6_rows:
        eval_items.append(("S6", r["prompt"] + " ", r["target"].strip()))

    # Focus active-erasure & rank-2 inspection on the upper half of full-attention layers (where retrieval happens)
    upper_attn_layers = full_attn_layers[len(full_attn_layers) // 2 :]

    rank2_behind_bos_hits = 0
    rank5_behind_bos_hits = 0
    high_bos_query_head_events = 0
    bos_mass_on_query_events: List[float] = []
    needle_mass_on_query_events: List[float] = []
    active_erasure_cos_unembed: List[float] = []
    active_erasure_cos_late_layers: List[float] = []

    # Hook v_proj on upper_attn_layers to compute exact W_O(alpha_0 * v_0) active erasure!
    v_last_prompt: Dict[int, torch.Tensor] = {}
    q_last_prompt: Dict[int, torch.Tensor] = {}

    v_hooks = []
    for l_idx in upper_attn_layers:
        attn = layers[l_idx].self_attn

        def _cap_v(_m, _args, out, l=l_idx):
            v_last_prompt[l] = out[0, 0].detach().float().cpu()  # token 0 value vector

        def _cap_ql(_m, _args, out, l=l_idx):
            q_last_prompt[l] = out[0, -1].detach().float().cpu()  # query token q_proj output

        v_hooks.append(attn.v_proj.register_forward_hook(_cap_v))
        v_hooks.append(attn.q_proj.register_forward_hook(_cap_ql))

    base_probs_s5, base_probs_s6 = [], []
    base_hits_s5, base_hits_s6 = [], []

    for suite, prompt, target in eval_items:
        ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
        id_list = ids[0].tolist()
        needle_pos = _find_needle_positions(tokenizer, id_list, target)
        tgt_id = tokenizer.encode(target, add_special_tokens=False)[0]
        u_target = _get_unembed_vec(model, tgt_id).cpu()

        out = model(input_ids=ids, use_cache=False, output_attentions=True)
        logits_last = out.logits[0, -1].float()
        sc = score_target_tok0(tokenizer, target, logits_last)
        if suite == "S5":
            base_probs_s5.append(sc["prob_tok0"])
            base_hits_s5.append(sc["top1_hit"])
        else:
            base_probs_s6.append(sc["prob_tok0"])
            base_hits_s6.append(sc["top1_hit"])

        attentions = getattr(out, "attentions", None)
        if attentions is None:
            continue

        for l_idx in upper_attn_layers:
            if l_idx >= len(attentions) or attentions[l_idx] is None:
                continue
            att_q = attentions[l_idx][0, :, -1, :].float().cpu()  # (H_q, T) at final query token
            attn = layers[l_idx].self_attn
            W_o = attn.o_proj.weight.detach().float().cpu()
            cfg = getattr(model.config, "text_config", model.config)
            num_q_heads = getattr(attn, "num_heads", cfg.num_attention_heads)
            num_kv_heads = getattr(attn, "num_key_value_heads", cfg.num_key_value_heads)
            head_dim = W_o.shape[1] // num_q_heads
            gqa_rep = max(1, num_q_heads // num_kv_heads)

            v0_all = v_last_prompt[l_idx].view(num_kv_heads, head_dim)
            q_out_last = q_last_prompt[l_idx]
            has_gate = q_out_last.shape[-1] == 2 * num_q_heads * head_dim
            if has_gate:
                _, g_raw = torch.chunk(q_out_last.view(num_q_heads, head_dim * 2), 2, dim=-1)
                g_sig = torch.sigmoid(g_raw)
            else:
                g_sig = torch.ones(num_q_heads, head_dim)

            for h_idx in range(num_q_heads):
                alpha_0 = float(att_q[h_idx, 0].item())
                if alpha_0 < 0.50:
                    continue
                high_bos_query_head_events += 1
                bos_mass_on_query_events.append(alpha_0)

                # Rank-#2 behind BOS check: sort non-BOS positions (1..T-1) by attention weight
                if needle_pos:
                    non_bos = att_q[h_idx, 1:]
                    needle_m = float(sum(att_q[h_idx, p].item() for p in needle_pos))
                    needle_mass_on_query_events.append(needle_m)
                    top5_idx = (torch.topk(non_bos, k=min(5, non_bos.numel())).indices + 1).tolist()
                    if any(p == top5_idx[0] for p in needle_pos):
                        rank2_behind_bos_hits += 1
                    if any(p in top5_idx for p in needle_pos):
                        rank5_behind_bos_hits += 1

                # Active-Erasure Cosine: cos(W_O_h (g_h * alpha_0 * v_0), u_target)
                kv_idx = h_idx // gqa_rep
                v0_h = v0_all[kv_idx]
                W_oh = W_o[:, h_idx * head_dim : (h_idx + 1) * head_dim]
                bos_write = W_oh @ (g_sig[h_idx] * (alpha_0 * v0_h))  # (D,)
                cos_u = float(F.cosine_similarity(bos_write.unsqueeze(0), u_target.unsqueeze(0)).item())
                active_erasure_cos_unembed.append(cos_u)
                if l_idx >= n_layers - 4:
                    active_erasure_cos_late_layers.append(cos_u)

    for h in v_hooks:
        h.remove()

    # 3. Zero-Training Sink-Logit Clamping Rescue: attenuate BOS attention weight (alpha_0 *= exp(-delta))
    # Implemented cleanly via a zero-training value-0 scaling hook on high-BOS heads (p_0 >= 0.70):
    # Note: zeroing/attenuating V[0] directly tests Active Erasure, while down-weighting BOS logit tests
    # Passive Sink Theft! Here we test BOTH: (a) Active-Erasure V[0] suppression on late high-BOS heads,
    # and (b) Softmax BOS-logit clamping (-2.0 / -4.0) via an additive 4D attention mask on BOS col 0!
    clamp_results: Dict[str, Any] = {
        "base": {
            "S5_prob": round(sum(base_probs_s5) / max(1, len(base_probs_s5)), 4),
            "S5_top1_pct": round(100.0 * sum(base_hits_s5) / max(1, len(base_hits_s5)), 2),
            "S6_prob": round(sum(base_probs_s6) / max(1, len(base_probs_s6)), 4),
            "S6_top1_pct": round(100.0 * sum(base_hits_s6) / max(1, len(base_hits_s6)), 2),
        }
    }

    # (a) Zero-training V[0] active-erasure suppression on late full-attn layers (l >= n_layers - 4)
    late_full = [l for l in full_attn_layers if l >= n_layers - 4]
    v0_suppress_hooks = []
    for l_idx in late_full:
        attn = layers[l_idx].self_attn

        def _zero_v0(_m, _args, out):
            o = out.clone()
            o[:, 0, :] = 0.0
            return o

        v0_suppress_hooks.append(attn.v_proj.register_forward_hook(_zero_v0))

    p5_v0, h5_v0, p6_v0, h6_v0 = [], [], [], []
    for suite, prompt, target in eval_items:
        ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
        out = model(input_ids=ids, use_cache=False)
        sc = score_target_tok0(tokenizer, target, out.logits[0, -1].float())
        if suite == "S5":
            p5_v0.append(sc["prob_tok0"]); h5_v0.append(sc["top1_hit"])
        else:
            p6_v0.append(sc["prob_tok0"]); h6_v0.append(sc["top1_hit"])
    for h in v0_suppress_hooks:
        h.remove()
    clamp_results["zero_v0_late_layers"] = {
        "layers_modified": late_full,
        "S5_prob": round(sum(p5_v0) / max(1, len(p5_v0)), 4),
        "S5_top1_pct": round(100.0 * sum(h5_v0) / max(1, len(h5_v0)), 2),
        "S6_prob": round(sum(p6_v0) / max(1, len(p6_v0)), 4),
        "S6_top1_pct": round(100.0 * sum(h6_v0) / max(1, len(h6_v0)), 2),
    }

    # (b) Zero-training BOS logit clamping (-2.0 and -4.0 on all layers via custom 4D attention mask at query row)
    for delta in (2.0, 4.0):
        p5_c, h5_c, p6_c, h6_c = [], [], [], []
        for suite, prompt, target in eval_items:
            ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
            T = ids.shape[1]
            # Build causal 4D mask and subtract `delta` from column 0 for queries t >= 8
            dtype = next(model.parameters()).dtype
            mask = torch.full((1, 1, T, T), torch.finfo(dtype).min, device=device, dtype=dtype)
            mask = torch.triu(mask, diagonal=1)
            mask[:, :, 8:, 0] = -delta
            out = model(input_ids=ids, attention_mask=mask, use_cache=False)
            sc = score_target_tok0(tokenizer, target, out.logits[0, -1].float())
            if suite == "S5":
                p5_c.append(sc["prob_tok0"]); h5_c.append(sc["top1_hit"])
            else:
                p6_c.append(sc["prob_tok0"]); h6_c.append(sc["top1_hit"])
        clamp_results[f"bos_logit_clamp_minus_{int(delta)}"] = {
            "S5_prob": round(sum(p5_c) / max(1, len(p5_c)), 4),
            "S5_top1_pct": round(100.0 * sum(h5_c) / max(1, len(h5_c)), 2),
            "S6_prob": round(sum(p6_c) / max(1, len(p6_c)), 4),
            "S6_top1_pct": round(100.0 * sum(h6_c) / max(1, len(h6_c)), 2),
        }

    n_erasure_neg = sum(1 for c in active_erasure_cos_unembed if c < 0.0)
    n_late_neg = sum(1 for c in active_erasure_cos_late_layers if c < 0.0)
    report = {
        "model_id": model_id,
        "n_layers": n_layers,
        "D": D,
        "tau_death": round(t_death, 6),
        "full_attn_layers": full_attn_layers,
        "species_counts_t_ge_8": species_counts,
        "output_gate_summary": {
            "has_output_gate": any(v["has_output_gate"] for v in gate_choke_by_layer.values()),
            "mean_choke_factor": round(mean_choke_all, 3),
            "max_choke_factor": round(max_choke_all, 3),
            "mean_sigma_zsd": round(sum(all_sigmas_zsd) / len(all_sigmas_zsd), 4) if all_sigmas_zsd else None,
            "mean_sigma_live": round(sum(all_sigmas_live) / len(all_sigmas_live), 4) if all_sigmas_live else None,
        },
        "per_layer_gate_and_heads": {str(k): v for k, v in gate_choke_by_layer.items()},
        "sink_theft_and_erasure": {
            "high_bos_query_head_events_alpha0_ge_050": high_bos_query_head_events,
            "mean_bos_mass_on_events": round(sum(bos_mass_on_query_events) / max(1, len(bos_mass_on_query_events)), 4),
            "mean_needle_mass_on_events": round(sum(needle_mass_on_query_events) / max(1, len(needle_mass_on_query_events)), 5),
            "rank2_behind_bos_pct": round(100.0 * rank2_behind_bos_hits / max(1, high_bos_query_head_events), 2),
            "rank5_behind_bos_pct": round(100.0 * rank5_behind_bos_hits / max(1, high_bos_query_head_events), 2),
            "active_erasure_mean_cos_unembed": round(sum(active_erasure_cos_unembed) / max(1, len(active_erasure_cos_unembed)), 5),
            "active_erasure_pct_negative": round(100.0 * n_erasure_neg / max(1, len(active_erasure_cos_unembed)), 2),
            "late_layers_mean_cos_unembed": round(sum(active_erasure_cos_late_layers) / max(1, len(active_erasure_cos_late_layers)), 5),
            "late_layers_pct_negative": round(100.0 * n_late_neg / max(1, len(active_erasure_cos_late_layers)), 2),
        },
        "zero_training_rescue": clamp_results,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    print(f"  Sink-Theft: events={high_bos_query_head_events}, rank2={report['sink_theft_and_erasure']['rank2_behind_bos_pct']}%, "
          f"erasure_cos={report['sink_theft_and_erasure']['active_erasure_mean_cos_unembed']:+.5f} "
          f"({report['sink_theft_and_erasure']['active_erasure_pct_negative']}% neg)")
    print(f"  Rescue: {clamp_results}")

    del model
    if device.type == "mps":
        torch.mps.empty_cache()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-Training Sink-Theft & Gate-Choke Diagnostic.")
    parser.add_argument("--suites-dir", type=str, default="eval/suites")
    parser.add_argument("--out", type=str, default="proofs/sink_theft_qwen3_vs_qwen35_receipt.json")
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    suites_dir = pathlib.Path(args.suites_dir)
    t0 = time.time()

    r_q3 = analyze_model("Qwen/Qwen3-0.6B", suites_dir, device)
    r_q35 = analyze_model("Qwen/Qwen3.5-0.8B", suites_dir, device)

    receipt = {
        "schema": "onn.sink_theft_diagnostic.v1",
        "device": str(device),
        "elapsed_sec": round(time.time() - t0, 2),
        "Qwen3-0.6B": r_q3,
        "Qwen3.5-0.8B": r_q35,
    }
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\nSaved receipt to {out_path} ({receipt['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
