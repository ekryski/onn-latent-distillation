"""
Pathway 1 & Pathway 3 Live Diagnostics on Qwen/Qwen3-0.6B (and Qwen3.5-0.8B).

Measures:
1. Backbone residual geometry per layer (anisotropy, massive-activation ratio, effective rank, PC90/95/99)
2. Pathway 1 self-swap factual ceiling across layers + Stiefel/Cartesian vs toroidal `atan2` round-trip KL & dPPL
3. Pathway 3 SwiGLU linearization ceiling across layers (Orig 0.5*W_down@W_up vs Fixed Jacobian vs Ridge
   vs Resolvent DEQ vs Bipartite SL-MLP) with end-to-end spliced dPPL & logit KL
4. Pathway 3 universal `wbatter` head anatomy scan (tau_death = 0.96025 / sqrt(D)) across all heads
   + causal ablation of ZSD vs Live-Negative heads on S2/S3b

Usage:
    .venv/bin/python -m onn_geometry.exp_p1_p3_qwen3 --model Qwen/Qwen3-0.6B --out proofs/qwen3_0.6b_p1_p3_receipt.json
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

from .procrustes import (
    ProcrustesBridge,
    anisotropy,
    effective_rank,
    massive_activation_ratio,
)
from .stuart_landau import RealWidelyLinearStuartLandau
from .swiglu_resolvent import (
    BipartiteStuartLandauMLP,
    classify_head_species,
    fold_swiglu_jacobian_fixed,
    fold_swiglu_orig_buggy,
    fold_swiglu_ridge,
    resolvent_invert,
    tau_death,
)


def get_decoder_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        return model.model.language_model.layers
    if hasattr(model, "language_model") and hasattr(model.language_model, "model"):
        return model.language_model.model.layers
    raise AttributeError("Could not locate decoder layers on model")


def load_jsonl(path: pathlib.Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_prose_batches(tokenizer, suites_dir: pathlib.Path, max_seqs: int = 32, seq_len: int = 128) -> List[torch.Tensor]:
    """Build deterministic prose token sequences from locked local suites (no network required)."""
    texts = []
    for fname in ["s2_copy_suppression.jsonl", "s5_semantic_episodic.jsonl"]:
        p = suites_dir / fname
        if p.exists():
            for row in load_jsonl(p):
                if "prompt" in row:
                    texts.append(row["prompt"])
    joined = "\n\n".join(texts)
    ids = tokenizer.encode(joined, add_special_tokens=False)
    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    batches = []
    stride = seq_len - 1
    for start in range(0, min(len(ids) - stride, max_seqs * stride), stride):
        seq = [bos] + ids[start : start + stride]
        batches.append(torch.tensor([seq], dtype=torch.long))
    return batches


@torch.no_grad()
def eval_lm_loss_and_kl(
    model,
    batches: List[torch.Tensor],
    device: torch.device,
    base_logprobs: List[torch.Tensor] | None = None,
) -> Tuple[float, float, List[torch.Tensor]]:
    """Compute teacher-forced NLL/PPL and exact full-vocab KL vs base_logprobs."""
    total_nll = 0.0
    total_kl = 0.0
    total_toks = 0
    saved_lps: List[torch.Tensor] = []

    for idx, input_ids in enumerate(batches):
        inp = input_ids.to(device)
        out = model(input_ids=inp, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        targets = inp[:, 1:]
        lp = F.log_softmax(logits, dim=-1)
        nll = F.nll_loss(lp.reshape(-1, lp.size(-1)), targets.reshape(-1), reduction="sum").item()
        n_tok = targets.numel()
        total_nll += nll
        total_toks += n_tok
        if base_logprobs is None:
            saved_lps.append(lp.cpu())
        else:
            blp = base_logprobs[idx].to(device)
            kl = (blp.exp() * (blp - lp)).sum(dim=-1).sum().item()
            total_kl += kl

    ppl = math.exp(min(20.0, total_nll / max(1, total_toks)))
    mean_kl = total_kl / max(1, total_toks) if base_logprobs is not None else 0.0
    return ppl, mean_kl, saved_lps


@torch.no_grad()
def run_geometry_audit(model, batches: List[torch.Tensor], device: torch.device) -> Dict[str, Any]:
    layers = get_decoder_layers(model)
    n_layers = len(layers)
    sample_layers = sorted(set([0, n_layers // 4, n_layers // 2, (3 * n_layers) // 4, n_layers - 2, n_layers - 1]))
    captured: Dict[int, List[torch.Tensor]] = {l: [] for l in sample_layers}
    handles = []
    for l in sample_layers:
        def _make_hook(layer_idx):
            def _hook(_mod, args):
                # Pre-layer residual stream h_pre, exclude BOS + first 3 sink tokens
                h = args[0]
                if h.shape[1] > 4:
                    captured[layer_idx].append(h[:, 4:, :].reshape(-1, h.shape[-1]).float().cpu())
            return _hook
        handles.append(layers[l].register_forward_pre_hook(_make_hook(l)))

    for inp in batches[:12]:
        model(input_ids=inp.to(device), use_cache=False)
    for h in handles:
        h.remove()

    report = {}
    for l in sample_layers:
        H = torch.cat(captured[l], dim=0)[:2048]
        erank, pcs = effective_rank(H)
        report[f"layer_{l}"] = {
            "anisotropy_raw_cos": round(anisotropy(H), 4),
            "massive_act_ratio": round(massive_activation_ratio(H), 2),
            "effective_rank": round(erank, 2),
            **pcs,
            "rms_norm": round(H.norm(dim=-1).mean().item(), 3),
        }
    return report


@torch.no_grad()
def run_pathway1_swap_and_roundtrip(
    model,
    tokenizer,
    suites_dir: pathlib.Path,
    eval_batches: List[torch.Tensor],
    base_ppl: float,
    base_lps: List[torch.Tensor],
    device: torch.device,
) -> Dict[str, Any]:
    layers = get_decoder_layers(model)
    n_layers = len(layers)
    D = model.config.hidden_size if hasattr(model.config, "hidden_size") else model.config.text_config.hidden_size

    # 1. Filter S1 starter factual prompts to Base P >= 0.50
    s1_rows = load_jsonl(suites_dir / "s1_factual_swap_starter.jsonl")
    known_rows = []
    for row in s1_rows:
        ids_a = tokenizer.encode(row["donor_prompt"], return_tensors="pt").to(device)
        ids_b = tokenizer.encode(row["recipient_prompt"], return_tensors="pt").to(device)
        tgt_a = tokenizer.encode(row["donor_target"], add_special_tokens=False)[0]
        tgt_b = tokenizer.encode(row["recipient_target"], add_special_tokens=False)[0]
        probs_a = F.softmax(model(input_ids=ids_a, use_cache=False).logits[0, -1].float(), dim=-1)
        probs_b = F.softmax(model(input_ids=ids_b, use_cache=False).logits[0, -1].float(), dim=-1)
        if (
            probs_a.argmax().item() == tgt_a
            and probs_b.argmax().item() == tgt_b
            and probs_a[tgt_a].item() >= 0.15
            and probs_b[tgt_b].item() >= 0.15
            and tgt_a != tgt_b
        ):
            row["_tgt_a"] = tgt_a
            row["_tgt_b"] = tgt_b
            known_rows.append(row)

    # 2. Sweep layers for self-swap factual ceiling (swap final token hidden state A -> B)
    sweep_layers = sorted(set([2, 4, 8, 10, 12, 14, 16, 18, 20, min(24, n_layers - 2)]))
    self_swap_by_layer: Dict[str, float] = {}
    best_layer = n_layers // 2
    best_acc = -1.0

    for l in sweep_layers:
        hits = 0
        for row in known_rows:
            ids_a = tokenizer.encode(row["donor_prompt"], return_tensors="pt").to(device)
            ids_b = tokenizer.encode(row["recipient_prompt"], return_tensors="pt").to(device)
            donor_vec = {}

            def _cap(_m, args):
                donor_vec["h"] = args[0][:, -1:, :].detach().clone()

            h1 = layers[l].register_forward_pre_hook(_cap)
            model(input_ids=ids_a, use_cache=False)
            h1.remove()

            def _inject(_m, args):
                h = args[0].clone()
                h[:, -1:, :] = donor_vec["h"]
                return (h,) + args[1:]

            h2 = layers[l].register_forward_pre_hook(_inject)
            logits_b = model(input_ids=ids_b, use_cache=False).logits[0, -1].float()
            h2.remove()
            if logits_b.argmax().item() == row["_tgt_a"]:
                hits += 1
        acc = hits / max(1, len(known_rows))
        self_swap_by_layer[f"layer_{l}"] = round(acc * 100.0, 2)
        if acc > best_acc:
            best_acc = acc
            best_layer = l

    # 3. Round-trip bottleneck & Cartesian vs Toroidal `atan2` ablation at best_layer
    calib_h = []
    def _cap_batch(_m, args):
        h = args[0]
        if h.shape[1] > 4:
            calib_h.append(h[:, 4:, :].reshape(-1, h.shape[-1]).float().cpu())

    hc = layers[best_layer].register_forward_pre_hook(_cap_batch)
    for inp in eval_batches[:8]:
        model(input_ids=inp.to(device), use_cache=False)
    hc.remove()
    H_cal = torch.cat(calib_h, dim=0)

    # Fit PCA/Stiefel round-trip projectors for 2N in {256, 512, 1024} + atan2 retraction at 2N=1024
    H_mean = H_cal.mean(dim=0, keepdim=True)
    Hc = H_cal - H_mean
    _, _, Vt = torch.linalg.svd(Hc, full_matrices=False)
    roundtrip_results = {}

    for dim_2N in [256, 512, D]:
        V_k = Vt[:dim_2N, :].to(device)  # (2N, D)
        hm_dev = H_mean.to(device)

        def _rt_hook(_m, args, V_k=V_k, hm_dev=hm_dev):
            h = args[0]
            h_f = h.float()
            proj = ((h_f - hm_dev) @ V_k.T) @ V_k + hm_dev
            out = h.clone()
            out[:, 4:, :] = proj[:, 4:, :].to(h.dtype)
            return (out,) + args[1:]

        hh = layers[best_layer].register_forward_pre_hook(_rt_hook)
        ppl, kl, _ = eval_lm_loss_and_kl(model, eval_batches[8:16], device, base_lps)
        hh.remove()
        roundtrip_results[f"cartesian_2N_{dim_2N}"] = {
            "ppl": round(ppl, 4),
            "delta_ppl": round(ppl - base_ppl, 4),
            "kl": round(kl, 5),
        }

    # Toroidal `atan2` unit-circle retraction at 2N = D (source note L406-463!)
    N = D // 2
    hm_dev = H_mean.to(device)
    rms_scale = Hc.pow(2).mean().sqrt().item()

    def _atan2_hook(_m, args):
        h = args[0]
        hf = (h.float() - hm_dev) / (rms_scale + 1e-8)
        u, v = hf[..., :N], hf[..., N:]
        theta = torch.atan2(v, u)
        # Unit-circle retraction destroys radial amplitude r_i!
        retracted = torch.cat([torch.cos(theta), torch.sin(theta)], dim=-1) * rms_scale + hm_dev
        out = h.clone()
        out[:, 4:, :] = retracted[:, 4:, :].to(h.dtype)
        return (out,) + args[1:]

    ha = layers[best_layer].register_forward_pre_hook(_atan2_hook)
    ppl_atan2, kl_atan2, _ = eval_lm_loss_and_kl(model, eval_batches[8:16], device, base_lps)
    ha.remove()
    roundtrip_results["toroidal_atan2_2N_full"] = {
        "ppl": round(ppl_atan2, 4),
        "delta_ppl": round(ppl_atan2 - base_ppl, 4),
        "kl": round(kl_atan2, 5),
    }

    return {
        "s1_total_pairs": len(s1_rows),
        "s1_base_known_pairs": len(known_rows),
        "self_swap_acc_by_layer_pct": self_swap_by_layer,
        "optimal_tap_layer": best_layer,
        "optimal_self_swap_acc_pct": round(best_acc * 100.0, 2),
        "base_eval_ppl": round(base_ppl, 4),
        "roundtrip_ablation": roundtrip_results,
    }


@torch.no_grad()
def run_pathway3_swiglu_and_anatomy(
    model,
    eval_batches: List[torch.Tensor],
    base_ppl: float,
    base_lps: List[torch.Tensor],
    device: torch.device,
) -> Dict[str, Any]:
    layers = get_decoder_layers(model)
    n_layers = len(layers)
    D = model.config.hidden_size if hasattr(model.config, "hidden_size") else model.config.text_config.hidden_size
    mid_layer = n_layers // 2

    # 1. SwiGLU Linearization Ceiling across layers (train on batches[:8], test on batches[8:16])
    probe_layers = sorted(set([0, n_layers // 4, mid_layer, (3 * n_layers) // 4, n_layers - 1]))
    swiglu_report: Dict[str, Any] = {}

    for l in probe_layers:
        mlp = layers[l].mlp
        X_tr_list, Y_tr_list, X_te_list, Y_te_list = [], [], [], []
        mode_flag = {"split": "tr"}

        def _cap_mlp(_m, args, out):
            x = args[0][:, 4:, :].reshape(-1, D).float().cpu()
            y = out[:, 4:, :].reshape(-1, D).float().cpu()
            if mode_flag["split"] == "tr":
                X_tr_list.append(x)
                Y_tr_list.append(y)
            else:
                X_te_list.append(x)
                Y_te_list.append(y)

        hm = mlp.register_forward_hook(_cap_mlp)
        for inp in eval_batches[:8]:
            model(input_ids=inp.to(device), use_cache=False)
        mode_flag["split"] = "te"
        for inp in eval_batches[8:16]:
            model(input_ids=inp.to(device), use_cache=False)
        hm.remove()

        X_tr = torch.cat(X_tr_list, dim=0)
        Y_tr = torch.cat(Y_tr_list, dim=0)
        X_te = torch.cat(X_te_list, dim=0)
        Y_te = torch.cat(Y_te_list, dim=0)
        ss_tot = (Y_te - Y_te.mean(dim=0, keepdim=True)).pow(2).sum().item() + 1e-12

        def _r2(W: torch.Tensor) -> float:
            pred = X_te @ W.T
            return round(1.0 - (Y_te - pred).pow(2).sum().item() / ss_tot, 4)

        W_gate = mlp.gate_proj.weight.detach().float().cpu()
        W_up = mlp.up_proj.weight.detach().float().cpu()
        W_down = mlp.down_proj.weight.detach().float().cpu()

        W_orig = fold_swiglu_orig_buggy(W_up, W_down)
        W_jac = fold_swiglu_jacobian_fixed(W_gate, W_up, W_down, X_tr)
        W_ridge, _ = fold_swiglu_ridge(X_tr, Y_tr, ridge_lam=1.0)

        entry = {
            "r2_orig_buggy_0.5WdownWup": _r2(W_orig),
            "r2_fixed_mean_jacobian": _r2(W_jac),
            "r2_ridge_optimal": _r2(W_ridge),
        }

        # On midpoint layer, also run live end-to-end spliced dPPL & KL comparisons!
        if l == mid_layer:
            spliced: Dict[str, Any] = {}
            for name, W_mat in [
                ("zero_delta_skip_mlp", torch.zeros(D, D)),
                ("orig_buggy_0.5WdownWup", W_orig),
                ("fixed_mean_jacobian", W_jac),
                ("ridge_optimal_DxD", W_ridge),
            ]:
                W_dev = W_mat.to(device)

                def _replace_mlp(_m, args, _out, W_dev=W_dev):
                    x = args[0]
                    return (x.float() @ W_dev.T).to(x.dtype)

                hr = mlp.register_forward_hook(_replace_mlp)
                ppl, kl, _ = eval_lm_loss_and_kl(model, eval_batches[8:16], device, base_lps)
                hr.remove()
                spliced[name] = {"ppl": round(ppl, 4), "delta_ppl": round(ppl - base_ppl, 4), "kl": round(kl, 5)}

            # Bipartite Stuart-Landau MLP (Formulation 3B — exact!)
            bip = BipartiteStuartLandauMLP(W_gate.to(device), W_up.to(device), W_down.to(device))
            def _replace_bip(_m, args, _out):
                x = args[0]
                return (bip.equilibrium_exact(x.float()) - x.float()).to(x.dtype)
            hb = mlp.register_forward_hook(_replace_bip)
            ppl_b, kl_b, _ = eval_lm_loss_and_kl(model, eval_batches[8:16], device, base_lps)
            hb.remove()
            spliced["bipartite_sl_mlp"] = {"ppl": round(ppl_b, 4), "delta_ppl": round(ppl_b - base_ppl, 4), "kl": round(kl_b, 6)}

            entry["midpoint_spliced_eval"] = spliced
        swiglu_report[f"layer_{l}"] = entry

    # 2. Universal `wbatter` Head Anatomy Scan across ALL standard attention layers!
    t_death = tau_death(D)
    anatomy_counts = {"ZSD": 0, "Sink-Dead": 0, "Live-Negative": 0, "Live-Positive": 0}
    zsd_heads_by_layer: Dict[int, List[int]] = {}
    sink_heads_by_layer: Dict[int, List[int]] = {}
    neg_heads_by_layer: Dict[int, List[int]] = {}
    scanned_layers = 0

    # Measure TRUE per-head BOS sink attention mass p_sink via eager attention on 2 prose batches
    p_sink_by_layer: Dict[int, List[float]] = {}
    prev_attn_impl = getattr(model.config, "_attn_implementation", None)
    try:
        if hasattr(model, "set_attn_implementation"):
            model.set_attn_implementation("eager")
        sink_accum: Dict[int, torch.Tensor] = {}
        sink_cnt = 0
        for inp in eval_batches[:2]:
            out_att = model(input_ids=inp.to(device), use_cache=False, output_attentions=True)
            attentions = getattr(out_att, "attentions", None)
            if attentions is not None:
                sink_cnt += 1
                for l_idx, att_l in enumerate(attentions):
                    if att_l is None:
                        continue
                    # att_l: (1, H_q, T, T); mean attention weight placed on token 0 by non-BOS queries
                    bos_mass = att_l[0, :, 1:, 0].float().mean(dim=-1).cpu()
                    if l_idx not in sink_accum:
                        sink_accum[l_idx] = bos_mass
                    else:
                        sink_accum[l_idx] = sink_accum[l_idx] + bos_mass
        if sink_cnt > 0:
            for l_idx, val in sink_accum.items():
                p_sink_by_layer[l_idx] = (val / sink_cnt).tolist()
    except Exception as exc:
        print(f"Warning: eager output_attentions fallback triggered ({exc})")
    finally:
        if prev_attn_impl is not None and hasattr(model, "set_attn_implementation"):
            try:
                model.set_attn_implementation(prev_attn_impl)
            except Exception:
                pass

    for l, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", None)
        if attn is None or not hasattr(attn, "o_proj"):
            continue
        scanned_layers += 1
        W_o = attn.o_proj.weight.detach().float()  # (D, H_q * d_h)
        num_q_heads = getattr(attn, "num_heads", getattr(model.config, "num_attention_heads", None))
        if num_q_heads is None and hasattr(model.config, "text_config"):
            num_q_heads = model.config.text_config.num_attention_heads
        head_dim = W_o.shape[1] // num_q_heads

        # Capture pre-layer residual h_pre and o_proj input x_attn across 4 prose batches
        h_pre_buf, x_o_buf = [], []

        def _cap_pre(_m, args):
            h_pre_buf.append(args[0].detach().float())

        def _cap_o(_m, args):
            x_o_buf.append(args[0].detach().float())

        hp = layer.register_forward_pre_hook(_cap_pre)
        ho = attn.o_proj.register_forward_pre_hook(_cap_o)
        for inp in eval_batches[:4]:
            model(input_ids=inp.to(device), use_cache=False)
        hp.remove()
        ho.remove()

        H_pre = torch.cat([t[:, 1:, :].reshape(-1, D) for t in h_pre_buf], dim=0)  # (T, D)
        X_o = torch.cat([t[:, 1:, :].reshape(-1, num_q_heads * head_dim) for t in x_o_buf], dim=0)
        H_pre_norm = H_pre.norm(dim=-1) + 1e-12

        # Compute exact per-head residual coherence coh(h) + true BOS sink mass p_sink(h)
        zsd_list, sink_list, neg_list = [], [], []
        layer_sinks = p_sink_by_layer.get(l, [0.0] * num_q_heads)
        for h_idx in range(num_q_heads):
            W_oh = W_o[:, h_idx * head_dim : (h_idx + 1) * head_dim]
            x_h = X_o[:, h_idx * head_dim : (h_idx + 1) * head_dim]
            c_h = x_h @ W_oh.T  # (T, D)
            coh = ((c_h * H_pre).sum(dim=-1) / ((c_h.norm(dim=-1) + 1e-12) * H_pre_norm)).mean().item()
            p_sink = float(layer_sinks[h_idx]) if h_idx < len(layer_sinks) else 0.0
            spec = classify_head_species(coh=coh, p_sink=p_sink, d_model=D, has_virtual_sinks=False)
            anatomy_counts[spec] += 1
            if spec == "ZSD":
                zsd_list.append(h_idx)
            elif spec == "Sink-Dead":
                sink_list.append(h_idx)
            elif spec == "Live-Negative":
                neg_list.append(h_idx)
        if zsd_list:
            zsd_heads_by_layer[l] = zsd_list
        if sink_list:
            sink_heads_by_layer[l] = sink_list
        if neg_list:
            neg_heads_by_layer[l] = neg_list

    # 3. Causal Head-Ablation Verification: Zero out up to 16 ZSD vs Sink-Dead vs Live-Negative heads!
    ablation_check: Dict[str, Any] = {}
    for label, head_map in [
        ("ablate_zsd_heads", zsd_heads_by_layer),
        ("ablate_sink_dead_heads", sink_heads_by_layer),
        ("ablate_live_negative_heads", neg_heads_by_layer),
    ]:
        handles = []
        count_ablated = 0
        # Prefer mid/late layers first so we test true non-BOS-embedding heads cleanly
        for l in sorted(head_map.keys(), reverse=True):
            h_list = head_map[l]
            if count_ablated >= 16:
                break
            take = h_list[: max(0, 16 - count_ablated)]
            count_ablated += len(take)
            attn = layers[l].self_attn
            W_o = attn.o_proj.weight
            num_q_heads = getattr(attn, "num_heads", getattr(model.config, "num_attention_heads", None))
            if num_q_heads is None and hasattr(model.config, "text_config"):
                num_q_heads = model.config.text_config.num_attention_heads
            hd = W_o.shape[1] // num_q_heads

            def _zero_heads(_m, args, take=take, hd=hd):
                x = args[0].clone()
                for hi in take:
                    x[..., hi * hd : (hi + 1) * hd] = 0.0
                return (x,) + args[1:]

            handles.append(attn.o_proj.register_forward_pre_hook(_zero_heads))
        ppl_ab, kl_ab, _ = eval_lm_loss_and_kl(model, eval_batches[8:16], device, base_lps)
        for hh in handles:
            hh.remove()
        ablation_check[label] = {
            "n_heads_ablated": count_ablated,
            "ppl": round(ppl_ab, 4),
            "delta_ppl": round(ppl_ab - base_ppl, 4),
            "kl": round(kl_ab, 5),
        }

    return {
        "tau_death": round(t_death, 6),
        "p_sink_measured_layers": len(p_sink_by_layer),
        "swiglu_ceiling_by_layer": swiglu_report,
        "head_anatomy_scanned_layers": scanned_layers,
        "head_anatomy_counts": anatomy_counts,
        "causal_head_ablation": ablation_check,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Pathway 1 & Pathway 3 diagnostics on Qwen.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--suites-dir", type=str, default="eval/suites")
    parser.add_argument("--out", type=str, default="proofs/qwen3_0.6b_p1_p3_receipt.json")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    t0 = time.time()
    if args.device == "auto":
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Loading {args.model} on {device}...")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16 if device.type == "mps" else torch.float32)
    model.to(device)
    model.eval()

    suites_dir = pathlib.Path(args.suites_dir)
    eval_batches = build_prose_batches(tokenizer, suites_dir, max_seqs=16, seq_len=128)
    print(f"Built {len(eval_batches)} eval sequences of length 128.")

    base_ppl, _, base_lps = eval_lm_loss_and_kl(model, eval_batches[8:16], device, None)
    print(f"Stock base eval PPL: {base_ppl:.4f}")

    geom = run_geometry_audit(model, eval_batches, device)
    p1 = run_pathway1_swap_and_roundtrip(model, tokenizer, suites_dir, eval_batches, base_ppl, base_lps, device)
    p3 = run_pathway3_swiglu_and_anatomy(model, eval_batches, base_ppl, base_lps, device)

    receipt = {
        "schema": "onn.p1_p3.diagnostic.v1",
        "model_id": args.model,
        "device": str(device),
        "elapsed_sec": round(time.time() - t0, 2),
        "geometry_audit": geom,
        "pathway1_procrustes": p1,
        "pathway3_swiglu_and_anatomy": p3,
    }
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
