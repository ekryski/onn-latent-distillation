"""
Cross-Family & Larger-Scale LLM Universality Test (Pathway 1 Isometric Procrustes + Sink Diagnostic):

Tests whether Isometric Stiefel Procrustes latent-geometry transport holds across:
  - THREE completely distinct model families & tokenizers:
      1. `Qwen/Qwen3.5-0.8B`             (0.8B, d=1024, L=24, Hybrid Gated DeltaNet + Gated Attn)
      2. `unsloth/Llama-3.2-1B`          (1.2B, d=2048, L=16, Standard Llama GQA Transformer)
      3. `nvidia/Nemotron-H-4B-Base-8K`  (4.0B, d=3072, L=52, Hybrid Mamba-2 SSM + Attention!)
  - Exact tokenizer-agnostic alignment via character-end `offset_mapping` on strictly disjoint
    WikiText-2 (`eval/prose/wikitext_train.jsonl` vs `wikitext_validation.jsonl`) so every aligned
    `(h_A, h_B)` pair sees the BYTE-IDENTICAL prefix substring `txt[:char_end]`.
  - Rectangular Stiefel Isometric Procrustes (`R R^T = I`, `1024 -> 2048`, `1024 -> 3072`, `2048 -> 3072`)
    compared head-to-head against Unmodified Base (`0%`), Random Orthogonal, Centered CV Ridge, and
    Same-Model Self-Swap Oracle on strictly OOD `S1_v2` factual swaps (both directions, exact McNemar p!).
  - Also measures high-BOS attention sink head counts on `Llama-3.2-1B` vs `Qwen3.5-0.8B` on clean
    WikiText-2 (`t >= 8`, explicit BOS).

Usage:
    HF_HUB_OFFLINE=1 .venv/bin/python -m onn_geometry.exp_cross_family_scale_p1 \
        --out proofs/cross_family_scale_p1_receipt.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import pathlib
import time
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .eval_utils import exact_binomial_p_greater, exact_mcnemar_p, get_bos_id
from .procrustes import ProcrustesBridge, centered_cosine, knn_overlap, linear_cka


def load_jsonl(path: pathlib.Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def get_layers(model):
    if hasattr(model, "backbone") and hasattr(model.backbone, "layers"):
        return model.backbone.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        return model.model.language_model.layers
    raise AttributeError(f"Could not locate layers on {type(model).__name__}")


def encode_with_offsets(tokenizer, text: str) -> Tuple[List[int], Dict[int, int]]:
    """
    Tokenize `text` with an explicit BOS token prepended and return:
      - `ids`: `[bos_id, tok_1, ..., tok_m]`
      - `char_end_to_pos`: mapping `{char_end_offset -> token_position_in_ids}` for non-empty tokens
        ending cleanly at a character boundary (skipping position 0 = BOS).
    """
    bos_id = get_bos_id(tokenizer)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    raw_ids = list(enc["input_ids"])
    offsets = list(enc["offset_mapping"])
    ids = [bos_id] + raw_ids
    end_map: Dict[int, int] = {}
    for idx, (s, e) in enumerate(offsets):
        if e > s:
            end_map[int(e)] = idx + 1  # +1 for prepended BOS
    return ids, end_map


@torch.no_grad()
def capture_wikitext_states_by_offset(
    model,
    tokenizer,
    layers,
    tap_layer: int,
    texts: List[str],
    device: torch.device,
) -> List[Tuple[Dict[int, int], torch.Tensor]]:
    """Capture tap-layer hidden states (CPU float32) and char-end offset maps for each WikiText paragraph."""
    out: List[Tuple[Dict[int, int], torch.Tensor]] = []
    for txt in texts:
        ids_list, end_map = encode_with_offsets(tokenizer, txt)
        if len(ids_list) < 8:
            continue
        ids = torch.tensor([ids_list], dtype=torch.long, device=device)
        buf: List[torch.Tensor] = []
        hk = layers[tap_layer].register_forward_pre_hook(lambda _m, a: buf.append(a[0][0].detach().float().cpu()))
        try:
            model(input_ids=ids, use_cache=False)
        finally:
            hk.remove()
        out.append((end_map, buf[0]))
    return out


def align_by_char_end(
    recs_a: List[Tuple[Dict[int, int], torch.Tensor]],
    recs_b: List[Tuple[Dict[int, int], torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract strictly prefix-aligned `(H_a, H_b)` where both tokenizers end at the exact same char offset."""
    ha_l, hb_l = [], []
    for (map_a, H_a), (map_b, H_b) in zip(recs_a, recs_b):
        shared_ends = sorted(set(map_a.keys()) & set(map_b.keys()))
        if not shared_ends:
            continue
        idx_a = [map_a[e] for e in shared_ends]
        idx_b = [map_b[e] for e in shared_ends]
        ha_l.append(H_a[idx_a])
        hb_l.append(H_b[idx_b])
    return torch.cat(ha_l, dim=0), torch.cat(hb_l, dim=0)


@torch.no_grad()
def capture_s1_prompt_states(
    model,
    tokenizer,
    layers,
    tap_layer: int,
    s1_rows: List[Dict[str, Any]],
    device: torch.device,
) -> List[Dict[str, Any]]:
    """Pre-compute tap hidden states & base logits/probs for all S1_v2 rows on one model (raw prompts)."""
    recs = []
    for r in s1_rows:
        id_d = tokenizer(r["donor_prompt"], return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
        id_r = tokenizer(r["recipient_prompt"], return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
        td = tokenizer.encode(r["donor_target"], add_special_tokens=False)[0]
        tr = tokenizer.encode(r["recipient_target"], add_special_tokens=False)[0]
        buf_d, buf_r = [], []
        h1 = layers[tap_layer].register_forward_pre_hook(lambda _m, a: buf_d.append(a[0][0, -1].detach().float().cpu()))
        ld = model(input_ids=id_d, use_cache=False).logits[0, -1].float()
        h1.remove()
        h2 = layers[tap_layer].register_forward_pre_hook(lambda _m, a: buf_r.append(a[0][0, -1].detach().float().cpu()))
        lr = model(input_ids=id_r, use_cache=False).logits[0, -1].float()
        h2.remove()
        pd = float(F.softmax(ld, dim=-1)[td].item())
        pr = float(F.softmax(lr, dim=-1)[tr].item())
        ok_top1 = (int(ld.argmax().item()) == td) and (int(lr.argmax().item()) == tr) and (td != tr)
        recs.append(
            {
                "id_d": id_d.cpu(),
                "id_r": id_r.cpu(),
                "td": td,
                "tr": tr,
                "h_d": buf_d[0],
                "h_r": buf_r[0],
                "p_d": pd,
                "p_r": pr,
                "ok_top1": ok_top1,
            }
        )
    return recs


@torch.no_grad()
def eval_injected_swap(
    model_tgt,
    layers_tgt,
    tap_tgt: int,
    tgt_recs: List[Dict[str, Any]],
    src_vecs: List[torch.Tensor],
    indices: List[int],
    device: torch.device,
) -> Tuple[List[int], List[int]]:
    """Inject `src_vecs[k]` into `model_tgt`'s recipient prompt at `tap_tgt` last token; return (bin_hits, top1_hits)."""
    bin_hits, top1_hits = [], []
    for k, idx in enumerate(indices):
        rec = tgt_recs[idx]
        id_r = rec["id_r"].to(device)
        vec = src_vecs[k].to(device)
        td, tr = rec["td"], rec["tr"]

        def _inj(_m, args):
            h = args[0].clone()
            h[0, -1] = vec.to(h.dtype)
            return (h,) + args[1:]

        hk = layers_tgt[tap_tgt].register_forward_pre_hook(_inj)
        try:
            logits = model_tgt(input_ids=id_r, use_cache=False).logits[0, -1].float()
        finally:
            hk.remove()
        bin_hits.append(int(logits[td].item() > logits[tr].item()))
        top1_hits.append(int(int(logits.argmax().item()) == td))
    return bin_hits, top1_hits


def fit_cv_ridge_rect(X_tr: torch.Tensor, Y_tr: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Rectangular centered Ridge (d_in -> d_out) with wide CV grid [0.1..5000]."""
    X64, Y64 = X_tr.double(), Y_tr.double()
    n_fit = int(0.8 * X64.shape[0])
    Xf, Yf = X64[:n_fit], Y64[:n_fit]
    Xv, Yv = X64[n_fit:], Y64[n_fit:]
    xm, ym = Xf.mean(0, keepdim=True), Yf.mean(0, keepdim=True)
    Xfc, Yfc = Xf - xm, Yf - ym
    XtX = Xfc.T @ Xfc
    XtY = Xfc.T @ Yfc
    eye = torch.eye(X64.shape[1], dtype=torch.float64)
    best_lam, best_mse = 50.0, float("inf")
    for lam in (0.5, 2.0, 10.0, 50.0, 250.0, 1000.0, 5000.0):
        W = torch.linalg.solve(XtX + lam * eye, XtY)
        mse = float(((Xv - xm) @ W + ym - Yv).pow(2).mean().item())
        if mse < best_mse:
            best_mse, best_lam = mse, lam
    xm_a, ym_a = X64.mean(0, keepdim=True), Y64.mean(0, keepdim=True)
    W_all = torch.linalg.solve((X64 - xm_a).T @ (X64 - xm_a) + best_lam * eye, (X64 - xm_a).T @ (Y64 - ym_a))
    return W_all, xm_a, ym_a, best_lam


def eval_pair_transport(
    name_a: str,
    name_b: str,
    wt_tr_a: List[Tuple[Dict[int, int], torch.Tensor]],
    wt_va_a: List[Tuple[Dict[int, int], torch.Tensor]],
    wt_tr_b: List[Tuple[Dict[int, int], torch.Tensor]],
    wt_va_b: List[Tuple[Dict[int, int], torch.Tensor]],
    s1_a: List[Dict[str, Any]],
    s1_b: List[Dict[str, Any]],
    mod_a,
    lay_a,
    tap_a: int,
    mod_b,
    lay_b,
    tap_b: int,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Full bidirectional rectangular Cross-Family Pathway 1 transport (`name_a <-> name_b`).
    Note: `ProcrustesBridge(d_small, d_large)` puts the smaller dim on the left (`R R^T = I_{d_small}`)
    and supports BOTH `forward_to_llm` (small -> large) AND `inverse_to_onn` (large -> small)!
    """
    Ha_tr, Hb_tr = align_by_char_end(wt_tr_a, wt_tr_b)
    Ha_va, Hb_va = align_by_char_end(wt_va_a, wt_va_b)
    da, db = int(Ha_tr.shape[1]), int(Hb_tr.shape[1])
    assert da <= db, f"Pass smaller model first (got {da} > {db})"

    # 1. Fit Rectangular Isometric Stiefel Procrustes (da -> db and db -> da) strictly on WikiText train!
    bridge = ProcrustesBridge(da, db).double()
    p_fit = bridge.fit(Ha_tr.double(), Hb_tr.double(), scale_mode="isometric")

    # 2. Fit Centered CV Ridge in BOTH directions
    W_ab, ma_ab, mb_ab, lam_ab = fit_cv_ridge_rect(Ha_tr, Hb_tr)
    W_ba, mb_ba, ma_ba, lam_ba = fit_cv_ridge_rect(Hb_tr, Ha_tr)

    # 3. Random Stiefel Orthogonal control (R_rand in R^{da x db}, R_rand R_rand^T = I_da)
    torch.manual_seed(0)
    Q_r, _ = torch.linalg.qr(torch.randn(db, da, dtype=torch.float64))
    R_rand = Q_r.T  # (da, db)

    # Held-out WikiText validation geometry
    Hb_proc_va = bridge.forward_to_llm(Ha_va.double()).float()
    Hb_rdg_va = ((Ha_va.double() - ma_ab) @ W_ab + mb_ab).float()
    Ha_proc_va = bridge.inverse_to_onn(Hb_va.double()).float()
    Ha_rdg_va = ((Hb_va.double() - mb_ba) @ W_ba + ma_ba).float()

    sub_n = min(1024, Ha_va.shape[0])
    geo = {
        "d_a": da,
        "d_b": db,
        "n_aligned_train_tokens": int(Ha_tr.shape[0]),
        "n_aligned_val_tokens": int(Ha_va.shape[0]),
        "stiefel_err": p_fit["stiefel_err"],
        "cv_ridge_lam_ab": lam_ab,
        "cv_ridge_lam_ba": lam_ba,
        "a_to_b_procrustes_val_cos": round(centered_cosine(Hb_proc_va, Hb_va), 4),
        "a_to_b_procrustes_val_cka": round(linear_cka(Hb_proc_va[:sub_n], Hb_va[:sub_n]), 4),
        "a_to_b_procrustes_val_knn10": round(knn_overlap(Hb_proc_va[:sub_n], Hb_va[:sub_n], k=10), 4),
        "a_to_b_ridge_val_cos": round(centered_cosine(Hb_rdg_va, Hb_va), 4),
        "a_to_b_ridge_val_cka": round(linear_cka(Hb_rdg_va[:sub_n], Hb_va[:sub_n]), 4),
        "b_to_a_procrustes_val_cos": round(centered_cosine(Ha_proc_va, Ha_va), 4),
        "b_to_a_procrustes_val_cka": round(linear_cka(Ha_proc_va[:sub_n], Ha_va[:sub_n]), 4),
        "b_to_a_ridge_val_cos": round(centered_cosine(Ha_rdg_va, Ha_va), 4),
    }

    # Strict OOD S1_v2 filter: BOTH models predict exact top-1 on BOTH donor & recipient
    valid_idx = [i for i in range(len(s1_a)) if s1_a[i]["ok_top1"] and s1_b[i]["ok_top1"]]
    N = len(valid_idx)

    def _run_dir(direction: str) -> Dict[str, Any]:
        if N == 0:
            return {"N": 0}
        if direction == "A_to_B":
            mod_t, lay_t, tap_t, tgt_recs = mod_b, lay_b, tap_b, s1_b
            src_h = [s1_a[i]["h_d"].double().unsqueeze(0) for i in valid_idx]
            v_unmod = [s1_b[i]["h_r"] for i in valid_idx]
            v_self = [s1_b[i]["h_d"] for i in valid_idx]
            v_proc = [bridge.forward_to_llm(h).squeeze(0).float() for h in src_h]
            v_rdg = [((h - ma_ab) @ W_ab + mb_ab).squeeze(0).float() for h in src_h]
            v_rand = [(float(bridge.s_fwd.item()) * ((h - bridge.X_mean.double()) @ R_rand) + bridge.H_mean.double()).squeeze(0).float() for h in src_h]
        else:
            mod_t, lay_t, tap_t, tgt_recs = mod_a, lay_a, tap_a, s1_a
            src_h = [s1_b[i]["h_d"].double().unsqueeze(0) for i in valid_idx]
            v_unmod = [s1_a[i]["h_r"] for i in valid_idx]
            v_self = [s1_a[i]["h_d"] for i in valid_idx]
            v_proc = [bridge.inverse_to_onn(h).squeeze(0).float() for h in src_h]
            v_rdg = [((h - mb_ba) @ W_ba + ma_ba).squeeze(0).float() for h in src_h]
            v_rand = [(float(bridge.s_rev.item()) * ((h - bridge.H_mean.double()) @ R_rand.T) + bridge.X_mean.double()).squeeze(0).float() for h in src_h]

        res_d: Dict[str, Any] = {"N_ood_pairs": N}
        bin_map: Dict[str, List[int]] = {}
        for label, vecs in (
            ("unmodified_base", v_unmod),
            ("random_orthogonal", v_rand),
            ("centered_cv_ridge", v_rdg),
            ("isometric_procrustes", v_proc),
            ("same_model_self_swap_oracle", v_self),
        ):
            bh, th = eval_injected_swap(mod_t, lay_t, tap_t, tgt_recs, vecs, valid_idx, device)
            bin_map[label] = bh
            k_bin, k_top = sum(bh), sum(th)
            res_d[label] = {
                "binary_swap_pct": round(100.0 * k_bin / N, 2),
                "binary_hits": f"{k_bin}/{N}",
                "top1_exact_pct": round(100.0 * k_top / N, 2),
                "top1_hits": f"{k_top}/{N}",
                "binom_p_vs_50": round(exact_binomial_p_greater(k_bin, N, 0.5), 6),
            }
        # Exact McNemar p: Procrustes vs Random Orthogonal, and Ridge vs Random Orthogonal
        b_pr = sum(int(p == 1 and r == 0) for p, r in zip(bin_map["isometric_procrustes"], bin_map["random_orthogonal"]))
        c_pr = sum(int(p == 0 and r == 1) for p, r in zip(bin_map["isometric_procrustes"], bin_map["random_orthogonal"]))
        b_rr = sum(int(p == 1 and r == 0) for p, r in zip(bin_map["centered_cv_ridge"], bin_map["random_orthogonal"]))
        c_rr = sum(int(p == 0 and r == 1) for p, r in zip(bin_map["centered_cv_ridge"], bin_map["random_orthogonal"]))
        res_d["mcnemar_procrustes_vs_random_p"] = round(exact_mcnemar_p(b_pr, c_pr), 6)
        res_d["mcnemar_ridge_vs_random_p"] = round(exact_mcnemar_p(b_rr, c_rr), 6)
        return res_d

    ab = _run_dir("A_to_B")
    ba = _run_dir("B_to_A")
    print(
        f"\n[Cross-Family P1] {name_a} (d={da}) <-> {name_b} (d={db}) | aligned={geo['n_aligned_train_tokens']} tr / {geo['n_aligned_val_tokens']} val | "
        f"CKA(A->B)={geo['a_to_b_procrustes_val_cka']:.3f} | N_ood={N}\n"
        f"  A->B: Base={ab['unmodified_base']['binary_swap_pct']:.1f}% | Rand={ab['random_orthogonal']['binary_swap_pct']:.1f}% | "
        f"Ridge={ab['centered_cv_ridge']['binary_swap_pct']:.1f}% | Proc={ab['isometric_procrustes']['binary_swap_pct']:.1f}% (McNemar p={ab['mcnemar_procrustes_vs_random_p']:.5f}) | "
        f"Self={ab['same_model_self_swap_oracle']['binary_swap_pct']:.1f}%\n"
        f"  B->A: Base={ba['unmodified_base']['binary_swap_pct']:.1f}% | Rand={ba['random_orthogonal']['binary_swap_pct']:.1f}% | "
        f"Ridge={ba['centered_cv_ridge']['binary_swap_pct']:.1f}% | Proc={ba['isometric_procrustes']['binary_swap_pct']:.1f}% (McNemar p={ba['mcnemar_procrustes_vs_random_p']:.5f}) | "
        f"Self={ba['same_model_self_swap_oracle']['binary_swap_pct']:.1f}%",
        flush=True,
    )
    return {
        "pair": f"{name_a} <-> {name_b}",
        "geometry_wikitext_val": geo,
        "A_to_B": ab,
        "B_to_A": ba,
    }


@torch.no_grad()
def measure_llama_bos_sinks(model_llama, tok_llama, wt_texts: List[str], device: torch.device) -> Dict[str, Any]:
    """Count high-BOS attention sink heads (`p_0 >= 0.85` at `t >= 8`) on `Llama-3.2-1B` over clean WikiText-2."""
    # Set eager attention temporarily to read exact attention weights
    orig_impl = getattr(model_llama.config, "_attn_implementation", None)
    model_llama.set_attn_implementation("eager")
    n_layers = model_llama.config.num_hidden_layers
    n_heads = model_llama.config.num_attention_heads
    p0_accum = torch.zeros((n_layers, n_heads), dtype=torch.float64)
    n_seqs = 0
    for txt in wt_texts[:16]:
        ids_list, _ = encode_with_offsets(tok_llama, txt)
        if len(ids_list) < 24:
            continue
        ids = torch.tensor([ids_list[:128]], dtype=torch.long, device=device)
        out = model_llama(input_ids=ids, use_cache=False, output_attentions=True)
        for li, att in enumerate(out.attentions):
            # att: (1, H, T, T) -> mean over query positions t >= 8 attending to key pos 0 (BOS)
            p0_accum[li] += att[0, :, 8:, 0].float().mean(dim=-1).cpu().double()
        n_seqs += 1
    if orig_impl is not None:
        model_llama.set_attn_implementation(orig_impl)
    p0_mean = p0_accum / max(1, n_seqs)
    n_sink_85 = int((p0_mean >= 0.85).sum().item())
    n_sink_50 = int((p0_mean >= 0.50).sum().item())
    return {
        "model": "unsloth/Llama-3.2-1B",
        "total_heads": n_layers * n_heads,
        "heads_bos_p0_ge_085": n_sink_85,
        "heads_bos_p0_ge_050": n_sink_50,
        "max_head_bos_p0": round(float(p0_mean.max().item()), 4),
        "mean_head_bos_p0": round(float(p0_mean.mean().item()), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-Family & Larger-Scale LLM Pathway 1 Universality Test")
    parser.add_argument("--prose-dir", type=str, default="eval/prose")
    parser.add_argument("--suites-dir", type=str, default="eval/suites_v2")
    parser.add_argument("--out", type=str, default="proofs/cross_family_scale_p1_receipt.json")
    parser.add_argument("--include-nemotron-4b", action="store_true", default=True)
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    prose_dir = pathlib.Path(args.prose_dir)
    suites_dir = pathlib.Path(args.suites_dir)

    wt_tr_texts = [r["text"][:360] for r in load_jsonl(prose_dir / "wikitext_train.jsonl")[:90]]
    wt_va_texts = [r["text"][:360] for r in load_jsonl(prose_dir / "wikitext_validation.jsonl")[:45]]
    s1_rows = load_jsonl(suites_dir / "s1_v2_factual_swap.jsonl")

    # 1. Load Qwen3.5-0.8B (d=1024, L=24, tap=21 = 87.5% depth) & Llama-3.2-1B (d=2048, L=16, tap=14 = 87.5% depth)
    print(f"Loading Qwen/Qwen3.5-0.8B and unsloth/Llama-3.2-1B on {device}...", flush=True)
    tok_q = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
    mod_q = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B", dtype=torch.bfloat16).to(device).eval()
    lay_q, tap_q = get_layers(mod_q), 21

    tok_l = AutoTokenizer.from_pretrained("unsloth/Llama-3.2-1B")
    mod_l = AutoModelForCausalLM.from_pretrained("unsloth/Llama-3.2-1B", dtype=torch.bfloat16).to(device).eval()
    lay_l, tap_l = get_layers(mod_l), 14

    print("Capturing char-offset-aligned WikiText-2 states & S1_v2 states...", flush=True)
    wt_tr_q = capture_wikitext_states_by_offset(mod_q, tok_q, lay_q, tap_q, wt_tr_texts, device)
    wt_va_q = capture_wikitext_states_by_offset(mod_q, tok_q, lay_q, tap_q, wt_va_texts, device)
    s1_q = capture_s1_prompt_states(mod_q, tok_q, lay_q, tap_q, s1_rows, device)

    wt_tr_l = capture_wikitext_states_by_offset(mod_l, tok_l, lay_l, tap_l, wt_tr_texts, device)
    wt_va_l = capture_wikitext_states_by_offset(mod_l, tok_l, lay_l, tap_l, wt_va_texts, device)
    s1_l = capture_s1_prompt_states(mod_l, tok_l, lay_l, tap_l, s1_rows, device)

    pair_ql = eval_pair_transport(
        "Qwen/Qwen3.5-0.8B (L21)",
        "unsloth/Llama-3.2-1B (L14)",
        wt_tr_q, wt_va_q, wt_tr_l, wt_va_l,
        s1_q, s1_l,
        mod_q, lay_q, tap_q,
        mod_l, lay_l, tap_l,
        device,
    )
    llama_sinks = measure_llama_bos_sinks(mod_l, tok_l, wt_va_texts, device)
    print(f"[Llama-3.2-1B BOS Sink Audit] {llama_sinks}", flush=True)

    pairs_out: Dict[str, Any] = {"qwen35_0.8b_vs_llama32_1b": pair_ql}

    # 2. Larger-Scale 4B Hybrid Mamba-2+Attn (`nvidia/Nemotron-H-4B-Base-8K`, d=3072, L=52, tap=45 = 86.5% depth)
    #    Use 45 train / 24 val WikiText paragraphs for fast PyTorch-fallback Mamba-2 runtime!
    if args.include_nemotron_4b:
        print("\nLoading nvidia/Nemotron-H-4B-Base-8K (4.0B Hybrid Mamba-2 + Attention, d=3072, L=52)...", flush=True)
        tok_n = AutoTokenizer.from_pretrained("nvidia/Nemotron-H-4B-Base-8K")
        mod_n = AutoModelForCausalLM.from_pretrained("nvidia/Nemotron-H-4B-Base-8K", dtype=torch.bfloat16).to(device).eval()
        lay_n = get_layers(mod_n)
        tap_n = 45  # 45/52 = 86.5% depth

        wt_tr_n = capture_wikitext_states_by_offset(mod_n, tok_n, lay_n, tap_n, wt_tr_texts[:45], device)
        wt_va_n = capture_wikitext_states_by_offset(mod_n, tok_n, lay_n, tap_n, wt_va_texts[:24], device)
        s1_n = capture_s1_prompt_states(mod_n, tok_n, lay_n, tap_n, s1_rows, device)

        pair_qn = eval_pair_transport(
            "Qwen/Qwen3.5-0.8B (L21)",
            "nvidia/Nemotron-H-4B-Base-8K (L45)",
            wt_tr_q[: len(wt_tr_n)], wt_va_q[: len(wt_va_n)], wt_tr_n, wt_va_n,
            s1_q, s1_n,
            mod_q, lay_q, tap_q,
            mod_n, lay_n, tap_n,
            device,
        )
        pair_ln = eval_pair_transport(
            "unsloth/Llama-3.2-1B (L14)",
            "nvidia/Nemotron-H-4B-Base-8K (L45)",
            wt_tr_l[: len(wt_tr_n)], wt_va_l[: len(wt_va_n)], wt_tr_n, wt_va_n,
            s1_l, s1_n,
            mod_l, lay_l, tap_l,
            mod_n, lay_n, tap_n,
            device,
        )
        pairs_out["qwen35_0.8b_vs_nemotron_h_4b"] = pair_qn
        pairs_out["llama32_1b_vs_nemotron_h_4b"] = pair_ln
        del mod_n
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    payload: Dict[str, Any] = {
        "schema": "onn.cross_family_scale_p1.v1",
        "device": str(device),
        "alignment_method": "exact character-end offset_mapping on strictly disjoint WikiText-2 train/val",
        "pairs": pairs_out,
        "llama32_1b_bos_sink_audit": llama_sinks,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["receipt_sha256"] = hashlib.sha256(raw).hexdigest()

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Cross-Family & 4B Scale P1 receipt -> {out_path} ({payload['elapsed_sec']}s, sha256={payload['receipt_sha256'][:16]})", flush=True)


if __name__ == "__main__":
    main()
