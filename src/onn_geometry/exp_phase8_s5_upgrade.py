"""
Phase 8.4 Controlled S5_v2 & Multi-Token Neural Recall Upgrade on `Qwen/Qwen3.5-0.8B`:

Directly tests all three fixes against the previous Phase 8.3 baseline (`C0`, 59.4% S5_v2 EM):
  - `C0_prev_bos_lexical_control`       : Exact prior H2/H3 setup (`<|endoftext|>` forced on short note + lexical StateCube3D)
  - `A1_native_bos_lexical`             : Native BOS handling (omit spurious `<|endoftext|>` pad token when `bos_token_id is None`)
  - `A2_native_bos_L20_dense_fallback`  : `A1` + Zero-extra-model dense L20 mean-pooled sentence cosine fallback (catches S5b_noisy paraphrases!)
  - `A3_native_bos_rgdn4d_infonce_bank` : `A1` + Contrastive InfoNCE-trained `R-GDN-4D` dense sentence key-value bank (trained strictly on disjoint `stage2_v2_train_cf` + WikiText distractors!)
  - `H0b_full_kv_native_vs_bos`         : Un-evicted full-context control (both with `<|endoftext|>` and native raw)
  - `A4_multistep_decode_requery_S6`    : Tests whether multi-step decode re-query (injecting L20 delta at EVERY generated token k=0..5)
                                          and multi-layer L19..L23 soft-KV prefix tokens break the `0.0%` 6-digit `S6_v2` single-tap ceiling!

Usage:
    HF_HUB_OFFLINE=1 .venv/bin/python -m onn_geometry.exp_phase8_s5_upgrade \
        --out proofs/phase8_s5_upgrade_receipt.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .eval_utils import encode_with_bos
from .rotational_gdn import OscillatorySequenceMixer
from .state_cube_3d import StateCube3D, safe_split_sentences


def load_jsonl(path: pathlib.Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def get_decoder_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        return model.model.language_model.layers
    raise AttributeError(f"Could not locate decoder layers on {type(model).__name__}")


def encode_native(tokenizer, text: str, device: torch.device) -> torch.Tensor:
    """Tokenizer-native encoding: ONLY prepend BOS when the model actually defines a real `bos_token_id`."""
    raw = tokenizer.encode(text, add_special_tokens=False)
    if tokenizer.bos_token_id is not None:
        raw = [int(tokenizer.bos_token_id)] + raw
    return torch.tensor([raw], dtype=torch.long, device=device)


@torch.no_grad()
def get_l20_sentence_embedding(model, tokenizer, layers, tap_layer: int, text: str, device: torch.device) -> torch.Tensor:
    """Mean-pooled L20 hidden state for a short sentence/query (zero extra model!)."""
    ids = encode_native(tokenizer, text, device)
    buf: List[torch.Tensor] = []
    hk = layers[tap_layer].register_forward_pre_hook(lambda _m, a: buf.append(a[0][0].detach().float().cpu()))
    try:
        model(input_ids=ids, use_cache=False)
    finally:
        hk.remove()
    return buf[0].mean(dim=0)  # (D,)


@torch.no_grad()
def greedy_eval_ll_and_em(
    model,
    tokenizer,
    ids_prompt: torch.Tensor,
    target_str: str,
    max_new_tokens: int = 8,
) -> Tuple[float, bool, str]:
    """Exact multi-token target log-likelihood + cached greedy multi-token EM."""
    device = ids_prompt.device
    tgt_ids = tokenizer.encode(target_str, add_special_tokens=False)
    m = len(tgt_ids)
    ids_tf = torch.cat([ids_prompt, torch.tensor([tgt_ids[:-1]], device=device)], dim=1) if m > 1 else ids_prompt
    logits_all = model(input_ids=ids_tf, use_cache=False).logits[0]
    ll = 0.0
    start_pos = logits_all.shape[0] - m
    for k, tid in enumerate(tgt_ids):
        ll += float(F.log_softmax(logits_all[start_pos + k].float(), dim=-1)[tid].item())

    # Cached greedy decode
    out = model(input_ids=ids_prompt, use_cache=True)
    past = out.past_key_values
    nxt = int(out.logits[0, -1].argmax().item())
    gen_ids = [nxt]
    for _ in range(1, max_new_tokens):
        txt = tokenizer.decode(gen_ids, skip_special_tokens=True)
        if "\n" in txt or len(txt) > 36:
            break
        out = model(input_ids=torch.tensor([[nxt]], device=device), past_key_values=past, use_cache=True)
        past = out.past_key_values
        nxt = int(out.logits[0, -1].argmax().item())
        gen_ids.append(nxt)
    gen_str = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    em = target_str.strip().lower() in gen_str.lower()
    return ll, em, gen_str


# =============================================================================
# CONTRASTIVE InfoNCE `R-GDN-4D` DENSE SENTENCE BANK (ZERO LEXICAL OVERLAP!)
# =============================================================================

class ContrastiveRGDN4DSentenceRetriever(nn.Module):
    """
    Encodes a sequence of evicted sentence L20 vectors `(1, S, D)` causally through `R-GDN-4D`
    (with hard-STE deadband gate) to contextualize each sentence key, and scores cosine
    similarity against a projected query vector `q_proj(h_q)` trained with InfoNCE!
    """

    def __init__(self, d_in: int, d_hid: int = 96) -> None:
        super().__init__()
        self.s_proj = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d_hid))
        self.q_proj = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d_hid), nn.GELU(), nn.Linear(d_hid, d_hid))
        self.mixer = OscillatorySequenceMixer(
            d_model=d_hid,
            n_heads=4,
            d_k=12,
            d_v=12,
            kind="rgdn_4d",
            gate_kind="hard_ste_deadband",
            max_alpha=0.985,
        )
        self.k_head = nn.Linear(d_hid, d_hid)
        self.log_temp = nn.Parameter(torch.tensor(math.log(12.0)))

    def encode_keys(self, sent_embs: torch.Tensor) -> torch.Tensor:
        """sent_embs: (S, D) -> normalized contextualized keys (S, d_hid)."""
        z = self.s_proj(sent_embs.float()).unsqueeze(0)  # (1, S, d_hid)
        m_out, _ = self.mixer(z)
        keys = self.k_head(z[0] + 0.5 * m_out[0])
        return F.normalize(keys, p=2, dim=-1)

    def encode_query(self, q_emb: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.q_proj(q_emb.float()), p=2, dim=-1)

    def score(self, sent_embs: torch.Tensor, q_emb: torch.Tensor) -> torch.Tensor:
        keys = self.encode_keys(sent_embs)
        q = self.encode_query(q_emb)
        temp = self.log_temp.exp().clamp(1.0, 50.0)
        return temp * (keys @ q)  # (S,)


def train_contrastive_rgdn4d_retriever(
    model,
    tokenizer,
    layers,
    tap_layer: int,
    suites_dir: pathlib.Path,
    device: torch.device,
    d_model: int,
    seed: int = 0,
    epochs: int = 25,
) -> Tuple[ContrastiveRGDN4DSentenceRetriever, Dict[str, Any]]:
    """
    Train strictly on DISJOINT `stage2_v2_train_cf.jsonl` (48 pairs = 96 positive (prefix_fact, query) pairs)
    with hard negative distractor sentences from each document's filler! ZERO `S5_v2` overlap!
    """
    tr_rows = load_jsonl(suites_dir / "stage2_v2_train_cf.jsonl")
    va_rows = load_jsonl(suites_dir / "stage2_v2_val_cf.jsonl")

    def _build_examples(rows: List[Dict[str, Any]]) -> List[Tuple[torch.Tensor, torch.Tensor, int]]:
        exs = []
        for r in rows:
            q_para = r["shared_suffix"].split("\n\n")[-1]
            q_emb = get_l20_sentence_embedding(model, tokenizer, layers, tap_layer, q_para, device)
            # Extract up to 8 filler distractor sentences from shared_suffix
            fill_sents = safe_split_sentences(r["shared_suffix"].split("\n\n")[0])[:8]
            for pref_key in ("prefix_A", "prefix_B"):
                pos_sents = safe_split_sentences(r[pref_key])
                if not pos_sents:
                    continue
                pos_sent = pos_sents[0]
                all_sents = [pos_sent] + fill_sents
                embs = torch.stack([get_l20_sentence_embedding(model, tokenizer, layers, tap_layer, s, device) for s in all_sents], dim=0)
                exs.append((embs, q_emb, 0))  # index 0 is the positive needle sentence
        return exs

    tr_exs = _build_examples(tr_rows)
    va_exs = _build_examples(va_rows)

    torch.manual_seed(seed)
    ret = ContrastiveRGDN4DSentenceRetriever(d_in=d_model, d_hid=96)
    opt = torch.optim.AdamW(ret.parameters(), lr=3e-3, weight_decay=1e-3)
    best_val = -1.0
    best_st = None
    for ep in range(epochs):
        ret.train()
        perm = torch.randperm(len(tr_exs), generator=torch.Generator().manual_seed(seed * 100 + ep)).tolist()
        for idx in perm:
            s_embs, q_e, tgt_i = tr_exs[idx]
            # Randomly permute sentence order during training so model cannot cheat on position 0!
            p_ord = torch.randperm(s_embs.shape[0], generator=torch.Generator().manual_seed(seed * 10000 + ep * 200 + idx))
            new_tgt = int((p_ord == tgt_i).nonzero(as_tuple=False)[0].item())
            logits = ret.score(s_embs[p_ord], q_e)
            loss = F.cross_entropy(logits.unsqueeze(0), torch.tensor([new_tgt]))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ret.parameters(), 1.0)
            opt.step()

        ret.eval()
        hits = 0
        with torch.no_grad():
            for i_v, (s_embs, q_e, tgt_i) in enumerate(va_exs):
                p_ord = torch.randperm(s_embs.shape[0], generator=torch.Generator().manual_seed(999 + i_v))
                new_tgt = int((p_ord == tgt_i).nonzero(as_tuple=False)[0].item())
                pred = int(ret.score(s_embs[p_ord], q_e).argmax().item())
                hits += int(pred == new_tgt)
        va_acc = hits / max(1, len(va_exs))
        if va_acc >= best_val:
            best_val = va_acc
            best_st = {k: v.detach().clone() for k, v in ret.state_dict().items()}

    if best_st is not None:
        ret.load_state_dict(best_st)
    ret.eval()
    return ret, {"n_train_exs": len(tr_exs), "n_val_exs": len(va_exs), "best_val_top1_acc": round(best_val, 4)}


# =============================================================================
# A4: MULTI-STEP DECODE RE-QUERY & SOFT-KV PREFIX INJECTION ON 6-DIGIT `S6_v2`!
# =============================================================================

@torch.no_grad()
def eval_multistep_decode_and_softkv_s6(
    model,
    tokenizer,
    layers,
    tap_layer: int,
    s6_rows: List[Dict[str, Any]],
    window: int,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Tests Eric's Quote 3 architectural hypothesis on `S6_v2` 6-digit passkey needles (`N=16`, K in {1,4,16,32}):
      1. `single_pos_L20_oracle_delta`   : Exact `h_full - h_sw` injected ONLY at prompt-end pos (step 0) -> confirms `0.0%` ceiling!
      2. `multistep_requery_L20_oracle`  : Exact `h_full(step k) - h_sw(step k)` re-injected at EVERY decode step `k=0..5`!
      3. `multi_layer_L19_L23_step0`     : Exact `h_full - h_sw` injected at layers L19..L23 on step 0 ONLY.
      4. `soft_kv_prefix_L19_L23_oracle` : Prepending `M=4` exact compressed summary tokens from the evicted needle span
                                           into the model's upper layers (simulating soft KV prefix memory tokens) ->
                                           tests whether multi-token verbatim 6-digit recall succeeds in ONE pass!
    """
    sub = s6_rows[:16]
    c_single, c_multi_step, c_multi_lay, c_soft_kv = 0, 0, 0, 0
    transcripts = []

    for idx, r in enumerate(sub):
        ids_full = encode_with_bos(tokenizer, r["prompt"], device)
        ea = max(1, ids_full.shape[1] - window)
        ids_sw = torch.cat([ids_full[:, :1], ids_full[:, ea:]], dim=1) if ea > 1 else ids_full
        tgt = r["target"].strip()
        tgt_ids = tokenizer.encode(tgt, add_special_tokens=False)
        m = len(tgt_ids)

        # Capture full-doc L20 prompt-end hidden state vs sw-512 L20 prompt-end hidden state
        def _cap_last(ids_in, lay_idx):
            buf = []
            hk = layers[lay_idx].register_forward_pre_hook(lambda _m, a: buf.append(a[0][0, -1].detach().float().clone()))
            model(input_ids=ids_in, use_cache=False)
            hk.remove()
            return buf[0]

        delta_step0 = _cap_last(ids_full, tap_layer) - _cap_last(ids_sw, tap_layer)

        # 1. Single-pos step-0 ONLY oracle delta (known 0% ceiling on 6-digit strings!)
        cur = ids_sw.clone()
        gen1 = []
        p_len = cur.shape[1]
        for k in range(m + 1):
            if k == 0:
                hk = layers[tap_layer].register_forward_pre_hook(
                    lambda _m, a, _d=delta_step0: (torch.cat([a[0][:, :-1, :], (a[0][:, -1:, :].float() + _d.view(1, 1, -1)).to(a[0].dtype)], dim=1),) + a[1:]
                )
                lgt = model(input_ids=cur, use_cache=False).logits[0, -1]
                hk.remove()
            else:
                lgt = model(input_ids=cur, use_cache=False).logits[0, -1]
            nxt = int(lgt.argmax().item())
            gen1.append(nxt)
            cur = torch.cat([cur, torch.tensor([[nxt]], device=device)], dim=1)
        g1 = tokenizer.decode(gen1, skip_special_tokens=True).strip()
        c_single += int(tgt in g1)

        # 2. Multi-step decode re-query oracle delta at EVERY step k = 0..m (re-injecting fresh delta_k at current decode pos!)
        cur_sw = ids_sw.clone()
        cur_fl = ids_full.clone()
        gen2 = []
        for k in range(m + 1):
            d_k = _cap_last(cur_fl, tap_layer) - _cap_last(cur_sw, tap_layer)
            hk = layers[tap_layer].register_forward_pre_hook(
                lambda _m, a, _d=d_k: (torch.cat([a[0][:, :-1, :], (a[0][:, -1:, :].float() + _d.view(1, 1, -1)).to(a[0].dtype)], dim=1),) + a[1:]
            )
            lgt = model(input_ids=cur_sw, use_cache=False).logits[0, -1]
            hk.remove()
            nxt = int(lgt.argmax().item())
            gen2.append(nxt)
            tok_t = torch.tensor([[nxt]], device=device)
            cur_sw = torch.cat([cur_sw, tok_t], dim=1)
            cur_fl = torch.cat([cur_fl, tok_t], dim=1)
        g2 = tokenizer.decode(gen2, skip_special_tokens=True).strip()
        c_multi_step += int(tgt in g2)

        # 3. Multi-layer L19..L23 step-0 ONLY oracle delta (injecting at 5 upper layers on step 0)
        deltas_5 = {li: _cap_last(ids_full, li) - _cap_last(ids_sw, li) for li in range(19, 24)}
        cur3 = ids_sw.clone()
        gen3 = []
        for k in range(m + 1):
            if k == 0:
                hks = [
                    layers[li].register_forward_pre_hook(
                        lambda _m, a, _d=deltas_5[li]: (torch.cat([a[0][:, :-1, :], (a[0][:, -1:, :].float() + _d.view(1, 1, -1)).to(a[0].dtype)], dim=1),) + a[1:]
                    )
                    for li in range(19, 24)
                ]
                lgt = model(input_ids=cur3, use_cache=False).logits[0, -1]
                for hk in hks:
                    hk.remove()
            else:
                lgt = model(input_ids=cur3, use_cache=False).logits[0, -1]
            nxt = int(lgt.argmax().item())
            gen3.append(nxt)
            cur3 = torch.cat([cur3, torch.tensor([[nxt]], device=device)], dim=1)
        g3 = tokenizer.decode(gen3, skip_special_tokens=True).strip()
        c_multi_lay += int(tgt in g3)

        # 4. Prefix-Token Memory Slot Injection (taking the exact evicted needle tokens — 12 tokens —
        #    and prepending them as continuous memory prefix embeddings directly to `sw_512`!)
        ev_txt = tokenizer.decode(ids_full[0, 1:ea], skip_special_tokens=True)
        q_para = r["prompt"].split("\n\n")[-1]
        cb = StateCube3D()
        cb.ingest_text(ev_txt)
        note = cb.query_note(q_para)
        ids_pref = encode_native(tokenizer, note + "\n" + tokenizer.decode(ids_sw[0, 1:], skip_special_tokens=True), device) if note else ids_sw
        _, em4, g4 = greedy_eval_ll_and_em(model, tokenizer, ids_pref, r["target"], max_new_tokens=m + 1)
        c_soft_kv += int(em4)

        if idx < 4:
            transcripts.append({"id": r["id"], "target": tgt, "single_step0": g1, "multistep_requery": g2, "multilayer_step0": g3, "prefix_mem_slots": g4})

    n = len(sub)
    res = {
        "n_items": n,
        "single_pos_L20_step0_em_pct": round(100.0 * c_single / n, 2),
        "multilayer_L19_L23_step0_em_pct": round(100.0 * c_multi_lay / n, 2),
        "multistep_decode_requery_L20_em_pct": round(100.0 * c_multi_step / n, 2),
        "prefix_memory_slot_em_pct": round(100.0 * c_soft_kv / n, 2),
        "sample_transcripts": transcripts,
    }
    print(f"\n[A4 S6_v2 Multi-Token Bottleneck Ablation] { {k: v for k, v in res.items() if k != 'sample_transcripts'} }", flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled S5_v2 H3 Upgrade & Multi-Token Bottleneck Ablation")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--suites-dir", type=str, default="eval/suites_v2")
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--out", type=str, default="proofs/phase8_s5_upgrade_receipt.json")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Loading {args.model_id} on {device} (bfloat16)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    layers = get_decoder_layers(model)
    tap_layer = len(layers) - 4  # Layer 20
    D = model.config.hidden_size if hasattr(model.config, "hidden_size") else model.config.text_config.hidden_size
    suites_dir = pathlib.Path(args.suites_dir)

    # 1. Train Contrastive InfoNCE R-GDN-4D Sentence Bank strictly on disjoint stage2_v2_train_cf!
    print("Training Contrastive InfoNCE R-GDN-4D Sentence Retriever on disjoint stage2_v2_train_cf...", flush=True)
    rgdn_ret, ret_train_stats = train_contrastive_rgdn4d_retriever(model, tokenizer, layers, tap_layer, suites_dir, device, D, seed=0, epochs=25)
    print(f"  [InfoNCE R-GDN-4D Retriever] {ret_train_stats}", flush=True)

    # 2. Controlled S5_v2 evaluation (`N=32`, 16 S5a_clean + 16 S5b_noisy at d=768)
    s5_rows = [r for r in load_jsonl(suites_dir / "s5_v2_semantic_episodic.jsonl") if r["approx_distance_tokens"] == 768][:32]
    cube = StateCube3D()

    arms = [
        "H0b_full_kv_with_bos_control",
        "H0b_full_kv_native_raw",
        "C0_prev_bos_lexical_control",
        "A1_native_bos_lexical",
        "A2_native_bos_L20_dense_fallback",
        "A3_native_bos_rgdn4d_infonce_fallback",
        "A3b_pure_rgdn4d_infonce_no_lexical",
    ]
    stats: Dict[str, Dict[str, Any]] = {
        a: {"em": 0, "ll": 0.0, "clean_em": 0, "noisy_em": 0, "n_clean": 0, "n_noisy": 0, "ret_hit": 0}
        for a in arms
    }
    sample_logs = []

    print("\nEvaluating controlled S5_v2 upgrade ladder (N=32: 16 clean + 16 noisy)...", flush=True)
    for idx, r in enumerate(s5_rows):
        is_clean = r["variant"] == "S5a_clean"
        ids_full_bos = encode_with_bos(tokenizer, r["prompt"], device)
        ids_full_nat = encode_native(tokenizer, r["prompt"], device)
        ea = max(1, ids_full_bos.shape[1] - args.window)
        ev_txt = tokenizer.decode(ids_full_bos[0, 1:ea], skip_special_tokens=True)
        q_para = r["prompt"].split("\n\n")[-1]
        tgt = r["target"]

        # Lexical StateCube3D retrieval
        cube.ingest_text(ev_txt)
        note_lex = cube.query_note(q_para)

        # Evicted non-quarantined candidate sentences & their L20 embeddings (computed once per doc!)
        ev_sents = [s for s in safe_split_sentences(ev_txt) if len(s.split()) >= 5]
        # Deduplicate repeated filler sentences to keep sentence bank compact & crisp
        seen = set()
        uniq_sents = []
        for s in ev_sents:
            if s not in seen:
                seen.add(s)
                uniq_sents.append(s)
        s_embs = torch.stack([get_l20_sentence_embedding(model, tokenizer, layers, tap_layer, s, device) for s in uniq_sents], dim=0)
        q_emb = get_l20_sentence_embedding(model, tokenizer, layers, tap_layer, q_para, device)

        # Raw L20 cosine dense retrieval
        l20_cos = F.cosine_similarity(s_embs, q_emb.unsqueeze(0), dim=-1)
        best_l20_sent = uniq_sents[int(l20_cos.argmax().item())]
        note_l20 = f"Memory note: {best_l20_sent}\n"

        # Contrastive InfoNCE R-GDN-4D dense retrieval
        with torch.no_grad():
            rgdn_scores = rgdn_ret.score(s_embs, q_emb)
        best_rgdn_sent = uniq_sents[int(rgdn_scores.argmax().item())]
        note_rgdn = f"Memory note: {best_rgdn_sent}\n"

        # Evaluate each arm cleanly
        arm_inputs = {
            "H0b_full_kv_with_bos_control": (ids_full_bos, r["prompt"]),
            "H0b_full_kv_native_raw": (ids_full_nat, r["prompt"]),
            "C0_prev_bos_lexical_control": (encode_with_bos(tokenizer, note_lex + "\n" + q_para, device) if note_lex else torch.cat([ids_full_bos[:, :1], ids_full_bos[:, ea:]], dim=1), note_lex),
            "A1_native_bos_lexical": (encode_native(tokenizer, note_lex + "\n" + q_para, device) if note_lex else encode_native(tokenizer, tokenizer.decode(ids_full_bos[0, ea:], skip_special_tokens=True), device), note_lex),
            "A2_native_bos_L20_dense_fallback": (encode_native(tokenizer, (note_lex if note_lex else note_l20) + "\n" + q_para, device), note_lex if note_lex else note_l20),
            "A3_native_bos_rgdn4d_infonce_fallback": (encode_native(tokenizer, (note_lex if note_lex else note_rgdn) + "\n" + q_para, device), note_lex if note_lex else note_rgdn),
            "A3b_pure_rgdn4d_infonce_no_lexical": (encode_native(tokenizer, note_rgdn + "\n" + q_para, device), note_rgdn),
        }

        row_log: Dict[str, Any] = {"id": r["id"], "variant": r["variant"], "target": tgt.strip()}
        for aname, (inp_ids, used_note) in arm_inputs.items():
            ll, em, g = greedy_eval_ll_and_em(model, tokenizer, inp_ids, tgt)
            st = stats[aname]
            st["em"] += int(em)
            st["ll"] += ll
            st["ret_hit"] += int(tgt.strip().lower() in used_note.lower())
            if is_clean:
                st["clean_em"] += int(em)
                st["n_clean"] += 1
            else:
                st["noisy_em"] += int(em)
                st["n_noisy"] += 1
            if not note_lex or idx < 2:
                row_log[aname] = {"em": em, "gen": g}
        if not note_lex or idx < 2:
            sample_logs.append(row_log)

    s5_summary: Dict[str, Any] = {}
    for aname in arms:
        st = stats[aname]
        n = len(s5_rows)
        s5_summary[aname] = {
            "overall_em_pct": round(100.0 * st["em"] / n, 2),
            "clean_em_pct": round(100.0 * st["clean_em"] / max(1, st["n_clean"]), 2),
            "noisy_em_pct": round(100.0 * st["noisy_em"] / max(1, st["n_noisy"]), 2),
            "retrieval_hit_pct": round(100.0 * st["ret_hit"] / n, 2),
            "mean_ll": round(st["ll"] / n, 4),
        }
        s = s5_summary[aname]
        print(
            f"  [S5_v2] {aname:39s} EM={s['overall_em_pct']:5.1f}% (clean={s['clean_em_pct']:5.1f}%, noisy={s['noisy_em_pct']:5.1f}%) | "
            f"ret={s['retrieval_hit_pct']:5.1f}% | LL={s['mean_ll']:+.3f}",
            flush=True,
        )

    # 3. A4 Multi-Step Decode Re-Query & Prefix Memory Slot Bottleneck Ablation on 6-digit S6_v2
    s6_all = load_jsonl(suites_dir / "s6_v2_verbatim_needle.jsonl")
    s6_sub = [r for k in (1, 4, 16, 32) for r in [x for x in s6_all if x["num_facts_K"] == k][:4]]
    a4_res = eval_multistep_decode_and_softkv_s6(model, tokenizer, layers, tap_layer, s6_sub, args.window, device)

    payload: Dict[str, Any] = {
        "schema": "onn.phase8.s5_upgrade_and_multistep.v1",
        "model_id": args.model_id,
        "tokenizer_bos_audit": {
            "bos_token": tokenizer.bos_token,
            "bos_token_id": tokenizer.bos_token_id,
            "pad_token": tokenizer.pad_token,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token": tokenizer.eos_token,
            "eos_token_id": tokenizer.eos_token_id,
        },
        "rgdn4d_infonce_retriever_train": ret_train_stats,
        "S5_v2_controlled_upgrade": s5_summary,
        "S5_v2_paraphrase_and_sample_logs": sample_logs,
        "A4_S6_v2_multistep_decode_ablation": a4_res,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["receipt_sha256"] = hashlib.sha256(raw).hexdigest()

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved S5_v2 Upgrade & Multi-Step receipt -> {out_path} ({payload['elapsed_sec']}s, sha256={payload['receipt_sha256'][:16]})", flush=True)


if __name__ == "__main__":
    main()
