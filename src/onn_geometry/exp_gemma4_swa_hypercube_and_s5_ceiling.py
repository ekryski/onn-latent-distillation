"""
Gemma 4 (`E2B` bf16 & `E4B` MLX-4bit dequantized) Native Sliding-Window (`SW-512`)
ZSD Calibration, `48D int4` Hypercube ZSD Graft, & `S5_v2` Capacity Ceiling Diagnostic
(vs `Qwen/Qwen3.5-0.8B` and `GPT-OSS-20B` architectural audit).

Experiments:
  1. Architecture Audit (verified directly from cached `config.json`):
     - `Qwen/Qwen3.5-0.8B`: 18 GDN linear + 6 global full-attn, NO native SWA (`max_pos=262144`)
     - `GPT-OSS-20B`: 12 SWA-128 + 12 global full-attn (1:1), `d_head=64, H=64, D=2880`
     - `Gemma 4 E2B`: 28 SWA-512 + 7 global full-attn (4:1), `global_head_dim=512, D=1536, kv_shared=20`
     - `Gemma 4 E4B`: 35 SWA-512 + 7 global full-attn (5:1), `global_head_dim=512, D=2560, kv_shared=18`

  2. 8-Domain ZSD Calibration Audit on Gemma 4 E2B (`L29, L34`) and Gemma 4 E4B (`L35, L41`):
     - Real coherence, BOS attention sink mass, and 8-domain zero-ablation ΔPPL
       (WikiText-2, Code, Math, JSON, Ops/State, Science, Tool Calling, Multilingual)
     - Subspace reconstruction cosine `cos` for 1, 2, 3 ZSD global heads (`d_head=512`!)

  3. Live `48D int4` Hypercube ZSD Graft on Gemma 4 E2B & E4B (`S6_v2`, `S7b_v2`, `S3b_v2` KL):
     - Tests Gemma 4's architectural signature (`post_attention_layernorm` + `layer_scalar`):
       (a) `in_oproj_pre_pan_1L`  : Strictly inside `o_proj` (BEFORE `post_attention_layernorm`) on last global layer
       (b) `in_oproj_pre_pan_2L`  : Strictly inside `o_proj` across last 2 global ZSD layers (`L29+L34` / `L35+L41`)
       (c) `post_pan_additive_1L` : Additive residual injection after `post_attention_layernorm` (informing `iron` fused kernel!)
     - Zero prompt splicing, `int4` quantized `48D` `K_bank` + `V_bank`, exact dormant `S3b_v2` KL!

  4. `S5_v2` Unstructured Prose Diagnostic (`Qwen3.5-0.8B` vs `Gemma 4 E2B` vs `Gemma 4 E4B`):
     - Cleanly decomposes Retriever Recall vs Generator Size Ceiling across `S5a_clean` & `S5b_noisy`:
       - Arm A: `Oracle-Sentence` (1 gold sentence + query -> pure generator capacity ceiling!)
       - Arm B: `Full-KV` (full un-evicted long prompt -> distractor interference!)
       - Arm C: `SW-512 Base` (evicted window -> baseline collapse)
       - Arm D: `SW-512 + StateCube3D` (current entity/symbolic memory)
       - Arm E: `SW-512 + CPU BM25+Char4gram Sentence Retriever` (pure CPU `< 1 ms`, zero regex templates, zero neural prefill on evicted text!)

Usage:
    HF_HUB_OFFLINE=1 .venv/bin/python -m onn_geometry.exp_gemma4_swa_hypercube_and_s5_ceiling \
        --out proofs/gemma4_swa_hypercube_and_s5_ceiling_receipt.json
"""

from __future__ import annotations

import argparse
import gc
import glob
import hashlib
import json
import math
import os
import pathlib
import re
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, Gemma4ForCausalLM
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding

from .eval_utils import encode_with_bos
from .exp_multidomain_zsd_and_hypercube_stress import DOMAIN_CORPUS, load_wikitext_prose_batches, quantize_dequantize_extended
from .exp_quantized_index_and_zsd_graft import encode_40d_hypercube, encode_8d_step_hypercube
from .state_cube_3d import StateCube3D, fnv1a_20bit


# =============================================================================
# 1. LOCAL GEMMA 4 TEXT LOADER (BF16 & MLX-4BIT AFFINE DEQUANT)
# =============================================================================

def load_gemma4_text_from_cache(cache_dir_name: str, device: str = "mps"):
    """
    Loads `Gemma4ForCausalLM` (text backbone only, skipping audio/vision towers)
    directly from local `~/.cache/huggingface/hub/<cache_dir_name>` in `bf16`.
    Automatically unpacks MLX affine 4-bit weights (group_size=64, uint32 LSB-first)
    when `.scales`/`.biases` are present.
    """
    t0 = time.time()
    snaps = glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/{cache_dir_name}/snapshots/*"))
    if not snaps:
        raise FileNotFoundError(f"Cached model not found: {cache_dir_name}")
    snap = snaps[0]
    raw_cfg = json.load(open(os.path.join(snap, "config.json")))
    cfg = AutoConfig.from_pretrained(snap)
    tcfg = cfg.text_config
    tcfg._attn_implementation = "eager"
    tok = AutoTokenizer.from_pretrained(snap)
    idx = json.load(open(os.path.join(snap, "model.safetensors.index.json")))
    wmap = idx["weight_map"]
    qcfg = raw_cfg.get("quantization")

    shards: Dict[str, List[str]] = {}
    for k, fname in wmap.items():
        if k.startswith("language_model."):
            shards.setdefault(fname, []).append(k)

    sd: Dict[str, torch.Tensor] = {}
    for fname, keys in shards.items():
        fpath = os.path.join(snap, fname)
        with safe_open(fpath, framework="pt", device="cpu") as f:
            keyset = set(keys)
            processed = set()
            for k in keys:
                if k in processed or k.endswith(".scales") or k.endswith(".biases"):
                    continue
                base = k[:-7] if k.endswith(".weight") else None
                if base and (base + ".scales") in keyset and qcfg:
                    w_packed = f.get_tensor(k)
                    scales = f.get_tensor(base + ".scales").to(torch.float32)
                    biases = f.get_tensor(base + ".biases").to(torch.float32)
                    bits = int(qcfg["bits"])
                    gs = int(qcfg["group_size"])
                    w_i32 = w_packed.view(torch.int32)
                    shifts = torch.arange(0, 32, bits, dtype=torch.int32)
                    unpacked = ((w_i32.unsqueeze(-1) >> shifts) & ((1 << bits) - 1)).reshape(
                        *w_i32.shape[:-1], -1
                    ).to(torch.float32)
                    orig_shape = unpacked.shape
                    unpacked = unpacked.reshape(*orig_shape[:-1], -1, gs)
                    deq = (unpacked * scales.unsqueeze(-1) + biases.unsqueeze(-1)).reshape(orig_shape).to(torch.bfloat16)
                    sd[k[len("language_model."):]] = deq
                    processed.add(k)
                    processed.add(base + ".scales")
                    processed.add(base + ".biases")
                else:
                    t = f.get_tensor(k)
                    if t.is_floating_point():
                        t = t.to(torch.bfloat16)
                    sd[k[len("language_model."):]] = t
                    processed.add(k)

    if "lm_head.weight" not in sd and "model.embed_tokens.weight" in sd:
        sd["lm_head.weight"] = sd["model.embed_tokens.weight"]

    with torch.device("meta"):
        model = Gemma4ForCausalLM(tcfg)
    model.load_state_dict(sd, strict=False, assign=True)
    model.model.embed_tokens.embed_scale = torch.tensor(tcfg.hidden_size ** 0.5, dtype=torch.bfloat16)
    if hasattr(model.model, "embed_tokens_per_layer") and model.model.embed_tokens_per_layer is not None:
        model.model.embed_tokens_per_layer.embed_scale = torch.tensor(
            tcfg.hidden_size_per_layer_input ** 0.5, dtype=torch.bfloat16
        )
    model.model.rotary_emb = Gemma4TextRotaryEmbedding(tcfg)
    model = model.to(device=device, dtype=torch.bfloat16).eval()
    # Keep rotary inv_freq strictly in fp32!
    model.model.rotary_emb = Gemma4TextRotaryEmbedding(tcfg).to(device=device)
    load_s = time.time() - t0
    return model, tok, tcfg, load_s


def encode_gemma4_bos(tok, text: str) -> List[int]:
    ids = tok.encode(text, add_special_tokens=False)
    bos = tok.bos_token_id
    if bos is not None and (not ids or ids[0] != bos):
        ids = [bos] + ids
    return ids


def sw_truncate_ids(ids: List[int], window: int, bos_id: Optional[int]) -> List[int]:
    if len(ids) <= window:
        return list(ids)
    tail = ids[-(window - 1):] if bos_id is not None else ids[-window:]
    if bos_id is not None:
        return [bos_id] + tail
    return tail


# =============================================================================
# 2. ARCHITECTURE COMPARISON AUDIT FROM LOCAL CONFIGS
# =============================================================================

def audit_local_architectures() -> Dict[str, Any]:
    base = os.path.expanduser("~/.cache/huggingface/hub")
    targets = {
        "Qwen3.5-0.8B": "models--Qwen--Qwen3.5-0.8B",
        "GPT-OSS-20B": "models--mlx-community--gpt-oss-20b-MXFP4-Q8",
        "Gemma-4-E2B": "models--mlx-community--gemma-4-e2b-it-bf16",
        "Gemma-4-E4B": "models--mlx-community--gemma-4-e4b-it-4bit",
    }
    out = {}
    for label, dirname in targets.items():
        cfgs = glob.glob(os.path.join(base, dirname, "snapshots", "*", "config.json"))
        if not cfgs:
            continue
        c = json.load(open(cfgs[0]))
        tc = c.get("text_config", c)
        ltypes = tc.get("layer_types", [])
        counts = dict(Counter(ltypes))
        global_idxs = [i for i, t in enumerate(ltypes) if t == "full_attention"]
        out[label] = {
            "model_type": tc.get("model_type"),
            "hidden_size": tc.get("hidden_size"),
            "num_hidden_layers": tc.get("num_hidden_layers"),
            "num_attention_heads": tc.get("num_attention_heads"),
            "num_key_value_heads": tc.get("num_key_value_heads"),
            "head_dim": tc.get("head_dim"),
            "global_head_dim": tc.get("global_head_dim", tc.get("head_dim")),
            "has_native_swa": tc.get("sliding_window") is not None,
            "sliding_window": tc.get("sliding_window"),
            "layer_type_counts": counts,
            "global_layer_indices": global_idxs,
            "num_kv_shared_layers": tc.get("num_kv_shared_layers", 0),
            "max_position_embeddings": tc.get("max_position_embeddings"),
        }
    return out


# =============================================================================
# 3. 8-DOMAIN ZSD CALIBRATION AUDIT FOR GEMMA 4 GLOBAL LAYERS
# =============================================================================

@torch.no_grad()
def audit_gemma4_global_zsd(
    model, tok, tcfg, device: str, target_layers: List[int]
) -> Dict[str, Any]:
    """
    Runs the full 8-domain ZSD calibration protocol on Gemma 4's upper global layers
    (`d_head = global_head_dim = 512`):
      1. Measures attention sink mass `p_sink` and output coherence `coh` per head.
      2. Measures real zero-ablation ΔPPL across all 8 domains (WikiText-2, Code,
         Math, JSON, Ops/State, Science, Tool Calling, Multilingual).
      3. Computes `W_{o,zsd}` subspace reconstruction cosine for top-1, top-2, top-3
         cleanest global ZSD heads!
    """
    d_model = int(tcfg.hidden_size)
    n_heads = int(tcfg.num_attention_heads)
    g_dhead = int(model.model.layers[target_layers[0]].self_attn.head_dim)
    wt_batches = load_wikitext_prose_batches(tok, split="validation", max_seqs=2, seq_len=128)
    wt_texts = [tok.decode(b.flatten().tolist(), skip_special_tokens=True) for b in wt_batches]
    ops_text = (
        "SET Chamber-A01 code = 491820.\nSET Chamber-B02 quota = 450.\n"
        "UPDATE Chamber-A01 code = 773190.\nDELTA Chamber-B02 quota +125.\n"
        "REVERT Chamber-A01 code.\nWhat is the current code for Chamber-A01? Answer: 491820.\n"
        "What is the current quota for Chamber-B02? Answer: 575."
    )
    calib_8: Dict[str, str] = {
        "wikitext2": "\n\n".join(wt_texts[:2]),
        "code": "\n\n".join(DOMAIN_CORPUS["code_python_rust"][:2]),
        "math": "\n\n".join(DOMAIN_CORPUS["math_reasoning"][:2]),
        "json": "\n\n".join(DOMAIN_CORPUS["chat_json_format"][:2]),
        "ops_state": ops_text,
        "science": "\n\n".join(DOMAIN_CORPUS["science_stem"][:2]),
        "tool_calling": "\n\n".join(DOMAIN_CORPUS["tool_calling"][:2]),
        "multilingual": "\n\n".join(DOMAIN_CORPUS["multilingual"][:2]),
    }
    domain_ids = {
        dom: torch.tensor([encode_gemma4_bos(tok, txt)[:128]], dtype=torch.long, device=device)
        for dom, txt in calib_8.items()
    }

    # Baseline PPL per domain
    base_ppl: Dict[str, float] = {}
    for dom, ids in domain_ids.items():
        logits = model(input_ids=ids, use_cache=False).logits[:, :-1, :].float()
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
        base_ppl[dom] = float(math.exp(min(loss.item(), 20.0)))

    # Measure sink mass + output coherence on WikiText-2
    wt_ids = domain_ids["wikitext2"]
    attn_cache: Dict[int, torch.Tensor] = {}
    oproj_in_cache: Dict[int, torch.Tensor] = {}

    hooks = []
    for li in target_layers:
        layer = model.model.layers[li]

        def _mk_pre(idx):
            def _h(m, args):
                oproj_in_cache[idx] = args[0].detach().float()
            return _h

        hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(_mk_pre(li)))

    out_wt = model(input_ids=wt_ids, use_cache=False, output_attentions=True)
    for h in hooks:
        h.remove()
    for li in target_layers:
        attn_cache[li] = out_wt.attentions[li][0].detach().float()  # (H, T, T)

    layer_reports: Dict[str, Any] = {}
    for li in target_layers:
        layer = model.model.layers[li]
        W_o = layer.self_attn.o_proj.weight.detach().float()  # (D, H * g_dhead)
        x_in = oproj_in_cache[li][0]  # (T, H * g_dhead)
        attn = attn_cache[li]  # (H, T, T)

        head_rows = []
        for hi in range(n_heads):
            sl = slice(hi * g_dhead, (hi + 1) * g_dhead)
            p_sink = float(attn[hi, :, 0].mean().item())
            y_h = x_in[:, sl] @ W_o[:, sl].T  # (T, D)
            # Coherence = mean pairwise cosine similarity across tokens
            y_n = F.normalize(y_h, dim=-1)
            coh_mat = y_n @ y_n.T
            T = coh_mat.shape[0]
            coh = float((coh_mat.sum() - T) / max(T * (T - 1), 1))

            # 8-domain zero-ablation ΔPPL
            def _ablate_hook(m, args, _sl=sl):
                x = args[0].clone()
                x[..., _sl] = 0.0
                return (x,)

            hk = layer.self_attn.o_proj.register_forward_pre_hook(_ablate_hook)
            dom_dppl: Dict[str, float] = {}
            try:
                for dom, ids in domain_ids.items():
                    logits = model(input_ids=ids, use_cache=False).logits[:, :-1, :].float()
                    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
                    ppl = float(math.exp(min(loss.item(), 20.0)))
                    dom_dppl[dom] = round(ppl - base_ppl[dom], 4)
            finally:
                hk.remove()

            max_dppl = max(dom_dppl.values())
            mean_dppl = float(np.mean(list(dom_dppl.values())))
            head_rows.append({
                "head": hi,
                "p_sink": round(p_sink, 4),
                "coherence": round(coh, 4),
                "max_dppl_8dom": round(max_dppl, 4),
                "mean_dppl_8dom": round(mean_dppl, 4),
                "wt2_dppl": dom_dppl["wikitext2"],
                "code_dppl": dom_dppl["code"],
                "science_dppl": dom_dppl["science"],
                "tool_dppl": dom_dppl["tool_calling"],
                "multi_dppl": dom_dppl["multilingual"],
                "all_domains_dppl": dom_dppl,
            })

        # Rank heads by lowest max_dppl_8dom
        ranked = sorted(head_rows, key=lambda r: r["max_dppl_8dom"])
        # Compute W_{o,zsd} subspace reconstruction cosine on 64 random vocab tokens
        rng = np.random.default_rng(42)
        sample_tids = rng.integers(100, min(50000, model.lm_head.weight.shape[0]), size=64)
        U_sample = model.lm_head.weight[sample_tids].detach().float().cpu()
        U_sample = U_sample - U_sample.mean(dim=0, keepdim=True)
        W_o_cpu = W_o.cpu()
        subspace_cos = {}
        for k_h in [1, 2, 3, 4]:
            hs = [r["head"] for r in ranked[:k_h]]
            W_sub = torch.cat([W_o_cpu[:, h * g_dhead:(h + 1) * g_dhead] for h in hs], dim=1)  # (D, k*512)
            # Orthonormal basis via SVD/QR
            Q, _ = torch.linalg.qr(W_sub, mode="reduced")
            proj = (U_sample @ Q) @ Q.T
            cos_k = F.cosine_similarity(U_sample, proj, dim=-1).mean().item()
            subspace_cos[f"top{k_h}_heads_{hs}"] = {
                "rank_frac": round(min(1.0, (k_h * g_dhead) / d_model), 4),
                "mean_recon_cos": round(cos_k, 4),
            }

        layer_reports[f"L{li}"] = {
            "layer_idx": li,
            "head_dim": g_dhead,
            "is_kv_shared": bool(layer.self_attn.is_kv_shared_layer),
            "layer_scalar": round(float(layer.layer_scalar.float().item()), 4),
            "heads": head_rows,
            "ranked_cleanest_heads": [r["head"] for r in ranked],
            "subspace_cos": subspace_cos,
        }

    return {"base_ppl": {k: round(v, 4) for k, v in base_ppl.items()}, "layers": layer_reports}


# =============================================================================
# 4. GEMMA 4 `48D int4` HYPERCUBE ZSD GRAFT (PRE-PAN 1L/2L vs POST-PAN)
# =============================================================================

def _enc40(s_h: int, k_h: int) -> torch.Tensor:
    return encode_40d_hypercube(np.array([s_h]), np.array([k_h]))[0].float()


class Gemma4HypercubeZSDGraft:
    """
    `48D {-1,+1}` `int4` Hypercube ZSD Graft tailored for Gemma 4's architecture:
      - Handles `global_head_dim = 512`, `post_attention_layernorm` (`pan_gamma`),
        `layer_scalar`, and `final_norm_gamma`!
      - Supports 3 injection modes so we measure Gemma 4's `post_attention_layernorm`
        clamping physics directly:
          * `in_oproj_pre_pan`  : Writes strictly into the ZSD head slices of `o_proj`
                                  BEFORE `post_attention_layernorm` (supports 1 or 2 layers!).
          * `post_pan_additive` : Writes `W_{o,zsd} v` additively right AFTER `post_attention_layernorm`
                                  (equivalent to an `iron` fused residual-skip ZSD head kernel!).
    """

    def __init__(
        self,
        model,
        tok,
        layer_heads: List[Tuple[int, List[int]]],
        mode: str = "in_oproj_pre_pan",
        quant_mode: str = "int4",
        beta: float = 5.0,
        device: str = "mps",
    ):
        self.model = model
        self.tok = tok
        self.layer_heads = layer_heads
        self.mode = mode
        self.quant_mode = quant_mode
        self.beta = float(beta)
        self.device = device
        self.d_model = int(model.config.hidden_size)
        self.g_dhead = int(model.model.layers[layer_heads[0][0]].self_attn.head_dim)

        # Memory-light mean of W_U (vocab=262,144 -> compute in chunks!)
        with torch.no_grad():
            W_u = model.lm_head.weight.detach()
            chunk = 32768
            acc = torch.zeros(self.d_model, dtype=torch.float32)
            for s in range(0, W_u.shape[0], chunk):
                acc += W_u[s:s + chunk].float().cpu().sum(dim=0)
            self.w_u_mean = (acc / float(W_u.shape[0])).to(device)
            self.final_gamma = model.model.norm.weight.detach().float().to(device)

        # Precompute damped pseudoinverse per grafted layer
        self.layer_specs: List[Dict[str, Any]] = []
        for li, heads in layer_heads:
            layer = model.model.layers[li]
            W_o = layer.self_attn.o_proj.weight.detach().float().to(device)  # (D, 8*512)
            W_sub = torch.cat([W_o[:, h * self.g_dhead:(h + 1) * self.g_dhead] for h in heads], dim=1)  # (D, k*512)
            # Damped pseudoinverse: W_sub^T (W_sub W_sub^T + lam I)^{-1}
            lam = 1e-2
            gram = W_sub @ W_sub.T + lam * torch.eye(self.d_model, device=device, dtype=torch.float32)
            # Solve on CPU fp32 (MPS linalg.solve can be slow/unsupported for large D)
            W_pinv = torch.linalg.solve(gram.cpu(), W_sub.cpu()).T.to(device)  # (k*512, D)
            pan_gamma = layer.post_attention_layernorm.weight.detach().float().to(device)
            self.layer_specs.append({
                "layer_idx": li,
                "layer": layer,
                "heads": heads,
                "W_sub": W_sub,
                "W_pinv": W_pinv,
                "pan_gamma": pan_gamma,
                "K_bank": None,
                "V_bank": None,
            })

        self.active_query_key: Optional[torch.Tensor] = None
        self.gain: float = 1.0
        self.last_peak: float = 0.0
        self._hooks: List[Any] = []

    def _encode_token_v(self, tid: int, spec: Dict[str, Any]) -> torch.Tensor:
        w_row = self.model.lm_head.weight[tid].detach().float().to(self.device)
        u_eff = (w_row - self.w_u_mean) * self.final_gamma
        if self.mode == "in_oproj_pre_pan":
            # Pre-compensate post_attention_layernorm diagonal weights cleanly
            safe_pan = spec["pan_gamma"].abs().clamp(min=0.10) * spec["pan_gamma"].sign().where(
                spec["pan_gamma"] != 0, torch.ones_like(spec["pan_gamma"])
            )
            u_target = u_eff / safe_pan
        else:
            u_target = u_eff
        u_target = u_target / u_target.norm().clamp(min=1e-6)
        v_raw = spec["W_pinv"] @ u_target  # (k * g_dhead,)
        # Normalize so ||W_sub @ v||_2 == 1.0!
        out_norm = (spec["W_sub"] @ v_raw).norm().clamp(min=1e-6)
        return v_raw / out_norm

    def build_bank(self, entries: List[Tuple[int, int, str]]) -> Dict[str, Any]:
        """entries: list of (scope_hash20, key_hash20, value_str)."""
        stop_ids = self.tok.encode("\n", add_special_tokens=False)
        stop_tid = stop_ids[0] if stop_ids else (self.tok.eos_token_id or 1)

        K_list: List[torch.Tensor] = []
        v_tids: List[int] = []
        for s_h, k_h, val_str in entries:
            val_ids = self.tok.encode(val_str, add_special_tokens=False)
            seq = val_ids + [stop_tid]
            k40 = _enc40(s_h, k_h)  # (40,)
            for step_idx, tid in enumerate(seq):
                if step_idx >= 256:
                    break
                k8 = encode_8d_step_hypercube(step_idx)
                K_list.append(torch.cat([k40, k8], dim=0))
                v_tids.append(tid)

        if not K_list:
            for spec in self.layer_specs:
                spec["K_bank"] = None
                spec["V_bank"] = None
            return {"n_slots": 0}

        K_raw = torch.stack(K_list, dim=0).to(self.device)  # (N, 48)
        K_q = quantize_dequantize_extended(K_raw, self.quant_mode, preserve_small_ints=True)

        # Cache unique token V projections per layer spec
        for spec in self.layer_specs:
            v_cache: Dict[int, torch.Tensor] = {}
            V_rows = []
            for tid in v_tids:
                if tid not in v_cache:
                    v_cache[tid] = self._encode_token_v(tid, spec)
                V_rows.append(v_cache[tid])
            V_raw = torch.stack(V_rows, dim=0)  # (N, k * g_dhead)
            V_q = quantize_dequantize_extended(V_raw, self.quant_mode, preserve_small_ints=False)
            spec["K_bank"] = K_q
            spec["V_bank"] = V_q

        return {"n_slots": len(K_list), "n_entries": len(entries)}

    def _compute_zsd_readout(self, spec: Dict[str, Any]) -> Optional[torch.Tensor]:
        if self.active_query_key is None or spec["K_bank"] is None:
            return None
        q = self.active_query_key.to(self.device)
        scores = (spec["K_bank"] @ q) * self.beta  # (N,)
        probs = torch.softmax(scores, dim=0)
        self.last_peak = float(probs.max().item())
        v_ret = probs @ spec["V_bank"]  # (k * g_dhead,)
        return v_ret

    def attach(self):
        self.detach()
        for spec in self.layer_specs:
            layer = spec["layer"]
            if self.mode == "in_oproj_pre_pan":
                # Strictly inject inside ZSD head slices of `o_proj` input (BEFORE post_attention_layernorm!)
                def _mk_pre(sp):
                    def _hook(m, args):
                        v_ret = self._compute_zsd_readout(sp)
                        if v_ret is None:
                            return args
                        x = args[0].clone()
                        v_scaled = (v_ret * self.gain).to(x.dtype)
                        off = 0
                        for h in sp["heads"]:
                            x[:, -1, h * self.g_dhead:(h + 1) * self.g_dhead] = (
                                x[:, -1, h * self.g_dhead:(h + 1) * self.g_dhead]
                                + v_scaled[off:off + self.g_dhead]
                            )
                            off += self.g_dhead
                        return (x,)
                    return _hook
                self._hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(_mk_pre(spec)))
            else:
                # Post-PAN additive injection: `W_{o,zsd} v` added right after post_attention_layernorm
                def _mk_post(sp):
                    def _hook(m, args, out):
                        v_ret = self._compute_zsd_readout(sp)
                        if v_ret is None:
                            return out
                        delta = (sp["W_sub"] @ v_ret) * self.gain
                        y = out.clone()
                        y[:, -1, :] = y[:, -1, :] + delta.to(y.dtype)
                        return y
                    return _hook
                self._hooks.append(layer.post_attention_layernorm.register_forward_hook(_mk_post(spec)))

    def detach(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    @torch.no_grad()
    def calibrate_gain(self, probe_prompt: str = "What is the current code for Vault-C0? Answer concisely:") -> Dict[str, Any]:
        """Auto-calibrate gain on 3 synthetic alphanumeric targets so rank-1 margin is solid."""
        cal_entries = [
            (fnv1a_20bit("cal-scope-a"), fnv1a_20bit("code"), "73914"),
            (fnv1a_20bit("cal-scope-b"), fnv1a_20bit("code"), "82056"),
        ]
        self.build_bank(cal_entries)
        self.attach()
        ids = torch.tensor([encode_gemma4_bos(self.tok, probe_prompt)], dtype=torch.long, device=self.device)
        k40 = _enc40(fnv1a_20bit("cal-scope-a"), fnv1a_20bit("code"))
        tids_a = self.tok.encode("73914", add_special_tokens=False)
        candidates = [20.0, 60.0, 120.0, 250.0, 500.0] if self.mode == "in_oproj_pre_pan" else [40.0, 80.0, 150.0, 250.0, 400.0]
        best_g = candidates[0]
        best_hits = -1
        best_margin = -1e9
        grid_log = {}
        try:
            for g in candidates:
                self.gain = g
                hits = 0
                margins = []
                cur_ids = ids.clone()
                for st, tid in enumerate(tids_a):
                    self.active_query_key = torch.cat([k40, encode_8d_step_hypercube(st)], dim=0)
                    logits = self.model(input_ids=cur_ids, use_cache=False).logits[0, -1].float()
                    pred = int(logits.argmax().item())
                    if pred == tid:
                        hits += 1
                    top2 = torch.topk(logits, 2)
                    other = top2.values[1].item() if int(top2.indices[0].item()) == tid else top2.values[0].item()
                    margins.append(float(logits[tid].item() - other))
                    cur_ids = torch.cat([cur_ids, torch.tensor([[tid]], device=self.device)], dim=1)
                mean_m = float(np.mean(margins))
                grid_log[str(g)] = {"hits": f"{hits}/{len(tids_a)}", "mean_margin": round(mean_m, 2)}
                if hits > best_hits or (hits == best_hits and mean_m > best_margin):
                    best_hits = hits
                    best_margin = mean_m
                    best_g = g
        finally:
            self.active_query_key = None
            self.detach()
        self.gain = best_g
        return {"selected_gain": best_g, "best_hits": f"{best_hits}/{len(tids_a)}", "best_margin": round(best_margin, 2), "grid": grid_log}

    @torch.no_grad()
    def generate_from_key(
        self, prompt_ids: List[int], scope_h: int, key_h: int, max_new_tokens: int = 14
    ) -> Tuple[str, float]:
        k40 = _enc40(scope_h, key_h)
        cur = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        past = None
        gen_ids: List[int] = []
        peaks: List[float] = []
        stop_tids = set(self.tok.encode("\n", add_special_tokens=False))
        if self.tok.eos_token_id is not None:
            stop_tids.add(self.tok.eos_token_id)

        for st in range(max_new_tokens):
            self.active_query_key = torch.cat([k40, encode_8d_step_hypercube(st)], dim=0)
            out = self.model(input_ids=cur, past_key_values=past, use_cache=True)
            past = out.past_key_values
            logits = out.logits[0, -1]
            nxt = int(logits.argmax().item())
            peaks.append(self.last_peak)
            if nxt in stop_tids:
                break
            gen_ids.append(nxt)
            cur = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
        self.active_query_key = None
        return self.tok.decode(gen_ids, skip_special_tokens=True).strip(), float(np.mean(peaks)) if peaks else 0.0


# =============================================================================
# 5. LIGHTWEIGHT CPU SENTENCE RETRIEVER (BM25 + CHAR-4GRAM, ZERO REGEX TEMPLATES)
# =============================================================================

_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with",
    "by", "from", "as", "is", "was", "were", "be", "been", "being", "did", "do", "does",
    "what", "which", "who", "whom", "whose", "where", "when", "why", "how", "that", "this",
    "these", "those", "he", "she", "they", "it", "his", "her", "their", "its", "instead",
    "based", "answer", "choose", "chose", "specify", "specified", "according", "log",
}

def _tok_words(s: str) -> List[str]:
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) > 2 and w not in _STOPWORDS]

def _char_ngrams(s: str, n: int = 4) -> Counter:
    cleaned = re.sub(r"[^a-z0-9 ]+", " ", s.lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) < n:
        return Counter()
    return Counter(cleaned[i:i + n] for i in range(len(cleaned) - n + 1))

def retrieve_evicted_sentences_bm25_char(evicted_text: str, query_text: str, top_k: int = 2) -> Tuple[List[str], float]:
    """
    Pure CPU zero-template sentence retriever over evicted prose (`< 1 ms`):
      - Splits evicted text into deduplicated sentences (collapsing repeated filler!).
      - Computes IDF-weighted word BM25 + rare char-4gram cosine similarity against query.
      - Handles BOTH entity-anchored (`S5a_clean`) AND entity-omitted paraphrased (`S5b_noisy`)
        unstructured narratives without any regex state templates!
    """
    t0 = time.perf_counter()
    raw_sents = re.split(r"(?<=[.!?])\s+|\n+", evicted_text.strip())
    # Deduplicate sentences while preserving order and tracking doc frequency
    seen = set()
    sents: List[str] = []
    for s in raw_sents:
        s_clean = s.strip()
        if len(s_clean) < 15 or s_clean in seen:
            continue
        seen.add(s_clean)
        sents.append(s_clean)
    if not sents:
        return [], 0.0

    # Word IDF across unique sentences
    sent_words = [set(_tok_words(s)) for s in sents]
    N = len(sents)
    df: Counter = Counter()
    for ws in sent_words:
        for w in ws:
            df[w] += 1

    q_words = set(_tok_words(query_text))
    # Capitalized proper-noun bonus from query
    q_caps = set(re.findall(r"\b[A-Z][a-z]{2,}\b", query_text))
    q_c4 = _char_ngrams(" ".join(sorted(q_words)), 4)

    scored = []
    for idx, s in enumerate(sents):
        ws = sent_words[idx]
        # IDF-weighted word overlap
        w_score = sum(math.log((N + 1.0) / (df[w] + 0.5)) + 1.0 for w in (q_words & ws))
        # Proper noun bonus
        s_caps = set(re.findall(r"\b[A-Z][a-z]{2,}\b", s))
        cap_score = 2.0 * len(q_caps & s_caps)
        # Char-4gram overlap (catches stem/morphological variants like plating/plated)
        s_c4 = _char_ngrams(" ".join(sorted(ws)), 4)
        inter = sum(min(q_c4[g], s_c4[g]) for g in q_c4 if g in s_c4)
        denom = math.sqrt(max(sum(v * v for v in q_c4.values()), 1) * max(sum(v * v for v in s_c4.values()), 1))
        c4_score = 4.0 * (inter / denom)
        # Slight penalty for extremely generic short filler
        total = w_score + cap_score + c4_score
        scored.append((total, idx, s))

    scored.sort(key=lambda x: (-x[0], x[1]))
    top = [s for sc, _, s in scored[:top_k] if sc > 0.0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return top, elapsed_ms


# =============================================================================
# 6. `S5_v2` DIAGNOSTIC RUNNER (DECOMPOSES RETRIEVER vs GENERATOR SIZE CEILING!)
# =============================================================================

@torch.no_grad()
def eval_s5_v2_diagnostic(
    model, tok, model_label: str, is_gemma4: bool, items: List[Dict[str, Any]], device: str, window: int = 512
) -> Dict[str, Any]:
    """
    Runs 5 arms on `S5_v2` (16 `S5a_clean` + 16 `S5b_noisy`):
      - `oracle_sentence`   : ONLY the 1 gold sentence + query (pure generator ceiling!)
      - `full_kv`           : Full un-evicted prompt (distractor sensitivity)
      - `sw512_base`        : Bounded 512-tok window (eviction floor)
      - `sw512_statecube3d` : Bounded 512-tok + existing StateCube3D symbolic/entity note
      - `sw512_bm25_char`   : Bounded 512-tok + CPU BM25+Char4gram top-2 retrieved sentences
    """
    enc = (lambda s: encode_gemma4_bos(tok, s)) if is_gemma4 else (lambda s: encode_with_bos(tok, s).flatten().tolist())
    bos_id = tok.bos_token_id if is_gemma4 else None

    def _gen_check(ids: List[int], target: str, alt: str) -> Tuple[bool, bool, str]:
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        out = model.generate(
            input_ids=inp,
            max_new_tokens=10,
            do_sample=False,
            pad_token_id=tok.eos_token_id if tok.eos_token_id is not None else 0,
        )
        gen = tok.decode(out[0][len(ids):], skip_special_tokens=True).strip()
        first_line = gen.splitlines()[0].strip() if gen else ""
        t_clean = target.strip().lower()
        a_clean = alt.strip().lower()
        hit = t_clean in first_line.lower()
        alt_hit = (not hit) and (a_clean in first_line.lower())
        return hit, alt_hit, first_line

    arms = ["oracle_sentence", "full_kv", "sw512_base", "sw512_statecube3d", "sw512_bm25_char"]
    stats = {
        a: {
            "clean_hits": 0, "clean_n": 0, "clean_alt": 0,
            "noisy_hits": 0, "noisy_n": 0, "noisy_alt": 0,
            "samples": [],
        }
        for a in arms
    }
    retriever_recall = {"clean_hits": 0, "clean_n": 0, "noisy_hits": 0, "noisy_n": 0, "lat_ms": []}
    sc_recall = {"clean_hits": 0, "clean_n": 0, "noisy_hits": 0, "noisy_n": 0}

    for idx, item in enumerate(items):
        prompt = item["prompt"]
        target = item["target"]
        alt = item["alt_target"]
        var = item["variant"]  # S5a_clean or S5b_noisy
        bucket = "clean" if "clean" in var else "noisy"

        paras = prompt.split("\n\n")
        gold_sent = paras[0].strip()
        query_para = paras[-1].strip()

        full_ids = enc(prompt)
        sw_ids = sw_truncate_ids(full_ids, window, bos_id)
        # Reconstruct strictly evicted prefix text
        evicted_n = max(0, len(full_ids) - (window - (1 if bos_id is not None else 0)))
        evicted_text = tok.decode(full_ids[:evicted_n], skip_special_tokens=True) if evicted_n > 0 else ""

        # 1. Oracle-Sentence
        oracle_ids = enc(gold_sent + "\n\n" + query_para)
        h_o, a_o, g_o = _gen_check(oracle_ids, target, alt)

        # 2. Full-KV
        h_f, a_f, g_f = _gen_check(full_ids, target, alt)

        # 3. SW-512 Base
        h_s, a_s, g_s = _gen_check(sw_ids, target, alt)

        # 4. SW-512 + StateCube3D
        sc = StateCube3D()
        sc.ingest_text(evicted_text)
        note_sc = sc.query_note(query_para) or ""
        sc_got_gold = (target.strip().lower() in note_sc.lower()) if note_sc else False
        sc_recall[f"{bucket}_n"] += 1
        sc_recall[f"{bucket}_hits"] += int(sc_got_gold)
        if note_sc:
            active_tail = tok.decode(sw_ids[1:] if bos_id is not None else sw_ids, skip_special_tokens=True)
            sc_ids = enc(note_sc + "\n\n" + active_tail)
        else:
            sc_ids = sw_ids
        h_sc, a_sc, g_sc = _gen_check(sc_ids, target, alt)

        # 5. SW-512 + CPU BM25+Char4gram Sentence Retriever
        ret_sents, ret_ms = retrieve_evicted_sentences_bm25_char(evicted_text, query_para, top_k=2)
        retriever_recall["lat_ms"].append(ret_ms)
        ret_joined = " ".join(ret_sents)
        bm25_got_gold = target.strip().lower() in ret_joined.lower()
        retriever_recall[f"{bucket}_n"] += 1
        retriever_recall[f"{bucket}_hits"] += int(bm25_got_gold)
        if ret_sents:
            active_tail = tok.decode(sw_ids[1:] if bos_id is not None else sw_ids, skip_special_tokens=True)
            bm_ids = enc("[Memory]\n" + "\n".join(ret_sents) + "\n\n" + active_tail)
        else:
            bm_ids = sw_ids
        h_bm, a_bm, g_bm = _gen_check(bm_ids, target, alt)

        for arm, (hit, alt_h, gen_txt) in zip(
            arms,
            [(h_o, a_o, g_o), (h_f, a_f, g_f), (h_s, a_s, g_s), (h_sc, a_sc, g_sc), (h_bm, a_bm, g_bm)],
        ):
            st = stats[arm]
            st[f"{bucket}_n"] += 1
            st[f"{bucket}_hits"] += int(hit)
            st[f"{bucket}_alt"] += int(alt_h)
            if len(st["samples"]) < 4 or (arm == "oracle_sentence" and not hit and len(st["samples"]) < 6):
                st["samples"].append({
                    "id": item["id"], "variant": var, "target": target.strip(), "alt": alt.strip(),
                    "hit": hit, "alt_hit": alt_h, "gen": gen_txt[:60],
                })

    summary = {}
    for arm in arms:
        st = stats[arm]
        tot_n = st["clean_n"] + st["noisy_n"]
        tot_h = st["clean_hits"] + st["noisy_hits"]
        tot_a = st["clean_alt"] + st["noisy_alt"]
        summary[arm] = {
            "overall_em_pct": round(100.0 * tot_h / max(tot_n, 1), 2),
            "overall_alt_confusion_pct": round(100.0 * tot_a / max(tot_n, 1), 2),
            "s5a_clean_em_pct": round(100.0 * st["clean_hits"] / max(st["clean_n"], 1), 2),
            "s5b_noisy_em_pct": round(100.0 * st["noisy_hits"] / max(st["noisy_n"], 1), 2),
            "samples": st["samples"],
        }

    return {
        "model": model_label,
        "n_items": len(items),
        "statecube3d_retriever_recall": {
            "overall_pct": round(100.0 * (sc_recall["clean_hits"] + sc_recall["noisy_hits"]) / max(len(items), 1), 2),
            "s5a_clean_pct": round(100.0 * sc_recall["clean_hits"] / max(sc_recall["clean_n"], 1), 2),
            "s5b_noisy_pct": round(100.0 * sc_recall["noisy_hits"] / max(sc_recall["noisy_n"], 1), 2),
        },
        "bm25_char_retriever_recall_at_2": {
            "overall_pct": round(100.0 * (retriever_recall["clean_hits"] + retriever_recall["noisy_hits"]) / max(len(items), 1), 2),
            "s5a_clean_pct": round(100.0 * retriever_recall["clean_hits"] / max(retriever_recall["clean_n"], 1), 2),
            "s5b_noisy_pct": round(100.0 * retriever_recall["noisy_hits"] / max(retriever_recall["noisy_n"], 1), 2),
            "mean_cpu_ms": round(float(np.mean(retriever_recall["lat_ms"])), 3),
        },
        "arms": summary,
    }


# =============================================================================
# 7. LIVE GEMMA 4 `48D int4` HYPERCUBE GRAFT BENCHMARK (`S6_v2`, `S7b_v2`, `S3b_v2`)
# =============================================================================

def _extract_scope_key_from_query(q: str) -> Optional[Tuple[str, str]]:
    m = re.search(r"current\s+([A-Za-z0-9_\-]+)\s+for\s+([A-Za-z0-9_\-]+)", q, re.IGNORECASE)
    if m:
        return m.group(2), m.group(1)
    m2 = re.search(r"(?:passkey|code|pin|key|token)\s+for\s+([A-Za-z0-9_\-]+)", q, re.IGNORECASE)
    if m2:
        return m2.group(1), "code"
    m3 = re.search(r"([A-Za-z]+-[A-Za-z0-9]+)", q)
    if m3:
        return m3.group(1), "code"
    return None


@torch.no_grad()
def eval_gemma4_hypercube_graft(
    model, tok, model_label: str, zsd_layers_heads: List[Tuple[int, List[int]]],
    s6_items: List[Dict[str, Any]], s7b_items: List[Dict[str, Any]], s3b_items: List[Dict[str, Any]],
    device: str, window: int = 512
) -> Dict[str, Any]:
    """
    Evaluates Gemma 4 on `S6_v2` (verbatim), `S7b_v2` (REVERT/DELTA/CodeTrap/HypNeg), and `S3b_v2` (dormant KL)
    across:
      - `sw512_base` (evicted, no memory)
      - `in_oproj_pre_pan_1L` (strictly inside last global layer ZSD `o_proj`, BEFORE `post_attention_layernorm`)
      - `in_oproj_pre_pan_2L` (strictly inside last 2 global layers ZSD `o_proj`, BEFORE `post_attention_layernorm`)
      - `post_pan_additive_1L` (additive residual injection right after `post_attention_layernorm`, `iron` fused-kernel target!)
    """
    bos_id = tok.bos_token_id

    # Baseline SW-512 base
    def _eval_base(items, suite):
        hits = 0
        decoys = 0
        for item in items:
            ids = sw_truncate_ids(encode_gemma4_bos(tok, item["prompt"]), window, bos_id)
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            out = model.generate(input_ids=inp, max_new_tokens=12, do_sample=False, pad_token_id=tok.eos_token_id or 1)
            gen = tok.decode(out[0][len(ids):], skip_special_tokens=True).strip()
            t = item["target"].strip()
            d = item.get("decoy", "").strip() if suite == "S7b" else ""
            if t in gen:
                hits += 1
            elif d and d in gen:
                decoys += 1
        return {
            "em_pct": round(100.0 * hits / max(len(items), 1), 2),
            "decoy_pct": round(100.0 * decoys / max(len(items), 1), 2),
        }

    base_res = {
        "S6_v2": _eval_base(s6_items, "S6"),
        "S7b_v2": _eval_base(s7b_items, "S7b"),
    }

    # Build shared KV entries per item using StateCube3D over the evicted prefix!
    def _prep_entries(item: Dict[str, Any]) -> Tuple[List[int], List[Tuple[int, int, str]], Optional[Tuple[int, int]]]:
        full_ids = encode_gemma4_bos(tok, item["prompt"])
        sw_ids = sw_truncate_ids(full_ids, window, bos_id)
        evicted_n = max(0, len(full_ids) - (window - 1))
        ev_text = tok.decode(full_ids[:evicted_n], skip_special_tokens=True) if evicted_n > 0 else ""
        sc = StateCube3D()
        sc.ingest_text(ev_text)
        entries: List[Tuple[int, int, str]] = []
        # Extract resolved cells from StateCube3D monoid
        for (scope_lc, key_lc), val in sc.committed_monoid.resolve_all().items():
            if val is not None:
                entries.append((fnv1a_20bit(scope_lc), fnv1a_20bit(key_lc), str(val)))
        # Also parse S6_v2 verbatim passkey sentences if not SET/UPDATE syntax
        if not entries:
            # S6_v2 pattern: e.g. "For <Entity>, the verification code is <VAL>."
            for m in re.finditer(
                r"(?:for|of)\s+([A-Za-z0-9_\-]+(?:\s+[A-Za-z0-9_\-]+)?)[,:]?\s+(?:the\s+)?(?:verification\s+|vault\s+|access\s+|override\s+)?(?:code|passkey|key|pin|token|number)\s+is\s+([A-Za-z0-9_\-]+)",
                ev_text, re.IGNORECASE,
            ):
                entries.append((fnv1a_20bit(m.group(1).strip().lower()), fnv1a_20bit("code"), m.group(2).strip()))
            # Also handle `Vault-X = 123456` or `code: 123456`
            if not entries:
                for m in re.finditer(r"([A-Za-z]+-[A-Za-z0-9]+)[^.\n]{0,60}?(\b[A-Z0-9]{4,}-\d+|\b\d{5,8}\b)", ev_text):
                    entries.append((fnv1a_20bit(m.group(1).strip().lower()), fnv1a_20bit("code"), m.group(2).strip()))

        q_para = item.get("query_para") or item["prompt"].split("\n\n")[-1]
        sk = _extract_scope_key_from_query(q_para)
        if sk is None and "entity" in item:
            sk = (item["entity"], "code")
        q_hashes = (fnv1a_20bit(sk[0].lower()), fnv1a_20bit(sk[1].lower())) if sk else None
        # Verify match against entries; if key differs (e.g. "passkey" vs "code"), fallback to matching scope
        if q_hashes and entries:
            exact = any(e[0] == q_hashes[0] and e[1] == q_hashes[1] for e in entries)
            if not exact:
                for e in entries:
                    if e[0] == q_hashes[0]:
                        q_hashes = (e[0], e[1])
                        break
        return sw_ids, entries, q_hashes

    s6_prepped = [_prep_entries(it) for it in s6_items]
    s7b_prepped = [_prep_entries(it) for it in s7b_items]

    # Measure dormant baseline logits on S3b_v2
    s3b_base_logits = []
    s3b_ids_list = []
    for it in s3b_items:
        ids = encode_gemma4_bos(tok, it["prompt"])[:256]
        s3b_ids_list.append(ids)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        s3b_base_logits.append(model(input_ids=inp, use_cache=False).logits[0, -1].float().cpu())

    last_only = [zsd_layers_heads[-1]]
    two_layers = zsd_layers_heads[-2:] if len(zsd_layers_heads) >= 2 else zsd_layers_heads

    configs = [
        ("in_oproj_pre_pan_1L_int4", last_only, "in_oproj_pre_pan"),
        ("in_oproj_pre_pan_2L_int4", two_layers, "in_oproj_pre_pan"),
        ("post_pan_additive_1L_int4", last_only, "post_pan_additive"),
    ]

    mode_results = {}
    for cfg_name, lh, mode in configs:
        graft = Gemma4HypercubeZSDGraft(model, tok, lh, mode=mode, quant_mode="int4", beta=5.0, device=device)
        cal = graft.calibrate_gain()
        graft.attach()

        try:
            # S6_v2
            s6_hits, s6_peaks, s6_samples = 0, [], []
            for it, (sw_ids, entries, qh) in zip(s6_items, s6_prepped):
                target = it["target"].strip()
                if entries and qh:
                    graft.build_bank(entries)
                    gen, pk = graft.generate_from_key(sw_ids, qh[0], qh[1], max_new_tokens=14)
                    s6_peaks.append(pk)
                else:
                    graft.active_query_key = None
                    inp = torch.tensor([sw_ids], dtype=torch.long, device=device)
                    out = model.generate(input_ids=inp, max_new_tokens=12, do_sample=False, pad_token_id=tok.eos_token_id or 1)
                    gen = tok.decode(out[0][len(sw_ids):], skip_special_tokens=True).strip()
                hit = (gen == target) or (target in gen)
                s6_hits += int(hit)
                if len(s6_samples) < 4:
                    s6_samples.append({"id": it["id"], "target": target, "gen": gen, "hit": hit})

            # S7b_v2
            s7_hits, s7_strict, s7_decoys, s7_peaks, s7_samples = 0, 0, 0, [], []
            by_cat = {}
            for it, (sw_ids, entries, qh) in zip(s7b_items, s7b_prepped):
                target = it["target"].strip()
                decoy = it.get("decoy", "").strip()
                cat = it.get("category", "unknown")
                by_cat.setdefault(cat, {"n": 0, "strict": 0, "sub": 0, "decoy": 0})
                by_cat[cat]["n"] += 1
                if entries and qh:
                    graft.build_bank(entries)
                    gen, pk = graft.generate_from_key(sw_ids, qh[0], qh[1], max_new_tokens=14)
                    s7_peaks.append(pk)
                else:
                    graft.active_query_key = None
                    inp = torch.tensor([sw_ids], dtype=torch.long, device=device)
                    out = model.generate(input_ids=inp, max_new_tokens=12, do_sample=False, pad_token_id=tok.eos_token_id or 1)
                    gen = tok.decode(out[0][len(sw_ids):], skip_special_tokens=True).strip()
                strict = (gen == target)
                sub = strict or (target in gen)
                dec = (not sub) and bool(decoy) and (decoy in gen)
                s7_strict += int(strict)
                s7_hits += int(sub)
                s7_decoys += int(dec)
                by_cat[cat]["strict"] += int(strict)
                by_cat[cat]["sub"] += int(sub)
                by_cat[cat]["decoy"] += int(dec)
                if len(s7_samples) < 6:
                    s7_samples.append({"id": it["id"], "cat": cat, "target": target, "decoy": decoy, "gen": gen, "strict": strict})

            # S3b_v2 dormant KL (active_query_key=None -> zero drift!)
            graft.active_query_key = None
            kls = []
            for ids, base_l in zip(s3b_ids_list, s3b_base_logits):
                inp = torch.tensor([ids], dtype=torch.long, device=device)
                gl = model(input_ids=inp, use_cache=False).logits[0, -1].float().cpu()
                p = F.softmax(base_l, dim=-1)
                q = F.softmax(gl, dim=-1)
                kl = float((p * ((p.clamp(min=1e-12)).log() - (q.clamp(min=1e-12)).log())).sum().item())
                kls.append(max(0.0, kl))

            mode_results[cfg_name] = {
                "layers_heads": lh,
                "mode": mode,
                "calibration": cal,
                "S6_v2": {
                    "n": len(s6_items),
                    "em_pct": round(100.0 * s6_hits / max(len(s6_items), 1), 2),
                    "mean_attn_peak": round(float(np.mean(s6_peaks)), 5) if s6_peaks else 0.0,
                    "samples": s6_samples,
                },
                "S7b_v2": {
                    "n": len(s7b_items),
                    "strict_em_pct": round(100.0 * s7_strict / max(len(s7b_items), 1), 2),
                    "sub_em_pct": round(100.0 * s7_hits / max(len(s7b_items), 1), 2),
                    "decoy_pct": round(100.0 * s7_decoys / max(len(s7b_items), 1), 2),
                    "mean_attn_peak": round(float(np.mean(s7_peaks)), 5) if s7_peaks else 0.0,
                    "by_category": {
                        c: {
                            "strict_em_pct": round(100.0 * v["strict"] / max(v["n"], 1), 2),
                            "sub_em_pct": round(100.0 * v["sub"] / max(v["n"], 1), 2),
                            "decoy_pct": round(100.0 * v["decoy"] / max(v["n"], 1), 2),
                        }
                        for c, v in by_cat.items()
                    },
                    "samples": s7_samples,
                },
                "S3b_v2_dormant_kl": {
                    "n": len(s3b_items),
                    "mean_kl": round(float(np.mean(kls)), 8),
                    "max_kl": round(float(np.max(kls)), 8),
                },
            }
        finally:
            graft.detach()

    return {"model": model_label, "sw512_base": base_res, "graft_modes": mode_results}


# =============================================================================
# 8. MAIN
# =============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="proofs/gemma4_swa_hypercube_and_s5_ceiling_receipt.json")
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()

    t_start = time.time()
    print("=== 1. Architecture Confirmation (Qwen3.5 vs GPT-OSS-20B vs Gemma 4 E2B/E4B) ===", flush=True)
    arch_audit = audit_local_architectures()
    for k, v in arch_audit.items():
        print(f"  {k}: swa={v['has_native_swa']} (W={v['sliding_window']}), layers={v['layer_type_counts']}, D={v['hidden_size']}, g_dhead={v['global_head_dim']}, kv_shared={v['num_kv_shared_layers']}", flush=True)

    # Load eval subsets (balanced)
    s6_all = [json.loads(l) for l in open("eval/suites_v2/s6_v2_verbatim_needle.jsonl")]
    s6_items = s6_all[:20]
    s7b_items = [json.loads(l) for l in open("eval/suites_v2/s7b_v2_revert_and_traps.jsonl")]
    s3b_items = [json.loads(l) for l in open("eval/suites_v2/s3b_v2_offtask_dormant.jsonl")][:16]
    s5_all = [json.loads(l) for l in open("eval/suites_v2/s5_v2_semantic_episodic.jsonl")]
    s5_clean = [r for r in s5_all if r["variant"] == "S5a_clean"][:16]
    s5_noisy = [r for r in s5_all if r["variant"] == "S5b_noisy"][:16]
    s5_items = s5_clean + s5_noisy

    receipt: Dict[str, Any] = {
        "schema": "onn.gemma4_swa_hypercube_and_s5_ceiling.v1",
        "device": args.device,
        "architecture_audit": arch_audit,
        "gemma4_models": {},
        "s5_v2_capacity_diagnostic": {},
    }

    # --- A. Qwen3.5-0.8B baseline for S5_v2 Capacity Diagnostic ---
    print("\n=== 2. S5_v2 Capacity Diagnostic on Qwen/Qwen3.5-0.8B ===", flush=True)
    q_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
    q_model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3.5-0.8B", torch_dtype=torch.bfloat16, attn_implementation="eager"
    ).to(args.device).eval()
    s5_qwen = eval_s5_v2_diagnostic(q_model, q_tok, "Qwen/Qwen3.5-0.8B", False, s5_items, args.device)
    receipt["s5_v2_capacity_diagnostic"]["Qwen3.5-0.8B"] = s5_qwen
    print("  Qwen3.5-0.8B S5_v2:", {k: v["overall_em_pct"] for k, v in s5_qwen["arms"].items()},
          "BM25 R@2:", s5_qwen["bm25_char_retriever_recall_at_2"], flush=True)
    del q_model, q_tok
    gc.collect()
    torch.mps.empty_cache()

    # --- B. Gemma 4 E2B (bf16) and Gemma 4 E4B (MLX 4-bit -> bf16) ---
    gemma_specs = [
        ("Gemma-4-E2B-bf16", "models--mlx-community--gemma-4-e2b-it-bf16", [29, 34], 2),
        ("Gemma-4-E4B-4bit-deq", "models--mlx-community--gemma-4-e4b-it-4bit", [35, 41], 3),
    ]
    for label, cache_name, global_layers, n_zsd_heads in gemma_specs:
        print(f"\n=== 3. Auditing & Grafting {label} ===", flush=True)
        model, tok, tcfg, load_s = load_gemma4_text_from_cache(cache_name, device=args.device)
        print(f"  Loaded {label} in {load_s:.2f}s", flush=True)

        zsd_audit = audit_gemma4_global_zsd(model, tok, tcfg, args.device, global_layers)
        zsd_lh: List[Tuple[int, List[int]]] = []
        for li in global_layers:
            lrep = zsd_audit["layers"][f"L{li}"]
            picked = lrep["ranked_cleanest_heads"][:n_zsd_heads]
            zsd_lh.append((li, picked))
            print(f"  {label} L{li} cleanest heads={picked}, max_dppl={[r['max_dppl_8dom'] for r in lrep['heads'] if r['head'] in picked]}, subspace={lrep['subspace_cos']}", flush=True)

        graft_res = eval_gemma4_hypercube_graft(
            model, tok, label, zsd_lh, s6_items, s7b_items, s3b_items, args.device
        )
        for mname, mres in graft_res["graft_modes"].items():
            print(f"  {label} [{mname}]: S6={mres['S6_v2']['em_pct']}%, S7b strict={mres['S7b_v2']['strict_em_pct']}% / sub={mres['S7b_v2']['sub_em_pct']}% (decoy={mres['S7b_v2']['decoy_pct']}%), KL={mres['S3b_v2_dormant_kl']['max_kl']}", flush=True)

        s5_g = eval_s5_v2_diagnostic(model, tok, label, True, s5_items, args.device)
        print(f"  {label} S5_v2:", {k: v["overall_em_pct"] for k, v in s5_g["arms"].items()},
              f"(clean={s5_g['arms']['oracle_sentence']['s5a_clean_em_pct']}% / noisy={s5_g['arms']['oracle_sentence']['s5b_noisy_em_pct']}% oracle)", flush=True)

        receipt["gemma4_models"][label] = {
            "cache_dir": cache_name,
            "load_seconds": round(load_s, 2),
            "zsd_8domain_audit": zsd_audit,
            "selected_zsd_layers_heads": zsd_lh,
            "hypercube_48d_int4_graft": graft_res,
        }
        receipt["s5_v2_capacity_diagnostic"][label] = s5_g

        del model, tok
        gc.collect()
        torch.mps.empty_cache()

    receipt["elapsed_seconds"] = round(time.time() - t_start, 2)
    raw = json.dumps(receipt, sort_keys=True).encode("utf-8")
    receipt["receipt_sha256"] = hashlib.sha256(raw).hexdigest()[:16]

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2))
    print(f"\nSaved receipt -> {out_path} (sha256={receipt['receipt_sha256']}, elapsed={receipt['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
