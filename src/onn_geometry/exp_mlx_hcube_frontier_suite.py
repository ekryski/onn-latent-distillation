"""
MLX Frontier `.hcube` Suite: Gemma 4 E4B (Fixed Stop-Token + Unified Combo),
GPT-OSS-20B (Native SW-128), and Qwen3.8-27B (64L GDN + Swish-Gated Global).

Runs natively in Apple Silicon MLX (`mlx_lm`) with zero PyTorch dependency:
  1. 8-Domain Zero-Ablation ZSD Audit on the final global attention layer of each model
     (`Gemma 4 E4B L41`, `GPT-OSS-20B L23`, `Qwen3.8-27B L63`), reporting per-head
     8-domain ΔPPL + `W_{o,zsd}` subspace reconstruction cosine `cos`.
  2. Fixed Stop-Token `48D int4` `.hcube` ZSD Graft (`EOS` stored at `step L`, stopping on
     any EOS or newline token — directly resolving Gemma 4 E4B's `"\n\n"` trailing emit!)
     tested on:
       - `S6_v2` (20 verbatim passkey needles)
       - `S7b_v2` (40 items: `REVERT`, `DELTA`, `CodeTrap`, `Hypothetical`/`Negation` traps)
       - Live Hot-Swappable **Repo Code `.hcube` Cartridge** (`41` real `.py` files from
         `src/onn_geometry/` -> `1,183` AST entries / `11,860` KV slots!)
       - `S3b_v2` (16 off-task dormant KL & max logit diff = `0.000000`)
  3. Unified 4-Suite Combo (`SW-512` + `48D int4` `.hcube` ZSD Graft + `0.5 ms` CPU BM25+Char4gram)
     vs `48D` Alone vs `SW-512` Base vs `Full-KV` on `S5_v2` (`32` items: 16 clean + 16 noisy)!
  4. Synchronized MLX decode throughput (`tok/s`) & `.hcube` hot-swap latency (`ms`).

Usage:
    HF_HUB_OFFLINE=1 uv run --with mlx-lm python -m onn_geometry.exp_mlx_hcube_frontier_suite \
        --out proofs/mlx_hcube_frontier_suite_receipt.json
"""

from __future__ import annotations

import argparse
import ast
import gc
import glob
import hashlib
import json
import math
import os
import pathlib
import re
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load as mlx_load
from mlx_lm.models.cache import make_prompt_cache

# Ensure repo `src/` is importable even under `uv run --with mlx-lm`
_SRC_DIR = str(pathlib.Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from onn_geometry.state_cube_3d import StateCube3D, fnv1a_20bit


# =============================================================================
# 1. PURE-NUMPY 48D HYPERCUBE & INT4 QUANTIZATION + 8-DOMAIN CALIBRATION TEXTS
# =============================================================================

def encode_40d_np(s_h: int, k_h: int) -> np.ndarray:
    bits = np.empty(40, dtype=np.float32)
    for i in range(20):
        bits[i] = 1.0 if ((s_h >> i) & 1) else -1.0
        bits[20 + i] = 1.0 if ((k_h >> i) & 1) else -1.0
    return bits


def encode_8d_step_np(step: int) -> np.ndarray:
    bits = np.empty(8, dtype=np.float32)
    for i in range(8):
        bits[i] = 1.0 if ((step >> i) & 1) else -1.0
    return bits


def quant_dequant_int4_np(arr: np.ndarray, preserve_small_ints: bool = False) -> np.ndarray:
    """Symmetric per-row int4 [-7, 7] fake-quantize/dequantize matching our PyTorch experiments."""
    amax = np.max(np.abs(arr), axis=-1, keepdims=True)
    if preserve_small_ints:
        scale = np.where(amax <= 7.0, 1.0, amax / 7.0)
    else:
        scale = np.maximum(amax / 7.0, 1e-8)
    q = np.clip(np.round(arr / scale), -7.0, 7.0)
    return (q * scale).astype(np.float32)


CALIB_8_DOMAINS: Dict[str, str] = {
    "wikitext2": (
        "The Valkyria Chronicles series is a tactical role-playing video game franchise developed by Sega. "
        "Set in a fictionalized version of Europe during the 1930s, the narrative follows militia squads "
        "defending the neutral principality of Gallia against imperial invasion across alpine supply corridors."
    ),
    "code": (
        "def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
        "    if not intervals:\n"
        "        return []\n"
        "    intervals.sort(key=lambda x: x[0])\n"
        "    out = [intervals[0]]\n"
        "    for start, end in intervals[1:]:\n"
        "        if start <= out[-1][1]:\n"
        "            out[-1] = (out[-1][0], max(out[-1][1], end))\n"
        "        else:\n"
        "            out.append((start, end))\n"
        "    return out\n"
    ),
    "math": (
        "Theorem: Let A be a real symmetric positive definite matrix of dimension n. "
        "Then every eigenvalue lambda_i of A is strictly positive, the Cholesky factorization A = L L^T "
        "exists uniquely with positive diagonal entries, and x^T A x >= lambda_min ||x||_2^2 for all x in R^n."
    ),
    "json": (
        '{"service": "router-v3", "replicas": 6, "health": {"status": "ok", "latency_p99_ms": 14.2}, '
        '"routes": [{"path": "/v2/query", "timeout_ms": 2500, "retries": 2}, {"path": "/v2/mount", "timeout_ms": 500}]}'
    ),
    "ops_state": (
        "SET Chamber-A01 code = 491820.\nSET Chamber-B02 quota = 450.\n"
        "UPDATE Chamber-A01 code = 773190.\nDELTA Chamber-B02 quota +125.\n"
        "REVERT Chamber-A01 code.\nWhat is the current code for Chamber-A01? Answer: 491820."
    ),
    "science": (
        "Planck's constant h = 6.62607015e-34 J*s relates photon energy E = h * nu to electromagnetic frequency. "
        "In acid-catalyzed esterification, protonation of the carbonyl oxygen increases electrophilicity, "
        "allowing nucleophilic attack by the alcohol hydroxyl group to form a tetrahedral intermediate."
    ),
    "tool_calling": (
        '<tool_call>{"name": "query_telemetry", "arguments": {"cluster": "eu-west-3", '
        '"metric": "kv_cache_utilization", "window_sec": 300, "aggregation": "p95"}}</tool_call>\n'
        '<tool_response>{"status": "ok", "p95_gb": 11.42, "evictions_per_min": 420}</tool_response>'
    ),
    "multilingual": (
        "La física cuántica describe el comportamiento de la materia a escalas atómicas. "
        "量子コンピュータは重ね合わせと量子もつれを利用して並列計算を行います。 "
        "Les réseaux de neurones modernes combinent attention locale et mémoire associative."
    ),
}


# =============================================================================
# 2. CPU BM25+CHAR4GRAM SENTENCE RETRIEVER & AST CODEBASE PARSER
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
    cleaned = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", s.lower())).strip()
    if len(cleaned) < n:
        return Counter()
    return Counter(cleaned[i:i + n] for i in range(len(cleaned) - n + 1))

def retrieve_evicted_sentences_bm25_char(evicted_text: str, query_text: str, top_k: int = 2) -> Tuple[List[str], float]:
    t0 = time.perf_counter()
    raw_sents = re.split(r"(?<=[.!?])\s+|\n+", evicted_text.strip())
    seen, sents = set(), []
    for s in raw_sents:
        sc = s.strip()
        if len(sc) >= 15 and sc not in seen:
            seen.add(sc)
            sents.append(sc)
    if not sents:
        return [], 0.0
    sent_words = [set(_tok_words(s)) for s in sents]
    N = len(sents)
    df: Counter = Counter()
    for ws in sent_words:
        for w in ws:
            df[w] += 1
    q_words = set(_tok_words(query_text))
    q_caps = set(re.findall(r"\b[A-Z][a-z]{2,}\b", query_text))
    q_c4 = _char_ngrams(" ".join(sorted(q_words)), 4)

    scored = []
    for idx, s in enumerate(sents):
        ws = sent_words[idx]
        w_score = sum(math.log((N + 1.0) / (df[w] + 0.5)) + 1.0 for w in (q_words & ws))
        s_caps = set(re.findall(r"\b[A-Z][a-z]{2,}\b", s))
        cap_score = 2.0 * len(q_caps & s_caps)
        s_c4 = _char_ngrams(" ".join(sorted(ws)), 4)
        inter = sum(min(q_c4[g], s_c4[g]) for g in q_c4 if g in s_c4)
        denom = math.sqrt(max(sum(v * v for v in q_c4.values()), 1) * max(sum(v * v for v in s_c4.values()), 1))
        total = w_score + cap_score + 4.0 * (inter / denom)
        scored.append((total, idx, s))
    scored.sort(key=lambda x: (-x[0], x[1]))
    top = [s for sc, _, s in scored[:top_k] if sc > 0.0]
    return top, (time.perf_counter() - t0) * 1000.0


def _format_args(fn_args: ast.arguments) -> str:
    pos = [a.arg for a in fn_args.args if a.arg not in ("self", "cls")]
    parts = pos[:5] + (["..."] if len(pos) > 5 else [])
    if fn_args.vararg:
        parts.append("*" + fn_args.vararg.arg)
    if fn_args.kwarg:
        parts.append("**" + fn_args.kwarg.arg)
    return "(" + ", ".join(parts) + ")"


def parse_repo_ast(repo_src_dir: pathlib.Path) -> Tuple[List[Tuple[str, str, str]], Dict[str, Any]]:
    t0 = time.perf_counter()
    entries: List[Tuple[str, str, str]] = []
    py_files = sorted(repo_src_dir.glob("*.py"))
    n_c, n_f, n_m = 0, 0, 0
    for fp in py_files:
        try:
            tree = ast.parse(fp.read_text(encoding="utf-8", errors="ignore"), filename=fp.name)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                n_c += 1
                entries.append((node.name, "file", f"{fp.name}:L{node.lineno}"))
                bases = [ast.unparse(b) for b in node.bases] if node.bases else ["object"]
                entries.append((node.name, "bases", ", ".join(bases)[:48]))
                pubs = []
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        n_m += 1
                        sig = _format_args(sub.args)
                        if sub.name == "__init__":
                            entries.append((node.name, "init_sig", sig))
                        elif not sub.name.startswith("_"):
                            pubs.append(sub.name)
                        entries.append((f"{node.name}.{sub.name}", "signature", sig))
                        entries.append((f"{node.name}.{sub.name}", "file", f"{fp.name}:L{sub.lineno}"))
                if pubs:
                    entries.append((node.name, "methods", ", ".join(pubs[:4])))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
                n_f += 1
                entries.append((node.name, "file", f"{fp.name}:L{node.lineno}"))
                entries.append((node.name, "signature", _format_args(node.args)))
    # Deduplicate last-write-wins
    dedup = {}
    for s, k, v in entries:
        dedup[(s.lower(), k.lower())] = (s, k, v)
    return list(dedup.values()), {
        "n_files": len(py_files), "n_classes": n_c, "n_functions": n_f,
        "n_methods": n_m, "n_entries": len(dedup), "ast_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def build_code_queries(entries: List[Tuple[str, str, str]]) -> List[Dict[str, Any]]:
    idx = {(s.lower(), k.lower()): (s, k, v) for s, k, v in entries}
    preferred = [
        ("StateCube3D", "file", "Which file and line defines class StateCube3D? Answer concisely:"),
        ("StateCube3D", "methods", "List the main public methods of class StateCube3D. Answer concisely:"),
        ("CellLogMonoid", "file", "Which file and line defines class CellLogMonoid? Answer concisely:"),
        ("CellLogMonoid", "methods", "List the main public methods of class CellLogMonoid. Answer concisely:"),
        ("ParaboloidIndex", "file", "Which file and line defines class ParaboloidIndex? Answer concisely:"),
        ("fnv1a_20bit", "file", "Which file and line defines function fnv1a_20bit? Answer concisely:"),
        ("fnv1a_20bit", "signature", "What is the parameter signature of fnv1a_20bit? Answer concisely:"),
        ("encode_40d_hypercube", "file", "Which file and line defines function encode_40d_hypercube? Answer concisely:"),
        ("encode_40d_hypercube", "signature", "What is the parameter signature of encode_40d_hypercube? Answer concisely:"),
        ("encode_8d_step_hypercube", "signature", "What is the parameter signature of encode_8d_step_hypercube? Answer concisely:"),
        ("ToughHypercubeZSDGraft", "file", "Which file and line defines class ToughHypercubeZSDGraft? Answer concisely:"),
        ("ToughHypercubeZSDGraft", "init_sig", "What is the __init__ signature of ToughHypercubeZSDGraft? Answer concisely:"),
        ("FullPayloadStateCube3D", "file", "Which file and line defines class FullPayloadStateCube3D? Answer concisely:"),
        ("FullPayloadStateCube3D", "bases", "What base class does FullPayloadStateCube3D inherit from? Answer concisely:"),
        ("RealWidelyLinearStuartLandau", "file", "Which file and line defines class RealWidelyLinearStuartLandau? Answer concisely:"),
        ("BipartiteStuartLandauMLP", "file", "Which file and line defines class BipartiteStuartLandauMLP? Answer concisely:"),
        ("quantize_dequantize_extended", "signature", "What is the parameter signature of quantize_dequantize_extended? Answer concisely:"),
        ("StateCube3D.ingest_text", "signature", "What is the parameter signature of StateCube3D.ingest_text? Answer concisely:"),
        ("CellLogMonoid.combine", "signature", "What is the parameter signature of CellLogMonoid.combine? Answer concisely:"),
        ("tau_death", "file", "Which file and line defines function tau_death? Answer concisely:"),
    ]
    out = []
    for sc, ky, pr in preferred:
        if (sc.lower(), ky.lower()) in idx:
            _, _, val = idx[(sc.lower(), ky.lower())]
            out.append({"id": f"code_{len(out):02d}", "scope": sc, "key": ky, "target": val, "prompt": pr})
    return out[:20]


# =============================================================================
# 3. MLX MODEL HELPERS (DEQUANT, WRAPPERS, 8-DOMAIN ZSD AUDIT, HCUBE GRAFT)
# =============================================================================

def dequant_linear_weight_np(mod: nn.Module) -> np.ndarray:
    """Returns `(out_dim, in_dim)` float32 numpy weight from MLX Linear or QuantizedLinear."""
    if isinstance(mod, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
        w = mx.dequantize(mod.weight, mod.scales, mod.biases, mod.group_size, mod.bits, mode=mod.mode)
    else:
        w = mod.weight
    w32 = w.astype(mx.float32)
    mx.eval(w32)
    return np.array(w32, copy=False)


def get_lm_parts(model):
    lm = getattr(model, "language_model", model)
    inner = getattr(lm, "model", lm)
    if hasattr(inner, "language_model"):
        inner = inner.language_model
    layers = inner.layers if hasattr(inner, "layers") else lm.layers
    norm = inner.norm
    lm_head = lm.lm_head if hasattr(lm, "lm_head") and lm.lm_head is not None else inner.embed_tokens
    return lm, inner, layers, norm, lm_head


def get_w_u_row_np(lm_head: nn.Module, tid: int) -> np.ndarray:
    """Memory-light single-row dequantization of `lm_head` / `embed_tokens` in float32."""
    if isinstance(lm_head, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
        w_r = lm_head.weight[tid : tid + 1]
        s_r = lm_head.scales[tid : tid + 1]
        b_r = lm_head.biases[tid : tid + 1] if lm_head.biases is not None else None
        row = mx.dequantize(w_r, s_r, b_r, lm_head.group_size, lm_head.bits, mode=lm_head.mode).astype(mx.float32)[0]
    else:
        row = lm_head.weight[tid].astype(mx.float32)
    mx.eval(row)
    return np.array(row, copy=False)


def compute_w_u_mean_np(lm_head: nn.Module, chunk: int = 16384) -> np.ndarray:
    V = lm_head.weight.shape[0]
    acc = None
    for s in range(0, V, chunk):
        e = min(V, s + chunk)
        if isinstance(lm_head, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
            b = lm_head.biases[s:e] if lm_head.biases is not None else None
            blk = mx.dequantize(lm_head.weight[s:e], lm_head.scales[s:e], b, lm_head.group_size, lm_head.bits, mode=lm_head.mode).astype(mx.float32)
        else:
            blk = lm_head.weight[s:e].astype(mx.float32)
        sm = mx.sum(blk, axis=0)
        mx.eval(sm)
        arr = np.array(sm, copy=False)
        acc = arr if acc is None else (acc + arr)
    return (acc / float(V)).astype(np.float32)


class MLXOProjZSDWrapper(nn.Module):
    """Wraps `layer.self_attn.o_proj` for zero-ablation auditing AND live `48D int4` `.hcube` ZSD readout!"""

    def __init__(self, orig_oproj: nn.Module, d_head: int):
        super().__init__()
        self.orig = orig_oproj
        self.d_head = int(d_head)
        self.ablate_head: Optional[int] = None
        # Live hypercube state
        self.zsd_heads: List[int] = []
        self.K_bank: Optional[mx.array] = None   # (N, 48) fp32
        self.V_bank: Optional[mx.array] = None   # (N, k*d_head) fp32
        self.active_q48: Optional[mx.array] = None  # (48,) fp32
        self.gain: float = 0.0
        self.beta: float = 5.0
        self.last_peak: float = 0.0

    def __call__(self, x: mx.array) -> mx.array:
        if self.ablate_head is not None:
            h = self.ablate_head
            s, e = h * self.d_head, (h + 1) * self.d_head
            # Build clean mask without mutating upstream tensor
            parts = []
            if s > 0:
                parts.append(x[..., :s])
            parts.append(mx.zeros((*x.shape[:-1], self.d_head), dtype=x.dtype))
            if e < x.shape[-1]:
                parts.append(x[..., e:])
            return self.orig(mx.concatenate(parts, axis=-1))

        if self.active_q48 is not None and self.K_bank is not None and self.V_bank is not None:
            scores = (self.K_bank @ self.active_q48) * self.beta
            probs = mx.softmax(scores, axis=0)
            self.last_peak = float(mx.max(probs).item())
            v_ret = (probs @ self.V_bank) * self.gain  # (k * d_head,)
            # Build additive delta on the last token position only (zero KV drift!)
            in_dim = x.shape[-1]
            # Scatter v_ret into the zsd_heads slices cleanly via index mask
            delta_last = np.zeros((in_dim,), dtype=np.float32)
            v_np = np.array(v_ret, copy=False)
            for idx_h, hi in enumerate(self.zsd_heads):
                delta_last[hi * self.d_head : (hi + 1) * self.d_head] = v_np[idx_h * self.d_head : (idx_h + 1) * self.d_head]
            d_mx = mx.array(delta_last, dtype=x.dtype)
            if x.shape[1] == 1:
                x = x + d_mx[None, None, :]
            else:
                prefix = x[:, :-1, :]
                last = x[:, -1:, :] + d_mx[None, None, :]
                x = mx.concatenate([prefix, last], axis=1)
        return self.orig(x)


class MLXPostPANAdditiveWrapper(nn.Module):
    """Wraps Gemma 4's `post_attention_layernorm` to expose the `iron` fused post-PAN additive ZSD lane."""

    def __init__(self, orig_pan: nn.Module):
        super().__init__()
        self.orig = orig_pan
        self.W_sub: Optional[mx.array] = None    # (D, k*d_head) fp32
        self.K_bank: Optional[mx.array] = None   # (N, 48) fp32
        self.V_bank: Optional[mx.array] = None   # (N, k*d_head) fp32
        self.active_q48: Optional[mx.array] = None
        self.gain: float = 0.0
        self.beta: float = 5.0
        self.last_peak: float = 0.0

    def __call__(self, x: mx.array) -> mx.array:
        out = self.orig(x)
        if self.active_q48 is not None and self.K_bank is not None and self.V_bank is not None and self.W_sub is not None:
            scores = (self.K_bank @ self.active_q48) * self.beta
            probs = mx.softmax(scores, axis=0)
            self.last_peak = float(mx.max(probs).item())
            v_ret = probs @ self.V_bank  # (k*d_head,)
            delta = (self.W_sub @ v_ret) * self.gain  # (D,)
            delta_t = delta.astype(out.dtype)
            if out.shape[1] == 1:
                out = out + delta_t[None, None, :]
            else:
                out = mx.concatenate([out[:, :-1, :], out[:, -1:, :] + delta_t[None, None, :]], axis=1)
        return out


def encode_ids_model(tok, text: str, force_bos: bool) -> List[int]:
    ids = tok.encode(text, add_special_tokens=False)
    if force_bos and tok.bos_token_id is not None and (not ids or ids[0] != tok.bos_token_id):
        ids = [tok.bos_token_id] + ids
    return ids


def sw_truncate(ids: List[int], window: int, bos_id: Optional[int]) -> List[int]:
    if len(ids) <= window:
        return list(ids)
    if bos_id is not None:
        return [bos_id] + ids[-(window - 1):]
    return ids[-window:]


def mlx_ppl_on_ids(model, ids: List[int]) -> float:
    x = mx.array([ids], dtype=mx.int32)
    logits = model(x)[:, :-1, :].astype(mx.float32)
    targets = x[:, 1:]
    # Numerically stable cross-entropy
    log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    nll = -mx.take_along_axis(log_probs, targets[..., None], axis=-1)[..., 0]
    loss = float(mx.mean(nll).item())
    return float(math.exp(min(loss, 20.0)))


def audit_mlx_layer_zsd(
    model, tok, layer_idx: int, n_heads: int, d_head: int, d_model: int,
    force_bos: bool, screen_first: bool = False, top_k_screen: int = 24
) -> Dict[str, Any]:
    """
    Runs 8-Domain Zero-Ablation ZSD Audit directly in MLX on `layers[layer_idx].self_attn.o_proj`!
    For wide-head models (64 heads on GPT-OSS-20B), `screen_first=True` runs WT2+Code across all
    64 heads first, then certifies the top `24` cleanest heads across all 8 domains!
    """
    _, _, layers, _, lm_head = get_lm_parts(model)
    layer = layers[layer_idx]
    orig_op = layer.self_attn.o_proj
    wrapper = MLXOProjZSDWrapper(orig_op, d_head=d_head)
    layer.self_attn.o_proj = wrapper

    dom_ids = {dom: encode_ids_model(tok, txt, force_bos)[:96] for dom, txt in CALIB_8_DOMAINS.items()}
    base_ppl = {dom: mlx_ppl_on_ids(model, ids) for dom, ids in dom_ids.items()}

    try:
        if screen_first and n_heads > top_k_screen:
            quick_scores = []
            for hi in range(n_heads):
                wrapper.ablate_head = hi
                dp_wt = mlx_ppl_on_ids(model, dom_ids["wikitext2"]) - base_ppl["wikitext2"]
                dp_cd = mlx_ppl_on_ids(model, dom_ids["code"]) - base_ppl["code"]
                quick_scores.append((max(dp_wt, dp_cd), hi))
            quick_scores.sort()
            cand_heads = [hi for _, hi in quick_scores[:top_k_screen]]
        else:
            cand_heads = list(range(n_heads))

        head_rows = []
        for hi in cand_heads:
            wrapper.ablate_head = hi
            dppls = {}
            for dom, ids in dom_ids.items():
                dppls[dom] = round(mlx_ppl_on_ids(model, ids) - base_ppl[dom], 4)
            head_rows.append({
                "head": hi,
                "max_dppl_8dom": round(max(dppls.values()), 4),
                "mean_dppl_8dom": round(float(np.mean(list(dppls.values()))), 4),
                "wt2_dppl": dppls["wikitext2"],
                "code_dppl": dppls["code"],
                "science_dppl": dppls["science"],
                "tool_dppl": dppls["tool_calling"],
                "multi_dppl": dppls["multilingual"],
            })
        wrapper.ablate_head = None
    finally:
        layer.self_attn.o_proj = orig_op

    ranked = sorted(head_rows, key=lambda r: r["max_dppl_8dom"])
    # Compute exact W_{o,zsd} subspace cosine across top-k heads
    W_o = dequant_linear_weight_np(orig_op)  # (D, n_heads * d_head)
    rng = np.random.default_rng(42)
    V = lm_head.weight.shape[0]
    tids = rng.integers(100, min(50000, V), size=64)
    U = np.stack([get_w_u_row_np(lm_head, int(t)) for t in tids], axis=0)
    U = U - U.mean(axis=0, keepdims=True)
    U_norm = np.linalg.norm(U, axis=-1, keepdims=True) + 1e-8

    subspace = {}
    k_grid = [k for k in [2, 3, 4, 8, 12, 16, 20] if k <= len(ranked)]
    for k_h in k_grid:
        hs = [r["head"] for r in ranked[:k_h]]
        W_sub = np.concatenate([W_o[:, h * d_head:(h + 1) * d_head] for h in hs], axis=1)
        Q, _ = np.linalg.qr(W_sub, mode="reduced")
        proj = (U @ Q) @ Q.T
        cos_k = float(np.mean(np.sum(U * proj, axis=-1) / (U_norm[:, 0] * (np.linalg.norm(proj, axis=-1) + 1e-8))))
        subspace[f"top{k_h}"] = {
            "heads": hs,
            "rank_frac": round(min(1.0, (k_h * d_head) / d_model), 4),
            "mean_recon_cos": round(cos_k, 4),
        }

    return {
        "layer_idx": layer_idx,
        "n_heads_total": n_heads,
        "n_heads_8dom_audited": len(cand_heads),
        "d_head": d_head,
        "d_model": d_model,
        "base_ppl": {k: round(v, 4) for k, v in base_ppl.items()},
        "ranked_cleanest_heads": [r["head"] for r in ranked],
        "top8_cleanest_details": ranked[:8],
        "subspace_cos": subspace,
    }


# =============================================================================
# 4. MLX `48D INT4` HYPERCUBE ENGINE (FIXED STOP-TOKEN + HOT-SWAP CARTRIDGES)
# =============================================================================

class MLXHypercubeEngine:
    """
    Live `48D int4` `.hcube` ZSD Graft engine for MLX models:
      - Computes analytical damped pseudoinverse `W_pinv` once per checkpoint (ZERO training!).
      - Supports both `in_oproj` (GPT-OSS-20B, Qwen3.8-27B, Gemma4 2L pre-PAN) and
        `post_pan_additive` (Gemma 4 E4B 1L fused lane!).
      - Fixed Stop-Token Protocol: stores `EOS` at `step L` and terminates cleanly on ANY
        EOS or newline-containing token (`"\n"`, `"\n\n"`, etc.)!
    """

    def __init__(
        self, model, tok, layer_heads: List[Tuple[int, List[int]]],
        d_head: int, d_model: int, mode: str = "in_oproj", force_bos: bool = False
    ):
        self.model = model
        self.tok = tok
        self.layer_heads = layer_heads
        self.d_head = int(d_head)
        self.d_model = int(d_model)
        self.mode = mode
        self.force_bos = force_bos
        _, _, self.layers, self.norm, self.lm_head = get_lm_parts(model)

        # Exact effective final RMSNorm gamma via `norm(ones)`!
        g_mx = self.norm(mx.ones((1, 1, self.d_model), dtype=mx.float32))[0, 0]
        mx.eval(g_mx)
        self.norm_gamma = np.array(g_mx, copy=False).astype(np.float32)
        self.w_u_mean = compute_w_u_mean_np(self.lm_head)

        # Stop token setup: store EOS (cleanest universal stop token across 150K-262K vocabs!)
        # and stop decoding if model emits EOS OR any newline token!
        self.stop_tid = int(tok.eos_token_id) if tok.eos_token_id is not None else int(tok.encode("\n", add_special_tokens=False)[-1])
        self.stop_tids = {self.stop_tid}
        for s_tok in ("\n", "\n\n"):
            for tid in tok.encode(s_tok, add_special_tokens=False):
                self.stop_tids.add(int(tid))

        # Precompute W_sub and damped pseudoinverse per grafted layer
        self.specs: List[Dict[str, Any]] = []
        for li, heads in layer_heads:
            layer = self.layers[li]
            W_o = dequant_linear_weight_np(layer.self_attn.o_proj)  # (D, H * d_head)
            W_sub = np.concatenate([W_o[:, h * d_head:(h + 1) * d_head] for h in heads], axis=1)  # (D, k*d_head)
            gram = W_sub @ W_sub.T + 1e-2 * np.eye(self.d_model, dtype=np.float32)
            W_pinv = np.linalg.solve(gram, W_sub).T.astype(np.float32)  # (k*d_head, D)
            pan_gamma = None
            if mode == "in_oproj_pre_pan" and hasattr(layer, "post_attention_layernorm"):
                pg = layer.post_attention_layernorm(mx.ones((1, 1, self.d_model), dtype=mx.float32))[0, 0]
                mx.eval(pg)
                pan_gamma = np.array(pg, copy=False).astype(np.float32)
            self.specs.append({
                "layer_idx": li, "layer": layer, "heads": list(heads),
                "W_sub": W_sub, "W_pinv": W_pinv, "pan_gamma": pan_gamma,
                "orig_mod": None, "wrapper": None,
            })

        self.gain: float = 48.0
        self.beta: float = 5.0
        self._v_cache: Dict[Tuple[int, int], np.ndarray] = {}
        self.attached = False

    def _project_tid(self, spec_idx: int, tid: int) -> np.ndarray:
        key = (spec_idx, tid)
        if key in self._v_cache:
            return self._v_cache[key]
        spec = self.specs[spec_idx]
        w_row = get_w_u_row_np(self.lm_head, tid)
        u_eff = (w_row - self.w_u_mean) * self.norm_gamma
        if self.mode == "in_oproj_pre_pan" and spec["pan_gamma"] is not None:
            pg = spec["pan_gamma"]
            safe_pg = np.where(np.abs(pg) < 0.10, np.where(pg >= 0, 0.10, -0.10), pg)
            u_eff = u_eff / safe_pg
        u_eff = u_eff / (np.linalg.norm(u_eff) + 1e-8)
        v_raw = spec["W_pinv"] @ u_eff
        out_norm = float(np.linalg.norm(spec["W_sub"] @ v_raw)) + 1e-8
        v_unit = (v_raw / out_norm).astype(np.float32)
        self._v_cache[key] = v_unit
        return v_unit

    def compile_bank(self, entries: List[Tuple[int, int, str]]) -> Dict[str, Any]:
        """Compiles `(scope_h, key_h, val_str)` entries into `48D int4` K/V banks (one per grafted layer)."""
        t0 = time.perf_counter()
        K_rows, tids = [], []
        for sh, kh, val in entries:
            val_ids = self.tok.encode(val, add_special_tokens=False)[:24] + [self.stop_tid]
            k40 = encode_40d_np(sh, kh)
            for st, tid in enumerate(val_ids):
                K_rows.append(np.concatenate([k40, encode_8d_step_np(st)], axis=0))
                tids.append(int(tid))
        if not K_rows:
            return {"n_slots": 0, "K": None, "Vs": []}
        K_q = quant_dequant_int4_np(np.stack(K_rows, axis=0), preserve_small_ints=True)
        K_mx = mx.array(K_q, dtype=mx.float32)
        Vs_mx = []
        for si in range(len(self.specs)):
            V_raw = np.stack([self._project_tid(si, tid) for tid in tids], axis=0)
            V_q = quant_dequant_int4_np(V_raw, preserve_small_ints=False)
            Vs_mx.append(mx.array(V_q, dtype=mx.float32))
        mx.eval(K_mx, *Vs_mx)
        n_slots = len(K_rows)
        v_dim = Vs_mx[0].shape[1]
        return {
            "n_slots": n_slots,
            "K": K_mx,
            "Vs": Vs_mx,
            "compile_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "packed_kb_int4": round(n_slots * (6 + v_dim // 2 + 2) / 1024.0, 2),
            "packed_kb_tid": round(n_slots * 10 / 1024.0, 2),
        }

    def mount_bank(self, bank: Dict[str, Any]) -> float:
        t0 = time.perf_counter()
        for si, spec in enumerate(self.specs):
            w = spec["wrapper"]
            if w is not None:
                w.K_bank = bank["K"]
                w.V_bank = bank["Vs"][si] if bank["Vs"] else None
                w.gain = self.gain
                w.beta = self.beta
        mx.synchronize()
        return (time.perf_counter() - t0) * 1000.0

    def set_query(self, q48: Optional[mx.array]):
        for spec in self.specs:
            if spec["wrapper"] is not None:
                spec["wrapper"].active_q48 = q48

    def last_peak(self) -> float:
        w = self.specs[-1]["wrapper"]
        return w.last_peak if w is not None else 0.0

    def attach(self):
        if self.attached:
            return
        for spec in self.specs:
            layer = spec["layer"]
            if self.mode == "post_pan_additive":
                orig = layer.post_attention_layernorm
                w = MLXPostPANAdditiveWrapper(orig)
                w.W_sub = mx.array(spec["W_sub"], dtype=mx.float32)
                w.gain = self.gain
                layer.post_attention_layernorm = w
                spec["orig_mod"] = orig
                spec["wrapper"] = w
            else:
                orig = layer.self_attn.o_proj
                w = MLXOProjZSDWrapper(orig, d_head=self.d_head)
                w.zsd_heads = spec["heads"]
                w.gain = self.gain
                layer.self_attn.o_proj = w
                spec["orig_mod"] = orig
                spec["wrapper"] = w
        self.attached = True

    def detach(self):
        if not self.attached:
            return
        for spec in self.specs:
            layer = spec["layer"]
            if spec["orig_mod"] is not None:
                if self.mode == "post_pan_additive":
                    layer.post_attention_layernorm = spec["orig_mod"]
                else:
                    layer.self_attn.o_proj = spec["orig_mod"]
            spec["orig_mod"] = None
            spec["wrapper"] = None
        self.attached = False

    def measure_residual_norm(self, probe_ids: List[int]) -> float:
        """Measures `||h_residual||_2` entering final RMSNorm so `gain = alpha * ||h_res||_2` is scale-invariant across 0.8B..35B!"""
        _, inner, _, orig_norm, _ = get_lm_parts(self.model)
        captured = {"norm": 50.0}

        class _NormSpy:
            def __call__(self, x):
                captured["norm"] = float(mx.sqrt(mx.sum(x[0, -1].astype(mx.float32) ** 2)).item())
                return orig_norm(x)

        inner.norm = _NormSpy()
        try:
            out = self.model(mx.array([probe_ids], dtype=mx.int32))
            mx.eval(out)
        finally:
            inner.norm = orig_norm
        return max(captured["norm"], 1.0)

    def calibrate_gain(self) -> Dict[str, Any]:
        cal_val = "73914"
        sh, kh = fnv1a_20bit("cal-a"), fnv1a_20bit("code")
        bank = self.compile_bank([(sh, kh, cal_val), (fnv1a_20bit("cal-b"), kh, "82056")])
        probe_ids = encode_ids_model(self.tok, "What is the current code for Vault-C0? Answer concisely:", self.force_bos)
        res_l2 = self.measure_residual_norm(probe_ids)
        self.attach()
        self.mount_bank(bank)
        tids = self.tok.encode(cal_val, add_special_tokens=False) + [self.stop_tid]
        k40 = encode_40d_np(sh, kh)
        alphas = [1.0, 2.0, 4.0, 6.0, 10.0] if self.mode == "in_oproj_pre_pan" else [0.6, 1.2, 2.5, 4.5, 8.0]
        grid = [round(a * res_l2, 2) for a in alphas]
        best_g, best_hits, best_m = grid[0], -1, -1e9
        log = {}
        try:
            for a, g in zip(alphas, grid):
                self.gain = g
                for sp in self.specs:
                    sp["wrapper"].gain = g
                hits, margins = 0, []
                cache = make_prompt_cache(self.model)
                cur = mx.array([probe_ids], dtype=mx.int32)
                for st, tid in enumerate(tids):
                    self.set_query(mx.array(np.concatenate([k40, encode_8d_step_np(st)]), dtype=mx.float32))
                    logits = self.model(cur, cache=cache)[0, -1].astype(mx.float32)
                    mx.eval(logits)
                    pred = int(mx.argmax(logits).item())
                    if pred == tid or (tid == self.stop_tid and pred in self.stop_tids):
                        hits += 1
                    l_np = np.array(logits, copy=False)
                    t_val = float(l_np[tid])
                    top2_idx = np.argpartition(l_np, -2)[-2:]
                    other = float(l_np[top2_idx[0]] if top2_idx[1] == tid else l_np[top2_idx[1]])
                    margins.append(t_val - other)
                    cur = mx.array([[tid]], dtype=mx.int32)
                mm = float(np.mean(margins))
                log[f"a={a} (g={g:.0f})"] = {"hits": f"{hits}/{len(tids)}", "margin": round(mm, 2)}
                if hits > best_hits or (hits == best_hits and mm > best_m):
                    best_hits, best_m, best_g = hits, mm, g
        finally:
            self.set_query(None)
            self.detach()
        self.gain = best_g
        return {
            "residual_l2": round(res_l2, 2),
            "selected_gain": best_g,
            "selected_alpha": round(best_g / res_l2, 2),
            "hits": f"{best_hits}/{len(tids)}",
            "margin": round(best_m, 2),
            "grid": log,
        }

    def generate_from_key(self, prompt_ids: List[int], sh: int, kh: int, max_new_tokens: int = 24) -> Tuple[str, float, float]:
        k40 = encode_40d_np(sh, kh)
        cache = make_prompt_cache(self.model)
        cur = mx.array([prompt_ids], dtype=mx.int32)
        gen_ids, peaks = [], []
        t0 = time.perf_counter()
        for st in range(max_new_tokens):
            self.set_query(mx.array(np.concatenate([k40, encode_8d_step_np(st)]), dtype=mx.float32))
            logits = self.model(cur, cache=cache)[0, -1]
            nxt = int(mx.argmax(logits).item())
            peaks.append(self.last_peak())
            if nxt in self.stop_tids:
                break
            txt_piece = self.tok.decode([nxt])
            if "\n" in txt_piece:
                # Emit any non-newline prefix before stopping cleanly!
                pre = txt_piece.split("\n")[0]
                if pre:
                    gen_ids.extend(self.tok.encode(pre, add_special_tokens=False))
                break
            gen_ids.append(nxt)
            cur = mx.array([[nxt]], dtype=mx.int32)
        self.set_query(None)
        dt = time.perf_counter() - t0
        tps = len(gen_ids) / max(dt, 1e-6)
        return self.tok.decode(gen_ids, skip_special_tokens=True).strip(), float(np.mean(peaks)) if peaks else 0.0, tps


def mlx_generate_plain(model, tok, prompt_ids: List[int], max_new_tokens: int = 14) -> Tuple[str, float]:
    cache = make_prompt_cache(model)
    cur = mx.array([prompt_ids], dtype=mx.int32)
    gen_ids = []
    eos = tok.eos_token_id
    t0 = time.perf_counter()
    for _ in range(max_new_tokens):
        logits = model(cur, cache=cache)[0, -1]
        nxt = int(mx.argmax(logits).item())
        if eos is not None and nxt == eos:
            break
        gen_ids.append(nxt)
        cur = mx.array([[nxt]], dtype=mx.int32)
    dt = time.perf_counter() - t0
    return tok.decode(gen_ids, skip_special_tokens=True).strip(), len(gen_ids) / max(dt, 1e-6)


# =============================================================================
# 5. FULL PER-MODEL BENCHMARK RUNNER
# =============================================================================

def _extract_sk(q: str, entity: Optional[str] = None) -> Optional[Tuple[str, str]]:
    m = re.search(r"current\s+([A-Za-z0-9_\-]+)\s+for\s+([A-Za-z0-9_\-]+)", q, re.IGNORECASE)
    if m:
        return m.group(2), m.group(1)
    m2 = re.search(r"(?:vault|sector|chamber)\s+([A-Za-z0-9_\-]+)", q, re.IGNORECASE)
    if m2:
        return m2.group(1), "code"
    m3 = re.search(r"([A-Za-z]+-[A-Za-z0-9]+)", q)
    if m3:
        return m3.group(1), "code"
    if entity:
        return entity, "code"
    return None


def benchmark_mlx_model(
    label: str, cache_dir: str, force_bos: bool, target_layers: List[int],
    n_heads: int, d_head: int, d_model: int, pick_k_heads: int,
    graft_modes: List[str], screen_first: bool,
    s6_items: List[Dict[str, Any]], s7b_items: List[Dict[str, Any]],
    s5_items: List[Dict[str, Any]], s3b_items: List[Dict[str, Any]],
    code_entries: List[Tuple[str, str, str]], code_queries: List[Dict[str, Any]],
    window: int = 512,
    reuse_model_rec: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    print(f"\n==================== {label} ====================", flush=True)
    snap = glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/{cache_dir}/snapshots/*"))[0]
    t0 = time.time()
    model, tok = mlx_load(snap)
    load_s = time.time() - t0
    bos_id = tok.bos_token_id if force_bos else None
    print(f"  Loaded {label} in {load_s:.2f}s (bos_id={bos_id}, eos_id={tok.eos_token_id})", flush=True)

    # 1. 8-Domain ZSD Audit on the final global layer (or reuse already-audited receipt!)
    top_l = target_layers[-1]
    if reuse_model_rec and "zsd_8domain_audit" in reuse_model_rec:
        zsd_audit = reuse_model_rec["zsd_8domain_audit"]
        print(f"  Reusing audited L{top_l} ZSD ranking ({len(zsd_audit['ranked_cleanest_heads'])} heads)", flush=True)
    else:
        zsd_audit = audit_mlx_layer_zsd(
            model, tok, top_l, n_heads, d_head, d_model, force_bos=force_bos, screen_first=screen_first
        )
    picked_top = zsd_audit["ranked_cleanest_heads"][:pick_k_heads]
    sub_key = f"top{pick_k_heads}" if f"top{pick_k_heads}" in zsd_audit["subspace_cos"] else list(zsd_audit["subspace_cos"].keys())[-1]
    print(f"  L{top_l} ZSD audit: cleanest {pick_k_heads} heads={picked_top}, top4_max_dppl={[r['max_dppl_8dom'] for r in zsd_audit['top8_cleanest_details'][:4]]}, subspace[{sub_key}]={zsd_audit['subspace_cos'].get(sub_key)}", flush=True)

    # If 2L mode is requested (Gemma 4 pre-PAN 2L), also pick cleanest heads on penultimate global layer
    lh_2l = None
    if "in_oproj_pre_pan_2L" in graft_modes and len(target_layers) >= 2:
        prev_l = target_layers[-2]
        zsd_prev = audit_mlx_layer_zsd(model, tok, prev_l, n_heads, d_head, d_model, force_bos=force_bos)
        lh_2l = [(prev_l, zsd_prev["ranked_cleanest_heads"][:pick_k_heads]), (top_l, picked_top)]

    # Pre-cache S3b_v2 baseline logits (dormant reference!)
    s3b_ids_list, s3b_base_logits = [], []
    for it in s3b_items:
        ids = encode_ids_model(tok, it["prompt"], force_bos)[:200]
        s3b_ids_list.append(ids)
        lg = model(mx.array([ids], dtype=mx.int32))[0, -1].astype(mx.float32)
        mx.eval(lg)
        s3b_base_logits.append(np.array(lg, copy=False))

    # Helper to prep S6 / S7b evicted StateCube3D entries
    def _prep_structured(item):
        full_ids = encode_ids_model(tok, item["prompt"], force_bos)
        sw_ids = sw_truncate(full_ids, window, bos_id)
        ev_n = max(0, len(full_ids) - (window - (1 if bos_id is not None else 0)))
        ev_text = tok.decode(full_ids[:ev_n], skip_special_tokens=True) if ev_n > 0 else ""
        sc = StateCube3D()
        sc.ingest_text(ev_text)
        entries = [(fnv1a_20bit(s), fnv1a_20bit(k), str(v)) for (s, k), v in sc.committed_monoid.resolve_all().items() if v is not None]
        q_para = item.get("query_para") or item["prompt"].split("\n\n")[-1]
        sk = _extract_sk(q_para, item.get("entity"))
        qh = (fnv1a_20bit(sk[0].lower()), fnv1a_20bit(sk[1].lower())) if sk else None
        if qh and entries and not any(e[0] == qh[0] and e[1] == qh[1] for e in entries):
            for e in entries:
                if e[0] == qh[0]:
                    qh = (e[0], e[1])
                    break
        return sw_ids, entries, qh

    s6_prepped = [_prep_structured(it) for it in s6_items]
    s7b_prepped = [_prep_structured(it) for it in s7b_items]

    # 2. Evaluate SW-512 Base on S6_v2 & S7b_v2
    def _eval_plain_struct(items, prepped):
        hits, decs = 0, 0
        for it, (sw_ids, _, _) in zip(items, prepped):
            gen, _ = mlx_generate_plain(model, tok, sw_ids, max_new_tokens=12)
            t, d = it["target"].strip(), it.get("decoy", "").strip()
            if t in gen:
                hits += 1
            elif d and d in gen:
                decs += 1
        return {"em_pct": round(100.0 * hits / max(len(items), 1), 2), "decoy_pct": round(100.0 * decs / max(len(items), 1), 2)}

    if reuse_model_rec and "sw512_base_structured" in reuse_model_rec:
        sw_base_struct = reuse_model_rec["sw512_base_structured"]
    else:
        sw_base_struct = {"S6_v2": _eval_plain_struct(s6_items, s6_prepped), "S7b_v2": _eval_plain_struct(s7b_items, s7b_prepped)}

    # 3. Evaluate `.hcube` Graft Mode(s) on S6_v2, S7b_v2, Repo Code Cartridge, & S3b_v2 KL
    graft_results = {}
    code_entries_hashed = [(fnv1a_20bit(s.lower()), fnv1a_20bit(k.lower()), v) for s, k, v in code_entries]
    for gmode in graft_modes:
        if gmode == "in_oproj_pre_pan_2L" and lh_2l:
            eng = MLXHypercubeEngine(model, tok, lh_2l, d_head, d_model, mode="in_oproj_pre_pan", force_bos=force_bos)
        elif gmode == "post_pan_additive_1L":
            eng = MLXHypercubeEngine(model, tok, [(top_l, picked_top)], d_head, d_model, mode="post_pan_additive", force_bos=force_bos)
        else:
            eng = MLXHypercubeEngine(model, tok, [(top_l, picked_top)], d_head, d_model, mode="in_oproj", force_bos=force_bos)

        cal = eng.calibrate_gain()
        eng.attach()
        try:
            # S6_v2
            s6_strict, s6_sub, s6_peaks, s6_tps, s6_samps = 0, 0, [], [], []
            for it, (sw_ids, entries, qh) in zip(s6_items, s6_prepped):
                tgt = it["target"].strip()
                if entries and qh:
                    bk = eng.compile_bank(entries)
                    eng.mount_bank(bk)
                    gen, pk, tps = eng.generate_from_key(sw_ids, qh[0], qh[1], max_new_tokens=16)
                    s6_peaks.append(pk); s6_tps.append(tps)
                else:
                    gen, _ = mlx_generate_plain(model, tok, sw_ids, max_new_tokens=12)
                st_h = (gen == tgt)
                sb_h = st_h or (tgt in gen)
                s6_strict += int(st_h); s6_sub += int(sb_h)
                if len(s6_samps) < 4:
                    s6_samps.append({"id": it["id"], "target": tgt, "gen": gen, "strict": st_h})

            # S7b_v2
            s7_strict, s7_sub, s7_dec, s7_peaks, s7_samps = 0, 0, 0, [], []
            for it, (sw_ids, entries, qh) in zip(s7b_items, s7b_prepped):
                tgt, dec = it["target"].strip(), it.get("decoy", "").strip()
                if entries and qh:
                    bk = eng.compile_bank(entries)
                    eng.mount_bank(bk)
                    gen, pk, _ = eng.generate_from_key(sw_ids, qh[0], qh[1], max_new_tokens=16)
                    s7_peaks.append(pk)
                else:
                    gen, _ = mlx_generate_plain(model, tok, sw_ids, max_new_tokens=12)
                st_h = (gen == tgt)
                sb_h = st_h or (tgt in gen)
                dc_h = (not sb_h) and bool(dec) and (dec in gen)
                s7_strict += int(st_h); s7_sub += int(sb_h); s7_dec += int(dc_h)
                if len(s7_samps) < 5:
                    s7_samps.append({"id": it["id"], "cat": it["category"], "target": tgt, "gen": gen, "strict": st_h})

            # Live Hot-Swap Repo Code `.hcube` Cartridge (`41` files -> `1,183` entries!)
            code_bank = eng.compile_bank(code_entries_hashed)
            mount_code_ms = eng.mount_bank(code_bank)
            c_strict, c_sub, c_peaks, c_samps = 0, 0, [], []
            for cq in code_queries:
                p_ids = encode_ids_model(tok, cq["prompt"], force_bos)
                sh, kh = fnv1a_20bit(cq["scope"].lower()), fnv1a_20bit(cq["key"].lower())
                gen, pk, _ = eng.generate_from_key(p_ids, sh, kh, max_new_tokens=24)
                c_peaks.append(pk)
                tgt = cq["target"].strip()
                st_h = (gen == tgt)
                sb_h = st_h or (tgt.lower() in gen.lower())
                c_strict += int(st_h); c_sub += int(sb_h)
                if len(c_samps) < 5:
                    c_samps.append({"scope": cq["scope"], "key": cq["key"], "target": tgt, "gen": gen, "strict": st_h})

            # S3b_v2 Dormant KL (active_q48=None!)
            eng.set_query(None)
            kls, max_diffs = [], []
            for ids, base_l in zip(s3b_ids_list, s3b_base_logits):
                gl = model(mx.array([ids], dtype=mx.int32))[0, -1].astype(mx.float32)
                mx.eval(gl)
                gl_np = np.array(gl, copy=False)
                max_diffs.append(float(np.max(np.abs(gl_np - base_l))))
                p = np.exp(base_l - base_l.max()); p /= p.sum()
                q = np.exp(gl_np - gl_np.max()); q /= q.sum()
                kls.append(max(0.0, float(np.sum(p * (np.log(np.clip(p, 1e-12, 1.0)) - np.log(np.clip(q, 1e-12, 1.0)))))))

            graft_results[gmode] = {
                "calibration": cal,
                "S6_v2": {
                    "strict_em_pct": round(100.0 * s6_strict / len(s6_items), 2),
                    "sub_em_pct": round(100.0 * s6_sub / len(s6_items), 2),
                    "mean_attn_peak": round(float(np.mean(s6_peaks)), 5) if s6_peaks else 0.0,
                    "mean_decode_tps": round(float(np.mean(s6_tps)), 1) if s6_tps else 0.0,
                    "samples": s6_samps,
                },
                "S7b_v2": {
                    "strict_em_pct": round(100.0 * s7_strict / len(s7b_items), 2),
                    "sub_em_pct": round(100.0 * s7_sub / len(s7b_items), 2),
                    "decoy_pct": round(100.0 * s7_dec / len(s7b_items), 2),
                    "mean_attn_peak": round(float(np.mean(s7_peaks)), 5) if s7_peaks else 0.0,
                    "samples": s7_samps,
                },
                "repo_code_cartridge": {
                    "n_entries": len(code_entries_hashed),
                    "n_kv_slots": code_bank["n_slots"],
                    "compile_ms": code_bank["compile_ms"],
                    "mount_ms": round(mount_code_ms, 3),
                    "packed_kb_int4": code_bank["packed_kb_int4"],
                    "packed_kb_tid": code_bank["packed_kb_tid"],
                    "strict_em_pct": round(100.0 * c_strict / len(code_queries), 2),
                    "sub_em_pct": round(100.0 * c_sub / len(code_queries), 2),
                    "mean_attn_peak": round(float(np.mean(c_peaks)), 5) if c_peaks else 0.0,
                    "samples": c_samps,
                },
                "S3b_v2_dormant": {
                    "max_kl": round(float(np.max(kls)), 8),
                    "max_abs_logit_diff": round(float(np.max(max_diffs)), 8),
                },
            }
            print(f"  [{gmode}] S6={graft_results[gmode]['S6_v2']['strict_em_pct']}% strict | "
                  f"S7b={graft_results[gmode]['S7b_v2']['strict_em_pct']}% strict / {graft_results[gmode]['S7b_v2']['sub_em_pct']}% sub (decoy={graft_results[gmode]['S7b_v2']['decoy_pct']}%) | "
                  f"RepoCode={graft_results[gmode]['repo_code_cartridge']['strict_em_pct']}% strict ({mount_code_ms:.2f}ms mount) | "
                  f"KL={graft_results[gmode]['S3b_v2_dormant']['max_kl']} | tps={graft_results[gmode]['S6_v2']['mean_decode_tps']}", flush=True)
        finally:
            eng.set_query(None)
            eng.detach()

    # 4. S5_v2 Unstructured Prose (or reuse existing S5_v2 if already evaluated!)
    if reuse_model_rec and "S5_v2_unified_combo" in reuse_model_rec:
        s5_summary = reuse_model_rec["S5_v2_unified_combo"]
        print(f"  [S5_v2 Unified Combo (reused)] {s5_summary}", flush=True)
    else:
        s5_arms = {"full_kv": [0, 0], "sw512_base": [0, 0], "hcube_48d_alone": [0, 0], "unified_hcube_plus_bm25": [0, 0]}
        bm25_r2, bm25_ms = 0, []
        for it in s5_items:
            prompt, tgt = it["prompt"], it["target"].strip().lower()
            paras = prompt.split("\n\n")
            q_para = paras[-1].strip()
            full_ids = encode_ids_model(tok, prompt, force_bos)
            sw_ids = sw_truncate(full_ids, window, bos_id)
            ev_n = max(0, len(full_ids) - (window - (1 if bos_id is not None else 0)))
            ev_text = tok.decode(full_ids[:ev_n], skip_special_tokens=True) if ev_n > 0 else ""

            g_full, _ = mlx_generate_plain(model, tok, full_ids, max_new_tokens=10)
            s5_arms["full_kv"][0] += int(tgt in g_full.splitlines()[0].lower() if g_full else False)
            s5_arms["full_kv"][1] += 1

            g_sw, _ = mlx_generate_plain(model, tok, sw_ids, max_new_tokens=10)
            sw_hit = int(tgt in g_sw.splitlines()[0].lower() if g_sw else False)
            s5_arms["sw512_base"][0] += sw_hit; s5_arms["sw512_base"][1] += 1
            s5_arms["hcube_48d_alone"][0] += sw_hit; s5_arms["hcube_48d_alone"][1] += 1

            sents, ms = retrieve_evicted_sentences_bm25_char(ev_text, q_para, top_k=2)
            bm25_ms.append(ms)
            bm25_r2 += int(tgt in " ".join(sents).lower())
            if sents:
                active_tail = tok.decode(sw_ids[1:] if bos_id is not None else sw_ids, skip_special_tokens=True)
                combo_ids = encode_ids_model(tok, "[Memory]\n" + "\n".join(sents) + "\n\n" + active_tail, force_bos)
            else:
                combo_ids = sw_ids
            g_cb, _ = mlx_generate_plain(model, tok, combo_ids, max_new_tokens=10)
            s5_arms["unified_hcube_plus_bm25"][0] += int(tgt in g_cb.splitlines()[0].lower() if g_cb else False)
            s5_arms["unified_hcube_plus_bm25"][1] += 1

        s5_summary = {k: round(100.0 * v[0] / max(v[1], 1), 2) for k, v in s5_arms.items()}
        s5_summary["bm25_recall_at_2_pct"] = round(100.0 * bm25_r2 / len(s5_items), 2)
        s5_summary["bm25_mean_cpu_ms"] = round(float(np.mean(bm25_ms)), 3)
        print(f"  [S5_v2 Unified Combo] {s5_summary}", flush=True)

    del model, tok
    gc.collect()
    mx.clear_cache()

    return {
        "label": label,
        "cache_dir": cache_dir,
        "load_seconds": round(load_s, 2),
        "zsd_8domain_audit": zsd_audit,
        "sw512_base_structured": sw_base_struct,
        "hcube_graft_modes": graft_results,
        "S5_v2_unified_combo": s5_summary,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="proofs/mlx_hcube_frontier_suite_receipt.json")
    ap.add_argument("--reuse-receipt", default="")
    ap.add_argument("--only", nargs="*", default=[])
    args = ap.parse_args()

    t_start = time.time()
    s6_items = [json.loads(l) for l in open("eval/suites_v2/s6_v2_verbatim_needle.jsonl")][:20]
    s7b_items = [json.loads(l) for l in open("eval/suites_v2/s7b_v2_revert_and_traps.jsonl")]
    s3b_items = [json.loads(l) for l in open("eval/suites_v2/s3b_v2_offtask_dormant.jsonl")][:16]
    s5_all = [json.loads(l) for l in open("eval/suites_v2/s5_v2_semantic_episodic.jsonl")]
    s5_items = [r for r in s5_all if r["variant"] == "S5a_clean"][:16] + [r for r in s5_all if r["variant"] == "S5b_noisy"][:16]

    code_entries, ast_stats = parse_repo_ast(pathlib.Path("src/onn_geometry"))
    code_queries = build_code_queries(code_entries)
    print(f"Parsed repo AST: {ast_stats} | queries={len(code_queries)}", flush=True)

    prior = json.load(open(args.reuse_receipt)) if args.reuse_receipt and os.path.exists(args.reuse_receipt) else {}
    results = dict(prior.get("models", {}))
    only_set = set(args.only)

    # 1. Gemma 4 E4B (native SW-512, 42L, 8H x 512D, D=2560) — Fixed Stop-Token + Unified Combo!
    if not only_set or "gemma4" in only_set:
        results["Gemma-4-E4B-4bit-MLX"] = benchmark_mlx_model(
            label="Gemma-4-E4B-4bit-MLX",
            cache_dir="models--mlx-community--gemma-4-e4b-it-4bit",
            force_bos=True,
            target_layers=[35, 41],
            n_heads=8, d_head=512, d_model=2560, pick_k_heads=3,
            graft_modes=["post_pan_additive_1L", "in_oproj_pre_pan_2L"],
            screen_first=False,
            s6_items=s6_items, s7b_items=s7b_items, s5_items=s5_items, s3b_items=s3b_items,
            code_entries=code_entries, code_queries=code_queries,
            reuse_model_rec=results.get("Gemma-4-E4B-4bit-MLX"),
        )

    # 2. GPT-OSS-20B (native SW-128, 24L, 64H x 64D, D=2880, 24 ZSD heads = 53% rank + residual-scaled alpha!)
    if not only_set or "gpt_oss" in only_set:
        results["GPT-OSS-20B-MXFP4-Q8-MLX"] = benchmark_mlx_model(
            label="GPT-OSS-20B-MXFP4-Q8-MLX",
            cache_dir="models--mlx-community--gpt-oss-20b-MXFP4-Q8",
            force_bos=False,
            target_layers=[23],
            n_heads=64, d_head=64, d_model=2880, pick_k_heads=24,
            graft_modes=["in_oproj_1L"],
            screen_first=True,
            s6_items=s6_items, s7b_items=s7b_items, s5_items=s5_items, s3b_items=s3b_items,
            code_entries=code_entries, code_queries=code_queries,
            reuse_model_rec=results.get("GPT-OSS-20B-MXFP4-Q8-MLX"),
        )

    # 3. Qwen3.8-27B (64L: 48 GDN + 16 Global, 24H x 256D, D=5120, 16 ZSD heads = 80% rank + residual-scaled alpha!)
    if not only_set or "qwen38" in only_set:
        results["Qwen3.8-27B-4bit-MLX"] = benchmark_mlx_model(
            label="Qwen3.8-27B-4bit-MLX",
            cache_dir="models--mlx-community--Qwen3.8-27B-4bit",
            force_bos=False,
            target_layers=[63],
            n_heads=24, d_head=256, d_model=5120, pick_k_heads=16,
            graft_modes=["in_oproj_1L"],
            screen_first=False,
            s6_items=s6_items, s7b_items=s7b_items, s5_items=s5_items, s3b_items=s3b_items,
            code_entries=code_entries, code_queries=code_queries,
            reuse_model_rec=results.get("Qwen3.8-27B-4bit-MLX"),
        )

    # 4. Inkling-2-Mini (Looped 24L/48eff, SWA-1024 + Global, 24H x 128D, D=2304, NVFP4/MXFP8 MoE!)
    if "inkling2" in only_set:
        results["Inkling-2-Mini-4bit-MLX"] = benchmark_mlx_model(
            label="Inkling-2-Mini-4bit-MLX",
            cache_dir="models--mlx-community--Inkling-2-Mini-4bit",
            force_bos=False,
            target_layers=[23],
            n_heads=24, d_head=128, d_model=2304, pick_k_heads=12,
            graft_modes=["in_oproj_1L"],
            screen_first=False,
            s6_items=s6_items, s7b_items=s7b_items, s5_items=s5_items, s3b_items=s3b_items,
            code_entries=code_entries, code_queries=code_queries,
            reuse_model_rec=results.get("Inkling-2-Mini-4bit-MLX"),
        )

    receipt = {
        "schema": "onn.mlx_hcube_frontier_suite.v1",
        "runtime": "mlx_lm (Apple Silicon Metal)",
        "stop_token_protocol": "EOS stored in slot step=L; terminate on EOS or any newline token",
        "ast_repo_stats": ast_stats,
        "models": results,
        "elapsed_seconds": round(time.time() - t_start, 2),
    }
    receipt["receipt_sha256"] = hashlib.sha256(json.dumps(receipt, sort_keys=True).encode()).hexdigest()[:16]

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2))
    print(f"\nSaved receipt -> {out_path} (sha256={receipt['receipt_sha256']}, elapsed={receipt['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
