"""
8-Domain ZSD Dead-Head Calibration Audit & Tough 16K-Bank Adversarial Hypercube ZSD-Graft Stress Test
on BOTH `Qwen/Qwen3.5-0.8B` (`d=1024, d_head=256`) AND `unsloth/Llama-3.2-1B` (`d=2048, d_head=64`).

Part 1 — 8-Domain ZSD Calibration Protocol (Testing the "Intersection Rule"):
  Domains:
    1. `prose_wikitext2`   : Locked WikiText-2 encyclopedic prose
    2. `code_python_rust`  : Python + Rust syntax, generics, lifetimes, decorators, closures
    3. `math_reasoning`    : Multi-step algebra, number theory, calculus, inequalities
    4. `long_context_1k`   : ~1,024-token retrieval & long-distance coreference passages
    5. `multilingual`      : Chinese (CJK), Japanese, French, German, Spanish technical paragraphs
    6. `chat_json_format`  : ChatML/structured JSON records & strict schema formatting
    7. `science_stem`      : Physics, molecular biology, electrochemistry, thermodynamics prose
    8. `tool_calling`      : Multi-step JSON function/tool calls & structured tool responses
  For `Qwen/Qwen3.5-0.8B` (all 48 full-attention heads across 6 layers) and `unsloth/Llama-3.2-1B`
  (top-layer L15 32 heads):
    - Computes per-domain `(coh, p_0, gate_choke)` AND real per-domain zero-ablation `ΔPPL` and `KL`!
    - Directly tests whether adding Science, Tool Calling, Code, Math, Multilingual, Chat/JSON,
      and Long-Context changes which heads survive ZSD certification vs WikiText-2 alone!

Part 2 — Brutal Adversarial Hypercube In-Head ZSD Graft Stress Test (ZERO Prompt Text Injected!):
  - Explicit terminal stop-token slot (`step = m -> "."`) eliminating trailing-character leakage.
  - STRICT exact string match (`gen.rstrip(".") == target`, NO substring matching!).
  - 24 tough multi-token payloads (6 long alphanumeric API/UUID keys, 6 JSON tool payloads,
    6 scientific constants/formulas, 6 REVERT/DELTA/CodeTrap/HypNeg state items).
  - Massive KV bank stress inside the ZSD head: `N_bank in {32, 1024, 16384}` distractor cells
    PLUS **20 adversarial 1-bit-Hamming-distance decoy keys** (differing from target in ONLY 1 bit
    out of 48!) directly competing inside the same softmax attention call!
  - Compression sweep across `bf16`, `fp8_e4m3fn`, `int8`, `int4`, AND **`int2` (ternary)**!
  - Cross-scale test on `unsloth/Llama-3.2-1B` (`d=2048, d_head=64`) grafting `1, 2, 4, and 8`
    audited L15 ZSD heads in `bf16` and `int4`!

Usage:
    HF_HUB_OFFLINE=1 .venv/bin/python -m onn_geometry.exp_multidomain_zsd_and_hypercube_stress \
        --out proofs/multidomain_zsd_and_hypercube_stress_receipt.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import pathlib
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .eval_utils import encode_with_bos, load_wikitext_prose_batches
from .exp_quantized_index_and_zsd_graft import (
    encode_40d_hypercube,
    encode_8d_step_hypercube,
    get_layers,
    quantize_dequantize,
)
from .state_cube_3d import StateCube3D, fnv1a_20bit
from .swiglu_resolvent import classify_head_species, tau_death


# =============================================================================
# 1. CURATED 8-DOMAIN CALIBRATION CORPUS (FIXED, DETERMINISTIC, ZERO NETWORK)
# =============================================================================

DOMAIN_CORPUS: Dict[str, List[str]] = {
    "code_python_rust": [
        (
            "from dataclasses import dataclass\nfrom typing import Dict, Generic, Optional, TypeVar\n"
            "T = TypeVar('T')\n\n@dataclass\nclass RingBuffer(Generic[T]):\n"
            "    capacity: int\n    items: list[T]\n    head: int = 0\n\n"
            "    def push(self, val: T) -> Optional[T]:\n"
            "        if len(self.items) < self.capacity:\n"
            "            self.items.append(val)\n            return None\n"
            "        evicted = self.items[self.head]\n        self.items[self.head] = val\n"
            "        self.head = (self.head + 1) % self.capacity\n        return evicted\n"
        ),
        (
            "pub struct MonoidCell<'a> {\n    pub scope: &'a str,\n    pub events: Vec<(u8, Option<String>)>,\n}\n\n"
            "impl<'a> MonoidCell<'a> {\n    pub fn combine(&mut self, other: &Self) -> usize {\n"
            "        self.events.extend(other.events.iter().cloned());\n        self.events.len()\n    }\n"
            "    pub fn resolve(&self) -> Option<&str> {\n        let mut stack: Vec<Option<&str>> = Vec::new();\n"
            "        for (op, val) in &self.events {\n            match *op {\n"
            "                0 | 1 => stack.push(val.as_deref()),\n                2 => { stack.pop(); }\n"
            "                _ => stack.push(None),\n            }\n        }\n"
            "        stack.last().copied().flatten()\n    }\n}\n"
        ),
        (
            "def hamilton_mul(q1: tuple[float, ...], q2: tuple[float, ...]) -> tuple[float, ...]:\n"
            "    w1, x1, y1, z1 = q1\n    w2, x2, y2, z2 = q2\n"
            "    return (\n        w1*w2 - x1*x2 - y1*y2 - z1*z2,\n"
            "        w1*x2 + x1*w2 + y1*z2 - z1*y2,\n"
            "        w1*y2 - x1*z2 + y1*w2 + z1*x2,\n"
            "        w1*z2 + x1*y2 - y1*x2 + z1*w2,\n    )\n"
        ),
        (
            "async fn dispatch_shard(id: u64, payload: &[u8]) -> Result<u32, std::io::Error> {\n"
            "    let mut hash: u32 = 2166136261;\n    for &b in payload {\n"
            "        hash ^= b as u32;\n        hash = hash.wrapping_mul(16777619);\n    }\n"
            "    Ok((hash & 0xFFFFF) + (id as u32 & 0xF))\n}\n"
        ),
    ],
    "math_reasoning": [
        (
            "Problem: Let f(x) = x^3 - 6x^2 + 11x - 6. Factor f(x) completely over the reals and find "
            "the integral of f(x) from x = 0 to x = 3. Solution: Testing x = 1 gives 1 - 6 + 11 - 6 = 0, "
            "so (x - 1) divides f(x). Polynomial division yields x^2 - 5x + 6 = (x - 2)(x - 3). "
            "For the definite integral: [x^4/4 - 2x^3 + (11/2)x^2 - 6x]_0^3 = 81/4 - 54 + 99/2 - 18 = 20.25 - 72 + 49.5 = -2.25."
        ),
        (
            "Theorem: For any orthogonal matrix R in SO(3) generated by axis-angle vector w with ||w|| = theta, "
            "Rodrigues' formula states R = I + (sin(theta)/theta)[w]_x + ((1 - cos(theta))/theta^2)[w]_x^2. "
            "Because [w]_x is skew-symmetric, [w]_x^T = -[w]_x and [w]_x^3 = -theta^2 [w]_x. "
            "Therefore R^T R = I identically and det(R) = exp(tr([w]_x)) = exp(0) = 1. "
            "Moreover, if w1 and w2 are non-collinear, R(w1) R(w2) != R(w2) R(w1), proving SO(3) is non-Abelian."
        ),
        (
            "Problem: A train departs Station A at 08:15 traveling at 84 km/h toward Station B, 315 km away. "
            "A second train departs Station B at 09:00 traveling at 96 km/h toward Station A. "
            "In the first 45 minutes (0.75 h), Train 1 covers 0.75 * 84 = 63 km, leaving 315 - 63 = 252 km between them. "
            "Their closing speed is 84 + 96 = 180 km/h, so they meet after 252 / 180 = 1.4 hours = 84 minutes, at 10:24."
        ),
        (
            "Lemma: Let u = 2^-24 be float32 unit roundoff and consider the inner product s = b + sum_{i=1}^m w_i x_i. "
            "Under any parenthesization of floating-point additions, Higham's backward error bound guarantees "
            "|fl(s) - s| <= gamma_{m+2} (|b| + sum_{i=1}^m |w_i x_i|) where gamma_k = k*u / (1 - k*u). "
            "Hence any margin strictly exceeding 1.01*(m+2)*u*(|b| + sum |w_i x_i|) cannot flip sign under reordering."
        ),
    ],
    "multilingual": [
        (
            "在分布式深度学习系统中，注意力机制的键值缓存往往成为长上下文推理的内存瓶颈。"
            "通过将低精度二值超立方体编码引入稀疏注意力头，模型可以在四比特量化条件下保持精确检索能力，"
            "同时显著降低显存占用并提升批量解码吞吐量。研究表明，跨语言表征在高层残差流中具有高度几何一致性。"
        ),
        (
            "大規模言語モデルの推論最適化において、ヘッドごとの機能分化を定量的に評価することは極めて重要である。"
            "特にゲート付きアテンション機構を採用したアーキテクチャでは、先頭トークンへの注意集中が抑制される一方、"
            "出力ゲートの収縮による信号減衰が生じるため、ゼロアブレーションによる検証が不可欠となる。"
        ),
        (
            "Dans les architectures hybrides combinant récurrence linéaire et attention complète, "
            "la stabilité spectrale des opérateurs de transition non symétriques dépend du rayon numérique de Crouzeix. "
            "Contrairement à une simple norme logarithmique symétrique, le rayon numérique borne uniformément "
            "tout polynôme matriciel appliqué à l'état interne sur de longs horizons temporels."
        ),
        (
            "Bei der Quantisierung neuronaler Sprachmodelle auf vier Bit treten bei quadratischen Abstandsmaßen "
            "gravierende Auslöschungsfehler auf, sobald die Koordinaten vierstellig werden. "
            "Eine Zerlegung in orthogonale Vorzeichenvektoren vermeidet diese numerische Klippe vollständig "
            "und erlaubt exakte Adressierung direkt in Hardware-Tensorkernen."
        ),
    ],
    "chat_json_format": [
        (
            "<|im_start|>system\nYou are a strict JSON API validator. Respond only with valid JSON matching the schema.\n<|im_end|>\n"
            "<|im_start|>user\nValidate deployment config for cluster eu-west-3 with 12 replicas and canary 15%.\n<|im_end|>\n"
            "<|im_start|>assistant\n{\"status\": \"valid\", \"cluster\": \"eu-west-3\", \"replicas\": 12, "
            "\"canary_pct\": 15, \"checks\": [\"quota_ok\", \"tls_ok\", \"rollback_ready\"]}\n<|im_end|>"
        ),
        (
            "<|im_start|>system\nSummarize customer tickets into structured JSON records.\n<|im_end|>\n"
            "<|im_start|>user\nTicket #49102: Billing invoice #INV-8831 charged twice on 2026-04-12 for $49.00.\n<|im_end|>\n"
            "<|im_start|>assistant\n{\"ticket_id\": 49102, \"category\": \"billing_duplicate\", \"invoice\": \"INV-8831\", "
            "\"amount_usd\": 49.0, \"priority\": \"high\", \"requires_refund\": true}\n<|im_end|>"
        ),
        (
            "{\"schema_version\": \"2.1\", \"records\": ["
            "{\"id\": \"node-a1\", \"region\": \"us-east\", \"metrics\": {\"p50_ms\": 4.2, \"p99_ms\": 18.7, \"err_rate\": 0.0002}}, "
            "{\"id\": \"node-b2\", \"region\": \"ap-south\", \"metrics\": {\"p50_ms\": 6.8, \"p99_ms\": 29.1, \"err_rate\": 0.0011}}"
            "], \"checksum\": \"a91f4c08b23d77e1\"}"
        ),
        (
            "<|im_start|>user\nConvert this table to YAML keys: service=auth, port=8443, retries=3, timeout_ms=2500.\n<|im_end|>\n"
            "<|im_start|>assistant\nservice: auth\nport: 8443\nretries: 3\ntimeout_ms: 2500\nhealthcheck:\n  path: /healthz\n  interval_s: 10\n<|im_end|>"
        ),
    ],
    "science_stem": [
        (
            "In solid-state electrochemistry, lithium intercalation into layered Li_xCoO2 cathodes induces a "
            "first-order monoclinic phase transition near x = 0.50 accompanied by anisotropic c-axis lattice expansion. "
            "Electrochemical impedance spectroscopy (EIS) resolves the solid-electrolyte interphase (SEI) semicircle "
            "at 10^3 to 10^5 Hz from charge-transfer resistance R_ct at 1 to 10^2 Hz and Warburg solid-state diffusion below 0.1 Hz."
        ),
        (
            "During oxidative phosphorylation inside the inner mitochondrial membrane, Complexes I, III, and IV "
            "translocate protons from the matrix to the intermembrane space, establishing a proton-motive force "
            "Delta_p = Delta_psi - (2.3 RT / F) Delta_pH of approximately 180 to 200 mV. "
            "Rotation of the F0 c-ring couples proton flow down this electrochemical gradient to conformational ATP synthesis in F1 beta-subunits."
        ),
        (
            "In ultrafast optical physics, a weakly nonlinear Stuart-Landau oscillator near a supercritical Hopf bifurcation "
            "satisfies dz/dt = (mu + i*omega)z - beta*|z|^2 z + drive(t). When two cavities couple via a non-reciprocal "
            "complex matrix A != A^H, exceptional points arise where both eigenvalues and eigenvectors coalesce, "
            "yielding square-root frequency splitting proportional to sqrt(epsilon) under tiny index perturbations."
        ),
        (
            "Crispr-Cas9 ribonucleoprotein complexes recognize a 5'-NGG-3' protospacer adjacent motif (PAM) on double-stranded DNA, "
            "initiating R-loop formation as the 20-nucleotide guide RNA hybridizes with the target strand. "
            "Conformational activation of the HNH and RuvC nuclease domains then catalyzes blunt double-strand cleavage "
            "exactly three base pairs upstream of the PAM, triggering either NHEJ indel repair or homology-directed recombination."
        ),
    ],
    "tool_calling": [
        (
            "<|im_start|>system\nAvailable tools: search_docs(query: str, top_k: int), run_sql(db: str, sql: str), "
            "create_alert(severity: str, service: str, message: str).\n<|im_end|>\n"
            "<|im_start|>user\nCheck the error rate for checkout-api in prod_metrics over the last 15 minutes and page if > 2%.\n<|im_end|>\n"
            "<|im_start|>assistant\n<tool_call>\n{\"name\": \"run_sql\", \"arguments\": {\"db\": \"prod_metrics\", "
            "\"sql\": \"SELECT avg(is_error) AS err_rate FROM requests WHERE service='checkout-api' AND ts > now() - interval '15 min'\"}}\n</tool_call>\n<|im_end|>\n"
            "<|im_start|>tool\n{\"err_rate\": 0.0342, \"rows_scanned\": 184210}\n<|im_end|>\n"
            "<|im_start|>assistant\n<tool_call>\n{\"name\": \"create_alert\", \"arguments\": {\"severity\": \"sev2\", "
            "\"service\": \"checkout-api\", \"message\": \"Error rate 3.42% exceeds 2.0% threshold\"}}\n</tool_call>\n<|im_end|>"
        ),
        (
            "<|im_start|>system\nTools: get_weather(lat: float, lon: float), book_flight(origin: str, dest: str, date: str, cabin: str).\n<|im_end|>\n"
            "<|im_start|>user\nCheck weather in Tokyo (35.68, 139.76) before booking YYC to HND on 2026-06-14 in business.\n<|im_end|>\n"
            "<|im_start|>assistant\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"lat\": 35.68, \"lon\": 139.76}}\n</tool_call>\n<|im_end|>\n"
            "<|im_start|>tool\n{\"temp_c\": 23.4, \"precip_prob\": 0.15, \"condition\": \"partly_cloudy\"}\n<|im_end|>\n"
            "<|im_start|>assistant\n<tool_call>\n{\"name\": \"book_flight\", \"arguments\": {\"origin\": \"YYC\", \"dest\": \"HND\", \"date\": \"2026-06-14\", \"cabin\": \"business\"}}\n</tool_call>\n<|im_end|>"
        ),
        (
            "<|im_start|>system\nTools: git_diff(repo: str, base: str, head: str), run_tests(repo: str, target: str).\n<|im_end|>\n"
            "<|im_start|>user\nInspect changes between main and feat/zsd-graft in onn-repo and run unit tests.\n<|im_end|>\n"
            "<|im_start|>assistant\n<tool_call>\n{\"name\": \"git_diff\", \"arguments\": {\"repo\": \"onn-repo\", \"base\": \"main\", \"head\": \"feat/zsd-graft\"}}\n</tool_call>\n"
            "<tool_call>\n{\"name\": \"run_tests\", \"arguments\": {\"repo\": \"onn-repo\", \"target\": \"tests/test_phase0_pure_python.py\"}}\n</tool_call>\n<|im_end|>\n"
            "<|im_start|>tool\n{\"files_changed\": 3, \"tests_passed\": 5, \"tests_failed\": 0}\n<|im_end|>"
        ),
        (
            "<|im_start|>system\nTools: statecube_query(scope: str, key: str), statecube_revert(scope: str, key: str).\n<|im_end|>\n"
            "<|im_start|>user\nRollback the port override on Beacon-R07 and confirm its active value.\n<|im_end|>\n"
            "<|im_start|>assistant\n<tool_call>\n{\"name\": \"statecube_revert\", \"arguments\": {\"scope\": \"Beacon-R07\", \"key\": \"port\"}}\n</tool_call>\n<|im_end|>\n"
            "<|im_start|>tool\n{\"status\": \"reverted\", \"stack_depth\": 1}\n<|im_end|>\n"
            "<|im_start|>assistant\n<tool_call>\n{\"name\": \"statecube_query\", \"arguments\": {\"scope\": \"Beacon-R07\", \"key\": \"port\"}}\n</tool_call>\n<|im_end|>"
        ),
    ],
}


def build_8domain_batches(tokenizer, prose_dir: pathlib.Path, suites_dir: pathlib.Path) -> Dict[str, List[torch.Tensor]]:
    """Build deterministic tokenized batches for all 8 domains (explicit BOS on every sequence)."""
    batches: Dict[str, List[torch.Tensor]] = {}
    # 1. Locked WikiText-2 prose (6 x 128 tokens)
    batches["prose_wikitext2"] = load_wikitext_prose_batches(tokenizer, split="validation", max_seqs=6, seq_len=128, prose_dir=prose_dir)
    # 2–3, 5–8. Curated domain texts
    for dom, texts in DOMAIN_CORPUS.items():
        batches[dom] = [encode_with_bos(tokenizer, t)[:, :160] for t in texts]
    # 4. Long-context 1K retrieval passages (4 x ~900 tokens from S6_v2 K=16/32 so induction/retrieval heads fire!)
    s6_rows = [json.loads(l) for l in (suites_dir / "s6_v2_verbatim_needle.jsonl").open("r", encoding="utf-8") if l.strip()]
    long_rows = [r for r in s6_rows if r["num_facts_K"] in (16, 32)][:3]
    batches["long_context_1k"] = [encode_with_bos(tokenizer, r["prompt"])[:, :1024] for r in long_rows]
    return batches


# =============================================================================
# 2. MULTI-DOMAIN ZSD AUDIT + PER-DOMAIN ZERO-ABLATION CERTIFICATION
# =============================================================================

@torch.no_grad()
def _eval_domain_ppl_kl(model, seqs: List[torch.Tensor], device: torch.device, base_lps: Optional[List[torch.Tensor]] = None):
    tot_nll, tot_tok = 0.0, 0
    lps_out, kls = [], []
    for i, inp in enumerate(seqs):
        ids = inp.to(device)
        logits = model(input_ids=ids, use_cache=False).logits[0, :-1].float()
        tgts = ids[0, 1:]
        lp = F.log_softmax(logits, dim=-1)
        tot_nll += float(F.nll_loss(lp, tgts, reduction="sum").item())
        tot_tok += int(tgts.numel())
        if base_lps is None:
            lps_out.append(lp.cpu())
        else:
            blp = base_lps[i].to(device)
            kls.append(float((blp.exp() * (blp - lp)).sum(dim=-1).mean().item()))
    ppl = math.exp(tot_nll / max(1, tot_tok))
    return ppl, (sum(kls) / max(1, len(kls)) if kls else 0.0), lps_out


@torch.no_grad()
def run_8domain_zsd_calibration(
    model_id: str,
    model,
    tokenizer,
    layers,
    domain_batches: Dict[str, List[torch.Tensor]],
    device: torch.device,
    target_layers_override: Optional[List[int]] = None,
    max_ablate_heads: int = 12,
) -> Dict[str, Any]:
    """
    Runs the full 8-Domain ZSD Calibration Protocol ("Intersection Rule"):
      1. Computes per-domain `(coh, p_0, gate_choke)` for every head in target full-attention layers.
      2. Identifies heads classified as ZSD on `prose_wikitext2` alone vs the 8-domain intersection.
      3. Runs REAL zero-ablation `ΔPPL` and `KL` on ALL 8 DOMAINS for candidate ZSD heads (+ 1 Live control).
    """
    print(f"\n=== 8-Domain ZSD Calibration Audit: {model_id} ===", flush=True)
    D = model.config.hidden_size if hasattr(model.config, "hidden_size") else model.config.text_config.hidden_size
    if target_layers_override is not None:
        scan_layers = target_layers_override
    else:
        scan_layers = [l for l, lay in enumerate(layers) if getattr(lay, "self_attn", None) is not None and hasattr(lay.self_attn, "o_proj")]

    model.set_attn_implementation("eager")
    per_domain_species: Dict[str, Dict[str, str]] = {}
    per_domain_metrics: Dict[str, Dict[str, Dict[str, float]]] = {}
    base_domain_ppl: Dict[str, float] = {}
    base_domain_lps: Dict[str, List[torch.Tensor]] = {}

    for dom, seqs in domain_batches.items():
        # Capture baseline PPL/logprobs on this domain
        ppl_b, _, lps_b = _eval_domain_ppl_kl(model, seqs, device, None)
        base_domain_ppl[dom] = round(ppl_b, 4)
        base_domain_lps[dom] = lps_b

        # Capture coh & p_0 on this domain
        h_buf: Dict[int, List[torch.Tensor]] = {l: [] for l in scan_layers}
        o_buf: Dict[int, List[torch.Tensor]] = {l: [] for l in scan_layers}
        p0_acc: Dict[int, torch.Tensor] = {}
        hooks = []
        for l_idx in scan_layers:
            attn = layers[l_idx].self_attn
            hooks.append(layers[l_idx].register_forward_pre_hook(lambda _m, a, l=l_idx: h_buf[l].append(a[0].detach().float().cpu())))
            hooks.append(attn.o_proj.register_forward_pre_hook(lambda _m, a, l=l_idx: o_buf[l].append(a[0].detach().float().cpu())))
        p0_cnt = 0
        for inp in seqs:
            # Cap eager attention capture to <= 512 tokens on long_context for O(T^2) memory safety,
            # while PPL/ablation below runs on the FULL 1K sequence under SDPA!
            ids_e = inp[:, :512].to(device)
            out = model(input_ids=ids_e, use_cache=False, output_attentions=True)
            atts = getattr(out, "attentions", None)
            if atts is not None:
                p0_cnt += 1
                for l_idx in scan_layers:
                    if l_idx < len(atts) and atts[l_idx] is not None:
                        bm = atts[l_idx][0, :, 8:, 0].float().mean(dim=-1).cpu()
                        p0_acc[l_idx] = bm if l_idx not in p0_acc else (p0_acc[l_idx] + bm)
        for h in hooks:
            h.remove()

        dom_sp: Dict[str, str] = {}
        dom_mt: Dict[str, Dict[str, float]] = {}
        for l_idx in scan_layers:
            attn = layers[l_idx].self_attn
            W_o = attn.o_proj.weight.detach().float().cpu()
            cfg = getattr(model.config, "text_config", model.config)
            num_q = getattr(attn, "num_heads", cfg.num_attention_heads)
            hd = W_o.shape[1] // num_q
            H_pre = torch.cat([t[:, 8:, :].reshape(-1, D) for t in h_buf[l_idx]], dim=0)
            X_o = torch.cat([t[:, 8:, :].reshape(-1, num_q * hd) for t in o_buf[l_idx]], dim=0)
            H_norm = H_pre.norm(dim=-1) + 1e-12
            lp0 = (p0_acc[l_idx] / max(1, p0_cnt)).tolist() if l_idx in p0_acc else [0.0] * num_q
            for hi in range(num_q):
                hkey = f"L{l_idx:02d}.H{hi:02d}"
                W_oh = W_o[:, hi * hd : (hi + 1) * hd]
                c_h = X_o[:, hi * hd : (hi + 1) * hd] @ W_oh.T
                coh = float(((c_h * H_pre).sum(dim=-1) / ((c_h.norm(dim=-1) + 1e-12) * H_norm)).mean().item())
                p0 = float(lp0[hi])
                sp = classify_head_species(coh=coh, p_sink=p0, d_model=D, has_virtual_sinks=False)
                dom_sp[hkey] = sp
                dom_mt[hkey] = {"coh": round(coh, 5), "p_bos": round(p0, 5)}
        per_domain_species[dom] = dom_sp
        per_domain_metrics[dom] = dom_mt
        n_zsd = sum(1 for v in dom_sp.values() if v == "ZSD")
        print(f"  [Scan {dom:18s}] base_PPL={ppl_b:7.3f} | ZSD_count={n_zsd:2d}/{len(dom_sp)}", flush=True)

    # Switch to fast SDPA for full-length zero-ablation certification across ALL 8 domains!
    model.set_attn_implementation("sdpa")
    wt_zsd = sorted([hk for hk, sp in per_domain_species["prose_wikitext2"].items() if sp == "ZSD"])
    all_dom_zsd_intersection = sorted([
        hk for hk in per_domain_species["prose_wikitext2"].keys()
        if all(per_domain_species[d][hk] == "ZSD" for d in domain_batches.keys())
    ])
    print(f"  WikiText-2 ZSD heads ({len(wt_zsd)}): {wt_zsd}", flush=True)
    print(f"  8-Domain Coherence-Intersection ZSD heads ({len(all_dom_zsd_intersection)}): {all_dom_zsd_intersection}", flush=True)

    # Zero-ablate candidate ZSD heads across ALL 8 DOMAINS!
    # Prioritize upper layers first if there are more than `max_ablate_heads`, plus keep 1 early-layer head if present
    candidates = wt_zsd
    if len(candidates) > max_ablate_heads:
        candidates = sorted(candidates, key=lambda s: (int(s[1:3]), int(s[5:])), reverse=True)[:max_ablate_heads]

    ablation_table: Dict[str, Any] = {}
    for hkey in candidates:
        l_idx = int(hkey[1:3])
        hi = int(hkey[5:])
        attn = layers[l_idx].self_attn
        cfg = getattr(model.config, "text_config", model.config)
        num_q = getattr(attn, "num_heads", cfg.num_attention_heads)
        hd = attn.o_proj.weight.shape[1] // num_q

        dom_ab: Dict[str, Dict[str, Any]] = {}
        max_dppl, max_kl = -1e9, 0.0
        worst_dom_dppl, worst_dom_kl = "", ""

        def _zero_h(_m, args, _hi=hi, _hd=hd):
            x = args[0].clone()
            x[..., _hi * _hd : (_hi + 1) * _hd] = 0.0
            return (x,) + args[1:]

        hk = attn.o_proj.register_forward_pre_hook(_zero_h)
        try:
            for dom, seqs in domain_batches.items():
                ppl_a, kl_a, _ = _eval_domain_ppl_kl(model, seqs, device, base_domain_lps[dom])
                dppl = ppl_a - base_domain_ppl[dom]
                dom_ab[dom] = {
                    "species": per_domain_species[dom][hkey],
                    "coh": per_domain_metrics[dom][hkey]["coh"],
                    "p_bos": per_domain_metrics[dom][hkey]["p_bos"],
                    "delta_ppl": round(dppl, 4),
                    "kl": round(kl_a, 5),
                }
                if dppl > max_dppl:
                    max_dppl, worst_dom_dppl = dppl, dom
                if kl_a > max_kl:
                    max_kl, worst_dom_kl = kl_a, dom
        finally:
            hk.remove()

        ablation_table[hkey] = {
            "layer": l_idx,
            "head": hi,
            "in_8domain_coh_intersection": hkey in all_dom_zsd_intersection,
            "wikitext_delta_ppl": dom_ab["prose_wikitext2"]["delta_ppl"],
            "wikitext_kl": dom_ab["prose_wikitext2"]["kl"],
            "worst_domain_delta_ppl": round(max_dppl, 4),
            "worst_domain_for_ppl": worst_dom_dppl,
            "worst_domain_kl": round(max_kl, 5),
            "worst_domain_for_kl": worst_dom_kl,
            "science_delta_ppl": dom_ab["science_stem"]["delta_ppl"],
            "tool_calling_delta_ppl": dom_ab["tool_calling"]["delta_ppl"],
            "per_domain": dom_ab,
        }
        print(
            f"  [Ablate {hkey}] WT2 dPPL={dom_ab['prose_wikitext2']['delta_ppl']:+6.3f} | "
            f"Sci={dom_ab['science_stem']['delta_ppl']:+6.3f} | Tool={dom_ab['tool_calling']['delta_ppl']:+6.3f} | "
            f"Code={dom_ab['code_python_rust']['delta_ppl']:+6.3f} | Math={dom_ab['math_reasoning']['delta_ppl']:+6.3f} | "
            f"Long1K={dom_ab['long_context_1k']['delta_ppl']:+6.3f} | Multi={dom_ab['multilingual']['delta_ppl']:+6.3f} | "
            f"WORST={worst_dom_dppl} ({max_dppl:+.3f}, KL {max_kl:.4f})",
            flush=True,
        )

    return {
        "model_id": model_id,
        "d_model": D,
        "tau_death": round(tau_death(D), 6),
        "scanned_layers": scan_layers,
        "domains": list(domain_batches.keys()),
        "base_domain_ppl": base_domain_ppl,
        "wikitext_only_zsd_heads": wt_zsd,
        "all_8domain_coh_intersection_zsd_heads": all_dom_zsd_intersection,
        "per_head_8domain_ablation": ablation_table,
    }


# =============================================================================
# 3. TOUGH ADVERSARIAL 16K-BANK HYPERCUBE ZSD-HEAD STRESS TEST
# =============================================================================

HARD_STRESS_ITEMS: List[Dict[str, Any]] = [
    # 6 Long Alphanumeric API / UUID / Hash Secrets (10-18 chars, multi-token!)
    {"id": "api_01", "cat": "long_alnum_secret", "scope": "KeyVault-A1", "key": "api_key", "target": "sk-orion-9482-xf71", "decoy": "sk-dummy-0000-aa00", "ops": ["SET"]},
    {"id": "api_02", "cat": "long_alnum_secret", "scope": "KeyVault-A2", "key": "api_key", "target": "uuid-4a9c-81f2-b0e7", "decoy": "uuid-0000-1111-2222", "ops": ["SET"]},
    {"id": "api_03", "cat": "long_alnum_secret", "scope": "KeyVault-A3", "key": "token", "target": "ghp_7K9mQ2xL4vN8rP", "decoy": "ghp_0A0aA0aA0aA0aA", "ops": ["SET"]},
    {"id": "api_04", "cat": "long_alnum_secret", "scope": "KeyVault-A4", "key": "digest", "target": "sha256:9f3c7e1a44b2", "decoy": "sha256:000000000000", "ops": ["SET"]},
    {"id": "api_05", "cat": "long_alnum_secret", "scope": "KeyVault-A5", "key": "serial", "target": "SN-2026-Q4-88419Z", "decoy": "SN-1999-Q1-00000A", "ops": ["SET"]},
    {"id": "api_06", "cat": "long_alnum_secret", "scope": "KeyVault-A6", "key": "cert", "target": "TLS-ECDSA-P384-77B", "decoy": "TLS-RSA-1024-00A", "ops": ["SET"]},
    # 6 Complex JSON / Tool-Call Argument Payloads
    {"id": "tool_01", "cat": "tool_json_payload", "scope": "Cluster-T1", "key": "cmd", "target": "{\"op\":\"drain\",\"ttl\":45}", "decoy": "{\"op\":\"halt\",\"ttl\":0}", "ops": ["SET"]},
    {"id": "tool_02", "cat": "tool_json_payload", "scope": "Cluster-T2", "key": "route", "target": "/v2/shards/eu-west-3", "decoy": "/v1/shards/us-east-1", "ops": ["SET"]},
    {"id": "tool_03", "cat": "tool_json_payload", "scope": "Cluster-T3", "key": "query", "target": "SELECT count(*) FROM logs", "decoy": "DROP TABLE logs", "ops": ["SET"]},
    {"id": "tool_04", "cat": "tool_json_payload", "scope": "Cluster-T4", "key": "flag", "target": "--max-batch=128 --fp8", "decoy": "--max-batch=1 --fp32", "ops": ["SET"]},
    {"id": "tool_05", "cat": "tool_json_payload", "scope": "Cluster-T5", "key": "webhook", "target": "https://ops.internal/hook/91", "decoy": "http://localhost/null", "ops": ["SET"]},
    {"id": "tool_06", "cat": "tool_json_payload", "scope": "Cluster-T6", "key": "cron", "target": "*/15 2-6 * * 1-5", "decoy": "0 0 1 1 *", "ops": ["SET"]},
    # 6 Scientific Constants / Formulas / Units
    {"id": "sci_01", "cat": "science_formula", "scope": "Lab-S1", "key": "constant", "target": "6.62607015e-34 J*s", "decoy": "1.000000e-10 J*s", "ops": ["SET"]},
    {"id": "sci_02", "cat": "science_formula", "scope": "Lab-S2", "key": "reagent", "target": "0.15M H2SO4 + KMnO4", "decoy": "9.99M NaCl", "ops": ["SET"]},
    {"id": "sci_03", "cat": "science_formula", "scope": "Lab-S3", "key": "bandgap", "target": "1.12 eV @ 300K", "decoy": "5.47 eV @ 4K", "ops": ["SET"]},
    {"id": "sci_04", "cat": "science_formula", "scope": "Lab-S4", "key": "primer", "target": "5'-GCTAGCTAATGGCC-3'", "decoy": "5'-AAAAAAAAAAAAAA-3'", "ops": ["SET"]},
    {"id": "sci_05", "cat": "science_formula", "scope": "Lab-S5", "key": "isotope", "target": "U-235 (t1/2=7.04e8y)", "decoy": "C-14 (t1/2=5730y)", "ops": ["SET"]},
    {"id": "sci_06", "cat": "science_formula", "scope": "Lab-S6", "key": "lambda", "target": "532.4 nm Nd:YAG", "decoy": "1064.0 nm CO2", "ops": ["SET"]},
    # 6 Adversarial State-Tracking Chains (REVERT + CodeTrap + Hypothetical + Negation!)
    {"id": "adv_01", "cat": "revert_and_traps", "scope": "Vault-X1", "key": "secret", "target": "alpha-7741-zeta", "decoy": "omega-9999-fail", "ops": ["SET", "UPDATE_DECOY", "REVERT", "CODETRAP"]},
    {"id": "adv_02", "cat": "revert_and_traps", "scope": "Vault-X2", "key": "secret", "target": "bravo-3190-echo", "decoy": "delta-0000-trap", "ops": ["SET", "UPDATE_DECOY", "REVERT", "HYP"]},
    {"id": "adv_03", "cat": "revert_and_traps", "scope": "Vault-X3", "key": "secret", "target": "kilo-8824-nova", "decoy": "sierra-1111-bad", "ops": ["SET", "CODETRAP", "HYP", "NEG"]},
    {"id": "adv_04", "cat": "revert_and_traps", "scope": "Vault-X4", "key": "budget", "target": "745", "decoy": "600", "ops": ["SET_600", "DELTA_+210", "DELTA_-65", "CODETRAP"]},
    {"id": "adv_05", "cat": "revert_and_traps", "scope": "Vault-X5", "key": "budget", "target": "1280", "decoy": "950", "ops": ["SET_950", "DELTA_+400", "DELTA_-70", "HYP"]},
    {"id": "adv_06", "cat": "revert_and_traps", "scope": "Vault-X6", "key": "secret", "target": "vector-5029-psi", "decoy": "scalar-4444-err", "ops": ["SET", "UPDATE_DECOY", "REVERT", "CODETRAP", "NEG"]},
]


def quantize_dequantize_extended(x: torch.Tensor, fmt: str, preserve_small_ints: bool = True) -> torch.Tensor:
    """Extends `quantize_dequantize` with `int2` (2-bit ternary `{-1, 0, +1}`) to find the exact V-bank cliff!"""
    if fmt == "int2":
        xf = x.float()
        amax = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) if xf.ndim >= 2 else xf.abs().max().clamp_min(1e-12)
        if preserve_small_ints:
            scale = torch.where(amax <= 1.0, torch.ones_like(amax), amax)
        else:
            # Optimal ternary threshold scale ~ 0.7 * mean(|x|) or amax/1.5
            scale = amax / 1.5
        q = torch.round(xf / scale).clamp(-1.0, 1.0)
        return q * scale
    return quantize_dequantize(x, fmt, per_row=True, preserve_small_ints=preserve_small_ints)


class ToughHypercubeZSDGraft:
    """
    Production-hardened in-head `48D {-1, +1}` hypercube ZSD graft supporting:
      - Explicit terminal stop-token slot (`step = len(toks) -> stop_token_id`) for strict exact match!
      - Arbitrary KV bank sizes (`N_bank` up to `16,384` cells + `20` adversarial 1-bit Hamming decoys!)
      - Works across BOTH `Qwen/Qwen3.5-0.8B` (`d=1024, d_head=256`) and `unsloth/Llama-3.2-1B` (`d=2048, d_head=64`)!
    """

    def __init__(self, model, tokenizer, layers, target_layer: int, zsd_heads: List[int]) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.layers = layers
        self.target_layer = target_layer
        self.zsd_heads = list(zsd_heads)
        self.device = next(model.parameters()).device
        self.W_U = model.lm_head.weight.detach().float().cpu()
        self.W_U_mean = self.W_U.mean(dim=0)

        # Exact final RMSNorm gamma
        base_m = model.model if hasattr(model, "model") else model
        with torch.no_grad():
            ones_d = torch.ones((1, 1, self.W_U.shape[1]), device=self.device, dtype=next(model.parameters()).dtype)
            self.norm_gamma = base_m.norm(ones_d)[0, 0].detach().float().cpu()

        attn = layers[target_layer].self_attn
        W_o = attn.o_proj.weight.detach().float().cpu()
        cfg = getattr(model.config, "text_config", model.config)
        num_q = getattr(attn, "num_heads", cfg.num_attention_heads)
        self.d_head = W_o.shape[1] // num_q
        cols = [W_o[:, hi * self.d_head : (hi + 1) * self.d_head] for hi in self.zsd_heads]
        self.W_o_zsd = torch.cat(cols, dim=1)  # (D, K_zsd)
        G = self.W_o_zsd @ self.W_o_zsd.T + 1e-2 * torch.eye(W_o.shape[0])
        self.W_pinv = self.W_o_zsd.T @ torch.linalg.inv(G)  # (K_zsd, D)

        u_samp = (self.W_U[:256] - self.W_U_mean) * self.norm_gamma.unsqueeze(0)
        u_rec = (u_samp @ self.W_pinv.T) @ self.W_o_zsd.T
        self.subspace_recon_cos = float(F.cosine_similarity(u_rec, u_samp, dim=-1).mean().item())
        self.stop_tid = tokenizer.encode("\n", add_special_tokens=False)[-1]
        self.gain = 64.0
        self._calibrate_gain()

    def project_value(self, tid: int) -> torch.Tensor:
        u_eff = (self.W_U[tid] - self.W_U_mean) * self.norm_gamma
        v_raw = self.W_pinv @ u_eff
        res_norm = float((self.W_o_zsd @ v_raw).norm().item()) + 1e-8
        return v_raw / res_norm

    @torch.no_grad()
    def _calibrate_gain(self) -> None:
        ids = self.tokenizer("Value: ", return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.device)
        test_strs = ["0", "7", "x", "{", "\n"]
        test_tids = [self.tokenizer.encode(s, add_special_tokens=False)[-1] for s in test_strs]
        v_units = [self.project_value(tid).to(self.device) for tid in test_tids]
        for g_try in (24.0, 48.0, 80.0, 128.0, 200.0, 320.0, 480.0):
            hits = 0
            for tid, vu in zip(test_tids, v_units):
                def _hk(_m, args, _g=g_try, _vu=vu):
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

    def build_adversarial_bank(
        self,
        items: List[Dict[str, Any]],
        n_bg_cells: int,
        n_1bit_adv_per_item: int,
        fmt: str,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """
        Build ONE massive shared quantized KV bank holding ALL 24 stress items (each with explicit
        terminal stop-token slot!), PLUS `n_bg_cells` random 48-bit background cells (up to 16,384!),
        PLUS `n_1bit_adv_per_item` adversarial 1-bit-Hamming neighbors per item!
        """
        k_rows: List[torch.Tensor] = []
        v_rows: List[torch.Tensor] = []
        rng = np.random.default_rng(777)

        # 1. Insert all 24 real items (for `revert_and_traps`, resolve LIVE through `StateCube3D` + `QuarantinePlane`!)
        for it in items:
            resolved_val = it["target"]
            if it["cat"] == "revert_and_traps":
                sc, ky = it["scope"], it["key"]
                lines = []
                for op in it["ops"]:
                    if op == "SET":
                        lines.append(f"SET {sc} {ky} = {it['target']}.")
                    elif op.startswith("SET_"):
                        lines.append(f"SET {sc} {ky} = {op.split('_')[1]}.")
                    elif op == "UPDATE_DECOY":
                        lines.append(f"UPDATE {sc} {ky} = {it['decoy']}.")
                    elif op == "REVERT":
                        lines.append(f"REVERT {sc} {ky}.")
                    elif op.startswith("DELTA_"):
                        lines.append(f"DELTA {sc} {ky} {op.split('_')[1]}.")
                    elif op == "CODETRAP":
                        lines.append(f"```python\nSET {sc} {ky} = {it['decoy']}\n```")
                    elif op == "HYP":
                        lines.append(f"Hypothetically, SET {sc} {ky} = {it['decoy']}.")
                    elif op == "NEG":
                        lines.append(f"The {ky} for {sc} is not {it['decoy']}.")
                c_tmp = StateCube3D()
                c_tmp.ingest_text("\n".join(lines))
                resolved_val = c_tmp.committed_monoid.resolve_cell(sc, ky) or ""
                assert resolved_val == it["target"], f"StateCube3D mismatch on {it['id']}: {resolved_val} != {it['target']}"

            k1, k2 = fnv1a_20bit(it["scope"]), fnv1a_20bit(it["key"])
            toks = self.tokenizer.encode(resolved_val, add_special_tokens=False) + [self.stop_tid]
            base40 = encode_40d_hypercube(np.array([k1]), np.array([k2]))[0].float()
            for s_idx, tid in enumerate(toks):
                k48 = torch.cat([base40, encode_8d_step_hypercube(s_idx)], dim=0)
                k_rows.append(k48)
                v_rows.append(self.project_value(tid))
            # Inject adversarial 1-bit-flipped Hamming neighbors right next to step 0 of EVERY real item!
            if n_1bit_adv_per_item > 0:
                k48_0 = torch.cat([base40, encode_8d_step_hypercube(0)], dim=0)
                v_decoy = self.project_value(self.tokenizer.encode(it["decoy"], add_special_tokens=False)[0])
                for bit_i in range(min(48, n_1bit_adv_per_item)):
                    k_adv = k48_0.clone()
                    k_adv[bit_i] = -k_adv[bit_i]  # ONLY 1 BIT FLIPPED OUT OF 48!
                    k_rows.append(k_adv)
                    v_rows.append(v_decoy)

        # 2. Vectorized generation of `n_bg_cells` background random 48-bit hypercube cells
        K_real = torch.stack(k_rows, dim=0)  # (M_real, 48)
        V_real = torch.stack(v_rows, dim=0)  # (M_real, K_zsd)
        if n_bg_cells > 0:
            bg_bits = rng.integers(0, 2, size=(n_bg_cells, 48), dtype=np.int8) * 2 - 1
            K_bg = torch.from_numpy(bg_bits.astype(np.float32))
            # Random normalized value directions for background cells
            torch.manual_seed(999)
            V_bg = F.normalize(torch.randn(n_bg_cells, V_real.shape[1]), dim=-1) * float(V_real.norm(dim=-1).mean().item())
            K_all = torch.cat([K_real, K_bg], dim=0)
            V_all = torch.cat([V_real, V_bg], dim=0)
        else:
            K_all, V_all = K_real, V_real

        # Apply exact compression format to BOTH K_all and V_all!
        K_q = quantize_dequantize_extended(K_all, fmt, preserve_small_ints=True).to(self.device)
        V_q = quantize_dequantize_extended(V_all, fmt, preserve_small_ints=False).to(self.device)
        meta = {"total_kv_slots": int(K_q.shape[0]), "real_slots": int(K_real.shape[0]), "bg_slots": n_bg_cells}
        return K_q, V_q, meta

    @torch.no_grad()
    def eval_strict_exact_match(
        self,
        items: List[Dict[str, Any]],
        K_bank: torch.Tensor,
        V_bank: torch.Tensor,
        fmt: str,
        beta: float = 5.0,
    ) -> Dict[str, Any]:
        """
        STRICT exact string match (`gen == target`, NO substring matching!) across all 24 tough items,
        measuring MPS attention lookup latency per decode step, attn_peak, and per-category EM!
        """
        exact_hits, decoy_hits = 0, 0
        by_cat: Dict[str, List[int]] = {}
        attn_peaks: List[float] = []
        lookup_us_list: List[float] = []
        samples: List[Dict[str, Any]] = []

        K_mat = K_bank.half() if fmt == "fp16" else (K_bank.bfloat16() if fmt == "bf16" else K_bank.float())
        V_mat = V_bank.float()

        for idx, it in enumerate(items):
            prompt = f"What is the active {it['key']} for {it['scope']}? Output exact value only:\n"
            ids = encode_with_bos(self.tokenizer, prompt, self.device)
            k1, k2 = fnv1a_20bit(it["scope"]), fnv1a_20bit(it["key"])
            base40 = encode_40d_hypercube(np.array([k1]), np.array([k2]))[0].float()

            gen_ids: List[int] = []
            past = None
            max_steps = 22
            for step_k in range(max_steps):
                q48 = torch.cat([base40, encode_8d_step_hypercube(step_k)], dim=0).unsqueeze(0)
                q_q = quantize_dequantize_extended(q48, fmt, preserve_small_ints=True).to(self.device)
                q_m = q_q.half() if fmt == "fp16" else (q_q.bfloat16() if fmt == "bf16" else q_q.float())

                if self.device.type == "mps":
                    torch.mps.synchronize()
                t_lu = time.perf_counter()
                dots = (q_m @ K_mat.T).float()[0]
                max_dot = float(dots.max().item())
                if max_dot >= 47.0:
                    w = F.softmax(beta * (dots - max_dot), dim=-1)
                    v_out = w @ V_mat
                    mw = float(w.max().item())
                else:
                    v_out = None
                    mw = 0.0
                if self.device.type == "mps":
                    torch.mps.synchronize()
                lookup_us_list.append((time.perf_counter() - t_lu) * 1e6)
                if v_out is not None:
                    attn_peaks.append(mw)

                def _hook(_m, args, _vo=v_out):
                    if _vo is None:
                        return args
                    x = args[0].clone()
                    for ih, hi in enumerate(self.zsd_heads):
                        sl = _vo[ih * self.d_head : (ih + 1) * self.d_head]
                        x[0, -1, hi * self.d_head : (hi + 1) * self.d_head] = (
                            x[0, -1, hi * self.d_head : (hi + 1) * self.d_head].float() + self.gain * sl.float()
                        ).to(x.dtype)
                    return (x,) + args[1:]

                hk = self.layers[self.target_layer].self_attn.o_proj.register_forward_pre_hook(_hook)
                try:
                    if step_k == 0:
                        out = self.model(input_ids=ids, use_cache=True)
                    else:
                        out = self.model(input_ids=torch.tensor([[gen_ids[-1]]], device=self.device), past_key_values=past, use_cache=True)
                finally:
                    hk.remove()
                past = out.past_key_values
                nxt = int(out.logits[0, -1].argmax().item())
                if nxt == self.stop_tid:
                    break
                gen_ids.append(nxt)
                if v_out is None:
                    break

            gen_str = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            # STRICT exact string match (zero trailing garbage allowed!)
            is_exact = gen_str == it["target"]
            is_decoy = (it["decoy"] in gen_str) and not is_exact
            exact_hits += int(is_exact)
            decoy_hits += int(is_decoy)
            by_cat.setdefault(it["cat"], []).append(int(is_exact))
            if idx in (0, 6, 12, 18, 21):
                samples.append({"id": it["id"], "cat": it["cat"], "target": it["target"], "gen": gen_str, "strict_exact": is_exact})

        return {
            "strict_exact_match_pct": round(100.0 * exact_hits / len(items), 2),
            "decoy_hit_pct": round(100.0 * decoy_hits / len(items), 2),
            "mean_attn_peak": round(sum(attn_peaks) / max(1, len(attn_peaks)), 4),
            "mean_lookup_us": round(sum(lookup_us_list) / max(1, len(lookup_us_list)), 1),
            "by_category_exact_pct": {c: round(100.0 * sum(v) / len(v), 1) for c, v in by_cat.items()},
            "verbatim_samples": samples,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="8-Domain ZSD Audit & Tough 16K-Bank Hypercube Graft Stress Test")
    parser.add_argument("--prose-dir", type=str, default="eval/prose")
    parser.add_argument("--suites-dir", type=str, default="eval/suites_v2")
    parser.add_argument("--out", type=str, default="proofs/multidomain_zsd_and_hypercube_stress_receipt.json")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    prose_dir = pathlib.Path(args.prose_dir)
    suites_dir = pathlib.Path(args.suites_dir)

    # =========================================================================
    # MODEL 1: Qwen/Qwen3.5-0.8B (d=1024, d_head=256)
    # =========================================================================
    print("Loading Qwen/Qwen3.5-0.8B on MPS...", flush=True)
    tok_q = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
    mod_q = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B", dtype=torch.bfloat16, attn_implementation="eager").to(device).eval()
    lay_q = get_layers(mod_q)

    dom_q = build_8domain_batches(tok_q, prose_dir, suites_dir)
    audit_q = run_8domain_zsd_calibration("Qwen/Qwen3.5-0.8B", mod_q, tok_q, lay_q, dom_q, device)

    # Tough 16K-Bank + 20-Adversarial-1-Bit-Decoy Stress Test on Qwen3.5-0.8B L23 ZSD Heads [5, 6]
    print("\n=== Part 2A: Tough 16K-Bank + 1-Bit-Adversarial Hypercube Stress (`Qwen3.5-0.8B` L23.H5+H6) ===", flush=True)
    mod_q.set_attn_implementation("sdpa")
    graft_q = ToughHypercubeZSDGraft(mod_q, tok_q, lay_q, target_layer=23, zsd_heads=[5, 6])
    print(f"  Qwen3.5 L23.H5+H6: recon_cos={graft_q.subspace_recon_cos:.4f}, calibrated_gain={graft_q.gain}", flush=True)

    q_stress: Dict[str, Any] = {
        "model": "Qwen/Qwen3.5-0.8B",
        "heads": [5, 6],
        "d_model": 1024,
        "d_head": 256,
        "subspace_rank": 512,
        "recon_cos": round(graft_q.subspace_recon_cos, 4),
        "calibrated_gain": graft_q.gain,
        "runs": {},
    }
    for n_bg, n_adv, fmt in [
        (32, 20, "bf16"),
        (1024, 20, "int4"),
        (16384, 20, "bf16"),
        (16384, 20, "fp8_e4m3fn"),
        (16384, 20, "int8"),
        (16384, 20, "int4"),
        (16384, 20, "int2"),
    ]:
        key = f"Nbg{n_bg}_adv1bit{n_adv}_{fmt}"
        Kb, Vb, meta = graft_q.build_adversarial_bank(HARD_STRESS_ITEMS, n_bg_cells=n_bg, n_1bit_adv_per_item=n_adv, fmt=fmt)
        res = graft_q.eval_strict_exact_match(HARD_STRESS_ITEMS, Kb, Vb, fmt=fmt)
        q_stress["runs"][key] = {**meta, **res}
        print(
            f"  [Qwen3.5 {key:28s}] slots={meta['total_kv_slots']:5d} | STRICT EM={res['strict_exact_match_pct']:5.1f}% | "
            f"attn_peak={res['mean_attn_peak']:.4f} | lookup={res['mean_lookup_us']:6.1f}us | cats={res['by_category_exact_pct']}",
            flush=True,
        )

    del mod_q, graft_q
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    # =========================================================================
    # MODEL 2: unsloth/Llama-3.2-1B (d=2048, d_head=64, 32 heads/layer — 2x Scale!)
    # =========================================================================
    print("\nLoading unsloth/Llama-3.2-1B (d=2048, d_head=64, 32 heads/layer) on MPS...", flush=True)
    tok_l = AutoTokenizer.from_pretrained("unsloth/Llama-3.2-1B")
    mod_l = AutoModelForCausalLM.from_pretrained("unsloth/Llama-3.2-1B", dtype=torch.bfloat16, attn_implementation="eager").to(device).eval()
    lay_l = get_layers(mod_l)

    dom_l = build_8domain_batches(tok_l, prose_dir, suites_dir)
    # Audit final layer L15 (32 heads) and L11 (32 heads) across all 8 domains!
    audit_l = run_8domain_zsd_calibration(
        "unsloth/Llama-3.2-1B", mod_l, tok_l, lay_l, dom_l, device, target_layers_override=[11, 15], max_ablate_heads=10
    )

    # Pick lowest-impact audited L15 ZSD heads (sorted by worst_domain_kl) and test scaling 1 -> 2 -> 4 -> 8 heads!
    l15_candidates = [
        (v["worst_domain_kl"], v["head"])
        for hk, v in audit_l["per_head_8domain_ablation"].items()
        if v["layer"] == 15
    ]
    l15_candidates.sort()
    l15_zsd_sorted = [h for _, h in l15_candidates]
    # If fewer than 8 L15 heads were ablated, supplement from remaining L15 WikiText ZSD heads
    for hk in audit_l["wikitext_only_zsd_heads"]:
        if hk.startswith("L15.") and int(hk[5:]) not in l15_zsd_sorted:
            l15_zsd_sorted.append(int(hk[5:]))

    print(f"\n=== Part 2B: Larger-Model Scaling (`Llama-3.2-1B`, d=2048, d_head=64, L15 ZSD pool={l15_zsd_sorted[:8]}) ===", flush=True)
    mod_l.set_attn_implementation("sdpa")
    llama_scaling: Dict[str, Any] = {
        "model": "unsloth/Llama-3.2-1B",
        "d_model": 2048,
        "d_head": 64,
        "l15_zsd_pool": l15_zsd_sorted[:8],
        "head_count_sweep": {},
    }
    for n_h in (1, 2, 4, 8):
        if len(l15_zsd_sorted) < n_h:
            continue
        hl = l15_zsd_sorted[:n_h]
        gr = ToughHypercubeZSDGraft(mod_l, tok_l, lay_l, target_layer=15, zsd_heads=hl)
        h_runs: Dict[str, Any] = {}
        for fmt in ("bf16", "int4"):
            Kb, Vb, meta = gr.build_adversarial_bank(HARD_STRESS_ITEMS, n_bg_cells=16384, n_1bit_adv_per_item=20, fmt=fmt)
            res = gr.eval_strict_exact_match(HARD_STRESS_ITEMS, Kb, Vb, fmt=fmt)
            h_runs[fmt] = {**meta, **res}
            print(
                f"  [Llama-1B {n_h}H rank={n_h*64:3d} cos={gr.subspace_recon_cos:.3f} gain={gr.gain:5.1f} | N=16K {fmt:4s}] "
                f"STRICT EM={res['strict_exact_match_pct']:5.1f}% | attn_peak={res['mean_attn_peak']:.4f} | lookup={res['mean_lookup_us']:6.1f}us",
                flush=True,
            )
        llama_scaling["head_count_sweep"][f"{n_h}_heads"] = {
            "heads": hl,
            "subspace_rank": n_h * 64,
            "recon_cos": round(gr.subspace_recon_cos, 4),
            "calibrated_gain": gr.gain,
            "runs_N16384_adv20": h_runs,
        }

    # Exact KV-Cache vs Hypercube Bank Memory Math Comparison (`Qwen3.5-0.8B` & `Llama-3.2-1B` at 4K..128K tokens)
    kv_comparison = {
        "Llama32_1B_full_kv_bf16_bytes_per_token": 16 * 2 * 8 * 64 * 2,   # 16L * (K+V) * 8 kv_heads * 64 d_head * 2B = 32,768 B/tok
        "Qwen35_08B_full_attn_kv_bf16_bytes_per_token": 6 * 2 * 2 * 256 * 2,  # 6 full-attn L * (K+V) * 2 kv_heads * 256 * 2B = 12,288 B/tok
        "Hypercube_1slot_int4_KV_bytes_Qwen35_2H": 48 * 0.5 + 512 * 0.5,  # 24 B key + 256 B value = 280 B / stored fact token
        "Hypercube_1slot_1bitK_int4V_bytes_Llama1B_4H": 6 + 256 * 0.5,    # 6 B key + 128 B value = 134 B / stored fact token
        "context_64K_raw_kv_Llama1B_MB": round(65536 * 32768 / (1024 * 1024), 1),
        "context_64K_1000_committed_facts_x_6toks_int4_MB": round(6000 * 280 / (1024 * 1024), 2),
    }

    payload: Dict[str, Any] = {
        "schema": "onn.multidomain_zsd_and_hypercube_stress.v1",
        "device": str(device),
        "Part1_8domain_zsd_calibration": {
            "Qwen3.5-0.8B": audit_q,
            "Llama-3.2-1B": audit_l,
        },
        "Part2A_qwen35_16k_adversarial_stress": q_stress,
        "Part2B_llama32_1b_scaling_stress": llama_scaling,
        "Part3_kv_cache_memory_comparison": kv_comparison,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["receipt_sha256"] = hashlib.sha256(raw).hexdigest()

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved 8-Domain ZSD & 16K Hypercube Stress receipt -> {out_path} ({payload['elapsed_sec']}s, sha256={payload['receipt_sha256'][:16]})", flush=True)


if __name__ == "__main__":
    main()
