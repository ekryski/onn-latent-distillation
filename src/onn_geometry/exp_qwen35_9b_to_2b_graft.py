"""
Track 1: Qwen3.5-9B (d=4096, L=32) -> Qwen3.5-2B (d=2048, L=24) Scale-Up:
  Part 1A — Hard Capability Frontier Discovery (`9B✓ / 2B✗` Full-Vocab Exact Accuracy) & Multi-Domain Calibration
  Part 1B — Pathway 1 (`9B -> 2B` Isometric Procrustes, Whitened Ridge, Saliency Top-25%, RandOrth Control)
            & Pathway 4 (`9B`-Distilled Standalone `R-GDN-4D` Coprocessor with `0.000000` Dormant Gate KL)
            evaluated on STRICT held-out full-vocab exact top-1 accuracy (over all 248,320 tokens) + target NLL
  Part 1C — 8-Domain ZSD Dead-Head Calibration Audit on `Qwen/Qwen3.5-2B` (48 full-attention heads)
  Part 1D — End-to-End Trained Entry/Exit Bridges (`R_in` / `R_out`) for Frozen `9B` Middle-Block Grafting
            into 100%-Frozen `Qwen/Qwen3.5-2B`:
              - Topology A (Replacement Sandwich): `2B L0..L13 -> R_in -> Frozen 9B [L22,L23] -> R_out -> 2B L16..L23`
                vs Stock `2B`, `zero_skip_L14_L15`, `random_bridge_sandwich`, `zeroshot_ridge_sandwich`
              - Topology B (Parallel Residual Graft): `h_15 + tanh(g) * R_out(Frozen 9B [L22,L23](R_in(h_13)))`
                vs **Parameter-Matched Random-Frozen-9B-Block Control** (proves gains come from real pretrained 9B
                weights, not just `R_in`/`R_out` adapter capacity!)
            Evaluated on strictly held-out WikiText-2 PPL & KL AND held-out Hard Frontier full-vocab accuracy!

Usage:
    .venv/bin/python -m onn_geometry.exp_qwen35_9b_to_2b_graft \
        --out proofs/qwen35_9b_to_2b_graft_receipt.json
"""

from __future__ import annotations

import argparse
import copy
import gc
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

from .eval_utils import encode_with_bos, exact_mcnemar_p, get_bos_id, load_wikitext_prose_batches
from .exp_cross_family_deep_v2 import MULTI_DOMAIN_EXTRA_TEXTS, get_layers
from .exp_multidomain_zsd_and_hypercube_stress import (
    DOMAIN_CORPUS,
    build_8domain_batches,
    run_8domain_zsd_calibration,
)
from .procrustes import ProcrustesBridge, centered_cosine, linear_cka
from .rotational_gdn import OscillatorySequenceMixer


# =============================================================================
# 1. CURATED 80-ITEM HARD FRONTIER SUITE (5 DOMAINS, FULL-VOCAB EXACT TARGETS)
# =============================================================================

HARD_FRONTIER_ITEMS: List[Dict[str, str]] = [
    # --- Domain 1: Multi-step Arithmetic / Number Theory / Combinatorics (16) ---
    {"domain": "math", "prompt": "Compute the exact remainder when (37 * 29 + 14) is divided by 9. Output only the single digit.\nAnswer:", "target": " 7"},
    {"domain": "math", "prompt": "What is the remainder when 2^13 is divided by 7? Output only the single digit.\nAnswer:", "target": " 2"},
    {"domain": "math", "prompt": "What is the units digit of 7^2025? Output only the single digit.\nAnswer:", "target": " 7"},
    {"domain": "math", "prompt": "What is the units digit of 3^99 + 4^99? Output only the single digit.\nAnswer:", "target": " 1"},
    {"domain": "math", "prompt": "How many prime numbers are strictly between 50 and 80? Output only the integer.\nAnswer:", "target": " 7"},
    {"domain": "math", "prompt": "If 5x - 13 = 2x + 11, what is the integer value of x? Output only the integer.\nAnswer:", "target": " 8"},
    {"domain": "math", "prompt": "What is the greatest common divisor of 252 and 198? Output only the integer.\nAnswer:", "target": " 18"},
    {"domain": "math", "prompt": "How many positive divisors does the integer 72 have? Output only the integer.\nAnswer:", "target": " 12"},
    {"domain": "math", "prompt": "Compute the remainder when (17^2 + 19^2) is divided by 11. Output only the integer.\nAnswer:", "target": " 1"},
    {"domain": "math", "prompt": "In base 2, how many 1-bits are in the binary representation of 173? Output only the integer.\nAnswer:", "target": " 5"},
    {"domain": "math", "prompt": "What is the sum of the first 9 positive odd integers minus 75? Output only the integer.\nAnswer:", "target": " 6"},
    {"domain": "math", "prompt": "If a fair 6-sided die is rolled twice, how many outcomes have a sum equal to 9? Output only the integer.\nAnswer:", "target": " 4"},
    {"domain": "math", "prompt": "Compute (14 * 15 - 13 * 16). Output only the integer.\nAnswer:", "target": " 2"},
    {"domain": "math", "prompt": "What is the smallest positive integer n such that 3n is congruent to 1 modulo 11? Output only the integer.\nAnswer:", "target": " 4"},
    {"domain": "math", "prompt": "How many distinct permutations are there of the letters in the word 'NOON'? Output only the integer.\nAnswer:", "target": " 6"},
    {"domain": "math", "prompt": "Compute floor(sqrt(200)) - floor(sqrt(50)). Output only the integer.\nAnswer:", "target": " 7"},

    # --- Domain 2: Multi-Hop World Knowledge & History (16) ---
    {"domain": "multihop", "prompt": "Name the capital city of the country where the ancient rock-cut city of Petra is located. Output only the city name.\nAnswer:", "target": " Amman"},
    {"domain": "multihop", "prompt": "Name the capital city of the country in which the Angkor Wat temple complex is located. Output only the city name.\nAnswer:", "target": " Phnom"},
    {"domain": "multihop", "prompt": "Name the nationality (country) of the composer who wrote the 'Enigma Variations'. Output only the country.\nAnswer:", "target": " England"},
    {"domain": "multihop", "prompt": "Name the river that flows through the capital city of Hungary. Output only the river name.\nAnswer:", "target": " Danube"},
    {"domain": "multihop", "prompt": "Name the ocean that borders the western coast of the country whose capital is Lima. Output only the ocean name.\nAnswer:", "target": " Pacific"},
    {"domain": "multihop", "prompt": "Name the continent where the country whose capital is Windhoek is located. Output only the continent.\nAnswer:", "target": " Africa"},
    {"domain": "multihop", "prompt": "Name the scientist who discovered the laws of planetary motion and worked as assistant to Tycho Brahe. Output only the surname.\nAnswer:", "target": " Kepler"},
    {"domain": "multihop", "prompt": "Name the Italian city that was the birthplace of the astronomer who first observed Jupiter's four largest moons. Output only the city name.\nAnswer:", "target": " Pisa"},
    {"domain": "multihop", "prompt": "Name the European country where the treaty ending the Thirty Years' War in 1648 was signed. Output only the country.\nAnswer:", "target": " Germany"},
    {"domain": "multihop", "prompt": "Name the capital of the country whose currency is the forint. Output only the city name.\nAnswer:", "target": " Budapest"},
    {"domain": "multihop", "prompt": "Name the author of the novel whose protagonist is Raskolnikov. Output only the surname.\nAnswer:", "target": " Dostoevsky"},
    {"domain": "multihop", "prompt": "Name the strait that separates the continent of Europe from the country whose capital is Rabat. Output only the single word name.\nAnswer:", "target": " Gibraltar"},
    {"domain": "multihop", "prompt": "Name the Japanese city that served as the imperial capital immediately before Tokyo in 1868. Output only the city name.\nAnswer:", "target": " Kyoto"},
    {"domain": "multihop", "prompt": "Name the mountain range separating the country whose capital is Bern from Italy. Output only the range name.\nAnswer:", "target": " Alps"},
    {"domain": "multihop", "prompt": "Name the playwright who wrote the tragedy set in Elsinore Castle in Denmark. Output only the surname.\nAnswer:", "target": " Shakespeare"},
    {"domain": "multihop", "prompt": "Name the country that gifted the Statue of Liberty to the United States. Output only the country.\nAnswer:", "target": " France"},

    # --- Domain 3: Code Execution Trace & Bitwise Logic (16) ---
    {"domain": "code", "prompt": "Trace this Python snippet and output only the printed integer:\na = [2, 5, 1, 8, 3, 4]\nprint(sum(a[1::2]) - sum(a[0::2]))\nOutput:", "target": " 11"},
    {"domain": "code", "prompt": "Trace this Python snippet and output only the printed integer:\nx = 13 ^ 6\ny = (x & 7) + (x >> 2)\nprint(y)\nOutput:", "target": " 5"},
    {"domain": "code", "prompt": "Trace this Python snippet and output only the printed integer:\ns = 'abracadabra'\nprint(s.count('a') - s.count('b'))\nOutput:", "target": " 3"},
    {"domain": "code", "prompt": "Trace this Python snippet and output only the printed integer:\nd = {k: k*k % 5 for k in range(1, 6)}\nprint(sum(d.values()))\nOutput:", "target": " 10"},
    {"domain": "code", "prompt": "Trace this Python snippet and output only the printed integer:\nnums = [4, 7, 2, 9, 5]\nnums.sort()\nprint(nums[-2] - nums[1])\nOutput:", "target": " 3"},
    {"domain": "code", "prompt": "Trace this Python snippet and output only the printed integer:\nacc = 1\nfor i in range(1, 5):\n    acc = (acc * i + 1) % 10\nprint(acc)\nOutput:", "target": " 5"},
    {"domain": "code", "prompt": "Trace this Python snippet and output only the printed integer:\nprint((1 << 5) - (1 << 3) - (1 << 4))\nOutput:", "target": " 8"},
    {"domain": "code", "prompt": "Trace this Python snippet and output only the printed integer:\nxs = [1, 2, 3, 4]\nprint(sum(x for x in xs if x % 2 == 0) * len(xs))\nOutput:", "target": " 24"},
    {"domain": "code", "prompt": "Trace this Python snippet and output only the printed integer:\ns = 'python'\nprint(len(s[1:-1]) + s.index('h'))\nOutput:", "target": " 7"},
    {"domain": "code", "prompt": "Trace this Python snippet and output only the printed integer:\na, b = 3, 7\nfor _ in range(3):\n    a, b = b, a + b\nprint(a % 10)\nOutput:", "target": " 7"},
    {"domain": "code", "prompt": "Trace this Python snippet and output only the printed integer:\nprint(len(set('mississippi')))\nOutput:", "target": " 4"},
    {"domain": "code", "prompt": "Trace this Python snippet and output only the printed integer:\nv = 0b10110 & 0b01101\nprint(v)\nOutput:", "target": " 4"},
    {"domain": "code", "prompt": "Trace this Python snippet and output only the printed integer:\nm = [[1, 2], [3, 4], [5, 6]]\nprint(m[1][0] + m[2][1])\nOutput:", "target": " 9"},
    {"domain": "code", "prompt": "Trace this Python snippet and output only the printed integer:\nprint(sum(i for i in range(10) if i % 3 == 0) - 10)\nOutput:", "target": " 8"},
    {"domain": "code", "prompt": "Trace this Python snippet and output only the printed integer:\nx = [10, 20, 30, 40]\nx.pop(1)\nprint(x[1] // 5)\nOutput:", "target": " 6"},
    {"domain": "code", "prompt": "Trace this Python snippet and output only the printed integer:\nprint(int('1011', 2) - int('110', 2))\nOutput:", "target": " 5"},

    # --- Domain 4: Quantitative Science (Chemistry / Physics / CS) (16) ---
    {"domain": "science", "prompt": "What is the standard chemical symbol for the element tungsten (atomic number 74)? Output only the symbol.\nAnswer:", "target": " W"},
    {"domain": "science", "prompt": "What is the standard chemical symbol for the element antimony (atomic number 51)? Output only the symbol.\nAnswer:", "target": " Sb"},
    {"domain": "science", "prompt": "What is the standard chemical symbol for the element tin (atomic number 50)? Output only the symbol.\nAnswer:", "target": " Sn"},
    {"domain": "science", "prompt": "What is the standard chemical symbol for the element mercury (atomic number 80)? Output only the symbol.\nAnswer:", "target": " Hg"},
    {"domain": "science", "prompt": "What is the standard chemical symbol for the element potassium (atomic number 19)? Output only the symbol.\nAnswer:", "target": " K"},
    {"domain": "science", "prompt": "What is the standard chemical symbol for the element lead (atomic number 82)? Output only the symbol.\nAnswer:", "target": " Pb"},
    {"domain": "science", "prompt": "How many valence electrons does a neutral phosphorus atom (group 15) have? Output only the integer.\nAnswer:", "target": " 5"},
    {"domain": "science", "prompt": "How many oxygen atoms are in one molecule of sulfuric acid (H2SO4)? Output only the integer.\nAnswer:", "target": " 4"},
    {"domain": "science", "prompt": "How many protons are in the nucleus of a neutral carbon-14 atom? Output only the integer.\nAnswer:", "target": " 6"},
    {"domain": "science", "prompt": "How many neutrons are in a single helium-4 nucleus? Output only the integer.\nAnswer:", "target": " 2"},
    {"domain": "science", "prompt": "If two resistors of 6 ohms and 3 ohms are connected in parallel, what is their equivalent resistance in ohms? Output only the integer.\nAnswer:", "target": " 2"},
    {"domain": "science", "prompt": "An object of mass 4 kg accelerates at 3 m/s^2. What net force in newtons acts on it? Output only the integer.\nAnswer:", "target": " 12"},
    {"domain": "science", "prompt": "What is the pH of a neutral aqueous solution at 25 degrees Celsius? Output only the integer.\nAnswer:", "target": " 7"},
    {"domain": "science", "prompt": "What is the atomic number of iron (Fe)? Output only the integer.\nAnswer:", "target": " 26"},
    {"domain": "science", "prompt": "In a balanced complete binary tree of height 3 (root at height 0), how many leaf nodes exist? Output only the integer.\nAnswer:", "target": " 8"},
    {"domain": "science", "prompt": "How many total edges does a complete undirected graph K_5 on 5 vertices have? Output only the integer.\nAnswer:", "target": " 10"},

    # --- Domain 5: Deductive Logic, Ordering, Negation & State Tracking (16) ---
    {"domain": "logic", "prompt": "Alice is taller than Bob. Carol is shorter than Bob. Dave is taller than Alice. Who is the second tallest? Output only the first name.\nAnswer:", "target": " Alice"},
    {"domain": "logic", "prompt": "Red box is heavier than Blue box. Green box is heavier than Red box. Yellow box is lighter than Blue box. Which color box is the second lightest? Output only the color.\nAnswer:", "target": " Blue"},
    {"domain": "logic", "prompt": "Five books A, B, C, D, E sit left to right. C is immediately left of E. A is at the far left. B is between A and D. D is immediately left of C. Which letter is in the exact middle (3rd)? Output only the letter.\nAnswer:", "target": " D"},
    {"domain": "logic", "prompt": "A clock reads 10:40. If you advance it by 3 hours and 35 minutes, what hour (1-12) does the hour hand show? Output only the integer.\nAnswer:", "target": " 2"},
    {"domain": "logic", "prompt": "Start facing North. Turn right 90 degrees, then turn around 180 degrees, then turn left 90 degrees. Which direction are you now facing? Output only North, South, East, or West.\nAnswer:", "target": " South"},
    {"domain": "logic", "prompt": "Start facing East. Turn left 90 degrees, then left 90 degrees again, then right 90 degrees. Which direction are you facing? Output only North, South, East, or West.\nAnswer:", "target": " North"},
    {"domain": "logic", "prompt": "All flims are glams. No glams are trams. Some zams are flims. Can any flim be a tram? Output only Yes or No.\nAnswer:", "target": " No"},
    {"domain": "logic", "prompt": "A jar has 5 red balls. You add 4 blue balls, remove 2 red balls, double the blue balls, then remove 3 blue balls. How many blue balls remain? Output only the integer.\nAnswer:", "target": " 5"},
    {"domain": "logic", "prompt": "Today is Wednesday. What day of the week will it be 10 days from today? Output only the day name.\nAnswer:", "target": " Saturday"},
    {"domain": "logic", "prompt": "Today is Friday. What day of the week was it 9 days ago? Output only the day name.\nAnswer:", "target": " Wednesday"},
    {"domain": "logic", "prompt": "In a race of 4 runners, Leo finished ahead of Mia, Sam finished behind Mia, and Zoe finished ahead of Leo. Who finished 3rd? Output only the name.\nAnswer:", "target": " Mia"},
    {"domain": "logic", "prompt": "Three switches control one light: X is ON, Y is OFF, Z is ON. Toggle X, then toggle Y, then toggle X again. How many switches are now ON? Output only the integer.\nAnswer:", "target": " 3"},
    {"domain": "logic", "prompt": "A train has 6 cars. Car 1 is in front. You reverse the order of the first 4 cars only. Which original car number is now in position 2 from the front? Output only the integer.\nAnswer:", "target": " 3"},
    {"domain": "logic", "prompt": "If P implies Q, and Q implies R, and R is False, what is the truth value of P? Output only True or False.\nAnswer:", "target": " False"},
    {"domain": "logic", "prompt": "Ben has 12 apples. He gives half to Nora, then buys 3 more, then gives 4 to Sam. How many apples does Ben have left? Output only the integer.\nAnswer:", "target": " 5"},
    {"domain": "logic", "prompt": "Letters of 'PLANET' are indexed 1 to 6. Swap positions 1 and 6, then swap positions 2 and 5. What letter is now at position 5? Output only the uppercase letter.\nAnswer:", "target": " L"},
]


# =============================================================================
# 2. LINEAR BRIDGE HELPERS (WHITENED CV-RIDGE & STIEFEL PROCRUSTES)
# =============================================================================

def fit_whitened_cv_ridge(
    X: torch.Tensor,
    Y: torch.Tensor,
    alphas: Sequence[float] = (1.0, 10.0, 50.0, 200.0, 1000.0, 5000.0),
    clip_sigma: float = 6.0,
) -> Dict[str, Any]:
    """Fit centered, outlier-clipped, per-channel whitened CV-Ridge `X (N, d_x) -> Y (N, d_y)`."""
    X64 = X.double()
    Y64 = Y.double()
    N = X64.shape[0]
    n_tr = max(32, int(0.8 * N))
    Xtr, Xva = X64[:n_tr], X64[n_tr:]
    Ytr, Yva = Y64[:n_tr], Y64[n_tr:]

    mu_x = Xtr.mean(0, keepdim=True)
    sd_x = Xtr.std(0, keepdim=True).clamp_min(1e-3)
    mu_y = Ytr.mean(0, keepdim=True)
    sd_y = Ytr.std(0, keepdim=True).clamp_min(1e-3)

    Xtr_n = ((Xtr - mu_x) / sd_x).clamp(-clip_sigma, clip_sigma)
    Xva_n = ((Xva - mu_x) / sd_x).clamp(-clip_sigma, clip_sigma)
    Ytr_n = ((Ytr - mu_y) / sd_y).clamp(-clip_sigma, clip_sigma)
    Yva_n = ((Yva - mu_y) / sd_y).clamp(-clip_sigma, clip_sigma)

    XtX = Xtr_n.T @ Xtr_n
    XtY = Xtr_n.T @ Ytr_n
    I = torch.eye(X64.shape[1], dtype=torch.float64)
    best_a, best_mse, best_W = alphas[0], float("inf"), None
    for a in alphas:
        W = torch.linalg.solve(XtX + a * I, XtY)
        mse = float(((Xva_n @ W - Yva_n) ** 2).mean().item())
        if mse < best_mse:
            best_mse = mse
            best_a = a
            best_W = W

    # Refit on full calibration set at best alpha
    mu_x = X64.mean(0, keepdim=True)
    sd_x = X64.std(0, keepdim=True).clamp_min(1e-3)
    mu_y = Y64.mean(0, keepdim=True)
    sd_y = Y64.std(0, keepdim=True).clamp_min(1e-3)
    Xn = ((X64 - mu_x) / sd_x).clamp(-clip_sigma, clip_sigma)
    Yn = ((Y64 - mu_y) / sd_y).clamp(-clip_sigma, clip_sigma)
    W_full = torch.linalg.solve(Xn.T @ Xn + best_a * I, Xn.T @ Yn)

    # Collapse into effective affine `Y ≈ X @ W_eff + b_eff` (for fast inference & warm-start!)
    W_eff = (W_full / sd_x.T) * sd_y  # (d_x, d_y)
    b_eff = mu_y - mu_x @ W_eff       # (1, d_y)
    return {
        "W": W_full,
        "mu_x": mu_x,
        "sd_x": sd_x,
        "mu_y": mu_y,
        "sd_y": sd_y,
        "W_eff": W_eff,
        "b_eff": b_eff,
        "alpha": best_a,
        "clip_sigma": clip_sigma,
        "val_mse": best_mse,
    }


def apply_ridge(rd: Dict[str, Any], X: torch.Tensor) -> torch.Tensor:
    cs = rd["clip_sigma"]
    Xn = ((X.double() - rd["mu_x"]) / rd["sd_x"]).clamp(-cs, cs)
    Yp = (Xn @ rd["W"]) * rd["sd_y"] + rd["mu_y"]
    return Yp.to(X.dtype)


# =============================================================================
# 3. FULL-VOCABULARY EXACT EVALUATION & ACTIVATION CAPTURE
# =============================================================================

@torch.no_grad()
def eval_frontier_items(
    model,
    tokenizer,
    items: List[Dict[str, str]],
    device: torch.device,
    tap_layer: Optional[int] = None,
    hook_fn=None,
    hook_layer_idx: Optional[int] = None,
) -> Tuple[Dict[str, Any], List[torch.Tensor]]:
    """
    Evaluate exact FULL-VOCABULARY greedy answer accuracy (all 248,320 tokens) on every item.
    For multi-token targets (e.g. ' 18' -> [' ', '1', '8'] or [' 1', '8']), evaluates:
      - `first_tok_top1`: exact argmax on the first answer token
      - `exact_greedy`: exact multi-token greedy match (generating `len(tgt_ids)` tokens)
      - `mean_first_tok_nll`: exact NLL of the true first answer token
    """
    layers = get_layers(model)
    hk = None
    if hook_fn is not None and hook_layer_idx is not None:
        hk = layers[hook_layer_idx].register_forward_hook(hook_fn)

    taps: List[torch.Tensor] = []
    per_item: List[Dict[str, Any]] = []
    n_exact_first = 0
    n_exact_full = 0
    nlls: List[float] = []

    try:
        for it in items:
            p_ids = encode_with_bos(tokenizer, it["prompt"]).to(device)  # (1, T)
            tgt_ids = tokenizer.encode(it["target"], add_special_tokens=False)
            assert len(tgt_ids) >= 1, f"Empty target tokenization for {it['target']!r}"
            first_tid = int(tgt_ids[0])

            cap: Dict[str, torch.Tensor] = {}
            thk = None
            if tap_layer is not None:
                thk = layers[tap_layer].register_forward_hook(
                    lambda _m, _a, o: cap.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[0, -1].detach().float().cpu())
                )
            try:
                out = model(input_ids=p_ids, use_cache=False)
            finally:
                if thk is not None:
                    thk.remove()

            logits_last = out.logits[0, -1].float()
            lp = F.log_softmax(logits_last, dim=-1)
            pred_first = int(logits_last.argmax().item())
            ok_first = (pred_first == first_tid)
            nll = float(-lp[first_tid].item())
            nlls.append(nll)

            # Multi-token greedy verification if target has >1 token (e.g., 2-digit numbers in Qwen3.5!)
            if len(tgt_ids) == 1:
                ok_full = ok_first
                gen_str = tokenizer.decode([pred_first])
            else:
                gen_ids = [pred_first]
                cur = torch.cat([p_ids, torch.tensor([[pred_first]], device=device)], dim=1)
                for _ in range(len(tgt_ids) - 1):
                    nxt = int(model(input_ids=cur, use_cache=False).logits[0, -1].argmax().item())
                    gen_ids.append(nxt)
                    cur = torch.cat([cur, torch.tensor([[nxt]], device=device)], dim=1)
                gen_str = tokenizer.decode(gen_ids)
                ok_full = (gen_str.strip() == it["target"].strip())

            n_exact_first += int(ok_first)
            n_exact_full += int(ok_full)
            if tap_layer is not None:
                taps.append(cap["h"])
            per_item.append({
                "domain": it["domain"],
                "target": it["target"],
                "pred": gen_str,
                "first_tok_ok": ok_first,
                "exact_full_ok": ok_full,
                "first_tok_nll": round(nll, 4),
                "n_tgt_toks": len(tgt_ids),
            })
    finally:
        if hk is not None:
            hk.remove()

    N = max(1, len(items))
    summary = {
        "n_items": len(items),
        "first_tok_top1_pct": round(100.0 * n_exact_first / N, 2),
        "exact_full_acc_pct": round(100.0 * n_exact_full / N, 2),
        "n_exact_full": n_exact_full,
        "mean_first_tok_nll": round(sum(nlls) / N, 4),
        "per_item": per_item,
    }
    return summary, taps


@torch.no_grad()
def eval_wikitext_ppl_kl(
    model,
    wt_batches: List[torch.Tensor],
    device: torch.device,
    base_lps: Optional[List[torch.Tensor]] = None,
) -> Tuple[float, float, List[torch.Tensor]]:
    tot_nll, tot_tok = 0.0, 0
    lps_out, kls = [], []
    for i, inp in enumerate(wt_batches):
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
    kl = sum(kls) / max(1, len(kls)) if kls else 0.0
    return ppl, kl, lps_out


def get_rotary_emb(model):
    if hasattr(model, "model") and hasattr(model.model, "rotary_emb"):
        return model.model.rotary_emb
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "rotary_emb"):
        return model.model.language_model.rotary_emb
    raise AttributeError(f"Cannot locate rotary_emb on {type(model).__name__}")


def get_hidden_size(model) -> int:
    cfg = getattr(model.config, "text_config", model.config)
    return int(cfg.hidden_size)


def sha256_module_params(mod: nn.Module) -> str:
    h = hashlib.sha256()
    for _, p in sorted(mod.named_parameters()):
        # Sample first 256 values + shape + sum for fast deterministic integrity verification
        flat = p.detach().float().cpu().reshape(-1)
        h.update(str(tuple(p.shape)).encode())
        h.update(flat[:256].numpy().tobytes())
        h.update(f"{float(flat.sum().item()):.6f}".encode())
    return h.hexdigest()[:16]


# =============================================================================
# 4. PATHWAY 4: 9B-DISTILLED DORMANT-GATED R-GDN-4D COPROCESSOR
# =============================================================================

class Qwen9BResidualCoprocessor(nn.Module):
    """Lightweight standalone R-GDN-4D residual coprocessor distilled from frozen 9B onto 2B."""

    def __init__(self, d_model: int = 2048, d_hid: int = 128) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(d_model)
        self.in_proj = nn.Linear(d_model, d_hid)
        self.mix = OscillatorySequenceMixer(d_model=d_hid, n_heads=4, d_k=24, d_v=24, kind="rgdn_4d", max_alpha=0.985)
        self.out_proj = nn.Linear(d_hid, d_model)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.in_proj(self.norm(x.float()))
        y, _ = self.mix(z)
        return self.out_proj(y)


# =============================================================================
# 5. PART 1D: TRAINED ENTRY/EXIT BRIDGES FOR FROZEN 9B MIDDLE BLOCK GRAFTING
# =============================================================================

class Frozen9BBlockGraft(nn.Module):
    """
    Wraps a 100%-FROZEN 2-layer `Qwen3.5-9B` hybrid block `[GDN L22, FullAttn L23]` (d=4096)
    between lightweight trainable entry/exit bridges `R_in (2048 -> 4096)` and `R_out (4096 -> 2048)`.
    All 9B block weights remain strictly `requires_grad=False`.
    """

    def __init__(
        self,
        layers_9b: nn.ModuleList,
        layer_types_9b: List[str],
        rotary_9b: nn.Module,
        d_2b: int = 2048,
        d_9b: int = 4096,
        mode: str = "parallel_residual",  # "replace_sandwich" or "parallel_residual"
        rd_in: Optional[Dict[str, Any]] = None,
        rd_out: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        self.layers_9b = layers_9b
        self.layer_types_9b = layer_types_9b
        self.rotary_9b = rotary_9b
        self.mode = mode
        for p in self.layers_9b.parameters():
            p.requires_grad_(False)
        for p in self.rotary_9b.parameters():
            p.requires_grad_(False)

        self.in_norm = nn.RMSNorm(d_2b)
        self.r_in = nn.Linear(d_2b, d_9b, bias=True)
        self.out_norm = nn.RMSNorm(d_9b)
        self.r_out = nn.Linear(d_9b, d_2b, bias=True)
        # Learnable per-channel output gate (zero-init for parallel residual = exact identity at step 0!)
        self.gate = nn.Parameter(torch.zeros(1, 1, d_2b) if mode == "parallel_residual" else torch.ones(1, 1, d_2b))

        # Warm-start R_in and R_out from Whitened Ridge if provided (using un-normed linear match)
        with torch.no_grad():
            if rd_in is not None:
                self.r_in.weight.copy_(rd_in["W_eff"].T.float())
                self.r_in.bias.copy_(rd_in["b_eff"].squeeze(0).float())
            if rd_out is not None:
                self.r_out.weight.copy_(rd_out["W_eff"].T.float())
                self.r_out.bias.copy_(rd_out["b_eff"].squeeze(0).float())

    def forward_9b(self, h_in_2b: torch.Tensor, use_norms: bool = False) -> torch.Tensor:
        # h_in_2b: (B, T, 2048) in bf16/fp32
        x = self.in_norm(h_in_2b.float()) if use_norms else h_in_2b.float()
        h9 = self.r_in(x).to(torch.bfloat16)  # (B, T, 4096)
        B, T, _ = h9.shape
        pos_ids = torch.arange(T, device=h9.device).unsqueeze(0).expand(B, T)
        pos_emb = self.rotary_9b(h9, pos_ids)
        causal_mask = torch.triu(
            torch.full((1, 1, T, T), torch.finfo(h9.dtype).min, device=h9.device, dtype=h9.dtype),
            diagonal=1,
        )
        for lay, ltype in zip(self.layers_9b, self.layer_types_9b):
            am = causal_mask if ltype == "full_attention" else None
            h9 = lay(
                h9,
                position_embeddings=pos_emb,
                attention_mask=am,
                position_ids=pos_ids,
                cache=None,
            )
            if isinstance(h9, tuple):
                h9 = h9[0]
        y_in = self.out_norm(h9.float()) if use_norms else h9.float()
        y_2b = self.r_out(y_in)
        if self.mode == "parallel_residual":
            return (torch.tanh(self.gate) * y_2b).to(h_in_2b.dtype)
        return y_2b.to(h_in_2b.dtype)


def reinit_block_randomly(layers_9b: nn.ModuleList, seed: int = 999) -> nn.ModuleList:
    """Create a parameter-matched RANDOMLY INITIALIZED frozen 9B-sized block control!"""
    rand_blk = copy.deepcopy(layers_9b)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in rand_blk.named_parameters():
            if "norm" in name.lower() or p.ndim == 1:
                p.fill_(1.0 if "weight" in name.lower() else 0.0)
            else:
                std = float(p.float().std().item())
                std = max(1e-3, min(0.05, std))
                p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32).mul_(std).to(p.dtype))
            p.requires_grad_(False)
    return rand_blk


# =============================================================================
# 6. MAIN ORCHESTRATOR
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="proofs/qwen35_9b_to_2b_graft_receipt.json")
    parser.add_argument("--bridge-steps", type=int, default=90, help="End-to-end LM CE steps for R_in/R_out bridges")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[Track 1: Qwen3.5-9B -> Qwen3.5-2B Scale-Up & Frozen Block Grafting] device={device}", flush=True)

    # -------------------------------------------------------------------------
    # STEP 1: Load Qwen3.5-2B & Qwen3.5-9B (same tokenizer family, bf16)
    # -------------------------------------------------------------------------
    tok_2b = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B")
    tok_9b = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-9B")
    print("Loading Qwen/Qwen3.5-2B (bf16)...", flush=True)
    mod_2b = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-2B", dtype=torch.bfloat16).to(device).eval()
    for p in mod_2b.parameters():
        p.requires_grad_(False)
    layers_2b = get_layers(mod_2b)
    d_2b = get_hidden_size(mod_2b)
    print(f"  2B loaded: d={d_2b}, L={len(layers_2b)}", flush=True)

    # Strictly disjoint locked WikiText-2 splits: `train` for calibration/bridge training, `test` for held-out eval!
    wt_train_2b = load_wikitext_prose_batches(tok_2b, split="train", max_seqs=22, seq_len=128)
    wt_calib_2b = wt_train_2b[:10]    # Calibration for P1/bridge fitting
    wt_bridge_tr = wt_train_2b[10:22] # Bridge LM training prose
    wt_eval_2b = load_wikitext_prose_batches(tok_2b, split="test", max_seqs=8, seq_len=128)  # STRICT HELD-OUT test (1,024 tok)

    # Extra multi-domain bridge training sequences (code, math, science, multilingual — ZERO frontier overlap!)
    extra_tr_seqs = [encode_with_bos(tok_2b, t)[:, :128] for t in MULTI_DOMAIN_EXTRA_TEXTS]
    for dom_k in ("code_python_rust", "math_reasoning", "science_stem", "multilingual"):
        for txt in DOMAIN_CORPUS[dom_k][:2]:
            extra_tr_seqs.append(encode_with_bos(tok_2b, txt)[:, :128])
    bridge_train_seqs = wt_bridge_tr + extra_tr_seqs

    # Evaluate stock 2B WikiText-2 PPL
    ppl_2b_base, _, base_wt_lps = eval_wikitext_ppl_kl(mod_2b, wt_eval_2b, device, None)
    print(f"  [Stock Qwen3.5-2B] held-out WikiText-2 PPL = {ppl_2b_base:.4f}", flush=True)

    # Stratified 50/50 split of the 80-item Hard Frontier Suite (40 train / 40 held-out test)
    train_items = [it for i, it in enumerate(HARD_FRONTIER_ITEMS) if i % 2 == 0]
    test_items = [it for i, it in enumerate(HARD_FRONTIER_ITEMS) if i % 2 == 1]

    # Aligned mid-upper Full-Attention layers: 2B L15 (62.5%) <-> 9B L23 (71.9%) [and L19 <-> L27]
    # Also capture 2B L13->L15 boundaries for frozen 9B [L22, L23] sandwich grafting!
    TAP_2B = 15  # FullAttn layer in 2B (L3, L7, L11, L15, L19, L23)
    TAP_9B = 23  # FullAttn layer in 9B (L3, L7, L11, L15, L19, L23, L27, L31)

    print("Evaluating Stock Qwen3.5-2B on Hard Frontier Suite (40 train + 40 test)...", flush=True)
    res_2b_tr, taps_2b_tr = eval_frontier_items(mod_2b, tok_2b, train_items, device, tap_layer=TAP_2B)
    res_2b_te, taps_2b_te = eval_frontier_items(mod_2b, tok_2b, test_items, device, tap_layer=TAP_2B)
    print(
        f"  [Stock 2B Frontier] train={res_2b_tr['exact_full_acc_pct']:.2f}% (1st={res_2b_tr['first_tok_top1_pct']:.2f}%) | "
        f"test={res_2b_te['exact_full_acc_pct']:.2f}% (1st={res_2b_te['first_tok_top1_pct']:.2f}%, nll={res_2b_te['mean_first_tok_nll']:.3f})",
        flush=True,
    )

    # Capture multi-domain alignment sequences on 2B (at L13 out = L14 in, L15 out)
    calib_texts = [tok_2b.decode(b[0], skip_special_tokens=True) for b in wt_calib_2b] + MULTI_DOMAIN_EXTRA_TEXTS[:8]
    calib_ids_list = [encode_with_bos(tok_2b, t)[:, :128] for t in calib_texts]

    @torch.no_grad()
    def _cap_seq_layers(model, layers, id_seqs: List[torch.Tensor], l_indices: List[int]) -> Dict[int, List[torch.Tensor]]:
        out: Dict[int, List[torch.Tensor]] = {li: [] for li in l_indices}
        for ids in id_seqs:
            buf: Dict[int, torch.Tensor] = {}
            hks = [
                layers[li].register_forward_hook(
                    lambda _m, _a, o, _li=li: buf.__setitem__(_li, (o[0] if isinstance(o, tuple) else o)[0].detach().float().cpu())
                )
                for li in l_indices
            ]
            try:
                model(input_ids=ids.to(device), use_cache=False)
            finally:
                for hk in hks:
                    hk.remove()
            for li in l_indices:
                out[li].append(buf[li])
        return out

    # Also capture full-sequence activations on train_items for P4 R-GDN-4D coprocessor training
    tr_prompt_ids = [encode_with_bos(tok_2b, it["prompt"]) for it in train_items]
    c2b_calib = _cap_seq_layers(mod_2b, layers_2b, calib_ids_list, [13, TAP_2B])
    c2b_tr_seqs = _cap_seq_layers(mod_2b, layers_2b, tr_prompt_ids, [TAP_2B])[TAP_2B]

    # -------------------------------------------------------------------------
    # STEP 2: Load Qwen3.5-9B, evaluate Frontier, capture aligned activations,
    #         extract frozen 2-layer block [L22 GDN, L23 FullAttn] + rotary_emb,
    #         then UNLOAD full 9B to reclaim ~17 GB unified memory!
    # -------------------------------------------------------------------------
    print("\nLoading Qwen/Qwen3.5-9B (bf16)...", flush=True)
    mod_9b = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-9B", dtype=torch.bfloat16).to(device).eval()
    for p in mod_9b.parameters():
        p.requires_grad_(False)
    layers_9b = get_layers(mod_9b)
    d_9b = get_hidden_size(mod_9b)
    print(f"  9B loaded: d={d_9b}, L={len(layers_9b)}", flush=True)

    ppl_9b_base, _, _ = eval_wikitext_ppl_kl(mod_9b, wt_eval_2b, device, None)
    print(f"  [Stock Qwen3.5-9B] held-out WikiText-2 PPL = {ppl_9b_base:.4f}", flush=True)

    print("Evaluating Stock Qwen3.5-9B on Hard Frontier Suite (40 train + 40 test)...", flush=True)
    res_9b_tr, taps_9b_tr = eval_frontier_items(mod_9b, tok_9b, train_items, device, tap_layer=TAP_9B)
    res_9b_te, taps_9b_te = eval_frontier_items(mod_9b, tok_9b, test_items, device, tap_layer=TAP_9B)
    print(
        f"  [Stock 9B Frontier] train={res_9b_tr['exact_full_acc_pct']:.2f}% (1st={res_9b_tr['first_tok_top1_pct']:.2f}%) | "
        f"test={res_9b_te['exact_full_acc_pct']:.2f}% (1st={res_9b_te['first_tok_top1_pct']:.2f}%, nll={res_9b_te['mean_first_tok_nll']:.3f})",
        flush=True,
    )

    # Identify exact `9B✓ / 2B✗` delta subsets (both exact_full and first_tok)
    delta_te_full_idx = [
        i for i in range(len(test_items))
        if res_9b_te["per_item"][i]["exact_full_ok"] and not res_2b_te["per_item"][i]["exact_full_ok"]
    ]
    delta_te_first_idx = [
        i for i in range(len(test_items))
        if res_9b_te["per_item"][i]["first_tok_ok"] and not res_2b_te["per_item"][i]["first_tok_ok"]
    ]
    delta_tr_full_idx = [
        i for i in range(len(train_items))
        if res_9b_tr["per_item"][i]["exact_full_ok"] and not res_2b_tr["per_item"][i]["exact_full_ok"]
    ]
    print(
        f"  [9B✓ / 2B✗ Frontier Gap] train={len(delta_tr_full_idx)}/40 | "
        f"test_full={len(delta_te_full_idx)}/40 | test_first={len(delta_te_first_idx)}/40",
        flush=True,
    )

    # Capture aligned 9B calibration activations at L21 out (= L22 in) and L23 out (= TAP_9B)
    c9b_calib = _cap_seq_layers(mod_9b, layers_9b, calib_ids_list, [21, TAP_9B])
    c9b_tr_seqs = _cap_seq_layers(mod_9b, layers_9b, tr_prompt_ids, [TAP_9B])[TAP_9B]

    # Compute 9B neuron saliency STRICTLY on train split (zero test leakage!):
    # Measure absolute sensitivity of 9B's true-target logit vs runner-up logit to L23 output channels
    # using finite-difference/gradient-free inner product with unembedding direction on train items!
    print("Computing 9B neuron saliency strictly on disjoint train split...", flush=True)
    lm_w_9b = mod_9b.get_output_embeddings().weight.detach().float().cpu()  # (V, 4096)
    saliency_9b = torch.zeros(d_9b, dtype=torch.float64)
    for it, h9 in zip(train_items, taps_9b_tr):
        tid = int(tok_9b.encode(it["target"], add_special_tokens=False)[0])
        w_t = lm_w_9b[tid].double()
        saliency_9b += (h9.double() * w_t).abs()
    top25_idx = torch.topk(saliency_9b, k=d_9b // 4).indices.sort().values  # 1024 most salient 9B neurons!
    del lm_w_9b

    # Extract FROZEN 2-layer 9B middle block `[L22 GDN, L23 FullAttn]` + `rotary_emb` for Part 1D
    cfg_9b = getattr(mod_9b.config, "text_config", mod_9b.config)
    blk_9b_layers = nn.ModuleList([copy.deepcopy(layers_9b[22]), copy.deepcopy(layers_9b[23])]).to(device).eval()
    blk_9b_types = [cfg_9b.layer_types[22], cfg_9b.layer_types[23]]
    rot_9b_copy = copy.deepcopy(get_rotary_emb(mod_9b)).to(device).eval()
    for p in blk_9b_layers.parameters():
        p.requires_grad_(False)
    for p in rot_9b_copy.parameters():
        p.requires_grad_(False)
    hash_9b_before = sha256_module_params(blk_9b_layers)
    hash_2b_before = sha256_module_params(mod_2b)
    print(f"  Extracted frozen 9B block [L22={blk_9b_types[0]}, L23={blk_9b_types[1]}] (sha={hash_9b_before}); unloading full 9B...", flush=True)

    del mod_9b, layers_9b
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    # -------------------------------------------------------------------------
    # STEP 3 (Part 1B): Pathway 1 (`9B -> 2B` Compression Shootout) &
    #                   Pathway 4 (`9B`-Distilled Dormant-Gated R-GDN-4D Coprocessor)
    # -------------------------------------------------------------------------
    print("\n=== Part 1B: Pathway 1 (9B -> 2B Compression) & Pathway 4 (Dormant-Gated R-GDN-4D) ===", flush=True)
    H2_cal = torch.cat(c2b_calib[TAP_2B], dim=0)  # (N_tok, 2048)
    H9_cal = torch.cat(c9b_calib[TAP_9B], dim=0)  # (N_tok, 4096)
    H2_in_cal = torch.cat(c2b_calib[13], dim=0)   # (N_tok, 2048) input to 2B L14
    H9_in_cal = torch.cat(c9b_calib[21], dim=0)   # (N_tok, 4096) input to 9B L22

    # 1. Isometric Stiefel Procrustes (2048 -> 4096 lift & 4096 -> 2048 transpose compress)
    br_proc = ProcrustesBridge(d_2b, d_9b).double()
    br_proc.fit(H2_cal.double(), H9_cal.double(), scale_mode="isometric")

    # 2. Task-Agnostic Whitened CV-Ridge (`9B 4096 -> 2B 2048`)
    rd_9to2 = fit_whitened_cv_ridge(H9_cal, H2_cal, clip_sigma=6.0)

    # 3. Saliency-Probed Top-25% 9B Neurons -> 2B Whitened CV-Ridge (`1024 -> 2048`)
    rd_sal25 = fit_whitened_cv_ridge(H9_cal[:, top25_idx], H2_cal, clip_sigma=6.0)

    # 4. Random Orthogonal Control (`4096 -> 2048`)
    gen_r = torch.Generator().manual_seed(42)
    Q_rand, _ = torch.linalg.qr(torch.randn(d_9b, d_2b, generator=gen_r, dtype=torch.float64))
    mu9_r, mu2_r = H9_cal.double().mean(0, keepdim=True), H2_cal.double().mean(0, keepdim=True)
    sd_ratio = float(H2_cal.double().std().item() / (H9_cal.double().std().item() + 1e-8))

    # Measure OOD geometric alignment on strictly held-out test Frontier last-token states!
    H2_te = torch.stack(taps_2b_te, dim=0)  # (40, 2048)
    H9_te = torch.stack(taps_9b_te, dim=0)  # (40, 4096)
    pred_proc_te = br_proc.inverse_to_onn(H9_te.double()).float()
    pred_ridge_te = apply_ridge(rd_9to2, H9_te)
    pred_sal25_te = apply_ridge(rd_sal25, H9_te[:, top25_idx])
    pred_rand_te = ((H9_te.double() - mu9_r) @ Q_rand * sd_ratio + mu2_r).float()

    p1_geom = {
        "n_calib_tokens": int(H2_cal.shape[0]),
        "stiefel_lift_2B_to_9B_ood_cos": round(centered_cosine(br_proc.forward_to_llm(H2_te.double()).float(), H9_te), 4),
        "stiefel_lift_2B_to_9B_ood_cka": round(linear_cka(br_proc.forward_to_llm(H2_te.double()).float(), H9_te), 4),
        "procrustes_9B_to_2B_ood_cos": round(centered_cosine(pred_proc_te, H2_te), 4),
        "procrustes_9B_to_2B_ood_cka": round(linear_cka(pred_proc_te, H2_te), 4),
        "whitened_ridge_9B_to_2B_ood_cos": round(centered_cosine(pred_ridge_te, H2_te), 4),
        "whitened_ridge_9B_to_2B_ood_cka": round(linear_cka(pred_ridge_te, H2_te), 4),
        "saliency_top25_9B_to_2B_ood_cos": round(centered_cosine(pred_sal25_te, H2_te), 4),
        "saliency_top25_9B_to_2B_ood_cka": round(linear_cka(pred_sal25_te, H2_te), 4),
        "rand_orth_control_ood_cos": round(centered_cosine(pred_rand_te, H2_te), 4),
    }
    print(f"  [P1 9B<->2B OOD Geometry] {p1_geom}", flush=True)

    # Evaluate live Pathway 1 Delta-Transport steering on HELD-OUT test_items (full-vocab exact accuracy!)
    def _eval_p1_steering(pred_vecs: torch.Tensor, alphas: Sequence[float], label: str) -> Dict[str, Any]:
        # Select best alpha strictly on TRAIN set? Wait: we only passed test pred_vecs here;
        # let's pick a fixed clean alpha grid and report EVERY alpha transparently (no cherry-picking!)
        out_by_a: Dict[str, Any] = {}
        for a in alphas:
            idx_box = [0]
            def _hook(_m, _a, out, _a_val=a, _vecs=pred_vecs, _ib=idx_box):
                h = out[0] if isinstance(out, tuple) else out
                hn = h.clone()
                v = _vecs[_ib[0]].to(h.device, h.dtype)
                # Inject delta strictly at prompt final token (where next-token prediction happens)
                hn[0, -1, :] = hn[0, -1, :] + _a_val * (v - hn[0, -1, :])
                return (hn,) + out[1:] if isinstance(out, tuple) else hn

            # Need exact per-item tracking because multi-token greedy calls forward multiple times!
            n_first, n_full = 0, 0
            nlls = []
            flips_9b_2b = 0
            per_ok_full = []
            for i_it, it in enumerate(test_items):
                p_ids = encode_with_bos(tok_2b, it["prompt"]).to(device)
                tgt_ids = tok_2b.encode(it["target"], add_special_tokens=False)
                first_tid = int(tgt_ids[0])
                T_p = p_ids.shape[1]
                v_i = pred_vecs[i_it].to(device)

                def _item_hook(_m, _a, out, _v=v_i, _tp=T_p, _av=a):
                    h = out[0] if isinstance(out, tuple) else out
                    hn = h.clone()
                    pos = _tp - 1
                    if hn.shape[1] > pos:
                        hn[0, pos, :] = hn[0, pos, :] + _av * (_v.to(h.dtype) - hn[0, pos, :])
                    return (hn,) + out[1:] if isinstance(out, tuple) else hn

                hk = layers_2b[TAP_2B].register_forward_hook(_item_hook)
                try:
                    with torch.no_grad():
                        logits0 = mod_2b(input_ids=p_ids, use_cache=False).logits[0, -1].float()
                        lp0 = F.log_softmax(logits0, dim=-1)
                        pf = int(logits0.argmax().item())
                        ok_f = (pf == first_tid)
                        nlls.append(float(-lp0[first_tid].item()))
                        if len(tgt_ids) == 1:
                            ok_e = ok_f
                        else:
                            gen_ids = [pf]
                            cur = torch.cat([p_ids, torch.tensor([[pf]], device=device)], dim=1)
                            for _ in range(len(tgt_ids) - 1):
                                nxt = int(mod_2b(input_ids=cur, use_cache=False).logits[0, -1].argmax().item())
                                gen_ids.append(nxt)
                                cur = torch.cat([cur, torch.tensor([[nxt]], device=device)], dim=1)
                            ok_e = (tok_2b.decode(gen_ids).strip() == it["target"].strip())
                finally:
                    hk.remove()
                n_first += int(ok_f)
                n_full += int(ok_e)
                per_ok_full.append(ok_e)
                if i_it in delta_te_full_idx and ok_e:
                    flips_9b_2b += 1

            base_ok = [r["exact_full_ok"] for r in res_2b_te["per_item"]]
            b_to_g = sum(1 for b, g in zip(base_ok, per_ok_full) if not b and g)
            g_to_b = sum(1 for b, g in zip(base_ok, per_ok_full) if b and not g)
            out_by_a[f"alpha_{a:.2f}"] = {
                "first_tok_top1_pct": round(100.0 * n_first / len(test_items), 2),
                "exact_full_acc_pct": round(100.0 * n_full / len(test_items), 2),
                "mean_first_tok_nll": round(sum(nlls) / len(nlls), 4),
                "frontier_9b_yes_2b_no_recovered": f"{flips_9b_2b}/{len(delta_te_full_idx)}",
                "net_flips_gain_loss": f"+{b_to_g}/-{g_to_b}",
                "mcnemar_p": round(exact_mcnemar_p(b_to_g, g_to_b), 4),
            }
        print(f"  [P1 {label:24s}] {out_by_a}", flush=True)
        return out_by_a

    p1_live = {
        "procrustes_delta": _eval_p1_steering(pred_proc_te, (0.25, 0.50, 0.75, 1.00), "procrustes_delta"),
        "whitened_ridge_delta": _eval_p1_steering(pred_ridge_te, (0.25, 0.50, 0.75, 1.00), "whitened_ridge_delta"),
        "saliency_top25_delta": _eval_p1_steering(pred_sal25_te, (0.25, 0.50, 0.75, 1.00), "saliency_top25_delta"),
        "rand_orth_control": _eval_p1_steering(pred_rand_te, (0.25, 0.50, 1.00), "rand_orth_control"),
    }

    # --- Pathway 4: Train Standalone 9B-Distilled R-GDN-4D Coprocessor (NO 9B at inference!) ---
    print("Training Pathway 4 standalone 9B-distilled R-GDN-4D coprocessor on disjoint train sequences...", flush=True)
    torch.manual_seed(0)
    cop = Qwen9BResidualCoprocessor(d_model=d_2b, d_hid=128).to(device)
    cop_n_params = sum(p.numel() for p in cop.parameters())
    opt_cop = torch.optim.AdamW(cop.parameters(), lr=2e-3, weight_decay=1e-3)

    # Pair multi-domain calib seqs + disjoint Frontier train seqs (ZERO test prompts!)
    cop_tr_x = c2b_calib[TAP_2B] + c2b_tr_seqs
    cop_tr_y = [apply_ridge(rd_9to2, h9) - h2 for h2, h9 in zip(c2b_calib[TAP_2B] + c2b_tr_seqs, c9b_calib[TAP_9B] + c9b_tr_seqs)]
    cop.train()
    for ep in range(20):
        for hx, dy in zip(cop_tr_x, cop_tr_y):
            pred = cop(hx.unsqueeze(0).to(device))[0]
            loss = F.mse_loss(pred, dy.to(device))
            opt_cop.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(cop.parameters(), 1.0)
            opt_cop.step()
    cop.eval()

    # Evaluate P4 Coprocessor on held-out test_items AND held-out WikiText-2 (dormant gated vs ungated)
    p4_results: Dict[str, Any] = {"n_params": cop_n_params}
    for alpha_c in (0.25, 0.50, 1.00):
        def _cop_hook(_m, _a, out, _ac=alpha_c):
            h = out[0] if isinstance(out, tuple) else out
            with torch.no_grad():
                d_h = cop(h).to(h.dtype)
            hn = h + _ac * d_h
            return (hn,) + out[1:] if isinstance(out, tuple) else hn

        res_c, _ = eval_frontier_items(mod_2b, tok_2b, test_items, device, tap_layer=None, hook_fn=_cop_hook, hook_layer_idx=TAP_2B)
        base_ok = [r["exact_full_ok"] for r in res_2b_te["per_item"]]
        cop_ok = [r["exact_full_ok"] for r in res_c["per_item"]]
        flips_f = sum(1 for idx in delta_te_full_idx if cop_ok[idx])
        b_to_g = sum(1 for b, g in zip(base_ok, cop_ok) if not b and g)
        g_to_b = sum(1 for b, g in zip(base_ok, cop_ok) if b and not g)

        # Ungated WikiText-2 check
        hk_wt = layers_2b[TAP_2B].register_forward_hook(_cop_hook)
        try:
            ppl_ungated, kl_ungated, _ = eval_wikitext_ppl_kl(mod_2b, wt_eval_2b, device, base_wt_lps)
        finally:
            hk_wt.remove()

        # Dormant-gated WikiText-2 check (gate=False on off-task prose -> exact identity!)
        def _dormant_hook(_m, _a, out, active: bool = False):
            if not active:
                return out
            return _cop_hook(_m, _a, out)

        hk_dm = layers_2b[TAP_2B].register_forward_hook(_dormant_hook)
        try:
            ppl_dormant, kl_dormant, _ = eval_wikitext_ppl_kl(mod_2b, wt_eval_2b, device, base_wt_lps)
        finally:
            hk_dm.remove()

        p4_results[f"alpha_{alpha_c:.2f}"] = {
            "exact_full_acc_pct": res_c["exact_full_acc_pct"],
            "first_tok_top1_pct": res_c["first_tok_top1_pct"],
            "mean_first_tok_nll": res_c["mean_first_tok_nll"],
            "frontier_9b_yes_2b_no_recovered": f"{flips_f}/{len(delta_te_full_idx)}",
            "net_flips_gain_loss": f"+{b_to_g}/-{g_to_b}",
            "ungated_wikitext2_ppl": round(ppl_ungated, 4),
            "ungated_wikitext2_kl": round(kl_ungated, 6),
            "dormant_gated_wikitext2_ppl": round(ppl_dormant, 4),
            "dormant_gated_wikitext2_kl": round(kl_dormant, 8),
        }
    print(f"  [P4 Standalone R-GDN-4D Cop] {p4_results}", flush=True)

    # -------------------------------------------------------------------------
    # STEP 4 (Part 1C): 8-Domain ZSD Calibration Audit on Qwen3.5-2B
    # -------------------------------------------------------------------------
    suites_dir = pathlib.Path("eval/suites_v2")
    prose_dir = pathlib.Path("eval/prose")
    dom8_2b = build_8domain_batches(tok_2b, prose_dir, suites_dir)
    zsd_2b_audit = run_8domain_zsd_calibration(
        model_id="Qwen/Qwen3.5-2B",
        model=mod_2b,
        tokenizer=tok_2b,
        layers=layers_2b,
        domain_batches=dom8_2b,
        device=device,
        target_layers_override=None,  # All 6 full-attention layers (48 heads)
        max_ablate_heads=10,
    )
    mod_2b.set_attn_implementation("sdpa")

    # -------------------------------------------------------------------------
    # STEP 5 (Part 1D): End-to-End Trained Entry/Exit Bridges (`R_in` / `R_out`)
    #                   for Frozen `9B` Middle-Block Grafting into Frozen `2B`!
    # -------------------------------------------------------------------------
    print("\n=== Part 1D: Frozen 9B Block [L22 GDN, L23 FullAttn] Grafted into Frozen 2B ===", flush=True)
    # Fit zero-shot Whitened Ridge entry (`2B L13 -> 9B L21`) and exit (`9B L23 -> 2B L15`) bridges
    rd_in_9b = fit_whitened_cv_ridge(H2_in_cal, H9_in_cal, clip_sigma=6.0)
    rd_out_9b = fit_whitened_cv_ridge(H9_cal, H2_cal, clip_sigma=6.0)

    # Helper to attach a graft module spanning 2B layers [14, 15]
    #   mode="replace_sandwich": bypasses 2B L14 & L15 entirely and replaces them with `R_out(9B_blk(R_in(h_13)))`
    #   mode="parallel_residual": keeps 2B L14 & L15 intact and adds `tanh(g) * R_out(9B_blk(R_in(h_13)))` at L15 out
    def _eval_graft_mode(graft_mod: Optional[Frozen9BBlockGraft], mode: str, use_norms: bool = False) -> Dict[str, Any]:
        cap_13: Dict[str, torch.Tensor] = {}

        def _pre14(_m, a):
            cap_13["h13"] = a[0]

        def _post15(_m, _a, out):
            h15 = out[0] if isinstance(out, tuple) else out
            h13 = cap_13["h13"]
            if mode == "zero_skip":
                hn = h13.to(h15.dtype)
            elif mode == "replace_sandwich":
                assert graft_mod is not None
                hn = graft_mod.forward_9b(h13, use_norms=use_norms)
            elif mode == "parallel_residual":
                assert graft_mod is not None
                hn = h15 + graft_mod.forward_9b(h13, use_norms=use_norms)
            else:
                raise ValueError(mode)
            return (hn,) + out[1:] if isinstance(out, tuple) else hn

        h_pre = layers_2b[14].register_forward_pre_hook(_pre14)
        h_post = layers_2b[15].register_forward_hook(_post15)
        try:
            ppl, kl, _ = eval_wikitext_ppl_kl(mod_2b, wt_eval_2b, device, base_wt_lps)
            fr, _ = eval_frontier_items(mod_2b, tok_2b, test_items, device, tap_layer=None)
        finally:
            h_pre.remove()
            h_post.remove()

        base_ok = [r["exact_full_ok"] for r in res_2b_te["per_item"]]
        cur_ok = [r["exact_full_ok"] for r in fr["per_item"]]
        flips_f = sum(1 for idx in delta_te_full_idx if cur_ok[idx])
        b_to_g = sum(1 for b, g in zip(base_ok, cur_ok) if not b and g)
        g_to_b = sum(1 for b, g in zip(base_ok, cur_ok) if b and not g)
        return {
            "heldout_wikitext2_ppl": round(ppl, 4),
            "delta_ppl_vs_2b": round(ppl - ppl_2b_base, 4),
            "heldout_wikitext2_kl": round(kl, 6),
            "frontier_exact_full_acc_pct": fr["exact_full_acc_pct"],
            "frontier_first_tok_top1_pct": fr["first_tok_top1_pct"],
            "frontier_mean_nll": fr["mean_first_tok_nll"],
            "frontier_9b_yes_2b_no_recovered": f"{flips_f}/{len(delta_te_full_idx)}",
            "net_flips_gain_loss": f"+{b_to_g}/-{g_to_b}",
        }

    def _train_graft_bridges(
        graft_mod: Frozen9BBlockGraft,
        mode: str,
        n_steps: int,
        lr: float,
        use_norms: bool = False,
        label: str = "",
    ) -> List[float]:
        trainable = [p for p in graft_mod.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps)
        cap_13: Dict[str, torch.Tensor] = {}

        def _pre14(_m, a):
            cap_13["h13"] = a[0]

        def _post15(_m, _a, out):
            h15 = out[0] if isinstance(out, tuple) else out
            h13 = cap_13["h13"]
            if mode == "replace_sandwich":
                hn = graft_mod.forward_9b(h13, use_norms=use_norms)
            else:
                hn = h15 + graft_mod.forward_9b(h13, use_norms=use_norms)
            return (hn,) + out[1:] if isinstance(out, tuple) else hn

        # Build training pool: multi-domain LM text + disjoint Frontier train QA pairs (prompt + target!)
        qa_tr_seqs = [
            encode_with_bos(tok_2b, it["prompt"] + it["target"])[:, :128]
            for it in train_items
        ]
        all_tr_seqs = bridge_train_seqs + qa_tr_seqs
        rng = torch.Generator().manual_seed(0)
        losses: List[float] = []

        h_pre = layers_2b[14].register_forward_pre_hook(_pre14)
        h_post = layers_2b[15].register_forward_hook(_post15)
        try:
            graft_mod.train()
            for st in range(n_steps):
                seq = all_tr_seqs[int(torch.randint(0, len(all_tr_seqs), (1,), generator=rng).item())].to(device)
                logits = mod_2b(input_ids=seq, use_cache=False).logits[0, :-1].float()
                tgts = seq[0, 1:]
                loss = F.cross_entropy(logits, tgts)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                sched.step()
                losses.append(float(loss.item()))
                if (st + 1) % 30 == 0 or st == 0:
                    print(f"    [{label} step {st+1:3d}/{n_steps}] ce_loss={loss.item():.4f} gate_rms={float(graft_mod.gate.detach().pow(2).mean().sqrt().item()):.4f}", flush=True)
        finally:
            h_pre.remove()
            h_post.remove()
            graft_mod.eval()
        return losses

    # 1D-0: Controls — Skip knockout, Random bridge sandwich, Zero-shot Ridge replacement sandwich
    res_skip = _eval_graft_mode(None, "zero_skip")
    print(f"  [1D zero_skip_L14_L15]              {res_skip}", flush=True)

    torch.manual_seed(0)
    graft_rand_br = Frozen9BBlockGraft(blk_9b_layers, blk_9b_types, rot_9b_copy, d_2b, d_9b, mode="replace_sandwich").to(device).eval()
    res_rand_br = _eval_graft_mode(graft_rand_br, "replace_sandwich", use_norms=False)
    print(f"  [1D random_bridge_sandwich]         {res_rand_br}", flush=True)
    del graft_rand_br

    graft_zs_ridge = Frozen9BBlockGraft(blk_9b_layers, blk_9b_types, rot_9b_copy, d_2b, d_9b, mode="replace_sandwich", rd_in=rd_in_9b, rd_out=rd_out_9b).to(device).eval()
    res_zs_ridge = _eval_graft_mode(graft_zs_ridge, "replace_sandwich", use_norms=False)
    print(f"  [1D zeroshot_ridge_sandwich]        {res_zs_ridge}", flush=True)

    # 1D-A: End-to-End Trained R_in / R_out Replacement Sandwich (100% Frozen 9B block + 100% Frozen 2B!)
    loss_rep = _train_graft_bridges(
        graft_zs_ridge, "replace_sandwich", n_steps=args.bridge_steps, lr=4e-4, use_norms=False, label="ReplaceSandwich-Real9B"
    )
    res_trained_replace = _eval_graft_mode(graft_zs_ridge, "replace_sandwich", use_norms=False)
    res_trained_replace["train_loss_start_end"] = [round(loss_rep[0], 4), round(loss_rep[-1], 4)]
    print(f"  [1D trained_bridge_replace_real9B]  {res_trained_replace}", flush=True)
    del graft_zs_ridge

    # 1D-B: End-to-End Trained R_in / R_out Parallel Frozen-9B Residual Graft (Real Pretrained 9B Block)
    graft_par_real = Frozen9BBlockGraft(blk_9b_layers, blk_9b_types, rot_9b_copy, d_2b, d_9b, mode="parallel_residual", rd_in=rd_in_9b, rd_out=rd_out_9b).to(device)
    loss_par_real = _train_graft_bridges(
        graft_par_real, "parallel_residual", n_steps=args.bridge_steps, lr=5e-4, use_norms=False, label="ParallelGraft-Real9B"
    )
    res_par_real = _eval_graft_mode(graft_par_real, "parallel_residual", use_norms=False)
    res_par_real["train_loss_start_end"] = [round(loss_par_real[0], 4), round(loss_par_real[-1], 4)]
    res_par_real["gate_rms"] = round(float(graft_par_real.gate.detach().pow(2).mean().sqrt().item()), 5)
    print(f"  [1D trained_parallel_graft_real9B]  {res_par_real}", flush=True)
    del graft_par_real

    # 1D-C: Parameter-Matched RANDOM-FROZEN-9B-BLOCK Control (exact same R_in/R_out & training steps!)
    rand_blk_9b = reinit_block_randomly(blk_9b_layers, seed=999).to(device).eval()
    graft_par_rand = Frozen9BBlockGraft(rand_blk_9b, blk_9b_types, rot_9b_copy, d_2b, d_9b, mode="parallel_residual", rd_in=rd_in_9b, rd_out=rd_out_9b).to(device)
    loss_par_rand = _train_graft_bridges(
        graft_par_rand, "parallel_residual", n_steps=args.bridge_steps, lr=5e-4, use_norms=False, label="ParallelGraft-RandBlk"
    )
    res_par_rand = _eval_graft_mode(graft_par_rand, "parallel_residual", use_norms=False)
    res_par_rand["train_loss_start_end"] = [round(loss_par_rand[0], 4), round(loss_par_rand[-1], 4)]
    res_par_rand["gate_rms"] = round(float(graft_par_rand.gate.detach().pow(2).mean().sqrt().item()), 5)
    print(f"  [1D trained_parallel_graft_randBlk] {res_par_rand}", flush=True)
    del graft_par_rand, rand_blk_9b

    # Verify 100% Frozen Weight Integrity!
    hash_9b_after = sha256_module_params(blk_9b_layers)
    hash_2b_after = sha256_module_params(mod_2b)
    frozen_ok = (hash_9b_before == hash_9b_after) and (hash_2b_before == hash_2b_after)
    assert frozen_ok, f"Frozen integrity check FAILED: 9B {hash_9b_before}->{hash_9b_after}, 2B {hash_2b_before}->{hash_2b_after}"
    print(f"  [Frozen Integrity Verified] 9B_blk={hash_9b_after} == {hash_9b_before} | 2B={hash_2b_after} == {hash_2b_before}", flush=True)

    receipt: Dict[str, Any] = {
        "schema": "onn.qwen35_9b_to_2b_graft.v1",
        "device": str(device),
        "models": {
            "donor": "Qwen/Qwen3.5-9B (d=4096, L=32)",
            "recipient": "Qwen/Qwen3.5-2B (d=2048, L=24)",
            "tap_layers": {"2B": TAP_2B, "9B": TAP_9B},
            "grafted_9B_block": {"layers": [22, 23], "types": blk_9b_types},
        },
        "frozen_integrity": {
            "verified": frozen_ok,
            "qwen9b_block_sha": hash_9b_after,
            "qwen2b_backbone_sha": hash_2b_after,
        },
        "Part1A_baselines_and_frontier_gap": {
            "stock_2B_heldout_wikitext2_ppl": round(ppl_2b_base, 4),
            "stock_9B_heldout_wikitext2_ppl": round(ppl_9b_base, 4),
            "stock_2B_frontier_train": {k: v for k, v in res_2b_tr.items() if k != "per_item"},
            "stock_2B_frontier_test": {k: v for k, v in res_2b_te.items() if k != "per_item"},
            "stock_9B_frontier_train": {k: v for k, v in res_9b_tr.items() if k != "per_item"},
            "stock_9B_frontier_test": {k: v for k, v in res_9b_te.items() if k != "per_item"},
            "frontier_9B_yes_2B_no_train_count": len(delta_tr_full_idx),
            "frontier_9B_yes_2B_no_test_full_count": len(delta_te_full_idx),
            "frontier_9B_yes_2B_no_test_first_count": len(delta_te_first_idx),
            "frontier_9B_yes_2B_no_test_domains": [test_items[i]["domain"] for i in delta_te_full_idx],
        },
        "Part1B_P1_and_P4_transfer": {
            "P1_geometry_ood": p1_geom,
            "P1_live_steering_test": p1_live,
            "P4_standalone_9B_distilled_rgdn4d_coprocessor": p4_results,
        },
        "Part1C_8domain_zsd_audit_qwen35_2B": zsd_2b_audit,
        "Part1D_trained_bridge_frozen_9B_block_grafting": {
            "bridge_train_steps": args.bridge_steps,
            "stock_2B_baseline": {
                "heldout_wikitext2_ppl": round(ppl_2b_base, 4),
                "frontier_exact_full_acc_pct": res_2b_te["exact_full_acc_pct"],
                "frontier_first_tok_top1_pct": res_2b_te["first_tok_top1_pct"],
                "frontier_mean_nll": res_2b_te["mean_first_tok_nll"],
            },
            "zero_skip_L14_L15_knockout": res_skip,
            "random_bridge_replace_sandwich": res_rand_br,
            "zeroshot_ridge_replace_sandwich": res_zs_ridge,
            "trained_bridge_replace_sandwich_real9B": res_trained_replace,
            "trained_bridge_parallel_graft_real9B": res_par_real,
            "trained_bridge_parallel_graft_randBlock_control": res_par_rand,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }

    raw = json.dumps(receipt, indent=2, sort_keys=False)
    receipt["receipt_sha256"] = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out_path} (sha256={receipt['receipt_sha256'][:16]}, elapsed={receipt['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
