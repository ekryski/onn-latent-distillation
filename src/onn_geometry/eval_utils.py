"""
Clean natural-prose WikiText loader and zero-dependency statistical testing helpers
(exact binomial test, exact McNemar test, paired permutation test, bootstrap 95% CIs).
"""

from __future__ import annotations

import json
import math
import pathlib
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch


def get_bos_id(tokenizer) -> int:
    """Return a clean document-start BOS token ID (`bos_token_id` -> `<|endoftext|>` -> `pad_token_id` -> `eos_token_id`)."""
    if getattr(tokenizer, "bos_token_id", None) is not None:
        return int(tokenizer.bos_token_id)
    # On Qwen3/Qwen3.5, eos_token is `<|im_end|>` (chat turn end) whereas `<|endoftext|>` (pad_token) is doc boundary!
    eot = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    if isinstance(eot, int) and eot >= 0 and eot != getattr(tokenizer, "unk_token_id", -1):
        return int(eot)
    if getattr(tokenizer, "pad_token_id", None) is not None:
        return int(tokenizer.pad_token_id)
    if getattr(tokenizer, "eos_token_id", None) is not None:
        return int(tokenizer.eos_token_id)
    return 0


def encode_with_bos(tokenizer, text: str, device: Optional[torch.device] = None) -> torch.Tensor:
    """Encode prompt with an explicit single BOS token at position 0 (eliminates content-word BOS bug)."""
    bos = get_bos_id(tokenizer)
    toks = tokenizer.encode(text, add_special_tokens=False)
    if not toks or toks[0] != bos:
        toks = [bos] + toks
    t = torch.tensor([toks], dtype=torch.long)
    return t.to(device) if device is not None else t


def load_wikitext_prose_batches(
    tokenizer,
    split: str = "train",
    max_seqs: int = 32,
    seq_len: int = 128,
    prose_dir: pathlib.Path | str = "eval/prose",
) -> List[torch.Tensor]:
    """
    Build strictly disjoint fixed-length natural-prose batches from locked WikiText splits
    (`train`, `validation`, or `test`), always prepending an explicit BOS token at index 0.
    Never touches any evaluation suite (S1..S7)!
    """
    p_dir = pathlib.Path(prose_dir)
    fname = f"wikitext_{split}.jsonl"
    fpath = p_dir / fname
    if not fpath.exists():
        raise FileNotFoundError(f"Missing locked WikiText split: {fpath}. Run eval/prepare_wikitext_prose.py first.")

    bos = get_bos_id(tokenizer)
    toks: List[int] = []
    with fpath.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            ids = tokenizer.encode(row["text"], add_special_tokens=False)
            toks.extend(ids)
            toks.append(bos)
            if len(toks) >= (max_seqs + 2) * seq_len:
                break

    batches: List[torch.Tensor] = []
    stride = seq_len - 1  # leave room for explicit BOS at position 0 of every chunk
    for i in range(0, len(toks) - stride, stride):
        chunk = [bos] + toks[i : i + stride]
        batches.append(torch.tensor([chunk], dtype=torch.long))
        if len(batches) >= max_seqs:
            break
    return batches


def exact_binomial_p_greater(k: int, n: int, p0: float = 0.5) -> float:
    """Exact one-sided binomial P(X >= k | n, p0) using math.comb."""
    if n <= 0:
        return 1.0
    total = 0.0
    for i in range(k, n + 1):
        total += math.comb(n, i) * (p0 ** i) * ((1.0 - p0) ** (n - i))
    return min(1.0, total)


def exact_binomial_p_two_sided(k: int, n: int, p0: float = 0.5) -> float:
    """Exact two-sided binomial p-value for p0 = 0.5."""
    if n <= 0:
        return 1.0
    tail = min(k, n - k)
    p_one = sum(math.comb(n, i) * (p0 ** i) * ((1.0 - p0) ** (n - i)) for i in range(0, tail + 1))
    return min(1.0, 2.0 * p_one)


def exact_mcnemar_p(b_cand_only: int, c_base_only: int) -> float:
    """Exact two-sided McNemar test on discordant paired binary outcomes."""
    n = b_cand_only + c_base_only
    if n == 0:
        return 1.0
    return exact_binomial_p_two_sided(b_cand_only, n, p0=0.5)


def bootstrap_ci(vals: Sequence[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> Dict[str, float]:
    """Non-parametric percentile bootstrap CI for the mean of `vals`."""
    arr = [float(v) for v in vals]
    n = len(arr)
    if n == 0:
        return {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n": 0}
    mean_v = sum(arr) / n
    if n == 1:
        return {"mean": round(mean_v, 5), "ci_lo": round(mean_v, 5), "ci_hi": round(mean_v, 5), "n": 1}
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        s = sum(arr[rng.randrange(n)] for _ in range(n)) / n
        means.append(s)
    means.sort()
    lo_idx = int((alpha / 2.0) * n_boot)
    hi_idx = min(n_boot - 1, int((1.0 - alpha / 2.0) * n_boot))
    return {
        "mean": round(mean_v, 5),
        "ci_lo": round(means[lo_idx], 5),
        "ci_hi": round(means[hi_idx], 5),
        "n": n,
    }


def paired_permutation_p(a: Sequence[float], b: Sequence[float], n_perm: int = 4000, seed: int = 0) -> float:
    """Exact/Monte-Carlo two-sided paired sign-flip permutation p-value for mean(a - b) != 0."""
    diffs = [float(x) - float(y) for x, y in zip(a, b)]
    n = len(diffs)
    if n == 0:
        return 1.0
    obs = abs(sum(diffs) / n)
    if obs < 1e-15:
        return 1.0
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        s = sum(d if rng.random() < 0.5 else -d for d in diffs) / n
        if abs(s) >= obs - 1e-15:
            ge += 1
    return round((ge + 1) / (n_perm + 1), 6)


def summarize_seeds(vals: Sequence[float]) -> Dict[str, float]:
    arr = [float(v) for v in vals]
    n = len(arr)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    mu = sum(arr) / n
    var = sum((x - mu) ** 2 for x in arr) / max(1, n - 1) if n > 1 else 0.0
    return {
        "mean": round(mu, 5),
        "std": round(math.sqrt(var), 5),
        "min": round(min(arr), 5),
        "max": round(max(arr), 5),
    }
