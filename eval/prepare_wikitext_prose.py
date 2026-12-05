"""
Download and lock strictly disjoint WikiText natural-prose splits (train / val / test)
for calibration, PCA basis estimation, Pathway 1 cross-model anchors, and Pathway 2/3
distillation — completely eliminating any reuse of evaluation suites S2/S3b/S5!

Usage:
    .venv/bin/python eval/prepare_wikitext_prose.py --out-dir eval/prose
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
from typing import List

from datasets import load_dataset


def _clean_paragraphs(lines: List[str], min_chars: int = 240, max_items: int = 400) -> List[str]:
    out: List[str] = []
    seen = set()
    for raw in lines:
        txt = raw.strip()
        if not txt or txt.startswith("="):
            continue
        # Normalize WikiText tokenization artifacts lightly while keeping natural prose
        txt = re.sub(r"\s+([.,;:!?])", r"\1", txt)
        txt = re.sub(r"\s+", " ", txt).strip()
        if len(txt) < min_chars:
            continue
        if txt in seen:
            continue
        seen.add(txt)
        out.append(txt)
        if len(out) >= max_items:
            break
    return out


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare locked disjoint WikiText natural-prose JSONL splits.")
    parser.add_argument("--out-dir", type=str, default="eval/prose")
    parser.add_argument("--dataset", type=str, default="Salesforce/wikitext")
    parser.add_argument("--config", type=str, default="wikitext-2-raw-v1")
    args = parser.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(args.dataset, args.config)
    splits = {
        "train": _clean_paragraphs(list(ds["train"]["text"]), min_chars=240, max_items=400),
        "validation": _clean_paragraphs(list(ds["validation"]["text"]), min_chars=240, max_items=150),
        "test": _clean_paragraphs(list(ds["test"]["text"]), min_chars=240, max_items=150),
    }

    # Strict cross-split zero-overlap assertion!
    tr_set = set(splits["train"])
    va_set = set(splits["validation"])
    te_set = set(splits["test"])
    assert len(tr_set & va_set) == 0, "Train/Val overlap detected!"
    assert len(tr_set & te_set) == 0, "Train/Test overlap detected!"
    assert len(va_set & te_set) == 0, "Val/Test overlap detected!"

    manifest = {"dataset": args.dataset, "config": args.config, "splits": {}}
    for split_name, texts in splits.items():
        fpath = out_dir / f"wikitext_{split_name}.jsonl"
        with fpath.open("w", encoding="utf-8") as f:
            for i, t in enumerate(texts):
                f.write(json.dumps({"id": f"wt_{split_name}_{i:04d}", "split": split_name, "text": t}, ensure_ascii=False) + "\n")
        words = sum(len(t.split()) for t in texts)
        manifest["splits"][split_name] = {
            "file": fpath.name,
            "n_paragraphs": len(texts),
            "total_words": words,
            "sha256": _sha256(fpath),
        }
        print(f"Wrote {fpath} ({len(texts)} paragraphs, {words:,} words)")

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Saved eval/prose/manifest.json")


if __name__ == "__main__":
    main()
