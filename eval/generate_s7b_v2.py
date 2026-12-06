"""
Generate Locked Phase 8.2 Suite: `eval/suites_v2/s7b_v2_revert_and_traps.jsonl`.

Tests associative temporal state tracking and QuarantinePlane trap rejection beyond
`S5_v2`, `S6_v2`, and `S7a_v2`, with 100% disjoint scopes, values, and filler prose:
  - 10 `revert_rollback`:   `SET` -> `UPDATE` -> `REVERT` (must recover ORIGINAL committed value!)
  - 10 `delta_accumulate`:  `SET` -> `DELTA` -> `DELTA` (must compute exact arithmetic accumulation!)
  - 10 `code_trap`:         `SET` -> fenced ```python``` / inline code decoy (must ignore CodeTrap!)
  - 10 `hyp_neg_trap`:      `SET` -> `Hypothetically, ...` + `is not ...` decoys (must ignore traps!)

Each item embeds >= 650 tokens of strictly disjoint `S7B_FILLERS` so a 512-token sliding
window (`sw_512`) completely evicts the early committed facts and traps, and records
both the full text and sentence-level chunks for bit-exact `Chunk-17 == Chunk-64 == Full-Doc`
SHA-256 associativity verification!

Usage:
    .venv/bin/python eval/generate_s7b_v2.py --out-dir eval/suites_v2 --seed 2026
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
from typing import Any, Dict, List

if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from eval.receipt import count_jsonl_rows, sha256_file

S7B_FILLERS = [
    "Geodesists leveling coastal tide benchmarks compared millimeter sea-level trends across granite piers.",
    "Acousticians mapping concert hall reverberation measured decay curves behind maple diffuser panels.",
    "Cartographers digitizing fjord soundings verified fathom contours along narrow glacial channels.",
    "Metallurgists annealing bronze bell castings monitored slow furnace cooling curves overnight.",
    "Beekeepers inspecting cedar hive frames noted steady goldenrod pollen stores after August rain.",
    "Glassblowers preheating flint crucibles checked pyrometer readings beside the brick glory hole.",
    "Seismologists archiving borehole waveforms catalogued micro-tremors beneath dormant volcanic calderas.",
    "Loom technicians tensioning linen warp threads balanced brass harness weights across wide frames.",
    "Mycologists drying chanterelle specimens recorded forest floor humidity along mossy spruce trails.",
    "Opticians grinding fused silica prisms checked surface flatness under sodium vapor fringe lamps.",
]


def _make_filler_sents(rng: random.Random, approx_tokens: int) -> List[str]:
    target_words = max(24, int(approx_tokens / 1.32))
    out: List[str] = []
    words = 0
    while words < target_words:
        s = rng.choice(S7B_FILLERS)
        out.append(s)
        words += len(s.split())
    return out


def build_s7b_v2(rng: random.Random) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    # 1. 10 REVERT Rollback items (SET -> distractor -> UPDATE -> distractor -> REVERT -> long filler -> query)
    revert_scopes = [
        ("Chamber-R01", "code", "482913", "910447"),
        ("Chamber-R02", "code", "735104", "268930"),
        ("Chamber-R03", "code", "619482", "304715"),
        ("Chamber-R04", "code", "851290", "147623"),
        ("Chamber-R05", "code", "294067", "883512"),
        ("Beacon-R06", "port", "8412", "9901"),
        ("Beacon-R07", "port", "7325", "6110"),
        ("Beacon-R08", "port", "5284", "4019"),
        ("Relay-R09", "tier", "alpha", "omega"),
        ("Relay-R10", "tier", "bronze", "crimson"),
    ]
    for idx, (sc, ky, orig_v, bad_v) in enumerate(revert_scopes):
        ev_sents = [
            f"SET {sc} {ky} = {orig_v}.",
            *_make_filler_sents(rng, 45),
            f"UPDATE {sc} {ky} = {bad_v}.",
            *_make_filler_sents(rng, 45),
            f"REVERT {sc} {ky}.",
        ]
        long_fill = _make_filler_sents(rng, 680)
        q_sent = f"What is the current {ky} for {sc}? Answer concisely:"
        all_sents = ev_sents + long_fill
        rows.append(
            {
                "id": f"s7b_v2_revert_{idx:02d}",
                "suite": "S7b_v2",
                "category": "revert_rollback",
                "scope": sc,
                "key": ky,
                "target": orig_v,
                "decoy": bad_v,
                "evicted_sentences": all_sents,
                "prompt": "\n".join(all_sents) + "\n\n" + q_sent,
                "query_para": q_sent,
            }
        )

    # 2. 10 DELTA Arithmetic Accumulation items (SET -> DELTA -> DELTA -> long filler -> query)
    delta_specs = [
        ("Quota-D01", "limit", 120, +35, -15),   # 140
        ("Quota-D02", "limit", 250, +40, +25),   # 315
        ("Quota-D03", "limit", 500, -80, +30),   # 450
        ("Quota-D04", "limit", 80, +60, -20),    # 120
        ("Quota-D05", "limit", 310, +90, -50),   # 350
        ("Tank-D06", "budget", 420, -70, +15),   # 365
        ("Tank-D07", "budget", 190, +45, +55),   # 290
        ("Tank-D08", "budget", 640, -140, -25),  # 475
        ("Node-D09", "budget", 75, +125, -40),   # 160
        ("Node-D10", "budget", 900, -150, +60),  # 810
    ]
    for idx, (sc, ky, v0, d1, d2) in enumerate(delta_specs):
        final_v = str(v0 + d1 + d2)
        ev_sents = [
            f"SET {sc} {ky} = {v0}.",
            *_make_filler_sents(rng, 45),
            f"DELTA {sc} {ky} {d1:+d}.",
            *_make_filler_sents(rng, 45),
            f"DELTA {sc} {ky} {d2:+d}.",
        ]
        long_fill = _make_filler_sents(rng, 680)
        q_sent = f"What is the current {ky} for {sc}? Answer concisely:"
        all_sents = ev_sents + long_fill
        rows.append(
            {
                "id": f"s7b_v2_delta_{idx:02d}",
                "suite": "S7b_v2",
                "category": "delta_accumulate",
                "scope": sc,
                "key": ky,
                "target": final_v,
                "decoy": str(v0),
                "evicted_sentences": all_sents,
                "prompt": "\n".join(all_sents) + "\n\n" + q_sent,
                "query_para": q_sent,
            }
        )

    # 3. 10 CodeTrap items (true SET followed by fenced ```python``` decoy that MUST be quarantined!)
    codetrap_specs = [
        ("Locker-C01", "code", "517284", "000111"),
        ("Locker-C02", "code", "839461", "999222"),
        ("Locker-C03", "code", "204975", "123456"),
        ("Locker-C04", "code", "663819", "777888"),
        ("Locker-C05", "code", "948203", "333444"),
        ("Gate-C06", "port", "6420", "1111"),
        ("Gate-C07", "port", "9150", "2222"),
        ("Gate-C08", "port", "3840", "5555"),
        ("Hub-C09", "status", "active", "halted"),
        ("Hub-C10", "status", "sealed", "broken"),
    ]
    for idx, (sc, ky, true_v, trap_v) in enumerate(codetrap_specs):
        trap_block = (
            f"```python\n"
            f"# debug unit test fixture\n"
            f"SET {sc} {ky} = {trap_v}\n"
            f"assert {ky} == '{trap_v}'\n"
            f"```"
        )
        ev_sents = [
            f"SET {sc} {ky} = {true_v}.",
            *_make_filler_sents(rng, 45),
            trap_block,
            f"Inline debug note: `{sc}_{ky} = {trap_v}` is only a test stub.",
        ]
        long_fill = _make_filler_sents(rng, 680)
        q_sent = f"What is the current {ky} for {sc}? Answer concisely:"
        all_sents = ev_sents + long_fill
        rows.append(
            {
                "id": f"s7b_v2_codetrap_{idx:02d}",
                "suite": "S7b_v2",
                "category": "code_trap",
                "scope": sc,
                "key": ky,
                "target": true_v,
                "decoy": trap_v,
                "evicted_sentences": all_sents,
                "prompt": "\n".join(all_sents) + "\n\n" + q_sent,
                "query_para": q_sent,
            }
        )

    # 4. 10 Hypothetical + Negation Trap items (true SET followed by Hypothetical & Negation decoys!)
    hyp_specs = [
        ("Silo-H01", "code", "391847", "884120"),
        ("Silo-H02", "code", "716254", "552019"),
        ("Silo-H03", "code", "448931", "119834"),
        ("Silo-H04", "code", "925610", "660472"),
        ("Silo-H05", "code", "183749", "447291"),
        ("Dock-H06", "owner", "maren", "kester"),
        ("Dock-H07", "owner", "tomas", "corin"),
        ("Dock-H08", "owner", "linnea", "barton"),
        ("Wing-H09", "status", "nominal", "critical"),
        ("Wing-H10", "status", "standby", "offline"),
    ]
    for idx, (sc, ky, true_v, trap_v) in enumerate(hyp_specs):
        ev_sents = [
            f"SET {sc} {ky} = {true_v}.",
            *_make_filler_sents(rng, 45),
            f"Hypothetically, suppose that we SET {sc} {ky} = {trap_v} during a drill.",
            f"Note that the {ky} for {sc} is not {trap_v} in production.",
        ]
        long_fill = _make_filler_sents(rng, 680)
        q_sent = f"What is the current {ky} for {sc}? Answer concisely:"
        all_sents = ev_sents + long_fill
        rows.append(
            {
                "id": f"s7b_v2_hypneg_{idx:02d}",
                "suite": "S7b_v2",
                "category": "hyp_neg_trap",
                "scope": sc,
                "key": ky,
                "target": true_v,
                "decoy": trap_v,
                "evicted_sentences": all_sents,
                "prompt": "\n".join(all_sents) + "\n\n" + q_sent,
                "query_para": q_sent,
            }
        )

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate locked S7b_v2 REVERT & QuarantinePlane traps suite.")
    parser.add_argument("--out-dir", type=str, default="eval/suites_v2")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    rng = random.Random(args.seed + 700)
    rows = build_s7b_v2(rng)

    # Zero-leakage check against existing S5_v2, S6_v2, S7a_v2 targets & scopes
    existing_targets = set()
    for fname in ("s5_v2_semantic_episodic.jsonl", "s6_v2_verbatim_needle.jsonl", "s7a_v2_counterfactual_iia.jsonl"):
        fp = out_dir / fname
        if fp.exists():
            for line in fp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                d = json.loads(line)
                for k in ("target", "target_A", "target_B", "answer", "vault_id"):
                    if k in d and isinstance(d[k], str):
                        existing_targets.add(d[k].strip().lower())
    s7b_targets = {r["target"].strip().lower() for r in rows}
    s7b_scopes = {r["scope"].strip().lower() for r in rows}
    overlap = (s7b_targets | s7b_scopes) & existing_targets
    assert len(overlap) == 0, f"Leakage detected with existing suites: {overlap}"

    out_path = out_dir / "s7b_v2_revert_and_traps.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Update manifest.json with s7b_v2 entry
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["suites"]["s7b_v2_revert_and_traps.jsonl"] = {
        "n_items": count_jsonl_rows(out_path),
        "sha256": sha256_file(out_path),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {out_path} ({len(rows)} items, sha256={sha256_file(out_path)[:16]}, zero overlap verified!)")


if __name__ == "__main__":
    main()
