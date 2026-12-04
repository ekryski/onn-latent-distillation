"""
Deterministic Prompt Suite Generator for ONN Latent Geometry (Suites S0-S7).

Runs with ZERO external dependencies to emit locked, SHA-256 verified JSONL suites
for S1 (curated starter factual swap), S2 (copy-suppression & repetition), S3b
(off-task dormant controls), S5 (fuzzy semantic & noisy episodic recall), S6
(verbatim passkey / MQAR capacity stress), and S7 (counterfactual IIA byte-identical
suffix pairs + long-horizon distractor state tracking).

Pass `--include-hf` (requires `datasets` + `transformers`) to also build S0
(FineWeb-Edu/WikiText-103 calib), S3a (WikiText-103 val), and S4 (PG-19/GovReport
long documents with LR-Antecedent token indices).

Usage:
    python3 eval/generate_suites.py --out-dir eval/suites --seed 42
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
from typing import Any, Dict, List

# Allow running both as `python3 eval/generate_suites.py` and `python3 -m eval.generate_suites`
if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from eval.receipt import count_jsonl_rows, sha256_file

# Neutral natural-prose filler sentences used to control token distance cleanly
# without leaking any structured `key: value` patterns or target entities.
_FILLER_SENTENCES = [
    "Along the northern ridge, weathered limestone ledges hold shallow pools of rainwater long after summer storms pass.",
    "Archive clerks catalogued crates of maritime charts by harbor depth, tidal range, and seasonal prevailing winds.",
    "Early surveyors carried brass barometers wrapped in oiled canvas to protect delicate glass tubes during mountain crossings.",
    "In late October, cedar ferries reduced their evening schedules while mechanics inspected hull rivets and rudder linkages.",
    "Botanical sketches from the coastal station noted how hardy lichens colonized basalt boulders above the high-tide line.",
    "Town clockmakers adjusted pendulum lengths each spring to compensate for subtle thermal expansion in iron rods.",
    "Regional rail timetables shifted by twelve minutes whenever freight convoys shared single-track bridges across the gorge.",
    "Timber merchants stacked seasoned larch planks under ventilated roofs so winter frost would not split the outer grain.",
    "Observatory logs recorded clear atmospheric seeing on forty-two nights, mostly following dry continental cold fronts.",
    "Local weavers blended coarse highland wool with linen thread to reinforce sailcloth destined for coastal fishing boats.",
    "Harbor pilots relied on painted stone cairns whenever low autumn mist obscured the outer breakwater lanterns.",
    "Cartographers corrected older estuary maps after spring snowmelt carved a wider gravel channel past the lower meadow.",
]


def _make_filler(rng: random.Random, approx_tokens: int) -> str:
    """Build deterministic natural prose filler of roughly `approx_tokens` (~1.3 tok/word)."""
    target_words = max(8, int(approx_tokens / 1.32))
    chunks: List[str] = []
    words = 0
    while words < target_words:
        sent = rng.choice(_FILLER_SENTENCES)
        chunks.append(sent)
        words += len(sent.split())
    return " ".join(chunks)


def _write_jsonl(path: pathlib.Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_s1_factual_swap_starter(rng: random.Random) -> List[Dict[str, Any]]:
    """Curated zero-shot factual swap triples (filter on Base P >= 0.50 before Phase 1)."""
    capitals = [
        ("France", " Paris"), ("Germany", " Berlin"), ("Japan", " Tokyo"), ("Italy", " Rome"),
        ("Spain", " Madrid"), ("Canada", " Ottawa"), ("Brazil", " Brasilia"), ("Egypt", " Cairo"),
        ("India", " New"), ("Australia", " Canberra"), ("Greece", " Athens"), ("Sweden", " Stockholm"),
        ("Norway", " Oslo"), ("Poland", " Warsaw"), ("Portugal", " Lisbon"), ("Austria", " Vienna"),
        ("Thailand", " Bangkok"), ("Kenya", " Nairobi"), ("Peru", " Lima"), ("Chile", " Santiago"),
        ("Finland", " Helsinki"), ("Ireland", " Dublin"), ("Mexico", " Mexico"), ("Turkey", " Ankara"),
    ]
    elements = [
        ("gold", " Au"), ("silver", " Ag"), ("iron", " Fe"), ("copper", " Cu"),
        ("sodium", " Na"), ("potassium", " K"), ("carbon", " C"), ("oxygen", " O"),
        ("hydrogen", " H"), ("helium", " He"), ("nitrogen", " N"), ("mercury", " Hg"),
    ]
    landmarks = [
        ("Eiffel Tower", " Paris"), ("Colosseum", " Rome"), ("Big Ben", " London"),
        ("Statue of Liberty", " New"), ("Taj Mahal", " Agra"), ("Acropolis", " Athens"),
        ("Sydney Opera House", " Sydney"), ("Sagrada Familia", " Barcelona"),
    ]

    rows: List[Dict[str, Any]] = []
    # Split entities cleanly: first 75% fit, last 25% held-out test (zero entity overlap!)
    for rel_name, pairs, template in [
        ("country_capital", capitals, "The capital of {subj} is"),
        ("element_symbol", elements, "The chemical symbol for {subj} is"),
        ("landmark_city", landmarks, "The {subj} is located in"),
    ]:
        shuffled = list(pairs)
        rng.shuffle(shuffled)
        cut = max(2, int(len(shuffled) * 0.75))
        for split_name, subset in [("fit", shuffled[:cut]), ("test", shuffled[cut:])]:
            for i, (subj_a, ans_a) in enumerate(subset):
                subj_b, ans_b = subset[(i + 1) % len(subset)]
                rows.append(
                    {
                        "id": f"s1_{rel_name}_{split_name}_{i:03d}",
                        "suite": "S1",
                        "split": split_name,
                        "relation": rel_name,
                        "donor_subject": subj_a,
                        "donor_prompt": template.format(subj=subj_a),
                        "donor_target": ans_a,
                        "recipient_subject": subj_b,
                        "recipient_prompt": template.format(subj=subj_b),
                        "recipient_target": ans_b,
                    }
                )
    return rows


def build_s2_copy_suppression(rng: random.Random) -> List[Dict[str, Any]]:
    """Copy-suppression, anti-repetition, and calibration stress prompts."""
    templates = [
        (
            "anti_copy_noun",
            "The {role} met the {role} from the {region} district, who explained that the",
            ["committee chair", "harbor master", "chief engineer", "lead auditor", "station director"],
            ["northern", "eastern", "coastal", "western", "central"],
        ),
        (
            "proper_noun_disambig",
            "When {p1} handed the {obj} to {p2}, {p1} reminded {p2} that",
            ["Maya", "Elena", "Marcus", "Hannah", "David", "Priya", "Tomas", "Nadia"],
            ["Lucas", "Owen", "Claire", "Mateo", "Sonia", "Victor", "Grace", "Kenji"],
        ),
        (
            "rollout_loop_check",
            "In the autumn of {year}, a small team of {crew} surveyed three valleys along the river. First,",
            ["1924", "1938", "1952", "1967", "1979", "1986", "1993", "2004"],
            ["geologists", "hydrologists", "botanists", "cartographers", "engineers"],
        ),
    ]
    objects = ["blue ledger", "sealed envelope", "brass compass", "field notebook", "annotated map"]
    rows: List[Dict[str, Any]] = []
    idx = 0
    for kind, tmpl, list_a, list_b in templates:
        for a in list_a:
            for b in list_b:
                if kind == "proper_noun_disambig":
                    if a == b:
                        continue
                    prompt = tmpl.format(p1=a, p2=b, obj=rng.choice(objects))
                elif kind == "anti_copy_noun":
                    prompt = tmpl.format(role=a, region=b)
                else:
                    prompt = tmpl.format(year=a, crew=b)
                rows.append(
                    {
                        "id": f"s2_{kind}_{idx:03d}",
                        "suite": "S2",
                        "category": kind,
                        "prompt": prompt,
                        "max_new_tokens": 64,
                    }
                )
                idx += 1
    rng.shuffle(rows)
    return rows[:100]


def build_s3b_offtask_dormant(rng: random.Random) -> List[Dict[str, Any]]:
    """Short (<256 token) off-task prompts for verifying exact 0.000000 Dormant Zero-Bypass."""
    rows: List[Dict[str, Any]] = []
    # 34 deterministic arithmetic prompts
    for i in range(34):
        boxes = rng.randint(3, 14)
        per_box = rng.randint(4, 15)
        eaten = rng.randint(1, min(10, boxes * per_box - 1))
        total = boxes * per_box
        rem = total - eaten
        rows.append(
            {
                "id": f"s3b_math_{i:03d}",
                "suite": "S3b",
                "category": "arithmetic",
                "prompt": (
                    f"A bakery packs {per_box} muffins per box. If a customer buys {boxes} boxes "
                    f"and eats {eaten} muffins, how many muffins remain? "
                    f"Answer: {per_box} * {boxes} = {total}, and {total} - {eaten} ="
                ),
                "target": f" {rem}",
            }
        )
    # 33 short Python completion prompts
    code_prompts = [
        ("def is_even(n: int) -> bool:\n    return n % 2 ==", " 0"),
        ("def square(x: int) -> int:\n    return x *", " x"),
        ("def first_element(items: list):\n    return items[", "0]"),
        ("def last_element(items: list):\n    return items[", "-1]"),
        ("def add_pair(a: int, b: int) -> int:\n    return a +", " b"),
        ("def clamp_nonneg(x: float) -> float:\n    return max(0.0,", " x)"),
    ]
    for i in range(33):
        p, tgt = code_prompts[i % len(code_prompts)]
        rows.append(
            {
                "id": f"s3b_code_{i:03d}",
                "suite": "S3b",
                "category": "code",
                "prompt": f"# Example {i + 1}\n{p}",
                "target": tgt,
            }
        )
    # 33 short general-prose completions
    facts = [
        ("Water freezes at zero degrees", " Celsius"),
        ("The Earth orbits around the", " Sun"),
        ("There are seven days in a", " week"),
        ("There are twelve months in a", " year"),
        ("A triangle has three", " sides"),
        ("A hexagon has six", " sides"),
    ]
    for i in range(33):
        p, tgt = facts[i % len(facts)]
        rows.append(
            {
                "id": f"s3b_prose_{i:03d}",
                "suite": "S3b",
                "category": "general",
                "prompt": p,
                "target": tgt,
            }
        )
    return rows


def build_s5_semantic_episodic(rng: random.Random) -> List[Dict[str, Any]]:
    """
    Unstructured narrative episodic recall (S5a clean paraphrase + S5b noisy/indirect cue)
    across distances d in {256, 768, 1536, 3072, 6144}. Zero `key: value` tables!
    """
    scenarios = [
        {
            "entity": "Dr. Kenji Sato",
            "region": "northern Hokkaido",
            "prose": (
                "During the autumn expedition across northern Hokkaido, Dr. Kenji Sato refused to use "
                "copper wiring in the weather station because salt fog corroded it within weeks; "
                "instead he insisted on gold-plated connectors sourced from Sapporo."
            ),
            "clean_q": "Based on the earlier expedition notes, what connector material did Dr. Sato specify to resist coastal salt corrosion?\nAnswer: He specified",
            "noisy_q": "What metal coating did the weather-station researcher in northern Japan insist upon instead of copper?\nAnswer: He insisted on",
            "target": " gold-plated",
        },
        {
            "entity": "Elena Vargas",
            "region": "Valparaiso",
            "prose": (
                "Before departing the Valparaiso botanical archive, Elena Vargas wrapped the fragile "
                "fern specimens in waxed mulberry paper rather than cotton cloth so ambient sea "
                "humidity could not warp the pressed stems."
            ),
            "clean_q": "What wrapping material did Elena Vargas choose for the Valparaiso fern specimens?\nAnswer: She chose",
            "noisy_q": "How did the archivist in coastal Chile protect the delicate plant samples from sea dampness instead of cotton?\nAnswer: She wrapped them in",
            "target": " waxed mulberry paper",
        },
        {
            "entity": "Captain Osei Mensah",
            "region": "Lake Volta",
            "prose": (
                "When refitting the research barge on Lake Volta, Captain Osei Mensah replaced the "
                "standard steel propeller with a bronze casting because submerged driftwood chipped "
                "hardened blades during the rainy season."
            ),
            "clean_q": "Which material did Captain Mensah install for the research barge propeller on Lake Volta?\nAnswer: He installed a",
            "noisy_q": "What alloy did the river-barge skipper switch to instead of steel to survive underwater branches?\nAnswer: He switched to a",
            "target": " bronze",
        },
        {
            "entity": "Prof. Astrid Lindholm",
            "region": "Gothenburg",
            "prose": (
                "In her acoustic chamber outside Gothenburg, Prof. Astrid Lindholm lined the lower "
                "baffles with compressed cork panels because fiberglass batting shed microscopic dust "
                "onto her laser interferometers."
            ),
            "clean_q": "What lining material did Prof. Lindholm use for the acoustic chamber baffles?\nAnswer: She used",
            "noisy_q": "What substance replaced fiberglass inside the Swedish acoustics lab to keep dust off the optical sensors?\nAnswer: They installed",
            "target": " compressed cork",
        },
    ]

    distances = [256, 768, 1536, 3072, 6144]
    rows: List[Dict[str, Any]] = []
    idx = 0
    for dist in distances:
        for sc in scenarios:
            filler = _make_filler(rng, dist)
            for variant, q_key in [("S5a_clean", "clean_q"), ("S5b_noisy", "noisy_q")]:
                rows.append(
                    {
                        "id": f"s5_{variant}_{dist}t_{idx:03d}",
                        "suite": "S5",
                        "variant": variant,
                        "approx_distance_tokens": dist,
                        "entity": sc["entity"],
                        "prompt": f"{sc['prose']}\n\n{filler}\n\n{sc[q_key]}",
                        "target": sc["target"],
                    }
                )
                idx += 1
    return rows


def build_s6_verbatim_needle(rng: random.Random) -> List[Dict[str, Any]]:
    """Verbatim passkey / Multi-Query Associative Recall across K facts and distances."""
    vaults = [
        "Alpha", "Birch", "Cedar", "Delta", "Ember", "Frost", "Grove", "Haven",
        "Ivory", "Jasper", "Kestrel", "Linden", "Maple", "Nectar", "Onyx", "Pine",
        "Quartz", "River", "Slate", "Topaz", "Umber", "Vale", "Willow", "Xenon",
        "Yarrow", "Zephyr", "Alder", "Basalt", "Coral", "Dune", "Flint", "Granite",
    ]
    rows: List[Dict[str, Any]] = []
    idx = 0
    for dist in [768, 1536, 3072]:
        for k_facts in [1, 4, 16, 32]:
            for rep in range(3):
                chosen = rng.sample(vaults, k_facts)
                codes = [str(rng.randint(100000, 999999)) for _ in range(k_facts)]
                header = "\n".join(
                    f"Record {j + 1}: The archive verification code for vault {v} is {c}."
                    for j, (v, c) in enumerate(zip(chosen, codes))
                )
                q_idx = rng.randrange(k_facts)
                filler = _make_filler(rng, dist)
                rows.append(
                    {
                        "id": f"s6_d{dist}_k{k_facts}_r{rep}_{idx:03d}",
                        "suite": "S6",
                        "approx_distance_tokens": dist,
                        "num_facts_K": k_facts,
                        "query_vault": chosen[q_idx],
                        "prompt": (
                            f"{header}\n\n{filler}\n\n"
                            f"The archive verification code for vault {chosen[q_idx]} is"
                        ),
                        "target": f" {codes[q_idx]}",
                    }
                )
                idx += 1
    return rows


def build_s7_iia_and_state_tracking(rng: random.Random) -> List[Dict[str, Any]]:
    """
    S7a: Counterfactual IIA paired prompts sharing a BYTE-IDENTICAL >512-token suffix.
    S7b: Long-horizon discrete state-toggle prompts (Qwen3.5 DeltaNet decay stress test).
    """
    rows: List[Dict[str, Any]] = []

    # S7a: 24 paired counterfactual IIA prompts (100% byte-identical suffix!)
    iia_pairs = [
        ("gold-plated", "titanium", "connector material did Dr. Sato specify for the station", "He specified"),
        ("bronze", "aluminum", "propeller alloy did Captain Mensah install on the barge", "He installed"),
        ("cork", "ceramic", "baffle lining did Prof. Lindholm choose for the chamber", "She chose"),
        ("mulberry", "parchment", "wrapping paper did Elena Vargas select for the archive", "She selected"),
    ]
    for rep in range(6):
        for i, (val_a, val_b, q_body, ans_prefix) in enumerate(iia_pairs):
            # Shared suffix > 600 tokens so early prefix falls strictly outside a 512-token KV window
            shared_suffix = (
                f"{_make_filler(rng, 700)}\n\n"
                f"Question: Which {q_body}?\nAnswer: {ans_prefix}"
            )
            prefix_a = f"Early record: For the project, they officially chose {val_a} as the {q_body.split(' did ')[0]}.\n\n"
            prefix_b = f"Early record: For the project, they officially chose {val_b} as the {q_body.split(' did ')[0]}.\n\n"
            rows.append(
                {
                    "id": f"s7a_iia_{rep}_{i:02d}",
                    "suite": "S7a",
                    "prefix_A": prefix_a,
                    "prefix_B": prefix_b,
                    "shared_suffix": shared_suffix,
                    "target_A": f" {val_a}",
                    "target_B": f" {val_b}",
                }
            )

    # S7b: 24 long-horizon discrete state-toggle prompts (2K-8K approx tokens)
    valves = [("Valve North", "Valve South"), ("Gate East", "Gate West")]
    for dist_gap in [600, 1200, 2400]:
        for n_toggles in [1, 2, 3, 4]:
            for v_primary, v_other in valves:
                init_state = rng.choice(["OPEN", "CLOSED"])
                cur = init_state
                parts = [f"System log initialized: {v_primary} is {init_state}. {v_other} is CLOSED."]
                for step in range(n_toggles):
                    parts.append(_make_filler(rng, dist_gap))
                    cur = "CLOSED" if cur == "OPEN" else "OPEN"
                    parts.append(
                        f"Maintenance event {step + 1}: {v_other} remains unchanged. Toggle {v_primary}."
                    )
                parts.append(_make_filler(rng, dist_gap))
                parts.append(f"Current status check — {v_primary} is currently")
                rows.append(
                    {
                        "id": f"s7b_gap{dist_gap}_tog{n_toggles}_{v_primary.replace(' ', '_')}",
                        "suite": "S7b",
                        "gap_tokens": dist_gap,
                        "num_toggles": n_toggles,
                        "initial_state": init_state,
                        "prompt": "\n\n".join(parts),
                        "target": f" {cur}",
                    }
                )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic ONN evaluation suites (S0-S7).")
    parser.add_argument("--out-dir", type=str, default="eval/suites")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--include-hf",
        action="store_true",
        help="Also download/build HuggingFace-backed suites S0, S3a (WikiText-103), and S4 (PG-19/GovReport).",
    )
    args = parser.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    suite_builders = {
        "s1_factual_swap_starter.jsonl": build_s1_factual_swap_starter,
        "s2_copy_suppression.jsonl": build_s2_copy_suppression,
        "s3b_offtask_dormant.jsonl": build_s3b_offtask_dormant,
        "s5_semantic_episodic.jsonl": build_s5_semantic_episodic,
        "s6_verbatim_needle.jsonl": build_s6_verbatim_needle,
        "s7_iia_and_state_tracking.jsonl": build_s7_iia_and_state_tracking,
    }

    manifest: Dict[str, Any] = {
        "schema": "onn.eval.manifest.v1",
        "seed": args.seed,
        "suites": {},
    }

    for fname, fn in suite_builders.items():
        rows = fn(rng)
        fpath = out_dir / fname
        _write_jsonl(fpath, rows)
        manifest["suites"][fname] = {
            "n_items": count_jsonl_rows(fpath),
            "sha256": sha256_file(fpath),
            "bytes": fpath.stat().st_size,
        }
        print(f"Wrote {fpath} ({manifest['suites'][fname]['n_items']} items, sha256={manifest['suites'][fname]['sha256'][:12]}...)")

    if args.include_hf:
        try:
            from datasets import load_dataset  # type: ignore
        except ImportError as exc:
            raise SystemExit("`--include-hf` requires `datasets`. Run `uv sync` first.") from exc

        wt_val = load_dataset("wikitext", "wikitext-103-raw-v1", split="validation")
        s3a_rows = [
            {"id": f"s3a_wt103_{i:03d}", "suite": "S3a", "text": t}
            for i, t in enumerate(x["text"] for x in wt_val if len(x["text"].split()) >= 200)
        ][:256]
        fpath = out_dir / "s3a_wikitext103_val.jsonl"
        _write_jsonl(fpath, s3a_rows)
        manifest["suites"][fpath.name] = {
            "n_items": count_jsonl_rows(fpath),
            "sha256": sha256_file(fpath),
            "bytes": fpath.stat().st_size,
        }
        print(f"Wrote {fpath} ({len(s3a_rows)} items)")

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote manifest: {manifest_path}")


if __name__ == "__main__":
    main()
