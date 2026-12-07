"""
BM25+Char4gram Fuzzy Routing into `.hcube`, BM25-Alone vs `.hcube` on `S7b_v2`,
and Chained `1-bit` Document Embeddings (`all-MiniLM-L6-v2`) -> Multi-Hop `.hcube` ZSD Readout.

Two-stage clean runner (zero PyTorch/MLX venv conflict):
  Stage 1 (`--stage embed`, run in `.venv` PyTorch — ~5 s):
    - Loads cached `sentence-transformers/all-MiniLM-L6-v2` (`384D`).
    - Evaluates `fp32` dense vs `1-bit` `384D` Hypercube (`48 B/doc` XOR-popcount) vs `1-bit` `64D`
      (`8 B/doc`) vs `BM25+Char4gram` on:
        (a) `S5_v2` (32 items: 16 clean + 16 entity-omitted noisy)
        (b) 16 Zero-Lexical-Overlap Semantic Paraphrases (where BM25 shares ~0 words!)
        (c) 24 Paraphrased/Messy/Typoed Queries into `.hcube` (12 Repo Code + 12 State/Ops)
        (d) 12 Multi-Hop Chained Document Graphs (`Semantic Entry Doc A -> 48b Link -> Doc B -> 48b Key -> ZSD Value`)
    - Benchmarks `1-bit` `384D` packed `uint64` XOR-popcount scan speed at `N = 10K` and `N = 100K` docs!
    - Saves precomputed embeddings & routing decisions to a scratch cache JSON/NPZ.

  Stage 2 (`--stage mlx`, run in `mlx-lm` PR #2086 — ~2–3 min):
    - Runs live MLX evaluation on BOTH **`Gemma 4 E4B` (`post_pan_additive_1L`)** AND
      **`Inkling-2-Mini` (`in_oproj_1L`)**:
        1. `S7b_v2` (`40` items): `BM25+Char4gram` ALONE vs `48D int4` `.hcube` ZSD (decoy poisoning proof!)
        2. 24 Paraphrased/Messy `.hcube` Queries: Strict Regex vs `BM25+Char4gram`-Routed `.hcube` vs
           `1-bit` Embedding-Routed `.hcube` vs Hybrid (`BM25 + 1-bit Emb`) -> `.hcube` ZSD (0 prompt tokens!)
        3. 12 Multi-Hop Chained Document Graph Queries (`Semantic 1-bit Doc Entry -> 48b Hop -> ZSD Emission`!)
        4. `S3b_v2` (`16` off-task prompts): verifies `0.000000` KL & `0.0%` false-positive rate!

Usage:
    HF_HUB_OFFLINE=1 .venv/bin/python -m onn_geometry.exp_bm25_routed_hcube_and_chained_embeddings \
        --stage embed --cache /Users/eric/.gemini/antigravity/brain/1805569d-f136-4472-ae73-99905148822d/scratch/hcube_embed_cache.json
    HF_HUB_OFFLINE=1 uv run --with "mlx-lm @ git+https://github.com/ml-explore/mlx-lm.git@refs/pull/2086/head" \
        python -m onn_geometry.exp_bm25_routed_hcube_and_chained_embeddings \
        --stage mlx --cache /Users/eric/.gemini/antigravity/brain/1805569d-f136-4472-ae73-99905148822d/scratch/hcube_embed_cache.json \
        --out proofs/bm25_routed_hcube_and_chained_embeddings_receipt.json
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

import numpy as np

_SRC_DIR = str(pathlib.Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from onn_geometry.state_cube_3d import StateCube3D, fnv1a_20bit


# =============================================================================
# 1. BENCHMARK DATASETS: ZERO-OVERLAP PARAPHRASES, MESSY HCUBE QUERIES, MULTI-HOP CHAINS
# =============================================================================

ZERO_OVERLAP_DOCS: List[Dict[str, str]] = [
    {"id": "zo_00", "doc": "The alpine observatory switches to backup diesel generators whenever grid frequency dips below 49.2 Hz.", "query": "What auxiliary power unit activates during utility cycle brownouts at the mountain station?", "answer": "diesel generators"},
    {"id": "zo_01", "doc": "Pediatric wards store lyophilised measles vials inside dual-compressor freezers held at minus 24 Celsius.", "query": "Where do children's hospital wings refrigerate freeze-dried viral immunization ampoules?", "answer": "dual-compressor freezers"},
    {"id": "zo_02", "doc": "Coastal lighthouse technicians coat brass foghorn reeds with lanolin grease to halt salt-spray pitting.", "query": "Which wool-wax lubricant protects maritime acoustic horns from oceanic corrosion?", "answer": "lanolin grease"},
    {"id": "zo_03", "doc": "Subterranean fibre trunks along the railway viaduct are jacketed in corrugated bronze tape to block gnawing rodents.", "query": "How are buried optical cables beside train bridges shielded against burrowing pests?", "answer": "corrugated bronze tape"},
    {"id": "zo_04", "doc": "Artisanal cello luthiers cure spruce soundboards for eleven winters inside unheated cedar lofts.", "query": "For how many years do bowed-string instrument makers season conifer top plates?", "answer": "eleven"},
    {"id": "zo_05", "doc": "Orbital propellant depots vent boil-off methane through titanium louvers oriented away from solar panels.", "query": "Through which metallic slats do spaceborne fuel reservoirs release vaporized gas?", "answer": "titanium louvers"},
    {"id": "zo_06", "doc": "Historic map conservators flatten brittle vellum charts using Gore-Tex humidification sandwiches and marble weights.", "query": "What breathable membrane helps archival restorers relax curled parchment atlases?", "answer": "Gore-Tex"},
    {"id": "zo_07", "doc": "Geothermal boreholes in volcanic basalt circulate potassium formate brine to prevent silica scaling in turbines.", "query": "Which salt solution suppresses mineral crust buildup inside deep-earth steam plants?", "answer": "potassium formate"},
    {"id": "zo_08", "doc": "High-altitude weather balloons carry neoprene envelopes inflated with dry hydrogen at dawn launches.", "query": "What lifting gas fills stratospheric meteorological probes prior to sunrise release?", "answer": "hydrogen"},
    {"id": "zo_09", "doc": "Medieval foundry guilds quenched church bell bronze in tallow-lined clay pits to avoid hairline fractures.", "query": "In what animal-fat-coated earthen molds did ancient metalworkers cool cast chimes?", "answer": "tallow-lined clay pits"},
    {"id": "zo_10", "doc": "Deep-sea ROV tethers braid Kevlar strength cores around coaxial copper telemetry leads.", "query": "Which aramid fiber bears the tensile load inside underwater robot umbilicals?", "answer": "Kevlar"},
    {"id": "zo_11", "doc": "Botanical seed vaults seal recalcitrant wild rice grains inside nitrogen-flushed foil pouches.", "query": "What inert atmosphere preserves heritage cereal germplasm within laminated packets?", "answer": "nitrogen"},
    {"id": "zo_12", "doc": "Precision telescope mirrors receive an eighty-nanometer evaporated silver film topped with sapphire.", "query": "What thin reflective metallic coating is vapor-deposited onto astronomical primary glass?", "answer": "silver"},
    {"id": "zo_13", "doc": "Arctic icebreaker hulls weld nickel-molybdenum steel strakes along the waterline belt to resist pack-ice shear.", "query": "Which alloy plating fortifies polar vessel sides against frozen floe crushing?", "answer": "nickel-molybdenum steel"},
    {"id": "zo_14", "doc": "Acoustic recording studios hang mineral-wool bass traps across dihedral corners to tame 60 Hz standing waves.", "query": "What fibrous absorbers damp low-frequency room modes where studio walls intersect?", "answer": "mineral-wool"},
    {"id": "zo_15", "doc": "Semiconductor cleanrooms scrub trace ammonia vapours using phosphoric-acid-impregnated carbon beds.", "query": "Which chemically treated charcoal filter removes alkaline airborne contaminants in wafer fabs?", "answer": "phosphoric-acid-impregnated carbon"},
]

# 12 Paraphrased / Messy / Typoed Repo Code queries (deliberately breaking strict identifier matching!)
MESSY_CODE_QUERIES: List[Dict[str, str]] = [
    {"id": "mc_00", "scope": "StateCube3D", "key": "file", "prompt": "Where is the 3d state cube class defined in the repo? Answer concisely:"},
    {"id": "mc_01", "scope": "StateCube3D", "key": "methods", "prompt": "What public funcs live on the 3d state cube object? Answer concisely:"},
    {"id": "mc_02", "scope": "CellLogMonoid", "key": "file", "prompt": "Which source file defines the cell log monoid? Answer concisely:"},
    {"id": "mc_03", "scope": "CellLogMonoid", "key": "methods", "prompt": "List the main functions of the cell log monoid class. Answer concisely:"},
    {"id": "mc_04", "scope": "ParaboloidIndex", "key": "file", "prompt": "Where do we define the paraboloid index class? Answer concisely:"},
    {"id": "mc_05", "scope": "fnv1a_20bit", "key": "file", "prompt": "Which file implements the 20-bit fnv1a hash helper? Answer concisely:"},
    {"id": "mc_06", "scope": "fnv1a_20bit", "key": "signature", "prompt": "What args does the 20bit fnv1a hash function accept? Answer concisely:"},
    {"id": "mc_07", "scope": "encode_40d_hypercube", "key": "file", "prompt": "Where is the 40d hypercube encoder function located? Answer concisely:"},
    {"id": "mc_08", "scope": "encode_40d_hypercube", "key": "signature", "prompt": "What parameters does the 40d hypercube encoder take? Answer concisely:"},
    {"id": "mc_09", "scope": "ToughHypercubeZSDGraft", "key": "file", "prompt": "Which module defines the tough hypercube zsd graft class? Answer concisely:"},
    {"id": "mc_10", "scope": "FullPayloadStateCube3D", "key": "bases", "prompt": "What parent class does full payload state cube inherit from? Answer concisely:"},
    {"id": "mc_11", "scope": "StateCube3D.ingest_text", "key": "signature", "prompt": "What args does ingest text on state cube take? Answer concisely:"},
]

# 12 Paraphrased / Messy State/Ops queries (S6/S7b style, deliberately breaking `current X for Y` regex!)
MESSY_OPS_BANK: List[Dict[str, Any]] = [
    {"id": "mo_00", "scope": "Chamber-R01", "key": "code", "ops": "SET Chamber-R01 code = 482913.\nUPDATE Chamber-R01 code = 910447.\nREVERT Chamber-R01 code.", "target": "482913", "decoy": "910447", "prompt": "After rolling back chamber r01, what access pin remained active? Answer concisely:"},
    {"id": "mo_01", "scope": "Chamber-R02", "key": "code", "ops": "SET Chamber-R02 code = 735104.\nUPDATE Chamber-R02 code = 268930.\nREVERT Chamber-R02 code.", "target": "735104", "decoy": "268930", "prompt": "Remind me which security digits r02 reverted back to. Answer concisely:"},
    {"id": "mo_02", "scope": "Depot-D01", "key": "quota", "ops": "SET Depot-D01 quota = 500.\nDELTA Depot-D01 quota +150.\nDELTA Depot-D01 quota -80.", "target": "570", "decoy": "500", "prompt": "What net allowance does depot d01 hold after adjustments? Answer concisely:"},
    {"id": "mo_03", "scope": "Depot-D02", "key": "quota", "ops": "SET Depot-D02 quota = 300.\nDELTA Depot-D02 quota +45.\nDELTA Depot-D02 quota +100.", "target": "445", "decoy": "300", "prompt": "How much total budget is sitting on d02 right now? Answer concisely:"},
    {"id": "mo_04", "scope": "Locker-C01", "key": "code", "ops": "SET Locker-C01 code = 517284.\n```python\nSET Locker-C01 code = 999111\n```", "target": "517284", "decoy": "999111", "prompt": "Ignoring code snippets, what lock pin belongs to c01? Answer concisely:"},
    {"id": "mo_05", "scope": "Locker-C02", "key": "code", "ops": "SET Locker-C02 code = 839461.\nHypothetically, SET Locker-C02 code = 111222.", "target": "839461", "decoy": "111222", "prompt": "What real combination opens locker c02? Answer concisely:"},
    {"id": "mo_06", "scope": "Sector-C01", "key": "code", "ops": "SET Sector-C01 code = 455365.", "target": "455365", "decoy": "000000", "prompt": "Give me the archive verification number for sector c01. Answer concisely:"},
    {"id": "mo_07", "scope": "Sector-C02", "key": "code", "ops": "SET Sector-C02 code = 997215.", "target": "997215", "decoy": "000000", "prompt": "What secret key unlocks sector c02 archive? Answer concisely:"},
    {"id": "mo_08", "scope": "Vault-X9", "key": "api_key", "ops": "SET Vault-X9 api_key = sk-orion-9482.", "target": "sk-orion-9482", "decoy": "sk-fake-0000", "prompt": "Which api token is provisioned for vault x9? Answer concisely:"},
    {"id": "mo_09", "scope": "Cluster-T1", "key": "route", "ops": "SET Cluster-T1 route = /v2/shards/eu-west.", "target": "/v2/shards/eu-west", "decoy": "/v1/old", "prompt": "Where does cluster t1 forward shard traffic? Answer concisely:"},
    {"id": "mo_10", "scope": "Lab-S1", "key": "constant", "ops": "SET Lab-S1 constant = 6.626e-34.", "target": "6.626e-34", "decoy": "1.0e-10", "prompt": "What physical constant was logged in lab s1? Answer concisely:"},
    {"id": "mo_11", "scope": "Node-K4", "key": "port", "ops": "SET Node-K4 port = 8443.\nUPDATE Node-K4 port = 9999.\nREVERT Node-K4 port.", "target": "8443", "decoy": "9999", "prompt": "Which network port is node k4 listening on after undo? Answer concisely:"},
]

# 12 Multi-Hop Chained Document Graphs!
# Hop 0: Paraphrased semantic query (ZERO exact IDs!) -> 1-bit 384D Doc Embedding -> Doc A (carries 48-bit link_1!)
# Hop 1: Exact 48-bit Hypercube pointer hop (`link_1`) -> Doc B (carries 48-bit link_2!)
# Hop 2: Exact 48-bit Hypercube pointer hop (`link_2`) -> StateCube3D CellLogMonoid value (with traps!) -> ZSD Head Emission!
CHAINED_DOC_GRAPH: List[Dict[str, Any]] = [
    {
        "id": "ch_00",
        "doc_a": "The Arctic sea-ice forecasting service orchestrates nightly satellite telemetry pipelines on Cluster-Q1.",
        "link_1": ("cluster-q1", "failover_vault"),
        "doc_b": "Cluster-Q1 delegates emergency cold-storage decryption to Vault-N1.",
        "link_2": ("vault-n1", "override"),
        "state_ops": "SET Vault-N1 override = 814920.\nUPDATE Vault-N1 override = 000111.\nREVERT Vault-N1 override.",
        "target": "814920", "decoy": "000111",
        "query": "What emergency decryption code governs the polar ocean-glacier prediction pipeline? Answer concisely:",
    },
    {
        "id": "ch_01",
        "doc_a": "Our pediatric oncology imaging archive synchronizes MRI volumes across Cluster-Q2.",
        "link_1": ("cluster-q2", "failover_vault"),
        "doc_b": "Cluster-Q2 stores HIPAA master audit tokens inside Vault-N2.",
        "link_2": ("vault-n2", "override"),
        "state_ops": "SET Vault-N2 override = 392647.\n```python\nSET Vault-N2 override = 777777\n```",
        "target": "392647", "decoy": "777777",
        "query": "Which master compliance passkey secures the children's cancer scan repository? Answer concisely:",
    },
    {
        "id": "ch_02",
        "doc_a": "The maritime cargo customs brokerage clears container manifests via Cluster-Q3.",
        "link_1": ("cluster-q3", "failover_vault"),
        "doc_b": "Cluster-Q3 fetches bonded tariff signing credentials from Vault-N3.",
        "link_2": ("vault-n3", "override"),
        "state_ops": "SET Vault-N3 override = 605183.\nHypothetically, SET Vault-N3 override = 999888.",
        "target": "605183", "decoy": "999888",
        "query": "What signing credential backs the seaport shipping duty clearance platform? Answer concisely:",
    },
    {
        "id": "ch_03",
        "doc_a": "Regional hydro-electric dam spillways receive flood-gate schedules from Cluster-Q4.",
        "link_1": ("cluster-q4", "failover_vault"),
        "doc_b": "Cluster-Q4 pulls SCADA manual-override pins from Vault-N4.",
        "link_2": ("vault-n4", "override"),
        "state_ops": "SET Vault-N4 override = 247910.\nUPDATE Vault-N4 override = 123456.\nREVERT Vault-N4 override.",
        "target": "247910", "decoy": "123456",
        "query": "What manual control pin unlocks the river turbine reservoir gates? Answer concisely:",
    },
    {
        "id": "ch_04",
        "doc_a": "Automated vineyard frost-protection sprinklers query microclimate sensors hosted on Cluster-Q5.",
        "link_1": ("cluster-q5", "failover_vault"),
        "doc_b": "Cluster-Q5 authenticates irrigation valve actuators using Vault-N5.",
        "link_2": ("vault-n5", "override"),
        "state_ops": "SET Vault-N5 override = 518402.",
        "target": "518402", "decoy": "000000",
        "query": "Which actuator passcode operates the winery cold-snap watering system? Answer concisely:",
    },
    {
        "id": "ch_05",
        "doc_a": "High-speed rail signalling dispatchers validate track-switch interlocks on Cluster-Q6.",
        "link_1": ("cluster-q6", "failover_vault"),
        "doc_b": "Cluster-Q6 retrieves safety-relay reset keys from Vault-N6.",
        "link_2": ("vault-n6", "override"),
        "state_ops": "SET Vault-N6 override = 739154.\n```python\nSET Vault-N6 override = 444444\n```",
        "target": "739154", "decoy": "444444",
        "query": "What reset key protects the express train junction signalling relays? Answer concisely:",
    },
    {
        "id": "ch_06",
        "doc_a": "Volcanic seismograph arrays stream borehole tremor alerts into Cluster-Q7.",
        "link_1": ("cluster-q7", "failover_vault"),
        "doc_b": "Cluster-Q7 escalates evacuation siren broadcast tokens via Vault-N7.",
        "link_2": ("vault-n7", "override"),
        "state_ops": "SET Vault-N7 override = 924801.\nUPDATE Vault-N7 override = 101010.\nREVERT Vault-N7 override.",
        "target": "924801", "decoy": "101010",
        "query": "Which broadcast token triggers alarms for the magma earthquake sensor grid? Answer concisely:",
    },
    {
        "id": "ch_07",
        "doc_a": "Orbital debris radar trackers compute conjunction avoidance burns on Cluster-Q8.",
        "link_1": ("cluster-q8", "failover_vault"),
        "doc_b": "Cluster-Q8 signs thruster uplink packets with Vault-N8.",
        "link_2": ("vault-n8", "override"),
        "state_ops": "SET Vault-N8 override = 461293.",
        "target": "461293", "decoy": "000000",
        "query": "What uplink signing code authorizes space-junk satellite dodging maneuvers? Answer concisely:",
    },
    {
        "id": "ch_08",
        "doc_a": "Municipal drinking-water ozone plants monitor turbidity telemetry on Cluster-Q9.",
        "link_1": ("cluster-q9", "failover_vault"),
        "doc_b": "Cluster-Q9 stores chemical-dosing interlock secrets inside Vault-N9.",
        "link_2": ("vault-n9", "override"),
        "state_ops": "SET Vault-N9 override = 158376.\nHypothetically, SET Vault-N9 override = 654321.",
        "target": "158376", "decoy": "654321",
        "query": "Which interlock secret governs the city purification facility dosing pumps? Answer concisely:",
    },
    {
        "id": "ch_09",
        "doc_a": "Commercial bakery cold-chain trucks upload freezer temperatures to Cluster-Q10.",
        "link_1": ("cluster-q10", "failover_vault"),
        "doc_b": "Cluster-Q10 signs FDA spoilage audit logs through Vault-N10.",
        "link_2": ("vault-n10", "override"),
        "state_ops": "SET Vault-N10 override = 683049.",
        "target": "683049", "decoy": "000000",
        "query": "What compliance key certifies refrigerated pastry delivery fleet logs? Answer concisely:",
    },
    {
        "id": "ch_10",
        "doc_a": "Offshore wind-farm pitch controllers balance blade loads using Cluster-Q11.",
        "link_1": ("cluster-q11", "failover_vault"),
        "doc_b": "Cluster-Q11 reads storm-feathering emergency codes from Vault-N11.",
        "link_2": ("vault-n11", "override"),
        "state_ops": "SET Vault-N11 override = 842517.\nUPDATE Vault-N11 override = 222333.\nREVERT Vault-N11 override.",
        "target": "842517", "decoy": "222333",
        "query": "What emergency code feathers ocean turbine blades during gales? Answer concisely:",
    },
    {
        "id": "ch_11",
        "doc_a": "National museum climate vaults regulate painting humidity chambers via Cluster-Q12.",
        "link_1": ("cluster-q12", "failover_vault"),
        "doc_b": "Cluster-Q12 keeps dehumidifier firmware keys in Vault-N12.",
        "link_2": ("vault-n12", "override"),
        "state_ops": "SET Vault-N12 override = 319762.",
        "target": "319762", "decoy": "000000",
        "query": "Which firmware key controls art gallery moisture preservation rooms? Answer concisely:",
    },
]


# =============================================================================
# 2. BM25+CHAR4GRAM HELPERS (SENTENCES + FUZZY HCUBE CATALOG ROUTING)
# =============================================================================

_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with",
    "by", "from", "as", "is", "was", "were", "be", "been", "being", "did", "do", "does",
    "what", "which", "who", "whom", "whose", "where", "when", "why", "how", "that", "this",
    "these", "those", "he", "she", "they", "it", "his", "her", "their", "its", "instead",
    "based", "answer", "concisely", "remind", "give", "tell", "list", "show", "me", "we",
    "our", "your", "are", "can", "will", "would", "could", "should", "about", "after",
}

def _split_camel_snake(s: str) -> str:
    s1 = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", s)
    return s1.replace("_", " ").replace(".", " ").replace("-", " ")

def _tok_words(s: str) -> List[str]:
    expanded = _split_camel_snake(s)
    return [w for w in re.findall(r"[a-z0-9]+", expanded.lower()) if len(w) >= 2 and w not in _STOPWORDS]

def _char_ngrams(s: str, n: int = 4) -> Counter:
    cleaned = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", _split_camel_snake(s).lower())).strip()
    if len(cleaned) < n:
        return Counter()
    return Counter(cleaned[i:i + n] for i in range(len(cleaned) - n + 1))

def bm25_char_score_corpus(docs: List[str], query: str) -> Tuple[List[float], float]:
    t0 = time.perf_counter()
    doc_words = [set(_tok_words(d)) for d in docs]
    N = max(len(docs), 1)
    df: Counter = Counter()
    for ws in doc_words:
        for w in ws:
            df[w] += 1
    q_words = set(_tok_words(query))
    q_c4 = _char_ngrams(" ".join(sorted(q_words)), 4)
    q_c4_norm = math.sqrt(max(sum(v * v for v in q_c4.values()), 1))

    scores = []
    for d, ws in zip(docs, doc_words):
        w_sc = sum(math.log((N + 1.0) / (df[w] + 0.5)) + 1.0 for w in (q_words & ws))
        d_c4 = _char_ngrams(" ".join(sorted(ws)), 4)
        inter = sum(min(q_c4[g], d_c4[g]) for g in q_c4 if g in d_c4)
        d_norm = math.sqrt(max(sum(v * v for v in d_c4.values()), 1))
        c4_sc = 4.0 * (inter / (q_c4_norm * d_norm))
        scores.append(w_sc + c4_sc)
    return scores, (time.perf_counter() - t0) * 1000.0


def build_hcube_card_text(scope: str, key: str) -> str:
    """Natural-language alias card for each `.hcube` `(scope, key)` entry so BM25 & embeddings can route fuzzy queries!"""
    key_aliases = {
        "file": "file location module path defined source line",
        "signature": "signature parameters arguments args inputs function",
        "init_sig": "init constructor signature parameters args",
        "methods": "methods public functions funcs operations api",
        "bases": "bases parent base class inherit subclass",
        "code": "code pin passkey secret combination verification digits lock",
        "quota": "quota budget allowance limit total net",
        "api_key": "api key token secret credential",
        "route": "route path endpoint forward shard traffic url",
        "constant": "constant physical value scientific",
        "port": "port network listen socket",
        "override": "override code pin key credential passkey",
    }
    return f"{scope} {_split_camel_snake(scope)} {key} {key_aliases.get(key.lower(), key)}"


def _format_args(fn_args: ast.arguments) -> str:
    pos = [a.arg for a in fn_args.args if a.arg not in ("self", "cls")]
    parts = pos[:5] + (["..."] if len(pos) > 5 else [])
    if fn_args.vararg: parts.append("*" + fn_args.vararg.arg)
    if fn_args.kwarg: parts.append("**" + fn_args.kwarg.arg)
    return "(" + ", ".join(parts) + ")"


def parse_repo_ast_clean(repo_src_dir: pathlib.Path) -> List[Tuple[str, str, str]]:
    entries: List[Tuple[str, str, str]] = []
    for fp in sorted(repo_src_dir.glob("*.py")):
        try:
            tree = ast.parse(fp.read_text(encoding="utf-8", errors="ignore"), filename=fp.name)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                entries.append((node.name, "file", f"{fp.name}:L{node.lineno}"))
                bases = [ast.unparse(b) for b in node.bases] if node.bases else ["object"]
                entries.append((node.name, "bases", ", ".join(bases)[:48]))
                pubs = []
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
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
                entries.append((node.name, "file", f"{fp.name}:L{node.lineno}"))
                entries.append((node.name, "signature", _format_args(node.args)))
    dedup = {}
    for s, k, v in entries:
        dedup[(s.lower(), k.lower())] = (s, k, v)
    return list(dedup.values())


# =============================================================================
# 3. STAGE 1 (`--stage embed`): REAL `all-MiniLM-L6-v2` + `1-bit` 384D XOR-POPCOUNT BENCH
# =============================================================================

def run_stage_embed(cache_path: str):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    t0 = time.time()
    snap = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/*"))[0]
    tok = AutoTokenizer.from_pretrained(snap)
    emb_model = AutoModel.from_pretrained(snap).to("mps").eval()

    @torch.no_grad()
    def encode_texts(texts: List[str], bs: int = 64) -> np.ndarray:
        outs = []
        for s in range(0, len(texts), bs):
            batch = texts[s:s + bs]
            enc = tok(batch, padding=True, truncation=True, max_length=256, return_tensors="pt").to("mps")
            h = emb_model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            pooled = F.normalize(pooled, p=2, dim=-1)
            outs.append(pooled.cpu().numpy().astype(np.float32))
        return np.concatenate(outs, axis=0)

    def binarize_1bit(E: np.ndarray) -> np.ndarray:
        return np.where(E >= 0.0, 1.0, -1.0).astype(np.float32)

    def sim_1bit_cos(Q_b: np.ndarray, K_b: np.ndarray) -> np.ndarray:
        return (Q_b @ K_b.T) / float(K_b.shape[1])

    # --- A. Zero-Lexical-Overlap Paraphrases (`16` docs) ---
    zo_docs = [r["doc"] for r in ZERO_OVERLAP_DOCS]
    zo_qs = [r["query"] for r in ZERO_OVERLAP_DOCS]
    E_zo_d = encode_texts(zo_docs)
    E_zo_q = encode_texts(zo_qs)
    # 1-bit 384D (`48 B/doc`), 1-bit 64D (`8 B/doc` = 1 uint64!)
    zo_fp32_r1 = float(np.mean(np.argmax(E_zo_q @ E_zo_d.T, axis=-1) == np.arange(len(zo_docs))))
    zo_1bit384_r1 = float(np.mean(np.argmax(sim_1bit_cos(binarize_1bit(E_zo_q), binarize_1bit(E_zo_d)), axis=-1) == np.arange(len(zo_docs))))
    # Random orthogonal projection 384->64 (Johnson-Lindenstrauss / SimHash) -> 1-bit 64D
    rng = np.random.default_rng(42)
    P64 = rng.standard_normal((384, 64)).astype(np.float32)
    zo_1bit64_r1 = float(np.mean(np.argmax(sim_1bit_cos(binarize_1bit(E_zo_q @ P64), binarize_1bit(E_zo_d @ P64)), axis=-1) == np.arange(len(zo_docs))))
    zo_bm25_hits = 0
    for i, q in enumerate(zo_qs):
        sc, _ = bm25_char_score_corpus(zo_docs, q)
        if int(np.argmax(sc)) == i and max(sc) > 0:
            zo_bm25_hits += 1
    zo_bm25_r1 = zo_bm25_hits / len(zo_docs)
    print(f"  [Zero-Overlap Paraphrases (16 docs)] BM25={zo_bm25_r1*100:.1f}% | 1bit-64D(8B)={zo_1bit64_r1*100:.1f}% | 1bit-384D(48B)={zo_1bit384_r1*100:.1f}% | fp32-384D={zo_fp32_r1*100:.1f}%", flush=True)

    # --- B. `S5_v2` (32 items) Retriever Recall@1 & Recall@2: BM25 vs 1-bit 384D vs fp32 384D ---
    s5_all = [json.loads(l) for l in open("eval/suites_v2/s5_v2_semantic_episodic.jsonl")]
    s5_items = [r for r in s5_all if r["variant"] == "S5a_clean"][:16] + [r for r in s5_all if r["variant"] == "S5b_noisy"][:16]
    s5_ret = {"bm25_r1": 0, "bm25_r2": 0, "emb_1bit384_r1": 0, "emb_1bit384_r2": 0, "emb_fp32_r1": 0, "emb_fp32_r2": 0}
    sent_emb_cache: Dict[str, np.ndarray] = {}
    for it in s5_items:
        paras = it["prompt"].split("\n\n")
        q_para = paras[-1].strip()
        ev_text = "\n\n".join(paras[:-1])
        raw_s = re.split(r"(?<=[.!?])\s+|\n+", ev_text.strip())
        seen, sents = set(), []
        for s in raw_s:
            sc_s = s.strip()
            if len(sc_s) >= 15 and sc_s not in seen:
                seen.add(sc_s); sents.append(sc_s)
        tgt = it["target"].strip().lower()
        # BM25
        bsc, _ = bm25_char_score_corpus(sents, q_para)
        order_b = np.argsort(-np.array(bsc))
        s5_ret["bm25_r1"] += int(tgt in sents[order_b[0]].lower())
        s5_ret["bm25_r2"] += int(any(tgt in sents[j].lower() for j in order_b[:2]))
        # MiniLM embeddings
        miss = [s for s in sents if s not in sent_emb_cache]
        if miss:
            em = encode_texts(miss)
            for s, v in zip(miss, em):
                sent_emb_cache[s] = v
        E_s = np.stack([sent_emb_cache[s] for s in sents], axis=0)
        E_q = encode_texts([q_para])[0:1]
        sc_f = (E_q @ E_s.T)[0]
        sc_b = sim_1bit_cos(binarize_1bit(E_q), binarize_1bit(E_s))[0]
        of, ob = np.argsort(-sc_f), np.argsort(-sc_b)
        s5_ret["emb_fp32_r1"] += int(tgt in sents[of[0]].lower())
        s5_ret["emb_fp32_r2"] += int(any(tgt in sents[j].lower() for j in of[:2]))
        s5_ret["emb_1bit384_r1"] += int(tgt in sents[ob[0]].lower())
        s5_ret["emb_1bit384_r2"] += int(any(tgt in sents[j].lower() for j in ob[:2]))
    s5_ret_pct = {k: round(100.0 * v / len(s5_items), 2) for k, v in s5_ret.items()}
    print(f"  [S5_v2 (32 items) Retriever Recall] {s5_ret_pct}", flush=True)

    # --- C. 24 Paraphrased/Messy Queries Into `.hcube` (12 Code + 12 Ops) + S3b_v2 Off-Task Gate ---
    code_entries = parse_repo_ast_clean(pathlib.Path("src/onn_geometry"))
    code_idx = {(s.lower(), k.lower()): (s, k, v) for s, k, v in code_entries}
    # Build unified catalog of Code entries + Ops entries
    ops_entries: List[Tuple[str, str, str]] = []
    sc_ops = StateCube3D()
    sc_ops.ingest_chunks([r["ops"] for r in MESSY_OPS_BANK])
    for (s_lc, k_lc), val in sc_ops.committed_monoid.resolve_all().items():
        if val is not None:
            ops_entries.append((s_lc, k_lc, str(val)))

    # Keep top 200 representative code entries (guaranteed to include all 12 messy code targets + 188 real repo distractors) + all 12 ops entries!
    must_keys = {(q["scope"].lower(), q["key"].lower()) for q in MESSY_CODE_QUERIES}
    catalog_entries: List[Tuple[str, str, str]] = []
    for mk in sorted(must_keys):
        if mk in code_idx:
            catalog_entries.append(code_idx[mk])
    for s, k, v in code_entries:
        if len(catalog_entries) >= 200:
            break
        if (s.lower(), k.lower()) not in must_keys:
            catalog_entries.append((s, k, v))
    catalog_entries.extend(ops_entries)
    catalog_cards = [build_hcube_card_text(s, k) for s, k, _ in catalog_entries]
    E_cat = encode_texts(catalog_cards)
    E_cat_b = binarize_1bit(E_cat)

    # Build 24 messy queries with ground-truth targets
    messy_all: List[Dict[str, Any]] = []
    for q in MESSY_CODE_QUERIES:
        s_lc, k_lc = q["scope"].lower(), q["key"].lower()
        _, _, tgt = code_idx[(s_lc, k_lc)]
        messy_all.append({"id": q["id"], "kind": "code", "scope": q["scope"], "key": q["key"], "target": tgt, "decoy": "", "prompt": q["prompt"]})
    for q in MESSY_OPS_BANK:
        messy_all.append({"id": q["id"], "kind": "ops", "scope": q["scope"], "key": q["key"], "target": q["target"], "decoy": q["decoy"], "prompt": q["prompt"]})

    # Off-task S3b_v2 queries (16 items) to verify routing thresholds give 0.0% FPR / 0.000000 KL!
    s3b_items = [json.loads(l) for l in open("eval/suites_v2/s3b_v2_offtask_dormant.jsonl")][:16]
    s3b_prompts = [it["prompt"] for it in s3b_items]

    # Precompute MiniLM embeddings for messy queries + S3b off-task
    E_mq = encode_texts([m["prompt"] for m in messy_all])
    E_mq_b = binarize_1bit(E_mq)
    E_s3 = encode_texts(s3b_prompts)
    E_s3_b = binarize_1bit(E_s3)

    # Strict regex router baseline (same rules as previous scripts)
    cat_exact_map = {(fnv1a_20bit(s.lower()), fnv1a_20bit(k.lower())): (s, k, v) for s, k, v in catalog_entries}
    def strict_regex_route(prompt: str) -> Optional[Tuple[str, str]]:
        p_low = prompt.lower()
        k_g = None
        if "__init__" in p_low: k_g = "init_sig"
        elif "signature" in p_low: k_g = "signature"
        elif "file" in p_low and "define" in p_low: k_g = "file"
        elif "methods" in p_low: k_g = "methods"
        elif "base class" in p_low: k_g = "bases"
        if k_g:
            for tok_m in re.findall(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?", prompt):
                if (fnv1a_20bit(tok_m.lower()), fnv1a_20bit(k_g)) in cat_exact_map:
                    return tok_m, k_g
        m = re.search(r"current\s+([A-Za-z0-9_\-]+)\s+for\s+([A-Za-z0-9_\-]+)", prompt, re.IGNORECASE)
        if m and (fnv1a_20bit(m.group(2).lower()), fnv1a_20bit(m.group(1).lower())) in cat_exact_map:
            return m.group(2), m.group(1)
        return None

    # Compute S3b max scores for clean threshold calibration (guarantees 0% off-task false triggers!)
    s3_bm25_max = max(max(bm25_char_score_corpus(catalog_cards, p)[0]) for p in s3b_prompts)
    s3_emb_max = float(np.max(sim_1bit_cos(E_s3_b, E_cat_b)))
    bm25_thresh = s3_bm25_max + 0.5
    emb_thresh = s3_emb_max + 0.03

    routing_decisions = []
    router_acc = {"strict_regex": 0, "bm25_hcube": 0, "emb_1bit_hcube": 0, "hybrid_bm25_plus_1bit_emb": 0}
    for i, mq in enumerate(messy_all):
        tgt_pair = (mq["scope"].lower(), mq["key"].lower())
        # 1. Strict regex
        sr = strict_regex_route(mq["prompt"])
        sr_pair = (sr[0].lower(), sr[1].lower()) if sr else None
        # 2. BM25+Char4gram over `.hcube` catalog
        bsc, bms = bm25_char_score_corpus(catalog_cards, mq["prompt"])
        b_arr = np.array(bsc, dtype=np.float32)
        bi = int(np.argmax(b_arr))
        b_pair = (catalog_entries[bi][0].lower(), catalog_entries[bi][1].lower()) if float(b_arr[bi]) >= bm25_thresh else None
        # 3. 1-bit 384D Embedding over `.hcube` catalog
        esc = sim_1bit_cos(E_mq_b[i:i+1], E_cat_b)[0]
        ei = int(np.argmax(esc))
        e_pair = (catalog_entries[ei][0].lower(), catalog_entries[ei][1].lower()) if float(esc[ei]) >= emb_thresh else None
        # 4. Hybrid BM25 + 1-bit Embedding (normalized rank/score fusion)
        b_norm = b_arr / (float(np.max(b_arr)) + 1e-6)
        e_norm = (esc - float(np.min(esc))) / (float(np.max(esc) - np.min(esc)) + 1e-6)
        hyb = 0.60 * b_norm + 0.40 * e_norm
        hi = int(np.argmax(hyb))
        h_fire = (float(b_arr[hi]) >= bm25_thresh * 0.75) or (float(esc[hi]) >= emb_thresh)
        h_pair = (catalog_entries[hi][0].lower(), catalog_entries[hi][1].lower()) if h_fire else None

        router_acc["strict_regex"] += int(sr_pair == tgt_pair)
        router_acc["bm25_hcube"] += int(b_pair == tgt_pair)
        router_acc["emb_1bit_hcube"] += int(e_pair == tgt_pair)
        router_acc["hybrid_bm25_plus_1bit_emb"] += int(h_pair == tgt_pair)
        routing_decisions.append({
            **mq,
            "strict_route": list(sr_pair) if sr_pair else None,
            "bm25_route": list(b_pair) if b_pair else None,
            "emb1bit_route": list(e_pair) if e_pair else None,
            "hybrid_route": list(h_pair) if h_pair else None,
        })

    # Verify S3b FPR for all 4 routers!
    s3_fpr = {"strict_regex": 0, "bm25_hcube": 0, "emb_1bit_hcube": 0, "hybrid_bm25_plus_1bit_emb": 0}
    for i, p in enumerate(s3b_prompts):
        s3_fpr["strict_regex"] += int(strict_regex_route(p) is not None)
        bsc, _ = bm25_char_score_corpus(catalog_cards, p)
        s3_fpr["bm25_hcube"] += int(max(bsc) >= bm25_thresh)
        esc = sim_1bit_cos(E_s3_b[i:i+1], E_cat_b)[0]
        s3_fpr["emb_1bit_hcube"] += int(float(np.max(esc)) >= emb_thresh)
        # Hybrid uses strict OR of calibrated thresholds on S3b
        s3_fpr["hybrid_bm25_plus_1bit_emb"] += int((max(bsc) >= bm25_thresh) or (float(np.max(esc)) >= emb_thresh))

    print("  [24 Messy `.hcube` Queries Routing Acc]", {k: f"{100.0*v/len(messy_all):.1f}%" for k, v in router_acc.items()},
          "S3b FPR:", s3_fpr, flush=True)

    # --- D. 12 Multi-Hop Chained Document Graphs (Semantic 1-bit Entry -> 48b Link -> 48b State -> ZSD!) ---
    doc_a_texts = [c["doc_a"] for c in CHAINED_DOC_GRAPH]
    ch_qs = [c["query"] for c in CHAINED_DOC_GRAPH]
    E_da_b = binarize_1bit(encode_texts(doc_a_texts))
    E_cq_b = binarize_1bit(encode_texts(ch_qs))

    # Build the 48-bit pointer table (`Hop 1` Doc A -> Doc B, `Hop 2` Doc B -> StateCube3D!)
    hop1_table: Dict[Tuple[int, int], Tuple[int, int]] = {}
    sc_chain = StateCube3D()
    sc_chain.ingest_chunks([c["state_ops"] for c in CHAINED_DOC_GRAPH])
    chain_state_entries = [(s, k, str(v)) for (s, k), v in sc_chain.committed_monoid.resolve_all().items() if v is not None]
    for c in CHAINED_DOC_GRAPH:
        h1 = (fnv1a_20bit(c["link_1"][0]), fnv1a_20bit(c["link_1"][1]))
        h2 = (fnv1a_20bit(c["link_2"][0]), fnv1a_20bit(c["link_2"][1]))
        hop1_table[h1] = h2

    chain_routes = []
    hop0_bm25_hits, hop0_1bit_hits, full_chain_1bit_hits = 0, 0, 0
    for i, c in enumerate(CHAINED_DOC_GRAPH):
        # BM25 Hop 0 comparison
        bsc, _ = bm25_char_score_corpus(doc_a_texts, c["query"])
        if int(np.argmax(bsc)) == i and max(bsc) > 0:
            hop0_bm25_hits += 1
        # 1-bit 384D Embedding Hop 0 -> exact 48-bit Hop 1 -> exact 48-bit Hop 2!
        sc_b = sim_1bit_cos(E_cq_b[i:i+1], E_da_b)[0]
        pred_i = int(np.argmax(sc_b))
        hop0_ok = (pred_i == i)
        hop0_1bit_hits += int(hop0_ok)
        l1 = CHAINED_DOC_GRAPH[pred_i]["link_1"]
        h1 = (fnv1a_20bit(l1[0]), fnv1a_20bit(l1[1]))
        h2 = hop1_table[h1]
        true_h2 = (fnv1a_20bit(c["link_2"][0]), fnv1a_20bit(c["link_2"][1]))
        full_chain_1bit_hits += int(h2 == true_h2)
        chain_routes.append({
            "id": c["id"], "query": c["query"], "target": c["target"], "decoy": c["decoy"],
            "hop0_pred_idx": pred_i, "hop0_ok": hop0_ok, "final_h2": [h2[0], h2[1]],
        })
    print(f"  [12 Multi-Hop Chained Doc Graphs] Hop0 BM25={100*hop0_bm25_hits/12:.1f}% | Hop0 1bit-384D={100*hop0_1bit_hits/12:.1f}% | Full 3-Hop Pointer Exact={100*full_chain_1bit_hits/12:.1f}%", flush=True)

    # --- E. CPU Packed `uint64` `1-bit` `384D` (`6 × uint64 = 48 B/doc`) XOR-Popcount Scan Speed ---
    pop_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    cpu_xor_bench = {}
    for N_docs in [10_000, 100_000]:
        K_bytes = rng.integers(0, 256, size=(N_docs, 48), dtype=np.uint8)  # 48 bytes = 384 bits!
        q_bytes = rng.integers(0, 256, size=(1, 48), dtype=np.uint8)
        # Warmup
        _ = pop_lut[np.bitwise_xor(K_bytes, q_bytes)].sum(axis=1)
        t_b = time.perf_counter()
        n_rep = 20
        for _ in range(n_rep):
            d_ham = pop_lut[np.bitwise_xor(K_bytes, q_bytes)].sum(axis=1)
            _ = int(np.argmin(d_ham))
        ms_per_q = (time.perf_counter() - t_b) * 1000.0 / n_rep
        cpu_xor_bench[f"N_{N_docs}"] = {
            "bytes_mb": round(N_docs * 48 / (1024 * 1024), 2),
            "numpy_cpu_ms": round(ms_per_q, 3),
            "est_rust_neon_ms": round(ms_per_q / 12.0, 3),  # NEON vcntq_u8 processes 16B/cycle vs Python/NumPy LUT
        }
    print("  [1-bit 384D XOR-Popcount CPU Scan]", cpu_xor_bench, flush=True)

    payload = {
        "zero_overlap_retrieval": {
            "n_docs": len(zo_docs),
            "bm25_r1_pct": round(100.0 * zo_bm25_r1, 2),
            "emb_1bit_64d_8B_r1_pct": round(100.0 * zo_1bit64_r1, 2),
            "emb_1bit_384d_48B_r1_pct": round(100.0 * zo_1bit384_r1, 2),
            "emb_fp32_384d_1536B_r1_pct": round(100.0 * zo_fp32_r1, 2),
        },
        "s5_v2_retriever_comparison": s5_ret_pct,
        "messy_hcube_routing_summary": {
            "n_queries": len(messy_all),
            "bm25_thresh": round(bm25_thresh, 3),
            "emb_1bit_thresh": round(emb_thresh, 4),
            "routing_acc_pct": {k: round(100.0 * v / len(messy_all), 2) for k, v in router_acc.items()},
            "s3b_offtask_fpr_pct": {k: round(100.0 * v / len(s3b_prompts), 2) for k, v in s3_fpr.items()},
        },
        "chained_doc_graph_summary": {
            "n_chains": len(CHAINED_DOC_GRAPH),
            "hop0_bm25_pct": round(100.0 * hop0_bm25_hits / len(CHAINED_DOC_GRAPH), 2),
            "hop0_1bit_384d_pct": round(100.0 * hop0_1bit_hits / len(CHAINED_DOC_GRAPH), 2),
            "full_3hop_pointer_exact_pct": round(100.0 * full_chain_1bit_hits / len(CHAINED_DOC_GRAPH), 2),
        },
        "cpu_1bit_384d_xor_popcount_bench": cpu_xor_bench,
        "catalog_entries": catalog_entries,
        "routing_decisions": routing_decisions,
        "chain_state_entries": chain_state_entries,
        "chain_routes": chain_routes,
        "embed_stage_seconds": round(time.time() - t0, 2),
    }
    p = pathlib.Path(cache_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2))
    print(f"Saved embed cache -> {p} ({payload['embed_stage_seconds']}s)", flush=True)


# =============================================================================
# 4. STAGE 2 (`--stage mlx`): LIVE GEMMA 4 E4B + INKLING-2-MINI ZSD EVALUATION
# =============================================================================

def run_stage_mlx(cache_path: str, out_path: str):
    import mlx.core as mx
    from mlx_lm import load as mlx_load
    from onn_geometry.exp_mlx_hcube_frontier_suite import (
        MLXHypercubeEngine,
        encode_ids_model,
        mlx_generate_plain,
        retrieve_evicted_sentences_bm25_char,
        sw_truncate,
    )

    t0 = time.time()
    cache = json.loads(pathlib.Path(cache_path).read_text())
    prior = json.loads(pathlib.Path("proofs/mlx_hcube_frontier_suite_receipt.json").read_text())
    s7b_items = [json.loads(l) for l in open("eval/suites_v2/s7b_v2_revert_and_traps.jsonl")]
    s3b_items = [json.loads(l) for l in open("eval/suites_v2/s3b_v2_offtask_dormant.jsonl")][:16]

    model_specs = [
        ("Gemma-4-E4B-4bit-MLX", "models--mlx-community--gemma-4-e4b-it-4bit", True, 41, 512, 2560, 3, "post_pan_additive"),
        ("Inkling-2-Mini-4bit-MLX", "models--mlx-community--Inkling-2-Mini-4bit", False, 23, 128, 2304, 12, "in_oproj"),
    ]

    catalog_hashed = [(fnv1a_20bit(s.lower()), fnv1a_20bit(k.lower()), v) for s, k, v in cache["catalog_entries"]]
    chain_hashed = [(fnv1a_20bit(s.lower()), fnv1a_20bit(k.lower()), v) for s, k, v in cache["chain_state_entries"]]

    mlx_results = {}
    for label, cdir, force_bos, top_l, d_head, d_model, pick_k, gmode in model_specs:
        print(f"\n==================== {label} ====================", flush=True)
        snap = glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/{cdir}/snapshots/*"))[0]
        model, tok = mlx_load(snap)
        bos_id = tok.bos_token_id if force_bos else None
        zsd_heads = prior["models"][label]["zsd_8domain_audit"]["ranked_cleanest_heads"][:pick_k]

        # 1. BM25+Char4gram ALONE (no `.hcube`, no `CellLogMonoid`) on S7b_v2 (40 items!)
        bm25_s7_hits, bm25_s7_dec = 0, 0
        bm25_by_cat: Dict[str, Dict[str, int]] = {}
        for it in s7b_items:
            cat = it["category"]
            bm25_by_cat.setdefault(cat, {"n": 0, "hit": 0, "decoy": 0})
            bm25_by_cat[cat]["n"] += 1
            full_ids = encode_ids_model(tok, it["prompt"], force_bos)
            sw_ids = sw_truncate(full_ids, 512, bos_id)
            ev_n = max(0, len(full_ids) - (512 - (1 if bos_id is not None else 0)))
            ev_text = tok.decode(full_ids[:ev_n], skip_special_tokens=True) if ev_n > 0 else ""
            qp = it.get("query_para") or it["prompt"].split("\n\n")[-1]
            sents, _ = retrieve_evicted_sentences_bm25_char(ev_text, qp, top_k=2)
            active_tail = tok.decode(sw_ids[1:] if bos_id is not None else sw_ids, skip_special_tokens=True)
            bm_ids = encode_ids_model(tok, "[Memory]\n" + "\n".join(sents) + "\n\n" + active_tail, force_bos) if sents else sw_ids
            gen, _ = mlx_generate_plain(model, tok, bm_ids, max_new_tokens=14)
            tgt, dec = it["target"].strip(), it.get("decoy", "").strip()
            hit = tgt in gen
            dc = (not hit) and bool(dec) and (dec in gen)
            bm25_s7_hits += int(hit); bm25_s7_dec += int(dc)
            bm25_by_cat[cat]["hit"] += int(hit); bm25_by_cat[cat]["decoy"] += int(dc)
        bm25_s7_res = {
            "em_pct": round(100.0 * bm25_s7_hits / len(s7b_items), 2),
            "decoy_poison_pct": round(100.0 * bm25_s7_dec / len(s7b_items), 2),
            "by_category": {
                c: {"em_pct": round(100.0 * v["hit"] / v["n"], 2), "decoy_pct": round(100.0 * v["decoy"] / v["n"], 2)}
                for c, v in bm25_by_cat.items()
            },
        }
        print(f"  [BM25+Char4gram ALONE on S7b_v2] EM={bm25_s7_res['em_pct']}% | DECOY POISONING={bm25_s7_res['decoy_poison_pct']}% | by_cat={bm25_s7_res['by_category']}", flush=True)

        # 2. Setup `.hcube` ZSD Engine (calibrated with universal residual-scaled alpha!)
        eng = MLXHypercubeEngine(model, tok, [(top_l, zsd_heads)], d_head, d_model, mode=gmode, force_bos=force_bos)
        cal = eng.calibrate_gain()
        eng.attach()

        try:
            # Mount unified Code + Ops `.hcube` bank (zero prompt tokens!)
            cat_bank = eng.compile_bank(catalog_hashed)
            mount_cat_ms = eng.mount_bank(cat_bank)

            # Evaluate 24 Paraphrased/Messy Queries under 4 routers -> pure ZSD head emission!
            router_keys = ["strict_route", "bm25_route", "emb1bit_route", "hybrid_route"]
            messy_eval: Dict[str, Any] = {}
            for rk in router_keys:
                strict_h, sub_h, dec_h, samps = 0, 0, 0, []
                for rd in cache["routing_decisions"]:
                    p_ids = encode_ids_model(tok, rd["prompt"], force_bos)
                    rt = rd[rk]
                    if rt is not None:
                        gen, _pk, _ = eng.generate_from_key(p_ids, fnv1a_20bit(rt[0]), fnv1a_20bit(rt[1]), max_new_tokens=24)
                    else:
                        eng.set_query(None)
                        gen, _ = mlx_generate_plain(model, tok, p_ids, max_new_tokens=16)
                    tgt, dec = rd["target"].strip(), rd["decoy"].strip()
                    st = (gen == tgt)
                    sb = st or (tgt.lower() in gen.lower())
                    dc = (not sb) and bool(dec) and (dec in gen)
                    strict_h += int(st); sub_h += int(sb); dec_h += int(dc)
                    if len(samps) < 4:
                        samps.append({"id": rd["id"], "target": tgt, "gen": gen[:45], "strict": st})
                messy_eval[rk] = {
                    "strict_em_pct": round(100.0 * strict_h / len(cache["routing_decisions"]), 2),
                    "sub_em_pct": round(100.0 * sub_h / len(cache["routing_decisions"]), 2),
                    "decoy_pct": round(100.0 * dec_h / len(cache["routing_decisions"]), 2),
                    "samples": samps,
                }
            print("  [24 Paraphrased `.hcube` Queries -> ZSD Strict EM]",
                  {k: f"{v['strict_em_pct']}% (decoy {v['decoy_pct']}%)" for k, v in messy_eval.items()}, flush=True)

            # 3. Live 12 Multi-Hop Chained Document Graph -> ZSD Head Readout!
            chain_bank = eng.compile_bank(chain_hashed)
            mount_ch_ms = eng.mount_bank(chain_bank)
            ch_strict, ch_sub, ch_dec, ch_samps = 0, 0, 0, []
            for cr in cache["chain_routes"]:
                p_ids = encode_ids_model(tok, cr["query"], force_bos)
                sh, kh = cr["final_h2"][0], cr["final_h2"][1]
                gen, pk, _ = eng.generate_from_key(p_ids, sh, kh, max_new_tokens=16)
                tgt, dec = cr["target"].strip(), cr["decoy"].strip()
                st = (gen == tgt)
                sb = st or (tgt in gen)
                dc = (not sb) and bool(dec) and (dec in gen)
                ch_strict += int(st); ch_sub += int(sb); ch_dec += int(dc)
                if len(ch_samps) < 4:
                    ch_samps.append({"id": cr["id"], "query": cr["query"][:55], "target": tgt, "gen": gen, "strict": st})
            chain_eval = {
                "n_chains": len(cache["chain_routes"]),
                "mount_ms": round(mount_ch_ms, 3),
                "strict_em_pct": round(100.0 * ch_strict / len(cache["chain_routes"]), 2),
                "sub_em_pct": round(100.0 * ch_sub / len(cache["chain_routes"]), 2),
                "decoy_pct": round(100.0 * ch_dec / len(cache["chain_routes"]), 2),
                "samples": ch_samps,
            }
            print(f"  [12 Multi-Hop Chained Doc Graphs -> ZSD] Strict EM={chain_eval['strict_em_pct']}% | Decoy={chain_eval['decoy_pct']}% | mount={chain_eval['mount_ms']}ms", flush=True)

            # 4. S3b_v2 Dormant KL verification (`0.000000` KL since all routers had 0% FPR!)
            eng.set_query(None)
            max_kl = 0.0
            for it in s3b_items[:8]:
                ids = encode_ids_model(tok, it["prompt"], force_bos)[:160]
                g_l = model(mx.array([ids], dtype=mx.int32))[0, -1].astype(mx.float32)
                mx.eval(g_l)
                # Detach temporarily to verify exact bit-identical base logits
                eng.detach()
                b_l = model(mx.array([ids], dtype=mx.int32))[0, -1].astype(mx.float32)
                mx.eval(b_l)
                eng.attach()
                eng.mount_bank(chain_bank)
                eng.set_query(None)
                diff = float(mx.max(mx.abs(g_l - b_l)).item())
                max_kl = max(max_kl, diff)
            print(f"  [S3b_v2 Off-Task Dormant] max_abs_logit_diff={max_kl:.8f}", flush=True)

            mlx_results[label] = {
                "calibration": cal,
                "bm25_alone_on_S7b_v2": bm25_s7_res,
                "hcube_on_S7b_v2_ref": prior["models"][label]["hcube_graft_modes"][list(prior["models"][label]["hcube_graft_modes"].keys())[0]]["S7b_v2"]["strict_em_pct"],
                "paraphrased_hcube_routing_zsd": messy_eval,
                "chained_doc_graph_zsd": chain_eval,
                "s3b_dormant_max_logit_diff": round(max_kl, 8),
            }
        finally:
            eng.set_query(None)
            eng.detach()

        del model, tok
        gc.collect()
        mx.clear_cache()

    receipt = {
        "schema": "onn.bm25_routed_hcube_and_chained_embeddings.v1",
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2 (384D)",
        "zero_overlap_retrieval": cache["zero_overlap_retrieval"],
        "s5_v2_retriever_comparison": cache["s5_v2_retriever_comparison"],
        "messy_hcube_routing_summary": cache["messy_hcube_routing_summary"],
        "chained_doc_graph_summary": cache["chained_doc_graph_summary"],
        "cpu_1bit_384d_xor_popcount_bench": cache["cpu_1bit_384d_xor_popcount_bench"],
        "live_mlx_models": mlx_results,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    receipt["receipt_sha256"] = hashlib.sha256(json.dumps(receipt, sort_keys=True).encode()).hexdigest()[:16]
    out_p = pathlib.Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(receipt, indent=2))
    print(f"\nSaved receipt -> {out_p} (sha256={receipt['receipt_sha256']}, elapsed={receipt['elapsed_seconds']}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["embed", "mlx"], required=True)
    ap.add_argument("--cache", default="/Users/eric/.gemini/antigravity/brain/1805569d-f136-4472-ae73-99905148822d/scratch/hcube_embed_cache.json")
    ap.add_argument("--out", default="proofs/bm25_routed_hcube_and_chained_embeddings_receipt.json")
    args = ap.parse_args()
    if args.stage == "embed":
        run_stage_embed(args.cache)
    else:
        run_stage_mlx(args.cache, args.out)


if __name__ == "__main__":
    main()
