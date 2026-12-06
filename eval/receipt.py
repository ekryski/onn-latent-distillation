"""
Tamper-evident evaluation receipt builder & SHA-256 manifest auditor
(modeled on `waffuruai/batter`'s `juke_receipt.json` contract).
"""

from __future__ import annotations

import hashlib
import json
import pathlib
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Tuple

Verdict = Literal["PASS", "CAUTION", "KILL"]


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def count_jsonl_rows(path: pathlib.Path) -> int:
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def verify_suite_manifest(manifest_path: pathlib.Path) -> Dict[str, Any]:
    """Verify every JSONL file listed in eval/suites/manifest.json matches its SHA-256."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_dir = manifest_path.parent
    checked = {}
    all_ok = True
    for fname, meta in manifest["suites"].items():
        fpath = base_dir / fname
        if not fpath.exists():
            checked[fname] = {"ok": False, "error": "missing"}
            all_ok = False
            continue
        actual_sha = sha256_file(fpath)
        actual_rows = count_jsonl_rows(fpath)
        ok = actual_sha == meta["sha256"] and actual_rows == meta["n_items"]
        checked[fname] = {
            "ok": ok,
            "sha256": actual_sha,
            "n_items": actual_rows,
        }
        if not ok:
            all_ok = False
    return {"all_ok": all_ok, "checked": checked}


@dataclass
class OnnEvalReceipt:
    pathway: str
    model_id: str
    oscillator_family: str
    arm_type: str
    seed: int
    schema: str = "onn.eval.receipt.v1"
    lean_gate_status: Dict[str, str] = field(
        default_factory=lambda: {"L1": "pending", "L2": "pending", "L3": "pending", "L4": "pending"}
    )
    datasets: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    axis1_dynamical_health: Dict[str, Any] = field(default_factory=dict)
    axis2_geometry: Dict[str, Any] = field(default_factory=dict)
    axis3_functional_lm: Dict[str, Any] = field(default_factory=dict)
    axis4_causality_and_recall: Dict[str, Any] = field(default_factory=dict)
    axis5_systems_ttr: Dict[str, Any] = field(default_factory=dict)
    known_bad_controls_rejected: str = "0/10"
    verdict: Verdict = "CAUTION"
    receipt_sha256: str = ""

    def finalize_and_write(self, out_path: pathlib.Path) -> str:
        payload = asdict(self)
        payload.pop("receipt_sha256", None)
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        digest = hashlib.sha256(canonical).hexdigest()
        self.receipt_sha256 = digest
        payload["receipt_sha256"] = digest
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return digest


def evaluate_pathway4_verdict(receipt: OnnEvalReceipt) -> Tuple[Verdict, List[str]]:
    """Apply explicit Go / Caution / Kill gates from pathway-4-online-coprocessor-memory.md."""
    reasons: List[str] = []
    if receipt.known_bad_controls_rejected != "10/10":
        reasons.append(f"known_bad_controls_rejected={receipt.known_bad_controls_rejected} != 10/10")
        return "KILL", reasons

    ax1 = receipt.axis1_dynamical_health
    ax3 = receipt.axis3_functional_lm
    ax4 = receipt.axis4_causality_and_recall

    if ax1.get("step10_dead_tensors", 1) > 0:
        reasons.append("step10_dead_tensors > 0")
        return "KILL", reasons
    if ax1.get("zero_loss_max_grad", 1.0) > 1e-8:
        reasons.append("zero_loss_max_grad > 1e-8")
        return "KILL", reasons
    if ax3.get("s3_dormant_max_logit_diff", 1.0) > 0.0:
        reasons.append("dormant zero-bypass violated")
        return "KILL", reasons

    iia = ax4.get("s7a_counterfactual_iia_pct", 0.0)
    rec = ax3.get("s4_post512_gap_recovery_pct", 0.0)
    if iia < 25.0 or rec < 10.0:
        reasons.append(f"low causality/recovery: iia={iia:.1f}%, recovery={rec:.1f}%")
        return "KILL", reasons
    if iia >= 50.0 and rec >= 35.0:
        return "PASS", ["all primary Pathway 4 gates cleared"]
    reasons.append(f"intermediate zone: iia={iia:.1f}%, recovery={rec:.1f}%")
    return "CAUTION", reasons
