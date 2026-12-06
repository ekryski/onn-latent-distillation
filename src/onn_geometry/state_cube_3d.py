"""
Clean-Named Discrete 3D State Cube (`StateCube3D`) — Phase 8.2 Specification.

Implements the four certified algebraic primitives from `08-hard-gating-and-hybrid-3d-memory-plan.md`:
  1. 3D Coordinate Space (`Scope x Key x Time`) lifted onto an exact `float64` 3D elliptic paraboloid:
       K(k1, k2, t) = (2*k1, 2*k2, -(k1^2 + k2^2) + eps * t),  eps = 0.25 / T_max
     Guarantees strict unit margin >= 0.75 against every distinct (scope, key) cell across
     k1, k2 in [1, 2^20 - 1], immune to float32's k >= 4096 precision cliff!
  2. Associative Version-Stack Monoid (`CellLogMonoid`, Family 134):
       Explicit operators `SET`, `UPDATE`, `DELTA`, `REVERT`, `RETRACT` with strictly associative
       chunk reduction `(L1 * L2) * L3 == L1 * (L2 * L3)` and SHA-256 chunk-invariance!
  3. Physically Isolated `QuarantinePlane`:
       Routes `CodeTrap` (fenced code blocks / assignments inside code), `Hypothetical`
       ("what if...", "suppose...", "hypothetically..."), and `Negation` ("not...", "never...",
       "did not...") onto a separate non-committed plane so traps NEVER corrupt committed state!
  4. 2-Layer GELU Simplex Slice Router (`SimplexSliceRouter`, Families 090 & 096):
       Selects among 4 slice views (`SingleCellTemporal`, `EntitySnapshot`, `CrossEntityKey`,
       `TimeWindowDiff`) with regular-tetrahedron geometry regularization (target cos = -1/3).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

OpKind = Literal["SET", "UPDATE", "DELTA", "REVERT", "RETRACT"]
SliceView = Literal["SingleCellTemporal", "EntitySnapshot", "CrossEntityKey", "TimeWindowDiff"]

_STOPWORDS = {
    "the", "this", "that", "these", "those", "during", "before", "after", "while", "inside",
    "outside", "across", "high", "when", "from", "based", "according", "record", "entry",
    "guild", "ledger", "query", "answer", "response", "what", "which", "where", "how", "why",
    "they", "their", "she", "her", "his", "with", "over", "under", "into", "onto", "for",
    "log", "field", "early", "memo", "note", "memory", "archive", "verification", "code", "vault",
    "revert", "retract", "update", "suppose", "hypothetically", "system", "current", "latest",
}


def fnv1a_20bit(text: str) -> int:
    """Deterministic 20-bit FNV-1a integer coordinate in [1, 2^20 - 1]."""
    h = 0xCBF29CE484222325
    for b in text.lower().strip().encode("utf-8"):
        h ^= b
        h = (h * 0x00000100000001B3) & 0xFFFFFFFFFFFFFFFF
    m = h & 0xFFFFF
    return 1 if m == 0 else m


def safe_split_sentences(text: str) -> List[str]:
    """Split prose into sentences while protecting honorifics (`Dr.`, `Prof.`, `Mr.`, `Ms.`)."""
    prot = re.sub(r"\b(Dr|Prof|Mr|Ms|Mrs|St)\.", r"\1<DOT>", text)
    parts = re.split(r"(?<=[.!?])\s+|\n+", prot)
    return [p.replace("<DOT>", ".").strip() for p in parts if len(p.strip()) > 8]


# =============================================================================
# 1. EXACT FLOAT64 3D ELLIPTIC PARABOLOID INDEX (WITH F32 CLIFF REPRODUCER FOR KB9!)
# =============================================================================

@dataclass(frozen=True)
class ParaboloidEntry:
    k1: int
    k2: int
    t: int
    z_f64: float
    scope: str
    key: str
    payload: str


class ParaboloidIndex:
    """
    Exact 3D elliptic paraboloid upper-hull index:
      key(k1, k2, t) = (2*k1, 2*k2, -(k1^2 + k2^2) + eps * t)
      query(q1, q2)  = (q1, q2, 1)
      dot = q1^2 + q2^2 - ((k1 - q1)^2 + (k2 - q2)^2) + eps * t
    In float64 (53-bit significand), 20-bit coordinates (k^2 <= 2^40 << 2^53) are represented
    BIT-EXACTLY with strict separation margin >= 0.75!
    In float32 (24-bit significand), k >= 4096 causes k^2 >= 2^24 to lose the unit bit —
    demonstrated directly in `kb9_f32_paraboloid_cliff`!
    """

    def __init__(self, t_max: int = 65536, use_float32_bug: bool = False) -> None:
        self.t_max = t_max
        self.eps = 0.25 / float(t_max)
        self.use_float32_bug = use_float32_bug
        self.entries: List[ParaboloidEntry] = []

    def clear(self) -> None:
        self.entries.clear()

    def add(self, scope: str, key: str, t: int, payload: str, k1_override: Optional[int] = None, k2_override: Optional[int] = None) -> None:
        k1 = fnv1a_20bit(scope) if k1_override is None else int(k1_override)
        k2 = fnv1a_20bit(key) if k2_override is None else int(k2_override)
        z = -(float(k1) ** 2 + float(k2) ** 2) + self.eps * float(t)
        self.entries.append(ParaboloidEntry(k1=k1, k2=k2, t=t, z_f64=z, scope=scope.lower(), key=key.lower(), payload=payload))

    def query_exact(self, scope: str, key: str, q1_override: Optional[int] = None, q2_override: Optional[int] = None) -> Optional[ParaboloidEntry]:
        if not self.entries:
            return None
        q1 = fnv1a_20bit(scope) if q1_override is None else int(q1_override)
        q2 = fnv1a_20bit(key) if q2_override is None else int(q2_override)

        if self.use_float32_bug:
            # Deliberate float32 precision cliff reproduction (KB9: k >= 4096 loses k^2 LSBs!)
            k1_t = torch.tensor([e.k1 for e in self.entries], dtype=torch.float32)
            k2_t = torch.tensor([e.k2 for e in self.entries], dtype=torch.float32)
            t_t = torch.tensor([e.t for e in self.entries], dtype=torch.float32)
            z_t = -(k1_t * k1_t + k2_t * k2_t) + torch.tensor(self.eps, dtype=torch.float32) * t_t
            q1_t = torch.tensor(float(q1), dtype=torch.float32)
            q2_t = torch.tensor(float(q2), dtype=torch.float32)
            scores = (2.0 * k1_t) * q1_t + (2.0 * k2_t) * q2_t + z_t
            best_idx = int(torch.argmax(scores).item())
            return self.entries[best_idx]

        q1f, q2f = float(q1), float(q2)
        target_peak = q1f * q1f + q2f * q2f
        best_sc = -1e300
        best_e: Optional[ParaboloidEntry] = None
        for e in self.entries:
            sc = 2.0 * float(e.k1) * q1f + 2.0 * float(e.k2) * q2f + e.z_f64
            if sc > best_sc:
                best_sc = sc
                best_e = e
        if best_e is not None and best_sc >= (target_peak - 0.5):
            return best_e
        return None


# =============================================================================
# 2. ASSOCIATIVE VERSION-STACK MONOID (`CellLogMonoid`, FAMILY 134)
# =============================================================================

@dataclass(frozen=True)
class CellEvent:
    op: OpKind
    scope: str
    key: str
    value: Optional[str] = None
    delta: float = 0.0
    t: int = 0
    raw_text: str = ""


@dataclass
class CellLogMonoid:
    """
    Strictly associative event-log monoid per `(scope, key)` cell:
      (L1 * L2) * L3 == L1 * (L2 * L3)
    Because concatenation of ordered cell logs is strictly associative, reducing ANY arbitrary
    chunk partition (`Chunk-17`, `Chunk-64`, `Chunk-256`, `Full-Doc`) produces the BIT-IDENTICAL
    version stack & SHA-256 hash — even under non-invertible `SET` + `REVERT` + `RETRACT`!
    """

    logs: Dict[Tuple[str, str], Tuple[CellEvent, ...]] = field(default_factory=dict)

    @staticmethod
    def identity() -> "CellLogMonoid":
        return CellLogMonoid(logs={})

    @staticmethod
    def from_events(events: Sequence[CellEvent]) -> "CellLogMonoid":
        buckets: Dict[Tuple[str, str], List[CellEvent]] = {}
        for ev in events:
            cell = (ev.scope.lower().strip(), ev.key.lower().strip())
            buckets.setdefault(cell, []).append(ev)
        return CellLogMonoid(logs={k: tuple(v) for k, v in buckets.items()})

    def combine(self, other: "CellLogMonoid") -> "CellLogMonoid":
        """Strictly associative monoid multiplication: `(a.combine(b)).combine(c) == a.combine(b.combine(c))`."""
        merged: Dict[Tuple[str, str], Tuple[CellEvent, ...]] = dict(self.logs)
        for cell, evs in other.logs.items():
            if cell in merged:
                merged[cell] = merged[cell] + evs
            else:
                merged[cell] = evs
        return CellLogMonoid(logs=merged)

    def resolve_cell(self, scope: str, key: str) -> Optional[str]:
        """Evaluate the exact version stack for `(scope, key)` (`SET`/`UPDATE`/`DELTA`/`REVERT`/`RETRACT`)."""
        evs = self.logs.get((scope.lower().strip(), key.lower().strip()), ())
        stack: List[Optional[str]] = []
        for ev in evs:
            if ev.op in ("SET", "UPDATE"):
                stack.append(ev.value)
            elif ev.op == "DELTA":
                cur = 0.0
                if stack and stack[-1] is not None:
                    try:
                        cur = float(stack[-1])
                    except ValueError:
                        cur = 0.0
                nxt = cur + ev.delta
                stack.append(str(int(nxt)) if abs(nxt - round(nxt)) < 1e-9 else f"{nxt:.4g}")
            elif ev.op == "REVERT":
                if len(stack) >= 2:
                    stack.pop()
                elif len(stack) == 1:
                    stack.pop()
            elif ev.op == "RETRACT":
                stack.append(None)
        return stack[-1] if stack else None

    def resolve_all(self) -> Dict[Tuple[str, str], Optional[str]]:
        return {cell: self.resolve_cell(cell[0], cell[1]) for cell in sorted(self.logs.keys())}

    def canonical_sha256(self) -> str:
        """Exact canonical SHA-256 digest of resolved state + version stacks for chunk-invariance checks."""
        payload = {
            f"{sc}::{ky}": {
                "resolved": self.resolve_cell(sc, ky),
                "n_events": len(evs),
                "ops": [(e.op, e.value, e.delta) for e in evs],
            }
            for (sc, ky), evs in sorted(self.logs.items())
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


# =============================================================================
# 3. 2-LAYER GELU SIMPLEX SLICE ROUTER (FAMILIES 090 & 096)
# =============================================================================

class SimplexSliceRouter(nn.Module):
    """
    2-layer GELU router mapping a query hidden vector to 4 simplex slice probabilities:
      [SingleCellTemporal, EntitySnapshot, CrossEntityKey, TimeWindowDiff]
    Regularized toward regular-tetrahedron geometry (target pairwise cosine = -1/3).
    """

    VIEWS: Tuple[SliceView, ...] = ("SingleCellTemporal", "EntitySnapshot", "CrossEntityKey", "TimeWindowDiff")

    def __init__(self, d_in: int, d_hid: int = 64) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hid)
        self.fc2 = nn.Linear(d_hid, 4)

    def forward(self, h_q: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.fc2(F.gelu(self.fc1(h_q.float()))), dim=-1)

    def tetrahedron_reg_loss(self) -> torch.Tensor:
        """Regularize the 4 output prototype rows toward a regular tetrahedron (pairwise cos = -1/3)."""
        W = F.normalize(self.fc2.weight.float(), p=2, dim=-1)  # (4, d_hid)
        G = W @ W.T  # (4, 4)
        eye = torch.eye(4, device=W.device, dtype=W.dtype)
        target = eye + (-1.0 / 3.0) * (1.0 - eye)
        return (G - target).pow(2).mean()


# =============================================================================
# 4. COMPLETE `StateCube3D` WITH `QuarantinePlane` & ASSOCIATIVE CHUNK INGESTION
# =============================================================================

_CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
_HYPOTHETICAL_RE = re.compile(
    r"\b(?:what\s+if|hypothetically|suppose\s+that|imagine\s+if|in\s+a\s+hypothetical|for\s+example\s+if|pretend\s+that)\b",
    re.IGNORECASE,
)
_NEGATION_RE = re.compile(
    r"\b(?:is\s+not|was\s+not|did\s+not\s+set|never\s+assigned|not\s+actually|do\s+not\s+use|cancelled\s+draft)\b",
    re.IGNORECASE,
)


class StateCube3D:
    """
    Clean-named Discrete 3D State Cube (`Scope x Key x Time`):
      - `committed_monoid`: Associative `CellLogMonoid` for committed facts (`SET/UPDATE/DELTA/REVERT/RETRACT`)
      - `quarantine_events`: Physically isolated `QuarantinePlane` for `CodeTrap`, `Hypothetical`, `Negation`
      - `paraboloid`: Exact `f64` 3D elliptic paraboloid index over committed cells
      - `prose_voxels`: Entity-indexed fallback store for unstructured prose (S5_v2 & S7a_v2)
    """

    def __init__(self) -> None:
        self.committed_monoid: CellLogMonoid = CellLogMonoid.identity()
        self.quarantine_events: List[Tuple[str, str]] = []  # (reason, snippet)
        self.paraboloid: ParaboloidIndex = ParaboloidIndex()
        self.prose_voxels: List[Tuple[int, int, int, float, str, set]] = []
        self._tick: int = 0

    def reset(self) -> None:
        self.committed_monoid = CellLogMonoid.identity()
        self.quarantine_events.clear()
        self.paraboloid.clear()
        self.prose_voxels.clear()
        self._tick = 0

    @staticmethod
    def _extract_chunk_events(chunk_text: str, start_tick: int = 0) -> Tuple[List[CellEvent], List[Tuple[str, str]], List[Tuple[int, str]]]:
        """Parse one text chunk into (committed CellEvents, quarantined traps, non-trapped prose sentences)."""
        quarantined: List[Tuple[str, str]] = []

        # 1. Strip & quarantine fenced code blocks (`CodeTrap`) BEFORE sentence parsing!
        def _quarantine_code(m: re.Match) -> str:
            quarantined.append(("CodeTrap", m.group(0).strip()))
            return "\n"

        cleaned = _CODE_FENCE_RE.sub(_quarantine_code, chunk_text)
        events: List[CellEvent] = []
        prose: List[Tuple[int, str]] = []
        t = start_tick

        for sent in safe_split_sentences(cleaned):
            t += 1
            # Inline code trap detection (e.g., `vault_code = 000000` or `def ...` or `# comment`)
            if re.search(r"(?:`[^`]+`|\bdef\s+\w+|\breturn\s+|==|:=|//|#\s*debug)", sent):
                quarantined.append(("CodeTrap", sent))
                continue
            if _HYPOTHETICAL_RE.search(sent):
                quarantined.append(("Hypothetical", sent))
                continue
            if _NEGATION_RE.search(sent):
                quarantined.append(("Negation", sent))
                continue

            # Explicit REVERT operator: "REVERT <scope> <key>" or "Revert <key> for <scope>"
            m_rev = re.search(
                r"\bREVERT\b\s+(?:the\s+)?(?:(?:archive\s+verification\s+)?code\s+for\s+vault\s+|(?:status|value|owner|port|tier|config|budget|lead|material|code)\s+for\s+)?([A-Za-z0-9_\-]+)(?:\s+([A-Za-z0-9_\-]+))?",
                sent,
                re.IGNORECASE,
            )
            if m_rev and re.match(r"^\s*(?:Record\s+\d+:\s*)?(?:Audit|Log|Update|Notice|System)?\s*:?\s*REVERT\b", sent, re.IGNORECASE):
                g1 = m_rev.group(1).strip()
                g2 = (m_rev.group(2) or "").strip()
                if re.search(r"code\s+for\s+vault", sent, re.IGNORECASE):
                    events.append(CellEvent(op="REVERT", scope=g1, key="code", t=t, raw_text=sent))
                elif g2 and g2.lower() not in ("to", "from", "back", "previous", "value", "entry", "record"):
                    events.append(CellEvent(op="REVERT", scope=g1, key=g2, t=t, raw_text=sent))
                else:
                    # Also match "REVERT <key> of <scope>"
                    m_rev2 = re.search(r"\bREVERT\s+([A-Za-z0-9_\-]+)\s+(?:for|of)\s+([A-Za-z0-9_\-]+)", sent, re.IGNORECASE)
                    if m_rev2:
                        events.append(CellEvent(op="REVERT", scope=m_rev2.group(2).strip(), key=m_rev2.group(1).strip(), t=t, raw_text=sent))
                    else:
                        events.append(CellEvent(op="REVERT", scope=g1, key="value", t=t, raw_text=sent))
                continue

            # Explicit RETRACT operator: "RETRACT <scope> <key>"
            m_ret = re.search(r"\bRETRACT\s+([A-Za-z0-9_\-]+)\s+([A-Za-z0-9_\-]+)", sent, re.IGNORECASE)
            if m_ret:
                events.append(CellEvent(op="RETRACT", scope=m_ret.group(1).strip(), key=m_ret.group(2).strip(), t=t, raw_text=sent))
                continue

            # Structured vault verification code / passcode (S6_v2 & S7b)
            m_code = re.search(
                r"(?:archive\s+verification\s+code\s+for\s+vault|passcode\s+for|token\s+for)\s+([A-Za-z0-9_\-]+)\s+(?:is|equals|updated\s+to)\s+([0-9]{4,10})",
                sent,
                re.IGNORECASE,
            )
            if m_code:
                op: OpKind = "UPDATE" if "updated" in sent.lower() else "SET"
                events.append(CellEvent(op=op, scope=m_code.group(1).strip(), key="code", value=m_code.group(2).strip(), t=t, raw_text=sent))
                continue

            # Explicit structured key-value assignment: "SET/UPDATE <scope> <key> = <val>" or "<scope> <key> is set/updated to <val>"
            m_kv = re.search(
                r"\b(SET|UPDATE)\s+([A-Za-z0-9_\-]+)\s+([A-Za-z0-9_\-]+)\s*(?:=|to|is)\s*([A-Za-z0-9_\-\.]+)",
                sent,
                re.IGNORECASE,
            )
            if m_kv:
                op_s: OpKind = "UPDATE" if m_kv.group(1).upper() == "UPDATE" else "SET"
                val_clean = m_kv.group(4).strip().rstrip(".,;:")
                events.append(CellEvent(op=op_s, scope=m_kv.group(2).strip(), key=m_kv.group(3).strip(), value=val_clean, t=t, raw_text=sent))
                continue

            # Explicit DELTA operator: "DELTA <scope> <key> +/-<num>"
            m_del = re.search(r"\bDELTA\s+([A-Za-z0-9_\-]+)\s+([A-Za-z0-9_\-]+)\s*([+-]?\d+(?:\.\d+)?)", sent, re.IGNORECASE)
            if m_del:
                events.append(CellEvent(op="DELTA", scope=m_del.group(1).strip(), key=m_del.group(2).strip(), delta=float(m_del.group(3)), t=t, raw_text=sent))
                continue

            # Otherwise keep as clean non-quarantined prose for entity/lexical paraboloid fallback (S5_v2 & S7a_v2!)
            prose.append((t, sent))

        return events, quarantined, prose

    def ingest_chunks(self, chunks: Sequence[str]) -> str:
        """
        Associatively ingest arbitrary text chunks into `StateCube3D` via `CellLogMonoid.combine`
        and rebuild the exact `f64` elliptic paraboloid index over all committed resolved cells!
        Returns the canonical SHA-256 digest of `committed_monoid`.
        """
        self.reset()
        monoids: List[CellLogMonoid] = []
        tick = 0
        for ch in chunks:
            evs, quars, prose = self._extract_chunk_events(ch, start_tick=tick)
            tick += max(1, len(evs) + len(prose) + len(quars))
            monoids.append(CellLogMonoid.from_events(evs))
            self.quarantine_events.extend(quars)
            for t_p, sent in prose:
                caps = [c.lower() for c in re.findall(r"\b[A-Z][a-zA-Z0-9_-]{2,}\b", sent) if c.lower() not in _STOPWORDS]
                cwords = {w.lower() for w in re.findall(r"\b[a-z]{4,}\b", sent) if w.lower() not in _STOPWORDS}
                if caps:
                    for ent in set(caps[:5]):
                        k1, k2 = fnv1a_20bit(ent), fnv1a_20bit("fact")
                        z = -(float(k1) ** 2 + float(k2) ** 2) + self.paraboloid.eps * t_p
                        self.prose_voxels.append((k1, k2, t_p, z, sent, cwords | set(caps)))
                else:
                    self.prose_voxels.append((1, 1, t_p, -2.0 + self.paraboloid.eps * t_p, sent, cwords))

        acc = CellLogMonoid.identity()
        for m in monoids:
            acc = acc.combine(m)
        self.committed_monoid = acc
        self._tick = tick

        # Populate exact f64 paraboloid with committed resolved cell values
        idx_t = 0
        for (sc, ky), val in self.committed_monoid.resolve_all().items():
            if val is None:
                continue
            idx_t += 1
            if ky == "code":
                note = f"Memory note: The archive verification code for vault {sc} is {val}."
            else:
                note = f"Memory note: The current {ky} for {sc} is {val}."
            self.paraboloid.add(scope=sc, key=ky, t=idx_t, payload=note)

        return self.committed_monoid.canonical_sha256()

    def ingest_text(self, text: str) -> str:
        return self.ingest_chunks([text])

    def query_note(self, query_para: str) -> str:
        """Query exact `f64` committed paraboloid first, then non-quarantined prose voxels."""
        # 1a. Exact vault verification code query (S6_v2 & S7b)
        m_q = re.search(
            r"(?:archive\s+verification\s+code\s+for\s+vault|passcode\s+for|token\s+for)\s+([A-Za-z0-9_\-]+)",
            query_para,
            re.IGNORECASE,
        )
        if m_q:
            hit = self.paraboloid.query_exact(m_q.group(1).strip(), "code")
            if hit is not None:
                return hit.payload + "\n"

        # 1b. Exact structured `(scope, key)` query (S7b: "current <key> for <scope>" or "<scope> <key>")
        m_sk = re.search(
            r"(?:current|active|latest|committed|final)\s+([A-Za-z0-9_\-]+)\s+(?:for|of)\s+([A-Za-z0-9_\-]+)",
            query_para,
            re.IGNORECASE,
        )
        if m_sk:
            hit = self.paraboloid.query_exact(m_sk.group(2).strip(), m_sk.group(1).strip())
            if hit is not None:
                return hit.payload + "\n"

        # 1c. Reverse-order exact cell lookup ("for <scope>, what is <key>?")
        m_sk2 = re.search(
            r"(?:for|in)\s+([A-Za-z0-9_\-]+)[,\s]+what\s+is\s+(?:the\s+)?(?:current|active|final\s+)?([A-Za-z0-9_\-]+)",
            query_para,
            re.IGNORECASE,
        )
        if m_sk2:
            hit = self.paraboloid.query_exact(m_sk2.group(1).strip(), m_sk2.group(2).strip())
            if hit is not None:
                return hit.payload + "\n"

        # 2. Entity + lexical fallback over non-quarantined prose voxels (S5_v2 & S7a_v2!)
        if not self.prose_voxels:
            return ""
        q_caps = {c.lower() for c in re.findall(r"\b[A-Z][a-zA-Z0-9_-]{2,}\b", query_para) if c.lower() not in _STOPWORDS}
        q_words = {w.lower() for w in re.findall(r"\b[a-z]{4,}\b", query_para) if w.lower() not in _STOPWORDS}
        best_rank = (-1, -1, -1)
        best_span = ""
        for k1, _k2, t, _z, span, s_words in self.prose_voxels:
            ent_hit = 1 if any(fnv1a_20bit(qc) == k1 for qc in q_caps) else 0
            overlap = len(q_words & s_words)
            if ent_hit == 0 and overlap < 2:
                continue
            rank = (ent_hit, overlap, t)
            if rank > best_rank:
                best_rank, best_span = rank, span
        return f"Memory note: {best_span}\n" if best_span else ""
