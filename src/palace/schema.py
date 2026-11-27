"""Formal epistemic data structures for the Mental Palace & Cold Lab Notebook.

Grounded in:
- Structured Cognitive Loop (arXiv:2510.05107): deterministic controller validation
- The Missing Knowledge Layer (arXiv:2604.11364): evidence-gated supersession vs episodic decay
- Graphiti/Zep (arXiv:2501.13956): bi-temporal validity metadata
- EvoSCM (arXiv:2609.01526): explicit causal claims with boundary conditions
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ClaimStatus(str, Enum):
    ACTIVE = "active"
    HYPOTHESIS = "hypothesis"
    CONTESTED = "contested"
    SUPERSEDED = "superseded"
    FALSIFIED = "falsified"


# Epistemic transition weight multipliers for Personalized PageRank (selective forgetting without erasure)
STATUS_PPR_WEIGHT: Dict[ClaimStatus, float] = {
    ClaimStatus.ACTIVE: 1.0,
    ClaimStatus.HYPOTHESIS: 0.55,
    ClaimStatus.CONTESTED: 0.35,
    ClaimStatus.SUPERSEDED: 0.02,
    ClaimStatus.FALSIFIED: 0.01,
}


@dataclass
class ColdChunk:
    """Immutable verbatim slice stored in the Cold Lab Notebook (Layer D)."""
    chunk_id: str
    doc_id: str
    section: str
    start_char: int
    end_char: int
    text: str
    sha256: str
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ColdChunk":
        return cls(**data)


@dataclass
class ColdDocument:
    """Metadata header for a raw document ingested into the Cold Lab Notebook."""
    doc_id: str
    title: str
    source: str
    published_year: Optional[int]
    sha256: str
    chunk_ids: List[str] = field(default_factory=list)
    ingested_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ColdDocument":
        return cls(**data)


@dataclass
class ConceptNode:
    """Abstract concept node inside the Hot Map (Mental Palace H)."""
    concept_id: str
    canonical_name: str
    aliases: List[str] = field(default_factory=list)
    summary: str = ""
    domain: str = "general"
    salience: float = 1.0
    access_count: int = 0
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConceptNode":
        return cls(**data)


@dataclass
class CausalClaim:
    """Directed causal/mechanistic edge with explicit boundary conditions & cold-store pointers.

    Key design rule: a claim CANNOT enter the Mental Palace without at least one
    verifiable pointer (`evidence_ptrs`) into the Cold Lab Notebook (SCL accountability).
    """
    claim_id: str
    cause_id: str
    relation: str  # e.g., "causes", "inhibits", "requires", "does_not_cause", "remodels"
    effect_id: str
    polarity: int = 1  # +1 positive/supporting, -1 negative/inhibiting, 0 neutral/absent
    mechanism: str = ""
    boundary_conditions: List[str] = field(default_factory=list)
    quantitative_note: str = ""
    status: ClaimStatus = ClaimStatus.ACTIVE
    confidence: float = 0.8
    evidence_ptrs: List[str] = field(default_factory=list)  # ColdChunk IDs
    source_docs: List[str] = field(default_factory=list)    # Provenance doc_ids (separate from boundary_conditions)
    superseded_by: Optional[str] = None
    valid_from: str = field(default_factory=utc_now_iso)
    invalid_at: Optional[str] = None
    support_count: int = 1

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CausalClaim":
        d = dict(data)
        d["status"] = ClaimStatus(d["status"])
        d.setdefault("source_docs", [])
        return cls(**d)


@dataclass
class BeliefRevisionEvent:
    """Immutable audit log entry for every supersession, merge, or conflict detection."""
    event_id: str
    event_type: str  # "supersede", "conflict_detected", "mdl_merge", "alias_merge", "falsify"
    affected_ids: List[str]
    reason: str
    evidence_ptrs: List[str] = field(default_factory=list)
    timestamp: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BeliefRevisionEvent":
        return cls(**data)


@dataclass(frozen=True)
class ContextBudgetProfile:
    """Adaptive context budget & cold-rendering profile for different model tiers."""
    name: str
    top_concepts: int
    top_claims: int
    lazy_read_chunks: int
    max_chars: int
    max_claims: int
    max_cold_chunks: int
    cold_render: str = "focused"  # "focused" | "tiered" | "verbatim"
    verbatim_top_k: int = 0
    compact_claims: bool = False
    hot_cap_ratio: float = 0.36


@dataclass
class PalaceQueryResult:
    """Structured retrieval package returned by the Mental Palace for the Orchestrator."""
    query: str
    seed_concepts: List[Dict[str, Any]]
    activated_concepts: List[Dict[str, Any]]
    active_claims: List[CausalClaim]
    historical_claims: List[CausalClaim]  # Superseded/falsified claims kept separate for audit
    lazy_cold_chunks: List[ColdChunk]     # Dereferenced verbatim excerpts when high precision needed
    epistemic_alerts: List[str]           # Contested claims, missing boundary conditions, uncertainty notes
