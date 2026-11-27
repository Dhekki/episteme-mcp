"""Mental Palace v2 (Layer H): Dual-Layer Epistemic PPR (HippoRAG 2), Hub Damping,
Epistemic Passage Gating, Strict Context Budget + Focused Cold Snippets,
SCL Deterministic Controller, and Sleep-Time Entity Resolution + MDL Consolidation.
"""
from __future__ import annotations

import json
import math
import os
import re
import uuid
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import numpy as np

from .cold_store import ColdStore, tokenize
from .schema import (
    STATUS_PPR_WEIGHT,
    BeliefRevisionEvent,
    CausalClaim,
    ClaimStatus,
    ColdChunk,
    ConceptNode,
    ContextBudgetProfile,
    PalaceQueryResult,
    utc_now_iso,
)

STOP_TOKENS = {
    "the", "of", "in", "on", "at", "to", "for", "by", "with", "and", "or", "a", "an",
    "from", "under", "during", "upon", "into", "as", "is", "are", "be", "via",
    "does", "do", "did", "what", "how", "when", "where", "why", "which", "who",
    "that", "this", "these", "those", "both", "same", "if", "vs", "would", "could",
    "should", "can", "it", "its", "they", "their", "them", "exact",
}


def _split_camel_and_clean(name: str) -> str:
    # Split CamelCase such as "GrowthInducedPressure" -> "Growth Induced Pressure"
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name.strip())
    # Strip trailing parenthetical acronyms when normalizing, e.g. "(GIP)"
    s = re.sub(r"\([^)]{1,12}\)", " ", s)
    return s


def normalize_concept_key(name: str) -> str:
    spaced = _split_camel_and_clean(name)
    clean = re.sub(r"[^a-zA-Z0-9\u0370-\u03ff]+", "_", spaced.lower()).strip("_")
    return clean or "unknown_concept"


def _concept_core_tokens(name: str) -> Set[str]:
    spaced = _split_camel_and_clean(name)
    toks = [t for t in tokenize(spaced) if t not in STOP_TOKENS and len(t) > 1]
    # Light plural normalization
    normed = {t[:-1] if len(t) > 4 and t.endswith("s") and not t.endswith("ss") else t for t in toks}
    return normed


QUANT_CUE_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:kpa|mpa|µm|um|nm|fold|h|min|mM|µM|ms|s|rps|rpm|qps|gb|mb|kb|tb)\b"
    r"|\b\d+(?:\.\d+)?\s*%"
    r"|Δ[a-z0-9]+"
    r"|\bv\d+(?:\.\d+)*\b"
    r"|\bhttp\s*\d{3}\b"
    r"|\b20\d\d-\d\d(?:-\d\d)?\b"
    r"|\b(?:deprecated|removed|replaced|supersede[ds]?)\b",
    re.IGNORECASE,
)


BUDGET_PROFILES: Dict[str, ContextBudgetProfile] = {
    "compact_3b": ContextBudgetProfile(
        name="compact_3b",
        top_concepts=6,
        top_claims=10,
        lazy_read_chunks=3,
        max_chars=8192,
        max_claims=8,
        max_cold_chunks=3,
        cold_render="focused",
        verbatim_top_k=0,
        compact_claims=False,
        hot_cap_ratio=0.36,
    ),
    "balanced_7b": ContextBudgetProfile(
        name="balanced_7b",
        top_concepts=6,
        top_claims=10,
        lazy_read_chunks=5,
        max_chars=12500,
        max_claims=6,
        max_cold_chunks=5,
        cold_render="tiered",
        verbatim_top_k=3,
        compact_claims=True,
        hot_cap_ratio=0.22,
    ),
    "full_cloud": ContextBudgetProfile(
        name="full_cloud",
        top_concepts=8,
        top_claims=14,
        lazy_read_chunks=6,
        max_chars=20000,
        max_claims=12,
        max_cold_chunks=6,
        cold_render="verbatim",
        verbatim_top_k=6,
        compact_claims=False,
        hot_cap_ratio=0.28,
    ),
}


def resolve_budget_profile(
    profile: Optional[Union[str, ContextBudgetProfile]] = None,
) -> ContextBudgetProfile:
    """Resolve a budget profile name or instance into a ContextBudgetProfile."""
    if profile is None:
        return BUDGET_PROFILES["compact_3b"]
    if isinstance(profile, ContextBudgetProfile):
        return profile
    if isinstance(profile, str):
        if profile not in BUDGET_PROFILES:
            valid = ", ".join(sorted(BUDGET_PROFILES.keys()))
            raise ValueError(f"Unknown budget profile '{profile}'. Valid profiles: {valid}")
        return BUDGET_PROFILES[profile]
    raise ValueError(f"Invalid budget profile type: {type(profile).__name__}")


def _normalize_conditions(conditions: List[str]) -> Tuple[str, ...]:
    return tuple(sorted({c.strip().lower() for c in conditions if c.strip()}))


def extract_focused_snippet(text: str, focus_tokens: Set[str], max_chars: int) -> str:
    """Extract the highest-signal contiguous word window around query/concept terms.

    Preserves verbatim wording and local mechanistic/quantitative context while
    strictly bounding snippet length to `max_chars`.
    """
    clean = re.sub(r"\s+", " ", text).strip()
    if max_chars <= 0:
        return ""
    if len(clean) <= max_chars:
        return clean
    if max_chars <= 16:
        return clean[:max_chars]

    words = clean.split(" ")
    w_scores: List[float] = []
    for i, w in enumerate(words):
        toks = set(tokenize(w))
        hits = toks & focus_tokens
        sc = sum(1.8 if (len(t) >= 6 or any(ch.isdigit() for ch in t)) else 1.0 for t in hits)
        if QUANT_CUE_RE.search(w) or (i + 1 < len(words) and QUANT_CUE_RE.search(f"{w} {words[i + 1]}")):
            sc += 0.35
        w_scores.append(sc)

    # Reserve 8 chars for optional "... " and " ..." markers
    budget = max(24, max_chars - 8)
    best_score = -1.0
    best_span = (0, len(words))
    cur_len = 0
    cur_score = 0.0
    left = 0

    for right, w in enumerate(words):
        cur_len += len(w) + (1 if right > left else 0)
        cur_score += w_scores[right]
        while cur_len > budget and left < right:
            cur_len -= len(words[left]) + 1
            cur_score -= w_scores[left]
            left += 1
        if cur_score > best_score:
            best_score = cur_score
            best_span = (left, right + 1)

    lo, hi = best_span
    prefix = "... " if lo > 0 else ""
    suffix = " ..." if hi < len(words) else ""
    out = prefix + " ".join(words[lo:hi]) + suffix
    if len(out) > max_chars:
        out = out[: max_chars - 3].rstrip() + "..."
    return out


class EpistemicControllerError(ValueError):
    """Raised when the deterministic SCL controller rejects an invalid memory mutation."""


class MentalPalace:
    """Hot abstractive map (H) coupled to an immutable Cold Lab Notebook (D)."""

    def __init__(self, cold_store: ColdStore) -> None:
        self.cold_store = cold_store
        self.concepts: Dict[str, ConceptNode] = {}
        self._alias_index: Dict[str, str] = {}
        self.claims: Dict[str, CausalClaim] = {}
        self.revision_log: List[BeliefRevisionEvent] = []

    # ------------------------------------------------------------------
    # Concept management (with CamelCase + acronym + alias normalization)
    # ------------------------------------------------------------------
    def get_or_create_concept(
        self,
        name: str,
        summary: str = "",
        domain: str = "general",
        aliases: Optional[List[str]] = None,
    ) -> ConceptNode:
        key = normalize_concept_key(name)
        if key in self._alias_index:
            node = self.concepts[self._alias_index[key]]
            if summary and not node.summary:
                node.summary = summary
                node.updated_at = utc_now_iso()
            if name.strip() and name.strip().lower() != node.canonical_name.lower():
                self._register_alias(node, name.strip())
            for a in aliases or []:
                self._register_alias(node, a)
            return node

        # Extract embedded acronym if present, e.g. "growth-induced pressure (GIP)" -> alias "GIP"
        auto_aliases = list(aliases or [])
        for acr in re.findall(r"\(([A-Za-z0-9\-]{2,10})\)", name):
            auto_aliases.append(acr)

        node = ConceptNode(
            concept_id=key,
            canonical_name=name.strip(),
            aliases=list({a.strip() for a in auto_aliases if a.strip()}),
            summary=summary.strip(),
            domain=domain,
        )
        self.concepts[node.concept_id] = node
        self._alias_index[key] = node.concept_id
        for a in node.aliases:
            self._alias_index[normalize_concept_key(a)] = node.concept_id
        return node

    def _register_alias(self, node: ConceptNode, alias: str) -> None:
        alias = alias.strip()
        if not alias:
            return
        norm = normalize_concept_key(alias)
        if norm != node.concept_id and alias not in node.aliases:
            node.aliases.append(alias)
        self._alias_index[norm] = node.concept_id

    # ------------------------------------------------------------------
    # Deterministic SCL Controller: validated claim insertion & conflict detection
    # ------------------------------------------------------------------
    def propose_claim(
        self,
        cause_name: str,
        relation: str,
        effect_name: str,
        evidence_ptrs: List[str],
        polarity: int = 1,
        mechanism: str = "",
        boundary_conditions: Optional[List[str]] = None,
        quantitative_note: str = "",
        status: ClaimStatus = ClaimStatus.ACTIVE,
        confidence: float = 0.8,
        domain: str = "general",
        strict_cold_verification: bool = True,
    ) -> Tuple[CausalClaim, List[str]]:
        warnings: List[str] = []
        if not evidence_ptrs:
            raise EpistemicControllerError(
                "SCL Gate rejected claim: at least one ColdStore pointer (`evidence_ptrs`) is required."
            )
        if strict_cold_verification:
            missing = [ptr for ptr in evidence_ptrs if not self.cold_store.has_chunk(ptr)]
            if missing:
                raise EpistemicControllerError(
                    f"SCL Gate rejected claim: unknown ColdStore chunk pointer(s): {missing}"
                )
        if polarity not in (-1, 0, 1):
            raise EpistemicControllerError(f"SCL Gate rejected claim: invalid polarity {polarity}")
        if not (0.0 <= confidence <= 1.0):
            raise EpistemicControllerError(f"SCL Gate rejected claim: confidence {confidence} out of [0, 1]")

        cause = self.get_or_create_concept(cause_name, domain=domain)
        effect = self.get_or_create_concept(effect_name, domain=domain)
        conds = [c.strip() for c in (boundary_conditions or []) if c.strip()]
        if not conds:
            warnings.append(
                f"Boundary condition missing for '{cause.canonical_name} -> {effect.canonical_name}'; "
                "flagged for epistemic follow-up."
            )

        claim_id = f"clm_{uuid.uuid4().hex[:10]}"
        dedup_ptrs = list(dict.fromkeys(evidence_ptrs))
        src_docs = list(
            dict.fromkeys(
                ch.doc_id
                for ptr in dedup_ptrs
                for ch in [self.cold_store.get_chunk(ptr)]
                if ch is not None
            )
        )
        new_claim = CausalClaim(
            claim_id=claim_id,
            cause_id=cause.concept_id,
            relation=relation.strip().lower(),
            effect_id=effect.concept_id,
            polarity=polarity,
            mechanism=mechanism.strip(),
            boundary_conditions=conds,
            quantitative_note=quantitative_note.strip(),
            status=status,
            confidence=confidence,
            evidence_ptrs=dedup_ptrs,
            source_docs=src_docs,
        )

        # Surprise / Conflict Detection (Titans + EvoSCM inspired)
        new_cond_set = set(_normalize_conditions(conds))
        for existing in self.claims.values():
            if existing.status not in (ClaimStatus.ACTIVE, ClaimStatus.HYPOTHESIS, ClaimStatus.CONTESTED):
                continue
            if existing.cause_id == new_claim.cause_id and existing.effect_id == new_claim.effect_id:
                if existing.polarity != new_claim.polarity:
                    ex_cond_set = set(_normalize_conditions(existing.boundary_conditions))
                    if (not new_cond_set and not ex_cond_set) or (new_cond_set == ex_cond_set):
                        existing.status = ClaimStatus.CONTESTED
                        new_claim.status = ClaimStatus.CONTESTED
                        msg = (
                            f"Epistemic conflict detected between {existing.claim_id} "
                            f"(polarity={existing.polarity}) and {new_claim.claim_id} "
                            f"(polarity={new_claim.polarity}) on {cause.canonical_name} -> {effect.canonical_name}."
                        )
                        warnings.append(msg)
                        self.revision_log.append(
                            BeliefRevisionEvent(
                                event_id=f"rev_{uuid.uuid4().hex[:8]}",
                                event_type="conflict_detected",
                                affected_ids=[existing.claim_id, new_claim.claim_id],
                                reason=msg,
                                evidence_ptrs=list(dict.fromkeys(existing.evidence_ptrs + new_claim.evidence_ptrs)),
                            )
                        )

        self.claims[claim_id] = new_claim
        return new_claim, warnings

    # ------------------------------------------------------------------
    # Evidence-gated belief revision (supersession / falsification)
    # ------------------------------------------------------------------
    def supersede_claim(
        self,
        old_claim_id: str,
        new_claim_id: str,
        reason: str,
    ) -> BeliefRevisionEvent:
        if old_claim_id not in self.claims or new_claim_id not in self.claims:
            raise EpistemicControllerError("Both old_claim_id and new_claim_id must exist.")
        old_c = self.claims[old_claim_id]
        new_c = self.claims[new_claim_id]
        old_c.status = ClaimStatus.SUPERSEDED
        old_c.superseded_by = new_claim_id
        old_c.invalid_at = utc_now_iso()
        if new_c.status == ClaimStatus.CONTESTED:
            new_c.status = ClaimStatus.ACTIVE

        evt = BeliefRevisionEvent(
            event_id=f"rev_{uuid.uuid4().hex[:8]}",
            event_type="supersede",
            affected_ids=[old_claim_id, new_claim_id],
            reason=reason,
            evidence_ptrs=list(new_c.evidence_ptrs),
        )
        self.revision_log.append(evt)
        return evt

    def falsify_claim(self, claim_id: str, reason: str, evidence_ptrs: List[str]) -> BeliefRevisionEvent:
        if claim_id not in self.claims:
            raise EpistemicControllerError(f"Unknown claim_id: {claim_id}")
        for ptr in evidence_ptrs:
            if not self.cold_store.has_chunk(ptr):
                raise EpistemicControllerError(f"Unknown evidence pointer: {ptr}")
        c = self.claims[claim_id]
        c.status = ClaimStatus.FALSIFIED
        c.invalid_at = utc_now_iso()
        evt = BeliefRevisionEvent(
            event_id=f"rev_{uuid.uuid4().hex[:8]}",
            event_type="falsify",
            affected_ids=[claim_id],
            reason=reason,
            evidence_ptrs=evidence_ptrs,
        )
        self.revision_log.append(evt)
        return evt

    # ------------------------------------------------------------------
    # Sleep-Time Consolidation: Entity Resolution + MDL Compression + Curiosity
    # ------------------------------------------------------------------
    def merge_concepts(self, source_id: str, target_id: str, reason: str = "synonym merge") -> BeliefRevisionEvent:
        if source_id not in self.concepts or target_id not in self.concepts:
            raise EpistemicControllerError("Both concepts must exist for merging.")
        if source_id == target_id:
            raise EpistemicControllerError("Cannot merge a concept into itself.")

        src = self.concepts[source_id]
        dst = self.concepts[target_id]
        self._register_alias(dst, src.canonical_name)
        for alias in src.aliases:
            self._register_alias(dst, alias)
        if src.summary and src.summary not in dst.summary:
            dst.summary = (dst.summary + " " + src.summary).strip()
        dst.salience = max(dst.salience, src.salience)
        dst.access_count += src.access_count
        dst.updated_at = utc_now_iso()

        for clm in self.claims.values():
            if clm.cause_id == source_id:
                clm.cause_id = target_id
            if clm.effect_id == source_id:
                clm.effect_id = target_id

        for k, v in list(self._alias_index.items()):
            if v == source_id:
                self._alias_index[k] = target_id
        del self.concepts[source_id]

        evt = BeliefRevisionEvent(
            event_id=f"rev_{uuid.uuid4().hex[:8]}",
            event_type="alias_merge",
            affected_ids=[source_id, target_id],
            reason=reason,
        )
        self.revision_log.append(evt)
        return evt

    def _auto_resolve_entities(self, jaccard_threshold: float = 0.66) -> int:
        """Merge lexically equivalent or CamelCase-fragmented concepts during Sleep."""
        # Compute degree so higher-degree canonical concepts absorb fragmented satellites
        deg: Counter = Counter()
        for clm in self.claims.values():
            deg[clm.cause_id] += 1
            deg[clm.effect_id] += 1

        ordered = sorted(self.concepts.keys(), key=lambda cid: (deg[cid], -len(cid)), reverse=True)
        token_cache = {cid: _concept_core_tokens(self.concepts[cid].canonical_name) for cid in ordered}
        merged = 0
        removed: Set[str] = set()

        for i, dst_id in enumerate(ordered):
            if dst_id in removed or dst_id not in self.concepts:
                continue
            dst_toks = token_cache[dst_id]
            if not dst_toks:
                continue
            dst_aliases_norm = {normalize_concept_key(a) for a in self.concepts[dst_id].aliases} | {dst_id}
            for src_id in ordered[i + 1 :]:
                if src_id in removed or src_id not in self.concepts:
                    continue
                src_toks = token_cache[src_id]
                if not src_toks:
                    continue
                src_aliases_norm = {normalize_concept_key(a) for a in self.concepts[src_id].aliases} | {src_id}

                # Criterion 1: Shared alias or normalized key
                shared_alias = bool(dst_aliases_norm & src_aliases_norm)
                # Criterion 2: High core-token Jaccard similarity (e.g. "growth induced pressure" vs "growth induced pressure increase")
                inter = len(dst_toks & src_toks)
                union = len(dst_toks | src_toks)
                jacc = inter / max(1, union)
                # Criterion 3: Exact concatenation match (e.g. "growthinducedpressure" vs "growth induced pressure")
                concat_match = "".join(sorted(dst_toks)) == "".join(sorted(src_toks))

                if shared_alias or concat_match or (inter >= 2 and jacc >= jaccard_threshold):
                    self.merge_concepts(
                        src_id,
                        dst_id,
                        reason=f"Sleep entity resolution (jacc={jacc:.2f}, shared_alias={shared_alias})",
                    )
                    removed.add(src_id)
                    merged += 1
        return merged

    def _claim_doc_info(self, clm: CausalClaim) -> Tuple[Set[str], Optional[int]]:
        """Return (doc_ids, max_published_year) for a claim's cold pointers."""
        doc_ids: Set[str] = set()
        years: List[int] = []
        for ptr in clm.evidence_ptrs:
            ch = self.cold_store.get_chunk(ptr)
            if ch:
                doc_ids.add(ch.doc_id)
                doc = self.cold_store.documents.get(ch.doc_id)
                if doc and doc.published_year is not None:
                    years.append(doc.published_year)
        return doc_ids, (max(years) if years else None)

    def _partition_contested_pair(
        self,
        c_a: CausalClaim,
        c_b: CausalClaim,
        conds_a: List[str],
        conds_b: List[str],
        reason: str,
    ) -> BeliefRevisionEvent:
        """Resolve an apparent cross-regime conflict by scoping each claim to its boundary conditions."""
        for cond in conds_a:
            c = cond.strip()
            if c and c not in c_a.boundary_conditions:
                c_a.boundary_conditions.append(c)
        for cond in conds_b:
            c = cond.strip()
            if c and c not in c_b.boundary_conditions:
                c_b.boundary_conditions.append(c)
        c_a.status = ClaimStatus.ACTIVE
        c_b.status = ClaimStatus.ACTIVE
        evt = BeliefRevisionEvent(
            event_id=f"rev_{uuid.uuid4().hex[:8]}",
            event_type="context_partition",
            affected_ids=[c_a.claim_id, c_b.claim_id],
            reason=reason,
            evidence_ptrs=list(dict.fromkeys(c_a.evidence_ptrs + c_b.evidence_ptrs)),
        )
        self.revision_log.append(evt)
        return evt

    def _resolve_contested_conflicts(self, llm: Optional[Any] = None) -> Dict[str, int]:
        """EvoSCM-style Sleep conflict revision: adjudicate CONTESTED pairs via evidence/boundary conditions.

        Handles three archetypes safely under the SCL controller:
        1. Same-chunk polarity extraction duplicates (identical pointers + high mechanism overlap) -> fold/supersede.
        2. Cross-document distinct experimental regimes -> partition boundary conditions & restore both to ACTIVE.
        3. Same-regime contradiction -> LLM adjudication over verbatim ColdChunks (when `llm` provided) or
           deterministic newer-evidence supersession when `published_year` strictly advances on identical conditions;
           otherwise keep CONTESTED for `curiosity_frontier`.
        """
        from .llm_client import CONFLICT_ADJUDICATION_SYSTEM_PROMPT, parse_json_object

        by_edge: Dict[Tuple[str, str], List[CausalClaim]] = defaultdict(list)
        for clm in self.claims.values():
            if clm.status == ClaimStatus.CONTESTED:
                by_edge[(clm.cause_id, clm.effect_id)].append(clm)

        superseded_cnt = 0
        partitioned_cnt = 0
        kept_cnt = 0
        handled: Set[str] = set()

        for (cause_id, effect_id), bucket in by_edge.items():
            pos = [c for c in bucket if c.polarity >= 0]
            neg = [c for c in bucket if c.polarity < 0]
            if not pos or not neg:
                continue

            for c_a in pos:
                if c_a.claim_id in handled or c_a.status != ClaimStatus.CONTESTED:
                    continue
                for c_b in neg:
                    if c_b.claim_id in handled or c_b.status != ClaimStatus.CONTESTED:
                        continue

                    docs_a, yr_a = self._claim_doc_info(c_a)
                    docs_b, yr_b = self._claim_doc_info(c_b)

                    # Archetype 1: Same-chunk duplicate polarity extraction artifact
                    if set(c_a.evidence_ptrs) == set(c_b.evidence_ptrs) and c_a.evidence_ptrs:
                        t_a = {t for t in tokenize(c_a.mechanism) if t not in STOP_TOKENS}
                        t_b = {t for t in tokenize(c_b.mechanism) if t not in STOP_TOKENS}
                        jacc = len(t_a & t_b) / max(1, len(t_a | t_b))
                        if jacc >= 0.55:
                            winner, loser = (c_a, c_b) if (c_a.confidence, len(c_a.mechanism)) >= (c_b.confidence, len(c_b.mechanism)) else (c_b, c_a)
                            self.supersede_claim(
                                loser.claim_id,
                                winner.claim_id,
                                reason=f"Sleep EvoSCM: resolved same-chunk polarity duplicate (mech_jacc={jacc:.2f}).",
                            )
                            handled.update([c_a.claim_id, c_b.claim_id])
                            superseded_cnt += 1
                            break

                    # Archetype 2/3 with optional LLM adjudication over verbatim ColdChunks
                    if llm is not None:
                        c_name = self.concepts[cause_id].canonical_name
                        e_name = self.concepts[effect_id].canonical_name
                        exc_a = " ".join(ch.text[:1200] for ch in self.cold_store.get_chunks(c_a.evidence_ptrs[:2]))
                        exc_b = " ".join(ch.text[:1200] for ch in self.cold_store.get_chunks(c_b.evidence_ptrs[:2]))
                        prompt = (
                            f"CONTESTED EDGE: {c_name} -> {e_name}\n\n"
                            f"CLAIM A ({c_a.claim_id}, docs={sorted(docs_a)}, year={yr_a}, pol={c_a.polarity:+d}, conf={c_a.confidence:.2f}):\n"
                            f"  relation={c_a.relation} | conditions={c_a.boundary_conditions} | quant={c_a.quantitative_note}\n"
                            f"  mechanism={c_a.mechanism}\n  EXCERPT A: {exc_a}\n\n"
                            f"CLAIM B ({c_b.claim_id}, docs={sorted(docs_b)}, year={yr_b}, pol={c_b.polarity:+d}, conf={c_b.confidence:.2f}):\n"
                            f"  relation={c_b.relation} | conditions={c_b.boundary_conditions} | quant={c_b.quantitative_note}\n"
                            f"  mechanism={c_b.mechanism}\n  EXCERPT B: {exc_b}"
                        )
                        try:
                            raw = llm.generate(CONFLICT_ADJUDICATION_SYSTEM_PROMPT, prompt, max_new_tokens=256, temperature=0.0)
                            verdict_obj = parse_json_object(raw)
                        except Exception:
                            verdict_obj = {}

                        verdict = str(verdict_obj.get("verdict", "")).strip().lower()
                        reason = str(verdict_obj.get("reason", "Sleep EvoSCM LLM adjudication.")).strip()
                        if verdict == "supersede_a":
                            self.supersede_claim(c_a.claim_id, c_b.claim_id, reason=f"Sleep EvoSCM: {reason}")
                            handled.update([c_a.claim_id, c_b.claim_id])
                            superseded_cnt += 1
                            break
                        if verdict == "supersede_b":
                            self.supersede_claim(c_b.claim_id, c_a.claim_id, reason=f"Sleep EvoSCM: {reason}")
                            handled.update([c_a.claim_id, c_b.claim_id])
                            superseded_cnt += 1
                            break
                        if verdict == "partition_conditions":
                            rc_a = list(verdict_obj.get("refined_conditions_a", []) or []) or [f"source:{d}" for d in sorted(docs_a)]
                            rc_b = list(verdict_obj.get("refined_conditions_b", []) or []) or [f"source:{d}" for d in sorted(docs_b)]
                            self._partition_contested_pair(c_a, c_b, rc_a, rc_b, reason=f"Sleep EvoSCM: {reason}")
                            handled.update([c_a.claim_id, c_b.claim_id])
                            partitioned_cnt += 1
                            break
                        kept_cnt += 1
                        continue

                    # Deterministic CPU-only EvoSCM resolution
                    if docs_a and docs_b and docs_a.isdisjoint(docs_b):
                        cond_a = set(_normalize_conditions(c_a.boundary_conditions))
                        cond_b = set(_normalize_conditions(c_b.boundary_conditions))
                        # Strictly newer publication contradicting older claim on identical explicit conditions -> supersede
                        if cond_a and cond_a == cond_b and yr_a is not None and yr_b is not None and yr_a != yr_b:
                            if yr_a > yr_b and c_a.confidence >= c_b.confidence:
                                self.supersede_claim(
                                    c_b.claim_id,
                                    c_a.claim_id,
                                    reason=f"Sleep EvoSCM: newer evidence ({yr_a} > {yr_b}) under matching boundary conditions.",
                                )
                                handled.update([c_a.claim_id, c_b.claim_id])
                                superseded_cnt += 1
                                break
                            if yr_b > yr_a and c_b.confidence >= c_a.confidence:
                                self.supersede_claim(
                                    c_a.claim_id,
                                    c_b.claim_id,
                                    reason=f"Sleep EvoSCM: newer evidence ({yr_b} > {yr_a}) under matching boundary conditions.",
                                )
                                handled.update([c_a.claim_id, c_b.claim_id])
                                superseded_cnt += 1
                                break
                        # Cross-document claims with unscoped/disjoint conditions -> partition by source regime
                        if not cond_a and not cond_b:
                            self._partition_contested_pair(
                                c_a,
                                c_b,
                                [f"source:{d}" for d in sorted(docs_a)],
                                [f"source:{d}" for d in sorted(docs_b)],
                                reason="Sleep EvoSCM: partitioned cross-document claims into distinct source regimes.",
                            )
                            handled.update([c_a.claim_id, c_b.claim_id])
                            partitioned_cnt += 1
                            break

                    kept_cnt += 1

        remaining = sum(1 for c in self.claims.values() if c.status == ClaimStatus.CONTESTED)
        return {
            "conflicts_superseded": superseded_cnt,
            "conflicts_partitioned": partitioned_cnt,
            "conflicts_resolved": superseded_cnt + partitioned_cnt,
            "conflicts_remaining": remaining,
        }

    @staticmethod
    def _extract_quant_by_unit(text: str) -> Dict[str, Set[float]]:
        """Extract normalized (unit_family -> {numeric values}) pairs for same-polarity conflict checks."""
        if not text:
            return {}
        unit_aliases = {
            "s": "s", "sec": "s", "secs": "s", "second": "s", "seconds": "s",
            "ms": "ms", "msec": "ms",
            "min": "min", "mins": "min", "minute": "min", "minutes": "min",
            "h": "h", "hr": "h", "hrs": "h", "hour": "h", "hours": "h",
            "d": "day", "day": "day", "days": "day",
            "rpm": "rpm", "rps": "rps", "qps": "qps",
            "kb": "kb", "mb": "mb", "gb": "gb", "tb": "tb",
            "kpa": "kpa", "mpa": "mpa", "nm": "nm", "um": "um", "µm": "um",
            "mm": "mm", "µm_conc": "um_conc", "fold": "fold", "%": "%", "percent": "%",
        }
        out: Dict[str, Set[float]] = defaultdict(set)
        pattern = re.compile(
            r"(?<![a-z0-9_])(\d+(?:\.\d+)?)\s*(%|percent|kpa|mpa|µm|um|nm|ms|msec|seconds?|secs?|s|minutes?|mins?|min|hours?|hrs?|h|days?|rpm|rps|qps|kb|mb|gb|tb|fold)(?![a-z0-9_])",
            re.IGNORECASE,
        )
        for num_s, unit_raw in pattern.findall(text):
            u_norm = unit_aliases.get(unit_raw.lower())
            if not u_norm:
                continue
            try:
                out[u_norm].add(float(num_s))
            except ValueError:
                continue
        return dict(out)

    def _resolve_same_polarity_supersessions(self, llm: Optional[Any] = None) -> Dict[str, int]:
        """EvoSCM Phase 2: detect same-polarity parameter replacements & cross-version doc supersessions.

        Tier 1 (deterministic, CPU-only):
          When two ACTIVE claims share the same `(cause_id, effect_id, polarity)` (or same
          `(cause_id, relation, polarity)` with identical explicit boundary conditions), come from
          disjoint documents with strictly advancing `published_year`, and state disjoint quantitative
          values in the same unit family (e.g., `3600 s` vs `300 s`, `600 rpm` vs `2400 rpm`),
          supersede the older claim with the newer claim.

        Tier 2 (LLM-adjudicated cross-document supersession when `llm` is provided):
          Selects candidate `(older_doc, newer_doc)` pairs (`year_new > year_old`) via corpus-IDF
          cosine similarity (domain-agnostic, zero hardcoded keywords), adjudicates over verbatim
          excerpts whether `newer_doc` supersedes `older_doc` vs `scoped_coexistence` vs
          `compatible_or_unrelated`, and gates ALL chunks of superseded docs (including uncited ones)
          so stale versions cannot leak through lazy cold reads.
        """
        from .llm_client import DOC_SUPERSESSION_ADJUDICATION_SYSTEM_PROMPT, parse_json_object

        same_pol_superseded = 0
        docs_superseded = 0

        # --- Tier 1: Deterministic claim-level quantitative replacement ---
        by_edge: Dict[Tuple[str, str, int], List[CausalClaim]] = defaultdict(list)
        by_cause_rel: Dict[Tuple[str, str, int, Tuple[str, ...]], List[CausalClaim]] = defaultdict(list)
        for clm in self.claims.values():
            if clm.status != ClaimStatus.ACTIVE:
                continue
            by_edge[(clm.cause_id, clm.effect_id, clm.polarity)].append(clm)
            norm_conds = _normalize_conditions(clm.boundary_conditions)
            if norm_conds:
                by_cause_rel[(clm.cause_id, clm.relation, clm.polarity, norm_conds)].append(clm)

        candidate_buckets: List[List[CausalClaim]] = [b for b in by_edge.values() if len(b) > 1]
        candidate_buckets.extend(b for b in by_cause_rel.values() if len(b) > 1)

        superseded_ids: Set[str] = set()
        for bucket in candidate_buckets:
            # Sort newest first so newer claims supersede older ones cleanly
            enriched = []
            for clm in bucket:
                if clm.status != ClaimStatus.ACTIVE or clm.claim_id in superseded_ids:
                    continue
                docs, yr = self._claim_doc_info(clm)
                if yr is None or not docs:
                    continue
                q_src = clm.quantitative_note or clm.mechanism
                q_map = self._extract_quant_by_unit(q_src)
                if not q_map:
                    continue
                enriched.append((yr, clm, docs, set(_normalize_conditions(clm.boundary_conditions)), q_map))
            if len(enriched) < 2:
                continue
            enriched.sort(key=lambda x: (x[0], x[1].confidence), reverse=True)
            for i in range(len(enriched)):
                yr_new, c_new, docs_new, cond_new, q_new = enriched[i]
                if c_new.claim_id in superseded_ids or c_new.status != ClaimStatus.ACTIVE:
                    continue
                for j in range(i + 1, len(enriched)):
                    yr_old, c_old, docs_old, cond_old, q_old = enriched[j]
                    if c_old.claim_id in superseded_ids or c_old.status != ClaimStatus.ACTIVE:
                        continue
                    if yr_new <= yr_old or not docs_new.isdisjoint(docs_old):
                        continue
                    if cond_new != cond_old:
                        continue
                    shared_units = set(q_new.keys()) & set(q_old.keys())
                    conflicting_units = [
                        u for u in sorted(shared_units) if q_old[u].isdisjoint(q_new[u])
                    ]
                    if conflicting_units:
                        u0 = conflicting_units[0]
                        self.supersede_claim(
                            c_old.claim_id,
                            c_new.claim_id,
                            reason=(
                                f"Sleep EvoSCM: same-polarity quantitative replacement "
                                f"({sorted(q_old[u0])} {u0} -> {sorted(q_new[u0])} {u0}; {yr_new} > {yr_old})."
                            ),
                        )
                        superseded_ids.add(c_old.claim_id)
                        same_pol_superseded += 1

        # --- Tier 2: LLM-adjudicated cross-document version/model supersession ---
        if llm is None:
            return {
                "same_polarity_superseded": same_pol_superseded,
                "docs_superseded": docs_superseded,
            }

        dated_docs = [
            d for d in self.cold_store.documents.values()
            if d.published_year is not None and d.chunk_ids
        ]
        distinct_years = {d.published_year for d in dated_docs}
        if len(distinct_years) < 2:
            return {
                "same_polarity_superseded": same_pol_superseded,
                "docs_superseded": docs_superseded,
            }

        # Corpus-IDF TF-IDF similarity over (title*3 + lead chunks) to pick topical cross-year pairs
        n_docs = len(dated_docs)
        doc_tf: Dict[str, Counter] = {}
        df: Counter = Counter()
        for d in dated_docs:
            lead_text = " ".join(
                self.cold_store.chunks[cid].text
                for cid in d.chunk_ids[:2]
                if cid in self.cold_store.chunks
            )
            txt = f"{d.title} {d.title} {d.title} {lead_text}"
            toks = [t for t in tokenize(txt) if len(t) >= 3 and t not in STOP_TOKENS and not t.isdigit()]
            c = Counter(toks)
            doc_tf[d.doc_id] = c
            for t in c:
                df[t] += 1

        vecs: Dict[str, Dict[str, float]] = {}
        norms: Dict[str, float] = {}
        for d in dated_docs:
            v = {
                t: (1.0 + math.log(tf)) * math.log((n_docs + 1.0) / (df[t] + 1.0))
                for t, tf in doc_tf[d.doc_id].items()
                if df[t] < n_docs
            }
            vecs[d.doc_id] = v
            norms[d.doc_id] = math.sqrt(sum(w * w for w in v.values())) or 1.0

        def _doc_active_claims(doc_id: str) -> List[CausalClaim]:
            out: List[CausalClaim] = []
            for clm in self.claims.values():
                if clm.status not in (ClaimStatus.ACTIVE, ClaimStatus.HYPOTHESIS):
                    continue
                d_ids, _ = self._claim_doc_info(clm)
                if d_ids == {doc_id}:
                    out.append(clm)
            out.sort(key=lambda c: c.confidence, reverse=True)
            return out

        def _doc_already_gated(doc_id: str) -> bool:
            if _doc_active_claims(doc_id):
                return False
            weights = self._passage_epistemic_weights()
            doc = self.cold_store.documents[doc_id]
            return all(weights.get(cid, 1.0) <= STATUS_PPR_WEIGHT[ClaimStatus.SUPERSEDED] + 1e-6 for cid in doc.chunk_ids)

        def _doc_excerpt(doc_id: str, max_chars: int = 1400) -> str:
            doc = self.cold_store.documents[doc_id]
            raw = " ".join(
                self.cold_store.chunks[cid].text
                for cid in doc.chunk_ids[:2]
                if cid in self.cold_store.chunks
            )
            return re.sub(r"\s+", " ", raw).strip()[:max_chars]

        def _format_claims_preview(clms: List[CausalClaim]) -> str:
            if not clms:
                return "  (none)"
            lines = []
            for clm in clms[:4]:
                c_name = self.concepts[clm.cause_id].canonical_name
                e_name = self.concepts[clm.effect_id].canonical_name
                q = f" [{clm.quantitative_note}]" if clm.quantitative_note else ""
                b = f" | conds={clm.boundary_conditions}" if clm.boundary_conditions else ""
                lines.append(f"  - {c_name} --{clm.relation}({clm.polarity:+d})--> {e_name}{q}{b}")
            return "\n".join(lines)

        title_toks: Dict[str, Set[str]] = {
            d.doc_id: {
                t for t in tokenize(d.title)
                if len(t) >= 3 and t not in STOP_TOKENS and not t.isdigit()
            }
            for d in dated_docs
        }

        # Evaluate older docs from oldest to newest against up to 3 top-matching newer docs
        for d_old in sorted(dated_docs, key=lambda d: (d.published_year or 0, d.doc_id)):
            if _doc_already_gated(d_old.doc_id):
                continue
            candidates: List[Tuple[float, int, Any]] = []
            vo = vecs[d_old.doc_id]
            no = norms[d_old.doc_id]
            t_old = title_toks[d_old.doc_id]
            for d_new in dated_docs:
                if (d_new.published_year or 0) <= (d_old.published_year or 0):
                    continue
                vn = vecs[d_new.doc_id]
                dot = sum(vo[t] * vn[t] for t in vo.keys() & vn.keys())
                cos = dot / (no * norms[d_new.doc_id])
                t_new = title_toks[d_new.doc_id]
                shared_t = len(t_old & t_new)
                t_jacc = shared_t / max(1, len(t_old | t_new))
                if cos >= 0.14 or (shared_t >= 2 and t_jacc >= 0.25):
                    score = max(cos, 0.5 * t_jacc)
                    candidates.append((score, d_new.published_year or 0, d_new))
            if not candidates:
                continue
            # Prefer highest topical cosine & newest year
            candidates.sort(key=lambda x: (round(x[0], 3), x[1]), reverse=True)

            old_claims = _doc_active_claims(d_old.doc_id)
            old_excerpt = _doc_excerpt(d_old.doc_id)
            for cos, _, d_new in candidates[:3]:
                if _doc_already_gated(d_old.doc_id):
                    break
                new_claims = _doc_active_claims(d_new.doc_id)
                new_excerpt = _doc_excerpt(d_new.doc_id)
                prompt = (
                    f"OLDER_DOC ({d_old.doc_id}, year={d_old.published_year}, title={d_old.title!r}):\n"
                    f"  EXCERPT: {old_excerpt}\n\n"
                    f"NEWER_DOC ({d_new.doc_id}, year={d_new.published_year}, title={d_new.title!r}):\n"
                    f"  EXCERPT: {new_excerpt}"
                )
                try:
                    raw = llm.generate(
                        DOC_SUPERSESSION_ADJUDICATION_SYSTEM_PROMPT,
                        prompt,
                        max_new_tokens=200,
                        temperature=0.0,
                    )
                    verdict_obj = parse_json_object(raw)
                except Exception:
                    verdict_obj = {}

                verdict = str(verdict_obj.get("verdict", "")).strip().lower()
                reason = str(verdict_obj.get("reason", f"{d_new.doc_id} supersedes {d_old.doc_id}")).strip()
                if verdict != "supersedes_older":
                    continue

                # Ensure a grounded representative active claim from d_new exists for lineage
                if new_claims:
                    rep_new = new_claims[0]
                else:
                    rep_new, _ = self.propose_claim(
                        cause_name=d_new.title,
                        relation="establishes",
                        effect_name="current_specification",
                        evidence_ptrs=list(d_new.chunk_ids[:1]),
                        polarity=1,
                        mechanism=reason,
                        confidence=0.9,
                    )

                for clm in old_claims:
                    if clm.status in (ClaimStatus.ACTIVE, ClaimStatus.HYPOTHESIS):
                        self.supersede_claim(
                            clm.claim_id,
                            rep_new.claim_id,
                            reason=f"Sleep EvoSCM (doc supersession {d_new.doc_id} > {d_old.doc_id}, cos={cos:.2f}): {reason}",
                        )
                        same_pol_superseded += 1

                # Gate any uncited chunks of d_old so obsolete cold passages cannot leak via raw BM25
                cited_ptrs = {ptr for clm in self.claims.values() for ptr in clm.evidence_ptrs}
                uncited_old = [cid for cid in d_old.chunk_ids if cid not in cited_ptrs]
                if uncited_old:
                    archival, _ = self.propose_claim(
                        cause_name=d_old.title,
                        relation="specified",
                        effect_name="superseded_specification",
                        evidence_ptrs=uncited_old,
                        polarity=1,
                        mechanism=f"Archival lineage for superseded document {d_old.doc_id}.",
                        status=ClaimStatus.ACTIVE,
                        confidence=0.5,
                    )
                    self.supersede_claim(
                        archival.claim_id,
                        rep_new.claim_id,
                        reason=f"Sleep EvoSCM (doc supersession {d_new.doc_id} > {d_old.doc_id}): gated uncited chunks.",
                    )

                docs_superseded += 1
                break

        return {
            "same_polarity_superseded": same_pol_superseded,
            "docs_superseded": docs_superseded,
        }

    def sleep_consolidate(self, llm: Optional[Any] = None) -> Dict[str, Any]:
        """Offline Sleep-Time Compute pass: Entity Resolution + EvoSCM Conflict Revision + MDL Folding + Curiosity."""
        concepts_before = len(self.concepts)
        entities_merged = self._auto_resolve_entities()
        concepts_after = len(self.concepts)

        # EvoSCM conflict revision pass (opposite-polarity contested pairs + same-polarity/cross-version supersession)
        conflict_report = self._resolve_contested_conflicts(llm=llm)
        same_pol_report = self._resolve_same_polarity_supersessions(llm=llm)

        active_before = sum(1 for c in self.claims.values() if c.status == ClaimStatus.ACTIVE)
        groups: Dict[Tuple[Any, ...], List[CausalClaim]] = defaultdict(list)

        for clm in self.claims.values():
            if clm.status != ClaimStatus.ACTIVE:
                continue
            sig = (
                clm.cause_id,
                clm.relation,
                clm.effect_id,
                clm.polarity,
                _normalize_conditions(clm.boundary_conditions),
            )
            groups[sig].append(clm)

        merged_claims = 0
        for _, bucket in groups.items():
            if len(bucket) <= 1:
                continue
            bucket.sort(key=lambda x: (x.confidence, len(x.mechanism)), reverse=True)
            primary = bucket[0]
            all_ptrs = list(primary.evidence_ptrs)
            fail_prob = 1.0 - primary.confidence
            affected = [primary.claim_id]

            for dup in bucket[1:]:
                for ptr in dup.evidence_ptrs:
                    if ptr not in all_ptrs:
                        all_ptrs.append(ptr)
                fail_prob *= (1.0 - dup.confidence)
                primary.support_count += dup.support_count
                if dup.quantitative_note and dup.quantitative_note not in primary.quantitative_note:
                    primary.quantitative_note = "; ".join(
                        filter(None, [primary.quantitative_note, dup.quantitative_note])
                    )
                if dup.mechanism and len(dup.mechanism) > len(primary.mechanism):
                    primary.mechanism = dup.mechanism
                dup.status = ClaimStatus.SUPERSEDED
                dup.superseded_by = primary.claim_id
                dup.invalid_at = utc_now_iso()
                affected.append(dup.claim_id)
                merged_claims += 1

            primary.evidence_ptrs = all_ptrs
            primary.confidence = min(0.99, round(1.0 - fail_prob, 4))
            self.revision_log.append(
                BeliefRevisionEvent(
                    event_id=f"rev_{uuid.uuid4().hex[:8]}",
                    event_type="mdl_merge",
                    affected_ids=affected,
                    reason=f"MDL sleep consolidation folded {len(bucket)} redundant claims into {primary.claim_id}.",
                    evidence_ptrs=all_ptrs,
                )
            )

        active_after = sum(1 for c in self.claims.values() if c.status == ClaimStatus.ACTIVE)
        compression_ratio = (
            (concepts_before - concepts_after) + (active_before - active_after)
        ) / max(1, concepts_before + active_before)
        return {
            "concepts_before": concepts_before,
            "concepts_after": concepts_after,
            "entities_merged": entities_merged,
            **conflict_report,
            **same_pol_report,
            "active_claims_before": active_before,
            "active_claims_after": active_after,
            "claims_folded": merged_claims,
            "mdl_compression_ratio": round(compression_ratio, 4),
            "curiosity_top_3": self.curiosity_frontier(top_k=3),
        }

    def extract_and_supersede_facts(
        self,
        llm: Any,
        *,
        query: Optional[str] = None,
        candidate_doc_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """EvoSCM Phase 3: sub-session atomic fact extraction & chronological supersession.

        Handles multi-topic documents/conversations where a newer session updates one atomic
        fact (e.g., 3 -> 4, 27:30 -> 25:50) without deprecating unrelated facts in the same
        earlier session.
        """
        empty_report: Dict[str, Any] = {
            "facts_extracted": 0,
            "facts_superseded": 0,
            "superseded_fact_details": [],
        }
        if llm is None:
            return empty_report

        from .llm_client import FACT_SUPERSESSION_SYSTEM_PROMPT, parse_json_object

        if candidate_doc_ids is not None:
            cand_docs = [
                self.cold_store.documents[did]
                for did in candidate_doc_ids
                if did in self.cold_store.documents
            ]
        else:
            cand_docs = list(self.cold_store.documents.values())

        cand_docs.sort(key=lambda d: (d.published_year is None, d.published_year or 0, d.doc_id))
        cand_docs = cand_docs[:12]
        dated_years = {d.published_year for d in cand_docs if d.published_year is not None}
        if len(cand_docs) < 2 or len(dated_years) < 2:
            return empty_report

        doc_map = {d.doc_id: d for d in cand_docs}
        excerpt_blocks: List[str] = []
        for idx, doc in enumerate(cand_docs):
            raw_parts = [
                self.cold_store.chunks[cid].text
                for cid in doc.chunk_ids
                if cid in self.cold_store.chunks
            ]
            excerpt = re.sub(r"\s+", " ", "\n".join(raw_parts)).strip()[:700]
            date_label = str(doc.published_year) if doc.published_year is not None else "unknown"
            excerpt_blocks.append(
                f"[{idx}] doc_id={doc.doc_id} | date={date_label} | title={doc.title}\n{excerpt}"
            )

        prompt_parts: List[str] = []
        if query and query.strip():
            prompt_parts.append(f"QUESTION: {query.strip()}")
        prompt_parts.append("EXCERPTS:\n" + "\n\n".join(excerpt_blocks))
        user_prompt = "\n\n".join(prompt_parts)

        try:
            raw = llm.generate(
                FACT_SUPERSESSION_SYSTEM_PROMPT,
                user_prompt,
                max_new_tokens=512,
                temperature=0.0,
            )
            parsed = parse_json_object(raw)
        except Exception:
            return empty_report

        raw_facts = parsed.get("facts", [])
        if not isinstance(raw_facts, list):
            return empty_report

        def _norm_val(val: str) -> str:
            return re.sub(r"\s+", " ", val.strip().lower())

        grouped: Dict[Tuple[str, str], List[Tuple[int, int, str, str, str, str]]] = defaultdict(list)
        facts_extracted = 0
        for order_idx, item in enumerate(raw_facts):
            if not isinstance(item, dict):
                continue
            did = str(item.get("doc_id", "")).strip()
            entity = str(item.get("entity", "")).strip()
            attribute = str(item.get("attribute", "")).strip()
            value = str(item.get("value", "")).strip()
            if not (did and entity and attribute and value):
                continue
            doc = doc_map.get(did)
            if doc is None or doc.published_year is None or not doc.chunk_ids:
                continue
            facts_extracted += 1
            key = (normalize_concept_key(entity), normalize_concept_key(attribute))
            grouped[key].append((int(doc.published_year), order_idx, did, entity, attribute, value))

        facts_superseded = 0
        superseded_details: List[Dict[str, str]] = []

        for (_, norm_attr), entries in grouped.items():
            if len(entries) < 2:
                continue
            entries.sort(key=lambda x: (x[0], x[1]))
            distinct_ts = {e[0] for e in entries}
            if len(distinct_ts) < 2:
                continue

            ts_new, _, new_did, new_entity, new_attr, new_value = entries[-1]
            norm_new = _norm_val(new_value)
            doc_new = doc_map[new_did]

            seen_old: Set[Tuple[str, str]] = set()
            earlier_diff: List[Tuple[int, str, str, str, str]] = []
            for ts_old, _, old_did, old_entity, old_attr, old_value in entries[:-1]:
                if ts_old >= ts_new:
                    continue
                norm_old = _norm_val(old_value)
                if norm_old == norm_new:
                    continue
                dedup_k = (old_did, norm_old)
                if dedup_k in seen_old:
                    continue
                seen_old.add(dedup_k)
                earlier_diff.append((ts_old, old_did, old_entity, old_attr, old_value))

            if not earlier_diff:
                continue

            try:
                new_claim, _ = self.propose_claim(
                    cause_name=new_entity,
                    relation=norm_attr,
                    effect_name=new_value,
                    evidence_ptrs=doc_new.chunk_ids[:1],
                    polarity=1,
                    mechanism=f"Latest observed fact for {new_entity}.{new_attr} ({ts_new}).",
                    quantitative_note=new_value,
                    status=ClaimStatus.ACTIVE,
                    confidence=0.95,
                )
            except EpistemicControllerError:
                continue

            for ts_old, old_did, old_entity, old_attr, old_value in earlier_diff:
                doc_old = doc_map[old_did]
                try:
                    old_claim, _ = self.propose_claim(
                        cause_name=old_entity,
                        relation=norm_attr,
                        effect_name=old_value,
                        evidence_ptrs=doc_old.chunk_ids[:1],
                        polarity=1,
                        mechanism=f"Earlier value for {old_entity}.{old_attr} ({ts_old}) before update.",
                        quantitative_note=old_value,
                        status=ClaimStatus.ACTIVE,
                        confidence=0.85,
                    )
                    self.supersede_claim(
                        old_claim.claim_id,
                        new_claim.claim_id,
                        reason=f"EvoSCM Phase 3: sub-session fact update ({old_value} -> {new_value})",
                    )
                    facts_superseded += 1
                    superseded_details.append(
                        {
                            "entity": new_entity,
                            "attribute": norm_attr,
                            "old_value": old_value,
                            "new_value": new_value,
                            "old_doc_id": old_did,
                            "new_doc_id": new_did,
                        }
                    )
                except EpistemicControllerError:
                    continue

        return {
            "facts_extracted": facts_extracted,
            "facts_superseded": facts_superseded,
            "superseded_fact_details": superseded_details,
        }

    def curiosity_frontier(self, top_k: int = 5) -> List[Dict[str, Any]]:
        scores: List[Dict[str, Any]] = []
        for cid, node in self.concepts.items():
            incident = [c for c in self.claims.values() if c.cause_id == cid or c.effect_id == cid]
            if not incident:
                uncertainty = 0.8
                reasons = ["isolated_concept"]
            else:
                contested = sum(1 for c in incident if c.status == ClaimStatus.CONTESTED)
                hypotheses = sum(1 for c in incident if c.status == ClaimStatus.HYPOTHESIS)
                missing_bc = sum(
                    1 for c in incident if c.status == ClaimStatus.ACTIVE and not c.boundary_conditions
                )
                avg_unc = sum(1.0 - c.confidence for c in incident) / len(incident)
                uncertainty = 1.5 * contested + 0.8 * hypotheses + 0.4 * missing_bc + avg_unc
                reasons = []
                if contested:
                    reasons.append(f"{contested}_contested")
                if hypotheses:
                    reasons.append(f"{hypotheses}_hypothesis")
                if missing_bc:
                    reasons.append(f"{missing_bc}_missing_boundary_condition")
                if not reasons:
                    reasons.append("low_uncertainty_verified")

            scores.append(
                {
                    "concept_id": cid,
                    "canonical_name": node.canonical_name,
                    "uncertainty_score": round(uncertainty, 4),
                    "reasons": reasons,
                }
            )
        scores.sort(key=lambda x: x["uncertainty_score"], reverse=True)
        return scores[:top_k]

    # ------------------------------------------------------------------
    # Dual-Layer Epistemic Personalized PageRank (HippoRAG 2 + Doc-IDF Bridge Damping)
    # ------------------------------------------------------------------
    def _concept_degrees(self) -> Counter:
        deg: Counter = Counter()
        for clm in self.claims.values():
            if clm.status in (ClaimStatus.ACTIVE, ClaimStatus.HYPOTHESIS, ClaimStatus.CONTESTED):
                deg[clm.cause_id] += 1
                deg[clm.effect_id] += 1
        return deg

    def _concept_doc_idf(self) -> Dict[str, float]:
        """Compute normalized Document-IDF specificity per concept in (0, 1].

        Generic multi-document bridge hubs (high df_doc across many papers) are damped,
        while domain-specific bridges (df_doc = 1..2) retain full weight so legitimate
        cross-paper hops stay alive without generic-hub bleed.
        When N_docs <= 1, every concept gets weight 1.0.
        """
        n_docs = max(1, len(self.cold_store.documents))
        if n_docs <= 1:
            return {cid: 1.0 for cid in self.concepts}

        c_docs: Dict[str, Set[str]] = defaultdict(set)
        for clm in self.claims.values():
            if clm.status not in (ClaimStatus.ACTIVE, ClaimStatus.HYPOTHESIS, ClaimStatus.CONTESTED):
                continue
            docs = clm.source_docs
            if not docs:
                docs = [
                    ch.doc_id
                    for ptr in clm.evidence_ptrs
                    for ch in [self.cold_store.get_chunk(ptr)]
                    if ch is not None
                ]
            for d in docs:
                c_docs[clm.cause_id].add(d)
                c_docs[clm.effect_id].add(d)

        max_idf = math.log(1.0 + (n_docs + 1.0) / 2.0)
        out: Dict[str, float] = {}
        for cid in self.concepts:
            df_doc = max(1, len(c_docs.get(cid, set())))
            raw_idf = math.log(1.0 + (n_docs + 1.0) / (df_doc + 1.0))
            out[cid] = min(1.0, raw_idf / max(1e-9, max_idf))
        return out

    def _seed_concepts_for_query(self, query: str, top_n: int = 8) -> List[Tuple[str, float]]:
        # Skip 1-char standalone tokens (prevents "3" in "Phase 3" matching "CORM-3")
        q_tokens = [t for t in tokenize(query) if t not in STOP_TOKENS and len(t) >= 2]
        if not q_tokens or not self.concepts:
            return []
        q_set = set(q_tokens)
        deg = self._concept_degrees()
        doc_idf = self._concept_doc_idf()

        concept_text: Dict[str, Counter] = {}
        df: Counter = Counter()
        for cid, node in self.concepts.items():
            parts = [node.canonical_name, node.summary, *node.aliases]
            for clm in self.claims.values():
                if clm.status in (ClaimStatus.ACTIVE, ClaimStatus.HYPOTHESIS, ClaimStatus.CONTESTED):
                    if clm.cause_id == cid or clm.effect_id == cid:
                        parts.append(clm.mechanism)
                        parts.extend(c for c in clm.boundary_conditions if not c.startswith("source:"))
                        parts.append(clm.quantitative_note)
            bag = Counter(tokenize(" ".join(parts)))
            concept_text[cid] = bag
            for tok in bag:
                df[tok] += 1

        n_nodes = len(self.concepts)
        n_chunks = len(self.cold_store.chunks)
        scored: List[Tuple[str, float]] = []
        for cid, node in self.concepts.items():
            bag = concept_text[cid]
            name_tokens = {t for t in tokenize(" ".join([node.canonical_name, *node.aliases])) if t not in STOP_TOKENS and len(t) >= 2}
            score = 0.0
            for qt in q_set:
                if qt in bag:
                    node_idf = math.log(1.0 + (n_nodes + 1.0) / (df[qt] + 0.5))
                    # Blend with ColdStore corpus IDF when available so multi-doc generic terms get properly damped
                    if n_chunks > 0:
                        c_df = self.cold_store._doc_freq.get(qt, 0)
                        corpus_idf = math.log(1.0 + (n_chunks + 1.0) / (c_df + 0.5))
                        idf = 0.5 * node_idf + 0.5 * corpus_idf
                    else:
                        idf = node_idf
                    boost = 2.2 if qt in name_tokens else 1.0
                    score += boost * idf * (1.0 + math.log(bag[qt]))
            if score > 0.0:
                # Hub Damping + Document-IDF Bridge Damping + mild length normalization for bloated extracted names
                hub_damp = 1.0 / math.log(2.0 + deg[cid])
                len_norm = 1.0 / (1.0 + 0.12 * max(0, len(name_tokens) - 3))
                d_idf = doc_idf.get(cid, 1.0) ** 1.5
                scored.append((cid, score * hub_damp * len_norm * d_idf))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_n]

    def _claim_lexical_match(self, q_tokens: Set[str], clm: CausalClaim) -> float:
        c_name = self.concepts[clm.cause_id].canonical_name
        e_name = self.concepts[clm.effect_id].canonical_name
        clean_conds = [c for c in clm.boundary_conditions if not c.startswith("source:")]
        bag = set(
            tokenize(
                " ".join([c_name, clm.relation, e_name, clm.mechanism, clm.quantitative_note, *clean_conds])
            )
        )
        if not q_tokens:
            return 0.0
        overlap = len(q_tokens & bag)
        return overlap / math.sqrt(len(q_tokens) * max(1, len(bag)))

    def _passage_epistemic_weights(self) -> Dict[str, float]:
        """Compute max epistemic status weight per cited ColdChunk.

        Chunks cited ONLY by superseded/falsified claims receive ~0.01-0.02 weight so
        obsolete beliefs cannot sneak into lazy cold reads via raw BM25, while uncited
        (novel/unextracted) chunks default to 1.0.
        """
        weights: Dict[str, float] = {}
        for clm in self.claims.values():
            w = STATUS_PPR_WEIGHT[clm.status]
            for ptr in clm.evidence_ptrs:
                prev = weights.get(ptr)
                if prev is None or w > prev:
                    weights[ptr] = w
        return weights

    def query(
        self,
        query: str,
        top_concepts: Optional[int] = None,
        top_claims: Optional[int] = None,
        damping: float = 0.65,
        include_historical: bool = True,
        lazy_read_chunks: Optional[int] = None,
        use_epistemic_weights: bool = True,
        use_dual_passage_graph: bool = True,
        budget_profile: Optional[Union[str, ContextBudgetProfile]] = None,
    ) -> PalaceQueryResult:
        """Navigate the Mental Palace using Dual-Layer Epistemic PPR (HippoRAG 2) + Doc-IDF Bridge Damping.

        - `use_epistemic_weights=True`: superseded/falsified edges AND superseded-only cold passages
          receive ~0.01-0.02 weight (selective forgetting without erasing audit history).
        - `use_dual_passage_graph=True`: HippoRAG 2 dual-node graph where ColdStore BM25 passage seeds and
          Hot Map concept seeds mutually reinforce each other via Personalized PageRank, with Document-IDF
          damping on cross-document hub concepts and passage retention so unextracted BM25 hits are never
          penalized as dangling nodes.
        """
        prof = resolve_budget_profile(budget_profile)
        top_concepts = prof.top_concepts if top_concepts is None else top_concepts
        top_claims = prof.top_claims if top_claims is None else top_claims
        lazy_read_chunks = prof.lazy_read_chunks if lazy_read_chunks is None else lazy_read_chunks

        q_tokens = {t for t in tokenize(query) if t not in STOP_TOKENS and len(t) >= 2}
        concept_seeds = self._seed_concepts_for_query(query, top_n=max(6, top_concepts + 2))
        passage_epist = self._passage_epistemic_weights() if use_epistemic_weights else {}

        raw_passage_seeds = (
            self.cold_store.search_hybrid(query, top_k=max(8, lazy_read_chunks + 4))
            if use_dual_passage_graph
            else []
        )
        passage_seeds: List[Tuple[ColdChunk, float]] = []
        for ch, sc in raw_passage_seeds:
            ep_w = passage_epist.get(ch.chunk_id, 1.0)
            adj_sc = sc * ep_w
            if adj_sc > 0.0:
                passage_seeds.append((ch, adj_sc))

        concept_ids = list(self.concepts.keys())
        # Include all chunks referenced by claims + any lexical/hybrid passage seeds
        passage_id_set: Set[str] = {ch.chunk_id for ch, _ in passage_seeds}
        if use_dual_passage_graph:
            for clm in self.claims.values():
                for ptr in clm.evidence_ptrs:
                    if self.cold_store.has_chunk(ptr):
                        passage_id_set.add(ptr)
        passage_ids = sorted(passage_id_set) if use_dual_passage_graph else []

        n_c = len(concept_ids)
        n_p = len(passage_ids)
        n_total = n_c + n_p

        if n_total == 0 or (not concept_seeds and not passage_seeds):
            fallback_hits = self.cold_store.search_hybrid(query, top_k=lazy_read_chunks)
            return PalaceQueryResult(
                query=query,
                seed_concepts=[],
                activated_concepts=[],
                active_claims=[],
                historical_claims=[],
                lazy_cold_chunks=[c for c, _ in fallback_hits],
                epistemic_alerts=["No concepts matched in Mental Palace; fell back to ColdStore retrieval."],
            )

        c_to_idx = {cid: i for i, cid in enumerate(concept_ids)}
        p_to_idx = {pid: n_c + i for i, pid in enumerate(passage_ids)}

        # Build dual personalization vector v0 (multi-doc favors corpus-IDF-grounded passage seeds slightly more)
        v0 = np.zeros(n_total, dtype=np.float64)
        n_docs = max(1, len(self.cold_store.documents))
        if concept_seeds and passage_seeds:
            c_weight = 0.40 if n_docs > 1 else 0.55
        elif concept_seeds:
            c_weight = 1.0
        else:
            c_weight = 0.0
        p_weight = 1.0 - c_weight

        if concept_seeds and c_weight > 0:
            s_sum = sum(s for _, s in concept_seeds)
            for cid, sc in concept_seeds:
                v0[c_to_idx[cid]] += c_weight * (sc / s_sum)
        p_seed_norm: Dict[str, float] = {}
        if passage_seeds and p_weight > 0:
            p_sum = sum(s for _, s in passage_seeds)
            for ch, sc in passage_seeds:
                norm_sc = sc / p_sum
                p_seed_norm[ch.chunk_id] = norm_sc
                v0[p_to_idx[ch.chunk_id]] += p_weight * norm_sc

        # Build transition matrix over dual graph:
        #   Concept <-> Concept via CausalClaims (weighted by epistemic status, confidence, hub & Doc-IDF damping)
        #   Concept <-> Passage via evidence_ptrs (weighted by epistemic status & Doc-IDF bridge specificity)
        deg = self._concept_degrees()
        doc_idf = self._concept_doc_idf()
        adj = np.zeros((n_total, n_total), dtype=np.float64)
        for clm in self.claims.values():
            if clm.cause_id not in c_to_idx or clm.effect_id not in c_to_idx:
                continue
            i, j = c_to_idx[clm.cause_id], c_to_idx[clm.effect_id]
            w_status = STATUS_PPR_WEIGHT[clm.status] if use_epistemic_weights else 1.0
            w = max(1e-4, w_status * max(0.1, clm.confidence))
            # Damp edges incident to high-degree generic hubs AND multi-doc generic bridges
            hub_scale = 1.0 / math.sqrt(max(1, deg[clm.cause_id] * deg[clm.effect_id]) ** 0.35)
            bridge_scale = math.sqrt(doc_idf.get(clm.cause_id, 1.0) * doc_idf.get(clm.effect_id, 1.0))
            adj[i, j] += w * hub_scale * bridge_scale
            adj[j, i] += 0.65 * w * hub_scale * bridge_scale

            if use_dual_passage_graph:
                for ptr in clm.evidence_ptrs:
                    if ptr in p_to_idx:
                        p_idx = p_to_idx[ptr]
                        p_w = 0.6 * w
                        adj[i, p_idx] += (p_w * doc_idf.get(clm.cause_id, 1.0)) / math.log(2.0 + deg[clm.cause_id])
                        adj[j, p_idx] += (p_w * doc_idf.get(clm.effect_id, 1.0)) / math.log(2.0 + deg[clm.effect_id])
                        adj[p_idx, i] += p_w * doc_idf.get(clm.cause_id, 1.0)
                        adj[p_idx, j] += p_w * doc_idf.get(clm.effect_id, 1.0)

        # Passage retention self-loop for BM25 passage seeds so unextracted high-signal chunks
        # are not penalized as dangling nodes when the small LLM skipped extracting them.
        for pid, norm_sc in p_seed_norm.items():
            p_idx = p_to_idx[pid]
            adj[p_idx, p_idx] += max(0.35, 1.2 * norm_sc)

        row_sums = adj.sum(axis=1)
        P = np.zeros_like(adj)
        for i in range(n_total):
            if row_sums[i] > 0:
                P[i, :] = adj[i, :] / row_sums[i]
            else:
                P[i, :] = v0

        # Power iteration for Dual Personalized PageRank
        r = v0.copy()
        for _ in range(50):
            r_next = (1.0 - damping) * v0 + damping * (P.T @ r)
            if np.abs(r_next - r).sum() < 1e-6:
                r = r_next
                break
            r = r_next

        # Extract top concepts
        c_scores = r[:n_c]
        ranked_c = np.argsort(-c_scores)[:top_concepts] if n_c > 0 else []
        activated = []
        node_score: Dict[str, float] = {}
        for idx in ranked_c:
            cid = concept_ids[int(idx)]
            sc = float(c_scores[int(idx)])
            if sc <= 0:
                continue
            node = self.concepts[cid]
            node.access_count += 1
            node_score[cid] = sc
            activated.append(
                {
                    "concept_id": cid,
                    "canonical_name": node.canonical_name,
                    "ppr_score": round(sc, 5),
                    "summary": node.summary,
                }
            )

        # Query-aware claim ranking: combines Dual PPR activation + claim lexical specificity + passage support
        p_score_map = {passage_ids[i]: float(r[n_c + i]) for i in range(n_p)}
        # Document-level passage relevance prior (soft coherence across multi-doc corpora without hard-locking to 1 doc)
        doc_pass_mass: Dict[str, float] = defaultdict(float)
        if use_dual_passage_graph and n_docs > 1:
            for pid, psc in p_score_map.items():
                ch = self.cold_store.get_chunk(pid)
                if ch:
                    doc_pass_mass[ch.doc_id] += psc
        max_doc_mass = max(doc_pass_mass.values(), default=0.0)

        active_scored: List[Tuple[float, CausalClaim]] = []
        hist_scored: List[Tuple[float, CausalClaim]] = []
        for clm in self.claims.values():
            s_cause = node_score.get(clm.cause_id, float(c_scores[c_to_idx[clm.cause_id]]) if clm.cause_id in c_to_idx else 0.0)
            s_eff = node_score.get(clm.effect_id, float(c_scores[c_to_idx[clm.effect_id]]) if clm.effect_id in c_to_idx else 0.0)
            s_pass = max((p_score_map.get(ptr, 0.0) for ptr in clm.evidence_ptrs), default=0.0)
            lex = self._claim_lexical_match(q_tokens, clm)
            base_rel = (0.40 * (s_cause + s_eff) + 0.60 * s_pass) * (1.0 + 3.0 * lex) * (0.5 + 0.5 * clm.confidence)
            if use_dual_passage_graph and n_docs > 1 and max_doc_mass > 0.0:
                clm_docs = clm.source_docs or [
                    ch.doc_id for ptr in clm.evidence_ptrs for ch in [self.cold_store.get_chunk(ptr)] if ch is not None
                ]
                clm_doc_coh = max((doc_pass_mass.get(d, 0.0) / max_doc_mass for d in clm_docs), default=0.0)
                base_rel *= (0.35 + 0.65 * clm_doc_coh)
            if base_rel <= 0.0:
                continue
            if clm.status in (ClaimStatus.ACTIVE, ClaimStatus.HYPOTHESIS, ClaimStatus.CONTESTED):
                active_scored.append((base_rel, clm))
            elif include_historical:
                hist_scored.append((base_rel, clm))

        active_scored.sort(key=lambda x: x[0], reverse=True)
        hist_scored.sort(key=lambda x: x[0], reverse=True)

        selected_active = [c for _, c in active_scored[:top_claims]]
        selected_hist = [c for _, c in hist_scored[: max(2, top_claims // 4)]]

        # Lazy dereferencing: combine Dual-PPR passage scores, BM25 seed retention, and top-claim pointer evidence,
        # strictly suppressing superseded-only cold passages when use_epistemic_weights=True.
        lazy_chunks: List[ColdChunk] = []
        if lazy_read_chunks > 0:
            ptr_scores: Dict[str, float] = defaultdict(float)
            for pid, psc in p_score_map.items():
                ep_w = passage_epist.get(pid, 1.0)
                if use_epistemic_weights and ep_w <= STATUS_PPR_WEIGHT[ClaimStatus.SUPERSEDED]:
                    continue
                ptr_scores[pid] += psc * ep_w
            for pid, norm_sc in p_seed_norm.items():
                ep_w = passage_epist.get(pid, 1.0)
                if use_epistemic_weights and ep_w <= STATUS_PPR_WEIGHT[ClaimStatus.SUPERSEDED]:
                    continue
                ptr_scores[pid] += 0.35 * p_weight * norm_sc * ep_w
            for rel, clm in active_scored[:top_claims]:
                for ptr in clm.evidence_ptrs:
                    ep_w = passage_epist.get(ptr, 1.0)
                    if use_epistemic_weights and ep_w <= STATUS_PPR_WEIGHT[ClaimStatus.SUPERSEDED]:
                        continue
                    ptr_scores[ptr] += 0.35 * rel * ep_w
            top_ptrs = [
                p for p, _ in sorted(ptr_scores.items(), key=lambda x: x[1], reverse=True)[:lazy_read_chunks]
            ]
            lazy_chunks = self.cold_store.get_chunks(top_ptrs)

        alerts: List[str] = []
        for clm in selected_active:
            if clm.status == ClaimStatus.CONTESTED:
                alerts.append(
                    f"CONTESTED claim {clm.claim_id}: {clm.cause_id} -[{clm.relation}]-> {clm.effect_id} "
                    f"(check boundary conditions & cold evidence {clm.evidence_ptrs})."
                )
            elif not clm.boundary_conditions:
                alerts.append(f"UNSCOPED claim {clm.claim_id}: missing explicit boundary conditions.")

        return PalaceQueryResult(
            query=query,
            seed_concepts=[
                {"concept_id": cid, "canonical_name": self.concepts[cid].canonical_name, "seed_score": round(sc, 4)}
                for cid, sc in concept_seeds
            ],
            activated_concepts=activated,
            active_claims=selected_active,
            historical_claims=selected_hist,
            lazy_cold_chunks=lazy_chunks,
            epistemic_alerts=alerts,
        )

    def format_context_for_llm(
        self,
        result: PalaceQueryResult,
        include_cold_excerpts: bool = True,
        max_chars: Optional[int] = None,
        max_claims: Optional[int] = None,
        max_cold_chunks: Optional[int] = None,
        budget_profile: Optional[Union[str, ContextBudgetProfile]] = None,
    ) -> str:
        """Format a compact, high-signal context strictly bounded by `max_chars`.

        v2/v3 Adaptive Context Budget architecture:
        - Concise Hot Map header (concepts + top `max_claims` deduplicated claims with
          boundary conditions, quantitative notes, mechanisms, and ColdPtrs).
        - Guaranteed reservation for Superseded/Falsified historical warnings & contested alerts
          so belief-revision guardrails are never truncated.
        - Profile-driven cold excerpt rendering (`focused`, `tiered`, or `verbatim`) using
          the remaining character budget while strictly enforcing `max_chars`.
        """
        prof = resolve_budget_profile(budget_profile)
        max_chars = prof.max_chars if max_chars is None else max_chars
        max_claims = prof.max_claims if max_claims is None else max_claims
        max_cold_chunks = prof.max_cold_chunks if max_cold_chunks is None else max_cold_chunks

        max_chars = max(400, int(max_chars))
        use_cold = bool(include_cold_excerpts and result.lazy_cold_chunks and max_cold_chunks > 0)

        # 1. Pre-build high-priority epistemic guardrails (historical superseded + contested alerts)
        guardrail_lines: List[str] = []
        if result.historical_claims:
            guardrail_lines.append("OUTDATED / SUPERSEDED (do NOT assert as current truth):")
            for clm in result.historical_claims[:3]:
                c_name = self.concepts[clm.cause_id].canonical_name
                e_name = self.concepts[clm.effect_id].canonical_name
                rep = f" -> replaced by {clm.superseded_by}" if clm.superseded_by else ""
                guardrail_lines.append(
                    f"  - [{clm.status.value.upper()}] {c_name} --({clm.relation})--> {e_name}{rep}"
                )

        contested_alerts = [a for a in result.epistemic_alerts if a.startswith("CONTESTED")]
        if contested_alerts:
            guardrail_lines.append("Epistemic Alerts:")
            for a in contested_alerts[:3]:
                guardrail_lines.append(f"  ! {a}")

        guardrail_block = "\n".join(guardrail_lines)
        guardrail_reserve = min(len(guardrail_block) + 2, int(max_chars * 0.18)) if guardrail_block else 0

        # 2. Build compact Hot Map (Concepts + top active claims) within adaptive hot_budget.
        #    When cold excerpts are short (e.g., concise lab logs), unused cold budget flows to Hot Map.
        if use_cold:
            cold_slice = result.lazy_cold_chunks[:max_cold_chunks]
            est_cold_need = sum(len(ch.text) + 48 for ch in cold_slice) + 64
            cold_reserve = min(int(max_chars * (1.0 - prof.hot_cap_ratio)), est_cold_need)
            hot_budget = max(450, max_chars - guardrail_reserve - cold_reserve)
        else:
            hot_budget = max(300, max_chars - guardrail_reserve)
        hot_lines: List[str] = ["=== MENTAL PALACE BRIEFING ==="]
        hot_len = len(hot_lines[0])

        if result.activated_concepts:
            concept_names = ", ".join(c["canonical_name"] for c in result.activated_concepts[: max(6, prof.top_concepts)])
            c_line = f"Key Concepts: {concept_names}"
            if hot_len + 1 + len(c_line) <= hot_budget:
                hot_lines.append(c_line)
                hot_len += 1 + len(c_line)

        cold_chunk_id_set: Set[str] = (
            {ch.chunk_id for ch in result.lazy_cold_chunks[:max_cold_chunks]}
            if (prof.compact_claims and use_cold)
            else set()
        )

        def _build_hot_section(verbatim_ids: Set[str]) -> str:
            hot_lines: List[str] = ["=== MENTAL PALACE BRIEFING ==="]
            hot_len = len(hot_lines[0])

            if result.activated_concepts:
                concept_names = ", ".join(
                    c["canonical_name"] for c in result.activated_concepts[: max(6, prof.top_concepts)]
                )
                c_line = f"Key Concepts: {concept_names}"
                if hot_len + 1 + len(c_line) <= hot_budget:
                    hot_lines.append(c_line)
                    hot_len += 1 + len(c_line)

            if result.active_claims and max_claims > 0:
                header = "Active Causal Claims:"
                if hot_len + 1 + len(header) <= hot_budget:
                    hot_lines.append(header)
                    hot_len += 1 + len(header)

                seen_sigs: Set[Tuple[Any, ...]] = set()
                added_claims = 0
                for clm in result.active_claims:
                    if added_claims >= max_claims:
                        break
                    sig = (
                        clm.cause_id,
                        clm.relation,
                        clm.effect_id,
                        clm.polarity,
                        _normalize_conditions(clm.boundary_conditions),
                    )
                    if sig in seen_sigs:
                        continue
                    seen_sigs.add(sig)

                    c_name = self.concepts[clm.cause_id].canonical_name
                    e_name = self.concepts[clm.effect_id].canonical_name
                    clean_bc = [c for c in clm.boundary_conditions if not c.startswith("source:")]
                    cond = "; ".join(clean_bc[:3]) if clean_bc else "unspecified"
                    tag = clm.status.value.upper() if clm.status != ClaimStatus.ACTIVE else ("+" if clm.polarity >= 0 else "-")
                    quant = f" | Quant: {clm.quantitative_note}" if clm.quantitative_note else ""
                    is_active = clm.status == ClaimStatus.ACTIVE
                    all_ptrs_verbatim = bool(
                        use_cold
                        and is_active
                        and verbatim_ids
                        and clm.evidence_ptrs
                        and all(ptr in verbatim_ids for ptr in clm.evidence_ptrs)
                    )
                    compact_drop = bool(
                        is_active
                        and cold_chunk_id_set
                        and any(ptr in cold_chunk_id_set for ptr in clm.evidence_ptrs)
                    )
                    drop_mech = all_ptrs_verbatim or compact_drop
                    mech = f" | Mech: {clm.mechanism}" if (clm.mechanism and not drop_mech) else ""
                    ptrs = ",".join(clm.evidence_ptrs[:2])
                    line = f"  - [{tag}] {c_name} --({clm.relation})--> {e_name} | When: {cond}{quant}{mech} [{ptrs}]"
                    if hot_len + 1 + len(line) > hot_budget:
                        if added_claims == 0:
                            avail = max(40, hot_budget - hot_len - 1)
                            hot_lines.append(line[: avail - 3].rstrip() + "..." if len(line) > avail else line)
                            hot_len += 1 + len(hot_lines[-1])
                        break
                    hot_lines.append(line)
                    hot_len += 1 + len(line)
                    added_claims += 1

            if guardrail_block:
                gb = guardrail_block
                if len(gb) > guardrail_reserve and guardrail_reserve > 16:
                    gb = gb[: guardrail_reserve - 3].rstrip() + "..."
                hot_lines.append(gb)

            return "\n".join(hot_lines)

        # 3. Build Cold Excerpts using remaining budget dynamically + Hot/Cold verbatim deduplication
        if use_cold:
            cold_chunks = result.lazy_cold_chunks[:max_cold_chunks]
            render_mode = prof.cold_render
            if render_mode == "verbatim":
                cold_header = "\n=== COLD NOTEBOOK EXCERPTS (VERBATIM) ==="
            elif render_mode == "tiered":
                cold_header = "\n=== COLD NOTEBOOK EXCERPTS (TIERED) ==="
            else:
                cold_header = "\n=== COLD NOTEBOOK EXCERPTS (FOCUSED) ==="

            focus_tokens: Set[str] = {t for t in tokenize(result.query) if t not in STOP_TOKENS and len(t) > 1}
            for c in result.activated_concepts[:4]:
                focus_tokens.update(t for t in tokenize(c["canonical_name"]) if t not in STOP_TOKENS and len(t) > 2)

            def _render_cold_lines(rem: int) -> Tuple[Optional[List[str]], Set[str]]:
                if rem <= 160:
                    return None, set()
                cold_lines: List[str] = [cold_header]
                verbatim_ids: Set[str] = set()
                remaining_budget = rem

                if render_mode == "focused" and not prof.compact_claims:
                    for idx, ch in enumerate(cold_chunks):
                        chunks_left = len(cold_chunks) - idx
                        slot = remaining_budget // chunks_left
                        hdr = f"[{ch.chunk_id} | {ch.section}] "
                        snip_budget = slot - len(hdr) - 1
                        if snip_budget < 60:
                            break
                        snippet = extract_focused_snippet(ch.text, focus_tokens, max_chars=snip_budget)
                        entry = hdr + snippet
                        cold_lines.append(entry)
                        remaining_budget -= len(entry) + 1
                else:
                    clean_entries = [
                        (ch.chunk_id, f"[{ch.chunk_id} | {ch.section}] ", re.sub(r"\s+", " ", ch.text).strip())
                        for ch in cold_chunks
                    ]
                    total_verbatim = sum(len(hdr) + len(txt) + 1 for _, hdr, txt in clean_entries)
                    if total_verbatim <= rem:
                        for cid, hdr, txt in clean_entries:
                            cold_lines.append(hdr + txt)
                            verbatim_ids.add(cid)
                    else:
                        min_tail_slot = 220
                        for idx, (cid, hdr, txt) in enumerate(clean_entries):
                            chunks_left = len(clean_entries) - idx
                            tail_chunks = chunks_left - 1
                            if remaining_budget - len(hdr) - 1 < 60:
                                break
                            if idx < prof.verbatim_top_k:
                                eff_tail = min(min_tail_slot, remaining_budget // (chunks_left + 1))
                                reserve_for_tail = tail_chunks * eff_tail
                                allowed = remaining_budget - reserve_for_tail - len(hdr) - 1
                                if allowed < 60:
                                    allowed = remaining_budget - len(hdr) - 1
                                if len(txt) <= allowed:
                                    snippet = txt
                                    verbatim_ids.add(cid)
                                else:
                                    snippet = extract_focused_snippet(txt, focus_tokens, max_chars=allowed)
                            else:
                                slot = remaining_budget // chunks_left
                                snip_budget = slot - len(hdr) - 1
                                if snip_budget < 60:
                                    break
                                snippet = extract_focused_snippet(txt, focus_tokens, max_chars=snip_budget)
                            entry = hdr + snippet
                            cold_lines.append(entry)
                            remaining_budget -= len(entry) + 1
                return cold_lines, verbatim_ids

            hot_section = _build_hot_section(set())
            rem = max_chars - len(hot_section) - len(cold_header) - 1
            cold_lines, verbatim_ids = _render_cold_lines(rem)

            # Re-render Hot Map omitting redundant Mech prose for ACTIVE claims already covered verbatim below
            if verbatim_ids and not (render_mode == "focused" and not prof.compact_claims):
                hot_section = _build_hot_section(verbatim_ids)
                rem = max_chars - len(hot_section) - len(cold_header) - 1
                cold_lines, verbatim_ids_2 = _render_cold_lines(rem)
                if verbatim_ids_2 != verbatim_ids and verbatim_ids_2:
                    hot_section = _build_hot_section(verbatim_ids_2)
                    rem = max_chars - len(hot_section) - len(cold_header) - 1
                    cold_lines, _ = _render_cold_lines(rem)

            if cold_lines is not None:
                full_text = hot_section + "\n" + "\n".join(cold_lines)
            else:
                full_text = hot_section
        else:
            full_text = _build_hot_section(set())

        if len(full_text) > max_chars:
            full_text = full_text[: max_chars - 3].rstrip() + "..."
        return full_text

    def retrieve_context(
        self,
        query: str,
        budget_profile: Union[str, ContextBudgetProfile] = "compact_3b",
        *,
        max_chars: Optional[int] = None,
        lazy_read_chunks: Optional[int] = None,
        max_claims: Optional[int] = None,
        include_cold_excerpts: bool = True,
        include_historical: bool = True,
        use_epistemic_weights: bool = True,
        use_dual_passage_graph: bool = True,
    ) -> Tuple[PalaceQueryResult, str]:
        """Run query + context formatting under a unified ContextBudgetProfile."""
        prof = resolve_budget_profile(budget_profile)
        result = self.query(
            query,
            top_concepts=prof.top_concepts,
            top_claims=prof.top_claims,
            include_historical=include_historical,
            lazy_read_chunks=lazy_read_chunks,
            use_epistemic_weights=use_epistemic_weights,
            use_dual_passage_graph=use_dual_passage_graph,
            budget_profile=prof,
        )
        effective_cold = prof.max_cold_chunks if lazy_read_chunks is None else lazy_read_chunks
        context = self.format_context_for_llm(
            result,
            include_cold_excerpts=include_cold_excerpts,
            max_chars=max_chars,
            max_claims=max_claims,
            max_cold_chunks=effective_cold,
            budget_profile=prof,
        )
        return result, context

    # ------------------------------------------------------------------
    # Full persistence (JSON legacy + zero-dependency SQLite/FTS5 backend)
    # ------------------------------------------------------------------
    def save(self, directory: str, storage: str = "auto") -> None:
        """Persist MentalPalace + ColdStore to `directory`.

        storage:
          - "auto": uses SQLite (`palace.sqlite`) if already present or active on cold_store,
                    otherwise saves legacy JSON (`cold_store.json` + `mental_palace.json`).
          - "sqlite": writes incrementally to `<directory>/palace.sqlite` (WAL + FTS5).
          - "json": writes atomic JSON files (`cold_store.json` + `mental_palace.json`).
        """
        from .sqlite_store import SQLITE_FILENAME, save_palace_sqlite

        os.makedirs(directory, exist_ok=True)
        sqlite_path = os.path.abspath(os.path.join(directory, SQLITE_FILENAME))
        use_sqlite = storage == "sqlite" or (
            storage == "auto"
            and (
                os.path.isfile(sqlite_path)
                or getattr(self.cold_store, "_sqlite_path", None) == sqlite_path
            )
        )
        if use_sqlite:
            save_palace_sqlite(self, directory)
            return

        self.cold_store.save(os.path.join(directory, "cold_store.json"))
        payload = {
            "concepts": {k: v.to_dict() for k, v in self.concepts.items()},
            "claims": {k: v.to_dict() for k, v in self.claims.items()},
            "revision_log": [e.to_dict() for e in self.revision_log],
        }
        target_path = os.path.abspath(os.path.join(directory, "mental_palace.json"))
        tmp_path = f"{target_path}.tmp.{os.getpid()}"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, target_path)
        except Exception:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

    @classmethod
    def load(cls, directory: str) -> "MentalPalace":
        from .sqlite_store import SQLITE_FILENAME, load_palace_sqlite

        sqlite_path = os.path.join(directory, SQLITE_FILENAME)
        if os.path.isfile(sqlite_path):
            return load_palace_sqlite(directory, cls, ColdStore, normalize_concept_key)

        cold_store = ColdStore.load(os.path.join(directory, "cold_store.json"))
        palace = cls(cold_store)
        with open(os.path.join(directory, "mental_palace.json"), "r", encoding="utf-8") as f:
            payload = json.load(f)
        for k, v in payload.get("concepts", {}).items():
            node = ConceptNode.from_dict(v)
            palace.concepts[k] = node
            palace._alias_index[node.concept_id] = node.concept_id
            for a in node.aliases:
                palace._alias_index[normalize_concept_key(a)] = node.concept_id
        for k, v in payload.get("claims", {}).items():
            palace.claims[k] = CausalClaim.from_dict(v)
        for e in payload.get("revision_log", []):
            palace.revision_log.append(BeliefRevisionEvent.from_dict(e))
        return palace

    def stats(self) -> Dict[str, Any]:
        by_status = Counter(c.status.value for c in self.claims.values())
        return {
            "documents": len(self.cold_store.documents),
            "cold_chunks": len(self.cold_store.chunks),
            "concepts": len(self.concepts),
            "claims_total": len(self.claims),
            "claims_by_status": dict(by_status),
            "revision_events": len(self.revision_log),
        }
