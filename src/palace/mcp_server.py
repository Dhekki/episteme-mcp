"""Lightweight Zero-Dependency CPU MCP Server for the Mental Palace.

Implements:
- `PalaceMCPService`: pure-Python service layer with auto-init, asymmetric disk
  mtime/size reload sync, 7 focused MCP tools, and 3 read-only MCP resources.
- `MCPStdioServer`: JSON-RPC 2.0 newline-delimited stdio server (`stdin`/`stdout`),
  with all diagnostics routed strictly to `sys.stderr`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
from typing import Any, Callable, Dict, List, Optional, TextIO, Tuple

from .cold_store import ColdStore, HttpEmbeddingClient
from .llm_client import OpenAICompatibleClient
from .mental_palace import EpistemicControllerError, MentalPalace
from .schema import ClaimStatus
from .sqlite_store import SQLITE_FILENAME, get_sqlite_write_seq

try:
    from .mental_palace import BUDGET_PROFILES as _PALACE_BUDGET_PROFILES

    VALID_BUDGET_PROFILES: Tuple[str, ...] = tuple(_PALACE_BUDGET_PROFILES.keys())
except ImportError:
    VALID_BUDGET_PROFILES = ("compact_3b", "balanced_7b", "full_cloud")

VALID_STORAGE_MODES: Tuple[str, ...] = ("sqlite", "json", "auto")
SUPPORTED_PROTOCOL_VERSIONS: Tuple[str, ...] = ("2024-11-05", "2025-03-26")
DEFAULT_PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "mental-palace"
SERVER_VERSION = "0.4.0"


def _log_stderr(msg: str) -> None:
    print(f"[mental-palace-mcp] {msg}", file=sys.stderr, flush=True)


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Field '{field_name}' must be a non-empty string.")
    return value


def _require_int(value: Any, field_name: str, *, minimum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Field '{field_name}' must be an integer.")
    if minimum is not None and value < minimum:
        raise ValueError(f"Field '{field_name}' must be >= {minimum}.")
    return value


def _require_str_list(value: Any, field_name: str) -> List[str]:
    if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
        raise ValueError(f"Field '{field_name}' must be a list of strings.")
    return list(value)


class ResourceNotFoundError(KeyError):
    """Raised when an unknown MCP resource URI is requested."""


class PalaceMCPService:
    """Pure-Python Mental Palace service layer decoupled from stdio transport."""

    def __init__(
        self,
        palace_dir: str,
        default_profile: str = "balanced_7b",
        auto_save: bool = True,
        sleep_llm_base_url: Optional[str] = None,
        sleep_llm_model: Optional[str] = None,
        sleep_llm_api_key: str = "EMPTY",
        storage: str = "sqlite",
        embed_model: Optional[str] = None,
        embed_base_url: str = "http://localhost:11434/v1",
        embed_api_key: str = "EMPTY",
    ) -> None:
        if default_profile not in VALID_BUDGET_PROFILES:
            raise ValueError(
                f"Invalid default_profile {default_profile!r}; expected one of {VALID_BUDGET_PROFILES}."
            )
        if storage not in VALID_STORAGE_MODES:
            raise ValueError(
                f"Invalid storage {storage!r}; expected one of {VALID_STORAGE_MODES}."
            )
        self.palace_dir = os.path.abspath(palace_dir)
        self.default_profile = default_profile
        self.auto_save = auto_save
        self.sleep_llm_base_url = sleep_llm_base_url
        self.sleep_llm_model = sleep_llm_model
        self.sleep_llm_api_key = sleep_llm_api_key
        self.storage = storage
        self._embedder = (
            HttpEmbeddingClient(
                model_name=embed_model,
                base_url=embed_base_url,
                api_key=embed_api_key,
            )
            if (embed_model and embed_model.strip())
            else None
        )
        self._lock = threading.RLock()
        self._fingerprint: Optional[Tuple[Any, ...]] = None

        fp = self._get_disk_fingerprint()
        if fp is not None:
            self.palace = MentalPalace.load(self.palace_dir)
            self._attach_embedder()
            self._fingerprint = fp
            _log_stderr(f"Loaded Mental Palace ({fp[0]}) from {self.palace_dir}")
        else:
            self.palace = MentalPalace(ColdStore())
            self._attach_embedder()
            _log_stderr(f"Initialized empty Mental Palace (storage={self.storage}) for {self.palace_dir}")

    def _attach_embedder(self) -> None:
        if self._embedder is not None:
            self.palace.cold_store.configure_embedder(self._embedder, model_name=self._embedder.model_name)

    def _palace_paths(self) -> Tuple[str, str]:
        return (
            os.path.join(self.palace_dir, "mental_palace.json"),
            os.path.join(self.palace_dir, "cold_store.json"),
        )

    def _resolved_storage(self) -> str:
        sqlite_path = os.path.join(self.palace_dir, SQLITE_FILENAME)
        palace_path, cold_path = self._palace_paths()
        if self.storage == "auto":
            if os.path.isfile(sqlite_path):
                return "sqlite"
            if os.path.isfile(palace_path) and os.path.isfile(cold_path):
                return "json"
            return "sqlite"
        if self.storage == "sqlite" and not os.path.isfile(sqlite_path) and os.path.isfile(palace_path) and os.path.isfile(cold_path):
            # Preserve existing legacy JSON directory without clobbering format unexpectedly
            return "json"
        return self.storage

    def _get_disk_fingerprint(self) -> Optional[Tuple[Any, ...]]:
        sq = get_sqlite_write_seq(self.palace_dir)
        if sq is not None:
            return ("sqlite", sq[0], sq[1])
        palace_path, cold_path = self._palace_paths()
        if not (os.path.isfile(palace_path) and os.path.isfile(cold_path)):
            return None
        p_stat = os.stat(palace_path)
        c_stat = os.stat(cold_path)
        return (
            "json",
            (p_stat.st_mtime_ns, p_stat.st_size),
            (c_stat.st_mtime_ns, c_stat.st_size),
        )

    def _reload_if_changed(self) -> bool:
        """Reload MentalPalace from disk if an external writer modified it."""
        with self._lock:
            disk_fp = self._get_disk_fingerprint()
            if disk_fp is None or disk_fp == self._fingerprint:
                return False
            self.palace = MentalPalace.load(self.palace_dir)
            self._attach_embedder()
            self._fingerprint = disk_fp
            _log_stderr(f"Reloaded Mental Palace after external disk update in {self.palace_dir}")
            return True

    def _persist_if_enabled(self) -> None:
        if not self.auto_save:
            return
        self.palace.save(self.palace_dir, storage=self._resolved_storage())
        self._fingerprint = self._get_disk_fingerprint()

    # ------------------------------------------------------------------
    # 2 High-Level Batteries-Included Tools (palace_remember / palace_recall)
    # ------------------------------------------------------------------
    def remember(
        self,
        text: str,
        title: Optional[str] = None,
        doc_id: Optional[str] = None,
        source: str = "",
        published_year: Optional[int] = None,
        claims: Optional[List[Dict[str, Any]]] = None,
        supersedes_doc_ids: Optional[List[str]] = None,
        boundary_conditions: Optional[List[str]] = None,
        auto_consolidate: bool = True,
        use_llm_adjudicator: bool = False,
        chunk_words: int = 250,
        overlap_words: int = 40,
    ) -> Dict[str, Any]:
        """One-shot ergonomic memory write: ingest + optional inline claims + supersession + consolidation."""
        text = _require_non_empty_str(text, "text")
        if title is None or not str(title).strip():
            first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "Untitled Note")
            clean_title = re.sub(r"^[#*\-\s]+", "", first_line).strip()[:80] or "Untitled Note"
        else:
            clean_title = _require_non_empty_str(title, "title").strip()

        if doc_id is None or not str(doc_id).strip():
            slug = re.sub(r"[^a-z0-9]+", "_", clean_title.lower()).strip("_")[:32] or "note"
            short_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
            resolved_doc_id = f"mem_{slug}_{short_hash}"
        else:
            resolved_doc_id = _require_non_empty_str(doc_id, "doc_id").strip()

        if published_year is not None:
            published_year = _require_int(published_year, "published_year")
        if boundary_conditions is not None:
            boundary_conditions = _require_str_list(boundary_conditions, "boundary_conditions")
        if supersedes_doc_ids is not None:
            supersedes_doc_ids = _require_str_list(supersedes_doc_ids, "supersedes_doc_ids")
        if not isinstance(auto_consolidate, bool):
            raise ValueError("Field 'auto_consolidate' must be a boolean.")
        if not isinstance(use_llm_adjudicator, bool):
            raise ValueError("Field 'use_llm_adjudicator' must be a boolean.")
        chunk_words = _require_int(chunk_words, "chunk_words", minimum=1)
        overlap_words = _require_int(overlap_words, "overlap_words", minimum=0)

        with self._lock:
            self._reload_if_changed()
            doc = self.palace.cold_store.ingest_text(
                doc_id=resolved_doc_id,
                title=clean_title,
                text=text,
                source=source if isinstance(source, str) else "",
                published_year=published_year,
                chunk_words=chunk_words,
                overlap_words=overlap_words,
            )
            default_ptrs = list(doc.chunk_ids[:2]) if doc.chunk_ids else []
            committed_claims: List[Dict[str, Any]] = []
            warnings_all: List[str] = []

            for raw_item in (claims or []):
                if not isinstance(raw_item, dict):
                    raise ValueError("Each item in 'claims' must be a JSON object.")
                cause = _require_non_empty_str(raw_item.get("cause"), "claims[].cause")
                relation = _require_non_empty_str(raw_item.get("relation", "states"), "claims[].relation")
                effect = _require_non_empty_str(raw_item.get("effect"), "claims[].effect")
                pol = int(raw_item.get("polarity", 1))
                conf = float(raw_item.get("confidence", 0.85))
                item_conds = raw_item.get("boundary_conditions")
                if item_conds is None:
                    item_conds = list(boundary_conditions or [])
                ptrs = raw_item.get("evidence_ptrs") or default_ptrs
                clm, warns = self.palace.propose_claim(
                    cause_name=cause,
                    relation=relation,
                    effect_name=effect,
                    evidence_ptrs=list(ptrs),
                    polarity=pol,
                    mechanism=str(raw_item.get("mechanism", "")),
                    boundary_conditions=list(item_conds),
                    quantitative_note=str(raw_item.get("quantitative_note", "")),
                    confidence=conf,
                    domain=str(raw_item.get("domain", "general")),
                )
                committed_claims.append(
                    {
                        "claim_id": clm.claim_id,
                        "status": clm.status.value,
                        "cause": cause,
                        "relation": relation,
                        "effect": effect,
                    }
                )
                warnings_all.extend(warns)

            # Explicit document-level supersession (gates all old claims + uncited chunks of replaced docs)
            superseded_docs_out: List[str] = []
            superseded_claims_cnt = 0
            if supersedes_doc_ids and default_ptrs:
                if committed_claims:
                    rep_new_id = committed_claims[0]["claim_id"]
                else:
                    rep_clm, _ = self.palace.propose_claim(
                        cause_name=clean_title,
                        relation="establishes",
                        effect_name="current_specification",
                        evidence_ptrs=default_ptrs,
                        polarity=1,
                        mechanism=f"Current specification recorded in {resolved_doc_id}.",
                        boundary_conditions=list(boundary_conditions or []),
                        confidence=0.9,
                    )
                    rep_new_id = rep_clm.claim_id
                    committed_claims.append(
                        {
                            "claim_id": rep_clm.claim_id,
                            "status": rep_clm.status.value,
                            "cause": clean_title,
                            "relation": "establishes",
                            "effect": "current_specification",
                        }
                    )

                for old_did in supersedes_doc_ids:
                    if old_did == resolved_doc_id or old_did not in self.palace.cold_store.documents:
                        continue
                    old_doc = self.palace.cold_store.documents[old_did]
                    for clm in list(self.palace.claims.values()):
                        if clm.status not in (ClaimStatus.ACTIVE, ClaimStatus.HYPOTHESIS):
                            continue
                        d_ids, _ = self.palace._claim_doc_info(clm)
                        if d_ids == {old_did}:
                            self.palace.supersede_claim(
                                clm.claim_id,
                                rep_new_id,
                                reason=f"Superseded by {resolved_doc_id} ({clean_title}) via palace_remember.",
                            )
                            superseded_claims_cnt += 1
                    cited_ptrs = {ptr for c in self.palace.claims.values() for ptr in c.evidence_ptrs}
                    uncited = [cid for cid in old_doc.chunk_ids if cid not in cited_ptrs]
                    if uncited:
                        archival, _ = self.palace.propose_claim(
                            cause_name=old_doc.title,
                            relation="specified",
                            effect_name="superseded_specification",
                            evidence_ptrs=uncited,
                            polarity=1,
                            mechanism=f"Archival lineage for superseded document {old_did}.",
                            confidence=0.5,
                        )
                        self.palace.supersede_claim(
                            archival.claim_id,
                            rep_new_id,
                            reason=f"Superseded by {resolved_doc_id} via palace_remember (gated uncited chunks).",
                        )
                    superseded_docs_out.append(old_did)

            consolidation_rep: Optional[Dict[str, Any]] = None
            if auto_consolidate:
                llm = self._build_sleep_llm() if use_llm_adjudicator else None
                consolidation_rep = self.palace.sleep_consolidate(llm=llm)

            self._persist_if_enabled()
            return {
                "doc_id": resolved_doc_id,
                "title": clean_title,
                "chunk_count": len(doc.chunk_ids),
                "chunk_ids": list(doc.chunk_ids),
                "claims_committed": committed_claims,
                "docs_superseded": superseded_docs_out,
                "claims_superseded": superseded_claims_cnt,
                "warnings": warnings_all,
                "consolidation": consolidation_rep,
                "stats": self.palace.stats(),
            }

    def recall(
        self,
        query: str,
        budget_profile: Optional[str] = None,
        max_chars: Optional[int] = None,
        include_historical: bool = True,
        include_cold_excerpts: bool = True,
    ) -> Dict[str, Any]:
        """One-shot ergonomic epistemic memory recall (primary read tool for MCP agents)."""
        res = self.query(
            query=query,
            budget_profile=budget_profile,
            max_chars=max_chars,
            include_historical=include_historical,
            include_cold_excerpts=include_cold_excerpts,
        )
        return {
            "briefing": res["formatted_context"],
            "context_chars": res["context_chars"],
            "budget_profile": res["budget_profile"],
            "epistemic_alerts": res["epistemic_alerts"],
            "active_claims": res["active_claims"],
            "historical_claims": res["historical_claims"],
            "cold_ptrs": res["cold_ptrs"],
        }

    def _build_sleep_llm(self) -> Optional[OpenAICompatibleClient]:
        base_url = self.sleep_llm_base_url or os.environ.get("PALACE_SLEEP_LLM_BASE_URL")
        model = self.sleep_llm_model or os.environ.get("PALACE_SLEEP_LLM_MODEL")
        api_key = (
            self.sleep_llm_api_key
            if self.sleep_llm_api_key != "EMPTY"
            else os.environ.get("PALACE_SLEEP_LLM_API_KEY", "EMPTY")
        )
        if base_url and model:
            return OpenAICompatibleClient(
                base_url=base_url,
                model_name=model,
                api_key=api_key,
            )
        return None

    # ------------------------------------------------------------------
    # 7 Focused Low-Level MCP Primitives
    # ------------------------------------------------------------------
    def ingest_document(
        self,
        doc_id: str,
        title: str,
        text: str,
        source: str = "",
        published_year: Optional[int] = None,
        chunk_words: int = 250,
        overlap_words: int = 40,
    ) -> Dict[str, Any]:
        doc_id = _require_non_empty_str(doc_id, "doc_id")
        title = _require_non_empty_str(title, "title")
        if not isinstance(text, str):
            raise ValueError("Field 'text' must be a string.")
        if not isinstance(source, str):
            raise ValueError("Field 'source' must be a string.")
        if published_year is not None:
            published_year = _require_int(published_year, "published_year")
        chunk_words = _require_int(chunk_words, "chunk_words", minimum=1)
        overlap_words = _require_int(overlap_words, "overlap_words", minimum=0)

        with self._lock:
            self._reload_if_changed()
            doc = self.palace.cold_store.ingest_text(
                doc_id=doc_id,
                title=title,
                text=text,
                source=source,
                published_year=published_year,
                chunk_words=chunk_words,
                overlap_words=overlap_words,
            )
            chunks_preview: List[Dict[str, Any]] = []
            for cid in doc.chunk_ids:
                ch = self.palace.cold_store.get_chunk(cid)
                if ch is not None:
                    chunks_preview.append(
                        {
                            "chunk_id": ch.chunk_id,
                            "section": ch.section,
                            "char_len": len(ch.text),
                            "preview": ch.text[:180],
                        }
                    )
            self._persist_if_enabled()
            return {
                "doc_id": doc.doc_id,
                "title": doc.title,
                "chunk_count": len(doc.chunk_ids),
                "chunk_ids": list(doc.chunk_ids),
                "chunks_preview": chunks_preview,
            }

    def propose_claim(
        self,
        cause: str,
        relation: str,
        effect: str,
        evidence_ptrs: List[str],
        polarity: int = 1,
        mechanism: str = "",
        boundary_conditions: Optional[List[str]] = None,
        quantitative_note: str = "",
        status: str = "active",
        confidence: float = 0.8,
        domain: str = "general",
    ) -> Dict[str, Any]:
        cause = _require_non_empty_str(cause, "cause")
        relation = _require_non_empty_str(relation, "relation")
        effect = _require_non_empty_str(effect, "effect")
        ptrs = _require_str_list(evidence_ptrs, "evidence_ptrs")
        if isinstance(polarity, bool) or not isinstance(polarity, int):
            raise EpistemicControllerError(f"SCL Gate rejected claim: invalid polarity {polarity!r}")
        if not isinstance(mechanism, str):
            raise ValueError("Field 'mechanism' must be a string.")
        if boundary_conditions is not None:
            boundary_conditions = _require_str_list(boundary_conditions, "boundary_conditions")
        if not isinstance(quantitative_note, str):
            raise ValueError("Field 'quantitative_note' must be a string.")
        if status not in ("active", "hypothesis"):
            raise EpistemicControllerError(
                f"SCL Gate rejected claim: initial status must be 'active' or 'hypothesis', got {status!r}."
            )
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise EpistemicControllerError(f"SCL Gate rejected claim: invalid confidence {confidence!r}")
        if not isinstance(domain, str) or not domain.strip():
            raise ValueError("Field 'domain' must be a non-empty string.")

        with self._lock:
            self._reload_if_changed()
            claim, warnings = self.palace.propose_claim(
                cause_name=cause,
                relation=relation,
                effect_name=effect,
                evidence_ptrs=ptrs,
                polarity=polarity,
                mechanism=mechanism,
                boundary_conditions=boundary_conditions,
                quantitative_note=quantitative_note,
                status=ClaimStatus(status),
                confidence=float(confidence),
                domain=domain.strip(),
            )
            self._persist_if_enabled()
            return {
                "claim": claim.to_dict(),
                "warnings": warnings,
            }

    def revise_belief(
        self,
        action: str,
        target_claim_id: str,
        reason: str,
        new_claim_id: Optional[str] = None,
        evidence_ptrs: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        if action not in ("supersede", "falsify"):
            raise EpistemicControllerError(
                f"Invalid belief revision action {action!r}; expected 'supersede' or 'falsify'."
            )
        target_claim_id = _require_non_empty_str(target_claim_id, "target_claim_id")
        reason = _require_non_empty_str(reason, "reason")

        with self._lock:
            self._reload_if_changed()
            if action == "supersede":
                if not isinstance(new_claim_id, str) or not new_claim_id.strip():
                    raise EpistemicControllerError(
                        "Field 'new_claim_id' is required for action='supersede'."
                    )
                evt = self.palace.supersede_claim(
                    old_claim_id=target_claim_id,
                    new_claim_id=new_claim_id.strip(),
                    reason=reason,
                )
            else:
                if evidence_ptrs is None:
                    raise EpistemicControllerError(
                        "Field 'evidence_ptrs' is required for action='falsify'."
                    )
                ptrs = _require_str_list(evidence_ptrs, "evidence_ptrs")
                if not ptrs:
                    raise EpistemicControllerError(
                        "Field 'evidence_ptrs' must contain at least one ColdStore pointer for action='falsify'."
                    )
                evt = self.palace.falsify_claim(
                    claim_id=target_claim_id,
                    reason=reason,
                    evidence_ptrs=ptrs,
                )
            updated = self.palace.claims[target_claim_id]
            self._persist_if_enabled()
            return {
                "event": evt.to_dict(),
                "claim_id": updated.claim_id,
                "status": updated.status.value,
                "superseded_by": updated.superseded_by,
                "claim": updated.to_dict(),
            }

    def _concept_name(self, concept_id: str) -> str:
        node = self.palace.concepts.get(concept_id)
        return node.canonical_name if node is not None else concept_id

    def query(
        self,
        query: str,
        budget_profile: Optional[str] = None,
        max_chars: Optional[int] = None,
        lazy_read_chunks: Optional[int] = None,
        include_historical: bool = True,
        include_cold_excerpts: bool = True,
    ) -> Dict[str, Any]:
        query = _require_non_empty_str(query, "query")
        profile = self.default_profile if budget_profile is None else budget_profile
        if profile not in VALID_BUDGET_PROFILES:
            raise ValueError(
                f"Invalid budget_profile {profile!r}; expected one of {VALID_BUDGET_PROFILES}."
            )
        if max_chars is not None:
            max_chars = _require_int(max_chars, "max_chars", minimum=1)
        if lazy_read_chunks is not None:
            lazy_read_chunks = _require_int(lazy_read_chunks, "lazy_read_chunks", minimum=0)
        if not isinstance(include_historical, bool):
            raise ValueError("Field 'include_historical' must be a boolean.")
        if not isinstance(include_cold_excerpts, bool):
            raise ValueError("Field 'include_cold_excerpts' must be a boolean.")

        with self._lock:
            self._reload_if_changed()
            result, formatted = self.palace.retrieve_context(
                query,
                budget_profile=profile,
                max_chars=max_chars,
                lazy_read_chunks=lazy_read_chunks,
                include_cold_excerpts=include_cold_excerpts,
                include_historical=include_historical,
            )
            active_claims = [
                {
                    "claim_id": c.claim_id,
                    "cause": self._concept_name(c.cause_id),
                    "relation": c.relation,
                    "effect": self._concept_name(c.effect_id),
                    "polarity": c.polarity,
                    "status": c.status.value,
                    "boundary_conditions": list(c.boundary_conditions),
                    "quantitative_note": c.quantitative_note,
                    "evidence_ptrs": list(c.evidence_ptrs),
                    "confidence": c.confidence,
                }
                for c in result.active_claims
            ]
            historical_claims = [
                {
                    "claim_id": c.claim_id,
                    "cause": self._concept_name(c.cause_id),
                    "relation": c.relation,
                    "effect": self._concept_name(c.effect_id),
                    "status": c.status.value,
                    "superseded_by": c.superseded_by,
                }
                for c in result.historical_claims
            ]
            cold_ptrs = [
                {
                    "chunk_id": ch.chunk_id,
                    "doc_id": ch.doc_id,
                    "section": ch.section,
                    "char_len": len(ch.text),
                }
                for ch in result.lazy_cold_chunks
            ]
            return {
                "formatted_context": formatted,
                "context_chars": len(formatted),
                "budget_profile": profile,
                "active_claims": active_claims,
                "historical_claims": historical_claims,
                "cold_ptrs": cold_ptrs,
                "epistemic_alerts": list(result.epistemic_alerts),
            }

    def dereference_chunks(self, chunk_ids: List[str]) -> Dict[str, Any]:
        ptrs = _require_str_list(chunk_ids, "chunk_ids")
        with self._lock:
            self._reload_if_changed()
            chunks: List[Dict[str, Any]] = []
            missing_ids: List[str] = []
            seen_found = set()
            seen_missing = set()
            for cid in ptrs:
                ch = self.palace.cold_store.get_chunk(cid)
                if ch is not None:
                    if cid not in seen_found:
                        seen_found.add(cid)
                        chunks.append(ch.to_dict())
                elif cid not in seen_missing:
                    seen_missing.add(cid)
                    missing_ids.append(cid)
            return {
                "chunks": chunks,
                "missing_ids": missing_ids,
            }

    def sleep_consolidate(self, use_llm_adjudicator: bool = False) -> Dict[str, Any]:
        if not isinstance(use_llm_adjudicator, bool):
            raise ValueError("Field 'use_llm_adjudicator' must be a boolean.")

        llm: Optional[OpenAICompatibleClient] = None
        fallback_note: Optional[str] = None
        if use_llm_adjudicator:
            base_url = self.sleep_llm_base_url or os.environ.get("PALACE_SLEEP_LLM_BASE_URL")
            model = self.sleep_llm_model or os.environ.get("PALACE_SLEEP_LLM_MODEL")
            api_key = (
                self.sleep_llm_api_key
                if self.sleep_llm_api_key != "EMPTY"
                else os.environ.get("PALACE_SLEEP_LLM_API_KEY", "EMPTY")
            )
            if base_url and model:
                llm = OpenAICompatibleClient(
                    base_url=base_url,
                    model_name=model,
                    api_key=api_key,
                )
            else:
                fallback_note = (
                    "Sleep LLM adjudicator requested but base_url/model not configured; "
                    "fell back to deterministic CPU EvoSCM."
                )
                _log_stderr(fallback_note)

        with self._lock:
            self._reload_if_changed()
            report = self.palace.sleep_consolidate(llm=llm)
            report = dict(report)
            report["llm_adjudicator_used"] = llm is not None
            if fallback_note is not None:
                report["note"] = fallback_note
            self._persist_if_enabled()
            return report

    def curiosity_frontier(self, top_k: int = 5) -> Dict[str, Any]:
        top_k = _require_int(top_k, "top_k", minimum=1)
        with self._lock:
            self._reload_if_changed()
            return {
                "curiosity_frontier": self.palace.curiosity_frontier(top_k=top_k),
                "stats": self.palace.stats(),
            }

    # ------------------------------------------------------------------
    # 3 Read-Only MCP Resources
    # ------------------------------------------------------------------
    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            self._reload_if_changed()
            return self.palace.stats()

    def get_revision_log(self, limit: int = 100) -> List[Dict[str, Any]]:
        limit = _require_int(limit, "limit", minimum=1)
        with self._lock:
            self._reload_if_changed()
            return [e.to_dict() for e in self.palace.revision_log[-limit:]]

    def get_curiosity_frontier_resource(self, top_k: int = 10) -> List[Dict[str, Any]]:
        with self._lock:
            self._reload_if_changed()
            return self.palace.curiosity_frontier(top_k=top_k)

    def read_resource(self, uri: str) -> str:
        if uri == "palace://stats":
            payload: Any = self.get_stats()
        elif uri == "palace://revision-log":
            payload = self.get_revision_log(limit=100)
        elif uri == "palace://curiosity-frontier":
            payload = self.get_curiosity_frontier_resource(top_k=10)
        else:
            raise ResourceNotFoundError(f"Unknown resource URI: {uri}")
        return json.dumps(payload, ensure_ascii=False, indent=2)


# ----------------------------------------------------------------------
# MCP Tool & Resource Definitions
# ----------------------------------------------------------------------
TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "name": "palace_remember",
        "description": (
            "Recommended high-level write tool: store a document, ADR, spec, or fact in one call. "
            "Automatically chunks/indexes into the Cold Lab Notebook, optionally commits inline claims, "
            "explicitly supersedes older doc_ids (gating obsolete passages), and runs EvoSCM consolidation."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Full text, ADR, spec, or note to remember."},
                "title": {"type": "string", "description": "Optional title (auto-derived from text if omitted)."},
                "doc_id": {"type": "string", "description": "Optional stable ID (auto-generated if omitted)."},
                "source": {"type": "string", "default": ""},
                "published_year": {"type": "integer", "description": "Optional year (used for version ordering)."},
                "claims": {
                    "type": "array",
                    "description": "Optional inline causal/factual claims grounded automatically to this document.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "cause": {"type": "string"},
                            "relation": {"type": "string", "default": "states"},
                            "effect": {"type": "string"},
                            "polarity": {"type": "integer", "enum": [-1, 0, 1], "default": 1},
                            "mechanism": {"type": "string", "default": ""},
                            "boundary_conditions": {"type": "array", "items": {"type": "string"}},
                            "quantitative_note": {"type": "string", "default": ""},
                            "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.85},
                        },
                        "required": ["cause", "effect"],
                    },
                },
                "supersedes_doc_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional older doc_ids replaced by this entry (gates all obsolete chunks).",
                },
                "boundary_conditions": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional scope/regime tags (e.g. 'production', 'sandbox', 'legacy_eu_onprem').",
                },
                "auto_consolidate": {"type": "boolean", "default": True},
                "use_llm_adjudicator": {"type": "boolean", "default": False},
            },
            "required": ["text"],
            "additionalProperties": False,
        },
    },
    {
        "name": "palace_recall",
        "description": (
            "Recommended high-level read tool: retrieve an epistemic-weighted briefing with active beliefs, "
            "superseded-rule guardrails, and verbatim ColdStore excerpts sized to the model's budget profile."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural-language question or topic to recall."},
                "budget_profile": {
                    "type": "string",
                    "enum": list(VALID_BUDGET_PROFILES),
                    "description": "Optional override ('compact_3b', 'balanced_7b', or 'full_cloud').",
                },
                "max_chars": {"type": "integer", "minimum": 1},
                "include_historical": {"type": "boolean", "default": True},
                "include_cold_excerpts": {"type": "boolean", "default": True},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "palace_ingest_document",
        "description": (
            "Ingest a raw scientific document into the Cold Lab Notebook, returning chunk IDs "
            "and 180-char chunk previews for grounded claim extraction."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "doc_id": {"type": "string", "description": "Unique document identifier."},
                "title": {"type": "string", "description": "Document title."},
                "text": {"type": "string", "description": "Full verbatim document text."},
                "source": {"type": "string", "description": "Optional source or venue.", "default": ""},
                "published_year": {"type": "integer", "description": "Optional publication year."},
                "chunk_words": {"type": "integer", "minimum": 1, "default": 250},
                "overlap_words": {"type": "integer", "minimum": 0, "default": 40},
            },
            "required": ["doc_id", "title", "text"],
            "additionalProperties": False,
        },
    },
    {
        "name": "palace_propose_claim",
        "description": (
            "Propose a causal claim to the Mental Palace through the deterministic SCL epistemic gate "
            "(requires verifiable ColdStore chunk_id pointers)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "cause": {"type": "string", "description": "Canonical cause concept."},
                "relation": {"type": "string", "description": "Causal relation verb."},
                "effect": {"type": "string", "description": "Canonical effect concept."},
                "evidence_ptrs": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "description": "Verifiable ColdStore chunk_id pointers.",
                },
                "polarity": {"type": "integer", "enum": [-1, 0, 1], "default": 1},
                "mechanism": {"type": "string", "default": ""},
                "boundary_conditions": {"type": "array", "items": {"type": "string"}},
                "quantitative_note": {"type": "string", "default": ""},
                "status": {"type": "string", "enum": ["active", "hypothesis"], "default": "active"},
                "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.8},
                "domain": {"type": "string", "default": "general"},
            },
            "required": ["cause", "relation", "effect", "evidence_ptrs"],
            "additionalProperties": False,
        },
    },
    {
        "name": "palace_revise_belief",
        "description": (
            "Perform evidence-gated belief revision (supersede an outdated claim with a newer claim, "
            "or falsify a claim with ColdStore evidence pointers)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["supersede", "falsify"]},
                "target_claim_id": {"type": "string"},
                "reason": {"type": "string"},
                "new_claim_id": {"type": "string", "description": "Required when action is 'supersede'."},
                "evidence_ptrs": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Required when action is 'falsify'.",
                },
            },
            "required": ["action", "target_claim_id", "reason"],
            "additionalProperties": False,
        },
    },
    {
        "name": "palace_query",
        "description": (
            "Retrieve epistemic-weighted Mental Palace briefing, active/historical claims, "
            "and ColdStore pointers within a strict token/char budget profile."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "budget_profile": {
                    "type": "string",
                    "enum": list(VALID_BUDGET_PROFILES),
                    "description": "Budget profile ('compact_3b', 'balanced_7b', or 'full_cloud').",
                },
                "max_chars": {"type": "integer", "minimum": 1},
                "lazy_read_chunks": {"type": "integer", "minimum": 0},
                "include_historical": {"type": "boolean", "default": True},
                "include_cold_excerpts": {"type": "boolean", "default": True},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "palace_dereference_chunks",
        "description": "O(1) lazy verbatim lookup of ColdStore chunks by chunk_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "chunk_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
            "required": ["chunk_ids"],
            "additionalProperties": False,
        },
    },
    {
        "name": "palace_sleep_consolidate",
        "description": (
            "Run offline Sleep-Time Compute pass (Entity Resolution + EvoSCM conflict adjudication + "
            "MDL claim folding + curiosity frontier update)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "use_llm_adjudicator": {"type": "boolean", "default": False},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "palace_curiosity_frontier",
        "description": "Return top epistemic uncertainty gaps (curiosity frontier) and palace stats.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "top_k": {"type": "integer", "minimum": 1, "default": 5},
            },
            "additionalProperties": False,
        },
    },
]

RESOURCE_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "uri": "palace://stats",
        "name": "palace-stats",
        "description": "Summary counts for documents, cold chunks, concepts, claims, and revision events.",
        "mimeType": "application/json",
    },
    {
        "uri": "palace://revision-log",
        "name": "palace-revision-log",
        "description": "Last 100 immutable BeliefRevisionEvent audit log entries.",
        "mimeType": "application/json",
    },
    {
        "uri": "palace://curiosity-frontier",
        "name": "palace-curiosity-frontier",
        "description": "Top 10 epistemic uncertainty targets in the Mental Palace.",
        "mimeType": "application/json",
    },
]


class MCPStdioServer:
    """Zero-dependency JSON-RPC 2.0 MCP server over newline-delimited stdio."""

    def __init__(self, service: PalaceMCPService) -> None:
        self.service = service
        self._tool_dispatch: Dict[str, Callable[..., Dict[str, Any]]] = {
            "palace_remember": self.service.remember,
            "palace_recall": self.service.recall,
            "palace_ingest_document": self.service.ingest_document,
            "palace_propose_claim": self.service.propose_claim,
            "palace_revise_belief": self.service.revise_belief,
            "palace_query": self.service.query,
            "palace_dereference_chunks": self.service.dereference_chunks,
            "palace_sleep_consolidate": self.service.sleep_consolidate,
            "palace_curiosity_frontier": self.service.curiosity_frontier,
        }

    @staticmethod
    def _error_response(req_id: Any, code: int, message: str, data: Any = None) -> Dict[str, Any]:
        err: Dict[str, Any] = {"code": code, "message": message}
        if data is not None:
            err["data"] = data
        return {"jsonrpc": "2.0", "id": req_id, "error": err}

    @staticmethod
    def _result_response(req_id: Any, result: Dict[str, Any]) -> Dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _tool_text_result(payload: Any, *, is_error: bool = False) -> Dict[str, Any]:
        res: Dict[str, Any] = {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(payload, ensure_ascii=False, indent=2),
                }
            ]
        }
        if is_error:
            res["isError"] = True
        return res

    def handle_message(self, msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not isinstance(msg, dict):
            return self._error_response(None, -32600, "Invalid Request: expected JSON object.")

        method = msg.get("method")
        if not isinstance(method, str) or not method:
            req_id = msg.get("id")
            if "id" not in msg:
                return None
            return self._error_response(req_id, -32600, "Invalid Request: missing 'method'.")

        # JSON-RPC 2.0 notifications omit 'id' (must not send a response)
        if "id" not in msg:
            if method == "notifications/initialized":
                _log_stderr("Client initialized notification received.")
            return None

        req_id = msg["id"]
        params = msg.get("params")
        if params is None:
            params = {}
        elif not isinstance(params, dict):
            return self._error_response(req_id, -32602, "Invalid params: expected JSON object.")

        if method == "initialize":
            client_proto = params.get("protocolVersion")
            negotiated = (
                client_proto
                if isinstance(client_proto, str) and client_proto in SUPPORTED_PROTOCOL_VERSIONS
                else DEFAULT_PROTOCOL_VERSION
            )
            return self._result_response(
                req_id,
                {
                    "protocolVersion": negotiated,
                    "capabilities": {
                        "tools": {},
                        "resources": {},
                    },
                    "serverInfo": {
                        "name": SERVER_NAME,
                        "version": SERVER_VERSION,
                    },
                },
            )

        if method == "ping":
            return self._result_response(req_id, {})

        if method == "tools/list":
            return self._result_response(req_id, {"tools": TOOL_DEFINITIONS})

        if method == "tools/call":
            tool_name = params.get("name")
            if not isinstance(tool_name, str) or not tool_name:
                return self._error_response(req_id, -32602, "Invalid params: 'name' must be a non-empty string.")
            arguments = params.get("arguments", {})
            if arguments is None:
                arguments = {}
            if not isinstance(arguments, dict):
                return self._result_response(
                    req_id,
                    self._tool_text_result(
                        {"error": "Tool 'arguments' must be a JSON object.", "error_type": "ValueError"},
                        is_error=True,
                    ),
                )

            handler = self._tool_dispatch.get(tool_name)
            if handler is None:
                return self._result_response(
                    req_id,
                    self._tool_text_result(
                        {"error": f"Unknown tool: {tool_name}", "error_type": "UnknownToolError"},
                        is_error=True,
                    ),
                )
            try:
                payload = handler(**arguments)
                return self._result_response(req_id, self._tool_text_result(payload, is_error=False))
            except (EpistemicControllerError, ValueError, TypeError, KeyError) as exc:
                return self._result_response(
                    req_id,
                    self._tool_text_result(
                        {"error": str(exc), "error_type": type(exc).__name__},
                        is_error=True,
                    ),
                )
            except Exception as exc:  # pragma: no cover - defensive guard for stdio loop stability
                _log_stderr(f"Unexpected tool error in {tool_name}: {type(exc).__name__}: {exc}")
                return self._result_response(
                    req_id,
                    self._tool_text_result(
                        {"error": str(exc), "error_type": type(exc).__name__},
                        is_error=True,
                    ),
                )

        if method == "resources/list":
            return self._result_response(req_id, {"resources": RESOURCE_DEFINITIONS})

        if method == "resources/read":
            uri = params.get("uri")
            if not isinstance(uri, str) or not uri:
                return self._error_response(req_id, -32602, "Invalid params: 'uri' must be a non-empty string.")
            try:
                text = self.service.read_resource(uri)
            except ResourceNotFoundError as exc:
                return self._error_response(req_id, -32002, str(exc), data={"uri": uri})
            return self._result_response(
                req_id,
                {
                    "contents": [
                        {
                            "uri": uri,
                            "mimeType": "application/json",
                            "text": text,
                        }
                    ]
                },
            )

        return self._error_response(req_id, -32601, f"Method not found: {method}")

    def serve_streams(self, in_stream: TextIO, out_stream: TextIO) -> None:
        """Process newline-delimited JSON-RPC 2.0 messages until EOF."""
        while True:
            raw_line = in_stream.readline()
            if not raw_line:
                break
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                err_resp = self._error_response(None, -32700, f"Parse error: {exc.msg}")
                out_stream.write(json.dumps(err_resp, ensure_ascii=False) + "\n")
                out_stream.flush()
                continue

            resp = self.handle_message(msg)
            if resp is not None:
                out_stream.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out_stream.flush()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="palace.mcp_server",
        description="Zero-dependency CPU MCP stdio server for Mental Palace.",
    )
    parser.add_argument(
        "--palace-dir",
        default=os.environ.get("PALACE_DIR", "./palace_data"),
        help="Directory storing mental_palace.json and cold_store.json (env: PALACE_DIR).",
    )
    parser.add_argument(
        "--default-profile",
        choices=list(VALID_BUDGET_PROFILES),
        default="balanced_7b",
        help="Default context budget profile for palace_query.",
    )
    parser.add_argument(
        "--sleep-llm-base-url",
        default=os.environ.get("PALACE_SLEEP_LLM_BASE_URL"),
        help="Optional OpenAI-compatible/Ollama base URL for sleep conflict adjudication.",
    )
    parser.add_argument(
        "--sleep-llm-model",
        default=os.environ.get("PALACE_SLEEP_LLM_MODEL"),
        help="Optional model name for sleep conflict adjudication.",
    )
    parser.add_argument(
        "--storage",
        choices=list(VALID_STORAGE_MODES),
        default=os.environ.get("PALACE_STORAGE", "sqlite"),
        help="Persistence backend: 'sqlite' (default, WAL + FTS5), 'json', or 'auto' (env: PALACE_STORAGE).",
    )
    parser.add_argument(
        "--embed-model",
        default=os.environ.get("PALACE_EMBED_MODEL"),
        help="Optional opt-in dense embedding model for Hybrid FTS5+Dense RRF retrieval (env: PALACE_EMBED_MODEL).",
    )
    parser.add_argument(
        "--embed-base-url",
        default=os.environ.get("PALACE_EMBED_BASE_URL", "http://localhost:11434/v1"),
        help="Embedding endpoint base URL for opt-in Hybrid retrieval (env: PALACE_EMBED_BASE_URL).",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    api_key = os.environ.get("PALACE_SLEEP_LLM_API_KEY", "EMPTY")
    embed_api_key = os.environ.get("PALACE_EMBED_API_KEY", "EMPTY")
    service = PalaceMCPService(
        palace_dir=args.palace_dir,
        default_profile=args.default_profile,
        auto_save=True,
        sleep_llm_base_url=args.sleep_llm_base_url,
        sleep_llm_model=args.sleep_llm_model,
        sleep_llm_api_key=api_key,
        storage=args.storage,
        embed_model=args.embed_model,
        embed_base_url=args.embed_base_url,
        embed_api_key=embed_api_key,
    )
    server = MCPStdioServer(service)
    _log_stderr(
        f"Serving MCP stdio (profile={args.default_profile}, storage={args.storage}, "
        f"hybrid={bool(args.embed_model)}, dir={service.palace_dir})"
    )
    server.serve_streams(sys.stdin, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
