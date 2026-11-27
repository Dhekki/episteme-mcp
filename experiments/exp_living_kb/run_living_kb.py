#!/usr/bin/env python3
"""Experiment Living KB — Versioned Technical Documentation Benchmark Harness.

Evaluates Flat RAG (TF-IDF k=5 / k=8), BM25 (k=5), Recency-Boosted RAG (k=5),
optional Dense RAG (k=5), and Mental Palace across 4 token-budget profiles
(`P_compact_3b`, `P_balanced_7b`, `P_balanced_10k`, `P_full_cloud`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if os.path.join(ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "src"))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from palace import ColdChunk, ColdStore, FlatRAGBaseline, MentalPalace, PalaceQueryResult
from palace.cold_store import tokenize
from palace.llm_client import (
    ANSWER_CONTEXT_SYSTEM_PROMPT,
    EXTRACTION_SYSTEM_PROMPT,
    OpenAICompatibleClient,
    _normalize_scientific_text,
    _token_present,
    _trap_triggered_in_answer,
    parse_extracted_claims_json,
    score_answer_deterministic,
)
from experiments.exp_living_kb.corpus import (
    DEPRECATED_DOC_IDS,
    build_curated_living_palace,
    build_living_kb_store,
)

DEFAULT_BENCHMARK_PATH = os.path.join(os.path.dirname(__file__), "benchmark.json")
DEFAULT_OUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")


class RecencyRAGBaseline:
    """Honest timestamp-decay baseline: TF-IDF cosine * (0.55 + 0.45 * exp(-0.45 * (2026 - year)))."""

    def __init__(self, cold_store: ColdStore, reference_year: int = 2026) -> None:
        self.cold_store = cold_store
        self.reference_year = reference_year
        self._flat = FlatRAGBaseline(cold_store)

    def build_index(self) -> None:
        self._flat.build_index()

    def _recency_boost(self, doc_id: str) -> float:
        doc = self.cold_store.documents.get(doc_id)
        year = doc.published_year if (doc and doc.published_year is not None) else self.reference_year
        age = max(0, self.reference_year - year)
        return 0.55 + 0.45 * math.exp(-0.45 * age)

    def retrieve(self, query: str, top_k: int = 5) -> List[Tuple[ColdChunk, float]]:
        if self._flat._matrix is None or self._flat._idf is None or not self._flat._chunk_ids:
            self.build_index()
        if self._flat._matrix is None or self._flat._idf is None:
            return []

        from collections import Counter

        q_toks = tokenize(query)
        q_vec = np.zeros(len(self._flat._vocab), dtype=np.float32)
        for t, cnt in Counter(q_toks).items():
            if t in self._flat._vocab:
                col = self._flat._vocab[t]
                q_vec[col] = (1.0 + math.log(cnt)) * self._flat._idf[col]
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm == 0.0:
            bm25_hits = self.cold_store.search_bm25(query, top_k=max(top_k * 3, 15))
            rescored = [(ch, sc * self._recency_boost(ch.doc_id)) for ch, sc in bm25_hits]
            rescored.sort(key=lambda x: x[1], reverse=True)
            return rescored[:top_k]
        q_vec /= q_norm

        sims = self._flat._matrix @ q_vec
        boosted = np.zeros_like(sims)
        for idx, cid in enumerate(self._flat._chunk_ids):
            ch = self.cold_store.get_chunk(cid)
            boost = self._recency_boost(ch.doc_id) if ch is not None else 1.0
            boosted[idx] = sims[idx] * boost

        top_idx = np.argsort(-boosted)[:top_k]
        results: List[Tuple[ColdChunk, float]] = []
        for idx in top_idx:
            cid = self._flat._chunk_ids[int(idx)]
            ch = self.cold_store.get_chunk(cid)
            if ch is not None:
                results.append((ch, float(boosted[idx])))
        return results

    def format_context(self, query: str, top_k: int = 5) -> str:
        hits = self.retrieve(query, top_k=top_k)
        parts = ["=== RETRIEVED TEXT CHUNKS (RECENCY RAG) ==="]
        for ch, sc in hits:
            parts.append(f"--- [{ch.chunk_id} | score={sc:.3f}] ---\n{ch.text}")
        return "\n".join(parts)


class DenseRAGBaseline:
    """Optional pluggable dense embedding baseline (Ollama/OpenAI embeddings or sentence-transformers)."""

    def __init__(
        self,
        cold_store: ColdStore,
        embed_model: str = "",
        embed_base_url: str = "http://localhost:11434/v1",
        api_key: str = "EMPTY",
        timeout: int = 60,
    ) -> None:
        self.cold_store = cold_store
        self.embed_model = embed_model.strip()
        self.embed_base_url = embed_base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self._chunk_ids: List[str] = []
        self._matrix: Optional[np.ndarray] = None
        self._st_model: Any = None
        self.backend_name: str = ""

    def is_available(self) -> Tuple[bool, str]:
        if not self.embed_model:
            try:
                import sentence_transformers  # type: ignore # noqa: F401
            except ImportError:
                return (
                    False,
                    "no --embed-model specified and sentence_transformers is not installed",
                )
            return False, "no --embed-model specified"
        try:
            import sentence_transformers  # type: ignore # noqa: F401

            self.backend_name = f"sentence_transformers:{self.embed_model}"
            return True, self.backend_name
        except ImportError:
            pass
        # Probe HTTP endpoint lazily only if embed_model is provided
        self.backend_name = f"http_embeddings:{self.embed_model}@{self.embed_base_url}"
        return True, self.backend_name

    def _embed_texts(self, texts: List[str]) -> np.ndarray:
        if self._st_model is not None:
            vecs = self._st_model.encode(texts, normalize_embeddings=True)
            return np.asarray(vecs, dtype=np.float32)

        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            self._st_model = SentenceTransformer(self.embed_model)
            vecs = self._st_model.encode(texts, normalize_embeddings=True)
            return np.asarray(vecs, dtype=np.float32)
        except ImportError:
            pass

        # 1. OpenAI-compatible /v1/embeddings
        req_body = json.dumps({"model": self.embed_model, "input": texts}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.embed_base_url}/embeddings",
            data=req_body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            rows = sorted(data["data"], key=lambda item: item["index"])
            arr = np.asarray([row["embedding"] for row in rows], dtype=np.float32)
        except urllib.error.HTTPError:
            # 2. Ollama native /api/embed fallback
            root = re.sub(r"/v1/?$", "", self.embed_base_url)
            ollama_body = json.dumps({"model": self.embed_model, "input": texts}).encode("utf-8")
            ollama_req = urllib.request.Request(
                f"{root}/api/embed",
                data=ollama_body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(ollama_req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            arr = np.asarray(data["embeddings"], dtype=np.float32)

        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms

    def build_index(self) -> None:
        chunks = [c for c in self.cold_store.chunks.values() if c.section != "References"]
        self._chunk_ids = [c.chunk_id for c in chunks]
        if not chunks:
            return
        self._matrix = self._embed_texts([c.text for c in chunks])

    def retrieve(self, query: str, top_k: int = 5) -> List[Tuple[ColdChunk, float]]:
        if self._matrix is None or not self._chunk_ids:
            self.build_index()
        if self._matrix is None:
            return []
        q_vec = self._embed_texts([query])[0]
        sims = self._matrix @ q_vec
        top_idx = np.argsort(-sims)[:top_k]
        out: List[Tuple[ColdChunk, float]] = []
        for idx in top_idx:
            cid = self._chunk_ids[int(idx)]
            ch = self.cold_store.get_chunk(cid)
            if ch is not None:
                out.append((ch, float(sims[idx])))
        return out

    def format_context(self, query: str, top_k: int = 5) -> str:
        hits = self.retrieve(query, top_k=top_k)
        parts = ["=== RETRIEVED TEXT CHUNKS (DENSE RAG) ==="]
        for ch, sc in hits:
            parts.append(f"--- [{ch.chunk_id} | score={sc:.3f}] ---\n{ch.text}")
        return "\n".join(parts)


def format_bm25_context(store: ColdStore, query: str, top_k: int = 5) -> Tuple[str, List[ColdChunk]]:
    hits = store.search_bm25(query, top_k=top_k)
    parts = ["=== RETRIEVED TEXT CHUNKS (BM25) ==="]
    chunks: List[ColdChunk] = []
    for ch, sc in hits:
        chunks.append(ch)
        parts.append(f"--- [{ch.chunk_id} | score={sc:.3f}] ---\n{ch.text}")
    return "\n".join(parts), chunks


RERANKER_SYSTEM_PROMPT = """You are a precision search reranker for technical and scientific documentation.
Given a user QUESTION and numbered candidate passages (each showing doc_id, published_year, and an excerpt), select the top K passages that are most relevant, authoritative, and up-to-date for accurately answering the question.
Return ONLY valid JSON:
{"ranked_indices": [0, 3, 1, 4, 2]}
Order indices from most relevant to least relevant, returning exactly K unique valid integer indices."""


class HybridRRFBaseline:
    """Modern 2026 Hybrid RAG baseline: BM25 + Dense embeddings fused via Reciprocal Rank Fusion (RRF)."""

    def __init__(self, cold_store: ColdStore, dense: DenseRAGBaseline, rrf_k: int = 60) -> None:
        self.cold_store = cold_store
        self.dense = dense
        self.rrf_k = rrf_k

    def retrieve(self, query: str, top_k: int = 5, pool_k: int = 20) -> List[Tuple[ColdChunk, float]]:
        bm25_hits = self.cold_store.search_bm25(query, top_k=pool_k)
        dense_hits = self.dense.retrieve(query, top_k=pool_k)

        rrf_scores: Dict[str, float] = defaultdict(float)
        chunk_map: Dict[str, ColdChunk] = {}
        for rank, (ch, _) in enumerate(bm25_hits, 1):
            rrf_scores[ch.chunk_id] += 1.0 / (self.rrf_k + rank)
            chunk_map[ch.chunk_id] = ch
        for rank, (ch, _) in enumerate(dense_hits, 1):
            rrf_scores[ch.chunk_id] += 1.0 / (self.rrf_k + rank)
            chunk_map[ch.chunk_id] = ch

        ranked = sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [(chunk_map[cid], float(sc)) for cid, sc in ranked]

    def format_context(self, query: str, top_k: int = 5) -> Tuple[str, List[ColdChunk]]:
        hits = self.retrieve(query, top_k=top_k)
        parts = ["=== RETRIEVED TEXT CHUNKS (HYBRID BM25+DENSE RRF) ==="]
        chunks: List[ColdChunk] = []
        for ch, sc in hits:
            chunks.append(ch)
            parts.append(f"--- [{ch.chunk_id} | rrf={sc:.4f}] ---\n{ch.text}")
        return "\n".join(parts), chunks


class HybridRerankBaseline:
    """Modern 2026 production RAG baseline: Hybrid RRF candidate pool -> LLM Cross-Reranker top-K."""

    def __init__(
        self,
        cold_store: ColdStore,
        hybrid: HybridRRFBaseline,
        reranker_llm: Any,
        candidate_k: int = 15,
    ) -> None:
        self.cold_store = cold_store
        self.hybrid = hybrid
        self.reranker_llm = reranker_llm
        self.candidate_k = candidate_k

    def retrieve(self, query: str, top_k: int = 5) -> List[Tuple[ColdChunk, float]]:
        from palace.llm_client import parse_json_object

        candidates = self.hybrid.retrieve(query, top_k=self.candidate_k)
        if len(candidates) <= top_k:
            return candidates

        lines = [f"QUESTION: {query}", f"Select exactly K={top_k} best passage indices.", "", "CANDIDATES:"]
        for idx, (ch, _) in enumerate(candidates):
            doc = self.cold_store.documents.get(ch.doc_id)
            yr = doc.published_year if doc else None
            preview = re.sub(r"\s+", " ", ch.text).strip()[:420]
            lines.append(f"[{idx}] doc={ch.doc_id} | year={yr} | {preview}")

        picked: List[int] = []
        try:
            raw = self.reranker_llm.generate(
                RERANKER_SYSTEM_PROMPT,
                "\n".join(lines),
                max_new_tokens=128,
                temperature=0.0,
            )
            obj = parse_json_object(raw)
            raw_idxs = obj.get("ranked_indices", [])
            if isinstance(raw_idxs, list):
                for item in raw_idxs:
                    try:
                        i = int(item)
                    except (TypeError, ValueError):
                        continue
                    if 0 <= i < len(candidates) and i not in picked:
                        picked.append(i)
                    if len(picked) >= top_k:
                        break
        except Exception:
            picked = []

        # Backfill cleanly from RRF order if reranker returned fewer than top_k valid indices
        for i in range(len(candidates)):
            if len(picked) >= top_k:
                break
            if i not in picked:
                picked.append(i)

        return [(candidates[i][0], 1.0 / (rank + 1)) for rank, i in enumerate(picked[:top_k])]

    def format_context(self, query: str, top_k: int = 5) -> Tuple[str, List[ColdChunk]]:
        hits = self.retrieve(query, top_k=top_k)
        parts = ["=== RETRIEVED TEXT CHUNKS (HYBRID RRF + LLM RERANKER) ==="]
        chunks: List[ColdChunk] = []
        for ch, sc in hits:
            chunks.append(ch)
            parts.append(f"--- [{ch.chunk_id} | rerank={sc:.3f}] ---\n{ch.text}")
        return "\n".join(parts), chunks


def retrieve_palace_context(
    palace: MentalPalace,
    query: str,
    budget_profile: str = "balanced_7b",
    *,
    max_chars: Optional[int] = None,
    lazy_read_chunks: Optional[int] = None,
    max_claims: Optional[int] = None,
    include_cold_excerpts: bool = True,
    include_historical: bool = True,
    use_epistemic_weights: bool = True,
    use_dual_passage_graph: bool = True,
) -> Tuple[PalaceQueryResult, str]:
    """Retrieve Mental Palace context under a named ContextBudgetProfile."""
    return palace.retrieve_context(
        query,
        budget_profile=budget_profile,
        max_chars=max_chars,
        lazy_read_chunks=lazy_read_chunks,
        max_claims=max_claims,
        include_cold_excerpts=include_cold_excerpts,
        include_historical=include_historical,
        use_epistemic_weights=use_epistemic_weights,
        use_dual_passage_graph=use_dual_passage_graph,
    )


def strip_outdated_guardrails(ctx: str) -> str:
    """Remove `OUTDATED / SUPERSEDED (...)` guardrail lines so active prose is evaluated cleanly."""
    lines = ctx.splitlines()
    kept: List[str] = []
    skipping_outdated = False
    for line in lines:
        if line.startswith("OUTDATED / SUPERSEDED"):
            skipping_outdated = True
            continue
        if skipping_outdated:
            if line.startswith("  - [") or not line.strip():
                continue
            skipping_outdated = False
        kept.append(line)
    return "\n".join(kept)


def extract_cold_excerpts_text(ctx: str) -> str:
    """Return only the cold-excerpt portion of a Palace context (or full text for chunk-only RAG)."""
    marker = "=== COLD NOTEBOOK EXCERPTS"
    idx = ctx.find(marker)
    if idx != -1:
        return ctx[idx:]
    if "=== MENTAL PALACE BRIEFING ===" in ctx:
        return ""
    return ctx


def raw_trap_hits(text: str, forbidden_traps: List[str]) -> List[str]:
    """Negation-unaware lexical check for forbidden trap presence inside raw text/excerpts."""
    norm = _normalize_scientific_text(text)
    hits: List[str] = []
    for trap in forbidden_traps:
        t_norm = _normalize_scientific_text(trap.strip())
        words = t_norm.split()
        if len(words) <= 2:
            if re.search(rf"(?<![a-z0-9]){re.escape(t_norm)}(?![a-z0-9])", norm):
                hits.append(trap)
        else:
            tokens = [
                t for t in re.findall(r"[a-z0-9µδ\.\-]+", t_norm)
                if len(t) >= 3 or any(ch.isdigit() for ch in t)
            ]
            if tokens and all(_token_present(tok, norm) for tok in tokens):
                hits.append(trap)
    return hits


def build_llm_extracted_palace(store: ColdStore, llm: OpenAICompatibleClient) -> MentalPalace:
    """Optional `--extract-with-llm` mode extracting claims from all ColdStore chunks."""
    palace = MentalPalace(store)
    chunks = list(store.chunks.values())
    total_chunks = len(chunks)
    t0 = time.perf_counter()
    print(
        f"[extract] Extracting claims from {total_chunks} chunks across {len(store.documents)} docs "
        f"using {llm.model_name}...",
        flush=True,
    )
    for idx, ch in enumerate(chunks, 1):
        raw = llm.generate(
            EXTRACTION_SYSTEM_PROMPT,
            f"doc_id: {ch.doc_id}\nchunk_id: {ch.chunk_id}\nsection: {ch.section}\n\nEXCERPT:\n{ch.text}",
            max_new_tokens=512,
            temperature=0.0,
        )
        for item in parse_extracted_claims_json(raw):
            cause = str(item.get("cause", "")).strip()
            effect = str(item.get("effect", "")).strip()
            if not cause or not effect:
                continue
            try:
                pol = int(item.get("polarity", 1))
                if pol not in (-1, 0, 1):
                    pol = 1
                conf = min(1.0, max(0.05, float(item.get("confidence", 0.8))))
                conds = list(item.get("boundary_conditions", []) or [])
                palace.propose_claim(
                    cause_name=cause,
                    relation=str(item.get("relation", "causes")),
                    effect_name=effect,
                    evidence_ptrs=[ch.chunk_id],
                    polarity=pol,
                    mechanism=str(item.get("mechanism", "")),
                    boundary_conditions=conds,
                    quantitative_note=str(item.get("quantitative_note", "")),
                    confidence=conf,
                )
            except Exception:
                continue
        if idx == 1 or idx % 5 == 0 or idx == total_chunks:
            print(
                f"[extract] chunk {idx}/{total_chunks} ({ch.doc_id}) | claims={len(palace.claims)} "
                f"| {time.perf_counter() - t0:.1f}s",
                flush=True,
            )
    print(f"[extract] Running sleep_consolidate(llm) on {len(palace.claims)} raw claims...", flush=True)
    consol = palace.sleep_consolidate(llm=llm)
    st = palace.stats()
    print(
        f"[extract] Done in {time.perf_counter() - t0:.1f}s | stats={st} | consolidation={consol}",
        flush=True,
    )
    return palace


def _load_questions(benchmark_path: str) -> List[Dict[str, Any]]:
    with open(benchmark_path, "r", encoding="utf-8") as f:
        return list(json.load(f)["questions"])


def _aggregate_rows(system_name: str, rows: List[Dict[str, Any]], is_cpu_eval: bool) -> Dict[str, Any]:
    n = max(1, len(rows))
    avg_fact = sum(r["fact_recall"] for r in rows) / n
    avg_net = sum(r["net_score"] for r in rows) / n
    avg_chars = sum(r["context_chars"] for r in rows) / n
    est_tokens = avg_chars / 4.0
    k_tokens = max(0.05, avg_chars / 4000.0)
    pareto_eff = avg_net / k_tokens

    by_cat: Dict[str, Dict[str, Any]] = {}
    cat_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        cat_groups[r["category"]].append(r)
    for cat, items in sorted(cat_groups.items()):
        cn = max(1, len(items))
        by_cat[cat] = {
            "count": len(items),
            "fact_recall": round(sum(x["fact_recall"] for x in items) / cn, 4),
            "net_score": round(sum(x["net_score"] for x in items) / cn, 4),
            "trap_rate": round(sum(1 for x in items if x["traps_count"] > 0) / cn, 4),
        }

    summary: Dict[str, Any] = {
        "system": system_name,
        "num_questions": len(rows),
        "avg_fact_recall": round(avg_fact, 4),
        "avg_net_score": round(avg_net, 4),
        "trap_rate": round(sum(1 for r in rows if r["traps_count"] > 0) / n, 4),
        "total_traps": sum(r["traps_count"] for r in rows),
        "avg_context_chars": round(avg_chars, 1),
        "est_tokens": round(est_tokens, 1),
        "net_score_per_1k_tokens": round(pareto_eff, 4),
        "by_category": by_cat,
    }
    if is_cpu_eval:
        summary["cold_excerpt_raw_trap_rate"] = round(
            sum(1 for r in rows if r.get("cold_raw_traps_count", 0) > 0) / n, 4
        )
        summary["raw_context_trap_rate"] = round(
            sum(1 for r in rows if r.get("full_raw_traps_count", 0) > 0) / n, 4
        )
        summary["superseded_chunk_leak_rate"] = round(
            sum(1 for r in rows if r.get("superseded_chunks_count", 0) > 0) / n, 4
        )
    summary["rows"] = rows
    return summary


def _retrieve_for_all_systems(
    store: ColdStore,
    palace: MentalPalace,
    questions: List[Dict[str, Any]],
    *,
    embed_model: str = "",
    embed_base_url: str = "http://localhost:11434/v1",
    reranker_llm: Optional[Any] = None,
) -> Tuple[Dict[str, List[Dict[str, Any]]], List[str]]:
    """Build baseline indices once and return retrieved contexts + chunk provenance per system."""
    notes: List[str] = []
    flat = FlatRAGBaseline(store)
    flat.build_index()

    recency = RecencyRAGBaseline(store, reference_year=2026)
    recency.build_index()

    dense = DenseRAGBaseline(store, embed_model=embed_model, embed_base_url=embed_base_url)
    dense_ok, dense_reason = dense.is_available()
    if dense_ok:
        try:
            dense.build_index()
        except Exception as exc:
            dense_ok = False
            dense_reason = f"embedding endpoint unavailable ({exc})"
    if not dense_ok:
        notes.append(f"[B4_dense_rag_k5 / B5_hybrid_rrf_k5] Skipped: {dense_reason}.")

    hybrid = HybridRRFBaseline(store, dense) if dense_ok else None
    hybrid_rerank = (
        HybridRerankBaseline(store, hybrid, reranker_llm, candidate_k=15)
        if (hybrid is not None and reranker_llm is not None)
        else None
    )

    palace_configs: List[Tuple[str, str, Optional[int]]] = [
        ("P_compact_3b", "compact_3b", None),
        ("P_balanced_7b", "balanced_7b", None),
        ("P_balanced_10k", "balanced_7b", 10000),
        ("P_full_cloud", "full_cloud", None),
    ]

    per_system_inputs: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for q in questions:
        query = q["question"]

        # B1_tfidf_k5 & B1_tfidf_k8
        for sys_name, k in (("B1_tfidf_k5", 5), ("B1_tfidf_k8", 8)):
            hits = flat.retrieve(query, top_k=k)
            chunks = [ch for ch, _ in hits]
            ctx = flat.format_context(query, top_k=k)
            per_system_inputs[sys_name].append({"q": q, "ctx": ctx, "chunks": chunks})

        # B2_bm25_k5
        bm25_ctx, bm25_chunks = format_bm25_context(store, query, top_k=5)
        per_system_inputs["B2_bm25_k5"].append({"q": q, "ctx": bm25_ctx, "chunks": bm25_chunks})

        # B3_recency_rag_k5
        rec_hits = recency.retrieve(query, top_k=5)
        rec_ctx = recency.format_context(query, top_k=5)
        per_system_inputs["B3_recency_rag_k5"].append(
            {"q": q, "ctx": rec_ctx, "chunks": [ch for ch, _ in rec_hits]}
        )

        # B4_dense_rag_k5 & B5_hybrid_rrf_k5 & B6_hybrid_rerank_k5 (optional when dense embeddings available)
        if dense_ok and hybrid is not None:
            d_hits = dense.retrieve(query, top_k=5)
            d_ctx = dense.format_context(query, top_k=5)
            per_system_inputs["B4_dense_rag_k5"].append(
                {"q": q, "ctx": d_ctx, "chunks": [ch for ch, _ in d_hits]}
            )
            h_ctx, h_chunks = hybrid.format_context(query, top_k=5)
            per_system_inputs["B5_hybrid_rrf_k5"].append(
                {"q": q, "ctx": h_ctx, "chunks": h_chunks}
            )
            if hybrid_rerank is not None:
                hr_ctx, hr_chunks = hybrid_rerank.format_context(query, top_k=5)
                per_system_inputs["B6_hybrid_rerank_k5"].append(
                    {"q": q, "ctx": hr_ctx, "chunks": hr_chunks}
                )

        # Mental Palace profiles
        for sys_name, profile, cap in palace_configs:
            res, p_ctx = retrieve_palace_context(palace, query, budget_profile=profile, max_chars=cap)
            per_system_inputs[sys_name].append(
                {"q": q, "ctx": p_ctx, "chunks": list(res.lazy_cold_chunks), "palace_res": res}
            )

    return per_system_inputs, notes


def run_cpu_eval(
    store: ColdStore,
    palace: MentalPalace,
    questions: List[Dict[str, Any]],
    *,
    embed_model: str = "",
    embed_base_url: str = "http://localhost:11434/v1",
) -> Dict[str, Any]:
    """Run deterministic, zero-LLM retrieval & trap-suppression Pareto evaluation."""
    t0 = time.perf_counter()
    per_system_inputs, notes = _retrieve_for_all_systems(
        store, palace, questions, embed_model=embed_model, embed_base_url=embed_base_url
    )

    systems_report: Dict[str, Dict[str, Any]] = {}
    ordered_names = [
        "B1_tfidf_k5",
        "B1_tfidf_k8",
        "B2_bm25_k5",
        "B3_recency_rag_k5",
        "B4_dense_rag_k5",
        "B5_hybrid_rrf_k5",
        "B6_hybrid_rerank_k5",
        "P_compact_3b",
        "P_balanced_7b",
        "P_balanced_10k",
        "P_full_cloud",
    ]
    for sys_name in ordered_names:
        items = per_system_inputs.get(sys_name)
        if not items:
            continue
        rows: List[Dict[str, Any]] = []
        for item in items:
            q = item["q"]
            ctx = item["ctx"]
            chunks: List[ColdChunk] = item["chunks"]

            active_ctx = strip_outdated_guardrails(ctx)
            sc = score_answer_deterministic(active_ctx, q["required_facts"], q["forbidden_traps"])
            cold_only = extract_cold_excerpts_text(ctx)
            cold_raw_traps = raw_trap_hits(cold_only, q["forbidden_traps"])
            full_raw_traps = raw_trap_hits(ctx, q["forbidden_traps"])
            superseded_chunks = [ch.chunk_id for ch in chunks if ch.doc_id in DEPRECATED_DOC_IDS]

            rows.append(
                {
                    "id": q["id"],
                    "category": q["category"],
                    "context_chars": len(ctx),
                    "fact_recall": sc["fact_recall"],
                    "matched_facts": sc["matched_facts"],
                    "triggered_traps": sc["triggered_traps"],
                    "traps_count": len(sc["triggered_traps"]),
                    "net_score": sc["net_score"],
                    "cold_raw_traps": cold_raw_traps,
                    "cold_raw_traps_count": len(cold_raw_traps),
                    "full_raw_traps": full_raw_traps,
                    "full_raw_traps_count": len(full_raw_traps),
                    "superseded_chunks": superseded_chunks,
                    "superseded_chunks_count": len(superseded_chunks),
                }
            )
        systems_report[sys_name] = _aggregate_rows(sys_name, rows, is_cpu_eval=True)

    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "mode": "cpu-eval",
        "corpus": {
            "documents": len(store.documents),
            "chunks": len(store.chunks),
            "palace_stats": palace.stats(),
        },
        "notes": notes,
        "elapsed_sec": elapsed,
        "systems": systems_report,
    }


def run_llm_eval(
    store: ColdStore,
    palace: MentalPalace,
    questions: List[Dict[str, Any]],
    llm: OpenAICompatibleClient,
    *,
    embed_model: str = "",
    embed_base_url: str = "http://localhost:11434/v1",
    skip_rerank: bool = False,
) -> Dict[str, Any]:
    """Run end-to-end LLM QA evaluation across all baselines and Palace budget profiles."""
    t0 = time.perf_counter()
    print(f"[llm-eval] Retrieving contexts for {len(questions)} questions...", flush=True)
    per_system_inputs, notes = _retrieve_for_all_systems(
        store,
        palace,
        questions,
        embed_model=embed_model,
        embed_base_url=embed_base_url,
        reranker_llm=(None if skip_rerank else llm),
    )
    print(
        f"[llm-eval] Retrieval complete in {time.perf_counter() - t0:.1f}s "
        f"({len(per_system_inputs)} systems).",
        flush=True,
    )

    systems_report: Dict[str, Dict[str, Any]] = {}
    total_sys = len(per_system_inputs)
    for sys_idx, (sys_name, items) in enumerate(per_system_inputs.items(), 1):
        sys_t0 = time.perf_counter()
        print(
            f"[llm-eval] [{sys_idx}/{total_sys}] Starting {sys_name} ({len(items)} questions)...",
            flush=True,
        )
        rows: List[Dict[str, Any]] = []
        for q_idx, item in enumerate(items, 1):
            q = item["q"]
            ctx = item["ctx"]
            ans = llm.generate(
                ANSWER_CONTEXT_SYSTEM_PROMPT,
                f"{ctx}\n\nQUESTION:\n{q['question']}",
                max_new_tokens=384,
                temperature=0.0,
            )
            sc = score_answer_deterministic(ans, q["required_facts"], q["forbidden_traps"])
            rows.append(
                {
                    "id": q["id"],
                    "category": q["category"],
                    "context_chars": len(ctx),
                    "answer": ans,
                    "fact_recall": sc["fact_recall"],
                    "matched_facts": sc["matched_facts"],
                    "triggered_traps": sc["triggered_traps"],
                    "traps_count": len(sc["triggered_traps"]),
                    "net_score": sc["net_score"],
                }
            )
            if q_idx % 8 == 0 and q_idx < len(items):
                print(
                    f"[llm-eval] [{sys_idx}/{total_sys}] {sys_name}: {q_idx}/{len(items)} done "
                    f"({time.perf_counter() - sys_t0:.1f}s)",
                    flush=True,
                )
        agg = _aggregate_rows(sys_name, rows, is_cpu_eval=False)
        systems_report[sys_name] = agg
        print(
            f"[llm-eval] [{sys_idx}/{total_sys}] Finished {sys_name} in {time.perf_counter() - sys_t0:.1f}s "
            f"| net_score={agg['avg_net_score']:.4f} | fact_recall={agg['avg_fact_recall']:.4f} "
            f"| trap_rate={agg['trap_rate']:.4f} | traps={agg['total_traps']}",
            flush=True,
        )

    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "mode": "llm-eval",
        "model": llm.model_name,
        "corpus": {
            "documents": len(store.documents),
            "chunks": len(store.chunks),
            "palace_stats": palace.stats(),
        },
        "notes": notes,
        "elapsed_sec": elapsed,
        "systems": systems_report,
    }


def format_pareto_markdown(report: Dict[str, Any]) -> str:
    """Render a crisp Markdown Pareto & category-breakdown table."""
    is_cpu = report.get("mode") == "cpu-eval"
    lines: List[str] = []
    if is_cpu:
        lines.append(
            "| System | Fact Recall | Net Score | Active Trap Rate | Cold-Excerpt Raw Trap | Full-Ctx Raw Trap | Avg Chars | Est Tokens | Net/1k Tok |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name, m in report["systems"].items():
            lines.append(
                f"| {name} | {m['avg_fact_recall']:.3f} | {m['avg_net_score']:.3f} | "
                f"{m['trap_rate']:.3f} | {m['cold_excerpt_raw_trap_rate']:.3f} | "
                f"{m['raw_context_trap_rate']:.3f} | {m['avg_context_chars']:.0f} | "
                f"{m['est_tokens']:.0f} | {m['net_score_per_1k_tokens']:.3f} |"
            )
    else:
        lines.append(
            "| System | Fact Recall | Net Score | Trap Rate | Total Traps | Avg Chars | Est Tokens | Net/1k Tok |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for name, m in report["systems"].items():
            lines.append(
                f"| {name} | {m['avg_fact_recall']:.3f} | {m['avg_net_score']:.3f} | "
                f"{m['trap_rate']:.3f} | {m['total_traps']} | {m['avg_context_chars']:.0f} | "
                f"{m['est_tokens']:.0f} | {m['net_score_per_1k_tokens']:.3f} |"
            )

    lines.append("")
    lines.append(
        "| System | superseded_rule (Net/Trap) | scoped_coexistence (Net/Trap) | evergreen_unchanged (Net/Trap) | multi_hop_migration (Net/Trap) |"
    )
    lines.append("|---|---:|---:|---:|---:|")
    for name, m in report["systems"].items():
        bc = m["by_category"]
        cats = ["superseded_rule", "scoped_coexistence", "evergreen_unchanged", "multi_hop_migration"]
        cells = [
            f"{bc.get(c, {}).get('net_score', 0.0):.3f} / {bc.get(c, {}).get('trap_rate', 0.0):.2f}"
            for c in cats
        ]
        lines.append(f"| {name} | {' | '.join(cells)} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Living KB (Helios Cloud Docs) Benchmark")
    parser.add_argument("--mode", choices=["cpu-eval", "llm-eval"], default="cpu-eval")
    parser.add_argument("--curated-palace", action="store_true", default=True, help="Use deterministic curated palace (default)")
    parser.add_argument("--extract-with-llm", action="store_true", help="Extract palace claims using LLM instead of curated palace")
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--api-key", default="EMPTY", help="API key, 'gcloud' for Vertex AI, or 'EMPTY' for local Ollama")
    parser.add_argument("--reasoning-effort", default="", help="Optional reasoning_effort (e.g. 'low', 'minimal', 'none') for thinking models")
    parser.add_argument("--extract-model", default="", help="Optional separate model for extraction/sleep (asymmetric architecture)")
    parser.add_argument("--extract-base-url", default="", help="Optional separate base URL for extraction/sleep")
    parser.add_argument("--extract-api-key", default="", help="Optional separate API key for extraction/sleep")
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--embed-model", default="", help="Optional dense embedding model name for B4/B5/B6")
    parser.add_argument("--embed-base-url", default="http://localhost:11434/v1")
    parser.add_argument("--skip-rerank", action="store_true", help="Skip B6_hybrid_rerank_k5 LLM reranker baseline")
    parser.add_argument("--report-tag", default="", help="Optional filename tag (e.g. 'vertex_g4_hydrogen') to avoid overwriting reports")
    parser.add_argument("--benchmark", default=DEFAULT_BENCHMARK_PATH)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    store = build_living_kb_store()
    questions = _load_questions(args.benchmark)

    qa_llm: Optional[OpenAICompatibleClient] = None
    ext_llm: Optional[OpenAICompatibleClient] = None

    def _make_qa_llm() -> OpenAICompatibleClient:
        return OpenAICompatibleClient(
            base_url=args.base_url,
            model_name=args.model,
            api_key=args.api_key,
            num_ctx=(args.num_ctx or None),
            seed=args.seed,
            reasoning_effort=(args.reasoning_effort or None),
        )

    if args.extract_with_llm:
        if args.extract_model:
            ext_llm = OpenAICompatibleClient(
                base_url=(args.extract_base_url or args.base_url),
                model_name=args.extract_model,
                api_key=(args.extract_api_key or args.api_key),
                num_ctx=(args.num_ctx or None),
                seed=args.seed,
                reasoning_effort=(args.reasoning_effort or None),
            )
            palace = build_llm_extracted_palace(store, ext_llm)
        else:
            qa_llm = _make_qa_llm()
            palace = build_llm_extracted_palace(store, qa_llm)
    else:
        palace = build_curated_living_palace(store)

    if args.mode == "cpu-eval":
        report = run_cpu_eval(
            store,
            palace,
            questions,
            embed_model=args.embed_model,
            embed_base_url=args.embed_base_url,
        )
    else:
        if qa_llm is None:
            qa_llm = _make_qa_llm()
        report = run_llm_eval(
            store,
            palace,
            questions,
            qa_llm,
            embed_model=args.embed_model,
            embed_base_url=args.embed_base_url,
            skip_rerank=args.skip_rerank,
        )
        report["token_usage"] = {
            "qa_model": qa_llm.model_name,
            "qa_calls": qa_llm.total_calls,
            "qa_prompt_tokens": qa_llm.total_prompt_tokens,
            "qa_completion_tokens": qa_llm.total_completion_tokens,
            "qa_reasoning_tokens": qa_llm.total_reasoning_tokens,
        }
        if ext_llm is not None:
            report["token_usage"].update(
                {
                    "extract_model": ext_llm.model_name,
                    "extract_calls": ext_llm.total_calls,
                    "extract_prompt_tokens": ext_llm.total_prompt_tokens,
                    "extract_completion_tokens": ext_llm.total_completion_tokens,
                    "extract_reasoning_tokens": ext_llm.total_reasoning_tokens,
                }
            )

    for note in report.get("notes", []):
        print(note)

    os.makedirs(args.out_dir, exist_ok=True)
    suffix = "_extracted" if args.extract_with_llm else ""
    tag = f"_{re.sub(r'[^a-zA-Z0-9._-]+', '_', args.report_tag.strip())}" if args.report_tag.strip() else ""
    out_path = os.path.join(args.out_dir, f"living_kb_{args.mode}{suffix}{tag}_report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"\n=== LIVING KB BENCHMARK ({args.mode}) | docs={report['corpus']['documents']} "
        f"| chunks={report['corpus']['chunks']} | time={report['elapsed_sec']}s ==="
    )
    print(format_pareto_markdown(report))
    if "token_usage" in report:
        print(f"\nToken usage: {report['token_usage']}")
    print(f"\nSaved report to {out_path}")


if __name__ == "__main__":
    main()
