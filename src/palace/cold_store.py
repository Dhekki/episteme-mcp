"""Cold Lab Notebook (Layer D): immutable verbatim document store with pointer lookup & pure-Python BM25.

Design principle:
The Orchestrator intentionally 'forgets' verbatim details from active memory, keeping
only pointers (`chunk_id`). Whenever exact numbers, quotes, or verification are needed,
it dereferences those pointers in O(1) directly from this store.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from collections.abc import MutableMapping
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

from .schema import ColdChunk, ColdDocument

TOKEN_RE = re.compile(r"[a-zA-Z0-9_\u00c0-\u024f\u0370-\u03ff\u2206]+")

BM25_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "both", "but", "by", "can",
    "could", "did", "do", "does", "during", "exact", "for", "from", "had", "has",
    "have", "how", "if", "in", "into", "is", "it", "its", "of", "on", "or", "same",
    "should", "such", "than", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "those", "to", "under", "upon", "via", "vs", "was", "were", "what",
    "when", "where", "which", "who", "why", "will", "with", "would",
}


def tokenize(text: str) -> List[str]:
    """Tokenize scientific text with Greek/Math Delta normalization (e.g. ΔrcsB -> δrcsb + rcsb)."""
    # Normalize Unicode math increment (∆ \u2206) and Greek capital Delta (Δ \u0394) to lowercase δ
    norm = text.replace("\u2206", "\u03b4").replace("\u0394", "\u03b4")
    out: List[str] = []
    for raw in TOKEN_RE.findall(norm):
        tok = raw.lower()
        out.append(tok)
        if tok.startswith("\u03b4") and len(tok) >= 3:
            out.append(tok[1:])
    return out


class HttpEmbeddingClient:
    """Zero-dependency HTTP embedding client (OpenAI /v1/embeddings with Ollama /api/embed fallback)."""

    def __init__(
        self,
        model_name: str,
        base_url: str = "http://localhost:11434/v1",
        api_key: str = "EMPTY",
        timeout: int = 60,
    ) -> None:
        self.model_name = model_name.strip()
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def __call__(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        req_body = json.dumps({"model": self.model_name, "input": texts}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/embeddings",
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
            root = re.sub(r"/v1/?$", "", self.base_url)
            ollama_body = json.dumps({"model": self.model_name, "input": texts}).encode("utf-8")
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
        return (arr / norms).astype(np.float32)


class ColdStore:
    """Immutable append-only store of raw documents and chunks with O(1) pointer dereferencing."""

    def __init__(
        self,
        embedder: Optional[Callable[[List[str]], np.ndarray]] = None,
        embed_model_name: str = "",
    ) -> None:
        self.documents: Dict[str, ColdDocument] = {}
        self.chunks: MutableMapping[str, ColdChunk] = {}
        # Lightweight BM25 index structures (rebuilt cheaply in CPU)
        self._chunk_tokens: Dict[str, Counter] = {}
        self._chunk_lens: Dict[str, int] = {}
        self._doc_freq: Counter = Counter()
        self._avg_len: float = 0.0
        # Optional SQLite + FTS5 backing metadata (set transparently by sqlite_store)
        self._sqlite_path: Optional[str] = None
        self._sqlite_fts_enabled: bool = False
        self._sqlite_synced_docs: set = set()
        self._sqlite_synced_chunks: set = set()
        # Optional opt-in dense embeddings for Hybrid (FTS5/BM25 + Dense RRF) retrieval
        self.embedder: Optional[Callable[[List[str]], np.ndarray]] = embedder
        self.embed_model_name: str = embed_model_name or getattr(embedder, "model_name", "")
        self._chunk_embeddings: Dict[str, np.ndarray] = {}
        self._sqlite_synced_embeddings: set = set()

    def configure_embedder(
        self,
        embedder: Optional[Callable[[List[str]], np.ndarray]],
        model_name: str = "",
    ) -> None:
        """Attach or replace an opt-in embedding function for Hybrid RRF retrieval."""
        resolved_name = model_name or getattr(embedder, "model_name", "")
        if resolved_name != self.embed_model_name:
            self._chunk_embeddings.clear()
            self._sqlite_synced_embeddings.clear()
        self.embedder = embedder
        self.embed_model_name = resolved_name

    def ingest_text(
        self,
        doc_id: str,
        title: str,
        text: str,
        source: str = "",
        published_year: Optional[int] = None,
        chunk_words: int = 250,
        overlap_words: int = 40,
    ) -> ColdDocument:
        """Split a raw document into overlapping verbatim chunks and index them."""
        doc_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        words_with_spans = list(re.finditer(r"\S+", text))
        chunk_ids: List[str] = []

        if not words_with_spans:
            doc = ColdDocument(doc_id=doc_id, title=title, source=source, published_year=published_year, sha256=doc_hash)
            self.documents[doc_id] = doc
            return doc

        step = max(1, chunk_words - overlap_words)
        current_section = "Body"
        section_headings = ("Abstract", "Introduction", "Results", "Discussion", "Methods", "References")

        idx = 0
        chunk_num = 0
        while idx < len(words_with_spans):
            end_idx = min(len(words_with_spans), idx + chunk_words)
            start_char = words_with_spans[idx].start()
            end_char = words_with_spans[end_idx - 1].end()
            slice_text = text[start_char:end_char]

            # Lightweight section tracking
            for heading in section_headings:
                if re.search(rf"(?:^|\n)\s*{heading}\s*(?:\n|$)", slice_text):
                    current_section = heading

            chunk_id = f"{doc_id}::c{chunk_num:04d}"
            c_hash = hashlib.sha256(slice_text.encode("utf-8")).hexdigest()[:16]
            chunk = ColdChunk(
                chunk_id=chunk_id,
                doc_id=doc_id,
                section=current_section,
                start_char=start_char,
                end_char=end_char,
                text=slice_text,
                sha256=c_hash,
            )
            self._add_chunk(chunk)
            chunk_ids.append(chunk_id)
            chunk_num += 1
            if end_idx >= len(words_with_spans):
                break
            idx += step

        doc = ColdDocument(
            doc_id=doc_id,
            title=title,
            source=source,
            published_year=published_year,
            sha256=doc_hash,
            chunk_ids=chunk_ids,
        )
        self.documents[doc_id] = doc
        self._recompute_avg_len()
        return doc

    def _add_chunk(self, chunk: ColdChunk) -> None:
        if chunk.chunk_id in self.chunks:
            return
        self.chunks[chunk.chunk_id] = chunk
        toks = tokenize(chunk.text)
        counts = Counter(toks)
        self._chunk_tokens[chunk.chunk_id] = counts
        self._chunk_lens[chunk.chunk_id] = len(toks)
        for term in counts.keys():
            self._doc_freq[term] += 1

    def _recompute_avg_len(self) -> None:
        if not self._chunk_lens:
            self._avg_len = 0.0
        else:
            self._avg_len = sum(self._chunk_lens.values()) / len(self._chunk_lens)

    def has_chunk(self, chunk_id: str) -> bool:
        return chunk_id in self.chunks

    def get_chunk(self, chunk_id: str) -> Optional[ColdChunk]:
        """O(1) lazy dereferencing of a pointer from the Mental Palace."""
        return self.chunks.get(chunk_id)

    def get_chunks(self, chunk_ids: Iterable[str]) -> List[ColdChunk]:
        ordered_ids = [cid for cid in dict.fromkeys(chunk_ids) if cid in self.chunks]
        if not ordered_ids:
            return []
        get_many = getattr(self.chunks, "get_many", None)
        if callable(get_many):
            by_id = get_many(ordered_ids)
            return [by_id[cid] for cid in ordered_ids if cid in by_id]
        return [self.chunks[cid] for cid in ordered_ids]

    def search_bm25(
        self,
        query: str,
        top_k: int = 5,
        k1: float = 1.5,
        b: float = 0.75,
        exclude_sections: Tuple[str, ...] = ("References",),
    ) -> List[Tuple[ColdChunk, float]]:
        """Fast CPU BM25 search over cold chunks."""
        n_docs = len(self.chunks)
        if n_docs == 0:
            return []
        raw_q = tokenize(query)
        q_tokens = [t for t in raw_q if t not in BM25_STOPWORDS and len(t) > 1]
        if not q_tokens:
            q_tokens = raw_q
        if not q_tokens:
            return []

        avg_dl = self._avg_len or 1.0

        # Fast path: SQLite FTS5 native C BM25 when backed by an up-to-date FTS5 database
        if (
            self._sqlite_fts_enabled
            and self._sqlite_path
            and len(self._sqlite_synced_chunks) == len(self.chunks)
        ):
            from .sqlite_store import _search_fts5_bm25_checked

            fts_hits = _search_fts5_bm25_checked(
                self._sqlite_path,
                q_tokens,
                top_k=top_k,
                exclude_sections=exclude_sections,
            )
            if fts_hits is not None:
                if not fts_hits:
                    return []
                get_many = getattr(self.chunks, "get_many", None)
                if callable(get_many):
                    by_id = get_many([cid for cid, _ in fts_hits])
                    return [
                        (by_id[cid], sc)
                        for cid, sc in fts_hits
                        if cid in by_id
                    ]
                return [
                    (self.chunks[cid], sc)
                    for cid, sc in fts_hits
                    if cid in self.chunks
                ]

        # Ensure lazy Python token index is populated if chunks were loaded via SQLite fast-load
        if len(self._chunk_tokens) < len(self.chunks):
            for cid, ch in self.chunks.items():
                if cid not in self._chunk_tokens:
                    toks = tokenize(ch.text)
                    counts = Counter(toks)
                    self._chunk_tokens[cid] = counts
                    self._chunk_lens[cid] = len(toks)
                    for term in counts.keys():
                        self._doc_freq[term] += 1
            self._recompute_avg_len()
            avg_dl = self._avg_len or 1.0

        scores: List[Tuple[str, float]] = []
        for cid, tf_map in self._chunk_tokens.items():
            chunk = self.chunks[cid]
            if exclude_sections and chunk.section in exclude_sections:
                continue
            dl = self._chunk_lens[cid]
            score = 0.0
            for qt in q_tokens:
                tf = tf_map.get(qt, 0)
                if tf == 0:
                    continue
                df = self._doc_freq.get(qt, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + k1 * (1.0 - b + b * (dl / avg_dl))
                score += idf * (tf * (k1 + 1.0)) / denom
            if score > 0.0:
                scores.append((cid, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return [(self.chunks[cid], sc) for cid, sc in scores[:top_k]]

    def _ensure_chunk_embeddings(
        self,
        chunk_ids: List[str],
        batch_size: int = 32,
    ) -> None:
        if self.embedder is None:
            return
        missing = [cid for cid in chunk_ids if cid not in self._chunk_embeddings and cid in self.chunks]
        if not missing:
            return
        get_many = getattr(self.chunks, "get_many", None)
        for start in range(0, len(missing), batch_size):
            batch_ids = missing[start : start + batch_size]
            if callable(get_many):
                fetched = get_many(batch_ids)
                batch_texts = [fetched[cid].text for cid in batch_ids]
            else:
                batch_texts = [self.chunks[cid].text for cid in batch_ids]
            vecs = np.asarray(self.embedder(batch_texts), dtype=np.float32)
            if vecs.ndim == 1:
                vecs = vecs.reshape(1, -1)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            vecs = (vecs / norms).astype(np.float32)
            for cid, vec in zip(batch_ids, vecs):
                self._chunk_embeddings[cid] = vec

    def search_dense(
        self,
        query: str,
        top_k: int = 5,
        exclude_sections: Tuple[str, ...] = ("References",),
    ) -> List[Tuple[ColdChunk, float]]:
        """Opt-in dense semantic search over ColdStore chunks (returns [] if no embedder configured)."""
        if self.embedder is None or not self.chunks:
            return []
        if exclude_sections:
            get_excl = getattr(self.chunks, "get_excluded_ids_by_section", None)
            if callable(get_excl):
                excluded_ids = get_excl(exclude_sections)
                eligible_ids = [cid for cid in self.chunks.keys() if cid not in excluded_ids]
            else:
                eligible_ids = [
                    cid
                    for cid, ch in self.chunks.items()
                    if ch.section not in exclude_sections
                ]
        else:
            eligible_ids = list(self.chunks.keys())
        if not eligible_ids:
            return []
        self._ensure_chunk_embeddings(eligible_ids)
        valid_ids = [cid for cid in eligible_ids if cid in self._chunk_embeddings]
        if not valid_ids:
            return []
        q_arr = np.asarray(self.embedder([query]), dtype=np.float32)
        q_vec = q_arr[0] if q_arr.ndim == 2 else q_arr
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm == 0.0:
            return []
        q_vec = q_vec / q_norm

        mat = np.stack([self._chunk_embeddings[cid] for cid in valid_ids], axis=0)
        sims = mat @ q_vec
        top_idx = np.argsort(-sims)[:top_k]
        selected = [
            (valid_ids[int(idx)], float(sims[int(idx)]))
            for idx in top_idx
            if float(sims[int(idx)]) > 0.0
        ]
        if not selected:
            return []
        get_many = getattr(self.chunks, "get_many", None)
        if callable(get_many):
            by_id = get_many([cid for cid, _ in selected])
            return [(by_id[cid], sc) for cid, sc in selected if cid in by_id]
        return [(self.chunks[cid], sc) for cid, sc in selected]

    def search_hybrid(
        self,
        query: str,
        top_k: int = 5,
        rrf_k: int = 60,
        pool_k: int = 20,
        exclude_sections: Tuple[str, ...] = ("References",),
    ) -> List[Tuple[ColdChunk, float]]:
        """Hybrid FTS5/BM25 + opt-in Dense RRF search.

        When no embedder is configured, delegates directly to `search_bm25` (zero overhead).
        When an embedder is attached, fuses lexical FTS5/BM25 and dense cosine rankings via
        Reciprocal Rank Fusion (RRF), recovering pure-synonym and cross-language queries while
        preserving downstream Epistemic Passage Gating in MentalPalace.
        """
        if self.embedder is None:
            return self.search_bm25(query, top_k=top_k, exclude_sections=exclude_sections)

        effective_pool = max(pool_k, top_k * 2)
        bm25_hits = self.search_bm25(query, top_k=effective_pool, exclude_sections=exclude_sections)
        try:
            dense_hits = self.search_dense(query, top_k=effective_pool, exclude_sections=exclude_sections)
        except Exception:
            # Graceful fallback to lexical FTS5/BM25 if external embedding endpoint is unreachable
            return bm25_hits[:top_k]

        rrf_scores: Dict[str, float] = defaultdict(float)
        for rank, (ch, _) in enumerate(bm25_hits, 1):
            rrf_scores[ch.chunk_id] += 1.0 / (rrf_k + rank)
        for rank, (ch, _) in enumerate(dense_hits, 1):
            rrf_scores[ch.chunk_id] += 1.0 / (rrf_k + rank)

        ranked = sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [(self.chunks[cid], float(sc)) for cid, sc in ranked if cid in self.chunks]

    def save(self, path: str) -> None:
        abs_path = os.path.abspath(path)
        os.makedirs(os.path.dirname(abs_path), exist_ok=True)
        payload = {
            "documents": {k: v.to_dict() for k, v in self.documents.items()},
            "chunks": {k: v.to_dict() for k, v in self.chunks.items()},
        }
        tmp_path = f"{abs_path}.tmp.{os.getpid()}"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, abs_path)
        except Exception:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

    @classmethod
    def load(cls, path: str) -> "ColdStore":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        store = cls()
        for k, v in payload.get("documents", {}).items():
            store.documents[k] = ColdDocument.from_dict(v)
        for _, v in payload.get("chunks", {}).items():
            store._add_chunk(ColdChunk.from_dict(v))
        store._recompute_avg_len()
        return store
