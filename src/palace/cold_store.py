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
from collections import Counter
from typing import Dict, Iterable, List, Optional, Tuple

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


class ColdStore:
    """Immutable append-only store of raw documents and chunks with O(1) pointer dereferencing."""

    def __init__(self) -> None:
        self.documents: Dict[str, ColdDocument] = {}
        self.chunks: Dict[str, ColdChunk] = {}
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
        seen = set()
        out: List[ColdChunk] = []
        for cid in chunk_ids:
            if cid not in seen and cid in self.chunks:
                seen.add(cid)
                out.append(self.chunks[cid])
        return out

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
            from .sqlite_store import search_fts5_bm25

            fts_hits = search_fts5_bm25(
                self._sqlite_path,
                q_tokens,
                top_k=top_k,
                exclude_sections=exclude_sections,
            )
            if fts_hits:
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
