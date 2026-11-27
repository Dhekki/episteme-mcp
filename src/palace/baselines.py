"""Baseline B1: Standard Flat RAG (fixed chunks + BM25 / TF-IDF cosine, no graph, no sleep, no supersession)."""
from __future__ import annotations

import math
from collections import Counter
from typing import List, Tuple

import numpy as np

from .cold_store import ColdStore, tokenize
from .schema import ColdChunk


class FlatRAGBaseline:
    """Industry-standard flat chunk RAG baseline (B1) for fair head-to-head comparison."""

    def __init__(self, cold_store: ColdStore) -> None:
        self.cold_store = cold_store
        self._vocab: dict[str, int] = {}
        self._idf: Optional[np.ndarray] = None
        self._chunk_ids: List[str] = []
        self._matrix: Optional[np.ndarray] = None

    def build_index(self) -> None:
        chunks = [c for c in self.cold_store.chunks.values() if c.section != "References"]
        self._chunk_ids = [c.chunk_id for c in chunks]
        if not chunks:
            return
        tokenized = [tokenize(c.text) for c in chunks]
        df: Counter = Counter()
        for toks in tokenized:
            for t in set(toks):
                df[t] += 1
        self._vocab = {t: i for i, t in enumerate(sorted(df.keys()))}
        n_docs = len(chunks)
        n_vocab = len(self._vocab)
        self._idf = np.array(
            [math.log((1.0 + n_docs) / (1.0 + df[t])) + 1.0 for t in sorted(df.keys())],
            dtype=np.float32,
        )
        mat = np.zeros((n_docs, n_vocab), dtype=np.float32)
        for row_idx, toks in enumerate(tokenized):
            counts = Counter(toks)
            for t, cnt in counts.items():
                col = self._vocab[t]
                mat[row_idx, col] = (1.0 + math.log(cnt)) * self._idf[col]
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self._matrix = mat / norms

    def retrieve(self, query: str, top_k: int = 5) -> List[Tuple[ColdChunk, float]]:
        if self._matrix is None or self._idf is None or not self._chunk_ids:
            self.build_index()
        if self._matrix is None or self._idf is None:
            return []

        q_toks = tokenize(query)
        q_vec = np.zeros(len(self._vocab), dtype=np.float32)
        for t, cnt in Counter(q_toks).items():
            if t in self._vocab:
                col = self._vocab[t]
                q_vec[col] = (1.0 + math.log(cnt)) * self._idf[col]
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm == 0.0:
            return self.cold_store.search_bm25(query, top_k=top_k)
        q_vec /= q_norm

        sims = self._matrix @ q_vec
        top_idx = np.argsort(-sims)[:top_k]
        results: List[Tuple[ColdChunk, float]] = []
        for idx in top_idx:
            cid = self._chunk_ids[int(idx)]
            ch = self.cold_store.get_chunk(cid)
            if ch is not None:
                results.append((ch, float(sims[idx])))
        return results

    def format_context(self, query: str, top_k: int = 5) -> str:
        hits = self.retrieve(query, top_k=top_k)
        parts = ["=== RETRIEVED TEXT CHUNKS (FLAT RAG) ==="]
        for ch, sc in hits:
            parts.append(f"--- [{ch.chunk_id} | score={sc:.3f}] ---\n{ch.text}")
        return "\n".join(parts)
