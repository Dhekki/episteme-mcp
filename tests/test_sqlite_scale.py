"""Scale, lazy-loading, incremental UPSERT, and concurrency tests for SQLite + FTS5 persistence."""
from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from typing import List

import numpy as np
import pytest

from palace.cold_store import ColdStore
from palace.mcp_server import PalaceMCPService
from palace.mental_palace import MentalPalace
from palace.sqlite_store import (
    SQLITE_FILENAME,
    LazyChunkMapping,
    is_fts5_available,
    save_palace_sqlite,
)


def _make_corpus_store(num_docs: int, chunks_per_doc: int = 10) -> ColdStore:
    store = ColdStore()
    for i in range(num_docs):
        sections = []
        for j in range(chunks_per_doc):
            sections.append(
                f"Document_{i:04d} section_{j} pathway_alpha_{i % 17} "
                f"threshold {200 + i} kPa latency {15 + j} ms. " * 14
            )
        body = "\n\n".join(sections)
        store.ingest_text(
            doc_id=f"doc_{i:04d}",
            title=f"Study {i}",
            text=body,
            published_year=2025,
            chunk_words=100,
            overlap_words=10,
        )
    return store


def test_lazy_chunk_loading_and_bounded_lru_cache(tmp_path: Path) -> None:
    if not is_fts5_available():
        pytest.skip("SQLite FTS5 is not compiled in this environment")

    palace_dir = tmp_path / "lazy_300"
    store = _make_corpus_store(30, chunks_per_doc=10)
    assert len(store.chunks) >= 300
    expected_total = len(store.chunks)
    # Trim to exact 300 if slightly over, or build exact 300 chunks
    exact_store = ColdStore()
    for i in range(30):
        for j in range(10):
            did = f"lazy_{i:02d}_{j:02d}"
            exact_store.ingest_text(
                doc_id=did,
                title=f"Lazy Doc {did}",
                text=(
                    f"UniqueMarker_{i}_{j} regulatory cascade increases pressure "
                    f"to {100 + i * 10 + j} kPa in compartment_{i % 5}."
                ),
                published_year=2025,
            )
    assert len(exact_store.chunks) == 300

    palace = MentalPalace(exact_store)
    sample_doc = exact_store.documents["lazy_07_03"]
    sample_cid = sample_doc.chunk_ids[0]
    palace.propose_claim(
        cause_name="UniqueMarker_7_3 cascade",
        relation="increases",
        effect_name="compartment pressure",
        quantitative_note="173 kPa",
        evidence_ptrs=[sample_cid],
    )
    palace.save(str(palace_dir), storage="sqlite")

    loaded = MentalPalace.load(str(palace_dir))
    chunks = loaded.cold_store.chunks
    assert isinstance(chunks, LazyChunkMapping)
    assert len(chunks) == 300
    assert len(chunks._cache) == 0, "Reload must not preload chunk payloads into RAM"

    # Dict-compatibility checks without forcing full-table load
    assert sample_cid in chunks
    assert "nonexistent_chunk_id" not in chunks
    assert len(list(chunks.keys())) == 300
    assert len(chunks._cache) == 0

    # search_bm25 + get_chunk + palace.query()
    bm25_hits = loaded.cold_store.search_bm25("UniqueMarker_7_3 pressure 173 kPa", top_k=3)
    assert bm25_hits and bm25_hits[0][0].chunk_id == sample_cid

    fetched = loaded.cold_store.get_chunk(sample_cid)
    assert fetched is not None
    assert fetched.text == exact_store.chunks[sample_cid].text

    q_res = loaded.query("What does UniqueMarker_7_3 cascade do to compartment pressure?", lazy_read_chunks=3)
    assert q_res.active_claims
    assert any(ch.chunk_id == sample_cid for ch in q_res.lazy_cold_chunks)

    # Cache remains bounded and far smaller than full corpus
    assert 1 <= len(chunks._cache) <= chunks._max_cache
    assert len(chunks._cache) < 300

    # Batch prefetch get_many & LRU eviction bound
    small_lazy = LazyChunkMapping(str(palace_dir / SQLITE_FILENAME), chunk_ids=list(chunks.keys()), max_cache=8)
    try:
        batch_ids = list(chunks.keys())[:20]
        got = small_lazy.get_many(batch_ids[:5])
        assert len(got) == 5
        for cid in batch_ids:
            _ = small_lazy[cid]
        assert len(small_lazy._cache) == 8

        # __setitem__ dirty tracking survives cache eviction before save()
        new_doc = loaded.cold_store.ingest_text("new_dirty_doc", "Dirty Doc", "Transient dirty chunk text before save.")
        dirty_cid = new_doc.chunk_ids[0]
        assert dirty_cid in chunks._dirty_chunks
        loaded.save(str(palace_dir), storage="sqlite")
        assert dirty_cid not in chunks._dirty_chunks
        reloaded2 = MentalPalace.load(str(palace_dir))
        assert reloaded2.cold_store.get_chunk(dirty_cid).text == "Transient dirty chunk text before save."
    finally:
        small_lazy.close()


def test_lazy_search_dense_skips_chunk_texts_when_embeddings_cached(tmp_path: Path) -> None:
    if not is_fts5_available():
        pytest.skip("SQLite FTS5 is not compiled in this environment")

    palace_dir = tmp_path / "dense_lazy"
    embed_calls: List[int] = []

    def _stub_embedder(texts: List[str]) -> np.ndarray:
        embed_calls.append(len(texts))
        vecs = []
        for t in texts:
            v0 = 1.0 if ("alpha" in t.lower() or "query_alpha" in t.lower()) else 0.1
            v1 = 1.0 if "beta" in t.lower() else 0.1
            arr = np.array([v0, v1, 0.05], dtype=np.float32)
            arr /= np.linalg.norm(arr)
            vecs.append(arr)
        return np.stack(vecs, axis=0)

    store = ColdStore(embedder=_stub_embedder, embed_model_name="stub-dense")
    for i in range(25):
        tag = "alpha" if i == 12 else "beta"
        store.ingest_text(f"d_{i:02d}", f"Doc {i}", f"Content about {tag} pathway item {i}.")
    palace = MentalPalace(store)
    _ = store.search_dense("query_alpha", top_k=3)
    palace.save(str(palace_dir), storage="sqlite")

    embed_calls.clear()
    loaded = MentalPalace.load(str(palace_dir))
    loaded.cold_store.configure_embedder(_stub_embedder, model_name="stub-dense")
    assert isinstance(loaded.cold_store.chunks, LazyChunkMapping)
    assert len(loaded.cold_store.chunks._cache) == 0

    hits = loaded.cold_store.search_dense("query_alpha", top_k=2)
    assert hits and hits[0][0].doc_id == "d_12"
    # Only the query itself should be embedded; none of the 25 cached chunks should be re-embedded
    assert embed_calls == [1]
    # Only the top_k=2 winning chunks should have been fetched into the LRU cache
    assert len(loaded.cold_store.chunks._cache) == 2


def test_incremental_upsert_and_concept_deletion_on_sleep_consolidate(tmp_path: Path) -> None:
    palace_dir = tmp_path / "upsert_merge"
    store = ColdStore()
    doc = store.ingest_text(
        "bio_1",
        "Pressure Mechanics",
        "Growth-induced pressure (GIP) reaches 300 kPa under rigid confinement.",
    )
    ptr = doc.chunk_ids[0]
    palace = MentalPalace(store)

    palace.propose_claim("Mechanical confinement", "causes", "growth-induced pressure (GIP)", evidence_ptrs=[ptr])
    palace.propose_claim("Mechanical confinement", "causes", "GrowthInducedPressure", evidence_ptrs=[ptr])
    palace.propose_claim("Mechanical confinement", "causes", "growth-induced pressure increase", evidence_ptrs=[ptr])
    palace.save(str(palace_dir), storage="sqlite")

    loaded = MentalPalace.load(str(palace_dir))
    concepts_before = set(loaded.concepts.keys())
    claims_before = len(loaded.claims)
    assert len(concepts_before) >= 3

    report = loaded.sleep_consolidate()
    assert report["entities_merged"] >= 1
    assert report["claims_folded"] >= 1
    concepts_after = set(loaded.concepts.keys())
    removed_ids = concepts_before - concepts_after
    assert removed_ids, "Expected sleep_consolidate to remove merged concept IDs"

    loaded.save(str(palace_dir), storage="sqlite")

    # Verify directly in SQLite that merged concepts were deleted and claims/revision_log remain intact
    db_path = palace_dir / SQLITE_FILENAME
    con = sqlite3.connect(str(db_path))
    try:
        db_concept_ids = {row[0] for row in con.execute("SELECT concept_id FROM concepts").fetchall()}
        db_claim_count = con.execute("SELECT COUNT(*) FROM claims").fetchone()[0]
        db_rev_count = con.execute("SELECT COUNT(*) FROM revision_log").fetchone()[0]
    finally:
        con.close()

    assert db_concept_ids == concepts_after
    assert not (removed_ids & db_concept_ids)
    assert db_claim_count == len(loaded.claims)
    assert db_claim_count == claims_before
    assert db_rev_count == len(loaded.revision_log)
    assert db_rev_count >= 1

    reloaded = MentalPalace.load(str(palace_dir))
    assert set(reloaded.concepts.keys()) == concepts_after
    assert len(reloaded.claims) == len(loaded.claims)
    assert len(reloaded.revision_log) == len(loaded.revision_log)


def test_multithread_concurrent_sqlite_writes(tmp_path: Path) -> None:
    palace_dir = tmp_path / "concurrent_sqlite"
    # Initialize schema cleanly once, then blast 4 concurrent writers
    init_palace = MentalPalace(ColdStore())
    init_palace.cold_store.ingest_text("seed_doc", "Seed", "Initial seed document for concurrent test.")
    init_palace.save(str(palace_dir), storage="sqlite")

    errors: List[BaseException] = []
    barrier = threading.Barrier(4)
    docs_per_thread = 5

    def _worker(tid: int) -> None:
        try:
            barrier.wait(timeout=10.0)
            for k in range(docs_per_thread):
                doc_id = f"worker_{tid}_doc_{k}"
                svc = PalaceMCPService(
                    palace_dir=str(palace_dir),
                    default_profile="compact_3b",
                    storage="sqlite",
                )
                svc.remember(
                    doc_id=doc_id,
                    title=f"Worker {tid} Doc {k}",
                    text=f"Thread_{tid} observation_{k} reports flux {100 + tid * 10 + k} units.",
                    claims=[
                        {
                            "cause": f"Thread_{tid}_input_{k}",
                            "relation": "produces",
                            "effect": f"Thread_{tid}_flux_{k}",
                            "quantitative_note": f"{100 + tid * 10 + k} units",
                        }
                    ],
                )
        except BaseException as exc:  # pragma: no cover - captured for assertion
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60.0)

    assert not errors, f"Concurrent SQLite writes raised errors: {errors}"

    reloaded = MentalPalace.load(str(palace_dir))
    expected_docs = 1 + 4 * docs_per_thread
    assert len(reloaded.cold_store.documents) == expected_docs
    for tid in range(4):
        for k in range(docs_per_thread):
            assert f"worker_{tid}_doc_{k}" in reloaded.cold_store.documents

    # Also test raw save_palace_sqlite contention directly from 4 threads
    raw_dir = tmp_path / "concurrent_raw_sqlite"
    MentalPalace(ColdStore()).save(str(raw_dir), storage="sqlite")
    raw_errors: List[BaseException] = []
    raw_barrier = threading.Barrier(4)

    def _raw_worker(tid: int) -> None:
        try:
            raw_barrier.wait(timeout=10.0)
            for k in range(4):
                p = MentalPalace(ColdStore())
                d = p.cold_store.ingest_text(
                    f"raw_{tid}_{k}",
                    f"Raw {tid} {k}",
                    f"Direct save_palace_sqlite write from thread {tid} step {k}.",
                )
                p.propose_claim(f"Src_{tid}_{k}", "triggers", f"Dst_{tid}_{k}", evidence_ptrs=[d.chunk_ids[0]])
                save_palace_sqlite(p, str(raw_dir))
        except BaseException as exc:  # pragma: no cover
            raw_errors.append(exc)

    raw_threads = [threading.Thread(target=_raw_worker, args=(i,)) for i in range(4)]
    for t in raw_threads:
        t.start()
    for t in raw_threads:
        t.join(timeout=60.0)

    assert not raw_errors, f"Concurrent save_palace_sqlite raised errors: {raw_errors}"
    raw_loaded = MentalPalace.load(str(raw_dir))
    assert len(raw_loaded.cold_store.documents) == 16
    assert len(raw_loaded.cold_store.chunks) == 16
    assert len(raw_loaded.claims) == 16


def test_scale_benchmark_reload_and_incremental_save(tmp_path: Path) -> None:
    if not is_fts5_available():
        pytest.skip("SQLite FTS5 is not compiled in this environment")

    palace_dir = tmp_path / "scale_1500"
    store = _make_corpus_store(150, chunks_per_doc=10)
    assert len(store.chunks) >= 1500
    palace = MentalPalace(store)
    palace.save(str(palace_dir), storage="sqlite")

    t0 = time.perf_counter()
    loaded = MentalPalace.load(str(palace_dir))
    load_ms = (time.perf_counter() - t0) * 1000.0

    assert len(loaded.cold_store.chunks) == len(store.chunks)
    assert isinstance(loaded.cold_store.chunks, LazyChunkMapping)
    assert len(loaded.cold_store.chunks._cache) == 0

    # Incremental +1 doc save without touching already-synced chunks
    loaded.cold_store.ingest_text(
        "doc_incremental_new",
        "Incremental Update",
        "Incremental delta token delta_z99_marker verifies fast O(delta) save.",
        published_year=2026,
    )
    t1 = time.perf_counter()
    loaded.save(str(palace_dir), storage="sqlite")
    save_ms = (time.perf_counter() - t1) * 1000.0

    print(
        f"\n[scale-benchmark] chunks={len(loaded.cold_store.chunks)} "
        f"load_ms={load_ms:.2f} inc_save_ms={save_ms:.2f} "
        f"cache_after_load=0"
    )

    assert load_ms < 150.0, f"Reload took {load_ms:.2f} ms (expected < 150 ms)"
    assert save_ms < 50.0, f"Incremental +1 doc save took {save_ms:.2f} ms (expected < 50 ms)"

    hits = loaded.cold_store.search_bm25("delta_z99_marker", top_k=3)
    assert hits and hits[0][0].doc_id == "doc_incremental_new"
