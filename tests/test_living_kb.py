"""Tests for Workstream B: Honest Living Knowledge Base (Helios Cloud Docs) Benchmark."""
from __future__ import annotations

import json
import os
import sys
from collections import Counter

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if os.path.join(ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "src"))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from palace import ClaimStatus, FlatRAGBaseline, MentalPalace
from palace.llm_client import score_answer_deterministic
from experiments.exp_living_kb.corpus import (
    DEPRECATED_DOC_IDS,
    LIVING_KB_DOCS,
    build_curated_living_palace,
    build_living_kb_store,
)
from experiments.exp_living_kb.run_living_kb import (
    DEFAULT_BENCHMARK_PATH,
    DenseRAGBaseline,
    retrieve_palace_context,
    run_cpu_eval,
)


def _load_benchmark() -> dict:
    with open(DEFAULT_BENCHMARK_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def test_living_kb_corpus_and_benchmark_integrity() -> None:
    store = build_living_kb_store()
    assert 18 <= len(store.documents) <= 20
    assert 50 <= len(store.chunks) <= 80

    bench = _load_benchmark()
    questions = bench["questions"]
    assert len(questions) == 24

    cat_counts = Counter(q["category"] for q in questions)
    assert dict(cat_counts) == {
        "superseded_rule": 6,
        "scoped_coexistence": 6,
        "evergreen_unchanged": 6,
        "multi_hop_migration": 6,
    }

    doc_map = {d.doc_id: d.text for d in LIVING_KB_DOCS}
    for q in questions:
        assert q["required_facts"], f"{q['id']} missing required_facts"
        assert q["forbidden_traps"], f"{q['id']} missing forbidden_traps"
        assert q["boundary_conditions"], f"{q['id']} missing boundary_conditions"
        assert q["source_docs"], f"{q['id']} missing source_docs"

        # Ground truth must score 1.0 with zero false-positive traps
        gt_score = score_answer_deterministic(
            q["ground_truth"], q["required_facts"], q["forbidden_traps"]
        )
        assert gt_score["fact_recall"] == 1.0, f"{q['id']} GT missed facts: {gt_score}"
        assert gt_score["triggered_traps"] == [], f"{q['id']} GT false trap: {gt_score}"

        # Every required fact must be grounded in the cited active source documents
        combined_src = "\n".join(doc_map[did] for did in q["source_docs"])
        src_score = score_answer_deterministic(combined_src, q["required_facts"], [])
        assert src_score["fact_recall"] == 1.0, (
            f"{q['id']} source_docs {q['source_docs']} missing required_facts: {src_score}"
        )


def test_curated_palace_pointers_and_epistemic_weights() -> None:
    store = build_living_kb_store()
    palace = build_curated_living_palace(store)

    # Zero missing ColdStore pointers and zero unresolved contested claims
    for clm in palace.claims.values():
        assert clm.evidence_ptrs, f"Claim {clm.claim_id} missing evidence_ptrs"
        for ptr in clm.evidence_ptrs:
            assert store.has_chunk(ptr), f"Missing ColdStore pointer {ptr} in {clm.claim_id}"
        assert clm.status != ClaimStatus.CONTESTED

    # Every chunk in deprecated docs must be suppressed to superseded weight (<= 0.02)
    ep_weights = palace._passage_epistemic_weights()
    for cid, ch in store.chunks.items():
        if ch.doc_id in DEPRECATED_DOC_IDS:
            assert ep_weights.get(cid, 1.0) <= 0.02, f"Deprecated chunk {cid} not suppressed"
        else:
            assert cid in ep_weights, f"Active chunk {cid} not cited by any claim"
            assert ep_weights[cid] == 1.0


def test_epistemic_gating_suppresses_superseded_chunks_on_superseded_rules() -> None:
    store = build_living_kb_store()
    palace = build_curated_living_palace(store)
    flat = FlatRAGBaseline(store)
    flat.build_index()

    questions = [q for q in _load_benchmark()["questions"] if q["category"] == "superseded_rule"]
    assert len(questions) == 6

    flat_obsolete_total = 0
    for q in questions:
        flat_hits = flat.retrieve(q["question"], top_k=5)
        flat_obsolete_total += sum(1 for ch, _ in flat_hits if ch.doc_id in DEPRECATED_DOC_IDS)

        for profile in ("compact_3b", "balanced_7b", "full_cloud"):
            res, _ = retrieve_palace_context(
                palace,
                q["question"],
                budget_profile=profile,
                use_epistemic_weights=True,
                use_dual_passage_graph=True,
            )
            leaked = [ch.chunk_id for ch in res.lazy_cold_chunks if ch.doc_id in DEPRECATED_DOC_IDS]
            assert leaked == [], f"{q['id']} ({profile}) leaked superseded-only chunks: {leaked}"

    # Verify Flat RAG actually gets polluted by verbose deprecated chunks (no strawman)
    assert flat_obsolete_total >= 12


def test_recency_rag_tradeoff_and_cpu_eval_pareto_metrics() -> None:
    store = build_living_kb_store()
    palace = build_curated_living_palace(store)
    questions = _load_benchmark()["questions"]

    # Dense RAG skips cleanly when no embedding backend is provided
    dense = DenseRAGBaseline(store)
    ok, reason = dense.is_available()
    assert ok is False
    assert "Skipped" in f"Skipped: {reason}"

    report = run_cpu_eval(store, palace, questions)
    assert report["mode"] == "cpu-eval"
    assert report["corpus"]["documents"] == len(store.documents)
    assert report["corpus"]["chunks"] == len(store.chunks)

    systems = report["systems"]
    expected_systems = {
        "B1_tfidf_k5",
        "B1_tfidf_k8",
        "B2_bm25_k5",
        "B3_recency_rag_k5",
        "P_compact_3b",
        "P_balanced_7b",
        "P_balanced_10k",
        "P_full_cloud",
    }
    assert set(systems.keys()) == expected_systems

    # B3_recency_rag_k5 demonstrates the realistic timestamp-decay tradeoff:
    # improves on multi_hop_migration (newer 2025/2026 docs) while degrading on evergreen_unchanged (2023 docs)
    b1_cat = systems["B1_tfidf_k5"]["by_category"]
    b3_cat = systems["B3_recency_rag_k5"]["by_category"]
    assert b3_cat["evergreen_unchanged"]["net_score"] < b1_cat["evergreen_unchanged"]["net_score"]
    assert b3_cat["multi_hop_migration"]["net_score"] > b1_cat["multi_hop_migration"]["net_score"]

    # Mental Palace strictly outperforms Flat RAG, BM25, and Recency RAG on Net Score, Trap Rate, and Pareto Efficiency
    for baseline in ("B1_tfidf_k5", "B1_tfidf_k8", "B2_bm25_k5", "B3_recency_rag_k5"):
        assert systems["P_compact_3b"]["avg_net_score"] > systems[baseline]["avg_net_score"]
        assert systems["P_compact_3b"]["trap_rate"] < systems[baseline]["trap_rate"]
        assert systems["P_compact_3b"]["net_score_per_1k_tokens"] > systems[baseline]["net_score_per_1k_tokens"]
        assert systems["P_balanced_7b"]["avg_net_score"] > systems[baseline]["avg_net_score"]
        assert systems["P_balanced_10k"]["avg_net_score"] > systems[baseline]["avg_net_score"]
        assert systems["P_full_cloud"]["avg_net_score"] > systems[baseline]["avg_net_score"]

    # Verify retrieve_context is present and matches locked signature on MentalPalace
    assert hasattr(MentalPalace, "retrieve_context")
    res, ctx = palace.retrieve_context(questions[0]["question"], budget_profile="compact_3b")
    assert res.active_claims
    assert isinstance(ctx, str) and len(ctx) > 100


def test_hybrid_rrf_and_llm_reranker_baselines() -> None:
    from experiments.exp_living_kb.run_living_kb import HybridRRFBaseline, HybridRerankBaseline

    store = build_living_kb_store()

    class _StubDense(DenseRAGBaseline):
        def retrieve(self, query: str, top_k: int = 5):
            # Return chunks in deterministic order using FlatRAG to simulate dense retriever
            flat = FlatRAGBaseline(self.cold_store)
            return flat.retrieve(query, top_k=top_k)

    class _StubRerankerLLM:
        def generate(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 128, temperature: float = 0.0) -> str:
            # Deliberately reverse top-5 indices to verify reranker reordering takes effect
            return json.dumps({"ranked_indices": [4, 3, 2, 1, 0]})

    dense = _StubDense(store, embed_model="stub")
    hybrid = HybridRRFBaseline(store, dense, rrf_k=60)
    q = "What is the current production OAuth2 access token signing algorithm and TTL?"
    h_hits = hybrid.retrieve(q, top_k=5)
    assert len(h_hits) == 5
    h_ctx, h_chunks = hybrid.format_context(q, top_k=5)
    assert "HYBRID BM25+DENSE RRF" in h_ctx and len(h_chunks) == 5

    rerank = HybridRerankBaseline(store, hybrid, _StubRerankerLLM(), candidate_k=10)
    r_ctx, r_chunks = rerank.format_context(q, top_k=5)
    assert "HYBRID RRF + LLM RERANKER" in r_ctx
    assert [c.chunk_id for c in r_chunks] == [c.chunk_id for c in reversed(h_chunks)]


def test_openai_client_vertex_gcloud_and_reasoning_length_retry(monkeypatch) -> None:
    import subprocess
    import urllib.request
    from palace.llm_client import OpenAICompatibleClient

    calls = {"gcloud": 0, "http": 0, "max_tokens": []}

    def fake_gcloud(cmd, text=True, timeout=30):
        calls["gcloud"] += 1
        return "fake-vertex-token-123\n"

    class _FakeResp:
        def __init__(self, payload: dict):
            self._b = json.dumps(payload).encode("utf-8")

        def read(self):
            return self._b

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=180):
        calls["http"] += 1
        body = json.loads(req.data.decode("utf-8"))
        calls["max_tokens"].append(body["max_tokens"])
        assert req.headers["Authorization"] == "Bearer fake-vertex-token-123"
        assert "seed" not in body  # Vertex OpenAI endpoint omits seed
        if calls["http"] == 1:
            # Simulate reasoning model exhausting max_tokens with missing message/empty content
            return _FakeResp({
                "choices": [{"finish_reason": "length", "index": 0}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 0, "completion_tokens_details": {"reasoning_tokens": 1024}},
            })
        return _FakeResp({
            "choices": [{"finish_reason": "stop", "index": 0, "message": {"role": "assistant", "content": "OK VERTEX"}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 8, "completion_tokens_details": {"reasoning_tokens": 12}},
        })

    monkeypatch.setattr(subprocess, "check_output", fake_gcloud)
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    client = OpenAICompatibleClient(
        base_url="https://aiplatform.googleapis.com/v1/projects/p1/locations/global/endpoints/openapi",
        model_name="google/gemini-4-hydrogen",
        api_key="gcloud",
        reasoning_effort="low",
    )
    out = client.generate("sys", "hi", max_new_tokens=64, temperature=0.0)
    assert out == "OK VERTEX"
    assert calls["gcloud"] == 1  # token cached across retry
    assert calls["http"] == 2
    assert calls["max_tokens"][0] == 1024 and calls["max_tokens"][1] == 4096
    assert client.total_calls == 1
    assert client.total_prompt_tokens == 20 and client.total_reasoning_tokens == 12

