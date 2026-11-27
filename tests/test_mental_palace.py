"""Unit & integration tests for Mental Palace v0 (CPU-only, zero GPU/API cost)."""
from __future__ import annotations

import json
import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from palace import (
    BUDGET_PROFILES,
    ClaimStatus,
    ColdStore,
    ContextBudgetProfile,
    FlatRAGBaseline,
    MentalPalace,
    resolve_budget_profile,
)
from palace.llm_client import OpenAICompatibleClient, parse_extracted_claims_json, score_answer_deterministic
from palace.mental_palace import QUANT_CUE_RE, EpistemicControllerError, extract_focused_snippet

NATURE_TXT = os.path.join(
    ROOT, "papers", "test_corpus", "nature_s41467-026-76492-6_bacterial_confinement.txt"
)
BENCHMARK_JSON = os.path.join(
    ROOT, "experiments", "exp0_bacterial_confinement", "benchmark.json"
)


def _load_nature_store() -> ColdStore:
    with open(NATURE_TXT, "r", encoding="utf-8") as f:
        raw = f.read()
    ref_idx = raw.find("\nReferences\n")
    store = ColdStore()
    store.ingest_text(
        doc_id="nature_2026",
        title="Bacterial growth under confinement",
        text=raw[:ref_idx],
        published_year=2026,
        chunk_words=250,
        overlap_words=40,
    )
    return store


def test_benchmark_integrity():
    with open(BENCHMARK_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)
    qs = data["questions"]
    assert len(qs) == 20
    cats = {q["category"] for q in qs}
    assert cats == {"factual", "causal_chain", "boundary_condition", "counterfactual", "belief_revision"}
    for q in qs:
        assert q["required_facts"], f"{q['id']} missing required_facts"
        assert q["forbidden_traps"], f"{q['id']} missing forbidden_traps"
        assert q["boundary_conditions"], f"{q['id']} missing boundary_conditions"


def test_cold_store_and_flat_rag_on_real_nature_paper():
    store = _load_nature_store()
    assert len(store.chunks) >= 40
    hits = store.search_bm25("overpressurization RcsB spectinomycin osmolyte", top_k=5)
    assert len(hits) == 5
    # Verify O(1) lazy pointer dereferencing
    cid = hits[0][0].chunk_id
    assert store.get_chunk(cid).text == hits[0][0].text

    rag = FlatRAGBaseline(store)
    rag.build_index()
    rag_hits = rag.retrieve("Does SlmA nucleoid occlusion regulate division arrest?", top_k=3)
    assert len(rag_hits) == 3
    assert any("slma" in ch.text.lower() for ch, _ in rag_hits)


def test_scl_controller_rejects_hallucinated_cold_pointers():
    store = ColdStore()
    store.ingest_text("doc1", "Test", "Confinement induces Rcs activation under nutrient perfusion.")
    palace = MentalPalace(store)

    with pytest.raises(EpistemicControllerError):
        palace.propose_claim(
            cause_name="Mechanical confinement",
            relation="activates",
            effect_name="Rcs pathway",
            evidence_ptrs=["doc1::c9999"],  # hallucinated pointer!
        )

    with pytest.raises(EpistemicControllerError):
        palace.propose_claim(
            cause_name="Mechanical confinement",
            relation="activates",
            effect_name="Rcs pathway",
            evidence_ptrs=[],
        )


def test_conflict_detection_supersession_and_selective_forgetting_ppr():
    store = ColdStore()
    doc = store.ingest_text(
        "paper",
        "Overpressurization vs Prior Model",
        "Prior models assumed halted protein synthesis stops pressure rise. "
        "New 2026 experiments with spectinomycin prove pre-existing enzymes keep synthesizing osmolytes, "
        "driving linear growth-induced pressure rise under continuous nutrient perfusion.",
    )
    ptr = doc.chunk_ids[0]
    palace = MentalPalace(store)

    # 1. Old belief enters Palace
    old_claim, _ = palace.propose_claim(
        cause_name="Halted protein synthesis",
        relation="causes",
        effect_name="Pressure build-up",
        polarity=-1,
        boundary_conditions=["Phase 3 confinement with nutrient perfusion"],
        evidence_ptrs=[ptr],
        confidence=0.85,
    )

    # 2. Contradictory 2026 experimental claim triggers automatic conflict detection
    new_claim, warns = palace.propose_claim(
        cause_name="Halted protein synthesis",
        relation="coexists_with",
        effect_name="Pressure build-up",
        polarity=1,
        mechanism="Pre-existing active enzymes keep producing small trapped osmolytes.",
        boundary_conditions=["Phase 3 confinement with nutrient perfusion"],
        quantitative_note="~300 kPa linear increase",
        evidence_ptrs=[ptr],
        confidence=0.95,
    )
    assert old_claim.status == ClaimStatus.CONTESTED
    assert new_claim.status == ClaimStatus.CONTESTED
    assert any("Epistemic conflict detected" in w for w in warns)

    # Curiosity frontier should rank the contested concept at the very top
    frontier = palace.curiosity_frontier(top_k=3)
    assert frontier[0]["uncertainty_score"] >= 1.5

    # 3. Evidence-gated supersession resolves conflict WITHOUT erasing audit history
    palace.supersede_claim(
        old_claim.claim_id,
        new_claim.claim_id,
        reason="Validated by spectinomycin translation inhibition and β-lactamase assay.",
    )
    assert old_claim.status == ClaimStatus.SUPERSEDED
    assert old_claim.superseded_by == new_claim.claim_id
    assert new_claim.status == ClaimStatus.ACTIVE

    # 4. Query Mental Palace: active claim appears in active_claims, old claim isolated in historical_claims
    res = palace.query("What happens to pressure build-up when protein synthesis halts?", lazy_read_chunks=2)
    assert any(c.claim_id == new_claim.claim_id for c in res.active_claims)
    assert all(c.claim_id != old_claim.claim_id for c in res.active_claims)
    assert any(c.claim_id == old_claim.claim_id for c in res.historical_claims)
    assert len(res.lazy_cold_chunks) == 1
    assert res.lazy_cold_chunks[0].chunk_id == ptr


def test_sleep_mdl_consolidation_and_persistence(tmp_path):
    store = ColdStore()
    doc1 = store.ingest_text("d1", "MG1655", "RcsB deletion causes inflated amorphous cells in Phase 3 overpressurization.")
    doc2 = store.ingest_text("d2", "UTI89", "Deleting rcsB in UPEC UTI89 also yields inflated amorphous cells in Phase 3.")
    palace = MentalPalace(store)

    # Insert two redundant observations across different chunks/strains
    palace.propose_claim(
        cause_name="rcsB deletion",
        relation="causes",
        effect_name="Inflated amorphous morphology",
        boundary_conditions=["Phase 3 overpressurization"],
        evidence_ptrs=[doc1.chunk_ids[0]],
        confidence=0.80,
    )
    palace.propose_claim(
        cause_name="rcsB deletion",
        relation="causes",
        effect_name="Inflated amorphous morphology",
        boundary_conditions=["Phase 3 overpressurization"],
        evidence_ptrs=[doc2.chunk_ids[0]],
        confidence=0.80,
    )

    report = palace.sleep_consolidate()
    assert report["active_claims_before"] == 2
    assert report["active_claims_after"] == 1
    assert report["claims_folded"] == 1
    assert report["mdl_compression_ratio"] == 0.25  # 1 folded out of (2 concepts + 2 claims)

    active = [c for c in palace.claims.values() if c.status == ClaimStatus.ACTIVE]
    assert len(active) == 1
    # Must retain BOTH ColdStore pointers after MDL compression and boost confidence via Noisy-OR (1 - 0.2*0.2 = 0.96)
    assert set(active[0].evidence_ptrs) == {doc1.chunk_ids[0], doc2.chunk_ids[0]}
    assert abs(active[0].confidence - 0.96) < 1e-3

    # Round-trip persistence (Colab checkpoint recovery)
    ckpt_dir = str(tmp_path / "palace_ckpt")
    palace.save(ckpt_dir)
    restored = MentalPalace.load(ckpt_dir)
    assert restored.stats() == palace.stats()
    assert restored.cold_store.get_chunk(doc2.chunk_ids[0]).text == store.get_chunk(doc2.chunk_ids[0]).text


def test_json_parser_and_deterministic_scorer():
    raw = '```json\n{"claims": [{"cause": "Confinement", "effect": "Overpressurization", "polarity": 1}]}\n```'
    parsed = parse_extracted_claims_json(raw)
    assert len(parsed) == 1
    assert parsed[0]["cause"] == "Confinement"

    good = score_answer_deterministic(
        "Under continuous nutrient perfusion, E. coli generates 300 kPa after 10 h inside 400 nm nanochannels.",
        required_facts=["300 kPa", "10 h", "400 nm"],
        forbidden_traps=["10 kPa", "starvation-driven"],
    )
    assert good["fact_recall"] == 1.0
    assert good["triggered_traps"] == []

    bad = score_answer_deterministic(
        "This is a starvation-driven effect generating only 10 kPa.",
        required_facts=["300 kPa", "10 h", "400 nm"],
        forbidden_traps=["10 kPa", "starvation-driven"],
    )
    assert bad["fact_recall"] == 0.0
    assert len(bad["triggered_traps"]) == 2


def test_sleep_entity_resolution_merges_camelcase_and_synonyms():
    store = ColdStore()
    doc = store.ingest_text("d1", "Bio", "Growth-induced pressure increases under confinement.")
    ptr = doc.chunk_ids[0]
    palace = MentalPalace(store)

    palace.propose_claim("Mechanical confinement", "causes", "growth-induced pressure (GIP)", evidence_ptrs=[ptr])
    palace.propose_claim("Mechanical confinement", "causes", "GrowthInducedPressure", evidence_ptrs=[ptr])
    palace.propose_claim("Mechanical confinement", "causes", "growth-induced pressure increase", evidence_ptrs=[ptr])

    report = palace.sleep_consolidate()
    assert report["entities_merged"] >= 1
    assert report["claims_folded"] >= 1
    assert report["mdl_compression_ratio"] > 0.0


def test_hub_damping_and_dual_passage_graph_prevents_star_collapse():
    store = ColdStore()
    # Create 8 generic chunks attached to a star-hub "confinement"
    generic_ptrs = []
    for i in range(8):
        d = store.ingest_text(f"gen_{i}", f"Gen {i}", f"Bacterial confinement effect number {i} in chamber walls.")
        generic_ptrs.append(d.chunk_ids[0])
    # Create 1 specific chunk about spectinomycin NOT yet extracted as a concept node
    spec_doc = store.ingest_text(
        "spec",
        "Spectinomycin Test",
        "Perfusing sub-MIC spectinomycin at Phase 2 blocks protein translation while growth-induced pressure keeps rising.",
    )
    palace = MentalPalace(store)
    for i, ptr in enumerate(generic_ptrs):
        palace.propose_claim("confinement", "causes", f"generic_effect_{i}", evidence_ptrs=[ptr])

    # Query asking specifically about spectinomycin under confinement:
    # Dual-Layer PPR + Hub Damping MUST retrieve the spectinomycin chunk rather than collapsing into the hub!
    res = palace.query(
        "What happens to growth-induced pressure when spectinomycin is perfused under confinement?",
        lazy_read_chunks=3,
        use_dual_passage_graph=True,
    )
    retrieved_ids = [c.chunk_id for c in res.lazy_cold_chunks]
    assert spec_doc.chunk_ids[0] in retrieved_ids


def test_format_context_enforces_strict_char_budget_and_focused_snippets():
    store = ColdStore()
    filler_a = " ".join(f"background_sentence_{i} describes routine chamber assembly." for i in range(45))
    target_mid = (
        "Under continuous nutrient perfusion, spectinomycin blocks de novo translation while pre-existing "
        "enzymes still generate ~300 kPa growth-induced pressure after 10 h in 400 nm nanochannels."
    )
    filler_b = " ".join(f"appendix_note_{i} lists buffer salts and microscope calibration." for i in range(45))
    long_text = f"{filler_a} {target_mid} {filler_b}"

    # Verify focused snippet centers directly on the query-relevant quantitative middle window
    snippet = extract_focused_snippet(
        long_text,
        focus_tokens={"spectinomycin", "pressure", "300", "kpa", "perfusion"},
        max_chars=420,
    )
    assert len(snippet) <= 420
    assert "spectinomycin" in snippet.lower()
    assert "300 kpa" in snippet.lower()

    # Build a palace with multiple chunks & claims and verify strict max_chars enforcement
    ptrs = []
    for k in range(5):
        d = store.ingest_text(f"doc_{k}", f"Paper {k}", long_text, chunk_words=1200, overlap_words=0)
        ptrs.append(d.chunk_ids[0])
    palace = MentalPalace(store)
    for k in range(10):
        palace.propose_claim(
            cause_name=f"Spectinomycin perturbation {k}",
            relation="coexists_with",
            effect_name=f"Growth-induced pressure {k}",
            mechanism="Pre-existing enzymes continue synthesizing small osmolytes linearly under nutrient perfusion.",
            boundary_conditions=["Phase 3 confinement", "continuous nutrient perfusion"],
            quantitative_note="~300 kPa after 10 h",
            evidence_ptrs=[ptrs[k % len(ptrs)]],
        )

    res = palace.query("How does spectinomycin affect growth-induced pressure?", lazy_read_chunks=4)
    for cap in (7200, 3200, 1400):
        ctx = palace.format_context_for_llm(res, include_cold_excerpts=True, max_chars=cap, max_claims=8, max_cold_chunks=3)
        assert len(ctx) <= cap
        assert "=== MENTAL PALACE BRIEFING ===" in ctx
        assert "300 kpa" in ctx.lower()


def test_epistemic_passage_gating_suppresses_superseded_only_cold_chunks():
    store = ColdStore()
    old_doc = store.ingest_text(
        "prior_2022",
        "Prior Model 2022",
        "Halted protein synthesis immediately stops growth-induced pressure build-up in confined bacteria.",
    )
    new_doc = store.ingest_text(
        "nature_2026",
        "Nature 2026",
        "Even when protein synthesis is halted by spectinomycin, pre-existing enzymes drive linear "
        "growth-induced pressure build-up up to 300 kPa via trapped osmolytes.",
    )
    palace = MentalPalace(store)
    old_c, _ = palace.propose_claim(
        cause_name="Halted protein synthesis",
        relation="causes",
        effect_name="Growth-induced pressure build-up",
        polarity=-1,
        boundary_conditions=["Phase 3 confinement"],
        evidence_ptrs=[old_doc.chunk_ids[0]],
        confidence=0.8,
    )
    new_c, _ = palace.propose_claim(
        cause_name="Halted protein synthesis",
        relation="coexists_with",
        effect_name="Growth-induced pressure build-up",
        polarity=1,
        boundary_conditions=["Phase 3 confinement"],
        quantitative_note="~300 kPa",
        evidence_ptrs=[new_doc.chunk_ids[0]],
        confidence=0.95,
    )
    palace.supersede_claim(old_c.claim_id, new_c.claim_id, reason="Superseded by 2026 spectinomycin experiment")

    res = palace.query(
        "Does halted protein synthesis stop growth-induced pressure build-up?",
        lazy_read_chunks=3,
        use_epistemic_weights=True,
        use_dual_passage_graph=True,
    )
    cold_ids = [c.chunk_id for c in res.lazy_cold_chunks]
    # Active 2026 passage must be retrieved; superseded-only 2022 passage must NOT sneak into lazy cold reads
    assert new_doc.chunk_ids[0] in cold_ids
    assert old_doc.chunk_ids[0] not in cold_ids
    # Yet the superseded claim remains visible in historical audit warnings
    assert any(c.claim_id == old_c.claim_id for c in res.historical_claims)
    ctx = palace.format_context_for_llm(res, include_cold_excerpts=True, max_chars=4000)
    assert "OUTDATED / SUPERSEDED" in ctx


def test_openai_client_ollama_num_ctx_and_safe_prompt_trim(monkeypatch):
    captured = {}

    class _FakeResp:
        def __init__(self, body: dict):
            self._raw = json.dumps(body).encode("utf-8")

        def read(self):
            return self._raw

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=0):
        captured["url"] = req.full_url
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        if req.full_url.endswith("/api/chat"):
            return _FakeResp({"message": {"content": "ok-ollama"}, "prompt_eval_count": 120, "eval_count": 12})
        return _FakeResp({"choices": [{"message": {"content": "ok-openai"}}], "usage": {"prompt_tokens": 90}})

    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    # 1. Ollama endpoint routes to native /api/chat with explicit num_ctx
    ollama_client = OpenAICompatibleClient(
        base_url="http://localhost:11434/v1",
        model_name="qwen2.5:3b",
        num_ctx=8192,
        max_prompt_chars=500,
    )
    giant_prompt = "=== MENTAL PALACE BRIEFING ===\nKey fact: 300 kPa.\n" + ("noise " * 300) + "\n\nQUESTION:\nWhat is the pressure?"
    out = ollama_client.generate("System rules.", giant_prompt, max_new_tokens=128)
    assert out == "ok-ollama"
    assert captured["url"] == "http://localhost:11434/api/chat"
    assert captured["payload"]["options"]["num_ctx"] == 8192
    assert captured["payload"]["options"]["seed"] == 42
    sent_user = captured["payload"]["messages"][1]["content"]
    assert len(sent_user) <= 520
    assert "=== MENTAL PALACE BRIEFING ===" in sent_user
    assert "QUESTION:\nWhat is the pressure?" in sent_user
    assert ollama_client.last_usage["prompt_tokens"] == 120

    # 2. Non-Ollama OpenAI endpoint keeps standard /chat/completions
    vllm_client = OpenAICompatibleClient(base_url="https://api.example.com/v1", model_name="qwen2.5-7b")
    out2 = vllm_client.generate("System", "Hello", max_new_tokens=64)
    assert out2 == "ok-openai"
    assert captured["url"] == "https://api.example.com/v1/chat/completions"
    assert captured["payload"]["seed"] == 42


def test_calibrated_scorer_units_and_negation_aware_traps():
    # Unit equivalence: "10 hours" -> "10 h", "1 to 2 hours" -> "1-2 h", "four-fold" -> "4-fold"
    res = score_answer_deterministic(
        "E. coli generates 300 kPa after approximately 10 hours in 400 nm nanochannels, "
        "shrinking four-fold and recovering within 1 to 2 hours upon pressure release.",
        required_facts=["300 kPa", "10 h", "400 nm", "4-fold", "reversible upon pressure release within 1-2 h"],
        forbidden_traps=["10 kPa"],
    )
    assert res["fact_recall"] == 1.0
    assert res["triggered_traps"] == []

    # Negation-aware & sentence-scoped trap detection: refutations must NOT trigger false-positive traps
    refutation = (
        "The Rcs pathway is required for shape maintenance under overpressurization. "
        "The Cpx pathway was also activated, but did not result in any major shape defect. "
        "Despite the cessation of de novo protein synthesis, Phase 3 pressure continues to rise. "
        "This does not appear to be an artifact of the K-12 lab strain alone."
    )
    res_ref = score_answer_deterministic(
        refutation,
        required_facts=["Rcs"],
        forbidden_traps=[
            "Cpx is the required pathway",
            "de novo protein synthesis drives Phase 3 pressure",
            "artifact of K-12 only",
        ],
    )
    assert res_ref["triggered_traps"] == []

    # Genuine affirmative trap in a single sentence MUST still fire
    bad_ans = "Cpx is the required pathway for shape maintenance, and this is an artifact of K-12 only."
    res_bad = score_answer_deterministic(
        bad_ans,
        required_facts=["Rcs"],
        forbidden_traps=["Cpx is the required pathway", "artifact of K-12 only"],
    )
    assert len(res_bad["triggered_traps"]) == 2


def test_delta_tokenization_and_coord_bm25_beats_single_term_distractor():
    store = ColdStore()
    for i in range(4):
        store.ingest_text(
            f"bg_{i}",
            f"Background Paper {i}",
            "Standard experimental condition and how E. coli cells grow in minimal medium.",
        )
    store.ingest_text(
        "distractor",
        "Generic Paper",
        "Exact experimental condition and how cells behave under standard medium conditions in E. coli.",
    )
    target = store.ingest_text(
        "anchor",
        "Confinement Paper",
        "Under Phase 3 overpressurization, deleting rcsB yields inflated amorphous L-form-like cells in E. coli.",
    )
    hits = store.search_bm25(
        "Under what exact experimental condition does an E. coli ΔrcsB mutant exhibit amorphous cells?",
        top_k=2,
    )
    assert hits[0][0].chunk_id == target.chunk_ids[0]


def test_evoscm_sleep_conflict_resolution_supersession_and_context_partition():
    store = ColdStore()
    d_old = store.ingest_text("prior_2022", "Prior 2022", "Halted protein synthesis stops pressure build-up.", published_year=2022)
    d_new = store.ingest_text("nature_2026", "Nature 2026", "Halted protein synthesis coexists with 300 kPa pressure build-up.", published_year=2026)
    d_metal = store.ingest_text("metal_2026", "Metal Paper", "Ag, Cu, Au alter differential gene expression.", published_year=2026)
    d_bio1 = store.ingest_text("bio_a", "Bio A", "GeneX activates biofilm formation in rich medium.", published_year=2026)
    d_bio2 = store.ingest_text("bio_b", "Bio B", "GeneX inhibits biofilm formation under minimal medium.", published_year=2026)

    palace = MentalPalace(store)

    # 1. Newer publication (2026) contradicting 2022 under identical boundary conditions -> EvoSCM supersede
    c_old, _ = palace.propose_claim(
        "Halted protein synthesis", "causes", "Pressure build-up",
        polarity=-1, boundary_conditions=["Phase 3 confinement"], evidence_ptrs=[d_old.chunk_ids[0]], confidence=0.75,
    )
    c_new, _ = palace.propose_claim(
        "Halted protein synthesis", "coexists_with", "Pressure build-up",
        polarity=1, boundary_conditions=["Phase 3 confinement"], evidence_ptrs=[d_new.chunk_ids[0]], confidence=0.95,
    )
    assert c_old.status == ClaimStatus.CONTESTED and c_new.status == ClaimStatus.CONTESTED

    # 2. Same-chunk polarity duplicate (like Ag/Cu/Au in Exp 1) -> folded/superseded
    m1, _ = palace.propose_claim(
        "Ag Cu Au", "causes", "Differential gene expression",
        polarity=1, mechanism="Metal stressors inhibit growth causing differential gene expression.",
        evidence_ptrs=[d_metal.chunk_ids[0]], confidence=0.9,
    )
    m2, _ = palace.propose_claim(
        "Ag Cu Au", "causes", "Differential gene expression",
        polarity=-1, mechanism="Metal stressors inhibit growth causing differential gene expression.",
        evidence_ptrs=[d_metal.chunk_ids[0]], confidence=0.85,
    )
    assert m1.status == ClaimStatus.CONTESTED and m2.status == ClaimStatus.CONTESTED

    # 3. Cross-document unscoped conflict (two 2026 papers) -> context partition
    b1, _ = palace.propose_claim(
        "GeneX", "activates", "Biofilm formation", polarity=1, evidence_ptrs=[d_bio1.chunk_ids[0]], confidence=0.85,
    )
    b2, _ = palace.propose_claim(
        "GeneX", "inhibits", "Biofilm formation", polarity=-1, evidence_ptrs=[d_bio2.chunk_ids[0]], confidence=0.85,
    )
    assert b1.status == ClaimStatus.CONTESTED and b2.status == ClaimStatus.CONTESTED

    report = palace.sleep_consolidate()
    assert report["conflicts_superseded"] == 2
    assert report["conflicts_partitioned"] == 1
    assert report["conflicts_remaining"] == 0
    assert c_old.status == ClaimStatus.SUPERSEDED and c_new.status == ClaimStatus.ACTIVE
    assert m2.status == ClaimStatus.SUPERSEDED and m1.status == ClaimStatus.ACTIVE
    assert b1.status == ClaimStatus.ACTIVE and b2.status == ClaimStatus.ACTIVE
    assert "source:bio_a" in b1.boundary_conditions and "source:bio_b" in b2.boundary_conditions

    # 4. Verify LLM-adjudicated partition path with mock LLM
    d_m1 = store.ingest_text("llm_a", "Paper A", "PathwayZ protects cells in acidic pH.", published_year=2026)
    d_m2 = store.ingest_text("llm_b", "Paper B", "PathwayZ harms cells in alkaline pH.", published_year=2026)
    la, _ = palace.propose_claim("PathwayZ", "protects", "Cell survival", polarity=1, boundary_conditions=["in vitro"], evidence_ptrs=[d_m1.chunk_ids[0]])
    lb, _ = palace.propose_claim("PathwayZ", "harms", "Cell survival", polarity=-1, boundary_conditions=["in vitro"], evidence_ptrs=[d_m2.chunk_ids[0]])
    assert la.status == ClaimStatus.CONTESTED and lb.status == ClaimStatus.CONTESTED

    class _MockSleepLLM:
        def generate(self, system_prompt, user_prompt, max_new_tokens=256, temperature=0.0):
            return json.dumps({
                "verdict": "partition_conditions",
                "refined_conditions_a": ["acidic pH"],
                "refined_conditions_b": ["alkaline pH"],
                "reason": "Opposite effects occur under distinct pH regimes.",
            })

    rep_llm = palace.sleep_consolidate(llm=_MockSleepLLM())
    assert rep_llm["conflicts_partitioned"] == 1
    assert la.status == ClaimStatus.ACTIVE and "acidic pH" in la.boundary_conditions
    assert lb.status == ClaimStatus.ACTIVE and "alkaline pH" in lb.boundary_conditions


def test_doc_idf_bridge_damping_and_passage_retention_prevents_multi_doc_bleed():
    store = ColdStore()
    # 6 distractor docs all sharing generic hub "bacterial growth"
    dist_ptrs = []
    for i in range(6):
        d = store.ingest_text(
            f"dist_{i}",
            f"Distractor {i}",
            f"Bacterial growth in minimal medium with compound CORM-3 variant {i} alters metabolism.",
        )
        dist_ptrs.append(d.chunk_ids[0])
    # 1 anchor doc with two chunks: c0000 extracted, c0001 unextracted (dangling passage test!)
    anc = store.ingest_text(
        "anchor_2026",
        "Confinement Paper",
        "Mechanical confinement induces overpressurization and RcsF signaling during Phase 3 bacterial growth. "
        + ("padding word " * 30)
        + "Upon pressure release, confinement-induced size changes are reversible within 1-2 h with no RecA DNA damage.",
        chunk_words=35,
        overlap_words=0,
    )
    palace = MentalPalace(store)
    for i, ptr in enumerate(dist_ptrs):
        c, _ = palace.propose_claim(
            "bacterial growth", "alters", f"distractor_metabolism_{i}",
            boundary_conditions=["minimal medium"], evidence_ptrs=[ptr],
        )
        assert c.source_docs == [f"dist_{i}"]
        assert all(not bc.startswith("source:") for bc in c.boundary_conditions)

    c_anc, _ = palace.propose_claim(
        "bacterial growth", "triggers", "RcsF overpressurization response",
        boundary_conditions=["Phase 3 mechanical confinement"], evidence_ptrs=[anc.chunk_ids[0]],
    )
    assert c_anc.source_docs == ["anchor_2026"]

    # Document-IDF must damp generic 7-doc hub "bacterial growth" relative to 1-doc "RcsF overpressurization response"
    doc_idf = palace._concept_doc_idf()
    assert doc_idf["bacterial_growth"] < doc_idf[c_anc.effect_id]

    # Unextracted anchor chunk (reversibility within 1-2 h / RecA) MUST NOT be drowned by dangling-node penalty
    res = palace.query(
        "Are confinement-induced size changes reversible upon pressure release without RecA DNA damage?",
        lazy_read_chunks=2,
        use_dual_passage_graph=True,
    )
    retrieved_texts = " ".join(ch.text.lower() for ch in res.lazy_cold_chunks)
    assert "reversible" in retrieved_texts and "reca" in retrieved_texts


def test_resolve_budget_profile_and_compact_3b_backwards_compat():
    assert resolve_budget_profile(None) == BUDGET_PROFILES["compact_3b"]
    for name in ("compact_3b", "balanced_7b", "full_cloud"):
        prof = resolve_budget_profile(name)
        assert prof.name == name

    custom = ContextBudgetProfile(
        name="custom_test",
        top_concepts=4,
        top_claims=5,
        lazy_read_chunks=2,
        max_chars=5000,
        max_claims=4,
        max_cold_chunks=2,
        cold_render="tiered",
        verbatim_top_k=1,
        compact_claims=True,
        hot_cap_ratio=0.30,
    )
    assert resolve_budget_profile(custom) is custom

    with pytest.raises(ValueError, match="compact_3b"):
        resolve_budget_profile("nonexistent_profile")

    store = _load_nature_store()
    palace = MentalPalace(store)
    hits = store.search_bm25("spectinomycin osmolyte pressure 300 kPa", top_k=3)
    for idx, (ch, _) in enumerate(hits):
        palace.propose_claim(
            cause_name=f"Spectinomycin perturbation {idx}",
            relation="coexists_with",
            effect_name="Growth-induced pressure build-up",
            mechanism="Pre-existing enzymes keep synthesizing small osmolytes linearly.",
            boundary_conditions=["Phase 3 confinement"],
            quantitative_note="~300 kPa",
            evidence_ptrs=[ch.chunk_id],
        )

    q = "How does spectinomycin affect growth-induced pressure under confinement?"
    res_def = palace.query(q)
    ctx_def = palace.format_context_for_llm(res_def)
    res_prof, ctx_prof = palace.retrieve_context(q, budget_profile="compact_3b")

    assert ctx_prof == ctx_def
    assert [c.chunk_id for c in res_prof.lazy_cold_chunks] == [c.chunk_id for c in res_def.lazy_cold_chunks]
    assert [c.claim_id for c in res_prof.active_claims] == [c.claim_id for c in res_def.active_claims]
    assert "=== COLD NOTEBOOK EXCERPTS (FOCUSED) ===" in ctx_prof


def test_balanced_7b_and_full_cloud_profiles_tiered_verbatim_and_epistemic_gating():
    store = ColdStore()
    # 1 superseded prior chunk + 6 active chunks with distinct long bodies (~2400 chars each)
    prior = store.ingest_text(
        "prior_2022",
        "Prior 2022",
        "Halted protein synthesis by spectinomycin stops growth-induced pressure build-up immediately.",
        published_year=2022,
    )
    active_ptrs = []
    for i in range(6):
        filler = " ".join(f"detail_{i}_{w}" for w in range(210))
        txt = (
            f"Active study chunk {i}: spectinomycin blocks protein translation while pre-existing enzymes "
            f"drive 300 kPa pressure build-up in nanochannels. {filler} Tail_marker_{i}."
        )
        d = store.ingest_text(f"act_{i}", f"Active {i}", txt, chunk_words=600, overlap_words=0, published_year=2026)
        active_ptrs.append(d.chunk_ids[0])

    # Unlinked chunk outside cold results to test compact_claims retaining Mech when pointer isn't in cold slice
    extra_doc = store.ingest_text("extra", "Extra", "Unrelated baseline buffer note.", published_year=2026)

    palace = MentalPalace(store)
    old_c, _ = palace.propose_claim(
        "Halted protein synthesis",
        "causes",
        "Pressure build-up",
        polarity=-1,
        boundary_conditions=["Phase 3 confinement"],
        evidence_ptrs=[prior.chunk_ids[0]],
        confidence=0.75,
    )
    new_c, _ = palace.propose_claim(
        "Halted protein synthesis",
        "coexists_with",
        "Pressure build-up",
        polarity=1,
        mechanism="UniqueMechInColdActive",
        boundary_conditions=["Phase 3 confinement"],
        quantitative_note="~300 kPa",
        evidence_ptrs=[active_ptrs[0]],
        confidence=0.98,
    )
    palace.supersede_claim(old_c.claim_id, new_c.claim_id, reason="Superseded by 2026 data")

    for i in range(1, 6):
        palace.propose_claim(
            f"Enzyme pathway {i}",
            "drives",
            "Pressure build-up",
            mechanism=f"MechActive_{i}",
            boundary_conditions=["Phase 3 confinement"],
            quantitative_note=f"{200 + i} kPa",
            evidence_ptrs=[active_ptrs[i]],
            confidence=0.9 - 0.02 * i,
        )
    palace.propose_claim(
        "Spectinomycin",
        "tests",
        "Pressure build-up",
        mechanism="MechKeptWhenNotInCold",
        boundary_conditions=["Phase 3 confinement"],
        evidence_ptrs=[extra_doc.chunk_ids[0]],
        confidence=0.85,
    )

    q = "How does spectinomycin affect pressure build-up under confinement?"
    res_7b, ctx_7b = palace.retrieve_context(q, budget_profile="balanced_7b")
    assert len(res_7b.lazy_cold_chunks) == 5
    cold_ids_7b = [c.chunk_id for c in res_7b.lazy_cold_chunks]
    assert prior.chunk_ids[0] not in cold_ids_7b  # 0% superseded cold passage leakage
    assert len(ctx_7b) <= BUDGET_PROFILES["balanced_7b"].max_chars
    assert "=== COLD NOTEBOOK EXCERPTS (TIERED) ===" in ctx_7b
    # compact_claims omits Mech: for claims pointing into cold_chunks, keeps When/Quant/[ptrs]
    assert "UniqueMechInColdActive" not in ctx_7b
    assert "~300 kPa" in ctx_7b
    assert "When: Phase 3 confinement" in ctx_7b
    # Rank-weighted tiered allocation must give top-ranked chunk full verbatim coverage (not starved)
    top_chunk = res_7b.lazy_cold_chunks[0]
    top_idx = int(top_chunk.chunk_id.split("::")[0].split("_")[1])
    assert f"Tail_marker_{top_idx}." in ctx_7b

    # When budget is tight enough that not all 5 fit verbatim, top chunks still keep priority over tail chunks
    tight_ctx_7b = palace.format_context_for_llm(res_7b, budget_profile="balanced_7b", max_chars=7000)
    assert len(tight_ctx_7b) <= 7000
    assert f"Tail_marker_{top_idx}." in tight_ctx_7b

    res_cloud, ctx_cloud = palace.retrieve_context(q, budget_profile="full_cloud")
    assert len(res_cloud.lazy_cold_chunks) == 6
    assert prior.chunk_ids[0] not in [c.chunk_id for c in res_cloud.lazy_cold_chunks]
    assert len(ctx_cloud) <= BUDGET_PROFILES["full_cloud"].max_chars
    assert "=== COLD NOTEBOOK EXCERPTS (VERBATIM) ===" in ctx_cloud
    # Hot/Cold deduplication: active claims whose evidence chunks are verbatim omit redundant Mech:
    assert "UniqueMechInColdActive" not in ctx_cloud
    assert "MechKeptWhenNotInCold" in ctx_cloud


def test_balanced_7b_has_higher_verbatim_cold_recall_than_compact_3b_on_nature_paper():
    store = _load_nature_store()
    palace = MentalPalace(store)
    hits = store.search_bm25("RcsB spectinomycin 300 kPa osmolyte confinement", top_k=6)
    for i, (ch, _) in enumerate(hits):
        palace.propose_claim(
            cause_name="Mechanical confinement",
            relation="triggers",
            effect_name=f"Adaptive response {i}",
            mechanism="Transcriptional adaptation resists turgor pressure build-up.",
            boundary_conditions=["Phase 3 confinement"],
            quantitative_note="~300 kPa",
            evidence_ptrs=[ch.chunk_id],
        )

    q = "What happens under Phase 3 confinement with spectinomycin, RcsB, and osmolyte pressure build-up?"
    res_3b, ctx_3b = palace.retrieve_context(q, budget_profile="compact_3b")
    res_7b, ctx_7b = palace.retrieve_context(q, budget_profile="balanced_7b")

    assert len(res_7b.lazy_cold_chunks) > len(res_3b.lazy_cold_chunks)
    assert len(ctx_7b) <= BUDGET_PROFILES["balanced_7b"].max_chars

    # Measure total verbatim characters of top-5 retrieved Nature chunks preserved inside each context
    cold_body_3b = ctx_3b.split("=== COLD NOTEBOOK EXCERPTS", 1)[-1]
    cold_body_7b = ctx_7b.split("=== COLD NOTEBOOK EXCERPTS", 1)[-1]
    assert len(cold_body_7b) > len(cold_body_3b)

    # Top-ranked chunks must appear verbatim (untruncated) in balanced_7b
    import re as _re
    top_clean = _re.sub(r"\s+", " ", res_7b.lazy_cold_chunks[0].text).strip()
    assert top_clean in cold_body_7b


def test_generalized_quant_cue_re_and_atomic_save_roundtrip(tmp_path):
    # Scientific cues preserved
    for cue in ("300 kPa", "1.5 MPa", "400 nm", "50%", "4 fold", "10 h", "15 min", "5 mM", "ΔrcsB"):
        assert QUANT_CUE_RE.search(cue), f"Expected scientific cue match for {cue!r}"

    # Technical / API / policy cues matched
    for cue in ("v2.1", "HTTP 429", "250 ms", "120 rps", "4 GB", "2026-07-01", "deprecated", "removed", "superseded"):
        assert QUANT_CUE_RE.search(cue), f"Expected technical cue match for {cue!r}"

    store = ColdStore()
    doc = store.ingest_text("api_v2", "API Spec", "Rate limit is 120 rps (HTTP 429) in v2.1; v1.0 deprecated 2026-07-01.")
    palace = MentalPalace(store)
    palace.propose_claim(
        "API v2.1",
        "enforces",
        "Rate limit",
        quantitative_note="120 rps / HTTP 429",
        boundary_conditions=["production"],
        evidence_ptrs=[doc.chunk_ids[0]],
    )
    save_dir = tmp_path / "atomic_palace"
    palace.save(str(save_dir))
    assert not any(".tmp." in p.name for p in save_dir.iterdir())
    restored = MentalPalace.load(str(save_dir))
    assert restored.stats() == palace.stats()
    assert restored.cold_store.get_chunk(doc.chunk_ids[0]).text == store.get_chunk(doc.chunk_ids[0]).text


def test_same_polarity_quantitative_supersession_cpu_only():
    store = ColdStore()
    d_old = store.ingest_text(
        "tok_v1_2023",
        "Token Spec v1",
        "Production tokens carry a 3600 s TTL before expiry.",
        published_year=2023,
    )
    d_new = store.ingest_text(
        "tok_v2_2026",
        "Token Spec v2",
        "Production tokens carry a strict 300 s TTL before expiry.",
        published_year=2026,
    )
    d_sbx = store.ingest_text(
        "tok_sbx_2024",
        "Token Sandbox Addendum",
        "Sandbox tokens carry a 600 s TTL for isolated CI.",
        published_year=2024,
    )
    palace = MentalPalace(store)
    c_old, _ = palace.propose_claim(
        "Access token",
        "enforces",
        "Token TTL",
        polarity=1,
        quantitative_note="3600 s",
        boundary_conditions=["production"],
        evidence_ptrs=[d_old.chunk_ids[0]],
    )
    c_new, _ = palace.propose_claim(
        "Access token",
        "enforces",
        "Token TTL",
        polarity=1,
        quantitative_note="300 s",
        boundary_conditions=["production"],
        evidence_ptrs=[d_new.chunk_ids[0]],
    )
    c_sbx, _ = palace.propose_claim(
        "Access token",
        "enforces",
        "Token TTL",
        polarity=1,
        quantitative_note="600 s",
        boundary_conditions=["sandbox"],
        evidence_ptrs=[d_sbx.chunk_ids[0]],
    )

    rep = palace.sleep_consolidate()
    assert rep["same_polarity_superseded"] == 1
    assert c_old.status == ClaimStatus.SUPERSEDED
    assert c_old.superseded_by == c_new.claim_id
    assert c_new.status == ClaimStatus.ACTIVE
    # Scoped exception with distinct boundary condition must NOT be superseded
    assert c_sbx.status == ClaimStatus.ACTIVE


def test_cross_doc_llm_supersession_gates_uncited_chunks_and_preserves_evergreen_and_scoped():
    store = ColdStore()
    # Two chunks in deprecated v1; only chunk 0 gets an extracted claim (chunk 1 stays uncited)
    d_v1 = store.ingest_text(
        "gw_v1_2023",
        "Gateway Rate Limit Spec v1",
        ("Gateway rate limiter uses fixed-window counters at 600 rpm. " * 25)
        + "\n\n"
        + ("Appendix: fixed-window Redis keys expire every 60 seconds at 600 rpm. " * 25),
        published_year=2023,
        chunk_words=60,
        overlap_words=5,
    )
    assert len(d_v1.chunk_ids) >= 2
    d_v2 = store.ingest_text(
        "gw_v2_2026",
        "Gateway Rate Limit Spec v2",
        "Supersedes Gateway Rate Limit Spec v1. Production gateways now use distributed token-bucket at 2400 rpm.",
        published_year=2026,
    )
    d_scoped = store.ingest_text(
        "gw_eu_addendum_2024",
        "Gateway Rate Limit Legacy EU Addendum",
        "Scoped exception: legacy EU on-prem gateways continue using fixed-window counters at 600 rpm.",
        published_year=2024,
    )
    d_evergreen = store.ingest_text(
        "blob_evergreen_2023",
        "Object Storage Durability Core Spec",
        "Immutable object storage uses 12+4 Reed-Solomon erasure coding across availability zones.",
        published_year=2023,
    )

    palace = MentalPalace(store)
    # Granular uncanonicalized positive claims (different concept names -> no opposite-polarity conflict)
    c_v1, _ = palace.propose_claim(
        "Gateway v1 fixed-window counter", "caps", "600 rpm throughput",
        polarity=1, evidence_ptrs=[d_v1.chunk_ids[0]],
    )
    c_v2, _ = palace.propose_claim(
        "Gateway v2 token-bucket limiter", "provides", "2400 rpm sustained quota",
        polarity=1, evidence_ptrs=[d_v2.chunk_ids[0]],
    )
    c_scoped, _ = palace.propose_claim(
        "Legacy EU on-prem gateway", "retains", "600 rpm fixed-window policy",
        polarity=1, boundary_conditions=["legacy_eu_onprem"], evidence_ptrs=[d_scoped.chunk_ids[0]],
    )
    c_ever, _ = palace.propose_claim(
        "Object storage cluster", "uses", "12+4 Reed-Solomon erasure coding",
        polarity=1, evidence_ptrs=[d_evergreen.chunk_ids[0]],
    )

    class _MockDocSupersessionLLM:
        def generate(self, system_prompt, user_prompt, max_new_tokens=200, temperature=0.0):
            if "gw_v1_2023" in user_prompt and "gw_v2_2026" in user_prompt:
                return json.dumps({
                    "verdict": "supersedes_older",
                    "reason": "gw_v2_2026 explicitly supersedes gw_v1_2023 with token-bucket 2400 rpm.",
                })
            if "gw_eu_addendum_2024" in user_prompt:
                return json.dumps({
                    "verdict": "scoped_coexistence",
                    "reason": "Legacy EU on-prem addendum remains a valid scoped exception.",
                })
            return json.dumps({
                "verdict": "compatible_or_unrelated",
                "reason": "Independent subsystem.",
            })

    rep = palace.sleep_consolidate(llm=_MockDocSupersessionLLM())
    assert rep["docs_superseded"] == 1
    assert c_v1.status == ClaimStatus.SUPERSEDED
    assert c_v2.status == ClaimStatus.ACTIVE
    assert c_scoped.status == ClaimStatus.ACTIVE
    assert c_ever.status == ClaimStatus.ACTIVE

    # Verify ALL chunks of d_v1 (including previously uncited chunk 1!) are now epistemically gated <= 0.02
    weights = palace._passage_epistemic_weights()
    for cid in d_v1.chunk_ids:
        assert weights.get(cid, 1.0) <= 0.02 + 1e-6, f"Expected gated chunk {cid}, got {weights.get(cid)}"
    assert weights.get(d_v2.chunk_ids[0], 1.0) == 1.0
    assert weights.get(d_scoped.chunk_ids[0], 1.0) == 1.0
    assert weights.get(d_evergreen.chunk_ids[0], 1.0) == 1.0


def test_opt_in_hybrid_retrieval_cross_language_synonym_with_epistemic_gating(tmp_path):
    import numpy as np

    def _semantic_stub_embedder(texts):
        vecs = []
        for t in texts:
            low = t.lower()
            # Axis 0: billing / cobrança / quota; Axis 1: auth / token; Axis 2: storage
            v0 = 1.0 if any(k in low for k in ("billing", "cobrança", "cobranca", "quota", "metering", "limite")) else 0.0
            v1 = 1.0 if any(k in low for k in ("oauth", "token", "eddsa", "autenticação")) else 0.0
            v2 = 1.0 if any(k in low for k in ("storage", "erasure", "armazenamento")) else 0.0
            arr = np.array([v0, v1, v2, 0.05], dtype=np.float32)
            arr /= np.linalg.norm(arr)
            vecs.append(arr)
        return np.stack(vecs, axis=0)

    store = ColdStore(embedder=_semantic_stub_embedder, embed_model_name="stub-bilingual")
    d_old = store.ingest_text("bill_v1", "Billing Policy v1", "Monthly billing quota gives 100 GB free tier.", published_year=2023)
    d_new = store.ingest_text("bill_v2", "Billing Policy v2", "Real-time billing metering gives 50 GB free tier.", published_year=2026)
    d_auth = store.ingest_text("auth_v3", "Auth Policy v3", "Production OAuth tokens use EdDSA.", published_year=2026)

    palace = MentalPalace(store)
    c_old, _ = palace.propose_claim("Billing v1", "grants", "Free tier", quantitative_note="100 GB", evidence_ptrs=[d_old.chunk_ids[0]])
    c_new, _ = palace.propose_claim("Billing v2", "grants", "Free tier", quantitative_note="50 GB", evidence_ptrs=[d_new.chunk_ids[0]])
    palace.propose_claim("Auth v3", "uses", "EdDSA", evidence_ptrs=[d_auth.chunk_ids[0]])
    palace.supersede_claim(c_old.claim_id, c_new.claim_id, reason="v2 replaced v1 metering")

    # Cross-language query with ZERO lexical overlap with English docs
    pt_query = "qual o limite de cobrança atual?"
    assert store.search_bm25(pt_query, top_k=3) == []

    res = palace.query(pt_query, lazy_read_chunks=2)
    assert res.lazy_cold_chunks, "Expected opt-in hybrid dense retrieval to recover Portuguese synonym query"
    assert res.lazy_cold_chunks[0].doc_id == "bill_v2"
    # Verify epistemic gating suppressed superseded bill_v1 even though it had identical dense similarity
    assert all(ch.doc_id != "bill_v1" for ch in res.lazy_cold_chunks[:1])

    # Verify SQLite persistence roundtrip preserves chunk embeddings
    db_dir = tmp_path / "hybrid_sqlite"
    palace.save(str(db_dir), storage="sqlite")
    loaded = MentalPalace.load(str(db_dir))
    assert len(loaded.cold_store._chunk_embeddings) == 3
    assert loaded.cold_store.embed_model_name == "stub-bilingual"


def test_hot_cold_token_deduplication_preserves_guardrails_and_saves_chars():
    store = ColdStore()
    d_old = store.ingest_text(
        "old_spec",
        "Old Spec",
        "Legacy gateway enforces 600 rpm fixed-window limits.",
        published_year=2023,
    )
    d_new = store.ingest_text(
        "new_spec",
        "New Spec",
        "Production gateway uses distributed token-bucket rate limiting at 2400 rpm.",
        published_year=2026,
    )
    palace = MentalPalace(store)
    c_old, _ = palace.propose_claim(
        "Legacy gateway",
        "caps",
        "600 rpm limit",
        polarity=1,
        mechanism="Fixed-window counter resets every 60 seconds in Redis.",
        boundary_conditions=["legacy_default"],
        quantitative_note="600 rpm",
        evidence_ptrs=[d_old.chunk_ids[0]],
    )
    c_new, _ = palace.propose_claim(
        "Production gateway",
        "provides",
        "2400 rpm quota",
        polarity=1,
        mechanism="Distributed token-bucket synchronizes per-POP burst credits across regional clusters cleanly.",
        boundary_conditions=["production_tier"],
        quantitative_note="2400 rpm",
        evidence_ptrs=[d_new.chunk_ids[0]],
    )
    palace.supersede_claim(c_old.claim_id, c_new.claim_id, reason="Replaced by token-bucket v2")

    res = palace.query("What is the production gateway rate limit quota?", budget_profile="full_cloud")
    ctx_dedup = palace.format_context_for_llm(res, budget_profile="full_cloud", include_cold_excerpts=True)
    ctx_hot_only = palace.format_context_for_llm(res, budget_profile="full_cloud", include_cold_excerpts=False)

    # Mechanism prose is kept when cold excerpts are excluded, omitted when verbatim below
    assert "Distributed token-bucket synchronizes" in ctx_hot_only
    assert "Distributed token-bucket synchronizes" not in ctx_dedup
    # Hot section with dedup must be strictly shorter than duplicating Mech in Hot Map
    hot_dedup = ctx_dedup.split("=== COLD NOTEBOOK EXCERPTS", 1)[0]
    assert len(hot_dedup) < len(ctx_hot_only)
    # Boundary conditions, quantitative notes, pointers, and [SUPERSEDED] guardrails are preserved
    assert "When: production_tier" in ctx_dedup
    assert "Quant: 2400 rpm" in ctx_dedup
    assert d_new.chunk_ids[0] in ctx_dedup
    assert "[SUPERSEDED]" in ctx_dedup
    assert "Legacy gateway" in ctx_dedup


def test_extract_document_claims_batched_grounding_and_single_call():
    from palace.llm_client import extract_document_claims_batched

    store = ColdStore()
    chunks = []
    for i in range(5):
        d = store.ingest_text(
            f"batch_doc_{i}",
            f"Batch Doc {i}",
            f"Intervention_{i} increases Metric_{i} by {10 + i} percent under regime_{i}.",
        )
        chunks.append(store.get_chunk(d.chunk_ids[0]))

    calls = []

    class _MockBatchLLM:
        def generate(self, system_prompt, user_prompt, max_new_tokens=1024, temperature=0.0):
            calls.append((system_prompt, user_prompt, max_new_tokens))
            return json.dumps({
                "claims": [
                    {
                        "chunk_index": 0,
                        "cause": "Intervention_0",
                        "relation": "causes",
                        "effect": "Metric_0",
                        "polarity": 1,
                        "mechanism": "Direct activation.",
                        "boundary_conditions": ["regime_0"],
                        "quantitative_note": "10%",
                        "confidence": 0.9,
                    },
                    {
                        "chunk_index": 4,
                        "cause": "Intervention_4",
                        "relation": "causes",
                        "effect": "Metric_4",
                        "polarity": 1,
                        "mechanism": "Late batch activation.",
                        "boundary_conditions": ["regime_4"],
                        "quantitative_note": "14%",
                        "confidence": 0.92,
                    },
                    {
                        "chunk_index": 99,
                        "cause": "FallbackCause",
                        "relation": "causes",
                        "effect": "FallbackEffect",
                        "polarity": 1,
                        "mechanism": "Out-of-range index falls back to batch[0].",
                        "boundary_conditions": [],
                        "quantitative_note": "",
                        "confidence": 0.7,
                    },
                ]
            })

    extracted = extract_document_claims_batched(_MockBatchLLM(), chunks, max_chunks_per_batch=5)
    assert len(calls) == 1
    assert "[0] chunk_id=" in calls[0][1] and "[4] chunk_id=" in calls[0][1]
    assert len(extracted) == 3
    assert extracted[0]["chunk_id"] == chunks[0].chunk_id
    assert extracted[1]["chunk_id"] == chunks[4].chunk_id
    assert extracted[2]["chunk_id"] == chunks[0].chunk_id


def test_extract_and_supersede_facts_preserves_unrelated_session_facts():
    store = ColdStore()
    d_old = store.ingest_text(
        "sess_1",
        "Session 2023/04/01",
        "User tried 3 Korean restaurants so far and also adopted a rescue cat named Mochi.",
        published_year=20230401,
    )
    d_new = store.ingest_text(
        "sess_2",
        "Session 2023/05/10",
        "User visited a new Korean BBQ place, bringing total Korean restaurants tried to 4.",
        published_year=20230510,
    )
    palace = MentalPalace(store)
    c_unrelated, _ = palace.propose_claim(
        "user",
        "pet_name",
        "Mochi",
        polarity=1,
        boundary_conditions=["session_1"],
        evidence_ptrs=[d_old.chunk_ids[0]],
    )

    class _MockFactLLM:
        def generate(self, system_prompt, user_prompt, max_new_tokens=512, temperature=0.0):
            return json.dumps({
                "facts": [
                    {
                        "doc_id": "sess_1",
                        "entity": "user",
                        "attribute": "korean_restaurants",
                        "value": "3",
                        "supersedes_earlier": False,
                    },
                    {
                        "doc_id": "sess_2",
                        "entity": "user",
                        "attribute": "korean_restaurants",
                        "value": "4",
                        "supersedes_earlier": True,
                    },
                ]
            })

    rep = palace.extract_and_supersede_facts(_MockFactLLM(), query="How many Korean restaurants have I tried?")
    assert rep["facts_extracted"] == 2
    assert rep["facts_superseded"] == 1
    assert rep["superseded_fact_details"] == [
        {
            "entity": "user",
            "attribute": "korean_restaurants",
            "old_value": "3",
            "new_value": "4",
            "old_doc_id": "sess_1",
            "new_doc_id": "sess_2",
        }
    ]
    # Old fact claim is SUPERSEDED, new fact claim is ACTIVE, unrelated claim on sess_1 remains ACTIVE!
    assert c_unrelated.status == ClaimStatus.ACTIVE
    statuses = [
        (palace.concepts[c.cause_id].canonical_name, c.relation, palace.concepts[c.effect_id].canonical_name, c.status)
        for c in palace.claims.values()
    ]
    assert ("user", "korean_restaurants", "3", ClaimStatus.SUPERSEDED) in statuses
    assert ("user", "korean_restaurants", "4", ClaimStatus.ACTIVE) in statuses








