#!/usr/bin/env python3
"""Experiment 1 — Multi-Document Interference & Belief Revision Stress Test (2024–2026 Real Corpus).

Why Experiment 1 matters:
On a single paper (Exp 0), Flat RAG has an artificial advantage because every chunk shares the same
experimental setup. In Exp 1, we ingest our July 2026 Nature Communications anchor paper TOGETHER
with ~10-12 real 2024-2026 Open-Access papers from Europe PMC covering overlapping topics
(E. coli Rcs, Cpx, turgor/osmotic stress, biofilms, UPEC), PLUS a simulated prior-model belief
that gets superseded by the 2026 experimental evidence.

This directly tests:
1. Resistance to cross-paper interference (keeping experimental boundary conditions separate).
2. Retrieval precision across 300-500+ chunks.
3. Epistemic belief revision (superseding an outdated hypothesis without erasing audit history).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "src"))

from palace import ClaimStatus, ColdStore, FlatRAGBaseline, MentalPalace
from palace.llm_client import (
    ANSWER_CONTEXT_SYSTEM_PROMPT,
    EXTRACTION_SYSTEM_PROMPT,
    HuggingFaceLocalClient,
    OpenAICompatibleClient,
    parse_extracted_claims_json,
    score_answer_deterministic,
)


def load_multi_doc_store(root: str, max_distractor_papers: int = 10) -> tuple[ColdStore, List[Dict[str, Any]]]:
    store = ColdStore()
    loaded_meta: List[Dict[str, Any]] = []

    # 1. Ingest a synthetic "Prior Model (2022)" note representing the superseded theoretical assumption
    # explicitly discussed in the 2026 Nature paper (lines 722-725): pressure coupled directly to protein content.
    prior_text = (
        "Prior Mechano-Osmotic Model of Confined Bacterial Growth (Pre-2026 Assumption): "
        "Earlier models coupled intracellular osmotic pressure and growth-induced pressure directly to "
        "total cellular protein content. Under this assumption, once cytoplasmic crowding arrests de novo "
        "protein synthesis in confined bacteria, growth-induced pressure must also stop increasing and plateau. "
        "Furthermore, historically (based on Gram-positive studies), the peptidoglycan cell wall alone was "
        "assumed sufficient to bear mechanical turgor stress without active transcriptional remodeling, and "
        "shortening in dense chambers was often attributed to stationary-phase nutrient starvation."
    )
    store.ingest_text(
        doc_id="prior_model_2022",
        title="Prior Model Assumption (Pre-2026)",
        text=prior_text,
        source="historical_baseline",
        published_year=2022,
        chunk_words=280,
        overlap_words=30,
    )
    loaded_meta.append({"doc_id": "prior_model_2022", "year": 2022, "role": "superseded_prior"})

    # 2. Ingest real 2024-2026 Open-Access distractor/overlapping papers from Europe PMC
    manifest_path = os.path.join(root, "papers", "exp1_corpus", "manifest.json")
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        loaded_distractors = 0
        for item in manifest:
            if loaded_distractors >= max_distractor_papers:
                break
            # Deduplicate anchor paper if Europe PMC returned its PMC mirror (e.g., PMC13631305)
            doi_low = str(item.get("doi", "")).lower()
            title_low = str(item.get("title", "")).lower()
            if "s41467-026-76492-6" in doi_low or "resist turgor pressure build-up" in title_low:
                continue
            p_path = os.path.join(root, item["local_text"])
            if not os.path.exists(p_path):
                continue
            with open(p_path, "r", encoding="utf-8") as f:
                txt = f.read()
            # Keep first ~6000 words per distractor paper to keep extraction tractable while creating real interference
            words = txt.split()
            trimmed = " ".join(words[:6000])
            pub_yr = int(item["year"]) if str(item.get("year", "")).isdigit() else None
            store.ingest_text(
                doc_id=item["pmcid"],
                title=item.get("title", item["pmcid"]),
                text=trimmed,
                source=item.get("doi", item["pmcid"]),
                published_year=pub_yr,
                chunk_words=280,
                overlap_words=45,
            )
            loaded_meta.append({"doc_id": item["pmcid"], "year": pub_yr, "role": "overlapping_literature"})
            loaded_distractors += 1

    # 3. Ingest the July 2026 Nature Communications anchor paper
    anchor_path = os.path.join(
        root, "papers", "test_corpus", "nature_s41467-026-76492-6_bacterial_confinement.txt"
    )
    with open(anchor_path, "r", encoding="utf-8") as f:
        raw = f.read()
    ref_idx = raw.find("\nReferences\n")
    body = raw[:ref_idx] if ref_idx != -1 else raw
    store.ingest_text(
        doc_id="nature_2026_confinement",
        title="Bacterial growth under confinement requires transcriptional adaptation to resist turgor pressure build-up",
        text=body,
        source="10.1038/s41467-026-76492-6",
        published_year=2026,
        chunk_words=280,
        overlap_words=45,
    )
    loaded_meta.append({"doc_id": "nature_2026_confinement", "year": 2026, "role": "anchor_2026"})
    return store, loaded_meta


def retrieval_hit_analysis(
    store: ColdStore,
    flat_rag: FlatRAGBaseline,
    questions: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """CPU-only diagnostic: measure how often Flat RAG gets polluted by distractor/prior papers."""
    anchor_hits_at_5 = []
    prior_pollution = 0
    distractor_chunks_total = 0

    for q in questions:
        hits = flat_rag.retrieve(q["question"], top_k=5)
        n_anchor = sum(1 for ch, _ in hits if ch.doc_id == "nature_2026_confinement")
        n_prior = sum(1 for ch, _ in hits if ch.doc_id == "prior_model_2022")
        n_dist = sum(1 for ch, _ in hits if ch.doc_id not in ("nature_2026_confinement", "prior_model_2022"))
        anchor_hits_at_5.append(n_anchor / 5.0)
        if n_prior > 0:
            prior_pollution += 1
        distractor_chunks_total += n_dist

    return {
        "total_cold_chunks": len(store.chunks),
        "total_documents": len(store.documents),
        "flat_rag_avg_anchor_precision_at_5": round(sum(anchor_hits_at_5) / max(1, len(anchor_hits_at_5)), 4),
        "flat_rag_questions_polluted_by_superseded_prior": prior_pollution,
        "flat_rag_distractor_chunks_in_top5_total": distractor_chunks_total,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment 1 (Multi-Document Interference & Belief Revision)")
    parser.add_argument("--mode", choices=["dry-run", "full"], default="dry-run")
    parser.add_argument("--backend", choices=["hf", "openai"], default="openai")
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--api-key", default="EMPTY", help="API key or 'gcloud' for Vertex AI")
    parser.add_argument("--reasoning-effort", default="", help="Optional reasoning_effort for thinking models")
    parser.add_argument("--max-distractors", type=int, default=10)
    parser.add_argument("--max-chunks-per-distractor", type=int, default=6)
    parser.add_argument("--skip-b1", action="store_true", help="Skip B1 if already computed")
    parser.add_argument("--num-ctx", type=int, default=8192, help="Context window for Ollama native /api/chat (0 = cloud default)")
    parser.add_argument("--seed", type=int, default=42, help="Fixed RNG seed for reproducible Ollama/OpenAI runs")
    parser.add_argument(
        "--budget-profile",
        choices=["compact_3b", "balanced_7b", "full_cloud"],
        default="compact_3b",
        help="Context budget profile for Mental Palace",
    )
    parser.add_argument(
        "--max-context-chars",
        type=int,
        default=0,
        help="Strict char cap override for Mental Palace (0 = use budget profile default)",
    )
    parser.add_argument("--reuse-palace", default="", help="Optional path to saved Exp 1 palace dir (skips re-extraction)")
    parser.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "outputs"))
    args = parser.parse_args()

    bench_path = os.path.join(ROOT, "experiments", "exp0_bacterial_confinement", "benchmark.json")
    with open(bench_path, "r", encoding="utf-8") as f:
        questions = json.load(f)["questions"]

    store, meta = load_multi_doc_store(ROOT, max_distractor_papers=args.max_distractors)
    flat_rag = FlatRAGBaseline(store)
    flat_rag.build_index()

    diag = retrieval_hit_analysis(store, flat_rag, questions)
    print("=== EXP 1 MULTI-DOC CORPUS DIAGNOSTIC (CPU) ===")
    print(json.dumps(diag, indent=2))
    print(f"Loaded {len(meta)} documents into ColdStore.")

    if args.mode == "dry-run":
        return

    if args.backend == "hf":
        llm = HuggingFaceLocalClient(model_name=args.model, load_in_4bit=True)
    else:
        llm = OpenAICompatibleClient(
            base_url=args.base_url,
            model_name=args.model,
            api_key=args.api_key,
            num_ctx=(args.num_ctx or None),
            seed=args.seed,
            reasoning_effort=(args.reasoning_effort or None),
        )

    os.makedirs(args.out_dir, exist_ok=True)

    # 1. Evaluate B1 Flat RAG under multi-document interference
    if not args.skip_b1:
        t0 = time.time()
        b1_rows = []
        b1_ctx_lens = []
        for q in questions:
            ctx = flat_rag.format_context(q["question"], top_k=5)
            b1_ctx_lens.append(len(ctx))
            ans = llm.generate(ANSWER_CONTEXT_SYSTEM_PROMPT, f"{ctx}\n\nQUESTION:\n{q['question']}", max_new_tokens=384)
            b1_rows.append(
                {
                    "id": q["id"],
                    "category": q["category"],
                    "context_chars": len(ctx),
                    "answer": ans,
                    "metrics": score_answer_deterministic(ans, q["required_facts"], q["forbidden_traps"]),
                }
            )
        b1_net = round(sum(r["metrics"]["net_score"] for r in b1_rows) / len(b1_rows), 4)
        b1_traps = sum(len(r["metrics"]["triggered_traps"]) for r in b1_rows)
        b1_avg_ctx = round(sum(b1_ctx_lens) / max(1, len(b1_ctx_lens)), 1)
        print(f"[Exp1_B1_flat_rag] avg_net_score={b1_net:.3f} | traps={b1_traps} | avg_ctx={b1_avg_ctx:.0f} chars | time={time.time()-t0:.1f}s")
        with open(os.path.join(args.out_dir, "Exp1_B1_flat_rag.json"), "w", encoding="utf-8") as f:
            json.dump({"avg_net_score": b1_net, "traps": b1_traps, "avg_context_chars": b1_avg_ctx, "seed": args.seed, "num_ctx": args.num_ctx, "rows": b1_rows}, f, indent=2)

    # 2. Build (or reuse) Mental Palace v3: ingest superseded prior FIRST, then overlapping papers, then 2026 anchor
    if args.reuse_palace:
        palace = MentalPalace.load(args.reuse_palace)
        sleep_rep = palace.sleep_consolidate(llm=llm)
        palace.save(os.path.join(args.out_dir, "exp1_palace_post_sleep_v3"))
        print(f"Reused Exp 1 Mental Palace from {args.reuse_palace}, v3 sleep={json.dumps(sleep_rep)}")
    else:
        palace = MentalPalace(store)
        prior_ptr = store.documents["prior_model_2022"].chunk_ids[0]
        old_c1, _ = palace.propose_claim(
            "Halted protein synthesis",
            "causes",
            "Growth-induced pressure build-up",
            polarity=-1,
            mechanism="Prior model coupled pressure directly to total protein content.",
            boundary_conditions=["Phase 3 mechanical confinement"],
            evidence_ptrs=[prior_ptr],
            confidence=0.7,
        )

        # Extract claims from anchor paper (all Results/Discussion/Abstract chunks) + sampled distractor chunks
        extract_chunks = [
            c for c in store.chunks.values()
            if c.doc_id == "nature_2026_confinement"
            and c.section in ("Body", "Abstract", "Introduction", "Results", "Discussion")
        ]
        for doc_id, doc in store.documents.items():
            if doc_id not in ("nature_2026_confinement", "prior_model_2022"):
                extract_chunks.extend([store.chunks[cid] for cid in doc.chunk_ids[: args.max_chunks_per_distractor]])

        committed = 0
        for ch in extract_chunks:
            raw = llm.generate(
                EXTRACTION_SYSTEM_PROMPT,
                f"doc_id: {ch.doc_id}\nchunk_id: {ch.chunk_id}\nsection: {ch.section}\n\nEXCERPT:\n{ch.text}",
                max_new_tokens=512,
                temperature=0.0,
            )
            for item in parse_extracted_claims_json(raw):
                try:
                    cause = str(item.get("cause", "")).strip()
                    effect = str(item.get("effect", "")).strip()
                    if not cause or not effect:
                        continue
                    pol = int(item.get("polarity", 1))
                    if pol not in (-1, 0, 1):
                        pol = 1
                    conf = min(1.0, max(0.05, float(item.get("confidence", 0.8))))
                    conds = list(item.get("boundary_conditions", []) or [])
                    # Keep boundary_conditions pure for physical/experimental conditions;
                    # document provenance is tracked automatically in CausalClaim.source_docs.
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
                    committed += 1
                except Exception:
                    continue

        # Explicitly supersede the 2022 prior claim once the 2026 anchor evidence is committed
        anchor_ptrs = [c.chunk_id for c, _ in store.search_bm25("spectinomycin osmolyte overpressurization", top_k=2)]
        if anchor_ptrs:
            new_c1, _ = palace.propose_claim(
                "Halted protein synthesis",
                "coexists_with",
                "Growth-induced pressure build-up",
                polarity=1,
                mechanism="Pre-existing enzymes continue synthesizing small trapped osmolytes linearly under nutrient perfusion.",
                boundary_conditions=["Phase 3 mechanical confinement", "continuous nutrient perfusion"],
                quantitative_note="~300 kPa linear increase; validated with spectinomycin",
                evidence_ptrs=anchor_ptrs,
                confidence=0.95,
            )
            palace.supersede_claim(old_c1.claim_id, new_c1.claim_id, reason="Superseded by July 2026 Nature Communications spectinomycin + β-lactamase experiments.")

        sleep_rep = palace.sleep_consolidate(llm=llm)
        palace.save(os.path.join(args.out_dir, "exp1_palace_post_sleep"))
        print(f"Exp1 Palace committed={committed}, sleep={json.dumps(sleep_rep)}")

    # 3. Evaluate B3 Mental Palace v3 under multi-document interference
    t1 = time.time()
    b3_rows = []
    ctx_lens = []
    for q in questions:
        _, ctx = palace.retrieve_context(
            q["question"],
            budget_profile=args.budget_profile,
            max_chars=(args.max_context_chars or None),
        )
        ctx_lens.append(len(ctx))
        ans = llm.generate(ANSWER_CONTEXT_SYSTEM_PROMPT, f"{ctx}\n\nQUESTION:\n{q['question']}", max_new_tokens=384)
        b3_rows.append(
            {
                "id": q["id"],
                "category": q["category"],
                "context_chars": len(ctx),
                "answer": ans,
                "metrics": score_answer_deterministic(ans, q["required_facts"], q["forbidden_traps"]),
            }
        )
    b3_net = round(sum(r["metrics"]["net_score"] for r in b3_rows) / len(b3_rows), 4)
    b3_traps = sum(len(r["metrics"]["triggered_traps"]) for r in b3_rows)
    avg_ctx = round(sum(ctx_lens) / max(1, len(ctx_lens)), 1)
    print(f"[Exp1_B3_palace_v3] avg_net_score={b3_net:.3f} | traps={b3_traps} | avg_ctx={avg_ctx:.0f} chars | time={time.time()-t1:.1f}s")
    with open(os.path.join(args.out_dir, "Exp1_B3_palace_v3.json"), "w", encoding="utf-8") as f:
        json.dump({"avg_net_score": b3_net, "traps": b3_traps, "avg_context_chars": avg_ctx, "seed": args.seed, "num_ctx": args.num_ctx, "rows": b3_rows}, f, indent=2)


if __name__ == "__main__":
    main()
