#!/usr/bin/env python3
"""Experiment 0 Runner — Contamination-Free Scientific Learning on Nature Communications (July 2026).

Modes:
  --mode dry-run : CPU-only sanity check (ColdStore + FlatRAG + benchmark integrity, 0 GPU cost)
  --mode b0      : Run B0 (Pure Small LLM, no external memory) to measure prior knowledge vs hallucination
  --mode full    : Run B0 -> B1 (Flat RAG) -> B2 (Mental Palace raw) -> B3 (Mental Palace + Sleep + Lazy Read)

Checkpoints are saved after every stage so Google Colab disconnects never lose progress.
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

from palace import ColdStore, FlatRAGBaseline, MentalPalace
from palace.llm_client import (
    ANSWER_B0_SYSTEM_PROMPT,
    ANSWER_CONTEXT_SYSTEM_PROMPT,
    EXTRACTION_SYSTEM_PROMPT,
    HuggingFaceLocalClient,
    OpenAICompatibleClient,
    parse_extracted_claims_json,
    score_answer_deterministic,
)
from palace.schema import ClaimStatus


def load_benchmark(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_cold_store(benchmark: Dict[str, Any], root: str) -> ColdStore:
    txt_rel = benchmark["source_paper"]["local_text"]
    txt_path = os.path.join(root, txt_rel)
    with open(txt_path, "r", encoding="utf-8") as f:
        raw_text = f.read()
    # Keep text up to References to avoid bibliography noise during extraction
    ref_idx = raw_text.find("\nReferences\n")
    body_text = raw_text[:ref_idx] if ref_idx != -1 else raw_text

    store = ColdStore()
    store.ingest_text(
        doc_id="nature_2026_confinement",
        title=benchmark["source_paper"]["title"],
        text=body_text,
        source=benchmark["source_paper"]["doi"],
        published_year=2026,
        chunk_words=280,
        overlap_words=45,
    )
    return store


def populate_palace_with_llm(palace: MentalPalace, llm: Any, max_chunks: int = 0) -> Dict[str, Any]:
    """Extract causal claims with boundary conditions from ALL Results/Discussion/Abstract chunks (0 = no cap)."""
    target_chunks = [
        c for c in palace.cold_store.chunks.values()
        if c.section in ("Body", "Abstract", "Introduction", "Results", "Discussion")
    ]
    if max_chunks > 0:
        target_chunks = target_chunks[:max_chunks]

    committed = 0
    rejected = 0
    warnings_total = 0

    for ch in target_chunks:
        user_prompt = f"chunk_id: {ch.chunk_id}\nsection: {ch.section}\n\nEXCERPT:\n{ch.text}"
        raw = llm.generate(EXTRACTION_SYSTEM_PROMPT, user_prompt, max_new_tokens=512, temperature=0.0)
        extracted = parse_extracted_claims_json(raw)
        for item in extracted:
            try:
                cause = str(item.get("cause", "")).strip()
                effect = str(item.get("effect", "")).strip()
                relation = str(item.get("relation", "causes")).strip()
                if not cause or not effect:
                    rejected += 1
                    continue
                pol = int(item.get("polarity", 1))
                if pol not in (-1, 0, 1):
                    pol = 1
                conf = float(item.get("confidence", 0.8))
                conf = min(1.0, max(0.05, conf))
                _, warns = palace.propose_claim(
                    cause_name=cause,
                    relation=relation,
                    effect_name=effect,
                    evidence_ptrs=[ch.chunk_id],
                    polarity=pol,
                    mechanism=str(item.get("mechanism", "")),
                    boundary_conditions=list(item.get("boundary_conditions", []) or []),
                    quantitative_note=str(item.get("quantitative_note", "")),
                    status=ClaimStatus.ACTIVE,
                    confidence=conf,
                    domain="microbial_mechanobiology",
                )
                committed += 1
                warnings_total += len(warns)
            except Exception:
                rejected += 1

    return {
        "chunks_processed": len(target_chunks),
        "claims_committed": committed,
        "claims_rejected": rejected,
        "controller_warnings": warnings_total,
    }


def evaluate_config(
    config_name: str,
    questions: List[Dict[str, Any]],
    answer_fn,
    out_dir: str,
) -> Dict[str, Any]:
    results = []
    ctx_lengths: List[int] = []
    t0 = time.time()
    for q in questions:
        out = answer_fn(q["question"])
        if isinstance(out, tuple):
            ans, ctx_chars = out
        else:
            ans, ctx_chars = out, 0
        ctx_lengths.append(int(ctx_chars))
        metrics = score_answer_deterministic(ans, q["required_facts"], q["forbidden_traps"])
        results.append(
            {
                "id": q["id"],
                "category": q["category"],
                "question": q["question"],
                "context_chars": int(ctx_chars),
                "answer": ans,
                "metrics": metrics,
            }
        )
    elapsed = round(time.time() - t0, 2)
    avg_recall = round(sum(r["metrics"]["fact_recall"] for r in results) / max(1, len(results)), 4)
    avg_net = round(sum(r["metrics"]["net_score"] for r in results) / max(1, len(results)), 4)
    total_traps = sum(len(r["metrics"]["triggered_traps"]) for r in results)
    avg_ctx = round(sum(ctx_lengths) / max(1, len(ctx_lengths)), 1)

    summary = {
        "config": config_name,
        "elapsed_sec": elapsed,
        "avg_context_chars": avg_ctx,
        "avg_fact_recall": avg_recall,
        "avg_net_score": avg_net,
        "total_traps_triggered": total_traps,
        "per_question": results,
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{config_name}_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(
        f"[{config_name}] avg_fact_recall={avg_recall:.3f} | avg_net_score={avg_net:.3f} | "
        f"traps={total_traps} | avg_ctx={avg_ctx:.0f} chars | time={elapsed}s"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment 0 (Nature 2026 Bacterial Confinement)")
    parser.add_argument("--mode", choices=["dry-run", "b0", "full"], default="dry-run")
    parser.add_argument("--backend", choices=["hf", "openai"], default="hf")
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "outputs"))
    parser.add_argument("--max-extract-chunks", type=int, default=0, help="0 = all non-Methods/References chunks")
    parser.add_argument("--skip-b0", action="store_true", help="Skip B0 in full mode if already benchmarked")
    parser.add_argument("--limit-questions", type=int, default=0, help="0 = all 20 questions")
    parser.add_argument("--num-ctx", type=int, default=8192, help="Context window for Ollama native /api/chat")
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
    parser.add_argument("--reuse-palace", default="", help="Optional path to existing saved palace dir (skips re-extraction)")
    args = parser.parse_args()

    bench_path = os.path.join(os.path.dirname(__file__), "benchmark.json")
    benchmark = load_benchmark(bench_path)
    questions = benchmark["questions"]
    if args.limit_questions > 0:
        questions = questions[: args.limit_questions]

    cold_store = build_cold_store(benchmark, ROOT)
    flat_rag = FlatRAGBaseline(cold_store)
    flat_rag.build_index()

    if args.mode == "dry-run":
        print(f"Loaded benchmark: {benchmark['benchmark_id']} ({len(questions)} questions)")
        print(f"ColdStore chunks: {len(cold_store.chunks)}")
        sample_q = questions[0]["question"]
        hits = flat_rag.retrieve(sample_q, top_k=3)
        print("Sample FlatRAG top-3 chunks for F01:")
        for ch, sc in hits:
            print(f"  - {ch.chunk_id} ({ch.section}) score={sc:.3f}")
        return

    if args.backend == "hf":
        llm = HuggingFaceLocalClient(model_name=args.model, load_in_4bit=True)
    else:
        llm = OpenAICompatibleClient(base_url=args.base_url, model_name=args.model, num_ctx=args.num_ctx, seed=args.seed)

    # B0: Pure Small LLM (measures baseline knowledge & hallucination rate)
    if args.mode == "b0" or not args.skip_b0:
        evaluate_config(
            "B0_pure_llm",
            questions,
            lambda q: (llm.generate(ANSWER_B0_SYSTEM_PROMPT, q, max_new_tokens=384, temperature=0.0), 0),
            args.out_dir,
        )
    if args.mode == "b0":
        return

    # B1: Standard Flat RAG
    def answer_b1(q: str):
        ctx = flat_rag.format_context(q, top_k=5)
        return llm.generate(ANSWER_CONTEXT_SYSTEM_PROMPT, f"{ctx}\n\nQUESTION:\n{q}", max_new_tokens=384, temperature=0.0), len(ctx)

    evaluate_config("B1_flat_rag", questions, answer_b1, args.out_dir)

    # Build (or reuse) Mental Palace from the same ColdStore
    if args.reuse_palace:
        palace = MentalPalace.load(args.reuse_palace)
        print(f"Reused saved Mental Palace from {args.reuse_palace}: {palace.stats()}")
    else:
        palace = MentalPalace(cold_store)
        extract_stats = populate_palace_with_llm(palace, llm, max_chunks=args.max_extract_chunks)
        palace.save(os.path.join(args.out_dir, "palace_pre_sleep"))
        print("Extraction stats:", json.dumps(extract_stats))

    # B2: Mental Palace WITHOUT sleep consolidation, WITHOUT dual passage graph, WITHOUT lazy cold read
    def answer_b2(q: str):
        res = palace.query(q, lazy_read_chunks=0, use_epistemic_weights=False, use_dual_passage_graph=False)
        ctx = palace.format_context_for_llm(
            res,
            include_cold_excerpts=False,
            max_chars=(args.max_context_chars or None),
            budget_profile=args.budget_profile,
        )
        return llm.generate(ANSWER_CONTEXT_SYSTEM_PROMPT, f"{ctx}\n\nQUESTION:\n{q}", max_new_tokens=384, temperature=0.0), len(ctx)

    evaluate_config("B2_palace_raw", questions, answer_b2, args.out_dir)

    # Sleep-Time Consolidation (Entity Resolution + EvoSCM Conflict Revision + MDL merge + curiosity frontier)
    sleep_report = palace.sleep_consolidate(llm=llm)
    palace.save(os.path.join(args.out_dir, "palace_post_sleep"))
    print("Sleep report:", json.dumps(sleep_report, indent=2))

    # B3: Full Mental Palace v2/v3 (Dual-Layer Epistemic PPR + Hub Damping + Sleep + Adaptive Context Budget)
    def answer_b3(q: str):
        _, ctx = palace.retrieve_context(
            q,
            budget_profile=args.budget_profile,
            max_chars=(args.max_context_chars or None),
        )
        return llm.generate(ANSWER_CONTEXT_SYSTEM_PROMPT, f"{ctx}\n\nQUESTION:\n{q}", max_new_tokens=384, temperature=0.0), len(ctx)

    evaluate_config("B3_palace_full", questions, answer_b3, args.out_dir)


if __name__ == "__main__":
    main()
