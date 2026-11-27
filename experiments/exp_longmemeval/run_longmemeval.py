"""External Benchmark: LongMemEval (`knowledge-update` split, xiaowu0162/longmemeval-cleaned).

Third-party public benchmark testing whether Mental Palace (Opt-In Hybrid FTS5+Dense RRF +
EvoSCM Phase 2 Epistemic Supersession) outperforms modern 2026 RAG baselines on real
multi-session conversational knowledge updates — with ZERO oracle hints during retrieval.

Compared systems (same ColdStore, same embedder, same QA LLM):
  1. B1_bm25_k5             : Pure BM25 (top-5)
  2. B2_dense_k5            : Pure Dense embeddings (top-5)
  3. B3_hybrid_rrf_k5       : Hybrid BM25 + Dense Reciprocal Rank Fusion (top-5)
  4. B4_hybrid_rerank_k5    : Hybrid RRF top-15 -> LLM Cross-Reranker top-5
  5. P_palace_hybrid_evoscm : Mental Palace + Hybrid RRF + EvoSCM Phase 2 Epistemic Gating (top-5)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if os.path.join(ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "src"))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from palace.cold_store import ColdStore, HttpEmbeddingClient
from palace.llm_client import OpenAICompatibleClient, parse_json_object
from palace.mental_palace import MentalPalace
from palace.schema import ColdChunk

LONGMEMEVAL_S_URL = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/"
    "longmemeval_s_cleaned.json"
)
DEFAULT_CACHE_PATH = "/tmp/longmemeval_s_cleaned.json"
DEFAULT_OUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")

LONGMEMEVAL_QA_SYSTEM_PROMPT = """You are a precise conversational memory assistant.
Answer the user's question concisely using ONLY the provided dated memory excerpts.
CRITICAL: User facts, preferences, counts, locations, and records can change over time.
Always trust the MOST RECENT valid update and ignore superseded/outdated earlier values."""

LONGMEMEVAL_JUDGE_SYSTEM_PROMPT = """You are a strict LongMemEval benchmark grader.
Given a QUESTION, the GOLD_ANSWER (ground truth), and a MODEL_ANSWER, determine whether MODEL_ANSWER is factually correct and consistent with GOLD_ANSWER.
For knowledge-update questions, the model must report the updated/current answer (not an outdated earlier value).
Return ONLY valid JSON:
{"correct": true, "reason": "1-sentence justification"}"""

RERANKER_SYSTEM_PROMPT = """You are a precision search reranker for dated conversational memory.
Given a user QUESTION and numbered candidate passages (each showing session_id, date, and an excerpt), select the top K passages that are most relevant and up-to-date for accurately answering the question.
Return ONLY valid JSON:
{"ranked_indices": [0, 3, 1, 4, 2]}
Order indices from most relevant to least relevant, returning exactly K unique valid integer indices."""


def parse_session_date_int(date_str: str) -> int:
    """Parse LongMemEval date string like '2023/05/23 (Tue) 13:01' into sortable YYYYMMDDHHMM int."""
    m = re.search(r"(\d{4})[/-](\d{2})[/-](\d{2})(?:.*?(\d{2}):(\d{2}))?", str(date_str or ""))
    if not m:
        return 0
    yr, mo, dy = int(m.group(1)), int(m.group(2)), int(m.group(3))
    hh = int(m.group(4)) if m.group(4) else 0
    mm = int(m.group(5)) if m.group(5) else 0
    return (((yr * 100 + mo) * 100 + dy) * 100 + hh) * 100 + mm


def format_session_text(session_turns: List[Dict[str, Any]], date_str: str) -> str:
    """Render a LongMemEval chat session cleanly with its date header."""
    lines = [f"[Session Date: {date_str}]"]
    for turn in session_turns:
        role = str(turn.get("role", "user")).strip().capitalize()
        content = str(turn.get("content", "")).strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines)


def ensure_dataset(dataset_path: str) -> str:
    if os.path.isfile(dataset_path):
        return dataset_path
    os.makedirs(os.path.dirname(os.path.abspath(dataset_path)), exist_ok=True)
    print(f"[longmemeval] Downloading {LONGMEMEVAL_S_URL} -> {dataset_path} ...", flush=True)
    urllib.request.urlretrieve(LONGMEMEVAL_S_URL, dataset_path)
    return dataset_path


def load_knowledge_update_subset(dataset_path: str, limit: int = 15) -> List[Dict[str, Any]]:
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    ku = [x for x in data if x.get("question_type") == "knowledge-update"]
    return ku[:limit] if limit > 0 else ku


def build_question_cold_store(
    item: Dict[str, Any],
    embedder: Optional[Any] = None,
    chunk_words: int = 250,
    overlap_words: int = 40,
) -> Tuple[ColdStore, Dict[str, str]]:
    """Ingest all haystack sessions for one LongMemEval question into a ColdStore (zero oracle info)."""
    store = ColdStore(embedder=embedder)
    session_dates: Dict[str, str] = {}
    sids = item["haystack_session_ids"]
    dates = item["haystack_dates"]
    sessions = item["haystack_sessions"]

    for sid, d_str, turns in zip(sids, dates, sessions):
        session_dates[sid] = d_str
        text = format_session_text(turns, d_str)
        ts_int = parse_session_date_int(d_str)
        store.ingest_text(
            doc_id=sid,
            title=f"Chat Session {d_str}",
            text=text,
            source=f"longmemeval://{sid}",
            published_year=ts_int,
            chunk_words=chunk_words,
            overlap_words=overlap_words,
        )
    return store, session_dates


def _format_chunks_context(header: str, hits: List[Tuple[ColdChunk, float]], session_dates: Dict[str, str]) -> str:
    parts = [f"=== {header} ==="]
    for ch, sc in hits:
        d_str = session_dates.get(ch.doc_id, "")
        parts.append(f"--- [{ch.chunk_id} | date={d_str} | score={sc:.4f}] ---\n{ch.text}")
    return "\n".join(parts)


def retrieve_hybrid_rerank(
    store: ColdStore,
    session_dates: Dict[str, str],
    query: str,
    llm: Any,
    top_k: int = 5,
    candidate_k: int = 15,
) -> List[Tuple[ColdChunk, float]]:
    candidates = store.search_hybrid(query, top_k=candidate_k, pool_k=25)
    if len(candidates) <= top_k:
        return candidates

    lines = [f"QUESTION: {query}", f"Select exactly K={top_k} best passage indices.", "", "CANDIDATES:"]
    for idx, (ch, _) in enumerate(candidates):
        d_str = session_dates.get(ch.doc_id, "")
        preview = re.sub(r"\s+", " ", ch.text).strip()[:420]
        lines.append(f"[{idx}] session={ch.doc_id} | date={d_str} | {preview}")

    picked: List[int] = []
    try:
        raw = llm.generate(RERANKER_SYSTEM_PROMPT, "\n".join(lines), max_new_tokens=160, temperature=0.0)
        obj = parse_json_object(raw)
        for item in (obj.get("ranked_indices") or []):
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

    for i in range(len(candidates)):
        if len(picked) >= top_k:
            break
        if i not in picked:
            picked.append(i)
    return [(candidates[i][0], 1.0 / (rank + 1)) for rank, i in enumerate(picked[:top_k])]


def retrieve_palace_hybrid_evoscm(
    store: ColdStore,
    session_dates: Dict[str, str],
    query: str,
    llm: Optional[Any],
    top_k: int = 5,
    candidate_k: int = 12,
) -> Tuple[str, List[ColdChunk], Dict[str, Any]]:
    """Retrieval-scoped Mental Palace with Opt-In Hybrid RRF + EvoSCM Phase 2 Epistemic Gating.

    Zero oracle leakage: operates strictly on the Hybrid RRF top-`candidate_k` chunks,
    runs EvoSCM cross-date supersession over the matched session excerpts, gates superseded
    sessions to weight <= 0.02, and emits an epistemic briefing with explicit outdated guardrails.
    """
    candidates = store.search_hybrid(query, top_k=candidate_k, pool_k=25)
    if not candidates:
        return "", [], {"docs_superseded": 0}

    # Build a focused session-level ColdStore from the retrieved candidate chunks (preserving exact dates)
    by_session: Dict[str, List[ColdChunk]] = defaultdict(list)
    for ch, _ in candidates:
        by_session[ch.doc_id].append(ch)

    scoped_store = ColdStore(embedder=store.embedder, embed_model_name=store.embed_model_name)
    for sid, chs in by_session.items():
        orig_doc = store.documents[sid]
        d_str = session_dates.get(sid, "")
        merged_text = "\n\n".join(c.text for c in chs)
        scoped_store.ingest_text(
            doc_id=sid,
            title=f"Session {d_str}",
            text=merged_text,
            source=orig_doc.source,
            published_year=orig_doc.published_year,
            chunk_words=400,
            overlap_words=20,
        )

    palace = MentalPalace(scoped_store)
    sleep_rep = palace.sleep_consolidate(llm=llm)

    # Apply epistemic passage weights from EvoSCM Phase 2 (whole-session supersession)
    weights = palace._passage_epistemic_weights()
    superseded_sessions = {
        scoped_store.chunks[cid].doc_id
        for cid, w in weights.items()
        if w <= 0.02 + 1e-6 and cid in scoped_store.chunks
    }

    # EvoSCM Phase 3: sub-session atomic conversational fact supersession
    fact_rep = palace.extract_and_supersede_facts(llm=llm, query=query)
    fact_details = list(fact_rep.get("superseded_fact_details", []))
    latest_fact_sessions = {d["new_doc_id"] for d in fact_details}
    stale_fact_sessions = (
        {d["old_doc_id"] for d in fact_details}
        - superseded_sessions
        - latest_fact_sessions
    )

    scored: List[Tuple[ColdChunk, float]] = []
    for ch, sc in candidates:
        if ch.doc_id in superseded_sessions:
            w = 0.02
        elif ch.doc_id in stale_fact_sessions:
            w = 0.5
        elif ch.doc_id in latest_fact_sessions:
            w = 1.15
        else:
            w = 1.0
        scored.append((ch, sc * w))
    scored.sort(key=lambda x: x[1], reverse=True)
    final_hits = scored[:top_k]

    guardrail_lines: List[str] = []
    if superseded_sessions or fact_details:
        guardrail_lines.append("=== EPISTEMIC GUARDRAILS (SUPERSEDED / OUTDATED SESSIONS & FACTS) ===")
        for sid in sorted(superseded_sessions):
            guardrail_lines.append(
                f"- [SUPERSEDED] Session {sid} (date={session_dates.get(sid, '')}) was superseded by a more recent update; do NOT report its outdated values as current."
            )
        for det in fact_details:
            guardrail_lines.append(
                f"- [SUPERSEDED FACT] {det['entity']} / {det['attribute']}: outdated value '{det['old_value']}' "
                f"(session {det['old_doc_id']}) was updated to '{det['new_value']}' (session {det['new_doc_id']}). "
                f"Report ONLY the updated value."
            )
        guardrail_lines.append("")

    body = _format_chunks_context("MENTAL PALACE ACTIVE EXCERPTS (HYBRID + EVOSCM)", final_hits, session_dates)
    ctx = "\n".join(guardrail_lines) + body
    return ctx, [ch for ch, _ in final_hits], {**sleep_rep, **fact_rep}


def evaluate_retrieval_metrics(
    retrieved_chunks: List[ColdChunk],
    answer_session_ids: List[str],
    session_dates: Dict[str, str],
) -> Dict[str, Any]:
    """Deterministic retrieval audit: did top-K capture the LATEST updated session and suppress older ones?"""
    if not answer_session_ids:
        return {"latest_hit": False, "stale_in_top_k": False, "any_answer_hit": False}
    ordered_ans = sorted(answer_session_ids, key=lambda sid: parse_session_date_int(session_dates.get(sid, "")))
    latest_sid = ordered_ans[-1]
    stale_sids = set(ordered_ans[:-1])
    ret_sids = {ch.doc_id for ch in retrieved_chunks}
    return {
        "latest_session_id": latest_sid,
        "latest_hit": latest_sid in ret_sids,
        "stale_in_top_k": bool(ret_sids & stale_sids),
        "any_answer_hit": bool(ret_sids & set(answer_session_ids)),
    }


def judge_answer(llm: Any, question: str, gold_answer: str, model_answer: str) -> Tuple[bool, str]:
    prompt = (
        f"QUESTION: {question}\n"
        f"GOLD_ANSWER: {gold_answer}\n"
        f"MODEL_ANSWER: {model_answer}"
    )
    try:
        raw = llm.generate(LONGMEMEVAL_JUDGE_SYSTEM_PROMPT, prompt, max_new_tokens=128, temperature=0.0)
        obj = parse_json_object(raw)
        return bool(obj.get("correct", False)), str(obj.get("reason", "")).strip()
    except Exception as exc:
        return False, f"judge_error: {exc}"


def run_benchmark(
    items: List[Dict[str, Any]],
    *,
    mode: str = "retrieval-eval",
    llm: Optional[OpenAICompatibleClient] = None,
    embedder: Optional[Any] = None,
    top_k: int = 5,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    system_rows: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for idx, item in enumerate(items, 1):
        qid = item["question_id"]
        question = item["question"]
        gold = str(item["answer"])
        ans_sids = list(item.get("answer_session_ids", []))
        print(f"[longmemeval] [{idx}/{len(items)}] {qid}: {question[:72]}...", flush=True)

        store, session_dates = build_question_cold_store(item, embedder=embedder)

        # 1. B1_bm25_k5
        bm25_hits = store.search_bm25(question, top_k=top_k)
        systems_for_q: List[Tuple[str, str, List[ColdChunk], Dict[str, Any]]] = [
            ("B1_bm25_k5", _format_chunks_context("BM25 EXCERPTS", bm25_hits, session_dates), [c for c, _ in bm25_hits], {})
        ]

        # 2. B2_dense_k5 & 3. B3_hybrid_rrf_k5
        if embedder is not None:
            dense_hits = store.search_dense(question, top_k=top_k)
            hybrid_hits = store.search_hybrid(question, top_k=top_k, pool_k=25)
            systems_for_q.append(
                ("B2_dense_k5", _format_chunks_context("DENSE RAG EXCERPTS", dense_hits, session_dates), [c for c, _ in dense_hits], {})
            )
            systems_for_q.append(
                ("B3_hybrid_rrf_k5", _format_chunks_context("HYBRID BM25+DENSE RRF", hybrid_hits, session_dates), [c for c, _ in hybrid_hits], {})
            )

        # 4. B4_hybrid_rerank_k5 & 5. P_palace_hybrid_evoscm (when LLM provided)
        if llm is not None:
            rerank_hits = retrieve_hybrid_rerank(store, session_dates, question, llm, top_k=top_k, candidate_k=15)
            systems_for_q.append(
                ("B4_hybrid_rerank_k5", _format_chunks_context("HYBRID RRF + LLM RERANKER", rerank_hits, session_dates), [c for c, _ in rerank_hits], {})
            )
            p_ctx, p_chunks, p_meta = retrieve_palace_hybrid_evoscm(
                store, session_dates, question, llm, top_k=top_k, candidate_k=12
            )
            systems_for_q.append(("P_palace_hybrid_evoscm", p_ctx, p_chunks, p_meta))

        for sys_name, ctx, chunks, meta in systems_for_q:
            ret_m = evaluate_retrieval_metrics(chunks, ans_sids, session_dates)
            row: Dict[str, Any] = {
                "question_id": qid,
                "question": question,
                "gold_answer": gold,
                "context_chars": len(ctx),
                **ret_m,
            }
            if meta:
                row["docs_superseded"] = int(meta.get("docs_superseded", 0))
            if mode == "full" and llm is not None:
                ans = llm.generate(
                    LONGMEMEVAL_QA_SYSTEM_PROMPT,
                    f"{ctx}\n\nQUESTION (Date: {item.get('question_date', '')}):\n{question}",
                    max_new_tokens=256,
                    temperature=0.0,
                )
                correct, reason = judge_answer(llm, question, gold, ans)
                row["answer"] = ans
                row["correct"] = correct
                row["judge_reason"] = reason
            system_rows[sys_name].append(row)

    summary: Dict[str, Dict[str, Any]] = {}
    for sys_name, rows in system_rows.items():
        n = max(1, len(rows))
        entry: Dict[str, Any] = {
            "num_questions": len(rows),
            "latest_session_recall_at_k": round(sum(1 for r in rows if r["latest_hit"]) / n, 4),
            "stale_session_rate_at_k": round(sum(1 for r in rows if r["stale_in_top_k"]) / n, 4),
            "avg_context_chars": round(sum(r["context_chars"] for r in rows) / n, 1),
            "rows": rows,
        }
        if mode == "full":
            entry["judge_accuracy"] = round(sum(1 for r in rows if r.get("correct")) / n, 4)
        if any("docs_superseded" in r for r in rows):
            entry["avg_docs_superseded"] = round(sum(r.get("docs_superseded", 0) for r in rows) / n, 2)
        summary[sys_name] = entry

    out: Dict[str, Any] = {
        "benchmark": "LongMemEval (xiaowu0162/longmemeval-cleaned) | knowledge-update",
        "mode": mode,
        "num_questions": len(items),
        "top_k": top_k,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "systems": summary,
    }
    if llm is not None:
        out["model"] = llm.model_name
        out["token_usage"] = {
            "calls": llm.total_calls,
            "prompt_tokens": llm.total_prompt_tokens,
            "completion_tokens": llm.total_completion_tokens,
            "reasoning_tokens": llm.total_reasoning_tokens,
        }
    return out


def format_summary_markdown(report: Dict[str, Any]) -> str:
    is_full = report["mode"] == "full"
    if is_full:
        lines = [
            "| System | Judge Acc | Latest Recall@5 | Stale Rate@5 | Avg Chars |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, m in report["systems"].items():
            lines.append(
                f"| {name} | {m['judge_accuracy']:.3f} | {m['latest_session_recall_at_k']:.3f} "
                f"| {m['stale_session_rate_at_k']:.3f} | {m['avg_context_chars']:.0f} |"
            )
    else:
        lines = [
            "| System | Latest Recall@5 | Stale Rate@5 | Avg Chars |",
            "|---|---:|---:|---:|",
        ]
        for name, m in report["systems"].items():
            lines.append(
                f"| {name} | {m['latest_session_recall_at_k']:.3f} "
                f"| {m['stale_session_rate_at_k']:.3f} | {m['avg_context_chars']:.0f} |"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run External LongMemEval knowledge-update Benchmark")
    parser.add_argument("--mode", choices=["retrieval-eval", "full"], default="retrieval-eval")
    parser.add_argument("--dataset-path", default=DEFAULT_CACHE_PATH)
    parser.add_argument("--limit", type=int, default=15, help="Number of knowledge-update questions (0 = all 78)")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--reasoning-effort", default="")
    parser.add_argument("--embed-model", default="nomic-embed-text")
    parser.add_argument("--embed-base-url", default="http://localhost:11434/v1")
    parser.add_argument("--report-tag", default="")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    path = ensure_dataset(args.dataset_path)
    items = load_knowledge_update_subset(path, limit=args.limit)

    embedder = (
        HttpEmbeddingClient(model_name=args.embed_model, base_url=args.embed_base_url)
        if args.embed_model.strip()
        else None
    )
    llm = (
        OpenAICompatibleClient(
            base_url=args.base_url,
            model_name=args.model,
            api_key=args.api_key,
            num_ctx=None,
            reasoning_effort=(args.reasoning_effort or None),
        )
        if args.mode == "full"
        else None
    )

    report = run_benchmark(items, mode=args.mode, llm=llm, embedder=embedder, top_k=args.top_k)
    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"_{re.sub(r'[^a-zA-Z0-9._-]+', '_', args.report_tag.strip())}" if args.report_tag.strip() else ""
    out_path = os.path.join(args.out_dir, f"longmemeval_ku_{args.mode}_n{len(items)}{tag}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n=== LONGMEMEVAL KNOWLEDGE-UPDATE ({args.mode}, N={len(items)}, {report['elapsed_sec']}s) ===")
    print(format_summary_markdown(report))
    if "token_usage" in report:
        print(f"\nToken usage: {report['token_usage']}")
    print(f"Saved report to {out_path}")


if __name__ == "__main__":
    main()
