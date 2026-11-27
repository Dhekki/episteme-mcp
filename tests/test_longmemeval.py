"""Deterministic CPU unit tests for the external LongMemEval knowledge-update runner."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if os.path.join(ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "src"))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from experiments.exp_longmemeval.run_longmemeval import (
    evaluate_retrieval_metrics,
    parse_session_date_int,
    run_benchmark,
)


def test_longmemeval_date_parsing_and_end_to_end_evoscm_suppression() -> None:
    assert parse_session_date_int("2023/05/23 (Tue) 13:01") == 202305231301
    assert parse_session_date_int("2023/05/30 (Tue) 13:53") > parse_session_date_int("2023/05/23 (Tue) 13:01")

    sample_item = {
        "question_id": "test_ku_1",
        "question_type": "knowledge-update",
        "question": "What is my current personal best time in the charity 5K run?",
        "question_date": "2023/06/05 (Mon) 10:00",
        "answer": "25 minutes and 50 seconds (25:50)",
        "answer_session_ids": ["sess_old", "sess_new"],
        "haystack_session_ids": ["sess_old", "sess_noise", "sess_new"],
        "haystack_dates": [
            "2023/05/23 (Tue) 13:01",
            "2023/05/25 (Thu) 09:00",
            "2023/05/30 (Tue) 13:53",
        ],
        "haystack_sessions": [
            [
                {"role": "user", "content": "I ran the charity 5K run and set a personal best time of 27:30."},
                {"role": "assistant", "content": "Great job on your 27:30 charity 5K run personal best!"},
            ],
            [
                {"role": "user", "content": "I cooked pasta with basil pesto for dinner."},
                {"role": "assistant", "content": "Sounds delicious!"},
            ],
            [
                {"role": "user", "content": "Update on my charity 5K run: I beat my earlier personal best time and finished in 25:50!"},
                {"role": "assistant", "content": "Congrats on your new 25:50 personal best time in the charity 5K run!"},
            ],
        ],
    }

    def _stub_embedder(texts):
        vecs = []
        for t in texts:
            low = t.lower()
            v0 = 1.0 if ("5k" in low or "personal best" in low or "charity" in low) else 0.0
            v1 = 1.0 if "pasta" in low else 0.0
            arr = np.array([v0, v1, 0.05], dtype=np.float32)
            arr /= np.linalg.norm(arr)
            vecs.append(arr)
        return np.stack(vecs, axis=0)

    class _StubLLM:
        model_name = "stub-frontier"
        total_calls = 0
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_reasoning_tokens = 0

        def generate(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 256, temperature: float = 0.0) -> str:
            self.total_calls += 1
            if "EvoSCM" in system_prompt:
                return json.dumps({"verdict": "supersedes_older", "reason": "sess_new updates the 5K personal best to 25:50."})
            if "reranker" in system_prompt.lower():
                return json.dumps({"ranked_indices": [0, 1]})
            if "grader" in system_prompt.lower():
                ok = "25:50" in user_prompt
                return json.dumps({"correct": ok, "reason": "Matches updated 25:50 time."})
            if "[SUPERSEDED] Session sess_old" in user_prompt:
                return "Your updated personal best time in the charity 5K run is 25:50."
            return "25:50"

    rep = run_benchmark([sample_item], mode="full", llm=_StubLLM(), embedder=_stub_embedder, top_k=1)
    assert rep["systems"]["P_palace_hybrid_evoscm"]["judge_accuracy"] == 1.0
    assert rep["systems"]["P_palace_hybrid_evoscm"]["latest_session_recall_at_k"] == 1.0
    assert rep["systems"]["P_palace_hybrid_evoscm"]["stale_session_rate_at_k"] == 0.0
    assert rep["systems"]["P_palace_hybrid_evoscm"]["avg_docs_superseded"] == 1.0

    # Verify evaluate_retrieval_metrics handles stale detection cleanly
    m = evaluate_retrieval_metrics([], ["sess_old", "sess_new"], {"sess_old": "2023/05/23", "sess_new": "2023/05/30"})
    assert m["latest_session_id"] == "sess_new" and m["latest_hit"] is False


def test_longmemeval_subsession_fact_supersession_when_doc_supersession_compatible() -> None:
    sample_item = {
        "question_id": "test_ku_subsession",
        "question_type": "knowledge-update",
        "question": "How many Korean restaurants have I tried?",
        "question_date": "2023/06/05 (Mon) 10:00",
        "answer": "4",
        "answer_session_ids": ["sess_old_multi", "sess_new_multi"],
        "haystack_session_ids": ["sess_old_multi", "sess_new_multi"],
        "haystack_dates": [
            "2023/04/10 (Mon) 11:00",
            "2023/05/18 (Thu) 18:30",
        ],
        "haystack_sessions": [
            [
                {"role": "user", "content": "I have tried 3 Korean restaurants so far and also started pottery class."},
                {"role": "assistant", "content": "That's awesome, 3 Korean restaurants and pottery class sound great!"},
            ],
            [
                {"role": "user", "content": "Checked out a new spot tonight, so I've now tried 4 Korean restaurants."},
                {"role": "assistant", "content": "Nice! 4 Korean restaurants now."},
            ],
        ],
    }

    def _stub_embedder(texts):
        vecs = []
        for t in texts:
            low = t.lower()
            v0 = 1.0 if ("korean" in low or "restaurant" in low) else 0.1
            v1 = 1.0 if "pottery" in low else 0.0
            arr = np.array([v0, v1, 0.05], dtype=np.float32)
            arr /= np.linalg.norm(arr)
            vecs.append(arr)
        return np.stack(vecs, axis=0)

    seen_prompts = []

    class _SubSessionStubLLM:
        model_name = "stub-subsession"
        total_calls = 0
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_reasoning_tokens = 0

        def generate(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 256, temperature: float = 0.0) -> str:
            self.total_calls += 1
            if "DOC_SUPERSESSION" in system_prompt or "NEWER_DOC supersedes OLDER_DOC" in system_prompt:
                return json.dumps({
                    "verdict": "compatible_or_unrelated",
                    "reason": "Multi-topic casual chat logs.",
                })
            if "atomic fact-tracking" in system_prompt.lower() or "entity-attribute-value" in system_prompt.lower():
                return json.dumps({
                    "facts": [
                        {
                            "doc_id": "sess_old_multi",
                            "entity": "user",
                            "attribute": "korean_restaurants",
                            "value": "3",
                            "supersedes_earlier": False,
                        },
                        {
                            "doc_id": "sess_new_multi",
                            "entity": "user",
                            "attribute": "korean_restaurants",
                            "value": "4",
                            "supersedes_earlier": True,
                        },
                    ]
                })
            if "reranker" in system_prompt.lower():
                return json.dumps({"ranked_indices": [0, 1]})
            if "grader" in system_prompt.lower():
                return json.dumps({"correct": "4" in user_prompt, "reason": "Matches updated 4 count."})
            seen_prompts.append(user_prompt)
            if "[SUPERSEDED FACT]" in user_prompt and "updated to '4'" in user_prompt:
                return "You have tried 4 Korean restaurants."
            return "3"

    rep = run_benchmark([sample_item], mode="full", llm=_SubSessionStubLLM(), embedder=_stub_embedder, top_k=1)
    p_m = rep["systems"]["P_palace_hybrid_evoscm"]
    assert p_m["judge_accuracy"] == 1.0
    assert p_m["latest_session_recall_at_k"] == 1.0
    assert p_m["stale_session_rate_at_k"] == 0.0
    assert p_m["avg_docs_superseded"] == 0.0
    palace_prompts = [p for p in seen_prompts if "MENTAL PALACE ACTIVE EXCERPTS" in p]
    assert len(palace_prompts) == 1
    assert "[SUPERSEDED FACT]" in palace_prompts[0]
    assert "outdated value '3' (session sess_old_multi) was updated to '4' (session sess_new_multi)" in palace_prompts[0]

