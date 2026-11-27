#!/usr/bin/env python3
"""Experiment 3 — WorldCoder (World Model Format B: Executable Python Synthesis).

Falsifiable Hypothesis (`A4_worldcoder > A3_neural`):
After the EXACT SAME `B=6` active-curiosity + EvoSCM cycle inside `BlackBoxMechanoOsmoticLab`
(both Real and `--anonymize` blind modes), synthesizing and iteratively debugging an executable
Python world model `predict(strain, confinement, nutrient_perfusion, inhibitor, duration_h) -> dict`
in a deterministic safe sandbox breaks the textual compositional ceiling (`0.667-0.750` in Exp 2).

Strict Anti-Leakage Contract:
1. Generated code is validated EXCLUSIVELY against the `B` executed lab observations + established
   control `C0` (NEVER against `virtual_lab.py` internals or the 12 unseen hold-out scenarios).
2. Debugging feedback (`K=3` max attempts) returns ONLY AST/runtime tracebacks and diffs on those
   `B` training observations + `C0`.
3. Paired comparison `A4_worldcoder` vs `A3_neural` uses the IDENTICAL Mental Palace & observations
   on every seed (`42..46`).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP2_DIR = os.path.join(ROOT, "experiments", "exp2_blackbox_lab")
if os.path.join(ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "src"))
if EXP2_DIR not in sys.path:
    sys.path.insert(0, EXP2_DIR)
if os.path.dirname(__file__) not in sys.path:
    sys.path.insert(0, os.path.dirname(__file__))

from palace.llm_client import HuggingFaceLocalClient, OpenAICompatibleClient
from run_exp2 import (
    _format_palace_context_for_lab,
    _format_scenario_query,
    choose_curiosity_intervention,
    commit_lab_observation_evoscm,
    evaluate_holdout,
    init_memory_with_priors,
    predict_scenario,
)
from virtual_lab import (
    BlackBoxMechanoOsmoticLab,
    Intervention,
    LabObservation,
    build_holdout_scenarios,
    build_training_intervention_space,
    get_vocabulary,
)
from worldcoder import (
    build_training_validation_suite,
    evaluate_worldcoder_holdout,
    should_promote_world_model,
    synthesize_world_model,
)


def run_exp3_seed(
    llm: Any,
    budget: int = 6,
    max_attempts: int = 3,
    anonymize: bool = False,
    seed: int = 42,
    max_context_chars: int = 8192,
    sandbox_timeout: float = 2.0,
    out_dir: Optional[str] = None,
    promote_min_train_fit: float = 0.85,
    require_c0: bool = True,
) -> Dict[str, Any]:
    """Run paired `A3_neural` vs `A4_worldcoder` on a single seed from the identical B-step cycle."""
    vocab = get_vocabulary(anonymize)
    train_space = build_training_intervention_space(vocab)
    holdout = build_holdout_scenarios(vocab)

    # --- Shared Active Curiosity + EvoSCM Learning Cycle (identical to Exp 2 A3) ---
    _, pal_a3, priors_a3 = init_memory_with_priors(vocab)
    lab = BlackBoxMechanoOsmoticLab(anonymize=anonymize, seed=seed)
    rng_a3 = random.Random(seed + 1000)
    already_run: Set[Tuple[str, bool, bool, bool, int]] = set()
    observations: List[LabObservation] = []
    learning_trace: List[Dict[str, Any]] = []
    surprise_hits = 0

    for _ in range(budget):
        iv, target_hyp = choose_curiosity_intervention(pal_a3, llm, vocab, already_run, train_space, rng_a3)
        already_run.add(iv.key())

        pre_ctx = _format_palace_context_for_lab(pal_a3, _format_scenario_query(iv, vocab), max_chars=max_context_chars)
        pre_pred, _, _ = predict_scenario(llm, pre_ctx, iv, vocab)
        obs = lab.run_experiment(iv)
        exact_truth = lab.exact_labels(iv)
        surprised = any(pre_pred.get(k) != exact_truth[k] for k in exact_truth)
        if surprised:
            surprise_hits += 1

        observations.append(obs)
        step_info = commit_lab_observation_evoscm(pal_a3, llm, iv, obs, vocab)
        learning_trace.append(
            {
                "target_hypothesis": target_hyp,
                "intervention": iv.to_dict(),
                "pre_prediction": pre_pred,
                "observed_labels": exact_truth,
                "surprised": surprised,
                "observation": obs.summary_text,
                **step_info,
            }
        )

    # --- Config A3_neural: Direct textual/JSON hold-out prediction ---
    a3_res = evaluate_holdout(
        "A3_neural",
        llm,
        holdout,
        lambda q: _format_palace_context_for_lab(pal_a3, q, max_chars=max_context_chars),
        vocab,
        prior_claim_ids=priors_a3,
        palace=pal_a3,
    )
    a3_res["avg_epistemic_surprise"] = round(surprise_hits / max(1, budget), 4)
    a3_res["learning_trace"] = learning_trace

    # --- Config A4_worldcoder: Synthesize & debug executable Python strictly against B obs + C0 ---
    synth_res = synthesize_world_model(
        llm=llm,
        palace=pal_a3,
        observations=observations,
        vocab=vocab,
        max_attempts=max_attempts,
        timeout_sec=sandbox_timeout,
    )
    a3_fallback_map = {row["id"]: row["predicted"] for row in a3_res["per_scenario"]}
    a4_res = evaluate_worldcoder_holdout(
        synthesis_result=synth_res,
        scenarios=holdout,
        vocab=vocab,
        fallback_predictions=a3_fallback_map,
        prior_claim_ids=priors_a3,
        palace=pal_a3,
        timeout_sec=sandbox_timeout,
    )

    promotion_decision = should_promote_world_model(
        synth_res,
        min_train_fit=promote_min_train_fit,
        require_c0=require_c0,
    )
    if promotion_decision["promoted"]:
        a4_gated_res = {
            "config": "A4_worldcoder_gated",
            "anonymized": anonymize,
            "promoted": True,
            "selected_source": "A4_worldcoder",
            "promotion_decision": promotion_decision,
            "field_accuracy": a4_res["field_accuracy"],
            "exact_scenario_accuracy": a4_res["exact_scenario_accuracy"],
            "train_fit_rate": a4_res["train_fit_rate"],
            "obs_fit_rate": a4_res["obs_fit_rate"],
            "c0_fit": a4_res["c0_fit"],
            "code_exec_rate": a4_res["code_exec_rate"],
            "fallback_rate": a4_res["fallback_rate"],
            "belief_revision_rate": a4_res["belief_revision_rate"],
            "per_scenario": [dict(row) for row in a4_res["per_scenario"]],
        }
    else:
        a4_gated_res = {
            "config": "A4_worldcoder_gated",
            "anonymized": anonymize,
            "promoted": False,
            "selected_source": "A3_neural",
            "promotion_decision": promotion_decision,
            "field_accuracy": a3_res["field_accuracy"],
            "exact_scenario_accuracy": a3_res["exact_scenario_accuracy"],
            "train_fit_rate": a4_res["train_fit_rate"],
            "obs_fit_rate": a4_res["obs_fit_rate"],
            "c0_fit": a4_res["c0_fit"],
            "code_exec_rate": a4_res["code_exec_rate"],
            "fallback_rate": 1.0,
            "belief_revision_rate": a3_res["belief_revision_rate"],
            "per_scenario": [dict(row) for row in a3_res["per_scenario"]],
        }

    print(
        f"[A4_worldcoder_gated] promoted={promotion_decision['promoted']} "
        f"({promotion_decision['reason']}) | source={a4_gated_res['selected_source']} | "
        f"field_acc={a4_gated_res['field_accuracy']:.3f} | "
        f"exact_acc={a4_gated_res['exact_scenario_accuracy']:.3f}"
    )

    result = {
        "experiment": "exp3_worldcoder",
        "anonymize": anonymize,
        "budget": budget,
        "max_attempts": max_attempts,
        "seed": seed,
        "holdout_count": len(holdout),
        "observations_run": [o.to_dict() for o in observations],
        "promotion_decision": promotion_decision,
        "configs": {
            "A3_neural": a3_res,
            "A4_worldcoder": a4_res,
            "A4_worldcoder_gated": a4_gated_res,
        },
        "paired_delta": {
            "exact_scenario_accuracy": round(
                a4_res["exact_scenario_accuracy"] - a3_res["exact_scenario_accuracy"], 4
            ),
            "strict_code_exact_vs_a3": round(
                a4_res["strict_code_exact_accuracy"] - a3_res["exact_scenario_accuracy"], 4
            ),
            "field_accuracy": round(a4_res["field_accuracy"] - a3_res["field_accuracy"], 4),
            "strict_code_field_vs_a3": round(
                a4_res["strict_code_field_accuracy"] - a3_res["field_accuracy"], 4
            ),
            "gated_exact_vs_a3": round(
                a4_gated_res["exact_scenario_accuracy"] - a3_res["exact_scenario_accuracy"], 4
            ),
            "gated_field_vs_a3": round(
                a4_gated_res["field_accuracy"] - a3_res["field_accuracy"], 4
            ),
        },
    }

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        tag = "anon" if anonymize else "real"
        out_path = os.path.join(out_dir, f"Exp3_{tag}_B{budget}_K{max_attempts}_seed{seed}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        py_path = os.path.join(out_dir, f"world_model_{tag}_B{budget}_K{max_attempts}_seed{seed}.py")
        header = (
            f'"""Synthesized WorldCoder model | mode={tag} | B={budget} | K={max_attempts} | seed={seed}\n'
            f"train_fit_rate={a4_res['train_fit_rate']:.4f} (obs={a4_res['obs_fit_rate']:.4f}, C0={a4_res['c0_fit']}) | "
            f"code_exec_rate={a4_res['code_exec_rate']:.4f} | "
            f"exact_acc={a4_res['exact_scenario_accuracy']:.4f} (strict={a4_res['strict_code_exact_accuracy']:.4f}) | "
            f"A3_neural={a3_res['exact_scenario_accuracy']:.4f} | "
            f"promoted={promotion_decision['promoted']} ({promotion_decision['reason']})\n"
            '"""\n\n'
        )
        with open(py_path, "w", encoding="utf-8") as f:
            f.write(header + (a4_res["synthesized_code"] or "# No valid code synthesized\n") + "\n")
        print(f"Saved Exp 3 results to {out_path} and synthesized model to {py_path}")

    return result


def _mean_std(vals: List[float]) -> Dict[str, float]:
    if not vals:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    mean_v = statistics.mean(vals)
    std_v = statistics.stdev(vals) if len(vals) >= 2 else 0.0
    return {
        "mean": round(mean_v, 4),
        "std": round(std_v, 4),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
    }


def aggregate_exp3_multiseed(seed_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute publication-grade mean ± std and paired W/T/L for A4_worldcoder & A4_worldcoder_gated vs A3_neural."""
    a3_runs = [r["configs"]["A3_neural"] for r in seed_runs]
    a4_runs = [r["configs"]["A4_worldcoder"] for r in seed_runs]
    a4_gated_runs: List[Dict[str, Any]] = []
    for r, a3_r, a4_r in zip(seed_runs, a3_runs, a4_runs):
        gated = r["configs"].get("A4_worldcoder_gated")
        if gated is None:
            promo = r.get("promotion_decision") or should_promote_world_model(a4_r)
            src = a4_r if promo["promoted"] else a3_r
            gated = {
                "promoted": promo["promoted"],
                "field_accuracy": src["field_accuracy"],
                "exact_scenario_accuracy": src["exact_scenario_accuracy"],
                "belief_revision_rate": src.get("belief_revision_rate"),
            }
        a4_gated_runs.append(gated)

    def _wtl(vals_hi: List[float], vals_lo: List[float]) -> Dict[str, int]:
        w = t = l = 0
        for vh, vl in zip(vals_hi, vals_lo):
            if vh > vl + 1e-9:
                w += 1
            elif vh < vl - 1e-9:
                l += 1
            else:
                t += 1
        return {"wins": w, "ties": t, "losses": l}

    a3_exact = [x["exact_scenario_accuracy"] for x in a3_runs]
    a3_field = [x["field_accuracy"] for x in a3_runs]
    a3_rev = [x["belief_revision_rate"] for x in a3_runs if x.get("belief_revision_rate") is not None]

    a4_exact = [x["exact_scenario_accuracy"] for x in a4_runs]
    a4_field = [x["field_accuracy"] for x in a4_runs]
    a4_strict_exact = [x["strict_code_exact_accuracy"] for x in a4_runs]
    a4_strict_field = [x["strict_code_field_accuracy"] for x in a4_runs]
    a4_train_fit = [x["train_fit_rate"] for x in a4_runs]
    a4_obs_fit = [x["obs_fit_rate"] for x in a4_runs]
    a4_c0_fit = [1.0 if x["c0_fit"] else 0.0 for x in a4_runs]
    a4_exec_rate = [x["code_exec_rate"] for x in a4_runs]
    a4_fallback = [x["fallback_rate"] for x in a4_runs]
    a4_attempts = [float(x["attempts_used"]) for x in a4_runs]

    a4_gated_exact = [x["exact_scenario_accuracy"] for x in a4_gated_runs]
    a4_gated_field = [x["field_accuracy"] for x in a4_gated_runs]
    a4_gated_rev = [x["belief_revision_rate"] for x in a4_gated_runs if x.get("belief_revision_rate") is not None]
    promoted_seeds = sum(1 for x in a4_gated_runs if bool(x.get("promoted")))
    total_seeds = len(seed_runs)
    promotion_rate = round(promoted_seeds / max(1, total_seeds), 4)

    summary = {
        "A3_neural": {
            "field_accuracy": _mean_std(a3_field),
            "exact_scenario_accuracy": _mean_std(a3_exact),
            "belief_revision_rate": _mean_std(a3_rev),
        },
        "A4_worldcoder": {
            "field_accuracy": _mean_std(a4_field),
            "exact_scenario_accuracy": _mean_std(a4_exact),
            "strict_code_field_accuracy": _mean_std(a4_strict_field),
            "strict_code_exact_accuracy": _mean_std(a4_strict_exact),
            "train_fit_rate": _mean_std(a4_train_fit),
            "obs_fit_rate": _mean_std(a4_obs_fit),
            "c0_fit_rate": _mean_std(a4_c0_fit),
            "code_exec_rate": _mean_std(a4_exec_rate),
            "fallback_rate": _mean_std(a4_fallback),
            "attempts_used": _mean_std(a4_attempts),
            "belief_revision_rate": _mean_std(a3_rev),
        },
        "A4_worldcoder_gated": {
            "field_accuracy": _mean_std(a4_gated_field),
            "exact_scenario_accuracy": _mean_std(a4_gated_exact),
            "promotion_rate": promotion_rate,
            "promoted_seeds": promoted_seeds,
            "total_seeds": total_seeds,
            "belief_revision_rate": _mean_std(a4_gated_rev),
        },
    }

    pairwise = {
        "A4_vs_A3_exact": _wtl(a4_exact, a3_exact),
        "A4_vs_A3_field": _wtl(a4_field, a3_field),
        "A4_strict_vs_A3_exact": _wtl(a4_strict_exact, a3_exact),
        "A4_strict_vs_A3_field": _wtl(a4_strict_field, a3_field),
        "A4_gated_vs_A3_exact": _wtl(a4_gated_exact, a3_exact),
        "A4_gated_vs_A3_field": _wtl(a4_gated_field, a3_field),
        "mean_delta_exact": round(summary["A4_worldcoder"]["exact_scenario_accuracy"]["mean"] - summary["A3_neural"]["exact_scenario_accuracy"]["mean"], 4),
        "mean_delta_strict_exact": round(summary["A4_worldcoder"]["strict_code_exact_accuracy"]["mean"] - summary["A3_neural"]["exact_scenario_accuracy"]["mean"], 4),
        "mean_delta_field": round(summary["A4_worldcoder"]["field_accuracy"]["mean"] - summary["A3_neural"]["field_accuracy"]["mean"], 4),
        "mean_delta_gated_exact": round(summary["A4_worldcoder_gated"]["exact_scenario_accuracy"]["mean"] - summary["A3_neural"]["exact_scenario_accuracy"]["mean"], 4),
        "mean_delta_gated_field": round(summary["A4_worldcoder_gated"]["field_accuracy"]["mean"] - summary["A3_neural"]["field_accuracy"]["mean"], 4),
    }

    return {
        "experiment": "exp3_worldcoder",
        "anonymize": seed_runs[0]["anonymize"] if seed_runs else False,
        "budget": seed_runs[0]["budget"] if seed_runs else 0,
        "max_attempts": seed_runs[0]["max_attempts"] if seed_runs else 0,
        "seeds": [r["seed"] for r in seed_runs],
        "n_seeds": total_seeds,
        "promotion_rate": promotion_rate,
        "summary": summary,
        "pairwise": pairwise,
    }


def _print_multiseed_table(agg: Dict[str, Any]) -> None:
    mode_lbl = "ANONYMIZED (BLIND)" if agg["anonymize"] else "REAL"
    print(
        f"\n=== EXP 3 WORLDCODER MULTI-SEED SUMMARY "
        f"[{mode_lbl} | B={agg['budget']} | K={agg['max_attempts']} | seeds={agg['seeds']}] ==="
    )
    print(
        f"{'Config':22s} | {'Field Acc':15s} | {'Exact Acc':15s} | {'Train Fit':15s} | "
        f"{'Exec Rate':13s} | {'Attempts':11s}"
    )
    print("-" * 106)
    s3 = agg["summary"]["A3_neural"]
    s4 = agg["summary"]["A4_worldcoder"]
    s4g = agg["summary"]["A4_worldcoder_gated"]
    print(
        f"{'A3_neural':22s} | "
        f"{s3['field_accuracy']['mean']:.3f} ± {s3['field_accuracy']['std']:.3f}   | "
        f"{s3['exact_scenario_accuracy']['mean']:.3f} ± {s3['exact_scenario_accuracy']['std']:.3f}   | "
        f"{'—':15s} | {'—':13s} | {'—':11s}"
    )
    print(
        f"{'A4_worldcoder':22s} | "
        f"{s4['field_accuracy']['mean']:.3f} ± {s4['field_accuracy']['std']:.3f}   | "
        f"{s4['exact_scenario_accuracy']['mean']:.3f} ± {s4['exact_scenario_accuracy']['std']:.3f}   | "
        f"{s4['train_fit_rate']['mean']:.3f} ± {s4['train_fit_rate']['std']:.3f}   | "
        f"{s4['code_exec_rate']['mean']:.2f} ± {s4['code_exec_rate']['std']:.2f}   | "
        f"{s4['attempts_used']['mean']:.2f} ± {s4['attempts_used']['std']:.2f}"
    )
    print(
        f"{'A4_worldcoder (strict)':22s} | "
        f"{s4['strict_code_field_accuracy']['mean']:.3f} ± {s4['strict_code_field_accuracy']['std']:.3f}   | "
        f"{s4['strict_code_exact_accuracy']['mean']:.3f} ± {s4['strict_code_exact_accuracy']['std']:.3f}   | "
        f"{'(zero fallback)':15s} | {'—':13s} | {'—':11s}"
    )
    promo_str = f"promo={s4g['promotion_rate']:.2f} ({s4g['promoted_seeds']}/{s4g['total_seeds']})"
    print(
        f"{'A4_worldcoder_gated':22s} | "
        f"{s4g['field_accuracy']['mean']:.3f} ± {s4g['field_accuracy']['std']:.3f}   | "
        f"{s4g['exact_scenario_accuracy']['mean']:.3f} ± {s4g['exact_scenario_accuracy']['std']:.3f}   | "
        f"{promo_str:15s} | {'—':13s} | {'—':11s}"
    )
    pw = agg["pairwise"]
    print(
        f"Paired A4 vs A3 -> Exact W/T/L: {pw['A4_vs_A3_exact']} (delta={pw['mean_delta_exact']:+.3f}) | "
        f"Strict Exact W/T/L: {pw['A4_strict_vs_A3_exact']} (delta={pw['mean_delta_strict_exact']:+.3f}) | "
        f"Field W/T/L: {pw['A4_vs_A3_field']} (delta={pw['mean_delta_field']:+.3f})"
    )
    print(
        f"Paired A4_gated vs A3 -> Exact W/T/L: {pw['A4_gated_vs_A3_exact']} (delta={pw['mean_delta_gated_exact']:+.3f}) | "
        f"Field W/T/L: {pw['A4_gated_vs_A3_field']} (delta={pw['mean_delta_gated_field']:+.3f}) | "
        f"Promotion Rate: {s4g['promotion_rate']:.2%}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment 3 (WorldCoder Executable World Model vs A3_neural)")
    parser.add_argument("--mode", choices=["dry-run", "full"], default="dry-run")
    parser.add_argument("--anonymize", action="store_true", help="Blind anti-pretraining control with opaque labels")
    parser.add_argument("--budget", type=int, default=6, help="Active-curiosity lab budget B")
    parser.add_argument("--max-attempts", type=int, default=3, help="WorldCoder max synthesis/debug attempts K")
    parser.add_argument("--sandbox-timeout", type=float, default=2.0, help="Sandbox wall-clock timeout in seconds")
    parser.add_argument("--backend", choices=["hf", "openai"], default="openai")
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--api-key", default="EMPTY", help="API key or 'gcloud' for Vertex AI")
    parser.add_argument("--reasoning-effort", default="", help="Optional reasoning_effort for thinking models")
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--seeds",
        default="",
        help="Comma-separated list of seeds for paired multi-seed evaluation (e.g. '42,43,44,45,46').",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="In multi-seed mode, reuse existing saved per-seed JSON files instead of re-running them.",
    )
    parser.add_argument("--max-context-chars", type=int, default=8192)
    parser.add_argument(
        "--promote-min-train-fit",
        type=float,
        default=0.85,
        help="Minimum training exact accuracy required by the SCL promotion gate (default: 0.85).",
    )
    parser.add_argument(
        "--no-require-c0",
        action="store_true",
        help="Disable requiring C0 baseline control pass in the SCL promotion gate.",
    )
    parser.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "outputs"))
    args = parser.parse_args()

    vocab = get_vocabulary(args.anonymize)
    holdout = build_holdout_scenarios(vocab)

    if args.mode == "dry-run":
        lab = BlackBoxMechanoOsmoticLab(anonymize=args.anonymize, seed=args.seed)
        sample_obs = [
            lab.run_experiment(Intervention(vocab.wt, True, True, True, 10)),
            lab.run_experiment(Intervention(vocab.wt, True, False, False, 10)),
        ]
        obs_cases, c0_cases = build_training_validation_suite(sample_obs, vocab)
        holdout_keys = {sc["intervention"].key() for sc in holdout}
        val_keys = {
            Intervention(**c["intervention"]).key() for c in (obs_cases + c0_cases)
        }
        overlap = holdout_keys.intersection(val_keys)
        print(
            f"=== EXP 3 WORLDCODER DRY-RUN (anonymize={args.anonymize}, B={args.budget}, K={args.max_attempts}) ==="
        )
        print(f"Sample validation suite: {len(obs_cases)} lab obs + {len(c0_cases)} C0 strain checks (1 composite unit)")
        print(f"Hold-out scenarios: {len(holdout)} | Train/Hold-out overlap: {len(overlap)} (MUST BE 0)")
        assert len(overlap) == 0
        print("Dry-run checks PASSED.")
        return

    seed_list = [int(s.strip()) for s in args.seeds.split(",") if s.strip()] if args.seeds else [args.seed]
    require_c0 = not args.no_require_c0

    def _build_llm(cur_seed: int):
        if args.backend == "hf":
            return HuggingFaceLocalClient(model_name=args.model, load_in_4bit=True)
        return OpenAICompatibleClient(
            base_url=args.base_url,
            model_name=args.model,
            api_key=args.api_key,
            num_ctx=(args.num_ctx or None),
            seed=cur_seed,
            reasoning_effort=(args.reasoning_effort or None),
        )

    if len(seed_list) == 1:
        llm = _build_llm(seed_list[0])
        run_exp3_seed(
            llm=llm,
            budget=args.budget,
            max_attempts=args.max_attempts,
            anonymize=args.anonymize,
            seed=seed_list[0],
            max_context_chars=args.max_context_chars,
            sandbox_timeout=args.sandbox_timeout,
            out_dir=args.out_dir,
            promote_min_train_fit=args.promote_min_train_fit,
            require_c0=require_c0,
        )
        return

    shared_hf_llm = _build_llm(seed_list[0]) if args.backend == "hf" else None
    tag = "anon" if args.anonymize else "real"
    seed_runs: List[Dict[str, Any]] = []

    for cur_seed in seed_list:
        seed_path = os.path.join(
            args.out_dir, f"Exp3_{tag}_B{args.budget}_K{args.max_attempts}_seed{cur_seed}.json"
        )
        if args.resume and os.path.exists(seed_path):
            print(f"\n=== [Seed {cur_seed}] Reusing existing {seed_path} ===")
            with open(seed_path, "r", encoding="utf-8") as f:
                seed_runs.append(json.load(f))
            continue
        print(f"\n=== [Seed {cur_seed}] Running Exp 3 WorldCoder ({tag}, B={args.budget}, K={args.max_attempts}) ===")
        llm = shared_hf_llm if shared_hf_llm is not None else _build_llm(cur_seed)
        res = run_exp3_seed(
            llm=llm,
            budget=args.budget,
            max_attempts=args.max_attempts,
            anonymize=args.anonymize,
            seed=cur_seed,
            max_context_chars=args.max_context_chars,
            sandbox_timeout=args.sandbox_timeout,
            out_dir=args.out_dir,
            promote_min_train_fit=args.promote_min_train_fit,
            require_c0=require_c0,
        )
        seed_runs.append(res)

    agg = aggregate_exp3_multiseed(seed_runs)
    _print_multiseed_table(agg)
    os.makedirs(args.out_dir, exist_ok=True)
    agg_path = os.path.join(args.out_dir, f"Exp3_{tag}_B{args.budget}_K{args.max_attempts}_multiseed.json")
    with open(agg_path, "w", encoding="utf-8") as f:
        json.dump(agg, f, ensure_ascii=False, indent=2)
    print(f"Saved Exp 3 multi-seed aggregate to {agg_path}")


if __name__ == "__main__":
    main()
