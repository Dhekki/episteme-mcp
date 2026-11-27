"""WorldCoder (Format B) — Iterative Executable World-Model Synthesis & Debugging.

Strict Anti-Leakage Contract:
- The synthesizer ONLY sees:
  1. Active/Superseded causal beliefs from the agent's own Mental Palace.
  2. The `B` executed LabObservations from the active-curiosity cycle.
  3. The established initial control `C0` from `build_initial_prior_beliefs(vocab)`.
- Validation is performed EXCLUSIVELY against those `B` executed observations + `C0`
  (with training-space duration `duration_h=10`, strictly disjoint from hold-out `{3, 12}`).
- Hold-out scenarios are NEVER shown during synthesis or debugging.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP2_DIR = os.path.join(ROOT, "experiments", "exp2_blackbox_lab")
if os.path.join(ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "src"))
if EXP2_DIR not in sys.path:
    sys.path.insert(0, EXP2_DIR)
if os.path.dirname(__file__) not in sys.path:
    sys.path.insert(0, os.path.dirname(__file__))

from palace import ClaimStatus, MentalPalace
from sandbox import execute_predict_batch, extract_python_code
from virtual_lab import LabObservation, Vocabulary, build_initial_prior_beliefs

OUTPUT_FIELDS = ("pressure_regime", "morphology", "division")


def validate_prediction_dict(raw_out: Any, vocab: Vocabulary) -> Tuple[Dict[str, str], bool, str]:
    """Strictly validate and canonicalize the 3-field dict returned by synthesized `predict(...)`."""
    if not isinstance(raw_out, dict):
        return {}, False, f"ReturnTypeError: expected dict, got {type(raw_out).__name__}"

    allowed = {
        "pressure_regime": {x.lower(): x for x in vocab.pressure_regimes},
        "morphology": {x.lower(): x for x in vocab.morphologies},
        "division": {x.lower(): x for x in vocab.divisions},
    }
    canonical: Dict[str, str] = {}
    errors: List[str] = []

    for field in OUTPUT_FIELDS:
        if field not in raw_out:
            errors.append(f"missing key '{field}'")
            canonical[field] = ""
            continue
        raw_val = raw_out[field]
        if not isinstance(raw_val, str):
            errors.append(f"'{field}' must be str, got {type(raw_val).__name__}")
            canonical[field] = ""
            continue
        norm = raw_val.strip().lower()
        if norm in allowed[field]:
            canonical[field] = allowed[field][norm]
        else:
            valid_list = list(allowed[field].values())
            errors.append(f"invalid '{field}'={raw_val!r} (allowed: {valid_list})")
            canonical[field] = ""

    if errors:
        return canonical, False, "SchemaError: " + "; ".join(errors)
    return canonical, True, ""


def build_training_validation_suite(
    observations: List[LabObservation],
    vocab: Vocabulary,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Build the anti-leakage local test suite from ONLY the B executed lab runs + initial control C0.

    Returns:
        (obs_cases, c0_cases)
    Notes:
        - `obs_cases` contains the exact B executed lab observations (`duration_h in {2, 10}`).
        - `c0_cases` tests the established control C0 ("confinement=False, nutrient_perfusion=True,
          inhibitor=False -> p_low, m_norm, d_act across all strains") at training duration `10h`
          (strictly disjoint from hold-out durations `{3, 12}`).
    """
    obs_cases: List[Dict[str, Any]] = []
    for obs in observations:
        obs_cases.append(
            {
                "case_id": obs.exp_id,
                "source": "lab_observation",
                "intervention": dict(obs.intervention),
                "expected": {
                    "pressure_regime": obs.pressure_regime,
                    "morphology": obs.morphology,
                    "division": obs.division,
                },
            }
        )

    p_low, _p_plat, _p_rise = vocab.pressure_regimes
    m_norm, _m_short, _m_inf = vocab.morphologies
    d_act, _d_arr = vocab.divisions
    c0_cases: List[Dict[str, Any]] = []
    for s in vocab.strains:
        c0_cases.append(
            {
                "case_id": f"C0_control_{s}",
                "source": "prior_control_C0",
                "intervention": {
                    "strain": s,
                    "confinement": False,
                    "nutrient_perfusion": True,
                    "inhibitor": False,
                    "duration_h": 10,
                },
                "expected": {
                    "pressure_regime": p_low,
                    "morphology": m_norm,
                    "division": d_act,
                },
            }
        )
    return obs_cases, c0_cases


def build_synthesis_system_prompt(v: Vocabulary) -> str:
    """Domain-agnostic WorldCoder synthesis prompt (zero leakage of hidden simulator equations)."""
    return (
        "You are a WorldCoder scientific modeler. Synthesize a clean, deterministic, pure-Python "
        "executable world model function from the verified Mental Palace beliefs, established control C0, "
        "and verbatim lab observations.\n\n"
        "REQUIRED FUNCTION SIGNATURE:\n"
        "```python\n"
        "def predict(strain, confinement, nutrient_perfusion, inhibitor, duration_h):\n"
        "    ...\n"
        "    return {\n"
        '        "pressure_regime": ...,\n'
        '        "morphology": ...,\n'
        '        "division": ...,\n'
        "    }\n"
        "```\n\n"
        "PARAMETER MAPPING & ALLOWED VALUES:\n"
        f"- strain (str): one of {list(v.strains)}\n"
        f"- confinement (bool): corresponds to `{v.confinement_name}` (True or False)\n"
        f"- nutrient_perfusion (bool): corresponds to `{v.perfusion_name}` (True or False)\n"
        f"- inhibitor (bool): corresponds to `{v.inhibitor_name}` (True or False)\n"
        "- duration_h (int): elapsed duration in hours\n\n"
        "ALLOWED OUTPUT ENUM STRINGS (EXACT SPELLING):\n"
        f'- "pressure_regime": {list(v.pressure_regimes)}\n'
        f'- "morphology": {list(v.morphologies)}\n'
        f'- "division": {list(v.divisions)}\n\n'
        "MODELING & SANDBOX RULES:\n"
        "1. Rely strictly on ACTIVE lab-verified laws, established control C0, and the verbatim lab observations.\n"
        "   NEVER implement SUPERSEDED / FALSIFIED beliefs.\n"
        "2. Write general causal boundary-condition rules using clean if/elif/else logic so the model generalizes\n"
        "   to unseen durations and unseen combinations of perturbations. Do NOT hardcode a lookup table keyed\n"
        "   by exact input tuples or exact duration values (e.g. avoid `duration_h == 10`).\n"
        "3. Pure Python ONLY: NO import statements, NO while loops, NO classes, NO file/OS/dunder operations.\n"
        "4. Return ONLY a single ```python ... ``` code block defining `predict(...)`."
    )


def _format_palace_knowledge_summary(
    palace: MentalPalace,
    observations: List[LabObservation],
    vocab: Vocabulary,
) -> str:
    """Build a concise, zero-leakage briefing of C0, Mental Palace claims, and executed observations."""
    v = vocab
    lines: List[str] = []

    # 1. Established control C0 verbatim text
    priors = build_initial_prior_beliefs(vocab)
    c0_item = next((p for p in priors if p.get("is_control")), None)
    if c0_item:
        lines.append("=== ESTABLISHED CONTROL C0 (MUST HOLD ACROSS ALL STRAINS) ===")
        lines.append(f"  {c0_item['text']}")

    # 2. Active non-raw-observation causal laws (e.g. EvoSCM revised mechanisms)
    active_laws = [
        c for c in palace.claims.values()
        if c.status == ClaimStatus.ACTIVE and c.relation != "observed"
    ]
    if active_laws:
        lines.append("\n=== ACTIVE CAUSAL LAWS IN MENTAL PALACE ===")
        for clm in active_laws:
            cn = palace.concepts[clm.cause_id].canonical_name
            en = palace.concepts[clm.effect_id].canonical_name
            cond_str = ", ".join(clm.boundary_conditions) if clm.boundary_conditions else "none"
            mech = f" | Mechanism: {clm.mechanism}" if clm.mechanism else ""
            qnote = f" | Note: {clm.quantitative_note}" if clm.quantitative_note else ""
            lines.append(f"  - [ACTIVE] {cn} --({clm.relation})--> {en} | Conditions: [{cond_str}]{mech}{qnote}")

    # 3. Superseded/falsified beliefs (explicitly do NOT implement)
    superseded = [
        c for c in palace.claims.values()
        if c.status in (ClaimStatus.SUPERSEDED, ClaimStatus.FALSIFIED)
    ]
    if superseded:
        lines.append("\n=== SUPERSEDED / FALSIFIED PRIOR BELIEFS (DO NOT IMPLEMENT) ===")
        for clm in superseded:
            cn = palace.concepts[clm.cause_id].canonical_name
            en = palace.concepts[clm.effect_id].canonical_name
            lines.append(
                f"  - [FALSIFIED] {cn} --({clm.relation})--> {en} | Conditions: {clm.boundary_conditions} "
                f"| Wrong prediction: {clm.quantitative_note}"
            )

    # 4. Remaining untested hypotheses (if budget did not resolve all)
    untested = [
        c for c in palace.claims.values()
        if c.status in (ClaimStatus.HYPOTHESIS, ClaimStatus.CONTESTED)
    ]
    if untested:
        lines.append("\n=== REMAINING UNTESTED HYPOTHESES (UNVERIFIED) ===")
        for clm in untested:
            cn = palace.concepts[clm.cause_id].canonical_name
            en = palace.concepts[clm.effect_id].canonical_name
            lines.append(
                f"  - [UNTESTED] {cn} --({clm.relation})--> {en} | Conditions: {clm.boundary_conditions} "
                f"| Prediction: {clm.quantitative_note}"
            )

    # 5. Verbatim executed lab observations table
    lines.append(f"\n=== VERBATIM LAB OBSERVATIONS ({len(observations)} EXECUTED EXPERIMENTS — MUST FIT 100%) ===")
    for obs in observations:
        iv = obs.intervention
        lines.append(
            f"  - {obs.exp_id}: "
            f"predict(strain={iv['strain']!r}, confinement={iv['confinement']}, "
            f"nutrient_perfusion={iv['nutrient_perfusion']}, inhibitor={iv['inhibitor']}, "
            f"duration_h={iv['duration_h']}) -> "
            f'{{"pressure_regime": {obs.pressure_regime!r}, '
            f'"morphology": {obs.morphology!r}, "division": {obs.division!r}}} '
            f"[{v.pressure_name}={obs.pressure_kpa} kPa, rate={obs.pressure_slope_kpa_per_h} kPa/h]"
        )

    return "\n".join(lines)


def build_synthesis_user_prompt(
    palace: MentalPalace,
    observations: List[LabObservation],
    vocab: Vocabulary,
) -> str:
    """Attempt-1 synthesis prompt."""
    knowledge = _format_palace_knowledge_summary(palace, observations, vocab)
    return (
        f"{knowledge}\n\n"
        "TASK:\n"
        "Write the general pure-Python function `predict(strain, confinement, nutrient_perfusion, inhibitor, duration_h)` "
        "that fits ALL executed lab observations and established control C0 above, and generalizes cleanly to unseen "
        "durations and combinations of perturbations. Output ONLY one ```python ... ``` block."
    )


def build_repair_user_prompt(
    palace: MentalPalace,
    observations: List[LabObservation],
    vocab: Vocabulary,
    previous_code: str,
    validation_report: Dict[str, Any],
    attempt_num: int,
) -> str:
    """Attempt 2..K debugging prompt returning ONLY local training/C0 errors and diffs."""
    knowledge = _format_palace_knowledge_summary(palace, observations, vocab)
    err_lines: List[str] = []
    if validation_report.get("batch_error"):
        err_lines.append(f"EXECUTION / AST ERROR:\n  {validation_report['batch_error']}")
    else:
        err_lines.append(
            f"VALIDATION SUMMARY: lab_obs_fit={validation_report['obs_exact_hits']}/{validation_report['obs_total']}, "
            f"C0_control_pass={validation_report['c0_hits']}/{validation_report['c0_total']} "
            f"(train_fit_rate={validation_report['train_fit_rate']:.3f})."
        )
        failures = validation_report.get("failures", [])
        if failures:
            err_lines.append("FAILING TRAINING / C0 CASES:")
            for fail in failures:
                iv = fail["intervention"]
                call_sig = (
                    f"predict(strain={iv['strain']!r}, confinement={iv['confinement']}, "
                    f"nutrient_perfusion={iv['nutrient_perfusion']}, inhibitor={iv['inhibitor']}, "
                    f"duration_h={iv['duration_h']})"
                )
                if fail.get("error"):
                    err_lines.append(f"  - [{fail['case_id']}] {call_sig} -> ERROR: {fail['error']}")
                else:
                    err_lines.append(
                        f"  - [{fail['case_id']}] {call_sig}\n"
                        f"      EXPECTED: {fail['expected']}\n"
                        f"      GOT:      {fail['predicted']}\n"
                        f"      DIFF:     {fail['diff']}"
                    )

    feedback_block = "\n".join(err_lines)
    return (
        f"{knowledge}\n\n"
        f"=== PREVIOUS CODE (ATTEMPT {attempt_num - 1}) ===\n"
        f"```python\n{previous_code}\n```\n\n"
        f"=== SANDBOX VALIDATION FEEDBACK (TRAINING OBSERVATIONS + C0 ONLY) ===\n"
        f"{feedback_block}\n\n"
        "TASK:\n"
        "Fix ALL errors and failing cases above while keeping already-passing cases correct and preserving "
        "general causal boundary-condition logic (no exact-tuple lookup tables). "
        "Output ONLY the complete corrected ```python ... ``` block defining `predict(...)`."
    )


def validate_code_on_training_suite(
    code: str,
    obs_cases: List[Dict[str, Any]],
    c0_cases: List[Dict[str, Any]],
    vocab: Vocabulary,
    timeout_sec: float = 2.0,
) -> Dict[str, Any]:
    """Run synthesized code strictly on `obs_cases + c0_cases` inside the safe sandbox."""
    all_cases = obs_cases + c0_cases
    inputs = [c["intervention"] for c in all_cases]
    batch_ok, batch_error, call_results = execute_predict_batch(code, inputs, timeout_sec=timeout_sec)

    obs_total = len(obs_cases)
    c0_total = len(c0_cases)
    if not batch_ok:
        return {
            "batch_ok": False,
            "batch_error": batch_error,
            "obs_exact_hits": 0,
            "obs_total": obs_total,
            "obs_fit_rate": 0.0,
            "c0_hits": 0,
            "c0_total": c0_total,
            "c0_fit": False,
            "c0_sub_pass_rate": 0.0,
            "train_fit_rate": 0.0,
            "train_field_fit_rate": 0.0,
            "perfect_train_fit": False,
            "failures": [],
        }

    obs_exact_hits = 0
    c0_hits = 0
    total_field_hits = 0
    total_fields = len(all_cases) * 3
    failures: List[Dict[str, Any]] = []

    for idx, (case, res) in enumerate(zip(all_cases, call_results)):
        expected = case["expected"]
        if not res.ok:
            failures.append(
                {
                    "case_id": case["case_id"],
                    "source": case["source"],
                    "intervention": case["intervention"],
                    "expected": expected,
                    "predicted": {},
                    "error": res.error,
                    "diff": res.error,
                }
            )
            continue

        pred, schema_ok, schema_err = validate_prediction_dict(res.output, vocab)
        if not schema_ok:
            failures.append(
                {
                    "case_id": case["case_id"],
                    "source": case["source"],
                    "intervention": case["intervention"],
                    "expected": expected,
                    "predicted": pred,
                    "error": schema_err,
                    "diff": schema_err,
                }
            )
            continue

        mismatches = [
            f"{k}: expected {expected[k]!r}, got {pred.get(k)!r}"
            for k in OUTPUT_FIELDS
            if pred.get(k) != expected[k]
        ]
        n_hit = 3 - len(mismatches)
        total_field_hits += n_hit

        if not mismatches:
            if idx < obs_total:
                obs_exact_hits += 1
            else:
                c0_hits += 1
        else:
            failures.append(
                {
                    "case_id": case["case_id"],
                    "source": case["source"],
                    "intervention": case["intervention"],
                    "expected": expected,
                    "predicted": pred,
                    "error": "",
                    "diff": "; ".join(mismatches),
                }
            )

    c0_fit = (c0_hits == c0_total) if c0_total > 0 else True
    obs_fit_rate = round(obs_exact_hits / max(1, obs_total), 4)
    c0_sub_pass_rate = round(c0_hits / max(1, c0_total), 4)
    # C0 counts as 1 composite control unit alongside the B lab observations so C0 never dominates train_fit_rate
    denom = obs_total + (1 if c0_total > 0 else 0)
    train_fit_rate = round((obs_exact_hits + (1 if (c0_total > 0 and c0_fit) else 0)) / max(1, denom), 4)
    train_field_fit_rate = round(total_field_hits / max(1, total_fields), 4)

    return {
        "batch_ok": True,
        "batch_error": "",
        "obs_exact_hits": obs_exact_hits,
        "obs_total": obs_total,
        "obs_fit_rate": obs_fit_rate,
        "c0_hits": c0_hits,
        "c0_total": c0_total,
        "c0_fit": c0_fit,
        "c0_sub_pass_rate": c0_sub_pass_rate,
        "train_fit_rate": train_fit_rate,
        "train_field_fit_rate": train_field_fit_rate,
        "perfect_train_fit": (obs_exact_hits == obs_total and c0_fit),
        "failures": failures,
    }


def synthesize_world_model(
    llm: Any,
    palace: MentalPalace,
    observations: List[LabObservation],
    vocab: Vocabulary,
    max_attempts: int = 3,
    timeout_sec: float = 2.0,
    max_new_tokens: int = 750,
) -> Dict[str, Any]:
    """Iteratively synthesize and debug `predict(...)` strictly against `observations + C0`."""
    t0 = time.time()
    obs_cases, c0_cases = build_training_validation_suite(observations, vocab)
    sys_prompt = build_synthesis_system_prompt(vocab)

    synthesis_trace: List[Dict[str, Any]] = []
    best_rank: Optional[Tuple[int, float, float, float, float, int]] = None
    best_entry: Optional[Dict[str, Any]] = None

    prev_code = ""
    prev_val: Dict[str, Any] = {}

    for attempt in range(1, max(1, max_attempts) + 1):
        if attempt == 1:
            user_prompt = build_synthesis_user_prompt(palace, observations, vocab)
        else:
            user_prompt = build_repair_user_prompt(
                palace=palace,
                observations=observations,
                vocab=vocab,
                previous_code=prev_code,
                validation_report=prev_val,
                attempt_num=attempt,
            )

        raw = llm.generate(sys_prompt, user_prompt, max_new_tokens=max_new_tokens, temperature=0.0)
        code = extract_python_code(raw)
        val = validate_code_on_training_suite(code, obs_cases, c0_cases, vocab, timeout_sec=timeout_sec)

        entry = {
            "attempt": attempt,
            "code": code,
            "raw_output": raw,
            "batch_ok": val["batch_ok"],
            "batch_error": val["batch_error"],
            "obs_fit_rate": val["obs_fit_rate"],
            "obs_exact_hits": val["obs_exact_hits"],
            "obs_total": val["obs_total"],
            "c0_fit": val["c0_fit"],
            "c0_sub_pass_rate": val["c0_sub_pass_rate"],
            "train_fit_rate": val["train_fit_rate"],
            "train_field_fit_rate": val["train_field_fit_rate"],
            "perfect_train_fit": val["perfect_train_fit"],
            "n_failures": len(val["failures"]),
            "failures": val["failures"],
        }
        synthesis_trace.append(entry)

        rank = (
            1 if val["batch_ok"] else 0,
            val["train_fit_rate"],
            val["obs_fit_rate"],
            val["train_field_fit_rate"],
            val["c0_sub_pass_rate"],
            attempt,
        )
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_entry = entry

        prev_code = code
        prev_val = val

        if val["perfect_train_fit"]:
            break

    assert best_entry is not None
    elapsed = round(time.time() - t0, 2)
    return {
        "best_code": best_entry["code"],
        "best_attempt": best_entry["attempt"],
        "attempts_used": len(synthesis_trace),
        "max_attempts": max_attempts,
        "code_valid": best_entry["batch_ok"],
        "train_fit_rate": best_entry["train_fit_rate"],
        "obs_fit_rate": best_entry["obs_fit_rate"],
        "c0_fit": best_entry["c0_fit"],
        "c0_sub_pass_rate": best_entry["c0_sub_pass_rate"],
        "train_field_fit_rate": best_entry["train_field_fit_rate"],
        "perfect_train_fit": best_entry["perfect_train_fit"],
        "elapsed_sec": elapsed,
        "synthesis_trace": synthesis_trace,
    }


def should_promote_world_model(
    train_eval: Optional[Dict[str, Any]],
    *,
    min_train_fit: float = 0.85,
    require_c0: bool = True,
) -> Dict[str, Any]:
    """Decide whether to promote a synthesized WorldCoder model over A3_neural using ONLY training metrics."""
    min_fit = float(min_train_fit)
    req_c0 = bool(require_c0)

    def _decision(promoted: bool, reason: str, train_exact: float, c0_passed: bool) -> Dict[str, Any]:
        return {
            "promoted": promoted,
            "reason": reason,
            "train_exact_accuracy": float(train_exact),
            "c0_passed": bool(c0_passed),
            "min_train_fit": min_fit,
            "require_c0": req_c0,
        }

    if not isinstance(train_eval, dict) or not train_eval:
        return _decision(False, "no_valid_program", 0.0, False)

    if ("code_valid" in train_eval and not bool(train_eval["code_valid"])) or (
        "batch_ok" in train_eval and not bool(train_eval["batch_ok"])
    ):
        raw_fit = train_eval.get("train_fit_rate", train_eval.get("train_exact_accuracy", 0.0))
        raw_c0 = train_eval.get("c0_fit", train_eval.get("c0_passed", False))
        return _decision(
            False,
            "no_valid_program",
            float(raw_fit) if raw_fit is not None else 0.0,
            bool(raw_c0) if raw_c0 is not None else False,
        )

    if "best_code" in train_eval and not str(train_eval["best_code"] or "").strip():
        return _decision(False, "no_valid_program", 0.0, False)

    if "synthesized_code" in train_eval and not str(train_eval["synthesized_code"] or "").strip():
        return _decision(False, "no_valid_program", 0.0, False)

    raw_train_fit = train_eval.get("train_fit_rate", train_eval.get("train_exact_accuracy"))
    raw_c0 = train_eval.get("c0_fit", train_eval.get("c0_passed"))

    if raw_train_fit is None or (req_c0 and raw_c0 is None):
        reason = "no_valid_program" if (raw_train_fit is None and raw_c0 is None) else "missing_metrics"
        return _decision(
            False,
            reason,
            float(raw_train_fit) if raw_train_fit is not None else 0.0,
            bool(raw_c0) if raw_c0 is not None else False,
        )

    train_exact = float(raw_train_fit)
    c0_passed = bool(raw_c0)

    if req_c0 and not c0_passed:
        return _decision(False, "c0_failed", train_exact, c0_passed)

    if train_exact < min_fit:
        return _decision(
            False,
            f"train_fit_below_threshold ({train_exact:.4f} < {min_fit:.4f})",
            train_exact,
            c0_passed,
        )

    return _decision(True, "passed_training_gate", train_exact, c0_passed)


def evaluate_worldcoder_holdout(
    synthesis_result: Dict[str, Any],
    scenarios: List[Dict[str, Any]],
    vocab: Vocabulary,
    fallback_predictions: Optional[Dict[str, Dict[str, str]]] = None,
    prior_claim_ids: Optional[Dict[str, str]] = None,
    palace: Optional[MentalPalace] = None,
    timeout_sec: float = 2.0,
) -> Dict[str, Any]:
    """Execute the best synthesized Python program on the 12 unseen hold-out scenarios.

    Reports BOTH:
    - Primary metrics (`exact_scenario_accuracy`, `field_accuracy`) with clean logged fallback
      to `fallback_predictions` (e.g. `A3_neural`) ONLY if the synthesized code fails to execute
      or returns an invalid schema on a scenario.
    - Strict pure-code metrics (`strict_code_exact_accuracy`, `strict_code_field_accuracy`) where
      any execution/schema failure scores 0 (zero neural fallback).
    """
    t0 = time.time()
    code = synthesis_result["best_code"]
    inputs = [sc["intervention"].to_dict() for sc in scenarios]
    batch_ok, batch_error, call_results = execute_predict_batch(code, inputs, timeout_sec=timeout_sec)

    rows: List[Dict[str, Any]] = []
    field_hits = 0
    exact_hits = 0
    strict_field_hits = 0
    strict_exact_hits = 0
    code_exec_hits = 0
    fallback_count = 0
    total_fields = len(scenarios) * 3

    for idx, sc in enumerate(scenarios):
        iv = sc["intervention"]
        expected = sc["expected"]
        sid = sc["id"]

        code_exec_ok = False
        exec_error = ""
        code_pred: Dict[str, str] = {}

        if not batch_ok:
            exec_error = batch_error
        else:
            res = call_results[idx]
            if not res.ok:
                exec_error = res.error
            else:
                pred, schema_ok, schema_err = validate_prediction_dict(res.output, vocab)
                if schema_ok:
                    code_exec_ok = True
                    code_pred = pred
                else:
                    exec_error = schema_err
                    code_pred = pred

        if code_exec_ok:
            code_exec_hits += 1
            final_pred = code_pred
            fallback_used = False
            fallback_source = "none"
        else:
            fallback_used = True
            fallback_count += 1
            if fallback_predictions and sid in fallback_predictions:
                final_pred = dict(fallback_predictions[sid])
                fallback_source = "A3_neural"
            else:
                final_pred = {k: "" for k in OUTPUT_FIELDS}
                fallback_source = "empty"

        # Primary (with clean logged fallback)
        matches = {k: (final_pred.get(k) == expected[k]) for k in OUTPUT_FIELDS}
        n_hit = sum(matches.values())
        field_hits += n_hit
        if n_hit == 3:
            exact_hits += 1

        # Strict pure-code (zero fallback)
        if code_exec_ok:
            strict_matches = matches
            strict_n_hit = n_hit
        else:
            strict_matches = {k: False for k in OUTPUT_FIELDS}
            strict_n_hit = 0
        strict_field_hits += strict_n_hit
        if strict_n_hit == 3:
            strict_exact_hits += 1

        rows.append(
            {
                "id": sid,
                "tag": sc["tag"],
                "intervention": iv.to_dict(),
                "expected": expected,
                "predicted": final_pred,
                "code_predicted": code_pred,
                "matches": matches,
                "exact_match": n_hit == 3,
                "strict_matches": strict_matches,
                "strict_exact_match": strict_n_hit == 3,
                "code_exec_ok": code_exec_ok,
                "exec_error": exec_error,
                "fallback_used": fallback_used,
                "fallback_source": fallback_source,
            }
        )

    elapsed = round(time.time() - t0, 2)
    revision_rate = None
    revised_keys: List[str] = []
    if palace is not None and prior_claim_ids:
        for k, cid in prior_claim_ids.items():
            if palace.claims[cid].status in (ClaimStatus.SUPERSEDED, ClaimStatus.FALSIFIED):
                revised_keys.append(k)
        revision_rate = round(len(revised_keys) / max(1, len(prior_claim_ids)), 4)

    n_sc = max(1, len(scenarios))
    summary = {
        "config": "A4_worldcoder",
        "anonymized": vocab.anonymized,
        "field_accuracy": round(field_hits / max(1, total_fields), 4),
        "exact_scenario_accuracy": round(exact_hits / n_sc, 4),
        "strict_code_field_accuracy": round(strict_field_hits / max(1, total_fields), 4),
        "strict_code_exact_accuracy": round(strict_exact_hits / n_sc, 4),
        "code_exec_rate": round(code_exec_hits / n_sc, 4),
        "fallback_rate": round(fallback_count / n_sc, 4),
        "train_fit_rate": synthesis_result["train_fit_rate"],
        "obs_fit_rate": synthesis_result["obs_fit_rate"],
        "c0_fit": synthesis_result["c0_fit"],
        "c0_sub_pass_rate": synthesis_result["c0_sub_pass_rate"],
        "attempts_used": synthesis_result["attempts_used"],
        "best_attempt": synthesis_result["best_attempt"],
        "max_attempts": synthesis_result["max_attempts"],
        "belief_revision_rate": revision_rate,
        "revised_misconceptions": revised_keys,
        "synthesis_elapsed_sec": synthesis_result["elapsed_sec"],
        "eval_elapsed_sec": elapsed,
        "synthesized_code": code,
        "synthesis_trace": synthesis_result["synthesis_trace"],
        "per_scenario": rows,
    }
    print(
        f"[A4_worldcoder] field_acc={summary['field_accuracy']:.3f} | "
        f"exact_acc={summary['exact_scenario_accuracy']:.3f} "
        f"(strict_code={summary['strict_code_exact_accuracy']:.3f}) | "
        f"train_fit={summary['train_fit_rate']:.3f} (obs={summary['obs_fit_rate']:.2f}, C0={summary['c0_fit']}) | "
        f"exec_rate={summary['code_exec_rate']:.2f} | "
        f"attempts={summary['attempts_used']}/{summary['max_attempts']} | "
        f"synth_time={summary['synthesis_elapsed_sec']}s"
    )
    return summary
