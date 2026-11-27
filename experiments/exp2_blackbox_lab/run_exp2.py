#!/usr/bin/env python3
"""Experiment 2 — Black-Box Virtual Lab, Active Curiosity & EvoSCM Belief Revision.

Tests the "self-taught child" hypothesis in a closed-loop scientific environment (Format A:
the agent NEVER sees simulator code or equations; it only runs interventions and reads lab outputs).

4-Way Controlled Ablation under fixed experimental budget B (default B=6 out of 64 interventions):
  A0 : Passive Prior (0 experiments — initial misconceptions only)
  A1 : Flat-Log + Random Experiments (B random experiments appended to FlatRAG, no Palace/supersession)
  A2 : Mental Palace + EvoSCM + Random Experiments (EXACT SAME B random experiments as A1)
  A3 : Mental Palace + EvoSCM + Active Curiosity (designs B interventions guided by curiosity_frontier)

Supports `--anonymize` (blind anti-pretraining control replacing all biological terms with opaque labels).
Hold-out evaluation uses 12 unseen compositional scenarios with closed 3-field JSON predictions (exact match).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "src"))
if os.path.dirname(__file__) not in sys.path:
    sys.path.insert(0, os.path.dirname(__file__))

from palace import ClaimStatus, ColdStore, FlatRAGBaseline, MentalPalace
from palace.llm_client import (
    HuggingFaceLocalClient,
    OpenAICompatibleClient,
    parse_json_object,
)
from virtual_lab import (
    BlackBoxMechanoOsmoticLab,
    Intervention,
    LabObservation,
    Vocabulary,
    build_holdout_scenarios,
    build_initial_prior_beliefs,
    build_training_intervention_space,
    get_vocabulary,
)


def _predict_system_prompt(v: Vocabulary) -> str:
    return (
        "You are a scientific reasoning agent predicting the outcome of an unseen experiment "
        "strictly from your provided memory/briefing.\n"
        "RULES:\n"
        "1. NEVER rely on OUTDATED / SUPERSEDED claims; always prioritize ACTIVE lab-verified observations.\n"
        "2. Pay strict attention to boundary conditions (confinement, feed/perfusion, inhibitor, strain, duration).\n"
        "3. Return ONLY valid JSON with these exact 3 keys and allowed enum values:\n"
        "{\n"
        f'  "pressure_regime": "{" | ".join(v.pressure_regimes)}",\n'
        f'  "morphology": "{" | ".join(v.morphologies)}",\n'
        f'  "division": "{" | ".join(v.divisions)}"\n'
        "}"
    )


def _hypothesis_verify_system_prompt() -> str:
    return (
        "You are an EvoSCM scientific belief-revision controller verifying a HYPOTHESIS against a new LAB OBSERVATION.\n"
        "Compare the exact experimental conditions and measured outcome in the LAB OBSERVATION against the HYPOTHESIS.\n"
        "Decide strictly:\n"
        '- "falsifies": the observation tested the hypothesis conditions and CONTRADICTS its predicted outcome.\n'
        '- "supports": the observation tested the hypothesis conditions and CONFIRMS its predicted outcome.\n'
        '- "not_tested": the observation used a different strain or different experimental condition that does NOT test this hypothesis.\n'
        "Return ONLY valid JSON:\n"
        "{\n"
        '  "verdict": "falsifies | supports | not_tested",\n'
        '  "revised_mechanism": "1-sentence corrected law if falsifies, else empty string",\n'
        '  "revised_quantitative_note": "observed regime/morphology/division if falsifies, else empty string",\n'
        '  "reason": "1-sentence justification citing exact observed values"\n'
        "}"
    )


def _curiosity_planner_system_prompt(v: Vocabulary) -> str:
    return (
        "You are an active-learning scientist with a strict experimental budget.\n"
        "Given your Mental Palace's Curiosity Frontier (untested HYPOTHESES with highest uncertainty) "
        "and the list of already-run experiments, design the SINGLE most informative NEW experiment "
        "to test and potentially falsify the top untested hypothesis.\n"
        "RULES:\n"
        "1. Do NOT repeat any already-run experiment.\n"
        "2. Match the exact boundary conditions of the hypothesis you want to test (e.g., if a hypothesis says "
        "duration>=6h, choose duration_h=10; if it tests a specific mutant or inhibitor or feed=False, set that exact control).\n"
        "Return ONLY valid JSON:\n"
        "{\n"
        f'  "strain": "{" | ".join(v.strains)}",\n'
        f'  "confinement": true or false,\n'
        f'  "nutrient_perfusion": true or false,\n'
        f'  "inhibitor": true or false,\n'
        '  "duration_h": 2 or 10,\n'
        '  "target_hypothesis": "short description of which hypothesis this tests"\n'
        "}"
    )


def init_memory_with_priors(vocab: Vocabulary) -> Tuple[ColdStore, MentalPalace, Dict[str, str]]:
    """Populate both ColdStore and MentalPalace with the identical starting prior beliefs."""
    store = ColdStore()
    palace = MentalPalace(store)
    prior_claim_ids: Dict[str, str] = {}

    for item in build_initial_prior_beliefs(vocab):
        doc = store.ingest_text(
            doc_id=item["doc_id"],
            title=item["key"],
            text=item["text"],
            source="prior_model_2022",
            published_year=2022,
            chunk_words=280,
            overlap_words=20,
        )
        status = ClaimStatus.ACTIVE if item.get("is_control") else ClaimStatus.HYPOTHESIS
        conf = 0.90 if item.get("is_control") else 0.55
        clm, _ = palace.propose_claim(
            cause_name=item["cause"],
            relation=item["relation"],
            effect_name=item["effect"],
            evidence_ptrs=[doc.chunk_ids[0]],
            polarity=item["polarity"],
            mechanism=item["mechanism"],
            boundary_conditions=item["boundary_conditions"],
            quantitative_note=item["quantitative_note"],
            status=status,
            confidence=conf,
            domain=vocab.domain_label,
        )
        if not item.get("is_control"):
            prior_claim_ids[item["key"]] = clm.claim_id

    return store, palace, prior_claim_ids


def _format_scenario_query(iv: Intervention, v: Vocabulary) -> str:
    return (
        f"Predict the outcome for: strain={iv.strain}, {v.confinement_name}={iv.confinement}, "
        f"{v.perfusion_name}={iv.nutrient_perfusion}, {v.inhibitor_name}={iv.inhibitor}, "
        f"duration={iv.duration_h}h. "
        f"What are the expected {v.pressure_name} regime, morphology, and division status?"
    )


def _normalize_prediction(raw_obj: Dict[str, Any], v: Vocabulary) -> Tuple[Dict[str, str], bool]:
    """Validate and canonicalize closed-enum 3-field prediction JSON."""
    allowed = {
        "pressure_regime": {x.lower(): x for x in v.pressure_regimes},
        "morphology": {x.lower(): x for x in v.morphologies},
        "division": {x.lower(): x for x in v.divisions},
    }
    parsed: Dict[str, str] = {}
    valid_fields = 0
    for field, lut in allowed.items():
        val = str(raw_obj.get(field, "")).strip().lower()
        if val in lut:
            parsed[field] = lut[val]
            valid_fields += 1
        else:
            # Soft substring match if LLM added minor decoration
            matched = next((canon for k, canon in lut.items() if k in val), "")
            parsed[field] = matched
            if matched:
                valid_fields += 1
    return parsed, (valid_fields == 3)


def predict_scenario(
    llm: Any,
    context: str,
    iv: Intervention,
    vocab: Vocabulary,
) -> Tuple[Dict[str, str], bool, str]:
    query = _format_scenario_query(iv, vocab)
    prompt = f"{context}\n\nQUESTION:\n{query}"
    raw = llm.generate(_predict_system_prompt(vocab), prompt, max_new_tokens=160, temperature=0.0)
    obj = parse_json_object(raw)
    pred, ok = _normalize_prediction(obj, vocab)
    return pred, ok, raw


def _format_palace_context_for_lab(palace: MentalPalace, query: str, max_chars: int = 8192) -> str:
    """Format full Mental Palace epistemic briefing + focused cold excerpts for structured prediction."""
    res = palace.query(
        query,
        top_concepts=8,
        top_claims=14,
        lazy_read_chunks=3,
        use_epistemic_weights=True,
        use_dual_passage_graph=True,
    )
    return palace.format_context_for_llm(
        res,
        include_cold_excerpts=True,
        max_chars=max_chars,
        max_claims=12,
        max_cold_chunks=3,
    )


def _intervention_satisfies_boundary_conditions(
    iv: Intervention,
    boundary_conditions: List[str],
    vocab: Vocabulary,
) -> bool:
    """Deterministic SCL Condition-Applicability Gate.

    A lab observation may ONLY support or falsify a hypothesis if the executed intervention
    actually satisfied EVERY explicit boundary condition declared on that hypothesis.
    Prevents small-LLM hallucinated falsifications across unrelated experimental regimes.
    """
    v = vocab
    for raw_cond in boundary_conditions:
        c = raw_cond.strip().lower()
        if not c or c.startswith("source:"):
            continue
        if c.startswith("strain="):
            req_strain = c.split("=", 1)[1].strip()
            if iv.strain.lower() != req_strain:
                return False
        elif c == f"{v.confinement_name.lower()}=true":
            if not iv.confinement:
                return False
        elif c == f"{v.confinement_name.lower()}=false":
            if iv.confinement:
                return False
        elif c == f"{v.perfusion_name.lower()}=true":
            if not iv.nutrient_perfusion:
                return False
        elif c == f"{v.perfusion_name.lower()}=false":
            if iv.nutrient_perfusion:
                return False
        elif c == f"{v.inhibitor_name.lower()}=true":
            if not iv.inhibitor:
                return False
        elif c == f"{v.inhibitor_name.lower()}=false":
            if iv.inhibitor:
                return False
        elif c == "duration>=6h":
            if iv.duration_h < 6:
                return False
        elif c == "duration<6h":
            if iv.duration_h >= 6:
                return False
    return True


def _deterministic_prediction_contradiction(
    quantitative_note: str,
    obs: LabObservation,
) -> Optional[str]:
    """Deterministic SCL numerical/enum grounding check when a hypothesis declares explicit predictions.

    Returns a mismatch description if an explicit `predicted_<field>=<val>` contradicts `obs`,
    or `None` if no explicit contradiction is found (leaving adjudication to the LLM).
    """
    note_low = quantitative_note.lower()
    checks = [
        ("predicted_regime=", obs.pressure_regime),
        ("predicted_morphology=", obs.morphology),
        ("predicted_division=", obs.division),
    ]
    mismatches: List[str] = []
    for prefix, actual in checks:
        idx = note_low.find(prefix)
        if idx == -1:
            continue
        rest = note_low[idx + len(prefix) :]
        pred_val = rest.split(";")[0].split(",")[0].strip()
        if pred_val and pred_val != actual.lower():
            mismatches.append(f"{prefix}{pred_val} vs observed={actual}")
    return "; ".join(mismatches) if mismatches else None


def commit_lab_observation_evoscm(
    palace: MentalPalace,
    llm: Any,
    iv: Intervention,
    obs: LabObservation,
    vocab: Vocabulary,
) -> Dict[str, Any]:
    """Ingest lab measurement into ColdStore, commit MDL-concise claim, and run SCL-gated EvoSCM verification."""
    doc = palace.cold_store.ingest_text(
        doc_id=obs.exp_id,
        title=f"Lab Result {obs.exp_id}",
        text=obs.summary_text,
        source="blackbox_virtual_lab",
        published_year=2026,
        chunk_words=280,
        overlap_words=20,
    )
    ptr = doc.chunk_ids[0]
    v = vocab

    # 1. Commit MDL-concise empirical observation claim (clean strain concept; conditions stay in boundary_conditions!)
    conds = [
        f"{v.confinement_name}={iv.confinement}",
        f"{v.perfusion_name}={iv.nutrient_perfusion}",
        f"{v.inhibitor_name}={iv.inhibitor}",
        f"duration={iv.duration_h}h",
    ]
    obs_cause = f"strain:{iv.strain}"
    obs_effect = f"{obs.pressure_regime} | {obs.morphology} | {obs.division}"
    palace.propose_claim(
        cause_name=obs_cause,
        relation="observed",
        effect_name=obs_effect,
        evidence_ptrs=[ptr],
        polarity=1,
        mechanism="",
        boundary_conditions=conds,
        quantitative_note=f"{obs.pressure_kpa} kPa ({obs.pressure_slope_kpa_per_h} kPa/h)",
        status=ClaimStatus.ACTIVE,
        confidence=0.96,
        domain=v.domain_label,
    )

    # 2. SCL-Gated EvoSCM Hypothesis Verification:
    #    Only hypotheses whose explicit boundary conditions are satisfied by `iv` may be tested!
    falsified_ids: List[str] = []
    supported_ids: List[str] = []
    hyp_claims = [c for c in list(palace.claims.values()) if c.status == ClaimStatus.HYPOTHESIS]

    for hyp in hyp_claims:
        if not _intervention_satisfies_boundary_conditions(iv, hyp.boundary_conditions, vocab):
            continue

        c_name = palace.concepts[hyp.cause_id].canonical_name
        e_name = palace.concepts[hyp.effect_id].canonical_name
        det_mismatch = _deterministic_prediction_contradiction(hyp.quantitative_note, obs)

        v_prompt = (
            f"EXISTING HYPOTHESIS ({hyp.claim_id}):\n"
            f"  Claim: {c_name} --({hyp.relation}, polarity={hyp.polarity:+d})--> {e_name}\n"
            f"  Boundary Conditions: {hyp.boundary_conditions}\n"
            f"  Quantitative Prediction: {hyp.quantitative_note}\n"
            f"  Mechanism: {hyp.mechanism}\n\n"
            f"NEW LAB OBSERVATION ({obs.exp_id}, boundary conditions MATCHED):\n"
            f"  {obs.summary_text}"
        )
        raw = llm.generate(_hypothesis_verify_system_prompt(), v_prompt, max_new_tokens=220, temperature=0.0)
        v_obj = parse_json_object(raw)
        verdict = str(v_obj.get("verdict", "not_tested")).strip().lower()
        reason = str(v_obj.get("reason", f"Evaluated against {obs.exp_id}.")).strip()

        # SCL numerical grounding: if explicit enum prediction directly contradicts lab measurement, enforce falsification
        if det_mismatch and verdict != "falsifies":
            verdict = "falsifies"
            reason = f"SCL quantitative contradiction ({det_mismatch}); LLM output overridden."

        if verdict == "falsifies":
            rev_mech = str(v_obj.get("revised_mechanism", "")).strip() or (
                f"Corrected by {obs.exp_id}: actual outcome is pressure={obs.pressure_regime}, "
                f"morphology={obs.morphology}, division={obs.division}."
            )
            rev_quant = (
                f"observed_regime={obs.pressure_regime}; observed_morphology={obs.morphology}; "
                f"observed_division={obs.division}"
            )
            rev_claim, _ = palace.propose_claim(
                cause_name=c_name,
                relation=f"refuted_{hyp.relation}",
                effect_name=e_name,
                evidence_ptrs=[ptr],
                polarity=-hyp.polarity if hyp.polarity != 0 else 1,
                mechanism=rev_mech,
                boundary_conditions=list(hyp.boundary_conditions),
                quantitative_note=rev_quant,
                status=ClaimStatus.ACTIVE,
                confidence=0.98,
                domain=v.domain_label,
            )
            palace.supersede_claim(hyp.claim_id, rev_claim.claim_id, reason=f"Falsified by {obs.exp_id}: {reason}")
            falsified_ids.append(hyp.claim_id)
        elif verdict == "supports" and not det_mismatch:
            hyp.status = ClaimStatus.ACTIVE
            hyp.confidence = min(0.95, max(hyp.confidence, 0.88))
            if ptr not in hyp.evidence_ptrs:
                hyp.evidence_ptrs.append(ptr)
            supported_ids.append(hyp.claim_id)

    sleep_rep = palace.sleep_consolidate(llm=llm)
    return {
        "exp_id": obs.exp_id,
        "falsified_hypotheses": falsified_ids,
        "supported_hypotheses": supported_ids,
        "sleep": {
            "conflicts_resolved": sleep_rep["conflicts_resolved"],
            "claims_folded": sleep_rep["claims_folded"],
        },
    }


def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("true", "1", "yes", "on")


def choose_curiosity_intervention(
    palace: MentalPalace,
    llm: Any,
    vocab: Vocabulary,
    already_run: Set[Tuple[str, bool, bool, bool, int]],
    candidate_space: List[Intervention],
    rng: random.Random,
) -> Tuple[Intervention, str]:
    """Use Mental Palace curiosity_frontier + untested HYPOTHESES to design the next experiment."""
    frontier = palace.curiosity_frontier(top_k=5)
    untested = [c for c in palace.claims.values() if c.status in (ClaimStatus.HYPOTHESIS, ClaimStatus.CONTESTED)]

    lines = ["=== CURIOSITY FRONTIER (HIGHEST EPISTEMIC UNCERTAINTY) ==="]
    for item in frontier:
        lines.append(f"  - {item['canonical_name']} (uncertainty={item['uncertainty_score']:.2f}, reasons={item['reasons']})")

    if untested:
        lines.append("\n=== UNTESTED HYPOTHESES / CONTESTED CLAIMS TO INVESTIGATE ===")
        for clm in untested:
            cn = palace.concepts[clm.cause_id].canonical_name
            en = palace.concepts[clm.effect_id].canonical_name
            lines.append(
                f"  - [{clm.status.value.upper()}] {cn} --({clm.relation})--> {en} | "
                f"Conditions: {clm.boundary_conditions} | Prediction: {clm.quantitative_note} | "
                f"Mechanism: {clm.mechanism}"
            )
    else:
        lines.append("\nAll initial hypotheses have been resolved; explore a new control or mutant combination.")

    if already_run:
        lines.append("\n=== ALREADY RUN EXPERIMENTS (DO NOT REPEAT) ===")
        for s, c, p, inh, d in sorted(already_run):
            lines.append(f"  - strain={s}, confinement={c}, nutrient_perfusion={p}, inhibitor={inh}, duration_h={d}")

    raw = llm.generate(_curiosity_planner_system_prompt(vocab), "\n".join(lines), max_new_tokens=200, temperature=0.0)
    obj = parse_json_object(raw)

    # SCL validation of proposed intervention
    strain_lut = {s.lower(): s for s in vocab.strains}
    raw_strain = str(obj.get("strain", "")).strip().lower()
    strain = strain_lut.get(raw_strain)
    if strain is None:
        strain = next((canon for k, canon in strain_lut.items() if k in raw_strain), vocab.wt)
    conf = _parse_bool(obj.get("confinement", True))
    perf = _parse_bool(obj.get("nutrient_perfusion", True))
    inhib = _parse_bool(obj.get("inhibitor", False))
    try:
        dur_raw = int(obj.get("duration_h", 10))
    except Exception:
        dur_raw = 10
    dur = 2 if dur_raw <= 5 else 10

    proposed = Intervention(strain, conf, perf, inhib, dur)
    target = str(obj.get("target_hypothesis", "")).strip() or "curiosity_probe"

    if proposed.key() not in already_run:
        return proposed, target

    # Deterministic fallback if LLM repeated an experiment: pick an unrun intervention matching an untested hypothesis
    remaining = [iv for iv in candidate_space if iv.key() not in already_run]
    if untested and remaining:
        hyp_text = " ".join(
            f"{palace.concepts[c.cause_id].canonical_name} {palace.concepts[c.effect_id].canonical_name} "
            f"{' '.join(c.boundary_conditions)} {c.quantitative_note}".lower()
            for c in untested[:1]
        )
        scored_rem: List[Tuple[int, Intervention]] = []
        for iv in remaining:
            sc = 0
            if iv.strain.lower() in hyp_text:
                sc += 4
            if f"{vocab.inhibitor_name.lower()}=true" in hyp_text and iv.inhibitor:
                sc += 3
            if f"{vocab.perfusion_name.lower()}=false" in hyp_text and not iv.nutrient_perfusion:
                sc += 3
            if "duration>=6h" in hyp_text and iv.duration_h == 10:
                sc += 2
            if f"{vocab.confinement_name.lower()}=true" in hyp_text and iv.confinement:
                sc += 2
            scored_rem.append((sc, iv))
        scored_rem.sort(key=lambda x: x[0], reverse=True)
        return scored_rem[0][1], f"{target} (dedup_fallback)"

    return rng.choice(remaining), "random_fallback"


def evaluate_holdout(
    config_name: str,
    llm: Any,
    scenarios: List[Dict[str, Any]],
    context_fn,
    vocab: Vocabulary,
    prior_claim_ids: Optional[Dict[str, str]] = None,
    palace: Optional[MentalPalace] = None,
) -> Dict[str, Any]:
    """Evaluate an agent on the 12 unseen hold-out scenarios with exact categorical scoring."""
    rows: List[Dict[str, Any]] = []
    field_hits = 0
    total_fields = 0
    exact_hits = 0
    parse_ok_count = 0
    ctx_lens: List[int] = []
    t0 = time.time()

    for sc in scenarios:
        iv: Intervention = sc["intervention"]
        expected: Dict[str, str] = sc["expected"]
        query = _format_scenario_query(iv, vocab)
        ctx = context_fn(query)
        ctx_lens.append(len(ctx))
        pred, parse_ok, raw = predict_scenario(llm, ctx, iv, vocab)
        if parse_ok:
            parse_ok_count += 1

        matches = {k: (pred.get(k) == expected[k]) for k in ("pressure_regime", "morphology", "division")}
        n_hit = sum(matches.values())
        field_hits += n_hit
        total_fields += 3
        if n_hit == 3:
            exact_hits += 1

        rows.append(
            {
                "id": sc["id"],
                "tag": sc["tag"],
                "intervention": iv.to_dict(),
                "expected": expected,
                "predicted": pred,
                "matches": matches,
                "exact_match": n_hit == 3,
                "parse_ok": parse_ok,
                "context_chars": len(ctx),
                "raw_output": raw,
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

    summary = {
        "config": config_name,
        "anonymized": vocab.anonymized,
        "field_accuracy": round(field_hits / max(1, total_fields), 4),
        "exact_scenario_accuracy": round(exact_hits / max(1, len(scenarios)), 4),
        "json_parse_rate": round(parse_ok_count / max(1, len(scenarios)), 4),
        "belief_revision_rate": revision_rate,
        "revised_misconceptions": revised_keys,
        "avg_context_chars": round(sum(ctx_lens) / max(1, len(ctx_lens)), 1),
        "elapsed_sec": elapsed,
        "per_scenario": rows,
    }
    rev_str = f" | belief_rev={revision_rate:.2f} ({len(revised_keys)}/{len(prior_claim_ids)})" if (revision_rate is not None and prior_claim_ids) else ""
    print(
        f"[{config_name}] field_acc={summary['field_accuracy']:.3f} | "
        f"exact_acc={summary['exact_scenario_accuracy']:.3f} | "
        f"json_ok={summary['json_parse_rate']:.2f}{rev_str} | "
        f"avg_ctx={summary['avg_context_chars']:.0f} chars | time={elapsed}s"
    )
    return summary


def run_ablation(
    llm: Any,
    budget: int = 6,
    anonymize: bool = False,
    seed: int = 42,
    max_context_chars: int = 8192,
    out_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the complete A0 -> A1 -> A2 -> A3 black-box scientific learning benchmark."""
    vocab = get_vocabulary(anonymize)
    train_space = build_training_intervention_space(vocab)
    holdout = build_holdout_scenarios(vocab)

    # Pre-sample the EXACT same B random interventions for A1 and A2 (paired control!)
    rng_rand = random.Random(seed)
    random_interventions = rng_rand.sample(train_space, k=min(budget, len(train_space)))

    all_results: Dict[str, Any] = {
        "anonymize": anonymize,
        "budget": budget,
        "seed": seed,
        "holdout_count": len(holdout),
        "configs": {},
    }

    # --- A0: Passive Prior (0 experiments) ---
    _, pal_a0, priors_a0 = init_memory_with_priors(vocab)
    a0_res = evaluate_holdout(
        "A0_passive_prior",
        llm,
        holdout,
        lambda q: _format_palace_context_for_lab(pal_a0, q, max_chars=max_context_chars),
        vocab,
        prior_claim_ids=priors_a0,
        palace=pal_a0,
    )
    all_results["configs"]["A0_passive_prior"] = a0_res

    # --- A1: Flat-Log + Random Experiments (B random experiments, NO Mental Palace / NO supersession) ---
    store_a1, _, _ = init_memory_with_priors(vocab)
    lab_a1 = BlackBoxMechanoOsmoticLab(anonymize=anonymize, seed=seed)
    a1_log: List[Dict[str, Any]] = []
    for iv in random_interventions:
        obs = lab_a1.run_experiment(iv)
        store_a1.ingest_text(
            doc_id=obs.exp_id,
            title=f"Lab Result {obs.exp_id}",
            text=obs.summary_text,
            source="blackbox_virtual_lab",
            published_year=2026,
        )
        a1_log.append(obs.to_dict())
    rag_a1 = FlatRAGBaseline(store_a1)
    rag_a1.build_index()
    a1_res = evaluate_holdout(
        "A1_flat_log_random",
        llm,
        holdout,
        lambda q: rag_a1.format_context(q, top_k=6),
        vocab,
    )
    a1_res["experiments_run"] = a1_log
    all_results["configs"]["A1_flat_log_random"] = a1_res

    # --- A2: Mental Palace + EvoSCM + Random Experiments (SAME B random experiments as A1!) ---
    _, pal_a2, priors_a2 = init_memory_with_priors(vocab)
    lab_a2 = BlackBoxMechanoOsmoticLab(anonymize=anonymize, seed=seed)
    a2_steps: List[Dict[str, Any]] = []
    for iv in random_interventions:
        obs = lab_a2.run_experiment(iv)
        step_info = commit_lab_observation_evoscm(pal_a2, llm, iv, obs, vocab)
        a2_steps.append({"intervention": iv.to_dict(), "observation": obs.summary_text, **step_info})
    a2_res = evaluate_holdout(
        "A2_palace_evoscm_random",
        llm,
        holdout,
        lambda q: _format_palace_context_for_lab(pal_a2, q, max_chars=max_context_chars),
        vocab,
        prior_claim_ids=priors_a2,
        palace=pal_a2,
    )
    a2_res["learning_trace"] = a2_steps
    all_results["configs"]["A2_palace_evoscm_random"] = a2_res

    # --- A3: Mental Palace + EvoSCM + Active Curiosity (B curiosity-guided experiments) ---
    _, pal_a3, priors_a3 = init_memory_with_priors(vocab)
    lab_a3 = BlackBoxMechanoOsmoticLab(anonymize=anonymize, seed=seed)
    rng_a3 = random.Random(seed + 1000)
    already_run: Set[Tuple[str, bool, bool, bool, int]] = set()
    a3_steps: List[Dict[str, Any]] = []
    surprise_hits = 0

    for _ in range(budget):
        iv, target_hyp = choose_curiosity_intervention(pal_a3, llm, vocab, already_run, train_space, rng_a3)
        already_run.add(iv.key())

        # Measure pre-experiment epistemic surprise (Titans): compare Palace prediction vs Black-Box Lab outcome
        pre_ctx = _format_palace_context_for_lab(pal_a3, _format_scenario_query(iv, vocab), max_chars=max_context_chars)
        pre_pred, _, _ = predict_scenario(llm, pre_ctx, iv, vocab)
        obs = lab_a3.run_experiment(iv)
        exact_truth = lab_a3.exact_labels(iv)
        surprised = any(pre_pred.get(k) != exact_truth[k] for k in exact_truth)
        if surprised:
            surprise_hits += 1

        step_info = commit_lab_observation_evoscm(pal_a3, llm, iv, obs, vocab)
        a3_steps.append(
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

    a3_res = evaluate_holdout(
        "A3_palace_evoscm_curiosity",
        llm,
        holdout,
        lambda q: _format_palace_context_for_lab(pal_a3, q, max_chars=max_context_chars),
        vocab,
        prior_claim_ids=priors_a3,
        palace=pal_a3,
    )
    a3_res["avg_epistemic_surprise"] = round(surprise_hits / max(1, budget), 4)
    a3_res["learning_trace"] = a3_steps
    all_results["configs"]["A3_palace_evoscm_curiosity"] = a3_res

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        tag = "anon" if anonymize else "real"
        out_path = os.path.join(out_dir, f"Exp2_{tag}_B{budget}_seed{seed}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)
        pal_a3.save(os.path.join(out_dir, f"palace_A3_{tag}_B{budget}"))
        print(f"Saved Exp 2 results to {out_path}")

    return all_results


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


def aggregate_multiseed_results(seed_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute publication-grade mean ± std and pairwise win rates across multiple seeds."""
    config_order = [
        "A0_passive_prior",
        "A1_flat_log_random",
        "A2_palace_evoscm_random",
        "A3_palace_evoscm_curiosity",
    ]
    summary_by_cfg: Dict[str, Any] = {}
    for cname in config_order:
        f_accs = [r["configs"][cname]["field_accuracy"] for r in seed_runs if cname in r["configs"]]
        e_accs = [r["configs"][cname]["exact_scenario_accuracy"] for r in seed_runs if cname in r["configs"]]
        j_oks = [r["configs"][cname]["json_parse_rate"] for r in seed_runs if cname in r["configs"]]
        ctxs = [r["configs"][cname]["avg_context_chars"] for r in seed_runs if cname in r["configs"]]
        revs = [
            r["configs"][cname]["belief_revision_rate"]
            for r in seed_runs
            if cname in r["configs"] and r["configs"][cname].get("belief_revision_rate") is not None
        ]
        entry: Dict[str, Any] = {
            "field_accuracy": _mean_std(f_accs),
            "exact_scenario_accuracy": _mean_std(e_accs),
            "json_parse_rate": _mean_std(j_oks),
            "avg_context_chars": _mean_std(ctxs),
        }
        if revs:
            entry["belief_revision_rate"] = _mean_std(revs)
        if cname == "A3_palace_evoscm_curiosity":
            surps = [r["configs"][cname].get("avg_epistemic_surprise", 0.0) for r in seed_runs]
            entry["avg_epistemic_surprise"] = _mean_std(surps)
        summary_by_cfg[cname] = entry

    # Pairwise seed-level win/tie/loss counts on exact_scenario_accuracy and field_accuracy
    def _wtl(c_hi: str, c_lo: str, metric: str) -> Dict[str, int]:
        w = t = l = 0
        for r in seed_runs:
            v_hi = r["configs"][c_hi][metric]
            v_lo = r["configs"][c_lo][metric]
            if v_hi > v_lo + 1e-9:
                w += 1
            elif v_hi < v_lo - 1e-9:
                l += 1
            else:
                t += 1
        return {"wins": w, "ties": t, "losses": l}

    pairwise = {
        "A2_vs_A1_exact": _wtl("A2_palace_evoscm_random", "A1_flat_log_random", "exact_scenario_accuracy"),
        "A2_vs_A1_field": _wtl("A2_palace_evoscm_random", "A1_flat_log_random", "field_accuracy"),
        "A3_vs_A1_exact": _wtl("A3_palace_evoscm_curiosity", "A1_flat_log_random", "exact_scenario_accuracy"),
        "A3_vs_A1_field": _wtl("A3_palace_evoscm_curiosity", "A1_flat_log_random", "field_accuracy"),
        "A3_vs_A2_exact": _wtl("A3_palace_evoscm_curiosity", "A2_palace_evoscm_random", "exact_scenario_accuracy"),
        "A3_vs_A2_field": _wtl("A3_palace_evoscm_curiosity", "A2_palace_evoscm_random", "field_accuracy"),
    }

    return {
        "anonymize": seed_runs[0]["anonymize"] if seed_runs else False,
        "budget": seed_runs[0]["budget"] if seed_runs else 0,
        "seeds": [r["seed"] for r in seed_runs],
        "n_seeds": len(seed_runs),
        "summary": summary_by_cfg,
        "pairwise": pairwise,
    }


def _print_multiseed_table(agg: Dict[str, Any]) -> None:
    mode_lbl = "ANONYMIZED (BLIND)" if agg["anonymize"] else "REAL"
    print(f"\n=== EXP 2 MULTI-SEED SUMMARY [{mode_lbl} | B={agg['budget']} | seeds={agg['seeds']}] ===")
    print(f"{'Config':28s} | {'Field Acc (mean±std)':20s} | {'Exact Acc (mean±std)':20s} | {'Belief Rev':14s} | {'Avg Ctx':9s}")
    print("-" * 102)
    for cname, st in agg["summary"].items():
        fa = f"{st['field_accuracy']['mean']:.3f} ± {st['field_accuracy']['std']:.3f}"
        ea = f"{st['exact_scenario_accuracy']['mean']:.3f} ± {st['exact_scenario_accuracy']['std']:.3f}"
        if "belief_revision_rate" in st:
            br = f"{st['belief_revision_rate']['mean']:.2f} ± {st['belief_revision_rate']['std']:.2f}"
        else:
            br = "—"
        ctx = f"{st['avg_context_chars']['mean']:.0f}"
        print(f"{cname:28s} | {fa:20s} | {ea:20s} | {br:14s} | {ctx:>9s}")
    pw = agg["pairwise"]
    print(
        f"Pairwise Exact Acc W/T/L -> A2 vs A1: {pw['A2_vs_A1_exact']} | "
        f"A3 vs A1: {pw['A3_vs_A1_exact']} | A3 vs A2: {pw['A3_vs_A2_exact']}"
    )
    print(
        f"Pairwise Field Acc W/T/L -> A2 vs A1: {pw['A2_vs_A1_field']} | "
        f"A3 vs A1: {pw['A3_vs_A1_field']} | A3 vs A2: {pw['A3_vs_A2_field']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment 2 (Black-Box Virtual Lab + Active Curiosity + EvoSCM)")
    parser.add_argument("--mode", choices=["dry-run", "full"], default="dry-run")
    parser.add_argument("--anonymize", action="store_true", help="Blind anti-pretraining control with opaque labels")
    parser.add_argument("--budget", type=int, default=6, help="Max lab experiments per active/random agent")
    parser.add_argument("--backend", choices=["hf", "openai"], default="openai")
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--seeds",
        default="",
        help="Comma-separated list of seeds for multi-seed evaluation (e.g. '42,43,44,45,46'). Overrides --seed.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="In multi-seed mode, reuse existing saved per-seed JSON files instead of re-running them.",
    )
    parser.add_argument("--max-context-chars", type=int, default=8192)
    parser.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "outputs"))
    args = parser.parse_args()

    vocab = get_vocabulary(args.anonymize)
    train_space = build_training_intervention_space(vocab)
    holdout = build_holdout_scenarios(vocab)

    if args.mode == "dry-run":
        store, palace, priors = init_memory_with_priors(vocab)
        lab = BlackBoxMechanoOsmoticLab(anonymize=args.anonymize, seed=args.seed)
        sample_obs = lab.run_experiment(Intervention(vocab.mut_essential, True, True, True, 10))
        print(f"=== EXP 2 DRY-RUN (anonymize={args.anonymize}, budget={args.budget}) ===")
        print(f"Training intervention space: {len(train_space)} | Unseen hold-out scenarios: {len(holdout)}")
        print(f"Initial Palace stats: {palace.stats()} | Untested prior hypotheses: {len(priors)}")
        print(f"Initial Curiosity Frontier top-3: {json.dumps(palace.curiosity_frontier(top_k=3), indent=2)}")
        print(f"Sample Black-Box Lab output: {sample_obs.summary_text}")
        return

    seed_list = [int(s.strip()) for s in args.seeds.split(",") if s.strip()] if args.seeds else [args.seed]

    def _build_llm(cur_seed: int):
        if args.backend == "hf":
            return HuggingFaceLocalClient(model_name=args.model, load_in_4bit=True)
        return OpenAICompatibleClient(
            base_url=args.base_url,
            model_name=args.model,
            num_ctx=args.num_ctx,
            seed=cur_seed,
        )

    # Single-seed run
    if len(seed_list) == 1:
        llm = _build_llm(seed_list[0])
        run_ablation(
            llm=llm,
            budget=args.budget,
            anonymize=args.anonymize,
            seed=seed_list[0],
            max_context_chars=args.max_context_chars,
            out_dir=args.out_dir,
        )
        return

    # Multi-seed run (load HF model once if backend=hf; update Ollama seed per run)
    shared_hf_llm = _build_llm(seed_list[0]) if args.backend == "hf" else None
    tag = "anon" if args.anonymize else "real"
    seed_runs: List[Dict[str, Any]] = []

    for cur_seed in seed_list:
        seed_path = os.path.join(args.out_dir, f"Exp2_{tag}_B{args.budget}_seed{cur_seed}.json")
        if args.resume and os.path.exists(seed_path):
            print(f"\n=== [Seed {cur_seed}] Reusing existing {seed_path} ===")
            with open(seed_path, "r", encoding="utf-8") as f:
                seed_runs.append(json.load(f))
            continue
        print(f"\n=== [Seed {cur_seed}] Running Exp 2 ({tag}, B={args.budget}) ===")
        llm = shared_hf_llm if shared_hf_llm is not None else _build_llm(cur_seed)
        res = run_ablation(
            llm=llm,
            budget=args.budget,
            anonymize=args.anonymize,
            seed=cur_seed,
            max_context_chars=args.max_context_chars,
            out_dir=args.out_dir,
        )
        seed_runs.append(res)

    agg = aggregate_multiseed_results(seed_runs)
    _print_multiseed_table(agg)
    os.makedirs(args.out_dir, exist_ok=True)
    agg_path = os.path.join(args.out_dir, f"Exp2_{tag}_B{args.budget}_multiseed.json")
    with open(agg_path, "w", encoding="utf-8") as f:
        json.dump(agg, f, ensure_ascii=False, indent=2)
    print(f"Saved multi-seed aggregate to {agg_path}")


if __name__ == "__main__":
    main()
