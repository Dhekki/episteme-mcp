"""Unit & integration tests for Experiment 3 (WorldCoder Executable World Model)."""
from __future__ import annotations

import json
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXP2_DIR = os.path.join(ROOT, "experiments", "exp2_blackbox_lab")
EXP3_DIR = os.path.join(ROOT, "experiments", "exp3_worldcoder")
for p in (os.path.join(ROOT, "src"), EXP2_DIR, EXP3_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from run_exp2 import init_memory_with_priors
from run_exp3 import aggregate_exp3_multiseed, run_exp3_seed
from sandbox import execute_predict_batch, extract_python_code, validate_predict_ast
from virtual_lab import (
    BlackBoxMechanoOsmoticLab,
    Intervention,
    build_holdout_scenarios,
    build_training_intervention_space,
    get_vocabulary,
)
from worldcoder import (
    build_synthesis_system_prompt,
    build_synthesis_user_prompt,
    build_training_validation_suite,
    evaluate_worldcoder_holdout,
    should_promote_world_model,
)


def test_sandbox_blocks_unsafe_code_and_enforces_timeout():
    # Unsafe AST constructs must be rejected before execution
    unsafe_samples = [
        "import os\ndef predict(s, c, p, i, d): return {}",
        "from pathlib import Path\ndef predict(s, c, p, i, d): return {}",
        "def predict(s, c, p, i, d): return open('/etc/passwd').read()",
        "def predict(s, c, p, i, d): return eval('1+1')",
        "def predict(s, c, p, i, d): return ().__class__.__bases__",
        "def predict(s, c, p, i, d):\n    while True: pass",
        "def not_predict(s, c, p, i, d): return {}",
        "def predict(s, c): return {}",
    ]
    for sample in unsafe_samples:
        res = validate_predict_ast(sample)
        assert not res.ok, f"Expected AST rejection for: {sample}"

    # Runaway CPU loop in valid `for` must be terminated by wall-clock timeout
    slow_code = (
        "def predict(strain, confinement, nutrient_perfusion, inhibitor, duration_h):\n"
        "    total = 0\n"
        "    for i in range(10**9):\n"
        "        total += i\n"
        "    return {'pressure_regime': 'low', 'morphology': 'normal_rod', 'division': 'active'}\n"
    )
    ok, err, _ = execute_predict_batch(
        slow_code,
        [{"strain": "WT", "confinement": False, "nutrient_perfusion": True, "inhibitor": False, "duration_h": 2}],
        timeout_sec=0.4,
    )
    assert not ok
    assert "Timeout" in err or "Runtime" in err

    # Clean deterministic execution works as expected
    clean_code = (
        "def predict(strain, confinement, nutrient_perfusion, inhibitor, duration_h):\n"
        "    return {'pressure_regime': 'low', 'morphology': 'normal_rod', 'division': 'active'}\n"
    )
    ok, err, results = execute_predict_batch(
        clean_code,
        [{"strain": "WT", "confinement": False, "nutrient_perfusion": True, "inhibitor": False, "duration_h": 2}],
        timeout_sec=2.0,
    )
    assert ok and err == ""
    assert len(results) == 1 and results[0].ok
    assert results[0].output == {"pressure_regime": "low", "morphology": "normal_rod", "division": "active"}


def test_extract_python_code_handles_fences_and_bare_python():
    fenced = (
        "Here is an initial sketch:\n```python\nx = 1\n```\n"
        "And the final function:\n```python\n"
        "def predict(strain, confinement, nutrient_perfusion, inhibitor, duration_h):\n"
        "    return {}\n```\n"
    )
    extracted = extract_python_code(fenced)
    assert extracted.startswith("def predict(")
    assert validate_predict_ast(extracted).ok

    bare = (
        "Sure! Here is the code:\n\n"
        "def predict(strain, confinement, nutrient_perfusion, inhibitor, duration_h):\n"
        "    return {'pressure_regime': 'low', 'morphology': 'normal_rod', 'division': 'active'}\n\n"
        "This handles all regimes cleanly."
    )
    extracted_bare = extract_python_code(bare)
    assert validate_predict_ast(extracted_bare).ok


def test_validation_suite_zero_holdout_leakage_and_zero_bio_leakage_in_anonymize():
    for anonymize in (False, True):
        vocab = get_vocabulary(anonymize)
        train_space = build_training_intervention_space(vocab)
        holdout = build_holdout_scenarios(vocab)
        holdout_keys = {sc["intervention"].key() for sc in holdout}

        lab = BlackBoxMechanoOsmoticLab(anonymize=anonymize, seed=42)
        obs_list = [lab.run_experiment(iv) for iv in train_space[:6]]
        obs_cases, c0_cases = build_training_validation_suite(obs_list, vocab)

        assert len(obs_cases) == 6
        assert len(c0_cases) == 4
        for case in obs_cases + c0_cases:
            iv_key = Intervention(**case["intervention"]).key()
            assert iv_key not in holdout_keys, f"Leakage! Validation case {iv_key} overlaps hold-out!"

    # Strict anti-bio-leakage check in --anonymize prompts
    v_anon = get_vocabulary(True)
    _, pal_anon, _ = init_memory_with_priors(v_anon)
    lab_anon = BlackBoxMechanoOsmoticLab(anonymize=True, seed=7)
    obs_anon = [lab_anon.run_experiment(Intervention(v_anon.mut_essential, True, True, True, 10))]
    prompt_blob = (
        build_synthesis_system_prompt(v_anon) + "\n" + build_synthesis_user_prompt(pal_anon, obs_anon, v_anon)
    ).lower()
    forbidden_domain_terms = [
        "rcsb", "cpxr", "slma", "spectinomycin", "turgor",
        "overpressurization", "peptidoglycan", "coli", "inflated", "amorphous",
    ]
    for term in forbidden_domain_terms:
        assert term not in prompt_blob, f"Biological term '{term}' leaked into anonymized WorldCoder prompt!"


def test_end_to_end_exp3_worldcoder_iterative_repair_beats_a3_neural(tmp_path):
    """Paired integration test: A4_worldcoder repairs buggy attempt-1 code using ONLY B+C0 feedback and beats A3."""
    for anonymize in (False, True):
        v = get_vocabulary(anonymize)
        p_low, p_plat, p_rise = v.pressure_regimes
        m_norm, m_short, m_inf = v.morphologies
        d_act, d_arr = v.divisions

        class _MockWorldCoderLLM:
            def __init__(self) -> None:
                self.synth_calls = 0

            def generate(
                self, system_prompt: str, user_prompt: str, max_new_tokens: int = 256, temperature: float = 0.0
            ) -> str:
                sys_low = system_prompt.lower()
                low = user_prompt.lower()

                # 1. Curiosity planner (same deterministic behavior as Exp 2 test)
                if "active-learning scientist" in sys_low:
                    already_part = user_prompt.split("ALREADY RUN", 1)[1] if "ALREADY RUN" in user_prompt else ""
                    if v.inhibitor_name.lower() in low and "inhibitor=True" not in already_part:
                        return json.dumps({
                            "strain": v.wt, "confinement": True, "nutrient_perfusion": True,
                            "inhibitor": True, "duration_h": 10, "target_hypothesis": "M1",
                        })
                    if f"{v.perfusion_name.lower()}=false" in low and "nutrient_perfusion=False" not in already_part:
                        return json.dumps({
                            "strain": v.wt, "confinement": True, "nutrient_perfusion": False,
                            "inhibitor": False, "duration_h": 10, "target_hypothesis": "M2",
                        })
                    if f"strain={v.mut_redundant.lower()}" in low and f"strain={v.mut_redundant}" not in already_part:
                        return json.dumps({
                            "strain": v.mut_redundant, "confinement": True, "nutrient_perfusion": True,
                            "inhibitor": False, "duration_h": 10, "target_hypothesis": "M3a",
                        })
                    if f"strain={v.mut_essential.lower()}" in low and f"strain={v.mut_essential}" not in already_part:
                        return json.dumps({
                            "strain": v.mut_essential, "confinement": True, "nutrient_perfusion": True,
                            "inhibitor": False, "duration_h": 10, "target_hypothesis": "M3b",
                        })
                    if f"strain={v.mut_division.lower()}" in low and f"strain={v.mut_division}" not in already_part:
                        return json.dumps({
                            "strain": v.mut_division, "confinement": True, "nutrient_perfusion": True,
                            "inhibitor": False, "duration_h": 2, "target_hypothesis": "M4",
                        })
                    return json.dumps({
                        "strain": v.wt, "confinement": False, "nutrient_perfusion": True,
                        "inhibitor": False, "duration_h": 2, "target_hypothesis": "control",
                    })

                # 2. EvoSCM Verifier
                if "verifying a hypothesis" in sys_low:
                    hyp_part, obs_part = user_prompt.split("NEW LAB OBSERVATION", 1)
                    h_low, o_low = hyp_part.lower(), obs_part.lower()
                    if v.inhibitor_name.lower() in h_low and p_rise.lower() in o_low:
                        return json.dumps({
                            "verdict": "falsifies",
                            "revised_mechanism": f"{v.inhibitor_name} does NOT halt {v.pressure_name}; regime remains {p_rise}.",
                            "reason": f"Observed {p_rise}.",
                        })
                    if f"{v.perfusion_name.lower()}=false" in h_low and p_low.lower() in o_low:
                        return json.dumps({
                            "verdict": "falsifies",
                            "revised_mechanism": f"Without {v.perfusion_name}, {v.pressure_name} stays {p_low} and shape stays {m_norm}.",
                            "reason": f"Observed {p_low}.",
                        })
                    if v.mut_redundant.lower() in h_low and m_short.lower() in o_low:
                        return json.dumps({
                            "verdict": "falsifies",
                            "revised_mechanism": f"{v.mut_redundant} stays {m_short}.",
                            "reason": f"Observed {m_short}.",
                        })
                    if v.mut_essential.lower() in h_low and m_inf.lower() in o_low:
                        return json.dumps({
                            "verdict": "falsifies",
                            "revised_mechanism": f"{v.mut_essential} collapses to {m_inf} when duration>=6h.",
                            "reason": f"Observed {m_inf}.",
                        })
                    if v.mut_division.lower() in h_low and d_arr.lower() in o_low:
                        return json.dumps({
                            "verdict": "falsifies",
                            "revised_mechanism": f"{v.mut_division} does NOT rescue division; stays {d_arr}.",
                            "reason": f"Observed {d_arr}.",
                        })
                    return json.dumps({"verdict": "not_tested", "reason": "Unrelated."})

                # 3. WorldCoder Synthesizer: Attempt 1 has 2 classic bugs (forgets unconfined check & inhibitor);
                #    Attempt 2 reads sandbox feedback (strictly B+C0, zero holdout!) and fixes both bugs.
                if "worldcoder scientific modeler" in sys_low:
                    self.synth_calls += 1
                    # Verify no holdout durations (3h or 12h) ever appear in synthesis/repair prompts!
                    assert "duration_h=12" not in user_prompt
                    assert "duration_h=3" not in user_prompt
                    if self.synth_calls == 1:
                        return (
                            "```python\n"
                            "def predict(strain, confinement, nutrient_perfusion, inhibitor, duration_h):\n"
                            "    # Buggy attempt 1: forgets unconfined boundary condition and mis-handles inhibitor\n"
                            "    if not nutrient_perfusion:\n"
                            f"        return {{'pressure_regime': {p_low!r}, 'morphology': {m_norm!r}, 'division': {d_arr!r}}}\n"
                            f"    p = {p_plat!r} if inhibitor else {p_rise!r}\n"
                            f"    m = {m_inf!r} if (strain == {v.mut_essential!r} and duration_h >= 6) else {m_short!r}\n"
                            f"    return {{'pressure_regime': p, 'morphology': m, 'division': {d_arr!r}}}\n"
                            "```"
                        )
                    # Attempt 2: verify feedback flagged both C0 and the inhibitor observation
                    assert "FAILING TRAINING / C0 CASES" in user_prompt
                    assert "C0_control_" in user_prompt
                    return (
                        "```python\n"
                        "def predict(strain, confinement, nutrient_perfusion, inhibitor, duration_h):\n"
                        "    if not confinement:\n"
                        f"        div = {d_act!r} if (nutrient_perfusion and not inhibitor) else {d_arr!r}\n"
                        f"        return {{'pressure_regime': {p_low!r}, 'morphology': {m_norm!r}, 'division': div}}\n"
                        "    if not nutrient_perfusion:\n"
                        f"        return {{'pressure_regime': {p_low!r}, 'morphology': {m_norm!r}, 'division': {d_arr!r}}}\n"
                        f"    morph = {m_inf!r} if (strain.lower() == {v.mut_essential.lower()!r} and duration_h >= 6) else {m_short!r}\n"
                        f"    return {{'pressure_regime': {p_rise!r}, 'morphology': morph, 'division': {d_arr!r}}}\n"
                        "```"
                    )

                # 4. A3_neural hold-out predictor: exhibits the Exp 2 compositional ceiling (0.750 exact)
                _, q_part = user_prompt.split("QUESTION:", 1)
                q_low = q_part.lower()
                m_strain = re.search(r"strain=([^,\s]+)", q_low)
                strain = m_strain.group(1) if m_strain else v.wt.lower()
                perf = f"{v.perfusion_name.lower()}=true" in q_low
                inhib = f"{v.inhibitor_name.lower()}=true" in q_low
                m_dur = re.search(r"duration=(\d+)h", q_low)
                dur = int(m_dur.group(1)) if m_dur else 12
                # Over-generalizes confined observations to unconfined controls (H05, H12) & misses H10 (ess+inhib)
                if not perf:
                    return json.dumps({"pressure_regime": p_low, "morphology": m_norm, "division": d_arr})
                if strain == v.mut_essential.lower() and dur >= 6 and not inhib:
                    return json.dumps({"pressure_regime": p_rise, "morphology": m_inf, "division": d_arr})
                return json.dumps({"pressure_regime": p_rise, "morphology": m_short, "division": d_arr})

        r42 = run_exp3_seed(
            llm=_MockWorldCoderLLM(),
            budget=6,
            max_attempts=3,
            anonymize=anonymize,
            seed=42,
            out_dir=str(tmp_path),
        )
        r43 = run_exp3_seed(
            llm=_MockWorldCoderLLM(),
            budget=6,
            max_attempts=3,
            anonymize=anonymize,
            seed=43,
            out_dir=str(tmp_path),
        )
        a3 = r42["configs"]["A3_neural"]
        a4 = r42["configs"]["A4_worldcoder"]
        a4g = r42["configs"]["A4_worldcoder_gated"]
        promo = r42["promotion_decision"]

        assert a3["belief_revision_rate"] == 1.0
        assert a3["exact_scenario_accuracy"] == 0.75
        assert a4["attempts_used"] == 2  # Repaired on attempt 2, stopped early!
        assert a4["train_fit_rate"] == 1.0
        assert a4["obs_fit_rate"] == 1.0
        assert a4["c0_fit"] is True
        assert a4["code_exec_rate"] == 1.0
        assert a4["fallback_rate"] == 0.0
        assert a4["strict_code_exact_accuracy"] == 1.0
        assert a4["exact_scenario_accuracy"] == 1.0
        assert a4["exact_scenario_accuracy"] > a3["exact_scenario_accuracy"]
        assert promo["promoted"] is True
        assert promo["c0_passed"] is True
        assert promo["train_exact_accuracy"] == 1.0
        assert a4g["promoted"] is True
        assert a4g["selected_source"] == "A4_worldcoder"
        assert a4g["exact_scenario_accuracy"] == 1.0

        agg = aggregate_exp3_multiseed([r42, r43])
        assert agg["n_seeds"] == 2
        assert agg["promotion_rate"] == 1.0
        assert agg["summary"]["A4_worldcoder_gated"]["promotion_rate"] == 1.0
        assert agg["summary"]["A4_worldcoder_gated"]["exact_scenario_accuracy"]["mean"] == 1.0
        assert agg["pairwise"]["A4_vs_A3_exact"] == {"wins": 2, "ties": 0, "losses": 0}
        assert agg["pairwise"]["A4_strict_vs_A3_exact"] == {"wins": 2, "ties": 0, "losses": 0}
        assert agg["pairwise"]["A4_gated_vs_A3_exact"] == {"wins": 2, "ties": 0, "losses": 0}
        assert agg["pairwise"]["mean_delta_exact"] == 0.25
        assert agg["pairwise"]["mean_delta_gated_exact"] == 0.25


def test_worldcoder_clean_fallback_and_strict_metrics_when_code_breaks():
    v = get_vocabulary(True)
    holdout = build_holdout_scenarios(v)
    p_low, _p_plat, p_rise = v.pressure_regimes
    m_norm, m_short, _m_inf = v.morphologies
    d_act, d_arr = v.divisions

    # Code that crashes on unconfined scenarios and returns an invalid enum on inhibitor=True
    flaky_code = (
        "def predict(strain, confinement, nutrient_perfusion, inhibitor, duration_h):\n"
        "    if not confinement:\n"
        "        raise ValueError('boom on unconfined')\n"
        "    if inhibitor:\n"
        "        return {'pressure_regime': 'INVALID_ENUM', 'morphology': 'bad', 'division': 'bad'}\n"
        f"    return {{'pressure_regime': {p_rise!r}, 'morphology': {m_short!r}, 'division': {d_arr!r}}}\n"
    )
    synth_stub = {
        "best_code": flaky_code,
        "best_attempt": 1,
        "attempts_used": 3,
        "max_attempts": 3,
        "train_fit_rate": 0.4,
        "obs_fit_rate": 0.5,
        "c0_fit": False,
        "c0_sub_pass_rate": 0.0,
        "elapsed_sec": 0.1,
        "synthesis_trace": [],
    }
    # Provide clean A3 fallback matching ground truth on failing scenarios
    fallback_map = {sc["id"]: sc["expected"] for sc in holdout}
    res = evaluate_worldcoder_holdout(
        synthesis_result=synth_stub,
        scenarios=holdout,
        vocab=v,
        fallback_predictions=fallback_map,
    )
    # 2 unconfined (H05, H12) + 3 inhibitor (H02, H10, H11) = 5 failing scenarios out of 12
    assert res["code_exec_rate"] == round(7 / 12, 4)
    assert res["fallback_rate"] == round(5 / 12, 4)
    assert res["strict_code_exact_accuracy"] < res["exact_scenario_accuracy"]
    failed_rows = [r for r in res["per_scenario"] if not r["code_exec_ok"]]
    assert len(failed_rows) == 5
    for row in failed_rows:
        assert row["fallback_used"] is True
        assert row["fallback_source"] == "A3_neural"
        assert row["strict_exact_match"] is False
        assert row["exec_error"] != ""


def test_should_promote_world_model_gate_rules():
    # Accepts when c0_passed=True and train_exact_accuracy >= 0.85
    ok_res = should_promote_world_model({"c0_passed": True, "train_exact_accuracy": 0.85})
    assert ok_res["promoted"] is True
    assert ok_res["c0_passed"] is True
    assert ok_res["train_exact_accuracy"] == 0.85
    assert ok_res["min_train_fit"] == 0.85
    assert ok_res["require_c0"] is True

    # Also accepts native worldcoder field names (c0_fit, train_fit_rate)
    ok_native = should_promote_world_model(
        {"c0_fit": True, "train_fit_rate": 1.0, "code_valid": True, "best_code": "def predict(...): pass"}
    )
    assert ok_native["promoted"] is True

    # Rejects when c0_passed=False even if train_exact_accuracy = 0.95
    c0_fail = should_promote_world_model({"c0_passed": False, "train_exact_accuracy": 0.95})
    assert c0_fail["promoted"] is False
    assert c0_fail["c0_passed"] is False
    assert c0_fail["train_exact_accuracy"] == 0.95
    assert "c0" in c0_fail["reason"].lower()

    # Optional no-require-c0 override allows promotion when train fit meets threshold
    c0_override = should_promote_world_model(
        {"c0_passed": False, "train_exact_accuracy": 0.95},
        require_c0=False,
    )
    assert c0_override["promoted"] is True
    assert c0_override["require_c0"] is False

    # Rejects when train_exact_accuracy = 0.80 even if c0_passed=True
    low_fit = should_promote_world_model({"c0_passed": True, "train_exact_accuracy": 0.80})
    assert low_fit["promoted"] is False
    assert low_fit["c0_passed"] is True
    assert low_fit["train_exact_accuracy"] == 0.80

    # Rejects when no valid program / missing metrics
    for bad_input in (
        None,
        {},
        {"code_valid": False, "c0_fit": True, "train_fit_rate": 1.0},
        {"batch_ok": False, "c0_fit": True, "train_fit_rate": 1.0},
        {"best_code": "", "c0_fit": True, "train_fit_rate": 1.0},
        {"unrelated": 123},
    ):
        bad_res = should_promote_world_model(bad_input)
        assert bad_res["promoted"] is False


def test_end_to_end_exp3_promotion_gate_prevents_regression(tmp_path):
    """Weak WorldCoder failing C0 or train_fit is rejected by SCL gate, yielding exact A3_neural parity."""
    v = get_vocabulary(True)
    p_low, _p_plat, p_rise = v.pressure_regimes
    m_norm, m_short, m_inf = v.morphologies
    d_act, d_arr = v.divisions

    class _WeakWorldCoderLLM:
        def generate(self, system_prompt: str, user_prompt: str, **kwargs) -> str:
            sp = system_prompt.lower()
            up = user_prompt.lower()
            if "worldcoder" in sp or "executable world model" in sp:
                # Bad model: breaks C0 and returns wrong predictions everywhere
                return (
                    "```python\n"
                    "def predict(strain, confinement, nutrient_perfusion, inhibitor, duration_h):\n"
                    f"    return {{'pressure_regime': {p_rise!r}, 'morphology': {m_short!r}, 'division': {d_arr!r}}}\n"
                    "```\n"
                )
            if "QUESTION:" in user_prompt:
                _, q_part = user_prompt.split("QUESTION:", 1)
                q_low = q_part.lower()
                perf = f"{v.perfusion_name.lower()}=true" in q_low
                if not perf:
                    return json.dumps({"pressure_regime": p_low, "morphology": m_norm, "division": d_arr})
                if f"strain={v.mut_essential.lower()}" in q_low:
                    return json.dumps({"pressure_regime": p_rise, "morphology": m_inf, "division": d_arr})
                return json.dumps({"pressure_regime": p_rise, "morphology": m_short, "division": d_arr})
            if "evoscm" in sp or "causal belief" in up:
                return json.dumps({"action": "RETAIN", "reason": "ok"})
            if "curiosity" in sp or "experiment" in sp:
                return "TEST"
            return "{}"

    res = run_exp3_seed(
        llm=_WeakWorldCoderLLM(),
        budget=6,
        max_attempts=3,
        anonymize=True,
        seed=42,
        out_dir=str(tmp_path),
    )
    a3 = res["configs"]["A3_neural"]
    a4 = res["configs"]["A4_worldcoder"]
    a4g = res["configs"]["A4_worldcoder_gated"]
    promo = res["promotion_decision"]

    assert a4["exact_scenario_accuracy"] < a3["exact_scenario_accuracy"]
    assert promo["promoted"] is False
    assert a4g["promoted"] is False
    assert a4g["selected_source"] == "A3_neural"
    assert a4g["exact_scenario_accuracy"] == a3["exact_scenario_accuracy"]
    assert a4g["field_accuracy"] == a3["field_accuracy"]
    assert res["paired_delta"]["gated_exact_vs_a3"] == 0.0

    # Verify saved JSON includes promotion_decision and A4_worldcoder_gated
    saved_json = tmp_path / "Exp3_anon_B6_K3_seed42.json"
    loaded = json.loads(saved_json.read_text(encoding="utf-8"))
    assert loaded["promotion_decision"]["promoted"] is False
    assert "A4_worldcoder_gated" in loaded["configs"]

    agg = aggregate_exp3_multiseed([res])
    assert agg["promotion_rate"] == 0.0
    assert agg["summary"]["A4_worldcoder_gated"]["promoted_seeds"] == 0
    assert agg["summary"]["A4_worldcoder_gated"]["total_seeds"] == 1
    assert agg["pairwise"]["A4_gated_vs_A3_exact"] == {"wins": 0, "ties": 1, "losses": 0}
