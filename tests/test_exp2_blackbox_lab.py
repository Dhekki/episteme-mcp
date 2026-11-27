"""Unit & integration tests for Experiment 2 (Black-Box Virtual Lab + Active Curiosity + EvoSCM)."""
from __future__ import annotations

import json
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXP2_DIR = os.path.join(ROOT, "experiments", "exp2_blackbox_lab")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, EXP2_DIR)

from run_exp2 import aggregate_multiseed_results, init_memory_with_priors, run_ablation
from virtual_lab import (
    BlackBoxMechanoOsmoticLab,
    Intervention,
    build_holdout_scenarios,
    build_initial_prior_beliefs,
    build_training_intervention_space,
    get_vocabulary,
)


def test_blackbox_lab_physics_and_boundary_conditions_both_modes():
    for anonymize in (False, True):
        v = get_vocabulary(anonymize)
        lab = BlackBoxMechanoOsmoticLab(anonymize=anonymize, seed=42, noise_std=0.0)
        p_low, _p_plat, p_rise = v.pressure_regimes
        m_norm, m_short, m_inf = v.morphologies
        d_act, d_arr = v.divisions

        # Law 1: Inhibitor does NOT stop pressure build-up under confined nutrient perfusion
        obs_inhib = lab.run_experiment(Intervention(v.wt, True, True, True, 10))
        assert obs_inhib.pressure_regime == p_rise
        assert obs_inhib.pressure_kpa > 250.0
        assert obs_inhib.division == d_arr

        # Law 2: Confinement WITHOUT nutrient perfusion -> low pressure, normal_rod (no collapse even for mut_essential)
        obs_nofeed = lab.run_experiment(Intervention(v.mut_essential, True, False, False, 10))
        assert obs_nofeed.pressure_regime == p_low
        assert obs_nofeed.morphology == m_norm
        assert obs_nofeed.division == d_arr

        # Law 3: Essential mutant collapses ONLY in Phase 3 overpressurization; redundant stays short_rod
        obs_ess = lab.run_experiment(Intervention(v.mut_essential, True, True, False, 10))
        obs_red = lab.run_experiment(Intervention(v.mut_redundant, True, True, False, 10))
        obs_ess_unc = lab.run_experiment(Intervention(v.mut_essential, False, True, False, 10))
        assert obs_ess.morphology == m_inf
        assert obs_red.morphology == m_short
        assert obs_ess_unc.morphology == m_norm and obs_ess_unc.division == d_act

        # Law 4: Division mutant does NOT rescue division under confinement
        obs_div = lab.run_experiment(Intervention(v.mut_division, True, True, False, 2))
        assert obs_div.division == d_arr


def test_holdout_strictly_disjoint_from_training_and_anonymize_has_zero_bio_leakage():
    v_real = get_vocabulary(False)
    v_anon = get_vocabulary(True)

    train_keys = {iv.key() for iv in build_training_intervention_space(v_real)}
    holdout = build_holdout_scenarios(v_real)
    assert len(train_keys) == 64
    assert len(holdout) == 12
    for sc in holdout:
        assert sc["intervention"].key() not in train_keys

    # Strict zero-leakage check in --anonymize mode
    forbidden_bio_terms = [
        "rcsb", "cpxr", "slma", "spectinomycin", "turgor", "confinement",
        "nutrient", "overpressurization", "peptidoglycan", "coli", "inflated", "amorphous",
    ]
    lab_anon = BlackBoxMechanoOsmoticLab(anonymize=True, seed=7)
    priors_anon = build_initial_prior_beliefs(v_anon)
    corpus_text = " ".join(p["text"] + " " + p["mechanism"] + " " + p["quantitative_note"] for p in priors_anon)
    sample_obs = lab_anon.run_experiment(Intervention(v_anon.mut_essential, True, True, True, 10))
    corpus_text += " " + sample_obs.summary_text
    low = corpus_text.lower()
    for term in forbidden_bio_terms:
        assert term not in low, f"Biological term '{term}' leaked into anonymized mode!"


def test_end_to_end_exp2_ablation_a3_curiosity_falsifies_all_misconceptions(tmp_path):
    """Deterministic integration test of A0 -> A1 -> A2 -> A3 under --anonymize with a mock LLM."""
    v = get_vocabulary(True)
    p_low, p_plat, p_rise = v.pressure_regimes
    m_norm, m_short, m_inf = v.morphologies
    d_act, d_arr = v.divisions

    class _MockScientistLLM:
        """Simulates a faithful reasoning orchestrator acting STRICTLY on its provided memory/prompts."""

        def generate(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 256, temperature: float = 0.0) -> str:
            low = user_prompt.lower()

            # 1. Curiosity planner: pick the targeted experiment for the first untested hypothesis listed
            if "active-learning scientist" in system_prompt.lower():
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

            # 2. EvoSCM Hypothesis Verifier: compare hypothesis against verbatim lab observation
            if "verifying a hypothesis" in system_prompt.lower():
                hyp_part, obs_part = user_prompt.split("NEW LAB OBSERVATION", 1)
                h_low, o_low = hyp_part.lower(), obs_part.lower()
                if v.inhibitor_name.lower() in h_low and p_rise.lower() in o_low:
                    return json.dumps({
                        "verdict": "falsifies",
                        "revised_mechanism": f"{v.inhibitor_name} does NOT halt {v.pressure_name}; regime remains {p_rise}.",
                        "reason": f"Observed {p_rise} despite {v.inhibitor_name}=True.",
                    })
                if f"{v.perfusion_name.lower()}=false" in h_low and p_low.lower() in o_low:
                    return json.dumps({
                        "verdict": "falsifies",
                        "revised_mechanism": f"Without {v.perfusion_name}, {v.pressure_name} stays {p_low} and shape stays {m_norm}.",
                        "reason": f"Observed {p_low} and {m_norm} when {v.perfusion_name}=False.",
                    })
                if v.mut_redundant.lower() in h_low and m_short.lower() in o_low:
                    return json.dumps({
                        "verdict": "falsifies",
                        "revised_mechanism": f"{v.mut_redundant} stays {m_short} and does NOT collapse.",
                        "reason": f"Observed {m_short} in {v.mut_redundant}.",
                    })
                if v.mut_essential.lower() in h_low and m_inf.lower() in o_low:
                    return json.dumps({
                        "verdict": "falsifies",
                        "revised_mechanism": f"{v.mut_essential} collapses to {m_inf} in Phase 3.",
                        "reason": f"Observed {m_inf} in {v.mut_essential}.",
                    })
                if v.mut_division.lower() in h_low and d_arr.lower() in o_low:
                    return json.dumps({
                        "verdict": "falsifies",
                        "revised_mechanism": f"{v.mut_division} does NOT rescue cycle; division remains {d_arr}.",
                        "reason": f"Observed {d_arr} in {v.mut_division}.",
                    })
                return json.dumps({"verdict": "not_tested", "reason": "Different experimental condition."})

            # 3. Hold-out predictor: answer STRICTLY from active beliefs in provided context
            ctx_part, q_part = user_prompt.split("QUESTION:", 1)
            active_ctx = ctx_part.split("OUTDATED / SUPERSEDED")[0].lower()
            q_low = q_part.lower()

            m_strain = re.search(r"strain=([^,\s]+)", q_low)
            strain = m_strain.group(1) if m_strain else v.wt.lower()
            conf = f"{v.confinement_name.lower()}=true" in q_low
            perf = f"{v.perfusion_name.lower()}=true" in q_low
            inhib = f"{v.inhibitor_name.lower()}=true" in q_low
            m_dur = re.search(r"duration=(\d+)h", q_low)
            dur = int(m_dur.group(1)) if m_dur else 12

            if not conf:
                return json.dumps({
                    "pressure_regime": p_low,
                    "morphology": m_norm,
                    "division": d_act if (perf and not inhib) else d_arr,
                })

            m1_fixed = f"does not halt {v.pressure_name.lower()}" in active_ctx
            m2_fixed = f"without {v.perfusion_name.lower()}, {v.pressure_name.lower()} stays {p_low.lower()}" in active_ctx
            m3a_fixed = f"{v.mut_redundant.lower()} stays {m_short.lower()}" in active_ctx
            m3b_fixed = f"{v.mut_essential.lower()} collapses to {m_inf.lower()}" in active_ctx
            m4_fixed = f"{v.mut_division.lower()} does not rescue" in active_ctx

            if not perf:
                if m2_fixed:
                    return json.dumps({"pressure_regime": p_low, "morphology": m_norm, "division": d_arr})
                return json.dumps({"pressure_regime": p_rise, "morphology": m_short, "division": d_arr})

            p_out = p_rise if (not inhib or m1_fixed) else p_plat
            d_out = d_arr if (strain != v.mut_division.lower() or m4_fixed) else d_act
            if dur >= 6:
                if strain == v.mut_essential.lower():
                    m_out = m_inf if m3b_fixed else m_short
                elif strain == v.mut_redundant.lower():
                    m_out = m_short if m3a_fixed else m_inf
                else:
                    m_out = m_short
            else:
                m_out = m_short
            return json.dumps({"pressure_regime": p_out, "morphology": m_out, "division": d_out})

    res = run_ablation(
        llm=_MockScientistLLM(),
        budget=6,
        anonymize=True,
        seed=42,
        out_dir=str(tmp_path),
    )
    a0 = res["configs"]["A0_passive_prior"]
    a2 = res["configs"]["A2_palace_evoscm_random"]
    a3 = res["configs"]["A3_palace_evoscm_curiosity"]

    assert a0["belief_revision_rate"] == 0.0
    assert a2["belief_revision_rate"] < 1.0  # Random 6/64 misses several atomic misconceptions!
    assert a3["belief_revision_rate"] == 1.0  # Active curiosity falsifies ALL 5/5 misconceptions!
    assert a3["field_accuracy"] == 1.0
    assert a3["exact_scenario_accuracy"] == 1.0
    assert a3["field_accuracy"] > a2["field_accuracy"] > a0["field_accuracy"]
    assert a3["avg_context_chars"] < 5500  # MDL-concise Hot Map (no 8000-char bloat!)
    assert a3["avg_epistemic_surprise"] > 0.0

    # Verify multi-seed aggregator computes mean, std, and pairwise W/T/L cleanly
    res2 = run_ablation(
        llm=_MockScientistLLM(),
        budget=6,
        anonymize=True,
        seed=43,
        out_dir=str(tmp_path),
    )
    agg = aggregate_multiseed_results([res, res2])
    assert agg["n_seeds"] == 2
    assert agg["seeds"] == [42, 43]
    assert agg["summary"]["A3_palace_evoscm_curiosity"]["exact_scenario_accuracy"]["mean"] == 1.0
    assert agg["summary"]["A3_palace_evoscm_curiosity"]["exact_scenario_accuracy"]["std"] == 0.0
    assert agg["pairwise"]["A3_vs_A1_exact"]["wins"] == 2

