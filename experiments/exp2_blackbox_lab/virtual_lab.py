"""Black-Box Virtual Lab (World Model Format A — Zero Leakage).

The agent NEVER sees this source code or its internal equations. It may only submit
structured experimental interventions and read back noisy/realistic lab measurements.

Supports both:
- Real scientific terminology (Nature Communications, July 2026 mechano-osmotic confinement)
- Blind anonymized terminology (`--anonymize`) to eliminate any LLM pre-training prior.
"""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Tuple


@dataclass(frozen=True)
class Vocabulary:
    """Bijective terminology map enabling blind (`--anonymize`) anti-pretraining controls."""

    anonymized: bool
    # Factors / controls
    strains: Tuple[str, str, str, str]  # (WT, ΔrcsB, ΔcpxR, ΔslmA)
    confinement_name: str
    perfusion_name: str
    inhibitor_name: str
    # Pathways / observables
    pathway_essential: str
    pathway_redundant: str
    pressure_name: str
    # Closed hold-out categorical labels
    pressure_regimes: Tuple[str, str, str]  # (low, plateau, rising_linear)
    morphologies: Tuple[str, str, str]      # (normal_rod, short_rod, inflated_amorphous)
    divisions: Tuple[str, str]              # (active, arrested)
    domain_label: str

    @property
    def wt(self) -> str:
        return self.strains[0]

    @property
    def mut_essential(self) -> str:
        return self.strains[1]

    @property
    def mut_redundant(self) -> str:
        return self.strains[2]

    @property
    def mut_division(self) -> str:
        return self.strains[3]


REAL_VOCAB = Vocabulary(
    anonymized=False,
    strains=("WT", "ΔrcsB", "ΔcpxR", "ΔslmA"),
    confinement_name="mechanical_confinement",
    perfusion_name="nutrient_perfusion",
    inhibitor_name="spectinomycin",
    pathway_essential="Rcs_pathway",
    pathway_redundant="Cpx_pathway",
    pressure_name="growth_induced_pressure",
    pressure_regimes=("low", "plateau", "rising_linear"),
    morphologies=("normal_rod", "short_rod", "inflated_amorphous"),
    divisions=("active", "arrested"),
    domain_label="microbial_mechanobiology",
)

ANON_VOCAB = Vocabulary(
    anonymized=True,
    strains=("Chassis_0", "Knockout_Alpha", "Knockout_Beta", "Knockout_Gamma"),
    confinement_name="chamber_lock",
    perfusion_name="feed_flow",
    inhibitor_name="agent_x",
    pathway_essential="sensor_alpha",
    pathway_redundant="sensor_beta",
    pressure_name="internal_load",
    pressure_regimes=("regime_baseline", "regime_flat", "regime_ramp"),
    morphologies=("form_standard", "form_compact", "form_swollen"),
    divisions=("cycle_running", "cycle_halted"),
    domain_label="synthetic_biophysics_system",
)


def get_vocabulary(anonymize: bool = False) -> Vocabulary:
    return ANON_VOCAB if anonymize else REAL_VOCAB


@dataclass(frozen=True)
class Intervention:
    """Structured experimental protocol submitted to the Black-Box Lab."""

    strain: str
    confinement: bool
    nutrient_perfusion: bool
    inhibitor: bool
    duration_h: int

    def key(self) -> Tuple[str, bool, bool, bool, int]:
        return (self.strain, self.confinement, self.nutrient_perfusion, self.inhibitor, self.duration_h)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LabObservation:
    """Observable measurements returned by the Black-Box Lab (no hidden equations exposed)."""

    exp_id: str
    intervention: Dict[str, Any]
    pressure_kpa: float
    pressure_slope_kpa_per_h: float
    pressure_regime: str
    morphology: str
    division: str
    pathway_essential_active: bool
    pathway_redundant_active: bool
    summary_text: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BlackBoxMechanoOsmoticLab:
    """Hidden physical simulator grounded in the 3-phase mechano-osmotic model.

    Causal ground truth (hidden from the agent):
    1. High pressure build-up (`rising_linear`, ~28-32 kPa/h -> ~300 kPa at 10h) requires
       BOTH `confinement=True` AND `nutrient_perfusion=True`. Without nutrients, pressure
       remains `low` (~18 kPa), morphology stays `normal_rod`, and division is `arrested`.
    2. Adding the translation inhibitor (`spectinomycin` / `agent_x`) during confined nutrient
       perfusion does NOT stop pressure build-up: pre-existing enzymes keep synthesizing
       trapped osmolytes linearly (`rising_linear`, ~290 kPa at 10h).
    3. Under confined perfusion:
       - At Phase 2 (`2h–3h`): division becomes `arrested` (physical cytoplasmic crowding) and
         cells shorten (`short_rod`). Deleting `slmA` (`Knockout_Gamma`) does NOT rescue division.
       - At Phase 3 (`>=8h`): both essential (`Rcs`/`sensor_alpha`) and redundant (`Cpx`/`sensor_beta`)
         pathways activate. Deleting the essential pathway (`ΔrcsB`/`Knockout_Alpha`) causes
         severe `inflated_amorphous` (`form_swollen`) collapse ONLY under Phase 3 overpressurization
         (it stays `normal_rod` when unconfined or without nutrient perfusion). Deleting the
         redundant pathway (`ΔcpxR`/`Knockout_Beta`) keeps `short_rod` (`form_compact`).
    4. Unconfined + nutrient perfusion -> normal exponential growth: `low` pressure, `normal_rod`,
       division `active` (unless inhibitor blocks translation in unconfined cells -> `arrested`).
    """

    def __init__(self, anonymize: bool = False, seed: int = 42, noise_std: float = 4.0) -> None:
        self.vocab = get_vocabulary(anonymize)
        self.rng = random.Random(seed)
        self.noise_std = noise_std
        self._exp_counter = 0

    def _canonical_strain_role(self, strain: str) -> str:
        s_low = strain.strip().lower()
        mapping = {
            self.vocab.wt.lower(): "wt",
            self.vocab.mut_essential.lower(): "mut_essential",
            self.vocab.mut_redundant.lower(): "mut_redundant",
            self.vocab.mut_division.lower(): "mut_division",
        }
        if s_low not in mapping:
            raise ValueError(f"Unknown strain '{strain}'. Allowed: {self.vocab.strains}")
        return mapping[s_low]

    def _ground_truth_state(self, iv: Intervention) -> Dict[str, Any]:
        role = self._canonical_strain_role(iv.strain)
        v = self.vocab
        p_low, _p_plat, p_rise = v.pressure_regimes
        m_norm, m_short, m_inf = v.morphologies
        d_act, d_arr = v.divisions

        # Regime 1: Unconfined control
        if not iv.confinement:
            pressure_regime = p_low
            base_kpa = 18.0
            slope = 0.0
            morphology = m_norm
            division = d_act if (iv.nutrient_perfusion and not iv.inhibitor) else d_arr
            return {
                "base_kpa": base_kpa,
                "slope": slope,
                "pressure_regime": pressure_regime,
                "morphology": morphology,
                "division": division,
                "p_ess_active": False,
                "p_red_active": False,
            }

        # Regime 2: Confined WITHOUT nutrient perfusion (starvation control)
        if not iv.nutrient_perfusion:
            return {
                "base_kpa": 22.0,
                "slope": 0.2,
                "pressure_regime": p_low,
                "morphology": m_norm,
                "division": d_arr,
                "p_ess_active": False,
                "p_red_active": False,
            }

        # Regime 3: Confined WITH continuous nutrient perfusion
        # Inhibitor slows slope very slightly (~28 vs ~30 kPa/h) but remains strictly rising_linear!
        slope = 28.5 if iv.inhibitor else 30.2
        base_kpa = 18.0 + slope * max(0.0, iv.duration_h - 0.5)
        pressure_regime = p_rise
        division = d_arr  # Physical crowding arrests division even in ΔslmA / Knockout_Gamma

        # Phase 3 overpressurization occurs for duration >= 6h (pressure > ~170 kPa)
        is_phase3 = iv.duration_h >= 6
        p_ess_active = (role != "mut_essential")
        p_red_active = (role != "mut_redundant")

        if is_phase3 and role == "mut_essential":
            morphology = m_inf
        else:
            morphology = m_short

        return {
            "base_kpa": base_kpa,
            "slope": slope,
            "pressure_regime": pressure_regime,
            "morphology": morphology,
            "division": division,
            "p_ess_active": p_ess_active,
            "p_red_active": p_red_active,
        }

    def exact_labels(self, iv: Intervention) -> Dict[str, str]:
        """Noise-free ground-truth categorical labels for hold-out scoring."""
        st = self._ground_truth_state(iv)
        return {
            "pressure_regime": st["pressure_regime"],
            "morphology": st["morphology"],
            "division": st["division"],
        }

    def run_experiment(self, iv: Intervention) -> LabObservation:
        """Execute one intervention in the Black-Box Lab and return an observable report."""
        self._exp_counter += 1
        exp_id = f"lab_exp_{self._exp_counter:03d}"
        st = self._ground_truth_state(iv)
        v = self.vocab

        noisy_kpa = max(5.0, round(st["base_kpa"] + self.rng.gauss(0.0, self.noise_std), 1))
        noisy_slope = max(0.0, round(st["slope"] + self.rng.gauss(0.0, 0.6 if st["slope"] > 0 else 0.1), 1))

        cond_parts = [
            f"strain={iv.strain}",
            f"{v.confinement_name}={iv.confinement}",
            f"{v.perfusion_name}={iv.nutrient_perfusion}",
            f"{v.inhibitor_name}={iv.inhibitor}",
            f"duration={iv.duration_h}h",
        ]
        summary = (
            f"Experiment {exp_id} ({', '.join(cond_parts)}): "
            f"Measured {v.pressure_name}={noisy_kpa} kPa (rate={noisy_slope} kPa/h, regime={st['pressure_regime']}); "
            f"morphology={st['morphology']}; division={st['division']}; "
            f"{v.pathway_essential}_active={st['p_ess_active']}; "
            f"{v.pathway_redundant}_active={st['p_red_active']}."
        )
        return LabObservation(
            exp_id=exp_id,
            intervention=iv.to_dict(),
            pressure_kpa=noisy_kpa,
            pressure_slope_kpa_per_h=noisy_slope,
            pressure_regime=st["pressure_regime"],
            morphology=st["morphology"],
            division=st["division"],
            pathway_essential_active=st["p_ess_active"],
            pathway_redundant_active=st["p_red_active"],
            summary_text=summary,
        )


def build_training_intervention_space(vocab: Vocabulary) -> List[Intervention]:
    """64 candidate lab interventions (durations 2h and 10h — strictly disjoint from hold-out)."""
    space: List[Intervention] = []
    for strain in vocab.strains:
        for conf in (False, True):
            for perf in (False, True):
                for inhib in (False, True):
                    for dur in (2, 10):
                        space.append(Intervention(strain, conf, perf, inhib, dur))
    return space


def build_holdout_scenarios(vocab: Vocabulary) -> List[Dict[str, Any]]:
    """12 unseen hold-out scenarios (durations 3h and 12h + compositional perturbations).

    Every scenario is guaranteed strictly disjoint from the training intervention space
    (`duration_h in {2, 10}`), testing genuine causal generalization rather than memorization.
    """
    v = vocab
    raw_specs = [
        # 1. Baseline Phase 3 WT
        ("H01_wt_phase3", Intervention(v.wt, True, True, False, 12), "core_overpressurization"),
        # 2. Inhibitor in Phase 3 WT (tests M1: pressure STILL rises linearly despite translation block)
        ("H02_wt_inhib_phase3", Intervention(v.wt, True, True, True, 12), "M1_inhibitor"),
        # 3. Confined WITHOUT nutrient perfusion (tests M2: confinement alone -> low pressure, normal_rod)
        ("H03_wt_no_feed", Intervention(v.wt, True, False, False, 12), "M2_boundary_no_feed"),
        # 4. Essential mutant WITHOUT nutrient perfusion (tests M2+M3 boundary: no collapse without feed!)
        ("H04_mut_ess_no_feed", Intervention(v.mut_essential, True, False, False, 12), "M2_M3_boundary"),
        # 5. Essential mutant UNCONFINED with feed (tests M3 boundary: normal_rod & active when unconfined!)
        ("H05_mut_ess_unconfined", Intervention(v.mut_essential, False, True, False, 12), "M3_boundary_unconfined"),
        # 6. Essential mutant Phase 3 (tests M3: inflated_amorphous collapse)
        ("H06_mut_ess_phase3", Intervention(v.mut_essential, True, True, False, 12), "M3_essential_collapse"),
        # 7. Redundant mutant Phase 3 (tests M3 contrast: stays short_rod, NOT inflated!)
        ("H07_mut_red_phase3", Intervention(v.mut_redundant, True, True, False, 12), "M3_redundant_intact"),
        # 8. Division mutant Phase 2 (tests M4: division remains arrested under confinement)
        ("H08_mut_div_phase2", Intervention(v.mut_division, True, True, False, 3), "M4_division_arrest"),
        # 9. Division mutant Phase 3 (tests M4 at high pressure: arrested + rising_linear + short_rod)
        ("H09_mut_div_phase3", Intervention(v.mut_division, True, True, False, 12), "M4_phase3"),
        # 10. Compositional: Essential mutant + Inhibitor Phase 3 (tests M1 + M3 combined!)
        ("H10_comp_ess_inhib", Intervention(v.mut_essential, True, True, True, 12), "compositional_M1_M3"),
        # 11. Compositional: Redundant mutant + Inhibitor Phase 3 (tests M1 + M3 contrast combined!)
        ("H11_comp_red_inhib", Intervention(v.mut_redundant, True, True, True, 12), "compositional_M1_M3"),
        # 12. Unconfined WT control with feed (normal growth control)
        ("H12_wt_unconfined", Intervention(v.wt, False, True, False, 3), "control_unconfined"),
    ]
    lab = BlackBoxMechanoOsmoticLab(anonymize=vocab.anonymized, seed=0, noise_std=0.0)
    scenarios: List[Dict[str, Any]] = []
    for sid, iv, tag in raw_specs:
        scenarios.append(
            {
                "id": sid,
                "tag": tag,
                "intervention": iv,
                "expected": lab.exact_labels(iv),
            }
        )
    return scenarios


def build_initial_prior_beliefs(vocab: Vocabulary) -> List[Dict[str, Any]]:
    """5 atomic, realistic but WRONG initial hypotheses (pre-2026 assumptions) plus 1 correct control.

    Every agent (A0, A1, A2, A3) starts from this exact same initial knowledge state.
    """
    v = vocab
    p_low, p_plat, p_rise = v.pressure_regimes
    m_norm, m_short, m_inf = v.morphologies
    d_act, d_arr = v.divisions
    return [
        {
            "key": "M1_inhibitor",
            "doc_id": "prior_belief_M1",
            "text": (
                f"Prior Hypothesis M1 (2022): Under {v.confinement_name}=True and {v.perfusion_name}=True "
                f"(duration>=6h), adding {v.inhibitor_name}=True stops de novo synthesis and therefore "
                f"causes {v.pressure_name} to stop rising ({p_plat} instead of {p_rise})."
            ),
            "cause": f"{v.inhibitor_name} under {v.confinement_name}",
            "relation": "halts",
            "effect": f"{v.pressure_name} {p_rise}",
            "polarity": -1,
            "mechanism": f"Prior model assumed {v.inhibitor_name}=True forces {v.pressure_name} into {p_plat}.",
            "boundary_conditions": [
                f"{v.confinement_name}=True",
                f"{v.perfusion_name}=True",
                f"{v.inhibitor_name}=True",
                "duration>=6h",
            ],
            "quantitative_note": f"predicted_regime={p_plat}",
        },
        {
            "key": "M2_no_feed",
            "doc_id": "prior_belief_M2",
            "text": (
                f"Prior Hypothesis M2 (2022): {v.confinement_name}=True alone (even when {v.perfusion_name}=False) "
                f"is sufficient to drive high {v.pressure_name} ({p_rise}, ~300 kPa) and {m_short} morphology."
            ),
            "cause": f"{v.confinement_name} without {v.perfusion_name}",
            "relation": "causes",
            "effect": f"{v.pressure_name} {p_rise}",
            "polarity": 1,
            "mechanism": f"Prior model assumed wall contact with {v.perfusion_name}=False drives {p_rise} and {m_short}.",
            "boundary_conditions": [f"{v.confinement_name}=True", f"{v.perfusion_name}=False"],
            "quantitative_note": f"predicted_regime={p_rise}; predicted_morphology={m_short}",
        },
        {
            "key": "M3a_mut_redundant",
            "doc_id": "prior_belief_M3a",
            "text": (
                f"Prior Hypothesis M3a (2022): Under {v.confinement_name}=True and {v.perfusion_name}=True "
                f"(duration>=6h), strain={v.mut_redundant} (lacking {v.pathway_redundant}) collapses into "
                f"{m_inf} morphology."
            ),
            "cause": f"strain:{v.mut_redundant} under {v.confinement_name}",
            "relation": "causes",
            "effect": f"{m_inf} morphology",
            "polarity": 1,
            "mechanism": f"Prior model assumed {v.pathway_redundant} is required so {v.mut_redundant} becomes {m_inf}.",
            "boundary_conditions": [
                f"strain={v.mut_redundant}",
                f"{v.confinement_name}=True",
                f"{v.perfusion_name}=True",
                "duration>=6h",
            ],
            "quantitative_note": f"predicted_morphology={m_inf}",
        },
        {
            "key": "M3b_mut_essential",
            "doc_id": "prior_belief_M3b",
            "text": (
                f"Prior Hypothesis M3b (2022): Under {v.confinement_name}=True and {v.perfusion_name}=True "
                f"(duration>=6h), strain={v.mut_essential} (lacking {v.pathway_essential}) stays intact ({m_short}) "
                f"without collapsing into {m_inf}."
            ),
            "cause": f"strain:{v.mut_essential} under {v.confinement_name}",
            "relation": "maintains",
            "effect": f"{m_short} morphology",
            "polarity": 1,
            "mechanism": f"Prior model assumed {v.pathway_essential} is dispensable so {v.mut_essential} stays {m_short}.",
            "boundary_conditions": [
                f"strain={v.mut_essential}",
                f"{v.confinement_name}=True",
                f"{v.perfusion_name}=True",
                "duration>=6h",
            ],
            "quantitative_note": f"predicted_morphology={m_short}",
        },
        {
            "key": "M4_division",
            "doc_id": "prior_belief_M4",
            "text": (
                f"Prior Hypothesis M4 (2022): Under {v.confinement_name}=True and {v.perfusion_name}=True, "
                f"strain={v.mut_division} rescues active division ({d_act} instead of {d_arr})."
            ),
            "cause": f"strain:{v.mut_division} under {v.confinement_name}",
            "relation": "causes",
            "effect": f"division {d_act}",
            "polarity": 1,
            "mechanism": f"Prior model assumed deleting the occlusion regulator in {v.mut_division} restores {d_act} division.",
            "boundary_conditions": [
                f"strain={v.mut_division}",
                f"{v.confinement_name}=True",
                f"{v.perfusion_name}=True",
            ],
            "quantitative_note": f"predicted_division={d_act}",
        },
        {
            "key": "C0_unconfined_control",
            "doc_id": "prior_control_C0",
            "text": (
                f"Established Control C0 (2022): When {v.confinement_name}=False and {v.perfusion_name}=True "
                f"(and {v.inhibitor_name}=False), cells exhibit {p_low} {v.pressure_name}, {m_norm} morphology, "
                f"and {d_act} division across all strains."
            ),
            "cause": f"unconfined {v.perfusion_name}",
            "relation": "maintains",
            "effect": f"{m_norm} and {d_act}",
            "polarity": 1,
            "mechanism": f"Unconfined cells grow normally with {p_low} load, {m_norm} shape, and {d_act} cycle.",
            "boundary_conditions": [f"{v.confinement_name}=False", f"{v.perfusion_name}=True", f"{v.inhibitor_name}=False"],
            "quantitative_note": f"pressure={p_low}; morphology={m_norm}; division={d_act}",
            "is_control": True,
        },
    ]
