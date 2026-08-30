"""Create and resume preregistered H-MARS research campaigns.

This module is intentionally conservative.  A treatment is only executed when
the production code exposes the required control.  Unsupported ablations are
reported as such; they are never approximated by post-hoc filtering or by
renaming the output of another treatment.

Typical use::

    python scripts/research/run_campaign.py create \
      --campaign-root output/thesis/experiment_evidence/ch3_validation_v1 \
      --phase validation

    python scripts/research/run_campaign.py resume \
      --campaign-root output/thesis/experiment_evidence/ch3_validation_v1

Every attempt receives an isolated ``HMARS_OUTPUT_ROOT`` and is recorded by
``ResearchCampaign``.  A failed or interrupted attempt is preserved and a
subsequent ``resume`` creates a new attempt directory.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Protocol, Sequence

# Allow ``python scripts/research/run_campaign.py ...`` from the repository
# root without requiring an editable install or a hand-written PYTHONPATH.
_REPO_ROOT = Path(__file__).resolve().parents[2]
for _import_root in (_REPO_ROOT, _REPO_ROOT / "src"):
    if str(_import_root) not in sys.path:
        sys.path.insert(0, str(_import_root))

from hmars.algorithms.battery_model import BatteryModel
from hmars.algorithms.charging_physics import PHYSICAL_CHARGING_POLICY
from hmars.algorithms.charging_service import ChargingAnalysisConfig
from hmars.algorithms.game_scoring import GameScoringConfig
from hmars.core.config import load_yaml_file
from hmars.core.enums import AgentRole
from hmars.core.models import SchedulePlan
from hmars.core.plan_fingerprints import (
    PLAN_FINGERPRINT_SCHEMA_VERSION,
    build_execution_fingerprint,
    plan_fingerprint_layers,
)
from hmars.data.loaders import load_warehouse_state
from hmars.monitoring.research_campaign import (
    CampaignIntegrityError,
    ResearchCampaign,
    hash_file,
    hash_json,
    sanitize_for_persistence,
)
from hmars.monitoring.research_llm_evidence import (
    validate_research_llm_evidence,
)
from hmars.monitoring.research_runtime import (
    ResearchRuntimeDependencyError,
    project_venv_executable,
    require_ortools_runtime,
)
from hmars.orchestration.experiment_treatment import ExperimentTreatment
from hmars.rag.serialization import to_jsonable
from hmars.simulation import SimulationConfig, SimulationService
from hmars.simulation.serialization import save_simulation_report, save_simulation_result
from scripts.research.dataset_factory import (
    DEFAULT_SCALES,
    GENERATOR_VERSION,
    PROFILE_IDS,
    SYNTHETIC_DATA_ORIGIN,
    TERMINAL_PARKING_POLICY,
    TERMINAL_PARKING_SEMANTICS_VERSION,
    TOPOLOGY_IDS,
    GeneratedScenario,
    ScenarioRequest,
    ScenarioScale,
    generate_dataset_matrix,
    validate_research_dataset,
)


CAMPAIGN_SCHEMA_VERSION = "2.4"
ENERGY_EVIDENCE_SCHEMA_VERSION = "physical_energy_evidence_v1"
REPLANNING_BASELINE_STORAGE_CONTRACT = "campaign_cas_v1"
REPLANNING_BASELINE_PACKAGE_SCHEMA = "replanning_baseline_package_v1"
REPLANNING_BASELINE_NAMESPACE = "replanning_baseline"
SUPPORTED_PHASES = (
    "development",
    "validation",
    "final_test",
    "ablation",
    "llm_pilot",
    "llm_matrix",
)
LLM_RUN_MODES = ("mock", "fast_real", "full_real")
MECHANISM_STRESS_PROFILES = (
    "deadline_pressure",
    "energy_pressure",
    "congestion_pressure",
    "mixed_risk",
)
ABLATION_COMPONENTS = (
    *(role.value for role in AgentRole),
    "optimization_advisor",
    "parameter_validator",
)
PREREGISTERED_ROLE_ABLATIONS = (
    AgentRole.DISPATCHER.value,
    AgentRole.ORDER_PRIORITY.value,
    AgentRole.ROBOT_RESOURCE.value,
    AgentRole.TRAFFIC_SAFETY.value,
    AgentRole.CHARGING_RESOURCE.value,
    AgentRole.RULE_RAG.value,
)
ALGORITHM_STRATEGIES = {
    "A0": "nearest_greedy",
    "A1": "auction_based",
    "A2": "ortools_cp_sat",
    "A3": "game_balanced",
    "A4": "deadline_aware",
    "A5": "energy_reserve",
    "A6": "minmax_load",
    "A7": "local_search_repair",
}
COLLABORATION_TREATMENTS = tuple(f"M{index}" for index in range(5))
DEBATE_TREATMENTS = tuple(f"G{index}" for index in range(6))
DEBATE_EXECUTION_TREATMENTS = tuple(f"G{index}" for index in range(5))
REPLAN_TREATMENTS = tuple(f"D{index}" for index in range(6))
KNOWN_TREATMENTS = (
    *ALGORITHM_STRATEGIES,
    *COLLABORATION_TREATMENTS,
    *DEBATE_TREATMENTS,
    *REPLAN_TREATMENTS,
)
DEFAULT_STATIC_EVENT_REGIME = "none"
DEFAULT_DYNAMIC_EVENT_REGIME = "standard_dynamic"
FORMAL_PHASES = {
    "validation",
    "final_test",
    "ablation",
    "llm_pilot",
    "llm_matrix",
}


def build_expected_energy_contract() -> dict[str, Any]:
    """Return the preregistered planning/execution energy baseline.

    The planning estimator and the execution meter intentionally have
    different scopes.  Persisting both contracts prevents a campaign from
    silently treating planning estimates as observed execution energy, while
    the physical charger rate remains bound to each generated dataset.
    """

    config_path = _REPO_ROOT / "configs" / "algorithm_config.yaml"
    algorithm = load_yaml_file(config_path)
    raw_energy = algorithm.get("energy_charging", {})
    raw_energy = dict(raw_energy) if isinstance(raw_energy, Mapping) else {}
    allowed = ChargingAnalysisConfig.__dataclass_fields__
    charging = ChargingAnalysisConfig(
        **{key: value for key, value in raw_energy.items() if key in allowed}
    )
    battery = BatteryModel(
        base_rate=charging.base_consumption_rate,
        payload_rate=charging.payload_consumption_rate,
        turn_rate=charging.turn_consumption_rate,
        congestion_rate=charging.congestion_consumption_rate,
        low_battery_threshold=charging.low_battery_threshold,
        safe_battery_threshold=charging.safe_battery_threshold,
        reserve_battery=charging.reserve_battery,
    )
    raw_simulation = algorithm.get("simulation", {})
    raw_simulation = (
        dict(raw_simulation)
        if isinstance(raw_simulation, Mapping)
        else {}
    )
    simulation = SimulationConfig(
        battery_consumption_per_step=float(
            raw_simulation.get("battery_consumption_per_step", 0.2)
        ),
        idle_battery_consumption_per_step=float(
            raw_simulation.get("idle_battery_consumption_per_step", 0.0)
        ),
    )
    payload: dict[str, Any] = {
        "schema_version": ENERGY_EVIDENCE_SCHEMA_VERSION,
        "physical_charging_policy": PHYSICAL_CHARGING_POLICY,
        "charger_rate_source": "dataset_physical_charger_registry",
        "algorithm_config_path": "configs/algorithm_config.yaml",
        "algorithm_config_sha256": hash_file(config_path),
        "planning_baseline": battery.planning_model_provenance(),
        "charging_scheduler_baseline": asdict(charging),
        "execution_baseline": {
            "model_id": "hmars.simulation_energy.runtime_edge_meter.v1",
            "scope": "simulation_execution",
            "parameters": {
                "movement_energy_rate_per_edge": float(
                    simulation.battery_consumption_per_step
                ),
                "idle_energy_rate_per_step": float(
                    simulation.idle_battery_consumption_per_step
                ),
            },
            "charger_rate_source": "registered_physical_charger_rate",
        },
    }
    payload["contract_hash"] = hash_json(payload)
    return payload

EVIDENCE_ALIASES = {
    "G5": {
        "source_analysis_treatment_id": "M4",
        "source_family": "collaboration",
        "target_family": "debate",
        "reason": (
            "M4 and G5 are the same complete multi-agent treatment. G5 reuses "
            "the hash-valid M4 execution from the identical scenario block."
        ),
    }
}

PREREGISTERED_COMPARISONS: tuple[dict[str, Any], ...] = (
    {
        "comparison_id": "H3_collaboration_M0_vs_M4",
        "statistical_family": "chapter3_collaboration_primary",
        "analysis_family": "collaboration",
        "left": "M0",
        "right": "M4",
        "outcomes": (
            "canonical_score",
            "completion_rate",
            "execution_total_lateness",
            "execution_unassigned_tasks",
        ),
    },
    {
        "comparison_id": "H3_execution_M2_vs_M4",
        "statistical_family": "chapter3_collaboration_primary",
        "analysis_family": "collaboration",
        "left": "M2",
        "right": "M4",
        "outcomes": (
            "canonical_score",
            "completion_rate",
            "execution_total_lateness",
            "execution_unassigned_tasks",
        ),
    },
    {
        "comparison_id": "H4_debate_G0_vs_G5",
        "statistical_family": "chapter4_debate_primary",
        "analysis_family": "debate",
        "left": "G0",
        "right": "G5",
        "outcomes": (
            "canonical_score",
            "completion_rate",
            "execution_total_lateness",
        ),
    },
    {
        "comparison_id": "H4_replan_D1_vs_D5",
        "statistical_family": "chapter4_replanning_primary",
        "analysis_family": "replanning",
        "left": "D1",
        "right": "D5",
        "outcomes": (
            "execution_replan_applied_success_rate",
            "execution_replan_time_seconds",
            "execution_total_lateness",
            "execution_unassigned_tasks",
        ),
    },
    {
        "comparison_id": "H4_replan_D2_vs_D5",
        "statistical_family": "chapter4_replanning_secondary",
        "analysis_family": "replanning",
        "left": "D2",
        "right": "D5",
        "outcomes": (
            "execution_replan_applied_success_rate",
            "execution_replan_time_seconds",
            "execution_total_lateness",
            "execution_unassigned_tasks",
        ),
    },
)

NONINFERIORITY_RULES: tuple[dict[str, Any], ...] = tuple(
    {
        "comparison_id": comparison_id,
        "statistical_family": statistical_family,
        "analysis_family": analysis_family,
        "left": left,
        "right": right,
        "metric": metric,
        "direction": "right_minus_left",
        "margin": 0.0,
        "confidence": 0.95,
        "decision_rule": (
            "noninferior only when the one-sided 95% upper confidence bound "
            "for paired event-count difference is <= 0; p>0.05 is not evidence"
        ),
    }
    for (
        comparison_id,
        statistical_family,
        analysis_family,
        left,
        right,
    ) in (
        (
            "H3_safety_M0_vs_M4",
            "chapter3_safety_noninferiority",
            "collaboration",
            "M0",
            "M4",
        ),
        (
            "H4_safety_G0_vs_G5",
            "chapter4_debate_safety_noninferiority",
            "debate",
            "G0",
            "G5",
        ),
        (
            "H4_safety_D1_vs_D5",
            "chapter4_replanning_safety_noninferiority",
            "replanning",
            "D1",
            "D5",
        ),
    )
    for metric in (
        "runtime_collision_events",
        "edge_swap_events",
        "energy_failure_count",
    )
)


class UnsupportedTreatmentError(RuntimeError):
    """Raised instead of silently substituting a different treatment."""


class TreatmentIntegrityError(RuntimeError):
    """Raised when the observed execution does not match its preregistration."""


@dataclass(frozen=True)
class TreatmentCapability:
    """Declared production support for one experiment treatment."""

    treatment_id: str
    family: str
    supported: bool
    production_control: str | None
    reason: str | None = None
    historical_only: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PhasePreset:
    """Small defaults; callers may explicitly enlarge the registered matrix."""

    topologies: tuple[str, ...]
    profiles: tuple[str, ...]
    scales: tuple[str, ...]
    seeds: tuple[int, ...]
    treatments: tuple[str, ...]
    run_modes: tuple[str, ...]
    repeats: int


PHASE_PRESETS: dict[str, PhasePreset] = {
    "development": PhasePreset(
        topologies=("parallel_standard",),
        profiles=("balanced",),
        scales=("medium",),
        seeds=(11, 23),
        treatments=(
            "A0",
            "A2",
            "A3",
            "M0",
            "M4",
            *DEBATE_EXECUTION_TREATMENTS,
            "G5",
            "D0",
            "D1",
            "D4",
            "D5",
        ),
        run_modes=("mock",),
        repeats=1,
    ),
    "validation": PhasePreset(
        topologies=TOPOLOGY_IDS,
        profiles=PROFILE_IDS,
        scales=tuple(DEFAULT_SCALES),
        seeds=(37,),
        treatments=(
            *ALGORITHM_STRATEGIES,
            *COLLABORATION_TREATMENTS,
            *DEBATE_EXECUTION_TREATMENTS,
            "G5",
            "D0",
            "D1",
            "D2",
            "D4",
            "D5",
        ),
        run_modes=("mock",),
        repeats=1,
    ),
    "final_test": PhasePreset(
        topologies=TOPOLOGY_IDS,
        profiles=PROFILE_IDS,
        scales=tuple(DEFAULT_SCALES),
        seeds=(41, 53, 67),
        treatments=(
            *ALGORITHM_STRATEGIES,
            *COLLABORATION_TREATMENTS,
            *DEBATE_EXECUTION_TREATMENTS,
            "G5",
            "D0",
            "D1",
            "D2",
            "D4",
            "D5",
        ),
        run_modes=("mock",),
        repeats=1,
    ),
    "ablation": PhasePreset(
        topologies=TOPOLOGY_IDS,
        profiles=PROFILE_IDS,
        scales=("medium",),
        seeds=(37,),
        treatments=(
            "M4",
            *(f"M4@{role}" for role in PREREGISTERED_ROLE_ABLATIONS),
            "M4@optimization_advisor",
            "M4@parameter_validator",
        ),
        run_modes=("mock",),
        repeats=1,
    ),
    "llm_pilot": PhasePreset(
        topologies=("parallel_standard", "asymmetric_bottleneck"),
        profiles=("balanced", "mixed_risk"),
        scales=("medium",),
        seeds=(23,),
        treatments=("M4", "G5"),
        run_modes=("fast_real",),
        repeats=1,
    ),
    "llm_matrix": PhasePreset(
        topologies=TOPOLOGY_IDS,
        profiles=PROFILE_IDS,
        scales=("medium",),
        seeds=(41,),
        treatments=("M4", "G5"),
        run_modes=("mock", "fast_real", "full_real"),
        repeats=3,
    ),
}


def treatment_capability(
    treatment_id: str,
    *,
    ablated_roles: Sequence[str] = (),
) -> TreatmentCapability:
    """Return the real production capability for a treatment.

    Debate treatments are executed by the production
    ``A2ADebateCoordinator`` treatment interface. D3 denotes the historical
    unsafe local replan implementation and must never be regenerated by the
    corrected code.
    """

    base = treatment_id.upper()
    if base in ALGORITHM_STRATEGIES:
        return TreatmentCapability(
            base,
            "algorithm",
            True,
            f"ToolChainRunner.optimization_profile.strategies=[{ALGORITHM_STRATEGIES[base]}]",
        )
    if base in COLLABORATION_TREATMENTS:
        if base == "M0":
            return TreatmentCapability(
                base,
                "collaboration",
                True,
                "ToolChainRunner with all preregistered candidates and no Agent graph",
            )
        if base == "M1" and not _strict_role_ablation_available():
            return TreatmentCapability(
                base,
                "collaboration",
                False,
                None,
                "M1 requires end-to-end single-Dispatcher isolation across Debate, Judge, and Optimization.",
            )
        if ablated_roles and not _strict_role_ablation_available():
            return TreatmentCapability(
                base,
                "collaboration",
                False,
                None,
                "Strict role ablation is not exposed across Agent, Debate, Judge, and Optimization.",
            )
        return TreatmentCapability(
            base,
            "collaboration",
            _experiment_treatment_available(),
            "HMARSLangGraphRunner.experiment_treatment",
            None if _experiment_treatment_available() else "ExperimentTreatment is not wired into GraphRunner.",
        )
    if base in DEBATE_TREATMENTS:
        return TreatmentCapability(
            base,
            "debate",
            _experiment_treatment_available(),
            f"ExperimentTreatment(M4, debate_treatment_id='{base}')",
            (
                None
                if _experiment_treatment_available()
                else "Debate treatment cannot receive a frozen M4 treatment."
            ),
        )
    if base in REPLAN_TREATMENTS:
        controls = {
            "D0": "SimulationConfig(enable_event_injection=False, enable_replanning=False)",
            "D1": "SimulationConfig(enable_event_injection=True, enable_replanning=False)",
            "D2": "SimulationConfig(replan_policy='global')",
            "D4": "SimulationConfig(replan_policy='local_safe', enable_global_fallback=False)",
            "D5": "SimulationConfig(replan_policy='adaptive_safe', enable_global_fallback=True)",
        }
        if base == "D3":
            return TreatmentCapability(
                base,
                "replanning",
                False,
                None,
                "D3 is historical_legacy evidence only; corrected code must not recreate it.",
                historical_only=True,
            )
        supported = base in controls and _simulation_policy_available(base)
        return TreatmentCapability(
            base,
            "replanning",
            supported,
            controls.get(base),
            None if supported else "Requested SimulationConfig/ReplanConfig policy is unavailable.",
        )
    return TreatmentCapability(
        treatment_id,
        "unknown",
        False,
        None,
        f"Unknown treatment identifier: {treatment_id}",
    )


def _experiment_treatment_available() -> bool:
    try:
        from hmars.orchestration.graph_runner import HMARSLangGraphRunner

        return (
            "experiment_treatment"
            in inspect.signature(HMARSLangGraphRunner.__init__).parameters
        )
    except (ImportError, TypeError, ValueError):
        return False


def _strict_role_ablation_available() -> bool:
    """Detect an explicit end-to-end role-ablation contract, not a partial filter."""

    fields = getattr(ExperimentTreatment, "model_fields", {})
    return "strict_role_ablation" in fields or "role_ablation_scope" in fields


def _simulation_policy_available(treatment_id: str) -> bool:
    fields = getattr(SimulationConfig, "__dataclass_fields__", {})
    if treatment_id in {"D0", "D1"}:
        return {"enable_event_injection", "enable_replanning"}.issubset(fields)
    return {"replan_policy", "enable_global_fallback"}.issubset(fields)


def parse_treatment_spec(value: str) -> tuple[str, tuple[str, ...]]:
    """Parse ``M4@traffic_safety+charging_resource`` without accepting aliases."""

    raw = value.strip()
    if "@" not in raw:
        return raw.upper(), ()
    base, raw_roles = raw.split("@", 1)
    roles = tuple(sorted({item.strip() for item in raw_roles.split("+") if item.strip()}))
    valid_roles = set(ABLATION_COMPONENTS)
    unknown = sorted(set(roles) - valid_roles)
    if unknown:
        raise ValueError(f"Unknown AgentRole value(s): {', '.join(unknown)}")
    if base.upper() not in COLLABORATION_TREATMENTS:
        raise ValueError("Role ablation is only valid for M0--M4 treatments.")
    return base.upper(), roles


def analysis_treatment_id(
    treatment_id: str,
    ablated_components: Sequence[str] = (),
) -> str:
    """Return a unique, stable analysis identity for one actual treatment."""

    components = tuple(sorted({str(item) for item in ablated_components if item}))
    return (
        f"{treatment_id.upper()}@{'+'.join(components)}"
        if components
        else treatment_id.upper()
    )


def _deduplicate_execution_treatments(
    parsed: Sequence[tuple[str, tuple[str, ...], str]],
) -> tuple[
    list[tuple[str, tuple[str, ...], str]],
    list[dict[str, Any]],
]:
    """Replace the complete G5 duplicate with one shared M4 execution.

    G5 is not a weaker or different treatment: production executes exactly the
    same complete M4 collaboration/debate/Judge/optimization chain.  Executing
    both would create pseudoreplication.  The analyzer materializes a
    provenance-preserving G5 alias from the hash-valid M4 record.
    """

    aliases: list[dict[str, Any]] = []
    requested_g5 = any(base == "G5" and not roles for base, roles, _ in parsed)
    execution = [
        item for item in parsed if not (item[0] == "G5" and not item[1])
    ]
    if requested_g5:
        aliases.append(
            {
                "analysis_treatment_id": "G5",
                **EVIDENCE_ALIASES["G5"],
            }
        )
        if not any(
            base == "M4" and not roles for base, roles, _ in execution
        ):
            execution.append(("M4", (), "M4"))

    unique: list[tuple[str, tuple[str, ...], str]] = []
    seen: set[str] = set()
    for base, roles, _original in execution:
        normalized = analysis_treatment_id(base, roles)
        if normalized in seen:
            continue
        seen.add(normalized)
        unique.append((base, roles, normalized))
    return unique, aliases


def _analysis_plan_payload() -> dict[str, Any]:
    payload = {
        "schema_version": "research_analysis_plan_v2",
        "preregistered_comparisons": [
            dict(item) for item in PREREGISTERED_COMPARISONS
        ],
        "noninferiority_rules": [
            dict(item) for item in NONINFERIORITY_RULES
        ],
        "failure_policy": (
            "All registered terminal cases enter flow and failure rates. "
            "Repeated runs are aggregated within scenario and mode before "
            "inference; a failed, invalid, timeout, or real-LLM fallback "
            "repeat remains in the failure denominator and makes that cluster "
            "incomplete for continuous inference. Missing/failed registered "
            "clusters are never imputed."
        ),
        "statistical_unit_policy": (
            "The inferential unit is one scenario_cluster_id per run mode. "
            "Continuous repeat outcomes are averaged with SD and range retained; "
            "positive safety/success binaries require every repeat to succeed. "
            "Permutation and bootstrap resampling operate on scenario clusters."
        ),
        "deterministic_repeat_policy": (
            "Repeated deterministic runs collapse to one scenario-level unit "
            "only when planning and final-plan fingerprints agree; disagreement "
            "fails analysis closed."
        ),
        "mechanism_delivery_policy": (
            "A safe G4/G5 case may close as no_compromise_proposed. The "
            "multi-agent mechanism claim remains unavailable unless at least "
            "one preregistered deadline, energy, congestion, or mixed-risk "
            "case consumes debate guidance and produces an observed plan "
            "change. The campaign summary records this as a final-phase gate; "
            "a per-case proposal is never required."
        ),
        "multiplicity_policy": (
            "Holm correction is applied within each preregistered "
            "statistical_family."
        ),
        "noninferiority_policy": (
            "Safety noninferiority uses a one-sided confidence bound and is "
            "never inferred from a nonsignificant superiority test."
        ),
    }
    payload["analysis_plan_hash"] = hash_json(payload)
    return payload


def create_campaign(
    *,
    campaign_root: str | Path,
    dataset_root: str | Path,
    campaign_id: str,
    phase: str,
    topologies: Sequence[str],
    profiles: Sequence[str],
    scales: Sequence[str],
    seeds: Sequence[int],
    treatments: Sequence[str],
    run_modes: Sequence[str],
    repeats: int,
    dynamic_event_regime: str = DEFAULT_DYNAMIC_EVENT_REGIME,
    allow_unsupported: bool = False,
    git_commit: str | None = None,
    repo_root: str | Path = ".",
    verify_git_commit_against_head: bool = False,
) -> ResearchCampaign:
    """Materialize the immutable dataset and treatment matrix, then register it."""

    try:
        runtime_evidence = require_ortools_runtime()
    except ResearchRuntimeDependencyError as exc:
        raise CampaignIntegrityError(str(exc)) from exc

    if phase not in SUPPORTED_PHASES:
        raise ValueError(f"Unknown phase {phase!r}; choose one of {SUPPORTED_PHASES}")
    _validate_members("topology", topologies, TOPOLOGY_IDS)
    _validate_members("profile", profiles, PROFILE_IDS)
    _validate_members("scale", scales, tuple(DEFAULT_SCALES))
    _validate_members("run mode", run_modes, LLM_RUN_MODES)
    if not seeds or any(int(seed) < 0 for seed in seeds):
        raise ValueError("At least one non-negative seed is required.")
    if repeats < 1:
        raise ValueError("repeats must be >= 1")

    parsed_requested = [(*parse_treatment_spec(item), item) for item in treatments]
    parsed_treatments, evidence_aliases = _deduplicate_execution_treatments(
        parsed_requested
    )
    capabilities = [
        treatment_capability(base, ablated_roles=roles)
        for base, roles, _ in parsed_treatments
    ]
    unsupported = [item for item in capabilities if not item.supported]
    if unsupported and not allow_unsupported:
        details = "; ".join(
            f"{item.treatment_id}: {item.reason}" for item in unsupported
        )
        raise UnsupportedTreatmentError(
            f"Campaign contains unsupported treatments ({details}). "
            "Pass --allow-unsupported only to preregister explicit failed cases."
        )

    root = Path(campaign_root).resolve()
    datasets = Path(dataset_root).resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Campaign directory is not empty: {root}")
    if datasets.exists() and any(datasets.iterdir()):
        raise FileExistsError(f"Dataset directory is not empty: {datasets}")

    needs_static = any(cap.family != "replanning" for cap in capabilities)
    needs_dynamic = any(cap.family == "replanning" for cap in capabilities)
    requests: list[ScenarioRequest] = []
    for topology in topologies:
        for profile in profiles:
            for scale_name in scales:
                for seed in seeds:
                    if needs_static:
                        requests.append(
                            ScenarioRequest(
                                topology_id=topology,
                                profile_id=profile,
                                scale=DEFAULT_SCALES[scale_name],
                                seed=int(seed),
                                event_regime=DEFAULT_STATIC_EVENT_REGIME,
                            )
                        )
                    if needs_dynamic:
                        requests.append(
                            ScenarioRequest(
                                topology_id=topology,
                                profile_id=profile,
                                scale=DEFAULT_SCALES[scale_name],
                                seed=int(seed),
                                event_regime=dynamic_event_regime,
                            )
                        )
    generated = generate_dataset_matrix(datasets, requests)
    cases = _registered_cases(
        generated,
        parsed_treatments,
        run_modes,
        repeats,
        phase=phase,
    )
    evaluation_weights = asdict(GameScoringConfig())
    evaluation_weight_hash = hash_json(evaluation_weights)
    energy_contract = build_expected_energy_contract()
    config = {
        "campaign_schema_version": CAMPAIGN_SCHEMA_VERSION,
        "phase": phase,
        "data_origin": SYNTHETIC_DATA_ORIGIN,
        "topologies": list(topologies),
        "profiles": list(profiles),
        "scales": list(scales),
        "seeds": [int(seed) for seed in seeds],
        "treatments": list(treatments),
        "execution_treatments": [
            analysis_treatment_id(base, roles)
            for base, roles, _ in parsed_treatments
        ],
        "evidence_aliases": evidence_aliases,
        "run_modes": list(run_modes),
        "repeats": repeats,
        "dynamic_event_regime": dynamic_event_regime,
        "evaluation_weights": evaluation_weights,
        "evaluation_weight_hash": evaluation_weight_hash,
        "expected_energy_contract": energy_contract,
        "expected_energy_contract_hash": energy_contract["contract_hash"],
        "formal_phase": phase in FORMAL_PHASES,
        "dataset_generator_version": GENERATOR_VERSION,
        "terminal_semantics_version": TERMINAL_PARKING_SEMANTICS_VERSION,
        "terminal_parking_policy": TERMINAL_PARKING_POLICY,
        "missing_group_policy": "unsupported treatments are failed, never imputed",
        "llm_evidence_policy": "mock and fallback traces are never classified as real_api",
        "replanning_baseline_storage_contract": (
            REPLANNING_BASELINE_STORAGE_CONTRACT
        ),
        "research_runtime_contract": runtime_evidence["runtime_contract"],
        "research_runtime_fingerprint": runtime_evidence[
            "runtime_contract_fingerprint"
        ],
        "analysis_plan": _analysis_plan_payload(),
    }
    return ResearchCampaign.create(
        root,
        campaign_id=campaign_id,
        cases=cases,
        config=config,
        data_paths=[item.dataset_dir for item in generated],
        git_commit=git_commit,
        repo_root=repo_root,
        verify_git_commit_against_head=(
            verify_git_commit_against_head or phase in FORMAL_PHASES
        ),
        metadata={
            "dataset_root": str(datasets),
            "treatment_capabilities": [item.to_dict() for item in capabilities],
            "case_matrix_preregistered": True,
            "evidence_aliases": evidence_aliases,
            "duplicate_execution_policy": (
                "G5 is a read-only analysis alias of the identical M4 case; "
                "it is never executed as an independent replicate."
            ),
            "physical_measurement": False,
            "research_runtime": runtime_evidence,
        },
    )


def _registered_cases(
    generated: Sequence[GeneratedScenario],
    treatments: Sequence[tuple[str, tuple[str, ...], str]],
    run_modes: Sequence[str],
    repeats: int,
    *,
    phase: str = "development",
) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    case_number = 0
    for scenario in generated:
        definition = _read_json(scenario.scenario_definition_path)
        try:
            terminal_semantics_version = int(
                definition.get("terminal_semantics_version", 0)
            )
        except (TypeError, ValueError):
            terminal_semantics_version = 0
        terminal_parking_policy = definition.get("terminal_parking_policy")
        if terminal_semantics_version < TERMINAL_PARKING_SEMANTICS_VERSION:
            raise TreatmentIntegrityError(
                "Research dataset lacks terminal parking semantics v1: "
                f"{scenario.scenario_id} declares {terminal_semantics_version}."
            )
        if terminal_parking_policy != TERMINAL_PARKING_POLICY:
            raise TreatmentIntegrityError(
                "Research dataset terminal parking policy mismatch: "
                f"{scenario.scenario_id} declares {terminal_parking_policy!r}."
            )
        event_regime = str(definition["request"]["event_regime"])
        event_path = scenario.dataset_dir / "events.json"
        event_input_hash = hash_file(event_path) if event_path.is_file() else None
        event_payload = _read_json(event_path) if event_path.is_file() else {}
        event_registration = (
            dict(event_payload.get("event_registration", {}))
            if isinstance(event_payload.get("event_registration"), Mapping)
            else {}
        )
        scheduled_events = (
            list(event_registration.get("scheduled_events", []))
            if isinstance(event_registration.get("scheduled_events"), list)
            else []
        )
        standard_event_schedule_hash = event_registration.get(
            "scheduled_events_hash"
        )
        for treatment_id, ablated_roles, original_spec in treatments:
            capability = treatment_capability(
                treatment_id,
                ablated_roles=ablated_roles,
            )
            if capability.family == "replanning" and event_regime == "none":
                continue
            if capability.family != "replanning" and event_regime != "none":
                continue
            modes = (
                tuple(run_modes)
                if capability.family in {"collaboration", "debate"}
                else ("deterministic",)
            )
            for mode in modes:
                for repeat in range(repeats):
                    case_number += 1
                    unique_treatment_id = analysis_treatment_id(
                        treatment_id,
                        ablated_roles,
                    )
                    analysis_family = (
                        "collaboration_ablation"
                        if phase == "ablation"
                        else capability.family
                    )
                    block_payload = {
                        "dataset_hash": scenario.dataset_hash,
                        "run_mode": mode,
                        "repeat": repeat + 1,
                    }
                    analysis_block_id = hash_json(block_payload)
                    scenario_cluster_id = hash_json(
                        {
                            "scenario_id": scenario.scenario_id,
                            "dataset_hash": scenario.dataset_hash,
                        }
                    )
                    mode_repeat_pair_id = hash_json(
                        {
                            "scenario_cluster_id": scenario_cluster_id,
                            "analysis_treatment_id": unique_treatment_id,
                            "repeat": repeat + 1,
                        }
                    )
                    run_record_id = hash_json(
                        {
                            "mode_repeat_pair_id": mode_repeat_pair_id,
                            "run_mode": mode,
                        }
                    )
                    safe_treatment = re.sub(
                        r"[^A-Za-z0-9]+",
                        "_",
                        unique_treatment_id,
                    ).strip("_")
                    case_id = (
                        f"case_{case_number:06d}_{safe_treatment}"
                        f"_r{repeat + 1:02d}"
                    )
                    cases.append(
                        {
                            "case_id": case_id,
                            "parameters": {
                                "scenario_id": scenario.scenario_id,
                                "dataset_path": str(scenario.dataset_dir.resolve()),
                                "dataset_hash": scenario.dataset_hash,
                                "layout_id": scenario.layout_id,
                                "layout_hash": scenario.layout_hash,
                                "terminal_semantics_version": (
                                    terminal_semantics_version
                                ),
                                "terminal_parking_policy": (
                                    terminal_parking_policy
                                ),
                                "topology_id": definition["request"]["topology_id"],
                                "profile_id": definition["request"]["profile_id"],
                                "scale": definition["request"]["scale"],
                                "robot_count": definition["request"]["robot_count"],
                                "order_count": definition["request"]["order_count"],
                                "seed": definition["request"]["seed"],
                                "event_regime": event_regime,
                                "treatment_spec": original_spec,
                                "treatment_id": treatment_id,
                                "analysis_treatment_id": unique_treatment_id,
                                "treatment_family": capability.family,
                                "analysis_family": analysis_family,
                                "analysis_block_id": analysis_block_id,
                                "scenario_cluster_id": scenario_cluster_id,
                                "mode_repeat_pair_id": mode_repeat_pair_id,
                                "run_record_id": run_record_id,
                                "ablated_agent_roles": list(ablated_roles),
                                "ablated_components": list(ablated_roles),
                                "run_mode": mode,
                                "repeat": repeat + 1,
                                "event_input_hash": event_input_hash,
                                "scheduled_events": scheduled_events,
                                "scheduled_event_count": len(scheduled_events),
                                "standard_event_schedule_hash": (
                                    standard_event_schedule_hash
                                ),
                                "initial_plan_block_id": (
                                    hash_json(
                                        {
                                            "dataset_hash": scenario.dataset_hash,
                                            "run_mode": mode,
                                            "repeat": repeat + 1,
                                            "baseline": "frozen_M4_mock",
                                        }
                                    )
                                    if capability.family == "replanning"
                                    else None
                                ),
                                "support_status": (
                                    "supported" if capability.supported else "unsupported"
                                ),
                                "production_control": capability.production_control,
                                "unsupported_reason": capability.reason,
                                "historical_only": capability.historical_only,
                            },
                            "metadata": {
                                "data_origin": SYNTHETIC_DATA_ORIGIN,
                                "case_matrix_preregistered": True,
                            },
                        }
                    )
    if not cases:
        raise ValueError("The requested matrix produced zero cases.")
    return cases


def _validate_members(
    name: str,
    values: Sequence[Any],
    allowed: Sequence[Any],
) -> None:
    unknown = [value for value in values if value not in allowed]
    if not values or unknown:
        raise ValueError(
            f"Invalid {name} selection {unknown or list(values)}; allowed={list(allowed)}"
        )


class CaseExecutor(Protocol):
    """Interface used by tests and by the production adapter."""

    def run_scheduling(
        self,
        case: Mapping[str, Any],
        output_root: Path,
        run_id: str,
    ) -> dict[str, Any]:
        ...

    def run_simulation(
        self,
        case: Mapping[str, Any],
        output_root: Path,
        scheduling: Mapping[str, Any],
        run_id: str,
    ) -> dict[str, Any]:
        ...


def _registered_energy_profile(
    campaign: ResearchCampaign | None,
) -> dict[str, Any]:
    """Resolve the immutable campaign energy inputs used by every stage."""

    contract: Mapping[str, Any] | None = None
    if campaign is not None:
        config = campaign.manifest.get("config", {})
        if isinstance(config, Mapping) and isinstance(
            config.get("expected_energy_contract"), Mapping
        ):
            contract = config["expected_energy_contract"]
    registered = dict(contract or build_expected_energy_contract())
    observed_hash = str(registered.get("contract_hash") or "")
    payload = dict(registered)
    payload.pop("contract_hash", None)
    if not observed_hash or hash_json(payload) != observed_hash:
        raise CampaignIntegrityError(
            "The preregistered energy contract is missing or hash-invalid."
        )
    charging = registered.get("charging_scheduler_baseline", {})
    execution = registered.get("execution_baseline", {})
    execution_parameters = (
        execution.get("parameters", {})
        if isinstance(execution, Mapping)
        else {}
    )
    if not isinstance(charging, Mapping) or not isinstance(
        execution_parameters, Mapping
    ):
        raise CampaignIntegrityError(
            "The preregistered energy contract has invalid parameter mappings."
        )
    return {
        "charging_parameters": dict(charging),
        "movement_energy_rate_per_edge": float(
            execution_parameters["movement_energy_rate_per_edge"]
        ),
        "idle_energy_rate_per_step": float(
            execution_parameters["idle_energy_rate_per_step"]
        ),
        "energy_contract_hash": observed_hash,
    }


class ProductionCaseExecutor:
    """Adapter over the real ToolChain, LangGraph, and Simulation services."""

    def __init__(
        self,
        *,
        campaign: ResearchCampaign | None = None,
        recovered_replanning_baselines: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        # D0/D1/D2/D4/D5 are paired simulation-policy interventions.  Their
        # scheduling input must therefore be one immutable M4 result, not five
        # independently sampled algorithm runs.  New campaigns seed this
        # in-memory hot cache from the campaign-wide immutable CAS registry;
        # legacy development campaigns retain the historical process-local
        # behavior and are labelled explicitly as such.
        self._campaign = campaign
        self._replanning_baseline_cache: dict[str, dict[str, Any]] = {
            str(block_id): deepcopy(dict(scheduling))
            for block_id, scheduling in (
                recovered_replanning_baselines or {}
            ).items()
        }

    def run_scheduling(
        self,
        case: Mapping[str, Any],
        output_root: Path,
        run_id: str,
    ) -> dict[str, Any]:
        parameters = _parameters(case)
        treatment_id = str(parameters["treatment_id"])
        family = str(parameters["treatment_family"])
        data_dir = str(parameters["dataset_path"])
        energy_profile = _registered_energy_profile(self._campaign)
        with isolated_output_root(output_root):
            if family == "replanning":
                return self._run_frozen_m4_replanning_baseline(
                    parameters=parameters,
                    output_root=output_root,
                    data_dir=data_dir,
                )

            if family == "algorithm" or treatment_id == "M0":
                from hmars.mcp_tools.tool_chain import ToolChainRunner
                from hmars.mcp_tools.tool_registry import create_default_registry

                requested_strategy = (
                    ALGORITHM_STRATEGIES[treatment_id]
                    if family == "algorithm"
                    else None
                )
                requested_strategies = (
                    [requested_strategy]
                    if requested_strategy
                    else list(ALGORITHM_STRATEGIES.values())
                )
                profile = {
                    "run_id": run_id,
                    "optimization_round": 0,
                    "strategies": requested_strategies,
                    # Formal algorithm and M0 controls require the real CP-SAT
                    # candidate.  This explicit research payload deliberately
                    # overrides the interactive production default, where
                    # OR-Tools may remain disabled for lightweight runs.
                    "enable_ortools": True,
                    "evaluate_all_candidates": True,
                    "strict_solver": True,
                    "freeze_evaluation_weights": True,
                    "scoring_weights": asdict(GameScoringConfig()),
                    "charging_parameters": dict(
                        energy_profile["charging_parameters"]
                    ),
                    "low_battery_threshold": energy_profile[
                        "charging_parameters"
                    ]["low_battery_threshold"],
                    "movement_energy_rate_per_edge": energy_profile[
                        "movement_energy_rate_per_edge"
                    ],
                    "research_energy_contract_hash": energy_profile[
                        "energy_contract_hash"
                    ],
                    "save_artifacts": True,
                }
                result = ToolChainRunner(
                    create_default_registry(data_dir)
                ).run_full_scheduling_chain(
                    data_dir=data_dir,
                    deep_evaluation_top_k=1,
                    optimization_profile=profile,
                )
                return {
                    "kind": "algorithm",
                    "success": bool(result.get("success")),
                    "result": to_jsonable(result),
                    "best_plan": result.get("best_plan"),
                    "requested_strategy": requested_strategy,
                    "workflow_state": None,
                }

            if family in {"collaboration", "debate"}:
                from hmars.orchestration.graph_runner import HMARSLangGraphRunner

                run_mode = str(parameters["run_mode"])
                effective_mode = run_mode
                treatment = build_production_experiment_treatment(
                    treatment_id=treatment_id,
                    family=family,
                    ablated_components=tuple(
                        parameters.get("ablated_components")
                        or parameters.get("ablated_agent_roles", ())
                    ),
                )
                treatment = treatment.model_copy(
                    update={
                        "baseline_charging_parameters": dict(
                            energy_profile["charging_parameters"]
                        ),
                        "movement_energy_rate_per_edge": energy_profile[
                            "movement_energy_rate_per_edge"
                        ],
                    }
                )
                runner = HMARSLangGraphRunner(
                    data_dir=data_dir,
                    use_real_llm_if_available=effective_mode != "mock",
                    llm_execution_mode=effective_mode,
                    llm_fallback=effective_mode == "mock",
                    run_id=run_id,
                    experiment_treatment=treatment.model_dump(mode="json"),
                )
                state = runner.run()
                return {
                    "kind": "workflow",
                    "success": not bool(state.get("errors")),
                    "result": state,
                    "best_plan": state.get("best_plan"),
                    "requested_strategy": None,
                    "workflow_state": state,
                    "effective_llm_mode": effective_mode,
                    "configured_experiment_treatment": treatment.model_dump(
                        mode="json"
                    ),
                }
        raise UnsupportedTreatmentError(
            f"No production scheduling adapter for {family}/{treatment_id}"
        )

    def _run_frozen_m4_replanning_baseline(
        self,
        *,
        parameters: Mapping[str, Any],
        output_root: Path,
        data_dir: str,
    ) -> dict[str, Any]:
        """Return one hash-bound deterministic M4 plan for a D scenario block."""

        from hmars.orchestration.graph_runner import HMARSLangGraphRunner

        block_id = str(parameters.get("initial_plan_block_id") or "")
        if not block_id:
            raise TreatmentIntegrityError(
                "Replanning treatment is missing initial_plan_block_id."
            )
        baseline_run_id = f"{block_id[:12]}__frozen_M4_mock"
        cached = self._replanning_baseline_cache.get(block_id)
        if cached is None:
            treatment = build_production_experiment_treatment(
                treatment_id="M4",
                family="collaboration",
            )
            runner = HMARSLangGraphRunner(
                data_dir=data_dir,
                use_real_llm_if_available=False,
                llm_execution_mode="mock",
                llm_fallback=True,
                run_id=baseline_run_id,
                experiment_treatment=treatment.model_dump(mode="json"),
            )
            state = runner.run()
            scheduling: dict[str, Any] = {
                "kind": "workflow",
                "success": not bool(state.get("errors")),
                "result": state,
                "best_plan": state.get("best_plan"),
                "requested_strategy": None,
                "workflow_state": state,
                "effective_llm_mode": "mock",
                "configured_experiment_treatment": treatment.model_dump(
                    mode="json"
                ),
                "baseline_source": "frozen_M4_mock",
                "baseline_run_id": baseline_run_id,
                "baseline_cache_hit": False,
            }
            evidence = _build_replanning_baseline_evidence(
                parameters,
                scheduling,
            )
            scheduling["baseline_scheduling_evidence"] = evidence
            scheduling["baseline_scheduling_evidence_hash"] = hash_json(evidence)
            if self._campaign is not None:
                scheduling = _persist_replanning_baseline(
                    self._campaign,
                    parameters,
                    scheduling,
                )
            else:
                scheduling.update(
                    {
                        "baseline_storage_source": "legacy_process_local",
                        "baseline_artifact_reference": None,
                        "baseline_artifact_content_sha256": None,
                        "baseline_plan_fingerprint": build_plan_fingerprint(
                            scheduling.get("best_plan", {})
                        ),
                    }
                )
            self._replanning_baseline_cache[block_id] = deepcopy(scheduling)
        else:
            scheduling = deepcopy(cached)
            scheduling["baseline_cache_hit"] = True

        _validate_replanning_baseline_scheduling(parameters, scheduling)
        output_root.mkdir(parents=True, exist_ok=True)
        _atomic_json(
            output_root / "frozen_m4_baseline_evidence.json",
            {
                "baseline_source": scheduling["baseline_source"],
                "baseline_cache_hit": scheduling["baseline_cache_hit"],
                "baseline_scheduling_evidence": scheduling[
                    "baseline_scheduling_evidence"
                ],
                "baseline_scheduling_evidence_hash": scheduling[
                    "baseline_scheduling_evidence_hash"
                ],
                "baseline_storage_source": scheduling.get(
                    "baseline_storage_source"
                ),
                "baseline_artifact_reference": scheduling.get(
                    "baseline_artifact_reference"
                ),
                "baseline_artifact_content_sha256": scheduling.get(
                    "baseline_artifact_content_sha256"
                ),
                "baseline_plan_fingerprint": scheduling.get(
                    "baseline_plan_fingerprint"
                ),
            },
        )
        return scheduling

    def run_simulation(
        self,
        case: Mapping[str, Any],
        output_root: Path,
        scheduling: Mapping[str, Any],
        run_id: str,
    ) -> dict[str, Any]:
        parameters = _parameters(case)
        plan_payload = scheduling.get("best_plan")
        if not isinstance(plan_payload, Mapping):
            raise TreatmentIntegrityError("Scheduling did not return a best_plan.")
        plan = SchedulePlan(**plan_payload)
        family = str(parameters["treatment_family"])
        treatment_id = str(parameters["treatment_id"])
        energy_profile = _registered_energy_profile(self._campaign)
        execution_energy_kwargs = {
            "battery_consumption_per_step": energy_profile[
                "movement_energy_rate_per_edge"
            ],
            "idle_battery_consumption_per_step": energy_profile[
                "idle_energy_rate_per_step"
            ],
        }
        if family == "replanning":
            simulation_config = {
                "D0": SimulationConfig(
                    **execution_energy_kwargs,
                    enable_event_injection=False,
                    enable_replanning=False,
                ),
                "D1": SimulationConfig(
                    **execution_energy_kwargs,
                    enable_event_injection=True,
                    enable_replanning=False,
                ),
                "D2": SimulationConfig(
                    **execution_energy_kwargs,
                    enable_event_injection=True,
                    enable_replanning=True,
                    replan_policy="global",
                    enable_global_fallback=False,
                ),
                "D4": SimulationConfig(
                    **execution_energy_kwargs,
                    enable_event_injection=True,
                    enable_replanning=True,
                    replan_policy="local_safe",
                    max_scope_expansions=0,
                    enable_global_fallback=False,
                ),
                "D5": SimulationConfig(
                    **execution_energy_kwargs,
                    enable_event_injection=True,
                    enable_replanning=True,
                    replan_policy="adaptive_safe",
                    max_scope_expansions=1,
                    enable_global_fallback=True,
                ),
            }.get(treatment_id)
            if simulation_config is None:
                raise UnsupportedTreatmentError(
                    f"{treatment_id} has no executable SimulationConfig."
                )
        else:
            simulation_config = SimulationConfig(
                **execution_energy_kwargs,
                enable_event_injection=False,
                enable_replanning=False,
            )
        with isolated_output_root(output_root):
            state = load_warehouse_state(str(parameters["dataset_path"]))
            result = SimulationService(simulation_config).run(state, plan)
            result.run_id = run_id
            result_path = Path(save_simulation_result(result)).resolve()
            report_path = Path(save_simulation_report(result.report)).resolve()
        return {
            "success": True,
            "result": to_jsonable(result),
            "result_path": str(result_path),
            "report_path": str(report_path),
            "config": asdict(simulation_config),
        }


def build_production_experiment_treatment(
    *,
    treatment_id: str,
    family: str,
    ablated_components: Sequence[str] = (),
) -> ExperimentTreatment:
    """Build the exact executable treatment, including fail-closed M1 isolation."""

    treatment = ExperimentTreatment.preset(
        "M4" if family == "debate" else treatment_id,  # type: ignore[arg-type]
        ablate_roles=tuple(ablated_components),
        debate_treatment_id=(
            treatment_id if family == "debate" else None
        ),  # type: ignore[arg-type]
    )
    if treatment_id == "M1":
        # M1 is the pure single-Dispatcher treatment.  Leaving the advisor on
        # would turn it into a two-decision-maker system and invalidate the
        # intended ablation.
        treatment = treatment.model_copy(
            update={"optimization_advisor_enabled": False}
        )
    return treatment


def _build_replanning_baseline_evidence(
    parameters: Mapping[str, Any],
    scheduling: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the stable M4 scheduling chain shared by paired D treatments."""

    workflow = scheduling.get("workflow_state")
    workflow = dict(workflow) if isinstance(workflow, Mapping) else {}
    plan = scheduling.get("best_plan")
    plan = dict(plan) if isinstance(plan, Mapping) else {}
    candidates = workflow.get("candidate_plans")
    candidate_identities = (
        [_plan_identity(item) for item in candidates if isinstance(item, Mapping)]
        if isinstance(candidates, list)
        else []
    )
    candidate_identities = [
        item for item in candidate_identities if item["plan_fingerprint"]
    ]
    candidate_identities.sort(key=lambda item: str(item["plan_id"]))
    configured = scheduling.get("configured_experiment_treatment")
    configured = dict(configured) if isinstance(configured, Mapping) else {}
    initial_best = workflow.get("initial_best_plan")
    return {
        "schema_version": "replanning_baseline_evidence_v1",
        "baseline_source": "frozen_M4_mock",
        "initial_plan_block_id": parameters.get("initial_plan_block_id"),
        "dataset_hash": parameters.get("dataset_hash"),
        "terminal_semantics_version": parameters.get(
            "terminal_semantics_version"
        ),
        "terminal_parking_policy": parameters.get("terminal_parking_policy"),
        "layout_hash": parameters.get("layout_hash"),
        "standard_event_schedule_hash": parameters.get(
            "standard_event_schedule_hash"
        ),
        "event_input_hash": parameters.get("event_input_hash"),
        "scheduling_execution_mode": "mock",
        "scheduling_treatment_id": configured.get("treatment_id"),
        "scheduling_debate_treatment_id": configured.get(
            "debate_treatment_id"
        ),
        "baseline_run_id": scheduling.get("baseline_run_id"),
        "candidate_plan_identities": candidate_identities,
        "initial_best_plan": (
            _plan_identity(initial_best)
            if isinstance(initial_best, Mapping)
            else {"plan_id": None, "plan_fingerprint": None}
        ),
        "judge_selected_candidate_id": workflow.get(
            "judge_selected_candidate_id"
        ),
        "adopted_optimized_plan_id": workflow.get(
            "adopted_optimized_plan_id"
        ),
        "simulation_input_plan": _plan_identity(plan),
    }


def _plan_identity(plan: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "plan_id": plan.get("plan_id"),
        "plan_fingerprint": build_plan_fingerprint(plan),
    }


def _validate_replanning_baseline_scheduling(
    parameters: Mapping[str, Any],
    scheduling: Mapping[str, Any],
) -> None:
    """Fail closed when a D treatment did not inherit the frozen M4 plan."""

    failures: list[str] = []
    if scheduling.get("success") is not True:
        failures.append("replanning_baseline_scheduling_not_successful")
    if scheduling.get("baseline_source") != "frozen_M4_mock":
        failures.append("baseline_source_not_frozen_M4_mock")
    if scheduling.get("effective_llm_mode") != "mock":
        failures.append("replanning_baseline_not_mock")
    configured = scheduling.get("configured_experiment_treatment")
    configured = dict(configured) if isinstance(configured, Mapping) else {}
    if configured.get("treatment_id") != "M4":
        failures.append("replanning_baseline_not_M4")
    evidence = scheduling.get("baseline_scheduling_evidence")
    evidence = dict(evidence) if isinstance(evidence, Mapping) else {}
    observed_hash = scheduling.get("baseline_scheduling_evidence_hash")
    if not evidence:
        failures.append("missing_replanning_baseline_evidence")
    elif not observed_hash or hash_json(evidence) != observed_hash:
        failures.append("replanning_baseline_evidence_hash_mismatch")
    expected = {
        "initial_plan_block_id": parameters.get("initial_plan_block_id"),
        "dataset_hash": parameters.get("dataset_hash"),
        "layout_hash": parameters.get("layout_hash"),
        "standard_event_schedule_hash": parameters.get(
            "standard_event_schedule_hash"
        ),
        "event_input_hash": parameters.get("event_input_hash"),
    }
    for name, value in expected.items():
        if evidence.get(name) != value:
            failures.append(f"replanning_baseline_{name}_mismatch")
    plan = scheduling.get("best_plan")
    plan = dict(plan) if isinstance(plan, Mapping) else {}
    identity = (
        _plan_identity(plan)
        if plan
        else {"plan_id": None, "plan_fingerprint": None}
    )
    if identity["plan_id"] is None or identity["plan_fingerprint"] is None:
        failures.append("missing_replanning_baseline_plan")
    if evidence.get("simulation_input_plan") != identity:
        failures.append("replanning_baseline_plan_identity_mismatch")
    if failures:
        raise TreatmentIntegrityError("; ".join(sorted(set(failures))))


def _replanning_baseline_reference_path(
    campaign: ResearchCampaign,
    initial_plan_block_id: str,
) -> Path:
    if not re.fullmatch(r"[0-9a-f]{64}", initial_plan_block_id):
        raise TreatmentIntegrityError(
            "initial_plan_block_id must be a lowercase SHA-256 digest."
        )
    return (
        campaign.root
        / "shared"
        / "replanning_baselines"
        / f"{initial_plan_block_id}.artifact-ref.json"
    )


def _replanning_baseline_package(
    campaign: ResearchCampaign,
    parameters: Mapping[str, Any],
    scheduling: Mapping[str, Any],
) -> dict[str, Any]:
    """Build an immutable, campaign-bound scheduling package for one D block."""

    _validate_replanning_baseline_scheduling(parameters, scheduling)
    block_id = str(parameters.get("initial_plan_block_id") or "")
    _replanning_baseline_reference_path(campaign, block_id)
    evidence = scheduling.get("baseline_scheduling_evidence")
    evidence = dict(evidence) if isinstance(evidence, Mapping) else {}
    evidence_hash = str(
        scheduling.get("baseline_scheduling_evidence_hash") or ""
    )
    plan = scheduling.get("best_plan")
    plan = dict(plan) if isinstance(plan, Mapping) else {}
    plan_fingerprint = build_plan_fingerprint(plan)
    if not plan_fingerprint:
        raise TreatmentIntegrityError(
            "Cannot persist a replanning baseline without a plan fingerprint."
        )
    stable_scheduling = {
        key: deepcopy(value)
        for key, value in scheduling.items()
        if key
        not in {
            # ``result`` duplicates workflow_state and may contain attempt-local
            # paths.  These mutable cache annotations are reconstructed after
            # the immutable package is loaded.
            "result",
            "baseline_cache_hit",
            "baseline_scheduling_evidence",
            "baseline_scheduling_evidence_hash",
            "baseline_storage_source",
            "baseline_artifact_reference",
            "baseline_artifact_content_sha256",
            "baseline_plan_fingerprint",
        }
    }
    manifest = campaign.manifest
    config = manifest.get("config", {})
    config = dict(config) if isinstance(config, Mapping) else {}
    return sanitize_for_persistence(
        {
            "schema_version": REPLANNING_BASELINE_PACKAGE_SCHEMA,
            "campaign_binding": {
                "campaign_id": manifest.get("campaign_id"),
                "git_commit": manifest.get("git_commit"),
                "config_hash": manifest.get("config_hash"),
                "data_hash": manifest.get("data_hash"),
                "matrix_hash": manifest.get("matrix_hash"),
                "evaluation_weight_hash": config.get(
                    "evaluation_weight_hash"
                ),
            },
            "block_binding": {
                "initial_plan_block_id": block_id,
                "dataset_hash": parameters.get("dataset_hash"),
                "layout_hash": parameters.get("layout_hash"),
                "event_input_hash": parameters.get("event_input_hash"),
                "standard_event_schedule_hash": parameters.get(
                    "standard_event_schedule_hash"
                ),
                "terminal_semantics_version": parameters.get(
                    "terminal_semantics_version"
                ),
                "terminal_parking_policy": parameters.get(
                    "terminal_parking_policy"
                ),
            },
            "baseline_identity": {
                "baseline_source": "frozen_M4_mock",
                "baseline_run_id": scheduling.get("baseline_run_id"),
                "effective_llm_mode": "mock",
                "treatment_id": "M4",
                "plan_id": plan.get("plan_id"),
                "plan_fingerprint": plan_fingerprint,
                "scheduling_evidence_hash": evidence_hash,
            },
            "scheduling": stable_scheduling,
            "baseline_scheduling_evidence": evidence,
        }
    )


def _validate_replanning_baseline_package(
    campaign: ResearchCampaign,
    parameters: Mapping[str, Any],
    payload: Any,
) -> dict[str, Any]:
    """Validate every campaign, block, event, plan, and evidence binding."""

    if not isinstance(payload, Mapping):
        raise CampaignIntegrityError("Replanning baseline package is not an object.")
    package = dict(payload)
    if package.get("schema_version") != REPLANNING_BASELINE_PACKAGE_SCHEMA:
        raise CampaignIntegrityError("Unsupported replanning baseline package schema.")
    manifest = campaign.manifest
    config = manifest.get("config", {})
    config = dict(config) if isinstance(config, Mapping) else {}
    expected_campaign = {
        "campaign_id": manifest.get("campaign_id"),
        "git_commit": manifest.get("git_commit"),
        "config_hash": manifest.get("config_hash"),
        "data_hash": manifest.get("data_hash"),
        "matrix_hash": manifest.get("matrix_hash"),
        "evaluation_weight_hash": config.get("evaluation_weight_hash"),
    }
    observed_campaign = package.get("campaign_binding")
    if not isinstance(observed_campaign, Mapping):
        raise CampaignIntegrityError("Missing replanning baseline campaign binding.")
    for field, expected in expected_campaign.items():
        if observed_campaign.get(field) != expected:
            raise CampaignIntegrityError(
                f"Replanning baseline campaign binding mismatch: {field}."
            )
    expected_block = {
        "initial_plan_block_id": parameters.get("initial_plan_block_id"),
        "dataset_hash": parameters.get("dataset_hash"),
        "layout_hash": parameters.get("layout_hash"),
        "event_input_hash": parameters.get("event_input_hash"),
        "standard_event_schedule_hash": parameters.get(
            "standard_event_schedule_hash"
        ),
        "terminal_semantics_version": parameters.get(
            "terminal_semantics_version"
        ),
        "terminal_parking_policy": parameters.get("terminal_parking_policy"),
    }
    observed_block = package.get("block_binding")
    if not isinstance(observed_block, Mapping):
        raise CampaignIntegrityError("Missing replanning baseline block binding.")
    for field, expected in expected_block.items():
        if observed_block.get(field) != expected:
            raise CampaignIntegrityError(
                f"Replanning baseline block binding mismatch: {field}."
            )
    identity = package.get("baseline_identity")
    if not isinstance(identity, Mapping):
        raise CampaignIntegrityError("Missing replanning baseline identity.")
    required_identity = {
        "baseline_source": "frozen_M4_mock",
        "baseline_run_id": (
            f"{str(parameters.get('initial_plan_block_id'))[:12]}"
            "__frozen_M4_mock"
        ),
        "effective_llm_mode": "mock",
        "treatment_id": "M4",
    }
    for field, expected in required_identity.items():
        if identity.get(field) != expected:
            raise CampaignIntegrityError(
                f"Replanning baseline identity mismatch: {field}."
            )
    scheduling = package.get("scheduling")
    if not isinstance(scheduling, Mapping):
        raise CampaignIntegrityError("Missing persisted replanning scheduling.")
    scheduling = deepcopy(dict(scheduling))
    evidence = package.get("baseline_scheduling_evidence")
    if not isinstance(evidence, Mapping):
        raise CampaignIntegrityError("Missing persisted replanning evidence.")
    scheduling["baseline_scheduling_evidence"] = deepcopy(dict(evidence))
    evidence_hash = str(identity.get("scheduling_evidence_hash") or "")
    scheduling["baseline_scheduling_evidence_hash"] = evidence_hash
    if not evidence_hash or hash_json(evidence) != evidence_hash:
        raise CampaignIntegrityError(
            "Replanning baseline scheduling evidence hash mismatch."
        )
    plan = scheduling.get("best_plan")
    plan = dict(plan) if isinstance(plan, Mapping) else {}
    plan_fingerprint = build_plan_fingerprint(plan)
    if (
        not plan_fingerprint
        or identity.get("plan_id") != plan.get("plan_id")
        or identity.get("plan_fingerprint") != plan_fingerprint
    ):
        raise CampaignIntegrityError("Replanning baseline plan identity mismatch.")
    try:
        _validate_replanning_baseline_scheduling(parameters, scheduling)
    except TreatmentIntegrityError as exc:
        raise CampaignIntegrityError(
            f"Persisted replanning baseline contract failed: {exc}"
        ) from exc
    return scheduling


def _replanning_baseline_registry_bindings(
    package: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": package.get("schema_version"),
        "campaign_binding": package.get("campaign_binding"),
        "block_binding": package.get("block_binding"),
        "baseline_identity": package.get("baseline_identity"),
    }


def _validate_replanning_baseline_registry_entry(
    campaign: ResearchCampaign,
    parameters: Mapping[str, Any],
    package: Mapping[str, Any],
    entry: Mapping[str, Any],
) -> None:
    """Cross-bind the generic registry envelope to the domain package."""

    if not isinstance(package, Mapping):
        raise CampaignIntegrityError(
            "Replanning baseline registry payload is not an object."
        )
    block_id = str(parameters.get("initial_plan_block_id") or "")
    expected_reference = _replanning_baseline_reference_path(
        campaign,
        block_id,
    ).relative_to(campaign.root).as_posix()
    if entry.get("reference_path") != expected_reference:
        raise CampaignIntegrityError(
            "Replanning baseline registry reference path mismatch."
        )
    expected_bindings = _replanning_baseline_registry_bindings(package)
    if entry.get("bindings") != expected_bindings:
        raise CampaignIntegrityError(
            "Replanning baseline registry bindings do not match the package."
        )


def _annotate_persisted_replanning_baseline(
    campaign: ResearchCampaign,
    parameters: Mapping[str, Any],
    scheduling: Mapping[str, Any],
    *,
    cache_hit: bool,
) -> dict[str, Any]:
    block_id = str(parameters.get("initial_plan_block_id") or "")
    reference_path = _replanning_baseline_reference_path(campaign, block_id)
    descriptor = campaign.artifact_store.read_reference(reference_path)
    annotated = deepcopy(dict(scheduling))
    annotated.update(
        {
            "baseline_cache_hit": cache_hit,
            "baseline_storage_source": REPLANNING_BASELINE_STORAGE_CONTRACT,
            "baseline_artifact_reference": reference_path.relative_to(
                campaign.root
            ).as_posix(),
            "baseline_artifact_content_sha256": descriptor["content_sha256"],
            "baseline_plan_fingerprint": build_plan_fingerprint(
                annotated.get("best_plan", {})
            ),
        }
    )
    return annotated


def _persist_replanning_baseline(
    campaign: ResearchCampaign,
    parameters: Mapping[str, Any],
    scheduling: Mapping[str, Any],
) -> dict[str, Any]:
    """Publish one immutable D baseline and accept only an equivalent winner."""

    block_id = str(parameters.get("initial_plan_block_id") or "")
    reference_path = _replanning_baseline_reference_path(campaign, block_id)
    package = _replanning_baseline_package(campaign, parameters, scheduling)
    proposed_identity = package["baseline_identity"]
    existed_before = reference_path.is_file()
    campaign.register_shared_json_artifact(
        REPLANNING_BASELINE_NAMESPACE,
        block_id,
        reference_path,
        package,
        bindings=_replanning_baseline_registry_bindings(package),
    )
    winner, entry = campaign.read_shared_json_artifact(
        REPLANNING_BASELINE_NAMESPACE,
        block_id,
    )
    _validate_replanning_baseline_registry_entry(
        campaign,
        parameters,
        winner,
        entry,
    )
    recovered = _validate_replanning_baseline_package(
        campaign,
        parameters,
        winner,
    )
    winner_identity = dict(winner.get("baseline_identity", {}))
    for field in ("plan_id", "plan_fingerprint", "scheduling_evidence_hash"):
        if winner_identity.get(field) != proposed_identity.get(field):
            raise CampaignIntegrityError(
                "Concurrent replanning baseline winner is not equivalent: "
                f"{field}."
            )
    return _annotate_persisted_replanning_baseline(
        campaign,
        parameters,
        recovered,
        cache_hit=existed_before or hash_json(winner) != hash_json(package),
    )


def _load_persisted_replanning_baseline(
    campaign: ResearchCampaign,
    parameters: Mapping[str, Any],
) -> dict[str, Any]:
    block_id = str(parameters.get("initial_plan_block_id") or "")
    _replanning_baseline_reference_path(campaign, block_id)
    payload, entry = campaign.read_shared_json_artifact(
        REPLANNING_BASELINE_NAMESPACE,
        block_id,
    )
    _validate_replanning_baseline_registry_entry(
        campaign,
        parameters,
        payload,
        entry,
    )
    scheduling = _validate_replanning_baseline_package(
        campaign,
        parameters,
        payload,
    )
    return _annotate_persisted_replanning_baseline(
        campaign,
        parameters,
        scheduling,
        cache_hit=True,
    )


def _load_completed_replanning_baselines(
    campaign: ResearchCampaign,
) -> dict[str, dict[str, Any]]:
    """Recover paired D baseline signatures when a campaign is resumed."""

    registry: dict[str, dict[str, Any]] = {}
    for item in campaign.rebuild_summary().get("completed_cases", []):
        summary = item.get("result_summary", {})
        if not isinstance(summary, Mapping):
            continue
        if summary.get("treatment_family") != "replanning":
            continue
        _apply_replanning_pairing_integrity(dict(summary), registry)
    return registry


def _registered_replanning_blocks(
    campaign: ResearchCampaign,
) -> dict[str, dict[str, Any]]:
    """Return one canonical parameter binding for every registered D block."""

    blocks: dict[str, dict[str, Any]] = {}
    binding_fields = (
        "initial_plan_block_id",
        "dataset_hash",
        "layout_hash",
        "event_input_hash",
        "standard_event_schedule_hash",
        "terminal_semantics_version",
        "terminal_parking_policy",
    )
    for case in campaign.iter_case_specs():
        parameters = _parameters(case)
        if parameters.get("treatment_family") != "replanning":
            continue
        block_id = str(parameters.get("initial_plan_block_id") or "")
        _replanning_baseline_reference_path(campaign, block_id)
        binding = {
            field: deepcopy(parameters.get(field)) for field in binding_fields
        }
        previous = blocks.get(block_id)
        if previous is None:
            blocks[block_id] = binding
            continue
        for field in binding_fields:
            if previous.get(field) != binding.get(field):
                raise CampaignIntegrityError(
                    "Registered replanning cases disagree within initial-plan "
                    f"block {block_id}: {field}."
                )
    return blocks


def _completed_replanning_block_ids(
    campaign: ResearchCampaign,
) -> set[str]:
    """Detect completed D siblings even when their artifacts are now invalid."""

    completed: set[str] = set()
    for case in campaign.iter_case_specs():
        parameters = _parameters(case)
        if parameters.get("treatment_family") != "replanning":
            continue
        # Deliberately inspect registered case state rather than rebuilt valid
        # summaries.  If a shared reference was deleted, rebuild_summary marks
        # the completed case invalid; losing that history here would otherwise
        # permit an impermissible baseline recomputation.
        state = campaign._load_case_state(str(case["case_id"]))
        if state.get("status") == "completed":
            completed.add(str(parameters.get("initial_plan_block_id") or ""))
    return completed


def _validate_completed_replanning_signature(
    block_id: str,
    scheduling: Mapping[str, Any],
    completed_signature: Mapping[str, Any],
) -> None:
    """Bind a recovered package to evidence already sealed by a sibling case."""

    plan = scheduling.get("best_plan")
    plan = dict(plan) if isinstance(plan, Mapping) else {}
    observed = {
        "baseline_source": scheduling.get("baseline_source"),
        "dataset_hash": _nested(
            scheduling,
            "baseline_scheduling_evidence",
            "dataset_hash",
        ),
        "event_input_hash": _nested(
            scheduling,
            "baseline_scheduling_evidence",
            "event_input_hash",
        ),
        "standard_event_schedule_hash": _nested(
            scheduling,
            "baseline_scheduling_evidence",
            "standard_event_schedule_hash",
        ),
        "plan_id": plan.get("plan_id"),
        "plan_fingerprint": build_plan_fingerprint(plan),
        "scheduling_evidence_hash": scheduling.get(
            "baseline_scheduling_evidence_hash"
        ),
    }
    for field, expected in completed_signature.items():
        if observed.get(field) != expected:
            raise CampaignIntegrityError(
                "Persisted replanning baseline disagrees with completed sibling "
                f"evidence for block {block_id}: {field}."
            )


def _recover_persisted_replanning_baselines(
    campaign: ResearchCampaign,
    completed_signatures: Mapping[str, Mapping[str, Any]],
) -> tuple[str, dict[str, dict[str, Any]]]:
    """Recover D baselines before claims, or explicitly select legacy mode.

    A formal campaign never silently recomputes a baseline after any sibling D
    case has completed.  The fixed shared reference is the authoritative source;
    absence or corruption is therefore an integrity failure before scheduling or
    simulation starts.  Old non-formal development campaigns remain readable
    and use the historical process-local cache under an explicit label.
    """

    blocks = _registered_replanning_blocks(campaign)
    config = campaign.manifest.get("config", {})
    config = dict(config) if isinstance(config, Mapping) else {}
    formal = config.get("formal_phase") is True
    contract = config.get("replanning_baseline_storage_contract")
    if not blocks:
        return "not_applicable", {}
    if contract in {None, ""}:
        if formal:
            raise CampaignIntegrityError(
                "Formal replanning campaign lacks the campaign-wide baseline "
                "storage contract."
            )
        return "legacy_process_local", {}
    if contract != REPLANNING_BASELINE_STORAGE_CONTRACT:
        raise CampaignIntegrityError(
            f"Unsupported replanning baseline storage contract: {contract!r}."
        )
    if campaign.manifest.get("shared_artifact_registry") is None:
        raise CampaignIntegrityError(
            "Campaign declares campaign_cas_v1 but lacks the shared artifact "
            "registry contract."
        )

    entries = campaign.shared_artifact_entries(REPLANNING_BASELINE_NAMESPACE)
    completed_block_ids = _completed_replanning_block_ids(campaign)
    unknown = sorted(set(entries) - set(blocks))
    if unknown and formal:
        raise CampaignIntegrityError(
            "Formal campaign contains unregistered replanning baseline keys: "
            + ", ".join(unknown)
        )

    recovered: dict[str, dict[str, Any]] = {}
    for block_id, parameters in blocks.items():
        if block_id not in entries:
            if (
                block_id in completed_signatures
                or block_id in completed_block_ids
            ):
                raise CampaignIntegrityError(
                    "Completed replanning sibling has no campaign-wide baseline "
                    f"reference for block {block_id}."
                )
            # No sibling has completed yet: the first claimant may compute and
            # atomically publish this block's deterministic M4 baseline.
            continue
        scheduling = _load_persisted_replanning_baseline(
            campaign,
            parameters,
        )
        completed = completed_signatures.get(block_id)
        if completed is not None:
            _validate_completed_replanning_signature(
                block_id,
                scheduling,
                completed,
            )
        recovered[block_id] = scheduling
    return REPLANNING_BASELINE_STORAGE_CONTRACT, recovered


def _validate_campaign_replanning_storage(
    campaign: ResearchCampaign,
    parameters: Mapping[str, Any],
    scheduling: Mapping[str, Any],
) -> None:
    """Require a scheduling result to match its registered CAS baseline."""

    if (
        scheduling.get("baseline_storage_source")
        != REPLANNING_BASELINE_STORAGE_CONTRACT
    ):
        raise CampaignIntegrityError(
            "Replanning scheduling result is not bound to campaign_cas_v1."
        )
    persisted = _load_persisted_replanning_baseline(campaign, parameters)
    proposed_plan = scheduling.get("best_plan")
    proposed_plan = (
        dict(proposed_plan) if isinstance(proposed_plan, Mapping) else {}
    )
    persisted_plan = persisted.get("best_plan")
    persisted_plan = (
        dict(persisted_plan) if isinstance(persisted_plan, Mapping) else {}
    )
    comparisons = {
        "plan_id": (
            proposed_plan.get("plan_id"),
            persisted_plan.get("plan_id"),
        ),
        "plan_fingerprint": (
            build_plan_fingerprint(proposed_plan),
            build_plan_fingerprint(persisted_plan),
        ),
        "scheduling_evidence_hash": (
            scheduling.get("baseline_scheduling_evidence_hash"),
            persisted.get("baseline_scheduling_evidence_hash"),
        ),
        "artifact_reference": (
            scheduling.get("baseline_artifact_reference"),
            persisted.get("baseline_artifact_reference"),
        ),
        "artifact_content_sha256": (
            scheduling.get("baseline_artifact_content_sha256"),
            persisted.get("baseline_artifact_content_sha256"),
        ),
    }
    for field, (observed, expected) in comparisons.items():
        if observed != expected or expected in {None, ""}:
            raise CampaignIntegrityError(
                "Replanning scheduling result does not match the registered "
                f"baseline: {field}."
            )


def _apply_replanning_pairing_integrity(
    summary: dict[str, Any],
    registry: dict[str, dict[str, Any]],
) -> None:
    """Require every D policy in one scenario block to consume one M4 plan."""

    if summary.get("treatment_family") != "replanning":
        return
    failures = list(summary.get("integrity_failures", []))
    block_id = str(summary.get("initial_plan_block_id") or "")
    if not block_id:
        failures.append("missing_replanning_initial_plan_block_id")
    signature = {
        "baseline_source": summary.get("replanning_baseline_source"),
        "dataset_hash": summary.get("dataset_hash"),
        "event_input_hash": summary.get("event_input_hash"),
        "standard_event_schedule_hash": summary.get(
            "standard_event_schedule_hash"
        ),
        "plan_id": summary.get("planning_plan_id"),
        "plan_fingerprint": summary.get("planning_plan_fingerprint"),
        "scheduling_evidence_hash": summary.get(
            "replanning_baseline_scheduling_evidence_hash"
        ),
    }
    required = {
        "baseline_source": "frozen_M4_mock",
        "dataset_hash": summary.get("dataset_hash"),
        "event_input_hash": summary.get("event_input_hash"),
        "standard_event_schedule_hash": summary.get(
            "standard_event_schedule_hash"
        ),
    }
    for name, expected in required.items():
        if signature.get(name) != expected or expected in {None, ""}:
            failures.append(f"invalid_replanning_pair_signature:{name}")
    for name in ("plan_id", "plan_fingerprint", "scheduling_evidence_hash"):
        if not signature.get(name):
            failures.append(f"invalid_replanning_pair_signature:{name}")
    if block_id:
        existing = registry.get(block_id)
        if existing is None and not failures:
            registry[block_id] = signature
        elif existing is not None:
            for name, expected in existing.items():
                if signature.get(name) != expected:
                    failures.append(
                        f"paired_replanning_baseline_mismatch:{name}"
                    )
    summary["replanning_pair_signature"] = signature
    summary["replanning_pair_verified"] = not failures
    summary["integrity_failures"] = sorted(set(failures))
    summary["valid_completed_case"] = not failures
    summary["treatment_integrity_valid"] = not failures


def execute_campaign(
    campaign_root: str | Path,
    *,
    resume: bool = True,
    case_ids: Sequence[str] | None = None,
    executor: CaseExecutor | None = None,
    verify_environment: bool = True,
    repo_root: str | Path = ".",
    stop_on_error: bool = False,
) -> dict[str, Any]:
    """Execute registered cases and preserve all failures for later resume."""

    campaign = ResearchCampaign(campaign_root)
    manifest = campaign.manifest
    config = manifest.get("config", {})
    data_paths = _campaign_data_paths(campaign)
    if verify_environment:
        if config.get("formal_phase") and _tracked_worktree_dirty(Path(repo_root)):
            raise CampaignIntegrityError(
                "Formal campaigns require a clean tracked worktree so the Git commit "
                "identifies the executed source exactly."
            )
        campaign.verify_environment(
            config=config,
            data_paths=data_paths,
            repo_root=repo_root,
        )
    runtime_evidence: dict[str, Any] | None = None
    runtime_contract_expected = config.get("research_runtime_fingerprint")
    runtime_check_required = bool(
        executor is None
        or config.get("formal_phase") is True
        or runtime_contract_expected
    )
    if runtime_check_required:
        # Every production research treatment uses the strict CP-SAT candidate,
        # directly or through the frozen M4 replanning baseline.  Check this
        # before claim_case so a wrong interpreter cannot create a misleading
        # failed attempt whose root dependency error is hidden downstream.
        try:
            runtime_evidence = require_ortools_runtime()
        except ResearchRuntimeDependencyError as exc:
            raise CampaignIntegrityError(str(exc)) from exc
        if runtime_contract_expected:
            observed_runtime_fingerprint = runtime_evidence.get(
                "runtime_contract_fingerprint"
            )
            if observed_runtime_fingerprint != runtime_contract_expected:
                raise CampaignIntegrityError(
                    "Campaign research runtime mismatch before case claim: "
                    f"expected={runtime_contract_expected}; "
                    f"observed={observed_runtime_fingerprint}."
                )
        elif config.get("formal_phase") is True:
            raise CampaignIntegrityError(
                "Formal campaign manifest is missing its preregistered research "
                "runtime fingerprint; create a new campaign in .venv-research."
            )
    selected = set(case_ids or campaign.case_ids())
    unknown = sorted(selected - set(campaign.case_ids()))
    if unknown:
        raise KeyError(f"Unregistered case_id(s): {', '.join(unknown)}")
    counts = {"completed": 0, "skipped": 0, "failed": 0}
    failures: list[dict[str, str]] = []
    replanning_baselines = _load_completed_replanning_baselines(campaign)
    baseline_storage_mode, recovered_replanning_baselines = (
        _recover_persisted_replanning_baselines(
            campaign,
            replanning_baselines,
        )
    )
    if executor is None:
        adapter: CaseExecutor = ProductionCaseExecutor(
            campaign=(
                campaign
                if baseline_storage_mode
                == REPLANNING_BASELINE_STORAGE_CONTRACT
                else None
            ),
            recovered_replanning_baselines=recovered_replanning_baselines,
        )
    else:
        # Custom executors are an explicit injection boundary used by smoke
        # tests and external runners; do not silently alter their semantics.
        adapter = executor

    for case in campaign.iter_case_specs():
        case_id = str(case["case_id"])
        if case_id not in selected:
            continue
        claim = campaign.claim_case(case_id, resume=resume)
        if claim.should_skip:
            counts["skipped"] += 1
            continue
        assert claim.attempt_id is not None and claim.attempt_dir is not None
        output_dir = campaign.attempt_output_dir(case_id, claim.attempt_id)
        runtime_output = output_dir / "runtime"
        scheduling_output = runtime_output / "scheduling"
        simulation_output = runtime_output / "simulation"
        scheduling_output.mkdir(parents=True, exist_ok=True)
        simulation_output.mkdir(parents=True, exist_ok=True)
        run_id = (
            f"{manifest['campaign_id']}__{case_id}__{claim.attempt_id}"
        )
        started = time.perf_counter()
        produced_paths: list[Path] = []
        try:
            support_stage = campaign.begin_stage(
                case_id,
                claim.attempt_id,
                "support_check",
                input_payload=_parameters(case),
            )
            capability = treatment_capability(
                str(_parameters(case)["treatment_id"]),
                ablated_roles=tuple(
                    _parameters(case).get("ablated_agent_roles", ())
                ),
            )
            if not capability.supported:
                support_stage.fail(
                    UnsupportedTreatmentError(capability.reason or "unsupported"),
                    metadata=capability.to_dict(),
                )
                raise UnsupportedTreatmentError(
                    capability.reason or f"{capability.treatment_id} is unsupported"
                )
            support_metadata = capability.to_dict()
            if runtime_evidence is not None:
                support_metadata["research_runtime"] = runtime_evidence
            support_stage.complete(metadata=support_metadata)

            schedule_stage = campaign.begin_stage(
                case_id,
                claim.attempt_id,
                (
                    "langgraph_workflow"
                    if (
                        capability.family in {"collaboration", "debate"}
                        and capability.treatment_id != "M0"
                    )
                    else "algorithm_scheduling"
                ),
                input_payload={
                    "case": _parameters(case),
                    "evaluation_weight_hash": config.get("evaluation_weight_hash"),
                },
            )
            schedule_started = time.perf_counter()
            try:
                scheduling = adapter.run_scheduling(
                    case,
                    scheduling_output,
                    run_id,
                )
            except Exception as exc:
                schedule_stage.fail(
                    exc,
                    metadata={
                        "duration_seconds_measured": (
                            time.perf_counter() - schedule_started
                        )
                    },
                )
                raise
            schedule_seconds = time.perf_counter() - schedule_started
            schedule_path = output_dir / "scheduling_result.artifact-ref.json"
            campaign.write_json_artifact(
                schedule_path,
                sanitize_for_persistence(to_jsonable(scheduling)),
                overwrite=False,
            )
            produced_paths.append(schedule_path)
            if not scheduling.get("success"):
                workflow = scheduling.get("workflow_state")
                workflow = workflow if isinstance(workflow, Mapping) else {}
                root_errors = workflow.get("errors", [])
                root_errors = (
                    [str(item) for item in root_errors if str(item).strip()]
                    if isinstance(root_errors, list)
                    else []
                )
                failure_message = "Production scheduling returned success=false"
                if root_errors:
                    failure_message = f"{failure_message}: {' | '.join(root_errors)}"
                schedule_stage.fail(
                    TreatmentIntegrityError(failure_message),
                    metadata={
                        "duration_seconds_measured": schedule_seconds,
                        "root_errors": root_errors,
                    },
                )
                raise TreatmentIntegrityError(failure_message)
            if (
                _parameters(case).get("treatment_family") == "replanning"
                and baseline_storage_mode
                == REPLANNING_BASELINE_STORAGE_CONTRACT
            ):
                try:
                    _validate_campaign_replanning_storage(
                        campaign,
                        _parameters(case),
                        scheduling,
                    )
                except Exception as exc:
                    schedule_stage.fail(
                        exc,
                        metadata={
                            "duration_seconds_measured": schedule_seconds,
                            "replanning_baseline_storage_source": scheduling.get(
                                "baseline_storage_source"
                            ),
                        },
                    )
                    raise
            scheduling_outputs = [schedule_path]
            baseline_reference = scheduling.get(
                "baseline_artifact_reference"
            )
            if baseline_reference:
                if (
                    scheduling.get("baseline_storage_source")
                    != REPLANNING_BASELINE_STORAGE_CONTRACT
                ):
                    raise CampaignIntegrityError(
                        "Replanning baseline reference is present without the "
                        "campaign_cas_v1 storage contract."
                    )
                baseline_reference_path = (
                    campaign.root / str(baseline_reference)
                ).resolve()
                expected_reference_path = _replanning_baseline_reference_path(
                    campaign,
                    str(
                        _parameters(case).get("initial_plan_block_id") or ""
                    ),
                )
                if baseline_reference_path != expected_reference_path:
                    raise CampaignIntegrityError(
                        "Scheduling baseline reference does not match the fixed "
                        "initial-plan block path."
                    )
                # Anchor the shared reference in the scheduling checkpoint and
                # final completion record.  If simulation later fails, the
                # reusable baseline remains independently sealed and verifiable.
                scheduling_outputs.append(baseline_reference_path)
                produced_paths.append(baseline_reference_path)
            schedule_stage.complete(
                output_paths=scheduling_outputs,
                metadata={
                    "duration_seconds_measured": schedule_seconds,
                    "runtime_artifact_compaction": "deferred_until_simulation_consumed_schedule",
                    "replanning_baseline_storage_source": scheduling.get(
                        "baseline_storage_source"
                    ),
                    "replanning_baseline_artifact_reference": baseline_reference,
                },
            )

            simulation_stage = campaign.begin_stage(
                case_id,
                claim.attempt_id,
                "simulation",
                input_payload={
                    "plan_id": _nested(
                        scheduling,
                        "best_plan",
                        "plan_id",
                    ),
                    "treatment_id": capability.treatment_id,
                },
            )
            simulation_started = time.perf_counter()
            try:
                simulation = adapter.run_simulation(
                    case,
                    simulation_output,
                    scheduling,
                    run_id,
                )
            except Exception as exc:
                simulation_stage.fail(
                    exc,
                    metadata={
                        "duration_seconds_measured": (
                            time.perf_counter() - simulation_started
                        )
                    },
                )
                raise
            simulation_seconds = time.perf_counter() - simulation_started
            simulation_summary_path = (
                output_dir / "simulation_result.artifact-ref.json"
            )
            campaign.write_json_artifact(
                simulation_summary_path,
                sanitize_for_persistence(to_jsonable(simulation)),
                overwrite=False,
            )
            produced_paths.append(simulation_summary_path)
            if not simulation.get("success"):
                simulation_stage.fail(
                    TreatmentIntegrityError("Simulation returned success=false"),
                    metadata={"duration_seconds_measured": simulation_seconds},
                )
                raise TreatmentIntegrityError("Simulation returned success=false")
            simulation_stage.complete(
                output_paths=[simulation_summary_path],
                metadata={"duration_seconds_measured": simulation_seconds},
            )

            # The simulation has now consumed the in-memory scheduling result.
            # Only at this boundary may runtime JSON files be replaced by CAS
            # references; doing so earlier could invalidate a production path
            # embedded in the scheduling payload.  The compacted runtime tree
            # is sealed by the completion checkpoint below.
            compacted_runtime = campaign.compact_json_tree(runtime_output)

            summary = build_result_summary(
                case,
                scheduling,
                simulation,
                run_id=run_id,
                evaluation_weight_hash=str(
                    config.get("evaluation_weight_hash", "")
                ),
                expected_energy_contract=(
                    config.get("expected_energy_contract")
                    if isinstance(
                        config.get("expected_energy_contract"), Mapping
                    )
                    else None
                ),
                duration_seconds=time.perf_counter() - started,
                scheduling_seconds=schedule_seconds,
                simulation_seconds=simulation_seconds,
            )
            summary["artifact_storage"] = _artifact_storage_evidence(
                campaign,
                primary_reference_paths=(schedule_path, simulation_summary_path),
                compacted_runtime=compacted_runtime,
            )
            _apply_replanning_pairing_integrity(
                summary,
                replanning_baselines,
            )
            summary_path = output_dir / "case_evidence.artifact-ref.json"
            campaign.write_json_artifact(
                summary_path,
                sanitize_for_persistence(to_jsonable(summary)),
                overwrite=False,
            )
            produced_paths.extend([summary_path, runtime_output])
            if not summary["treatment_integrity_valid"]:
                raise TreatmentIntegrityError(
                    "; ".join(summary["integrity_failures"])
                )
            campaign.complete_attempt(
                case_id,
                claim.attempt_id,
                result_summary=summary,
                output_paths=produced_paths,
            )
            counts["completed"] += 1
        except Exception as exc:
            # No downstream consumer will run after this boundary.  Compact
            # any large JSON already emitted by a failed scheduling/simulation
            # attempt so preserved failures do not recreate the original
            # multi-gigabyte storage problem.  The primary execution error is
            # never replaced by a secondary compaction error.
            compaction_failure: str | None = None
            try:
                campaign.compact_json_tree(runtime_output)
            except Exception as storage_exc:
                compaction_failure = (
                    f"{type(storage_exc).__name__}: "
                    f"{sanitize_for_persistence(str(storage_exc))}"
                )
            campaign.fail_attempt(
                case_id,
                claim.attempt_id,
                exc,
                result_summary={
                    "run_id": run_id,
                    "treatment_id": _parameters(case).get("treatment_id"),
                    "failure_type": type(exc).__name__,
                    "duration_seconds": round(time.perf_counter() - started, 6),
                    "artifact_compaction_failure": compaction_failure,
                },
            )
            counts["failed"] += 1
            failures.append(
                {
                    "case_id": case_id,
                    "error_type": type(exc).__name__,
                    "error": str(sanitize_for_persistence(str(exc))),
                }
            )
            if stop_on_error:
                break
    summary = campaign.rebuild_summary()
    return {
        "campaign_id": manifest["campaign_id"],
        "execution_counts": counts,
        "failures": failures,
        "campaign_status_counts": summary["status_counts"],
        "mechanism_delivery_summary": _mechanism_delivery_summary(
            summary.get("completed_cases", [])
        ),
    }


def _mechanism_delivery_summary(
    completed_cases: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Report, but do not manufacture, cohort-level debate delivery.

    Safe cases may legitimately produce a closed Round-2 no-op.  The thesis
    mechanism claim is nevertheless withheld unless at least one preregistered
    pressure-profile G4/G5 case both consumes debate guidance and changes the
    plan.  The final-phase freeze gate can enforce this recorded flag once the
    full cohort is terminal.
    """

    rows: list[dict[str, Any]] = []
    for case in completed_cases:
        summary = case.get("result_summary", {})
        if not isinstance(summary, Mapping):
            continue
        if summary.get("observed_debate_treatment_id") not in {"G4", "G5"}:
            continue
        rows.append(
            {
                "case_id": str(case.get("case_id") or summary.get("case_id") or ""),
                "profile_id": str(summary.get("profile_id") or ""),
                "delivered": summary.get("debate_mechanism_delivery") is True,
                "changed": (
                    summary.get(
                        "debate_mechanism_delivery_with_plan_change"
                    )
                    is True
                ),
                "no_compromise_audited": (
                    summary.get(
                        "debate_native_round2_no_compromise_audited"
                    )
                    is True
                ),
            }
        )
    stress_rows = [
        row for row in rows if row["profile_id"] in MECHANISM_STRESS_PROFILES
    ]
    delivered = [row for row in stress_rows if row["delivered"]]
    changed = [row for row in stress_rows if row["changed"]]
    gate_evaluable = bool(stress_rows)
    gate_passed = bool(changed) if gate_evaluable else False
    return {
        "schema_version": "mechanism_delivery_summary_v1",
        "preregistered_stress_profiles": list(MECHANISM_STRESS_PROFILES),
        "g4_g5_completed_case_count": len(rows),
        "stress_case_count": len(stress_rows),
        "stress_delivery_case_count": len(delivered),
        "stress_plan_change_case_count": len(changed),
        "stress_no_compromise_case_count": sum(
            1 for row in stress_rows if row["no_compromise_audited"]
        ),
        "stress_delivery_rate": (
            len(delivered) / len(stress_rows) if stress_rows else None
        ),
        "stress_plan_change_rate": (
            len(changed) / len(stress_rows) if stress_rows else None
        ),
        "delivered_case_ids": [row["case_id"] for row in delivered],
        "changed_case_ids": [row["case_id"] for row in changed],
        "final_phase_gate_policy": (
            "at_least_one_preregistered_stress_case_consumed_guidance_"
            "and_changed_plan"
        ),
        "final_phase_gate_evaluable": gate_evaluable,
        "final_phase_gate_passed": gate_passed,
        "mechanism_claim_status": (
            "delivery_with_plan_change_observed"
            if gate_passed
            else "not_demonstrated"
            if gate_evaluable
            else "not_evaluable_no_completed_stress_case"
        ),
    }


def build_result_summary(
    case: Mapping[str, Any],
    scheduling: Mapping[str, Any],
    simulation: Mapping[str, Any],
    *,
    run_id: str,
    evaluation_weight_hash: str,
    expected_energy_contract: Mapping[str, Any] | None = None,
    duration_seconds: float,
    scheduling_seconds: float,
    simulation_seconds: float,
) -> dict[str, Any]:
    """Build one analysis record whose required evidence is fail-closed."""

    parameters = _parameters(case)
    plan = scheduling.get("best_plan")
    plan = dict(plan) if isinstance(plan, Mapping) else {}
    plan_metrics = (
        dict(plan.get("metrics", {}))
        if isinstance(plan.get("metrics"), Mapping)
        else {}
    )
    simulation_payload = simulation.get("result")
    simulation_payload = (
        dict(simulation_payload)
        if isinstance(simulation_payload, Mapping)
        else {}
    )
    simulation_metrics = (
        dict(simulation_payload.get("metrics", {}))
        if isinstance(simulation_payload.get("metrics"), Mapping)
        else {}
    )
    task_metrics = (
        dict(simulation_payload.get("task_metrics", {}))
        if isinstance(simulation_payload.get("task_metrics"), Mapping)
        else {}
    )
    energy_metrics = (
        dict(simulation_payload.get("energy_metrics", {}))
        if isinstance(simulation_payload.get("energy_metrics"), Mapping)
        else {}
    )
    deadline_metrics = (
        dict(simulation_payload.get("deadline_metrics", {}))
        if isinstance(simulation_payload.get("deadline_metrics"), Mapping)
        else {}
    )
    conflict_metrics = (
        dict(simulation_payload.get("runtime_conflict_report", {}))
        if isinstance(
            simulation_payload.get("runtime_conflict_report"), Mapping
        )
        else {}
    )
    quality_metrics = (
        dict(simulation_payload.get("quality_report", {}))
        if isinstance(simulation_payload.get("quality_report"), Mapping)
        else {}
    )
    simulation_config = (
        dict(simulation.get("config", {}))
        if isinstance(simulation.get("config"), Mapping)
        else {}
    )
    workflow = scheduling.get("workflow_state")
    workflow = dict(workflow) if isinstance(workflow, Mapping) else {}
    workflow_metadata = (
        dict(workflow.get("metadata", {}))
        if isinstance(workflow.get("metadata"), Mapping)
        else {}
    )
    configured_treatment = scheduling.get("configured_experiment_treatment")
    if not isinstance(configured_treatment, Mapping):
        configured_treatment = workflow_metadata.get("experiment_treatment")
    configured_treatment = (
        dict(configured_treatment)
        if isinstance(configured_treatment, Mapping)
        else {}
    )
    debate = (
        dict(workflow.get("a2a_debate", {}))
        if isinstance(workflow.get("a2a_debate"), Mapping)
        else {}
    )
    optimization_trace = (
        dict(workflow.get("optimization_trace", {}))
        if isinstance(workflow.get("optimization_trace"), Mapping)
        else {}
    )
    optimization_rounds = (
        list(optimization_trace.get("rounds", []))
        if isinstance(optimization_trace.get("rounds"), list)
        else []
    )
    compromise_evidence = _compromise_proposal_evidence(
        debate,
        optimization_trace,
    )
    native_round2_compromise_evidence = _compromise_proposal_evidence(
        debate,
        optimization_trace,
        proposal_scope="native_round2",
    )
    derived_compromise_evidence = _compromise_proposal_evidence(
        debate,
        optimization_trace,
        proposal_scope="post_judge_derived",
    )
    observed_debate_treatment = str(debate.get("treatment_id") or "")
    mechanism_evidence = (
        native_round2_compromise_evidence
        if observed_debate_treatment == "G4"
        else compromise_evidence
    )
    no_compromise_audit_failures: list[str] = []
    no_compromise_audited = bool(
        not native_round2_compromise_evidence["proposed_count"]
        and observed_debate_treatment in {"G4", "G5"}
        and _validate_round2_no_compromise_contract(
            observed_debate_treatment,
            debate,
            no_compromise_audit_failures,
        )
    )
    mechanism_proposed = bool(mechanism_evidence["proposed_count"])
    mechanism_consumed = bool(mechanism_evidence["consumed_count"])
    # ``change_observed`` proves only that a regenerated candidate differed.
    # It is not evidence that the changed candidate survived quality-gate
    # adoption and became the final plan.  Keep the candidate-level signal for
    # diagnostics, but use only the fingerprint- and final-plan-bound count for
    # the formal mechanism-delivery claim.
    mechanism_candidate_changed = bool(mechanism_evidence["changed_count"])
    mechanism_final_changed = bool(
        mechanism_evidence["adopted_with_final_plan_change_count"]
    )
    accepted_parameter_directive_count = sum(
        len(item.get("accepted_parameter_directives", []))
        for item in optimization_rounds
        if isinstance(item, Mapping)
        and isinstance(item.get("accepted_parameter_directives"), list)
    )
    accepted_structural_action_count = sum(
        len(item.get("accepted_structural_actions", []))
        for item in optimization_rounds
        if isinstance(item, Mapping)
        and isinstance(item.get("accepted_structural_actions"), list)
    )
    applied_structural_action_count = sum(
        int(
            (
                item.get("structural_action_report", {})
                if isinstance(item.get("structural_action_report"), Mapping)
                else {}
            ).get("accepted_action_count", 0)
            or 0
        )
        for item in optimization_rounds
        if isinstance(item, Mapping)
    )
    contribution_report = (
        dict(workflow.get("agent_contribution_report", {}))
        if isinstance(workflow.get("agent_contribution_report"), Mapping)
        else {}
    )
    llm = _llm_evidence(
        workflow,
        str(parameters.get("run_mode")),
        configured_treatment=configured_treatment,
        expected_run_id=run_id,
    )
    actual_by_wave = plan_metrics.get("actual_strategy_by_wave", {})
    actual_values = sorted(
        {
            str(value)
            for value in (
                actual_by_wave.values()
                if isinstance(actual_by_wave, Mapping)
                else ()
            )
        }
    )
    actual_strategy = str(
        plan_metrics.get("actual_strategy")
        or plan.get("strategy_name")
        or ""
    )
    if not actual_values and actual_strategy:
        actual_values = [actual_strategy]
    requested_strategy = scheduling.get("requested_strategy")
    fallback = bool(
        requested_strategy
        and (
            actual_strategy != requested_strategy
            or any(value != requested_strategy for value in actual_values)
        )
    )
    integrity_failures: list[str] = []
    registered_energy_contract = dict(
        expected_energy_contract or build_expected_energy_contract()
    )
    registered_contract_hash = str(
        registered_energy_contract.get("contract_hash") or ""
    )
    contract_payload = dict(registered_energy_contract)
    contract_payload.pop("contract_hash", None)
    if not registered_contract_hash:
        integrity_failures.append("missing_expected_energy_contract_hash")
    elif hash_json(contract_payload) != registered_contract_hash:
        integrity_failures.append("expected_energy_contract_hash_mismatch")
    if parameters.get("support_status") != "supported":
        integrity_failures.append("preregistered_treatment_unsupported")
    if requested_strategy and fallback:
        integrity_failures.append(
            f"strategy_fallback:{requested_strategy}->{actual_strategy or actual_values}"
        )
    run_mode = str(parameters.get("run_mode"))
    if run_mode in {"fast_real", "full_real"} and not llm["real_run_valid"]:
        integrity_failures.append("real_llm_contract_not_satisfied")
    if (
        str(parameters.get("treatment_family")) in {"collaboration", "debate"}
        and run_mode == "mock"
        and llm["real_api_call_count"] > 0
    ):
        integrity_failures.append("mock_treatment_observed_real_api_call")
    if str(parameters.get("treatment_family")) == "debate":
        observed_debate_treatment = str(debate.get("treatment_id") or "")
        if observed_debate_treatment != str(parameters.get("treatment_id")):
            integrity_failures.append(
                "debate_treatment_mismatch:"
                f"{parameters.get('treatment_id')}->{observed_debate_treatment or 'missing'}"
            )
        _validate_debate_treatment_contract(
            str(parameters.get("treatment_id")),
            debate,
            integrity_failures,
        )
        if str(parameters.get("treatment_id")) == "G0":
            _validate_g0_workflow_contract(
                workflow,
                debate,
                configured_treatment,
                integrity_failures,
            )
    elif str(parameters.get("treatment_id")) == "M4":
        observed_debate_treatment = str(debate.get("treatment_id") or "")
        if observed_debate_treatment != "G5":
            integrity_failures.append(
                "M4_complete_debate_treatment_mismatch:"
                f"{observed_debate_treatment or 'missing'}"
            )
        _validate_debate_treatment_contract(
            "G5",
            debate,
            integrity_failures,
        )
    _validate_optimization_treatment_contract(
        str(parameters.get("treatment_id")),
        debate,
        optimization_trace,
        integrity_failures,
    )
    _validate_optimization_trace_treatment_binding(
        configured_treatment,
        optimization_trace,
        integrity_failures,
    )
    _validate_formal_zero_proposal_contract(
        optimization_trace,
        integrity_failures,
    )
    _validate_advisor_proposal_lifecycle(
        configured_treatment,
        optimization_trace,
        integrity_failures,
    )
    _validate_judge_execution_guidance_contract(
        workflow,
        optimization_trace,
        integrity_failures,
    )
    if str(parameters.get("treatment_id")) == "M1":
        enabled_roles = set(
            configured_treatment.get("enabled_agent_roles", ())
            if isinstance(configured_treatment, Mapping)
            else ()
        )
        if enabled_roles != {AgentRole.DISPATCHER.value}:
            integrity_failures.append(
                "M1_not_pure_dispatcher:"
                + ",".join(sorted(str(role) for role in enabled_roles))
            )
        if configured_treatment.get("optimization_advisor_enabled") is not False:
            integrity_failures.append("M1_optimization_advisor_not_disabled")
        if llm.get("optimization_advisor_source") not in {
            None,
            "",
            "disabled_by_experiment_treatment",
        }:
            integrity_failures.append("M1_observed_optimization_advisor_execution")
        _validate_m1_direct_proposal_contract(
            workflow,
            optimization_trace,
            integrity_failures,
        )

    ablated_components = tuple(
        str(item)
        for item in (
            parameters.get("ablated_components")
            or parameters.get("ablated_agent_roles", ())
        )
    )
    observed_role_ablation = (
        dict(workflow_metadata.get("observed_role_ablation", {}))
        if isinstance(workflow_metadata.get("observed_role_ablation"), Mapping)
        else {}
    )
    for component in ablated_components:
        if component == "optimization_advisor":
            if configured_treatment.get("optimization_advisor_enabled") is not False:
                integrity_failures.append(
                    "optimization_advisor_ablation_not_configured"
                )
        elif component == "parameter_validator":
            if configured_treatment.get("parameter_validator_enabled") is not False:
                integrity_failures.append(
                    "parameter_validator_ablation_not_configured"
                )
        elif observed_role_ablation.get(component) != (
            "skipped_before_agent_execution"
        ):
            integrity_failures.append(
                f"role_ablation_not_observed:{component}"
            )
    observed_weight_hash = _observed_evaluation_weight_hash(
        workflow,
        plan_metrics,
    )
    observed_weights = (
        dict(plan_metrics.get("game_scoring_weights", {}))
        if isinstance(plan_metrics.get("game_scoring_weights"), Mapping)
        else {}
    )
    if not observed_weight_hash:
        integrity_failures.append("missing_observed_evaluation_weight_hash")
    elif observed_weight_hash != evaluation_weight_hash:
        integrity_failures.append("evaluation_weight_hash_changed")
    if not observed_weights:
        integrity_failures.append("missing_observed_evaluation_weights")
    elif hash_json(observed_weights) != observed_weight_hash:
        integrity_failures.append("observed_evaluation_weight_evidence_mismatch")
    if not plan_metrics.get("game_scoring_evidence_schema_version"):
        integrity_failures.append("missing_game_scoring_evidence_schema_version")
    if not plan_metrics.get("game_scoring_evidence_schema_hash"):
        integrity_failures.append("missing_game_scoring_evidence_schema_hash")
    if not plan:
        integrity_failures.append("missing_best_plan")
    if not simulation_payload:
        integrity_failures.append("missing_simulation_result")
    dynamic_event_evidence: dict[str, Any] = {}
    if str(parameters.get("treatment_family")) == "replanning":
        try:
            _validate_replanning_baseline_scheduling(parameters, scheduling)
        except TreatmentIntegrityError as exc:
            integrity_failures.extend(
                f"replanning_baseline_contract:{item.strip()}"
                for item in str(exc).split(";")
                if item.strip()
            )
        dynamic_event_evidence = _dynamic_event_evidence(
            parameters,
            simulation_payload,
            simulation_config,
            integrity_failures,
        )

    planning_plan_id = _required_text(
        plan.get("plan_id"),
        "planning_plan_id",
        integrity_failures,
    )
    planning_fingerprint_layers = plan_fingerprint_layers(plan)
    planning_fingerprint = planning_fingerprint_layers[
        "execution_fingerprint"
    ]
    if not planning_fingerprint:
        integrity_failures.append("missing_planning_plan_fingerprint")
    _validate_optimization_trace_plan_binding(
        workflow,
        optimization_trace,
        planning_plan_id=planning_plan_id,
        planning_plan_fingerprint=planning_fingerprint,
        failures=integrity_failures,
    )
    canonical_score = _required_number(
        plan_metrics,
        "canonical_score",
        "planning.canonical_score",
        integrity_failures,
    )
    hard_feasible_raw = plan_metrics.get("hard_constraint_feasible")
    if not isinstance(hard_feasible_raw, bool):
        integrity_failures.append("missing_planning_hard_constraint_feasible")
    hard_feasible = hard_feasible_raw is True

    planning_objectives = (
        dict(plan_metrics.get("game_objective_details", {}))
        if isinstance(plan_metrics.get("game_objective_details"), Mapping)
        else {}
    )
    planning_deadline = (
        dict(
            _nested(
                planning_objectives,
                "deadline_satisfaction",
                "raw_value",
            )
            or {}
        )
        if isinstance(
            _nested(
                planning_objectives,
                "deadline_satisfaction",
                "raw_value",
            ),
            Mapping,
        )
        else {}
    )
    planning_task_fields = {
        "planning_assigned_task_count": _required_number(
            plan_metrics,
            "assigned_task_count",
            "planning.assigned_task_count",
            integrity_failures,
        ),
        "planning_unassigned_task_count": _required_number(
            plan_metrics,
            "unassigned_task_count",
            "planning.unassigned_task_count",
            integrity_failures,
        ),
        "planning_path_planned_count": _required_number(
            plan_metrics,
            "path_planned_count",
            "planning.path_planned_count",
            integrity_failures,
        ),
        "planning_path_failed_count": _required_number(
            plan_metrics,
            "path_failed_count",
            "planning.path_failed_count",
            integrity_failures,
        ),
    }
    planning_deadline_fields = {
        "planning_deadline_evaluated_task_count": _required_number(
            planning_deadline,
            "evaluated",
            "planning.deadline.evaluated",
            integrity_failures,
        ),
        "planning_on_time_task_count": _required_number(
            planning_deadline,
            "on_time",
            "planning.deadline.on_time",
            integrity_failures,
        ),
        "planning_average_lateness": _required_number(
            planning_deadline,
            "average_lateness",
            "planning.deadline.average_lateness",
            integrity_failures,
        ),
        "planning_average_lateness_all_tasks": _required_number(
            planning_deadline,
            "average_lateness_all_tasks",
            "planning.deadline.average_lateness_all_tasks",
            integrity_failures,
        ),
        "planning_average_lateness_late_tasks": _required_number(
            planning_deadline,
            "average_lateness_late_tasks",
            "planning.deadline.average_lateness_late_tasks",
            integrity_failures,
        ),
        "planning_on_time_rate": _required_number(
            planning_deadline,
            "on_time_rate",
            "planning.deadline.on_time_rate",
            integrity_failures,
        ),
        "planning_deadline_utility": _required_number(
            planning_deadline,
            "deadline_utility",
            "planning.deadline.deadline_utility",
            integrity_failures,
        ),
        "planning_deadline_satisfaction_normalized": _required_number(
            planning_objectives.get("deadline_satisfaction", {}),
            "normalized_value",
            "planning.deadline.normalized_value",
            integrity_failures,
        ),
    }
    planning_energy_fields = {
        "planning_minimum_battery": _planning_minimum_battery(plan),
        "planning_robots_below_warning_threshold": _required_number(
            plan_metrics,
            "energy_low_battery_robot_count",
            "planning.energy.low_battery_robot_count",
            integrity_failures,
        ),
        "planning_robots_below_critical_threshold": _required_number(
            plan_metrics,
            "energy_critical_robot_count",
            "planning.energy.critical_robot_count",
            integrity_failures,
        ),
        "planning_energy_infeasible_assignment_count": _required_number(
            plan_metrics,
            "energy_infeasible_assignment_count",
            "planning.energy.infeasible_assignment_count",
            integrity_failures,
        ),
        "planning_charging_decision_count": _required_number(
            plan_metrics,
            "charging_decision_count",
            "planning.energy.charging_decision_count",
            integrity_failures,
        ),
        "planning_queued_charging_request_count": _required_number(
            plan_metrics,
            "queue_for_charging_count",
            "planning.energy.queue_for_charging_count",
            integrity_failures,
        ),
    }
    planning_baseline = registered_energy_contract.get(
        "planning_baseline", {}
    )
    planning_model_evidence = _required_energy_model_evidence(
        plan_metrics.get("planning_energy_model"),
        evidence_path="planning.energy_model",
        expected=(
            planning_baseline
            if isinstance(planning_baseline, Mapping)
            else {}
        ),
        immutable_parameter_names=(
            "base_consumption_rate",
            "payload_consumption_rate",
            "turn_consumption_rate",
            "congestion_consumption_rate",
        ),
        failures=integrity_failures,
    )
    expected_scheduler = registered_energy_contract.get(
        "charging_scheduler_baseline", {}
    )
    expected_scheduler = (
        dict(expected_scheduler)
        if isinstance(expected_scheduler, Mapping)
        else {}
    )
    observed_scheduler = plan_metrics.get("charging_scheduler_parameters")
    observed_scheduler = (
        dict(observed_scheduler)
        if isinstance(observed_scheduler, Mapping)
        else {}
    )
    if not observed_scheduler:
        integrity_failures.append(
            "missing_runtime_metric:planning.charging_scheduler_parameters"
        )
    immutable_scheduler_fields = {
        "critical_battery_threshold",
        "enable_opportunity_charging",
        "opportunity_threshold",
        "near_charger_distance",
        "base_consumption_rate",
        "payload_consumption_rate",
        "turn_consumption_rate",
        "congestion_consumption_rate",
    }
    for name, expected_value in expected_scheduler.items():
        if name not in observed_scheduler:
            integrity_failures.append(
                "missing_runtime_metric:planning."
                f"charging_scheduler_parameters.{name}"
            )
            continue
        observed_value = observed_scheduler[name]
        if isinstance(expected_value, bool):
            if not isinstance(observed_value, bool):
                integrity_failures.append(
                    "invalid_runtime_metric:planning."
                    f"charging_scheduler_parameters.{name}"
                )
                continue
            matches = observed_value is expected_value
        else:
            expected_number = _number_or_none(expected_value)
            observed_number = _number_or_none(observed_value)
            if expected_number is None or observed_number is None:
                integrity_failures.append(
                    "invalid_runtime_metric:planning."
                    f"charging_scheduler_parameters.{name}"
                )
                continue
            matches = abs(observed_number - expected_number) <= 1e-12
        if name in immutable_scheduler_fields and not matches:
            integrity_failures.append(
                "charging_scheduler_parameter_drift:"
                f"{name}:{expected_value}->{observed_value}"
            )
    planning_charging_physics_policy = _required_text(
        plan_metrics.get("charging_physics_policy"),
        "planning.charging_physics_policy",
        integrity_failures,
    )
    expected_physics_policy = str(
        registered_energy_contract.get("physical_charging_policy") or ""
    )
    if (
        planning_charging_physics_policy is not None
        and planning_charging_physics_policy != expected_physics_policy
    ):
        integrity_failures.append(
            "charging_physics_policy_mismatch:"
            f"{expected_physics_policy}->{planning_charging_physics_policy}"
        )
    if planning_energy_fields["planning_minimum_battery"] is None:
        integrity_failures.append("missing_metric:planning.energy.minimum_battery")
    planning_conflict_fields = {
        "planning_traffic_conflict_count": _required_number(
            plan_metrics,
            "traffic_conflict_count",
            "planning.conflict.total",
            integrity_failures,
        ),
        "planning_vertex_conflict_count": _required_number(
            plan_metrics,
            "traffic_vertex_conflict_count",
            "planning.conflict.vertex",
            integrity_failures,
        ),
        "planning_edge_swap_conflict_count": _required_number(
            plan_metrics,
            "traffic_edge_conflict_count",
            "planning.conflict.edge_swap",
            integrity_failures,
        ),
        "planning_traffic_severity_score": _required_number(
            plan_metrics,
            "traffic_severity_score",
            "planning.conflict.severity",
            integrity_failures,
        ),
    }

    required_task_names = (
        "planned_tasks",
        "simulated_tasks",
        "completed_tasks",
        "failed_tasks",
        "unassigned_tasks",
        "inserted_runtime_tasks",
        "completion_rate",
    )
    required_deadline_names = (
        "total_task_count",
        "completed_task_count",
        "on_time_task_count",
        "late_task_count",
        "total_lateness",
        "average_lateness",
        "average_lateness_all_tasks",
        "average_lateness_late_tasks",
        "max_lateness",
        "deadline_evaluated_task_count",
        "on_time_rate",
        "deadline_utility",
        "deadline_satisfaction_normalized",
    )
    required_energy_names = (
        "minimum_battery",
        "robots_below_warning_threshold",
        "robots_below_critical_threshold",
        "energy_failure_count",
        "charging_action_count",
        "unserved_charging_request_count",
    )
    required_conflict_names = (
        "runtime_collision_events",
        "edge_swap_events",
        "runtime_narrow_aisle_capacity_events",
        "narrow_aisle_capacity_samples",
        "shared_resource_waits",
        "congestion_exposure_samples",
        "proximity_warnings",
        "duplicate_frame_samples_removed",
    )
    required_quality_names = (
        "actual_completion",
        "deadline_delay",
        "collision_count",
        "waiting_time",
        "energy_failure",
        "replan_success",
    )
    execution_task_fields = {
        f"execution_{name}": _required_number(
            task_metrics,
            name,
            f"execution.task_metrics.{name}",
            integrity_failures,
        )
        for name in required_task_names
    }
    execution_deadline_fields = {
        f"execution_{name}": _required_number(
            deadline_metrics,
            name,
            f"execution.deadline_metrics.{name}",
            integrity_failures,
        )
        for name in required_deadline_names
    }
    execution_energy_fields = {
        f"execution_{name}": _required_number(
            energy_metrics,
            name,
            f"execution.energy_metrics.{name}",
            integrity_failures,
        )
        for name in required_energy_names
    }
    execution_baseline = registered_energy_contract.get(
        "execution_baseline", {}
    )
    execution_model_evidence = _required_energy_model_evidence(
        energy_metrics.get("execution_energy_model"),
        evidence_path="execution.energy_model",
        expected=(
            execution_baseline
            if isinstance(execution_baseline, Mapping)
            else {}
        ),
        immutable_parameter_names=(
            "movement_energy_rate_per_edge",
            "idle_energy_rate_per_step",
        ),
        failures=integrity_failures,
    )
    charging_lifecycle_version = _required_text(
        energy_metrics.get("charging_request_lifecycle_version"),
        "execution.energy_metrics.charging_request_lifecycle_version",
        integrity_failures,
    )
    lifecycle_metric_sources = {
        "execution_initial_planned_charging_request_count": (
            "initial_planned_charging_request_count"
        ),
        "execution_adopted_replan_charging_request_count": (
            "adopted_replan_charging_request_count"
        ),
        "execution_effective_charging_request_count": (
            "effective_charging_request_count"
        ),
        "execution_executed_charging_request_count": (
            "executed_charging_action_count"
        ),
        "execution_cancelled_charging_request_count": (
            "cancelled_charging_request_count"
        ),
        "execution_charging_energy_shortfall_count": (
            "charging_energy_shortfall_count"
        ),
        "execution_charging_energy_shortfall_total": (
            "charging_energy_shortfall_total"
        ),
        "execution_orphan_charging_outcome_count": (
            "orphan_charging_outcome_count"
        ),
        "execution_duplicate_charging_action_declaration_count": (
            "duplicate_charging_action_declaration_count"
        ),
        "execution_charging_request_conservation_delta": (
            "charging_request_conservation_delta"
        ),
    }
    execution_charging_lifecycle_fields = {
        output_name: _required_number(
            energy_metrics,
            source_name,
            f"execution.energy_metrics.{source_name}",
            integrity_failures,
        )
        for output_name, source_name in lifecycle_metric_sources.items()
    }
    conservation_ok = energy_metrics.get(
        "charging_request_conservation_ok"
    )
    if not isinstance(conservation_ok, bool):
        integrity_failures.append(
            "missing_runtime_metric:execution.energy_metrics."
            "charging_request_conservation_ok"
        )
        conservation_ok = None
    elif conservation_ok is not True:
        integrity_failures.append("charging_request_lifecycle_not_conserved")
    lifecycle_records = energy_metrics.get("charging_request_lifecycle")
    if not isinstance(lifecycle_records, list):
        integrity_failures.append(
            "missing_runtime_metric:execution.energy_metrics."
            "charging_request_lifecycle"
        )
        lifecycle_records = []
    lifecycle_record_count = len(lifecycle_records)
    lifecycle_hash = hash_json(lifecycle_records)
    lifecycle_delta = execution_charging_lifecycle_fields[
        "execution_charging_request_conservation_delta"
    ]
    orphan_count = execution_charging_lifecycle_fields[
        "execution_orphan_charging_outcome_count"
    ]
    duplicate_count = execution_charging_lifecycle_fields[
        "execution_duplicate_charging_action_declaration_count"
    ]
    if lifecycle_delta is not None and abs(lifecycle_delta) > 1e-12:
        integrity_failures.append(
            f"charging_request_conservation_delta_nonzero:{lifecycle_delta}"
        )
    if orphan_count is not None and orphan_count > 0:
        integrity_failures.append(
            f"orphan_charging_outcomes_present:{int(orphan_count)}"
        )
    if duplicate_count is not None and duplicate_count > 0:
        integrity_failures.append(
            "duplicate_charging_action_declarations_present:"
            f"{int(duplicate_count)}"
        )
    effective_requests = execution_charging_lifecycle_fields[
        "execution_effective_charging_request_count"
    ]
    executed_requests = execution_charging_lifecycle_fields[
        "execution_executed_charging_request_count"
    ]
    cancelled_requests = execution_charging_lifecycle_fields[
        "execution_cancelled_charging_request_count"
    ]
    unserved_requests = execution_energy_fields[
        "execution_unserved_charging_request_count"
    ]
    if (
        effective_requests is not None
        and lifecycle_record_count != int(effective_requests)
    ):
        integrity_failures.append(
            "charging_request_lifecycle_record_count_mismatch:"
            f"{int(effective_requests)}->{lifecycle_record_count}"
        )
    if all(
        value is not None
        for value in (
            effective_requests,
            executed_requests,
            cancelled_requests,
            unserved_requests,
        )
    ) and abs(
        float(effective_requests)
        - float(executed_requests)
        - float(cancelled_requests)
        - float(unserved_requests)
    ) > 1e-12:
        integrity_failures.append("charging_request_lifecycle_count_mismatch")
    execution_conflict_fields = {
        f"execution_{name}": _required_number(
            conflict_metrics,
            name,
            f"execution.runtime_conflict_report.{name}",
            integrity_failures,
        )
        for name in required_conflict_names
    }
    terminal_contract_required = bool(
        _number_or_none(
            plan_metrics.get("terminal_egress_contract_version")
        )
        or plan_metrics.get("terminal_egress_required") is True
    )
    terminal_metric_names = (
        "planned_terminal_egress_count",
        "completed_terminal_egress_count",
        "failed_terminal_egress_count",
        "terminal_egress_completion_rate",
        "terminal_egress_movement_edges",
        "terminal_egress_plan_version_count",
        "terminal_egress_replan_count",
        "parked_robot_count",
        "legacy_hold_in_place_robot_count",
    )
    execution_terminal_fields = {
        f"execution_{name}": (
            _required_number(
                simulation_metrics,
                name,
                f"execution.metrics.{name}",
                integrity_failures,
            )
            if terminal_contract_required
            else _number_or_none(simulation_metrics.get(name))
        )
        for name in terminal_metric_names
    }
    execution_runtime_fields = {
        "execution_total_time_steps": _number_or_none(
            simulation_metrics.get("total_time_steps")
        ),
        "execution_effective_end_time": _number_or_none(
            simulation_metrics.get("effective_end_time")
        ),
        "execution_early_stop_reason": simulation_metrics.get(
            "early_stop_reason"
        ),
    }
    execution_quality_fields = {
        f"execution_quality_{name}": _required_number(
            quality_metrics,
            name,
            f"execution.quality_report.{name}",
            integrity_failures,
        )
        for name in required_quality_names
    }
    replan_evidence = _extract_replan_evidence(
        simulation_payload,
        planning_plan_id=planning_plan_id,
        planning_plan_fingerprint=planning_fingerprint,
        planning_schedule_fingerprint=planning_fingerprint_layers[
            "schedule_fingerprint"
        ],
        planning_path_fingerprint=planning_fingerprint_layers[
            "path_fingerprint"
        ],
        integrity_failures=integrity_failures,
    )
    if dynamic_event_evidence:
        raw_triggers = simulation_payload.get("replan_triggers")
        if not isinstance(raw_triggers, list):
            integrity_failures.append(
                "missing_runtime_metric:execution.replan_triggers"
            )
            raw_triggers = []
        if len(raw_triggers) != int(
            dynamic_event_evidence.get(
                "dynamic_event_replan_triggered_count",
                0,
            )
        ):
            integrity_failures.append("dynamic_event_replan_trigger_count_mismatch")
        if replan_evidence["execution_applied_replan_count"] != int(
            dynamic_event_evidence.get(
                "dynamic_event_replan_applied_count",
                0,
            )
        ):
            integrity_failures.append("dynamic_event_replan_applied_count_mismatch")
    required_replan_metrics = {
        "execution_total_replan_count": _required_number(
            simulation_metrics,
            "total_replan_count",
            "execution.metrics.total_replan_count",
            integrity_failures,
        ),
        "execution_successful_replan_count": _required_number(
            simulation_metrics,
            "successful_replan_count",
            "execution.metrics.successful_replan_count",
            integrity_failures,
        ),
        "execution_failed_replan_count": _required_number(
            simulation_metrics,
            "failed_replan_count",
            "execution.metrics.failed_replan_count",
            integrity_failures,
        ),
        "execution_replan_time_seconds": _required_number(
            simulation_metrics,
            "replan_time_seconds",
            "execution.metrics.replan_time_seconds",
            integrity_failures,
        ),
    }
    replan_policy = _required_text(
        simulation_metrics.get("replan_policy"),
        "execution.metrics.replan_policy",
        integrity_failures,
    )
    if (
        required_replan_metrics["execution_total_replan_count"] is not None
        and int(required_replan_metrics["execution_total_replan_count"])
        != replan_evidence["execution_replan_result_count"]
    ):
        integrity_failures.append("replan_result_count_metric_mismatch")
    if (
        required_replan_metrics["execution_successful_replan_count"] is not None
        and int(required_replan_metrics["execution_successful_replan_count"])
        != replan_evidence["execution_applied_replan_count"]
    ):
        integrity_failures.append("successful_replan_metric_mismatch")
    expected_failed_replans = (
        replan_evidence["execution_replan_result_count"]
        - replan_evidence["execution_applied_replan_count"]
        - replan_evidence["execution_benign_skipped_replan_count"]
    )
    if (
        required_replan_metrics["execution_failed_replan_count"] is not None
        and int(required_replan_metrics["execution_failed_replan_count"])
        != expected_failed_replans
    ):
        integrity_failures.append("failed_replan_metric_mismatch")
    evaluable_replan_count = (
        replan_evidence["execution_replan_result_count"]
        - replan_evidence["execution_benign_skipped_replan_count"]
    )
    expected_replan_success = (
        replan_evidence["execution_applied_replan_count"]
        / evaluable_replan_count
        if evaluable_replan_count
        else 1.0
    )
    observed_replan_success = execution_quality_fields[
        "execution_quality_replan_success"
    ]
    if (
        observed_replan_success is not None
        and abs(observed_replan_success - expected_replan_success) > 1e-6
    ):
        integrity_failures.append("replan_success_quality_metric_mismatch")

    completed = execution_task_fields["execution_completed_tasks"]
    failed = execution_task_fields["execution_failed_tasks"]
    completion_rate = execution_task_fields["execution_completion_rate"]
    replan_attempt_count = int(
        replan_evidence.get("execution_replan_attempt_count", 0) or 0
    )
    replan_applied_count = int(
        replan_evidence.get("execution_applied_replan_count", 0) or 0
    )
    replan_applied_success_rate = (
        replan_applied_count / replan_attempt_count
        if replan_attempt_count > 0
        else None
    )
    summary = {
        "schema_version": CAMPAIGN_SCHEMA_VERSION,
        "valid_completed_case": not integrity_failures,
        "treatment_integrity_valid": not integrity_failures,
        "integrity_failures": integrity_failures,
        "run_id": run_id,
        "case_id": case.get("case_id"),
        "scenario_id": parameters.get("scenario_id"),
        "dataset_hash": parameters.get("dataset_hash"),
        "terminal_semantics_version": parameters.get(
            "terminal_semantics_version"
        ),
        "terminal_parking_policy": parameters.get("terminal_parking_policy"),
        "layout_id": parameters.get("layout_id"),
        "layout_hash": parameters.get("layout_hash"),
        "topology_id": parameters.get("topology_id"),
        "profile_id": parameters.get("profile_id"),
        "scale": parameters.get("scale"),
        "robot_count": parameters.get("robot_count"),
        "order_count": parameters.get("order_count"),
        "seed": parameters.get("seed"),
        "event_regime": parameters.get("event_regime"),
        "repeat": parameters.get("repeat"),
        "treatment_id": parameters.get("treatment_id"),
        "analysis_treatment_id": parameters.get(
            "analysis_treatment_id",
            parameters.get("treatment_id"),
        ),
        "treatment_family": parameters.get("treatment_family"),
        "analysis_family": parameters.get(
            "analysis_family",
            parameters.get("treatment_family"),
        ),
        "analysis_block_id": parameters.get("analysis_block_id"),
        "scenario_cluster_id": parameters.get("scenario_cluster_id"),
        "mode_repeat_pair_id": parameters.get("mode_repeat_pair_id"),
        "run_record_id": parameters.get("run_record_id"),
        "observed_debate_treatment_id": debate.get("treatment_id"),
        "debate_round_count": debate.get("round_count"),
        "debate_status": debate.get("status"),
        "debate_pre_judge_status": debate.get("pre_judge_status"),
        "debate_vote_count_by_candidate": debate.get(
            "vote_count_by_candidate", {}
        ),
        "debate_conflict_count": debate.get("conflict_count", 0),
        "debate_response_count": debate.get("response_count", 0),
        "debate_compromise_directive_count": len(
            debate.get("compromise_directives", [])
            if isinstance(debate.get("compromise_directives"), list)
            else []
        ),
        "debate_compromise_action_count": len(
            debate.get("compromise_actions", [])
            if isinstance(debate.get("compromise_actions"), list)
            else []
        ),
        "debate_compromise_generation_status": debate.get(
            "compromise_generation_status"
        ),
        "debate_compromise_execution_status": debate.get(
            "compromise_status"
        ),
        "debate_compromise_proposed_count": compromise_evidence[
            "proposed_count"
        ],
        "debate_compromise_accepted_count": compromise_evidence[
            "accepted_count"
        ],
        "debate_compromise_consumed_count": compromise_evidence[
            "consumed_count"
        ],
        "debate_compromise_changed_count": compromise_evidence[
            "changed_count"
        ],
        "debate_compromise_adopted_count": compromise_evidence[
            "adopted_count"
        ],
        "debate_compromise_direct_change_count": compromise_evidence[
            "direct_change_count"
        ],
        "debate_compromise_registry_hash": compromise_evidence[
            "registry_hash"
        ],
        "debate_compromise_causality_hash": compromise_evidence[
            "causality_hash"
        ],
        "debate_native_round2_proposed_count": (
            native_round2_compromise_evidence["proposed_count"]
        ),
        "debate_native_round2_accepted_count": (
            native_round2_compromise_evidence["accepted_count"]
        ),
        "debate_native_round2_consumed_count": (
            native_round2_compromise_evidence["consumed_count"]
        ),
        "debate_native_round2_changed_count": (
            native_round2_compromise_evidence["changed_count"]
        ),
        "debate_native_round2_adopted_count": (
            native_round2_compromise_evidence["adopted_count"]
        ),
        "debate_native_round2_registry_hash": (
            native_round2_compromise_evidence["registry_hash"]
        ),
        "debate_native_round2_causality_hash": (
            native_round2_compromise_evidence["causality_hash"]
        ),
        "debate_native_round2_expected_execution_status": (
            native_round2_compromise_evidence["expected_status"]
        ),
        "debate_native_round2_terminal_pre_execution_rejection": (
            native_round2_compromise_evidence[
                "all_terminal_pre_execution_rejection"
            ]
        ),
        "debate_native_round2_observed_execution_status": debate.get(
            "round2_compromise_execution_status",
            debate.get("round2_compromise_status"),
        ),
        "debate_native_round2_no_compromise_audited": (
            no_compromise_audited
        ),
        "debate_mechanism_evidence_scope": (
            "native_round2"
            if observed_debate_treatment == "G4"
            else "complete_debate_judge_chain"
            if observed_debate_treatment == "G5"
            else None
        ),
        "debate_mechanism_proposed": mechanism_proposed,
        "debate_mechanism_consumed": mechanism_consumed,
        "debate_mechanism_candidate_changed": mechanism_candidate_changed,
        "debate_mechanism_plan_changed": mechanism_final_changed,
        "debate_mechanism_final_plan_change_verified": (
            mechanism_evidence["final_plan_change_verified"]
        ),
        "debate_mechanism_final_plan_id": (
            mechanism_evidence["final_plan_id"]
        ),
        "debate_mechanism_initial_plan_execution_fingerprint": (
            mechanism_evidence["initial_plan_execution_fingerprint"]
        ),
        "debate_mechanism_final_plan_execution_fingerprint": (
            mechanism_evidence["final_plan_execution_fingerprint"]
        ),
        "debate_mechanism_adopted_with_final_plan_change_count": (
            mechanism_evidence["adopted_with_final_plan_change_count"]
        ),
        "debate_mechanism_delivery": bool(
            mechanism_proposed and mechanism_consumed
        ),
        "debate_mechanism_delivery_with_plan_change": bool(
            mechanism_proposed
            and mechanism_consumed
            and mechanism_final_changed
        ),
        "post_judge_derived_proposed_count": (
            derived_compromise_evidence["proposed_count"]
        ),
        "post_judge_derived_accepted_count": (
            derived_compromise_evidence["accepted_count"]
        ),
        "post_judge_derived_consumed_count": (
            derived_compromise_evidence["consumed_count"]
        ),
        "post_judge_derived_changed_count": (
            derived_compromise_evidence["changed_count"]
        ),
        "post_judge_derived_adopted_count": (
            derived_compromise_evidence["adopted_count"]
        ),
        "post_judge_derived_adopted_with_final_plan_change_count": (
            derived_compromise_evidence[
                "adopted_with_final_plan_change_count"
            ]
        ),
        "post_judge_derived_registry_hash": (
            derived_compromise_evidence["registry_hash"]
        ),
        "post_judge_derived_causality_hash": (
            derived_compromise_evidence["causality_hash"]
        ),
        "post_judge_derived_expected_execution_status": (
            derived_compromise_evidence["expected_status"]
        ),
        "compromise_registry_partition_basis": compromise_evidence[
            "partition_basis"
        ],
        "compromise_origin_conflicts": compromise_evidence[
            "origin_conflicts"
        ],
        "compromise_unclassified_registry_count": compromise_evidence[
            "unclassified_registry_count"
        ],
        "ablated_agent_roles": parameters.get("ablated_agent_roles", []),
        "ablated_components": list(ablated_components),
        "configured_experiment_treatment": configured_treatment,
        "configured_enabled_agent_roles": configured_treatment.get(
            "enabled_agent_roles", []
        ),
        "configured_optimization_advisor_enabled": configured_treatment.get(
            "optimization_advisor_enabled"
        ),
        "configured_parameter_validator_enabled": configured_treatment.get(
            "parameter_validator_enabled"
        ),
        "observed_role_ablation": observed_role_ablation,
        "event_input_hash": parameters.get("event_input_hash"),
        "standard_event_schedule_hash": parameters.get(
            "standard_event_schedule_hash"
        ),
        "registered_scheduled_event_count": parameters.get(
            "scheduled_event_count"
        ),
        "replanning_baseline_source": scheduling.get("baseline_source"),
        "replanning_baseline_run_id": scheduling.get("baseline_run_id"),
        "replanning_baseline_cache_hit": scheduling.get(
            "baseline_cache_hit"
        ),
        "replanning_baseline_scheduling_evidence": scheduling.get(
            "baseline_scheduling_evidence"
        ),
        "replanning_baseline_scheduling_evidence_hash": scheduling.get(
            "baseline_scheduling_evidence_hash"
        ),
        "replanning_baseline_storage_source": scheduling.get(
            "baseline_storage_source"
        ),
        "replanning_baseline_artifact_reference": scheduling.get(
            "baseline_artifact_reference"
        ),
        "replanning_baseline_artifact_content_sha256": scheduling.get(
            "baseline_artifact_content_sha256"
        ),
        "replanning_baseline_plan_fingerprint": scheduling.get(
            "baseline_plan_fingerprint"
        ),
        "initial_plan_block_id": parameters.get("initial_plan_block_id"),
        "production_control": parameters.get("production_control"),
        "run_mode": run_mode,
        "effective_llm_mode": scheduling.get("effective_llm_mode"),
        "evaluation_weight_hash": evaluation_weight_hash,
        "observed_evaluation_weight_hash": observed_weight_hash,
        "observed_evaluation_weights": observed_weights,
        "game_scoring_evidence_schema_version": plan_metrics.get(
            "game_scoring_evidence_schema_version"
        ),
        "game_scoring_evidence_schema_hash": plan_metrics.get(
            "game_scoring_evidence_schema_hash"
        ),
        "requested_strategy": requested_strategy,
        "actual_strategy": actual_strategy,
        "actual_strategy_by_wave": actual_by_wave,
        "strategy_fallback": fallback,
        "initial_best_plan_id": _nested(
            workflow,
            "initial_best_plan",
            "plan_id",
        )
        or planning_plan_id,
        "judge_selected_candidate_id": workflow.get(
            "judge_selected_candidate_id"
        ),
        "adopted_optimized_plan_id": workflow.get(
            "adopted_optimized_plan_id"
        ),
        "workflow_final_executed_plan_id": workflow.get(
            "final_executed_plan_id"
        ),
        "optimization_completed_rounds": optimization_trace.get(
            "completed_optimization_rounds",
            0,
        ),
        "advisor_proposal_registry_status": optimization_trace.get(
            "advisor_proposal_registry_status"
        ),
        "advisor_proposal_registry_count": len(
            optimization_trace.get("advisor_proposal_registry", [])
            if isinstance(
                optimization_trace.get("advisor_proposal_registry"), list
            )
            else []
        ),
        "advisor_proposal_registry_hash": optimization_trace.get(
            "advisor_proposal_registry_hash"
        ),
        "optimization_accepted_parameter_directive_count": (
            accepted_parameter_directive_count
        ),
        "optimization_accepted_structural_action_count": (
            accepted_structural_action_count
        ),
        "optimization_applied_structural_action_count": (
            applied_structural_action_count
        ),
        "optimization_changed_by_agent_guidance": optimization_trace.get(
            "changed_by_agent_guidance",
            False,
        ),
        "optimization_changed_by_llm_guidance": optimization_trace.get(
            "changed_by_llm_guidance",
            False,
        ),
        "optimization_changed_by_algorithmic_guidance": (
            optimization_trace.get(
                "changed_by_algorithmic_guidance",
                False,
            )
        ),
        "plan_structurally_changed": contribution_report.get(
            "plan_structurally_changed",
            False,
        ),
        "agent_effective_count": contribution_report.get(
            "effective_agent_count",
            0,
        ),
        "planning_plan_id": planning_plan_id,
        "plan_fingerprint_schema_version": (
            PLAN_FINGERPRINT_SCHEMA_VERSION
        ),
        "planning_plan_fingerprint": planning_fingerprint,
        "planning_schedule_fingerprint": planning_fingerprint_layers[
            "schedule_fingerprint"
        ],
        "planning_path_fingerprint": planning_fingerprint_layers[
            "path_fingerprint"
        ],
        "planning_execution_fingerprint": planning_fingerprint,
        "plan_id": planning_plan_id,
        "plan_fingerprint": planning_fingerprint,
        "planning_hard_constraint_feasible": hard_feasible,
        "hard_constraint_feasible": hard_feasible,
        "planning_hard_violation_count": _required_number(
            plan_metrics,
            "hard_violation_count",
            "planning.hard_violation_count",
            integrity_failures,
        ),
        "hard_violation_count": _number_or_none(
            plan_metrics.get("hard_violation_count")
        ),
        "planning_canonical_score": canonical_score,
        "canonical_score": canonical_score,
        "planning_game_total_score": _required_number(
            plan_metrics,
            "game_total_score",
            "planning.game_total_score",
            integrity_failures,
        ),
        "game_total_score": _number_or_none(
            plan_metrics.get("game_total_score")
        ),
        "energy_evidence_schema_version": ENERGY_EVIDENCE_SCHEMA_VERSION,
        "expected_energy_contract_hash": registered_contract_hash or None,
        "planning_charging_physics_policy": (
            planning_charging_physics_policy
        ),
        "planning_energy_model_id": planning_model_evidence["model_id"],
        "planning_energy_model_scope": planning_model_evidence["scope"],
        "planning_energy_model_parameters": planning_model_evidence[
            "parameters"
        ],
        "planning_energy_model_hash": planning_model_evidence["model_hash"],
        "planning_charging_scheduler_parameters": observed_scheduler,
        "planning_charging_scheduler_parameters_hash": (
            hash_json(observed_scheduler) if observed_scheduler else None
        ),
        **planning_task_fields,
        **planning_deadline_fields,
        **planning_energy_fields,
        **planning_conflict_fields,
        "planning_rule_violation_count": _required_number(
            plan_metrics,
            "rule_violation_count",
            "planning.quality.rule_violation_count",
            integrity_failures,
        ),
        "planning_rule_critical_violation_count": _required_number(
            plan_metrics,
            "rule_critical_violation_count",
            "planning.quality.rule_critical_violation_count",
            integrity_failures,
        ),
        **execution_task_fields,
        **execution_deadline_fields,
        **execution_energy_fields,
        "execution_energy_model_id": execution_model_evidence["model_id"],
        "execution_energy_model_scope": execution_model_evidence["scope"],
        "execution_energy_model_parameters": execution_model_evidence[
            "parameters"
        ],
        "execution_energy_model_hash": execution_model_evidence[
            "model_hash"
        ],
        "execution_charging_request_lifecycle_version": (
            charging_lifecycle_version
        ),
        **execution_charging_lifecycle_fields,
        "execution_charging_request_conservation_ok": conservation_ok,
        "execution_charging_request_lifecycle_record_count": (
            lifecycle_record_count
        ),
        "execution_charging_request_lifecycle_hash": lifecycle_hash,
        **execution_conflict_fields,
        **execution_terminal_fields,
        **execution_runtime_fields,
        **execution_quality_fields,
        **dynamic_event_evidence,
        **required_replan_metrics,
        "execution_replan_policy": replan_policy,
        **replan_evidence,
        "execution_replan_applied_success_rate": (
            replan_applied_success_rate
        ),
        "completion_rate": completion_rate,
        "completed_tasks": _integer_or_none(completed),
        "failed_tasks": _integer_or_none(failed),
        "minimum_battery": execution_energy_fields[
            "execution_minimum_battery"
        ],
        "energy_failure_count": _integer_or_none(
            execution_energy_fields["execution_energy_failure_count"]
        ),
        "runtime_collision_events": _integer_or_none(
            execution_conflict_fields["execution_runtime_collision_events"]
        ),
        "edge_swap_events": _integer_or_none(
            execution_conflict_fields["execution_edge_swap_events"]
        ),
        "runtime_narrow_aisle_capacity_events": _integer_or_none(
            execution_conflict_fields[
                "execution_runtime_narrow_aisle_capacity_events"
            ]
        ),
        "shared_resource_waits": _integer_or_none(
            execution_conflict_fields["execution_shared_resource_waits"]
        ),
        "congestion_exposure_samples": _integer_or_none(
            execution_conflict_fields[
                "execution_congestion_exposure_samples"
            ]
        ),
        "replan_count": _integer_or_none(
            required_replan_metrics["execution_total_replan_count"]
        ),
        "replan_success_count": replan_evidence[
            "execution_applied_replan_count"
        ],
        "duration_seconds": round(float(duration_seconds), 6),
        "scheduling_seconds": round(float(scheduling_seconds), 6),
        "simulation_seconds": round(float(simulation_seconds), 6),
        **llm,
        "data_origin": SYNTHETIC_DATA_ORIGIN,
        "physical_measurement": False,
    }
    evidence_valid = not integrity_failures
    execution_feasibility_inputs = {
        "completion_rate": _number_or_none(completion_rate),
        "failed_tasks": _integer_or_none(failed),
        "energy_failure_count": _integer_or_none(
            execution_energy_fields["execution_energy_failure_count"]
        ),
        "runtime_collision_events": _integer_or_none(
            execution_conflict_fields[
                "execution_runtime_collision_events"
            ]
        ),
        "edge_swap_events": _integer_or_none(
            execution_conflict_fields["execution_edge_swap_events"]
        ),
        "runtime_narrow_aisle_capacity_events": _integer_or_none(
            execution_conflict_fields[
                "execution_runtime_narrow_aisle_capacity_events"
            ]
        ),
    }
    execution_feasibility_reasons: list[str] = []
    for field, value in execution_feasibility_inputs.items():
        if value is None:
            execution_feasibility_reasons.append(f"missing:{field}")
    if execution_feasibility_inputs["completion_rate"] is not None and (
        float(execution_feasibility_inputs["completion_rate"]) < 1.0 - 1e-12
    ):
        execution_feasibility_reasons.append("incomplete_task_execution")
    for field in (
        "failed_tasks",
        "energy_failure_count",
        "runtime_collision_events",
        "edge_swap_events",
        "runtime_narrow_aisle_capacity_events",
    ):
        value = execution_feasibility_inputs[field]
        if value is not None and int(value) > 0:
            execution_feasibility_reasons.append(f"nonzero:{field}")

    # ``valid_completed_case`` historically means that the persisted evidence
    # and treatment contract are complete.  It never meant that the resulting
    # plan was hard-feasible.  Preserve that compatibility field while making
    # the three distinct research predicates explicit for all new campaigns.
    execution_valid = bool(
        evidence_valid and not execution_feasibility_reasons
    )
    summary["evidence_valid"] = evidence_valid
    summary["planning_hard_feasible"] = hard_feasible
    summary["execution_valid"] = execution_valid
    summary["solution_feasible"] = bool(
        evidence_valid and hard_feasible and execution_valid
    )
    summary["execution_feasibility_inputs"] = execution_feasibility_inputs
    summary["execution_feasibility_reasons"] = sorted(
        set(execution_feasibility_reasons)
    )
    summary["feasibility_contract"] = {
        "evidence_valid": (
            "artifact hashes, required metrics, and treatment identity pass"
        ),
        "planning_hard_feasible": (
            "authoritative pre-simulation hard constraints pass"
        ),
        "execution_valid": (
            "complete execution with zero hard runtime safety failures"
        ),
        "solution_feasible": (
            "all three predicates are true"
        ),
    }
    summary["valid_completed_case"] = evidence_valid
    summary["treatment_integrity_valid"] = evidence_valid
    summary["integrity_failures"] = sorted(set(integrity_failures))
    return sanitize_for_persistence(summary)


def _dynamic_event_evidence(
    parameters: Mapping[str, Any],
    simulation_payload: Mapping[str, Any],
    simulation_config: Mapping[str, Any],
    integrity_failures: list[str],
) -> dict[str, Any]:
    """Classify event exposure without relabelling a non-effect as a failure."""

    registered = parameters.get("scheduled_events")
    if not isinstance(registered, list):
        integrity_failures.append("missing_registered_dynamic_event_schedule")
        registered = []
    schedule_hash = parameters.get("standard_event_schedule_hash")
    if not schedule_hash:
        integrity_failures.append("missing_standard_event_schedule_hash")
    elif hash_json(registered) != schedule_hash:
        integrity_failures.append("standard_event_schedule_hash_mismatch")
    registered_count = parameters.get("scheduled_event_count")
    if not isinstance(registered_count, int):
        integrity_failures.append("missing_registered_scheduled_event_count")
    elif registered_count != len(registered):
        integrity_failures.append("registered_scheduled_event_count_mismatch")
    event_path = Path(str(parameters.get("dataset_path") or "")) / "events.json"
    expected_file_hash = parameters.get("event_input_hash")
    if not expected_file_hash:
        integrity_failures.append("missing_dynamic_event_input_hash")
    elif event_path.is_file() and hash_file(event_path) != expected_file_hash:
        integrity_failures.append("dynamic_event_input_hash_mismatch")

    raw_exposures = simulation_payload.get("event_exposures")
    if not isinstance(raw_exposures, list):
        integrity_failures.append("missing_dynamic_event_exposure_evidence")
        raw_exposures = []
    exposures: dict[str, dict[str, Any]] = {}
    for index, raw in enumerate(raw_exposures):
        if not isinstance(raw, Mapping):
            integrity_failures.append(f"invalid_dynamic_event_exposure:{index}")
            continue
        event_id = str(raw.get("event_id") or "")
        if not event_id:
            integrity_failures.append(f"missing_dynamic_event_id:{index}")
            continue
        if event_id in exposures:
            integrity_failures.append(f"duplicate_dynamic_event_exposure:{event_id}")
        exposures[event_id] = dict(raw)

    registered_by_id = {
        str(item.get("event_id")): dict(item)
        for item in registered
        if isinstance(item, Mapping) and item.get("event_id")
    }
    for event_id in sorted(set(exposures) - set(registered_by_id)):
        integrity_failures.append(f"unregistered_dynamic_event:{event_id}")
    injection_enabled = simulation_config.get("enable_event_injection") is True
    replanning_enabled = simulation_config.get("enable_replanning") is True
    event_rows: list[dict[str, Any]] = []
    classification_counts: dict[str, int] = {}
    for event_id, scheduled in registered_by_id.items():
        observed = exposures.get(event_id, {})
        scheduled_time = int(scheduled.get("trigger_time", -1))
        if observed and int(observed.get("scheduled_time", -1)) != scheduled_time:
            integrity_failures.append(
                f"dynamic_event_scheduled_time_mismatch:{event_id}"
            )
        injected = observed.get("injected") is True
        event_applied = observed.get("applied") is True
        effective = observed.get("effective") is True
        affected_robot_ids = list(observed.get("affected_robot_ids") or [])
        affected_task_ids = list(observed.get("affected_task_ids") or [])
        affected = bool(affected_robot_ids or affected_task_ids)
        replan_triggered = observed.get("replan_triggered") is True
        replan_attempted = observed.get("replan_attempted") is True
        replan_applied = observed.get("replan_applied") is True
        replan_skipped_reason = str(
            observed.get("replan_skipped_reason") or ""
        )
        benign_no_replan_required = bool(
            observed.get("replan_benign_skip") is True
            and replan_skipped_reason == "no_replan_required"
            and replan_triggered
            and replan_attempted
            and not replan_applied
        )
        if not injection_enabled:
            classification = "disabled_by_treatment"
        elif not injected:
            classification = "scheduled_not_injected"
        elif not event_applied:
            classification = "injected_not_applied"
        elif not effective:
            classification = "applied_not_effective"
        elif benign_no_replan_required:
            # A successfully evaluated event can legitimately require no plan
            # mutation even when its final affected scope is empty.  Classify
            # that terminal outcome before the generic scope diagnostics so
            # the event count and classification use the same semantics.
            classification = "replan_not_required"
        elif not affected:
            classification = "effective_without_affected_scope"
        elif not replan_triggered:
            classification = "effective_without_replan_trigger"
        elif not replanning_enabled:
            classification = "replan_triggered_but_disabled"
        elif not replan_attempted:
            classification = "replan_triggered_not_attempted"
        elif not replan_applied:
            classification = "replan_attempted_not_applied"
        else:
            classification = "replan_applied"
        classification_counts[classification] = (
            classification_counts.get(classification, 0) + 1
        )
        event_rows.append(
            {
                "event_id": event_id,
                "event_type": scheduled.get("event_type"),
                "scheduled_time": scheduled_time,
                "scheduled": True,
                "injected": injected,
                "event_applied": event_applied,
                "effective": effective,
                "affected": affected,
                "affected_robot_ids": affected_robot_ids,
                "affected_task_ids": affected_task_ids,
                "replan_triggered": replan_triggered,
                "replan_attempted": replan_attempted,
                "replan_applied": replan_applied,
                "replan_skipped_reason": replan_skipped_reason or None,
                "benign_no_replan_required": benign_no_replan_required,
                "classification": classification,
            }
        )

    metrics = (
        dict(simulation_payload.get("metrics", {}))
        if isinstance(simulation_payload.get("metrics"), Mapping)
        else {}
    )
    active_scheduled_count = len(exposures)
    derived_counts = {
        "scheduled_event_count": active_scheduled_count,
        "injected_event_count": sum(row["injected"] for row in event_rows),
        "effective_event_count": sum(row["effective"] for row in event_rows),
    }
    for name, expected in derived_counts.items():
        observed = metrics.get(name)
        if not isinstance(observed, (int, float)) or int(observed) != int(expected):
            integrity_failures.append(f"dynamic_event_metric_mismatch:{name}")
    return {
        "dynamic_event_injection_enabled": injection_enabled,
        "dynamic_event_replanning_enabled": replanning_enabled,
        "dynamic_event_registered_count": len(registered_by_id),
        "dynamic_event_scheduled_count": active_scheduled_count,
        "dynamic_event_injected_count": sum(
            row["injected"] for row in event_rows
        ),
        "dynamic_event_applied_count": sum(
            row["event_applied"] for row in event_rows
        ),
        "dynamic_event_effective_count": sum(
            row["effective"] for row in event_rows
        ),
        "dynamic_event_affected_count": sum(
            row["affected"] for row in event_rows
        ),
        "dynamic_event_replan_triggered_count": sum(
            row["replan_triggered"] for row in event_rows
        ),
        "dynamic_event_replan_attempted_count": sum(
            row["replan_attempted"] for row in event_rows
        ),
        "dynamic_event_replan_applied_count": sum(
            row["replan_applied"] for row in event_rows
        ),
        "dynamic_event_replan_not_required_count": sum(
            row["benign_no_replan_required"] for row in event_rows
        ),
        "dynamic_event_classification_counts": classification_counts,
        "dynamic_event_evidence_class": (
            "all_registered_events_effective"
            if event_rows and all(row["effective"] for row in event_rows)
            else "contains_ineffective_or_unexposed_events"
        ),
        "dynamic_event_evidence": event_rows,
    }


def _extract_replan_evidence(
    simulation_payload: Mapping[str, Any],
    *,
    planning_plan_id: str | None,
    planning_plan_fingerprint: str | None,
    integrity_failures: list[str],
    planning_schedule_fingerprint: str | None = None,
    planning_path_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Validate and serialize the active-plan chain applied by simulation."""

    simulation_initial_plan_id = _required_text(
        simulation_payload.get("initial_plan_id"),
        "execution.initial_plan_id",
        integrity_failures,
    )
    simulation_final_plan_id = _required_text(
        simulation_payload.get("final_plan_id"),
        "execution.final_plan_id",
        integrity_failures,
    )
    if (
        planning_plan_id
        and simulation_initial_plan_id
        and planning_plan_id != simulation_initial_plan_id
    ):
        integrity_failures.append("simulation_initial_plan_mismatch")
    raw_replans = simulation_payload.get("replan_results")
    if not isinstance(raw_replans, list):
        integrity_failures.append("missing_runtime_metric:execution.replan_results")
        raw_replans = []
    current_plan_id = simulation_initial_plan_id
    current_fingerprint = planning_plan_fingerprint
    current_schedule_fingerprint = planning_schedule_fingerprint
    current_path_fingerprint = planning_path_fingerprint
    chain: list[dict[str, Any]] = []
    local_applied = 0
    global_applied = 0
    fallback_applied = 0
    scope_counts: dict[str, int] = {}
    attempt_count = 0
    skipped_count = 0
    benign_skipped_count = 0
    noop_labeled_applied_count = 0
    for index, raw_item in enumerate(raw_replans):
        if not isinstance(raw_item, Mapping):
            integrity_failures.append(f"invalid_replan_result:{index}")
            continue
        metadata = (
            dict(raw_item.get("metadata", {}))
            if isinstance(raw_item.get("metadata"), Mapping)
            else {}
        )
        success = raw_item.get("success") is True
        applied_flag = metadata.get("execution_plan_applied") is True
        applied = success and applied_flag
        skipped = raw_item.get("skipped") is True
        skipped_reason = str(raw_item.get("skipped_reason") or "")
        benign_claim = bool(
            skipped
            and skipped_reason == "no_replan_required"
            and metadata.get("benign_skip") is True
        )
        if skipped:
            skipped_count += 1
        attempts = metadata.get("attempt_trace", [])
        if isinstance(attempts, list):
            attempt_count += len(attempts)
        if applied_flag and not success:
            integrity_failures.append(
                f"replan_applied_without_success:{index}"
            )
        if skipped and applied_flag:
            integrity_failures.append(
                f"skipped_replan_marked_applied:{index}"
            )

        benign_skip = False
        if benign_claim:
            benign_skip = _validate_benign_replan_evidence(
                raw_item,
                metadata,
                index=index,
                current_plan_id=current_plan_id,
                current_fingerprint=current_fingerprint,
                integrity_failures=integrity_failures,
            )
            if benign_skip:
                benign_skipped_count += 1
        if success and not applied_flag and not benign_skip:
            integrity_failures.append(
                f"replan_success_without_execution_apply:{index}"
            )
        if benign_skip:
            continue
        if not applied:
            continue
        old_plan_id = _required_text(
            raw_item.get("old_plan_id"),
            f"execution.replan_results[{index}].old_plan_id",
            integrity_failures,
        )
        new_plan_id = _required_text(
            raw_item.get("new_plan_id"),
            f"execution.replan_results[{index}].new_plan_id",
            integrity_failures,
        )
        applied_evidence_valid = True
        if old_plan_id != current_plan_id:
            integrity_failures.append(
                f"replan_chain_discontinuity:{index}:{current_plan_id}->{old_plan_id}"
            )
            applied_evidence_valid = False
        if new_plan_id and new_plan_id == old_plan_id:
            integrity_failures.append(f"applied_replan_same_plan_id:{index}")
            applied_evidence_valid = False
        if not new_plan_id:
            applied_evidence_valid = False
        new_plan = raw_item.get("new_plan")
        new_plan_mapping = dict(new_plan) if isinstance(new_plan, Mapping) else {}
        if not new_plan_mapping:
            integrity_failures.append(f"missing_applied_replan_plan:{index}")
            new_fingerprint = None
            applied_evidence_valid = False
        else:
            embedded_id = str(new_plan_mapping.get("plan_id") or "")
            if embedded_id != new_plan_id:
                integrity_failures.append(
                    f"applied_replan_embedded_plan_id_mismatch:{index}"
                )
                applied_evidence_valid = False
            new_fingerprint_layers = plan_fingerprint_layers(
                new_plan_mapping
            )
            new_fingerprint = new_fingerprint_layers[
                "execution_fingerprint"
            ]
            new_schedule_fingerprint = new_fingerprint_layers[
                "schedule_fingerprint"
            ]
            new_path_fingerprint = new_fingerprint_layers[
                "path_fingerprint"
            ]
            if not new_fingerprint:
                integrity_failures.append(
                    f"missing_applied_replan_fingerprint:{index}"
                )
                applied_evidence_valid = False
        if not new_plan_mapping:
            new_schedule_fingerprint = None
            new_path_fingerprint = None
        if current_fingerprint is None:
            integrity_failures.append(
                f"missing_active_plan_fingerprint_before_replan:{index}"
            )
            applied_evidence_valid = False
        if not applied_evidence_valid:
            # Preserve every diagnostic above, but never let malformed
            # evidence increase the applied-replan numerator or advance the
            # authoritative active-plan chain.
            continue
        if (
            current_fingerprint is not None
            and new_fingerprint is not None
            and current_fingerprint == new_fingerprint
        ):
            # A new UUID/plan_id is not an executable plan change. Preserve
            # the malformed evidence as an integrity failure, but never count
            # it as an applied replan.
            noop_labeled_applied_count += 1
            integrity_failures.append(
                f"applied_replan_no_executable_change:{index}"
            )
            continue
        scope = str(metadata.get("scope_name") or "unknown")
        scope_counts[scope] = scope_counts.get(scope, 0) + 1
        is_local = metadata.get("local_replan") is True
        is_global = metadata.get("global_replan_used") is True
        is_fallback = metadata.get("global_fallback_used") is True
        local_applied += int(is_local)
        global_applied += int(is_global)
        fallback_applied += int(is_fallback)
        chain.append(
            {
                "replan_index": index,
                "replan_id": raw_item.get("replan_id"),
                "old_plan_id": old_plan_id,
                "new_plan_id": new_plan_id,
                "old_plan_fingerprint": current_fingerprint,
                "new_plan_fingerprint": new_fingerprint,
                "old_schedule_fingerprint": current_schedule_fingerprint,
                "new_schedule_fingerprint": new_schedule_fingerprint,
                "old_path_fingerprint": current_path_fingerprint,
                "new_path_fingerprint": new_path_fingerprint,
                "old_execution_fingerprint": current_fingerprint,
                "new_execution_fingerprint": new_fingerprint,
                "scope": scope,
                "local_replan": is_local,
                "global_replan_used": is_global,
                "global_fallback_used": is_fallback,
                "time_step": metadata.get("time_step"),
                "success": True,
                "execution_plan_applied": True,
            }
        )
        current_plan_id = new_plan_id
        current_fingerprint = new_fingerprint
        current_schedule_fingerprint = new_schedule_fingerprint
        current_path_fingerprint = new_path_fingerprint
    if (
        simulation_final_plan_id
        and current_plan_id
        and simulation_final_plan_id != current_plan_id
    ):
        integrity_failures.append(
            "simulation_final_plan_not_replan_chain_tail"
        )
    frames = simulation_payload.get("frames")
    if isinstance(frames, list) and frames:
        last_frame = frames[-1]
        last_frame_plan_id = (
            str(last_frame.get("plan_id") or "")
            if isinstance(last_frame, Mapping)
            else ""
        )
        if (
            simulation_final_plan_id
            and last_frame_plan_id
            and last_frame_plan_id != simulation_final_plan_id
        ):
            integrity_failures.append("last_frame_plan_id_mismatch")
    return {
        "simulation_initial_plan_id": simulation_initial_plan_id,
        "simulation_final_plan_id": simulation_final_plan_id,
        "simulation_final_plan_fingerprint": current_fingerprint,
        "simulation_final_schedule_fingerprint": (
            current_schedule_fingerprint
        ),
        "simulation_final_path_fingerprint": current_path_fingerprint,
        "simulation_final_execution_fingerprint": current_fingerprint,
        "applied_replan_chain": chain,
        "replan_chain_continuous": not any(
            item.startswith(
                (
                    "replan_chain_",
                    "simulation_initial_plan_",
                    "simulation_final_plan_",
                    "applied_replan_",
                    "invalid_benign_replan:",
                    "missing_applied_replan",
                    "last_frame_plan",
                )
            )
            for item in integrity_failures
        ),
        "execution_replan_result_count": len(raw_replans),
        "execution_applied_replan_count": len(chain),
        "execution_skipped_replan_count": skipped_count,
        "execution_benign_skipped_replan_count": benign_skipped_count,
        "execution_noop_labeled_applied_count": (
            noop_labeled_applied_count
        ),
        "execution_local_replan_applied_count": local_applied,
        "execution_global_replan_applied_count": global_applied,
        "execution_global_fallback_applied_count": fallback_applied,
        "execution_replan_attempt_count": attempt_count,
        "execution_replan_scope_counts": scope_counts,
    }


def _validate_benign_replan_evidence(
    raw_item: Mapping[str, Any],
    metadata: Mapping[str, Any],
    *,
    index: int,
    current_plan_id: str | None,
    current_fingerprint: str | None,
    integrity_failures: list[str],
) -> bool:
    """Validate a no-change replan result instead of trusting its label.

    A benign result is still part of the active-plan chain.  It must bind to
    the current plan, explicitly state that no plan was applied, and provide
    either content-level equivalence evidence or an empty impact scope.  This
    prevents a malformed or discontinuous proposal from disappearing from the
    research ledger merely by setting ``benign_skip=true``.
    """

    valid = True

    def reject(reason: str) -> None:
        nonlocal valid
        valid = False
        integrity_failures.append(f"invalid_benign_replan:{index}:{reason}")

    if raw_item.get("success") is not True:
        reject("success_not_true")
    if (
        "execution_plan_applied" not in metadata
        or metadata.get("execution_plan_applied") is not False
    ):
        reject("execution_apply_not_explicit_false")

    old_plan_id = str(raw_item.get("old_plan_id") or "")
    new_plan_id = str(raw_item.get("new_plan_id") or "")
    if not old_plan_id or not new_plan_id:
        reject("missing_plan_id")
    elif not current_plan_id:
        reject("current_plan_id_unavailable")
    else:
        if old_plan_id != current_plan_id:
            reject(
                f"old_plan_chain_discontinuity:{current_plan_id}->{old_plan_id}"
            )
        if new_plan_id != current_plan_id:
            reject(
                f"new_plan_chain_discontinuity:{current_plan_id}->{new_plan_id}"
            )

    proposed_plan = raw_item.get("new_plan")
    if isinstance(proposed_plan, Mapping):
        proposed = dict(proposed_plan)
        embedded_id = str(proposed.get("plan_id") or "")
        if embedded_id != new_plan_id:
            reject("embedded_plan_id_mismatch")
        proposed_fingerprint = plan_fingerprint_layers(proposed).get(
            "execution_fingerprint"
        )
        if not current_fingerprint or not proposed_fingerprint:
            reject("execution_fingerprint_unavailable")
        elif proposed_fingerprint != current_fingerprint:
            reject("proposal_changes_execution")
    elif proposed_plan is not None:
        reject("malformed_new_plan")
    else:
        old_fingerprint = metadata.get("old_execution_fingerprint")
        new_fingerprint = metadata.get("new_execution_fingerprint")
        fingerprint_claimed = bool(old_fingerprint or new_fingerprint)
        if fingerprint_claimed:
            if not (
                isinstance(old_fingerprint, str)
                and old_fingerprint
                and isinstance(new_fingerprint, str)
                and new_fingerprint
                and current_fingerprint
            ):
                reject("incomplete_execution_fingerprint_evidence")
            elif not (
                old_fingerprint == current_fingerprint == new_fingerprint
            ):
                reject("execution_fingerprint_chain_mismatch")
        else:
            impact = metadata.get("impact")
            affected_tasks = raw_item.get("affected_tasks")
            impact_tasks = (
                impact.get("affected_task_ids")
                if isinstance(impact, Mapping)
                else None
            )
            if not isinstance(impact, Mapping):
                reject("missing_no_impact_evidence")
            elif "affected_task_ids" not in impact:
                reject("impact_task_scope_missing")
            elif impact_tasks:
                reject("impact_contains_unfinished_tasks")
            if not isinstance(affected_tasks, list) or affected_tasks:
                reject("result_contains_affected_tasks")

    return valid


def build_plan_fingerprint(plan: Mapping[str, Any]) -> str | None:
    """Compatibility alias for the canonical execution fingerprint."""

    return build_execution_fingerprint(plan)


def _llm_evidence(
    workflow: Mapping[str, Any],
    run_mode: str,
    *,
    configured_treatment: Mapping[str, Any] | None = None,
    expected_run_id: str | None = None,
) -> dict[str, Any]:
    """Return compatible LLM counters backed by the strict formal gate."""

    traces = [
        item
        for item in workflow.get("llm_traces", [])
        if isinstance(item, Mapping)
    ]
    sources = (
        dict(workflow.get("agent_llm_sources", {}))
        if isinstance(workflow.get("agent_llm_sources"), Mapping)
        else {}
    )
    metadata = (
        dict(workflow.get("metadata", {}))
        if isinstance(workflow.get("metadata"), Mapping)
        else {}
    )
    real = sum(
        str(item.get("metadata", {}).get("llm_source")) == "real_api"
        for item in traces
        if isinstance(item.get("metadata"), Mapping)
    )
    fallback = sum(
        str(item.get("metadata", {}).get("llm_source")) == "mock_fallback"
        for item in traces
        if isinstance(item.get("metadata"), Mapping)
    )
    mock = sum(
        str(item.get("metadata", {}).get("llm_source"))
        in {"mock_local", "fast_local"}
        for item in traces
        if isinstance(item.get("metadata"), Mapping)
    )
    failed = sum(not bool(item.get("success")) for item in traces)
    real_tokens = 0
    reported_tokens = 0
    finish_reasons: list[str] = []
    prompt_hashes: list[str] = []
    context_hashes: list[str] = []
    legacy_retry_count = 0
    real_trace_contract_valid = True
    for item in traces:
        response = item.get("response_summary", {})
        usage = response.get("usage", {}) if isinstance(response, Mapping) else {}
        tokens = int(_first_number(usage.get("total_tokens"), 0))
        reported_tokens += tokens
        trace_metadata = (
            item.get("metadata", {})
            if isinstance(item.get("metadata"), Mapping)
            else {}
        )
        finish_reason = (
            trace_metadata.get("finish_reason")
            or response.get("finish_reason")
            if isinstance(response, Mapping)
            else None
        )
        if finish_reason:
            finish_reasons.append(str(finish_reason))
        prompt_hash = trace_metadata.get("prompt_hash")
        context_hash = trace_metadata.get("context_hash")
        if prompt_hash:
            prompt_hashes.append(str(prompt_hash))
        if context_hash:
            context_hashes.append(str(context_hash))
        legacy_retry_count += max(
            int(_first_number(trace_metadata.get("retry_count"), 0)),
            max(
                0,
                int(_first_number(trace_metadata.get("attempt_count"), 1)) - 1,
            ),
        )
        if (
            trace_metadata.get("llm_source") == "real_api"
        ):
            real_tokens += tokens
            if not (
                prompt_hash
                and context_hash
                and finish_reason
                and tokens > 0
            ):
                real_trace_contract_valid = False
    strict = validate_research_llm_evidence(
        workflow,
        run_mode,
        configured_treatment=configured_treatment,
        expected_run_id=expected_run_id,
    )
    required_agents = set(strict["required_agent_names"])
    advisor_source = metadata.get("optimization_advisor_source")
    advisor_enabled = bool(strict["optimization_advisor_required"])
    strict_contract_valid = not any(
        strict[key]
        for key in (
            "identity_errors",
            "treatment_errors",
            "source_binding_errors",
            "contract_failures",
            "unrecovered_failures",
            "fallback_or_mock_traces",
            "missing_subjects",
            "unexpected_disabled_subjects",
            "unknown_subjects",
            "unbound_traces",
        )
    )
    return {
        "llm_invoked": bool(traces),
        "real_run_valid": strict["real_run_valid"],
        "agent_llm_sources": sources,
        "optimization_advisor_source": advisor_source,
        "llm_required_agent_names": sorted(required_agents),
        "llm_optimization_advisor_required": advisor_enabled,
        "llm_trace_count": len(traces),
        "real_api_call_count": real,
        "mock_call_count": mock,
        "fallback_call_count": fallback,
        "failed_llm_call_count": failed,
        "reported_token_count": reported_tokens,
        "real_api_token_count": real_tokens,
        "llm_retry_count": len(strict["retries"]) or legacy_retry_count,
        "llm_finish_reasons": finish_reasons,
        "llm_prompt_hashes": prompt_hashes,
        "llm_context_hashes": context_hashes,
        "llm_trace_contract_valid": (
            strict_contract_valid
            if run_mode in {"fast_real", "full_real"}
            else real_trace_contract_valid
        ),
        "llm_trace_fingerprint": hash_json(traces) if traces else None,
        "llm_provider": metadata.get("llm_provider_actual"),
        "llm_model": metadata.get("llm_model"),
        "llm_subject_evidence": strict["subject_evidence"],
        "llm_recovered_failures": strict["recovered_failures"],
        "llm_unrecovered_failures": strict["unrecovered_failures"],
        "llm_retries": strict["retries"],
        "llm_contract_failures": strict["contract_failures"],
        "llm_source_binding_errors": strict["source_binding_errors"],
        "llm_identity_errors": strict["identity_errors"],
        "llm_fallback_or_mock_traces": strict["fallback_or_mock_traces"],
        "llm_evidence_schema_version": strict["schema_version"],
    }


def _observed_evaluation_weight_hash(
    workflow: Mapping[str, Any],
    plan_metrics: Mapping[str, Any],
) -> str | None:
    trace = workflow.get("optimization_trace", {})
    treatment = trace.get("experiment_treatment", {}) if isinstance(trace, Mapping) else {}
    if isinstance(treatment, Mapping) and treatment:
        if treatment.get("freeze_evaluation_weights") is not True:
            return "not_frozen"
    explicit = plan_metrics.get("evaluation_weight_hash")
    return str(explicit) if explicit else None


def _parameters(case: Mapping[str, Any]) -> dict[str, Any]:
    value = case.get("parameters", {})
    if not isinstance(value, Mapping):
        raise ValueError("Campaign case parameters must be a mapping.")
    return dict(value)


def _nested(value: Mapping[str, Any], *keys: str) -> Any:
    current: Any = value
    for key in keys:
        if not isinstance(current, Mapping):
            return None
        current = current.get(key)
    return current


def _first_number(*values: Any) -> float:
    for value in values:
        if value is None or isinstance(value, bool):
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return 0.0


def _number_or_none(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in {float("inf"), float("-inf")}:
        return None
    return number


def _integer_or_none(value: Any) -> int | None:
    number = _number_or_none(value)
    return int(number) if number is not None else None


def _required_number(
    mapping: Any,
    key: str,
    evidence_path: str,
    failures: list[str],
) -> float | None:
    if not isinstance(mapping, Mapping) or key not in mapping:
        failures.append(f"missing_runtime_metric:{evidence_path}")
        return None
    number = _number_or_none(mapping.get(key))
    if number is None:
        failures.append(f"invalid_runtime_metric:{evidence_path}")
    return number


def _required_text(
    value: Any,
    evidence_path: str,
    failures: list[str],
) -> str | None:
    if value is None or not str(value).strip():
        failures.append(f"missing_runtime_metric:{evidence_path}")
        return None
    return str(value)


def _required_energy_model_evidence(
    value: Any,
    *,
    evidence_path: str,
    expected: Mapping[str, Any],
    immutable_parameter_names: Sequence[str],
    failures: list[str],
) -> dict[str, Any]:
    """Validate one persisted model contract and return flat evidence fields."""

    model = dict(value) if isinstance(value, Mapping) else {}
    if not model:
        failures.append(f"missing_runtime_metric:{evidence_path}")
    model_id = _required_text(
        model.get("model_id"),
        f"{evidence_path}.model_id",
        failures,
    )
    scope = _required_text(
        model.get("scope"),
        f"{evidence_path}.scope",
        failures,
    )
    parameters = model.get("parameters")
    if not isinstance(parameters, Mapping):
        failures.append(f"missing_runtime_metric:{evidence_path}.parameters")
        parameters = {}
    normalized_parameters: dict[str, float] = {}
    for name in immutable_parameter_names:
        observed = _required_number(
            parameters,
            name,
            f"{evidence_path}.parameters.{name}",
            failures,
        )
        if observed is not None:
            normalized_parameters[name] = observed
        expected_parameters = expected.get("parameters", {})
        expected_value = (
            _number_or_none(expected_parameters.get(name))
            if isinstance(expected_parameters, Mapping)
            else None
        )
        if expected_value is None:
            failures.append(
                f"expected_energy_contract_missing_parameter:{evidence_path}.{name}"
            )
        elif observed is not None and abs(observed - expected_value) > 1e-12:
            failures.append(
                f"energy_model_parameter_drift:{evidence_path}.{name}:"
                f"{expected_value}->{observed}"
            )
    expected_model_id = str(expected.get("model_id") or "")
    expected_scope = str(expected.get("scope") or "")
    if model_id is not None and model_id != expected_model_id:
        failures.append(
            f"energy_model_id_mismatch:{evidence_path}:"
            f"{expected_model_id}->{model_id}"
        )
    if scope is not None and scope != expected_scope:
        failures.append(
            f"energy_model_scope_mismatch:{evidence_path}:"
            f"{expected_scope}->{scope}"
        )
    return {
        "model": model,
        "model_id": model_id,
        "scope": scope,
        "parameters": dict(parameters),
        "model_hash": hash_json(model) if model else None,
        "immutable_parameters": normalized_parameters,
    }


_NATIVE_ROUND2_PROPOSAL_ORIGINS = {
    "a2a_round2",
    "a2a_round2_agent_proposal",
    "native_round2",
    "round2",
    "round2_agent_proposal",
}
_POST_JUDGE_DERIVED_PROPOSAL_ORIGINS = {
    "candidate_bound_action_builder",
    "derived_candidate_bound_action",
    "post_judge_candidate_bound_action_builder",
    "post_judge_candidate_bound_builder",
}


def _proposal_origin_marker(value: Mapping[str, Any]) -> str:
    """Return a normalized proposal-origin marker from any evidence layer."""

    evidence = value.get("evidence")
    evidence = evidence if isinstance(evidence, Mapping) else {}
    provenance = value.get("debate_provenance")
    if not isinstance(provenance, Mapping):
        provenance = evidence.get("debate_provenance")
    provenance = provenance if isinstance(provenance, Mapping) else {}
    markers = [
        str(candidate or "").strip().lower()
        for candidate in (
            value.get("proposal_origin"),
            evidence.get("proposal_origin"),
            provenance.get("proposal_origin"),
            provenance.get("materialization_stage"),
        )
        if str(candidate or "").strip()
    ]
    for marker in markers:
        if marker in (
            _NATIVE_ROUND2_PROPOSAL_ORIGINS
            | _POST_JUDGE_DERIVED_PROPOSAL_ORIGINS
        ):
            return marker
    return markers[0] if markers else ""


def _compromise_proposal_partitions(
    debate: Mapping[str, Any],
) -> dict[str, Any]:
    """Partition executable proposals by their actual production stage.

    ``compromise_proposal_registry`` is the execution registry and may contain
    both proposals emitted by A2A Round 2 and deterministic actions derived
    only after the Judge selected a candidate.  Those two mechanisms are not
    interchangeable research evidence.  Explicit split registries are
    authoritative when present; legacy traces are classified from proposal
    provenance, with unmarked non-builder proposals retained as legacy Round2
    evidence for backward compatibility.
    """

    def mapping_rows(field: str) -> list[dict[str, Any]]:
        values = debate.get(field, [])
        return [
            dict(item) for item in values if isinstance(item, Mapping)
        ] if isinstance(values, list) else []

    def merge_by_proposal_id(
        rows: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        """Deduplicate snapshots while retaining malformed ID-less rows."""

        merged: list[dict[str, Any]] = []
        index_by_id: dict[str, int] = {}
        for raw in rows:
            row = dict(raw)
            proposal_id = str(row.get("proposal_id") or "")
            if proposal_id and proposal_id in index_by_id:
                index = index_by_id[proposal_id]
                merged[index] = {**merged[index], **row}
            else:
                if proposal_id:
                    index_by_id[proposal_id] = len(merged)
                merged.append(row)
        return merged

    def duplicate_proposal_ids(
        rows: Sequence[Mapping[str, Any]],
    ) -> list[str]:
        seen: set[str] = set()
        duplicate: set[str] = set()
        for row in rows:
            proposal_id = str(row.get("proposal_id") or "")
            if not proposal_id:
                continue
            if proposal_id in seen:
                duplicate.add(proposal_id)
            seen.add(proposal_id)
        return sorted(duplicate)

    execution_registry = mapping_rows("compromise_proposal_registry")
    execution_proposals: list[dict[str, Any]] = []
    for collection, kind in (
        ("compromise_directives", "parameter_directive"),
        ("compromise_actions", "structural_action"),
    ):
        values = debate.get(collection, [])
        for raw in values if isinstance(values, list) else []:
            if isinstance(raw, Mapping):
                execution_proposals.append(
                    {**dict(raw), "_proposal_kind": kind}
                )

    explicit_native_registry_present = isinstance(
        debate.get("round2_compromise_proposal_registry"), list
    )
    explicit_derived_registry_present = isinstance(
        debate.get("derived_candidate_bound_proposal_registry"), list
    )
    explicit_native_proposals_present = isinstance(
        debate.get("round2_compromise_proposals"), list
    )
    explicit_derived_proposals_present = isinstance(
        debate.get("derived_candidate_bound_proposals"), list
    )
    explicit_native_registry = mapping_rows(
        "round2_compromise_proposal_registry"
    )
    explicit_derived_registry = mapping_rows(
        "derived_candidate_bound_proposal_registry"
    )
    explicit_native_proposals = mapping_rows(
        "round2_compromise_proposals"
    )
    explicit_derived_proposals = mapping_rows(
        "derived_candidate_bound_proposals"
    )
    native_ids = {
        str(item.get("proposal_id") or "")
        for item in [
            *explicit_native_registry,
            *explicit_native_proposals,
        ]
        if item.get("proposal_id")
    }
    derived_ids = {
        str(item.get("proposal_id") or "")
        for item in [
            *explicit_derived_registry,
            *explicit_derived_proposals,
        ]
        if item.get("proposal_id")
    }

    origin_by_id: dict[str, str] = {}
    origin_conflicts: list[str] = []
    for row in [
        *execution_proposals,
        *execution_registry,
        *explicit_native_registry,
        *explicit_derived_registry,
        *explicit_native_proposals,
        *explicit_derived_proposals,
    ]:
        proposal_id = str(row.get("proposal_id") or "")
        marker = _proposal_origin_marker(row)
        if not proposal_id or not marker:
            continue
        normalized = (
            "native_round2"
            if marker in _NATIVE_ROUND2_PROPOSAL_ORIGINS
            else "post_judge_derived"
            if marker in _POST_JUDGE_DERIVED_PROPOSAL_ORIGINS
            else "unknown"
        )
        previous = origin_by_id.get(proposal_id)
        if previous and normalized != previous:
            origin_conflicts.append(proposal_id)
        else:
            origin_by_id[proposal_id] = normalized
    for proposal_id in native_ids & derived_ids:
        origin_conflicts.append(proposal_id)
    for proposal_id in native_ids:
        previous = origin_by_id.get(proposal_id)
        if previous == "post_judge_derived":
            origin_conflicts.append(proposal_id)
        origin_by_id[proposal_id] = "native_round2"
    for proposal_id in derived_ids:
        previous = origin_by_id.get(proposal_id)
        if previous == "native_round2":
            origin_conflicts.append(proposal_id)
        origin_by_id[proposal_id] = "post_judge_derived"

    def classify(row: Mapping[str, Any]) -> str:
        proposal_id = str(row.get("proposal_id") or "")
        if proposal_id and proposal_id in origin_by_id:
            return origin_by_id[proposal_id]
        marker = _proposal_origin_marker(row)
        if marker in _POST_JUDGE_DERIVED_PROPOSAL_ORIGINS:
            return "post_judge_derived"
        if marker in _NATIVE_ROUND2_PROPOSAL_ORIGINS:
            return "native_round2"
        if (
            explicit_native_registry_present
            or explicit_derived_registry_present
            or explicit_native_proposals_present
            or explicit_derived_proposals_present
        ):
            return "unclassified"
        # Old trace files predate origin fields.  Builder proposals are still
        # recognized above through their materialization-stage provenance.
        return "legacy_native_round2"

    execution_registry_by_origin: dict[str, list[dict[str, Any]]] = {
        "native_round2": [],
        "post_judge_derived": [],
        "unclassified": [],
    }
    execution_proposals_by_origin: dict[str, list[dict[str, Any]]] = {
        "native_round2": [],
        "post_judge_derived": [],
        "unclassified": [],
    }
    for row in execution_registry:
        origin = classify(row)
        bucket = (
            "native_round2"
            if origin in {"native_round2", "legacy_native_round2"}
            else origin
        )
        execution_registry_by_origin[bucket].append(row)
    for row in execution_proposals:
        origin = classify(row)
        bucket = (
            "native_round2"
            if origin in {"native_round2", "legacy_native_round2"}
            else origin
        )
        execution_proposals_by_origin[bucket].append(row)

    native_registry = (
        merge_by_proposal_id(
            [
                *explicit_native_registry,
                *(
                    row
                    for row in execution_registry
                    if str(row.get("proposal_id") or "") in native_ids
                ),
            ]
        )
        if explicit_native_registry_present
        else execution_registry_by_origin["native_round2"]
    )
    derived_registry = (
        merge_by_proposal_id(
            [
                *explicit_derived_registry,
                *(
                    row
                    for row in execution_registry
                    if str(row.get("proposal_id") or "") in derived_ids
                ),
            ]
        )
        if explicit_derived_registry_present
        else execution_registry_by_origin["post_judge_derived"]
    )
    native_proposals = (
        merge_by_proposal_id(explicit_native_proposals)
        if explicit_native_proposals_present
        else execution_proposals_by_origin["native_round2"]
    )
    derived_proposals = (
        merge_by_proposal_id(explicit_derived_proposals)
        if explicit_derived_proposals_present
        else execution_proposals_by_origin["post_judge_derived"]
    )
    unclassified_registry = execution_registry_by_origin["unclassified"]
    unclassified_proposals = execution_proposals_by_origin["unclassified"]
    native_registry_duplicate_ids = sorted(
        {
            *duplicate_proposal_ids(explicit_native_registry),
            *duplicate_proposal_ids(
                execution_registry_by_origin["native_round2"]
            ),
        }
    )
    derived_registry_duplicate_ids = sorted(
        {
            *duplicate_proposal_ids(explicit_derived_registry),
            *duplicate_proposal_ids(
                execution_registry_by_origin["post_judge_derived"]
            ),
        }
    )
    native_proposal_duplicate_ids = sorted(
        {
            *duplicate_proposal_ids(explicit_native_proposals),
            *duplicate_proposal_ids(
                execution_proposals_by_origin["native_round2"]
            ),
        }
    )
    derived_proposal_duplicate_ids = sorted(
        {
            *duplicate_proposal_ids(explicit_derived_proposals),
            *duplicate_proposal_ids(
                execution_proposals_by_origin["post_judge_derived"]
            ),
        }
    )
    registry = merge_by_proposal_id(
        [*native_registry, *derived_registry, *unclassified_registry]
    )
    proposal_rows = merge_by_proposal_id(
        [*native_proposals, *derived_proposals, *unclassified_proposals]
    )

    return {
        "registry": registry,
        "proposals": proposal_rows,
        "native_round2_registry": native_registry,
        "native_round2_proposals": native_proposals,
        "post_judge_derived_registry": derived_registry,
        "post_judge_derived_proposals": derived_proposals,
        "unclassified_registry": unclassified_registry,
        "unclassified_proposals": unclassified_proposals,
        "native_round2_registry_duplicate_ids": (
            native_registry_duplicate_ids
        ),
        "native_round2_proposal_duplicate_ids": (
            native_proposal_duplicate_ids
        ),
        "post_judge_derived_registry_duplicate_ids": (
            derived_registry_duplicate_ids
        ),
        "post_judge_derived_proposal_duplicate_ids": (
            derived_proposal_duplicate_ids
        ),
        "origin_conflicts": sorted(set(origin_conflicts)),
        "partition_basis": (
            "explicit_split_registries"
            if (
                explicit_native_registry_present
                or explicit_derived_registry_present
                or explicit_native_proposals_present
                or explicit_derived_proposals_present
            )
            else "proposal_provenance_with_legacy_native_fallback"
        ),
    }


def _compromise_proposal_evidence(
    debate: Mapping[str, Any],
    trace: Mapping[str, Any],
    *,
    proposal_scope: str = "all",
) -> dict[str, Any]:
    """Return causal evidence for one explicitly selected proposal origin."""

    partitions = _compromise_proposal_partitions(debate)
    if proposal_scope == "native_round2":
        registry = partitions["native_round2_registry"]
        proposal_rows = partitions["native_round2_proposals"]
        raw_duplicate_registry_ids = partitions[
            "native_round2_registry_duplicate_ids"
        ]
        raw_duplicate_proposal_ids = partitions[
            "native_round2_proposal_duplicate_ids"
        ]
    elif proposal_scope == "post_judge_derived":
        registry = partitions["post_judge_derived_registry"]
        proposal_rows = partitions["post_judge_derived_proposals"]
        raw_duplicate_registry_ids = partitions[
            "post_judge_derived_registry_duplicate_ids"
        ]
        raw_duplicate_proposal_ids = partitions[
            "post_judge_derived_proposal_duplicate_ids"
        ]
    elif proposal_scope == "all":
        registry = partitions["registry"]
        proposal_rows = partitions["proposals"]
        raw_duplicate_registry_ids = sorted(
            {
                *partitions["native_round2_registry_duplicate_ids"],
                *partitions[
                    "post_judge_derived_registry_duplicate_ids"
                ],
            }
        )
        raw_duplicate_proposal_ids = sorted(
            {
                *partitions["native_round2_proposal_duplicate_ids"],
                *partitions[
                    "post_judge_derived_proposal_duplicate_ids"
                ],
            }
        )
    else:
        raise ValueError(f"Unsupported compromise proposal scope: {proposal_scope}")
    registry_ids = [
        str(item.get("proposal_id") or "") for item in registry
    ]
    declared_proposal_ids = [
        str(item.get("proposal_id") or "") for item in proposal_rows
    ]
    valid_ids = {item for item in registry_ids if item}
    raw_rounds = trace.get("rounds", [])
    rounds = raw_rounds if isinstance(raw_rounds, list) else []
    trace_rows = [
        dict(row)
        for round_item in rounds
        if isinstance(round_item, Mapping)
        for row in round_item.get("proposal_causality", [])
        if isinstance(round_item.get("proposal_causality"), list)
        and isinstance(row, Mapping)
        and str(row.get("proposal_id") or "") in valid_ids
    ]
    debate_causality = debate.get("compromise_proposal_causality", [])
    debate_rows = [
        dict(row)
        for row in debate_causality
        if isinstance(row, Mapping)
        and str(row.get("proposal_id") or "") in valid_ids
    ] if isinstance(debate_causality, list) else []
    matched_rows: list[dict[str, Any]] = []
    matched_rows_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    duplicate_causal_keys: list[tuple[str, int]] = []
    contradictory_causal_keys: list[tuple[str, int]] = []

    def lifecycle_signature(row: Mapping[str, Any]) -> tuple[Any, ...]:
        return (
            row.get("accepted"),
            row.get("consumed"),
            row.get("change_observed"),
            row.get("adopted"),
            str(row.get("causal_status") or ""),
            str(row.get("proposed_plan_id") or ""),
            str(row.get("adopted_plan_id") or ""),
            str(row.get("change_attribution") or ""),
        )

    for source_rows in (trace_rows, debate_rows):
        source_rows_by_key: dict[tuple[str, int], dict[str, Any]] = {}
        for row in source_rows:
            causal_round = _integer_or_none(row.get("optimization_round"))
            if causal_round is None:
                causal_round = _integer_or_none(row.get("round"))
            key = (
                str(row.get("proposal_id") or ""),
                int(causal_round or 0),
            )
            source_existing = source_rows_by_key.get(key)
            if source_existing is not None:
                if lifecycle_signature(source_existing) != lifecycle_signature(
                    row
                ):
                    contradictory_causal_keys.append(key)
                else:
                    duplicate_causal_keys.append(key)
                continue
            source_rows_by_key[key] = row
            # The finalized Debate artifact intentionally mirrors the trace.
            # De-duplicate that cross-artifact copy only when its lifecycle is
            # semantically identical.  Two statuses for the same proposal in
            # one round are contradictory evidence, not two valid outcomes.
            existing = matched_rows_by_key.get(key)
            if existing is not None:
                if lifecycle_signature(existing) != lifecycle_signature(row):
                    contradictory_causal_keys.append(key)
                continue
            matched_rows_by_key[key] = row
            matched_rows.append(row)

    def proposal_count(field: str) -> int:
        return len(
            {
                str(item.get("proposal_id"))
                for item in matched_rows
                if item.get(field) is True and item.get("proposal_id")
            }
        )

    initial_plan_execution_fingerprint = str(
        trace.get("initial_plan_execution_fingerprint") or ""
    )
    final_plan_execution_fingerprint = str(
        trace.get("final_plan_execution_fingerprint") or ""
    )
    final_plan_id = str(trace.get("final_plan_id") or "")
    def valid_sha256(value: str) -> bool:
        return len(value) == 64 and all(
            character in "0123456789abcdef" for character in value.lower()
        )

    final_plan_change_verified = bool(
        valid_sha256(initial_plan_execution_fingerprint)
        and valid_sha256(final_plan_execution_fingerprint)
        and initial_plan_execution_fingerprint
        != final_plan_execution_fingerprint
    )
    adopted_with_final_plan_change_ids = {
        str(item.get("proposal_id"))
        for item in matched_rows
        if final_plan_change_verified
        and final_plan_id
        and item.get("accepted") is True
        and item.get("consumed") is True
        and item.get("change_observed") is True
        and item.get("adopted") is True
        and str(item.get("adopted_plan_id") or "") == final_plan_id
        and item.get("proposal_id")
    }

    adopted_count = proposal_count("adopted")
    consumed_count = proposal_count("consumed")
    accepted_count = proposal_count("accepted")
    if adopted_count:
        expected_status = "executed_adopted"
    elif consumed_count:
        expected_status = "executed_not_adopted"
    elif accepted_count:
        expected_status = "accepted_not_consumed"
    elif matched_rows:
        expected_status = "rejected_before_execution"
    else:
        expected_status = "not_consumed"
    terminal_rejection_statuses = {
        "rejected_at_target_reconciliation",
        "rejected_before_execution",
        "rejected_by_parameter_validator",
        "rejected_by_target_reconciliation",
        "rejected_by_validator",
        "target_reconciliation_rejected",
    }
    rows_by_id: dict[str, list[dict[str, Any]]] = {}
    for row in matched_rows:
        rows_by_id.setdefault(str(row.get("proposal_id") or ""), []).append(row)
    all_terminal_pre_execution_rejection = bool(valid_ids) and all(
        any(
            str(
                row.get("causal_status")
                or row.get("final_causal_status")
                or ""
            ) in terminal_rejection_statuses
            and row.get("accepted") is False
            and row.get("consumed") is False
            for row in rows_by_id.get(proposal_id, [])
        )
        for proposal_id in valid_ids
    )
    return {
        "registry": registry,
        "registry_ids": registry_ids,
        "registry_ids_unique": bool(registry_ids)
        and len(registry_ids) == len(set(registry_ids))
        and all(registry_ids),
        "declared_proposal_ids": declared_proposal_ids,
        "declared_proposal_ids_unique": bool(declared_proposal_ids)
        and len(declared_proposal_ids) == len(set(declared_proposal_ids))
        and all(declared_proposal_ids),
        "raw_duplicate_registry_ids": raw_duplicate_registry_ids,
        "raw_duplicate_proposal_ids": raw_duplicate_proposal_ids,
        "matched_rows": matched_rows,
        "matched_proposal_ids": sorted(
            {
                str(item.get("proposal_id"))
                for item in matched_rows
                if item.get("proposal_id")
            }
        ),
        "proposal_scope": proposal_scope,
        "declared_proposal_count": len(proposal_rows),
        "proposed_count": len(registry),
        "accepted_count": accepted_count,
        "consumed_count": consumed_count,
        "changed_count": proposal_count("change_observed"),
        "adopted_count": adopted_count,
        "adopted_with_final_plan_change_count": len(
            adopted_with_final_plan_change_ids
        ),
        "adopted_with_final_plan_change_ids": sorted(
            adopted_with_final_plan_change_ids
        ),
        "initial_plan_execution_fingerprint": (
            initial_plan_execution_fingerprint or None
        ),
        "final_plan_execution_fingerprint": (
            final_plan_execution_fingerprint or None
        ),
        "final_plan_id": final_plan_id or None,
        "final_plan_change_verified": final_plan_change_verified,
        "direct_change_count": len(
            {
                str(item.get("proposal_id"))
                for item in matched_rows
                if item.get("change_attribution")
                in {
                    "direct_structural_change",
                    "direct_sequential_structural_change",
                }
                and item.get("proposal_id")
            }
        ),
        "expected_status": expected_status,
        "all_terminal_pre_execution_rejection": (
            all_terminal_pre_execution_rejection
        ),
        "registry_hash": hash_json(registry) if registry else None,
        "causality_hash": hash_json(matched_rows) if matched_rows else None,
        "duplicate_causal_keys": [
            {
                "proposal_id": item[0],
                "round": item[1],
            }
            for item in duplicate_causal_keys
        ],
        "contradictory_causal_keys": [
            {
                "proposal_id": item[0],
                "round": item[1],
            }
            for item in contradictory_causal_keys
        ],
        "partition_basis": partitions["partition_basis"],
        "origin_conflicts": partitions["origin_conflicts"],
        "unclassified_registry_count": len(
            partitions["unclassified_registry"]
        ),
        "unclassified_proposal_count": len(
            partitions["unclassified_proposals"]
        ),
        "native_round2_proposed_count": len(
            partitions["native_round2_registry"]
        ),
        "post_judge_derived_proposed_count": len(
            partitions["post_judge_derived_registry"]
        ),
    }


def _validate_compromise_proposal_contract(
    treatment_id: str,
    debate: Mapping[str, Any],
    evidence: Mapping[str, Any],
    failures: list[str],
    *,
    proposals_required: bool,
    proposal_scope: str = "all",
) -> int:
    """Validate compromise identity and lifecycle without selecting outcomes.

    A proposal rejected by the validator or accepted but not consumed is a
    legitimate treatment result, not an integrity failure.  The contract only
    requires that every proposal has a unique identity and a complete causal
    row, and that the aggregate debate status agrees with those rows.
    """

    proposal_count = int(evidence.get("declared_proposal_count", 0) or 0)
    if proposal_count <= 0:
        if proposals_required:
            failures.append(
                f"{treatment_id}_missing_"
                + (
                    "native_round2_compromise_proposals"
                    if proposal_scope == "native_round2"
                    else "compromise_proposals"
                )
            )
        if evidence.get("proposed_count"):
            failures.append(
                f"{treatment_id}_orphaned_compromise_registry"
            )
        return proposal_count
    if evidence.get("proposed_count") != proposal_count:
        failures.append(
            f"{treatment_id}_compromise_registry_count_mismatch:"
            f"{evidence.get('proposed_count')}:{proposal_count}"
        )
    if evidence.get("registry_ids_unique") is not True:
        failures.append(
            f"{treatment_id}_compromise_registry_ids_missing_or_duplicate"
        )
    if evidence.get("raw_duplicate_registry_ids"):
        failures.append(
            f"{treatment_id}_compromise_registry_ids_missing_or_duplicate"
        )
    if evidence.get("declared_proposal_ids_unique") is not True:
        failures.append(
            f"{treatment_id}_compromise_declaration_ids_missing_or_duplicate"
        )
    if evidence.get("raw_duplicate_proposal_ids"):
        failures.append(
            f"{treatment_id}_compromise_declaration_ids_missing_or_duplicate"
        )
    if evidence.get("duplicate_causal_keys"):
        failures.append(
            f"{treatment_id}_duplicate_compromise_causal_rows"
        )
    if evidence.get("contradictory_causal_keys"):
        failures.append(
            f"{treatment_id}_contradictory_compromise_causal_rows"
        )
    registry_ids = {
        item for item in evidence.get("registry_ids", []) if item
    }
    declared_ids = {
        item for item in evidence.get("declared_proposal_ids", []) if item
    }
    if registry_ids != declared_ids:
        failures.append(
            f"{treatment_id}_compromise_declaration_registry_id_mismatch:"
            f"declared={','.join(sorted(declared_ids)) or 'none'}:"
            f"registered={','.join(sorted(registry_ids)) or 'none'}"
        )
    matched_ids = set(evidence.get("matched_proposal_ids", []))
    if registry_ids != matched_ids:
        failures.append(
            f"{treatment_id}_compromise_causality_incomplete:"
            + ",".join(sorted(registry_ids - matched_ids))
        )
    for row in evidence.get("matched_rows", []):
        if not isinstance(row, Mapping):
            failures.append(
                f"{treatment_id}_compromise_causal_row_malformed"
            )
            continue
        missing_fields = [
            field
            for field in (
                "accepted",
                "consumed",
                "change_observed",
                "adopted",
                "causal_status",
            )
            if field not in row
        ]
        if missing_fields:
            failures.append(
                f"{treatment_id}_compromise_causal_row_incomplete:"
                f"{row.get('proposal_id')}:"
                + ",".join(missing_fields)
            )
    status_field = "compromise_status"
    if proposal_scope == "native_round2":
        for candidate in (
            "round2_compromise_execution_status",
            "round2_compromise_status",
        ):
            if candidate in debate:
                status_field = candidate
                break
    if debate.get(status_field) != evidence.get("expected_status"):
        failures.append(
            f"{treatment_id}_compromise_trace_status_mismatch:"
            f"{debate.get(status_field) or 'missing'}:"
            f"expected_{evidence.get('expected_status')}"
        )
    return proposal_count


def _validate_debate_treatment_contract(
    treatment_id: str,
    debate: Mapping[str, Any],
    failures: list[str],
) -> None:
    """Fail closed when a G-treatment label lacks its declared mechanism."""

    expected = {
        "G0": (0, "disabled_by_debate_treatment"),
        "G1": (1, "majority_vote_complete"),
        "G2": (1, "utility_aggregation_complete"),
        "G3": (2, "challenge_response_complete"),
        "G4": (3, "compromise_proposed_not_executed"),
        # G5 is the complete three-round treatment.  Round 2 hands the
        # unresolved debate to Judge, so Judge must preserve this production
        # pre-decision state before replacing the public status with
        # ``judge_resolved``.
        "G5": (3, "awaiting_judge_round_3"),
    }.get(treatment_id)
    if expected is None:
        return
    expected_rounds, expected_pre_judge = expected
    compromise_partitions: dict[str, Any] | None = None
    native_compromise_count: int | None = None
    if treatment_id in {"G4", "G5"}:
        compromise_partitions = _compromise_proposal_partitions(debate)
        native_compromise_count = len(
            compromise_partitions["native_round2_proposals"]
        )
        if native_compromise_count <= 0:
            _validate_round2_no_compromise_contract(
                treatment_id,
                debate,
                failures,
            )
            if treatment_id == "G4":
                expected_pre_judge = "no_compromise_proposed"
        elif debate.get("round2_no_compromise_audit") is not None:
            failures.append(
                f"{treatment_id}_no_compromise_audit_with_native_proposals"
            )
    if debate.get("status") != "judge_resolved":
        failures.append(
            f"debate_not_judge_resolved:{treatment_id}:"
            f"{debate.get('status') or 'missing'}"
        )
    if debate.get("pre_judge_status") != expected_pre_judge:
        failures.append(
            f"debate_pre_judge_status_mismatch:{treatment_id}:"
            f"{debate.get('pre_judge_status') or 'missing'}"
        )
    if _integer_or_none(debate.get("round_count")) != expected_rounds:
        failures.append(
            f"debate_round_count_mismatch:{treatment_id}:"
            f"{debate.get('round_count')}"
        )
    round_counts = debate.get("round_message_counts")
    if not isinstance(round_counts, Mapping):
        failures.append(f"missing_debate_round_message_counts:{treatment_id}")
    elif treatment_id != "G0" and int(round_counts.get("0", 0) or 0) <= 0:
        failures.append(f"missing_debate_round0_evaluations:{treatment_id}")
    if treatment_id == "G0":
        if int(
            _integer_or_none(debate.get("eligible_opinion_count")) or 0
        ) <= 0:
            failures.append("G0_missing_independent_specialist_opinions")
        messages = debate.get("messages")
        if not isinstance(messages, list) or messages:
            failures.append("G0_hidden_inter_agent_messages")
        if not isinstance(round_counts, Mapping) or any(
            int(_integer_or_none(round_counts.get(str(round_id))) or 0) != 0
            for round_id in range(3)
        ):
            failures.append("G0_nonzero_debate_round_messages")
        if debate.get("judge_consumption_enabled") is not False:
            failures.append("G0_judge_debate_consumption_not_disabled")
        if debate.get("judge_consumed_debate") is not False:
            failures.append("G0_judge_consumed_debate")
        if debate.get("deterministic_selection_enabled") is not False:
            failures.append("G0_hidden_deterministic_debate_selection")
        if debate.get("selection_policy") != "none":
            failures.append("G0_invalid_selection_policy")
        if debate.get("compromise_directives") not in ([], None):
            failures.append("G0_hidden_compromise_directives")
        if debate.get("compromise_actions") not in ([], None):
            failures.append("G0_hidden_compromise_actions")
    if treatment_id in {"G3", "G4", "G5"}:
        conflicts = _integer_or_none(debate.get("conflict_count"))
        responses = _integer_or_none(debate.get("response_count"))
        if conflicts is None or responses is None or conflicts != responses:
            failures.append(
                f"debate_challenge_response_mismatch:{treatment_id}:"
                f"{conflicts}->{responses}"
            )
    if treatment_id == "G4":
        partitions = compromise_partitions or _compromise_proposal_partitions(
            debate
        )
        native_count = len(partitions["native_round2_proposals"])
        derived_count = len(partitions["post_judge_derived_proposals"])
        if native_count <= 0:
            no_action_failures: list[str] = []
            valid_no_action = _validate_round2_no_compromise_contract(
                "G4",
                debate,
                no_action_failures,
            )
            if not valid_no_action:
                failures.append(
                    "G4_missing_native_round2_compromise_proposals"
                )
            if derived_count > 0:
                failures.append(
                    "G4_post_judge_derived_proposal_cannot_satisfy_"
                    "round2_contract"
                )
        if partitions["origin_conflicts"]:
            failures.append(
                "G4_compromise_proposal_origin_conflict:"
                + ",".join(partitions["origin_conflicts"])
            )
        if (
            partitions["unclassified_registry"]
            or partitions["unclassified_proposals"]
        ):
            failures.append("G4_unclassified_compromise_proposal_origin")
        expected_generation_status = (
            "proposed_not_executed"
            if native_count > 0
            else "no_compromise_proposed"
        )
        if debate.get("compromise_generation_status") != (
            expected_generation_status
        ):
            failures.append("G4_compromise_generation_status_mismatch")
        if debate.get("compromise_status") not in {
            "executed_adopted",
            "executed_not_adopted",
            "accepted_not_consumed",
            "rejected_before_execution",
            "not_consumed",
            "no_compromise_proposed",
        }:
            failures.append("G4_compromise_execution_status_mismatch")
        if debate.get("judge_consumed_debate") is not False:
            failures.append("G4_unexpected_judge_debate_consumption")
    if treatment_id == "G5":
        if debate.get("judge_consumed_debate") is not True:
            failures.append("G5_judge_did_not_consume_debate")
        partitions = compromise_partitions or _compromise_proposal_partitions(
            debate
        )
        if not partitions["proposals"] and debate.get(
            "compromise_status"
        ) != "no_compromise_proposed":
            failures.append("G5_empty_compromise_execution_status_mismatch")


def _validate_g0_workflow_contract(
    workflow: Mapping[str, Any],
    debate: Mapping[str, Any],
    configured_treatment: Mapping[str, Any],
    failures: list[str],
) -> None:
    """Bind the G0 label to independent specialist evidence and one Judge.

    G0 is not a Judge-only shortcut.  Every enabled pre-Judge decision role
    must independently evaluate a registered candidate, while all inter-agent
    debate mechanisms remain disabled.  Judge and Report are downstream roles
    and therefore are not counted as independent specialist evaluators.
    """

    enabled_roles = {
        str(item)
        for item in configured_treatment.get("enabled_agent_roles", [])
        if str(item)
    }
    expected_specialist_roles = enabled_roles - {
        AgentRole.JUDGE.value,
        AgentRole.REPORT.value,
    }
    raw_candidates = workflow.get("initial_candidate_plans")
    if not isinstance(raw_candidates, list):
        raw_candidates = workflow.get("candidate_plans", [])
    candidate_ids = {
        str(item.get("plan_id"))
        for item in raw_candidates
        if isinstance(item, Mapping) and item.get("plan_id")
    } if isinstance(raw_candidates, list) else set()
    opinions = workflow.get("a2a_opinions", [])
    specialist_opinions = [
        item
        for item in opinions
        if isinstance(item, Mapping)
        and str(item.get("role") or "") in expected_specialist_roles
    ] if isinstance(opinions, list) else []
    observed_roles = {
        str(item.get("role") or "") for item in specialist_opinions
    }
    if not expected_specialist_roles:
        failures.append("G0_enabled_specialist_roles_missing")
    elif observed_roles != expected_specialist_roles:
        failures.append(
            "G0_specialist_role_coverage_mismatch:expected="
            + ",".join(sorted(expected_specialist_roles))
            + ";observed="
            + ",".join(sorted(observed_roles))
        )
    if int(
        _integer_or_none(debate.get("eligible_opinion_count")) or 0
    ) != len(specialist_opinions):
        failures.append("G0_eligible_opinion_count_mismatch")
    if not candidate_ids:
        failures.append("G0_candidate_registry_missing")
    opinion_ids: list[str] = []
    for item in specialist_opinions:
        opinion_id = str(item.get("opinion_id") or "")
        if not opinion_id:
            failures.append("G0_specialist_opinion_id_missing")
        opinion_ids.append(opinion_id)
        metadata = (
            item.get("metadata", {})
            if isinstance(item.get("metadata"), Mapping)
            else {}
        )
        selected_id = str(
            metadata.get("selected_plan_id")
            or item.get("plan_id")
            or ""
        )
        if not selected_id or selected_id not in candidate_ids:
            failures.append(
                "G0_specialist_opinion_candidate_unbound:"
                f"{opinion_id or item.get('agent_name') or 'unknown'}"
            )
    if opinion_ids and len(opinion_ids) != len(set(opinion_ids)):
        failures.append("G0_specialist_opinion_ids_duplicate")

    judge_decision = workflow.get("judge_decision")
    if not isinstance(judge_decision, Mapping):
        failures.append("G0_central_judge_decision_missing")
    else:
        selected_id = str(judge_decision.get("selected_plan_id") or "")
        if not selected_id or selected_id not in candidate_ids:
            failures.append("G0_central_judge_selection_unbound")
    if debate.get("judge_selected_candidate_id") != (
        judge_decision.get("selected_plan_id")
        if isinstance(judge_decision, Mapping)
        else None
    ):
        failures.append("G0_judge_decision_binding_mismatch")
    if debate.get("judge_resolution_stage") != "post_treatment_selection":
        failures.append("G0_invalid_judge_resolution_stage")
    if debate.get("judge_round") is not None:
        failures.append("G0_judge_mislabeled_as_debate_round")


def _validate_round2_no_compromise_contract(
    treatment_id: str,
    debate: Mapping[str, Any],
    failures: list[str],
) -> bool:
    """Verify a native Round-2 no-op against the actual debate transcript."""

    audit = debate.get("round2_no_compromise_audit")
    if not isinstance(audit, Mapping):
        failures.append(f"{treatment_id}_no_compromise_audit_missing")
        return False
    malformed: list[str] = []
    if audit.get("status") != "no_compromise_proposed":
        malformed.append("status")
    if audit.get("proposal_origin") != "native_round2":
        malformed.append("proposal_origin")
    if audit.get("lifecycle_closed") is not True:
        malformed.append("lifecycle_closed")
    if (
        audit.get("reason")
        != "no_valid_native_round2_compromise_guidance"
    ):
        malformed.append("reason")
    inspected = audit.get("proposal_collections_inspected", [])
    inspected = set(inspected) if isinstance(inspected, list) else set()
    if not {
        "metadata.optimization_directives",
        "metadata.optimization_actions",
        "metadata.optimization_action",
    }.issubset(inspected):
        malformed.append("proposal_collections_inspected")
    for field in (
        "native_directive_count",
        "native_action_count",
        "native_proposal_count",
        "native_executable_proposal_count",
        "native_accepted_count",
        "native_consumed_count",
        "native_changed_count",
        "native_adopted_count",
    ):
        if audit.get(field) != 0:
            malformed.append(field)

    messages = debate.get("messages", [])
    messages = messages if isinstance(messages, list) else []

    def round_messages(round_id: int) -> list[Mapping[str, Any]]:
        return [
            item
            for item in messages
            if isinstance(item, Mapping)
            and isinstance(item.get("payload"), Mapping)
            and _integer_or_none(item["payload"].get("round_id"))
            == round_id
        ]

    def message_ids(rows: list[Mapping[str, Any]]) -> list[str]:
        return [str(item.get("message_id") or "") for item in rows]

    def source_ids(rows: list[Mapping[str, Any]]) -> list[str]:
        return [
            str(
                (
                    item.get("payload", {}).get("metadata", {})
                    if isinstance(item.get("payload"), Mapping)
                    and isinstance(
                        item.get("payload", {}).get("metadata"), Mapping
                    )
                    else {}
                ).get("source_opinion_id")
                or ""
            )
            for item in rows
        ]

    round0 = round_messages(0)
    round1 = round_messages(1)
    round2 = round_messages(2)
    opinion_ids = audit.get("eligible_opinion_ids", [])
    opinion_ids = (
        [str(item) for item in opinion_ids]
        if isinstance(opinion_ids, list)
        else []
    )
    eligible_count = _integer_or_none(debate.get("eligible_opinion_count"))
    if (
        not opinion_ids
        or any(not item for item in opinion_ids)
        or len(opinion_ids) != len(set(opinion_ids))
        or audit.get("eligible_opinion_count") != len(opinion_ids)
        or eligible_count != len(opinion_ids)
    ):
        malformed.append("eligible_opinion_binding")
    actual_round0_sources = source_ids(round0)
    actual_round1_sources = source_ids(round1)
    if sorted(actual_round0_sources) != sorted(opinion_ids):
        malformed.append("round0_source_opinion_ids")
    if any(not item for item in actual_round1_sources) or not set(
        actual_round1_sources
    ).issubset(set(opinion_ids)):
        malformed.append("round1_source_opinion_ids")
    for field, actual in (
        ("round0_message_ids", message_ids(round0)),
        ("round0_source_opinion_ids", actual_round0_sources),
        ("round1_message_ids", message_ids(round1)),
        ("round1_source_opinion_ids", actual_round1_sources),
        ("round2_message_ids", message_ids(round2)),
    ):
        recorded = audit.get(field, [])
        recorded = (
            [str(item) for item in recorded]
            if isinstance(recorded, list)
            else []
        )
        if recorded != actual or any(not item for item in actual):
            malformed.append(field)
    conflicts = _integer_or_none(debate.get("conflict_count"))
    responses = _integer_or_none(debate.get("response_count"))
    if (
        conflicts is None
        or responses is None
        or conflicts != responses
        or len(round1) != 2 * conflicts
        or audit.get("conflict_count") != conflicts
        or audit.get("response_count") != responses
    ):
        malformed.append("challenge_response_binding")
    if len(round0) != len(opinion_ids) or len(round2) != 1:
        malformed.append("round_message_binding")
    if audit.get("recommended_candidate_id") != debate.get(
        "recommended_candidate_id"
    ) or not audit.get("recommended_candidate_id"):
        malformed.append("recommended_candidate_id")
    debate_rejections = debate.get("compromise_rejections", [])
    debate_rejections = (
        debate_rejections if isinstance(debate_rejections, list) else []
    )
    audit_rejections = audit.get("rejections", [])
    audit_rejections = (
        audit_rejections if isinstance(audit_rejections, list) else []
    )
    if (
        audit.get("rejection_count") != len(debate_rejections)
        or hash_json(audit_rejections) != hash_json(debate_rejections)
    ):
        malformed.append("rejections")
    partitions = _compromise_proposal_partitions(debate)
    if (
        partitions["native_round2_registry"]
        or partitions["native_round2_proposals"]
    ):
        malformed.append("native_round2_registry_not_empty")
    if debate.get("compromise_generation_status") != (
        "no_compromise_proposed"
    ):
        malformed.append("compromise_generation_status")
    if malformed:
        failures.append(
            f"{treatment_id}_no_compromise_audit_incomplete:"
            + ",".join(sorted(set(malformed)))
        )
        return False
    return True


def _validate_reconciled_proposal_lineage(
    treatment_id: str,
    debate: Mapping[str, Any],
    trace: Mapping[str, Any],
    failures: list[str],
) -> None:
    """Cross-bind projected Round-2 source rows to execution children.

    A source alias supports treatment-level attribution, but it is not valid
    evidence when the child proposal is absent from the execution registry,
    declaration set, or causal trace.  Source and child remain one proposal
    lineage and are therefore not double-counted.
    """

    def rows(field: str) -> list[dict[str, Any]]:
        values = debate.get(field, [])
        return [
            dict(item) for item in values if isinstance(item, Mapping)
        ] if isinstance(values, list) else []

    registry = rows("compromise_proposal_registry")
    declarations = [
        item
        for field in ("compromise_directives", "compromise_actions")
        for item in rows(field)
    ]
    registry_by_id = {
        str(item.get("proposal_id")): item
        for item in registry
        if item.get("proposal_id")
    }
    declaration_ids = {
        str(item.get("proposal_id"))
        for item in declarations
        if item.get("proposal_id")
    }
    native_source_ids = {
        str(item.get("proposal_id"))
        for item in rows("round2_compromise_proposal_registry")
        if item.get("proposal_id")
    }
    raw_rounds = trace.get("rounds", [])
    trace_rows = [
        dict(item)
        for round_item in raw_rounds
        if isinstance(round_item, Mapping)
        and isinstance(round_item.get("proposal_causality"), list)
        for item in round_item.get("proposal_causality", [])
        if isinstance(item, Mapping)
    ] if isinstance(raw_rounds, list) else []

    def causal_round(item: Mapping[str, Any]) -> int:
        value = _integer_or_none(item.get("optimization_round"))
        if value is None:
            value = _integer_or_none(item.get("round"))
        return int(value or 0)

    trace_by_id: dict[str, list[dict[str, Any]]] = {}
    for item in trace_rows:
        proposal_id = str(item.get("proposal_id") or "")
        if proposal_id:
            trace_by_id.setdefault(proposal_id, []).append(item)

    alias_pairs: set[tuple[str, str, int]] = set()
    lifecycle_fields = (
        "accepted",
        "consumed",
        "change_observed",
        "adopted",
        "causal_status",
        "proposed_plan_id",
        "adopted_plan_id",
    )
    for alias in trace_rows:
        child_id = str(alias.get("execution_child_proposal_id") or "")
        if not child_id:
            continue
        source_id = str(alias.get("proposal_id") or "")
        alias_pairs.add((source_id, child_id, causal_round(alias)))
        prefix = f"{treatment_id}_reconciled_lineage:{source_id}:{child_id}"
        child_registry = registry_by_id.get(child_id)
        if child_registry is None:
            failures.append(f"{prefix}:missing_execution_registry")
        else:
            lineage_source = str(
                child_registry.get("parent_proposal_id")
                or child_registry.get("upstream_proposal_id")
                or ""
            )
            if lineage_source != source_id:
                failures.append(f"{prefix}:registry_parent_mismatch")
        if child_id not in declaration_ids:
            failures.append(f"{prefix}:missing_execution_declaration")
        matching_children = [
            item
            for item in trace_by_id.get(child_id, [])
            if causal_round(item) == causal_round(alias)
        ]
        if not matching_children:
            failures.append(f"{prefix}:missing_execution_causality")
            continue
        if len(matching_children) != 1:
            failures.append(f"{prefix}:duplicate_execution_causality")
        if any(
            any(
                alias.get(field) != child.get(field)
                for field in lifecycle_fields
            )
            for child in matching_children
        ):
            failures.append(f"{prefix}:lifecycle_mismatch")

    for child_id, child_registry in registry_by_id.items():
        source_id = str(
            child_registry.get("parent_proposal_id")
            or child_registry.get("upstream_proposal_id")
            or ""
        )
        if not (
            source_id in native_source_ids
            and child_id != source_id
            and not str(child_registry.get("binding_status") or "").startswith(
                "rejected:"
            )
        ):
            continue
        child_rows = trace_by_id.get(child_id, [])
        if not child_rows:
            failures.append(
                f"{treatment_id}_reconciled_lineage:{source_id}:{child_id}:"
                "missing_execution_causality"
            )
            continue
        for round_number in sorted({causal_round(item) for item in child_rows}):
            if (source_id, child_id, round_number) not in alias_pairs:
                failures.append(
                    f"{treatment_id}_reconciled_lineage:{source_id}:{child_id}:"
                    f"missing_source_alias:r{round_number}"
                )


def _validate_optimization_treatment_contract(
    treatment_id: str,
    debate: Mapping[str, Any],
    trace: Mapping[str, Any],
    failures: list[str],
) -> None:
    """Fail closed when an executable treatment did not execute its evidence."""

    context_failures = trace.get("regeneration_integrity_failures", [])
    if isinstance(context_failures, list):
        failures.extend(
            f"regeneration_context_integrity:{item}"
            for item in context_failures
            if str(item).strip()
        )
    elif context_failures:
        failures.append("regeneration_context_integrity:malformed")

    if treatment_id not in {"M4", "G4"}:
        return
    _validate_reconciled_proposal_lineage(
        treatment_id,
        debate,
        trace,
        failures,
    )
    proposal_scope = "native_round2" if treatment_id == "G4" else "all"
    evidence = _compromise_proposal_evidence(
        debate,
        trace,
        proposal_scope=proposal_scope,
    )
    valid_native_no_action = False
    if treatment_id == "G4" and not evidence.get("declared_proposal_count"):
        no_action_failures: list[str] = []
        valid_native_no_action = _validate_round2_no_compromise_contract(
            "G4",
            debate,
            no_action_failures,
        )
    proposal_count = _validate_compromise_proposal_contract(
        treatment_id,
        debate,
        evidence,
        failures,
        proposals_required=(
            treatment_id == "G4" and not valid_native_no_action
        ),
        proposal_scope=proposal_scope,
    )
    if proposal_count <= 0:
        return
    terminal_pre_execution_rejection = (
        evidence.get("all_terminal_pre_execution_rejection") is True
    )
    if not terminal_pre_execution_rejection:
        if trace.get("executable_agent_guidance_present") is not True:
            failures.append(f"{treatment_id}_compromise_not_executable")
        completed_rounds = _integer_or_none(
            trace.get("completed_optimization_rounds")
        )
        if completed_rounds is None or completed_rounds < 1:
            failures.append(
                f"{treatment_id}_compromise_optimization_not_executed"
            )
    rounds = trace.get("rounds", [])
    if isinstance(rounds, list):
        for round_item in rounds:
            if not isinstance(round_item, Mapping):
                continue
            round_number = int(
                _integer_or_none(
                    round_item.get("round", round_item.get("optimization_round", 0))
                )
                or 0
            )
            if round_number <= 0 or int(
                _integer_or_none(round_item.get("regenerated_candidate_count")) or 0
            ) <= 0:
                continue
            summaries = round_item.get("regenerated_candidate_summary", [])
            if not isinstance(summaries, list) or not summaries:
                failures.append(
                    f"{treatment_id}_missing_regenerated_candidate_summary:r{round_number}"
                )
                continue
            for row in summaries:
                if not isinstance(row, Mapping):
                    failures.append(
                        f"{treatment_id}_malformed_regenerated_candidate_summary:r{round_number}"
                    )
                    continue
                required = (
                    "candidate_lineage_id",
                    "parent_plan_id",
                    "optimization_phase",
                    "optimization_session_id",
                    "optimization_content_hash",
                    "semantic_plan_hash",
                    "plan_version_hash",
                    "before_candidate_found",
                )
                missing = [
                    field
                    for field in required
                    if row.get(field) in {None, ""}
                ]
                if missing:
                    failures.append(
                        f"{treatment_id}_regenerated_lineage_incomplete:r{round_number}:"
                        + ",".join(missing)
                    )
                if row.get("before_candidate_found") is not True:
                    failures.append(
                        f"{treatment_id}_regenerated_parent_not_found:r{round_number}"
                    )
                if round_number > 1 and row.get("before_match_basis") != "parent_plan_id":
                    failures.append(
                        f"{treatment_id}_round_parent_not_immediate:r{round_number}"
                    )


def _validate_m1_direct_proposal_contract(
    workflow: Mapping[str, Any],
    trace: Mapping[str, Any],
    failures: list[str],
) -> None:
    """Require the single Dispatcher treatment to expose a closed lifecycle."""

    if "m1_direct_proposal_audit" not in workflow:
        failures.append("M1_direct_proposal_audit_missing")
        return
    audit = workflow.get("m1_direct_proposal_audit", {})
    if not isinstance(audit, Mapping):
        failures.append("M1_direct_proposal_audit_missing")
        return
    registry = audit.get("proposal_registry", [])
    registry = registry if isinstance(registry, list) else []
    if not registry:
        evidence = audit.get("no_action_evidence", {})
        evidence = evidence if isinstance(evidence, Mapping) else {}
        observed_dispatcher_opinions = [
            opinion
            for opinion in workflow.get("a2a_opinions", [])
            if isinstance(opinion, Mapping)
            and str(opinion.get("agent_name") or "")
            == "DispatcherAgent"
            and str(opinion.get("opinion_id") or "")
        ]
        observed_ids = [
            str(opinion.get("opinion_id"))
            for opinion in observed_dispatcher_opinions
        ]
        recorded_ids = evidence.get("dispatcher_opinion_ids", [])
        recorded_ids = (
            [str(item) for item in recorded_ids]
            if isinstance(recorded_ids, list)
            else []
        )
        inspected = evidence.get("guidance_collections_inspected", [])
        inspected = set(inspected) if isinstance(inspected, list) else set()
        missing_evidence: list[str] = []
        if audit.get("status") != "no_action_proposed":
            missing_evidence.append("status")
        if audit.get("lifecycle_closed") is not True:
            missing_evidence.append("lifecycle_closed")
        if evidence.get("source_agent") != "DispatcherAgent":
            missing_evidence.append("source_agent")
        if evidence.get("decision") != "no_action_proposed":
            missing_evidence.append("decision")
        if (
            evidence.get("reason")
            != "dispatcher_returned_no_typed_executable_guidance"
        ):
            missing_evidence.append("reason")
        if evidence.get("executable_proposal_count") != 0:
            missing_evidence.append("executable_proposal_count")
        required_collections = {
            "metadata.optimization_directives",
            "metadata.optimization_actions",
        }
        if not required_collections.issubset(inspected):
            missing_evidence.append("guidance_collections_inspected")
        if not observed_dispatcher_opinions:
            missing_evidence.append("observed_dispatcher_opinion")
        if evidence.get("dispatcher_opinion_count") != len(
            observed_dispatcher_opinions
        ):
            missing_evidence.append("dispatcher_opinion_count")
        if sorted(recorded_ids) != sorted(observed_ids):
            missing_evidence.append("dispatcher_opinion_ids")
        if missing_evidence:
            failures.append(
                "M1_no_action_evidence_incomplete:"
                + ",".join(sorted(set(missing_evidence)))
            )
        return
    ids = [
        str(item.get("proposal_id") or "")
        for item in registry
        if isinstance(item, Mapping)
    ]
    if not ids or any(not item for item in ids) or len(ids) != len(set(ids)):
        failures.append("M1_dispatcher_proposal_ids_missing_or_duplicate")
    if audit.get("lifecycle_closed") is not True:
        failures.append("M1_dispatcher_proposal_lifecycle_not_closed")
    causal_rows = [
        row
        for round_item in trace.get("rounds", [])
        if isinstance(round_item, Mapping)
        for row in round_item.get("proposal_causality", [])
        if isinstance(row, Mapping)
        and str(row.get("proposal_id") or "") in set(ids)
    ]
    matched_ids = {
        str(row.get("proposal_id") or "") for row in causal_rows
    }
    if set(ids) != matched_ids:
        failures.append(
            "M1_dispatcher_proposal_causality_incomplete:"
            + ",".join(sorted(set(ids) - matched_ids))
        )
    for row in causal_rows:
        missing = [
            field
            for field in (
                "accepted",
                "consumed",
                "change_observed",
                "adopted",
                "causal_status",
            )
            if field not in row
        ]
        if missing:
            failures.append(
                "M1_dispatcher_proposal_causal_row_incomplete:"
                f"{row.get('proposal_id')}:" + ",".join(missing)
            )


def _validate_formal_zero_proposal_contract(
    trace: Mapping[str, Any],
    failures: list[str],
) -> None:
    """Reject any formal no-op round that changes candidate selection.

    A formal treatment may alter the current plan only through a validated,
    executable proposal.  QualityGate state or a pre-existing candidate score
    is not an intervention.  This validator therefore closes both the
    per-round selection path and the all-no-op initial-to-final trace.
    """

    if not isinstance(trace.get("experiment_treatment"), Mapping):
        return
    raw_rounds = trace.get("rounds", [])
    rounds = [
        item
        for item in raw_rounds
        if isinstance(item, Mapping)
        and int(_integer_or_none(item.get("round")) or 0) > 0
    ] if isinstance(raw_rounds, list) else []
    observed_counts: list[int] = []
    for row in rounds:
        round_number = int(_integer_or_none(row.get("round")) or 0)
        count = _integer_or_none(
            row.get("validated_executable_proposal_count")
        )
        if count is None:
            failures.append(
                f"formal_missing_validated_proposal_count:r{round_number}"
            )
            continue
        observed_counts.append(count)
        if count > 0:
            continue
        if row.get("regeneration_skipped_reason") != (
            "no_validated_executable_proposals"
        ):
            failures.append(
                f"formal_zero_proposal_missing_skip_reason:r{round_number}"
            )
        if row.get("selection_locked_reason") != (
            "formal_zero_proposal_preserve_current_plan"
        ):
            failures.append(
                f"formal_zero_proposal_selection_not_locked:r{round_number}"
            )
        if int(
            _integer_or_none(row.get("regenerated_candidate_count")) or 0
        ) != 0:
            failures.append(
                f"formal_zero_proposal_regenerated_candidates:r{round_number}"
            )
        if row.get("adopted") is not False:
            failures.append(
                f"formal_zero_proposal_round_adopted:r{round_number}"
            )
        source_plan_id = str(row.get("source_plan_id") or "")
        proposed_plan_id = str(row.get("proposed_plan_id") or "")
        new_best_plan_id = str(row.get("new_best_plan_id") or "")
        if not source_plan_id or proposed_plan_id != source_plan_id:
            failures.append(
                f"formal_zero_proposal_proposed_plan_changed:r{round_number}"
            )
        if not source_plan_id or new_best_plan_id != source_plan_id:
            failures.append(
                f"formal_zero_proposal_best_plan_changed:r{round_number}"
            )

    if rounds and len(observed_counts) == len(rounds) and all(
        count == 0 for count in observed_counts
    ):
        initial_plan_id = str(trace.get("initial_plan_id") or "")
        final_plan_id = str(trace.get("final_plan_id") or "")
        if not initial_plan_id or final_plan_id != initial_plan_id:
            failures.append("formal_all_zero_proposal_final_plan_changed")
        initial_fingerprint = str(
            trace.get("initial_plan_execution_fingerprint") or ""
        )
        final_fingerprint = str(
            trace.get("final_plan_execution_fingerprint") or ""
        )
        if (
            initial_fingerprint
            and final_fingerprint
            and final_fingerprint != initial_fingerprint
        ):
            failures.append(
                "formal_all_zero_proposal_execution_fingerprint_changed"
            )


def _validate_optimization_trace_treatment_binding(
    configured_treatment: Mapping[str, Any],
    trace: Mapping[str, Any],
    failures: list[str],
) -> None:
    """Require the trace to carry the exact preregistered treatment."""

    if not configured_treatment:
        return
    observed = trace.get("experiment_treatment")
    if not isinstance(observed, Mapping):
        failures.append("optimization_trace_treatment_missing")
        return
    if hash_json(dict(observed)) != hash_json(dict(configured_treatment)):
        failures.append("optimization_trace_treatment_mismatch")


def _validate_optimization_trace_plan_binding(
    workflow: Mapping[str, Any],
    trace: Mapping[str, Any],
    *,
    planning_plan_id: str | None,
    planning_plan_fingerprint: str | None,
    failures: list[str],
) -> None:
    """Cross-bind optimization self-reports to independently stored plans."""

    if not isinstance(trace.get("experiment_treatment"), Mapping):
        return
    trace_final_plan_id = str(trace.get("final_plan_id") or "")
    trace_final_fingerprint = str(
        trace.get("final_plan_execution_fingerprint") or ""
    )
    if not trace_final_plan_id or trace_final_plan_id != str(
        planning_plan_id or ""
    ):
        failures.append("optimization_trace_final_plan_id_mismatch")
    if not trace_final_fingerprint or trace_final_fingerprint != str(
        planning_plan_fingerprint or ""
    ):
        failures.append("optimization_trace_final_fingerprint_mismatch")

    trace_initial_plan_id = str(trace.get("initial_plan_id") or "")
    trace_initial_fingerprint = str(
        trace.get("initial_plan_execution_fingerprint") or ""
    )
    judge_selected_candidate_id = str(
        workflow.get("judge_selected_candidate_id")
        or _nested(workflow, "judge_decision", "selected_plan_id")
        or ""
    )
    if not judge_selected_candidate_id:
        failures.append("optimization_input_judge_plan_id_missing")
    elif trace_initial_plan_id != judge_selected_candidate_id:
        failures.append("optimization_trace_initial_plan_id_mismatch")

    initial_candidates = workflow.get("initial_candidate_plans")
    initial_candidates = (
        initial_candidates if isinstance(initial_candidates, list) else []
    )
    actual_initial_plan = next(
        (
            item
            for item in initial_candidates
            if isinstance(item, Mapping)
            and str(item.get("plan_id") or "") == trace_initial_plan_id
        ),
        None,
    )
    if actual_initial_plan is None:
        failures.append("optimization_input_plan_evidence_missing")
        return
    actual_initial_fingerprint = build_execution_fingerprint(
        actual_initial_plan
    )
    if not actual_initial_fingerprint:
        failures.append("optimization_input_plan_fingerprint_missing")
    elif trace_initial_fingerprint != actual_initial_fingerprint:
        failures.append("optimization_trace_initial_fingerprint_mismatch")


def _validate_advisor_proposal_lifecycle(
    configured_treatment: Mapping[str, Any],
    trace: Mapping[str, Any],
    failures: list[str],
) -> None:
    """Cross-bind formal Advisor declarations to OptimizationLoop outcomes."""

    if configured_treatment.get("optimization_advisor_enabled") is not True:
        return
    rounds = trace.get("rounds", [])
    rounds = rounds if isinstance(rounds, list) else []
    execution_rounds = [
        row
        for row in rounds
        if isinstance(row, Mapping)
        and int(_integer_or_none(row.get("round")) or 0) > 0
    ]
    for round_item in execution_rounds:
        if round_item.get("legacy_agent_guidance_synthesis") != (
            "disabled_by_experiment_treatment"
        ):
            failures.append(
                "advisor_formal_legacy_agent_guidance_synthesis_not_disabled:"
                f"r{int(_integer_or_none(round_item.get('round')) or 0)}"
            )

    registry_raw = trace.get("advisor_proposal_registry")
    if not isinstance(registry_raw, list):
        failures.append("advisor_proposal_registry_missing_or_malformed")
        return
    registry = [row for row in registry_raw if isinstance(row, Mapping)]
    if len(registry) != len(registry_raw):
        failures.append("advisor_proposal_registry_contains_malformed_rows")
    status = str(trace.get("advisor_proposal_registry_status") or "")
    if not registry:
        allowed_no_proposal_statuses = {
            "no_explicit_advisor_proposals",
            "optimization_not_triggered",
        }
        if status not in allowed_no_proposal_statuses:
            failures.append(
                "advisor_no_proposal_evidence_missing_or_invalid:"
                f"{status or 'missing'}"
            )
        return

    if status != "lifecycle_closed":
        failures.append(
            f"advisor_proposal_registry_lifecycle_not_closed:{status or 'missing'}"
        )
    if trace.get("advisor_proposal_registry_hash") != hash_json(registry):
        failures.append("advisor_proposal_registry_hash_mismatch")

    ids = [str(row.get("proposal_id") or "") for row in registry]
    if any(not item for item in ids) or len(ids) != len(set(ids)):
        failures.append("advisor_proposal_ids_missing_or_duplicate")
    registry_by_id = {
        str(row.get("proposal_id")): row
        for row in registry
        if row.get("proposal_id")
    }
    for proposal_id, row in registry_by_id.items():
        missing = []
        if not proposal_id.startswith("advisor::"):
            missing.append("namespaced_proposal_id")
        if row.get("proposal_namespace") != "optimization_advisor":
            missing.append("proposal_namespace")
        if row.get("advisor_proposal_kind") != "optimization_directive":
            missing.append("formal_explicit_proposal_kind")
        semantic_hash = str(row.get("proposal_semantic_hash") or "")
        if len(semantic_hash) != 64:
            missing.append("proposal_semantic_hash")
        if row.get("lifecycle_closed") is not True:
            missing.append("lifecycle_closed")
        if missing:
            failures.append(
                f"advisor_registry_row_incomplete:{proposal_id}:"
                + ",".join(missing)
            )

    trace_rows = [
        row
        for round_item in execution_rounds
        for row in round_item.get("proposal_causality", [])
        if isinstance(row, Mapping)
        and row.get("proposal_namespace") == "optimization_advisor"
        and row.get("advisor_proposal_kind") == "optimization_directive"
    ]
    causal_by_id: dict[str, list[Mapping[str, Any]]] = {}
    for row in trace_rows:
        causal_by_id.setdefault(str(row.get("proposal_id") or ""), []).append(row)
    if set(causal_by_id) != set(registry_by_id):
        failures.append(
            "advisor_registry_trace_id_mismatch:registry="
            + ",".join(sorted(set(registry_by_id) - set(causal_by_id)))
            + ";trace="
            + ",".join(sorted(set(causal_by_id) - set(registry_by_id)))
        )
    lifecycle_fields = (
        "accepted",
        "consumed",
        "change_observed",
        "adopted",
        "causal_status",
    )
    for proposal_id, rows_for_id in causal_by_id.items():
        if len(rows_for_id) != 1:
            failures.append(
                f"advisor_proposal_causal_row_count:{proposal_id}:"
                f"{len(rows_for_id)}"
            )
            continue
        causal = rows_for_id[0]
        registry_row = registry_by_id.get(proposal_id)
        if registry_row is None:
            continue
        missing = [field for field in lifecycle_fields if field not in causal]
        if missing:
            failures.append(
                f"advisor_proposal_causal_row_incomplete:{proposal_id}:"
                + ",".join(missing)
            )
            continue
        for field in ("accepted", "consumed", "change_observed", "adopted"):
            if registry_row.get(field) != (causal.get(field) is True):
                failures.append(
                    f"advisor_registry_causal_value_mismatch:{proposal_id}:{field}"
                )
        if registry_row.get("lifecycle_status") != causal.get("causal_status"):
            failures.append(
                f"advisor_registry_causal_value_mismatch:{proposal_id}:causal_status"
            )


def _validate_judge_execution_guidance_contract(
    workflow: Mapping[str, Any],
    trace: Mapping[str, Any],
    failures: list[str],
) -> None:
    """Validate Judge proposal identities only when guidance was declared."""

    decision = workflow.get("judge_decision", {})
    if not isinstance(decision, Mapping):
        return
    audit = decision.get("execution_guidance_audit", {})
    if not isinstance(audit, Mapping):
        return
    registry = audit.get("proposal_registry", [])
    registry = registry if isinstance(registry, list) else []
    if not registry:
        return
    ids = [
        str(item.get("proposal_id") or "")
        for item in registry
        if isinstance(item, Mapping)
    ]
    if not ids or any(not item for item in ids) or len(ids) != len(set(ids)):
        failures.append("judge_proposal_ids_missing_or_duplicate")
    if audit.get("lifecycle_closed") is not True:
        failures.append("judge_proposal_lifecycle_not_closed")
    terminal_ids: set[str] = set()
    for item in registry:
        if not isinstance(item, Mapping):
            continue
        proposal_id = str(item.get("proposal_id") or "")
        terminal = bool(
            str(item.get("binding_status") or "").startswith("rejected:")
            or item.get("final_causal_status")
            == "rejected_target_reconciliation"
        )
        if not terminal:
            continue
        terminal_ids.add(proposal_id)
        if not (
            item.get("rejected_reason")
            or str(item.get("binding_status") or "").startswith("rejected:")
        ):
            failures.append(
                f"judge_terminal_rejection_evidence_missing:{proposal_id}"
            )
    trace_rows = [
        row
        for round_item in trace.get("rounds", [])
        if isinstance(round_item, Mapping)
        for row in round_item.get("proposal_causality", [])
        if isinstance(row, Mapping)
        and str(row.get("proposal_id") or "") in set(ids)
    ]
    matched = {
        str(row.get("proposal_id") or "") for row in trace_rows
    }
    required_trace_ids = set(ids) - terminal_ids
    if not required_trace_ids.issubset(matched):
        failures.append(
            "judge_proposal_causality_incomplete:"
            + ",".join(sorted(required_trace_ids - matched))
        )


def _planning_minimum_battery(plan: Mapping[str, Any]) -> float | None:
    values: list[float] = []
    for schedule in plan.get("robot_schedules", []):
        if not isinstance(schedule, Mapping):
            continue
        for point in schedule.get("battery_curve", []):
            if not isinstance(point, Mapping):
                continue
            value = _number_or_none(point.get("battery"))
            if value is not None:
                values.append(value)
    metrics = plan.get("metrics", {})
    if isinstance(metrics, Mapping):
        for detail in metrics.get("energy_robot_details", []):
            if not isinstance(detail, Mapping):
                continue
            for key in ("remaining_battery", "battery_before"):
                value = _number_or_none(detail.get(key))
                if value is not None:
                    values.append(value)
    return min(values) if values else None


def _campaign_data_paths(campaign: ResearchCampaign) -> list[Path]:
    paths = {
        Path(str(_parameters(case)["dataset_path"])).resolve()
        for case in campaign.iter_case_specs()
    }
    return sorted(paths, key=lambda path: path.as_posix())


def _tracked_worktree_dirty(repo_root: Path) -> bool:
    """Return whether tracked or untracked source evidence is not committed."""

    try:
        completed = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return True
    return bool(completed.stdout.strip())


@contextmanager
def isolated_output_root(path: Path) -> Iterator[None]:
    """Temporarily route every legacy ``outputs`` write into one attempt."""

    key = "HMARS_OUTPUT_ROOT"
    previous = os.environ.get(key)
    path.mkdir(parents=True, exist_ok=True)
    os.environ[key] = str(path.resolve())
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(
                sanitize_for_persistence(to_jsonable(value)),
                stream,
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
                allow_nan=False,
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _artifact_storage_evidence(
    campaign: ResearchCampaign,
    *,
    primary_reference_paths: Sequence[Path],
    compacted_runtime: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Return measured logical, compressed, and deduplication evidence."""

    references = [
        campaign.artifact_store.read_reference(path)
        for path in primary_reference_paths
    ]
    references.extend(
        {
            "content_sha256": str(item["content_sha256"]),
            "uncompressed_size": int(item["uncompressed_size"]),
            "compressed_size": int(item["compressed_size"]),
        }
        for item in compacted_runtime
    )
    logical_uncompressed = sum(
        int(item["uncompressed_size"]) for item in references
    )
    logical_compressed = sum(
        int(item["compressed_size"]) for item in references
    )
    unique_by_content: dict[str, Mapping[str, Any]] = {}
    for item in references:
        unique_by_content.setdefault(str(item["content_sha256"]), item)
    physical_compressed = sum(
        int(item["compressed_size"]) for item in unique_by_content.values()
    )
    return {
        "schema_version": "research_artifact_storage_evidence_v1",
        "storage": "campaign_local_content_addressed_store",
        "encoding": "gzip+canonical-json",
        "reference_count": len(references),
        "unique_content_count": len(unique_by_content),
        "deduplicated_reference_count": len(references) - len(unique_by_content),
        "runtime_compacted_file_count": len(compacted_runtime),
        "logical_uncompressed_size_bytes": logical_uncompressed,
        "logical_compressed_size_bytes": logical_compressed,
        "physical_compressed_size_bytes": physical_compressed,
        "logical_compression_reduction": (
            round(1.0 - logical_compressed / logical_uncompressed, 8)
            if logical_uncompressed
            else 0.0
        ),
        "physical_storage_reduction": (
            round(1.0 - physical_compressed / logical_uncompressed, 8)
            if logical_uncompressed
            else 0.0
        ),
    }


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _split_csv(values: Sequence[str] | None, default: Sequence[str]) -> tuple[str, ...]:
    if not values:
        return tuple(default)
    result: list[str] = []
    for value in values:
        result.extend(item.strip() for item in value.split(",") if item.strip())
    return tuple(result)


def _split_int_csv(values: Sequence[str] | None, default: Sequence[int]) -> tuple[int, ...]:
    return tuple(int(item) for item in _split_csv(values, [str(value) for value in default]))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create or resume a preregistered H-MARS experiment campaign."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create", help="Generate datasets and freeze the case matrix.")
    create.add_argument("--campaign-root", type=Path, required=True)
    create.add_argument("--dataset-root", type=Path)
    create.add_argument("--campaign-id")
    create.add_argument("--phase", choices=SUPPORTED_PHASES, required=True)
    create.add_argument("--topologies", action="append")
    create.add_argument("--profiles", action="append")
    create.add_argument("--scales", action="append")
    create.add_argument("--seeds", action="append")
    create.add_argument("--treatments", action="append")
    create.add_argument("--run-modes", action="append")
    create.add_argument("--repeats", type=int)
    create.add_argument(
        "--dynamic-event-regime",
        choices=("standard_dynamic", "high_disruption"),
        default=DEFAULT_DYNAMIC_EVENT_REGIME,
    )
    create.add_argument("--allow-unsupported", action="store_true")
    create.add_argument("--git-commit")

    resume = commands.add_parser("resume", help="Run or resume registered cases.")
    resume.add_argument("--campaign-root", type=Path, required=True)
    resume.add_argument("--case-id", action="append")
    resume.add_argument("--stop-on-error", action="store_true")
    resume.add_argument(
        "--skip-environment-verification",
        action="store_true",
        help="Development diagnostics only; formal campaigns should never use this.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "create":
        preset = PHASE_PRESETS[args.phase]
        campaign_id = args.campaign_id or (
            f"{args.phase}_{int(time.time())}"
        )
        dataset_root = args.dataset_root or (
            args.campaign_root.parent / f"{args.campaign_root.name}_datasets"
        )
        campaign = create_campaign(
            campaign_root=args.campaign_root,
            dataset_root=dataset_root,
            campaign_id=campaign_id,
            phase=args.phase,
            topologies=_split_csv(args.topologies, preset.topologies),
            profiles=_split_csv(args.profiles, preset.profiles),
            scales=_split_csv(args.scales, preset.scales),
            seeds=_split_int_csv(args.seeds, preset.seeds),
            treatments=_split_csv(args.treatments, preset.treatments),
            run_modes=_split_csv(args.run_modes, preset.run_modes),
            repeats=args.repeats or preset.repeats,
            dynamic_event_regime=args.dynamic_event_regime,
            allow_unsupported=args.allow_unsupported,
            git_commit=args.git_commit,
            repo_root=Path.cwd(),
            verify_git_commit_against_head=True,
        )
        print(
            json.dumps(
                {
                    "campaign_root": str(campaign.root),
                    "dataset_root": str(Path(dataset_root).resolve()),
                    "campaign_id": campaign.manifest["campaign_id"],
                    "case_count": len(campaign.case_ids()),
                    "phase": args.phase,
                    "next_command": (
                        f'"{project_venv_executable()}" '
                        "scripts/research/run_campaign.py resume "
                        f'--campaign-root "{campaign.root}"'
                    ),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    result = execute_campaign(
        args.campaign_root,
        resume=True,
        case_ids=args.case_id,
        verify_environment=not args.skip_environment_verification,
        stop_on_error=args.stop_on_error,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 1 if result["execution_counts"]["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
