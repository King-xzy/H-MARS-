"""Tests for the formal campaign execution adapter.

The smoke tests use a fake executor and therefore never access a real LLM API.
"""

from __future__ import annotations

import json
import os
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

import pytest

import scripts.research.run_campaign as campaign_runner

from scripts.research.run_campaign import (
    DEBATE_EXECUTION_TREATMENTS,
    PHASE_PRESETS,
    ProductionCaseExecutor,
    UnsupportedTreatmentError,
    _apply_replanning_pairing_integrity,
    _compromise_proposal_evidence,
    _dynamic_event_evidence,
    _load_persisted_replanning_baseline,
    _mechanism_delivery_summary,
    _recover_persisted_replanning_baselines,
    _replanning_baseline_package,
    _replanning_baseline_reference_path,
    _replanning_baseline_registry_bindings,
    _validate_debate_treatment_contract,
    _validate_advisor_proposal_lifecycle,
    _validate_judge_execution_guidance_contract,
    _validate_m1_direct_proposal_contract,
    _validate_optimization_treatment_contract,
    analysis_treatment_id,
    build_production_experiment_treatment,
    build_plan_fingerprint,
    build_result_summary,
    create_campaign,
    execute_campaign,
    isolated_output_root,
    treatment_capability,
    _tracked_worktree_dirty,
)
from hmars.algorithms.game_scoring import GameScoringConfig
from hmars.a2a.debate import A2ADebateCoordinator
from hmars.core.plan_fingerprints import build_execution_fingerprint
from hmars.monitoring.research_campaign import (
    CampaignIntegrityError,
    ResearchCampaign,
    hash_file,
    hash_json,
)
from hmars.monitoring.research_runtime import ResearchRuntimeDependencyError


class FakeExecutor:
    def __init__(self, *, fail_once: bool = False):
        self.fail_once = fail_once
        self.schedule_calls = 0
        self.simulation_calls = 0

    def run_scheduling(
        self,
        case: Mapping[str, Any],
        output_root: Path,
        run_id: str,
    ) -> dict[str, Any]:
        self.schedule_calls += 1
        if self.fail_once and self.schedule_calls == 1:
            raise RuntimeError("controlled smoke failure")
        output_root.mkdir(parents=True, exist_ok=True)
        (output_root / "algorithm_trace.json").write_text(
            json.dumps({"run_id": run_id}),
            encoding="utf-8",
        )
        plan = {
            "plan_id": f"plan-{run_id}",
            "strategy_name": "nearest_greedy",
            "total_score": 0.8,
            "assignments": [
                {
                    "task_id": "task-1",
                    "robot_id": "robot-1",
                    "planned_start_time": 0,
                    "planned_end_time": 2,
                    "path": {
                        "positions": [
                            {"x": 0, "y": 0, "time_step": 0},
                            {"x": 1, "y": 0, "time_step": 1},
                        ]
                    },
                }
            ],
            "task_records": [
                {
                    "task_id": "task-1",
                    "wave_id": "wave-1",
                    "assigned_robot": "robot-1",
                    "status": "assigned",
                }
            ],
            "robot_schedules": [
                {
                    "robot_id": "robot-1",
                    "battery_curve": [
                        {"time_step": 0, "battery": 80.0},
                        {"time_step": 2, "battery": 75.0},
                    ],
                }
            ],
            "metrics": {
                "actual_strategy": "nearest_greedy",
                "canonical_score": 0.8,
                "game_total_score": 0.8,
                "game_scoring_weights": asdict(GameScoringConfig()),
                "evaluation_weight_hash": hash_json(
                    asdict(GameScoringConfig())
                ),
                "game_scoring_evidence_schema_version": (
                    "game_scoring_evidence_v2"
                ),
                "game_scoring_evidence_schema_hash": "schema-hash",
                "hard_constraint_feasible": True,
                "hard_violation_count": 0,
                "assigned_task_count": 1,
                "unassigned_task_count": 0,
                "path_planned_count": 1,
                "path_failed_count": 0,
                "game_objective_details": {
                    "deadline_satisfaction": {
                        "raw_value": {
                            "evaluated": 1,
                            "on_time": 1,
                            "average_lateness": 0.0,
                            "average_lateness_all_tasks": 0.0,
                            "average_lateness_late_tasks": 0.0,
                            "on_time_rate": 1.0,
                            "deadline_utility": 1.0,
                        },
                        "normalized_value": 1.0,
                    }
                },
                "energy_low_battery_robot_count": 0,
                "energy_critical_robot_count": 0,
                "energy_infeasible_assignment_count": 0,
                "charging_decision_count": 0,
                "queue_for_charging_count": 0,
                "charging_physics_policy": (
                    "physical_charger_rate_decimal_v1"
                ),
                "planning_energy_model": {
                    "model_id": (
                        "hmars.planning_energy."
                        "conservative_task_estimator.v1"
                    ),
                    "scope": "planning",
                    "parameters": {
                        "base_consumption_rate": 0.35,
                        "payload_consumption_rate": 0.03,
                        "turn_consumption_rate": 0.05,
                        "congestion_consumption_rate": 0.10,
                        "low_battery_threshold": 30.0,
                        "safe_battery_threshold": 45.0,
                        "reserve_battery": 10.0,
                    },
                },
                "charging_scheduler_parameters": {
                    "low_battery_threshold": 30.0,
                    "safe_battery_threshold": 45.0,
                    "critical_battery_threshold": 15.0,
                    "reserve_battery": 10.0,
                    "enable_opportunity_charging": True,
                    "opportunity_threshold": 55.0,
                    "near_charger_distance": 6,
                    "base_consumption_rate": 0.35,
                    "payload_consumption_rate": 0.03,
                    "turn_consumption_rate": 0.05,
                    "congestion_consumption_rate": 0.10,
                },
                "traffic_conflict_count": 0,
                "traffic_vertex_conflict_count": 0,
                "traffic_edge_conflict_count": 0,
                "traffic_severity_score": 0,
                "rule_violation_count": 0,
                "rule_critical_violation_count": 0,
            },
        }
        return {
            "success": True,
            "best_plan": plan,
            "requested_strategy": "nearest_greedy",
            "workflow_state": None,
            "result": {"best_plan": plan},
        }

    def run_simulation(
        self,
        case: Mapping[str, Any],
        output_root: Path,
        scheduling: Mapping[str, Any],
        run_id: str,
    ) -> dict[str, Any]:
        self.simulation_calls += 1
        output_root.mkdir(parents=True, exist_ok=True)
        (output_root / "simulation_trace.json").write_text(
            json.dumps({"run_id": run_id}),
            encoding="utf-8",
        )
        return {
            "success": True,
            "result": {
                "initial_plan_id": scheduling["best_plan"]["plan_id"],
                "final_plan_id": scheduling["best_plan"]["plan_id"],
                "frames": [
                    {
                        "time_step": 2,
                        "plan_id": scheduling["best_plan"]["plan_id"],
                    }
                ],
                "completed_tasks": ["task-1"],
                "failed_tasks": [],
                "replan_results": [],
                "task_metrics": {
                    "planned_tasks": 1,
                    "simulated_tasks": 1,
                    "completed_tasks": 1,
                    "failed_tasks": 0,
                    "unassigned_tasks": 0,
                    "inserted_runtime_tasks": 0,
                    "completion_rate": 1.0,
                },
                "deadline_metrics": {
                    "total_task_count": 1,
                    "completed_task_count": 1,
                    "on_time_task_count": 1,
                    "late_task_count": 0,
                    "total_lateness": 0,
                    "average_lateness": 0,
                    "average_lateness_all_tasks": 0,
                    "average_lateness_late_tasks": 0,
                    "max_lateness": 0,
                    "deadline_evaluated_task_count": 1,
                    "on_time_rate": 1.0,
                    "execution_on_time_rate": 1.0,
                    "deadline_utility": 1.0,
                    "deadline_satisfaction_normalized": 1.0,
                },
                "energy_metrics": {
                    "minimum_battery": 50.0,
                    "robots_below_warning_threshold": 0,
                    "robots_below_critical_threshold": 0,
                    "energy_failure_count": 0,
                    "charging_action_count": 0,
                    "unserved_charging_request_count": 0,
                    "execution_energy_model": {
                        "model_id": (
                            "hmars.simulation_energy.runtime_edge_meter.v1"
                        ),
                        "scope": "simulation_execution",
                        "parameters": {
                            "movement_energy_rate_per_edge": 0.2,
                            "idle_energy_rate_per_step": 0.0,
                        },
                    },
                    "charging_request_lifecycle_version": "1.0",
                    "initial_planned_charging_request_count": 0,
                    "adopted_replan_charging_request_count": 0,
                    "effective_charging_request_count": 0,
                    "executed_charging_action_count": 0,
                    "cancelled_charging_request_count": 0,
                    "charging_energy_shortfall_count": 0,
                    "charging_energy_shortfall_total": 0.0,
                    "orphan_charging_outcome_count": 0,
                    "duplicate_charging_action_declaration_count": 0,
                    "charging_request_conservation_ok": True,
                    "charging_request_conservation_delta": 0,
                    "charging_request_lifecycle": [],
                },
                "runtime_conflict_report": {
                    "runtime_collision_events": 0,
                    "edge_swap_events": 0,
                    "runtime_narrow_aisle_capacity_events": 0,
                    "narrow_aisle_capacity_samples": 0,
                    "shared_resource_waits": 0,
                    "congestion_exposure_samples": 0,
                    "proximity_warnings": 0,
                    "duplicate_frame_samples_removed": 0,
                },
                "quality_report": {
                    "actual_completion": 1.0,
                    "deadline_delay": 0,
                    "collision_count": 0,
                    "waiting_time": 0,
                    "energy_failure": 0,
                    "replan_success": 1.0,
                },
                "metrics": {
                    "completion_rate": 1.0,
                    "runtime_collision_events": 0,
                    "edge_swap_events": 0,
                    "shared_resource_waits": 0,
                    "total_replan_count": 0,
                    "successful_replan_count": 0,
                    "failed_replan_count": 0,
                    "replan_time_seconds": 0,
                    "replan_policy": "adaptive_safe",
                },
            },
        }


class LargeDuplicateRuntimeExecutor(FakeExecutor):
    """Emit the same large trace in both runtime stages for CAS coverage."""

    @staticmethod
    def _write_duplicate(output_root: Path) -> None:
        output_root.mkdir(parents=True, exist_ok=True)
        (output_root / "large_duplicate.json").write_text(
            json.dumps({"samples": ["identical-runtime-sample"] * 10000}),
            encoding="utf-8",
        )

    def run_scheduling(
        self,
        case: Mapping[str, Any],
        output_root: Path,
        run_id: str,
    ) -> dict[str, Any]:
        result = super().run_scheduling(case, output_root, run_id)
        self._write_duplicate(output_root)
        return result

    def run_simulation(
        self,
        case: Mapping[str, Any],
        output_root: Path,
        scheduling: Mapping[str, Any],
        run_id: str,
    ) -> dict[str, Any]:
        # The runner must not compact scheduling runtime files before the
        # simulation has consumed the scheduling result.
        assert scheduling["success"] is True
        result = super().run_simulation(case, output_root, scheduling, run_id)
        self._write_duplicate(output_root)
        return result


class FailedSchedulingResultExecutor(FakeExecutor):
    """Return the same fail-closed state produced by a failed Dispatcher."""

    def run_scheduling(
        self,
        case: Mapping[str, Any],
        output_root: Path,
        run_id: str,
    ) -> dict[str, Any]:
        self.schedule_calls += 1
        return {
            "success": False,
            "best_plan": None,
            "workflow_state": {
                "errors": [
                    "Dispatcher tool chain failed: task_allocator_tool: "
                    "CP-SAT strict mode requires an available OR-Tools solver"
                ]
            },
        }


def _campaign(tmp_path: Path):
    return create_campaign(
        campaign_root=tmp_path / "campaign",
        dataset_root=tmp_path / "datasets",
        campaign_id="smoke_campaign",
        phase="development",
        topologies=("parallel_standard",),
        profiles=("balanced",),
        scales=("small",),
        seeds=(1,),
        treatments=("A0",),
        run_modes=("mock",),
        repeats=1,
        git_commit="a" * 40,
    )


def _replanning_campaign(tmp_path: Path) -> ResearchCampaign:
    return create_campaign(
        campaign_root=tmp_path / "replanning-campaign",
        dataset_root=tmp_path / "replanning-datasets",
        campaign_id="replanning-shared-baseline",
        phase="development",
        topologies=("parallel_standard",),
        profiles=("balanced",),
        scales=("small",),
        seeds=(1,),
        treatments=("D0", "D5"),
        run_modes=("mock",),
        repeats=1,
        git_commit="a" * 40,
    )


def test_campaign_preregisters_isolated_runtime_contract(tmp_path: Path) -> None:
    campaign = _campaign(tmp_path)
    config = campaign.manifest["config"]

    assert config["research_runtime_fingerprint"]
    assert config["research_runtime_contract"]["environment_name"] == (
        ".venv-research"
    )
    assert (
        config["research_runtime_contract"]["include_system_site_packages"]
        is False
    )
    energy = config["expected_energy_contract"]
    assert energy["physical_charging_policy"] == (
        "physical_charger_rate_decimal_v1"
    )
    assert energy["planning_baseline"]["parameters"][
        "base_consumption_rate"
    ] == 0.35
    assert energy["execution_baseline"]["parameters"] == {
        "movement_energy_rate_per_edge": 0.2,
        "idle_energy_rate_per_step": 0.0,
    }
    assert config["expected_energy_contract_hash"] == energy["contract_hash"]


def test_campaign_resume_rejects_runtime_drift_before_case_claim(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    campaign = create_campaign(
        campaign_root=tmp_path / "campaign",
        dataset_root=tmp_path / "datasets",
        campaign_id="runtime-drift",
        phase="development",
        topologies=("parallel_standard",),
        profiles=("balanced",),
        scales=("small",),
        seeds=(1,),
        treatments=("A0",),
        run_modes=("mock",),
        repeats=1,
    )
    observed = campaign_runner.require_ortools_runtime()
    drifted = {**observed, "runtime_contract_fingerprint": "f" * 64}
    monkeypatch.setattr(
        campaign_runner,
        "require_ortools_runtime",
        lambda: drifted,
    )

    with pytest.raises(CampaignIntegrityError, match="runtime mismatch"):
        execute_campaign(campaign.root, executor=FakeExecutor())

    case_state = json.loads(
        next((campaign.root / "cases").glob("*.json")).read_text(
            encoding="utf-8"
        )
    )
    assert case_state["attempt_count"] == 0
    assert case_state["status"] == "pending"


def test_phase_presets_match_frozen_protocol() -> None:
    assert PHASE_PRESETS["development"].scales == ("medium",)
    assert PHASE_PRESETS["development"].seeds == (11, 23)
    assert PHASE_PRESETS["validation"].scales == ("small", "medium", "large")
    assert PHASE_PRESETS["validation"].seeds == (37,)
    assert set(DEBATE_EXECUTION_TREATMENTS).issubset(
        PHASE_PRESETS["validation"].treatments
    )
    assert "G5" in PHASE_PRESETS["validation"].treatments
    assert "M4" in PHASE_PRESETS["validation"].treatments
    assert PHASE_PRESETS["final_test"].scales == ("small", "medium", "large")
    assert PHASE_PRESETS["final_test"].seeds == (41, 53, 67)
    assert set(DEBATE_EXECUTION_TREATMENTS).issubset(
        PHASE_PRESETS["final_test"].treatments
    )
    assert "G5" in PHASE_PRESETS["final_test"].treatments
    assert "M4" in PHASE_PRESETS["final_test"].treatments
    assert "ablation" in PHASE_PRESETS
    assert "M4@optimization_advisor" in PHASE_PRESETS["ablation"].treatments


def test_mechanism_delivery_is_a_cohort_gate_not_a_per_case_requirement() -> None:
    completed = [
        {
            "case_id": "safe-no-action",
            "result_summary": {
                "observed_debate_treatment_id": "G4",
                "profile_id": "balanced",
                "debate_mechanism_delivery": False,
                "debate_mechanism_delivery_with_plan_change": False,
                "debate_native_round2_no_compromise_audited": True,
            },
        },
        {
            "case_id": "stress-no-action",
            "result_summary": {
                "observed_debate_treatment_id": "G4",
                "profile_id": "deadline_pressure",
                "debate_mechanism_delivery": False,
                "debate_mechanism_delivery_with_plan_change": False,
                "debate_native_round2_no_compromise_audited": True,
            },
        },
        {
            "case_id": "stress-delivered",
            "result_summary": {
                "observed_debate_treatment_id": "G5",
                "profile_id": "mixed_risk",
                "debate_mechanism_delivery": True,
                "debate_mechanism_delivery_with_plan_change": True,
                "debate_native_round2_no_compromise_audited": False,
            },
        },
    ]

    summary = _mechanism_delivery_summary(completed)

    assert summary["g4_g5_completed_case_count"] == 3
    assert summary["stress_case_count"] == 2
    assert summary["stress_no_compromise_case_count"] == 1
    assert summary["stress_delivery_case_count"] == 1
    assert summary["stress_plan_change_case_count"] == 1
    assert summary["final_phase_gate_passed"] is True
    assert summary["delivered_case_ids"] == ["stress-delivered"]


def test_mechanism_delivery_gate_reports_all_zero_stress_cohort() -> None:
    summary = _mechanism_delivery_summary(
        [
            {
                "case_id": "stress-no-action",
                "result_summary": {
                    "observed_debate_treatment_id": "G4",
                    "profile_id": "energy_pressure",
                    "debate_mechanism_delivery": False,
                    "debate_mechanism_delivery_with_plan_change": False,
                    "debate_native_round2_no_compromise_audited": True,
                },
            }
        ]
    )

    assert summary["final_phase_gate_evaluable"] is True
    assert summary["final_phase_gate_passed"] is False
    assert summary["mechanism_claim_status"] == "not_demonstrated"


def test_m1_is_pure_dispatcher_and_disables_optimization_advisor() -> None:
    treatment = build_production_experiment_treatment(
        treatment_id="M1",
        family="collaboration",
    )

    assert treatment.enabled_agent_roles == ("dispatcher",)
    assert treatment.optimization_advisor_enabled is False


def test_formal_advisor_registry_is_cross_bound_to_trace() -> None:
    proposal_id = (
        "advisor::runhash::r001::optimization_directive::semantichash::01"
    )
    causal = {
        "proposal_id": proposal_id,
        "proposal_namespace": "optimization_advisor",
        "advisor_proposal_kind": "optimization_directive",
        "accepted": True,
        "consumed": True,
        "change_observed": True,
        "adopted": True,
        "causal_status": "adopted_with_observed_joint_change",
    }
    registry = [
        {
            "proposal_id": proposal_id,
            "proposal_namespace": "optimization_advisor",
            "advisor_proposal_kind": "optimization_directive",
            "proposal_semantic_hash": "a" * 64,
            "lifecycle_closed": True,
            "lifecycle_status": "adopted_with_observed_joint_change",
            "accepted": True,
            "consumed": True,
            "change_observed": True,
            "adopted": True,
        }
    ]
    failures: list[str] = []
    _validate_advisor_proposal_lifecycle(
        {"optimization_advisor_enabled": True},
        {
            "advisor_proposal_registry": registry,
            "advisor_proposal_registry_status": "lifecycle_closed",
            "advisor_proposal_registry_hash": hash_json(registry),
            "rounds": [
                {"round": 0},
                {
                    "round": 1,
                    "legacy_agent_guidance_synthesis": (
                        "disabled_by_experiment_treatment"
                    ),
                    "proposal_causality": [causal],
                },
            ],
        },
        failures,
    )
    assert failures == []


def test_formal_advisor_registry_rejects_open_or_hidden_legacy_path() -> None:
    proposal_id = (
        "advisor::runhash::r001::optimization_directive::semantichash::01"
    )
    registry = [
        {
            "proposal_id": proposal_id,
            "proposal_namespace": "optimization_advisor",
            "advisor_proposal_kind": "optimization_directive",
            "proposal_semantic_hash": "b" * 64,
            "lifecycle_closed": False,
            "lifecycle_status": "missing_causal_row",
        }
    ]
    failures: list[str] = []
    _validate_advisor_proposal_lifecycle(
        {"optimization_advisor_enabled": True},
        {
            "advisor_proposal_registry": registry,
            "advisor_proposal_registry_status": "lifecycle_incomplete",
            "advisor_proposal_registry_hash": hash_json(registry),
            "rounds": [
                {
                    "round": 1,
                    "legacy_agent_guidance_synthesis": (
                        "enabled_legacy_compatibility"
                    ),
                    "proposal_causality": [],
                }
            ],
        },
        failures,
    )
    assert any(
        item.startswith(
            "advisor_formal_legacy_agent_guidance_synthesis_not_disabled"
        )
        for item in failures
    )
    assert any(
        item.startswith("advisor_proposal_registry_lifecycle_not_closed")
        for item in failures
    )
    assert any(
        item.startswith("advisor_registry_trace_id_mismatch")
        for item in failures
    )


def test_formal_advisor_no_proposal_requires_explicit_explanation() -> None:
    valid_failures: list[str] = []
    _validate_advisor_proposal_lifecycle(
        {"optimization_advisor_enabled": True},
        {
            "advisor_proposal_registry": [],
            "advisor_proposal_registry_status": (
                "no_explicit_advisor_proposals"
            ),
            "rounds": [
                {
                    "round": 1,
                    "legacy_agent_guidance_synthesis": (
                        "disabled_by_experiment_treatment"
                    ),
                }
            ],
        },
        valid_failures,
    )
    assert valid_failures == []

    missing_failures: list[str] = []
    _validate_advisor_proposal_lifecycle(
        {"optimization_advisor_enabled": True},
        {"advisor_proposal_registry": [], "rounds": []},
        missing_failures,
    )
    assert missing_failures == [
        "advisor_no_proposal_evidence_missing_or_invalid:missing"
    ]


def test_m1_direct_proposal_contract_requires_closed_causal_lifecycle() -> None:
    proposal_id = "m1_dispatcher_proposal"
    workflow = {
        "m1_direct_proposal_audit": {
            "lifecycle_closed": True,
            "proposal_registry": [{"proposal_id": proposal_id}],
        }
    }
    trace = {
        "rounds": [
            {
                "round": 1,
                "proposal_causality": [
                    {
                        "proposal_id": proposal_id,
                        "accepted": True,
                        "consumed": True,
                        "change_observed": True,
                        "adopted": True,
                        "causal_status": "adopted_with_observed_change",
                    }
                ],
            }
        ]
    }
    failures: list[str] = []

    _validate_m1_direct_proposal_contract(workflow, trace, failures)

    assert failures == []


def test_m1_direct_proposal_contract_accepts_audited_no_action() -> None:
    workflow = {
        "a2a_opinions": [
            {
                "opinion_id": "dispatcher-run-healthy",
                "agent_name": "DispatcherAgent",
            }
        ],
        "m1_direct_proposal_audit": {
            "status": "no_action_proposed",
            "lifecycle_closed": True,
            "proposal_registry": [],
            "no_action_evidence": {
                "source_agent": "DispatcherAgent",
                "dispatcher_opinion_count": 1,
                "dispatcher_opinion_ids": ["dispatcher-run-healthy"],
                "guidance_collections_inspected": [
                    "metadata.optimization_directives",
                    "metadata.optimization_actions",
                ],
                "executable_proposal_count": 0,
                "decision": "no_action_proposed",
                "reason": (
                    "dispatcher_returned_no_typed_executable_guidance"
                ),
            },
        },
    }
    failures: list[str] = []

    _validate_m1_direct_proposal_contract(
        workflow,
        {"rounds": []},
        failures,
    )

    assert failures == []


def test_m1_direct_proposal_contract_rejects_claimed_no_action_without_opinion() -> None:
    workflow = {
        "a2a_opinions": [],
        "m1_direct_proposal_audit": {
            "status": "no_action_proposed",
            "lifecycle_closed": True,
            "proposal_registry": [],
            "no_action_evidence": {
                "source_agent": "DispatcherAgent",
                "dispatcher_opinion_count": 1,
                "dispatcher_opinion_ids": ["dispatcher-not-observed"],
                "guidance_collections_inspected": [
                    "metadata.optimization_directives",
                    "metadata.optimization_actions",
                ],
                "executable_proposal_count": 0,
                "decision": "no_action_proposed",
                "reason": (
                    "dispatcher_returned_no_typed_executable_guidance"
                ),
            },
        },
    }
    failures: list[str] = []

    _validate_m1_direct_proposal_contract(
        workflow,
        {"rounds": []},
        failures,
    )

    assert len(failures) == 1
    assert failures[0].startswith("M1_no_action_evidence_incomplete:")
    assert "observed_dispatcher_opinion" in failures[0]
    assert "dispatcher_opinion_count" in failures[0]
    assert "dispatcher_opinion_ids" in failures[0]


def test_m1_direct_proposal_contract_rejects_missing_or_open_lifecycle() -> None:
    failures: list[str] = []
    _validate_m1_direct_proposal_contract({}, {"rounds": []}, failures)
    assert failures == ["M1_direct_proposal_audit_missing"]

    failures = []
    _validate_m1_direct_proposal_contract(
        {
            "m1_direct_proposal_audit": {
                "lifecycle_closed": False,
                "proposal_registry": [{"proposal_id": "m1_open"}],
            }
        },
        {"rounds": []},
        failures,
    )
    assert "M1_dispatcher_proposal_lifecycle_not_closed" in failures
    assert any(
        item.startswith("M1_dispatcher_proposal_causality_incomplete")
        for item in failures
    )


def test_component_ablations_have_unique_analysis_identity_and_g5_is_alias(
    tmp_path: Path,
) -> None:
    assert analysis_treatment_id("M4", ("traffic_safety",)) == (
        "M4@traffic_safety"
    )
    campaign = create_campaign(
        campaign_root=tmp_path / "campaign",
        dataset_root=tmp_path / "datasets",
        campaign_id="identity-and-alias",
        phase="development",
        topologies=("parallel_standard",),
        profiles=("balanced",),
        scales=("small",),
        seeds=(1,),
        treatments=(
            "M4@traffic_safety",
            "M4@charging_resource",
            "G0",
            "G5",
        ),
        run_modes=("mock",),
        repeats=1,
        git_commit="a" * 40,
    )
    identities = {
        case["parameters"]["analysis_treatment_id"]
        for case in campaign.iter_case_specs()
    }

    assert {
        "M4@traffic_safety",
        "M4@charging_resource",
        "G0",
        "M4",
    }.issubset(identities)
    assert "G5" not in identities
    aliases = campaign.manifest["config"]["evidence_aliases"]
    assert aliases == [
        {
            "analysis_treatment_id": "G5",
            "source_analysis_treatment_id": "M4",
            "source_family": "collaboration",
            "target_family": "debate",
            "reason": aliases[0]["reason"],
        }
    ]


def test_registered_llm_identity_pairs_modes_without_reusing_run_records(
    tmp_path: Path,
) -> None:
    campaign = create_campaign(
        campaign_root=tmp_path / "campaign",
        dataset_root=tmp_path / "datasets",
        campaign_id="llm-mode-pair-identities",
        phase="llm_matrix",
        topologies=("parallel_standard",),
        profiles=("balanced",),
        scales=("small",),
        seeds=(1,),
        treatments=("M4", "G5"),
        run_modes=("mock", "fast_real", "full_real"),
        repeats=2,
    )
    cases = list(campaign.iter_case_specs())
    parameters = [case["parameters"] for case in cases]

    assert len(cases) == 6
    assert len({item["scenario_cluster_id"] for item in parameters}) == 1
    assert len({item["run_record_id"] for item in parameters}) == 6
    for repeat in (1, 2):
        same_repeat = [item for item in parameters if item["repeat"] == repeat]
        assert len({item["mode_repeat_pair_id"] for item in same_repeat}) == 1
        assert len({item["run_record_id"] for item in same_repeat}) == 3
    assert "G5" not in {
        item["analysis_treatment_id"] for item in parameters
    }


@pytest.mark.parametrize(
    ("treatment_id", "round_count", "pre_judge_status"),
    (
        ("G0", 0, "disabled_by_debate_treatment"),
        ("G1", 1, "majority_vote_complete"),
        ("G2", 1, "utility_aggregation_complete"),
        ("G3", 2, "challenge_response_complete"),
        ("G4", 3, "compromise_proposed_not_executed"),
        ("G5", 3, "awaiting_judge_round_3"),
    ),
)
def test_debate_treatment_contract_accepts_only_declared_mechanism(
    treatment_id: str,
    round_count: int,
    pre_judge_status: str,
) -> None:
    debate = {
        "status": "judge_resolved",
        "pre_judge_status": pre_judge_status,
        "round_count": round_count,
        "round_message_counts": {
            "0": 0 if treatment_id == "G0" else 6,
            "1": 0 if round_count < 2 else 4,
            "2": 0,
        },
        "conflict_count": 2 if treatment_id in {"G3", "G4", "G5"} else 0,
        "response_count": 2 if treatment_id in {"G3", "G4", "G5"} else 0,
        "compromise_generation_status": (
            "proposed_not_executed"
            if treatment_id in {"G4", "G5"}
            else None
        ),
        "compromise_status": (
            "executed_not_adopted"
            if treatment_id in {"G4", "G5"}
            else None
        ),
        "judge_consumed_debate": treatment_id == "G5",
    }
    if treatment_id == "G0":
        debate.update(
            {
                "eligible_opinion_count": 6,
                "messages": [],
                "judge_consumption_enabled": False,
                "deterministic_selection_enabled": False,
                "selection_policy": "none",
                "compromise_directives": [],
                "compromise_actions": [],
            }
        )
    if treatment_id in {"G4", "G5"}:
        proposal_id = "native-round2-compromise"
        debate.update(
            {
                "compromise_directives": [
                    {
                        "agent": "TrafficSafetyAgent",
                        "proposal_id": proposal_id,
                        "proposal_origin": "native_round2",
                    }
                ],
                "compromise_actions": [],
                "compromise_proposal_registry": [
                    {
                        "proposal_id": proposal_id,
                        "proposal_kind": "parameter_directive",
                        "proposal_origin": "native_round2",
                    }
                ],
                "round2_compromise_proposal_registry": [
                    {
                        "proposal_id": proposal_id,
                        "proposal_kind": "parameter_directive",
                        "proposal_origin": "native_round2",
                    }
                ],
            }
        )
    failures: list[str] = []

    _validate_debate_treatment_contract(treatment_id, debate, failures)

    assert failures == []


def test_g0_debate_contract_rejects_judge_only_or_hidden_messages() -> None:
    debate = {
        "status": "judge_resolved",
        "pre_judge_status": "disabled_by_debate_treatment",
        "round_count": 0,
        "round_message_counts": {"0": 0, "1": 0, "2": 0},
        "eligible_opinion_count": 0,
        "messages": [{"from_agent": "TrafficSafetyAgent"}],
        "judge_consumption_enabled": False,
        "judge_consumed_debate": False,
        "deterministic_selection_enabled": False,
        "selection_policy": "none",
        "compromise_directives": [],
        "compromise_actions": [],
    }
    failures: list[str] = []

    _validate_debate_treatment_contract("G0", debate, failures)

    assert "G0_missing_independent_specialist_opinions" in failures
    assert "G0_hidden_inter_agent_messages" in failures


def test_g0_workflow_contract_binds_every_specialist_and_central_judge() -> None:
    specialist_roles = (
        "dispatcher",
        "order_priority",
        "robot_resource",
        "traffic_safety",
        "charging_resource",
        "rule_rag",
    )
    candidates = [{"plan_id": "candidate-a"}, {"plan_id": "candidate-b"}]
    opinions = [
        {
            "opinion_id": f"opinion-{role}",
            "agent_name": f"{role}-agent",
            "role": role,
            "plan_id": "candidate-a",
            "metadata": {"selected_plan_id": "candidate-a"},
        }
        for role in specialist_roles
    ]
    workflow = {
        "initial_candidate_plans": candidates,
        "a2a_opinions": [
            *opinions,
            {
                "opinion_id": "judge-opinion",
                "agent_name": "JudgeAgent",
                "role": "judge",
                "plan_id": "candidate-a",
            },
        ],
        "judge_decision": {"selected_plan_id": "candidate-a"},
    }
    debate = {
        "eligible_opinion_count": len(opinions),
        "judge_selected_candidate_id": "candidate-a",
        "judge_resolution_stage": "post_treatment_selection",
        "judge_round": None,
    }
    configured = {
        "enabled_agent_roles": [*specialist_roles, "judge", "report"]
    }
    failures: list[str] = []

    campaign_runner._validate_g0_workflow_contract(
        workflow,
        debate,
        configured,
        failures,
    )

    assert failures == []


def test_g4_debate_contract_rejects_post_judge_builder_as_round2() -> None:
    proposal_id = "derived-post-judge"
    debate = {
        "status": "judge_resolved",
        "pre_judge_status": "compromise_proposed_not_executed",
        "round_count": 3,
        "round_message_counts": {"0": 6, "1": 4, "2": 1},
        "conflict_count": 2,
        "response_count": 2,
        "compromise_generation_status": "proposed_not_executed",
        "compromise_status": "executed_adopted",
        "judge_consumed_debate": False,
        "compromise_directives": [],
        "compromise_actions": [
            {
                "agent": "OrderPriorityAgent",
                "proposal_id": proposal_id,
                "action_type": "SWAP_TASK_ORDER",
                "evidence": {
                    "debate_provenance": {
                        "materialization_stage": (
                            "post_judge_candidate_bound_action_builder"
                        )
                    }
                },
            }
        ],
        "compromise_proposal_registry": [
            {
                "proposal_id": proposal_id,
                "proposal_kind": "structural_action",
                "proposal_origin": "post_judge_candidate_bound_builder",
            }
        ],
        "derived_candidate_bound_proposal_registry": [
            {
                "proposal_id": proposal_id,
                "proposal_kind": "structural_action",
                "proposal_origin": "post_judge_candidate_bound_builder",
            }
        ],
        "round2_compromise_proposal_registry": [],
    }
    failures: list[str] = []

    _validate_debate_treatment_contract("G4", debate, failures)

    assert "G4_missing_native_round2_compromise_proposals" in failures
    assert (
        "G4_post_judge_derived_proposal_cannot_satisfy_round2_contract"
        in failures
    )


@pytest.mark.parametrize("treatment_id", ("G4", "G5"))
def test_debate_contract_accepts_production_audited_no_compromise(
    treatment_id: str,
) -> None:
    candidates = [
        {
            "plan_id": "balanced",
            "metrics": {
                "canonical_score": 0.9,
                "hard_constraint_feasible": True,
                "hard_violation_count": 0,
            },
        }
    ]
    opinions = [
        {
            "opinion_id": "dispatcher-balanced",
            "agent_name": "DispatcherAgent",
            "role": "dispatcher",
            "plan_id": "balanced",
            "position": "support",
            "objective": "dispatch",
            "reason": "The feasible candidate needs no typed adjustment.",
            "confidence": 0.9,
            "metadata": {
                "optimization_directives": [],
                "optimization_actions": [],
            },
        }
    ]
    debate = A2ADebateCoordinator().run(
        candidates[0],
        candidates,
        opinions,
        treatment_id=treatment_id,
    )
    debate["pre_judge_status"] = debate["status"]
    debate["status"] = "judge_resolved"
    debate["judge_consumed_debate"] = treatment_id == "G5"
    failures: list[str] = []

    _validate_debate_treatment_contract(treatment_id, debate, failures)
    if treatment_id == "G4":
        _validate_optimization_treatment_contract(
            "G4",
            debate,
            {
                "regeneration_integrity_failures": [],
                "rounds": [
                    {"round": 0, "adopted": False},
                    # This unrelated QualityGate round must not be credited to
                    # the empty native compromise registry.
                    {"round": 1, "adopted": True},
                ],
            },
            failures,
        )

    assert failures == []


def test_g4_no_compromise_audit_tampering_fails_closed() -> None:
    candidates = [
        {
            "plan_id": "balanced",
            "metrics": {
                "canonical_score": 0.9,
                "hard_constraint_feasible": True,
                "hard_violation_count": 0,
            },
        }
    ]
    opinions = [
        {
            "opinion_id": "dispatcher-balanced",
            "agent_name": "DispatcherAgent",
            "role": "dispatcher",
            "plan_id": "balanced",
            "position": "support",
            "objective": "dispatch",
            "reason": "No action.",
            "confidence": 0.9,
            "metadata": {},
        }
    ]
    debate = A2ADebateCoordinator().run(
        candidates[0], candidates, opinions, treatment_id="G4"
    )
    debate["pre_judge_status"] = debate["status"]
    debate["status"] = "judge_resolved"
    debate["judge_consumed_debate"] = False
    debate["round2_no_compromise_audit"]["round0_message_ids"] = [
        "forged-message"
    ]
    failures: list[str] = []

    _validate_debate_treatment_contract("G4", debate, failures)

    assert any(
        item.startswith("G4_no_compromise_audit_incomplete:")
        for item in failures
    )
    assert "G4_missing_native_round2_compromise_proposals" in failures


def test_g5_contract_requires_judge_consumption_of_three_round_debate() -> None:
    failures: list[str] = []
    _validate_debate_treatment_contract(
        "G5",
        {
            "status": "judge_resolved",
            "pre_judge_status": "awaiting_judge_round_3",
            "round_count": 3,
            "round_message_counts": {"0": 6, "1": 4, "2": 1},
            "conflict_count": 2,
            "response_count": 2,
            "judge_consumed_debate": False,
            "compromise_generation_status": "proposed_not_executed",
            "compromise_status": "executed_not_adopted",
            "compromise_directives": [
                {
                    "agent": "TrafficSafetyAgent",
                    "proposal_id": "native-g5",
                    "proposal_origin": "native_round2",
                }
            ],
            "compromise_proposal_registry": [
                {
                    "proposal_id": "native-g5",
                    "proposal_kind": "parameter_directive",
                    "proposal_origin": "native_round2",
                }
            ],
            "round2_compromise_proposal_registry": [
                {
                    "proposal_id": "native-g5",
                    "proposal_kind": "parameter_directive",
                    "proposal_origin": "native_round2",
                }
            ],
        },
        failures,
    )

    assert failures == ["G5_judge_did_not_consume_debate"]


def test_debate_treatment_contract_rejects_label_only_rounds() -> None:
    failures: list[str] = []
    _validate_debate_treatment_contract(
        "G3",
        {
            "status": "awaiting_judge_round_3",
            "pre_judge_status": "utility_aggregation_complete",
            "round_count": 1,
            "round_message_counts": {"0": 6, "1": 0, "2": 0},
            "conflict_count": 3,
            "response_count": 0,
        },
        failures,
    )

    assert any(item.startswith("debate_not_judge_resolved") for item in failures)
    assert any(item.startswith("debate_round_count_mismatch") for item in failures)
    assert any(
        item.startswith("debate_challenge_response_mismatch")
        for item in failures
    )


def test_executable_compromise_must_enter_an_optimization_round() -> None:
    proposal_id = "cmp-traffic"
    debate = {
        "compromise_directives": [
            {"agent": "TrafficSafetyAgent", "proposal_id": proposal_id}
        ],
        "compromise_actions": [],
        "compromise_proposal_registry": [
            {"proposal_id": proposal_id, "proposal_kind": "parameter_directive"}
        ],
        "compromise_status": "not_consumed",
    }
    failures: list[str] = []

    _validate_optimization_treatment_contract(
        "G4",
        debate,
        {
            "executable_agent_guidance_present": False,
            "completed_optimization_rounds": 0,
            "regeneration_integrity_failures": [],
            "rounds": [{"round": 0, "adopted": False}],
        },
        failures,
    )

    assert "G4_compromise_not_executable" in failures
    assert "G4_compromise_optimization_not_executed" in failures
    assert any(
        item.startswith("G4_compromise_causality_incomplete")
        for item in failures
    )


def test_g4_unrelated_adoption_cannot_claim_compromise_success() -> None:
    failures: list[str] = []
    proposal_id = "cmp-traffic"

    _validate_optimization_treatment_contract(
        "G4",
        {
            "compromise_directives": [
                {"agent": "TrafficSafetyAgent", "proposal_id": proposal_id}
            ],
            "compromise_actions": [],
            "compromise_status": "executed_not_adopted",
            "compromise_proposal_registry": [
                {"proposal_id": proposal_id, "proposal_kind": "parameter_directive"}
            ],
        },
        {
            "executable_agent_guidance_present": True,
            "completed_optimization_rounds": 1,
            "regeneration_integrity_failures": [],
            "rounds": [
                {"round": 0, "adopted": False},
                {
                    "round": 1,
                    "adopted": True,
                    "proposal_causality": [
                        {
                            "proposal_id": proposal_id,
                            "accepted": False,
                            "consumed": False,
                            "change_observed": False,
                            "adopted": False,
                            "causal_status": "rejected_by_validator",
                        },
                        {
                            "proposal_id": "advisor-only",
                            "accepted": True,
                            "consumed": True,
                            "change_observed": True,
                            "adopted": True,
                            "causal_status": "adopted_with_observed_joint_change",
                        },
                    ],
                },
            ],
        },
        failures,
    )

    assert (
        "G4_compromise_trace_status_mismatch:"
        "executed_not_adopted:expected_rejected_before_execution"
    ) in failures


def test_g4_validator_rejection_is_a_valid_observed_outcome() -> None:
    failures: list[str] = []
    proposal_id = "cmp-rejected"

    _validate_optimization_treatment_contract(
        "G4",
        {
            "compromise_directives": [
                {"agent": "TrafficSafetyAgent", "proposal_id": proposal_id}
            ],
            "compromise_actions": [],
            "compromise_status": "rejected_before_execution",
            "compromise_proposal_registry": [
                {"proposal_id": proposal_id, "proposal_kind": "parameter_directive"}
            ],
        },
        {
            "executable_agent_guidance_present": True,
            "completed_optimization_rounds": 1,
            "regeneration_integrity_failures": [],
            "rounds": [
                {"round": 0, "adopted": False},
                {
                    "round": 1,
                    "adopted": False,
                    "regenerated_candidate_count": 0,
                    "proposal_causality": [
                        {
                            "proposal_id": proposal_id,
                            "accepted": False,
                            "consumed": False,
                            "change_observed": False,
                            "adopted": False,
                            "causal_status": "rejected_by_validator",
                        }
                    ],
                },
            ],
        },
        failures,
    )

    assert failures == []


def test_g4_native_proposal_rejected_during_target_reconciliation_is_complete() -> None:
    proposal_id = "native-reconciliation-rejected"
    proposal = {
        "agent": "ChargingResourceAgent",
        "proposal_id": proposal_id,
        "proposal_origin": "native_round2",
        "action_type": "INSERT_CHARGE",
        "target_plan_id": "source-candidate",
        "reason": "Candidate-specific charging proposal.",
    }
    registry_row = {
        "proposal_id": proposal_id,
        "proposal_kind": "structural_action",
        "proposal_origin": "native_round2",
    }
    causal_row = {
        "proposal_id": proposal_id,
        "accepted": False,
        "consumed": False,
        "change_observed": False,
        "adopted": False,
        "causal_status": "rejected_by_target_reconciliation",
    }
    debate = {
        "status": "judge_resolved",
        "pre_judge_status": "compromise_proposed_not_executed",
        "round_count": 3,
        "round_message_counts": {"0": 6, "1": 4, "2": 1},
        "conflict_count": 2,
        "response_count": 2,
        "compromise_generation_status": "proposed_not_executed",
        "compromise_status": "rejected_before_execution",
        "round2_compromise_execution_status": "rejected_before_execution",
        "judge_consumed_debate": False,
        # Reconciliation removed the proposal from executable collections, but
        # the immutable Round2 declaration and lifecycle remain authoritative.
        "compromise_directives": [],
        "compromise_actions": [],
        "compromise_proposal_registry": [],
        "round2_compromise_proposals": [proposal],
        "round2_compromise_proposal_registry": [registry_row],
        "derived_candidate_bound_proposals": [],
        "derived_candidate_bound_proposal_registry": [],
        "compromise_proposal_causality": [causal_row],
    }
    failures: list[str] = []

    _validate_debate_treatment_contract("G4", debate, failures)
    _validate_optimization_treatment_contract(
        "G4",
        debate,
        {
            "executable_agent_guidance_present": False,
            "completed_optimization_rounds": 0,
            "regeneration_integrity_failures": [],
            "rounds": [{"round": 0, "proposal_causality": [causal_row]}],
        },
        failures,
    )

    assert failures == []


def test_compromise_causality_keeps_same_proposal_across_rounds() -> None:
    proposal_id = "native-multi-round"
    debate = {
        "compromise_directives": [
            {
                "agent": "TrafficSafetyAgent",
                "proposal_id": proposal_id,
                "proposal_origin": "native_round2",
            }
        ],
        "compromise_actions": [],
        "compromise_proposal_registry": [
            {
                "proposal_id": proposal_id,
                "proposal_kind": "parameter_directive",
                "proposal_origin": "native_round2",
            }
        ],
    }
    causal = {
        "proposal_id": proposal_id,
        "accepted": True,
        "consumed": True,
        "change_observed": False,
        "adopted": False,
        "causal_status": "executed_no_observed_change",
    }

    evidence = _compromise_proposal_evidence(
        debate,
        {
            "rounds": [
                {
                    "round": 1,
                    "proposal_causality": [
                        {**causal, "optimization_round": 1}
                    ],
                },
                {"round": 2, "proposal_causality": [{**causal, "round": 2}]},
            ]
        },
    )

    assert len(evidence["matched_rows"]) == 2
    assert evidence["matched_rows"][0]["optimization_round"] == 1
    assert evidence["matched_rows"][1]["round"] == 2


@pytest.mark.parametrize(
    (
        "adopted",
        "adopted_plan_id",
        "initial_fingerprint",
        "final_fingerprint",
        "expected_verified_count",
    ),
    [
        # A changed candidate rejected by the quality gate is not a final
        # mechanism effect.
        (False, None, "1" * 64, "2" * 64, 0),
        # Adoption without an executable fingerprint delta is likewise not a
        # plan-change result.
        (True, "final-plan", "3" * 64, "3" * 64, 0),
        # Only an adopted row bound to the final plan and a verified execution
        # fingerprint change can satisfy the formal mechanism gate.
        (True, "final-plan", "4" * 64, "5" * 64, 1),
    ],
)
def test_compromise_final_change_requires_adoption_and_final_fingerprint(
    adopted: bool,
    adopted_plan_id: str | None,
    initial_fingerprint: str,
    final_fingerprint: str,
    expected_verified_count: int,
) -> None:
    proposal_id = "native-final-change-proof"
    debate = {
        "compromise_directives": [
            {
                "agent": "TrafficSafetyAgent",
                "proposal_id": proposal_id,
                "proposal_origin": "native_round2",
            }
        ],
        "compromise_actions": [],
        "compromise_proposal_registry": [
            {
                "proposal_id": proposal_id,
                "proposal_kind": "parameter_directive",
                "proposal_origin": "native_round2",
            }
        ],
    }
    causal = {
        "proposal_id": proposal_id,
        "accepted": True,
        "consumed": True,
        "change_observed": True,
        "adopted": adopted,
        "adopted_plan_id": adopted_plan_id,
        "causal_status": (
            "adopted_with_observed_joint_change"
            if adopted
            else "change_observed_not_adopted"
        ),
    }

    evidence = _compromise_proposal_evidence(
        debate,
        {
            "initial_plan_execution_fingerprint": initial_fingerprint,
            "final_plan_execution_fingerprint": final_fingerprint,
            "final_plan_id": "final-plan",
            "rounds": [{"round": 1, "proposal_causality": [causal]}],
        },
    )

    assert evidence["changed_count"] == 1
    assert evidence["adopted_with_final_plan_change_count"] == (
        expected_verified_count
    )
    assert evidence["final_plan_change_verified"] is (
        initial_fingerprint != final_fingerprint
    )


def test_compromise_final_change_rejects_wrong_final_plan_binding() -> None:
    proposal_id = "native-wrong-final-plan"
    evidence = _compromise_proposal_evidence(
        {
            "compromise_directives": [
                {
                    "proposal_id": proposal_id,
                    "proposal_origin": "native_round2",
                }
            ],
            "compromise_actions": [],
            "compromise_proposal_registry": [
                {
                    "proposal_id": proposal_id,
                    "proposal_kind": "parameter_directive",
                    "proposal_origin": "native_round2",
                }
            ],
        },
        {
            "initial_plan_execution_fingerprint": "6" * 64,
            "final_plan_execution_fingerprint": "7" * 64,
            "final_plan_id": "final-plan",
            "rounds": [
                {
                    "round": 1,
                    "proposal_causality": [
                        {
                            "proposal_id": proposal_id,
                            "accepted": True,
                            "consumed": True,
                            "change_observed": True,
                            "adopted": True,
                            "adopted_plan_id": "intermediate-plan",
                            "causal_status": (
                                "adopted_with_observed_joint_change"
                            ),
                        }
                    ],
                }
            ],
        },
    )

    assert evidence["final_plan_change_verified"] is True
    assert evidence["adopted_with_final_plan_change_count"] == 0


def test_formal_zero_proposal_trace_preserves_current_plan() -> None:
    trace = {
        "experiment_treatment": {"treatment_id": "M1"},
        "initial_plan_id": "judge-plan",
        "final_plan_id": "judge-plan",
        "initial_plan_execution_fingerprint": "8" * 64,
        "final_plan_execution_fingerprint": "8" * 64,
        "rounds": [
            {"round": 0, "best_plan_id": "judge-plan"},
            {
                "round": 1,
                "source_plan_id": "judge-plan",
                "proposed_plan_id": "judge-plan",
                "new_best_plan_id": "judge-plan",
                "validated_executable_proposal_count": 0,
                "regenerated_candidate_count": 0,
                "regeneration_skipped_reason": (
                    "no_validated_executable_proposals"
                ),
                "selection_locked_reason": (
                    "formal_zero_proposal_preserve_current_plan"
                ),
                "adopted": False,
            },
        ],
    }
    failures: list[str] = []

    campaign_runner._validate_formal_zero_proposal_contract(
        trace,
        failures,
    )

    assert failures == []


def test_formal_zero_proposal_trace_fails_closed_on_hidden_selection() -> None:
    trace = {
        "experiment_treatment": {"treatment_id": "M1"},
        "initial_plan_id": "judge-plan",
        "final_plan_id": "preexisting-high-score-plan",
        "initial_plan_execution_fingerprint": "9" * 64,
        "final_plan_execution_fingerprint": "a" * 64,
        "rounds": [
            {
                "round": 1,
                "source_plan_id": "judge-plan",
                "proposed_plan_id": "preexisting-high-score-plan",
                "new_best_plan_id": "preexisting-high-score-plan",
                "validated_executable_proposal_count": 0,
                "regenerated_candidate_count": 0,
                "regeneration_skipped_reason": (
                    "no_validated_executable_proposals"
                ),
                "selection_locked_reason": None,
                "adopted": True,
            }
        ],
    }
    failures: list[str] = []

    campaign_runner._validate_formal_zero_proposal_contract(
        trace,
        failures,
    )

    assert "formal_zero_proposal_selection_not_locked:r1" in failures
    assert "formal_zero_proposal_round_adopted:r1" in failures
    assert "formal_zero_proposal_proposed_plan_changed:r1" in failures
    assert "formal_zero_proposal_best_plan_changed:r1" in failures
    assert "formal_all_zero_proposal_final_plan_changed" in failures
    assert (
        "formal_all_zero_proposal_execution_fingerprint_changed" in failures
    )


def test_duplicate_same_round_compromise_causality_fails_contract() -> None:
    proposal_id = "duplicate-native-causal-row"
    proposal = {
        "agent": "TrafficSafetyAgent",
        "proposal_id": proposal_id,
        "proposal_origin": "native_round2",
    }
    row = {
        "proposal_id": proposal_id,
        "accepted": True,
        "consumed": True,
        "change_observed": False,
        "adopted": False,
        "causal_status": "executed_no_observed_change",
    }
    failures: list[str] = []

    _validate_optimization_treatment_contract(
        "M4",
        {
            "compromise_directives": [proposal],
            "compromise_actions": [],
            "compromise_status": "executed_not_adopted",
            "compromise_proposal_registry": [
                {
                    "proposal_id": proposal_id,
                    "proposal_kind": "parameter_directive",
                }
            ],
        },
        {
            "executable_agent_guidance_present": True,
            "completed_optimization_rounds": 1,
            "regeneration_integrity_failures": [],
            "rounds": [
                {
                    "round": 1,
                    "proposal_causality": [row, deepcopy(row)],
                }
            ],
        },
        failures,
    )

    assert "M4_duplicate_compromise_causal_rows" in failures


def test_contradictory_same_round_compromise_causality_fails_contract() -> None:
    proposal_id = "contradictory-native-causal-row"
    proposal = {
        "agent": "TrafficSafetyAgent",
        "proposal_id": proposal_id,
        "proposal_origin": "native_round2",
    }
    rejected = {
        "proposal_id": proposal_id,
        "accepted": False,
        "consumed": False,
        "change_observed": False,
        "adopted": False,
        "causal_status": "rejected_by_validator",
    }
    adopted = {
        "proposal_id": proposal_id,
        "accepted": True,
        "consumed": True,
        "change_observed": True,
        "adopted": True,
        "adopted_plan_id": "final-plan",
        "causal_status": "adopted_with_observed_change",
    }
    failures: list[str] = []

    _validate_optimization_treatment_contract(
        "M4",
        {
            "compromise_directives": [proposal],
            "compromise_actions": [],
            "compromise_status": "executed_adopted",
            "compromise_proposal_registry": [
                {
                    "proposal_id": proposal_id,
                    "proposal_kind": "parameter_directive",
                }
            ],
        },
        {
            "executable_agent_guidance_present": True,
            "completed_optimization_rounds": 1,
            "regeneration_integrity_failures": [],
            "initial_plan_execution_fingerprint": "b" * 64,
            "final_plan_execution_fingerprint": "c" * 64,
            "final_plan_id": "final-plan",
            "rounds": [
                {
                    "round": 1,
                    "proposal_causality": [rejected, adopted],
                }
            ],
        },
        failures,
    )

    assert "M4_contradictory_compromise_causal_rows" in failures


def test_raw_duplicate_registry_and_declarations_fail_before_snapshot_merge() -> None:
    proposal_id = "duplicate-before-merge"
    proposal = {
        "proposal_id": proposal_id,
        "proposal_origin": "native_round2",
    }
    debate = {
        "round2_compromise_proposal_registry": [
            {**proposal, "proposal_kind": "parameter_directive"},
            {**proposal, "proposal_kind": "parameter_directive"},
        ],
        "round2_compromise_proposals": [
            {**proposal, "agent": "TrafficSafetyAgent"},
            {**proposal, "agent": "TrafficSafetyAgent"},
        ],
        "compromise_proposal_registry": [],
        "compromise_directives": [],
        "compromise_actions": [],
    }
    evidence = _compromise_proposal_evidence(
        debate,
        {
            "rounds": [
                {
                    "round": 0,
                    "proposal_causality": [
                        {
                            "proposal_id": proposal_id,
                            "accepted": False,
                            "consumed": False,
                            "change_observed": False,
                            "adopted": False,
                            "causal_status": "rejected_by_validator",
                        }
                    ],
                }
            ]
        },
        proposal_scope="native_round2",
    )
    failures: list[str] = []
    campaign_runner._validate_compromise_proposal_contract(
        "G4",
        {"round2_compromise_execution_status": "rejected_before_execution"},
        evidence,
        failures,
        proposals_required=True,
        proposal_scope="native_round2",
    )

    assert evidence["raw_duplicate_registry_ids"] == [proposal_id]
    assert evidence["raw_duplicate_proposal_ids"] == [proposal_id]
    assert "G4_compromise_registry_ids_missing_or_duplicate" in failures
    assert "G4_compromise_declaration_ids_missing_or_duplicate" in failures


def test_judge_execution_guidance_contract_rejects_duplicate_or_open_ids() -> None:
    workflow = {
        "judge_decision": {
            "execution_guidance_audit": {
                "lifecycle_closed": False,
                "proposal_registry": [
                    {"proposal_id": "judge-shared"},
                    {"proposal_id": "judge-shared"},
                ],
            }
        }
    }
    failures: list[str] = []

    _validate_judge_execution_guidance_contract(
        workflow, {"rounds": []}, failures
    )

    assert "judge_proposal_ids_missing_or_duplicate" in failures
    assert "judge_proposal_lifecycle_not_closed" in failures
    assert any(
        item.startswith("judge_proposal_causality_incomplete")
        for item in failures
    )


def test_judge_terminal_target_rejection_does_not_require_loop_causality() -> None:
    failures: list[str] = []
    _validate_judge_execution_guidance_contract(
        {
            "judge_decision": {
                "execution_guidance_audit": {
                    "lifecycle_closed": True,
                    "proposal_registry": [
                        {
                            "proposal_id": "judge-rejected-before-loop",
                            "binding_status": (
                                "rejected:target_candidate_mismatch"
                            ),
                            "rejected_reason": (
                                "target_candidate_mismatch"
                            ),
                            "final_causal_status": (
                                "rejected_target_reconciliation"
                            ),
                        }
                    ],
                }
            }
        },
        {"rounds": []},
        failures,
    )

    assert failures == []


def test_m4_compromise_registry_requires_complete_causal_evidence() -> None:
    proposal_id = "cmp-m4"
    failures: list[str] = []

    _validate_optimization_treatment_contract(
        "M4",
        {
            "compromise_directives": [
                {"agent": "TrafficSafetyAgent", "proposal_id": proposal_id}
            ],
            "compromise_actions": [],
            "compromise_status": "not_consumed",
            "compromise_proposal_registry": [
                {"proposal_id": proposal_id, "proposal_kind": "parameter_directive"}
            ],
        },
        {
            "executable_agent_guidance_present": True,
            "completed_optimization_rounds": 1,
            "regeneration_integrity_failures": [],
            "rounds": [
                {"round": 0, "adopted": False},
                {"round": 1, "adopted": False, "proposal_causality": []},
            ],
        },
        failures,
    )

    assert any(
        item.startswith("M4_compromise_causality_incomplete")
        for item in failures
    )


def test_m4_runner_uses_post_reconciliation_derived_ids_only() -> None:
    source_id = "derived-before-reconciliation"
    execution_id = "derived-after-reconciliation"
    execution_proposal = {
        "agent": "OrderPriorityAgent",
        "proposal_id": execution_id,
        "action_type": "SWAP_TASK_ORDER",
        "target_plan_id": "judge-plan",
        "task_id": "task-1",
        "other_task_id": "task-2",
        "evidence": {
            "proposal_id": execution_id,
            "upstream_proposal_id": source_id,
            "proposal_origin": "post_judge_candidate_bound_builder",
            "debate_provenance": {
                "materialization_stage": (
                    "post_judge_candidate_bound_action_builder"
                )
            },
        },
    }
    execution_registry = {
        "proposal_id": execution_id,
        "proposal_kind": "structural_action",
        "proposal_origin": "post_judge_candidate_bound_builder",
        "upstream_proposal_id": source_id,
    }
    source_proposal = deepcopy(execution_proposal)
    source_proposal["proposal_id"] = source_id
    source_proposal["evidence"]["proposal_id"] = source_id
    source_proposal["evidence"].pop("upstream_proposal_id")
    source_registry = {
        **execution_registry,
        "proposal_id": source_id,
        "upstream_proposal_id": None,
    }
    debate = {
        "compromise_status": "executed_not_adopted",
        "compromise_directives": [],
        "compromise_actions": [execution_proposal],
        "compromise_proposal_registry": [execution_registry],
        "round2_compromise_proposals": [],
        "round2_compromise_proposal_registry": [],
        "derived_candidate_bound_proposals": [
            deepcopy(execution_proposal)
        ],
        "derived_candidate_bound_proposal_registry": [
            deepcopy(execution_registry)
        ],
        # These audit-only fields preserve the source ID and must never be
        # promoted back into the executable proposal partition.
        "pre_reconciliation_derived_candidate_bound_proposals": [
            source_proposal
        ],
        "pre_reconciliation_derived_candidate_bound_proposal_registry": [
            source_registry
        ],
    }
    trace = {
        "executable_agent_guidance_present": True,
        "completed_optimization_rounds": 1,
        "regeneration_integrity_failures": [],
        "rounds": [
            {
                "round": 1,
                "regenerated_candidate_count": 0,
                "proposal_causality": [
                    {
                        "proposal_id": execution_id,
                        "accepted": True,
                        "consumed": True,
                        "change_observed": True,
                        "adopted": False,
                        "causal_status": (
                            "observed_direct_change_not_adopted"
                        ),
                    }
                ],
            }
        ],
    }

    partitions = campaign_runner._compromise_proposal_partitions(debate)
    assert {
        item["proposal_id"]
        for item in partitions["post_judge_derived_registry"]
    } == {execution_id}
    assert {
        item["proposal_id"]
        for item in partitions["post_judge_derived_proposals"]
    } == {execution_id}
    assert source_id not in {
        item["proposal_id"] for item in partitions["registry"]
    }

    failures: list[str] = []
    _validate_optimization_treatment_contract(
        "M4",
        debate,
        trace,
        failures,
    )

    assert failures == []


def test_m4_runner_still_rejects_stale_authoritative_derived_snapshot() -> None:
    source_id = "derived-before-reconciliation"
    execution_id = "derived-after-reconciliation"
    execution_proposal = {
        "agent": "RobotResourceAgent",
        "proposal_id": execution_id,
        "action_type": "REASSIGN_TASK",
        "proposal_origin": "post_judge_candidate_bound_builder",
    }
    stale_proposal = {
        **execution_proposal,
        "proposal_id": source_id,
    }
    debate = {
        "compromise_status": "executed_not_adopted",
        "compromise_directives": [],
        "compromise_actions": [execution_proposal],
        "compromise_proposal_registry": [
            {
                "proposal_id": execution_id,
                "proposal_kind": "structural_action",
                "proposal_origin": "post_judge_candidate_bound_builder",
                "upstream_proposal_id": source_id,
            }
        ],
        "round2_compromise_proposals": [],
        "round2_compromise_proposal_registry": [],
        # This reproduces the v6 bug: a pre-reconciliation source identity was
        # incorrectly published as the authoritative derived split.
        "derived_candidate_bound_proposals": [stale_proposal],
        "derived_candidate_bound_proposal_registry": [
            {
                "proposal_id": source_id,
                "proposal_kind": "structural_action",
                "proposal_origin": "post_judge_candidate_bound_builder",
            }
        ],
    }
    trace = {
        "executable_agent_guidance_present": True,
        "completed_optimization_rounds": 1,
        "regeneration_integrity_failures": [],
        "rounds": [
            {
                "round": 1,
                "regenerated_candidate_count": 0,
                "proposal_causality": [
                    {
                        "proposal_id": execution_id,
                        "accepted": True,
                        "consumed": True,
                        "change_observed": True,
                        "adopted": False,
                        "causal_status": (
                            "observed_direct_change_not_adopted"
                        ),
                    }
                ],
            }
        ],
    }
    failures: list[str] = []

    _validate_optimization_treatment_contract(
        "M4",
        debate,
        trace,
        failures,
    )

    assert (
        f"M4_compromise_causality_incomplete:{source_id}"
        in failures
    )


def _native_reconciled_lineage_fixture() -> tuple[dict, dict, str, str]:
    source_id = "native-round2-source"
    child_id = "native-execution-child"
    source_proposal = {
        "agent": "ChargingResourceAgent",
        "proposal_id": source_id,
        "action_type": "INSERT_CHARGE",
        "proposal_origin": "native_round2",
    }
    child_proposal = {
        **source_proposal,
        "proposal_id": child_id,
        "parent_proposal_id": source_id,
    }
    child_registry = {
        "proposal_id": child_id,
        "proposal_kind": "structural_action",
        "proposal_origin": "native_round2",
        "parent_proposal_id": source_id,
    }
    source_registry = {
        "proposal_id": source_id,
        "proposal_kind": "structural_action",
        "proposal_origin": "native_round2",
    }
    child_causal = {
        "proposal_id": child_id,
        "round": 1,
        "accepted": True,
        "consumed": True,
        "change_observed": True,
        "adopted": False,
        "causal_status": "observed_direct_change_not_adopted",
        "proposed_plan_id": "candidate-opt-r1",
        "adopted_plan_id": None,
    }
    source_alias = {
        **child_causal,
        "proposal_id": source_id,
        "execution_child_proposal_id": child_id,
        "parent_proposal_id": None,
    }
    debate = {
        "compromise_status": "executed_not_adopted",
        "compromise_directives": [],
        "compromise_actions": [child_proposal],
        "compromise_proposal_registry": [child_registry],
        "round2_compromise_proposals": [source_proposal],
        "round2_compromise_proposal_registry": [source_registry],
        "derived_candidate_bound_proposals": [],
        "derived_candidate_bound_proposal_registry": [],
    }
    trace = {
        "executable_agent_guidance_present": True,
        "completed_optimization_rounds": 1,
        "regeneration_integrity_failures": [],
        "rounds": [
            {
                "round": 1,
                "regenerated_candidate_count": 0,
                "proposal_causality": [child_causal, source_alias],
            }
        ],
    }
    return debate, trace, source_id, child_id


def test_m4_reconciled_native_alias_is_bound_to_real_execution_child() -> None:
    debate, trace, _, _ = _native_reconciled_lineage_fixture()
    failures: list[str] = []

    _validate_optimization_treatment_contract(
        "M4",
        debate,
        trace,
        failures,
    )

    assert failures == []


def test_m4_reconciled_native_alias_cannot_replace_a_missing_child() -> None:
    debate, trace, source_id, child_id = _native_reconciled_lineage_fixture()
    debate["compromise_actions"] = []
    debate["compromise_proposal_registry"] = []
    trace["rounds"][0]["proposal_causality"] = [
        trace["rounds"][0]["proposal_causality"][1]
    ]
    failures: list[str] = []

    _validate_optimization_treatment_contract(
        "M4",
        debate,
        trace,
        failures,
    )

    prefix = f"M4_reconciled_lineage:{source_id}:{child_id}"
    assert f"{prefix}:missing_execution_registry" in failures
    assert f"{prefix}:missing_execution_declaration" in failures
    assert f"{prefix}:missing_execution_causality" in failures


def test_m4_reconciled_child_rejects_contradictory_same_round_rows() -> None:
    debate, trace, source_id, child_id = _native_reconciled_lineage_fixture()
    contradictory = {
        **trace["rounds"][0]["proposal_causality"][0],
        "adopted": True,
        "causal_status": "adopted_with_observed_change",
        "adopted_plan_id": "candidate-opt-r1",
    }
    trace["rounds"][0]["proposal_causality"].append(contradictory)
    failures: list[str] = []

    _validate_optimization_treatment_contract(
        "M4",
        debate,
        trace,
        failures,
    )

    prefix = f"M4_reconciled_lineage:{source_id}:{child_id}"
    assert f"{prefix}:duplicate_execution_causality" in failures
    assert f"{prefix}:lifecycle_mismatch" in failures


def test_m4_reconciled_child_requires_source_alias_in_every_round() -> None:
    debate, trace, source_id, child_id = _native_reconciled_lineage_fixture()
    second_round_child = {
        **trace["rounds"][0]["proposal_causality"][0],
        "round": 2,
        "change_observed": False,
        "causal_status": "accepted_consumed_no_observed_change",
        "proposed_plan_id": "candidate-opt-r2",
    }
    trace["rounds"].append(
        {
            "round": 2,
            "regenerated_candidate_count": 0,
            "proposal_causality": [second_round_child],
        }
    )
    trace["completed_optimization_rounds"] = 2
    failures: list[str] = []

    _validate_optimization_treatment_contract(
        "M4",
        debate,
        trace,
        failures,
    )

    assert (
        f"M4_reconciled_lineage:{source_id}:{child_id}:"
        "missing_source_alias:r2"
    ) in failures


def test_g4_consumed_compromise_contract_is_causally_complete() -> None:
    proposal_id = "cmp-traffic"
    failures: list[str] = []

    _validate_optimization_treatment_contract(
        "G4",
        {
            "compromise_directives": [
                {"agent": "TrafficSafetyAgent", "proposal_id": proposal_id}
            ],
            "compromise_actions": [],
            "compromise_status": "executed_not_adopted",
            "compromise_proposal_registry": [
                {"proposal_id": proposal_id, "proposal_kind": "parameter_directive"}
            ],
        },
        {
            "executable_agent_guidance_present": True,
            "completed_optimization_rounds": 1,
            "regeneration_integrity_failures": [],
            "rounds": [
                {"round": 0, "adopted": False},
                {
                    "round": 1,
                    "adopted": False,
                    "regenerated_candidate_count": 0,
                    "proposal_causality": [
                        {
                            "proposal_id": proposal_id,
                            "accepted": True,
                            "consumed": True,
                            "change_observed": False,
                            "adopted": False,
                            "causal_status": "executed_no_observed_change",
                        }
                    ],
                },
            ],
        },
        failures,
    )

    assert failures == []


def test_g4_derived_builder_causality_cannot_replace_native_round2() -> None:
    proposal_id = "derived-post-judge"
    failures: list[str] = []

    _validate_optimization_treatment_contract(
        "G4",
        {
            "compromise_directives": [],
            "compromise_actions": [
                {
                    "agent": "OrderPriorityAgent",
                    "proposal_id": proposal_id,
                    "action_type": "SWAP_TASK_ORDER",
                    "evidence": {
                        "debate_provenance": {
                            "materialization_stage": (
                                "post_judge_candidate_bound_action_builder"
                            )
                        }
                    },
                }
            ],
            "compromise_status": "executed_adopted",
            "round2_compromise_proposal_registry": [],
            "derived_candidate_bound_proposal_registry": [
                {
                    "proposal_id": proposal_id,
                    "proposal_kind": "structural_action",
                    "proposal_origin": "post_judge_candidate_bound_builder",
                }
            ],
            "compromise_proposal_registry": [
                {
                    "proposal_id": proposal_id,
                    "proposal_kind": "structural_action",
                    "proposal_origin": "post_judge_candidate_bound_builder",
                }
            ],
        },
        {
            "executable_agent_guidance_present": True,
            "completed_optimization_rounds": 1,
            "regeneration_integrity_failures": [],
            "rounds": [
                {"round": 0, "adopted": False},
                {
                    "round": 1,
                    "adopted": True,
                    "proposal_causality": [
                        {
                            "proposal_id": proposal_id,
                            "accepted": True,
                            "consumed": True,
                            "change_observed": True,
                            "adopted": True,
                            "causal_status": (
                                "adopted_with_observed_direct_change"
                            ),
                        }
                    ],
                },
            ],
        },
        failures,
    )

    assert "G4_missing_native_round2_compromise_proposals" in failures
    assert not any(
        item.startswith("G4_compromise_optimization_not_executed")
        for item in failures
    )


def test_g4_native_and_derived_proposals_keep_independent_statuses() -> None:
    native_id = "native-round2"
    derived_id = "derived-post-judge"
    failures: list[str] = []

    _validate_optimization_treatment_contract(
        "G4",
        {
            "compromise_directives": [
                {
                    "agent": "TrafficSafetyAgent",
                    "proposal_id": native_id,
                    "proposal_origin": "native_round2",
                }
            ],
            "compromise_actions": [
                {
                    "agent": "OrderPriorityAgent",
                    "proposal_id": derived_id,
                    "action_type": "SWAP_TASK_ORDER",
                    "proposal_origin": "post_judge_candidate_bound_builder",
                }
            ],
            # The execution aggregate reflects the derived proposal, while the
            # native Round2 proposal was rejected by validation.
            "compromise_status": "executed_adopted",
            "round2_compromise_execution_status": (
                "rejected_before_execution"
            ),
            "round2_compromise_proposal_registry": [
                {
                    "proposal_id": native_id,
                    "proposal_kind": "parameter_directive",
                    "proposal_origin": "native_round2",
                }
            ],
            "derived_candidate_bound_proposal_registry": [
                {
                    "proposal_id": derived_id,
                    "proposal_kind": "structural_action",
                    "proposal_origin": "post_judge_candidate_bound_builder",
                }
            ],
            "compromise_proposal_registry": [
                {
                    "proposal_id": native_id,
                    "proposal_kind": "parameter_directive",
                    "proposal_origin": "native_round2",
                },
                {
                    "proposal_id": derived_id,
                    "proposal_kind": "structural_action",
                    "proposal_origin": "post_judge_candidate_bound_builder",
                },
            ],
        },
        {
            "executable_agent_guidance_present": True,
            "completed_optimization_rounds": 1,
            "regeneration_integrity_failures": [],
            "rounds": [
                {"round": 0, "adopted": False},
                {
                    "round": 1,
                    "adopted": True,
                    "regenerated_candidate_count": 0,
                    "proposal_causality": [
                        {
                            "proposal_id": native_id,
                            "accepted": False,
                            "consumed": False,
                            "change_observed": False,
                            "adopted": False,
                            "causal_status": "rejected_by_validator",
                        },
                        {
                            "proposal_id": derived_id,
                            "accepted": True,
                            "consumed": True,
                            "change_observed": True,
                            "adopted": True,
                            "causal_status": (
                                "adopted_with_observed_direct_change"
                            ),
                        },
                    ],
                },
            ],
        },
        failures,
    )

    assert failures == []


def test_regeneration_context_failure_invalidates_any_treatment() -> None:
    failures: list[str] = []

    _validate_optimization_treatment_contract(
        "M2",
        {},
        {
            "regeneration_integrity_failures": [
                "validation_context_incomplete",
                "unknown_robot_assignment",
            ]
        },
        failures,
    )

    assert failures == [
        "regeneration_context_integrity:validation_context_incomplete",
        "regeneration_context_integrity:unknown_robot_assignment",
    ]


def test_capability_registry_refuses_missing_and_historical_treatments() -> None:
    assert treatment_capability("A2").supported is True
    assert all(
        treatment_capability(f"G{index}").supported for index in range(6)
    )
    historical = treatment_capability("D3")
    assert historical.supported is False
    assert historical.historical_only is True
    assert "historical_legacy" in (historical.reason or "")


def test_create_accepts_production_debate_treatment_registration(
    tmp_path: Path,
) -> None:
    campaign = create_campaign(
        campaign_root=tmp_path / "campaign",
        dataset_root=tmp_path / "datasets",
        campaign_id="debate-supported",
        phase="development",
        topologies=("parallel_standard",),
        profiles=("balanced",),
        scales=("small",),
        seeds=(1,),
        treatments=("G0",),
        run_modes=("mock",),
        repeats=1,
        git_commit="a" * 40,
    )

    case = campaign.case_spec(campaign.case_ids()[0])
    assert case["parameters"]["treatment_id"] == "G0"
    assert case["parameters"]["support_status"] == "supported"


def test_fake_smoke_run_is_isolated_completed_and_resumable(tmp_path: Path) -> None:
    campaign = _campaign(tmp_path)
    case = campaign.case_spec(campaign.case_ids()[0])
    assert case["parameters"]["layout_hash"]
    assert case["parameters"]["dataset_hash"]
    assert case["parameters"]["run_mode"] == "deterministic"
    assert case["parameters"]["terminal_semantics_version"] == 1
    assert case["parameters"]["terminal_parking_policy"] == "fixed_home_bay"
    assert campaign.manifest["config"]["terminal_semantics_version"] == 1
    assert campaign.manifest["config"]["terminal_parking_policy"] == (
        "fixed_home_bay"
    )

    fake = FakeExecutor()
    first = execute_campaign(
        campaign.root,
        executor=fake,
        verify_environment=False,
    )
    assert first["execution_counts"] == {
        "completed": 1,
        "skipped": 0,
        "failed": 0,
    }
    assert fake.schedule_calls == 1
    assert fake.simulation_calls == 1

    second = execute_campaign(
        campaign.root,
        executor=fake,
        verify_environment=False,
    )
    assert second["execution_counts"]["skipped"] == 1
    assert fake.schedule_calls == 1
    summary = campaign.rebuild_summary()
    evidence = summary["completed_cases"][0]["result_summary"]
    assert evidence["valid_completed_case"] is True
    assert evidence["terminal_semantics_version"] == 1
    assert evidence["terminal_parking_policy"] == "fixed_home_bay"
    assert evidence["execution_runtime_narrow_aisle_capacity_events"] == 0
    assert evidence["llm_invoked"] is False
    assert evidence["plan_fingerprint"]
    assert evidence["artifact_storage"]["storage"] == (
        "campaign_local_content_addressed_store"
    )
    assert evidence["artifact_storage"]["reference_count"] == 2
    attempt_outputs = (
        Path(campaign.root)
        / "attempts"
        / campaign.case_ids()[0]
        / "attempt_0001"
        / "outputs"
    )
    schedule_reference = attempt_outputs / "scheduling_result.artifact-ref.json"
    simulation_reference = attempt_outputs / "simulation_result.artifact-ref.json"
    evidence_reference = attempt_outputs / "case_evidence.artifact-ref.json"
    result_reference = attempt_outputs / "result_summary.artifact-ref.json"
    assert schedule_reference.is_file()
    assert simulation_reference.is_file()
    assert evidence_reference.is_file()
    assert result_reference.is_file()
    assert not (attempt_outputs / "scheduling_result.json").exists()
    assert not (attempt_outputs / "simulation_result.json").exists()
    assert campaign.read_json_artifact(reference_path=schedule_reference)[
        "success"
    ] is True
    assert campaign.read_json_artifact(reference_path=simulation_reference)[
        "success"
    ] is True
    assert (
        campaign.artifact_store.read_reference(evidence_reference)[
            "content_sha256"
        ]
        == campaign.artifact_store.read_reference(result_reference)[
            "content_sha256"
        ]
    )
    assert (
        attempt_outputs
        / "runtime"
        / "scheduling"
        / "algorithm_trace.json"
    ).is_file()


def test_production_runtime_dependency_failure_happens_before_attempt_claim(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A wrong interpreter must not consume an immutable experiment attempt."""

    campaign = _campaign(tmp_path)

    def missing_solver() -> dict[str, Any]:
        raise ResearchRuntimeDependencyError(
            "Strict research scheduling requires OR-Tools; use project venv"
        )

    monkeypatch.setattr(campaign_runner, "require_ortools_runtime", missing_solver)

    with pytest.raises(CampaignIntegrityError, match="OR-Tools"):
        execute_campaign(
            campaign.root,
            verify_environment=False,
        )

    case_id = campaign.case_ids()[0]
    case_state = json.loads(
        (campaign.cases_dir / f"{case_id}.json").read_text(encoding="utf-8")
    )
    assert case_state["status"] == "pending"
    assert case_state["attempt_count"] == 0
    assert not (campaign.attempts_dir / case_id).exists()


def test_runner_compacts_runtime_after_simulation_and_deduplicates(
    tmp_path: Path,
) -> None:
    campaign = _campaign(tmp_path)
    result = execute_campaign(
        campaign.root,
        executor=LargeDuplicateRuntimeExecutor(),
        verify_environment=False,
    )
    assert result["execution_counts"]["completed"] == 1
    outputs = (
        campaign.attempts_dir
        / campaign.case_ids()[0]
        / "attempt_0001"
        / "outputs"
    )
    scheduling_ref = (
        outputs / "runtime" / "scheduling" / "large_duplicate.artifact-ref.json"
    )
    simulation_ref = (
        outputs / "runtime" / "simulation" / "large_duplicate.artifact-ref.json"
    )
    assert scheduling_ref.is_file()
    assert simulation_ref.is_file()
    assert not scheduling_ref.with_name("large_duplicate.json").exists()
    assert not simulation_ref.with_name("large_duplicate.json").exists()
    first = campaign.artifact_store.read_reference(scheduling_ref)
    second = campaign.artifact_store.read_reference(simulation_ref)
    assert first["content_sha256"] == second["content_sha256"]
    evidence = campaign.rebuild_summary()["completed_cases"][0][
        "result_summary"
    ]["artifact_storage"]
    assert evidence["runtime_compacted_file_count"] == 2
    assert evidence["deduplicated_reference_count"] == 1
    assert evidence["physical_storage_reduction"] > 0.9
    valid, reason = campaign.validate_completed_case(campaign.case_ids()[0])
    assert (valid, reason) == (True, "verified_completed")


def test_failed_attempt_is_preserved_then_resume_completes(tmp_path: Path) -> None:
    campaign = _campaign(tmp_path)
    fake = FakeExecutor(fail_once=True)
    failed = execute_campaign(
        campaign.root,
        executor=fake,
        verify_environment=False,
    )
    assert failed["execution_counts"]["failed"] == 1
    case_id = campaign.case_ids()[0]
    first_result = (
        campaign.attempts_dir / case_id / "attempt_0001" / "result.json"
    )
    assert json.loads(first_result.read_text(encoding="utf-8"))["status"] == "failed"
    original = first_result.read_bytes()

    resumed = execute_campaign(
        campaign.root,
        executor=fake,
        verify_environment=False,
    )
    assert resumed["execution_counts"]["completed"] == 1
    assert first_result.read_bytes() == original
    assert (
        campaign.attempts_dir / case_id / "attempt_0002" / "result.json"
    ).is_file()


def test_failed_scheduling_preserves_dispatcher_root_error(tmp_path: Path) -> None:
    """Failure evidence must not replace the first tool error with an empty plan."""

    campaign = _campaign(tmp_path)
    result = execute_campaign(
        campaign.root,
        executor=FailedSchedulingResultExecutor(),
        verify_environment=False,
    )

    assert result["execution_counts"]["failed"] == 1
    case_id = campaign.case_ids()[0]
    terminal = json.loads(
        (
            campaign.attempts_dir
            / case_id
            / "attempt_0001"
            / "result.json"
        ).read_text(encoding="utf-8")
    )
    assert terminal["error"]["type"] == "TreatmentIntegrityError"
    assert "task_allocator_tool" in terminal["error"]["message"]
    assert "OR-Tools solver" in terminal["error"]["message"]
    assert "SchedulePlan" not in terminal["error"]["message"]


def test_strategy_fallback_and_mock_as_real_are_invalid() -> None:
    case = {
        "case_id": "case",
        "parameters": {
            "scenario_id": "s",
            "dataset_hash": "d",
            "layout_id": "l",
            "layout_hash": "h",
            "treatment_id": "A2",
            "treatment_family": "algorithm",
            "run_mode": "deterministic",
            "support_status": "supported",
        },
    }
    plan = {
        "plan_id": "p",
        "strategy_name": "auction_based",
        "assignments": [{"task_id": "t", "robot_id": "r"}],
        "metrics": {
            "actual_strategy": "auction_based",
            "canonical_score": 0.7,
        },
    }
    summary = build_result_summary(
        case,
        {
            "best_plan": plan,
            "requested_strategy": "ortools_cp_sat",
            "workflow_state": None,
        },
        {
            "result": {
                "completed_tasks": [],
                "failed_tasks": [],
                "metrics": {},
            }
        },
        run_id="run",
        evaluation_weight_hash="weights",
        duration_seconds=1,
        scheduling_seconds=0.5,
        simulation_seconds=0.5,
    )
    assert summary["strategy_fallback"] is True
    assert summary["treatment_integrity_valid"] is False
    assert any("strategy_fallback" in item for item in summary["integrity_failures"])


def _valid_fake_evidence(tmp_path: Path):
    case = {
        "case_id": "case-audit",
        "parameters": {
            "scenario_id": "scenario-audit",
            "dataset_hash": "dataset-audit",
            "layout_id": "layout-audit",
            "layout_hash": "layout-hash",
            "treatment_id": "A0",
            "treatment_family": "algorithm",
            "run_mode": "deterministic",
            "support_status": "supported",
        },
    }
    executor = FakeExecutor()
    scheduling = executor.run_scheduling(case, tmp_path / "scheduling", "run-audit")
    simulation = executor.run_simulation(
        case,
        tmp_path / "simulation",
        scheduling,
        "run-audit",
    )
    return case, scheduling, simulation


def _summarize(case, scheduling, simulation):
    return build_result_summary(
        case,
        scheduling,
        simulation,
        run_id="run-audit",
        evaluation_weight_hash=hash_json(asdict(GameScoringConfig())),
        duration_seconds=1,
        scheduling_seconds=0.5,
        simulation_seconds=0.5,
    )


def test_result_summary_separates_evidence_planning_and_execution_validity(
    tmp_path: Path,
) -> None:
    case, scheduling, simulation = _valid_fake_evidence(tmp_path)

    feasible = _summarize(case, scheduling, simulation)

    assert feasible["evidence_valid"] is True
    assert feasible["planning_hard_feasible"] is True
    assert feasible["execution_valid"] is True
    assert feasible["solution_feasible"] is True
    assert feasible["execution_feasibility_reasons"] == []
    assert feasible["valid_completed_case"] is feasible["evidence_valid"]

    scheduling["best_plan"]["metrics"][
        "hard_constraint_feasible"
    ] = False
    planning_rejected = _summarize(case, scheduling, simulation)

    # A hash-complete diagnostic simulation remains valid evidence, but it is
    # not silently promoted to a feasible planning solution merely because the
    # execution happened to complete.
    assert planning_rejected["evidence_valid"] is True
    assert planning_rejected["planning_hard_feasible"] is False
    assert planning_rejected["execution_valid"] is True
    assert planning_rejected["solution_feasible"] is False
    assert planning_rejected["valid_completed_case"] is True


def test_missing_canonical_score_and_weight_evidence_fail_closed(
    tmp_path: Path,
) -> None:
    case, scheduling, simulation = _valid_fake_evidence(tmp_path)
    del scheduling["best_plan"]["metrics"]["canonical_score"]
    del scheduling["best_plan"]["metrics"]["evaluation_weight_hash"]

    summary = _summarize(case, scheduling, simulation)

    assert summary["valid_completed_case"] is False
    assert summary["canonical_score"] is None
    assert "missing_observed_evaluation_weight_hash" in summary[
        "integrity_failures"
    ]
    assert any(
        "planning.canonical_score" in item
        for item in summary["integrity_failures"]
    )


def test_result_summary_exposes_replanning_storage_provenance_fields(
    tmp_path: Path,
) -> None:
    case, scheduling, simulation = _valid_fake_evidence(tmp_path)
    summary = _summarize(case, scheduling, simulation)

    assert {
        "replanning_baseline_storage_source",
        "replanning_baseline_artifact_reference",
        "replanning_baseline_artifact_content_sha256",
        "replanning_baseline_plan_fingerprint",
    }.issubset(summary)
    assert summary["replanning_baseline_storage_source"] is None


def test_missing_required_runtime_metric_is_invalid_not_zero(
    tmp_path: Path,
) -> None:
    case, scheduling, simulation = _valid_fake_evidence(tmp_path)
    del simulation["result"]["runtime_conflict_report"]["proximity_warnings"]

    summary = _summarize(case, scheduling, simulation)

    assert summary["valid_completed_case"] is False
    assert summary["execution_proximity_warnings"] is None
    assert (
        "missing_runtime_metric:"
        "execution.runtime_conflict_report.proximity_warnings"
    ) in summary["integrity_failures"]


def test_physical_energy_models_are_persisted_and_fail_closed_on_drift(
    tmp_path: Path,
) -> None:
    case, scheduling, simulation = _valid_fake_evidence(tmp_path)

    summary = _summarize(case, scheduling, simulation)

    assert summary["treatment_integrity_valid"] is True
    assert summary["planning_energy_model_hash"]
    assert summary["planning_charging_scheduler_parameters_hash"]
    assert summary["execution_energy_model_hash"]
    assert summary["planning_charging_physics_policy"] == (
        "physical_charger_rate_decimal_v1"
    )
    assert summary["execution_charging_request_conservation_ok"] is True

    scheduling["best_plan"]["metrics"]["planning_energy_model"][
        "parameters"
    ]["base_consumption_rate"] = 0.99
    drifted = _summarize(case, scheduling, simulation)

    assert drifted["treatment_integrity_valid"] is False
    assert any(
        item.startswith(
            "energy_model_parameter_drift:planning.energy_model."
            "base_consumption_rate"
        )
        for item in drifted["integrity_failures"]
    )

    case, scheduling, simulation = _valid_fake_evidence(tmp_path)
    scheduling["best_plan"]["metrics"][
        "charging_scheduler_parameters"
    ]["critical_battery_threshold"] = 16.0
    scheduler_drift = _summarize(case, scheduling, simulation)
    assert scheduler_drift["treatment_integrity_valid"] is False
    assert (
        "charging_scheduler_parameter_drift:"
        "critical_battery_threshold:15.0->16.0"
    ) in scheduler_drift["integrity_failures"]


def test_charging_request_lifecycle_is_fail_closed_on_bad_reconciliation(
    tmp_path: Path,
) -> None:
    case, scheduling, simulation = _valid_fake_evidence(tmp_path)
    energy = simulation["result"]["energy_metrics"]
    energy["charging_request_conservation_ok"] = False
    energy["charging_request_conservation_delta"] = 1
    energy["orphan_charging_outcome_count"] = 1
    energy["duplicate_charging_action_declaration_count"] = 1

    summary = _summarize(case, scheduling, simulation)

    assert summary["treatment_integrity_valid"] is False
    assert "charging_request_lifecycle_not_conserved" in summary[
        "integrity_failures"
    ]
    assert "charging_request_conservation_delta_nonzero:1.0" in summary[
        "integrity_failures"
    ]
    assert "orphan_charging_outcomes_present:1" in summary[
        "integrity_failures"
    ]
    assert "duplicate_charging_action_declarations_present:1" in summary[
        "integrity_failures"
    ]


def test_missing_physical_energy_evidence_cannot_form_valid_case(
    tmp_path: Path,
) -> None:
    case, scheduling, simulation = _valid_fake_evidence(tmp_path)
    del scheduling["best_plan"]["metrics"]["planning_energy_model"]
    del simulation["result"]["energy_metrics"]["execution_energy_model"]

    summary = _summarize(case, scheduling, simulation)

    assert summary["treatment_integrity_valid"] is False
    assert "missing_runtime_metric:planning.energy_model" in summary[
        "integrity_failures"
    ]
    assert "missing_runtime_metric:execution.energy_model" in summary[
        "integrity_failures"
    ]


def test_terminal_contract_requires_execution_lifecycle_metrics(
    tmp_path: Path,
) -> None:
    case, scheduling, simulation = _valid_fake_evidence(tmp_path)
    scheduling["best_plan"]["metrics"]["terminal_egress_contract_version"] = 1
    scheduling["best_plan"]["metrics"]["terminal_egress_required"] = True

    summary = _summarize(case, scheduling, simulation)

    assert summary["valid_completed_case"] is False
    assert summary["execution_completed_terminal_egress_count"] is None
    assert (
        "missing_runtime_metric:"
        "execution.metrics.completed_terminal_egress_count"
    ) in summary["integrity_failures"]


def test_planning_deadline_uses_v2_average_lateness_contract(
    tmp_path: Path,
) -> None:
    case, scheduling, simulation = _valid_fake_evidence(tmp_path)
    deadline = scheduling["best_plan"]["metrics"]["game_objective_details"][
        "deadline_satisfaction"
    ]["raw_value"]
    deadline["average_lateness"] = 2.5

    summary = _summarize(case, scheduling, simulation)

    assert summary["valid_completed_case"] is True
    assert summary["planning_average_lateness"] == 2.5


def test_legacy_planning_average_delay_does_not_mask_missing_v2_metric(
    tmp_path: Path,
) -> None:
    case, scheduling, simulation = _valid_fake_evidence(tmp_path)
    deadline = scheduling["best_plan"]["metrics"]["game_objective_details"][
        "deadline_satisfaction"
    ]["raw_value"]
    del deadline["average_lateness"]
    deadline["average_delay"] = 0.0

    summary = _summarize(case, scheduling, simulation)

    assert summary["valid_completed_case"] is False
    assert summary["planning_average_lateness"] is None
    assert (
        "missing_runtime_metric:planning.deadline.average_lateness"
        in summary["integrity_failures"]
    )


def test_replan_success_requires_execution_apply_and_contiguous_plan_chain(
    tmp_path: Path,
) -> None:
    case, scheduling, simulation = _valid_fake_evidence(tmp_path)
    initial = scheduling["best_plan"]
    proposed = deepcopy(initial)
    proposed["plan_id"] = "plan-replanned"
    proposed["assignments"][0]["planned_end_time"] = 3
    simulation["result"]["replan_results"] = [
        {
            "replan_id": "r1",
            "old_plan_id": initial["plan_id"],
            "new_plan_id": proposed["plan_id"],
            "success": True,
            "skipped": False,
            "metadata": {
                "execution_plan_applied": False,
                "scope_name": "local",
            },
            "new_plan": proposed,
        }
    ]
    simulation["result"]["metrics"].update(
        {
            "total_replan_count": 1,
            "successful_replan_count": 0,
            "failed_replan_count": 1,
        }
    )

    summary = _summarize(case, scheduling, simulation)

    assert summary["replan_success_count"] == 0
    assert summary["execution_applied_replan_count"] == 0
    assert "replan_success_without_execution_apply:0" in summary[
        "integrity_failures"
    ]


def test_applied_replan_chain_binds_initial_final_ids_and_fingerprints(
    tmp_path: Path,
) -> None:
    case, scheduling, simulation = _valid_fake_evidence(tmp_path)
    initial = scheduling["best_plan"]
    applied = deepcopy(initial)
    applied["plan_id"] = "plan-replanned"
    applied["assignments"][0]["planned_end_time"] = 3
    simulation["result"]["final_plan_id"] = applied["plan_id"]
    simulation["result"]["frames"][-1]["plan_id"] = applied["plan_id"]
    simulation["result"]["replan_results"] = [
        {
            "replan_id": "r1",
            "old_plan_id": initial["plan_id"],
            "new_plan_id": applied["plan_id"],
            "success": True,
            "skipped": False,
            "metadata": {
                "execution_plan_applied": True,
                "scope_name": "local",
                "local_replan": True,
                "global_replan_used": False,
                "global_fallback_used": False,
                "time_step": 2,
                "attempt_trace": [{"scope": "local", "accepted": True}],
            },
            "new_plan": applied,
        }
    ]
    simulation["result"]["metrics"].update(
        {
            "total_replan_count": 1,
            "successful_replan_count": 1,
            "failed_replan_count": 0,
        }
    )

    summary = _summarize(case, scheduling, simulation)

    assert summary["treatment_integrity_valid"] is True
    assert summary["replan_chain_continuous"] is True
    assert summary["simulation_initial_plan_id"] == initial["plan_id"]
    assert summary["simulation_final_plan_id"] == applied["plan_id"]
    assert summary["execution_local_replan_applied_count"] == 1
    assert summary["replan_success_count"] == 1
    assert summary["applied_replan_chain"][0]["execution_plan_applied"] is True
    assert summary["planning_plan_fingerprint"] == summary[
        "planning_execution_fingerprint"
    ]
    assert summary["applied_replan_chain"][0][
        "new_execution_fingerprint"
    ] == summary["simulation_final_execution_fingerprint"]


def test_no_replan_required_is_benign_skipped_research_evidence(
    tmp_path: Path,
) -> None:
    case, scheduling, simulation = _valid_fake_evidence(tmp_path)
    initial = scheduling["best_plan"]
    simulation["result"]["replan_results"] = [
        {
            "replan_id": "benign-noop",
            "affected_tasks": [],
            "old_plan_id": initial["plan_id"],
            "new_plan_id": initial["plan_id"],
            "success": True,
            "skipped": True,
            "skipped_reason": "no_replan_required",
            "metadata": {
                "execution_plan_applied": False,
                "benign_skip": True,
                "scope_name": "local",
                "impact": {"affected_task_ids": []},
            },
            "new_plan": None,
        }
    ]
    simulation["result"]["metrics"].update(
        {
            "total_replan_count": 1,
            "successful_replan_count": 0,
            "failed_replan_count": 0,
            "benign_skipped_replan_count": 1,
        }
    )
    simulation["result"]["quality_report"]["replan_success"] = 1.0

    summary = _summarize(case, scheduling, simulation)

    assert summary["treatment_integrity_valid"] is True
    assert summary["execution_applied_replan_count"] == 0
    assert summary["execution_benign_skipped_replan_count"] == 1
    assert summary["execution_skipped_replan_count"] == 1
    assert not any(
        item.startswith("replan_success_without_execution_apply")
        for item in summary["integrity_failures"]
    )


def test_benign_replan_cannot_bypass_active_plan_chain_validation(
    tmp_path: Path,
) -> None:
    case, scheduling, simulation = _valid_fake_evidence(tmp_path)
    initial = scheduling["best_plan"]
    simulation["result"]["replan_results"] = [
        {
            "replan_id": "forged-benign",
            "affected_tasks": [],
            "old_plan_id": "unrelated-old-plan",
            "new_plan_id": "unrelated-new-plan",
            "success": True,
            "skipped": True,
            "skipped_reason": "no_replan_required",
            "metadata": {
                "execution_plan_applied": False,
                "benign_skip": True,
                "impact": {"affected_task_ids": []},
            },
            "new_plan": None,
        }
    ]
    simulation["result"]["metrics"].update(
        {
            "total_replan_count": 1,
            "successful_replan_count": 0,
            "failed_replan_count": 1,
            "benign_skipped_replan_count": 0,
        }
    )

    summary = _summarize(case, scheduling, simulation)

    assert summary["treatment_integrity_valid"] is False
    assert summary["execution_benign_skipped_replan_count"] == 0
    assert summary["replan_chain_continuous"] is False
    assert any(
        item.startswith(
            "invalid_benign_replan:0:old_plan_chain_discontinuity:"
        )
        for item in summary["integrity_failures"]
    )
    assert any(
        item.startswith(
            "invalid_benign_replan:0:new_plan_chain_discontinuity:"
        )
        for item in summary["integrity_failures"]
    )
    assert "replan_success_without_execution_apply:0" in summary[
        "integrity_failures"
    ]


def test_benign_replan_requires_explicit_false_apply_evidence(
    tmp_path: Path,
) -> None:
    case, scheduling, simulation = _valid_fake_evidence(tmp_path)
    initial = scheduling["best_plan"]
    simulation["result"]["replan_results"] = [
        {
            "replan_id": "ambiguous-benign",
            "affected_tasks": [],
            "old_plan_id": initial["plan_id"],
            "new_plan_id": initial["plan_id"],
            "success": True,
            "skipped": True,
            "skipped_reason": "no_replan_required",
            "metadata": {
                "benign_skip": True,
                "impact": {"affected_task_ids": []},
            },
            "new_plan": None,
        }
    ]

    summary = _summarize(case, scheduling, simulation)

    assert summary["treatment_integrity_valid"] is False
    assert summary["execution_benign_skipped_replan_count"] == 0
    assert (
        "invalid_benign_replan:0:execution_apply_not_explicit_false"
        in summary["integrity_failures"]
    )


def test_research_campaign_rejects_id_only_replan_as_applied(
    tmp_path: Path,
) -> None:
    case, scheduling, simulation = _valid_fake_evidence(tmp_path)
    initial = scheduling["best_plan"]
    renamed = deepcopy(initial)
    renamed["plan_id"] = "renamed-only"
    simulation["result"]["final_plan_id"] = renamed["plan_id"]
    simulation["result"]["frames"][-1]["plan_id"] = renamed["plan_id"]
    simulation["result"]["replan_results"] = [
        {
            "replan_id": "id-only",
            "old_plan_id": initial["plan_id"],
            "new_plan_id": renamed["plan_id"],
            "success": True,
            "skipped": False,
            "metadata": {"execution_plan_applied": True},
            "new_plan": renamed,
        }
    ]
    simulation["result"]["metrics"].update(
        {
            "total_replan_count": 1,
            "successful_replan_count": 1,
            "failed_replan_count": 0,
        }
    )

    summary = _summarize(case, scheduling, simulation)

    assert build_plan_fingerprint(renamed) == build_execution_fingerprint(
        renamed
    )
    assert summary["treatment_integrity_valid"] is False
    assert summary["execution_applied_replan_count"] == 0
    assert summary["execution_noop_labeled_applied_count"] == 1
    assert "applied_replan_no_executable_change:0" in summary[
        "integrity_failures"
    ]


def test_malformed_applied_plan_never_advances_research_plan_chain(
    tmp_path: Path,
) -> None:
    case, scheduling, simulation = _valid_fake_evidence(tmp_path)
    initial = scheduling["best_plan"]
    malformed = deepcopy(initial)
    malformed["plan_id"] = "malformed-replan"
    malformed["assignments"] = "not-a-plan-container"
    simulation["result"]["final_plan_id"] = malformed["plan_id"]
    simulation["result"]["frames"][-1]["plan_id"] = malformed["plan_id"]
    simulation["result"]["replan_results"] = [
        {
            "replan_id": "malformed-applied",
            "affected_tasks": ["t1"],
            "old_plan_id": initial["plan_id"],
            "new_plan_id": malformed["plan_id"],
            "success": True,
            "skipped": False,
            "metadata": {"execution_plan_applied": True},
            "new_plan": malformed,
        }
    ]
    simulation["result"]["metrics"].update(
        {
            "total_replan_count": 1,
            "successful_replan_count": 1,
            "failed_replan_count": 0,
        }
    )

    summary = _summarize(case, scheduling, simulation)

    assert summary["treatment_integrity_valid"] is False
    assert summary["execution_applied_replan_count"] == 0
    assert summary["simulation_final_execution_fingerprint"] == summary[
        "planning_execution_fingerprint"
    ]
    assert "missing_applied_replan_fingerprint:0" in summary[
        "integrity_failures"
    ]


def test_formal_clean_tree_check_includes_untracked_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    observed: dict[str, Any] = {}

    class Completed:
        stdout = ""

    def fake_run(command, **kwargs):
        observed["command"] = list(command)
        return Completed()

    monkeypatch.setattr("scripts.research.run_campaign.subprocess.run", fake_run)

    assert _tracked_worktree_dirty(tmp_path) is False
    assert "--untracked-files=all" in observed["command"]
    assert "--untracked-files=no" not in observed["command"]


def test_plan_fingerprint_ignores_plan_id_but_detects_assignment_change() -> None:
    base = {
        "plan_id": "p1",
        "assignments": [{"task_id": "t1", "robot_id": "r1"}],
    }
    renamed = {**base, "plan_id": "p2"}
    changed = {
        **base,
        "assignments": [{"task_id": "t1", "robot_id": "r2"}],
    }
    assert build_plan_fingerprint(base) == build_plan_fingerprint(renamed)
    assert build_plan_fingerprint(base) != build_plan_fingerprint(changed)


def test_plan_fingerprint_distinguishes_executable_from_derived_changes() -> None:
    base = {
        "plan_id": "p1",
        "assignments": [{"task_id": "t1", "robot_id": "r1"}],
        "robot_schedules": [
            {
                "robot_id": "r1",
                "task_sequence": ["t1"],
                "charging_actions": [],
                "battery_curve": [
                    {"time_step": 0, "battery": 80, "source": "predicted"}
                ],
                "route": [
                    {"t": 0, "position": {"x": 0, "y": 0}},
                    {"t": 1, "position": {"x": 1, "y": 0}},
                ],
            }
        ],
    }
    reordered = deepcopy(base)
    reordered["robot_schedules"][0]["task_sequence"] = ["t2", "t1"]
    charged = deepcopy(base)
    charged["robot_schedules"][0]["charging_actions"] = [
        {
            "planned_start_time": 2,
            "planned_end_time": 4,
            "battery_before": 40,
            "battery_after": 80,
            "charging_position": {"x": 2, "y": 0},
        }
    ]
    rerouted = deepcopy(base)
    rerouted["robot_schedules"][0]["route"][1]["position"]["y"] = 1
    battery_prediction_changed = deepcopy(base)
    battery_prediction_changed["robot_schedules"][0]["battery_curve"][0][
        "battery"
    ] = 50
    assignment_path_changed = deepcopy(base)
    assignment_path_changed["assignments"][0]["path"] = [
        {"t": 0, "position": {"x": 0, "y": 0}},
        {"t": 1, "position": {"x": 1, "y": 1}},
    ]

    original = build_plan_fingerprint(base)
    assert original != build_plan_fingerprint(reordered)
    assert original != build_plan_fingerprint(charged)
    assert original == build_plan_fingerprint(rerouted)
    assert original == build_plan_fingerprint(battery_prediction_changed)
    assert original != build_plan_fingerprint(assignment_path_changed)


def test_plan_fingerprint_detects_terminal_egress_changes() -> None:
    base = {
        "plan_id": "p1",
        "assignments": [{"task_id": "t1", "robot_id": "r1"}],
        "robot_schedules": [
            {
                "robot_id": "r1",
                "task_sequence": ["t1"],
                "terminal_egress": {
                    "egress_id": "egress-r1-t1",
                    "robot_id": "r1",
                    "after_task_id": "t1",
                    "planned_start_time": 11,
                    "planned_end_time": 13,
                    "path": {
                        "robot_id": "r1",
                        "path": [
                            {"t": 11, "position": {"x": 3, "y": 2}},
                            {"t": 12, "position": {"x": 2, "y": 2}},
                            {"t": 13, "position": {"x": 1, "y": 2}},
                        ],
                    },
                    "destination_type": "parking_bay",
                    "destination_id": "parking-r1",
                    "destination_position": {"x": 1, "y": 2},
                    "hold_until": 50,
                    "expected_movement_edges": 2,
                    "expected_energy_consumption": 0.4,
                    "selection_source": "fixed_home_bay",
                    "provenance": {"terminal_semantics_version": 1},
                },
            }
        ],
    }
    rerouted = deepcopy(base)
    rerouted["robot_schedules"][0]["terminal_egress"]["path"]["path"][1][
        "position"
    ]["y"] = 1
    retargeted = deepcopy(base)
    retargeted["robot_schedules"][0]["terminal_egress"][
        "destination_position"
    ]["x"] = 0
    retimed = deepcopy(base)
    retimed["robot_schedules"][0]["terminal_egress"]["planned_end_time"] = 14

    original = build_plan_fingerprint(base)
    assert original != build_plan_fingerprint(rerouted)
    assert original != build_plan_fingerprint(retargeted)
    assert original != build_plan_fingerprint(retimed)


def test_isolated_output_root_restores_process_environment(tmp_path: Path) -> None:
    previous = os.environ.get("HMARS_OUTPUT_ROOT")
    with isolated_output_root(tmp_path / "isolated"):
        assert os.environ["HMARS_OUTPUT_ROOT"] == str(
            (tmp_path / "isolated").resolve()
        )
    assert os.environ.get("HMARS_OUTPUT_ROOT") == previous


def _runner_plan(
    tmp_path: Path,
    plan_id: str = "global-m4__opt_r1_frozen",
) -> dict[str, Any]:
    plan = FakeExecutor().run_scheduling(
        {},
        tmp_path / "plan-fixture",
        "fake",
    )["best_plan"]
    plan["plan_id"] = plan_id
    return plan


def test_optimization_trace_is_cross_bound_to_actual_initial_and_final_plans(
    tmp_path: Path,
) -> None:
    initial = _runner_plan(tmp_path, "judge-selected")
    final = deepcopy(initial)
    final["plan_id"] = "optimized-final"
    initial_fingerprint = build_execution_fingerprint(initial)
    final_fingerprint = build_execution_fingerprint(final)
    workflow = {
        "judge_selected_candidate_id": initial["plan_id"],
        "initial_candidate_plans": [initial],
    }
    trace = {
        "experiment_treatment": {"treatment_id": "M4"},
        "initial_plan_id": initial["plan_id"],
        "initial_plan_execution_fingerprint": initial_fingerprint,
        "final_plan_id": final["plan_id"],
        "final_plan_execution_fingerprint": final_fingerprint,
    }
    failures: list[str] = []

    campaign_runner._validate_optimization_trace_plan_binding(
        workflow,
        trace,
        planning_plan_id=final["plan_id"],
        planning_plan_fingerprint=final_fingerprint,
        failures=failures,
    )

    assert failures == []


def test_stale_self_consistent_optimization_trace_cannot_claim_actual_plan(
    tmp_path: Path,
) -> None:
    actual = _runner_plan(tmp_path, "actual-plan")
    actual_fingerprint = build_execution_fingerprint(actual)
    trace = {
        "experiment_treatment": {"treatment_id": "M4"},
        "initial_plan_id": actual["plan_id"],
        "initial_plan_execution_fingerprint": actual_fingerprint,
        "final_plan_id": "stale-trace-plan",
        "final_plan_execution_fingerprint": "d" * 64,
    }
    failures: list[str] = []

    campaign_runner._validate_optimization_trace_plan_binding(
        {
            "judge_selected_candidate_id": actual["plan_id"],
            "initial_candidate_plans": [actual],
        },
        trace,
        planning_plan_id=actual["plan_id"],
        planning_plan_fingerprint=actual_fingerprint,
        failures=failures,
    )

    assert "optimization_trace_final_plan_id_mismatch" in failures
    assert "optimization_trace_final_fingerprint_mismatch" in failures


def test_missing_or_mismatched_trace_treatment_fails_closed() -> None:
    configured = {
        "treatment_id": "M4",
        "debate_treatment_id": "G5",
        "max_optimization_rounds": 1,
        "directive_execution_enabled": True,
    }
    missing_failures: list[str] = []
    mismatch_failures: list[str] = []

    campaign_runner._validate_optimization_trace_treatment_binding(
        configured,
        {
            # A stale trace may otherwise remain internally self-consistent;
            # deleting its treatment identity must never bypass validation.
            "final_plan_id": "stale-plan",
            "final_plan_execution_fingerprint": "e" * 64,
        },
        missing_failures,
    )
    campaign_runner._validate_optimization_trace_treatment_binding(
        configured,
        {
            "experiment_treatment": {
                **configured,
                "directive_execution_enabled": False,
            }
        },
        mismatch_failures,
    )

    assert missing_failures == ["optimization_trace_treatment_missing"]
    assert mismatch_failures == ["optimization_trace_treatment_mismatch"]


def test_replanning_policies_share_one_frozen_m4_mock_baseline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[dict[str, Any]] = []
    plan = _runner_plan(tmp_path)

    class FakeGraphRunner:
        def __init__(self, **kwargs):
            calls.append(dict(kwargs))

        def run(self):
            return {
                "errors": [],
                "best_plan": deepcopy(plan),
                "initial_best_plan": deepcopy(plan),
                "candidate_plans": [deepcopy(plan)],
                "judge_selected_candidate_id": plan["plan_id"],
                "adopted_optimized_plan_id": plan["plan_id"],
                "metadata": {},
            }

    monkeypatch.setattr(
        "hmars.orchestration.graph_runner.HMARSLangGraphRunner",
        FakeGraphRunner,
    )
    block_id = "b" * 64
    common = {
        "dataset_path": str(tmp_path),
        "dataset_hash": "dataset",
        "layout_hash": "layout",
        "event_input_hash": "events-file",
        "standard_event_schedule_hash": hash_json([]),
        "initial_plan_block_id": block_id,
        "treatment_family": "replanning",
        "run_mode": "deterministic",
    }
    executor = ProductionCaseExecutor()
    first = executor.run_scheduling(
        {"parameters": {**common, "treatment_id": "D0"}},
        tmp_path / "d0",
        "case-d0",
    )
    second = executor.run_scheduling(
        {"parameters": {**common, "treatment_id": "D5"}},
        tmp_path / "d5",
        "case-d5",
    )

    assert len(calls) == 1
    assert calls[0]["llm_execution_mode"] == "mock"
    assert calls[0]["use_real_llm_if_available"] is False
    assert calls[0]["experiment_treatment"]["treatment_id"] == "M4"
    assert first["baseline_source"] == "frozen_M4_mock"
    assert first["baseline_cache_hit"] is False
    assert first["baseline_storage_source"] == "legacy_process_local"
    assert first["baseline_artifact_reference"] is None
    assert second["baseline_cache_hit"] is True
    assert second["baseline_storage_source"] == "legacy_process_local"
    assert first["best_plan"]["plan_id"] == second["best_plan"]["plan_id"]
    assert (
        first["baseline_scheduling_evidence_hash"]
        == second["baseline_scheduling_evidence_hash"]
    )


def test_replanning_baseline_survives_fresh_campaign_and_executor_process(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[dict[str, Any]] = []
    plan = _runner_plan(tmp_path)

    class FakeGraphRunner:
        def __init__(self, **kwargs):
            calls.append(dict(kwargs))

        def run(self):
            return {
                "errors": [],
                "best_plan": deepcopy(plan),
                "initial_best_plan": deepcopy(plan),
                "candidate_plans": [deepcopy(plan)],
                "judge_selected_candidate_id": plan["plan_id"],
                "adopted_optimized_plan_id": plan["plan_id"],
                "metadata": {},
            }

    monkeypatch.setattr(
        "hmars.orchestration.graph_runner.HMARSLangGraphRunner",
        FakeGraphRunner,
    )
    campaign = _replanning_campaign(tmp_path)
    cases = {
        case["parameters"]["treatment_id"]: case
        for case in campaign.iter_case_specs()
    }
    first = ProductionCaseExecutor(campaign=campaign).run_scheduling(
        cases["D0"],
        tmp_path / "first-process",
        "case-d0",
    )
    block_id = cases["D0"]["parameters"]["initial_plan_block_id"]
    reference = _replanning_baseline_reference_path(campaign, block_id)

    assert first["baseline_storage_source"] == "campaign_cas_v1"
    assert first["baseline_artifact_reference"] == reference.relative_to(
        campaign.root
    ).as_posix()
    assert first["baseline_artifact_content_sha256"]
    assert reference.is_file()

    # A new object pair models a separate resumed process.  Recovery occurs
    # before any case claim and the graph must not execute a second time.
    reopened = ResearchCampaign(campaign.root)
    storage_mode, recovered = _recover_persisted_replanning_baselines(
        reopened,
        {},
    )
    second = ProductionCaseExecutor(
        campaign=reopened,
        recovered_replanning_baselines=recovered,
    ).run_scheduling(
        cases["D5"],
        tmp_path / "second-process",
        "case-d5",
    )

    assert storage_mode == "campaign_cas_v1"
    assert len(calls) == 1
    assert second["baseline_cache_hit"] is True
    assert second["best_plan"]["plan_id"] == first["best_plan"]["plan_id"]
    assert second["baseline_plan_fingerprint"] == first[
        "baseline_plan_fingerprint"
    ]
    assert second["baseline_scheduling_evidence_hash"] == first[
        "baseline_scheduling_evidence_hash"
    ]


def test_replanning_baseline_package_rejects_wrong_event_binding(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    plan = _runner_plan(tmp_path)

    class FakeGraphRunner:
        def __init__(self, **_kwargs):
            pass

        def run(self):
            return {
                "errors": [],
                "best_plan": deepcopy(plan),
                "initial_best_plan": deepcopy(plan),
                "candidate_plans": [deepcopy(plan)],
                "judge_selected_candidate_id": plan["plan_id"],
                "adopted_optimized_plan_id": plan["plan_id"],
                "metadata": {},
            }

    monkeypatch.setattr(
        "hmars.orchestration.graph_runner.HMARSLangGraphRunner",
        FakeGraphRunner,
    )
    campaign = _replanning_campaign(tmp_path)
    case = next(
        case
        for case in campaign.iter_case_specs()
        if case["parameters"]["treatment_id"] == "D0"
    )
    parameters = case["parameters"]
    scheduling = ProductionCaseExecutor().run_scheduling(
        case,
        tmp_path / "malformed-source",
        "case-d0",
    )
    package = _replanning_baseline_package(
        campaign,
        parameters,
        scheduling,
    )
    package["block_binding"]["event_input_hash"] = "wrong-event-input"
    block_id = parameters["initial_plan_block_id"]
    campaign.register_shared_json_artifact(
        "replanning_baseline",
        block_id,
        _replanning_baseline_reference_path(campaign, block_id),
        package,
        bindings=_replanning_baseline_registry_bindings(package),
    )

    with pytest.raises(
        CampaignIntegrityError,
        match="block binding mismatch: event_input_hash",
    ):
        _load_persisted_replanning_baseline(campaign, parameters)


def test_completed_replanning_sibling_without_shared_reference_fails_preflight(
    tmp_path: Path,
) -> None:
    campaign = _replanning_campaign(tmp_path)
    case = next(iter(campaign.iter_case_specs()))
    block_id = case["parameters"]["initial_plan_block_id"]
    claim = campaign.claim_case(case["case_id"], resume=True)
    reference = _replanning_baseline_reference_path(campaign, block_id)
    campaign.write_json_artifact(
        reference,
        {"placeholder": "sealed-before-loss"},
        overwrite=False,
    )
    campaign.complete_attempt(
        case["case_id"],
        claim.attempt_id or "",
        result_summary={"treatment_family": "replanning"},
        output_paths=[reference],
    )
    reference.unlink()

    with pytest.raises(
        CampaignIntegrityError,
        match="Completed replanning sibling has no campaign-wide baseline",
    ):
        _recover_persisted_replanning_baselines(campaign, {})


def test_development_campaign_without_baseline_contract_is_explicitly_legacy(
    tmp_path: Path,
) -> None:
    source = _replanning_campaign(tmp_path)
    cases = [
        {
            "case_id": case["case_id"],
            "parameters": deepcopy(case["parameters"]),
            "metadata": deepcopy(case.get("metadata", {})),
        }
        for case in source.iter_case_specs()
    ]
    dataset_path = Path(cases[0]["parameters"]["dataset_path"])
    legacy = ResearchCampaign.create(
        tmp_path / "legacy-development",
        campaign_id="legacy-development",
        cases=cases,
        config={"formal_phase": False},
        data_paths=[dataset_path],
        git_commit="a" * 40,
    )

    storage_mode, recovered = _recover_persisted_replanning_baselines(
        legacy,
        {},
    )

    assert storage_mode == "legacy_process_local"
    assert recovered == {}

    formal = ResearchCampaign.create(
        tmp_path / "legacy-formal",
        campaign_id="legacy-formal",
        cases=cases,
        config={"formal_phase": True},
        data_paths=[dataset_path],
        git_commit=None,
        repo_root=Path.cwd(),
    )
    with pytest.raises(
        CampaignIntegrityError,
        match="lacks the campaign-wide baseline storage contract",
    ):
        _recover_persisted_replanning_baselines(formal, {})


@pytest.mark.parametrize("run_mode", ("fast_real", "full_real"))
def test_real_execution_mode_label_is_not_rewritten(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    run_mode: str,
) -> None:
    calls: list[dict[str, Any]] = []
    plan = _runner_plan(tmp_path)

    class FakeGraphRunner:
        def __init__(self, **kwargs):
            calls.append(dict(kwargs))

        def run(self):
            return {"errors": [], "best_plan": deepcopy(plan), "metadata": {}}

    monkeypatch.setattr(
        "hmars.orchestration.graph_runner.HMARSLangGraphRunner",
        FakeGraphRunner,
    )
    result = ProductionCaseExecutor().run_scheduling(
        {
            "parameters": {
                "dataset_path": str(tmp_path),
                "treatment_id": "M4",
                "treatment_family": "collaboration",
                "run_mode": run_mode,
            }
        },
        tmp_path / run_mode,
        f"case-{run_mode}",
    )

    assert calls[0]["llm_execution_mode"] == run_mode
    assert calls[0]["experiment_treatment"][
        "baseline_charging_parameters"
    ]["base_consumption_rate"] == 0.35
    assert calls[0]["experiment_treatment"][
        "movement_energy_rate_per_edge"
    ] == 0.2
    assert result["effective_llm_mode"] == run_mode


@pytest.mark.parametrize(
    ("treatment_id", "family"),
    (("A2", "algorithm"), ("M0", "collaboration")),
)
def test_algorithm_controls_explicitly_enable_strict_real_cp_sat(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    treatment_id: str,
    family: str,
) -> None:
    observed_profiles: list[dict[str, Any]] = []

    class FakeToolChainRunner:
        def __init__(self, registry):
            self.registry = registry

        def run_full_scheduling_chain(self, **kwargs):
            observed_profiles.append(dict(kwargs["optimization_profile"]))
            return {"success": True, "best_plan": {"plan_id": "observed"}}

    monkeypatch.setattr(
        "hmars.mcp_tools.tool_chain.ToolChainRunner",
        FakeToolChainRunner,
    )
    monkeypatch.setattr(
        "hmars.mcp_tools.tool_registry.create_default_registry",
        lambda _data_dir: object(),
    )

    result = ProductionCaseExecutor().run_scheduling(
        {
            "parameters": {
                "dataset_path": str(tmp_path),
                "treatment_id": treatment_id,
                "treatment_family": family,
                "run_mode": "deterministic",
            }
        },
        tmp_path / treatment_id,
        f"case-{treatment_id}",
    )

    assert result["success"] is True
    assert observed_profiles[0]["enable_ortools"] is True
    assert observed_profiles[0]["strict_solver"] is True
    assert observed_profiles[0]["charging_parameters"][
        "base_consumption_rate"
    ] == 0.35
    assert observed_profiles[0]["charging_parameters"][
        "enable_opportunity_charging"
    ] is True
    assert observed_profiles[0]["movement_energy_rate_per_edge"] == 0.2
    assert observed_profiles[0]["low_battery_threshold"] == 30.0
    assert observed_profiles[0]["research_energy_contract_hash"]
    if treatment_id == "A2":
        assert observed_profiles[0]["strategies"] == ["ortools_cp_sat"]
    else:
        assert "ortools_cp_sat" in observed_profiles[0]["strategies"]


def test_replanning_pairing_rejects_a_treatment_specific_initial_plan() -> None:
    registry: dict[str, dict[str, Any]] = {}
    first = {
        "treatment_family": "replanning",
        "initial_plan_block_id": "block",
        "replanning_baseline_source": "frozen_M4_mock",
        "dataset_hash": "dataset",
        "event_input_hash": "event-file",
        "standard_event_schedule_hash": "event-schedule",
        "planning_plan_id": "shared-plan",
        "planning_plan_fingerprint": "shared-fingerprint",
        "replanning_baseline_scheduling_evidence_hash": "shared-evidence",
        "integrity_failures": [],
    }
    second = deepcopy(first)
    second["planning_plan_fingerprint"] = "treatment-specific-plan"

    _apply_replanning_pairing_integrity(first, registry)
    _apply_replanning_pairing_integrity(second, registry)

    assert first["replanning_pair_verified"] is True
    assert second["replanning_pair_verified"] is False
    assert (
        "paired_replanning_baseline_mismatch:plan_fingerprint"
        in second["integrity_failures"]
    )


def test_ineffective_dynamic_event_is_classified_not_fabricated_as_failure(
    tmp_path: Path,
) -> None:
    events_path = tmp_path / "events.json"
    events_path.write_text('{"events":[]}', encoding="utf-8")
    scheduled = [
        {
            "event_id": "effective",
            "event_type": "battery_drop",
            "trigger_time": 10,
            "target_id": "r1",
        },
        {
            "event_id": "not-injected",
            "event_type": "aisle_blocked",
            "trigger_time": 20,
            "target_id": "a1",
        },
    ]
    parameters = {
        "dataset_path": str(tmp_path),
        "scheduled_events": scheduled,
        "scheduled_event_count": 2,
        "standard_event_schedule_hash": hash_json(scheduled),
        "event_input_hash": hash_file(events_path),
    }
    payload = {
        "event_exposures": [
            {
                "event_id": "effective",
                "scheduled_time": 10,
                "injected": True,
                "applied": True,
                "effective": True,
                "affected_robot_ids": ["r1"],
                "affected_task_ids": ["t1"],
                "replan_triggered": True,
                "replan_attempted": True,
                "replan_applied": True,
            },
            {
                "event_id": "not-injected",
                "scheduled_time": 20,
                "injected": False,
                "applied": False,
                "effective": False,
                "affected_robot_ids": [],
                "affected_task_ids": [],
                "replan_triggered": False,
                "replan_attempted": False,
                "replan_applied": False,
            },
        ],
        "metrics": {
            "scheduled_event_count": 2,
            "injected_event_count": 1,
            "effective_event_count": 1,
        },
    }
    failures: list[str] = []
    evidence = _dynamic_event_evidence(
        parameters,
        payload,
        {
            "enable_event_injection": True,
            "enable_replanning": True,
        },
        failures,
    )

    assert failures == []
    assert evidence["dynamic_event_effective_count"] == 1
    assert evidence["dynamic_event_classification_counts"] == {
        "replan_applied": 1,
        "scheduled_not_injected": 1,
    }
    assert evidence["dynamic_event_evidence_class"] == (
        "contains_ineffective_or_unexposed_events"
    )


def test_dynamic_event_classifies_benign_no_replan_required(
    tmp_path: Path,
) -> None:
    events_path = tmp_path / "events.json"
    events_path.write_text('{"events":[]}', encoding="utf-8")
    scheduled = [
        {
            "event_id": "already-resolved",
            "event_type": "battery_drop",
            "trigger_time": 10,
            "target_id": "r1",
        }
    ]
    parameters = {
        "dataset_path": str(tmp_path),
        "scheduled_events": scheduled,
        "scheduled_event_count": 1,
        "standard_event_schedule_hash": hash_json(scheduled),
        "event_input_hash": hash_file(events_path),
    }
    payload = {
        "event_exposures": [
            {
                "event_id": "already-resolved",
                "scheduled_time": 10,
                "injected": True,
                "applied": True,
                "effective": True,
                "affected_robot_ids": ["r1"],
                "affected_task_ids": ["t1"],
                "replan_triggered": True,
                "replan_attempted": True,
                "replan_applied": False,
                "replan_skipped_reason": "no_replan_required",
                "replan_benign_skip": True,
            }
        ],
        "metrics": {
            "scheduled_event_count": 1,
            "injected_event_count": 1,
            "effective_event_count": 1,
        },
    }
    failures: list[str] = []

    evidence = _dynamic_event_evidence(
        parameters,
        payload,
        {"enable_event_injection": True, "enable_replanning": True},
        failures,
    )

    assert failures == []
    assert evidence["dynamic_event_replan_not_required_count"] == 1
    assert evidence["dynamic_event_replan_applied_count"] == 0
    assert evidence["dynamic_event_classification_counts"] == {
        "replan_not_required": 1
    }


def test_dynamic_benign_no_replan_uses_one_consistent_empty_scope_class(
    tmp_path: Path,
) -> None:
    events_path = tmp_path / "events.json"
    events_path.write_text('{"events":[]}', encoding="utf-8")
    scheduled = [
        {
            "event_id": "resolved-before-scope",
            "event_type": "blocked_aisle",
            "trigger_time": 12,
            "target_id": "aisle-1",
        }
    ]
    parameters = {
        "scheduled_events": scheduled,
        "scheduled_event_count": 1,
        "standard_event_schedule_hash": hash_json(scheduled),
        "event_input_hash": hash_file(events_path),
        "dataset_path": str(tmp_path),
    }
    payload = {
        "event_exposures": [
            {
                "event_id": "resolved-before-scope",
                "scheduled_time": 12,
                "injected": True,
                "applied": True,
                "effective": True,
                "affected_robot_ids": [],
                "affected_task_ids": [],
                "replan_triggered": True,
                "replan_attempted": True,
                "replan_applied": False,
                "replan_skipped_reason": "no_replan_required",
                "replan_benign_skip": True,
            }
        ],
        "metrics": {
            "scheduled_event_count": 1,
            "injected_event_count": 1,
            "effective_event_count": 1,
        },
    }
    failures: list[str] = []

    evidence = _dynamic_event_evidence(
        parameters,
        payload,
        {"enable_event_injection": True, "enable_replanning": True},
        failures,
    )

    assert failures == []
    assert evidence["dynamic_event_replan_not_required_count"] == 1
    assert evidence["dynamic_event_classification_counts"] == {
        "replan_not_required": 1
    }
