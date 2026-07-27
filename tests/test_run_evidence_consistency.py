"""Regression tests for one-run/one-plan evidence consistency."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from hmars.agents.judge_agent import JudgeAgent
from hmars.a2a import A2AMessageBus
from hmars.api.app import create_app
from hmars.api.routes.full_run import (
    _finalize_run_evidence,
    _persist_scheduling_evidence,
)
from hmars.core.models import ReplanResult
from hmars.core.run_evidence import FinalAcceptanceResolver, RunEvidenceStore
from hmars.llm import AgentLLMService
from hmars.orchestration.graph_state import create_initial_state
from hmars.simulation.schemas import SimulationRunResult


def _initialize_store(
    tmp_path: Path,
    run_id: str,
    *,
    execution_mode: str = "fast_real",
) -> RunEvidenceStore:
    dataset = tmp_path / "dataset"
    dataset.mkdir(exist_ok=True)
    (dataset / "warehouse.json").write_text('{"warehouse_id": "w-test"}', encoding="utf-8")
    store = RunEvidenceStore(run_id, output_root=tmp_path / "outputs")
    store.initialize(
        data_dir=dataset,
        config={"execution_mode": execution_mode, "seed": 7},
        execution_mode=execution_mode,
        model="deepseek-v4-pro",
    )
    return store


def _clean_execution_evidence() -> dict[str, dict]:
    return {
        "simulation_quality": {"actual_completion": 1.0},
        "runtime_conflicts": {
            "runtime_collision_events": 0,
            "edge_swap_events": 0,
            "shared_resource_waits": 0,
            "proximity_warnings": 0,
        },
        "task_metrics": {
            "completion_rate": 1.0,
            "completed_tasks": 40,
            "failed_tasks": 0,
        },
        "deadline_metrics": {"late_task_count": 0},
        "energy_metrics": {
            "minimum_battery": 20.0,
            "robots_below_warning_threshold": 0,
            "robots_below_critical_threshold": 0,
            "energy_failure_count": 0,
            "unserved_charging_request_count": 0,
        },
    }


def _resolve(
    *,
    initial_risks: list[str] | None = None,
    manual_requirements: list[str] | None = None,
    overrides: dict[str, dict] | None = None,
) -> dict:
    evidence = _clean_execution_evidence()
    for name, values in (overrides or {}).items():
        evidence[name].update(values)
    return FinalAcceptanceResolver().resolve(
        run_id="run-final",
        planning_plan_id="candidate-a__opt_r1_run-final",
        executed_plan_id="candidate-a__opt_r1_run-final",
        planning_gate={
            "quality_level": "excellent",
            "hard_violations": [],
            "soft_risks": [],
        },
        initial_judge_risks=initial_risks or [],
        manual_review_requirements=manual_requirements or [],
        **evidence,
    )


def test_run_evidence_store_keeps_one_manifest_and_binds_run_and_plan_version(
    tmp_path: Path,
) -> None:
    store = _initialize_store(tmp_path, "run-one")
    original = store.load_manifest()

    repeated = store.initialize(
        data_dir=tmp_path / "different-dataset",
        config={"changed": True},
        execution_mode="mock",
        model="mock-llm",
    )
    artifact = store.write_json(
        "schedules/adopted.json",
        {"score": 0.9053},
        plan_id="global_game_balanced__opt_r1_run-one",
        source="test.adopted_plan",
    )
    _, document = store.read_artifact(artifact)

    assert repeated.created_at == original.created_at
    assert repeated.config_hash == original.config_hash
    assert list(store.run_dir.glob("run_manifest*.json")) == [store.manifest_path]
    assert document["run_id"] == "run-one"
    assert document["plan_id"] == "global_game_balanced__opt_r1_run-one"
    assert document["plan_version"] == "optimization_round_1"


def test_run_evidence_store_never_reads_same_named_artifact_from_another_run(
    tmp_path: Path,
) -> None:
    older = _initialize_store(tmp_path, "run-older")
    current = _initialize_store(tmp_path, "run-current")
    older.write_json(
        "reports/final.json",
        {"answer": "belongs-to-older"},
        plan_id="older-plan",
        source="test",
    )

    with pytest.raises(FileNotFoundError, match="Current run artifact is missing"):
        current.read_artifact("reports/final.json")
    with pytest.raises(ValueError, match="safe relative"):
        current.read_artifact("../run-older/reports/final.json")


@pytest.mark.parametrize("unsafe_run_id", ["../other-run", r"..\other-run"])
def test_run_evidence_store_rejects_run_id_path_traversal(
    tmp_path: Path,
    unsafe_run_id: str,
) -> None:
    with pytest.raises(ValueError, match="run_id"):
        RunEvidenceStore(
            unsafe_run_id,
            output_root=tmp_path / "outputs",
            create=False,
        )


def test_final_acceptance_resolves_initial_risks_against_final_evidence() -> None:
    result = _resolve(
        initial_risks=[
            "initial plan has 1 unassigned task",
            "initial plan has battery energy failure",
        ]
    )

    assert result["final_status"] == "approved"
    assert result["manual_review_required"] is False
    assert result["remaining_risks"] == []
    assert result["resolved_planning_risks"] == [
        "initial plan has 1 unassigned task",
        "initial plan has battery energy failure",
    ]


def test_final_acceptance_treats_low_battery_warning_as_approved_with_warnings() -> None:
    result = _resolve(
        overrides={
            "energy_metrics": {
                "minimum_battery": 20.0,
                "robots_below_warning_threshold": 5,
                "robots_below_critical_threshold": 0,
                "energy_failure_count": 0,
            }
        }
    )

    assert result["execution_quality"] == "good"
    assert result["final_status"] == "approved_with_warnings"
    assert result["manual_review_required"] is False
    assert any("warning" in risk.lower() for risk in result["remaining_risks"])


def test_final_acceptance_preserves_explicit_manual_requirement() -> None:
    result = _resolve(
        manual_requirements=["rule_R17_requires_human_authorization"],
    )

    assert result["final_status"] == "manual_review"
    assert result["manual_review_required"] is True
    assert result["manual_review_reasons"] == [
        "rule_R17_requires_human_authorization"
    ]


def test_final_acceptance_rejects_real_edge_swap_event() -> None:
    result = _resolve(
        overrides={"runtime_conflicts": {"edge_swap_events": 1}},
    )

    assert result["execution_quality"] == "rejected"
    assert result["final_status"] == "rejected"
    assert "edge_swap_events:1" in result["remaining_risks"]


def test_graph_state_uses_external_full_run_id() -> None:
    state = create_initial_state(
        "data/sample",
        "bind API run id",
        run_id="api-run-123",
    )

    assert state["run_id"] == "api-run-123"


def test_judge_resolves_round_three_debate_status() -> None:
    plan = {
        "plan_id": "candidate-judge",
        "strategy_name": "game_balanced",
        "assignments": [],
        "metrics": {
            "game_total_score": 0.9,
            "hard_constraint_feasible": True,
        },
    }
    state = {
        "best_plan": plan,
        "algorithmic_best_plan": plan,
        "candidate_plans": [plan],
        "game_summary": {
            "best_score": 0.9,
            "best_plan_id": "candidate-judge",
        },
        "rule_summary": {},
        "a2a_debate": {
            "status": "awaiting_judge_round_3",
            "recommended_candidate_id": "candidate-judge",
            "utility_change_by_candidate": {},
        },
        "a2a_opinions": [],
        "a2a_messages": [],
        "graph_events": [],
        "metadata": {},
    }

    updated = JudgeAgent(AgentLLMService(), A2AMessageBus()).run(state)

    assert updated["a2a_debate"]["status"] == "judge_resolved"
    assert updated["a2a_debate"]["judge_round"] == 3
    assert (
        updated["a2a_debate"]["judge_selected_candidate_id"]
        == updated["judge_decision"]["selected_plan_id"]
    )
    assert (
        updated["metadata"]["judge_selected_candidate_id"]
        == updated["judge_decision"]["selected_plan_id"]
    )


def test_manifest_api_missing_current_run_never_falls_back_to_existing_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_root = tmp_path / "api-outputs"
    monkeypatch.setenv("HMARS_OUTPUT_ROOT", str(output_root))
    _initialize_store(tmp_path, "available-run")
    # The helper above uses an explicit output root, so create an API-visible run too.
    visible = RunEvidenceStore("latest-looking-run")
    dataset = tmp_path / "api-dataset"
    dataset.mkdir()
    visible.initialize(
        data_dir=dataset,
        config={},
        execution_mode="fast_real",
        model="deepseek-v4-pro",
    )

    response = TestClient(create_app()).get(
        "/api/v1/runs/current-run-with-missing-manifest/manifest"
    )

    assert response.status_code == 404
    assert "current-run-with-missing-manifest" in response.json()["detail"]


def test_manifest_artifact_api_does_not_fill_missing_file_from_other_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HMARS_OUTPUT_ROOT", str(tmp_path / "api-outputs"))
    dataset = tmp_path / "dataset-api-artifact"
    dataset.mkdir()
    older = RunEvidenceStore("older-run")
    older.initialize(
        data_dir=dataset,
        config={},
        execution_mode="fast_real",
        model="deepseek-v4-pro",
    )
    old_path = older.write_json(
        "reports/final.json",
        {"value": "old"},
        plan_id="old-plan",
        source="test",
    )
    older.update_manifest(
        final_report_artifact=old_path,
        artifact_index={"final_report": old_path},
    )
    current = RunEvidenceStore("current-run")
    current.initialize(
        data_dir=dataset,
        config={},
        execution_mode="fast_real",
        model="deepseek-v4-pro",
    )
    current.update_manifest(
        final_report_artifact=old_path,
        artifact_index={"final_report": old_path},
    )

    response = TestClient(create_app()).get(
        f"/api/v1/runs/current-run/artifacts/{old_path}"
    )

    assert response.status_code == 404
    assert "Current run artifact is missing" in response.json()["detail"]


def test_full_run_helpers_persist_judge_optimized_and_executed_plan_chain(
    tmp_path: Path,
) -> None:
    store = _initialize_store(tmp_path, "run-chain")
    initial = {
        "plan_id": "global_game_balanced",
        "strategy_name": "game_balanced",
        "assignments": [],
        "metrics": {"game_total_score": 0.8},
    }
    alternative = {
        **initial,
        "plan_id": "global_auction",
        "strategy_name": "auction",
    }
    optimized = {
        **initial,
        "plan_id": "global_game_balanced__opt_r1_run-chain",
        "metrics": {"game_total_score": 0.9053},
    }
    final_state = {
        "run_id": "run-chain",
        "initial_candidate_plans": [initial, alternative],
        "initial_candidate_plan_ids": [
            "global_game_balanced",
            "global_auction",
        ],
        "algorithmic_best_plan": initial,
        "initial_best_plan": initial,
        "judge_selected_candidate_id": "global_game_balanced",
        "judge_decision": {
            "decision": "manual_review",
            "selected_plan_id": "global_game_balanced",
            "key_risks": ["initial plan has 1 unassigned task"],
        },
        "best_plan": optimized,
        "adopted_optimized_plan_id": optimized["plan_id"],
        "optimization_trace": {
            "final_plan_id": optimized["plan_id"],
            "completed_optimization_rounds": 1,
            "score_improvement": 0.1053,
            "rounds": [
                {
                    "round": 1,
                    "adopted": True,
                    "new_best_plan_id": optimized["plan_id"],
                }
            ],
        },
        "a2a_debate": {"status": "judge_resolved", "round_count": 3},
        "a2a_messages": [],
        "a2a_opinions": [],
        "llm_traces": [],
        "report_markdown": "# Planning report",
        "plan_quality_gate": {
            "quality_level": "excellent",
            "hard_violations": [],
            "soft_risks": [],
        },
    }
    scheduling = {
        "judge_decision": final_state["judge_decision"],
        "a2a_debate": final_state["a2a_debate"],
        "optimization_trace": final_state["optimization_trace"],
        "plan_quality_gate": final_state["plan_quality_gate"],
        "initial_plan_quality_gate": {
            "quality_level": "acceptable",
        },
        "llm_optimization_advice": {
            "optimization_directives": [
                {
                    "agent": "TrafficSafetyAgent",
                    "parameter": "traffic_weight",
                    "operation": "increase",
                    "value": 0.1,
                    "reason": "reduce conflicts",
                    "confidence": 0.9,
                }
            ]
        },
    }
    _persist_scheduling_evidence(
        store,
        final_state,
        scheduling,
        phase="primary",
    )
    executed_id = f"{optimized['plan_id']}_local_replan_1"
    simulation_result = SimulationRunResult(
        simulation_id="sim-chain",
        initial_plan_id=optimized["plan_id"],
        final_plan_id=executed_id,
        frames=[],
        injected_events=[],
        replan_triggers=[],
        replan_results=[
                ReplanResult(
                    replan_id="replan-chain-1",
                    reason="blocked aisle",
                    affected_tasks=[],
                    old_plan_id=optimized["plan_id"],
                    success=True,
                    new_plan_id=executed_id,
                    metadata={"execution_plan_applied": True},
                )
        ],
        completed_tasks=[f"task-{index}" for index in range(40)],
        failed_tasks=[],
        metrics={
            "completion_rate": 1.0,
            "completed_task_count": 40,
            "failed_task_count": 0,
            "task_metrics": {
                "source": "simulation",
                "planned_tasks": 40,
                "simulated_tasks": 40,
                "completed_tasks": 40,
                "failed_tasks": 0,
                "unassigned_tasks": 0,
                "inserted_runtime_tasks": 0,
                "completion_rate": 1.0,
            },
            "deadline_metrics": {
                "source": "simulation",
                "late_task_count": 0,
                "deadline_satisfaction_normalized": 1.0,
            },
            "energy_metrics": {
                "source": "simulation",
                "minimum_battery": 20.0,
                "robots_below_warning_threshold": 0,
                "robots_below_critical_threshold": 0,
                "energy_failure_count": 0,
                "charging_action_count": 0,
                "unserved_charging_request_count": 0,
            },
        },
        runtime_conflict_report={
            "runtime_collision_events": 0,
            "edge_swap_events": 0,
            "shared_resource_waits": 0,
            "congestion_exposure_samples": 0,
            "proximity_warnings": 0,
            "duplicate_frame_samples_removed": 0,
            "event_details": [],
        },
        report="# Simulation report",
        quality_report={
            "actual_completion": 1.0,
            "collision_count": 0,
            "replan_success": 1.0,
        },
        quality_gate={"accepted": True},
    )
    simulation_summary = {}

    acceptance, report_path, _ = _finalize_run_evidence(
        evidence_store=store,
        final_state=final_state,
        scheduling_summary=scheduling,
        simulation_result=simulation_result,
        simulation_summary=simulation_summary,
    )
    manifest = store.load_manifest()

    assert manifest.run_id == "run-chain"
    assert manifest.initial_best_plan_id == "global_game_balanced"
    assert manifest.judge_selected_candidate_id == "global_game_balanced"
    assert manifest.adopted_optimized_plan_id == optimized["plan_id"]
    assert manifest.simulation_initial_plan_id == optimized["plan_id"]
    assert manifest.simulation_replan_plan_ids == [executed_id]
    assert manifest.simulation_final_plan_id == executed_id
    assert manifest.report_plan_id == executed_id
    assert manifest.final_report_artifact == report_path
    assert acceptance["resolved_planning_risks"] == [
        "initial plan has 1 unassigned task"
    ]
    assert acceptance["remaining_risks"] == []
    assert acceptance["final_status"] == "approved"

    _, acceptance_document = store.read_artifact(
        manifest.final_acceptance_artifact or ""
    )
    _, adopted_document = store.read_artifact(
        manifest.artifact_index["adopted_optimized_plan"]
    )
    _, simulation_document = store.read_artifact(
        manifest.simulation_artifact or ""
    )
    report_type, report_document = store.read_artifact(
        manifest.final_report_artifact or ""
    )
    assert adopted_document["run_id"] == "run-chain"
    assert adopted_document["plan_id"] == optimized["plan_id"]
    assert adopted_document["plan_version"] == "optimization_round_1"
    assert simulation_document["run_id"] == "run-chain"
    assert simulation_document["plan_id"] == executed_id
    assert simulation_document["plan_version"] == "runtime_replan"
    assert acceptance_document["run_id"] == "run-chain"
    assert acceptance_document["plan_id"] == executed_id
    assert acceptance_document["executed_plan_id"] == executed_id
    assert report_type == "text"
    assert f"run_id: run-chain" in report_document
    assert f"plan_id: {executed_id}" in report_document
