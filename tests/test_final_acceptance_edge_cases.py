"""Focused regression coverage for final-acceptance evidence boundaries."""

from __future__ import annotations

from typing import Any

from hmars.core.run_evidence import FinalAcceptanceResolver


def _resolve(
    *,
    planning_gate: dict[str, Any] | None = None,
    completion_rate: float = 1.0,
    failed_tasks: int = 0,
    unassigned_tasks: int = 0,
    runtime_collision_events: int = 0,
    edge_swap_events: int = 0,
    runtime_narrow_aisle_capacity_events: int = 0,
    robots_below_warning_threshold: int = 0,
    energy_failure_count: int = 0,
    initial_judge_risks: list[str] | None = None,
) -> dict[str, Any]:
    return FinalAcceptanceResolver().resolve(
        run_id="run-acceptance-edge",
        planning_plan_id="candidate-a__opt_r1_run-acceptance-edge",
        executed_plan_id="candidate-a__opt_r1_run-acceptance-edge",
        planning_gate=planning_gate
        or {
            "quality_level": "excellent",
            "accepted": True,
            "hard_violations": [],
            "soft_risks": [],
        },
        simulation_quality={"actual_completion": completion_rate},
        runtime_conflicts={
            "runtime_collision_events": runtime_collision_events,
            "edge_swap_events": edge_swap_events,
            "runtime_narrow_aisle_capacity_events": (
                runtime_narrow_aisle_capacity_events
            ),
            "shared_resource_waits": 0,
            "proximity_warnings": 0,
        },
        task_metrics={
            "completion_rate": completion_rate,
            "completed_tasks": int(40 * completion_rate),
            "failed_tasks": failed_tasks,
            "unassigned_tasks": unassigned_tasks,
        },
        deadline_metrics={
            "late_task_count": 0,
            "total_lateness": 0.0,
        },
        energy_metrics={
            "minimum_battery": 20.0,
            "robots_below_warning_threshold": robots_below_warning_threshold,
            "robots_below_critical_threshold": 0,
            "energy_failure_count": energy_failure_count,
            "unserved_charging_request_count": 0,
        },
        initial_judge_risks=initial_judge_risks or [],
        manual_review_requirements=[],
    )


def test_partial_completion_without_failed_tasks_is_not_approved() -> None:
    result = _resolve(completion_rate=0.95, failed_tasks=0)

    assert result["execution_quality"] == "acceptable"
    assert result["final_status"] == "approved_with_warnings"
    assert result["final_status"] != "approved"
    assert "partial_completion_rate:0.9500" in result["remaining_risks"]


def test_unaccepted_poor_planning_quality_requires_manual_review() -> None:
    result = _resolve(
        planning_gate={
            "quality_level": "poor",
            "accepted": False,
            "hard_violations": [],
            "soft_risks": [],
        }
    )

    assert result["final_status"] == "manual_review"
    assert result["manual_review_required"] is True
    assert "planning_quality_not_accepted:poor" in result["manual_review_reasons"]


def test_same_category_initial_risks_are_revalidated_not_resolved_or_reused() -> None:
    initial_energy_risk = "initial candidate battery depletion on robot R2"
    initial_traffic_risk = "initial candidate traffic congestion at aisle A"
    final_energy_risk = "final plan charging capacity remains constrained"
    final_traffic_risk = "final plan traffic congestion warning at workstation W1"
    result = _resolve(
        planning_gate={
            "quality_level": "good",
            "accepted": True,
            "hard_violations": [],
            "soft_risks": [final_energy_risk, final_traffic_risk],
        },
        initial_judge_risks=[initial_energy_risk, initial_traffic_risk],
    )

    assert result["resolved_planning_risks"] == []
    assert result["revalidated_unresolved_initial_risks"] == [
        initial_energy_risk,
        initial_traffic_risk,
    ]
    assert result["remaining_risks"] == [final_energy_risk, final_traffic_risk]
    assert initial_energy_risk not in result["remaining_risks"]
    assert initial_traffic_risk not in result["remaining_risks"]


def test_low_battery_warning_is_not_an_energy_execution_failure() -> None:
    result = _resolve(
        completion_rate=1.0,
        failed_tasks=0,
        runtime_collision_events=0,
        edge_swap_events=0,
        robots_below_warning_threshold=5,
        energy_failure_count=0,
    )

    detail = result["execution_quality_detail"]
    assert detail["observed_metrics"]["robots_below_warning_threshold"] == 5
    assert detail["observed_metrics"]["energy_failure_count"] == 0
    assert result["execution_quality"] == "good"
    assert result["final_status"] == "approved_with_warnings"
    assert "energy_failure_count:5" not in result["remaining_risks"]
    assert "energy_warning_robots_below_threshold:5" in result["remaining_risks"]


def test_unassigned_task_cannot_be_hidden_by_completed_simulated_subset() -> None:
    result = _resolve(
        completion_rate=1.0,
        failed_tasks=0,
        unassigned_tasks=1,
    )

    assert result["execution_quality"] == "rejected"
    assert result["final_status"] == "rejected"
    assert "unassigned_tasks:1" in result["remaining_risks"]


def test_logical_narrow_aisle_capacity_event_rejects_final_acceptance() -> None:
    result = _resolve(runtime_narrow_aisle_capacity_events=1)

    assert result["execution_quality"] == "rejected"
    assert result["final_status"] == "rejected"
    assert (
        "runtime_narrow_aisle_capacity_events:1"
        in result["remaining_risks"]
    )
    assert result["execution_quality_detail"]["thresholds"][
        "runtime_narrow_aisle_capacity_events"
    ] == 0


def test_late_task_field_does_not_keep_resolved_unassigned_risk_open() -> None:
    result = FinalAcceptanceResolver().resolve(
        run_id="risk-category-run",
        planning_plan_id="plan-opt",
        executed_plan_id="plan-final",
        planning_gate={
            "quality_level": "good",
            "accepted": True,
            "hard_violations": [],
            "soft_risks": [],
        },
        simulation_quality={"actual_completion": 1.0},
        runtime_conflicts={
            "runtime_collision_events": 0,
            "edge_swap_events": 0,
        },
        task_metrics={
            "completion_rate": 1.0,
            "failed_tasks": 0,
            "unassigned_tasks": 0,
        },
        deadline_metrics={"late_task_count": 1},
        energy_metrics={"energy_failure_count": 0},
        initial_judge_risks=["initial plan has 1 unassigned task"],
        manual_review_requirements=[],
    )

    assert result["resolved_planning_risks"] == [
        "initial plan has 1 unassigned task"
    ]
    assert result["revalidated_unresolved_initial_risks"] == []
