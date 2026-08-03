"""Truthfulness regressions for GameScoring objective semantics."""

from __future__ import annotations

import math

import pytest

from hmars.algorithms.game_scoring import GameScoring
from hmars.core.models import (
    GlobalTaskRecord,
    PathStep,
    Position,
    RobotPath,
    RobotTaskSequence,
    ScheduleAssignment,
    SchedulePlan,
    Task,
)


def _record(
    task_id: str,
    *,
    deadline: int = 10,
    robot_id: str | None = None,
    end_time: int | None = None,
) -> GlobalTaskRecord:
    return GlobalTaskRecord(
        task_id=task_id,
        order_id=f"order_{task_id}",
        wave_id="wave_1",
        pickup=Position(x=1, y=1),
        delivery=Position(x=2, y=2),
        deadline=deadline,
        assigned_robot=robot_id,
        planned_end_time=end_time,
    )


def _assignment(
    task_id: str,
    robot_id: str,
    *,
    end_time: int | None,
    with_path: bool = True,
) -> ScheduleAssignment:
    path = (
        RobotPath(
            robot_id=robot_id,
            path=[
                PathStep(t=0, position=Position(x=1, y=1)),
                PathStep(t=1, position=Position(x=2, y=2)),
            ],
            distance=2,
            estimated_time=1,
        )
        if with_path
        else None
    )
    return ScheduleAssignment(
        task_id=task_id,
        order_id=f"order_{task_id}",
        robot_id=robot_id,
        path=path,
        planned_end_time=end_time,
    )


def _plan(
    assignments: list[ScheduleAssignment],
    records: list[GlobalTaskRecord],
    *,
    schedules: list[RobotTaskSequence] | None = None,
    metrics: dict | None = None,
) -> SchedulePlan:
    return SchedulePlan(
        plan_id="semantic_test",
        strategy_name="test",
        assignments=assignments,
        task_records=records,
        robot_schedules=schedules or [],
        metrics=metrics or {},
    )


def test_order_fulfillment_uses_complete_authoritative_task_universe() -> None:
    """An omitted/unassigned task must lower both assignment and path coverage."""

    plan = _plan(
        [_assignment("t1", "r1", end_time=8)],
        [
            _record("t1", robot_id="r1", end_time=8),
            _record("t2"),
            _record("t3"),
        ],
        metrics={
            # Deliberately stale optimistic counters must remain visible but
            # must not override the actual plan objects.
            "assigned_task_count": 1,
            "unassigned_task_count": 0,
            "path_planned_count": 1,
        },
    )
    context_extra = Task(
        task_id="t4",
        order_id="order_t4",
        pickup_location=Position(x=1, y=1),
        delivery_location=Position(x=2, y=2),
        required_payload=1,
        priority=1,
        deadline=10,
    )

    result = GameScoring().score_plan(plan, {"tasks": [context_extra]})
    raw = result.objective_details["order_fulfillment"]["raw_value"]

    assert raw["total"] == 4
    assert raw["assigned"] == 1
    assert raw["unassigned"] == 3
    assert raw["path_planned"] == 1
    assert raw["reported_unassigned"] == 0
    assert result.order_fulfillment_score == 0.25


def test_deadline_uses_all_tasks_and_missing_evidence_scores_zero() -> None:
    """Unassigned or untimed tasks cannot receive the former neutral 0.5 credit."""

    plan = _plan(
        [
            _assignment("t1", "r1", end_time=8),
            _assignment("t2", "r1", end_time=15),
        ],
        [
            _record("t1", robot_id="r1", end_time=8),
            _record("t2", robot_id="r1", end_time=15),
            _record("t3"),
        ],
    )

    result = GameScoring().score_plan(plan)
    raw = result.objective_details["deadline_satisfaction"]["raw_value"]

    assert raw["total"] == 3
    assert raw["evaluated"] == 2
    assert raw["on_time"] == 1
    assert raw["late"] == 1
    assert raw["missing"] == 1
    assert raw["missing_task_ids"] == ["t3"]
    assert raw["total_lateness"] == 5
    assert raw["average_lateness"] == 2.5
    assert raw["average_lateness_all_tasks"] == pytest.approx(1.6667)
    assert raw["average_lateness_late_tasks"] == 5.0
    assert raw["max_lateness"] == 5
    assert raw["on_time_rate"] == pytest.approx(0.3333)
    assert raw["deadline_utility"] == 0.5
    # t1 contributes 1, t2 contributes 0.5, and missing t3 contributes 0.
    assert result.deadline_satisfaction_score == 0.5

    applied = GameScoring().apply_score_to_plan(plan, result)
    assert applied.metrics["deadline_utility"] == 0.5
    assert applied.metrics["planning_on_time_rate"] == pytest.approx(0.3333)
    assert applied.metrics["planning_average_lateness_all_tasks"] == pytest.approx(
        1.6667
    )


def test_load_balance_includes_idle_robot_schedules() -> None:
    """Eligible robots represented by empty schedules must enter dispersion."""

    assignments = [_assignment("t1", "r1", end_time=8)]
    records = [_record("t1", robot_id="r1", end_time=8)]
    with_idle = _plan(
        assignments,
        records,
        schedules=[
            RobotTaskSequence(robot_id="r1", task_sequence=["t1"]),
            RobotTaskSequence(robot_id="r2"),
        ],
    )
    used_only = _plan(assignments, records)

    inclusive = GameScoring().score_plan(with_idle)
    legacy_fallback = GameScoring().score_plan(used_only)
    raw = inclusive.objective_details["load_balance"]["raw_value"]

    assert raw["task_count_by_robot"] == {"r1": 1, "r2": 0}
    assert raw["eligible_robot_count"] == 2
    assert raw["idle_robot_count"] == 1
    assert inclusive.load_balance_score == 0.5
    assert legacy_fallback.load_balance_score == 0.7


def test_load_balance_excludes_faulted_ineligible_robot_schedules() -> None:
    plan = _plan(
        [
            _assignment("t1", "r1", end_time=8),
            _assignment("t2", "r2", end_time=8),
        ],
        [
            _record("t1", robot_id="r1", end_time=8),
            _record("t2", robot_id="r2", end_time=8),
        ],
        schedules=[
            RobotTaskSequence(robot_id="r1", task_sequence=["t1"]),
            RobotTaskSequence(robot_id="r2", task_sequence=["t2"]),
            RobotTaskSequence(
                robot_id="r_fault",
                task_sequence=[],
                status="ineligible_fault",
            ),
        ],
    )

    score = GameScoring().score_plan(plan)
    raw = score.objective_details["load_balance"]["raw_value"]

    assert raw["eligible_robot_count"] == 2
    assert raw["excluded_ineligible_robot_ids"] == ["r_fault"]
    assert score.load_balance_score == 1.0


def test_charging_no_action_is_full_only_when_there_is_no_demand() -> None:
    """No-action charging receives full credit only in a genuine no-demand case."""

    no_demand = _plan([], [], metrics={"charging_decision_count": 0})
    unserved = _plan(
        [],
        [],
        metrics={
            "energy_low_battery_robot_count": 1,
            "charging_decision_count": 0,
            "charger_available_count": 1,
        },
    )

    no_demand_score = GameScoring().score_plan(no_demand)
    unserved_score = GameScoring().score_plan(unserved)
    raw = unserved_score.objective_details["charging_efficiency"]["raw_value"]

    assert no_demand_score.charging_efficiency_score == 1.0
    assert unserved_score.charging_efficiency_score == 0.0
    assert raw["demand_count"] == 1
    assert raw["actionable_responses"] == 0
    assert raw["unserved_demand"] == 1
    assert raw["response_coverage"] == 0


def test_charging_response_evidence_distinguishes_queue_and_unserved() -> None:
    """Demand coverage and queue/resource quality must remain separately auditable."""

    plan = _plan(
        [],
        [],
        metrics={
            "energy_low_battery_robot_count": 3,
            "energy_critical_robot_count": 1,
            "charger_available_count": 1,
            "charging_decisions": [
                {"robot_id": "r1", "action": "charge_now"},
                {"robot_id": "r2", "action": "queue_for_charging"},
            ],
            "charging_decision_count": 2,
            "charge_now_count": 1,
            "queue_for_charging_count": 1,
        },
    )

    result = GameScoring().score_plan(plan)
    raw = result.objective_details["charging_efficiency"]["raw_value"]

    assert raw["demand_count"] == 3
    assert raw["actionable_responses"] == 2
    assert raw["unserved_demand"] == 1
    assert raw["response_coverage"] == pytest.approx(2 / 3, abs=1e-6)
    assert raw["queue_ratio"] == 0.5
    assert result.charging_efficiency_score == pytest.approx(
        (2 / 3) * (1 - 0.55 * 0.5),
        abs=1e-4,
    )


def test_complete_normal_scene_remains_full_for_order_and_deadline() -> None:
    """A fully evidenced, assigned, planned, on-time task retains full credit."""

    plan = _plan(
        [_assignment("t1", "r1", end_time=8)],
        [_record("t1", robot_id="r1", end_time=8)],
    )
    result = GameScoring().score_plan(plan)

    assert result.order_fulfillment_score == 1.0
    assert result.deadline_satisfaction_score == 1.0


def test_all_normalized_objectives_and_weighted_components_are_bounded() -> None:
    """Raw-evidence refactoring must preserve every public 0-1 score contract."""

    plan = _plan(
        [_assignment("t1", "r1", end_time=20)],
        [_record("t1", deadline=10, robot_id="r1", end_time=20), _record("t2")],
        schedules=[RobotTaskSequence(robot_id="r1"), RobotTaskSequence(robot_id="r2")],
        metrics={
            "traffic_conflict_count": 50,
            "traffic_severity_score": 500,
            "energy_risk_score": 100,
            "energy_infeasible_assignment_count": 3,
            "energy_low_battery_robot_count": 2,
            "energy_critical_robot_count": 2,
            "charging_decision_count": 0,
        },
    )
    result = GameScoring().score_plan(plan)

    assert 0 <= result.total_score <= 1
    for detail in result.objective_details.values():
        assert 0 <= detail["normalized_value"] <= 1
        assert 0 <= detail["weighted_score"] <= 1
        assert math.isfinite(detail["normalized_value"])
