"""Tests for hard-feasibility and soft-score separation."""

from hmars.algorithms.game_scoring import GameScoring
from hmars.algorithms.hard_constraint_validator import HardConstraintValidator
from hmars.core.models import ScheduleAssignment, SchedulePlan


def test_hard_validator_reports_execution_blockers_separately() -> None:
    """Hard failures should not be hidden inside a repeated score penalty."""

    plan = SchedulePlan(
        plan_id="hard-risk",
        strategy_name="test",
        assignments=[ScheduleAssignment(task_id="task_1", order_id="order_1", robot_id="robot_1")],
        metrics={
            "traffic_vertex_conflict_count": 1,
            "energy_infeasible_assignment_count": 1,
            "rule_critical_violation_count": 1,
        },
    )
    result = HardConstraintValidator().validate(plan)
    updated = HardConstraintValidator().apply_result(plan, result)

    assert not result.feasible
    assert {item.code for item in result.hard_violations} == {
        "unreachable_task",
        "collision",
        "energy_infeasible",
        "severe_rule_violation",
    }
    assert updated.metrics["hard_constraint_feasible"] is False


def test_soft_score_exposes_normalized_weighted_objectives() -> None:
    """Every soft objective should retain raw and normalized score evidence."""

    plan = SchedulePlan(
        plan_id="soft-score",
        strategy_name="test",
        assignments=[ScheduleAssignment(task_id="task_1", order_id="order_1", robot_id="robot_1")],
        metrics={"assigned_task_count": 1, "path_planned_count": 1},
    )
    score = GameScoring().score_plan(plan)

    assert len(score.objective_details) == 8
    assert round(sum(item["weight"] for item in score.objective_details.values()), 4) == 1.0
    assert all(
        {"raw_value", "normalized_value", "weight", "weighted_score"} <= set(item)
        for item in score.objective_details.values()
    )
