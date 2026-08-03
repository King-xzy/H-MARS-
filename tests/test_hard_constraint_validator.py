"""Tests for independently recomputed hard feasibility."""

from hmars.algorithms.game_scoring import GameScoring
from hmars.algorithms.hard_constraint_validator import HardConstraintValidator
from hmars.core.models import (
    PathStep,
    Position,
    Robot,
    RobotPath,
    ScheduleAssignment,
    SchedulePlan,
    Task,
    WarehouseMap,
)


def _context(*, tasks: list[Task], robots: list[Robot]):
    return {
        "tasks": tasks,
        "robots": robots,
        "warehouse_map": WarehouseMap(
            width=10,
            height=10,
            obstacles=[],
            narrow_aisles=[],
            workstations=[],
            delivery_points=[],
            charging_zones=[],
            congestion_zones=[],
        ),
        "chargers": [],
    }


def _task(task_id: str, y: int = 0) -> Task:
    return Task(
        task_id=task_id,
        order_id=f"order-{task_id}",
        pickup_location=Position(x=1, y=y),
        delivery_location=Position(x=2, y=y),
        required_payload=1,
        priority=1,
        deadline=20,
    )


def _robot(robot_id: str, y: int = 0, battery: float = 100) -> Robot:
    return Robot(
        robot_id=robot_id,
        position=Position(x=0, y=y),
        battery=battery,
        max_payload=10,
    )


def _assignment(
    task_id: str,
    robot_id: str,
    *,
    y: int = 0,
    start: int = 0,
) -> ScheduleAssignment:
    steps = [
        PathStep(t=start, position=Position(x=0, y=y)),
        PathStep(t=start + 1, position=Position(x=1, y=y)),
        PathStep(t=start + 2, position=Position(x=2, y=y)),
    ]
    return ScheduleAssignment(
        task_id=task_id,
        order_id=f"order-{task_id}",
        robot_id=robot_id,
        planned_start_time=start,
        planned_end_time=start + 2,
        path=RobotPath(
            robot_id=robot_id,
            path=steps,
            distance=2,
            estimated_time=2,
        ),
    )


def test_hard_validator_fails_closed_without_full_context() -> None:
    plan = SchedulePlan(
        plan_id="missing-context",
        strategy_name="test",
        assignments=[_assignment("task-1", "robot-1")],
        metrics={"hard_constraint_feasible": True},
    )

    result = HardConstraintValidator().validate(plan)

    assert result.feasible is False
    assert "validation_context_incomplete" in {
        item.code for item in result.hard_violations
    }


def test_hard_validator_accepts_recomputed_safe_plan() -> None:
    task = _task("task-1")
    robot = _robot("robot-1")
    plan = SchedulePlan(
        plan_id="safe",
        strategy_name="test",
        assignments=[_assignment(task.task_id, robot.robot_id)],
        metrics={
            "traffic_vertex_conflict_count": 99,
            "energy_infeasible_assignment_count": 99,
        },
    )

    validator = HardConstraintValidator()
    result = validator.validate(plan, _context(tasks=[task], robots=[robot]))
    updated = validator.apply_result(plan, result)

    assert result.feasible is True
    assert result.hard_violations == ()
    assert updated.metrics["hard_constraint_feasible"] is True
    assert (
        updated.metrics["hard_constraint_evidence_source"]
        == "recomputed_from_plan_and_full_context"
    )


def test_derived_replan_recommendation_is_not_an_independent_hard_fact() -> None:
    task = _task("task-1")
    robot = _robot("robot-1")
    plan = SchedulePlan(
        plan_id="derived-replan",
        strategy_name="test",
        assignments=[_assignment(task.task_id, robot.robot_id)],
        metrics={"recommended_next_step": "replan_required"},
    )

    result = HardConstraintValidator().validate(
        plan,
        _context(tasks=[task], robots=[robot]),
    )

    assert result.feasible is True
    assert "critical_replan_required" not in {
        item.code for item in result.hard_violations
    }


def test_hard_validator_recomputes_logical_narrow_aisle_capacity() -> None:
    tasks = [_task("task-1", 0), _task("task-2", 1)]
    robots = [_robot("robot-1", 0), _robot("robot-2", 1)]
    plan = SchedulePlan(
        plan_id="narrow-group-overflow",
        strategy_name="test",
        assignments=[
            _assignment("task-1", "robot-1", y=0),
            _assignment("task-2", "robot-2", y=1),
        ],
    )
    context = _context(tasks=tasks, robots=robots)
    context["warehouse_map"] = WarehouseMap(
        width=10,
        height=10,
        obstacles=[],
        narrow_aisles=[
            [
                Position(x=1, y=0),
                Position(x=2, y=0),
                Position(x=1, y=1),
                Position(x=2, y=1),
            ]
        ],
        workstations=[],
        delivery_points=[],
        charging_zones=[],
        congestion_zones=[],
    )

    result = HardConstraintValidator().validate(plan, context)
    narrow = [
        item
        for item in result.hard_violations
        if item.code == "narrow_aisle_capacity_conflict"
    ]

    assert result.feasible is False
    assert len(narrow) == 1
    assert narrow[0].evidence["sample_count"] == 2


def test_hard_validator_recomputes_coverage_duplicates_and_time_space() -> None:
    tasks = [_task("task-1", 0), _task("task-2", 1), _task("task-3", 2)]
    robots = [_robot("robot-1", 0), _robot("robot-2", 1)]
    first = _assignment("task-1", "robot-1", y=0)
    duplicate = _assignment("task-1", "robot-2", y=0)
    second = _assignment("task-2", "robot-2", y=1, start=0)
    plan = SchedulePlan(
        plan_id="unsafe",
        strategy_name="test",
        assignments=[first, duplicate, second],
    )

    result = HardConstraintValidator().validate(
        plan,
        _context(tasks=tasks, robots=robots),
    )
    codes = {item.code for item in result.hard_violations}

    assert result.feasible is False
    assert "duplicate_task_assignment" in codes
    assert "unreachable_or_unassigned_task" in codes
    assert "vertex_collision" in codes
    assert "robot_calendar_overlap" in codes


def test_soft_score_exposes_normalized_weighted_objectives() -> None:
    plan = SchedulePlan(
        plan_id="soft-score",
        strategy_name="test",
        assignments=[
            ScheduleAssignment(
                task_id="task_1",
                order_id="order_1",
                robot_id="robot_1",
            )
        ],
        metrics={"assigned_task_count": 1, "path_planned_count": 1},
    )
    score = GameScoring().score_plan(plan)

    assert len(score.objective_details) == 8
    assert (
        round(
            sum(item["weight"] for item in score.objective_details.values()),
            4,
        )
        == 1.0
    )
    assert all(
        {"raw_value", "normalized_value", "weight", "weighted_score"}
        <= set(item)
        for item in score.objective_details.values()
    )
