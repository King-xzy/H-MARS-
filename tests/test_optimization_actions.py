"""Tests for deterministic structural OptimizationAction execution."""

from __future__ import annotations

from hmars.core.enums import RobotStatus
from hmars.core.models import (
    GlobalSchedulePlan,
    GlobalTaskRecord,
    Position,
    Robot,
    RobotTaskSequence,
    ScheduleAssignment,
    Task,
    WarehouseMap,
)
from hmars.orchestration.optimization_action import OptimizationActionExecutor


def _context() -> dict:
    robots = [
        Robot(
            robot_id="r1",
            position=Position(x=0, y=0),
            battery=80,
            max_payload=20,
            status=RobotStatus.IDLE,
        ),
        Robot(
            robot_id="r2",
            position=Position(x=6, y=0),
            battery=90,
            max_payload=20,
            status=RobotStatus.IDLE,
        ),
    ]
    tasks = [
        Task(
            task_id="t1",
            order_id="o1",
            pickup_location=Position(x=1, y=0),
            delivery_location=Position(x=2, y=0),
            required_payload=1,
            priority=5,
            deadline=50,
        ),
        Task(
            task_id="t2",
            order_id="o2",
            pickup_location=Position(x=3, y=0),
            delivery_location=Position(x=4, y=0),
            required_payload=1,
            priority=4,
            deadline=60,
        ),
    ]
    warehouse_map = WarehouseMap(
        width=10,
        height=10,
        obstacles=[],
        narrow_aisles=[],
        workstations=[],
        delivery_points=[Position(x=2, y=0), Position(x=4, y=0)],
        charging_zones=[Position(x=0, y=1)],
        congestion_zones=[],
    )
    return {"robots": robots, "tasks": tasks, "warehouse_map": warehouse_map}


def _plan() -> GlobalSchedulePlan:
    context = _context()
    tasks = context["tasks"]
    return GlobalSchedulePlan(
        plan_id="p1",
        strategy_name="test",
        assignments=[
            ScheduleAssignment(
                task_id="t1",
                order_id="o1",
                robot_id="r1",
                planned_start_time=10,
                planned_end_time=20,
            ),
            ScheduleAssignment(
                task_id="t2",
                order_id="o2",
                robot_id="r1",
                planned_start_time=21,
                planned_end_time=30,
            ),
        ],
        wave_ids=["w1"],
        task_records=[
            GlobalTaskRecord(
                task_id=task.task_id,
                order_id=task.order_id,
                wave_id="w1",
                pickup=task.pickup_location,
                delivery=task.delivery_location,
                deadline=task.deadline,
                assigned_robot="r1",
            )
            for task in tasks
        ],
        robot_schedules=[
            RobotTaskSequence(robot_id="r1", task_sequence=["t1", "t2"]),
            RobotTaskSequence(robot_id="r2", task_sequence=[]),
        ],
    )


def test_reassign_task_is_schema_validated_and_changes_assignment() -> None:
    result = OptimizationActionExecutor().apply(
        _plan(),
        [
            {
                "agent": "RobotResourceAgent",
                "action_type": "REASSIGN_TASK",
                "target_plan_id": "p1",
                "task_id": "t2",
                "from_robot_id": "r1",
                "to_robot_id": "r2",
                "reason": "Reduce the maximum queue.",
            }
        ],
        _context(),
        validate_hard_constraints=False,
    )

    assert result.changed is True
    assert result.rolled_back is False
    assert result.before_fingerprint != result.after_fingerprint
    assert next(
        item for item in result.plan.assignments if item.task_id == "t2"
    ).robot_id == "r2"
    assert next(
        item for item in result.plan.robot_schedules if item.robot_id == "r2"
    ).task_sequence == ["t2"]


def test_swap_charge_and_mapf_priority_change_only_whitelisted_structures() -> None:
    result = OptimizationActionExecutor().apply(
        _plan(),
        [
            {
                "agent": "OrderPriorityAgent",
                "action_type": "SWAP_TASK_ORDER",
                "target_plan_id": "p1",
                "task_id": "t1",
                "other_task_id": "t2",
                "robot_id": "r1",
                "reason": "Advance the tighter deadline.",
            },
            {
                "agent": "ChargingResourceAgent",
                "action_type": "INSERT_CHARGE",
                "target_plan_id": "p1",
                "task_id": "t1",
                "robot_id": "r1",
                "charging_position": {"x": 0, "y": 1},
                "target_battery": 95,
                "reason": "Restore a validated reserve before execution.",
            },
            {
                "agent": "TrafficSafetyAgent",
                "action_type": "SET_MAPF_PRIORITY",
                "target_plan_id": "p1",
                "robot_id": "r1",
                "priority": 20,
                "reason": "Reserve the bottleneck for the affected robot.",
            },
        ],
        _context(),
        validate_hard_constraints=False,
    )

    schedule = next(
        item for item in result.plan.robot_schedules if item.robot_id == "r1"
    )
    assert result.changed is True
    assert schedule.task_sequence == ["t2", "t1"]
    assert len(schedule.charging_actions) == 1
    assert result.plan.metrics["mapf_priority_overrides"] == {"r1": 20}


def test_hard_constraint_failure_rolls_back_entire_action_transaction() -> None:
    result = OptimizationActionExecutor().apply(
        _plan(),
        [
            {
                "agent": "RobotResourceAgent",
                "action_type": "REASSIGN_TASK",
                "target_plan_id": "p1",
                "task_id": "t2",
                "from_robot_id": "r1",
                "to_robot_id": "r2",
                "reason": "Test transactional rollback.",
            }
        ],
        _context(),
        validate_hard_constraints=True,
    )

    # The fixture intentionally has no executable paths, so the existing hard
    # validator must reject and restore the original assignment.
    assert result.rolled_back is True
    assert result.changed is False
    assert result.accepted == ()
    assert any(
        item["rejected_reason"] == "hard_constraint_failed"
        for item in result.rejected
    )
    assert next(
        item for item in result.plan.assignments if item.task_id == "t2"
    ).robot_id == "r1"


def test_invalid_llm_action_never_mutates_plan() -> None:
    result = OptimizationActionExecutor().apply(
        _plan(),
        [
            {
                "agent": "RobotResourceAgent",
                "action_type": "REASSIGN_TASK",
                "target_plan_id": "p1",
                "task_id": "missing",
                "to_robot_id": "r2",
                "reason": "Invalid reference.",
            }
        ],
        _context(),
        validate_hard_constraints=False,
    )

    assert result.changed is False
    assert result.accepted == ()
    assert result.rejected[0]["rejected_reason"] == "task_not_assigned"

