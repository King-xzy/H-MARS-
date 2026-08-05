"""Tests for deterministic structural OptimizationAction execution."""

from __future__ import annotations

from hmars.core.enums import RobotStatus
from hmars.core.models import (
    Charger,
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


def _strict_charging_context() -> dict:
    context = _context()
    context["chargers"] = [
        Charger(
            charger_id="charger-near",
            position=Position(x=0, y=1),
            charging_rate=2.0,
        )
    ]
    return context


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
    assert schedule.charging_actions[0].anchor_task_id == "t1"
    assert result.plan.metrics["mapf_priority_overrides"] == {"r1": 20}
    swapped = {item.task_id: item for item in result.plan.assignments}
    assert (swapped["t2"].planned_start_time, swapped["t2"].planned_end_time) == (
        10,
        19,
    )
    assert (swapped["t1"].planned_start_time, swapped["t1"].planned_end_time) == (
        20,
        30,
    )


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


def test_charge_anchor_is_recomputed_after_task_order_mutation() -> None:
    result = OptimizationActionExecutor().apply(
        _plan(),
        [
            {
                "agent": "ChargingResourceAgent",
                "action_type": "INSERT_CHARGE",
                "target_plan_id": "p1",
                "task_id": "t1",
                "robot_id": "r1",
                "charging_position": {"x": 0, "y": 1},
                "target_battery": 95,
                "reason": "Anchor after the final task ordering.",
            },
            {
                "agent": "OrderPriorityAgent",
                "action_type": "SWAP_TASK_ORDER",
                "target_plan_id": "p1",
                "task_id": "t1",
                "other_task_id": "t2",
                "robot_id": "r1",
                "reason": "Advance the tighter deadline.",
            },
        ],
        _context(),
        validate_hard_constraints=False,
    )

    accepted = list(result.accepted)
    assert [item["action_type"] for item in accepted] == [
        "SWAP_TASK_ORDER",
        "INSERT_CHARGE",
    ]
    assert [item["requested_action_index"] for item in accepted] == [1, 0]
    assert all(
        item["individual_plan_change_observed"] is True
        for item in accepted
    )
    schedule = next(
        item for item in result.plan.robot_schedules if item.robot_id == "r1"
    )
    assert schedule.charging_actions[0].planned_start_time == 19
    assert schedule.charging_actions[0].anchor_task_id == "t1"


def test_insert_charge_requires_and_persists_exact_task_anchor() -> None:
    missing = OptimizationActionExecutor().apply(
        _plan(),
        [
            {
                "agent": "ChargingResourceAgent",
                "action_type": "INSERT_CHARGE",
                "target_plan_id": "p1",
                "robot_id": "r1",
                "charging_position": {"x": 0, "y": 1},
                "target_battery": 95,
                "reason": "This proposal has no task boundary.",
            }
        ],
        _context(),
        validate_hard_constraints=False,
    )

    assert missing.changed is False
    assert missing.accepted == ()
    assert missing.rejected[0]["rejected_reason"] == (
        "charge_anchor_task_required"
    )

    anchored = OptimizationActionExecutor().apply(
        _plan(),
        [
            {
                "agent": "ChargingResourceAgent",
                "action_type": "INSERT_CHARGE",
                "target_plan_id": "p1",
                "task_id": "t2",
                "robot_id": "r1",
                "charging_position": {"x": 0, "y": 1},
                "target_battery": 95,
                "reason": "Restore reserve before the exact task.",
            }
        ],
        _context(),
        validate_hard_constraints=False,
    )
    schedule = next(
        item for item in anchored.plan.robot_schedules if item.robot_id == "r1"
    )

    assert anchored.changed is True
    assert schedule.charging_actions[0].anchor_task_id == "t2"


def test_overlapping_reassign_and_swap_fail_closed_in_both_input_orders() -> None:
    reassign = {
        "agent": "RobotResourceAgent",
        "action_type": "REASSIGN_TASK",
        "target_plan_id": "p1",
        "task_id": "t1",
        "from_robot_id": "r1",
        "to_robot_id": "r2",
        "reason": "Balance the robot queues.",
    }
    swap = {
        "agent": "OrderPriorityAgent",
        "action_type": "SWAP_TASK_ORDER",
        "target_plan_id": "p1",
        "task_id": "t1",
        "other_task_id": "t2",
        "robot_id": "r1",
        "reason": "Advance the tighter deadline.",
    }

    forward = OptimizationActionExecutor().apply(
        _plan(), [reassign, swap], _context(), validate_hard_constraints=False
    )
    reverse = OptimizationActionExecutor().apply(
        _plan(), [swap, reassign], _context(), validate_hard_constraints=False
    )

    assert forward.accepted == reverse.accepted == ()
    assert forward.changed is reverse.changed is False
    assert forward.before_fingerprint == forward.after_fingerprint
    assert reverse.before_fingerprint == reverse.after_fingerprint
    assert forward.after_fingerprint == reverse.after_fingerprint
    assert {
        item["action_type"] for item in forward.rejected
    } == {"REASSIGN_TASK", "SWAP_TASK_ORDER"}
    assert {
        item["rejected_reason"] for item in forward.rejected
    } == {"overlapping_task_mutation_conflict"}
    assert {
        item["rejected_reason"] for item in reverse.rejected
    } == {"overlapping_task_mutation_conflict"}
    assert forward.plan.model_dump(mode="json") == reverse.plan.model_dump(mode="json")


def test_public_transaction_fingerprint_tracks_schedule_not_only_assignment() -> None:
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
            }
        ],
        _context(),
        validate_hard_constraints=False,
    )

    assert result.changed is True
    assert result.before_fingerprint != result.after_fingerprint
    assert (
        result.before_assignment_fingerprint
        == result.after_assignment_fingerprint
    )
    payload = result.as_dict()
    assert payload["before_fingerprint"] == result.before_fingerprint
    assert payload["before_assignment_fingerprint"] == (
        result.before_assignment_fingerprint
    )


def test_multiple_charge_actions_are_canonical_across_reverse_input_order() -> None:
    early = {
        "agent": "ChargingResourceAgent",
        "action_type": "INSERT_CHARGE",
        "target_plan_id": "p1",
        "task_id": "t1",
        "robot_id": "r1",
        "charging_position": {"x": 0, "y": 1},
        "target_battery": 90,
        "reason": "Restore reserve before the first task.",
        "evidence": {"proposal_id": "charge_early"},
    }
    late = {
        "agent": "ChargingResourceAgent",
        "action_type": "INSERT_CHARGE",
        "target_plan_id": "p1",
        "task_id": "t2",
        "robot_id": "r1",
        "charging_position": {"x": 0, "y": 1},
        "target_battery": 95,
        "reason": "Restore reserve before the second task.",
        "evidence": {"proposal_id": "charge_late"},
    }

    forward = OptimizationActionExecutor().apply(
        _plan(), [early, late], _context(), validate_hard_constraints=False
    )
    reverse = OptimizationActionExecutor().apply(
        _plan(), [late, early], _context(), validate_hard_constraints=False
    )

    forward_schedule = next(
        item for item in forward.plan.robot_schedules if item.robot_id == "r1"
    )
    reverse_schedule = next(
        item for item in reverse.plan.robot_schedules if item.robot_id == "r1"
    )
    assert [item["evidence"]["proposal_id"] for item in forward.accepted] == [
        "charge_early",
        "charge_late",
    ]
    assert [item["evidence"]["proposal_id"] for item in reverse.accepted] == [
        "charge_early",
        "charge_late",
    ]
    assert (
        [item.model_dump(mode="json") for item in forward_schedule.charging_actions]
        == [item.model_dump(mode="json") for item in reverse_schedule.charging_actions]
    )
    assert forward.after_fingerprint == reverse.after_fingerprint


def test_distinct_task_anchors_do_not_conflict_at_same_provisional_time() -> None:
    plan = _plan()
    for assignment in plan.assignments:
        assignment.planned_start_time = 10
    actions = [
        {
            "agent": "ChargingResourceAgent",
            "action_type": "INSERT_CHARGE",
            "target_plan_id": "p1",
            "task_id": task_id,
            "robot_id": "r1",
            "charging_position": {"x": 0, "y": 1},
            "target_battery": target,
            "reason": f"Restore reserve before {task_id}.",
            "evidence": {"proposal_id": f"charge_{task_id}"},
        }
        for task_id, target in (("t1", 90), ("t2", 95))
    ]

    result = OptimizationActionExecutor().apply(
        plan,
        actions,
        _context(),
        validate_hard_constraints=False,
    )

    assert len(result.accepted) == 2
    assert result.rejected == ()
    schedule = next(
        item for item in result.plan.robot_schedules if item.robot_id == "r1"
    )
    assert {action.anchor_task_id for action in schedule.charging_actions} == {
        "t1",
        "t2",
    }


def test_same_robot_same_charge_anchor_conflict_fails_closed_both_orders() -> None:
    first = {
        "agent": "ChargingResourceAgent",
        "action_type": "INSERT_CHARGE",
        "target_plan_id": "p1",
        "task_id": "t1",
        "robot_id": "r1",
        "charging_position": {"x": 0, "y": 1},
        "target_battery": 90,
        "reason": "First incompatible proposal.",
        "evidence": {"proposal_id": "charge_a"},
    }
    second = {
        **first,
        "target_battery": 95,
        "reason": "Second incompatible proposal.",
        "evidence": {"proposal_id": "charge_b"},
    }

    forward = OptimizationActionExecutor().apply(
        _plan(), [first, second], _context(), validate_hard_constraints=False
    )
    reverse = OptimizationActionExecutor().apply(
        _plan(), [second, first], _context(), validate_hard_constraints=False
    )

    assert forward.accepted == reverse.accepted == ()
    assert forward.changed is reverse.changed is False
    assert forward.after_fingerprint == reverse.after_fingerprint
    assert {
        item["rejected_reason"] for item in [*forward.rejected, *reverse.rejected]
    } == {"conflicting_charge_anchor_actions"}


def test_conflicting_mapf_priorities_fail_closed_both_orders() -> None:
    low = {
        "agent": "TrafficSafetyAgent",
        "action_type": "SET_MAPF_PRIORITY",
        "target_plan_id": "p1",
        "robot_id": "r1",
        "priority": 10,
        "reason": "Lower priority proposal.",
        "evidence": {"proposal_id": "priority_low"},
    }
    high = {
        **low,
        "priority": 20,
        "reason": "Higher priority proposal.",
        "evidence": {"proposal_id": "priority_high"},
    }

    forward = OptimizationActionExecutor().apply(
        _plan(), [low, high], _context(), validate_hard_constraints=False
    )
    reverse = OptimizationActionExecutor().apply(
        _plan(), [high, low], _context(), validate_hard_constraints=False
    )

    assert forward.accepted == reverse.accepted == ()
    assert forward.plan.metrics.get("mapf_priority_overrides") is None
    assert reverse.plan.metrics.get("mapf_priority_overrides") is None
    assert forward.after_fingerprint == reverse.after_fingerprint
    assert {
        item["rejected_reason"] for item in [*forward.rejected, *reverse.rejected]
    } == {"conflicting_mapf_priority_actions"}


def test_duplicate_equal_mapf_priority_keeps_stable_proposal() -> None:
    later_id = {
        "agent": "TrafficSafetyAgent",
        "action_type": "SET_MAPF_PRIORITY",
        "target_plan_id": "p1",
        "robot_id": "r1",
        "priority": 20,
        "reason": "Equivalent priority proposal B.",
        "evidence": {"proposal_id": "priority_b"},
    }
    earlier_id = {
        **later_id,
        "reason": "Equivalent priority proposal A.",
        "evidence": {"proposal_id": "priority_a"},
    }

    result = OptimizationActionExecutor().apply(
        _plan(),
        [later_id, earlier_id],
        _context(),
        validate_hard_constraints=False,
    )
    reverse = OptimizationActionExecutor().apply(
        _plan(),
        [earlier_id, later_id],
        _context(),
        validate_hard_constraints=False,
    )

    for observed in (result, reverse):
        assert len(observed.accepted) == 1
        assert observed.accepted[0]["evidence"]["proposal_id"] == "priority_a"
        assert observed.plan.metrics["mapf_priority_overrides"] == {"r1": 20}
        assert len(observed.rejected) == 1
        assert observed.rejected[0]["rejected_reason"] == (
            "duplicate_mapf_priority_action"
        )
    assert result.after_fingerprint == reverse.after_fingerprint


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


def test_strict_charge_contract_persists_physical_charger_id() -> None:
    result = OptimizationActionExecutor().apply(
        _plan(),
        [
            {
                "agent": "ChargingResourceAgent",
                "action_type": "INSERT_CHARGE",
                "target_plan_id": "p1",
                "task_id": "t1",
                "robot_id": "r1",
                "charger_id": "charger-near",
                "charging_position": {"x": 0, "y": 1},
                "target_battery": 95,
                "reason": "Use the nearest registered reachable charger.",
            }
        ],
        _strict_charging_context(),
        validate_hard_constraints=False,
    )

    assert len(result.accepted) == 1
    assert result.accepted[0]["validation_reason"] == (
        "validated_registered_reachable_charger"
    )
    action = result.plan.robot_schedules[0].charging_actions[0]
    assert action.charger_id == "charger-near"
    assert action.anchor_task_id == "t1"
    assert action.planned_end_time - action.planned_start_time == 8
    assert result.accepted[0]["charging_physics_policy"] == (
        "physical_charger_rate_decimal_v1"
    )
    assert result.accepted[0]["charging_rate"] == 2.0
    assert result.accepted[0]["charging_rate_source"] == (
        "registered_physical_charger"
    )
    assert result.accepted[0]["required_charging_steps"] == 8
    assert result.accepted[0]["charging_duration_stage"] == (
        "pre_mapf_schedule_estimate"
    )
    assert result.accepted[0]["final_duration_authority"] == (
        "mapf_post_approach_battery_recalculation"
    )


def test_insert_charge_rejects_zero_physical_gain() -> None:
    result = OptimizationActionExecutor().apply(
        _plan(),
        [
            {
                "agent": "ChargingResourceAgent",
                "action_type": "INSERT_CHARGE",
                "target_plan_id": "p1",
                "task_id": "t1",
                "robot_id": "r1",
                "charger_id": "charger-near",
                "charging_position": {"x": 0, "y": 1},
                "target_battery": 80,
                "reason": "A no-op must not reserve a charger.",
            }
        ],
        _strict_charging_context(),
        validate_hard_constraints=False,
    )

    assert result.accepted == ()
    assert result.changed is False
    assert result.rejected[0]["rejected_reason"] == (
        "charging_target_not_above_current_battery"
    )


def test_explicit_empty_charger_registry_fails_closed() -> None:
    context = _context()
    context["chargers"] = []
    result = OptimizationActionExecutor().apply(
        _plan(),
        [
            {
                "agent": "ChargingResourceAgent",
                "action_type": "INSERT_CHARGE",
                "target_plan_id": "p1",
                "task_id": "t1",
                "robot_id": "r1",
                "charger_id": "phantom",
                "charging_position": {"x": 0, "y": 1},
                "target_battery": 95,
                "reason": "This resource does not exist.",
            }
        ],
        context,
        validate_hard_constraints=False,
    )

    assert result.accepted == ()
    assert result.rejected[0]["rejected_reason"] == (
        "charging_resource_registry_empty"
    )


def test_nearest_charger_uses_anchor_predecessor_not_initial_robot() -> None:
    context = _context()
    context["warehouse_map"].charging_zones = [
        Position(x=0, y=1),
        Position(x=4, y=0),
    ]
    context["chargers"] = [
        Charger(
            charger_id="near-initial",
            position=Position(x=0, y=1),
        ),
        Charger(
            charger_id="near-anchor",
            position=Position(x=4, y=0),
        ),
    ]
    result = OptimizationActionExecutor().apply(
        _plan(),
        [
            {
                "agent": "ChargingResourceAgent",
                "action_type": "INSERT_CHARGE",
                "target_plan_id": "p1",
                "task_id": "t2",
                "robot_id": "r1",
                "charger_id": "near-anchor",
                "charging_position": {"x": 4, "y": 0},
                "target_battery": 95,
                "reason": "Task t1 ends at (2,0), so this is nearest.",
            }
        ],
        context,
        validate_hard_constraints=False,
    )

    assert len(result.accepted) == 1
    assert result.plan.robot_schedules[0].charging_actions[0].charger_id == (
        "near-anchor"
    )


def test_registered_but_unreachable_charger_is_rejected_before_mapf() -> None:
    context = _context()
    context["warehouse_map"] = WarehouseMap(
        width=5,
        height=3,
        obstacles=[Position(x=1, y=y) for y in range(3)],
        narrow_aisles=[],
        workstations=[],
        delivery_points=[Position(x=2, y=0)],
        charging_zones=[Position(x=2, y=0)],
        congestion_zones=[],
    )
    context["chargers"] = [
        Charger(
            charger_id="isolated",
            position=Position(x=2, y=0),
        )
    ]
    result = OptimizationActionExecutor().apply(
        _plan(),
        [
            {
                "agent": "ChargingResourceAgent",
                "action_type": "INSERT_CHARGE",
                "target_plan_id": "p1",
                "task_id": "t1",
                "robot_id": "r1",
                "charger_id": "isolated",
                "charging_position": {"x": 2, "y": 0},
                "target_battery": 95,
                "reason": "The wall makes this charger unreachable.",
            }
        ],
        context,
        validate_hard_constraints=False,
    )

    assert result.accepted == ()
    assert result.rejected[0]["rejected_reason"] == (
        "no_reachable_available_charger"
    )
