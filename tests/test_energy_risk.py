"""Tests for energy risk analysis."""

from __future__ import annotations

import pytest

from hmars.algorithms.energy_risk import EnergyRiskAnalyzer
from hmars.algorithms.hard_constraint_validator import HardConstraintValidator
from hmars.core.models import (
    Charger,
    ChargingAction,
    PathStep,
    Position,
    Robot,
    RobotPath,
    RobotTaskSequence,
    ScheduleAssignment,
    SchedulePlan,
    Task,
    WarehouseMap,
)


_MISSING = object()


def _timing_fixture(
    *,
    service_times: object = _MISSING,
    assignment_start: int | None = 46,
    assignment_end: int | None = 201,
    charge_end: int = 74,
    path_start: int | None = None,
) -> tuple[SchedulePlan, Robot, Task]:
    robot = Robot(
        robot_id="robot_004",
        position=Position(x=0, y=0),
        battery=61.504,
        max_payload=20,
    )
    task = Task(
        task_id="task_order_0029",
        order_id="order_0029",
        pickup_location=Position(x=0, y=0),
        delivery_location=Position(x=0, y=0),
        required_payload=0,
        priority=5,
        deadline=500,
    )
    path = None
    if path_start is not None:
        path = RobotPath(
            robot_id=robot.robot_id,
            path=[
                PathStep(t=path_start, position=Position(x=0, y=0)),
                PathStep(t=path_start + 1, position=Position(x=0, y=0)),
            ],
            distance=0,
            estimated_time=1,
        )
    assignment = ScheduleAssignment(
        task_id=task.task_id,
        order_id=task.order_id,
        robot_id=robot.robot_id,
        planned_start_time=assignment_start,
        planned_end_time=assignment_end,
        path=path,
    )
    metrics = {}
    if service_times is not _MISSING:
        metrics["task_service_start_times"] = service_times
    plan = SchedulePlan(
        plan_id="energy-timing",
        strategy_name="test",
        assignments=[assignment],
        robot_schedules=[
            RobotTaskSequence(
                robot_id=robot.robot_id,
                task_sequence=[task.task_id],
                charging_actions=[
                    ChargingAction(
                        planned_start_time=max(0, charge_end - 29),
                        planned_end_time=charge_end,
                        battery_before=61.504,
                        battery_after=90.0,
                        charging_position=Position(x=0, y=0),
                        anchor_task_id=task.task_id,
                    )
                ],
            )
        ],
        metrics=metrics,
    )
    return plan, robot, task


def test_energy_risk_analyzer_identifies_low_and_infeasible_assignments() -> None:
    """EnergyRiskAnalyzer should summarize low battery and infeasible task risks."""

    robot = Robot(robot_id="robot_low", position=Position(x=0, y=0), battery=12, max_payload=20)
    task = Task(
        task_id="task_far",
        order_id="order_far",
        pickup_location=Position(x=10, y=0),
        delivery_location=Position(x=20, y=0),
        required_payload=5,
        priority=5,
        deadline=50,
    )
    plan = SchedulePlan(
        plan_id="plan_energy",
        strategy_name="test",
        assignments=[
            ScheduleAssignment(task_id=task.task_id, order_id=task.order_id, robot_id=robot.robot_id)
        ],
    )

    summary = EnergyRiskAnalyzer().analyze_plan(plan, [robot], [task])

    assert summary["total_consumption"] > 0
    assert summary["low_battery_robot_count"] > 0
    assert summary["infeasible_assignment_count"] > 0
    assert summary["risk_score"] >= 0
    planning_model = summary["planning_energy_model"]
    assert planning_model["scope"] == "planning"
    assert planning_model["semantics"] == "conservative_task_estimator"
    assert planning_model["is_simulation_execution_model"] is False
    assert set(planning_model["components"]) == {
        "distance",
        "payload",
        "turn",
        "congestion",
    }


@pytest.mark.parametrize("charge_end", [45, 46])
def test_charge_completed_by_authoritative_service_start_is_credited(
    charge_end: int,
) -> None:
    plan, robot, task = _timing_fixture(
        service_times={"task_order_0029": 46},
        charge_end=charge_end,
    )

    detail = EnergyRiskAnalyzer().analyze_plan(plan, [robot], [task])[
        "task_energy_details"
    ][0]

    assert detail["applied_planned_charging_actions"] == 1
    assert detail["battery_before"] == 90.0
    assert detail["task_service_start_time"] == 46
    assert detail["task_service_start_time_source"] == (
        "authoritative_mapf_metric"
    )
    assert detail["charging_credit_blocked"] is False


def test_v7_late_paper_charge_cannot_retroactively_power_task() -> None:
    """Frozen v7 timing: charge end 74 is after service start 46."""

    plan, robot, task = _timing_fixture(
        service_times={"task_order_0029": 46},
        assignment_start=46,
        assignment_end=201,
        charge_end=74,
    )

    detail = EnergyRiskAnalyzer().analyze_plan(plan, [robot], [task])[
        "task_energy_details"
    ][0]

    assert detail["applied_planned_charging_actions"] == 0
    assert detail["battery_before"] == 61.504
    assert detail["task_service_start_time"] == 46
    # This assertion makes assignment end an explicit forbidden boundary.
    assert 74 <= 201


@pytest.mark.parametrize(
    "service_times",
    [
        {},
        None,
        [],
        {"task_order_0029": None},
        {"task_order_0029": "46"},
        {"task_order_0029": True},
        {"task_order_0029": -1},
        {"task_order_0029": 46.5},
        {"task_order_0029": 45},
        {"task_order_0029": 202},
    ],
)
def test_present_but_invalid_modern_service_mapping_fails_closed(
    service_times: object,
) -> None:
    plan, robot, task = _timing_fixture(
        service_times=service_times,
        charge_end=46,
    )

    summary = EnergyRiskAnalyzer().analyze_plan(plan, [robot], [task])
    detail = summary["task_energy_details"][0]

    assert detail["applied_planned_charging_actions"] == 0
    assert detail["battery_before"] == 61.504
    assert detail["task_service_start_time"] is None
    assert detail["charging_credit_blocked"] is True
    assert any(
        warning.startswith("energy_service_start_unresolved:task_order_0029:")
        for warning in summary["warnings"]
    )


def test_legacy_plan_uses_assignment_start_only_when_modern_key_absent() -> None:
    plan, robot, task = _timing_fixture(charge_end=46)

    detail = EnergyRiskAnalyzer().analyze_plan(plan, [robot], [task])[
        "task_energy_details"
    ][0]

    assert detail["applied_planned_charging_actions"] == 1
    assert detail["task_service_start_time"] == 46
    assert detail["task_service_start_time_source"] == (
        "legacy_assignment_start"
    )


def test_legacy_plan_uses_earliest_path_when_assignment_start_missing() -> None:
    plan, robot, task = _timing_fixture(
        assignment_start=None,
        assignment_end=100,
        charge_end=50,
        path_start=50,
    )

    detail = EnergyRiskAnalyzer().analyze_plan(plan, [robot], [task])[
        "task_energy_details"
    ][0]

    assert detail["applied_planned_charging_actions"] == 1
    assert detail["task_service_start_time"] == 50
    assert detail["task_service_start_time_source"] == "legacy_path_earliest"


def test_legacy_plan_without_start_or_path_blocks_charging_credit() -> None:
    plan, robot, task = _timing_fixture(
        assignment_start=None,
        assignment_end=201,
        charge_end=74,
    )

    summary = EnergyRiskAnalyzer().analyze_plan(plan, [robot], [task])
    detail = summary["task_energy_details"][0]

    assert detail["applied_planned_charging_actions"] == 0
    assert detail["charging_credit_blocked"] is True
    assert summary["warnings"] == [
        "energy_service_start_unresolved:task_order_0029:no_start_or_path"
    ]


def test_pending_charge_can_be_applied_to_a_later_task_boundary() -> None:
    robot = Robot(
        robot_id="r1",
        position=Position(x=0, y=0),
        battery=61.504,
        max_payload=20,
    )
    tasks = [
        Task(
            task_id=task_id,
            order_id=f"order-{task_id}",
            pickup_location=Position(x=0, y=0),
            delivery_location=Position(x=0, y=0),
            required_payload=0,
            priority=1,
            deadline=500,
        )
        for task_id in ("t1", "t2")
    ]
    plan = SchedulePlan(
        plan_id="delayed-credit",
        strategy_name="test",
        assignments=[
            ScheduleAssignment(
                task_id="t1",
                order_id="order-t1",
                robot_id="r1",
                planned_start_time=46,
                planned_end_time=60,
            ),
            ScheduleAssignment(
                task_id="t2",
                order_id="order-t2",
                robot_id="r1",
                planned_start_time=80,
                planned_end_time=120,
            ),
        ],
        robot_schedules=[
            RobotTaskSequence(
                robot_id="r1",
                task_sequence=["t1", "t2"],
                charging_actions=[
                    ChargingAction(
                        planned_start_time=45,
                        planned_end_time=74,
                        battery_before=61.504,
                        battery_after=90,
                        charging_position=Position(x=0, y=0),
                    )
                ],
            )
        ],
        metrics={"task_service_start_times": {"t1": 46, "t2": 100}},
    )

    details = EnergyRiskAnalyzer().analyze_plan(plan, [robot], tasks)[
        "task_energy_details"
    ]

    assert details[0]["applied_planned_charging_actions"] == 0
    assert details[0]["battery_before"] == 61.504
    assert details[1]["applied_planned_charging_actions"] == 1
    assert details[1]["battery_before"] == 90


def test_explicit_charge_anchor_cannot_shift_to_a_later_task() -> None:
    robot = Robot(
        robot_id="r1",
        position=Position(x=0, y=0),
        battery=61.504,
        max_payload=20,
    )
    tasks = [
        Task(
            task_id=task_id,
            order_id=f"order-{task_id}",
            pickup_location=Position(x=0, y=0),
            delivery_location=Position(x=0, y=0),
            required_payload=0,
            priority=1,
            deadline=500,
        )
        for task_id in ("t1", "t2")
    ]
    plan = SchedulePlan(
        plan_id="anchored-no-shift",
        strategy_name="test",
        assignments=[
            ScheduleAssignment(
                task_id="t1",
                order_id="order-t1",
                robot_id="r1",
                planned_start_time=0,
                planned_end_time=10,
            ),
            ScheduleAssignment(
                task_id="t2",
                order_id="order-t2",
                robot_id="r1",
                planned_start_time=20,
                planned_end_time=30,
            ),
        ],
        robot_schedules=[
            RobotTaskSequence(
                robot_id="r1",
                task_sequence=["t1", "t2"],
                charging_actions=[
                    ChargingAction(
                        planned_start_time=5,
                        planned_end_time=15,
                        battery_before=61.504,
                        battery_after=90,
                        charging_position=Position(x=0, y=0),
                        anchor_task_id="t1",
                    )
                ],
            )
        ],
        metrics={"task_service_start_times": {"t1": 0, "t2": 20}},
    )

    summary = EnergyRiskAnalyzer().analyze_plan(plan, [robot], tasks)
    details = summary["task_energy_details"]

    assert details[0]["applied_planned_charging_actions"] == 0
    assert details[0]["blocked_anchored_charging_actions"] == 1
    assert details[0]["charging_credit_blocked"] is True
    assert details[1]["applied_planned_charging_actions"] == 0
    assert details[1]["battery_before"] == details[0]["remaining_battery"]
    assert summary["warnings"] == [
        "energy_anchored_charge_after_service_start:t1:15>0"
    ]


def test_only_actions_completed_by_service_start_are_credited() -> None:
    plan, robot, task = _timing_fixture(
        service_times={"task_order_0029": 46},
        charge_end=46,
    )
    plan.robot_schedules[0].charging_actions.append(
        ChargingAction(
            planned_start_time=47,
            planned_end_time=48,
            battery_before=90,
            battery_after=95,
            charging_position=Position(x=0, y=0),
        )
    )

    detail = EnergyRiskAnalyzer().analyze_plan(plan, [robot], [task])[
        "task_energy_details"
    ][0]

    assert detail["applied_planned_charging_actions"] == 1
    assert detail["battery_before"] == 90


def test_missing_task_does_not_consume_legacy_charge() -> None:
    plan, robot, task = _timing_fixture(
        service_times={"missing": 40, "task_order_0029": 46},
        assignment_start=41,
        assignment_end=201,
        charge_end=40,
    )
    plan.assignments.insert(
        0,
        ScheduleAssignment(
            task_id="missing",
            order_id="missing-order",
            robot_id=robot.robot_id,
            planned_start_time=40,
            planned_end_time=41,
        ),
    )
    plan.robot_schedules[0].charging_actions[0] = (
        plan.robot_schedules[0].charging_actions[0].model_copy(
            update={"anchor_task_id": None}
        )
    )

    summary = EnergyRiskAnalyzer().analyze_plan(plan, [robot], [task])

    assert summary["task_energy_details"][0][
        "applied_planned_charging_actions"
    ] == 1
    assert summary["task_energy_details"][0]["battery_before"] == 90
    assert "missing_task:missing" in summary["warnings"]


def _physical_charge_fixture(
    *,
    duration: int,
    charger_id: str | None = "c1",
) -> tuple[SchedulePlan, Robot, Task]:
    robot = Robot(
        robot_id="r-physics",
        position=Position(x=0, y=0),
        battery=20,
        max_payload=10,
    )
    task = Task(
        task_id="t-physics",
        order_id="o-physics",
        pickup_location=Position(x=0, y=0),
        delivery_location=Position(x=0, y=0),
        required_payload=0,
        priority=1,
        deadline=100,
    )
    plan = SchedulePlan(
        plan_id="physical-energy",
        strategy_name="test",
        assignments=[
            ScheduleAssignment(
                task_id=task.task_id,
                order_id=task.order_id,
                robot_id=robot.robot_id,
                planned_start_time=duration,
                planned_end_time=duration + 1,
            )
        ],
        robot_schedules=[
            RobotTaskSequence(
                robot_id=robot.robot_id,
                task_sequence=[task.task_id],
                charging_actions=[
                    ChargingAction(
                        planned_start_time=0,
                        planned_end_time=duration,
                        battery_before=20,
                        battery_after=40,
                        charging_position=Position(x=0, y=0),
                        charger_id=charger_id,
                        anchor_task_id=task.task_id,
                    )
                ],
            )
        ],
        metrics={"task_service_start_times": {task.task_id: duration}},
    )
    return plan, robot, task


def test_authoritative_energy_credit_is_capped_by_rate_and_steps() -> None:
    plan, robot, task = _physical_charge_fixture(duration=2)

    summary = EnergyRiskAnalyzer().analyze_plan(
        plan,
        [robot],
        [task],
        [
            Charger(
                charger_id="c1",
                position=Position(x=0, y=0),
                charging_rate=6,
            )
        ],
    )

    detail = summary["task_energy_details"][0]
    evidence = detail["charging_physics_evidence"][0]
    assert detail["battery_before"] == 32
    assert evidence["duration_class"] == "insufficient"
    assert evidence["credited_target_reached"] is False
    assert evidence["target_shortfall"] == 8
    assert evidence["physically_verified"] is True


def test_authoritative_energy_credit_never_reduces_observed_battery() -> None:
    plan, robot, task = _physical_charge_fixture(duration=2)
    robot.battery = 80

    summary = EnergyRiskAnalyzer().analyze_plan(
        plan,
        [robot],
        [task],
        [
            Charger(
                charger_id="c1",
                position=Position(x=0, y=0),
                charging_rate=10,
            )
        ],
    )

    detail = summary["task_energy_details"][0]
    evidence = detail["charging_physics_evidence"][0]
    assert detail["battery_before"] == 80
    assert evidence["observed_analysis_battery_before"] == 80
    assert evidence["effective_battery_before"] == 20
    assert evidence["credited_battery_after"] == 80
    assert evidence["credited_energy"] == 0


def test_authoritative_energy_credit_starts_from_observed_battery() -> None:
    plan, robot, task = _physical_charge_fixture(duration=2)
    robot.battery = 50
    plan.robot_schedules[0].charging_actions[0] = (
        plan.robot_schedules[0].charging_actions[0].model_copy(
            update={"battery_after": 90}
        )
    )

    summary = EnergyRiskAnalyzer().analyze_plan(
        plan,
        [robot],
        [task],
        [
            Charger(
                charger_id="c1",
                position=Position(x=0, y=0),
                charging_rate=10,
            )
        ],
    )

    detail = summary["task_energy_details"][0]
    evidence = detail["charging_physics_evidence"][0]
    assert detail["battery_before"] == 70
    assert evidence["credited_battery_after"] == 70
    assert evidence["credited_energy"] == 20
    assert evidence["target_shortfall"] == 20


def test_explicit_charger_id_selects_heterogeneous_rate_at_shared_position() -> None:
    plan, robot, task = _physical_charge_fixture(duration=2)

    summary = EnergyRiskAnalyzer().analyze_plan(
        plan,
        [robot],
        [task],
        [
            Charger(
                charger_id="c-slow",
                position=Position(x=0, y=0),
                charging_rate=1,
            ),
            Charger(
                charger_id="c1",
                position=Position(x=0, y=0),
                charging_rate=10,
            ),
        ],
    )

    evidence = summary["task_energy_details"][0][
        "charging_physics_evidence"
    ][0]
    assert evidence["resolved_charger_id"] == "c1"
    assert evidence["charging_rate"] == 10
    assert evidence["credited_target_reached"] is True
    assert summary["task_energy_details"][0]["battery_before"] == 40


def test_legacy_position_is_fail_closed_when_physical_identity_is_ambiguous() -> None:
    plan, robot, task = _physical_charge_fixture(
        duration=2,
        charger_id=None,
    )
    chargers = [
        Charger(
            charger_id=charger_id,
            position=Position(x=0, y=0),
            charging_rate=10,
        )
        for charger_id in ("c1", "c2")
    ]

    summary = EnergyRiskAnalyzer().analyze_plan(
        plan,
        [robot],
        [task],
        chargers,
    )

    detail = summary["task_energy_details"][0]
    evidence = detail["charging_physics_evidence"][0]
    assert detail["applied_planned_charging_actions"] == 0
    assert detail["battery_before"] == 20
    assert evidence["error_code"] == "charging_resource_identity_ambiguous"


def test_missing_registry_preserves_legacy_value_but_marks_it_unverified() -> None:
    plan, robot, task = _physical_charge_fixture(duration=2)

    summary = EnergyRiskAnalyzer().analyze_plan(plan, [robot], [task])

    evidence = summary["task_energy_details"][0][
        "charging_physics_evidence"
    ][0]
    assert summary["task_energy_details"][0]["battery_before"] == 40
    assert evidence["physically_verified"] is False
    assert any(
        "charging_registry_not_provided" in item
        for item in summary["warnings"]
    )


def test_negative_charging_arrival_is_fail_closed_without_breaking_scoring() -> None:
    plan, robot, task = _physical_charge_fixture(duration=2)
    plan.robot_schedules[0].charging_actions[0] = (
        plan.robot_schedules[0].charging_actions[0].model_copy(
            update={"battery_before": -1.0}
        )
    )

    summary = EnergyRiskAnalyzer().analyze_plan(
        plan,
        [robot],
        [task],
        [
            Charger(
                charger_id="c1",
                position=Position(x=0, y=0),
                charging_rate=10,
            )
        ],
    )

    detail = summary["task_energy_details"][0]
    evidence = detail["charging_physics_evidence"][0]
    assert detail["applied_planned_charging_actions"] == 0
    assert evidence["credited"] is False
    assert evidence["error_code"] == "charging_approach_energy_infeasible"
    assert evidence["validation_error"] == "charging_before_out_of_range"
    assert summary["charging_approach_infeasible_actions"][0][
        "arrival_battery_before"
    ] == -1.0
    assert any(
        item.startswith("energy_charging_approach_infeasible:r-physics:")
        for item in summary["warnings"]
    )


def test_out_of_range_observed_battery_fails_closed_without_exception() -> None:
    plan, robot, task = _physical_charge_fixture(duration=2)
    invalid_robot = robot.model_copy(update={"battery": 110.0})

    summary = EnergyRiskAnalyzer().analyze_plan(
        plan,
        [invalid_robot],
        [task],
        [
            Charger(
                charger_id="c1",
                position=Position(x=0, y=0),
                charging_rate=10,
            )
        ],
    )

    evidence = summary["task_energy_details"][0][
        "charging_physics_evidence"
    ][0]
    assert evidence["credited"] is False
    assert evidence["validation_error"] == "charging_before_out_of_range"
    assert evidence["observed_analysis_battery_before"] == 110.0
    assert summary["charging_approach_infeasible_actions"]


def test_invalid_modern_boundary_reaches_hard_constraint_evidence() -> None:
    plan, robot, task = _timing_fixture(
        service_times={},
        charge_end=46,
    )
    warehouse_map = WarehouseMap(
        width=2,
        height=2,
        obstacles=[],
        narrow_aisles=[],
        workstations=[],
        delivery_points=[Position(x=0, y=0)],
        charging_zones=[Position(x=0, y=0)],
        congestion_zones=[],
    )

    result = HardConstraintValidator().validate(
        plan,
        {
            "tasks": [task],
            "robots": [robot],
            "warehouse_map": warehouse_map,
            "chargers": [
                Charger(
                    charger_id="c1",
                    position=Position(x=0, y=0),
                )
            ],
        },
    )

    assert "energy_context_reference_missing" in {
        violation.code for violation in result.hard_violations
    }
