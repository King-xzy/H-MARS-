"""Tests for independently recomputed hard feasibility."""

import pytest

from hmars.algorithms.game_scoring import GameScoring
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


def _charging_contract_plan(
    actions: list[ChargingAction],
) -> SchedulePlan:
    return SchedulePlan(
        plan_id="charging-contract",
        strategy_name="test",
        assignments=[],
        robot_schedules=[
            RobotTaskSequence(robot_id="robot-1", charging_actions=actions)
        ],
    )


def _charge(
    *,
    start: int = 0,
    end: int = 2,
    before: float = 20,
    after: float = 40,
    charger_id: str | None = "charger-1",
) -> ChargingAction:
    return ChargingAction(
        planned_start_time=start,
        planned_end_time=end,
        battery_before=before,
        battery_after=after,
        charging_position=Position(x=0, y=0),
        charger_id=charger_id,
    )


def _charging_contract_codes(
    actions: list[ChargingAction],
    chargers: list[Charger],
) -> tuple[set[str], list[dict]]:
    violations = []
    evidence = HardConstraintValidator._validate_charging_contracts(
        _charging_contract_plan(actions),
        chargers,
        violations,
    )
    return {item.code for item in violations}, evidence


def test_physical_charging_duration_exact_and_conservative_are_feasible() -> None:
    charger = Charger(
        charger_id="charger-1",
        position=Position(x=0, y=0),
        charging_rate=10,
    )

    exact_codes, exact_evidence = _charging_contract_codes(
        [_charge(end=2)],
        [charger],
    )
    slack_codes, slack_evidence = _charging_contract_codes(
        [_charge(end=3)],
        [charger],
    )

    assert exact_codes <= {"charging_path_not_preserved"}
    assert slack_codes <= {"charging_path_not_preserved"}
    assert exact_evidence[0]["duration_class"] == "exact"
    assert exact_evidence[0]["slack_steps"] == 0
    assert slack_evidence[0]["duration_class"] == "conservative_slack"
    assert slack_evidence[0]["slack_steps"] == 1


def test_physical_charging_rejects_underduration_and_zero_gain() -> None:
    charger = Charger(
        charger_id="charger-1",
        position=Position(x=0, y=0),
        charging_rate=6,
    )

    under_codes, _ = _charging_contract_codes(
        [_charge(end=2)],
        [charger],
    )
    zero_codes, _ = _charging_contract_codes(
        [_charge(end=1, after=20)],
        [charger],
    )

    assert "charging_duration_insufficient" in under_codes
    assert "charging_zero_gain" in zero_codes


def test_physical_charging_rejects_same_robot_action_overlap() -> None:
    charger = Charger(
        charger_id="charger-1",
        position=Position(x=0, y=0),
        charging_rate=10,
    )

    codes, _ = _charging_contract_codes(
        [
            _charge(start=0, end=2),
            _charge(start=1, end=3),
        ],
        [charger],
    )

    assert "charging_action_overlap" in codes


def test_legacy_shared_position_is_ambiguous_but_explicit_id_is_exact() -> None:
    chargers = [
        Charger(
            charger_id="charger-slow",
            position=Position(x=0, y=0),
            charging_rate=1,
        ),
        Charger(
            charger_id="charger-fast",
            position=Position(x=0, y=0),
            charging_rate=10,
        ),
    ]

    legacy_codes, _ = _charging_contract_codes(
        [_charge(charger_id=None)],
        chargers,
    )
    explicit_codes, explicit_evidence = _charging_contract_codes(
        [_charge(charger_id="charger-fast")],
        chargers,
    )

    assert "charging_resource_identity_ambiguous" in legacy_codes
    assert "charging_resource_identity_ambiguous" not in explicit_codes
    assert explicit_evidence[0]["resolved_charger_id"] == "charger-fast"
    assert explicit_evidence[0]["charging_rate"] == 10


def test_physical_charger_id_capacity_is_independent_from_shared_cell() -> None:
    warehouse_map = WarehouseMap(
        width=3,
        height=3,
        obstacles=[],
        narrow_aisles=[],
        workstations=[],
        delivery_points=[],
        charging_zones=[Position(x=0, y=0)],
        congestion_zones=[],
    )
    chargers = [
        Charger(
            charger_id="c1",
            position=Position(x=0, y=0),
            charging_rate=10,
        ),
        Charger(
            charger_id="c2",
            position=Position(x=0, y=0),
            charging_rate=10,
        ),
    ]

    def codes(second_charger_id: str) -> set[str]:
        plan = SchedulePlan(
            plan_id="charger-capacity",
            strategy_name="test",
            assignments=[],
            robot_schedules=[
                RobotTaskSequence(
                    robot_id="r1",
                    charging_actions=[_charge(charger_id="c1")],
                ),
                RobotTaskSequence(
                    robot_id="r2",
                    charging_actions=[
                        _charge(charger_id=second_charger_id)
                    ],
                ),
            ],
        )
        violations = []
        HardConstraintValidator._validate_charging_contracts(
            plan,
            chargers,
            violations,
            warehouse_map,
        )
        return {item.code for item in violations}

    assert "charging_resource_id_capacity_conflict" not in codes("c2")
    assert "charging_resource_id_capacity_conflict" in codes("c1")


def test_hard_charging_contract_rejects_charger_outside_map_zone() -> None:
    warehouse_map = WarehouseMap(
        width=3,
        height=3,
        obstacles=[],
        narrow_aisles=[],
        workstations=[],
        delivery_points=[],
        charging_zones=[Position(x=1, y=1)],
        congestion_zones=[],
    )
    violations = []
    HardConstraintValidator._validate_charging_contracts(
        _charging_contract_plan([_charge()]),
        [
            Charger(
                charger_id="charger-1",
                position=Position(x=0, y=0),
                charging_rate=10,
            )
        ],
        violations,
        warehouse_map,
    )

    assert "charging_resource_not_registered_on_map" in {
        item.code for item in violations
    }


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


def test_hard_validator_applies_yaml_energy_parameter_names() -> None:
    task = _task("task-1")
    robot = _robot("robot-1")
    plan = SchedulePlan(
        plan_id="configured-energy-model",
        strategy_name="test",
        assignments=[_assignment(task.task_id, robot.robot_id)],
    )
    context = _context(tasks=[task], robots=[robot])
    context["energy_parameters"] = {
        "base_consumption_rate": 50.0,
        "payload_consumption_rate": 0.0,
        "turn_consumption_rate": 0.0,
        "congestion_consumption_rate": 0.0,
        "reserve_battery": 10.0,
    }

    result = HardConstraintValidator().validate(plan, context)
    energy = next(
        item
        for item in result.hard_violations
        if item.code == "energy_infeasible"
    )

    assert result.feasible is False
    assert energy.evidence["planning_energy_model"]["parameters"][
        "base_consumption_rate"
    ] == 50.0


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("base_consumption_rate", -1.0),
        ("base_consumption_rate", float("nan")),
        ("payload_consumption_rate", True),
        ("safe_battery_threshold", float("inf")),
    ],
)
def test_hard_validator_fails_closed_on_invalid_energy_parameters(
    parameter: str,
    value: object,
) -> None:
    task = _task("task-invalid-energy")
    robot = _robot("robot-invalid-energy")
    plan = SchedulePlan(
        plan_id="invalid-energy-parameters",
        strategy_name="test",
        assignments=[_assignment(task.task_id, robot.robot_id)],
    )
    context = _context(tasks=[task], robots=[robot])
    context["energy_parameters"] = {parameter: value}

    result = HardConstraintValidator().validate(plan, context)

    invalid = [
        item
        for item in result.hard_violations
        if item.code == "energy_parameter_invalid"
    ]
    assert result.feasible is False
    assert len(invalid) == 1
    assert parameter.replace("_consumption", "")[:4] in invalid[0].evidence[
        "reason"
    ]


@pytest.mark.parametrize("container", ["broken", [], None])
def test_hard_validator_rejects_non_mapping_energy_parameter_container(
    container: object,
) -> None:
    task = _task("task-invalid-energy-container")
    robot = _robot("robot-invalid-energy-container")
    plan = SchedulePlan(
        plan_id="invalid-energy-parameter-container",
        strategy_name="test",
        assignments=[_assignment(task.task_id, robot.robot_id)],
    )
    context = _context(tasks=[task], robots=[robot])
    context["energy_parameters"] = container

    result = HardConstraintValidator().validate(plan, context)

    invalid = [
        item
        for item in result.hard_violations
        if item.code == "energy_parameter_invalid"
    ]
    assert result.feasible is False
    assert len(invalid) == 1
    assert "must be a mapping" in invalid[0].evidence["reason"]


def test_hard_validator_rejects_duplicate_robot_task_sequences() -> None:
    task = _task("task-1")
    robot = _robot("robot-1")
    plan = SchedulePlan(
        plan_id="duplicate-schedule",
        strategy_name="test",
        assignments=[_assignment(task.task_id, robot.robot_id)],
        robot_schedules=[
            RobotTaskSequence(robot_id=robot.robot_id),
            RobotTaskSequence(robot_id=robot.robot_id),
        ],
    )

    result = HardConstraintValidator().validate(
        plan,
        _context(tasks=[task], robots=[robot]),
    )

    assert "duplicate_robot_schedule" in {
        item.code for item in result.hard_violations
    }


def test_hard_validator_rejects_duplicate_context_robot_ids() -> None:
    task = _task("task-1")
    robot = _robot("robot-1")
    plan = SchedulePlan(
        plan_id="duplicate-context-robot",
        strategy_name="test",
        assignments=[_assignment(task.task_id, robot.robot_id)],
    )

    result = HardConstraintValidator().validate(
        plan,
        _context(
            tasks=[task],
            robots=[robot, robot.model_copy(deep=True)],
        ),
    )

    assert "duplicate_context_robot" in {
        item.code for item in result.hard_violations
    }


def test_hard_validator_checks_unassigned_initial_battery_states() -> None:
    task = _task("task-1")
    assigned = _robot("assigned")
    invalid = [
        _robot("negative").model_copy(update={"battery": -1.0}),
        _robot("over-capacity").model_copy(update={"battery": 101.0}),
        _robot("nan").model_copy(update={"battery": float("nan")}),
        _robot("infinite").model_copy(update={"battery": float("inf")}),
    ]
    plan = SchedulePlan(
        plan_id="invalid-unassigned-battery",
        strategy_name="test",
        assignments=[_assignment(task.task_id, assigned.robot_id)],
    )

    result = HardConstraintValidator().validate(
        plan,
        _context(tasks=[task], robots=[assigned, *invalid]),
    )
    battery_violations = [
        item
        for item in result.hard_violations
        if item.code == "robot_battery_state_invalid"
    ]

    assert {item.robot_ids[0] for item in battery_violations} == {
        "negative",
        "over-capacity",
        "nan",
        "infinite",
    }
    assert all(
        item.evidence["observed_battery_repr"]
        for item in battery_violations
    )


def test_hard_validator_rejects_observed_charging_target_shortfall() -> None:
    task = _task("task-1")
    robot = _robot("robot-1", battery=10)
    path = RobotPath(
        robot_id=robot.robot_id,
        path=[
            PathStep(t=0, position=Position(x=0, y=0)),
            PathStep(t=1, position=Position(x=0, y=0)),
            PathStep(t=2, position=Position(x=0, y=0)),
            PathStep(t=3, position=Position(x=1, y=0)),
            PathStep(t=4, position=Position(x=2, y=0)),
        ],
        distance=2,
        estimated_time=4,
    )
    assignment = ScheduleAssignment(
        task_id=task.task_id,
        order_id=task.order_id,
        robot_id=robot.robot_id,
        planned_start_time=0,
        planned_end_time=4,
        path=path,
    )
    plan = SchedulePlan(
        plan_id="observed-charge-shortfall",
        strategy_name="test",
        assignments=[assignment],
        robot_schedules=[
            RobotTaskSequence(
                robot_id=robot.robot_id,
                task_sequence=[task.task_id],
                charging_actions=[_charge(before=20, after=40)],
            )
        ],
        metrics={"task_service_start_times": {task.task_id: 2}},
    )
    context = _context(tasks=[task], robots=[robot])
    context["warehouse_map"] = WarehouseMap(
        width=10,
        height=10,
        obstacles=[],
        narrow_aisles=[],
        workstations=[],
        delivery_points=[],
        charging_zones=[Position(x=0, y=0)],
        congestion_zones=[],
    )
    context["chargers"] = [
        Charger(
            charger_id="charger-1",
            position=Position(x=0, y=0),
            charging_rate=10,
        )
    ]

    result = HardConstraintValidator().validate(plan, context)

    assert "charging_energy_target_shortfall" in {
        item.code for item in result.hard_violations
    }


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
