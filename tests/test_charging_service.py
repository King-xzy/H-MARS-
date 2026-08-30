"""Tests for charging service."""

import json

import pytest

from hmars.agents.candidate_evaluation import (
    default_guidance,
    evaluate_candidate_plans,
)
from hmars.algorithms.charging_service import (
    ChargingAnalysisConfig,
    ChargingService,
    _select_energy_action_candidate,
    save_charging_analysis_result,
)
from hmars.algorithms.path_planning_service import PathPlanningService
from hmars.algorithms.task_allocator import TaskAllocator
from hmars.core.models import (
    Charger,
    ChargingAction,
    GlobalSchedulePlan,
    PathStep,
    Position,
    Robot,
    RobotPath,
    RobotTaskSequence,
    ScheduleAssignment,
    Task,
    WarehouseMap,
    WarehouseState,
)
from hmars.data.repository import WarehouseRepository
from hmars.mcp_tools.charging_scheduler_tool import ChargingSchedulerTool
from hmars.wes.wave_service import WESService


def test_charging_service_updates_plan_and_saves_json(tmp_path) -> None:
    """ChargingService should write energy metrics and save structured JSON."""

    state = WarehouseRepository("data/sample").load_state()
    wes_result = WESService(current_time=0).run(state)
    plan = TaskAllocator().allocate_wave(wes_result["waves"][0], state.robots, state.warehouse_map)[0]
    path_plan = PathPlanningService().plan_paths(plan, state.robots, wes_result["tasks"], state.warehouse_map)
    charging_plan = ChargingService().analyze_plan(path_plan, state, wes_result["tasks"])
    summary = ChargingService().summarize_charging_plans([charging_plan])
    output_path = save_charging_analysis_result(
        {"analyzed_plans": [charging_plan], "charging_summary": summary},
        output_dir=str(tmp_path),
    )
    with open(output_path, "r", encoding="utf-8") as file:
        saved = json.load(file)

    assert "energy_risk_score" in charging_plan.metrics
    assert "charging_decision_count" in charging_plan.metrics
    assert charging_plan.metrics["charging_physics_policy"] == (
        "physical_charger_rate_decimal_v1"
    )
    assert "Energy analysis" in charging_plan.explanation
    assert saved["charging_summary"]["plan_count"] == 1


def test_charging_analysis_config_preserves_legacy_positional_contract() -> None:
    """The original seven positional arguments must keep their meanings."""

    config = ChargingAnalysisConfig(30, 45, 15, 10, False, 55, 6)

    assert config.low_battery_threshold == 30
    assert config.safe_battery_threshold == 45
    assert config.critical_battery_threshold == 15
    assert config.reserve_battery == 10
    assert config.enable_opportunity_charging is False
    assert config.opportunity_threshold == 55
    assert config.near_charger_distance == 6
    assert config.base_consumption_rate == 0.35
    assert config.payload_consumption_rate == 0.03
    assert config.turn_consumption_rate == 0.05
    assert config.congestion_consumption_rate == 0.10


@pytest.mark.parametrize(
    ("overrides", "expected_name"),
    [
        ({"base_consumption_rate": True}, "base_consumption_rate"),
        ({"payload_consumption_rate": "0.03"}, "payload_consumption_rate"),
        ({"turn_consumption_rate": float("nan")}, "turn_consumption_rate"),
        ({"congestion_consumption_rate": float("inf")}, "congestion_consumption_rate"),
        ({"base_consumption_rate": 0}, "base_consumption_rate"),
        ({"payload_consumption_rate": -0.01}, "payload_consumption_rate"),
        ({"turn_consumption_rate": -0.01}, "turn_consumption_rate"),
        ({"congestion_consumption_rate": -0.01}, "congestion_consumption_rate"),
        ({"low_battery_threshold": float("nan")}, "low_battery_threshold"),
        ({"safe_battery_threshold": 101}, "safe_battery_threshold"),
        ({"critical_battery_threshold": -1}, "critical_battery_threshold"),
        ({"reserve_battery": True}, "reserve_battery"),
        ({"opportunity_threshold": 101}, "opportunity_threshold"),
        ({"near_charger_distance": -1}, "near_charger_distance"),
        ({"near_charger_distance": 1.5}, "near_charger_distance"),
    ],
)
def test_charging_analysis_config_rejects_invalid_values(
    overrides: dict,
    expected_name: str,
) -> None:
    with pytest.raises(ValueError, match=expected_name):
        ChargingAnalysisConfig(**overrides)


@pytest.mark.parametrize(
    "overrides",
    [
        {"critical_battery_threshold": 31},
        {"low_battery_threshold": 46},
    ],
)
def test_charging_analysis_config_rejects_inverted_thresholds(
    overrides: dict,
) -> None:
    with pytest.raises(ValueError, match="critical_battery_threshold"):
        ChargingAnalysisConfig(**overrides)


def test_charging_scheduler_tool_fails_closed_on_invalid_energy_config() -> None:
    state = WarehouseRepository("data/sample").load_state()

    output = ChargingSchedulerTool().run(
        {
            "plans": [],
            "state": state.model_dump(mode="json"),
            "tasks": [],
            "parameters": {"base_consumption_rate": -1},
        }
    )

    assert output.success is False
    assert output.result is None
    assert "base_consumption_rate" in str(output.error)


def test_opportunity_charging_flag_must_be_boolean() -> None:
    with pytest.raises(ValueError, match="must be a boolean"):
        ChargingAnalysisConfig(enable_opportunity_charging="false")  # type: ignore[arg-type]


def test_charging_analysis_persistence_rejects_nonfinite_json(
    tmp_path,
) -> None:
    with pytest.raises(ValueError, match="Out of range float values"):
        save_charging_analysis_result(
            {"invalid_metric": float("nan")},
            output_dir=str(tmp_path),
        )
    assert list(tmp_path.glob("charging_analysis_result_*.json")) == []
    assert list(tmp_path.glob("*.tmp")) == []


def test_non_default_planning_energy_rates_change_consumption_and_evidence() -> None:
    """Algorithm energy parameters must survive config filtering and be used."""

    robot = Robot(
        robot_id="r-energy-config",
        position=Position(x=0, y=0),
        battery=80,
        max_payload=10,
    )
    task = Task(
        task_id="t-energy-config",
        order_id="o-energy-config",
        pickup_location=Position(x=1, y=0),
        delivery_location=Position(x=1, y=1),
        required_payload=2,
        priority=1,
        deadline=100,
    )
    path = RobotPath(
        robot_id=robot.robot_id,
        path=[
            PathStep(t=0, position=Position(x=0, y=0)),
            PathStep(t=1, position=Position(x=1, y=0)),
            PathStep(t=2, position=Position(x=1, y=1)),
        ],
        distance=2,
        estimated_time=2,
        congestion_risk=0.5,
    )
    plan = GlobalSchedulePlan(
        plan_id="configured-planning-energy",
        strategy_name="test",
        assignments=[
            ScheduleAssignment(
                task_id=task.task_id,
                order_id=task.order_id,
                robot_id=robot.robot_id,
                planned_start_time=0,
                planned_end_time=2,
                path=path,
            )
        ],
        robot_schedules=[
            RobotTaskSequence(
                robot_id=robot.robot_id,
                task_sequence=[task.task_id],
            )
        ],
    )
    state = WarehouseState(
        warehouse_map=WarehouseMap(
            width=3,
            height=3,
            obstacles=[],
            narrow_aisles=[],
            workstations=[],
            delivery_points=[task.delivery_location],
            charging_zones=[],
            congestion_zones=[],
        ),
        orders=[],
        robots=[robot],
        shelves=[],
        chargers=[],
        items=[],
    )
    default_plan = ChargingService().analyze_plan(plan, state, [task])
    configured_plan = ChargingService(
        ChargingAnalysisConfig(
            base_consumption_rate=1.0,
            payload_consumption_rate=0.10,
            turn_consumption_rate=0.20,
            congestion_consumption_rate=0.40,
        )
    ).analyze_plan(plan, state, [task])

    assert configured_plan.metrics["energy_total_consumption"] == 3.0
    assert (
        configured_plan.metrics["energy_total_consumption"]
        > default_plan.metrics["energy_total_consumption"]
    )
    evidence = configured_plan.metrics["planning_energy_model"]
    assert evidence["semantics"] == "conservative_task_estimator"
    assert evidence["is_simulation_execution_model"] is False
    assert evidence["parameters"]["base_consumption_rate"] == 1.0
    assert evidence["parameters"]["payload_consumption_rate"] == 0.10
    assert evidence["parameters"]["turn_consumption_rate"] == 0.20
    assert evidence["parameters"]["congestion_consumption_rate"] == 0.40
    assert configured_plan.metrics["charging_scheduler_parameters"][
        "base_consumption_rate"
    ] == 1.0


def test_charging_service_uses_authoritative_physical_charger_rate() -> None:
    position = Position(x=0, y=0)
    robot = Robot(
        robot_id="r-physical",
        position=position,
        battery=20,
        max_payload=10,
    )
    task = Task(
        task_id="t-physical",
        order_id="o-physical",
        pickup_location=position,
        delivery_location=position,
        required_payload=0,
        priority=1,
        deadline=100,
    )
    warehouse_map = WarehouseMap(
        width=2,
        height=2,
        obstacles=[],
        narrow_aisles=[],
        workstations=[],
        delivery_points=[position],
        charging_zones=[position],
        congestion_zones=[],
    )
    state = WarehouseState(
        warehouse_map=warehouse_map,
        orders=[],
        robots=[robot],
        shelves=[],
        chargers=[
            Charger(
                charger_id="c-physical",
                position=position,
                charging_rate=1,
            )
        ],
        items=[],
    )
    plan = GlobalSchedulePlan(
        plan_id="physical-service",
        strategy_name="test",
        assignments=[
            ScheduleAssignment(
                task_id=task.task_id,
                order_id=task.order_id,
                robot_id=robot.robot_id,
                planned_start_time=2,
                planned_end_time=3,
            )
        ],
        robot_schedules=[
            RobotTaskSequence(
                robot_id=robot.robot_id,
                task_sequence=[task.task_id],
                charging_actions=[
                    ChargingAction(
                        planned_start_time=0,
                        planned_end_time=2,
                        battery_before=20,
                        battery_after=40,
                        charging_position=position,
                        charger_id="c-physical",
                        anchor_task_id=task.task_id,
                    )
                ],
            )
        ],
        metrics={"task_service_start_times": {task.task_id: 2}},
    )

    analyzed = ChargingService().analyze_plan(plan, state, [task])

    detail = analyzed.metrics["energy_robot_details"][0]
    evidence = detail["charging_physics_evidence"][0]
    assert detail["battery_before"] == 22
    assert evidence["physically_verified"] is True
    assert evidence["charging_rate"] == 1
    assert evidence["credited_battery_after"] == 22
    assert evidence["target_shortfall"] == 18


def test_energy_agent_candidate_uses_registered_reachable_astar_charger() -> None:
    """Canonical Agent evidence must reproduce the frozen v8a station audit."""

    origin = Position(x=35, y=26)
    robot = Robot(
        robot_id="robot_011",
        position=origin,
        battery=20,
        max_payload=20,
    )
    task = Task(
        task_id="task_order_0046",
        order_id="order_0046",
        pickup_location=origin,
        delivery_location=Position(x=35, y=25),
        required_payload=0,
        priority=5,
        deadline=500,
    )
    warehouse_map = WarehouseMap(
        width=40,
        height=30,
        obstacles=[],
        narrow_aisles=[],
        workstations=[],
        delivery_points=[task.delivery_location],
        charging_zones=[
            Position(x=2, y=1),
            Position(x=12, y=1),
            Position(x=27, y=1),
            Position(x=36, y=1),
        ],
        congestion_zones=[],
    )
    charger_rates = [1.5, 1.3, 1.3, 1.5]
    chargers = [
        Charger(
            charger_id=f"charger_{index:03d}",
            position=position,
            charging_rate=charger_rates[index - 1],
        )
        for index, position in enumerate(
            warehouse_map.charging_zones,
            start=1,
        )
    ]
    state = WarehouseState(
        warehouse_map=warehouse_map,
        orders=[],
        robots=[robot],
        shelves=[],
        chargers=chargers,
        items=[],
    )
    plan = GlobalSchedulePlan(
        plan_id="energy-risk",
        strategy_name="game_balanced",
        assignments=[
            ScheduleAssignment(
                task_id=task.task_id,
                order_id=task.order_id,
                robot_id=robot.robot_id,
                planned_start_time=0,
                planned_end_time=40,
                path=RobotPath(
                    robot_id=robot.robot_id,
                    path=[
                        PathStep(t=0, position=origin),
                        PathStep(t=1, position=task.delivery_location),
                    ],
                    distance=40,
                    estimated_time=40,
                ),
            )
        ],
        robot_schedules=[
            RobotTaskSequence(
                robot_id=robot.robot_id,
                task_sequence=[task.task_id],
            )
        ],
        metrics={
            "canonical_score": 0.7,
            "game_energy_safety_score": 0.4,
            "hard_constraint_feasible": True,
            "hard_violation_count": 0,
            "task_service_start_times": {task.task_id: 0},
        },
    )

    analyzed = ChargingService().analyze_plan(plan, state, [task])
    candidate = analyzed.metrics["energy_action_candidate"]

    assert candidate["charger_id"] == "charger_004"
    assert candidate["charging_position"] == {"x": 36, "y": 1}
    assert candidate["charge_origin"] == {"x": 35, "y": 26}
    assert candidate["static_path_distance"] == 26
    assert candidate["charging_physics_policy"] == (
        "physical_charger_rate_decimal_v1"
    )
    assert candidate["charging_rate"] == 1.5
    assert candidate["charging_rate_source"] == (
        "registered_physical_charger"
    )
    assert candidate["registered"] is True
    assert candidate["reachable"] is True

    evaluations = evaluate_candidate_plans(
        [analyzed.model_dump(mode="json")],
        "energy_safety",
    )
    _, actions = default_guidance(
        "ChargingResourceAgent",
        "energy_safety",
        evaluations,
    )
    assert len(actions) == 1
    assert actions[0]["charger_id"] == "charger_004"
    assert actions[0]["charging_position"] == {"x": 36, "y": 1}


def _energy_candidate_selection_fixture(
    detail_specs: list[dict],
    *,
    charger_positions: list[Position] | None = None,
    movement_rate: float = 0.2,
):
    """Build compact, direct evidence for charge-anchor selection tests."""

    charger_positions = charger_positions or [Position(x=1, y=0)]
    assignments = []
    for spec in detail_specs:
        origin = spec.get("origin", Position(x=0, y=0))
        assignments.append(
            ScheduleAssignment(
                task_id=spec["task_id"],
                order_id=f"order-{spec['task_id']}",
                robot_id=spec["robot_id"],
                planned_start_time=spec.get("planned_start_time", 0),
                planned_end_time=spec.get("planned_start_time", 0) + 1,
                path=RobotPath(
                    robot_id=spec["robot_id"],
                    path=[PathStep(t=0, position=origin)],
                    distance=0,
                    estimated_time=0,
                ),
            )
        )
    plan = GlobalSchedulePlan(
        plan_id="preemptive-energy-selection",
        strategy_name="test",
        assignments=assignments,
        metrics={"movement_energy_rate_per_edge": movement_rate},
    )
    max_x = max(
        [1, *(position.x for position in charger_positions)]
    )
    max_y = max(
        [1, *(position.y for position in charger_positions)]
    )
    state = WarehouseState(
        warehouse_map=WarehouseMap(
            width=max_x + 2,
            height=max_y + 2,
            obstacles=[],
            narrow_aisles=[],
            workstations=[],
            delivery_points=[],
            charging_zones=charger_positions,
            congestion_zones=[],
        ),
        orders=[],
        robots=[],
        shelves=[],
        chargers=[
            Charger(
                charger_id=f"charger-{index}",
                position=position,
                charging_rate=1,
            )
            for index, position in enumerate(charger_positions, start=1)
        ],
        items=[],
    )
    details = [
        {
            "task_id": spec["task_id"],
            "robot_id": spec["robot_id"],
            "segment_type": "task_assignment",
            "applied_planned_charging_actions": 0,
            "risk_level": spec.get("risk_level", "low_battery"),
            "feasible": spec.get("feasible", True),
            "battery_before": spec["battery_before"],
            "remaining_battery": spec["remaining_battery"],
            "task_service_start_time": spec.get("task_service_start_time"),
            "sequence_index": spec.get("sequence_index", 0),
        }
        for spec in detail_specs
    ]
    return _select_energy_action_candidate(
        plan,
        {"robot_energy_details": details},
        state,
    )


def test_energy_candidate_prefers_earliest_risk_not_late_most_negative() -> None:
    selection = _energy_candidate_selection_fixture(
        [
            {
                "task_id": "task-early",
                "robot_id": "robot-1",
                "planned_start_time": 10,
                "task_service_start_time": 12,
                "sequence_index": 0,
                "battery_before": 12,
                "remaining_battery": 8,
                "risk_level": "low_battery",
            },
            {
                "task_id": "task-late-most-negative",
                "robot_id": "robot-1",
                "planned_start_time": 20,
                "task_service_start_time": 25,
                "sequence_index": 1,
                "battery_before": 8,
                "remaining_battery": -100,
                "risk_level": "infeasible",
                "feasible": False,
            },
        ]
    )

    assert selection.candidate is not None
    assert selection.candidate["task_id"] == "task-early"
    assert selection.candidate["remaining_battery"] == 8


def test_energy_candidate_separates_spatial_from_energy_reachability() -> None:
    selection = _energy_candidate_selection_fixture(
        [
            {
                "task_id": "task-energy-unreachable",
                "robot_id": "robot-1",
                "battery_before": 4,
                "remaining_battery": 2,
                "task_service_start_time": 5,
            }
        ],
        charger_positions=[Position(x=5, y=0)],
        movement_rate=1.0,
    )

    assert selection.candidate is None
    assert selection.status == "no_energy_reachable_registered_charger"
    anchor = selection.evidence["anchor_evaluations"][0]
    assert anchor["spatially_reachable"] is True
    assert anchor["energy_reachable"] is False
    assert anchor["charger_evaluations"] == [
        {
            "charger_id": "charger-1",
            "static_path_distance": 5,
            "required_approach_energy": 5.0,
            "projected_arrival_battery": -1.0,
            "spatially_reachable": True,
            "energy_reachable": False,
        }
    ]


@pytest.mark.parametrize("battery_before", [-1.0, float("nan"), float("inf")])
def test_energy_candidate_rejects_negative_or_nonfinite_anchor_battery(
    battery_before: float,
) -> None:
    selection = _energy_candidate_selection_fixture(
        [
            {
                "task_id": "task-invalid-battery",
                "robot_id": "robot-1",
                "battery_before": battery_before,
                "remaining_battery": -10,
                "task_service_start_time": 5,
                "risk_level": "infeasible",
                "feasible": False,
            }
        ],
        charger_positions=[Position(x=0, y=0)],
    )

    assert selection.candidate is None
    assert selection.status == "no_eligible_nonnegative_battery_anchor"
    anchor = selection.evidence["anchor_evaluations"][0]
    assert anchor["status"] == "invalid_or_negative_battery_before"
    # Non-finite source data must not leak non-standard JSON numbers into the
    # persisted diagnostic evidence.
    json.dumps(selection.evidence, allow_nan=False)


def test_energy_candidate_uses_service_time_for_valid_global_anchor() -> None:
    selection = _energy_candidate_selection_fixture(
        [
            {
                "task_id": "task-planned-first-service-late",
                "robot_id": "robot-1",
                "planned_start_time": 0,
                "task_service_start_time": 30,
                "battery_before": 20,
                "remaining_battery": 10,
            },
            {
                "task_id": "task-planned-late-service-first",
                "robot_id": "robot-2",
                "planned_start_time": 20,
                "task_service_start_time": 10,
                "battery_before": 6,
                "remaining_battery": 4,
            },
        ],
        charger_positions=[Position(x=2, y=0)],
        movement_rate=0.5,
    )

    assert selection.candidate is not None
    assert selection.candidate["task_id"] == (
        "task-planned-late-service-first"
    )
    assert selection.candidate["spatially_reachable"] is True
    assert selection.candidate["energy_reachable"] is True
    assert selection.candidate["movement_energy_rate_per_edge"] == 0.5
    assert selection.candidate["movement_energy_rate_source"] == "plan.metrics"
    assert selection.candidate["required_approach_energy"] == 1.0
    assert selection.candidate["projected_arrival_battery"] == 5.0
    assert selection.candidate["task_service_start_time_source"] == (
        "task_service_start_time"
    )


@pytest.mark.parametrize(
    "modern_candidate",
    [
        None,
        {},
        {
            "task_id": "t1",
            "robot_id": "r1",
            "charging_position": {"x": 2, "y": 1},
            "static_path_distance": 2,
            "selection_policy": "nearest_registered_available_reachable_astar",
            "registered": True,
            "available": True,
            "reachable": True,
        },
        {
            "task_id": "t1",
            "robot_id": "r2",
            "charger_id": "c1",
            "charging_position": {"x": 2, "y": 1},
            "static_path_distance": 2,
            "registered": True,
            "available": True,
            "reachable": True,
        },
        {
            "task_id": "t1",
            "robot_id": "r1",
            "charger_id": "c1",
            "charging_position": {"x": 2, "y": 1},
            "static_path_distance": 2,
            "registered": False,
            "available": True,
            "reachable": True,
        },
        {
            "task_id": "t1",
            "robot_id": "r1",
            "charger_id": "c1",
            "charging_position": {"x": 2, "y": 1},
            "static_path_distance": 2,
            "registered": True,
            "available": False,
            "reachable": True,
        },
        {
            "task_id": "t1",
            "robot_id": "r1",
            "charger_id": "c1",
            "charging_position": {"x": 2, "y": 1},
            "static_path_distance": 2,
            "registered": True,
            "available": True,
            "reachable": False,
        },
        {
            "task_id": "t1",
            "robot_id": "r1",
            "charger_id": "c1",
            "charging_position": {"x": 2, "y": 1},
            "static_path_distance": True,
            "registered": True,
            "available": True,
            "reachable": True,
        },
        {
            "task_id": "t1",
            "robot_id": "r1",
            "charger_id": "c1",
            "charging_position": {"x": 2, "y": 1},
            "static_path_distance": -1,
            "registered": True,
            "available": True,
            "reachable": True,
        },
    ],
    ids=[
        "explicit-none",
        "empty-dict",
        "missing-charger-id",
        "assignment-mismatch",
        "not-registered",
        "not-available",
        "not-reachable",
        "boolean-distance",
        "negative-distance",
    ],
)
def test_malformed_canonical_candidate_prevents_historical_position_guess(
    modern_candidate: object,
) -> None:
    candidate = {
        "plan_id": "modern-no-resource",
        "strategy_name": "game_balanced",
        "assignments": [{"task_id": "t1", "robot_id": "r1"}],
        "robot_schedules": [
            {
                "robot_id": "r1",
                "charging_actions": [
                    {"charging_position": {"x": 2, "y": 1}}
                ],
            }
        ],
        "metrics": {
            "canonical_score": 0.5,
            "game_energy_safety_score": 0.1,
            "hard_constraint_feasible": True,
            "hard_violation_count": 0,
            "energy_action_candidate": modern_candidate,
            "energy_robot_details": [
                {
                    "task_id": "t1",
                    "robot_id": "r1",
                    "risk_level": "critical",
                    "applied_planned_charging_actions": 0,
                }
            ],
        },
    }

    evaluations = evaluate_candidate_plans([candidate], "energy_safety")

    assert default_guidance(
        "ChargingResourceAgent",
        "energy_safety",
        evaluations,
    ) == ([], [])
