"""Tests for charging service."""

import json

import pytest

from hmars.agents.candidate_evaluation import (
    default_guidance,
    evaluate_candidate_plans,
)
from hmars.algorithms.charging_service import ChargingService, save_charging_analysis_result
from hmars.algorithms.path_planning_service import PathPlanningService
from hmars.algorithms.task_allocator import TaskAllocator
from hmars.core.models import (
    Charger,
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
    assert "Energy analysis" in charging_plan.explanation
    assert saved["charging_summary"]["plan_count"] == 1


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
    chargers = [
        Charger(
            charger_id=f"charger_{index:03d}",
            position=position,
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
