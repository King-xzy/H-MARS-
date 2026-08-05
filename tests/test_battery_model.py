"""Tests for battery consumption model."""

import pytest

from hmars.algorithms.battery_model import (
    PLANNING_ENERGY_MODEL_ID,
    BatteryConsumptionResult,
    BatteryModel,
)
from hmars.core.models import PathStep, Position, Robot, RobotPath, ScheduleAssignment, Task


def test_battery_model_estimates_consumption_with_path_and_fallback() -> None:
    """BatteryModel should use RobotPath distance first and Manhattan fallback otherwise."""

    robot = Robot(robot_id="robot_battery", position=Position(x=0, y=0), battery=80, max_payload=20)
    light_task = Task(
        task_id="task_light",
        order_id="order_light",
        pickup_location=Position(x=2, y=0),
        delivery_location=Position(x=4, y=0),
        required_payload=1,
        priority=5,
        deadline=50,
    )
    heavy_task = light_task.model_copy(update={"task_id": "task_heavy", "required_payload": 10})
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
    assignment_with_path = ScheduleAssignment(
        task_id=light_task.task_id,
        order_id=light_task.order_id,
        robot_id=robot.robot_id,
        path=path,
    )
    assignment_without_path = assignment_with_path.model_copy(update={"path": None})
    model = BatteryModel()

    result = model.estimate_consumption(robot, light_task, assignment_with_path)
    fallback = model.estimate_consumption(robot, light_task, assignment_without_path)
    heavy = model.estimate_consumption(robot, heavy_task, assignment_with_path)

    assert isinstance(result, BatteryConsumptionResult)
    assert result.path_distance == 2
    assert fallback.path_distance == 4
    assert heavy.total_consumption > result.total_consumption
    assert model.classify_battery_risk(20) == "low_battery"
    assert result.remaining_battery < robot.battery


def test_battery_model_exposes_complete_planning_provenance() -> None:
    """Planning evidence must be explicit and must not claim runtime fidelity."""

    model = BatteryModel(
        base_rate=0.7,
        payload_rate=0.08,
        turn_rate=0.12,
        congestion_rate=0.25,
        low_battery_threshold=28,
        safe_battery_threshold=44,
        reserve_battery=11,
    )

    evidence = model.planning_model_provenance()

    assert evidence["model_id"] == PLANNING_ENERGY_MODEL_ID
    assert evidence["scope"] == "planning"
    assert evidence["semantics"] == "conservative_task_estimator"
    assert evidence["is_simulation_execution_model"] is False
    assert set(evidence["components"]) == {
        "distance",
        "payload",
        "turn",
        "congestion",
    }
    assert evidence["parameters"] == {
        "base_consumption_rate": 0.7,
        "payload_consumption_rate": 0.08,
        "turn_consumption_rate": 0.12,
        "congestion_consumption_rate": 0.25,
        "low_battery_threshold": 28.0,
        "safe_battery_threshold": 44.0,
        "reserve_battery": 11.0,
    }


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("base_rate", True),
        ("base_rate", 0.0),
        ("base_rate", float("nan")),
        ("payload_rate", -0.01),
        ("turn_rate", float("inf")),
        ("congestion_rate", False),
        ("reserve_battery", -1.0),
        ("safe_battery_threshold", 101.0),
    ],
)
def test_battery_model_rejects_nonphysical_configuration(
    parameter: str,
    value: object,
) -> None:
    with pytest.raises(ValueError):
        BatteryModel(**{parameter: value})


def test_battery_model_rejects_reversed_warning_thresholds() -> None:
    with pytest.raises(ValueError, match="low_battery_threshold"):
        BatteryModel(
            low_battery_threshold=50.0,
            safe_battery_threshold=40.0,
        )
