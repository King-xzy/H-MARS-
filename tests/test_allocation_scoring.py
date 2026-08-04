"""Tests for MRTA robot-task feasibility and scoring."""

from dataclasses import is_dataclass

from hmars.algorithms.allocation_scoring import AllocationScoreResult, score_robot_task_assignment
from hmars.core.enums import RobotStatus
from hmars.core.models import Position, Robot
from hmars.data.repository import WarehouseRepository
from hmars.wes.wave_service import WESService


def test_score_robot_task_assignment_feasibility_components() -> None:
    """Scoring should distinguish feasible, faulted, and payload-insufficient robots."""

    state = WarehouseRepository("data/sample").load_state()
    task = WESService(current_time=0).run(state)["tasks"][0]
    normal_robot = next(robot for robot in state.robots if robot.status == RobotStatus.IDLE and robot.max_payload >= task.required_payload)
    fault_robot = next(robot for robot in state.robots if robot.status == RobotStatus.FAULT)
    weak_robot = Robot(
        robot_id="robot_weak",
        position=Position(x=0, y=0),
        battery=80,
        max_payload=0.1,
        status=RobotStatus.IDLE,
    )

    result = score_robot_task_assignment(normal_robot, task)
    fault_result = score_robot_task_assignment(fault_robot, task)
    weak_result = score_robot_task_assignment(weak_robot, task)

    assert is_dataclass(result)
    assert isinstance(result, AllocationScoreResult)
    assert result.feasible
    assert not fault_result.feasible
    assert not weak_result.feasible
    assert "priority_score" in result.components
    assert "distance_score" in result.components
    assert "battery_score" in result.components
    assert result.components["estimated_distance"] > 0


def test_required_robot_id_is_a_hard_pair_feasibility_constraint() -> None:
    state = WarehouseRepository("data/sample").load_state()
    task = WESService(current_time=0).run(state)["tasks"][0]
    eligible = [
        robot
        for robot in state.robots
        if robot.status == RobotStatus.IDLE
        and robot.max_payload >= task.required_payload
        and robot.battery > 15
    ][:2]
    constrained_task = task.model_copy(
        update={"metadata": {**task.metadata, "required_robot_id": eligible[1].robot_id}}
    )

    wrong_owner = score_robot_task_assignment(eligible[0], constrained_task)
    physical_owner = score_robot_task_assignment(eligible[1], constrained_task)

    assert wrong_owner.feasible is False
    assert "required_robot_id hard constraint" in wrong_owner.reason
    assert wrong_owner.components["required_robot_constraint_satisfied"] is False
    assert physical_owner.feasible is True
    assert physical_owner.components["required_robot_constraint_satisfied"] is True
