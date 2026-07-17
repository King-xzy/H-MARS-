"""Tests for simulation schemas."""

import json

from hmars.core.enums import RobotStatus, TaskStatus
from hmars.core.models import Position
from hmars.simulation.schemas import ReplanTrigger, RuntimeRobotState, RuntimeTaskState, SimulationFrame


def test_simulation_schemas_jsonable() -> None:
    robot = RuntimeRobotState(robot_id="r1", position=Position(x=0, y=0), battery=80, status=RobotStatus.IDLE)
    task = RuntimeTaskState(task_id="t1", status=TaskStatus.ASSIGNED)
    frame = SimulationFrame(time_step=0, robot_states=[robot], task_states=[task])
    trigger = ReplanTrigger(trigger_id="tr1", time_step=1, reason="test")

    assert trigger.reason == "test"
    json.dumps(frame.model_dump(mode="json"), ensure_ascii=False)
