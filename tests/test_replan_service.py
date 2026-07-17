"""Tests for ReplanService."""

from hmars.core.enums import RobotStatus, TaskStatus
from hmars.core.models import Position, SchedulePlan
from hmars.data.repository import WarehouseRepository
from hmars.simulation.replan_service import ReplanService
from hmars.simulation.runtime_state import RuntimeStateStore
from hmars.simulation.schemas import ReplanTrigger, RuntimeRobotState, RuntimeTaskState


def test_replan_service_returns_result_and_handles_no_available_robots() -> None:
    state = WarehouseRepository("data/sample").load_state()
    plan = SchedulePlan(plan_id="old", strategy_name="test", assignments=[])
    store = RuntimeStateStore(
        [RuntimeRobotState(robot_id=robot.robot_id, position=robot.position, battery=robot.battery, status=RobotStatus.FAULT, blocked=True) for robot in state.robots],
        [RuntimeTaskState(task_id="t1", status=TaskStatus.ASSIGNED)],
    )
    trigger = ReplanTrigger(trigger_id="tr1", time_step=1, reason="all robots fault")
    result = ReplanService().replan(trigger, state, plan, store, list(store.tasks.values()))

    assert result.success is False
    assert result.explanation
