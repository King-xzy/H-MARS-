"""Tests for ExecutionEngine."""

from hmars.core.enums import RobotStatus, TaskStatus
from hmars.core.models import PathStep, Position, RobotPath, ScheduleAssignment, SchedulePlan
from hmars.simulation.execution_engine import ExecutionEngine
from hmars.simulation.runtime_state import RuntimeStateStore
from hmars.simulation.schemas import RuntimeRobotState, RuntimeTaskState


def test_execution_engine_moves_consumes_and_completes() -> None:
    path = RobotPath(
        robot_id="r1",
        path=[PathStep(t=0, position=Position(x=0, y=0)), PathStep(t=1, position=Position(x=1, y=0))],
        distance=1,
        estimated_time=1,
    )
    plan = SchedulePlan(plan_id="p", strategy_name="test", assignments=[ScheduleAssignment(task_id="t1", order_id="o1", robot_id="r1", path=path)])
    store = RuntimeStateStore(
        [RuntimeRobotState(robot_id="r1", position=Position(x=0, y=0), battery=10, status=RobotStatus.IDLE)],
        [RuntimeTaskState(task_id="t1", status=TaskStatus.ASSIGNED)],
    )
    engine = ExecutionEngine(battery_consumption_per_step=0.5)
    engine.step(0, plan, store)
    notes = engine.step(1, plan, store)

    assert store.get_robot("r1").position.x == 1
    assert store.get_robot("r1").battery == 9.0
    assert store.get_task("t1").status == TaskStatus.COMPLETED
    assert notes


def test_execution_engine_fault_robot_does_not_move() -> None:
    path = RobotPath(robot_id="r1", path=[PathStep(t=0, position=Position(x=1, y=0))], distance=1, estimated_time=1)
    plan = SchedulePlan(plan_id="p", strategy_name="test", assignments=[ScheduleAssignment(task_id="t1", order_id="o1", robot_id="r1", path=path)])
    store = RuntimeStateStore(
        [RuntimeRobotState(robot_id="r1", position=Position(x=0, y=0), battery=10, status=RobotStatus.FAULT)],
        [RuntimeTaskState(task_id="t1", status=TaskStatus.ASSIGNED)],
    )
    ExecutionEngine().step(0, plan, store)
    assert store.get_robot("r1").position.x == 0
