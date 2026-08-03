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
    # Only the actual edge (0,0)->(1,0) consumes movement energy.  The
    # initial path node is an observation, not a travelled edge.
    assert store.get_robot("r1").battery == 9.5
    assert store.get_robot("r1").completed_path_steps == 1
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


def test_execution_engine_rejects_simultaneous_assignments_for_same_robot() -> None:
    first = RobotPath(
        robot_id="r1",
        path=[PathStep(t=3, position=Position(x=1, y=0))],
        distance=1,
        estimated_time=0,
    )
    second = RobotPath(
        robot_id="r1",
        path=[PathStep(t=3, position=Position(x=0, y=1))],
        distance=1,
        estimated_time=0,
    )
    plan = SchedulePlan(
        plan_id="ambiguous",
        strategy_name="test",
        assignments=[
            ScheduleAssignment(task_id="t1", order_id="o1", robot_id="r1", path=first),
            ScheduleAssignment(task_id="t2", order_id="o2", robot_id="r1", path=second),
        ],
    )
    store = RuntimeStateStore(
        [
            RuntimeRobotState(
                robot_id="r1",
                position=Position(x=0, y=0),
                battery=10,
                status=RobotStatus.IDLE,
            )
        ],
        [
            RuntimeTaskState(task_id="t1", status=TaskStatus.ASSIGNED),
            RuntimeTaskState(task_id="t2", status=TaskStatus.ASSIGNED),
        ],
    )

    notes = ExecutionEngine().step(3, plan, store)

    assert store.get_robot("r1").position == Position(x=0, y=0)
    assert store.get_task("t1").status == TaskStatus.ASSIGNED
    assert store.get_task("t2").status == TaskStatus.ASSIGNED
    assert "Rejected ambiguous execution" in notes[0]
    assert store.get_robot("r1").metadata["execution_assignment_conflicts"] == [
        {"time_step": 3, "task_ids": ["t1", "t2"]}
    ]
