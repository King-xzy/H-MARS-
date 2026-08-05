"""Tests for runtime state builder and store."""

import pytest

from hmars.algorithms.path_planning_service import PathPlanningService
from hmars.algorithms.task_allocator import TaskAllocator
from hmars.core.enums import RobotStatus
from hmars.core.models import Position, SchedulePlan
from hmars.data.repository import WarehouseRepository
from hmars.simulation.schemas import RuntimeRobotState
from hmars.simulation.simulation_metrics import SimulationMetricsCalculator
from hmars.simulation.runtime_state import RuntimeStateBuilder, RuntimeStateStore
from hmars.wes.wave_service import WESService


def test_runtime_state_builder_store_and_snapshot() -> None:
    state = WarehouseRepository("data/sample").load_state()
    wes = WESService(current_time=0).run(state)
    plan = TaskAllocator().allocate_waves(wes["waves"], state.robots, state.warehouse_map)[0]
    plan = PathPlanningService().plan_multiple([plan], state.robots, wes["tasks"], state.warehouse_map)[0]
    builder = RuntimeStateBuilder()
    robots = builder.build_robot_states(state, plan)
    tasks = builder.build_task_states(plan)
    store = RuntimeStateStore(robots, tasks)
    robot = store.get_robot(robots[0].robot_id)
    robot.battery -= 1
    store.update_robot(robot)
    frame = store.snapshot(0)

    assert store.get_robot(robot.robot_id).battery == robot.battery
    assert frame.time_step == 0
    assert frame.robot_states


def test_invalid_initial_battery_is_blocked_and_counted_as_energy_failure() -> None:
    state = WarehouseRepository("data/sample").load_state()
    invalid_robot = state.robots[0].model_copy(
        update={"battery": -1.0}
    )
    state = state.model_copy(
        update={"robots": [invalid_robot, *state.robots[1:]]}
    )
    plan = SchedulePlan(
        plan_id="invalid-initial-battery",
        strategy_name="test",
        assignments=[],
    )

    runtime_robots = RuntimeStateBuilder().build_robot_states(state, plan)
    store = RuntimeStateStore(runtime_robots, [])
    robot = store.get_robot(invalid_robot.robot_id)
    frame = store.snapshot(0, plan_id=plan.plan_id)
    metrics = SimulationMetricsCalculator().calculate([frame], plan, [])

    assert robot is not None
    assert robot.status == RobotStatus.FAULT
    assert robot.blocked is True
    assert robot.fault_reason == "invalid_initial_battery_state"
    assert robot.metadata["initial_battery_state_invalid"] is True
    evidence = robot.metadata["initial_battery_validation"]
    assert evidence["error_code"] == "robot_battery_state_invalid"
    assert evidence["observed_battery"] == -1.0
    assert metrics["energy_metrics"]["energy_failure_count"] == 1


def test_runtime_store_fail_closes_direct_invalid_battery_state() -> None:
    raw = RuntimeRobotState(
        robot_id="invalid-direct",
        position=Position(x=0, y=0),
        battery=101.0,
        status=RobotStatus.IDLE,
    )

    store = RuntimeStateStore([raw], [])
    robot = store.get_robot("invalid-direct")

    assert robot is not None
    assert robot.status == RobotStatus.FAULT
    assert robot.blocked is True
    assert robot.metadata["initial_battery_validation"]["observed_battery"] == 101.0


def test_runtime_store_rejects_duplicate_robot_ids_before_dict_materialization() -> None:
    first = RuntimeRobotState(
        robot_id="duplicate",
        position=Position(x=0, y=0),
        battery=80,
        status=RobotStatus.IDLE,
    )
    second = first.model_copy(
        update={"position": Position(x=1, y=0)}
    )

    with pytest.raises(
        ValueError,
        match="duplicate_runtime_robot_id:duplicate",
    ):
        RuntimeStateStore([first, second], [])
