"""Tests for runtime state builder and store."""

from hmars.algorithms.path_planning_service import PathPlanningService
from hmars.algorithms.task_allocator import TaskAllocator
from hmars.data.repository import WarehouseRepository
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
