"""Tests for static A* path planning."""

from hmars.algorithms.path_planner import AStarPathPlanner
from hmars.data.repository import WarehouseRepository
from hmars.wes.wave_service import WESService


def test_astar_plans_sample_map_task_path_without_obstacles() -> None:
    """A* should plan a valid obstacle-free RobotPath on the sample map."""

    state = WarehouseRepository("data/sample").load_state()
    task = WESService(current_time=0).run(state)["tasks"][0]
    robot = state.robots[0]
    planner = AStarPathPlanner(state.warehouse_map)
    robot_path = planner.plan_task_path(robot, task, start_time=3)
    obstacle_keys = {(position.x, position.y) for position in state.warehouse_map.obstacles}

    assert robot_path.path[0].position == robot.position
    assert robot_path.path[0].t == 3
    assert robot_path.path[-1].position == task.delivery_location
    assert all((step.position.x, step.position.y) not in obstacle_keys for step in robot_path.path)
    assert robot_path.model_dump_json()
