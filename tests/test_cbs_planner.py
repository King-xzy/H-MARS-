"""Tests for the basic CBS planner."""

from hmars.algorithms.cbs_planner import CBSPlanner
from hmars.algorithms.task_allocator import TaskAllocator
from hmars.core.models import Position, Robot, ScheduleAssignment, SchedulePlan, Task, WarehouseMap
from hmars.data.repository import WarehouseRepository
from hmars.wes.wave_service import WESService


def test_cbs_planner_returns_plan_with_metrics() -> None:
    """CBS should return a path plan or a structured fallback without crashing."""

    state = WarehouseRepository("data/sample").load_state()
    wes_result = WESService(current_time=0).run(state)
    plan = TaskAllocator().allocate_wave(wes_result["waves"][0], state.robots, state.warehouse_map)[0]
    path_plan = CBSPlanner(state.warehouse_map, max_iterations=5).plan_for_assignments(
        plan,
        state.robots,
        wes_result["tasks"],
    )

    assert path_plan.metrics["planner_name"] == "cbs"
    assert "cbs_iterations" in path_plan.metrics
    assert "fallback_used" in path_plan.metrics
    assert path_plan.metrics["path_planned_count"] > 0


def test_cbs_resolves_logical_narrow_aisle_capacity_conflict() -> None:
    """Different cells in one logical aisle must still respect group capacity."""

    warehouse_map = WarehouseMap(
        width=3,
        height=3,
        obstacles=[],
        narrow_aisles=[
            [
                Position(x=1, y=0),
                Position(x=1, y=2),
            ]
        ],
        workstations=[],
        delivery_points=[],
        charging_zones=[],
        congestion_zones=[],
        metadata={"narrow_aisle_capacities": {"0": 1}},
    )
    robots = [
        Robot(robot_id="robot-a", position=Position(x=0, y=0), battery=100, max_payload=10),
        Robot(robot_id="robot-b", position=Position(x=0, y=2), battery=100, max_payload=10),
    ]
    tasks = [
        Task(
            task_id="task-a",
            order_id="order-a",
            pickup_location=Position(x=1, y=0),
            delivery_location=Position(x=2, y=0),
            required_payload=1,
            priority=1,
            deadline=20,
        ),
        Task(
            task_id="task-b",
            order_id="order-b",
            pickup_location=Position(x=1, y=2),
            delivery_location=Position(x=2, y=2),
            required_payload=1,
            priority=1,
            deadline=20,
        ),
    ]
    plan = SchedulePlan(
        plan_id="logical-aisle-candidate",
        strategy_name="test",
        assignments=[
            ScheduleAssignment(task_id="task-a", order_id="order-a", robot_id="robot-a"),
            ScheduleAssignment(task_id="task-b", order_id="order-b", robot_id="robot-b"),
        ],
    )

    planned = CBSPlanner(warehouse_map, max_iterations=20, max_time=20).plan_for_assignments(
        plan,
        robots,
        tasks,
    )

    assert planned.metrics["fallback_used"] is False
    assert planned.metrics["narrow_aisle_group_count"] == 1
    assert planned.metrics["conflict_count"] == 0
    aisle_cells = {(1, 0), (1, 2)}
    paths = [assignment.path for assignment in planned.assignments if assignment.path is not None]
    horizon = max(step.t for path in paths for step in path.path)
    for time_step in range(horizon + 1):
        occupancy = 0
        for path in paths:
            positions_by_time = {step.t: (step.position.x, step.position.y) for step in path.path}
            position = positions_by_time.get(time_step)
            if position is None and time_step > path.path[-1].t:
                position = (path.path[-1].position.x, path.path[-1].position.y)
            occupancy += int(position in aisle_cells)
        assert occupancy <= 1
