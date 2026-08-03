"""Tests for prioritized MAPF path planning."""

from hmars.algorithms.mapf_prioritized import PrioritizedMAPFPlanner
from hmars.algorithms.reservation_table import ReservationTable
from hmars.algorithms.task_allocator import TaskAllocator
from hmars.core.enums import RobotStatus
from hmars.core.models import (
    Position,
    Robot,
    ScheduleAssignment,
    SchedulePlan,
    Task,
    WarehouseMap,
    WarehouseState,
)
from hmars.data.repository import WarehouseRepository
from hmars.simulation.execution_engine import ExecutionEngine
from hmars.simulation.runtime_conflicts import RuntimeConflictAnalyzer
from hmars.simulation.runtime_state import RuntimeStateBuilder, RuntimeStateStore
from hmars.wes.wave_service import WESService


def test_prioritized_mapf_fills_assignment_paths() -> None:
    """Prioritized MAPF should fill paths for feasible assignments."""

    state = WarehouseRepository("data/sample").load_state()
    wes_result = WESService(current_time=0).run(state)
    mrta_plans = TaskAllocator().allocate_wave(wes_result["waves"][0], state.robots, state.warehouse_map)
    plan = max(mrta_plans, key=lambda item: item.total_score)
    path_plan = PrioritizedMAPFPlanner(state.warehouse_map).plan_for_assignments(
        plan,
        state.robots,
        wes_result["tasks"],
    )

    assert path_plan.metrics["planner_name"] == "prioritized_mapf"
    assert path_plan.metrics["path_planned_count"] > 0
    assert path_plan.metrics["total_path_distance"] > 0
    assert all(assignment.path is not None for assignment in path_plan.assignments if assignment.task_id not in path_plan.violations)


def _open_map() -> WarehouseMap:
    return WarehouseMap(
        width=5,
        height=3,
        obstacles=[],
        narrow_aisles=[],
        workstations=[],
        delivery_points=[],
        charging_zones=[],
        congestion_zones=[],
    )


def _robot(robot_id: str, x: int) -> Robot:
    return Robot(
        robot_id=robot_id,
        position=Position(x=x, y=1),
        battery=100,
        max_payload=10,
        status=RobotStatus.IDLE,
    )


def _task(
    task_id: str,
    pickup: tuple[int, int],
    delivery: tuple[int, int],
) -> Task:
    return Task(
        task_id=task_id,
        order_id=f"order-{task_id}",
        pickup_location=Position(x=pickup[0], y=pickup[1]),
        delivery_location=Position(x=delivery[0], y=delivery[1]),
        required_payload=1,
        priority=1,
        deadline=50,
    )


def test_mapf_reserves_unstarted_robot_as_stationary_obstacle() -> None:
    """A moving robot must route around a physically parked peer."""

    warehouse_map = _open_map()
    moving = _robot("r1", 0)
    parked = _robot("r2", 1)
    task = _task("t1", (2, 1), (4, 1))
    plan = SchedulePlan(
        plan_id="initial-stationary-occupancy",
        strategy_name="test",
        assignments=[
            ScheduleAssignment(
                task_id=task.task_id,
                order_id=task.order_id,
                robot_id=moving.robot_id,
                planned_start_time=0,
            )
        ],
    )

    planned = PrioritizedMAPFPlanner(
        warehouse_map,
        max_time=20,
    ).plan_for_assignments(plan, [moving, parked], [task])
    path = planned.assignments[0].path
    assert path is not None
    assert all(step.position != parked.position for step in path.path)

    state = WarehouseState(
        warehouse_map=warehouse_map,
        orders=[],
        robots=[moving, parked],
        shelves=[],
        chargers=[],
        items=[],
    )
    builder = RuntimeStateBuilder()
    store = RuntimeStateStore(
        builder.build_robot_states(state, planned),
        builder.build_task_states(planned, state),
        active_plan=planned,
        warehouse_state=state,
    )
    engine = ExecutionEngine()
    frames = []
    for time_step in range(path.path[-1].t + 1):
        engine.step(time_step, planned, store)
        frames.append(store.snapshot(time_step, plan_id=planned.plan_id))
    conflict_report = RuntimeConflictAnalyzer(warehouse_map, []).analyze(frames)
    assert conflict_report.runtime_collision_events == 0
    assert conflict_report.edge_swap_events == 0


def test_mapf_reserves_inter_task_idle_interval() -> None:
    """Another robot cannot cross a delivery cell during a scheduled gap."""

    warehouse_map = _open_map()
    first_robot = _robot("r1", 0)
    crossing_robot = _robot("r2", 4)
    first = _task("a", (1, 1), (2, 1))
    crossing = _task("b", (3, 1), (0, 1))
    following = _task("c", (2, 1), (4, 1))
    plan = SchedulePlan(
        plan_id="inter-task-hold",
        strategy_name="test",
        assignments=[
            ScheduleAssignment(
                task_id="a",
                order_id=first.order_id,
                robot_id="r1",
                planned_start_time=0,
            ),
            ScheduleAssignment(
                task_id="b",
                order_id=crossing.order_id,
                robot_id="r2",
                planned_start_time=0,
            ),
            ScheduleAssignment(
                task_id="c",
                order_id=following.order_id,
                robot_id="r1",
                planned_start_time=10,
            ),
        ],
    )

    planned = PrioritizedMAPFPlanner(
        warehouse_map,
        max_time=30,
    ).plan_for_assignments(
        plan,
        [first_robot, crossing_robot],
        [first, crossing, following],
    )
    crossing_path = next(
        item.path for item in planned.assignments if item.task_id == "b"
    )
    assert crossing_path is not None
    assert all(
        not (2 <= step.t < 10 and step.position == Position(x=2, y=1))
        for step in crossing_path.path
    )


def test_terminal_robot_is_reserved_until_explicit_egress() -> None:
    """A delivery cell is released only by an executable departure path."""

    warehouse_map = _open_map()
    first_robot = _robot("r1", 0)
    later_robot = _robot("r2", 4)
    first = _task("a", (1, 1), (2, 1))
    later = _task("b", (3, 1), (0, 1))
    plan = SchedulePlan(
        plan_id="finite-terminal-dwell",
        strategy_name="test",
        assignments=[
            ScheduleAssignment(
                task_id="a",
                order_id=first.order_id,
                robot_id="r1",
                planned_start_time=0,
            ),
            ScheduleAssignment(
                task_id="b",
                order_id=later.order_id,
                robot_id="r2",
                planned_start_time=5,
            ),
        ],
    )

    planned = PrioritizedMAPFPlanner(
        warehouse_map,
        max_time=30,
        terminal_dwell_steps=2,
    ).plan_for_assignments(plan, [first_robot, later_robot], [first, later])
    later_path = next(
        item.path for item in planned.assignments if item.task_id == "b"
    )
    first_path = next(
        item.path for item in planned.assignments if item.task_id == "a"
    )
    assert later_path is not None
    assert first_path is not None
    service_end = planned.metrics["task_service_end_times"]["a"]
    first_schedule = next(
        item for item in planned.robot_schedules if item.robot_id == "r1"
    )
    terminal_egress = first_schedule.terminal_egress
    assert terminal_egress is not None
    assert first_path.path[-1].t == service_end
    assert terminal_egress.planned_start_time == service_end + 1
    assert any(
        step.t > service_end and step.position != Position(x=2, y=1)
        for step in terminal_egress.path.path
    )
    first_by_time = {
        step.t: step.position
        for step in [*first_path.path, *terminal_egress.path.path]
    }
    assert all(
        first_by_time.get(step.t) != step.position
        for step in later_path.path
        if step.t in first_by_time
    )


def test_terminal_egress_follows_actual_last_task_when_time_hints_tie() -> None:
    """Boundary construction and MAPF planning must use one robot sequence."""

    warehouse_map = _open_map()
    robot = _robot("r1", 0)
    first = _task("z-high-priority", (1, 1), (2, 1))
    first.priority = 10
    following = _task("a-low-priority", (3, 1), (4, 1))
    following.priority = 1
    plan = SchedulePlan(
        plan_id="tied-runtime-order",
        strategy_name="test",
        assignments=[
            ScheduleAssignment(
                task_id=first.task_id,
                order_id=first.order_id,
                robot_id=robot.robot_id,
            ),
            ScheduleAssignment(
                task_id=following.task_id,
                order_id=following.order_id,
                robot_id=robot.robot_id,
            ),
        ],
    )

    planned = PrioritizedMAPFPlanner(
        warehouse_map,
        max_time=30,
    ).plan_for_assignments(plan, [robot], [first, following])
    ordered = sorted(planned.assignments, key=lambda item: item.planned_start_time)
    schedule = planned.robot_schedules[0]

    assert [item.task_id for item in ordered] == [first.task_id, following.task_id]
    assert ordered[0].path.path[-1].position == ordered[1].path.path[0].position
    assert schedule.terminal_egress is not None
    assert schedule.terminal_egress.after_task_id == following.task_id
    assert schedule.terminal_egress.planned_start_time == ordered[1].planned_end_time + 1


def test_replanned_robot_releases_only_replaced_base_suffix() -> None:
    """A peer may enter an old cell only after the replacement path departs."""

    warehouse_map = _open_map()
    first_robot = _robot("r1", 2)
    later_robot = _robot("r2", 4)
    first = _task("a", (1, 1), (0, 1))
    later = _task("b", (3, 1), (2, 1))
    base = ReservationTable()
    base.reserve_stationary_interval("r1", Position(x=2, y=1), 0, 20)
    base.reserve_stationary_interval("r2", Position(x=4, y=1), 0, 20)
    plan = SchedulePlan(
        plan_id="replace-base-suffix",
        strategy_name="test",
        assignments=[
            ScheduleAssignment(
                task_id="a",
                order_id=first.order_id,
                robot_id="r1",
                planned_start_time=1,
            ),
            ScheduleAssignment(
                task_id="b",
                order_id=later.order_id,
                robot_id="r2",
                planned_start_time=5,
            ),
        ],
    )

    planned = PrioritizedMAPFPlanner(
        warehouse_map,
        max_time=30,
        reservation_table=base,
        robot_available_time={"r1": 1, "r2": 5},
        start_time_floor=1,
    ).plan_for_assignments(plan, [first_robot, later_robot], [first, later])

    first_path = next(item.path for item in planned.assignments if item.task_id == "a")
    later_path = next(item.path for item in planned.assignments if item.task_id == "b")
    assert first_path is not None and later_path is not None
    first_departure = min(
        step.t
        for step in first_path.path
        if step.position != Position(x=2, y=1)
    )
    later_entry = min(
        step.t
        for step in later_path.path
        if step.position == Position(x=2, y=1)
    )
    assert first_departure < later_entry <= 20
