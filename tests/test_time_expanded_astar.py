"""Tests for time-expanded A* and reservations."""

from hmars.algorithms.reservation_table import ReservationTable
from hmars.algorithms.time_expanded_astar import TimeExpandedAStarPlanner
from hmars.core.models import PathStep, Position, RobotPath
from hmars.data.repository import WarehouseRepository


def test_time_expanded_astar_waits_around_vertex_reservation() -> None:
    """The planner should avoid a reserved vertex by waiting or detouring."""

    state = WarehouseRepository("data/sample").load_state()
    reservation_table = ReservationTable()
    reserved_path = RobotPath(
        robot_id="other_robot",
        path=[PathStep(t=1, position=Position(x=1, y=0))],
        distance=0,
        estimated_time=0,
    )
    reservation_table.reserve_path(reserved_path)
    planner = TimeExpandedAStarPlanner(
        state.warehouse_map,
        reservation_table=reservation_table,
        max_time=20,
        allow_wait=True,
    )
    steps = planner.plan_positions("robot_test", Position(x=0, y=0), Position(x=2, y=0), start_time=0)

    assert steps[0].position == Position(x=0, y=0)
    assert steps[-1].position == Position(x=2, y=0)
    assert all(steps[index].t < steps[index + 1].t for index in range(len(steps) - 1))
    assert not any(step.t == 1 and step.position == Position(x=1, y=0) for step in steps)
