"""Strict regression tests for runtime reservation and merged-plan safety."""

from __future__ import annotations

from hmars.algorithms.reservation_table import ReservationTable
from hmars.core.enums import RobotStatus, TaskStatus
from hmars.core.models import (
    PathStep,
    Position,
    RobotPath,
    ScheduleAssignment,
    SchedulePlan,
    WarehouseMap,
)
from hmars.simulation.replan_service import ReplanConfig, ReplanService, _merge_local_plan
from hmars.simulation.runtime_reservations import (
    MergedPlanSafetyValidator,
    RuntimeReservationContext,
)
from hmars.simulation.runtime_state import RuntimeStateStore
from hmars.simulation.schemas import RuntimeRobotState, RuntimeTaskState


def _map(*, workstations: list[Position] | None = None) -> WarehouseMap:
    return WarehouseMap(
        width=8,
        height=8,
        obstacles=[],
        narrow_aisles=[],
        workstations=workstations or [],
        delivery_points=[],
        charging_zones=[],
        congestion_zones=[],
    )


def _path(robot_id: str, values: list[tuple[int, int, int]]) -> RobotPath:
    return RobotPath(
        robot_id=robot_id,
        path=[PathStep(t=t, position=Position(x=x, y=y)) for t, x, y in values],
        distance=max(0, len(values) - 1),
        estimated_time=max(0, values[-1][0] - values[0][0]) if values else 0,
    )


def _assignment(
    task_id: str,
    robot_id: str,
    values: list[tuple[int, int, int]],
) -> ScheduleAssignment:
    path = _path(robot_id, values)
    return ScheduleAssignment(
        task_id=task_id,
        order_id=f"order-{task_id}",
        robot_id=robot_id,
        path=path,
        planned_start_time=values[0][0],
        planned_end_time=values[-1][0],
    )


def _store(
    robots: list[tuple[str, int, int]],
    task_ids: list[str],
) -> RuntimeStateStore:
    return RuntimeStateStore(
        [
            RuntimeRobotState(
                robot_id=robot_id,
                position=Position(x=x, y=y),
                battery=80,
                status=RobotStatus.BUSY,
            )
            for robot_id, x, y in robots
        ],
        [
            RuntimeTaskState(task_id=task_id, status=TaskStatus.ASSIGNED)
            for task_id in task_ids
        ],
    )


def test_reservation_table_honours_shared_vertex_capacity() -> None:
    table = ReservationTable()
    position = Position(x=2, y=2)
    table.set_vertex_capacity(position, 2)
    table.reserve_vertex("r1", position, 5)

    assert table.is_vertex_reserved(position, 5, ignore_robot_id="r2") is False

    table.reserve_vertex("r2", position, 5)
    assert table.is_vertex_reserved(position, 5, ignore_robot_id="r3") is True
    assert table.clone().vertex_capacities[(2, 2)] == 2


def test_runtime_reservation_context_keeps_suffix_edges_calendar_and_dwell() -> None:
    retained = _assignment("keep", "r1", [(5, 0, 0), (6, 1, 0), (7, 2, 0)])
    replaced = _assignment("replace", "r2", [(5, 3, 0), (6, 4, 0)])
    plan = SchedulePlan(
        plan_id="active",
        strategy_name="test",
        assignments=[retained, replaced],
    )
    store = _store([("r1", 0, 0), ("r2", 3, 0)], ["keep", "replace"])

    context = RuntimeReservationContext.build(
        plan,
        store,
        _map(workstations=[Position(x=2, y=0)]),
        [],
        affected_task_ids={"replace"},
        current_time=4,
        terminal_dwell_steps=2,
    )

    assert context.preserved_task_ids == ("keep",)
    assert context.robot_available_time["r1"] == 8
    assert context.reservation_table.get_robot_position("r1", 6) == Position(x=1, y=0)
    assert (
        ((0, 0), (1, 0), 6)
        in context.reservation_table.edge_reservations
    )
    assert context.reservation_table.get_robot_position("r1", 8) == Position(x=2, y=0)
    assert context.resource_capacities[(2, 0)] == 2


def test_runtime_reservation_context_keeps_faulted_robot_as_future_obstacle() -> None:
    store = RuntimeStateStore(
        [
            RuntimeRobotState(
                robot_id="faulted",
                position=Position(x=3, y=3),
                battery=50,
                status=RobotStatus.FAULT,
                blocked=True,
            )
        ],
        [RuntimeTaskState(task_id="affected", status=TaskStatus.FAILED)],
    )
    context = RuntimeReservationContext.build(
        SchedulePlan(plan_id="p", strategy_name="s", assignments=[]),
        store,
        _map(),
        [],
        affected_task_ids={"affected"},
        current_time=10,
        minimum_horizon=30,
    )

    assert context.reservation_table.get_robot_position("faulted", 30) == Position(
        x=3, y=3
    )


def test_validator_rejects_robot_calendar_overlap_and_position_discontinuity() -> None:
    plan = SchedulePlan(
        plan_id="unsafe",
        strategy_name="test",
        assignments=[
            _assignment("t1", "r1", [(5, 0, 0), (6, 1, 0), (7, 2, 0)]),
            _assignment("t2", "r1", [(6, 4, 0), (7, 5, 0), (8, 6, 0)]),
        ],
    )
    result = MergedPlanSafetyValidator().validate(
        plan,
        _store([("r1", 0, 0)], ["t1", "t2"]),
        _map(),
        [],
        current_time=5,
    )

    codes = {item["code"] for item in result.violations}
    assert result.feasible is False
    assert "robot_calendar_overlap" in codes


def test_validator_detects_vertex_edge_swap_and_blocked_future_cell() -> None:
    plan = SchedulePlan(
        plan_id="unsafe-space",
        strategy_name="test",
        assignments=[
            _assignment("t1", "r1", [(5, 0, 0), (6, 1, 0), (7, 2, 0)]),
            _assignment("t2", "r2", [(5, 2, 0), (6, 1, 0), (7, 0, 0)]),
        ],
    )
    result = MergedPlanSafetyValidator().validate(
        plan,
        _store([("r1", 0, 0), ("r2", 2, 0)], ["t1", "t2"]),
        _map(),
        [],
        current_time=5,
        blocked_cells={(1, 0)},
    )

    codes = {item["code"] for item in result.violations}
    assert result.feasible is False
    assert "vertex_conflict" in codes
    assert "blocked_cell_traversal" in codes

    swap_plan = SchedulePlan(
        plan_id="edge-swap",
        strategy_name="test",
        assignments=[
            _assignment("s1", "r1", [(5, 0, 0), (6, 1, 0)]),
            _assignment("s2", "r2", [(5, 1, 0), (6, 0, 0)]),
        ],
    )
    swap = MergedPlanSafetyValidator().validate(
        swap_plan,
        _store([("r1", 0, 0), ("r2", 1, 0)], ["s1", "s2"]),
        _map(),
        [],
        current_time=5,
    )
    assert "edge_swap_conflict" in {item["code"] for item in swap.violations}


def test_validator_applies_shared_resource_capacity_instead_of_false_collision() -> None:
    workstation = Position(x=2, y=2)
    warehouse_map = _map(workstations=[workstation])
    two_plan = SchedulePlan(
        plan_id="capacity-ok",
        strategy_name="test",
        assignments=[
            _assignment("t1", "r1", [(5, 2, 2)]),
            _assignment("t2", "r2", [(5, 2, 2)]),
        ],
    )
    two_store = _store([("r1", 2, 2), ("r2", 2, 2)], ["t1", "t2"])
    accepted = MergedPlanSafetyValidator().validate(
        two_plan,
        two_store,
        warehouse_map,
        [],
        current_time=5,
        terminal_dwell_steps=0,
    )
    assert accepted.feasible is True

    three_plan = two_plan.model_copy(deep=True)
    three_plan.plan_id = "capacity-overflow"
    three_plan.assignments.append(_assignment("t3", "r3", [(5, 2, 2)]))
    rejected = MergedPlanSafetyValidator().validate(
        three_plan,
        _store(
            [("r1", 2, 2), ("r2", 2, 2), ("r3", 2, 2)],
            ["t1", "t2", "t3"],
        ),
        warehouse_map,
        [],
        current_time=5,
        terminal_dwell_steps=0,
    )
    assert rejected.feasible is False
    assert "shared_resource_capacity" in {
        item["code"] for item in rejected.violations
    }


def test_absolute_local_merge_preserves_times_and_validator_catches_overlap() -> None:
    current = SchedulePlan(
        plan_id="current",
        strategy_name="test",
        assignments=[_assignment("keep", "r1", [(10, 0, 0), (11, 1, 0)])],
    )
    local = SchedulePlan(
        plan_id="local",
        strategy_name="test",
        assignments=[_assignment("new", "r1", [(10, 0, 0), (11, 0, 1)])],
    )
    merged = _merge_local_plan(
        current,
        local,
        {"new"},
        10,
        paths_are_absolute=True,
    )

    assert merged.assignments[-1].path.path[0].t == 10
    result = MergedPlanSafetyValidator().validate(
        merged,
        _store([("r1", 0, 0)], ["keep", "new"]),
        _map(),
        [],
        current_time=10,
    )
    assert "robot_calendar_overlap" in {item["code"] for item in result.violations}


def test_replan_scope_policy_has_bounded_expansion_and_configurable_global_fallback() -> None:
    plan = SchedulePlan(
        plan_id="p",
        strategy_name="test",
        assignments=[
            _assignment("t1", "r1", [(1, 0, 0)]),
            _assignment("t2", "r1", [(2, 0, 0)]),
            _assignment("t3", "r2", [(2, 1, 0)]),
        ],
    )
    remaining = {
        task_id: RuntimeTaskState(task_id=task_id, status=TaskStatus.ASSIGNED)
        for task_id in ("t1", "t2", "t3")
    }
    local_only = ReplanService(
        config=ReplanConfig(max_scope_expansions=0, enable_global_fallback=False)
    )._build_attempt_scopes({"t1"}, {"r1"}, plan, remaining, {"r1", "r2"})
    assert [item[0] for item in local_only] == ["local"]

    adaptive = ReplanService()._build_attempt_scopes(
        {"t1"}, {"r1"}, plan, remaining, {"r1", "r2"}
    )
    assert [item[0] for item in adaptive] == [
        "local",
        "expanded_local",
        "global_fallback",
    ]
    assert adaptive[1][1] == {"t1", "t2"}
    assert adaptive[2][1] == {"t1", "t2", "t3"}


def test_replan_global_policy_uses_only_the_complete_remaining_scope() -> None:
    remaining = {
        task_id: RuntimeTaskState(task_id=task_id, status=TaskStatus.ASSIGNED)
        for task_id in ("t1", "t2")
    }
    scopes = ReplanService(
        config=ReplanConfig(policy="global")
    )._build_attempt_scopes(
        {"t1"},
        {"r1"},
        SchedulePlan(plan_id="p", strategy_name="test", assignments=[]),
        remaining,
        {"r1", "r2"},
    )

    assert scopes == [("global", {"t1", "t2"}, {"r1", "r2"})]


def test_replan_local_safe_policy_never_expands_or_uses_global_fallback() -> None:
    remaining = {
        task_id: RuntimeTaskState(task_id=task_id, status=TaskStatus.ASSIGNED)
        for task_id in ("t1", "t2")
    }
    scopes = ReplanService(
        config=ReplanConfig(
            policy="local_safe",
            max_scope_expansions=5,
            enable_global_fallback=True,
        )
    )._build_attempt_scopes(
        {"t1"},
        {"r1"},
        SchedulePlan(plan_id="p", strategy_name="test", assignments=[]),
        remaining,
        {"r1", "r2"},
    )

    assert scopes == [("local", {"t1"}, {"r1"})]
