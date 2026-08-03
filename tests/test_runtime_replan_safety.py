"""Strict regression tests for runtime reservation and merged-plan safety."""

from __future__ import annotations

from hmars.algorithms.reservation_table import ReservationTable
from hmars.core.enums import RobotStatus, TaskStatus
from hmars.core.models import (
    BatteryPoint,
    Charger,
    ChargingAction,
    PathStep,
    Position,
    RobotPath,
    RobotTaskSequence,
    ScheduleAssignment,
    SchedulePlan,
    WarehouseMap,
)
from hmars.simulation.replan_service import (
    ReplanConfig,
    ReplanService,
    _execution_start_time,
    _merge_local_plan,
)
from hmars.simulation.runtime_reservations import (
    MergedPlanSafetyValidator,
    RuntimeReservationContext,
)
from hmars.simulation.runtime_state import RuntimeStateStore
from hmars.simulation.schemas import ReplanTrigger, RuntimeRobotState, RuntimeTaskState


def _map(
    *,
    workstations: list[Position] | None = None,
    narrow_aisles: list[list[Position]] | None = None,
    metadata: dict | None = None,
) -> WarehouseMap:
    return WarehouseMap(
        width=8,
        height=8,
        obstacles=[],
        narrow_aisles=narrow_aisles or [],
        workstations=workstations or [],
        delivery_points=[],
        charging_zones=[],
        congestion_zones=[],
        metadata=metadata or {},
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


def test_releasing_stationary_interval_keeps_logical_groups_synchronized() -> None:
    table = ReservationTable()
    position = Position(x=2, y=2)
    table.configure_group_capacity("aisle", [position], capacity=1)
    table.reserve_stationary_interval("r1", position, 3, 5)

    released = table.release_stationary_interval("r1", position, 4, 5)

    assert released == 2
    assert table.get_robot_position("r1", 3) == position
    assert table.get_robot_position("r1", 4) is None
    assert table.group_reservations.get(("aisle", 4)) is None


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


def test_validator_keeps_idle_robot_occupied_through_checked_horizon() -> None:
    moving = _assignment(
        "moving-task",
        "moving",
        [(0, 0, 0), (1, 1, 0), (2, 2, 0), (3, 3, 0)],
    )
    store = _store(
        [("moving", 0, 0), ("idle", 3, 0)],
        ["moving-task"],
    )
    idle = store.get_robot("idle")
    idle.status = RobotStatus.IDLE
    idle.current_task_id = None

    result = MergedPlanSafetyValidator().validate(
        SchedulePlan(
            plan_id="idle-occupancy",
            strategy_name="test",
            assignments=[moving],
        ),
        store,
        _map(),
        [],
        current_time=0,
    )

    assert result.feasible is False
    assert "vertex_conflict" in {item["code"] for item in result.violations}


def test_validator_rejects_delayed_first_node_teleport() -> None:
    delayed = _assignment(
        "delayed",
        "r1",
        [(3, 3, 0), (4, 4, 0)],
    )
    result = MergedPlanSafetyValidator().validate(
        SchedulePlan(
            plan_id="delayed-teleport",
            strategy_name="test",
            assignments=[delayed],
        ),
        _store([("r1", 0, 0)], ["delayed"]),
        _map(),
        [],
        current_time=0,
    )

    assert result.feasible is False
    assert "runtime_start_discontinuity" in {
        item["code"] for item in result.violations
    }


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


def test_runtime_context_and_merge_validator_enforce_logical_narrow_aisle() -> None:
    aisle = [
        Position(x=1, y=1),
        Position(x=2, y=1),
        Position(x=3, y=1),
    ]
    warehouse_map = _map(
        narrow_aisles=[aisle],
        metadata={"narrow_aisle_capacities": {"0": 1}},
    )
    plan = SchedulePlan(
        plan_id="narrow-runtime-unsafe",
        strategy_name="test",
        assignments=[
            _assignment("t1", "r1", [(5, 1, 1), (6, 2, 1)]),
            _assignment("t2", "r2", [(5, 3, 1), (6, 3, 1)]),
        ],
    )
    store = _store(
        [("r1", 1, 1), ("r2", 3, 1)],
        ["t1", "t2"],
    )

    context = RuntimeReservationContext.build(
        plan,
        store,
        warehouse_map,
        [],
        affected_task_ids={"t2"},
        current_time=5,
        terminal_dwell_steps=0,
    )
    result = MergedPlanSafetyValidator().validate(
        plan,
        store,
        warehouse_map,
        [],
        current_time=5,
        terminal_dwell_steps=0,
    )

    assert context.reservation_table.group_capacities["narrow_aisle_0"] == 1
    assert context.reservation_table.is_vertex_reserved(
        Position(x=3, y=1),
        5,
        ignore_robot_id="r2",
    ) is True
    assert result.feasible is False
    narrow = [
        item
        for item in result.violations
        if item["code"] == "narrow_aisle_capacity_conflict"
    ]
    assert len(narrow) == 1
    assert narrow[0]["sample_count"] == 2
    assert narrow[0]["start_time"] == 5
    assert narrow[0]["end_time"] == 6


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


def test_battery_drop_local_merge_preserves_charge_and_energy_curve() -> None:
    """A low-battery replan must keep its executable charging intervention."""

    affected = _assignment(
        "affected",
        "r1",
        [(10, 0, 0), (11, 0, 0), (12, 0, 0), (13, 1, 0), (14, 2, 0)],
    )
    current_action = ChargingAction(
        planned_start_time=10,
        planned_end_time=12,
        battery_before=30,
        battery_after=50,
        charging_position=Position(x=0, y=0),
        reason="superseded charge",
    )
    local_action = ChargingAction(
        planned_start_time=10,
        planned_end_time=12,
        battery_before=19.6,
        battery_after=39.6,
        charging_position=Position(x=0, y=0),
        reason="battery_drop recovery",
    )
    current = SchedulePlan(
        plan_id="before-battery-drop",
        strategy_name="test",
        assignments=[affected],
        robot_schedules=[
            RobotTaskSequence(
                robot_id="r1",
                task_sequence=["affected"],
                battery_curve=[
                    BatteryPoint(time_step=5, battery=30, source="observed")
                ],
                charging_actions=[current_action],
            )
        ],
        metrics={
            "charging_action_task_bindings": {
                "r1": [{"action_index": 0, "task_id": "affected"}]
            },
            "task_service_start_times": {"affected": 10},
        },
    )
    local = SchedulePlan(
        plan_id="battery-drop-local",
        strategy_name="test",
        assignments=[affected.model_copy(deep=True)],
        robot_schedules=[
            RobotTaskSequence(
                robot_id="r1",
                task_sequence=["affected"],
                battery_curve=[
                    BatteryPoint(time_step=10, battery=19.6, source="observed"),
                    BatteryPoint(
                        time_step=12,
                        battery=39.6,
                        source="planned_charge",
                    ),
                ],
                charging_actions=[local_action],
            )
        ],
        metrics={
            "charging_action_task_bindings": {
                "r1": [{"action_index": 0, "task_id": "affected"}]
            },
            "task_service_start_times": {"affected": 12},
        },
    )

    merged = _merge_local_plan(
        current,
        local,
        {"affected"},
        10,
        paths_are_absolute=True,
    )
    schedule = merged.robot_schedules[0]

    assert schedule.charging_actions == [local_action]
    assert any(point.time_step == 5 for point in schedule.battery_curve)
    assert any(point.time_step == 12 for point in schedule.battery_curve)
    assert merged.metrics["task_service_start_times"] == {"affected": 12}
    assert merged.metrics["charging_action_task_bindings"]["r1"][0][
        "task_id"
    ] == "affected"

    store = RuntimeStateStore(
        [
            RuntimeRobotState(
                robot_id="r1",
                position=Position(x=0, y=0),
                battery=19.6,
                status=RobotStatus.BUSY,
            )
        ],
        [RuntimeTaskState(task_id="affected", status=TaskStatus.ASSIGNED)],
    )
    warehouse_map = _map().model_copy(
        update={"charging_zones": [Position(x=0, y=0)]}
    )
    result = MergedPlanSafetyValidator().validate(
        merged,
        store,
        warehouse_map,
        [Charger(charger_id="c1", position=Position(x=0, y=0))],
        current_time=10,
        movement_energy_rate_per_edge=0.2,
    )

    assert result.feasible is True, result.violations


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
