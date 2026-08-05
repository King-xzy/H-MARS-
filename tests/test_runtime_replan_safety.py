"""Strict regression tests for runtime reservation and merged-plan safety."""

from __future__ import annotations

from hmars.algorithms.mapf_prioritized import PrioritizedMAPFPlanner
from hmars.algorithms.reservation_table import ReservationTable
from hmars.core.enums import RobotStatus, TaskStatus
from hmars.core.models import (
    BatteryPoint,
    Charger,
    ChargingAction,
    PathStep,
    Position,
    Robot,
    RobotPath,
    RobotTaskSequence,
    ScheduleAssignment,
    SchedulePlan,
    Task,
    TerminalEgressPlan,
    WarehouseMap,
    WarehouseState,
)
from hmars.simulation.replan_service import (
    ReplanConfig,
    ReplanService,
    _expand_path_dependent_suffix,
    _execution_start_time,
    _reservation_observed_time,
    _fingerprint_comparison,
    _merge_local_plan,
    _persistent_blocked_cells,
    _terminal_egress_replacement_robot_ids,
)
from hmars.simulation.impact_analyzer import ReplanImpact
from hmars.simulation.runtime_reservations import (
    MergedPlanSafetyResult,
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


def test_replan_reservation_boundary_keeps_first_unexecuted_tick() -> None:
    execution_start_time = 5
    retained = _assignment(
        "keep-first-future-tick",
        "r1",
        [(5, 1, 0), (6, 2, 0)],
    )
    context = RuntimeReservationContext.build(
        SchedulePlan(
            plan_id="first-future-tick",
            strategy_name="test",
            assignments=[retained],
        ),
        _store([("r1", 0, 0)], ["keep-first-future-tick"]),
        _map(),
        [],
        affected_task_ids=set(),
        current_time=_reservation_observed_time(execution_start_time),
    )

    assert context.current_time == 4
    assert context.reservation_table.get_robot_position("r1", 5) == Position(
        x=1,
        y=0,
    )
    assert ((0, 0), (1, 0), 5) in context.reservation_table.edge_reservations


def test_runtime_context_retains_only_preserved_physical_charger_bookings() -> None:
    position = Position(x=0, y=0)
    plan = SchedulePlan(
        plan_id="active-charger-calendar",
        strategy_name="test",
        assignments=[
            _assignment("keep", "r1", [(5, 0, 0), (10, 0, 0)]),
            _assignment("replace", "r2", [(5, 0, 0), (10, 0, 0)]),
        ],
        robot_schedules=[
            RobotTaskSequence(
                robot_id="r1",
                task_sequence=["keep"],
                charging_actions=[
                    ChargingAction(
                        planned_start_time=5,
                        planned_end_time=10,
                        battery_before=20,
                        battery_after=70,
                        charging_position=position,
                        charger_id="c1",
                        anchor_task_id="keep",
                    )
                ],
            ),
            RobotTaskSequence(
                robot_id="r2",
                task_sequence=["replace"],
                charging_actions=[
                    ChargingAction(
                        planned_start_time=5,
                        planned_end_time=10,
                        battery_before=20,
                        battery_after=70,
                        charging_position=position,
                        charger_id="c2",
                        anchor_task_id="replace",
                    )
                ],
            ),
        ],
    )
    warehouse_map = _map().model_copy(
        update={"charging_zones": [position]}
    )
    chargers = [
        Charger(charger_id="c1", position=position, charging_rate=10),
        Charger(charger_id="c2", position=position, charging_rate=10),
    ]

    context = RuntimeReservationContext.build(
        plan,
        _store([("r1", 0, 0), ("r2", 0, 0)], ["keep", "replace"]),
        warehouse_map,
        chargers,
        affected_task_ids={"replace"},
        replanned_robot_ids={"r2"},
        current_time=4,
    )

    assert context.charger_id_reservations == {
        ("c1", time_step): {"r1"} for time_step in range(5, 10)
    }
    assert context.resource_capacities[(0, 0)] == 2
    assert context.to_metadata()[
        "physical_charger_reservation_slot_count"
    ] == 5


def test_runtime_context_to_mapf_preserves_colocated_charger_independence() -> None:
    position = Position(x=0, y=0)
    warehouse_map = _map().model_copy(
        update={
            "charging_zones": [position],
            "delivery_points": [Position(x=3, y=0)],
        }
    )
    chargers = [
        Charger(charger_id="c1", position=position, charging_rate=2),
        Charger(charger_id="c2", position=position, charging_rate=2),
    ]
    current = SchedulePlan(
        plan_id="active",
        strategy_name="test",
        assignments=[
            _assignment("keep", "r1", [(5, 0, 0), (15, 0, 0)])
        ],
        robot_schedules=[
            RobotTaskSequence(
                robot_id="r1",
                task_sequence=["keep"],
                charging_actions=[
                    ChargingAction(
                        planned_start_time=5,
                        planned_end_time=15,
                        battery_before=20,
                        battery_after=40,
                        charging_position=position,
                        charger_id="c1",
                        anchor_task_id="keep",
                    )
                ],
            )
        ],
    )
    store = _store(
        [("r1", 0, 0), ("r2", 0, 0)],
        ["keep", "new"],
    )
    context = RuntimeReservationContext.build(
        current,
        store,
        warehouse_map,
        chargers,
        affected_task_ids={"new"},
        replanned_robot_ids={"r2"},
        current_time=4,
        minimum_horizon=80,
    )
    task = Task(
        task_id="new",
        order_id="order-new",
        pickup_location=Position(x=2, y=0),
        delivery_location=Position(x=3, y=0),
        required_payload=1,
        priority=10,
        deadline=100,
    )
    robot = Robot(
        robot_id="r2",
        position=position,
        battery=20,
        max_payload=10,
    )

    def plan_with(charger_id: str) -> ChargingAction:
        local = SchedulePlan(
            plan_id=f"local-{charger_id}",
            strategy_name="test",
            assignments=[
                ScheduleAssignment(
                    task_id=task.task_id,
                    order_id=task.order_id,
                    robot_id=robot.robot_id,
                    planned_start_time=50,
                    planned_end_time=55,
                )
            ],
            robot_schedules=[
                RobotTaskSequence(
                    robot_id=robot.robot_id,
                    task_sequence=[task.task_id],
                    charging_actions=[
                        ChargingAction(
                            planned_start_time=5,
                            planned_end_time=15,
                            battery_before=20,
                            battery_after=40,
                            charging_position=position,
                            charger_id=charger_id,
                            anchor_task_id=task.task_id,
                        )
                    ],
                )
            ],
        )
        planned = PrioritizedMAPFPlanner(
            warehouse_map,
            max_time=120,
            reservation_table=context.reservation_table,
            robot_available_time=context.robot_available_time,
            start_time_floor=5,
            chargers=chargers,
            charger_id_reservations=context.charger_id_reservations,
        ).plan_for_assignments(local, [robot], [task])
        return planned.robot_schedules[0].charging_actions[0]

    same_id = plan_with("c1")
    distinct_id = plan_with("c2")
    assert (same_id.planned_start_time, same_id.planned_end_time) == (15, 25)
    assert (
        distinct_id.planned_start_time,
        distinct_id.planned_end_time,
    ) == (5, 15)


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
        [
            Charger(
                charger_id="c1",
                position=Position(x=0, y=0),
                charging_rate=10,
            )
        ],
        current_time=10,
        movement_energy_rate_per_edge=0.2,
    )

    assert result.feasible is True, result.violations


def test_merged_plan_requires_registered_physical_charger_not_only_map_zone() -> None:
    action = ChargingAction(
        planned_start_time=1,
        planned_end_time=3,
        battery_before=20,
        battery_after=40,
        charging_position=Position(x=0, y=0),
    )
    assignment = _assignment(
        "charge-task",
        "r1",
        [(1, 0, 0), (2, 0, 0), (3, 1, 0)],
    )
    plan = SchedulePlan(
        plan_id="map-zone-without-physical-charger",
        strategy_name="test",
        assignments=[assignment],
        robot_schedules=[
            RobotTaskSequence(
                robot_id="r1",
                task_sequence=["charge-task"],
                charging_actions=[action],
            )
        ],
    )
    warehouse_map = _map().model_copy(
        update={"charging_zones": [Position(x=0, y=0)]}
    )

    result = MergedPlanSafetyValidator().validate(
        plan,
        _store([("r1", 0, 0)], ["charge-task"]),
        warehouse_map,
        [],
        current_time=0,
        movement_energy_rate_per_edge=0.2,
    )

    assert result.feasible is False
    assert "charging_resource_missing" in {
        item["code"] for item in result.violations
    }


def _physical_charging_merged_fixture(
    second_charger_id: str,
) -> tuple[SchedulePlan, RuntimeStateStore, WarehouseMap, list[Charger]]:
    assignments = [
        _assignment("t1", "r1", [(1, 0, 0), (2, 0, 0)]),
        _assignment("t2", "r2", [(1, 0, 0), (2, 0, 0)]),
    ]
    plan = SchedulePlan(
        plan_id="physical-charger-capacity",
        strategy_name="test",
        assignments=assignments,
        robot_schedules=[
            RobotTaskSequence(
                robot_id="r1",
                task_sequence=["t1"],
                charging_actions=[
                    ChargingAction(
                        planned_start_time=1,
                        planned_end_time=3,
                        battery_before=20,
                        battery_after=40,
                        charging_position=Position(x=0, y=0),
                        charger_id="c1",
                    )
                ],
            ),
            RobotTaskSequence(
                robot_id="r2",
                task_sequence=["t2"],
                charging_actions=[
                    ChargingAction(
                        planned_start_time=1,
                        planned_end_time=3,
                        battery_before=20,
                        battery_after=40,
                        charging_position=Position(x=0, y=0),
                        charger_id=second_charger_id,
                    )
                ],
            ),
        ],
    )
    store = RuntimeStateStore(
        [
            RuntimeRobotState(
                robot_id=robot_id,
                position=Position(x=0, y=0),
                battery=20,
                status=RobotStatus.BUSY,
            )
            for robot_id in ("r1", "r2")
        ],
        [
            RuntimeTaskState(task_id=task_id, status=TaskStatus.ASSIGNED)
            for task_id in ("t1", "t2")
        ],
    )
    warehouse_map = _map().model_copy(
        update={"charging_zones": [Position(x=0, y=0)]}
    )
    chargers = [
        Charger(
            charger_id="c1",
            position=Position(x=0, y=0),
            charging_rate=10,
        ),
        Charger(
            charger_id="c2",
            position=Position(x=0, y=0),
            charging_rate=10,
        ),
    ]
    return plan, store, warehouse_map, chargers


def test_merged_plan_separates_shared_cell_and_physical_charger_capacity() -> None:
    distinct = _physical_charging_merged_fixture("c2")
    distinct_result = MergedPlanSafetyValidator().validate(
        *distinct,
        current_time=0,
        terminal_dwell_steps=0,
    )
    same = _physical_charging_merged_fixture("c1")
    same_result = MergedPlanSafetyValidator().validate(
        *same,
        current_time=0,
        terminal_dwell_steps=0,
    )

    assert distinct_result.feasible is True, distinct_result.violations
    assert "charging_resource_id_capacity_conflict" not in {
        item["code"] for item in distinct_result.violations
    }
    assert same_result.feasible is False
    assert "charging_resource_id_capacity_conflict" in {
        item["code"] for item in same_result.violations
    }


def test_merged_plan_rejects_registered_charger_outside_map_zone() -> None:
    plan, store, _, chargers = _physical_charging_merged_fixture("c2")

    result = MergedPlanSafetyValidator().validate(
        plan,
        store,
        _map(),
        chargers,
        current_time=0,
        terminal_dwell_steps=0,
    )

    assert "charging_resource_not_registered_on_map" in {
        item["code"] for item in result.violations
    }


def test_charging_only_schedule_is_not_skipped_by_merged_validation() -> None:
    action = ChargingAction(
        planned_start_time=1,
        planned_end_time=3,
        battery_before=20,
        battery_after=40,
        charging_position=Position(x=0, y=0),
        charger_id="c1",
    )
    plan = SchedulePlan(
        plan_id="charging-only",
        strategy_name="test",
        assignments=[],
        robot_schedules=[
            RobotTaskSequence(
                robot_id="r1",
                charging_actions=[action],
                route=[
                    PathStep(t=1, position=Position(x=0, y=0)),
                    PathStep(t=2, position=Position(x=0, y=0)),
                ],
            )
        ],
    )
    store = RuntimeStateStore(
        [
            RuntimeRobotState(
                robot_id="r1",
                position=Position(x=0, y=0),
                battery=20,
                status=RobotStatus.CHARGING,
            )
        ],
        [],
    )
    warehouse_map = _map().model_copy(
        update={"charging_zones": [Position(x=0, y=0)]}
    )

    result = MergedPlanSafetyValidator().validate(
        plan,
        store,
        warehouse_map,
        [
            Charger(
                charger_id="c1",
                position=Position(x=0, y=0),
                charging_rate=5,
            )
        ],
        current_time=0,
        terminal_dwell_steps=0,
    )

    assert "charging_duration_insufficient" in {
        item["code"] for item in result.violations
    }


def test_ongoing_charge_uses_observed_battery_without_rechecking_declared_start() -> None:
    action = ChargingAction(
        planned_start_time=0,
        planned_end_time=3,
        battery_before=20,
        battery_after=40,
        charging_position=Position(x=0, y=0),
        charger_id="c1",
    )
    plan = SchedulePlan(
        plan_id="ongoing-charge",
        strategy_name="test",
        assignments=[
            _assignment("t1", "r1", [(1, 0, 0), (2, 0, 0)])
        ],
        robot_schedules=[
            RobotTaskSequence(
                robot_id="r1",
                task_sequence=["t1"],
                charging_actions=[action],
            )
        ],
    )
    store = RuntimeStateStore(
        [
            RuntimeRobotState(
                robot_id="r1",
                position=Position(x=0, y=0),
                battery=25,
                status=RobotStatus.CHARGING,
            )
        ],
        [RuntimeTaskState(task_id="t1", status=TaskStatus.ASSIGNED)],
    )
    warehouse_map = _map().model_copy(
        update={"charging_zones": [Position(x=0, y=0)]}
    )

    result = MergedPlanSafetyValidator().validate(
        plan,
        store,
        warehouse_map,
        [
            Charger(
                charger_id="c1",
                position=Position(x=0, y=0),
                charging_rate=10,
            )
        ],
        current_time=0,
        terminal_dwell_steps=0,
    )

    assert "charging_battery_before_mismatch" not in {
        item["code"] for item in result.violations
    }


def test_merged_plan_rejects_future_zero_duration_charge() -> None:
    plan = SchedulePlan(
        plan_id="invalid-charge-window",
        strategy_name="test",
        assignments=[],
        robot_schedules=[
            RobotTaskSequence(
                robot_id="r1",
                charging_actions=[
                    ChargingAction(
                        planned_start_time=1,
                        planned_end_time=1,
                        battery_before=20,
                        battery_after=40,
                        charging_position=Position(x=0, y=0),
                        charger_id="c1",
                    )
                ],
            )
        ],
    )
    store = _store([("r1", 0, 0)], [])
    warehouse_map = _map().model_copy(
        update={"charging_zones": [Position(x=0, y=0)]}
    )

    result = MergedPlanSafetyValidator().validate(
        plan,
        store,
        warehouse_map,
        [
            Charger(
                charger_id="c1",
                position=Position(x=0, y=0),
                charging_rate=10,
            )
        ],
        current_time=0,
        terminal_dwell_steps=0,
    )

    assert "invalid_charging_interval" in {
        item["code"] for item in result.violations
    }


def test_energy_preview_counts_idle_gap_before_first_future_path() -> None:
    plan = SchedulePlan(
        plan_id="idle-gap-energy",
        strategy_name="test",
        assignments=[
            _assignment("t1", "r1", [(3, 0, 0), (4, 1, 0)])
        ],
    )
    store = RuntimeStateStore(
        [
            RuntimeRobotState(
                robot_id="r1",
                position=Position(x=0, y=0),
                battery=0.1,
                status=RobotStatus.BUSY,
            )
        ],
        [RuntimeTaskState(task_id="t1", status=TaskStatus.ASSIGNED)],
    )

    result = MergedPlanSafetyValidator().validate(
        plan,
        store,
        _map(),
        [],
        current_time=0,
        terminal_dwell_steps=0,
        movement_energy_rate_per_edge=0,
        idle_energy_rate_per_step=0.1,
    )

    assert "energy_execution_infeasible" in {
        item["code"] for item in result.violations
    }


def test_current_tick_plan_sample_does_not_override_observed_runtime_origin() -> None:
    plan = SchedulePlan(
        plan_id="consumed-current-tick",
        strategy_name="test",
        assignments=[
            _assignment("t1", "r1", [(0, 7, 7), (1, 0, 0)])
        ],
    )

    result = MergedPlanSafetyValidator().validate(
        plan,
        _store([("r1", 0, 0)], ["t1"]),
        _map(),
        [],
        current_time=0,
        blocked_cells={(7, 7)},
        terminal_dwell_steps=0,
    )

    codes = {item["code"] for item in result.violations}
    assert "blocked_cell_traversal" not in codes
    assert "runtime_start_discontinuity" not in codes


def test_terminal_egress_cannot_hide_motion_inside_future_time_gap() -> None:
    egress = TerminalEgressPlan(
        egress_id="delayed-egress",
        robot_id="r1",
        after_task_id="finished-task",
        planned_start_time=3,
        planned_end_time=4,
        path=_path("r1", [(3, 1, 0), (4, 2, 0)]),
        destination_id="parking-r1",
        destination_position=Position(x=2, y=0),
        hold_until=4,
        expected_movement_edges=1,
        expected_energy_consumption=0.2,
    )
    plan = SchedulePlan(
        plan_id="delayed-egress-gap",
        strategy_name="test",
        assignments=[],
        robot_schedules=[
            RobotTaskSequence(robot_id="r1", terminal_egress=egress)
        ],
    )

    result = MergedPlanSafetyValidator().validate(
        plan,
        _store([("r1", 0, 0)], []),
        _map(),
        [],
        current_time=0,
        terminal_dwell_steps=0,
    )

    assert "terminal_egress_runtime_start_discontinuity" in {
        item["code"] for item in result.violations
    }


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


def test_path_dependency_closure_replans_downstream_robot_suffix_only() -> None:
    plan = SchedulePlan(
        plan_id="dependency-chain",
        strategy_name="test",
        assignments=[
            _assignment("before", "r1", [(1, 0, 0)]),
            _assignment("affected", "r1", [(2, 1, 0)]),
            _assignment("after", "r1", [(3, 2, 0)]),
            _assignment("independent", "r2", [(2, 0, 1)]),
        ],
    )

    expanded = _expand_path_dependent_suffix(
        plan,
        {"affected"},
        {"before", "affected", "after", "independent"},
    )

    assert expanded == {"affected", "after"}


def test_global_scope_plan_id_and_dual_fingerprints_are_truthful() -> None:
    current = SchedulePlan(
        plan_id="active",
        strategy_name="test",
        assignments=[_assignment("task", "r1", [(1, 0, 0)])],
    )
    local = SchedulePlan(
        plan_id="candidate",
        strategy_name="test",
        assignments=[_assignment("task", "r1", [(2, 0, 0), (3, 1, 0)])],
    )

    merged = _merge_local_plan(
        current,
        local,
        {"task"},
        1,
        paths_are_absolute=True,
        scope_name="global",
    )

    assert "_global_replan_" in merged.plan_id
    assert "_local_replan_" not in merged.plan_id
    assert merged.metrics["runtime_global_replan"] is True
    assert merged.metrics["runtime_local_replan"] is False
    assert len(merged.metrics["schedule_fingerprint"]) == 64
    assert len(merged.metrics["path_fingerprint"]) == 64


def test_persistent_blocked_cells_survive_unrelated_later_event() -> None:
    store = _store([("r1", 0, 0)], ["task"])
    store.blocked_cells.add((1, 2))
    trigger = ReplanTrigger(
        trigger_id="battery-event",
        time_step=10,
        reason="battery deviation",
        metadata={"blocked_cells": [{"x": 3, "y": 4}]},
    )

    assert _persistent_blocked_cells(trigger, store) == {(1, 2), (3, 4)}


def test_task_transfer_replaces_source_and_destination_terminal_egress() -> None:
    def egress(robot_id: str, task_id: str, y: int) -> TerminalEgressPlan:
        path = _path(robot_id, [(5, 2, y), (6, 1, y)])
        return TerminalEgressPlan(
            egress_id=f"egress-{robot_id}-{task_id}",
            robot_id=robot_id,
            after_task_id=task_id,
            planned_start_time=5,
            planned_end_time=6,
            path=path,
            destination_id=f"parking-{robot_id}",
            destination_position=Position(x=1, y=y),
        )

    current = SchedulePlan(
        plan_id="active",
        strategy_name="test",
        assignments=[_assignment("transferred", "r1", [(1, 0, 0), (4, 2, 0)])],
        robot_schedules=[
            RobotTaskSequence(
                robot_id="r1",
                task_sequence=["transferred"],
                terminal_egress=egress("r1", "transferred", 0),
            )
        ],
    )
    local = SchedulePlan(
        plan_id="local",
        strategy_name="test",
        assignments=[_assignment("transferred", "r2", [(2, 0, 1), (4, 2, 1)])],
        robot_schedules=[
            RobotTaskSequence(
                robot_id="r2",
                task_sequence=["transferred"],
                terminal_egress=egress("r2", "transferred", 1),
            )
        ],
    )
    replacement_ids = _terminal_egress_replacement_robot_ids(
        current,
        local,
        {"transferred"},
    )

    merged = _merge_local_plan(
        current,
        local,
        {"transferred"},
        1,
        paths_are_absolute=True,
        terminal_egress_replacement_robot_ids=replacement_ids,
    )
    schedules = {item.robot_id: item for item in merged.robot_schedules}

    assert replacement_ids == {"r1", "r2"}
    assert schedules["r1"].terminal_egress is None
    assert schedules["r2"].terminal_egress is not None
    assert schedules["r2"].terminal_egress.after_task_id == "transferred"


def test_validator_rejects_reassignment_of_already_carried_payload() -> None:
    plan = SchedulePlan(
        plan_id="illegal-handoff",
        strategy_name="test",
        assignments=[_assignment("carried", "r2", [(1, 1, 0)])],
    )
    store = RuntimeStateStore(
        [
            RuntimeRobotState(
                robot_id="r1",
                position=Position(x=0, y=0),
                battery=80,
                status=RobotStatus.BUSY,
            ),
            RuntimeRobotState(
                robot_id="r2",
                position=Position(x=1, y=0),
                battery=80,
                status=RobotStatus.IDLE,
            ),
        ],
        [
            RuntimeTaskState(
                task_id="carried",
                assigned_robot_id="r1",
                status=TaskStatus.RUNNING,
                pickup_done=True,
            )
        ],
    )

    result = MergedPlanSafetyValidator().validate(
        plan,
        store,
        _map(),
        [],
        current_time=0,
    )

    assert result.feasible is False
    assert "carried_task_robot_mismatch" in {
        item["code"] for item in result.violations
    }


def test_execution_preview_detects_hold_collision_hidden_by_ideal_paths() -> None:
    plan = SchedulePlan(
        plan_id="execution-semantic-conflict",
        strategy_name="test",
        assignments=[
            _assignment(
                "delayed",
                "r1",
                [(1, 0, 0), (2, 1, 0), (3, 2, 0)],
            ),
            _assignment(
                "moving",
                "r2",
                [(1, 0, 1), (2, 0, 0), (3, 0, 0)],
            ),
        ],
        metrics={"task_service_start_times": {"delayed": 3, "moving": 1}},
    )
    store = _store(
        [("r1", 0, 0), ("r2", 0, 1)],
        ["delayed", "moving"],
    )

    result = MergedPlanSafetyValidator().validate(
        plan,
        store,
        _map(),
        [],
        current_time=0,
        execution_affected_task_ids={"delayed", "moving"},
    )

    codes = {item["code"] for item in result.violations}
    assert result.feasible is False
    assert "execution_preview_vertex_conflict" in codes
    assert "execution_preview_path_discontinuity" in codes


def test_execution_preview_is_fail_closed_for_every_replan_scope() -> None:
    """All scope labels use the same runtime-semantic acceptance boundary."""

    scopes = {
        "local": "_local_replan_",
        "expanded_local": "_expanded_local_replan_",
        "global": "_global_replan_",
        "global_fallback": "_global_fallback_replan_",
    }
    current = SchedulePlan(
        plan_id="active",
        strategy_name="test",
        assignments=[],
    )
    safe_candidate = SchedulePlan(
        plan_id="safe-candidate",
        strategy_name="test",
        assignments=[
            _assignment("left", "r1", [(1, 0, 0), (2, 1, 0)]),
            _assignment("right", "r2", [(1, 0, 2), (2, 1, 2)]),
        ],
        metrics={"task_service_start_times": {"left": 1, "right": 1}},
    )
    unsafe_candidate = SchedulePlan(
        plan_id="unsafe-candidate",
        strategy_name="test",
        assignments=[
            _assignment("delayed", "r1", [(1, 0, 0), (2, 1, 0), (3, 2, 0)]),
            _assignment("moving", "r2", [(1, 0, 1), (2, 0, 0), (3, 0, 0)]),
        ],
        metrics={"task_service_start_times": {"delayed": 3, "moving": 1}},
    )

    outcomes: dict[str, tuple[bool, bool]] = {}
    for scope_name, expected_id_token in scopes.items():
        safe_store = _store(
            [("r1", 0, 0), ("r2", 0, 2)],
            ["left", "right"],
        )
        safe_plan = _merge_local_plan(
            current,
            safe_candidate,
            {"left", "right"},
            0,
            paths_are_absolute=True,
            scope_name=scope_name,
        )
        safe_result = MergedPlanSafetyValidator().validate(
            safe_plan,
            safe_store,
            _map(),
            [],
            current_time=0,
            execution_affected_task_ids={"left", "right"},
        )

        unsafe_store = _store(
            [("r1", 0, 0), ("r2", 0, 1)],
            ["delayed", "moving"],
        )
        unsafe_plan = _merge_local_plan(
            current,
            unsafe_candidate,
            {"delayed", "moving"},
            0,
            paths_are_absolute=True,
            scope_name=scope_name,
        )
        unsafe_result = MergedPlanSafetyValidator().validate(
            unsafe_plan,
            unsafe_store,
            _map(),
            [],
            current_time=0,
            execution_affected_task_ids={"delayed", "moving"},
        )
        unsafe_codes = {item["code"] for item in unsafe_result.violations}

        assert expected_id_token in safe_plan.plan_id
        assert safe_result.feasible is True, (scope_name, safe_result.violations)
        assert unsafe_result.feasible is False
        assert "execution_preview_vertex_conflict" in unsafe_codes
        outcomes[scope_name] = (safe_result.feasible, unsafe_result.feasible)

    assert outcomes == {
        "local": (True, False),
        "expanded_local": (True, False),
        "global": (True, False),
        "global_fallback": (True, False),
    }


def test_replan_fingerprint_comparison_does_not_treat_missing_as_equal() -> None:
    empty = SchedulePlan(plan_id="empty", strategy_name="test", assignments=[])
    planned = SchedulePlan(
        plan_id="planned",
        strategy_name="test",
        assignments=[_assignment("task", "r1", [(1, 0, 0), (2, 1, 0)])],
    )

    evidence = _fingerprint_comparison(empty, planned)

    assert evidence["fingerprint_comparison"] == "unverifiable"
    assert evidence["fingerprint_verifiable"] is False
    assert evidence["execution_changed"] is False


def test_replan_result_propagates_terminal_egress_replacement_robot_ids(
    monkeypatch,
) -> None:
    current = SchedulePlan(
        plan_id="active",
        strategy_name="test",
        assignments=[_assignment("task", "r1", [(1, 0, 0), (2, 1, 0)])],
    )
    proposed = SchedulePlan(
        plan_id="proposed",
        strategy_name="test",
        assignments=[_assignment("task", "r2", [(1, 0, 1), (2, 1, 1)])],
        metrics={
            "runtime_terminal_egress_replacement_robot_ids": ["r1", "r2"]
        },
    )
    store = _store([("r1", 0, 0), ("r2", 0, 1)], ["task"])
    store.get_task("task").assigned_robot_id = "r1"
    state = WarehouseState(
        warehouse_map=_map(),
        orders=[],
        robots=[],
        shelves=[],
        chargers=[],
        items=[],
    )
    trigger = ReplanTrigger(
        trigger_id="transfer-trigger",
        event_id="transfer-event",
        time_step=0,
        reason="task transfer",
        affected_robot_ids=["r1"],
        affected_task_ids=["task"],
    )

    class Context:
        @staticmethod
        def to_metadata() -> dict:
            return {}

    service = ReplanService(config=ReplanConfig(policy="local_safe"))
    monkeypatch.setattr(
        service.impact_analyzer,
        "analyze",
        lambda *args, **kwargs: ReplanImpact(
            affected_task_ids=("task",),
            affected_robot_ids=("r1",),
            candidate_robot_ids=("r1", "r2"),
            reason="test",
        ),
    )
    monkeypatch.setattr(
        service,
        "_attempt_replan",
        lambda **kwargs: {
            "trace": {"scope": "local", "accepted": True},
            "new_plan": proposed,
            "local_plan": proposed,
            "validation": MergedPlanSafetyResult(feasible=True),
            "reservation_context": Context(),
            "affected_egress_robot_ids": ["r1", "r2"],
        },
    )

    result = service.replan(
        trigger,
        state,
        current,
        store,
        list(store.tasks.values()),
    )

    assert result.success is True
    assert result.metadata["affected_egress_robot_ids"] == ["r1", "r2"]
