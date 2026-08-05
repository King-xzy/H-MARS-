"""Focused MRTA tests for physical charger identity and rate semantics."""

from __future__ import annotations

from hmars.algorithms.task_allocator import (
    TaskAllocationConfig,
    TaskAllocator,
    _ChargingResourceCalendar,
)
from hmars.algorithms.charger_selection import rank_reachable_chargers
from hmars.core.enums import ChargerStatus, RobotStatus
from hmars.core.models import Charger, Position, Robot, Task, TaskWave, WarehouseMap


def _map(
    charging_zones: list[Position],
    *,
    width: int = 10,
    height: int = 3,
    obstacles: list[Position] | None = None,
) -> WarehouseMap:
    return WarehouseMap(
        width=width,
        height=height,
        obstacles=obstacles or [],
        narrow_aisles=[],
        workstations=[],
        delivery_points=[Position(x=2, y=0)],
        charging_zones=charging_zones,
        congestion_zones=[],
    )


def _robot(*, battery: float = 20.0, position: Position | None = None) -> Robot:
    return Robot(
        robot_id="robot-1",
        position=position or Position(x=0, y=0),
        battery=battery,
        max_payload=10,
        status=RobotStatus.IDLE,
    )


def _wave() -> TaskWave:
    return TaskWave(
        wave_id="wave-1",
        tasks=[
            Task(
                task_id="task-1",
                order_id="order-1",
                pickup_location=Position(x=1, y=0),
                delivery_location=Position(x=2, y=0),
                required_payload=1,
                priority=1,
                deadline=200,
            )
        ],
        strategy="test",
        created_time=0,
    )


def _allocator() -> TaskAllocator:
    return TaskAllocator(TaskAllocationConfig(strategies=["nearest_greedy"]))


def _all_actions(plan):
    return [
        action
        for schedule in plan.robot_schedules
        for action in schedule.charging_actions
    ]


def test_mrta_rate_two_models_eighty_to_ninety_as_five_steps() -> None:
    """The MRTA estimate must use the shared physical ceiling arithmetic."""

    position = Position(x=0, y=0)
    warehouse_map = _map([position])
    charger = Charger(
        charger_id="charger-rate-2",
        position=position,
        charging_rate=2.0,
    )
    audit: list[dict] = []

    action = TaskAllocator._schedule_charging_action(
        robot=_robot(battery=80.0, position=position),
        earliest_departure=0,
        target_battery=90.0,
        warehouse_map=warehouse_map,
        calendar=_ChargingResourceCalendar.from_warehouse_map(
            warehouse_map,
            [charger],
        ),
        chargers=[charger],
        audit_records=audit,
        reason="test physical rate",
    )

    assert action is not None
    assert action.charger_id == "charger-rate-2"
    assert action.planned_end_time - action.planned_start_time == 5
    assert len(audit) == 1
    assert audit[0]["charging_rate"] == 2.0
    assert audit[0]["mrta_estimated_required_charging_steps"] == 5
    assert audit[0]["duration_stage"] == "mrta_pre_path_estimate"
    assert audit[0]["final_duration_authority"] == (
        "mapf_post_approach_battery_recalculation"
    )


def test_mrta_physical_selection_filters_registry_status_and_reachability() -> None:
    """Only available, map-registered, statically reachable chargers compete."""

    origin = Position(x=0, y=1)
    shared = Position(x=1, y=1)
    occupied = Position(x=0, y=2)
    unreachable = Position(x=5, y=1)
    wall = [Position(x=3, y=y) for y in range(3)]
    warehouse_map = _map(
        [shared, occupied, unreachable],
        width=7,
        obstacles=wall,
    )
    chargers = [
        Charger(
            charger_id="charger-z",
            position=shared,
            charging_rate=2.0,
        ),
        Charger(
            charger_id="charger-a",
            position=shared,
            charging_rate=2.0,
        ),
        Charger(
            charger_id="charger-occupied",
            position=occupied,
            charging_rate=8.0,
            status=ChargerStatus.OCCUPIED,
        ),
        Charger(
            charger_id="charger-unreachable",
            position=unreachable,
            charging_rate=9.0,
        ),
        Charger(
            charger_id="charger-not-map-registered",
            position=Position(x=1, y=0),
            charging_rate=10.0,
        ),
    ]
    audit: list[dict] = []

    action = TaskAllocator._schedule_charging_action(
        robot=_robot(position=origin),
        earliest_departure=0,
        target_battery=90.0,
        warehouse_map=warehouse_map,
        calendar=_ChargingResourceCalendar.from_warehouse_map(
            warehouse_map,
            chargers,
        ),
        chargers=chargers,
        audit_records=audit,
        reason="test deterministic eligibility",
    )

    assert action is not None
    assert action.charger_id == "charger-a"
    assert action.charging_position == shared
    assert audit[0]["eligible_charger_count"] == 2
    assert audit[0]["static_path_distance"] == 1
    assert audit[0]["eligibility_policy"] == (
        "available_registered_reachable_static_astar_v1"
    )


def test_mrta_heterogeneous_rates_use_explicit_earliest_finish_policy() -> None:
    """MRTA rate-aware selection is distinct from the Agent nearest policy."""

    near = Charger(
        charger_id="charger-near-slow",
        position=Position(x=1, y=0),
        charging_rate=1.0,
    )
    far = Charger(
        charger_id="charger-far-fast",
        position=Position(x=6, y=0),
        charging_rate=10.0,
    )
    warehouse_map = _map([near.position, far.position])
    plan = _allocator().allocate_waves(
        [_wave()],
        [_robot()],
        warehouse_map,
        [near, far],
    )[0]

    actions = _all_actions(plan)
    audit = plan.metrics["mrta_charging_action_audit"]
    assert len(actions) == 1
    assert actions[0].charger_id == "charger-far-fast"
    assert actions[0].planned_end_time - actions[0].planned_start_time == 7
    assert audit[0]["charging_rate"] == 10.0
    assert audit[0]["static_path_distance"] == 6
    assert audit[0]["selection_policy"] == (
        "mrta_earliest_estimated_finish_physical_rate_v1"
    )
    assert audit[0]["final_duration_authority"] == (
        "mapf_post_approach_battery_recalculation"
    )


def test_empty_physical_registry_fails_closed_without_fake_charge() -> None:
    """An explicit empty registry must not be replaced by a map-zone fiction."""

    warehouse_map = _map([Position(x=0, y=0)])
    plan = _allocator().allocate_waves(
        [_wave()],
        [_robot()],
        warehouse_map,
        [],
    )[0]

    assert _all_actions(plan) == []
    assert plan.metrics["mrta_charging_resource_mode"] == (
        "authoritative_empty_registry"
    )
    assert plan.metrics["mrta_physical_charging_action_count"] == 0
    assert plan.metrics["mrta_charging_action_audit"][0]["reason"] == (
        "authoritative_charger_registry_empty"
    )


def test_omitted_registry_preserves_legacy_interval_without_physical_claim() -> None:
    """Legacy callers retain map-zone behavior but never invent a charger ID."""

    warehouse_map = _map([Position(x=0, y=0)])
    plan = _allocator().allocate_waves(
        [_wave()],
        [_robot()],
        warehouse_map,
    )[0]

    actions = _all_actions(plan)
    assert len(actions) == 1
    assert actions[0].charger_id is None
    assert plan.metrics["mrta_charging_resource_mode"] == "legacy_map_only"
    assert plan.metrics["mrta_physical_charger_registry_authoritative"] is False
    assert plan.metrics["mrta_physical_charging_action_count"] == 0
    assert plan.metrics["mrta_legacy_charging_action_count"] == 1
    assert plan.metrics["mrta_charging_action_audit"][0][
        "physical_rate_validated"
    ] is False


def test_mrta_separates_colocated_cell_capacity_from_charger_identity() -> None:
    """Two co-located devices are concurrent, but one ID is never doubled."""

    position = Position(x=0, y=0)
    warehouse_map = _map([position])
    chargers = [
        Charger(charger_id="c1", position=position, charging_rate=2),
        Charger(charger_id="c2", position=position, charging_rate=2),
    ]
    calendar = _ChargingResourceCalendar.from_warehouse_map(
        warehouse_map,
        chargers,
    )
    candidates = rank_reachable_chargers(
        position,
        chargers,
        warehouse_map,
    )

    first = calendar.reserve_physical_earliest(
        origin=position,
        candidates=candidates,
        earliest_departure=0,
        battery_before=20,
        target_battery=40,
    )
    second = calendar.reserve_physical_earliest(
        origin=position,
        candidates=candidates,
        earliest_departure=0,
        battery_before=20,
        target_battery=40,
    )

    assert first is not None and second is not None
    assert (first[0].charger.charger_id, first[1], first[2]) == (
        "c1",
        0,
        10,
    )
    assert (second[0].charger.charger_id, second[1], second[2]) == (
        "c2",
        0,
        10,
    )
