"""Physical charger-rate propagation through the path-planning pipeline."""

from __future__ import annotations

import pytest

from hmars.algorithms.cbs_planner import CBSPlanner
from hmars.algorithms.charging_physics import required_charging_steps
from hmars.algorithms.mapf_prioritized import PrioritizedMAPFPlanner
from hmars.algorithms.path_planning_service import (
    PathPlanningConfig,
    PathPlanningService,
)
from hmars.algorithms.reservation_table import ReservationTable
from hmars.algorithms.rhcr_planner import RHCRPlanner
from hmars.core.enums import ChargerStatus
from hmars.core.exceptions import PathPlanningError
from hmars.core.models import (
    Charger,
    ChargingAction,
    Position,
    Robot,
    RobotTaskSequence,
    ScheduleAssignment,
    SchedulePlan,
    Task,
    WarehouseMap,
)
from hmars.mcp_tools.path_planner_tool import PathPlannerTool


def _warehouse_map() -> WarehouseMap:
    return WarehouseMap(
        width=6,
        height=4,
        obstacles=[],
        narrow_aisles=[],
        workstations=[],
        delivery_points=[Position(x=3, y=0)],
        charging_zones=[Position(x=0, y=0)],
        congestion_zones=[],
        metadata={
            "terminal_parking": {
                "bays": [
                    {
                        "parking_id": "parking-r1",
                        "position": {"x": 5, "y": 3},
                    }
                ]
            }
        },
    )


def _robot(battery: float = 62.4) -> Robot:
    return Robot(
        robot_id="r1",
        position=Position(x=0, y=0),
        battery=battery,
        max_payload=10,
    )


def _task() -> Task:
    return Task(
        task_id="t1",
        order_id="o1",
        pickup_location=Position(x=2, y=0),
        delivery_location=Position(x=3, y=0),
        required_payload=1,
        priority=10,
        deadline=200,
    )


def _charger(rate: float = 1.5) -> Charger:
    return Charger(
        charger_id="c1",
        position=Position(x=0, y=0),
        charging_rate=rate,
    )


def _plan(
    *,
    before: float = 62.4,
    after: float = 90,
    declared_start: int = 0,
    declared_end: int = 28,
    charger_id: str | None = "c1",
) -> SchedulePlan:
    task = _task()
    return SchedulePlan(
        plan_id="physical-rate-plan",
        strategy_name="test",
        assignments=[
            ScheduleAssignment(
                task_id=task.task_id,
                order_id=task.order_id,
                robot_id="r1",
                planned_start_time=60,
                planned_end_time=65,
            )
        ],
        robot_schedules=[
            RobotTaskSequence(
                robot_id="r1",
                task_sequence=[task.task_id],
                charging_actions=[
                    ChargingAction(
                        planned_start_time=declared_start,
                        planned_end_time=declared_end,
                        battery_before=before,
                        battery_after=after,
                        charging_position=Position(x=0, y=0),
                        charger_id=charger_id,
                        anchor_task_id=task.task_id,
                    )
                ],
            )
        ],
    )


def _planned_action(plan: SchedulePlan) -> ChargingAction:
    return plan.robot_schedules[0].charging_actions[0]


def test_frozen_rate_case_62_4_to_90_at_1_5_requires_19_steps() -> None:
    planned = PrioritizedMAPFPlanner(
        _warehouse_map(),
        max_time=120,
        chargers=[_charger(1.5)],
    ).plan_for_assignments(_plan(), [_robot()], [_task()])

    action = _planned_action(planned)
    assert action.battery_before == 62.4
    assert action.planned_end_time - action.planned_start_time == 19
    evidence = planned.metrics["charging_approach_energy_adjustments"][0]
    assert evidence["charger_id"] == "c1"
    assert evidence["charging_rate"] == 1.5
    assert evidence["required_charging_steps"] == 19


def test_physical_duration_shrink_ignores_conflict_beyond_new_interval() -> None:
    reservation = ReservationTable()
    reservation.reserve_stationary_interval(
        "blocking-robot",
        Position(x=0, y=0),
        5,
        10,
    )
    planned = PrioritizedMAPFPlanner(
        _warehouse_map(),
        max_time=120,
        reservation_table=reservation,
        chargers=[_charger(10)],
    ).plan_for_assignments(
        _plan(before=20, after=40, declared_end=20),
        [_robot(20)],
        [_task()],
    )

    action = _planned_action(planned)
    assert (action.planned_start_time, action.planned_end_time) == (0, 2)


def test_physical_duration_expansion_retries_after_capacity_conflict() -> None:
    reservation = ReservationTable()
    reservation.reserve_stationary_interval(
        "blocking-robot",
        Position(x=0, y=0),
        5,
        10,
    )
    planned = PrioritizedMAPFPlanner(
        _warehouse_map(),
        max_time=120,
        reservation_table=reservation,
        chargers=[_charger(2)],
    ).plan_for_assignments(
        _plan(before=20, after=40, declared_end=2),
        [_robot(20)],
        [_task()],
    )

    action = _planned_action(planned)
    assert action.planned_start_time > 10
    assert action.planned_end_time - action.planned_start_time == (
        required_charging_steps(
            action.battery_before,
            action.battery_after,
            2,
        )
    )


def test_mapf_capacity_counts_co_located_available_physical_chargers() -> None:
    planner = PrioritizedMAPFPlanner(
        _warehouse_map(),
        chargers=[
            _charger(),
            Charger(
                charger_id="c2",
                position=Position(x=0, y=0),
                charging_rate=2,
            ),
        ],
    )
    assert planner._planning_resource_capacities()[(0, 0)] == 2


def test_mapf_reserves_colocated_physical_charger_ids_independently() -> None:
    chargers = [
        _charger(2),
        Charger(
            charger_id="c2",
            position=Position(x=0, y=0),
            charging_rate=2,
        ),
    ]

    def make_case(charger_ids: tuple[str, str]):
        tasks = [
            Task(
                task_id=f"t{index}",
                order_id=f"o{index}",
                pickup_location=Position(x=2, y=index - 1),
                delivery_location=Position(x=3, y=index - 1),
                required_payload=1,
                priority=10,
                deadline=200,
            )
            for index in (1, 2)
        ]
        robots = [
            Robot(
                robot_id=f"r{index}",
                position=Position(x=0, y=0),
                battery=20,
                max_payload=10,
            )
            for index in (1, 2)
        ]
        plan = SchedulePlan(
            plan_id="two-robot-physical-rate-plan",
            strategy_name="test",
            assignments=[
                ScheduleAssignment(
                    task_id=task.task_id,
                    order_id=task.order_id,
                    robot_id=robot.robot_id,
                    planned_start_time=60,
                    planned_end_time=65,
                )
                for task, robot in zip(tasks, robots)
            ],
            robot_schedules=[
                RobotTaskSequence(
                    robot_id=robot.robot_id,
                    task_sequence=[task.task_id],
                    charging_actions=[
                        ChargingAction(
                            planned_start_time=0,
                            planned_end_time=10,
                            battery_before=20,
                            battery_after=40,
                            charging_position=Position(x=0, y=0),
                            charger_id=charger_id,
                            anchor_task_id=task.task_id,
                        )
                    ],
                )
                for task, robot, charger_id in zip(
                    tasks,
                    robots,
                    charger_ids,
                )
            ],
        )
        return PrioritizedMAPFPlanner(
            _warehouse_map(),
            max_time=160,
            chargers=chargers,
        ).plan_for_assignments(plan, robots, tasks)

    distinct = make_case(("c1", "c2"))
    repeated = make_case(("c1", "c1"))
    distinct_windows = [
        (
            schedule.charging_actions[0].planned_start_time,
            schedule.charging_actions[0].planned_end_time,
        )
        for schedule in distinct.robot_schedules
    ]
    repeated_windows = [
        (
            schedule.charging_actions[0].planned_start_time,
            schedule.charging_actions[0].planned_end_time,
        )
        for schedule in repeated.robot_schedules
    ]

    assert distinct.metrics["path_failed_count"] == 0
    assert distinct_windows == [(0, 10), (0, 10)]
    assert repeated.metrics["path_failed_count"] == 0
    assert repeated_windows[0] == (0, 10)
    assert repeated_windows[1][0] >= repeated_windows[0][1]


def test_mapf_copies_retained_charger_id_reservations_without_reducing_cell_capacity() -> None:
    chargers = [
        _charger(2),
        Charger(
            charger_id="c2",
            position=Position(x=0, y=0),
            charging_rate=2,
        ),
    ]
    retained = {
        ("c1", time_step): {"retained-robot"}
        for time_step in range(0, 10)
    }
    c1_planner = PrioritizedMAPFPlanner(
        _warehouse_map(),
        max_time=160,
        chargers=chargers,
        charger_id_reservations=retained,
    )
    # Initial service reservations are caller-owned evidence.  Mutating them
    # after construction must not alter the planner's authoritative snapshot.
    retained[("c1", 0)].clear()
    same_id = c1_planner.plan_for_assignments(
        _plan(
            before=20,
            after=40,
            declared_start=0,
            declared_end=10,
            charger_id="c1",
        ),
        [_robot(20)],
        [_task()],
    )
    distinct_id = PrioritizedMAPFPlanner(
        _warehouse_map(),
        max_time=160,
        chargers=chargers,
        charger_id_reservations={
            ("c1", time_step): {"retained-robot"}
            for time_step in range(0, 10)
        },
    ).plan_for_assignments(
        _plan(
            before=20,
            after=40,
            declared_start=0,
            declared_end=10,
            charger_id="c2",
        ),
        [_robot(20)],
        [_task()],
    )

    same_action = _planned_action(same_id)
    distinct_action = _planned_action(distinct_id)
    assert (same_action.planned_start_time, same_action.planned_end_time) == (
        10,
        20,
    )
    assert (
        distinct_action.planned_start_time,
        distinct_action.planned_end_time,
    ) == (0, 10)
    assert same_id.metrics[
        "initial_physical_charger_reservation_slot_count"
    ] == 10
    assert distinct_id.metrics[
        "initial_physical_charger_reservation_slot_count"
    ] == 10


def test_authoritative_empty_registry_fails_closed_but_none_is_legacy() -> None:
    modern = PrioritizedMAPFPlanner(
        _warehouse_map(),
        max_time=120,
        chargers=[],
    ).plan_for_assignments(_plan(), [_robot()], [_task()])
    assert modern.metrics["path_failed_count"] == 1
    assert any(
        "physical charger registry is empty" in item.lower()
        for item in modern.violations
    )

    legacy = PrioritizedMAPFPlanner(
        _warehouse_map(),
        max_time=120,
        chargers=None,
    ).plan_for_assignments(
        _plan(declared_end=7, charger_id=None),
        [_robot()],
        [_task()],
    )
    action = _planned_action(legacy)
    assert action.planned_end_time - action.planned_start_time == 7


def test_legacy_position_uses_unique_physical_rate_but_ambiguity_fails() -> None:
    uniquely_resolved = PrioritizedMAPFPlanner(
        _warehouse_map(),
        max_time=120,
        chargers=[_charger(1.5)],
    ).plan_for_assignments(
        _plan(charger_id=None),
        [_robot()],
        [_task()],
    )
    action = _planned_action(uniquely_resolved)
    assert action.planned_end_time - action.planned_start_time == 19
    evidence = uniquely_resolved.metrics[
        "charging_approach_energy_adjustments"
    ][0]
    assert evidence["charging_resource_binding_source"] == (
        "legacy_unique_position"
    )

    ambiguous = PrioritizedMAPFPlanner(
        _warehouse_map(),
        max_time=120,
        chargers=[
            _charger(1.5),
            Charger(
                charger_id="c2",
                position=Position(x=0, y=0),
                charging_rate=2,
            ),
        ],
    ).plan_for_assignments(
        _plan(charger_id=None),
        [_robot()],
        [_task()],
    )
    assert ambiguous.metrics["path_failed_count"] == 1
    assert any(
        "exactly one" in item
        for item in ambiguous.violations
    )

    mixed_status_ambiguous = PrioritizedMAPFPlanner(
        _warehouse_map(),
        max_time=120,
        chargers=[
            _charger(1.5),
            Charger(
                charger_id="c-fault",
                position=Position(x=0, y=0),
                charging_rate=9,
                status=ChargerStatus.FAULT,
            ),
        ],
    ).plan_for_assignments(
        _plan(charger_id=None),
        [_robot()],
        [_task()],
    )
    assert mixed_status_ambiguous.metrics["path_failed_count"] == 1
    assert any(
        "exactly one" in item
        for item in mixed_status_ambiguous.violations
    )


@pytest.mark.parametrize("after", [62.4, 60.0])
def test_modern_zero_or_negative_gain_fails_closed(after: float) -> None:
    planned = PrioritizedMAPFPlanner(
        _warehouse_map(),
        max_time=120,
        chargers=[_charger(1.5)],
    ).plan_for_assignments(
        _plan(before=62.4, after=after),
        [_robot()],
        [_task()],
    )
    assert planned.metrics["path_failed_count"] == 1
    assert any(
        "physical charging" in item.lower()
        or "charging_negative_gain" in item
        for item in planned.violations
    )


def test_cbs_and_rhcr_forward_physical_rate_to_prioritized_planner() -> None:
    cbs = CBSPlanner(
        _warehouse_map(),
        max_time=120,
        chargers=[_charger(1.5)],
    ).plan_for_assignments(_plan(), [_robot()], [_task()])
    assert cbs.metrics["planner_name"] == "cbs"
    assert cbs.metrics["fallback_used"] is True
    assert "does not model charging actions" in cbs.metrics["fallback_reason"]
    assert (
        _planned_action(cbs).planned_end_time
        - _planned_action(cbs).planned_start_time
    ) == 19

    rhcr = RHCRPlanner(
        _warehouse_map(),
        max_time=120,
        chargers=[_charger(1.5)],
    ).plan_for_assignments(_plan(), [_robot()], [_task()])
    assert rhcr.metrics["planner_name"] == "rhcr"
    assert (
        _planned_action(rhcr).planned_end_time
        - _planned_action(rhcr).planned_start_time
    ) == 19


def test_astar_single_rejects_charge_bearing_plan() -> None:
    service = PathPlanningService(
        PathPlanningConfig(planner_name="astar_single")
    )
    with pytest.raises(PathPlanningError, match="does not support"):
        service.plan_paths(
            _plan(),
            [_robot()],
            [_task()],
            _warehouse_map(),
            chargers=[_charger()],
        )


def test_path_planner_tool_preserves_none_vs_authoritative_chargers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: list[list[Charger] | None] = []

    def capture(
        self,
        schedule_plan,
        robots,
        tasks,
        warehouse_map,
        chargers=None,
    ):
        observed.append(chargers)
        return schedule_plan

    monkeypatch.setattr(PathPlanningService, "plan_paths", capture)
    base_payload = {
        "plans": [_plan().model_dump(mode="json")],
        "robots": [_robot().model_dump(mode="json")],
        "tasks": [_task().model_dump(mode="json")],
        "warehouse_map": _warehouse_map().model_dump(mode="json"),
        "save_result": False,
    }
    tool = PathPlannerTool()
    tool._run(base_payload)
    tool._run(
        {
            **base_payload,
            "chargers": [_charger().model_dump(mode="json")],
        }
    )

    assert observed[0] is None
    assert observed[1] is not None
    assert observed[1][0].charger_id == "c1"
