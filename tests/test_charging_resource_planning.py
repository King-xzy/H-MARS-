"""Regression tests for executable, capacity-aware planned charging."""

from __future__ import annotations

import pytest

from hmars.algorithms.hard_constraint_validator import HardConstraintValidator
from hmars.algorithms.mapf_prioritized import PrioritizedMAPFPlanner
from hmars.algorithms.task_allocator import TaskAllocationConfig, TaskAllocator
from hmars.core.enums import RobotStatus, TaskStatus
from hmars.core.exceptions import PathPlanningError
from hmars.core.models import (
    BatteryPoint,
    Charger,
    ChargingAction,
    GlobalSchedulePlan,
    GlobalTaskRecord,
    PathStep,
    Position,
    Robot,
    RobotPath,
    RobotTaskSequence,
    ScheduleAssignment,
    SchedulePlan,
    Task,
    TaskWave,
    WarehouseMap,
    WarehouseState,
)
from hmars.simulation.execution_engine import ExecutionEngine
from hmars.simulation.runtime_state import RuntimeStateBuilder, RuntimeStateStore
from hmars.simulation.simulation_metrics import SimulationMetricsCalculator


def _warehouse_map(charging_zones: list[Position]) -> WarehouseMap:
    return WarehouseMap(
        width=10,
        height=6,
        obstacles=[],
        narrow_aisles=[],
        workstations=[],
        delivery_points=[],
        charging_zones=charging_zones,
        congestion_zones=[],
    )


def _task(task_id: str, y: int) -> Task:
    return Task(
        task_id=task_id,
        order_id=f"order-{task_id}",
        pickup_location=Position(x=3, y=y),
        delivery_location=Position(x=5, y=y),
        required_payload=1,
        priority=1,
        deadline=200,
    )


def _robot(robot_id: str, y: int, battery: float = 20) -> Robot:
    return Robot(
        robot_id=robot_id,
        position=Position(x=0, y=y),
        battery=battery,
        max_payload=10,
        status=RobotStatus.IDLE,
    )


def test_allocator_serializes_one_charger_and_reassigns_when_two_exist() -> None:
    """The shared calendar must serialize capacity one and use a free peer."""

    robots = [_robot("r1", 1), _robot("r2", 2)]
    wave = TaskWave(
        wave_id="wave",
        tasks=[_task("t1", 1), _task("t2", 2)],
        strategy="test",
        created_time=0,
    )
    allocator = TaskAllocator(
        TaskAllocationConfig(strategies=["nearest_greedy"])
    )

    serialized = allocator.allocate_waves(
        [wave],
        robots,
        _warehouse_map([Position(x=0, y=0)]),
    )[0]
    serialized_actions = sorted(
        (
            action
            for schedule in serialized.robot_schedules
            for action in schedule.charging_actions
        ),
        key=lambda action: action.planned_start_time,
    )

    assert len(serialized_actions) == 2
    assert (
        serialized_actions[0].planned_end_time
        <= serialized_actions[1].planned_start_time
    )

    reassigned = allocator.allocate_waves(
        [wave],
        robots,
        _warehouse_map([Position(x=0, y=0), Position(x=6, y=0)]),
    )[0]
    used_positions = {
        (action.charging_position.x, action.charging_position.y)
        for schedule in reassigned.robot_schedules
        for action in schedule.charging_actions
        if action.charging_position is not None
    }

    assert used_positions == {(0, 0), (6, 0)}


def test_adjacent_charging_intervals_are_half_open() -> None:
    """Adjacent [start, end) reservations do not share the boundary sample."""

    charger_position = Position(x=8, y=5)
    warehouse_map = _warehouse_map([charger_position])
    tasks = [_task("t1", 1), _task("t2", 2)]
    robots = [_robot("r1", 1, 100), _robot("r2", 2, 100)]
    assignments = [
        ScheduleAssignment(
            task_id=task.task_id,
            order_id=task.order_id,
            robot_id=robot.robot_id,
            planned_start_time=0,
            planned_end_time=2,
            path=RobotPath(
                robot_id=robot.robot_id,
                path=[
                    PathStep(t=0, position=Position(x=0, y=index)),
                    PathStep(t=1, position=Position(x=1, y=index)),
                    PathStep(t=2, position=Position(x=2, y=index)),
                ],
                distance=2,
                estimated_time=2,
            ),
        )
        for index, (task, robot) in enumerate(zip(tasks, robots), start=1)
    ]
    context = {
        "tasks": tasks,
        "robots": robots,
        "warehouse_map": warehouse_map,
        "chargers": [Charger(charger_id="c1", position=charger_position)],
    }

    def validate(second_start: int):
        return HardConstraintValidator().validate(
            SchedulePlan(
                plan_id=f"half-open-{second_start}",
                strategy_name="test",
                assignments=assignments,
                robot_schedules=[
                    RobotTaskSequence(
                        robot_id="r1",
                        charging_actions=[
                            ChargingAction(
                                planned_start_time=10,
                                planned_end_time=20,
                                battery_before=20,
                                battery_after=30,
                                charging_position=charger_position,
                            )
                        ],
                    ),
                    RobotTaskSequence(
                        robot_id="r2",
                        charging_actions=[
                            ChargingAction(
                                planned_start_time=second_start,
                                planned_end_time=30,
                                battery_before=20,
                                battery_after=30,
                                charging_position=charger_position,
                            )
                        ],
                    ),
                ],
            ),
            context,
        )

    adjacent_codes = {item.code for item in validate(20).hard_violations}
    overlap_codes = {item.code for item in validate(19).hard_violations}

    assert "charging_resource_id_capacity_conflict" not in adjacent_codes
    assert "charging_resource_id_capacity_conflict" in overlap_codes


def test_mapf_loads_shared_facility_capacity() -> None:
    """Two routes may simultaneously use a workstation with capacity two."""

    shared = Position(x=5, y=3)
    warehouse_map = _warehouse_map([]).model_copy(
        update={
            "workstations": [shared],
            "metadata": {
                "facility_capacities": {
                    "workstations": {"5,3": 2},
                }
            },
        }
    )
    robots = [_robot("r1", 1, 100), _robot("r2", 5, 100)]
    tasks = [
        Task(
            task_id=f"t{index}",
            order_id=f"o{index}",
            pickup_location=robot.position,
            delivery_location=shared,
            required_payload=1,
            priority=1,
            deadline=20,
        )
        for index, robot in enumerate(robots, start=1)
    ]
    plan = SchedulePlan(
        plan_id="shared-workstation",
        strategy_name="test",
        assignments=[
            ScheduleAssignment(
                task_id=task.task_id,
                order_id=task.order_id,
                robot_id=robot.robot_id,
                planned_start_time=0,
            )
            for task, robot in zip(tasks, robots)
        ],
    )

    planned = PrioritizedMAPFPlanner(warehouse_map).plan_for_assignments(
        plan,
        robots,
        tasks,
    )
    arrival_times = [
        planned.metrics["task_service_end_times"][assignment.task_id]
        for assignment in planned.assignments
        if assignment.path is not None
    ]

    assert planned.metrics["shared_resource_capacity_count"] == 1
    assert arrival_times == [7, 7]


def test_mapf_embeds_charger_approach_and_execution_serves_the_action() -> None:
    """A planned charge is reachable, executed, and precedes actual pickup."""

    charger_position = Position(x=0, y=0)
    warehouse_map = _warehouse_map([charger_position])
    robot = _robot("r1", 2)
    task = _task("t1", 0)
    action = ChargingAction(
        planned_start_time=3,
        planned_end_time=5,
        battery_before=20,
        battery_after=40,
        charging_position=charger_position,
        reason="test charge",
    )
    plan = GlobalSchedulePlan(
        plan_id="executable-charge",
        strategy_name="test",
        assignments=[
            ScheduleAssignment(
                task_id=task.task_id,
                order_id=task.order_id,
                robot_id=robot.robot_id,
                planned_start_time=20,
                planned_end_time=25,
            )
        ],
        task_records=[
            GlobalTaskRecord(
                task_id=task.task_id,
                order_id=task.order_id,
                wave_id="wave",
                pickup=task.pickup_location,
                delivery=task.delivery_location,
                deadline=task.deadline,
                assigned_robot=robot.robot_id,
                status=TaskStatus.ASSIGNED,
            )
        ],
        robot_schedules=[
            RobotTaskSequence(
                robot_id=robot.robot_id,
                task_sequence=[task.task_id],
                charging_actions=[action],
            )
        ],
    )
    planned = PrioritizedMAPFPlanner(
        warehouse_map,
        max_time=100,
    ).plan_for_assignments(plan, [robot], [task])
    planned_action = planned.robot_schedules[0].charging_actions[0]
    path = planned.assignments[0].path

    assert path is not None
    positions_by_time = {step.t: step.position for step in path.path}
    assert positions_by_time[planned_action.planned_start_time - 1] == charger_position
    assert positions_by_time[planned_action.planned_end_time] == charger_position
    assert planned_action.battery_before == 19.6
    assert planned.metrics["task_service_start_times"][task.task_id] >= 20
    pickup_time = min(
        step.t for step in path.path if step.position == task.pickup_location
    )
    assert pickup_time > planned_action.planned_end_time

    state = WarehouseState(
        warehouse_map=warehouse_map,
        orders=[],
        robots=[robot],
        shelves=[],
        chargers=[
            Charger(
                charger_id="c1",
                position=charger_position,
                charging_rate=10.2,
            )
        ],
        items=[],
    )
    builder = RuntimeStateBuilder()
    store = RuntimeStateStore(
        builder.build_robot_states(state, planned),
        builder.build_task_states(planned, state),
        active_plan=planned,
        warehouse_state=state,
    )
    engine = ExecutionEngine(battery_consumption_per_step=0.2)
    frames = []
    for time_step in range(path.path[-1].t + 1):
        engine.step(time_step, planned, store)
        frames.append(store.snapshot(time_step, plan_id=planned.plan_id))
        if time_step < pickup_time:
            assert store.get_task(task.task_id).pickup_done is False

    metrics = SimulationMetricsCalculator().calculate(frames, planned, [])
    energy = metrics["energy_metrics"]

    assert store.get_task(task.task_id).status == TaskStatus.COMPLETED
    assert energy["planned_charging_action_count"] == 1
    assert energy["executed_charging_action_count"] == 1
    assert energy["charging_energy_shortfall_count"] == 0
    assert energy["unserved_charging_request_count"] == 0
    outcomes = store.get_robot(robot.robot_id).metadata[
        "charging_action_outcomes"
    ]
    outcome = next(iter(outcomes.values()))
    assert outcome["status"] == "executed"
    assert outcome["observed_battery_after"] == planned_action.battery_after
    assert outcome["completion_delta"] == 0


def test_charging_binding_survives_cleared_replan_assignment_times() -> None:
    """Persistent task binding prevents replan MAPF from orphaning a charge."""

    action = ChargingAction(
        planned_start_time=8,
        planned_end_time=10,
        battery_before=20,
        battery_after=40,
        charging_position=Position(x=0, y=0),
    )
    plan = SchedulePlan(
        plan_id="cleared-runtime-times",
        strategy_name="test",
        assignments=[
            ScheduleAssignment(
                task_id="t1",
                order_id="o1",
                robot_id="r1",
                planned_start_time=None,
                planned_end_time=None,
            )
        ],
        robot_schedules=[
            RobotTaskSequence(
                robot_id="r1",
                task_sequence=["t1"],
                charging_actions=[action],
            )
        ],
        metrics={
            "charging_action_task_bindings": {
                "r1": [{"action_index": 0, "task_id": "t1"}]
            }
        },
    )

    by_task, orphaned, bindings = PrioritizedMAPFPlanner._bind_charging_actions(
        plan
    )

    assert orphaned == 0
    assert by_task == {"t1": [action]}
    assert plan.robot_schedules[0].charging_actions == [action]
    assert bindings["r1"][0]["task_id"] == "t1"
    assert bindings["r1"][0]["binding_source"] == "preserved_mapping"


def test_explicit_charge_anchor_overrides_legacy_mapping_and_time() -> None:
    action = ChargingAction(
        planned_start_time=29,
        planned_end_time=30,
        battery_before=20,
        battery_after=40,
        charging_position=Position(x=0, y=0),
        anchor_task_id="t1",
    )
    plan = SchedulePlan(
        plan_id="explicit-anchor",
        strategy_name="test",
        assignments=[
            ScheduleAssignment(
                task_id="t1",
                order_id="o1",
                robot_id="r1",
                planned_start_time=10,
                planned_end_time=20,
            ),
            ScheduleAssignment(
                task_id="t2",
                order_id="o2",
                robot_id="r1",
                planned_start_time=30,
                planned_end_time=40,
            ),
        ],
        robot_schedules=[
            RobotTaskSequence(
                robot_id="r1",
                task_sequence=["t1", "t2"],
                charging_actions=[action],
            )
        ],
        metrics={
            "charging_action_task_bindings": {
                "r1": [{"action_index": 0, "task_id": "t2"}]
            }
        },
    )

    by_task, orphaned, bindings = PrioritizedMAPFPlanner._bind_charging_actions(
        plan
    )

    assert orphaned == 0
    assert by_task == {"t1": [action]}
    assert bindings == {
        "r1": [
            {
                "action_index": 0,
                "task_id": "t1",
                "binding_source": "explicit_anchor_task_id",
            }
        ]
    }


@pytest.mark.parametrize(
    ("assignments", "anchor"),
    [
        (
            [
                ScheduleAssignment(
                    task_id="t1",
                    order_id="o1",
                    robot_id="r1",
                    planned_start_time=10,
                )
            ],
            "missing",
        ),
        (
            [
                ScheduleAssignment(
                    task_id="t1",
                    order_id="o1",
                    robot_id="r2",
                    planned_start_time=10,
                )
            ],
            "t1",
        ),
    ],
)
def test_invalid_explicit_charge_anchor_never_falls_back(
    assignments: list[ScheduleAssignment],
    anchor: str,
) -> None:
    plan = SchedulePlan(
        plan_id="invalid-anchor",
        strategy_name="test",
        assignments=assignments,
        robot_schedules=[
            RobotTaskSequence(
                robot_id="r1",
                task_sequence=[assignment.task_id for assignment in assignments],
                charging_actions=[
                    ChargingAction(
                        planned_start_time=9,
                        planned_end_time=10,
                        battery_before=20,
                        battery_after=40,
                        charging_position=Position(x=0, y=0),
                        anchor_task_id=anchor,
                    )
                ],
            )
        ],
    )

    with pytest.raises(PathPlanningError, match="Explicit charging anchor"):
        PrioritizedMAPFPlanner._bind_charging_actions(plan)


def test_robot_must_have_energy_to_reach_planned_charger() -> None:
    """A paper charge cannot rescue a robot that depletes on its approach."""

    charger_position = Position(x=5, y=0)
    warehouse_map = WarehouseMap(
        width=8,
        height=1,
        obstacles=[],
        narrow_aisles=[],
        workstations=[],
        delivery_points=[],
        charging_zones=[charger_position],
        congestion_zones=[],
    )
    robot = Robot(
        robot_id="r1",
        position=Position(x=0, y=0),
        battery=0.2,
        max_payload=10,
        status=RobotStatus.IDLE,
    )
    task = Task(
        task_id="t1",
        order_id="o1",
        pickup_location=Position(x=6, y=0),
        delivery_location=Position(x=7, y=0),
        required_payload=1,
        priority=1,
        deadline=200,
    )
    action = ChargingAction(
        planned_start_time=6,
        planned_end_time=96,
        battery_before=0.2,
        battery_after=90,
        charging_position=charger_position,
    )
    plan = SchedulePlan(
        plan_id="unreachable-charger",
        strategy_name="test",
        assignments=[
            ScheduleAssignment(
                task_id="t1",
                order_id="o1",
                robot_id="r1",
                planned_start_time=100,
                planned_end_time=102,
            )
        ],
        robot_schedules=[
            RobotTaskSequence(
                robot_id="r1",
                task_sequence=["t1"],
                charging_actions=[action],
            )
        ],
    )

    planned = PrioritizedMAPFPlanner(
        warehouse_map,
        max_time=200,
        movement_energy_rate_per_edge=0.2,
    ).plan_for_assignments(plan, [robot], [task])

    assert planned.assignments[0].path is None
    # The planner works on a defensive copy; inspect the planned artifact rather
    # than the caller-owned input action.
    assert planned.robot_schedules[0].charging_actions[0].battery_before == -0.8
    assert planned.metrics["charging_approach_energy_adjustments"][0][
        "energy_reachable"
    ] is False
    hard = HardConstraintValidator().validate(
        planned,
        {
            "tasks": [task],
            "robots": [robot],
            "warehouse_map": warehouse_map,
            "chargers": [
                Charger(charger_id="c1", position=charger_position)
            ],
        },
    )
    codes = {item.code for item in hard.hard_violations}
    assert hard.feasible is False
    assert "charging_approach_energy_infeasible" in codes


@pytest.mark.parametrize(
    "battery_source",
    ["planned_charge", "agent_validated_charge"],
)
def test_post_tick_replan_shifts_charge_and_battery_evidence(
    battery_source: str,
) -> None:
    """A plan created after tick zero must begin charging at tick one."""

    charger_position = Position(x=0, y=0)
    warehouse_map = _warehouse_map([charger_position])
    robot = _robot("r1", 0, battery=20)
    task = _task("t1", 0)
    action = ChargingAction(
        planned_start_time=0,
        planned_end_time=2,
        battery_before=20,
        battery_after=40,
        charging_position=charger_position,
        anchor_task_id="t1",
    )
    plan = SchedulePlan(
        plan_id="post-tick-charge",
        strategy_name="test",
        assignments=[
            ScheduleAssignment(
                task_id="t1",
                order_id=task.order_id,
                robot_id="r1",
                planned_start_time=0,
            )
        ],
        robot_schedules=[
            RobotTaskSequence(
                robot_id="r1",
                task_sequence=["t1"],
                battery_curve=[
                    BatteryPoint(
                        time_step=2,
                        battery=40,
                        source=battery_source,
                    )
                ],
                charging_actions=[action],
            )
        ],
    )

    planned = PrioritizedMAPFPlanner(
        warehouse_map,
        start_time_floor=1,
        max_time=50,
    ).plan_for_assignments(plan, [robot], [task])

    shifted = planned.robot_schedules[0].charging_actions[0]
    assert (shifted.planned_start_time, shifted.planned_end_time) == (1, 3)
    assert [
        (point.time_step, point.source)
        for point in planned.robot_schedules[0].battery_curve
        if point.source == battery_source
    ] == [(3, battery_source)]
    assert planned.metrics["task_service_start_times"]["t1"] >= 3


def test_charging_episode_identity_survives_plan_version_change() -> None:
    """The same physical charge is not restarted when only plan_id changes."""

    charger_position = Position(x=0, y=0)
    action = ChargingAction(
        planned_start_time=0,
        planned_end_time=3,
        battery_before=20,
        battery_after=40,
        charging_position=charger_position,
    )
    schedule = RobotTaskSequence(
        robot_id="r1",
        charging_actions=[action],
    )
    first_plan = SchedulePlan(
        plan_id="plan-v1",
        strategy_name="test",
        assignments=[],
        robot_schedules=[schedule],
    )
    second_plan = first_plan.model_copy(
        update={"plan_id": "plan-v2"},
        deep=True,
    )
    robot = _robot("r1", 0, battery=20)
    state = WarehouseState(
        warehouse_map=_warehouse_map([charger_position]),
        orders=[],
        robots=[robot],
        shelves=[],
        chargers=[
            Charger(
                charger_id="c1",
                position=charger_position,
                charging_rate=10,
            )
        ],
        items=[],
    )
    builder = RuntimeStateBuilder()
    store = RuntimeStateStore(
        builder.build_robot_states(state, first_plan),
        [],
        active_plan=first_plan,
        warehouse_state=state,
    )
    engine = ExecutionEngine()

    engine.step(0, first_plan, store)
    engine.step(1, second_plan, store)
    engine.step(2, second_plan, store)
    engine.step(3, second_plan, store)

    runtime_robot = store.get_robot("r1")
    assert runtime_robot.charging_episode_count == 1
    assert runtime_robot.battery == 40
    outcomes = runtime_robot.metadata["charging_action_outcomes"]
    assert len(outcomes) == 1
    assert next(iter(outcomes.values()))["status"] == "executed"
