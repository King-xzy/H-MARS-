"""Fail-closed contracts for runtime plan, robot, and charging lifecycles.

These tests intentionally exercise boundaries that ordinary happy-path
simulation tests do not cover: a physical robot must not disappear merely
because a dwell timer elapsed, replanning must transfer task ownership
atomically, and retained charging work must preserve both identity and energy
semantics across plan versions.
"""

from __future__ import annotations

from inspect import signature

from hmars.algorithms.hard_constraint_validator import HardConstraintValidator
from hmars.core.enums import RobotStatus, TaskStatus
from hmars.core.models import (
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
    WarehouseMap,
    WarehouseState,
)
from hmars.simulation.execution_engine import (
    ExecutionEngine,
    _charging_action_id as legacy_charging_action_id,
)
from hmars.simulation.charging_identity import charging_action_id
from hmars.simulation.replan_service import (
    _merge_charging_actions,
    _merge_local_plan,
)
from hmars.simulation.runtime_conflicts import RuntimeConflictAnalyzer
from hmars.simulation.runtime_reservations import (
    MergedPlanSafetyValidator,
    RuntimeReservationContext,
)
from hmars.simulation.runtime_state import RuntimeStateStore
from hmars.simulation.schemas import RuntimeRobotState, RuntimeTaskState, SimulationFrame


def _map(
    *,
    width: int = 64,
    charging_zones: list[Position] | None = None,
) -> WarehouseMap:
    return WarehouseMap(
        width=width,
        height=4,
        obstacles=[],
        narrow_aisles=[],
        workstations=[],
        delivery_points=[],
        charging_zones=charging_zones or [],
        congestion_zones=[],
    )


def _path(robot_id: str, samples: list[tuple[int, int, int]]) -> RobotPath:
    return RobotPath(
        robot_id=robot_id,
        path=[
            PathStep(t=time_step, position=Position(x=x, y=y))
            for time_step, x, y in samples
        ],
        distance=float(
            sum(
                abs(current[1] - previous[1])
                + abs(current[2] - previous[2])
                for previous, current in zip(samples, samples[1:])
            )
        ),
        estimated_time=(samples[-1][0] - samples[0][0]) if samples else 0,
    )


def _assignment(
    task_id: str,
    robot_id: str,
    samples: list[tuple[int, int, int]],
) -> ScheduleAssignment:
    return ScheduleAssignment(
        task_id=task_id,
        order_id=f"order-{task_id}",
        robot_id=robot_id,
        path=_path(robot_id, samples),
        planned_start_time=samples[0][0],
        planned_end_time=samples[-1][0],
    )


def _runtime_robot(
    robot_id: str,
    x: int,
    y: int = 0,
    *,
    battery: float = 80.0,
    status: RobotStatus = RobotStatus.IDLE,
    task_id: str | None = None,
    metadata: dict | None = None,
) -> RuntimeRobotState:
    return RuntimeRobotState(
        robot_id=robot_id,
        position=Position(x=x, y=y),
        battery=battery,
        status=status,
        current_task_id=task_id,
        metadata=metadata or {},
    )


def _runtime_task(
    task_id: str,
    *,
    assigned_robot_id: str | None = None,
    status: TaskStatus = TaskStatus.ASSIGNED,
    release_time: int = 0,
) -> RuntimeTaskState:
    return RuntimeTaskState(
        task_id=task_id,
        assigned_robot_id=assigned_robot_id,
        status=status,
        release_time=release_time,
        metadata={"release_time": release_time},
    )


def _planning_robot(robot_id: str, x: int = 0, *, battery: float = 100.0) -> Robot:
    return Robot(
        robot_id=robot_id,
        position=Position(x=x, y=0),
        battery=battery,
        max_payload=10,
    )


def _planning_task(
    task_id: str,
    pickup_x: int,
    delivery_x: int,
) -> Task:
    return Task(
        task_id=task_id,
        order_id=f"order-{task_id}",
        pickup_location=Position(x=pickup_x, y=0),
        delivery_location=Position(x=delivery_x, y=0),
        required_payload=1,
        priority=1,
        deadline=100,
    )


def _hard_context(
    *,
    tasks: list[Task],
    robots: list[Robot],
    warehouse_map: WarehouseMap | None = None,
    chargers: list[Charger] | None = None,
) -> dict:
    return {
        "tasks": tasks,
        "robots": robots,
        "warehouse_map": warehouse_map or _map(),
        "chargers": chargers or [],
    }


def _codes(result) -> set[str]:
    return {item.code for item in result.hard_violations}


def test_idle_robot_remains_reserved_until_explicit_physical_exit() -> None:
    """An unassigned robot is still a body after a finite dwell expires."""

    moving = _assignment(
        "move",
        "r-move",
        [(0, 0, 0), (1, 1, 0), (2, 2, 0), (3, 3, 0)],
    )
    plan = SchedulePlan(plan_id="idle-body", strategy_name="test", assignments=[moving])
    store = RuntimeStateStore(
        [
            _runtime_robot("r-move", 0, status=RobotStatus.BUSY, task_id="move"),
            _runtime_robot("r-idle", 3),
        ],
        [_runtime_task("move", assigned_robot_id="r-move")],
    )

    context = RuntimeReservationContext.build(
        plan,
        store,
        _map(),
        [],
        affected_task_ids={"move"},
        current_time=0,
        terminal_dwell_steps=2,
        minimum_horizon=5,
    )
    result = MergedPlanSafetyValidator().validate(
        plan,
        store,
        _map(),
        [],
        current_time=0,
        terminal_dwell_steps=2,
    )

    assert context.reservation_table.get_robot_position("r-idle", 3) == Position(
        x=3,
        y=0,
    )
    assert result.feasible is False
    assert "vertex_conflict" in {item["code"] for item in result.violations}


def test_delayed_first_future_sample_cannot_teleport_from_runtime_position() -> None:
    plan = SchedulePlan(
        plan_id="delayed-teleport",
        strategy_name="test",
        assignments=[
            _assignment("task", "r1", [(3, 3, 0), (4, 4, 0)])
        ],
    )
    store = RuntimeStateStore(
        [_runtime_robot("r1", 0, status=RobotStatus.BUSY, task_id="task")],
        [_runtime_task("task", assigned_robot_id="r1")],
    )

    result = MergedPlanSafetyValidator().validate(
        plan,
        store,
        _map(),
        [],
        current_time=0,
    )

    assert result.feasible is False
    assert "runtime_start_discontinuity" in {
        item["code"] for item in result.violations
    }


def test_terminal_release_timestamp_cannot_hide_an_observed_active_collision() -> None:
    frame = SimulationFrame(
        time_step=3,
        plan_id="physical-collision",
        robot_states=[
            _runtime_robot(
                "r-idle",
                3,
                metadata={"terminal_resource_release_time": 2},
            ),
            _runtime_robot(
                "r-active",
                3,
                status=RobotStatus.BUSY,
                task_id="task",
            ),
        ],
        task_states=[],
    )

    report = RuntimeConflictAnalyzer(_map()).analyze([frame])

    assert report.runtime_collision_events == 1
    assert any(
        item["event_type"] == "runtime_vertex_collision"
        for item in report.event_details
    )


def test_completed_robot_with_future_assignment_does_not_release_occupancy() -> None:
    plan = SchedulePlan(
        plan_id="future-commitment",
        strategy_name="test",
        assignments=[
            _assignment("first", "r1", [(0, 2, 0)]),
            _assignment("second", "r1", [(5, 2, 0), (6, 3, 0)]),
        ],
    )
    store = RuntimeStateStore(
        [_runtime_robot("r1", 2, status=RobotStatus.BUSY, task_id="first")],
        [
            _runtime_task("first", assigned_robot_id="r1"),
            _runtime_task("second", assigned_robot_id="r1"),
        ],
    )

    ExecutionEngine(terminal_dwell_steps=2).step(0, plan, store)

    robot = store.get_robot("r1")
    assert robot is not None
    assert "terminal_resource_release_time" not in robot.metadata


def test_apply_plan_reassignment_clears_previous_robot_owner() -> None:
    store = RuntimeStateStore(
        [
            _runtime_robot(
                "r-old",
                0,
                status=RobotStatus.BUSY,
                task_id="task",
            ),
            _runtime_robot("r-new", 1),
        ],
        [_runtime_task("task", assigned_robot_id="r-old")],
    )
    replacement = SchedulePlan(
        plan_id="reassigned",
        strategy_name="test",
        assignments=[_assignment("task", "r-new", [(2, 1, 0), (3, 2, 0)])],
    )

    store.apply_plan(replacement, 1, affected_task_ids={"task"})

    old_robot = store.get_robot("r-old")
    new_robot = store.get_robot("r-new")
    assert old_robot is not None and new_robot is not None
    assert old_robot.current_task_id is None
    assert old_robot.status == RobotStatus.IDLE
    assert new_robot.current_task_id == "task"
    assert new_robot.status == RobotStatus.BUSY


def test_apply_plan_keeps_every_scoped_path_for_one_robot() -> None:
    store = RuntimeStateStore(
        [_runtime_robot("r1", 0)],
        [_runtime_task("t1"), _runtime_task("t2")],
    )
    plan = SchedulePlan(
        plan_id="two-routes",
        strategy_name="test",
        assignments=[
            _assignment("t1", "r1", [(1, 0, 0), (2, 1, 0)]),
            _assignment("t2", "r1", [(3, 1, 0), (4, 2, 0)]),
        ],
    )

    store.apply_plan(plan, 0, affected_task_ids={"t1", "t2"})

    assert [step["t"] for step in store.reservations["r1"]] == [1, 2, 3, 4]


def test_runtime_merge_preserves_retained_future_charging_binding() -> None:
    retained_action = ChargingAction(
        planned_start_time=15,
        planned_end_time=20,
        battery_before=20,
        battery_after=60,
        charging_position=Position(x=0, y=0),
        anchor_task_id="keep",
        reason="retained",
    )
    local_action = ChargingAction(
        planned_start_time=25,
        planned_end_time=30,
        battery_before=15,
        battery_after=55,
        charging_position=Position(x=0, y=0),
        anchor_task_id="affected",
        reason="local",
    )
    current = SchedulePlan(
        plan_id="current",
        strategy_name="test",
        assignments=[
            _assignment("keep", "r1", [(20, 0, 0), (21, 1, 0)]),
            _assignment("affected", "r1", [(35, 1, 0), (36, 2, 0)]),
        ],
        robot_schedules=[
            RobotTaskSequence(
                robot_id="r1",
                task_sequence=["keep", "affected"],
                charging_actions=[retained_action],
            )
        ],
        metrics={
            "charging_action_task_bindings": {
                "r1": [{"action_index": 0, "task_id": "affected"}]
            }
        },
    )
    local = SchedulePlan(
        plan_id="local",
        strategy_name="test",
        assignments=[
            _assignment("affected", "r1", [(30, 1, 0), (31, 2, 0)])
        ],
        robot_schedules=[
            RobotTaskSequence(
                robot_id="r1",
                task_sequence=["affected"],
                charging_actions=[local_action],
            )
        ],
        metrics={
            "charging_action_task_bindings": {
                "r1": [{"action_index": 0, "task_id": "keep"}]
            }
        },
    )

    merged = _merge_local_plan(
        current,
        local,
        {"affected"},
        10,
        paths_are_absolute=True,
    )

    bindings = {
        int(item["action_index"]): item["task_id"]
        for item in merged.metrics["charging_action_task_bindings"]["r1"]
    }
    assert bindings == {0: "keep", 1: "affected"}
    assert {
        item["binding_source"]
        for item in merged.metrics["charging_action_task_bindings"]["r1"]
    } == {"explicit_anchor_task_id"}


def test_runtime_merge_does_not_deduplicate_distinct_explicit_anchors() -> None:
    def charge(anchor_task_id: str) -> ChargingAction:
        return ChargingAction(
            planned_start_time=15,
            planned_end_time=20,
            battery_before=20,
            battery_after=60,
            charging_position=Position(x=0, y=0),
            anchor_task_id=anchor_task_id,
            reason=f"charge before {anchor_task_id}",
        )

    current = SchedulePlan(
        plan_id="current-distinct-anchor",
        strategy_name="test",
        assignments=[
            _assignment("keep", "r1", [(20, 0, 0), (21, 1, 0)]),
            _assignment("affected", "r1", [(35, 1, 0), (36, 2, 0)]),
        ],
        robot_schedules=[
            RobotTaskSequence(
                robot_id="r1",
                task_sequence=["keep", "affected"],
                charging_actions=[charge("keep")],
            )
        ],
    )
    local = SchedulePlan(
        plan_id="local-distinct-anchor",
        strategy_name="test",
        assignments=[
            _assignment("affected", "r1", [(30, 1, 0), (31, 2, 0)])
        ],
        robot_schedules=[
            RobotTaskSequence(
                robot_id="r1",
                task_sequence=["affected"],
                charging_actions=[charge("affected")],
            )
        ],
    )

    merged = _merge_local_plan(
        current,
        local,
        {"affected"},
        10,
        paths_are_absolute=True,
    )
    actions = merged.robot_schedules[0].charging_actions

    assert len(actions) == 2
    assert {action.anchor_task_id for action in actions} == {
        "keep",
        "affected",
    }
    bindings = merged.metrics["charging_action_task_bindings"]["r1"]
    assert {item["task_id"] for item in bindings} == {"keep", "affected"}


def test_runtime_merge_preserves_ongoing_charge_without_remaining_assignment() -> None:
    ongoing = ChargingAction(
        planned_start_time=0,
        planned_end_time=5,
        battery_before=10,
        battery_after=50,
        charging_position=Position(x=0, y=0),
        reason="ongoing",
    )
    current = SchedulePlan(
        plan_id="current-charge",
        strategy_name="test",
        assignments=[_assignment("task", "r-old", [(0, 0, 0), (5, 1, 0)])],
        robot_schedules=[
            RobotTaskSequence(
                robot_id="r-old",
                task_sequence=["task"],
                charging_actions=[ongoing],
            )
        ],
        metrics={
            "charging_action_task_bindings": {
                "r-old": [{"action_index": 0, "task_id": "task"}]
            }
        },
    )
    local = SchedulePlan(
        plan_id="local-reassign",
        strategy_name="test",
        assignments=[_assignment("task", "r-new", [(3, 2, 0), (4, 3, 0)])],
    )

    merged = _merge_local_plan(
        current,
        local,
        {"task"},
        2,
        paths_are_absolute=True,
    )

    old_schedule = next(
        (item for item in merged.robot_schedules if item.robot_id == "r-old"),
        None,
    )
    assert old_schedule is not None
    assert old_schedule.charging_actions == [ongoing]


def test_same_physical_charge_has_one_identity_across_plan_versions() -> None:
    action = ChargingAction(
        planned_start_time=0,
        planned_end_time=3,
        battery_before=10,
        battery_after=40,
        charging_position=Position(x=0, y=0),
        reason="retained-across-replan",
    )

    def version(plan_id: str) -> SchedulePlan:
        return SchedulePlan(
            plan_id=plan_id,
            strategy_name="test",
            assignments=[],
            robot_schedules=[
                RobotTaskSequence(
                    robot_id="r1",
                    charging_actions=[action.model_copy(deep=True)],
                )
            ],
        )

    warehouse_map = _map(charging_zones=[Position(x=0, y=0)])
    state = WarehouseState(
        warehouse_map=warehouse_map,
        orders=[],
        robots=[_planning_robot("r1", battery=10)],
        shelves=[],
        chargers=[
            Charger(
                charger_id="c1",
                position=Position(x=0, y=0),
                charging_rate=10,
            )
        ],
        items=[],
    )
    store = RuntimeStateStore(
        [_runtime_robot("r1", 0, battery=10)],
        [],
        warehouse_state=state,
    )
    engine = ExecutionEngine()

    engine.step(0, version("plan-v1"), store)
    engine.step(1, version("plan-v2"), store)
    engine.step(2, version("plan-v2"), store)
    engine.step(3, version("plan-v2"), store)

    robot = store.get_robot("r1")
    assert robot is not None
    outcomes = robot.metadata["charging_action_outcomes"]
    assert robot.charging_episode_count == 1
    assert len(store.charging_episodes) == 1
    assert len(outcomes) == 1
    outcome = next(iter(outcomes.values()))
    assert outcome["status"] == "executed"
    assert outcome["received_energy"] == 30.0
    assert outcome["completion_delta"] == 0.0


def test_charge_identity_is_legacy_stable_and_physical_charger_specific() -> None:
    legacy = ChargingAction(
        planned_start_time=0,
        planned_end_time=3,
        battery_before=10,
        battery_after=40,
        charging_position=Position(x=0, y=0),
    )
    expected_legacy_id = "charge:r1:0-3:0,0:10.0000-40.0000"

    assert charging_action_id("r1", legacy) == expected_legacy_id
    assert (
        charging_action_id(
            "r1",
            legacy.model_copy(update={"charger_id": None}),
        )
        == expected_legacy_id
    )
    assert charging_action_id(
        "r1",
        legacy.model_copy(update={"charger_id": "c1"}),
    ) == f"{expected_legacy_id}:charger=c1"
    assert legacy_charging_action_id is charging_action_id


def test_runtime_charge_merge_keeps_distinct_physical_chargers() -> None:
    def charge(charger_id: str) -> ChargingAction:
        return ChargingAction(
            planned_start_time=10,
            planned_end_time=12,
            battery_before=20,
            battery_after=40,
            charging_position=Position(x=0, y=0),
            charger_id=charger_id,
        )

    merged = _merge_charging_actions(
        "r1",
        RobotTaskSequence(robot_id="r1", charging_actions=[charge("c1")]),
        RobotTaskSequence(robot_id="r1", charging_actions=[charge("c2")]),
        None,
        set(),
        0,
        True,
    )

    assert [action.charger_id for action in merged] == ["c1", "c2"]


def test_merged_energy_validation_does_not_replay_current_tick_charge() -> None:
    samples = [(1, 0, 0)] + [
        (time_step + 1, time_step, 0) for time_step in range(1, 51)
    ]
    plan = SchedulePlan(
        plan_id="post-tick-energy",
        strategy_name="test",
        assignments=[_assignment("task", "r1", samples)],
        robot_schedules=[
            RobotTaskSequence(
                robot_id="r1",
                task_sequence=["task"],
                charging_actions=[
                    ChargingAction(
                        planned_start_time=0,
                        planned_end_time=2,
                        battery_before=1,
                        battery_after=11,
                        charging_position=Position(x=0, y=0),
                    )
                ],
            )
        ],
    )
    store = RuntimeStateStore(
        [_runtime_robot("r1", 0, battery=6, status=RobotStatus.BUSY, task_id="task")],
        [_runtime_task("task", assigned_robot_id="r1")],
    )

    result = MergedPlanSafetyValidator().validate(
        plan,
        store,
        _map(),
        [Charger(charger_id="c1", position=Position(x=0, y=0))],
        current_time=1,
        movement_energy_rate_per_edge=0.2,
    )

    assert result.feasible is False
    assert "energy_execution_infeasible" in {
        item["code"] for item in result.violations
    }


def test_merged_energy_validation_accounts_for_configured_idle_energy() -> None:
    parameters = signature(MergedPlanSafetyValidator.validate).parameters
    assert "idle_energy_rate_per_step" in parameters

    samples = [(time_step, 0, 0) for time_step in range(11)]
    plan = SchedulePlan(
        plan_id="idle-energy",
        strategy_name="test",
        assignments=[_assignment("task", "r1", samples)],
    )
    store = RuntimeStateStore(
        [_runtime_robot("r1", 0, battery=1, status=RobotStatus.BUSY, task_id="task")],
        [_runtime_task("task", assigned_robot_id="r1")],
    )
    result = MergedPlanSafetyValidator().validate(
        plan,
        store,
        _map(),
        [],
        current_time=0,
        movement_energy_rate_per_edge=0.2,
        idle_energy_rate_per_step=0.2,
    )

    assert result.feasible is False
    assert "energy_execution_infeasible" in {
        item["code"] for item in result.violations
    }


def test_hard_validator_requires_a_physical_charger_for_charging_action() -> None:
    robot = _planning_robot("r1")
    task = _planning_task("task", 0, 1)
    action = ChargingAction(
        planned_start_time=0,
        planned_end_time=1,
        battery_before=20,
        battery_after=40,
        charging_position=Position(x=0, y=0),
    )
    plan = SchedulePlan(
        plan_id="zone-without-charger",
        strategy_name="test",
        assignments=[_assignment("task", "r1", [(0, 0, 0), (1, 1, 0)])],
        robot_schedules=[
            RobotTaskSequence(robot_id="r1", charging_actions=[action])
        ],
    )

    result = HardConstraintValidator().validate(
        plan,
        _hard_context(
            tasks=[task],
            robots=[robot],
            warehouse_map=_map(charging_zones=[Position(x=0, y=0)]),
            chargers=[],
        ),
    )

    assert result.feasible is False
    assert "charging_resource_missing" in _codes(result)


def test_hard_validator_binds_explicit_charger_id_to_physical_position() -> None:
    robot = _planning_robot("r1")
    task = _planning_task("task", 0, 1)
    action = ChargingAction(
        planned_start_time=0,
        planned_end_time=1,
        battery_before=20,
        battery_after=40,
        charging_position=Position(x=0, y=0),
        charger_id="missing-id",
    )
    plan = SchedulePlan(
        plan_id="explicit-charger-identity",
        strategy_name="test",
        assignments=[_assignment("task", "r1", [(0, 0, 0), (1, 1, 0)])],
        robot_schedules=[
            RobotTaskSequence(robot_id="r1", charging_actions=[action])
        ],
    )
    map_with_both_chargers = _map(
        charging_zones=[Position(x=0, y=0), Position(x=2, y=0)]
    )

    missing_id = HardConstraintValidator().validate(
        plan,
        _hard_context(
            tasks=[task],
            robots=[robot],
            warehouse_map=map_with_both_chargers,
            chargers=[
                Charger(
                    charger_id="c-at-zero",
                    position=Position(x=0, y=0),
                )
            ],
        ),
    )
    wrong_position = HardConstraintValidator().validate(
        plan.model_copy(
            update={
                "robot_schedules": [
                    RobotTaskSequence(
                        robot_id="r1",
                        charging_actions=[
                            action.model_copy(update={"charger_id": "c-at-two"})
                        ],
                    )
                ]
            }
        ),
        _hard_context(
            tasks=[task],
            robots=[robot],
            warehouse_map=map_with_both_chargers,
            chargers=[
                Charger(charger_id="c-at-zero", position=Position(x=0, y=0)),
                Charger(charger_id="c-at-two", position=Position(x=2, y=0)),
            ],
        ),
    )

    assert "charging_resource_id_missing" in _codes(missing_id)
    assert "charging_resource_identity_mismatch" in _codes(wrong_position)


def test_hard_validator_keeps_legacy_position_bound_charging_compatible() -> None:
    robot = _planning_robot("r1")
    task = _planning_task("task", 0, 1)
    charger_position = Position(x=0, y=0)
    plan = SchedulePlan(
        plan_id="legacy-position-bound-charge",
        strategy_name="test",
        assignments=[_assignment("task", "r1", [(0, 0, 0), (1, 1, 0)])],
        robot_schedules=[
            RobotTaskSequence(
                robot_id="r1",
                charging_actions=[
                    ChargingAction(
                        planned_start_time=0,
                        planned_end_time=1,
                        battery_before=20,
                        battery_after=40,
                        charging_position=charger_position,
                    )
                ],
            )
        ],
    )

    result = HardConstraintValidator().validate(
        plan,
        _hard_context(
            tasks=[task],
            robots=[robot],
            warehouse_map=_map(charging_zones=[charger_position]),
            chargers=[Charger(charger_id="c1", position=charger_position)],
        ),
    )

    assert "charging_resource_id_missing" not in _codes(result)
    assert "charging_resource_identity_mismatch" not in _codes(result)
    assert "charging_resource_missing" not in _codes(result)


def test_hard_validator_rejects_charge_when_route_is_not_at_charger() -> None:
    robot = _planning_robot("r1")
    task = _planning_task("task", 0, 1)
    charger_position = Position(x=2, y=0)
    plan = SchedulePlan(
        plan_id="charge-off-route",
        strategy_name="test",
        assignments=[_assignment("task", "r1", [(0, 0, 0), (1, 1, 0)])],
        robot_schedules=[
            RobotTaskSequence(
                robot_id="r1",
                charging_actions=[
                    ChargingAction(
                        planned_start_time=0,
                        planned_end_time=1,
                        battery_before=20,
                        battery_after=40,
                        charging_position=charger_position,
                    )
                ],
            )
        ],
    )

    result = HardConstraintValidator().validate(
        plan,
        _hard_context(
            tasks=[task],
            robots=[robot],
            warehouse_map=_map(charging_zones=[charger_position]),
            chargers=[Charger(charger_id="c1", position=charger_position)],
        ),
    )

    assert result.feasible is False
    assert "charging_path_not_preserved" in _codes(result)


def test_hard_validator_rejects_zero_duration_charge() -> None:
    robot = _planning_robot("r1")
    task = _planning_task("task", 0, 1)
    charger_position = Position(x=0, y=0)
    plan = SchedulePlan(
        plan_id="zero-duration-charge",
        strategy_name="test",
        assignments=[_assignment("task", "r1", [(0, 0, 0), (1, 1, 0)])],
        robot_schedules=[
            RobotTaskSequence(
                robot_id="r1",
                charging_actions=[
                    ChargingAction(
                        planned_start_time=0,
                        planned_end_time=0,
                        battery_before=20,
                        battery_after=40,
                        charging_position=charger_position,
                    )
                ],
            )
        ],
    )

    result = HardConstraintValidator().validate(
        plan,
        _hard_context(
            tasks=[task],
            robots=[robot],
            warehouse_map=_map(charging_zones=[charger_position]),
            chargers=[Charger(charger_id="c1", position=charger_position)],
        ),
    )

    assert result.feasible is False
    assert "invalid_charging_interval" in _codes(result)


def test_hard_validator_rejects_initial_robot_position_discontinuity() -> None:
    robot = _planning_robot("r1", x=0)
    task = _planning_task("task", 2, 3)
    plan = SchedulePlan(
        plan_id="initial-teleport",
        strategy_name="test",
        assignments=[_assignment("task", "r1", [(0, 2, 0), (1, 3, 0)])],
    )

    result = HardConstraintValidator().validate(
        plan,
        _hard_context(tasks=[task], robots=[robot]),
    )

    assert result.feasible is False
    assert "initial_path_start_mismatch" in _codes(result)


def test_hard_validator_rejects_inter_task_position_discontinuity() -> None:
    robot = _planning_robot("r1", x=0)
    tasks = [
        _planning_task("first", 1, 2),
        _planning_task("second", 5, 6),
    ]
    plan = SchedulePlan(
        plan_id="inter-task-teleport",
        strategy_name="test",
        assignments=[
            _assignment("first", "r1", [(0, 0, 0), (1, 1, 0), (2, 2, 0)]),
            _assignment("second", "r1", [(3, 5, 0), (4, 6, 0)]),
        ],
    )

    result = HardConstraintValidator().validate(
        plan,
        _hard_context(tasks=tasks, robots=[robot]),
    )

    assert result.feasible is False
    assert "inter_task_position_discontinuity" in _codes(result)


def test_pre_service_route_without_charging_binding_does_not_move_robot() -> None:
    plan = SchedulePlan(
        plan_id="unbound-pre-service-route",
        strategy_name="test",
        assignments=[
            _assignment(
                "task",
                "r1",
                [(0, 0, 0), (1, 1, 0), (2, 2, 0), (5, 2, 0), (6, 3, 0)],
            )
        ],
        metrics={"task_service_start_times": {"task": 5}},
    )
    store = RuntimeStateStore(
        [_runtime_robot("r1", 0)],
        [_runtime_task("task", assigned_robot_id="r1", release_time=5)],
    )

    ExecutionEngine().step(1, plan, store)

    robot = store.get_robot("r1")
    task = store.get_task("task")
    assert robot is not None and task is not None
    assert robot.position == Position(x=0, y=0)
    assert robot.completed_path_steps == 0
    assert task.start_time is None
    assert task.status == TaskStatus.ASSIGNED
