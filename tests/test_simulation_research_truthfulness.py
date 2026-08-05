"""Regression tests for simulation evidence used by formal experiments."""

from __future__ import annotations

from hmars.core.enums import EventType, OrderType, RobotStatus, TaskStatus
from hmars.core.models import (
    Charger,
    ChargingAction,
    GlobalSchedulePlan,
    GlobalTaskRecord,
    Order,
    PathStep,
    Position,
    Robot,
    RobotPath,
    RobotTaskSequence,
    ScheduleAssignment,
    SimulationEvent,
    Task,
    TaskWave,
    WarehouseMap,
    WarehouseState,
)
from hmars.algorithms.task_allocator import TaskAllocationConfig, TaskAllocator
from hmars.simulation.execution_engine import ExecutionEngine
from hmars.simulation.runtime_conflicts import RuntimeConflictAnalyzer
from hmars.simulation.runtime_reservations import RuntimeReservationContext
from hmars.simulation.runtime_state import RuntimeStateBuilder, RuntimeStateStore
from hmars.simulation.schemas import RuntimeRobotState, RuntimeTaskState, SimulationFrame
from hmars.simulation.simulation_metrics import SimulationMetricsCalculator
from hmars.simulation.simulation_service import SimulationConfig, SimulationService


def _map(*, metadata: dict | None = None) -> WarehouseMap:
    return WarehouseMap(
        width=8,
        height=8,
        obstacles=[],
        narrow_aisles=[],
        workstations=[Position(x=4, y=4)],
        delivery_points=[Position(x=6, y=6)],
        charging_zones=[Position(x=0, y=0)],
        congestion_zones=[Position(x=1, y=0)],
        metadata=metadata or {},
    )


def _state(*, event: SimulationEvent | None = None, metadata: dict | None = None) -> WarehouseState:
    order = Order(
        order_id="o1",
        item_id="i1",
        shelf_id="s1",
        pickup_location=Position(x=0, y=0),
        delivery_location=Position(x=1, y=0),
        priority=5,
        deadline=20,
        weight=1,
        order_type=OrderType.NORMAL,
        created_time=0,
    )
    return WarehouseState(
        warehouse_map=_map(metadata=metadata),
        orders=[order],
        robots=[
            Robot(
                robot_id="r1",
                position=Position(x=0, y=0),
                battery=50,
                max_payload=10,
                status=RobotStatus.IDLE,
            )
        ],
        shelves=[],
        chargers=[
            Charger(
                charger_id="c1",
                position=Position(x=0, y=0),
                charging_rate=10,
            )
        ],
        items=[],
        events=[event] if event else [],
    )


def _assignment(
    task_id: str,
    robot_id: str,
    steps: list[tuple[int, int, int]],
    *,
    order_id: str = "o1",
) -> ScheduleAssignment:
    return ScheduleAssignment(
        task_id=task_id,
        order_id=order_id,
        robot_id=robot_id,
        path=RobotPath(
            robot_id=robot_id,
            path=[
                PathStep(t=time_step, position=Position(x=x, y=y))
                for time_step, x, y in steps
            ],
            distance=max(0, len(steps) - 1),
            estimated_time=max(0, steps[-1][0] - steps[0][0]) if steps else 0,
        ),
        planned_start_time=steps[0][0] if steps else None,
        planned_end_time=steps[-1][0] if steps else None,
    )


def _record(
    task_id: str,
    *,
    assigned_robot: str | None,
    release_time: int = 0,
    order_id: str = "o1",
) -> GlobalTaskRecord:
    return GlobalTaskRecord(
        task_id=task_id,
        order_id=order_id,
        wave_id="w1",
        pickup=Position(x=0, y=0),
        delivery=Position(x=1, y=0),
        deadline=20,
        release_time=release_time,
        assigned_robot=assigned_robot,
        status=TaskStatus.ASSIGNED if assigned_robot else TaskStatus.CREATED,
    )


def test_plural_facility_capacities_drive_conflict_and_reservation_runtime() -> None:
    metadata = {
        "facility_capacities": {
            "workstations": {"4,4": 3},
            "charging_zones": {"0,0": 2},
        }
    }
    warehouse_map = _map(metadata=metadata)
    robots = [
        RuntimeRobotState(
            robot_id=f"r{index}",
            position=Position(x=4, y=4),
            battery=80,
            status=RobotStatus.BUSY,
            current_task_id=f"t{index}",
        )
        for index in range(1, 4)
    ]
    report = RuntimeConflictAnalyzer(warehouse_map).analyze(
        [SimulationFrame(time_step=0, robot_states=robots, task_states=[])]
    )
    store = RuntimeStateStore(robots, [])
    context = RuntimeReservationContext.build(
        GlobalSchedulePlan(plan_id="p", strategy_name="s", assignments=[]),
        store,
        warehouse_map,
        [],
        affected_task_ids=set(),
        current_time=0,
    )

    assert report.shared_resource_waits == 0
    assert context.resource_capacities[(4, 4)] == 3


def test_runtime_state_and_completion_denominator_include_unassigned_records() -> None:
    plan = GlobalSchedulePlan(
        plan_id="p",
        strategy_name="s",
        assignments=[_assignment("t1", "r1", [(0, 0, 0), (1, 1, 0)])],
        task_records=[
            _record("t1", assigned_robot="r1"),
            _record("t2", assigned_robot=None, order_id="o2"),
        ],
    )
    state = _state()
    states = RuntimeStateBuilder().build_task_states(plan, state)
    result = SimulationService(
        SimulationConfig(
            end_time=1,
            enable_event_injection=False,
            enable_replanning=False,
        )
    ).run(state, plan)

    assert {task.task_id for task in states} == {"t1", "t2"}
    assert next(task for task in states if task.task_id == "t2").phase == "unassigned"
    assert result.task_metrics["planned_tasks"] == 2
    assert result.task_metrics["simulated_tasks"] == 2
    assert result.task_metrics["completed_tasks"] == 1
    assert result.task_metrics["unassigned_tasks"] == 1
    assert result.task_metrics["completion_rate"] == 0.5
    assert result.metrics["early_stop_reason"] == "horizon_reached"


def test_release_time_prevents_early_execution() -> None:
    assignment = _assignment("t1", "r1", [(5, 0, 0), (6, 1, 0)])
    assignment.planned_start_time = 5
    plan = GlobalSchedulePlan(
        plan_id="release",
        strategy_name="s",
        assignments=[assignment],
        task_records=[_record("t1", assigned_robot="r1", release_time=5)],
    )
    state = _state()
    store = RuntimeStateStore(
        RuntimeStateBuilder().build_robot_states(state, plan),
        RuntimeStateBuilder().build_task_states(plan, state),
        active_plan=plan,
        warehouse_state=state,
    )
    engine = ExecutionEngine(battery_consumption_per_step=0.5)

    for time_step in range(5):
        engine.step(time_step, plan, store)
    assert store.get_task("t1").start_time is None
    assert store.get_robot("r1").battery == 50
    engine.step(5, plan, store)
    assert store.get_task("t1").start_time == 5
    assert store.get_robot("r1").battery == 50


def test_allocator_propagates_task_release_time_to_assignment_and_record() -> None:
    task = Task(
        task_id="released-later",
        order_id="o1",
        pickup_location=Position(x=0, y=0),
        delivery_location=Position(x=1, y=0),
        required_payload=1,
        priority=5,
        deadline=20,
        metadata={"created_time": 7, "release_time": 7},
    )
    wave = TaskWave(
        wave_id="w",
        tasks=[task],
        strategy="test",
        created_time=0,
    )
    robot = Robot(
        robot_id="r1",
        position=Position(x=0, y=0),
        battery=90,
        max_payload=10,
        status=RobotStatus.IDLE,
    )

    plan = TaskAllocator(
        TaskAllocationConfig(strategies=["nearest_greedy"])
    ).allocate_waves([wave], [robot], _map())[0]

    assert plan.assignments[0].planned_start_time >= 7
    assert plan.task_records[0].release_time == 7


def test_movement_energy_and_distance_ignore_initial_and_wait_nodes_and_accumulate() -> None:
    plan = GlobalSchedulePlan(
        plan_id="movement",
        strategy_name="s",
        assignments=[
            _assignment("t1", "r1", [(0, 0, 0), (1, 0, 0), (2, 1, 0), (3, 2, 0)]),
            _assignment("t2", "r1", [(4, 2, 0), (5, 2, 1), (6, 3, 1)]),
        ],
        task_records=[
            _record("t1", assigned_robot="r1"),
            _record("t2", assigned_robot="r1", order_id="o2"),
        ],
    )
    robot = RuntimeRobotState(
        robot_id="r1",
        position=Position(x=0, y=0),
        battery=10,
        status=RobotStatus.IDLE,
    )
    tasks = [
        RuntimeTaskState(task_id="t1", status=TaskStatus.ASSIGNED),
        RuntimeTaskState(task_id="t2", status=TaskStatus.ASSIGNED),
    ]
    store = RuntimeStateStore([robot], tasks, active_plan=plan)
    engine = ExecutionEngine(battery_consumption_per_step=0.5)
    frames = []
    for time_step in range(7):
        engine.step(time_step, plan, store)
        frames.append(store.snapshot(time_step, plan_id=plan.plan_id))
    metrics = SimulationMetricsCalculator().calculate(frames, plan, [])

    assert store.get_robot("r1").completed_path_steps == 4
    assert store.get_robot("r1").completed_wait_steps == 3
    assert store.get_robot("r1").battery == 8.0
    assert metrics["total_execution_distance"] == 4
    assert metrics["movement_energy_consumed"] == 2.0


def test_planned_charging_occupies_capacity_increases_battery_and_records_episode() -> None:
    action = ChargingAction(
        planned_start_time=0,
        planned_end_time=2,
        battery_before=20,
        battery_after=40,
        charging_position=Position(x=0, y=0),
    )
    plan = GlobalSchedulePlan(
        plan_id="charge",
        strategy_name="s",
        assignments=[],
        robot_schedules=[
            RobotTaskSequence(robot_id="r1", charging_actions=[action])
        ],
    )
    state = _state(
        metadata={
            "resource_capacities": {
                "chargers": {"0,0": 1},
            }
        }
    )
    state.robots[0].battery = 20
    store = RuntimeStateStore(
        RuntimeStateBuilder().build_robot_states(state, plan),
        [],
        active_plan=plan,
        warehouse_state=state,
    )
    engine = ExecutionEngine()
    frames = []
    for time_step in range(3):
        engine.step(time_step, plan, store)
        frames.append(store.snapshot(time_step, plan_id=plan.plan_id))
    metrics = SimulationMetricsCalculator().calculate(frames, plan, [])

    robot = store.get_robot("r1")
    assert robot.battery == 40
    assert robot.charging_episode_count == 1
    assert robot.charging_energy_received == 20
    assert metrics["energy_metrics"]["charging_action_count"] == 1
    assert metrics["energy_metrics"]["executed_charging_action_count"] == 1
    assert metrics["energy_metrics"]["unserved_charging_request_count"] == 0
    assert not next(iter(store.charger_state.values()))["occupants"]


def test_declared_physical_charger_is_used_at_shared_location() -> None:
    action = ChargingAction(
        planned_start_time=0,
        planned_end_time=2,
        battery_before=20,
        battery_after=40,
        charging_position=Position(x=0, y=0),
        charger_id="c2",
    )
    plan = GlobalSchedulePlan(
        plan_id="physical-charge",
        strategy_name="s",
        assignments=[],
        robot_schedules=[
            RobotTaskSequence(robot_id="r1", charging_actions=[action])
        ],
    )
    state = _state()
    state.chargers[0].charging_rate = 1
    state.chargers.append(
        Charger(
            charger_id="c2",
            position=Position(x=0, y=0),
            charging_rate=10,
        )
    )
    state.robots[0].battery = 20
    store = RuntimeStateStore(
        RuntimeStateBuilder().build_robot_states(state, plan),
        [],
        active_plan=plan,
        warehouse_state=state,
    )
    engine = ExecutionEngine()

    engine.step(0, plan, store)

    robot = store.get_robot("r1")
    outcome = next(iter(robot.metadata["charging_action_outcomes"].values()))
    assert outcome["status"] == "executing"
    assert outcome["charging_rate"] == 10
    assert outcome["charger_id"] == "c2"
    assert robot.battery == 30
    assert store.charger_state["c2"]["occupants"] == {"r1"}
    assert store.charger_state["c1"]["occupants"] == set()


def test_runtime_never_double_supplies_one_colocated_charger_identity() -> None:
    def run_case(charger_ids: tuple[str, str]) -> list[float]:
        position = Position(x=0, y=0)
        state = _state(
            metadata={
                "facility_capacities": {
                    "charging_zones": {"0,0": 2},
                }
            }
        )
        state.robots[0].battery = 20
        state.robots.append(
            Robot(
                robot_id="r2",
                position=position,
                battery=20,
                max_payload=10,
                status=RobotStatus.IDLE,
            )
        )
        state.chargers = [
            Charger(
                charger_id=charger_id,
                position=position,
                charging_rate=10,
            )
            for charger_id in ("c1", "c2")
        ]
        plan = GlobalSchedulePlan(
            plan_id="runtime-per-id-capacity",
            strategy_name="test",
            assignments=[],
            robot_schedules=[
                RobotTaskSequence(
                    robot_id=f"r{index}",
                    charging_actions=[
                        ChargingAction(
                            planned_start_time=0,
                            planned_end_time=2,
                            battery_before=20,
                            battery_after=40,
                            charging_position=position,
                            charger_id=charger_id,
                        )
                    ],
                )
                for index, charger_id in enumerate(charger_ids, start=1)
            ],
        )
        store = RuntimeStateStore(
            RuntimeStateBuilder().build_robot_states(state, plan),
            [],
            active_plan=plan,
            warehouse_state=state,
        )

        ExecutionEngine().step(0, plan, store)

        return sorted(
            [store.get_robot("r1").battery, store.get_robot("r2").battery]
        )

    assert run_case(("c1", "c2")) == [30.0, 30.0]
    assert run_case(("c1", "c1")) == [20.0, 30.0]


def test_declared_charger_at_other_position_does_not_fall_back() -> None:
    action = ChargingAction(
        planned_start_time=0,
        planned_end_time=1,
        battery_before=20,
        battery_after=40,
        charging_position=Position(x=0, y=0),
        charger_id="c2",
    )
    plan = GlobalSchedulePlan(
        plan_id="missing-physical-charge",
        strategy_name="s",
        assignments=[],
        robot_schedules=[
            RobotTaskSequence(robot_id="r1", charging_actions=[action])
        ],
    )
    state = _state()
    state.chargers.append(
        Charger(
            charger_id="c2",
            position=Position(x=1, y=0),
            charging_rate=10,
        )
    )
    state.robots[0].battery = 20
    store = RuntimeStateStore(
        RuntimeStateBuilder().build_robot_states(state, plan),
        [],
        active_plan=plan,
        warehouse_state=state,
    )
    engine = ExecutionEngine()

    engine.step(0, plan, store)
    engine.step(1, plan, store)

    robot = store.get_robot("r1")
    outcome = next(iter(robot.metadata["charging_action_outcomes"].values()))
    assert outcome["status"] == "unserved"
    assert outcome["reason"] == "declared_charger_unavailable"
    assert outcome["declared_charger_id"] == "c2"
    assert robot.battery == 20
    assert store.charger_state["c1"]["occupants"] == set()
    assert store.charger_state["c2"]["occupants"] == set()


def test_runtime_duplicate_charger_identity_is_explicitly_unserved() -> None:
    action = ChargingAction(
        planned_start_time=0,
        planned_end_time=2,
        battery_before=20,
        battery_after=40,
        charging_position=Position(x=0, y=0),
        charger_id="c1",
    )
    plan, store, engine = _charging_only_runtime(
        action,
        battery=20,
        chargers=[
            Charger(
                charger_id="c1",
                position=Position(x=0, y=0),
                charging_rate=10,
            ),
            Charger(
                charger_id="c1",
                position=Position(x=0, y=0),
                charging_rate=10,
            ),
        ],
    )

    engine.step(0, plan, store)

    outcome = next(
        iter(store.get_robot("r1").metadata["charging_action_outcomes"].values())
    )
    assert store.get_robot("r1").battery == 20
    assert outcome["status"] == "unserved"
    assert outcome["failure_code"] == "charging_resource_duplicate_id"


def test_runtime_out_of_zone_charger_is_explicitly_unserved() -> None:
    position = Position(x=1, y=0)
    action = ChargingAction(
        planned_start_time=0,
        planned_end_time=2,
        battery_before=20,
        battery_after=40,
        charging_position=position,
        charger_id="outside",
    )
    plan = GlobalSchedulePlan(
        plan_id="out-of-zone-charge",
        strategy_name="test",
        assignments=[],
        robot_schedules=[
            RobotTaskSequence(robot_id="r1", charging_actions=[action])
        ],
    )
    state = _state()
    state.robots[0].position = position
    state.robots[0].battery = 20
    state.chargers = [
        Charger(
            charger_id="outside",
            position=position,
            charging_rate=10,
        )
    ]
    store = RuntimeStateStore(
        RuntimeStateBuilder().build_robot_states(state, plan),
        [],
        active_plan=plan,
        warehouse_state=state,
    )

    ExecutionEngine().step(0, plan, store)

    outcome = next(
        iter(store.get_robot("r1").metadata["charging_action_outcomes"].values())
    )
    assert store.get_robot("r1").battery == 20
    assert outcome["status"] == "unserved"
    assert outcome["failure_code"] == (
        "charging_resource_not_registered_on_map"
    )


def _charging_only_runtime(
    action: ChargingAction,
    *,
    battery: float,
    chargers: list[Charger],
) -> tuple[GlobalSchedulePlan, RuntimeStateStore, ExecutionEngine]:
    plan = GlobalSchedulePlan(
        plan_id="physical-runtime",
        strategy_name="test",
        assignments=[],
        robot_schedules=[
            RobotTaskSequence(robot_id="r1", charging_actions=[action])
        ],
    )
    state = _state()
    state.robots[0].battery = battery
    state.chargers = chargers
    store = RuntimeStateStore(
        RuntimeStateBuilder().build_robot_states(state, plan),
        [],
        active_plan=plan,
        warehouse_state=state,
    )
    return plan, store, ExecutionEngine()


def test_runtime_charging_is_terminal_only_after_window_end() -> None:
    action = ChargingAction(
        planned_start_time=0,
        planned_end_time=3,
        battery_before=20,
        battery_after=40,
        charging_position=Position(x=0, y=0),
        charger_id="c1",
    )
    plan, store, engine = _charging_only_runtime(
        action,
        battery=20,
        chargers=[
            Charger(
                charger_id="c1",
                position=Position(x=0, y=0),
                charging_rate=10,
            )
        ],
    )

    engine.step(0, plan, store)
    outcome = next(
        iter(store.get_robot("r1").metadata["charging_action_outcomes"].values())
    )
    assert store.get_robot("r1").battery == 30
    assert outcome["status"] == "executing"
    engine.step(1, plan, store)
    assert store.get_robot("r1").battery == 40
    assert outcome["status"] == "target_reached_holding"
    engine.step(2, plan, store)
    assert store.get_robot("r1").battery == 40
    assert outcome["status"] == "target_reached_holding"
    engine.step(3, plan, store)
    assert outcome["status"] == "executed"
    assert outcome["completion_delta"] == 0
    assert outcome["slack_steps"] == 1


def test_simulation_early_stop_waits_for_post_task_charging_window() -> None:
    position = Position(x=0, y=0)
    action = ChargingAction(
        planned_start_time=1,
        planned_end_time=3,
        battery_before=50,
        battery_after=70,
        charging_position=position,
        charger_id="c1",
        anchor_task_id="t1",
    )
    assignment = _assignment("t1", "r1", [(0, 0, 0)])
    record = GlobalTaskRecord(
        task_id="t1",
        order_id="o1",
        wave_id="w1",
        pickup=position,
        delivery=position,
        deadline=20,
        assigned_robot="r1",
        planned_start_time=0,
        planned_end_time=0,
        status=TaskStatus.ASSIGNED,
    )
    plan = GlobalSchedulePlan(
        plan_id="post-task-charge",
        strategy_name="test",
        assignments=[assignment],
        task_records=[record],
        robot_schedules=[
            RobotTaskSequence(
                robot_id="r1",
                task_sequence=["t1"],
                charging_actions=[action],
            )
        ],
    )
    state = _state()

    result = SimulationService(
        SimulationConfig(
            end_time=3,
            enable_event_injection=False,
            enable_replanning=False,
        )
    ).run(state, plan)

    assert result.task_metrics["completed_tasks"] == 1
    assert result.frames[-1].time_step == 3
    assert result.metrics["early_stop_reason"] == "all_tasks_completed"
    assert result.energy_metrics["planned_charging_action_count"] == 1
    assert result.energy_metrics["executed_charging_action_count"] == 1
    assert result.energy_metrics["unserved_charging_request_count"] == 0
    execution_model = result.metrics["execution_energy_model"]
    assert execution_model["scope"] == "simulation_execution"
    assert execution_model["is_planning_estimator"] is False
    assert execution_model["parameters"][
        "movement_energy_rate_per_edge"
    ] == 0.2
    assert result.energy_metrics["execution_energy_model"] == execution_model
    outcome = next(
        iter(
            result.frames[-1]
            .robot_states[0]
            .metadata["charging_action_outcomes"]
            .values()
        )
    )
    assert outcome["status"] == "executed"
    assert outcome["completion_delta"] == 0


def test_runtime_underduration_records_only_physical_energy_and_shortfall() -> None:
    action = ChargingAction(
        planned_start_time=0,
        planned_end_time=2,
        battery_before=20,
        battery_after=40,
        charging_position=Position(x=0, y=0),
        charger_id="c1",
    )
    plan, store, engine = _charging_only_runtime(
        action,
        battery=20,
        chargers=[
            Charger(
                charger_id="c1",
                position=Position(x=0, y=0),
                charging_rate=6,
            )
        ],
    )

    for time_step in range(3):
        engine.step(time_step, plan, store)

    robot = store.get_robot("r1")
    outcome = next(iter(robot.metadata["charging_action_outcomes"].values()))
    assert robot.battery == 32
    assert robot.charging_energy_received == 12
    assert outcome["status"] == "executed_with_energy_shortfall"
    assert outcome["completion_delta"] == 8
    assert outcome["required_steps"] == 4


def test_runtime_battery_deviation_cannot_receive_declared_paper_target() -> None:
    action = ChargingAction(
        planned_start_time=0,
        planned_end_time=2,
        battery_before=20,
        battery_after=40,
        charging_position=Position(x=0, y=0),
        charger_id="c1",
    )
    plan, store, engine = _charging_only_runtime(
        action,
        battery=10,
        chargers=[
            Charger(
                charger_id="c1",
                position=Position(x=0, y=0),
                charging_rate=10,
            )
        ],
    )

    for time_step in range(3):
        engine.step(time_step, plan, store)

    robot = store.get_robot("r1")
    outcome = next(iter(robot.metadata["charging_action_outcomes"].values()))
    assert robot.battery == 30
    assert outcome["observed_battery_before"] == 10
    assert outcome["runtime_required_steps"] == 3
    assert outcome["completion_delta"] == 10


def test_runtime_overlapping_actions_never_double_credit_energy() -> None:
    actions = [
        ChargingAction(
            planned_start_time=0,
            planned_end_time=2,
            battery_before=20,
            battery_after=target,
            charging_position=Position(x=0, y=0),
            charger_id=charger_id,
        )
        for charger_id, target in (("c1", 40), ("c2", 50))
    ]
    plan = GlobalSchedulePlan(
        plan_id="overlap-runtime",
        strategy_name="test",
        assignments=[],
        robot_schedules=[
            RobotTaskSequence(robot_id="r1", charging_actions=actions)
        ],
    )
    state = _state()
    state.robots[0].battery = 20
    state.chargers = [
        Charger(
            charger_id=charger_id,
            position=Position(x=0, y=0),
            charging_rate=20,
        )
        for charger_id in ("c1", "c2")
    ]
    store = RuntimeStateStore(
        RuntimeStateBuilder().build_robot_states(state, plan),
        [],
        active_plan=plan,
        warehouse_state=state,
    )

    ExecutionEngine().step(0, plan, store)

    robot = store.get_robot("r1")
    outcomes = robot.metadata["charging_action_outcomes"].values()
    assert robot.battery == 20
    assert robot.charging_energy_received == 0
    assert {item["reason"] for item in outcomes} == {
        "charging_action_overlap"
    }


def test_runtime_legacy_shared_position_is_ambiguous_and_unserved() -> None:
    action = ChargingAction(
        planned_start_time=0,
        planned_end_time=2,
        battery_before=20,
        battery_after=40,
        charging_position=Position(x=0, y=0),
    )
    plan, store, engine = _charging_only_runtime(
        action,
        battery=20,
        chargers=[
            Charger(
                charger_id=charger_id,
                position=Position(x=0, y=0),
                charging_rate=10,
            )
            for charger_id in ("c1", "c2")
        ],
    )

    engine.step(0, plan, store)

    robot = store.get_robot("r1")
    outcome = next(iter(robot.metadata["charging_action_outcomes"].values()))
    assert robot.battery == 20
    assert outcome["status"] == "unserved"
    assert outcome["reason"] == "charging_resource_identity_ambiguous"


def test_infeasible_paper_charging_is_reported_as_unserved_not_applied() -> None:
    action = ChargingAction(
        planned_start_time=0,
        planned_end_time=1,
        battery_before=20,
        battery_after=40,
        charging_position=Position(x=0, y=0),
    )
    plan = GlobalSchedulePlan(
        plan_id="unserved-charge",
        strategy_name="s",
        assignments=[],
        robot_schedules=[
            RobotTaskSequence(robot_id="r1", charging_actions=[action])
        ],
    )
    state = _state()
    state.robots[0].position = Position(x=3, y=3)
    state.robots[0].battery = 20
    store = RuntimeStateStore(
        RuntimeStateBuilder().build_robot_states(state, plan),
        [],
        active_plan=plan,
        warehouse_state=state,
    )
    engine = ExecutionEngine()
    frames = []
    for time_step in range(2):
        engine.step(time_step, plan, store)
        frames.append(store.snapshot(time_step, plan_id=plan.plan_id))
    metrics = SimulationMetricsCalculator().calculate(frames, plan, [])

    outcome = next(
        iter(store.get_robot("r1").metadata["charging_action_outcomes"].values())
    )
    assert outcome["status"] == "unserved"
    assert outcome["reason"] == "robot_not_at_charging_position"
    assert store.get_robot("r1").battery == 20
    assert metrics["energy_metrics"]["executed_charging_action_count"] == 0
    assert metrics["energy_metrics"]["unserved_charging_request_count"] == 1


def test_future_event_extends_horizon_and_records_exposure_unless_explicitly_ignored() -> None:
    event = SimulationEvent(
        event_id="e1",
        event_type=EventType.BATTERY_DROP,
        trigger_time=5,
        target_id="r1",
        description="controlled drop",
        payload={"drop_amount": 3},
    )
    state = _state(event=event)
    plan = GlobalSchedulePlan(
        plan_id="event",
        strategy_name="s",
        assignments=[_assignment("t1", "r1", [(0, 0, 0), (1, 1, 0)])],
        task_records=[_record("t1", assigned_robot="r1")],
    )
    covered = SimulationService(
        SimulationConfig(
            end_time=1,
            enable_replanning=False,
            ignore_future_events=False,
        )
    ).run(state, plan)
    ignored = SimulationService(
        SimulationConfig(
            end_time=1,
            enable_replanning=False,
            ignore_future_events=True,
        )
    ).run(state, plan)

    evidence = covered.event_exposures[0]
    assert covered.frames[-1].time_step == 5
    assert evidence["scheduled"] is True
    assert evidence["injected"] is True
    assert evidence["effective"] is True
    assert evidence["affected_robot_ids"] == ["r1"]
    assert evidence["replan_triggered"] is True
    assert evidence["replan_applied"] is False
    assert ignored.frames[-1].time_step == 1
    assert ignored.event_exposures[0]["injected"] is False


def test_legacy_terminal_timestamp_does_not_hide_physical_occupancy() -> None:
    warehouse_map = _map(
        metadata={"resource_capacities": {"workstations": {"4,4": 1}}}
    )
    released = RuntimeRobotState(
        robot_id="released",
        position=Position(x=4, y=4),
        battery=80,
        status=RobotStatus.IDLE,
        metadata={"terminal_resource_release_time": 1},
    )
    active = RuntimeRobotState(
        robot_id="active",
        position=Position(x=4, y=4),
        battery=80,
        status=RobotStatus.BUSY,
        current_task_id="t",
    )
    report = RuntimeConflictAnalyzer(warehouse_map).analyze(
        [SimulationFrame(time_step=3, robot_states=[released, active], task_states=[])]
    )
    congestion_report = RuntimeConflictAnalyzer(_map()).analyze(
        [
            SimulationFrame(
                time_step=0,
                robot_states=[
                    RuntimeRobotState(
                        robot_id="r1",
                        position=Position(x=1, y=0),
                        battery=80,
                        status=RobotStatus.BUSY,
                        current_task_id="t1",
                    ),
                    RuntimeRobotState(
                        robot_id="r2",
                        position=Position(x=2, y=0),
                        battery=80,
                        status=RobotStatus.BUSY,
                        current_task_id="t2",
                    ),
                ],
                task_states=[],
            )
        ]
    )

    # A timestamp alone is not physical departure evidence.  Both robot bodies
    # remain observable; capacity overflow is a shared-resource wait, not a
    # fabricated collision.
    assert report.shared_resource_waits == 1
    assert report.runtime_collision_events == 0
    assert report.robot_time_samples == 2
    assert congestion_report.robot_time_samples == 2
    assert congestion_report.congestion_exposure_samples == 1
    assert congestion_report.proximity_warning_samples == 1
    assert congestion_report.congestion_exposure_per_robot_time == 0.5
    assert congestion_report.proximity_warning_per_robot_time == 0.5


def test_deadline_metrics_expose_all_task_and_late_only_means() -> None:
    tasks = [
        RuntimeTaskState(
            task_id="late",
            status=TaskStatus.COMPLETED,
            finish_time=12,
            delivery_done=True,
            metadata={"deadline": 10},
        ),
        RuntimeTaskState(
            task_id="on-time",
            status=TaskStatus.COMPLETED,
            finish_time=8,
            delivery_done=True,
            metadata={"deadline": 10},
        ),
    ]

    metrics = SimulationMetricsCalculator._deadline_metrics(tasks, current_time=12)

    assert metrics["total_lateness"] == 2
    assert metrics["average_lateness_all_tasks"] == 1.0
    assert metrics["average_lateness_late_tasks"] == 2.0
    assert metrics["average_lateness"] == 2.0
    assert metrics["execution_on_time_rate"] == 0.5
    assert metrics["deadline_utility"] == 0.9
