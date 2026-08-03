"""Runtime contracts for the typed terminal robot lifecycle segment."""

from copy import deepcopy

from hmars.core.enums import RobotStatus, TaskStatus
from hmars.core.models import (
    GlobalTaskRecord,
    PathStep,
    Position,
    Robot,
    RobotPath,
    RobotTaskSequence,
    ReplanResult,
    ScheduleAssignment,
    SchedulePlan,
    TerminalEgressPlan,
    WarehouseMap,
    WarehouseState,
)
from hmars.simulation.execution_engine import ExecutionEngine
from hmars.simulation.replan_service import ReplanConfig, ReplanService
from hmars.simulation.runtime_reservations import (
    MergedPlanSafetyValidator,
    RuntimeReservationContext,
)
from hmars.simulation.runtime_state import RuntimeStateStore
from hmars.simulation.schemas import ReplanTrigger, RuntimeRobotState, RuntimeTaskState
from hmars.simulation.simulation_metrics import SimulationMetricsCalculator
from hmars.simulation.simulation_service import SimulationConfig, SimulationService


def _map(*, blocked: list[Position] | None = None) -> WarehouseMap:
    return WarehouseMap(
        width=5,
        height=2,
        obstacles=list(blocked or []),
        narrow_aisles=[],
        workstations=[],
        delivery_points=[Position(x=1, y=0)],
        charging_zones=[],
        congestion_zones=[],
        metadata={
            "terminal_parking": {
                "semantics_version": 1,
                "policy": "fixed_home_bay",
                "bays": [
                    {
                        "parking_id": "bay-r1",
                        "robot_id": "r1",
                        "position": {"x": 4, "y": 0},
                        "capacity": 1,
                    }
                ],
                "bindings": {"r1": "bay-r1"},
            }
        },
    )


def _plan(*, with_egress: bool = True) -> SchedulePlan:
    assignment_path = RobotPath(
        robot_id="r1",
        path=[
            PathStep(t=0, position=Position(x=0, y=0)),
            PathStep(t=1, position=Position(x=1, y=0)),
        ],
        distance=1,
        estimated_time=1,
    )
    assignment = ScheduleAssignment(
        task_id="t1",
        order_id="o1",
        robot_id="r1",
        path=assignment_path,
        planned_start_time=0,
        planned_end_time=1,
    )
    egress = None
    if with_egress:
        egress_path = RobotPath(
            robot_id="r1",
            path=[
                PathStep(t=2, position=Position(x=2, y=0)),
                PathStep(t=3, position=Position(x=3, y=0)),
                PathStep(t=4, position=Position(x=4, y=0)),
            ],
            distance=3,
            estimated_time=3,
        )
        egress = TerminalEgressPlan(
            egress_id="egress-r1-t1",
            robot_id="r1",
            after_task_id="t1",
            planned_start_time=2,
            planned_end_time=4,
            path=egress_path,
            destination_id="bay-r1",
            destination_position=Position(x=4, y=0),
            hold_until=10,
            expected_movement_edges=3,
            expected_energy_consumption=0.6,
            provenance={"task_service_end_time": 1},
        )
    schedule = RobotTaskSequence(
        robot_id="r1",
        task_sequence=["t1"],
        planned_start_time=0,
        planned_end_time=4 if egress is not None else 1,
        terminal_egress=egress,
        route=[
            *assignment_path.path,
            *(egress.path.path if egress is not None else []),
        ],
    )
    return SchedulePlan(
        plan_id="p",
        strategy_name="test",
        assignments=[assignment],
        task_records=[
            GlobalTaskRecord(
                task_id="t1",
                order_id="o1",
                wave_id="w1",
                pickup=Position(x=0, y=0),
                delivery=Position(x=1, y=0),
                deadline=2,
                assigned_robot="r1",
                planned_start_time=0,
                planned_end_time=1,
            )
        ],
        robot_schedules=[schedule],
        plan_scope="global",
    )


def _store(*, completed: bool = False, time_step: int = 0) -> RuntimeStateStore:
    task = RuntimeTaskState(
        task_id="t1",
        order_id="o1",
        assigned_robot_id="r1",
        status=TaskStatus.COMPLETED if completed else TaskStatus.ASSIGNED,
        pickup_location=Position(x=0, y=0),
        delivery_location=Position(x=1, y=0),
        pickup_done=completed,
        delivery_done=completed,
        finish_time=1 if completed else None,
        phase="completed" if completed else "pending",
        metadata={"deadline": 2},
    )
    robot = RuntimeRobotState(
        robot_id="r1",
        position=Position(x=2, y=0) if completed else Position(x=0, y=0),
        battery=80,
        status=RobotStatus.BUSY if completed else RobotStatus.IDLE,
        current_task_id=None if completed else "t1",
        task_phase="terminal_egress" if completed else "idle",
    )
    store = RuntimeStateStore([robot], [task], active_plan=_plan())
    store.current_time = time_step
    return store


def _state() -> WarehouseState:
    return WarehouseState(
        warehouse_map=_map(),
        orders=[],
        robots=[
            Robot(
                robot_id="r1",
                position=Position(x=0, y=0),
                battery=80,
                max_payload=10,
                metadata={"home_parking_id": "bay-r1"},
            )
        ],
        shelves=[],
        chargers=[],
        items=[],
    )


def test_task_completes_before_independent_terminal_egress() -> None:
    plan = _plan()
    store = _store()
    engine = ExecutionEngine(battery_consumption_per_step=0.2)

    engine.step(0, plan, store)
    engine.step(1, plan, store)
    task = store.get_task("t1")
    robot = store.get_robot("r1")
    assert task is not None and task.status == TaskStatus.COMPLETED
    assert task.finish_time == 1
    assert robot is not None and robot.current_task_id is None
    assert robot.status == RobotStatus.BUSY
    assert robot.task_phase == "terminal_egress_pending"
    assert robot.position == Position(x=1, y=0)

    engine.step(2, plan, store)
    assert store.get_robot("r1").position == Position(x=2, y=0)
    assert store.get_task("t1").finish_time == 1
    engine.step(3, plan, store)
    engine.step(4, plan, store)
    robot = store.get_robot("r1")
    assert robot.position == Position(x=4, y=0)
    assert robot.status == RobotStatus.IDLE
    assert robot.task_phase == "parked"
    assert robot.metadata["terminal_egress_status"] == "completed"
    assert robot.metadata["lifecycle_state"] == "parked"
    assert robot.metadata["terminal_egress_movement_edges"] == 3


def test_legacy_plan_holds_completed_robot_in_place() -> None:
    plan = _plan(with_egress=False)
    store = _store()
    engine = ExecutionEngine()
    engine.step(0, plan, store)
    engine.step(1, plan, store)
    position = deepcopy(store.get_robot("r1").position)
    engine.step(2, plan, store)

    robot = store.get_robot("r1")
    assert robot.position == position == Position(x=1, y=0)
    assert robot.task_phase == "legacy_hold_in_place"
    assert robot.metadata["lifecycle_state"] == "legacy_hold_in_place"


def test_simulation_waits_for_egress_and_reports_parking() -> None:
    result = SimulationService(
        SimulationConfig(
            end_time=8,
            enable_event_injection=False,
            enable_replanning=False,
            ignore_future_events=True,
        )
    ).run(_state(), _plan())

    assert result.frames[-1].time_step == 4
    assert result.completed_tasks == ["t1"]
    assert result.metrics["early_stop_reason"] == "all_tasks_completed"
    assert result.metrics["planned_terminal_egress_count"] == 1
    assert result.metrics["completed_terminal_egress_count"] == 1
    assert result.metrics["terminal_egress_completion_rate"] == 1.0
    assert result.metrics["parked_robot_count"] == 1
    assert result.deadline_metrics["on_time_task_count"] == 1


def test_apply_egress_only_plan_preserves_completed_task_evidence() -> None:
    store = _store(completed=True, time_step=2)
    replacement = _plan()
    egress = replacement.robot_schedules[0].terminal_egress
    egress.planned_start_time = 3
    egress.planned_end_time = 5
    egress.path = RobotPath(
        robot_id="r1",
        path=[
            PathStep(t=3, position=Position(x=2, y=0)),
            PathStep(t=4, position=Position(x=3, y=0)),
            PathStep(t=5, position=Position(x=4, y=0)),
        ],
        distance=2,
        estimated_time=2,
    )

    store.apply_plan(
        replacement,
        2,
        affected_task_ids=set(),
        affected_robot_ids={"r1"},
    )

    task = store.get_task("t1")
    robot = store.get_robot("r1")
    assert task.status == TaskStatus.COMPLETED
    assert task.finish_time == 1
    assert robot.current_task_id is None
    assert robot.task_phase == "terminal_egress_pending"
    assert [step["t"] for step in store.reservations["r1"]] == [3, 4, 5]


def test_runtime_reservations_keep_egress_and_parked_occupancy() -> None:
    plan = _plan()
    store = _store(completed=True, time_step=2)
    context = RuntimeReservationContext.build(
        plan,
        store,
        _map(),
        [],
        affected_task_ids=set(),
        current_time=2,
        minimum_horizon=10,
    )

    assert context.reservation_table.get_robot_position("r1", 3) == Position(x=3, y=0)
    assert context.reservation_table.get_robot_position("r1", 4) == Position(x=4, y=0)
    assert context.reservation_table.get_robot_position("r1", 10) == Position(x=4, y=0)
    assert "egress-r1-t1" in context.to_metadata()["retained_terminal_egress_ids"]


def test_replanned_robot_replaces_old_egress_from_observed_tail() -> None:
    """A new suffix must not first consume an egress that merge will replace."""

    plan = _plan()
    store = _store(completed=True, time_step=2)
    context = RuntimeReservationContext.build(
        plan,
        store,
        _map(),
        [],
        affected_task_ids=set(),
        affected_egress_robot_ids={"r1"},
        current_time=2,
        minimum_horizon=10,
    )

    assert context.to_metadata()["retained_terminal_egress_ids"] == []
    assert context.robot_available_time["r1"] == 2
    assert context.reservation_table.get_robot_position("r1", 3) == Position(
        x=2,
        y=0,
    )


def test_merged_validator_rejects_blocked_terminal_egress() -> None:
    plan = _plan()
    store = _store(completed=True, time_step=2)
    result = MergedPlanSafetyValidator().validate(
        plan,
        store,
        _map(blocked=[Position(x=3, y=0)]),
        [],
        current_time=2,
        blocked_cells={(3, 0)},
    )

    assert result.feasible is False
    assert "terminal_egress_blocked_cell" in {
        item["code"] for item in result.violations
    }


def test_event_replans_only_future_egress_from_observed_position() -> None:
    plan = _plan()
    store = _store(completed=True, time_step=2)
    trigger = ReplanTrigger(
        trigger_id="blocked-egress",
        event_id="event-1",
        time_step=2,
        reason="blocked aisle intersects terminal egress",
        affected_robot_ids=["r1"],
        affected_task_ids=[],
        metadata={
            "execution_start_time": 3,
            "blocked_cells": [{"x": 3, "y": 0}],
        },
    )

    result = ReplanService(
        config=ReplanConfig(mapf_max_time=20, reservation_horizon_padding=5)
    ).replan(trigger, _state(), plan, store, [])

    assert result.success is True
    assert result.affected_tasks == []
    assert result.metadata["terminal_egress_replan"] is True
    assert result.new_plan is not None
    assert result.new_plan.assignments[0].planned_end_time == 1
    egress = result.new_plan.robot_schedules[0].terminal_egress
    assert egress is not None
    assert egress.provenance["runtime_replanned"] is True
    assert all(step.position != Position(x=3, y=0) for step in egress.path.path)
    assert egress.path.path[0].position == Position(x=2, y=0)
    assert egress.destination_position == Position(x=4, y=0)

    store.apply_plan(
        result.new_plan,
        2,
        affected_task_ids=set(),
        affected_robot_ids={"r1"},
    )
    assert store.get_task("t1").finish_time == 1
    assert store.get_task("t1").status == TaskStatus.COMPLETED


def test_terminal_egress_metrics_use_observed_final_state() -> None:
    plan = _plan()
    store = _store()
    engine = ExecutionEngine()
    frames = []
    for time_step in range(5):
        engine.step(time_step, plan, store)
        frames.append(store.snapshot(time_step, plan_id=plan.plan_id))

    metrics = SimulationMetricsCalculator().calculate(frames, plan, [])
    assert metrics["planned_terminal_egress_count"] == 1
    assert metrics["completed_terminal_egress_count"] == 1
    assert metrics["failed_terminal_egress_count"] == 0
    assert metrics["terminal_egress_movement_edges"] == 3


def test_faulted_robot_during_egress_remains_a_physical_obstacle() -> None:
    plan = _plan()
    store = _store(completed=True, time_step=2)
    robot = store.get_robot("r1")
    robot.status = RobotStatus.FAULT
    robot.blocked = True
    robot.fault_reason = "runtime_fault_during_terminal_egress"

    ExecutionEngine().step(3, plan, store)
    frame = store.snapshot(3, plan_id=plan.plan_id)
    context = RuntimeReservationContext.build(
        plan,
        store,
        _map(),
        [],
        affected_task_ids=set(),
        affected_egress_robot_ids={"r1"},
        current_time=3,
        minimum_horizon=8,
    )

    assert frame.robot_states[0].position == Position(x=2, y=0)
    assert frame.robot_states[0].status == RobotStatus.FAULT
    assert context.reservation_table.get_robot_position("r1", 8) == Position(x=2, y=0)


def test_egress_replan_versions_do_not_inflate_lifecycle_denominator() -> None:
    initial = _plan()
    replacement = deepcopy(initial)
    replacement.plan_id = "p-egress-r2"
    replacement.robot_schedules[0].terminal_egress.egress_id = (
        "egress-r1-t1-runtime-v2"
    )
    store = _store()
    engine = ExecutionEngine()
    frames = []
    for time_step in range(5):
        engine.step(time_step, replacement, store)
        frames.append(store.snapshot(time_step, plan_id=replacement.plan_id))
    replan = ReplanResult(
        replan_id="replan-egress-v2",
        reason="runtime blocked aisle",
        affected_tasks=[],
        old_plan_id=initial.plan_id,
        new_plan_id=replacement.plan_id,
        success=True,
        metadata={
            "execution_plan_applied": True,
            "terminal_egress_replan": True,
        },
        new_plan=replacement,
    )

    metrics = SimulationMetricsCalculator().calculate(
        frames,
        initial,
        [replan],
    )
    assert metrics["planned_terminal_egress_count"] == 1
    assert metrics["terminal_egress_plan_version_count"] == 2
    assert metrics["completed_terminal_egress_count"] == 1
    assert metrics["terminal_egress_completion_rate"] == 1.0
    assert metrics["terminal_egress_replan_count"] == 1
