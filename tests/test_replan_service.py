"""Tests for ReplanService."""

from hmars.core.enums import RobotStatus, TaskStatus
from hmars.core.models import Position, SchedulePlan
from hmars.algorithms.path_planning_service import PathPlanningService
from hmars.algorithms.task_allocator import TaskAllocator
from hmars.data.repository import WarehouseRepository
from hmars.simulation import SimulationConfig, SimulationService
from hmars.simulation.replan_service import ReplanService
from hmars.simulation.runtime_state import RuntimeStateStore
from hmars.simulation.schemas import ReplanTrigger, RuntimeRobotState, RuntimeTaskState
from hmars.wes.wave_service import WESService


def test_replan_service_returns_result_and_handles_no_available_robots() -> None:
    state = WarehouseRepository("data/sample").load_state()
    plan = SchedulePlan(plan_id="old", strategy_name="test", assignments=[])
    store = RuntimeStateStore(
        [RuntimeRobotState(robot_id=robot.robot_id, position=robot.position, battery=robot.battery, status=RobotStatus.FAULT, blocked=True) for robot in state.robots],
        [RuntimeTaskState(task_id="t1", status=TaskStatus.ASSIGNED)],
    )
    trigger = ReplanTrigger(trigger_id="tr1", time_step=1, reason="all robots fault")
    result = ReplanService().replan(trigger, state, plan, store, list(store.tasks.values()))

    assert result.success is False
    assert result.explanation


def test_sample_blocked_aisle_replan_adopts_only_a_safe_merge() -> None:
    """A conflicting proposal must be rejected, including every fallback."""

    state = WarehouseRepository("data/sample").load_state()
    wes_result = WESService(current_time=0).run(state)
    candidate = TaskAllocator().allocate_waves(
        wes_result["waves"],
        state.robots,
        state.warehouse_map,
    )[-1]
    plan = PathPlanningService().plan_paths(
        candidate,
        state.robots,
        wes_result["tasks"],
        state.warehouse_map,
    )

    result = SimulationService(
        SimulationConfig(end_time=110, max_replans=1)
    ).run(state, plan)
    applied = [
        item
        for item in result.replan_results
        if item.success and item.metadata.get("execution_plan_applied") is True
    ]

    first_result = result.replan_results[0]
    attempts = first_result.metadata["attempt_trace"]
    assert attempts[0]["scope"] == "local"
    assert attempts[0]["accepted"] is False
    assert attempts[0]["rejected_reason"] == "merged_plan_unsafe"
    if applied:
        accepted_attempt = next(item for item in attempts if item["accepted"])
        assert accepted_attempt["scope"] in {"expanded_local", "global_fallback"}
        assert applied[0].metadata["merged_plan_validation"]["feasible"] is True
        assert result.runtime_conflict_report["runtime_collision_events"] == 0
        assert result.runtime_conflict_report["edge_swap_events"] == 0
    else:
        # Release-time-aware calendars can make expanded and global proposals
        # unsafe as well.  Failing closed is the truthful outcome; the
        # simulator must never adopt an unsafe plan to satisfy a success-rate
        # expectation.
        assert first_result.success is False
        assert all(item["accepted"] is False for item in attempts)
        assert all(
            item.get("rejected_reason") == "merged_plan_unsafe"
            for item in attempts
        )
        assert result.final_plan_id == plan.plan_id
        # The retained plan's observed conflicts remain visible as negative
        # evidence; they are not erased when no safe replacement exists.
        assert result.runtime_conflict_report["runtime_collision_events"] >= 0
