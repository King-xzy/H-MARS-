"""Tests for SimulationService."""

import json
from pathlib import Path

from hmars.algorithms.path_planning_service import PathPlanningService
from hmars.algorithms.task_allocator import TaskAllocator
from hmars.core.enums import EventType
from hmars.core.models import SimulationEvent
from hmars.data.repository import WarehouseRepository
from hmars.simulation import SimulationConfig, SimulationService, save_simulation_result
from hmars.simulation.replan_service import ReplanService
from hmars.simulation.schemas import ReplanResult
from hmars.wes.wave_service import WESService


def test_simulation_service_run_and_save(tmp_path) -> None:
    state = WarehouseRepository("data/sample").load_state()
    wes = WESService(current_time=0).run(state)
    plan = TaskAllocator().allocate_waves(wes["waves"], state.robots, state.warehouse_map)[0]
    plan = PathPlanningService().plan_multiple([plan], state.robots, wes["tasks"], state.warehouse_map)[0]
    result = SimulationService(SimulationConfig(end_time=10, enable_event_injection=False)).run(state, plan)
    saved = save_simulation_result(result, str(tmp_path))

    assert result.frames
    assert "completed_task_count" in result.metrics
    assert "runtime_collision_events" in result.runtime_conflict_report
    assert result.quality_report["collision_count_deprecated"] is True
    assert result.quality_report["collision_count"] == (
        result.runtime_conflict_report["runtime_collision_events"]
        + result.runtime_conflict_report["edge_swap_events"]
    )
    assert result.task_metrics["simulated_tasks"] == len(result.frames[-1].task_states)
    assert "deadline_satisfaction_normalized" in result.deadline_metrics
    assert "robots_below_warning_threshold" in result.energy_metrics
    assert result.report
    assert Path(saved).exists()
    payload = json.loads(Path(saved).read_text(encoding="utf-8"))
    assert payload["runtime_conflict_report"]["collision_count_deprecated"] is True
    assert payload["task_metrics"] == result.task_metrics


def test_simulation_records_skipped_replan_when_limit_reached() -> None:
    state = WarehouseRepository("data/sample").load_state()
    wes = WESService(current_time=0).run(state)
    plan = TaskAllocator().allocate_waves(wes["waves"], state.robots, state.warehouse_map)[0]
    plan = PathPlanningService().plan_multiple([plan], state.robots, wes["tasks"], state.warehouse_map)[0]
    result = SimulationService(SimulationConfig(end_time=25, max_replans=0)).run(state, plan)
    assert result.replan_triggers
    assert result.replan_results
    assert result.replan_results[0].skipped is True
    assert result.replan_results[0].skipped_reason == "max_replans_reached"


def test_simulation_records_selected_replan_policy() -> None:
    state = WarehouseRepository("data/sample").load_state()
    wes = WESService(current_time=0).run(state)
    plan = TaskAllocator().allocate_waves(
        wes["waves"], state.robots, state.warehouse_map
    )[0]
    plan = PathPlanningService().plan_multiple(
        [plan], state.robots, wes["tasks"], state.warehouse_map
    )[0]

    result = SimulationService(
        SimulationConfig(
            end_time=2,
            enable_event_injection=False,
            replan_policy="global",
        )
    ).run(state, plan)

    assert result.metrics["replan_policy"] == "global"


def test_rejected_replan_does_not_mark_remaining_tasks_as_replanned(monkeypatch) -> None:
    state = WarehouseRepository("data/sample").load_state()
    wes = WESService(current_time=0).run(state)
    plan = TaskAllocator().allocate_waves(
        wes["waves"], state.robots, state.warehouse_map
    )[0]
    plan = PathPlanningService().plan_multiple(
        [plan], state.robots, wes["tasks"], state.warehouse_map
    )[0]
    target_robot = state.robots[0].robot_id
    state.events = [
        SimulationEvent(
            event_id="battery-drop",
            event_type=EventType.BATTERY_DROP,
            trigger_time=1,
            target_id=target_robot,
            description="force a rejected replan",
            payload={"drop_amount": 1},
        )
    ]

    def reject_replan(self, trigger, current_state, current_plan, runtime_store, remaining_tasks):
        return ReplanResult(
            replan_id="rejected",
            reason=trigger.reason,
            affected_tasks=[task.task_id for task in remaining_tasks[:1]],
            old_plan_id=current_plan.plan_id,
            new_plan_id=None,
            success=False,
            explanation="test rejection",
            metadata={"attempt_trace": []},
        )

    monkeypatch.setattr(ReplanService, "replan", reject_replan)
    result = SimulationService(
        SimulationConfig(end_time=1, enable_event_injection=True, max_replans=1)
    ).run(state, plan)

    assert result.replan_results[0].success is False
    assert result.replan_results[0].metadata["execution_plan_applied"] is False
    assert all(task.replanned is False for task in result.frames[-1].task_states)
