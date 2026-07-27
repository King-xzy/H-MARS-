"""Tests for applied runtime replanning and simulation quality feedback."""

from copy import deepcopy

from hmars.algorithms.path_planning_service import PathPlanningService
from hmars.algorithms.task_allocator import TaskAllocator
from hmars.core.enums import EventType
from hmars.core.models import ReplanResult, SimulationEvent
from hmars.data.repository import WarehouseRepository
from hmars.simulation import SimulationConfig, SimulationService
from hmars.simulation.replan_service import ReplanService
from hmars.wes.wave_service import WESService


def test_successful_replan_replaces_active_plan(monkeypatch) -> None:
    """A successful validated ReplanResult must change subsequent frame plan ids."""

    state = WarehouseRepository("data/sample").load_state()
    wes = WESService(current_time=0).run(state)
    plan = TaskAllocator().allocate_waves(wes["waves"], state.robots, state.warehouse_map)[0]
    plan = PathPlanningService().plan_paths(plan, state.robots, wes["tasks"], state.warehouse_map)
    state.events = [
        SimulationEvent(
            event_id="runtime-event",
            event_type=EventType.CHARGER_OCCUPIED,
            trigger_time=1,
            target_id="charger_001",
            description="runtime resource change",
        )
    ]
    replacement = deepcopy(plan)
    replacement.plan_id = "runtime-replacement-v1"

    def fake_replan(self, trigger, current_state, current_plan, runtime_store, remaining_tasks):  # noqa: ANN001
        return ReplanResult(
            replan_id="replan-1",
            reason=trigger.reason,
            affected_tasks=[task.task_id for task in remaining_tasks],
            old_plan_id=current_plan.plan_id,
            new_plan_id=replacement.plan_id,
            success=True,
            new_plan=replacement,
        )

    monkeypatch.setattr(ReplanService, "replan", fake_replan)
    result = SimulationService(SimulationConfig(end_time=3, max_replans=1)).run(state, plan)

    assert result.final_plan_id == replacement.plan_id
    assert result.replan_results[0].metadata["execution_plan_applied"] is True
    assert any(frame.plan_id == replacement.plan_id for frame in result.frames)
    assert "actual_completion" in result.quality_report
    assert "runtime_collision_events" in result.runtime_conflict_report
    assert result.quality_report["collision_count_deprecated"] is True
    assert "return_to_optimization" in result.quality_gate
