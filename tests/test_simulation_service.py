"""Tests for SimulationService."""

from pathlib import Path

from hmars.algorithms.path_planning_service import PathPlanningService
from hmars.algorithms.task_allocator import TaskAllocator
from hmars.data.repository import WarehouseRepository
from hmars.simulation import SimulationConfig, SimulationService, save_simulation_result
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
    assert result.report
    assert Path(saved).exists()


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
