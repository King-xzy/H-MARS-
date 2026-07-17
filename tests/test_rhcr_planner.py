"""Tests for RHCR rolling-window path planning."""

from hmars.algorithms.rhcr_planner import RHCRPlanner
from hmars.algorithms.task_allocator import TaskAllocator
from hmars.data.repository import WarehouseRepository
from hmars.wes.wave_service import WESService


def test_rhcr_planner_returns_window_metrics() -> None:
    """RHCR should return path and rolling-window conflict metrics."""

    state = WarehouseRepository("data/sample").load_state()
    wes_result = WESService(current_time=0).run(state)
    plan = TaskAllocator().allocate_wave(wes_result["waves"][0], state.robots, state.warehouse_map)[0]
    path_plan = RHCRPlanner(state.warehouse_map, window_size=10, replan_interval=5).plan_for_assignments(
        plan,
        state.robots,
        wes_result["tasks"],
    )

    assert path_plan.metrics["planner_name"] == "rhcr"
    assert path_plan.metrics["window_size"] == 10
    assert path_plan.metrics["window_count"] > 0
    assert "window_conflict_count" in path_plan.metrics
    assert path_plan.metrics["path_planned_count"] > 0
