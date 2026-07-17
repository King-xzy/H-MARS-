"""Tests for the basic CBS planner."""

from hmars.algorithms.cbs_planner import CBSPlanner
from hmars.algorithms.task_allocator import TaskAllocator
from hmars.data.repository import WarehouseRepository
from hmars.wes.wave_service import WESService


def test_cbs_planner_returns_plan_with_metrics() -> None:
    """CBS should return a path plan or a structured fallback without crashing."""

    state = WarehouseRepository("data/sample").load_state()
    wes_result = WESService(current_time=0).run(state)
    plan = TaskAllocator().allocate_wave(wes_result["waves"][0], state.robots, state.warehouse_map)[0]
    path_plan = CBSPlanner(state.warehouse_map, max_iterations=5).plan_for_assignments(
        plan,
        state.robots,
        wes_result["tasks"],
    )

    assert path_plan.metrics["planner_name"] == "cbs"
    assert "cbs_iterations" in path_plan.metrics
    assert "fallback_used" in path_plan.metrics
    assert path_plan.metrics["path_planned_count"] > 0
