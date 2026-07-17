"""Tests for prioritized MAPF path planning."""

from hmars.algorithms.mapf_prioritized import PrioritizedMAPFPlanner
from hmars.algorithms.task_allocator import TaskAllocator
from hmars.data.repository import WarehouseRepository
from hmars.wes.wave_service import WESService


def test_prioritized_mapf_fills_assignment_paths() -> None:
    """Prioritized MAPF should fill paths for feasible assignments."""

    state = WarehouseRepository("data/sample").load_state()
    wes_result = WESService(current_time=0).run(state)
    mrta_plans = TaskAllocator().allocate_wave(wes_result["waves"][0], state.robots, state.warehouse_map)
    plan = max(mrta_plans, key=lambda item: item.total_score)
    path_plan = PrioritizedMAPFPlanner(state.warehouse_map).plan_for_assignments(
        plan,
        state.robots,
        wes_result["tasks"],
    )

    assert path_plan.metrics["planner_name"] == "prioritized_mapf"
    assert path_plan.metrics["path_planned_count"] > 0
    assert path_plan.metrics["total_path_distance"] > 0
    assert all(assignment.path is not None for assignment in path_plan.assignments if assignment.task_id not in path_plan.violations)
