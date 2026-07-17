"""Tests for full traffic analysis workflow."""

import json

from hmars.algorithms.path_planning_service import PathPlanningService
from hmars.algorithms.task_allocator import TaskAllocator
from hmars.algorithms.traffic_service import TrafficService, save_traffic_analysis_result
from hmars.data.repository import WarehouseRepository
from hmars.wes.wave_service import WESService


def test_traffic_service_workflow_and_save(tmp_path) -> None:
    """TrafficService should analyze a path-planned best MRTA plan and save JSON."""

    state = WarehouseRepository("data/sample").load_state()
    wes_result = WESService(current_time=0).run(state)
    allocator = TaskAllocator()
    plans = allocator.allocate_waves(wes_result["waves"], state.robots, state.warehouse_map)
    summary = allocator.summarize_plans(plans)
    best_plan = next(plan for plan in plans if plan.plan_id == summary["best_plan_id"])
    path_plan = PathPlanningService().plan_paths(best_plan, state.robots, wes_result["tasks"], state.warehouse_map)
    traffic_plan = TrafficService().analyze_plan(path_plan, state, wes_result["tasks"])
    traffic_summary = TrafficService().summarize_traffic_plans([traffic_plan])
    result = {"analyzed_plans": [traffic_plan], "traffic_summary": traffic_summary}
    output_path = save_traffic_analysis_result(result, output_dir=str(tmp_path))
    with open(output_path, "r", encoding="utf-8") as file:
        saved = json.load(file)

    assert "traffic_conflict_count" in traffic_plan.metrics
    assert saved["traffic_summary"]["plan_count"] == 1
    assert saved["analyzed_plans"][0]["metrics"]["recommended_next_step"]
