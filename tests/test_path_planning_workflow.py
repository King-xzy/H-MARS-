"""Tests for the Repository to WES to MRTA to path planning workflow."""

import json

from hmars.algorithms.path_planning_service import PathPlanningService, save_path_planning_result
from hmars.algorithms.task_allocator import TaskAllocator
from hmars.data.repository import WarehouseRepository
from hmars.wes.wave_service import WESService


def test_path_planning_service_workflow_and_save(tmp_path) -> None:
    """PathPlanningService should plan paths for the MRTA best plan and save JSON."""

    state = WarehouseRepository("data/sample").load_state()
    wes_result = WESService(current_time=0).run(state)
    allocator = TaskAllocator()
    mrta_plans = allocator.allocate_waves(wes_result["waves"], state.robots, state.warehouse_map)
    summary = allocator.summarize_plans(mrta_plans)
    best_plan = next(plan for plan in mrta_plans if plan.plan_id == summary["best_plan_id"])
    service = PathPlanningService()
    path_plan = service.plan_paths(best_plan, state.robots, wes_result["tasks"], state.warehouse_map)
    path_summary = service.summarize_path_plans([path_plan])
    result = {
        "selected_input_plan_id": best_plan.plan_id,
        "path_planned_plans": [path_plan],
        "summary": path_summary,
    }
    output_path = save_path_planning_result(result, output_dir=str(tmp_path))
    with open(output_path, "r", encoding="utf-8") as file:
        saved = json.load(file)

    assert path_plan.metrics["path_planned_count"] > 0
    assert saved["selected_input_plan_id"] == best_plan.plan_id
    assert saved["summary"]["total_paths_planned"] > 0
