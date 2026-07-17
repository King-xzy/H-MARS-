"""Tests for charging service."""

import json

from hmars.algorithms.charging_service import ChargingService, save_charging_analysis_result
from hmars.algorithms.path_planning_service import PathPlanningService
from hmars.algorithms.task_allocator import TaskAllocator
from hmars.data.repository import WarehouseRepository
from hmars.wes.wave_service import WESService


def test_charging_service_updates_plan_and_saves_json(tmp_path) -> None:
    """ChargingService should write energy metrics and save structured JSON."""

    state = WarehouseRepository("data/sample").load_state()
    wes_result = WESService(current_time=0).run(state)
    plan = TaskAllocator().allocate_wave(wes_result["waves"][0], state.robots, state.warehouse_map)[0]
    path_plan = PathPlanningService().plan_paths(plan, state.robots, wes_result["tasks"], state.warehouse_map)
    charging_plan = ChargingService().analyze_plan(path_plan, state, wes_result["tasks"])
    summary = ChargingService().summarize_charging_plans([charging_plan])
    output_path = save_charging_analysis_result(
        {"analyzed_plans": [charging_plan], "charging_summary": summary},
        output_dir=str(tmp_path),
    )
    with open(output_path, "r", encoding="utf-8") as file:
        saved = json.load(file)

    assert "energy_risk_score" in charging_plan.metrics
    assert "charging_decision_count" in charging_plan.metrics
    assert "Energy analysis" in charging_plan.explanation
    assert saved["charging_summary"]["plan_count"] == 1
