"""Tests for full energy workflow integration."""

from hmars.algorithms.charging_service import ChargingService
from hmars.algorithms.path_planning_service import PathPlanningService
from hmars.algorithms.task_allocator import TaskAllocator
from hmars.algorithms.traffic_service import TrafficService
from hmars.data.repository import WarehouseRepository
from hmars.wes.wave_service import WESService


def test_energy_workflow_after_traffic_analysis() -> None:
    """Repository, WES, MRTA, path planning, traffic, and charging should compose."""

    state = WarehouseRepository("data/sample").load_state()
    wes_result = WESService(current_time=0).run(state)
    allocator = TaskAllocator()
    plans = allocator.allocate_waves(wes_result["waves"], state.robots, state.warehouse_map)
    summary = allocator.summarize_plans(plans)
    best_plan = next(plan for plan in plans if plan.plan_id == summary["best_plan_id"])
    path_plan = PathPlanningService().plan_paths(best_plan, state.robots, wes_result["tasks"], state.warehouse_map)
    traffic_plan = TrafficService().analyze_plan(path_plan, state, wes_result["tasks"])
    charging_plan = ChargingService().analyze_plan(traffic_plan, state, wes_result["tasks"])

    assert "charging_decision_count" in charging_plan.metrics
    assert "energy_total_consumption" in charging_plan.metrics
