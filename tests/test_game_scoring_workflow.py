"""Tests for full game scoring workflow."""

from hmars.algorithms.charging_service import ChargingService
from hmars.algorithms.game_scoring_service import GameScoringService
from hmars.algorithms.path_planning_service import PathPlanningService
from hmars.algorithms.task_allocator import TaskAllocator
from hmars.algorithms.traffic_service import TrafficService
from hmars.data.repository import WarehouseRepository
from hmars.wes.wave_service import WESService


def test_game_scoring_full_pipeline() -> None:
    """WES, MRTA, path, traffic, charging, and game scoring should compose."""

    state = WarehouseRepository("data/sample").load_state()
    wes_result = WESService(current_time=0).run(state)
    plans = TaskAllocator().allocate_waves(wes_result["waves"], state.robots, state.warehouse_map)[:3]
    path_plans = PathPlanningService().plan_multiple(plans, state.robots, wes_result["tasks"], state.warehouse_map)
    traffic_plans = TrafficService().analyze_plans(path_plans, state, wes_result["tasks"])
    charging_plans = ChargingService().analyze_plans(traffic_plans, state, wes_result["tasks"])
    result = GameScoringService().score_plans(charging_plans, context={"tasks": wes_result["tasks"]})

    assert result["summary"]["best_plan_id"]
    assert result["summary"]["plan_count"] == len(charging_plans)
