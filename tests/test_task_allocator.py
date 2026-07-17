"""Tests for the unified MRTA TaskAllocator."""

from hmars.algorithms.task_allocator import TaskAllocator
from hmars.data.repository import WarehouseRepository
from hmars.wes.wave_service import WESService


def test_task_allocator_generates_strategy_plans_and_summary() -> None:
    """TaskAllocator should generate multiple candidate strategy plans."""

    state = WarehouseRepository("data/sample").load_state()
    wave = WESService(current_time=0).run(state)["waves"][0]
    allocator = TaskAllocator()
    plans = allocator.allocate_wave(wave, state.robots, state.warehouse_map)
    summary = allocator.summarize_plans(plans)
    strategy_names = {plan.strategy_name for plan in plans}

    assert "nearest_greedy" in strategy_names
    assert "auction_based" in strategy_names
    assert "game_balanced" in strategy_names
    assert "ortools_cp_sat" in strategy_names or "ortools_cp_sat_fallback_auction" in strategy_names
    assert summary["best_plan_id"]
    for plan in plans:
        assert plan.model_dump_json()
