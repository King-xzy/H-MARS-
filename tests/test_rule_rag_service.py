"""Tests for RuleRAGService."""

from pathlib import Path

from hmars.algorithms.charging_service import ChargingService
from hmars.algorithms.path_planning_service import PathPlanningService
from hmars.algorithms.task_allocator import TaskAllocator
from hmars.algorithms.traffic_service import TrafficService
from hmars.data.repository import WarehouseRepository
from hmars.rag.rule_rag_service import RuleRAGService
from hmars.rag.serialization import save_rule_rag_result
from hmars.wes.wave_service import WESService


def test_rule_rag_service_checks_and_saves_plan(tmp_path) -> None:
    """RuleRAGService should load rules, check plans, and save JSON."""

    state = WarehouseRepository("data/sample").load_state()
    wes = WESService(current_time=0).run(state)
    plans = TaskAllocator().allocate_waves(wes["waves"], state.robots, state.warehouse_map)[:1]
    path_plans = PathPlanningService().plan_multiple(plans, state.robots, wes["tasks"], state.warehouse_map)
    traffic_plans = TrafficService().analyze_plans(path_plans, state, wes["tasks"])
    charging_plans = ChargingService().analyze_plans(traffic_plans, state, wes["tasks"])

    service = RuleRAGService()
    chunks = service.load_rules()
    checked_plan, result = service.check_plan(charging_plans[0], state, wes["tasks"])
    rag_result = service.check_plans(charging_plans, state, wes["tasks"])
    saved_path = save_rule_rag_result(rag_result, str(tmp_path))

    assert chunks
    assert result.plan_id == checked_plan.plan_id
    assert "rule_violation_count" in checked_plan.metrics
    assert "rule_compliance_score" in checked_plan.metrics
    assert rag_result.summary["checked_plan_count"] == len(charging_plans)
    assert Path(saved_path).exists()
