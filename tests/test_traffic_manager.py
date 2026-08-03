"""Tests for TrafficManager analysis and plan updates."""

from hmars.algorithms.traffic_manager import TrafficManager
from hmars.core.models import (
    PathStep,
    Position,
    RobotPath,
    ScheduleAssignment,
    SchedulePlan,
    WarehouseMap,
)
from hmars.data.repository import WarehouseRepository
from hmars.wes.wave_service import WESService
from hmars.algorithms.task_allocator import TaskAllocator


def test_traffic_manager_analyze_and_apply() -> None:
    """TrafficManager should write traffic metrics and explanation into a plan."""

    state = WarehouseRepository("data/sample").load_state()
    wes_result = WESService(current_time=0).run(state)
    plan = TaskAllocator().allocate_wave(wes_result["waves"][0], state.robots, state.warehouse_map)[0]
    plan.assignments = plan.assignments[:2]
    plan.assignments[0].path = RobotPath(
        robot_id=plan.assignments[0].robot_id,
        path=[PathStep(t=0, position=Position(x=0, y=0)), PathStep(t=1, position=Position(x=1, y=0))],
        distance=1,
        estimated_time=1,
    )
    plan.assignments[1].path = RobotPath(
        robot_id=plan.assignments[1].robot_id,
        path=[PathStep(t=0, position=Position(x=1, y=0)), PathStep(t=1, position=Position(x=0, y=0))],
        distance=1,
        estimated_time=1,
    )
    manager = TrafficManager(state.warehouse_map)
    analysis = manager.analyze_plan(plan, state.robots, wes_result["tasks"], state.chargers)
    updated = manager.apply_analysis_to_plan(plan, analysis)

    assert analysis["conflict_summary"]["conflict_count"] > 0
    assert "traffic_conflict_count" in updated.metrics
    assert "traffic_severity_score" in updated.metrics
    assert "Traffic analysis found" in updated.explanation
    assert analysis["has_critical_conflict"] is True
    assert analysis["recommended_next_step"] == "replan_required"


def test_soft_density_risk_does_not_force_hard_replanning() -> None:
    workstation = Position(x=2, y=2)
    warehouse_map = WarehouseMap(
        width=6,
        height=6,
        obstacles=[],
        narrow_aisles=[],
        workstations=[workstation],
        delivery_points=[],
        charging_zones=[],
        congestion_zones=[],
    )
    positions = [
        Position(x=2, y=2),
        Position(x=1, y=2),
        Position(x=3, y=2),
    ]
    assignments = [
        ScheduleAssignment(
            task_id=f"task_{index}",
            order_id=f"order_{index}",
            robot_id=f"robot_{index}",
            path=RobotPath(
                robot_id=f"robot_{index}",
                path=[PathStep(t=0, position=position)],
                distance=0,
                estimated_time=0,
            ),
        )
        for index, position in enumerate(positions)
    ]
    plan = SchedulePlan(
        plan_id="soft-density",
        strategy_name="test",
        assignments=assignments,
    )

    analysis = TrafficManager(warehouse_map).analyze_plan(
        plan,
        robots=[],
        tasks=[],
    )
    updated = TrafficManager(warehouse_map).apply_analysis_to_plan(
        plan,
        analysis,
    )

    assert analysis["conflict_summary"]["hard_conflict_count"] == 0
    assert analysis["conflict_summary"]["soft_risk_count"] == 1
    assert analysis["has_critical_conflict"] is False
    assert analysis["recommended_next_step"] == "accept_with_wait_actions"
    assert not any(
        item.startswith("traffic_conflict:workstation_congestion")
        for item in updated.violations
    )
