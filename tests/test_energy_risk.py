"""Tests for energy risk analysis."""

from hmars.algorithms.energy_risk import EnergyRiskAnalyzer
from hmars.core.models import Position, Robot, ScheduleAssignment, SchedulePlan, Task


def test_energy_risk_analyzer_identifies_low_and_infeasible_assignments() -> None:
    """EnergyRiskAnalyzer should summarize low battery and infeasible task risks."""

    robot = Robot(robot_id="robot_low", position=Position(x=0, y=0), battery=12, max_payload=20)
    task = Task(
        task_id="task_far",
        order_id="order_far",
        pickup_location=Position(x=10, y=0),
        delivery_location=Position(x=20, y=0),
        required_payload=5,
        priority=5,
        deadline=50,
    )
    plan = SchedulePlan(
        plan_id="plan_energy",
        strategy_name="test",
        assignments=[
            ScheduleAssignment(task_id=task.task_id, order_id=task.order_id, robot_id=robot.robot_id)
        ],
    )

    summary = EnergyRiskAnalyzer().analyze_plan(plan, [robot], [task])

    assert summary["total_consumption"] > 0
    assert summary["low_battery_robot_count"] > 0
    assert summary["infeasible_assignment_count"] > 0
    assert summary["risk_score"] >= 0
