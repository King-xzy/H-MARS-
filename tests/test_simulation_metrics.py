"""Tests for SimulationMetricsCalculator."""

from hmars.core.enums import RobotStatus, TaskStatus
from hmars.core.models import Position, SchedulePlan
from hmars.simulation.schemas import RuntimeRobotState, RuntimeTaskState, SimulationFrame
from hmars.simulation.simulation_metrics import SimulationMetricsCalculator


def test_simulation_metrics_calculate() -> None:
    frame = SimulationFrame(
        time_step=0,
        robot_states=[RuntimeRobotState(robot_id="r1", position=Position(x=0, y=0), battery=80, status=RobotStatus.IDLE)],
        task_states=[RuntimeTaskState(task_id="t1", status=TaskStatus.COMPLETED, delivery_done=True, finish_time=2)],
    )
    metrics = SimulationMetricsCalculator().calculate([frame], SchedulePlan(plan_id="p", strategy_name="s", assignments=[]), [])

    assert metrics["completion_rate"] == 1.0
    assert metrics["total_replan_count"] == 0
    assert metrics["average_robot_battery"] == 80
