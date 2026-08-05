"""Tests for SimulationMetricsCalculator."""

from hmars.core.enums import RobotStatus, TaskStatus
from hmars.core.models import Position, ReplanResult, ScheduleAssignment, SchedulePlan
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
    assert metrics["task_metrics"] == {
        "planned_tasks": 0,
        "simulated_tasks": 1,
        "completed_tasks": 1,
        "failed_tasks": 0,
        "unassigned_tasks": 1,
        "inserted_runtime_tasks": 1,
        "completion_rate": 1.0,
    }
    assert metrics["deadline_metrics"]["deadline_satisfaction_normalized"] == 1.0
    assert metrics["energy_metrics"]["energy_failure_count"] == 0


def test_simulation_metrics_use_one_execution_quality_contract() -> None:
    plan = SchedulePlan(
        plan_id="p",
        strategy_name="s",
        assignments=[
            ScheduleAssignment(
                task_id="t1",
                order_id="o1",
                robot_id="r1",
            )
        ],
    )
    first = SimulationFrame(
        time_step=0,
        robot_states=[
            RuntimeRobotState(
                robot_id="r1",
                position=Position(x=0, y=0),
                battery=35,
                status=RobotStatus.CHARGING,
                current_task_id="t1",
            ),
            RuntimeRobotState(
                robot_id="r2",
                position=Position(x=3, y=3),
                battery=5,
                status=RobotStatus.FAULT,
                fault_reason="battery_depleted",
            ),
        ],
        task_states=[
            RuntimeTaskState(
                task_id="t1",
                assigned_robot_id="r1",
                status=TaskStatus.RUNNING,
                metadata={"deadline": 3},
            )
        ],
    )
    last = SimulationFrame(
        time_step=4,
        robot_states=[
            RuntimeRobotState(
                robot_id="r1",
                position=Position(x=1, y=0),
                battery=25,
                status=RobotStatus.IDLE,
            ),
            RuntimeRobotState(
                robot_id="r2",
                position=Position(x=3, y=3),
                battery=5,
                status=RobotStatus.FAULT,
                fault_reason="battery_depleted",
            ),
        ],
        task_states=[
            RuntimeTaskState(
                task_id="t1",
                assigned_robot_id="r1",
                status=TaskStatus.COMPLETED,
                delivery_done=True,
                finish_time=4,
                delay=1,
                metadata={"deadline": 3},
            )
        ],
    )

    metrics = SimulationMetricsCalculator().calculate([first, last], plan, [])

    assert metrics["task_metrics"] == {
        "planned_tasks": 1,
        "simulated_tasks": 1,
        "completed_tasks": 1,
        "failed_tasks": 0,
        "unassigned_tasks": 0,
        "inserted_runtime_tasks": 0,
        "completion_rate": 1.0,
    }
    assert metrics["deadline_metrics"] == {
        "total_task_count": 1,
        "completed_task_count": 1,
        "on_time_task_count": 0,
        "late_task_count": 1,
        "total_lateness": 1,
        "average_lateness": 1.0,
        "average_lateness_all_tasks": 1.0,
        "average_lateness_late_tasks": 1.0,
        "max_lateness": 1,
        "deadline_evaluated_task_count": 1,
        "on_time_rate": 0.0,
        "execution_on_time_rate": 0.0,
        "deadline_utility": 0.6667,
        "deadline_satisfaction_normalized": 0.0,
    }
    assert metrics["execution_on_time_rate"] == 0.0
    assert metrics["deadline_utility"] == 0.6667
    assert metrics["average_lateness_all_tasks"] == 1.0
    assert metrics["average_lateness_late_tasks"] == 1.0
    expected_energy_metrics = {
        "minimum_battery": 5.0,
        "robots_below_warning_threshold": 2,
        "robots_below_critical_threshold": 1,
        "energy_failure_count": 1,
        "charging_action_count": 1,
            "planned_charging_action_count": 0,
            "executed_charging_action_count": 0,
            "charging_energy_shortfall_count": 0,
            "charging_energy_shortfall_total": 0,
            "unserved_charging_request_count": 0,
        "warning_threshold": 30.0,
        "critical_threshold": 10.0,
    }
    assert expected_energy_metrics.items() <= metrics["energy_metrics"].items()


def test_replan_success_counts_only_plan_changes_applied_to_runtime() -> None:
    frame = SimulationFrame(
        time_step=0,
        robot_states=[],
        task_states=[],
    )
    proposed_only = ReplanResult(
        replan_id="proposal-only",
        reason="blocked aisle",
        affected_tasks=[],
        old_plan_id="plan-0",
        new_plan_id="plan-1",
        success=True,
        metadata={"execution_plan_applied": False},
    )
    applied = ReplanResult(
        replan_id="applied",
        reason="urgent order",
        affected_tasks=[],
        old_plan_id="plan-0",
        new_plan_id="plan-2",
        success=True,
        metadata={"execution_plan_applied": True},
    )

    metrics = SimulationMetricsCalculator().calculate(
        [frame],
        SchedulePlan(plan_id="plan-0", strategy_name="s", assignments=[]),
        [proposed_only, applied],
    )

    assert metrics["total_replan_count"] == 2
    assert metrics["successful_replan_count"] == 1
    assert metrics["failed_replan_count"] == 1


def test_benign_no_replan_required_is_neither_applied_nor_failed() -> None:
    frame = SimulationFrame(time_step=0, robot_states=[], task_states=[])
    benign = ReplanResult(
        replan_id="benign-noop",
        reason="impact already resolved",
        affected_tasks=[],
        old_plan_id="plan-0",
        new_plan_id="plan-0",
        success=True,
        skipped=True,
        skipped_reason="no_replan_required",
        metadata={
            "execution_plan_applied": False,
            "benign_skip": True,
        },
    )

    metrics = SimulationMetricsCalculator().calculate(
        [frame],
        SchedulePlan(plan_id="plan-0", strategy_name="s", assignments=[]),
        [benign],
    )

    assert metrics["total_replan_count"] == 1
    assert metrics["successful_replan_count"] == 0
    assert metrics["failed_replan_count"] == 0
    assert metrics["benign_skipped_replan_count"] == 1


def test_ambiguous_benign_label_counts_as_failed_replan() -> None:
    frame = SimulationFrame(time_step=0, robot_states=[], task_states=[])
    ambiguous = ReplanResult(
        replan_id="ambiguous-noop",
        reason="unverified label",
        affected_tasks=[],
        old_plan_id="plan-0",
        new_plan_id="plan-0",
        success=True,
        skipped=True,
        skipped_reason="no_replan_required",
        metadata={"benign_skip": True},
    )

    metrics = SimulationMetricsCalculator().calculate(
        [frame],
        SchedulePlan(plan_id="plan-0", strategy_name="s", assignments=[]),
        [ambiguous],
    )

    assert metrics["successful_replan_count"] == 0
    assert metrics["benign_skipped_replan_count"] == 0
    assert metrics["failed_replan_count"] == 1
