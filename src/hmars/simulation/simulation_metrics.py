"""Simulation metric calculation."""

from __future__ import annotations

from statistics import mean

from hmars.core.enums import RobotStatus, TaskStatus
from hmars.core.models import ReplanResult, SchedulePlan
from hmars.simulation.schemas import SimulationFrame


class SimulationMetricsCalculator:
    """Calculate execution metrics from frames and replans."""

    def calculate(self, frames: list[SimulationFrame], initial_plan: SchedulePlan, replan_results: list[ReplanResult]) -> dict:
        """Return simulation metrics."""

        last = frames[-1] if frames else None
        task_states = last.task_states if last else []
        robot_states = last.robot_states if last else []
        completed = [task for task in task_states if task.status == TaskStatus.COMPLETED]
        failed = [task for task in task_states if task.status == TaskStatus.FAILED]
        batteries = [robot.battery for robot in robot_states]
        total_distance = sum(robot.completed_path_steps for robot in robot_states)
        min_battery = min(batteries) if batteries else 0.0
        return {
            "total_time_steps": len(frames),
            "completed_task_count": len(completed),
            "failed_task_count": len(failed),
            "completion_rate": round(len(completed) / max(len(task_states), 1), 4),
            "average_task_finish_time": round(mean([task.finish_time for task in completed if task.finish_time is not None]), 4) if completed else 0.0,
            "total_replan_count": len(replan_results),
            "successful_replan_count": sum(1 for result in replan_results if result.success),
            "failed_replan_count": sum(1 for result in replan_results if not result.success),
            "robot_fault_count": sum(1 for robot in robot_states if robot.status == RobotStatus.FAULT),
            "battery_failure_count": sum(1 for robot in robot_states if robot.fault_reason == "battery_depleted"),
            "event_count": sum(len(frame.active_events) for frame in frames),
            "average_robot_battery": round(mean(batteries), 4) if batteries else 0.0,
            "min_robot_battery": min_battery,
            "min_battery": min_battery,
            "max_robot_battery": max(batteries) if batteries else 0.0,
            "total_distance_executed": total_distance,
            "total_execution_distance": total_distance,
            "idle_robot_count": sum(1 for robot in robot_states if robot.status == RobotStatus.IDLE),
            "active_robot_count": sum(1 for robot in robot_states if robot.status == RobotStatus.BUSY),
        }
