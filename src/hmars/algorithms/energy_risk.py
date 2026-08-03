"""Energy risk analysis for H-MARS schedule plans."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from statistics import mean
from typing import Any

from hmars.algorithms.battery_model import BatteryModel
from hmars.core.models import Robot, RobotPath, ScheduleAssignment, SchedulePlan, Task


@dataclass(frozen=True)
class EnergyRiskSummary:
    """Aggregate energy risk summary for one schedule plan."""

    total_assignments: int
    feasible_assignment_count: int
    infeasible_assignment_count: int
    low_battery_robot_count: int
    critical_robot_count: int
    average_consumption: float
    max_consumption: float
    total_consumption: float
    risk_score: float
    high_risk_assignments: list[dict[str, Any]]
    robot_energy_details: list[dict[str, Any]]


class EnergyRiskAnalyzer:
    """Analyze energy feasibility and post-task battery risks."""

    def __init__(self, battery_model: BatteryModel | None = None):
        """Create an energy risk analyzer."""

        self.battery_model = battery_model or BatteryModel()

    def analyze_plan(self, plan: SchedulePlan, robots: list[Robot], tasks: list[Task]) -> dict[str, Any]:
        """Analyze all assignments in a plan and return a structured summary."""

        robots_by_id = {robot.robot_id: robot for robot in robots}
        tasks_by_id = {task.task_id: task for task in tasks}
        details: list[dict[str, Any]] = []
        warnings: list[str] = []
        schedules = {schedule.robot_id: schedule for schedule in plan.robot_schedules}
        charging_approach_infeasible_actions = [
            {
                "robot_id": schedule.robot_id,
                "action_index": action_index,
                "planned_start_time": int(action.planned_start_time),
                "planned_end_time": int(action.planned_end_time),
                "arrival_battery_before": round(float(action.battery_before), 4),
                "charging_position": (
                    action.charging_position.model_dump(mode="json")
                    if action.charging_position is not None
                    else None
                ),
            }
            for schedule in plan.robot_schedules
            for action_index, action in enumerate(schedule.charging_actions)
            if float(action.battery_before) < 0.0
        ]
        assignments_by_robot: dict[str, list[Any]] = {}
        for assignment in plan.assignments:
            assignments_by_robot.setdefault(assignment.robot_id, []).append(assignment)
        for robot_id, robot_assignments in assignments_by_robot.items():
            source_robot = robots_by_id.get(robot_id)
            if source_robot is None:
                warnings.append(f"missing_robot:{robot_id}")
                continue
            robot = deepcopy(source_robot)
            schedule = schedules.get(robot_id)
            charging_actions = sorted(
                schedule.charging_actions if schedule is not None else [],
                key=lambda action: action.planned_end_time,
            )
            action_index = 0
            for assignment in sorted(
                robot_assignments,
                key=lambda item: (item.planned_start_time or 0, item.task_id),
            ):
                applied_actions = []
                while (
                    action_index < len(charging_actions)
                    and charging_actions[action_index].planned_end_time
                    <= (assignment.planned_end_time or assignment.planned_start_time or 0)
                ):
                    action = charging_actions[action_index]
                    # A robot that depletes before reaching the charger cannot
                    # receive the paper charge.  Keep the invalid action in
                    # evidence and continue from the physical pre-charge state.
                    if float(action.battery_before) >= 0.0:
                        robot.battery = action.battery_after
                        if action.charging_position is not None:
                            robot.position = deepcopy(action.charging_position)
                        applied_actions.append(action)
                    action_index += 1
                task = tasks_by_id.get(assignment.task_id)
                if task is None:
                    warnings.append(f"missing_task:{assignment.task_id}")
                    continue
                analysis_assignment = assignment
                if applied_actions:
                    analysis_assignment = _assignment_after_charge(
                        assignment,
                        max(action.planned_end_time for action in applied_actions),
                    )
                result = self.battery_model.estimate_consumption(
                    robot,
                    task,
                    analysis_assignment,
                )
                detail = asdict(result)
                detail["battery_before"] = round(robot.battery, 4)
                detail["applied_planned_charging_actions"] = len(applied_actions)
                detail["sequence_index"] = len(details)
                details.append(detail)
                robot.battery = result.remaining_battery
                robot.position = deepcopy(task.delivery_location)

        consumptions = [float(detail["total_consumption"]) for detail in details]
        infeasible = [detail for detail in details if not detail["feasible"]]
        low = [detail for detail in details if detail["risk_level"] in {"low_battery", "critical", "infeasible"}]
        critical = [detail for detail in details if detail["risk_level"] in {"critical", "infeasible"}]
        high_risk = [detail for detail in details if detail["risk_level"] in {"low_battery", "critical", "infeasible"}]
        risk_score = (
            len(infeasible) * 5.0
            + len(critical) * 3.0
            + len(low) * 1.5
            + (mean(consumptions) / 20.0 if consumptions else 0.0)
        )
        summary = EnergyRiskSummary(
            total_assignments=len(plan.assignments),
            feasible_assignment_count=len(details) - len(infeasible),
            infeasible_assignment_count=len(infeasible),
            low_battery_robot_count=len({detail["robot_id"] for detail in low}),
            critical_robot_count=len({detail["robot_id"] for detail in critical}),
            average_consumption=round(mean(consumptions), 4) if consumptions else 0.0,
            max_consumption=max(consumptions) if consumptions else 0.0,
            total_consumption=round(sum(consumptions), 4),
            risk_score=round(risk_score, 4),
            high_risk_assignments=high_risk,
            robot_energy_details=details,
        )
        data = asdict(summary)
        data["normalized_risk_score"] = round(
            risk_score / max(risk_score + len(plan.assignments), 1.0),
            4,
        )
        data["warnings"] = warnings
        data["charging_approach_infeasible_actions"] = (
            charging_approach_infeasible_actions
        )
        return data


def _assignment_after_charge(
    assignment: ScheduleAssignment,
    charge_end_time: int,
) -> ScheduleAssignment:
    """Return the task-execution suffix after an embedded charging prefix."""

    if assignment.path is None:
        return assignment
    suffix = [
        deepcopy(step)
        for step in assignment.path.path
        if int(step.t) >= int(charge_end_time)
    ]
    if not suffix:
        return assignment
    distance = sum(
        abs(int(current.position.x) - int(previous.position.x))
        + abs(int(current.position.y) - int(previous.position.y))
        for previous, current in zip(suffix, suffix[1:])
    )
    return assignment.model_copy(
        update={
            "path": RobotPath(
                robot_id=assignment.robot_id,
                path=suffix,
                distance=float(distance),
                estimated_time=max(0, suffix[-1].t - suffix[0].t),
                congestion_risk=assignment.path.congestion_risk,
            )
        },
        deep=True,
    )
