"""Robot-task feasibility and scoring for MRTA allocation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from hmars.core.enums import OrderType, RobotStatus
from hmars.core.models import Robot, Task
from hmars.utils.geometry import manhattan_distance


@dataclass(frozen=True)
class AllocationScoreResult:
    """Feasibility and utility score for one robot-task pair."""

    feasible: bool
    score: float
    reason: str
    components: dict[str, Any]


def normalize_distance(distance: float, max_distance: float = 60.0) -> float:
    """Normalize distance so shorter distances score closer to 1.0."""

    if max_distance <= 0:
        return 0.0
    return _clamp(1.0 - distance / max_distance)


def normalize_battery(battery: float) -> float:
    """Normalize robot battery percentage to [0.0, 1.0]."""

    return _clamp(battery / 100.0)


def normalize_priority(priority: int) -> float:
    """Normalize task priority, assuming business values from 1 to 10."""

    return _clamp(priority / 10.0)


def calculate_deadline_score(deadline: int, current_time: int, max_window: int = 100) -> float:
    """Score urgency by deadline proximity."""

    if max_window <= 0:
        return 1.0
    remaining = deadline - current_time
    if remaining <= 0:
        return 1.0
    return _clamp(1.0 - remaining / max_window)


def estimate_task_distance(robot: Robot, task: Task) -> float:
    """Estimate robot-task travel by Manhattan distance without generating a path."""

    to_pickup = manhattan_distance(robot.position, task.pickup_location)
    to_delivery = manhattan_distance(task.pickup_location, task.delivery_location)
    return float(to_pickup + to_delivery)


def check_robot_task_feasibility(
    robot: Robot,
    task: Task,
    low_battery_threshold: float = 30.0,
) -> tuple[bool, list[str]]:
    """Check hard feasibility and soft warnings for a robot-task pair."""

    reasons: list[str] = []
    required_robot_id = required_robot_id_for_task(task)
    required_robot_mismatch = bool(
        required_robot_id and robot.robot_id != required_robot_id
    )
    if required_robot_mismatch:
        reasons.append(
            "required_robot_id hard constraint: "
            f"task requires {required_robot_id}, not {robot.robot_id}"
        )
    status = RobotStatus(robot.status)
    if status == RobotStatus.FAULT:
        reasons.append("robot is FAULT and cannot be assigned")
    if status == RobotStatus.OFFLINE:
        reasons.append("robot is OFFLINE and cannot be assigned")
    if status == RobotStatus.BUSY:
        reasons.append("robot is BUSY and current module does not queue tasks")
    if status == RobotStatus.CHARGING:
        reasons.append("robot is CHARGING and current module keeps it reserved")
    if robot.max_payload < task.required_payload:
        reasons.append(
            f"payload insufficient: robot max {robot.max_payload} < task payload {task.required_payload}"
        )
    if robot.battery <= 5:
        reasons.append(f"battery critically low: {robot.battery}%")

    hard_infeasible = required_robot_mismatch or any(
        marker in reason
        for reason in reasons
        for marker in ["FAULT", "OFFLINE", "BUSY", "CHARGING", "payload insufficient", "critically low"]
    )
    if not hard_infeasible and robot.battery < low_battery_threshold:
        reasons.append(f"battery below low threshold: {robot.battery}% < {low_battery_threshold}%")
    return not hard_infeasible, reasons


def score_robot_task_assignment(
    robot: Robot,
    task: Task,
    current_time: int = 0,
    context: dict[str, Any] | None = None,
) -> AllocationScoreResult:
    """Score a feasible robot-task assignment using business and resource factors."""

    context = context or {}
    low_battery_threshold = float(context.get("low_battery_threshold", 30.0))
    feasible, feasibility_reasons = check_robot_task_feasibility(robot, task, low_battery_threshold)
    estimated_distance = estimate_task_distance(robot, task)
    required_robot_id = required_robot_id_for_task(task)
    required_robot_constraint_satisfied = (
        not required_robot_id or robot.robot_id == required_robot_id
    )
    if robot.battery <= 15 and estimated_distance > 20:
        components = {
            "priority_score": round(normalize_priority(task.priority), 4),
            "deadline_score": round(calculate_deadline_score(task.deadline, current_time), 4),
            "distance_score": round(normalize_distance(estimated_distance), 4),
            "battery_score": round(normalize_battery(robot.battery), 4),
            "payload_score": round(_payload_score(robot, task), 4),
            "order_type_score": round(_order_type_score(str(task.metadata.get("order_type", OrderType.NORMAL.value))), 4),
            "penalty": 1.0,
            "estimated_distance": round(estimated_distance, 4),
            "required_robot_id": required_robot_id,
            "required_robot_constraint_satisfied": required_robot_constraint_satisfied,
        }
        return AllocationScoreResult(
            feasible=False,
            score=-math.inf,
            reason=(
                f"Infeasible assignment: robot {robot.robot_id} battery {robot.battery:.1f}% is too low "
                f"for long-distance task {task.task_id} distance={estimated_distance:.1f}."
            ),
            components=components,
        )
    priority_score = normalize_priority(task.priority)
    deadline_score = calculate_deadline_score(task.deadline, current_time)
    distance_score = normalize_distance(estimated_distance)
    battery_score = normalize_battery(robot.battery)
    payload_score = _payload_score(robot, task)
    order_type_score = _order_type_score(str(task.metadata.get("order_type", OrderType.NORMAL.value)))
    penalty = _calculate_penalty(robot, estimated_distance, low_battery_threshold)

    components = {
        "priority_score": round(priority_score, 4),
        "deadline_score": round(deadline_score, 4),
        "distance_score": round(distance_score, 4),
        "battery_score": round(battery_score, 4),
        "payload_score": round(payload_score, 4),
        "order_type_score": round(order_type_score, 4),
        "penalty": round(penalty, 4),
        "estimated_distance": round(estimated_distance, 4),
        "required_robot_id": required_robot_id,
        "required_robot_constraint_satisfied": required_robot_constraint_satisfied,
    }

    if not feasible:
        return AllocationScoreResult(
            feasible=False,
            score=-math.inf,
            reason="Infeasible assignment: " + "; ".join(feasibility_reasons),
            components=components,
        )

    raw_score = (
        0.25 * priority_score
        + 0.20 * deadline_score
        + 0.20 * distance_score
        + 0.20 * battery_score
        + 0.10 * payload_score
        + 0.05 * order_type_score
        - penalty
    )
    score = round(_clamp(raw_score), 4)
    warning_suffix = f" Warnings: {'; '.join(feasibility_reasons)}." if feasibility_reasons else ""
    reason = (
        f"Robot {robot.robot_id} feasible for {task.task_id}: distance={estimated_distance:.1f}, "
        f"battery={robot.battery:.1f}%, payload_margin={robot.max_payload - task.required_payload:.1f}, "
        f"score={score:.4f}."
        f"{warning_suffix}"
    )
    return AllocationScoreResult(feasible=True, score=score, reason=reason, components=components)


def _payload_score(robot: Robot, task: Task) -> float:
    if robot.max_payload <= 0:
        return 0.0
    margin_ratio = (robot.max_payload - task.required_payload) / robot.max_payload
    return _clamp(margin_ratio)


def _order_type_score(order_type: str) -> float:
    values = {
        OrderType.URGENT.value: 1.0,
        OrderType.FRAGILE.value: 0.75,
        OrderType.HEAVY.value: 0.65,
        OrderType.NORMAL.value: 0.35,
    }
    return values.get(order_type, 0.35)


def _calculate_penalty(robot: Robot, estimated_distance: float, low_battery_threshold: float) -> float:
    penalty = 0.0
    if robot.battery < low_battery_threshold:
        penalty += 0.12
        if estimated_distance > 20:
            penalty += 0.18
        if estimated_distance > 35:
            penalty += 0.12
    if estimated_distance > 45:
        penalty += 0.08
    elif estimated_distance > 35:
        penalty += 0.04
    return penalty


def required_robot_id_for_task(task: Task) -> str | None:
    """Return the physical-ownership constraint carried by a runtime task."""

    if not isinstance(task.metadata, dict):
        return None
    value = task.metadata.get("required_robot_id")
    if value is None:
        return None
    normalized = str(value).strip()
    return normalized or None


def _clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, value))
