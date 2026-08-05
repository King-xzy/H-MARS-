"""Battery consumption model for H-MARS planned robot assignments."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real

from hmars.core.models import Robot, RobotPath, ScheduleAssignment, Task
from hmars.utils.geometry import manhattan_distance


PLANNING_ENERGY_MODEL_ID = "hmars.planning_energy.conservative_task_estimator.v1"


def _finite_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    normalized = float(value)
    if not math.isfinite(normalized):
        raise ValueError(f"{name} must be a finite real number")
    return normalized


def _finite_rate(
    value: object,
    name: str,
    *,
    strictly_positive: bool = False,
) -> float:
    normalized = _finite_real(value, name)
    minimum_ok = normalized > 0.0 if strictly_positive else normalized >= 0.0
    if not minimum_ok:
        operator = "greater than zero" if strictly_positive else "non-negative"
        raise ValueError(f"{name} must be {operator}")
    return normalized


def _battery_threshold(value: object, name: str) -> float:
    normalized = _finite_real(value, name)
    if not 0.0 <= normalized <= 100.0:
        raise ValueError(f"{name} must be within [0, 100]")
    return normalized


@dataclass(frozen=True)
class BatteryConsumptionResult:
    """Structured energy estimate for one robot-task assignment."""

    robot_id: str
    task_id: str | None
    path_distance: float
    payload: float
    base_consumption: float
    payload_consumption: float
    turn_penalty: float
    congestion_penalty: float
    total_consumption: float
    remaining_battery: float
    feasible: bool
    risk_level: str
    reason: str


class BatteryModel:
    """Estimate battery consumption and risk for planned assignments."""

    def __init__(
        self,
        base_rate: float = 0.35,
        payload_rate: float = 0.03,
        turn_rate: float = 0.05,
        congestion_rate: float = 0.10,
        low_battery_threshold: float = 30.0,
        safe_battery_threshold: float = 45.0,
        reserve_battery: float = 10.0,
    ):
        """Create a deterministic battery model."""

        self.base_rate = _finite_rate(
            base_rate,
            "base_rate",
            strictly_positive=True,
        )
        self.payload_rate = _finite_rate(payload_rate, "payload_rate")
        self.turn_rate = _finite_rate(turn_rate, "turn_rate")
        self.congestion_rate = _finite_rate(
            congestion_rate,
            "congestion_rate",
        )
        self.low_battery_threshold = _battery_threshold(
            low_battery_threshold,
            "low_battery_threshold",
        )
        self.safe_battery_threshold = _battery_threshold(
            safe_battery_threshold,
            "safe_battery_threshold",
        )
        self.reserve_battery = _battery_threshold(
            reserve_battery,
            "reserve_battery",
        )
        if self.low_battery_threshold > self.safe_battery_threshold:
            raise ValueError(
                "low_battery_threshold must not exceed "
                "safe_battery_threshold"
            )

    def planning_model_provenance(self) -> dict[str, object]:
        """Describe the planning estimator without claiming execution fidelity.

        The simulation execution engine owns a separate, step-wise energy
        contract.  This record deliberately identifies the present model as a
        conservative planning estimator so persisted plan evidence cannot be
        mistaken for measured/runtime battery consumption.
        """

        return {
            "model_id": PLANNING_ENERGY_MODEL_ID,
            "scope": "planning",
            "semantics": "conservative_task_estimator",
            "is_simulation_execution_model": False,
            "components": {
                "distance": {
                    "included": True,
                    "term": "path_distance * base_consumption_rate",
                },
                "payload": {
                    "included": True,
                    "term": (
                        "path_distance * task_payload * "
                        "payload_consumption_rate"
                    ),
                },
                "turn": {
                    "included": True,
                    "term": "turn_count * turn_consumption_rate",
                },
                "congestion": {
                    "included": True,
                    "term": (
                        "path_distance * congestion_risk * "
                        "congestion_consumption_rate"
                    ),
                },
            },
            "parameters": {
                "base_consumption_rate": float(self.base_rate),
                "payload_consumption_rate": float(self.payload_rate),
                "turn_consumption_rate": float(self.turn_rate),
                "congestion_consumption_rate": float(self.congestion_rate),
                "low_battery_threshold": float(self.low_battery_threshold),
                "safe_battery_threshold": float(self.safe_battery_threshold),
                "reserve_battery": float(self.reserve_battery),
            },
            "units": {
                "battery": "percentage_points",
                "path_distance": "grid_edges",
                "payload": "dataset_payload_units",
                "turn_count": "direction_changes",
                "congestion_risk": "normalized_ratio",
            },
        }

    def estimate_path_distance(self, assignment: ScheduleAssignment, robot: Robot, task: Task) -> float:
        """Estimate path distance from RobotPath when present, otherwise Manhattan fallback."""

        if assignment.path is not None:
            return float(assignment.path.distance)
        return float(
            manhattan_distance(robot.position, task.pickup_location)
            + manhattan_distance(task.pickup_location, task.delivery_location)
        )

    def count_turns(self, robot_path: RobotPath | None) -> int:
        """Count direction changes in a RobotPath."""

        if robot_path is None or len(robot_path.path) < 3:
            return 0
        turns = 0
        previous_direction: tuple[int, int] | None = None
        for prev_step, curr_step in zip(robot_path.path, robot_path.path[1:]):
            direction = (
                curr_step.position.x - prev_step.position.x,
                curr_step.position.y - prev_step.position.y,
            )
            if direction == (0, 0):
                continue
            if previous_direction is not None and direction != previous_direction:
                turns += 1
            previous_direction = direction
        return turns

    def estimate_consumption(
        self,
        robot: Robot,
        task: Task,
        assignment: ScheduleAssignment,
    ) -> BatteryConsumptionResult:
        """Estimate consumption, remaining battery, feasibility, and risk."""

        distance = self.estimate_path_distance(assignment, robot, task)
        turns = self.count_turns(assignment.path)
        congestion_risk = assignment.path.congestion_risk if assignment.path is not None else 0.0
        base_consumption = distance * self.base_rate
        payload_consumption = distance * task.required_payload * self.payload_rate
        turn_penalty = turns * self.turn_rate
        congestion_penalty = distance * congestion_risk * self.congestion_rate
        total = round(base_consumption + payload_consumption + turn_penalty + congestion_penalty, 4)
        remaining = round(robot.battery - total, 4)
        feasible = remaining >= self.reserve_battery
        risk_level = "infeasible" if not feasible else self.classify_battery_risk(remaining)
        reason = (
            f"Robot {robot.robot_id} consumes {total:.2f}% for {assignment.task_id}; "
            f"remaining battery {remaining:.2f}% classified as {risk_level}."
        )
        return BatteryConsumptionResult(
            robot_id=robot.robot_id,
            task_id=assignment.task_id,
            path_distance=round(distance, 4),
            payload=task.required_payload,
            base_consumption=round(base_consumption, 4),
            payload_consumption=round(payload_consumption, 4),
            turn_penalty=round(turn_penalty, 4),
            congestion_penalty=round(congestion_penalty, 4),
            total_consumption=total,
            remaining_battery=remaining,
            feasible=feasible,
            risk_level=risk_level,
            reason=reason,
        )

    def is_task_energy_feasible(self, robot: Robot, task: Task, assignment: ScheduleAssignment) -> bool:
        """Return whether the robot can complete the task with reserve battery."""

        return self.estimate_consumption(robot, task, assignment).feasible

    def classify_battery_risk(self, remaining_battery: float) -> str:
        """Classify remaining battery after a planned task."""

        if remaining_battery < self.reserve_battery:
            return "critical"
        if remaining_battery < self.low_battery_threshold:
            return "low_battery"
        if remaining_battery < self.safe_battery_threshold:
            return "warning"
        return "normal"
