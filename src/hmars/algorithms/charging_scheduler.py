"""Charging scheduling for H-MARS robot energy management."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from hmars.core.enums import ChargerStatus
from hmars.core.models import Charger, Robot
from hmars.utils.geometry import manhattan_distance


@dataclass(frozen=True)
class ChargingDecision:
    """Structured charging decision for one robot."""

    decision_id: str
    robot_id: str
    charger_id: str | None
    action: str
    priority_score: float
    estimated_wait_time: int
    reason: str
    metadata: dict[str, Any] = field(default_factory=dict)


class ChargingScheduler:
    """Schedule charge-now and charging queue decisions."""

    def __init__(
        self,
        low_battery_threshold: float = 30.0,
        safe_battery_threshold: float = 45.0,
        critical_battery_threshold: float = 15.0,
    ):
        """Create a charging scheduler."""

        self.low_battery_threshold = low_battery_threshold
        self.safe_battery_threshold = safe_battery_threshold
        self.critical_battery_threshold = critical_battery_threshold

    def compute_charging_priority(
        self,
        robot: Robot,
        energy_detail: dict[str, Any] | None = None,
        current_task_priority: float = 0.0,
    ) -> float:
        """Compute charging priority from current and post-task battery risk."""

        remaining = float(energy_detail.get("remaining_battery", robot.battery)) if energy_detail else robot.battery
        risk_level = str(energy_detail.get("risk_level", "")) if energy_detail else ""
        battery_deficit = max(0.0, self.safe_battery_threshold - min(robot.battery, remaining))
        score = battery_deficit / self.safe_battery_threshold
        if robot.battery <= self.critical_battery_threshold or remaining <= self.critical_battery_threshold:
            score += 1.0
        elif robot.battery < self.low_battery_threshold or remaining < self.low_battery_threshold:
            score += 0.6
        elif remaining < self.safe_battery_threshold or risk_level == "warning":
            score += 0.25
        score += min(current_task_priority, 1.0) * 0.15
        return round(score, 4)

    def find_nearest_charger(self, robot: Robot, chargers: list[Charger]) -> Charger | None:
        """Find nearest available charger."""

        available = [charger for charger in chargers if ChargerStatus(charger.status) == ChargerStatus.AVAILABLE]
        if not available:
            return None
        return min(available, key=lambda charger: manhattan_distance(robot.position, charger.position))

    def schedule_charging(
        self,
        robots: list[Robot],
        chargers: list[Charger],
        energy_analysis: dict[str, Any] | None = None,
    ) -> list[ChargingDecision]:
        """Create charge-now or queue decisions for robots with energy risk."""

        details_by_robot = {
            detail["robot_id"]: detail
            for detail in (energy_analysis or {}).get("robot_energy_details", [])
        }
        candidates = []
        for robot in robots:
            detail = details_by_robot.get(robot.robot_id)
            priority = self.compute_charging_priority(robot, detail)
            remaining = float(detail.get("remaining_battery", robot.battery)) if detail else robot.battery
            if robot.battery < self.low_battery_threshold or remaining < self.safe_battery_threshold:
                candidates.append((priority, robot.robot_id, robot, detail))
        candidates.sort(key=lambda item: (-item[0], item[1]))

        available_chargers = [c for c in chargers if ChargerStatus(c.status) == ChargerStatus.AVAILABLE]
        occupied_count = sum(ChargerStatus(c.status) == ChargerStatus.OCCUPIED for c in chargers)
        decisions: list[ChargingDecision] = []
        used_chargers: set[str] = set()
        for index, (priority, _, robot, detail) in enumerate(candidates):
            nearest = self.find_nearest_charger(
                robot,
                [charger for charger in available_chargers if charger.charger_id not in used_chargers],
            )
            remaining = detail.get("remaining_battery") if detail else robot.battery
            if nearest is not None:
                used_chargers.add(nearest.charger_id)
                action = "charge_now"
                wait_time = 0
                charger_id = nearest.charger_id
                reason = (
                    f"Robot {robot.robot_id} should charge now at {charger_id}; "
                    f"battery={robot.battery:.1f}%, post-task remaining={remaining}."
                )
            elif chargers:
                action = "queue_for_charging"
                wait_time = 10 * (index + 1 + occupied_count)
                charger_id = None
                reason = f"Robot {robot.robot_id} needs charging but all suitable chargers are occupied or already assigned."
            else:
                action = "charger_unavailable"
                wait_time = 0
                charger_id = None
                reason = f"Robot {robot.robot_id} needs charging but no chargers exist in the state."
            decisions.append(
                ChargingDecision(
                    decision_id=f"charging_{robot.robot_id}",
                    robot_id=robot.robot_id,
                    charger_id=charger_id,
                    action=action,
                    priority_score=priority,
                    estimated_wait_time=wait_time,
                    reason=reason,
                    metadata={"current_battery": robot.battery, "energy_detail": detail or {}},
                )
            )
        return decisions
