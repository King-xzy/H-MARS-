"""Opportunity charging recommendations for idle or unused robots."""

from __future__ import annotations

from hmars.algorithms.charging_scheduler import ChargingDecision
from hmars.core.enums import ChargerStatus, RobotStatus
from hmars.core.models import Charger, Robot
from hmars.utils.geometry import manhattan_distance


class OpportunityChargingAdvisor:
    """Recommend short charging opportunities for nearby idle robots."""

    def __init__(self, opportunity_threshold: float = 55.0, near_charger_distance: int = 6):
        """Create an opportunity charging advisor."""

        self.opportunity_threshold = opportunity_threshold
        self.near_charger_distance = near_charger_distance

    def recommend(
        self,
        robots: list[Robot],
        chargers: list[Charger],
        assigned_robot_ids: set[str] | None = None,
    ) -> list[ChargingDecision]:
        """Recommend opportunity charging without conflicting with active assignments."""

        assigned_robot_ids = assigned_robot_ids or set()
        available = [charger for charger in chargers if ChargerStatus(charger.status) == ChargerStatus.AVAILABLE]
        decisions: list[ChargingDecision] = []
        used_chargers: set[str] = set()
        for robot in robots:
            if robot.robot_id in assigned_robot_ids:
                continue
            if RobotStatus(robot.status) != RobotStatus.IDLE:
                continue
            if not (30.0 <= robot.battery < self.opportunity_threshold):
                continue
            nearest = self._nearest_available(robot, [c for c in available if c.charger_id not in used_chargers])
            if nearest is None:
                if not available:
                    continue
                decisions.append(
                    ChargingDecision(
                        decision_id=f"opportunity_queue_{robot.robot_id}",
                        robot_id=robot.robot_id,
                        charger_id=None,
                        action="queue_for_charging",
                        priority_score=0.2,
                        estimated_wait_time=10,
                        reason=f"Robot {robot.robot_id} is suitable for opportunity charging but no charger is free.",
                        metadata={"opportunity": True},
                    )
                )
                continue
            distance = manhattan_distance(robot.position, nearest.position)
            if distance <= self.near_charger_distance:
                used_chargers.add(nearest.charger_id)
                decisions.append(
                    ChargingDecision(
                        decision_id=f"opportunity_{robot.robot_id}",
                        robot_id=robot.robot_id,
                        charger_id=nearest.charger_id,
                        action="opportunity_charge",
                        priority_score=round((self.opportunity_threshold - robot.battery) / self.opportunity_threshold, 4),
                        estimated_wait_time=0,
                        reason=(
                            f"Robot {robot.robot_id} is idle, battery {robot.battery:.1f}% and close to charger "
                            f"{nearest.charger_id}; recommend opportunity charging."
                        ),
                        metadata={"distance_to_charger": distance, "opportunity": True},
                    )
                )
        return decisions

    def _nearest_available(self, robot: Robot, chargers: list[Charger]) -> Charger | None:
        if not chargers:
            return None
        return min(chargers, key=lambda charger: manhattan_distance(robot.position, charger.position))
