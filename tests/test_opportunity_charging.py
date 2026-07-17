"""Tests for opportunity charging advisor."""

from hmars.algorithms.opportunity_charging import OpportunityChargingAdvisor
from hmars.core.enums import ChargerStatus, RobotStatus
from hmars.core.models import Charger, Position, Robot


def test_opportunity_charging_recommends_idle_nearby_robot_only() -> None:
    """Idle nearby robots can get opportunity charging, assigned robots should not."""

    idle_robot = Robot(
        robot_id="robot_idle",
        position=Position(x=1, y=1),
        battery=50,
        max_payload=10,
        status=RobotStatus.IDLE,
    )
    assigned_robot = idle_robot.model_copy(update={"robot_id": "robot_assigned"})
    charger = Charger(charger_id="charger_free", position=Position(x=1, y=2), status=ChargerStatus.AVAILABLE)
    advisor = OpportunityChargingAdvisor(opportunity_threshold=55, near_charger_distance=3)

    decisions = advisor.recommend([idle_robot, assigned_robot], [charger], assigned_robot_ids={"robot_assigned"})
    no_free = advisor.recommend(
        [idle_robot],
        [charger.model_copy(update={"status": ChargerStatus.OCCUPIED})],
        assigned_robot_ids=set(),
    )

    assert any(decision.action == "opportunity_charge" and decision.robot_id == "robot_idle" for decision in decisions)
    assert all(decision.robot_id != "robot_assigned" for decision in decisions)
    assert all(decision.action != "charge_now" for decision in no_free)
