"""Tests for charging scheduler."""

from hmars.algorithms.charging_scheduler import ChargingScheduler
from hmars.core.enums import ChargerStatus
from hmars.core.models import Charger, Position, Robot


def test_charging_scheduler_prioritizes_critical_and_queues_when_needed() -> None:
    """Critical robots should receive higher priority and occupied chargers force queues."""

    critical_robot = Robot(robot_id="robot_critical", position=Position(x=0, y=0), battery=8, max_payload=10)
    low_robot = Robot(robot_id="robot_low", position=Position(x=5, y=0), battery=25, max_payload=10)
    chargers = [
        Charger(charger_id="charger_1", position=Position(x=1, y=0), status=ChargerStatus.AVAILABLE),
        Charger(charger_id="charger_2", position=Position(x=2, y=0), status=ChargerStatus.OCCUPIED, occupied_by="robot_x"),
    ]
    scheduler = ChargingScheduler()

    decisions = scheduler.schedule_charging([critical_robot, low_robot], chargers)

    assert decisions
    assert decisions[0].robot_id == "robot_critical"
    assert decisions[0].priority_score > decisions[-1].priority_score
    assert any(decision.action == "queue_for_charging" for decision in decisions)
    assert all(decision.reason for decision in decisions)
