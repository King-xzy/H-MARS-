"""Tests for deadlock risk detection."""

from hmars.algorithms.deadlock_detector import DeadlockDetector
from hmars.core.models import PathStep, Position, RobotPath


def test_deadlock_detector_identifies_wait_risk() -> None:
    """DeadlockDetector should identify repeated waits near another robot."""

    waiting_path = RobotPath(
        robot_id="robot_wait",
        path=[
            PathStep(t=0, position=Position(x=1, y=1)),
            PathStep(t=1, position=Position(x=1, y=1)),
            PathStep(t=2, position=Position(x=1, y=1)),
        ],
        distance=0,
        estimated_time=2,
    )
    nearby_path = RobotPath(
        robot_id="robot_near",
        path=[
            PathStep(t=0, position=Position(x=2, y=1)),
            PathStep(t=1, position=Position(x=2, y=1)),
            PathStep(t=2, position=Position(x=2, y=1)),
        ],
        distance=0,
        estimated_time=2,
    )

    summary = DeadlockDetector().detect_deadlock_risks([waiting_path, nearby_path])

    assert summary["wait_cycles"]
    assert summary["deadlock_risk_count"] > 0
    assert summary["severity_score"] > 0
    assert summary["confirmed_deadlock_count"] == 0
    assert summary["wait_cycles"][0]["classification"] == (
        "soft_monitoring_risk"
    )


def test_nonconsecutive_waits_are_not_joined_into_a_false_cycle() -> None:
    waiting_path = RobotPath(
        robot_id="robot_wait",
        path=[
            PathStep(t=0, position=Position(x=1, y=1)),
            PathStep(t=1, position=Position(x=1, y=1)),
            PathStep(t=2, position=Position(x=2, y=1)),
            PathStep(t=3, position=Position(x=3, y=1)),
            PathStep(t=4, position=Position(x=3, y=1)),
        ],
        distance=2,
        estimated_time=4,
    )
    nearby_path = RobotPath(
        robot_id="robot_near",
        path=[
            PathStep(t=time_step, position=Position(x=2, y=1))
            for time_step in range(5)
        ],
        distance=0,
        estimated_time=4,
    )

    summary = DeadlockDetector().detect_deadlock_risks(
        [waiting_path, nearby_path]
    )

    assert not any(
        risk.get("robot_id") == "robot_wait"
        for risk in summary["wait_cycles"]
    )
    assert summary["confirmed_deadlock_count"] == 0
