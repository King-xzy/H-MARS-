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
