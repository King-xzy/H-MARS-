"""Tests for traffic conflict detection."""

from hmars.algorithms.conflict_detector import ConflictDetector
from hmars.core.models import PathStep, Position, RobotPath, WarehouseMap


def test_conflict_detector_vertex_edge_and_summary() -> None:
    """ConflictDetector should detect vertex and edge conflicts."""

    path_a = RobotPath(
        robot_id="robot_a",
        path=[PathStep(t=0, position=Position(x=0, y=0)), PathStep(t=1, position=Position(x=1, y=0))],
        distance=1,
        estimated_time=1,
    )
    path_b = RobotPath(
        robot_id="robot_b",
        path=[PathStep(t=0, position=Position(x=1, y=0)), PathStep(t=1, position=Position(x=0, y=0))],
        distance=1,
        estimated_time=1,
    )
    path_c = RobotPath(
        robot_id="robot_c",
        path=[PathStep(t=0, position=Position(x=2, y=0)), PathStep(t=1, position=Position(x=1, y=0))],
        distance=1,
        estimated_time=1,
    )
    detector = ConflictDetector()

    vertex = detector.detect_vertex_conflicts([path_a, path_c])
    edge = detector.detect_edge_conflicts([path_a, path_b])
    summary = detector.detect_all([path_a, path_b, path_c])

    assert vertex
    assert edge
    assert summary["conflict_count"] > 0
    assert all(conflict.description for conflict in summary["all_conflicts"])
