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


def test_narrow_aisle_group_capacity_is_hard_even_when_robots_are_not_adjacent() -> None:
    warehouse_map = WarehouseMap(
        width=6,
        height=4,
        obstacles=[],
        narrow_aisles=[
            [
                Position(x=1, y=1),
                Position(x=2, y=1),
                Position(x=3, y=1),
                Position(x=4, y=1),
            ]
        ],
        workstations=[],
        delivery_points=[],
        charging_zones=[],
        congestion_zones=[],
    )
    paths = [
        RobotPath(
            robot_id="robot_a",
            path=[PathStep(t=0, position=Position(x=1, y=1))],
            distance=0,
            estimated_time=0,
        ),
        RobotPath(
            robot_id="robot_b",
            path=[PathStep(t=0, position=Position(x=4, y=1))],
            distance=0,
            estimated_time=0,
        ),
    ]

    summary = ConflictDetector(warehouse_map).detect_all(paths)

    assert summary["hard_conflict_count"] == 1
    assert summary["soft_risk_count"] == 0
    assert summary["narrow_aisle_conflicts"][0].conflict_type == (
        "narrow_aisle_capacity"
    )


def test_workstation_neighbourhood_density_is_soft_not_a_collision() -> None:
    workstation = Position(x=2, y=2)
    warehouse_map = WarehouseMap(
        width=6,
        height=6,
        obstacles=[],
        narrow_aisles=[],
        workstations=[workstation],
        delivery_points=[],
        charging_zones=[],
        congestion_zones=[],
    )
    paths = [
        RobotPath(
            robot_id=f"robot_{index}",
            path=[PathStep(t=0, position=position)],
            distance=0,
            estimated_time=0,
        )
        for index, position in enumerate(
            [
                Position(x=2, y=2),
                Position(x=1, y=2),
                Position(x=3, y=2),
            ]
        )
    ]

    summary = ConflictDetector(warehouse_map).detect_all(paths)

    assert summary["hard_conflict_count"] == 0
    assert summary["soft_risk_count"] == 1
    assert summary["workstation_congestion"]


def test_exact_charging_capacity_overflow_is_hard_and_not_double_counted() -> None:
    charging_position = Position(x=2, y=2)
    warehouse_map = WarehouseMap(
        width=6,
        height=6,
        obstacles=[],
        narrow_aisles=[],
        workstations=[],
        delivery_points=[],
        charging_zones=[charging_position],
        congestion_zones=[],
        metadata={
            "resource_capacities": {
                "charging_zones": {"2,2": 1},
            }
        },
    )
    paths = [
        RobotPath(
            robot_id=f"robot_{index}",
            path=[PathStep(t=0, position=charging_position)],
            distance=0,
            estimated_time=0,
        )
        for index in range(2)
    ]

    summary = ConflictDetector(warehouse_map).detect_all(paths)

    assert summary["hard_conflict_count"] == 1
    assert len(summary["charger_capacity_conflicts"]) == 1
    assert summary["soft_risk_count"] == 0
