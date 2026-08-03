"""Tests for de-duplicated runtime conflict evidence."""

from hmars.core.enums import RobotStatus
from hmars.core.models import Conflict, Position, WarehouseMap
from hmars.simulation.quality import SimulationQualityGate, SimulationQualityReport
from hmars.simulation.runtime_conflicts import RuntimeConflictAnalyzer
from hmars.simulation.schemas import RuntimeRobotState, SimulationFrame


def _warehouse_map(
    *,
    workstations: list[Position] | None = None,
    congestion_zones: list[Position] | None = None,
    narrow_aisles: list[list[Position]] | None = None,
    metadata: dict | None = None,
) -> WarehouseMap:
    return WarehouseMap(
        width=10,
        height=10,
        obstacles=[],
        narrow_aisles=narrow_aisles or [],
        workstations=workstations or [],
        delivery_points=[],
        charging_zones=[],
        congestion_zones=congestion_zones or [],
        metadata=metadata or {},
    )


def _robot(
    robot_id: str,
    x: int,
    y: int,
    *,
    status: RobotStatus = RobotStatus.BUSY,
    task_id: str | None = "task",
) -> RuntimeRobotState:
    return RuntimeRobotState(
        robot_id=robot_id,
        position=Position(x=x, y=y),
        battery=80,
        status=status,
        current_task_id=task_id,
    )


def _frame(
    time_step: int,
    robots: list[RuntimeRobotState],
    *,
    conflicts: list[Conflict] | None = None,
    plan_id: str = "plan-v1",
) -> SimulationFrame:
    return SimulationFrame(
        time_step=time_step,
        plan_id=plan_id,
        robot_states=robots,
        task_states=[],
        conflicts=conflicts or [],
    )


def test_continuous_vertex_samples_merge_into_one_event() -> None:
    frames = []
    for time_step in range(3):
        conflict = Conflict(
            conflict_id=f"legacy-{time_step}",
            conflict_type="runtime_vertex",
            robot_ids=["r1", "r2"],
            time_step=time_step,
            position=Position(x=4, y=4),
        )
        frames.append(
            _frame(
                time_step,
                [_robot("r1", 4, 4), _robot("r2", 4, 4)],
                conflicts=[conflict],
            )
        )

    report = RuntimeConflictAnalyzer(_warehouse_map()).analyze(frames)

    assert report.runtime_collision_events == 1
    assert report.collision_count == 1
    assert report.legacy_collision_sample_count == 3
    assert report.duplicate_frame_samples_removed == 2
    event = next(item for item in report.event_details if item["event_type"] == "runtime_vertex_collision")
    assert (event["start_time"], event["end_time"], event["sample_count"]) == (0, 2, 3)


def test_workstation_capacity_two_is_not_collision_and_overflow_is_wait() -> None:
    workstation = Position(x=5, y=5)
    analyzer = RuntimeConflictAnalyzer(_warehouse_map(workstations=[workstation]))
    within_capacity = analyzer.analyze(
        [_frame(0, [_robot("r1", 5, 5), _robot("r2", 5, 5)])]
    )
    overflow = analyzer.analyze(
        [
            _frame(0, [_robot("r1", 5, 5), _robot("r2", 5, 5), _robot("r3", 5, 5)]),
            _frame(1, [_robot("r1", 5, 5), _robot("r2", 5, 5), _robot("r3", 5, 5)]),
        ]
    )

    assert within_capacity.runtime_collision_events == 0
    assert within_capacity.shared_resource_waits == 0
    assert overflow.runtime_collision_events == 0
    assert overflow.shared_resource_capacity_overflow_samples == 2
    assert overflow.shared_resource_wait_samples == 2
    assert overflow.shared_resource_waits == 1


def test_idle_terminal_dwell_does_not_create_collision() -> None:
    frames = [
        _frame(
            time_step,
            [
                _robot("r1", 3, 3, status=RobotStatus.IDLE, task_id=None),
                _robot("r2", 3, 3, status=RobotStatus.IDLE, task_id=None),
            ],
        )
        for time_step in range(5)
    ]

    report = RuntimeConflictAnalyzer(_warehouse_map()).analyze(frames)

    assert report.runtime_collision_events == 0
    assert report.collision_count == 0


def test_edge_swap_detected_but_zero_length_wait_is_not_swap() -> None:
    swapped = RuntimeConflictAnalyzer(_warehouse_map()).analyze(
        [
            _frame(0, [_robot("r1", 0, 0), _robot("r2", 1, 0)]),
            _frame(1, [_robot("r1", 1, 0), _robot("r2", 0, 0)]),
        ]
    )
    stationary = RuntimeConflictAnalyzer(_warehouse_map()).analyze(
        [
            _frame(0, [_robot("r1", 0, 0), _robot("r2", 1, 0)]),
            _frame(1, [_robot("r1", 0, 0), _robot("r2", 1, 0)]),
        ]
    )

    assert swapped.edge_swap_events == 1
    assert swapped.collision_count == 1
    assert stationary.edge_swap_events == 0


def test_congestion_exposure_and_proximity_are_not_collisions() -> None:
    warehouse_map = _warehouse_map(
        congestion_zones=[Position(x=2, y=2), Position(x=3, y=2)]
    )
    report = RuntimeConflictAnalyzer(warehouse_map).analyze(
        [_frame(0, [_robot("r1", 2, 2), _robot("r2", 3, 2)])]
    )

    assert report.congestion_exposure_samples == 2
    assert report.proximity_warnings == 1
    assert report.runtime_collision_events == 0
    assert report.edge_swap_events == 0


def test_logical_narrow_aisle_samples_merge_into_one_hard_runtime_event() -> None:
    warehouse_map = _warehouse_map(
        narrow_aisles=[
            [
                Position(x=1, y=1),
                Position(x=2, y=1),
                Position(x=3, y=1),
            ]
        ],
        metadata={"narrow_aisle_capacities": {"0": 1}},
    )
    frames = [
        _frame(
            time_step,
            [_robot("r1", 1, 1), _robot("r2", 3, 1)],
        )
        for time_step in range(3)
    ]

    report = RuntimeConflictAnalyzer(warehouse_map).analyze(frames)

    assert report.runtime_collision_events == 0
    assert report.edge_swap_events == 0
    assert report.runtime_narrow_aisle_capacity_events == 1
    assert report.narrow_aisle_capacity_samples == 3
    event = next(
        item
        for item in report.event_details
        if item["event_type"] == "runtime_narrow_aisle_capacity"
    )
    assert (event["start_time"], event["end_time"], event["sample_count"]) == (
        0,
        2,
        3,
    )
    assert event["metadata"]["capacity"] == 1
    assert event["metadata"]["max_observed_occupancy"] == 2

    quality = SimulationQualityReport(
        actual_completion=1.0,
        deadline_delay=0,
        collision_count=0,
        waiting_time=0,
        energy_failure=0,
        replan_success=1.0,
        runtime_narrow_aisle_capacity_events=1,
    )
    decision = SimulationQualityGate().evaluate(quality)
    assert decision["accepted"] is False
    assert "runtime_narrow_aisle_capacity_detected" in decision["reasons"]


def test_quality_gate_uses_real_events_not_legacy_frame_sample_alias() -> None:
    legacy_only = SimulationQualityReport(
        actual_completion=1.0,
        deadline_delay=0,
        collision_count=421,
        waiting_time=0,
        energy_failure=0,
        replan_success=1.0,
        runtime_collision_events=0,
        edge_swap_events=0,
        legacy_collision_sample_count=421,
    )
    edge_swap = SimulationQualityReport(
        actual_completion=1.0,
        deadline_delay=0,
        collision_count=1,
        waiting_time=0,
        energy_failure=0,
        replan_success=1.0,
        runtime_collision_events=0,
        edge_swap_events=1,
    )

    assert SimulationQualityGate().evaluate(legacy_only)["accepted"] is True
    rejected = SimulationQualityGate().evaluate(edge_swap)
    assert rejected["accepted"] is False
    assert "runtime_edge_swap_detected" in rejected["reasons"]
