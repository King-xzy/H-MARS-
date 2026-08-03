"""Planning and quality contracts for typed terminal egress segments."""

from __future__ import annotations

from copy import deepcopy

from hmars.algorithms.energy_risk import EnergyRiskAnalyzer
from hmars.algorithms.game_scoring import GameScoring
from hmars.algorithms.hard_constraint_validator import HardConstraintValidator
from hmars.algorithms.mapf_prioritized import PrioritizedMAPFPlanner
from hmars.algorithms.reservation_table import ReservationTable
from hmars.core.models import (
    PathStep,
    Position,
    Robot,
    RobotPath,
    RobotTaskSequence,
    ScheduleAssignment,
    SchedulePlan,
    Task,
    TerminalEgressPlan,
    WarehouseMap,
)


def _warehouse(*, shared_parking: bool = False) -> WarehouseMap:
    bays = [
        {
            "parking_id": "parking_001",
            "position": {"x": 0, "y": 1 if not shared_parking else 0},
            "capacity": 1,
        }
    ]
    if not shared_parking:
        bays.append(
            {
                "parking_id": "parking_002",
                "position": {"x": 6, "y": 1},
                "capacity": 1,
            }
        )
    return WarehouseMap(
        width=7,
        height=3,
        obstacles=[],
        narrow_aisles=[],
        workstations=[],
        delivery_points=[],
        charging_zones=[],
        congestion_zones=[],
        metadata={
            "terminal_parking": {
                "semantics_version": 1,
                "policy": "fixed_home_bay",
                "bays": bays,
            },
            "resource_capacities": {
                "parking_bays": {
                    f"{bay['position']['x']},{bay['position']['y']}": 1
                    for bay in bays
                }
            },
        },
    )


def _robot(battery: float = 100.0) -> Robot:
    return Robot(
        robot_id="r1",
        position=Position(x=0, y=1),
        battery=battery,
        max_payload=10,
        metadata={"home_parking_id": "parking_001"},
    )


def _task(deadline: int = 20) -> Task:
    return Task(
        task_id="t1",
        order_id="o1",
        pickup_location=Position(x=2, y=1),
        delivery_location=Position(x=4, y=1),
        required_payload=1,
        priority=5,
        deadline=deadline,
    )


def _planned(*, battery: float = 100.0, deadline: int = 20):
    warehouse_map = _warehouse()
    robot = _robot(battery)
    task = _task(deadline)
    plan = SchedulePlan(
        plan_id="typed-terminal-egress",
        strategy_name="test",
        assignments=[
            ScheduleAssignment(
                task_id=task.task_id,
                order_id=task.order_id,
                robot_id=robot.robot_id,
                planned_start_time=0,
            )
        ],
        robot_schedules=[RobotTaskSequence(robot_id=robot.robot_id)],
    )
    planned = PrioritizedMAPFPlanner(
        warehouse_map,
        max_time=20,
    ).plan_for_assignments(plan, [robot], [task])
    return planned, robot, task, warehouse_map


def _path(
    robot_id: str,
    samples: list[tuple[int, int, int]],
    *,
    distance: float | None = None,
) -> RobotPath:
    steps = [
        PathStep(t=t, position=Position(x=x, y=y))
        for t, x, y in samples
    ]
    return RobotPath(
        robot_id=robot_id,
        path=steps,
        distance=(
            float(distance)
            if distance is not None
            else float(
                sum(
                    abs(current.position.x - previous.position.x)
                    + abs(current.position.y - previous.position.y)
                    for previous, current in zip(steps, steps[1:])
                )
            )
        ),
        estimated_time=(steps[-1].t - steps[0].t if steps else 0),
    )


def test_mapf_separates_delivery_completion_from_terminal_egress() -> None:
    planned, _, task, _ = _planned()
    assignment = planned.assignments[0]
    schedule = planned.robot_schedules[0]
    egress = schedule.terminal_egress

    assert assignment.path is not None
    assert assignment.path.path[-1].position == task.delivery_location
    assert assignment.planned_end_time == assignment.path.path[-1].t
    assert planned.metrics["task_service_end_times"][task.task_id] == (
        assignment.planned_end_time
    )
    assert egress is not None
    assert egress.after_task_id == task.task_id
    assert egress.planned_start_time == assignment.planned_end_time + 1
    assert egress.path.path[0].t == egress.planned_start_time
    assert egress.destination_id == "parking_001"
    assert egress.selection_source == "fixed_home_bay"
    assert egress.path.path[-1].position == egress.destination_position
    assert egress.hold_until is not None
    assert egress.hold_until >= egress.planned_end_time
    assert schedule.route[-1] == egress.path.path[-1]
    assert schedule.planned_end_time == egress.planned_end_time
    assert planned.metrics["total_execution_distance"] == (
        planned.metrics["total_task_path_distance"]
        + planned.metrics["post_service_egress_distance"]
    )


def test_deadline_reads_delivery_end_but_path_efficiency_includes_egress() -> None:
    planned, _, task, _ = _planned()
    assignment = planned.assignments[0]
    task.deadline = int(assignment.planned_end_time)

    score = GameScoring().score_plan(planned, {"tasks": [task]})
    deadline = score.objective_details["deadline_satisfaction"]["raw_value"]
    path = score.objective_details["path_efficiency"]["raw_value"]

    assert deadline["on_time"] == 1
    assert deadline["late"] == 0
    assert deadline["max_lateness"] == 0
    assert path["terminal_egress_distance"] > 0
    assert path["total_distance"] == (
        path["task_distance"] + path["terminal_egress_distance"]
    )
    without_egress = deepcopy(planned)
    without_egress.robot_schedules[0].terminal_egress = None
    score_without_egress = GameScoring().score_plan(
        without_egress,
        {"tasks": [task]},
    )
    assert score.path_efficiency_score < score_without_egress.path_efficiency_score


def test_zero_payload_egress_energy_can_make_plan_unsustainable() -> None:
    planned, robot, task, warehouse_map = _planned(battery=12.5)
    analysis = EnergyRiskAnalyzer().analyze_plan(planned, [robot], [task])

    assert analysis["infeasible_assignment_count"] == 0
    assert analysis["infeasible_terminal_egress_count"] == 1
    assert analysis["terminal_egress_energy_consumption"] > 0
    detail = analysis["terminal_egress_energy_details"][0]
    assert detail["segment_type"] == "terminal_egress"
    assert detail["payload"] == 0.0
    assert detail["payload_consumption"] == 0.0
    assert detail["remaining_battery"] < 10.0

    result = HardConstraintValidator().validate(
        planned,
        {
            "tasks": [task],
            "robots": [robot],
            "warehouse_map": warehouse_map,
            "chargers": [],
        },
    )
    assert "terminal_egress_energy_infeasible" in {
        violation.code for violation in result.hard_violations
    }


def test_hard_capacity_rejects_overlapping_terminal_parking_holds() -> None:
    warehouse_map = _warehouse(shared_parking=True)
    robots = [
        Robot(
            robot_id="r1",
            position=Position(x=0, y=1),
            battery=100,
            max_payload=10,
        ),
        Robot(
            robot_id="r2",
            position=Position(x=4, y=1),
            battery=100,
            max_payload=10,
        ),
    ]
    tasks = [
        Task(
            task_id="t1",
            order_id="o1",
            pickup_location=Position(x=0, y=1),
            delivery_location=Position(x=1, y=1),
            required_payload=1,
            priority=1,
            deadline=20,
        ),
        Task(
            task_id="t2",
            order_id="o2",
            pickup_location=Position(x=4, y=1),
            delivery_location=Position(x=3, y=1),
            required_payload=1,
            priority=1,
            deadline=20,
        ),
    ]
    assignments = [
        ScheduleAssignment(
            task_id="t1",
            order_id="o1",
            robot_id="r1",
            path=_path("r1", [(0, 0, 1), (1, 1, 1)]),
            planned_start_time=0,
            planned_end_time=1,
        ),
        ScheduleAssignment(
            task_id="t2",
            order_id="o2",
            robot_id="r2",
            path=_path("r2", [(0, 4, 1), (1, 3, 1)]),
            planned_start_time=0,
            planned_end_time=1,
        ),
    ]
    egresses = [
        TerminalEgressPlan(
            egress_id="e1",
            robot_id="r1",
            after_task_id="t1",
            planned_start_time=2,
            planned_end_time=3,
            path=_path("r1", [(2, 0, 1), (3, 0, 0)], distance=2),
            destination_id="parking_001",
            destination_position=Position(x=0, y=0),
            hold_until=10,
            expected_movement_edges=2,
            expected_energy_consumption=0.7,
        ),
        TerminalEgressPlan(
            egress_id="e2",
            robot_id="r2",
            after_task_id="t2",
            planned_start_time=2,
            planned_end_time=5,
            path=_path(
                "r2",
                [(2, 3, 0), (3, 2, 0), (4, 1, 0), (5, 0, 0)],
                distance=4,
            ),
            destination_id="parking_001",
            destination_position=Position(x=0, y=0),
            hold_until=10,
            expected_movement_edges=4,
            expected_energy_consumption=1.4,
        ),
    ]
    plan = SchedulePlan(
        plan_id="shared-terminal-hold",
        strategy_name="test",
        assignments=assignments,
        robot_schedules=[
            RobotTaskSequence(robot_id="r1", terminal_egress=egresses[0]),
            RobotTaskSequence(robot_id="r2", terminal_egress=egresses[1]),
        ],
        metrics={
            "terminal_egress_contract_version": 1,
            "terminal_egress_required_robot_ids": ["r1", "r2"],
            "task_service_end_times": {"t1": 1, "t2": 1},
        },
    )

    result = HardConstraintValidator().validate(
        plan,
        {
            "tasks": tasks,
            "robots": robots,
            "warehouse_map": warehouse_map,
            "chargers": [],
        },
    )

    capacity_conflicts = [
        item
        for item in result.hard_violations
        if item.code == "resource_capacity_conflict"
        and item.evidence
        and item.evidence.get("position") == {"x": 0, "y": 0}
    ]
    assert capacity_conflicts
    assert all(item.evidence["capacity"] == 1 for item in capacity_conflicts)


def test_reservation_table_preserves_delivery_to_egress_first_edge() -> None:
    table = ReservationTable()
    continuation = _path("r1", [(5, 2, 1), (6, 1, 1)], distance=2)

    table.reserve_continuation(
        robot_id="r1",
        origin=Position(x=3, y=1),
        origin_time=4,
        continuation=continuation,
    )

    assert table.get_position_robots(Position(x=2, y=1), 5) == ["r1"]
    assert table.get_edge_occupancy(5)[((3, 1), (2, 1))] == ["r1"]


def test_legacy_embedded_post_service_path_remains_valid_without_contract() -> None:
    warehouse_map = WarehouseMap(
        width=3,
        height=2,
        obstacles=[],
        narrow_aisles=[],
        workstations=[],
        delivery_points=[],
        charging_zones=[],
        congestion_zones=[],
    )
    robot = Robot(
        robot_id="legacy-r1",
        position=Position(x=0, y=0),
        battery=100,
        max_payload=10,
    )
    task = Task(
        task_id="legacy-t1",
        order_id="legacy-o1",
        pickup_location=Position(x=0, y=0),
        delivery_location=Position(x=1, y=0),
        required_payload=1,
        priority=1,
        deadline=10,
    )
    plan = SchedulePlan(
        plan_id="legacy-artifact",
        strategy_name="legacy",
        assignments=[
            ScheduleAssignment(
                task_id=task.task_id,
                order_id=task.order_id,
                robot_id=robot.robot_id,
                path=_path(
                    robot.robot_id,
                    [(0, 0, 0), (1, 1, 0), (2, 2, 0)],
                ),
                planned_start_time=0,
                planned_end_time=2,
            )
        ],
        metrics={"task_service_end_times": {task.task_id: 1}},
    )

    result = HardConstraintValidator().validate(
        plan,
        {
            "tasks": [task],
            "robots": [robot],
            "warehouse_map": warehouse_map,
            "chargers": [],
        },
    )

    assert result.feasible is True
    assert not any(
        item.code.startswith("terminal_egress")
        or item.code == "task_path_extends_beyond_delivery"
        for item in result.hard_violations
    )
