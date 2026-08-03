"""Regression tests for the shared absolute-time deadline contract."""

from __future__ import annotations

from hmars.algorithms.hard_constraint_validator import HardConstraintValidator
from hmars.algorithms.path_planning_service import PathPlanningConfig, PathPlanningService
from hmars.algorithms.task_allocator import TaskAllocationConfig, TaskAllocator
from hmars.core.models import Position, Robot, Task, TaskWave, WarehouseMap


def _warehouse_map() -> WarehouseMap:
    return WarehouseMap(
        width=15,
        height=3,
        obstacles=[],
        narrow_aisles=[],
        workstations=[],
        delivery_points=[],
        charging_zones=[],
        congestion_zones=[],
    )


def _fixture() -> tuple[list[TaskWave], list[Robot], list[Task], WarehouseMap]:
    late_deadline_long_task = Task(
        task_id="late-long",
        order_id="order-late-long",
        pickup_location=Position(x=5, y=1),
        delivery_location=Position(x=10, y=1),
        required_payload=1,
        priority=5,
        deadline=30,
        metadata={"release_time": 0, "effective_priority": 0.9},
    )
    early_deadline_short_task = Task(
        task_id="early-short",
        order_id="order-early-short",
        pickup_location=Position(x=1, y=1),
        delivery_location=Position(x=2, y=1),
        required_payload=1,
        priority=5,
        deadline=4,
        metadata={"release_time": 0, "effective_priority": 0.1},
    )
    waves = [
        TaskWave(
            wave_id="wave-first",
            tasks=[late_deadline_long_task],
            strategy="normal_wave",
            created_time=0,
        ),
        TaskWave(
            wave_id="wave-later",
            tasks=[early_deadline_short_task],
            strategy="normal_wave",
            created_time=0,
        ),
    ]
    robots = [
        Robot(
            robot_id="robot-1",
            position=Position(x=0, y=1),
            battery=100,
            max_payload=10,
            speed=0.5,
        )
    ]
    return waves, robots, [late_deadline_long_task, early_deadline_short_task], _warehouse_map()


def _planned(strategy: str):
    waves, robots, tasks, warehouse_map = _fixture()
    plan = TaskAllocator(
        TaskAllocationConfig(strategies=[strategy])
    ).allocate_waves(waves, robots, warehouse_map)[0]
    planned = PathPlanningService(
        PathPlanningConfig(max_time=50)
    ).plan_paths(plan, robots, tasks, warehouse_map)
    return planned, robots, tasks, warehouse_map


def _deadline_summary(plan) -> tuple[int, int]:
    deadlines = {record.task_id: record.deadline for record in plan.task_records}
    lateness = [
        max(0, int(assignment.planned_end_time or 0) - deadlines[assignment.task_id])
        for assignment in plan.assignments
    ]
    return sum(value == 0 for value in lateness), sum(lateness)


def test_global_deadline_aware_moves_earlier_deadline_across_wave_boundary() -> None:
    baseline, baseline_robots, tasks, warehouse_map = _planned("nearest_greedy")
    deadline_plan, deadline_robots, _, _ = _planned("deadline_aware")

    baseline_on_time, baseline_lateness = _deadline_summary(baseline)
    deadline_on_time, deadline_lateness = _deadline_summary(deadline_plan)

    assert baseline.assignments[0].task_id == "late-long"
    assert deadline_plan.assignments[0].task_id == "early-short"
    assert deadline_plan.assignments[0].wave_id == "wave-later"
    assert deadline_plan.metrics["global_deadline_ordering"] is True
    assert deadline_on_time > baseline_on_time
    assert deadline_lateness < baseline_lateness

    baseline_hard = HardConstraintValidator().validate(
        baseline,
        {
            "tasks": tasks,
            "robots": baseline_robots,
            "warehouse_map": warehouse_map,
            "chargers": [],
        },
    )
    deadline_hard = HardConstraintValidator().validate(
        deadline_plan,
        {
            "tasks": tasks,
            "robots": deadline_robots,
            "warehouse_map": warehouse_map,
            "chargers": [],
        },
    )
    assert baseline_hard.feasible is True
    assert deadline_hard.feasible is True
    assert len(deadline_hard.hard_violations) <= len(baseline_hard.hard_violations)


def test_deadline_aware_uses_absolute_release_and_one_edge_per_tick() -> None:
    plan, _, tasks, _ = _planned("deadline_aware")
    tasks_by_id = {task.task_id: task for task in tasks}

    assert [item.task_id for item in plan.assignments] == [
        "early-short",
        "late-long",
    ]
    for assignment in plan.assignments:
        task = tasks_by_id[assignment.task_id]
        release_time = int(task.metadata["release_time"])
        assert int(assignment.planned_start_time or 0) >= release_time
        assert assignment.path is not None
        assert assignment.planned_end_time - assignment.planned_start_time == (
            assignment.path.distance
        )
        assert assignment.path.estimated_time == assignment.path.distance

    # Robot speed deliberately differs from 1.0.  The shared discrete-time
    # contract still uses one tick per traversed grid edge.
    assert plan.assignments[0].planned_start_time == 0
    assert plan.assignments[0].planned_end_time == 2
    assert plan.assignments[1].planned_start_time == 3
    # Deadline evidence and assignment end remain the delivery-completion
    # tick.  The independently typed lifecycle segment carries physical
    # parking motion without delaying the task.
    assert plan.metrics["task_service_end_times"]["late-long"] == 11
    assert plan.assignments[1].planned_end_time == 11
    schedule = next(
        item
        for item in plan.robot_schedules
        if item.robot_id == plan.assignments[1].robot_id
    )
    assert schedule.terminal_egress is not None
    assert schedule.terminal_egress.planned_start_time == 12
    assert schedule.terminal_egress.planned_end_time > 11
    assert schedule.planned_end_time == schedule.terminal_egress.planned_end_time
    assert schedule.terminal_egress.expected_movement_edges > 0


def test_future_tight_deadline_does_not_force_idle_when_work_is_released() -> None:
    current = Task(
        task_id="current",
        order_id="order-current",
        pickup_location=Position(x=1, y=1),
        delivery_location=Position(x=2, y=1),
        required_payload=1,
        priority=3,
        deadline=30,
        metadata={"release_time": 0},
    )
    future = Task(
        task_id="future-tight",
        order_id="order-future-tight",
        pickup_location=Position(x=3, y=1),
        delivery_location=Position(x=4, y=1),
        required_payload=1,
        priority=10,
        deadline=7,
        metadata={"release_time": 5},
    )
    wave = TaskWave(
        wave_id="wave-shared",
        tasks=[current, future],
        strategy="normal_wave",
        created_time=0,
    )
    robot = Robot(
        robot_id="robot-1",
        position=Position(x=0, y=1),
        battery=100,
        max_payload=10,
    )

    plan = TaskAllocator(
        TaskAllocationConfig(strategies=["deadline_aware"])
    ).allocate_waves([wave], [robot], _warehouse_map())[0]

    assert [item.task_id for item in plan.assignments] == [
        "current",
        "future-tight",
    ]
    assert plan.assignments[0].planned_start_time == 0
    assert plan.assignments[1].planned_start_time >= 5
    assert (
        plan.metrics["deadline_release_policy"]
        == "non_idling_earliest_deadline_among_released"
    )

    wave_provenance = plan.metrics["strategy_provenance_by_wave"]["wave-shared"]
    task_provenance = plan.metrics["strategy_provenance_by_task"]
    assert wave_provenance["invocation_count"] == 2
    assert wave_provenance["task_ids"] == ["current", "future-tight"]
    assert set(task_provenance) == {"current", "future-tight"}
    assert task_provenance["current"]["dispatch_sequence"] == 1
    assert task_provenance["future-tight"]["dispatch_sequence"] == 2
