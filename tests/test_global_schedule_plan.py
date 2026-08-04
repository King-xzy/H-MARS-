"""Regression tests for repository-wide schedule semantics."""

import math
from statistics import pstdev

from hmars.algorithms.path_planning_service import PathPlanningService
from hmars.algorithms.task_allocator import TaskAllocationConfig, TaskAllocator
from hmars.data.repository import WarehouseRepository
from hmars.wes.wave_service import WESService


def test_global_candidates_cover_all_waves_and_sequence_robot_tasks() -> None:
    """Every strategy should produce one global candidate with complete task records."""

    state = WarehouseRepository("data/sample").load_state()
    wes_result = WESService(current_time=0).run(state)
    tasks = [task for wave in wes_result["waves"] for task in wave.tasks]
    plans = TaskAllocator().allocate_waves(
        wes_result["waves"],
        state.robots,
        state.warehouse_map,
    )

    assert len(plans) == 4
    for plan in plans:
        assert plan.plan_scope == "global"
        assert len(plan.wave_ids) == len(wes_result["waves"])
        assert len(plan.task_records) == len(tasks)
        assert {record.task_id for record in plan.task_records} == {task.task_id for task in tasks}
        assert {task_id for item in plan.robot_schedules for task_id in item.task_sequence} == {
            assignment.task_id for assignment in plan.assignments
        }

    planned = PathPlanningService().plan_paths(
        plans[0],
        state.robots,
        tasks,
        state.warehouse_map,
    )
    assert planned.metrics["path_planned_count"] == len(planned.assignments)
    for schedule in planned.robot_schedules:
        robot_assignments = [
            assignment
            for assignment in planned.assignments
            if assignment.robot_id == schedule.robot_id
        ]
        ordered = sorted(robot_assignments, key=lambda item: item.planned_start_time or 0)
        assert all(
            previous.planned_end_time <= current.planned_start_time
            for previous, current in zip(ordered, ordered[1:])
        )


def test_global_schedule_preserves_wes_priority_order_for_equal_creation_time() -> None:
    """Global composition must not alphabetically move urgent waves to the end."""

    state = WarehouseRepository("data/sample").load_state()
    waves = WESService(current_time=0).run(state)["waves"]

    # The contract under test is stable ordering for equal release times.
    # Sample data now contains genuine staggered releases, so normalize only
    # this test's copied wave headers instead of weakening release semantics.
    equal_time_waves = [
        wave.model_copy(update={"created_time": 0})
        for wave in waves
    ]
    plan = TaskAllocator().allocate_waves(
        equal_time_waves,
        state.robots,
        state.warehouse_map,
    )[0]
    first_seen_wave_ids = list(dict.fromkeys(item.wave_id for item in plan.assignments))

    assert first_seen_wave_ids == [wave.wave_id for wave in waves]
    assert first_seen_wave_ids[0].startswith("wave_urgent")


def test_global_load_penalty_changes_assignments_and_reduces_maximum_queue() -> None:
    """A validated MRTA directive must have an observable scheduling effect."""

    state = WarehouseRepository("data/sample").load_state()
    waves = WESService(current_time=0).run(state)["waves"]
    baseline = TaskAllocator(TaskAllocationConfig(global_load_penalty=0.015)).allocate_waves(
        waves, state.robots, state.warehouse_map
    )[-1]
    optimized = TaskAllocator(TaskAllocationConfig(global_load_penalty=0.035)).allocate_waves(
        waves, state.robots, state.warehouse_map
    )[-1]

    baseline_signature = {(item.task_id, item.robot_id) for item in baseline.assignments}
    optimized_signature = {(item.task_id, item.robot_id) for item in optimized.assignments}
    baseline_loads = [
        len(item.task_sequence)
        for item in baseline.robot_schedules
        if not item.status.startswith("ineligible_")
    ]
    optimized_loads = [
        len(item.task_sequence)
        for item in optimized.robot_schedules
        if not item.status.startswith("ineligible_")
    ]
    baseline_max = max(baseline_loads)
    optimized_max = max(optimized_loads)

    assert optimized_signature != baseline_signature
    assert optimized_max <= baseline_max
    assert pstdev(optimized_loads) < pstdev(baseline_loads)
    assert baseline.metrics["mrta_global_task_capacity_enforced"] is False
    assert optimized.metrics["mrta_global_task_capacity_enforced"] is False


def test_global_capacity_is_an_explicit_gate_not_a_penalty_side_effect() -> None:
    state = WarehouseRepository("data/sample").load_state()
    waves = WESService(current_time=0).run(state)["waves"]

    continuous = TaskAllocator(
        TaskAllocationConfig(
            strategies=["game_balanced"],
            global_load_penalty=0.20,
            enforce_global_task_capacity=False,
        )
    ).allocate_waves(waves, state.robots, state.warehouse_map)[0]
    capacity_gated = TaskAllocator(
        TaskAllocationConfig(
            strategies=["game_balanced"],
            global_load_penalty=0.20,
            enforce_global_task_capacity=True,
        )
    ).allocate_waves(waves, state.robots, state.warehouse_map)[0]

    assert continuous.metrics["mrta_global_load_penalty"] == 0.20
    assert continuous.metrics["mrta_global_task_capacity_enforced"] is False
    assert capacity_gated.metrics["mrta_global_load_penalty"] == 0.20
    assert capacity_gated.metrics["mrta_global_task_capacity_enforced"] is True
    operational_robot_count = sum(
        not item.status.startswith("ineligible_")
        for item in capacity_gated.robot_schedules
    )
    expected_capacity = math.ceil(
        len(capacity_gated.task_records) / operational_robot_count
    )
    gated_loads = [
        len(item.task_sequence)
        for item in capacity_gated.robot_schedules
        if not item.status.startswith("ineligible_")
    ]
    assert max(gated_loads) <= expected_capacity
    assert capacity_gated.metrics["unassigned_task_count"] == 0
