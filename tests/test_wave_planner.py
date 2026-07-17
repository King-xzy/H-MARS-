"""Tests for WES task wave planning."""

from hmars.data.repository import WarehouseRepository
from hmars.wes.task_builder import TaskBuilder
from hmars.wes.wave_planner import WavePlanner, WavePlanningConfig


def test_generate_waves_classification_sorting_and_limits() -> None:
    """WavePlanner should classify, sort, and chunk tasks deterministically."""

    state = WarehouseRepository("data/sample").load_state()
    tasks = TaskBuilder(current_time=10).build_tasks_from_orders(state.orders)
    config = WavePlanningConfig(max_tasks_per_wave=5, current_time=10, high_priority_threshold=0.7)
    planner = WavePlanner(config)
    waves = planner.generate_waves(tasks)

    assert waves
    urgent_waves = [wave for wave in waves if wave.metadata["wave_type"] == "urgent"]
    assert urgent_waves
    assert any(task.metadata["order_type"] == "urgent" for wave in urgent_waves for task in wave.tasks)
    assert all(len(wave.tasks) <= config.max_tasks_per_wave for wave in waves)

    for wave in waves:
        sort_values = [
            (-float(task.metadata["effective_priority"]), task.deadline, task.task_id)
            for task in wave.tasks
        ]
        assert sort_values == sorted(sort_values)


def test_summarize_waves_returns_expected_fields() -> None:
    """Wave summary should expose counts and per-wave details."""

    state = WarehouseRepository("data/sample").load_state()
    tasks = TaskBuilder(current_time=0).build_tasks_from_orders(state.orders)
    planner = WavePlanner(WavePlanningConfig(max_tasks_per_wave=10))
    waves = planner.generate_waves(tasks)
    summary = planner.summarize_waves(waves)

    assert summary["wave_count"] == len(waves)
    assert summary["total_task_count"] == len(tasks)
    assert "wave_details" in summary
    assert len(summary["wave_details"]) == len(waves)
