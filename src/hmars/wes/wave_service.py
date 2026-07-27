"""Service entry point for H-MARS WES task and wave generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hmars.core.models import Task, TaskWave, WarehouseState
from hmars.core.output_paths import resolve_output_path
from hmars.utils.time_utils import utc_now_str
from hmars.wes.task_builder import TaskBuilder, build_task_summary
from hmars.wes.wave_planner import WavePlanner, WavePlanningConfig


class WESService:
    """Application service for order-to-task conversion and wave planning."""

    def __init__(self, current_time: int = 0, config: WavePlanningConfig | None = None):
        """Create WES service with a shared current time reference."""

        self.current_time = current_time
        self.config = config or WavePlanningConfig(current_time=current_time)
        self.task_builder = TaskBuilder(current_time=current_time)
        self.wave_planner = WavePlanner(config=self.config)

    def build_tasks(self, state: WarehouseState) -> list[Task]:
        """Build executable tasks from the state's order pool."""

        return self.task_builder.build_tasks_from_orders(state.orders)

    def generate_waves(self, state: WarehouseState) -> list[TaskWave]:
        """Build tasks from state and group them into WES waves."""

        tasks = self.build_tasks(state)
        return self.wave_planner.generate_waves(tasks)

    def run(self, state: WarehouseState) -> dict[str, Any]:
        """Run the full WES flow and return structured task and wave outputs."""

        tasks = self.build_tasks(state)
        waves = self.wave_planner.generate_waves(tasks)
        return {
            "tasks": tasks,
            "waves": waves,
            "task_summary": build_task_summary(tasks),
            "wave_summary": self.wave_planner.summarize_waves(waves),
        }


def save_wes_result(result: dict[str, Any], output_dir: str = "outputs/schedules") -> str:
    """Save WES result as JSON and return the generated file path."""

    target_dir = resolve_output_path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    timestamp = utc_now_str().replace(":", "").replace("-", "").replace(".", "")
    output_path = target_dir / f"wes_result_{timestamp}.json"
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(_to_jsonable(result), file, ensure_ascii=False, indent=2)
    return str(output_path)


def _to_jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, list):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: _to_jsonable(item) for key, item in value.items()}
    return value
