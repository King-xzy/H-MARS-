"""Task wave planning for the H-MARS warehouse execution layer."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean
from typing import Any

from hmars.core.enums import OrderType
from hmars.core.models import Task, TaskWave


@dataclass(frozen=True)
class WavePlanningConfig:
    """Configuration for deterministic WES wave planning."""

    max_tasks_per_wave: int = 10
    urgent_deadline_threshold: int = 20
    high_priority_threshold: float = 0.7
    separate_fragile: bool = True
    separate_heavy: bool = True
    current_time: int = 0


class WavePlanner:
    """Generate executable task waves from WES tasks."""

    def __init__(self, config: WavePlanningConfig | None = None):
        """Create a wave planner with optional planning configuration."""

        self.config = config or WavePlanningConfig()
        if self.config.max_tasks_per_wave <= 0:
            raise ValueError("max_tasks_per_wave must be positive")

    def generate_waves(self, tasks: list[Task]) -> list[TaskWave]:
        """Group tasks into urgent, fragile, heavy, and normal waves."""

        buckets: dict[str, list[Task]] = {
            "urgent": [],
            "fragile": [],
            "heavy": [],
            "normal": [],
        }
        for task in tasks:
            buckets[self._classify_task(task)].append(task)

        waves: list[TaskWave] = []
        for wave_type in ["urgent", "fragile", "heavy", "normal"]:
            sorted_tasks = self._sort_tasks(buckets[wave_type])
            chunks = self._chunk_tasks(sorted_tasks)
            for index, chunk in enumerate(chunks, start=1):
                waves.append(self._build_wave(wave_type, index, chunk))
        return waves

    def summarize_waves(self, waves: list[TaskWave]) -> dict[str, Any]:
        """Build a structured summary for generated task waves."""

        sizes = [len(wave.tasks) for wave in waves]
        return {
            "wave_count": len(waves),
            "total_task_count": sum(sizes),
            "urgent_wave_count": _count_waves(waves, "urgent"),
            "fragile_wave_count": _count_waves(waves, "fragile"),
            "heavy_wave_count": _count_waves(waves, "heavy"),
            "normal_wave_count": _count_waves(waves, "normal"),
            "average_tasks_per_wave": round(mean(sizes), 4) if sizes else 0.0,
            "max_wave_size": max(sizes) if sizes else 0,
            "min_wave_size": min(sizes) if sizes else 0,
            "wave_details": [
                {
                    "wave_id": wave.wave_id,
                    "wave_type": wave.metadata.get("wave_type"),
                    "task_count": wave.metadata.get("task_count"),
                    "average_effective_priority": wave.metadata.get("average_effective_priority"),
                    "earliest_deadline": wave.metadata.get("earliest_deadline"),
                    "latest_deadline": wave.metadata.get("latest_deadline"),
                    "total_payload": wave.metadata.get("total_payload"),
                }
                for wave in waves
            ],
        }

    def _classify_task(self, task: Task) -> str:
        order_type = task.metadata.get("order_type")
        effective_priority = _effective_priority(task)
        deadline_gap = task.deadline - self.config.current_time

        if (
            order_type == OrderType.URGENT.value
            or effective_priority >= self.config.high_priority_threshold
            or deadline_gap <= self.config.urgent_deadline_threshold
        ):
            return "urgent"
        if self.config.separate_fragile and order_type == OrderType.FRAGILE.value:
            return "fragile"
        if self.config.separate_heavy and order_type == OrderType.HEAVY.value:
            return "heavy"
        return "normal"

    def _sort_tasks(self, tasks: list[Task]) -> list[Task]:
        return sorted(tasks, key=lambda task: (-_effective_priority(task), task.deadline, task.task_id))

    def _chunk_tasks(self, tasks: list[Task]) -> list[list[Task]]:
        size = self.config.max_tasks_per_wave
        return [tasks[index : index + size] for index in range(0, len(tasks), size)]

    def _build_wave(self, wave_type: str, index: int, tasks: list[Task]) -> TaskWave:
        priorities = [_effective_priority(task) for task in tasks]
        deadlines = [task.deadline for task in tasks]
        release_times = [_release_time(task, self.config.current_time) for task in tasks]
        wave_id = f"wave_{wave_type}_{index:03d}"
        if index > 1:
            strategy = f"mixed_{wave_type}_overflow"
        else:
            strategy = f"{wave_type}_wave"
        return TaskWave(
            wave_id=wave_id,
            tasks=tasks,
            strategy=strategy,
            created_time=max(
                self.config.current_time,
                min(release_times, default=self.config.current_time),
            ),
            metadata={
                "wave_type": wave_type,
                "task_count": len(tasks),
                "average_effective_priority": round(mean(priorities), 4) if priorities else 0.0,
                "earliest_deadline": min(deadlines) if deadlines else None,
                "latest_deadline": max(deadlines) if deadlines else None,
                "earliest_release_time": min(release_times) if release_times else None,
                "latest_release_time": max(release_times) if release_times else None,
                "total_payload": round(sum(task.required_payload for task in tasks), 4),
                "generated_by": "WES.WavePlanner",
            },
        )


def _effective_priority(task: Task) -> float:
    return float(task.metadata.get("effective_priority", 0.0))


def _release_time(task: Task, fallback: int) -> int:
    value = task.metadata.get("release_time", task.metadata.get("created_time", fallback))
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return max(0, int(fallback))


def _count_waves(waves: list[TaskWave], wave_type: str) -> int:
    return sum(wave.metadata.get("wave_type") == wave_type for wave in waves)
