"""Rolling-horizon collision resolution planner for H-MARS."""

from __future__ import annotations

from hmars.algorithms.cbs_planner import count_conflicts
from hmars.algorithms.mapf_prioritized import PrioritizedMAPFPlanner
from hmars.core.models import Charger, Robot, SchedulePlan, Task, WarehouseMap


class RHCRPlanner:
    """Run a practical rolling-window conflict check over prioritized MAPF paths."""

    def __init__(
        self,
        warehouse_map: WarehouseMap,
        window_size: int = 10,
        replan_interval: int = 5,
        max_time: int = 200,
        allow_wait: bool = True,
        movement_energy_rate_per_edge: float = 0.2,
        terminal_dwell_steps: int = 2,
        chargers: list[Charger] | None = None,
    ):
        """Create an RHCR planner."""

        self.warehouse_map = warehouse_map
        self.window_size = window_size
        self.replan_interval = replan_interval
        self.max_time = max_time
        self.allow_wait = allow_wait
        self.movement_energy_rate_per_edge = max(
            0.0,
            float(movement_energy_rate_per_edge),
        )
        self.terminal_dwell_steps = max(0, int(terminal_dwell_steps))
        self.chargers = chargers

    def plan_for_assignments(
        self,
        plan: SchedulePlan,
        robots: list[Robot],
        tasks: list[Task],
    ) -> SchedulePlan:
        """Plan with prioritized MAPF, then inspect rolling windows for conflicts."""

        planned = PrioritizedMAPFPlanner(
            self.warehouse_map,
            max_time=self.max_time,
            allow_wait=self.allow_wait,
            movement_energy_rate_per_edge=(
                self.movement_energy_rate_per_edge
            ),
            terminal_dwell_steps=self.terminal_dwell_steps,
            chargers=self.chargers,
        ).plan_for_assignments(plan, robots, tasks)
        paths = [assignment.path for assignment in planned.assignments if assignment.path is not None]
        max_time = max((path.path[-1].t for path in paths if path.path), default=0)
        window_count = 0
        window_conflict_count = 0
        for window_start in range(0, max_time + 1, self.replan_interval):
            window_end = window_start + self.window_size
            window_count += 1
            sliced_paths = [_slice_path(path, window_start, window_end) for path in paths]
            conflicts = count_conflicts(sliced_paths)
            if conflicts > 0:
                window_conflict_count += conflicts
                planned.violations.append(f"rhcr_window_conflict:{window_start}-{window_end}:{conflicts}")

        total_distance = sum(path.distance for path in paths)
        planned.metrics.update(
            {
                "planner_name": "rhcr",
                "window_size": self.window_size,
                "replan_interval": self.replan_interval,
                "window_count": window_count,
                "window_conflict_count": window_conflict_count,
                "path_planned_count": len(paths),
                "path_failed_count": len(planned.assignments) - len(paths),
                "total_path_distance": round(total_distance, 4),
                "max_path_time": max_time,
            }
        )
        planned.explanation = (
            f"{planned.explanation} RHCR currently uses a runnable rolling-window approximation: "
            f"full paths are produced first, then each {self.window_size}-step window is checked for conflicts."
        ).strip()
        return planned


def _slice_path(path, start: int, end: int):
    sliced = path.model_copy(deep=True)
    sliced.path = [step for step in path.path if start <= step.t <= end]
    if sliced.path:
        sliced.distance = max(0, len(sliced.path) - 1)
        sliced.estimated_time = max(0, sliced.path[-1].t - sliced.path[0].t)
    else:
        sliced.distance = 0
        sliced.estimated_time = 0
    return sliced
