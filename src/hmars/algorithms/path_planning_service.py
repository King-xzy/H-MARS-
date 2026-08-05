"""Unified path planning service for H-MARS schedule plans."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from hmars.algorithms.cbs_planner import CBSPlanner
from hmars.algorithms.mapf_prioritized import PrioritizedMAPFPlanner
from hmars.algorithms.path_planner import AStarPathPlanner
from hmars.algorithms.rhcr_planner import RHCRPlanner
from hmars.core.exceptions import PathPlanningError
from hmars.core.models import Charger, Robot, SchedulePlan, Task, WarehouseMap
from hmars.core.output_paths import resolve_output_path
from hmars.utils.time_utils import utc_now_str


@dataclass(frozen=True)
class PathPlanningConfig:
    """Configuration for H-MARS path planning strategies."""

    planner_name: str = "prioritized_mapf"
    max_time: int = 200
    allow_wait: bool = True
    cbs_max_iterations: int = 100
    rhcr_window_size: int = 10
    rhcr_replan_interval: int = 5
    movement_energy_rate_per_edge: float = 0.2
    terminal_dwell_steps: int = 2


class PathPlanningService:
    """Plan RobotPath values for MRTA SchedulePlans."""

    def __init__(self, config: PathPlanningConfig | None = None):
        """Create the path planning service."""

        self.config = config or PathPlanningConfig()

    def plan_paths(
        self,
        schedule_plan: SchedulePlan,
        robots: list[Robot],
        tasks: list[Task],
        warehouse_map: WarehouseMap,
        chargers: list[Charger] | None = None,
    ) -> SchedulePlan:
        """Plan paths for one SchedulePlan using the configured planner."""

        planner_name = self.config.planner_name
        if planner_name == "astar_single":
            if _has_charging_actions(schedule_plan):
                raise PathPlanningError(
                    "astar_single does not support executable charging actions"
                )
            return self._plan_astar_single(schedule_plan, robots, tasks, warehouse_map)
        if planner_name == "prioritized_mapf":
            return PrioritizedMAPFPlanner(
                warehouse_map,
                max_time=self.config.max_time,
                allow_wait=self.config.allow_wait,
                movement_energy_rate_per_edge=(
                    self.config.movement_energy_rate_per_edge
                ),
                terminal_dwell_steps=self.config.terminal_dwell_steps,
                chargers=chargers,
            ).plan_for_assignments(schedule_plan, robots, tasks)
        if planner_name == "cbs":
            return CBSPlanner(
                warehouse_map,
                max_iterations=self.config.cbs_max_iterations,
                max_time=self.config.max_time,
                allow_wait=self.config.allow_wait,
                movement_energy_rate_per_edge=(
                    self.config.movement_energy_rate_per_edge
                ),
                terminal_dwell_steps=self.config.terminal_dwell_steps,
                chargers=chargers,
            ).plan_for_assignments(schedule_plan, robots, tasks)
        if planner_name == "rhcr":
            return RHCRPlanner(
                warehouse_map,
                window_size=self.config.rhcr_window_size,
                replan_interval=self.config.rhcr_replan_interval,
                max_time=self.config.max_time,
                allow_wait=self.config.allow_wait,
                movement_energy_rate_per_edge=(
                    self.config.movement_energy_rate_per_edge
                ),
                terminal_dwell_steps=self.config.terminal_dwell_steps,
                chargers=chargers,
            ).plan_for_assignments(schedule_plan, robots, tasks)
        raise ValueError(f"Unsupported path planner: {planner_name}")

    def plan_multiple(
        self,
        plans: list[SchedulePlan],
        robots: list[Robot],
        tasks: list[Task],
        warehouse_map: WarehouseMap,
        chargers: list[Charger] | None = None,
    ) -> list[SchedulePlan]:
        """Plan paths for multiple SchedulePlans."""

        return [
            self.plan_paths(
                plan,
                robots,
                tasks,
                warehouse_map,
                chargers=chargers,
            )
            for plan in plans
        ]

    def summarize_path_plans(self, plans: list[SchedulePlan]) -> dict[str, Any]:
        """Summarize path-planned SchedulePlans."""

        planner_names = sorted({str(plan.metrics.get("planner_name", "unknown")) for plan in plans})
        best_plan = max(
            plans,
            key=lambda plan: (
                int(plan.metrics.get("path_planned_count", 0)),
                -int(plan.metrics.get("path_failed_count", 0)),
                plan.total_score,
            ),
            default=None,
        )
        scores = [float(plan.total_score) for plan in plans]
        return {
            "plan_count": len(plans),
            "planner_names": planner_names,
            "total_paths_planned": sum(int(plan.metrics.get("path_planned_count", 0)) for plan in plans),
            "total_paths_failed": sum(int(plan.metrics.get("path_failed_count", 0)) for plan in plans),
            "best_plan_id": best_plan.plan_id if best_plan else None,
            "best_planner": best_plan.metrics.get("planner_name") if best_plan else None,
            "best_path_score": best_plan.total_score if best_plan else 0.0,
            "average_plan_score": round(mean(scores), 4) if scores else 0.0,
            "total_distance": round(sum(float(plan.metrics.get("total_path_distance", 0.0)) for plan in plans), 4),
            "max_path_time": max((int(plan.metrics.get("max_path_time", 0)) for plan in plans), default=0),
            "plan_details": [
                {
                    "plan_id": plan.plan_id,
                    "strategy_name": plan.strategy_name,
                    "planner_name": plan.metrics.get("planner_name"),
                    "path_planned_count": plan.metrics.get("path_planned_count", 0),
                    "path_failed_count": plan.metrics.get("path_failed_count", 0),
                    "total_path_distance": plan.metrics.get("total_path_distance", 0.0),
                    "max_path_time": plan.metrics.get("max_path_time", 0),
                    "conflict_count": plan.metrics.get("conflict_count"),
                    "window_conflict_count": plan.metrics.get("window_conflict_count"),
                }
                for plan in plans
            ],
        }

    def _plan_astar_single(
        self,
        schedule_plan: SchedulePlan,
        robots: list[Robot],
        tasks: list[Task],
        warehouse_map: WarehouseMap,
    ) -> SchedulePlan:
        planned = deepcopy(schedule_plan)
        robots_by_id = {robot.robot_id: robot for robot in robots}
        tasks_by_id = {task.task_id: task for task in tasks}
        planner = AStarPathPlanner(warehouse_map)
        planned_count = 0
        failed_count = 0
        total_distance = 0.0
        max_path_time = 0
        for assignment in planned.assignments:
            robot = robots_by_id.get(assignment.robot_id)
            task = tasks_by_id.get(assignment.task_id)
            if robot is None or task is None:
                failed_count += 1
                planned.violations.append(f"astar_missing_entity:{assignment.task_id}:{assignment.robot_id}")
                continue
            try:
                robot_path = planner.plan_task_path(robot, task, start_time=0)
            except PathPlanningError as exc:
                failed_count += 1
                planned.violations.append(f"astar_path_failed:{assignment.task_id}:{assignment.robot_id}:{exc}")
                continue
            assignment.path = robot_path
            planned_count += 1
            total_distance += robot_path.distance
            max_path_time = max(max_path_time, robot_path.estimated_time)
        planned.metrics.update(
            {
                "planner_name": "astar_single",
                "path_planned_count": planned_count,
                "path_failed_count": failed_count,
                "total_path_distance": round(total_distance, 4),
                "max_path_time": max_path_time,
                "conflict_count": None,
            }
        )
        planned.explanation = (
            f"{planned.explanation} A* single-agent baseline planned paths independently without MAPF conflict avoidance."
        ).strip()
        return planned


def _has_charging_actions(plan: SchedulePlan) -> bool:
    """Return whether a plan carries an executable charging interval."""

    return any(
        schedule.charging_actions
        for schedule in plan.robot_schedules
    )


def save_path_planning_result(result: dict[str, Any], output_dir: str = "outputs/schedules") -> str:
    """Save path planning result as JSON and return the file path."""

    target_dir = resolve_output_path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    timestamp = utc_now_str().replace(":", "").replace("-", "").replace(".", "")
    output_path = target_dir / f"path_planning_result_{timestamp}.json"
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
