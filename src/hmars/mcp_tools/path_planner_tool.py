"""MCP-style wrapper for PathPlanningService."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from hmars.algorithms.path_planning_service import (
    PathPlanningConfig,
    PathPlanningService,
    save_path_planning_result,
)
from hmars.core.models import Charger, Robot, SchedulePlan, Task, WarehouseMap
from hmars.mcp_tools.base_tool import BaseTool


class PathPlannerTool(BaseTool):
    """Plan RobotPath values for SchedulePlans."""

    name = "path_planner_tool"
    description = "Run path planning for candidate SchedulePlans."
    tags = ["path", "mapf"]
    input_schema = {
        "type": "object",
        "properties": {
            "plans": {"type": "array"},
            "planner_name": {"type": "string"},
            "chargers": {"type": "array"},
        },
    }
    output_schema = {"type": "object", "properties": {"path_planned_plans": {"type": "array"}}}

    def _run(self, payload: dict[str, Any], context: dict[str, Any] | None = None) -> dict[str, Any]:
        plans = [SchedulePlan(**item) for item in payload.get("plans", [])]
        robots = [Robot(**item) for item in payload.get("robots", [])]
        tasks = [Task(**item) for item in payload.get("tasks", [])]
        warehouse_map = WarehouseMap(**payload["warehouse_map"])
        raw_chargers = payload.get("chargers")
        chargers = (
            None
            if raw_chargers is None
            else [Charger(**item) for item in raw_chargers]
        )
        config = PathPlanningConfig(
            planner_name=str(payload.get("planner_name", "prioritized_mapf")),
            max_time=max(1, int(payload.get("max_time", 200))),
            allow_wait=bool(payload.get("allow_wait", True)),
            movement_energy_rate_per_edge=max(
                0.0,
                float(payload.get("movement_energy_rate_per_edge", 0.2)),
            ),
            terminal_dwell_steps=max(
                0,
                int(payload.get("terminal_dwell_steps", 2)),
            ),
        )
        service = PathPlanningService(config)
        path_plans = []
        for plan in plans:
            overrides = plan.metrics.get("mapf_priority_overrides", {})
            plan_tasks = deepcopy(tasks)
            if isinstance(overrides, dict) and overrides:
                robot_by_task = {
                    assignment.task_id: assignment.robot_id
                    for assignment in plan.assignments
                }
                for task in plan_tasks:
                    robot_id = robot_by_task.get(task.task_id)
                    if robot_id in overrides:
                        task.priority = max(
                            0,
                            min(1000, int(task.priority) + int(overrides[robot_id])),
                        )
                plan.metrics["mapf_priority_override_applied"] = True
            path_plans.append(
                service.plan_paths(
                    plan,
                    robots,
                    plan_tasks,
                    warehouse_map,
                    chargers=chargers,
                )
            )
        summary = service.summarize_path_plans(path_plans)
        result = {
            "selected_input_plan_ids": [plan.plan_id for plan in plans],
            "path_planned_plans": path_plans,
            "summary": summary,
        }
        saved_path = save_path_planning_result(result) if payload.get("save_result", False) else None
        return {"path_planned_plans": path_plans, "summary": summary, "saved_path": saved_path}
