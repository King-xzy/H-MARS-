"""MCP-style wrapper for PathPlanningService."""

from __future__ import annotations

from typing import Any

from hmars.algorithms.path_planning_service import (
    PathPlanningConfig,
    PathPlanningService,
    save_path_planning_result,
)
from hmars.core.models import Robot, SchedulePlan, Task, WarehouseMap
from hmars.mcp_tools.base_tool import BaseTool


class PathPlannerTool(BaseTool):
    """Plan RobotPath values for SchedulePlans."""

    name = "path_planner_tool"
    description = "Run path planning for candidate SchedulePlans."
    tags = ["path", "mapf"]
    input_schema = {"type": "object", "properties": {"plans": {"type": "array"}, "planner_name": {"type": "string"}}}
    output_schema = {"type": "object", "properties": {"path_planned_plans": {"type": "array"}}}

    def _run(self, payload: dict[str, Any], context: dict[str, Any] | None = None) -> dict[str, Any]:
        plans = [SchedulePlan(**item) for item in payload.get("plans", [])]
        robots = [Robot(**item) for item in payload.get("robots", [])]
        tasks = [Task(**item) for item in payload.get("tasks", [])]
        warehouse_map = WarehouseMap(**payload["warehouse_map"])
        config = PathPlanningConfig(
            planner_name=str(payload.get("planner_name", "prioritized_mapf")),
            max_time=max(1, int(payload.get("max_time", 200))),
            allow_wait=bool(payload.get("allow_wait", True)),
        )
        service = PathPlanningService(config)
        path_plans = service.plan_multiple(plans, robots, tasks, warehouse_map)
        summary = service.summarize_path_plans(path_plans)
        result = {
            "selected_input_plan_ids": [plan.plan_id for plan in plans],
            "path_planned_plans": path_plans,
            "summary": summary,
        }
        saved_path = save_path_planning_result(result) if payload.get("save_result", False) else None
        return {"path_planned_plans": path_plans, "summary": summary, "saved_path": saved_path}
