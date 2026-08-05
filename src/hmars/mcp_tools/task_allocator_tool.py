"""MCP-style wrapper for TaskAllocator."""

from __future__ import annotations

from typing import Any

from hmars.algorithms.task_allocator import TaskAllocationConfig, TaskAllocator, save_allocation_result
from hmars.core.config import load_yaml_file
from hmars.core.models import Charger, Robot, TaskWave, WarehouseMap
from hmars.mcp_tools.base_tool import BaseTool


class TaskAllocatorTool(BaseTool):
    """Generate MRTA candidate SchedulePlans from task waves."""

    name = "task_allocator_tool"
    description = "Run MRTA candidate plan generation."
    tags = ["mrta", "allocation"]
    input_schema = {
        "type": "object",
        "properties": {
            "waves": {"type": "array"},
            "robots": {"type": "array"},
            "chargers": {"type": "array"},
        },
    }
    output_schema = {"type": "object", "properties": {"plans": {"type": "array"}, "summary": {"type": "object"}}}

    def _run(self, payload: dict[str, Any], context: dict[str, Any] | None = None) -> dict[str, Any]:
        waves = [TaskWave(**item) for item in payload.get("waves", [])]
        robots = [Robot(**item) for item in payload.get("robots", [])]
        raw_chargers = payload.get("chargers") if "chargers" in payload else None
        chargers = (
            None
            if raw_chargers is None
            else [Charger(**item) for item in raw_chargers]
        )
        warehouse_map = WarehouseMap(**payload["warehouse_map"])
        strategies = payload.get("strategies")
        algorithm_config = load_yaml_file("configs/algorithm_config.yaml")
        config_values: dict[str, Any] = {
            "enable_ortools": bool(algorithm_config.get("enable_ortools", True))
        }
        if strategies:
            config_values["strategies"] = strategies
        if payload.get("max_tasks_per_robot") is not None:
            config_values["max_tasks_per_robot"] = max(1, int(payload["max_tasks_per_robot"]))
        if payload.get("low_battery_threshold") is not None:
            config_values["low_battery_threshold"] = float(payload["low_battery_threshold"])
        if payload.get("global_load_penalty") is not None:
            config_values["global_load_penalty"] = max(0.0, float(payload["global_load_penalty"]))
        if payload.get("local_load_penalty") is not None:
            config_values["local_load_penalty"] = max(0.0, float(payload["local_load_penalty"]))
        if payload.get("enforce_global_task_capacity") is not None:
            config_values["enforce_global_task_capacity"] = bool(
                payload["enforce_global_task_capacity"]
            )
        if payload.get("strict_solver") is not None:
            config_values["strict_solver"] = bool(payload["strict_solver"])
        if payload.get("enable_ortools") is not None:
            config_values["enable_ortools"] = bool(payload["enable_ortools"])
        if payload.get("ortools_max_solve_seconds") is not None:
            config_values["ortools_max_solve_seconds"] = max(
                0.1,
                float(payload["ortools_max_solve_seconds"]),
            )
        config = TaskAllocationConfig(**config_values)
        allocator = TaskAllocator(config)
        plans = allocator.allocate_waves(
            waves,
            robots,
            warehouse_map,
            chargers,
        )
        summary = allocator.summarize_plans(plans)
        result = {"wave_count": len(waves), "plan_count": len(plans), "plans": plans, "summary": summary}
        saved_path = save_allocation_result(result) if payload.get("save_result", False) else None
        metadata = {"warning": "No waves provided."} if not waves else {}
        return {"plans": plans, "summary": summary, "saved_path": saved_path, "metadata": metadata}
