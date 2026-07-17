"""MCP-style wrapper for ChargingService."""

from __future__ import annotations

from typing import Any

from hmars.algorithms.charging_service import ChargingAnalysisConfig, ChargingService, save_charging_analysis_result
from hmars.core.models import SchedulePlan, Task, WarehouseState
from hmars.mcp_tools.base_tool import BaseTool


class ChargingSchedulerTool(BaseTool):
    """Analyze energy risk and charging decisions for plans."""

    name = "charging_scheduler_tool"
    description = "Run energy and charging analysis for SchedulePlans."
    tags = ["energy", "charging"]
    input_schema = {"type": "object", "properties": {"plans": {"type": "array"}, "state": {"type": "object"}}}
    output_schema = {"type": "object", "properties": {"analyzed_plans": {"type": "array"}}}

    def _run(self, payload: dict[str, Any], context: dict[str, Any] | None = None) -> dict[str, Any]:
        plans = [SchedulePlan(**item) for item in payload.get("plans", [])]
        state = WarehouseState(**payload["state"])
        tasks = [Task(**item) for item in payload.get("tasks", [])]
        parameters = payload.get("parameters", {}) if isinstance(payload.get("parameters"), dict) else {}
        allowed = ChargingAnalysisConfig.__dataclass_fields__
        service = ChargingService(ChargingAnalysisConfig(**{key: value for key, value in parameters.items() if key in allowed}))
        analyzed = service.analyze_plans(plans, state, tasks)
        summary = service.summarize_charging_plans(analyzed)
        result = {"analyzed_plans": analyzed, "charging_summary": summary}
        saved_path = save_charging_analysis_result(result) if payload.get("save_result", False) else None
        return {"analyzed_plans": analyzed, "charging_summary": summary, "saved_path": saved_path}
