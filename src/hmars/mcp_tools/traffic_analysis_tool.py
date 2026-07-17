"""MCP-style wrapper for TrafficService."""

from __future__ import annotations

from typing import Any

from hmars.algorithms.traffic_service import TrafficAnalysisConfig, TrafficService, save_traffic_analysis_result
from hmars.core.models import SchedulePlan, Task, WarehouseState
from hmars.mcp_tools.base_tool import BaseTool


class TrafficAnalysisTool(BaseTool):
    """Analyze traffic conflicts and risks for path-planned plans."""

    name = "traffic_analysis_tool"
    description = "Run traffic safety analysis for path-planned SchedulePlans."
    tags = ["traffic", "safety"]
    input_schema = {"type": "object", "properties": {"plans": {"type": "array"}, "state": {"type": "object"}}}
    output_schema = {"type": "object", "properties": {"analyzed_plans": {"type": "array"}}}

    def _run(self, payload: dict[str, Any], context: dict[str, Any] | None = None) -> dict[str, Any]:
        plans = [SchedulePlan(**item) for item in payload.get("plans", [])]
        state = WarehouseState(**payload["state"])
        tasks = [Task(**item) for item in payload.get("tasks", [])]
        parameters = payload.get("parameters", {}) if isinstance(payload.get("parameters"), dict) else {}
        allowed = TrafficAnalysisConfig.__dataclass_fields__
        service = TrafficService(TrafficAnalysisConfig(**{key: value for key, value in parameters.items() if key in allowed}))
        analyzed = service.analyze_plans(plans, state, tasks)
        summary = service.summarize_traffic_plans(analyzed)
        result = {"analyzed_plans": analyzed, "traffic_summary": summary}
        saved_path = save_traffic_analysis_result(result) if payload.get("save_result", False) else None
        return {"analyzed_plans": analyzed, "traffic_summary": summary, "saved_path": saved_path}
