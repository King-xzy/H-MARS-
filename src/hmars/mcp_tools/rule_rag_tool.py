"""MCP-style wrapper for RuleRAGService."""

from __future__ import annotations

from typing import Any

from hmars.core.models import SchedulePlan, Task, WarehouseState
from hmars.mcp_tools.base_tool import BaseTool
from hmars.rag.rule_rag_service import RuleRAGConfig, RuleRAGService
from hmars.rag.serialization import save_rule_rag_result


class RuleRAGTool(BaseTool):
    """Run local rule retrieval and rule violation checking for plans."""

    name = "rule_rag_tool"
    description = "Retrieve warehouse rules and check SchedulePlan compliance."
    tags = ["rag", "rules", "compliance"]
    input_schema = {
        "type": "object",
        "properties": {
            "plans": {"type": "array"},
            "state": {"type": "object"},
            "tasks": {"type": "array"},
            "rules_path": {"type": "string"},
            "top_k": {"type": "integer"},
        },
    }
    output_schema = {
        "type": "object",
        "properties": {
            "checked_plans": {"type": "array"},
            "rule_check_results": {"type": "array"},
            "summary": {"type": "object"},
        },
    }

    def _run(self, payload: dict[str, Any], context: dict[str, Any] | None = None) -> dict[str, Any]:
        plans = [SchedulePlan(**item) for item in payload.get("plans", [])]
        state = WarehouseState(**payload["state"])
        tasks = [Task(**item) for item in payload.get("tasks", [])]
        config = RuleRAGConfig(
            rules_path=str(payload.get("rules_path", "data/sample/rules.md")),
            top_k=int(payload.get("top_k", 5)),
            save_result=bool(payload.get("save_result", True)),
        )
        result = RuleRAGService(config).check_plans(plans, state, tasks)
        saved_path = save_rule_rag_result(result) if payload.get("save_result", False) else None
        result.saved_path = saved_path
        return {
            "checked_plans": result.checked_plans,
            "rule_check_results": result.rule_check_results,
            "summary": result.summary,
            "saved_path": saved_path,
        }
