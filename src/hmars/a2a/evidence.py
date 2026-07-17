"""Evidence reference builders for A2A messages."""

from __future__ import annotations

import uuid
from typing import Any

from hmars.a2a.schemas import EvidenceReference
from hmars.a2a.serialization import to_jsonable
from hmars.core.models import SchedulePlan


def evidence_from_tool_output(tool_output: Any, metric_names: list[str] | None = None) -> EvidenceReference:
    """Build evidence from a MCP ToolOutput without embedding excessive payload."""

    result = getattr(tool_output, "result", None) or {}
    tool_name = getattr(tool_output, "tool_name", None) or result.get("tool_name") or "unknown_tool"
    content = {
        "success": getattr(tool_output, "success", None),
        "error": getattr(tool_output, "error", None),
        "result_keys": list(result.keys())[:10] if isinstance(result, dict) else [],
        "metadata": getattr(tool_output, "metadata", {}),
    }
    return _evidence("tool_output", tool_name, content, tool_name=tool_name, metric_names=metric_names)


def evidence_from_tool_log(tool_log: Any) -> EvidenceReference:
    """Build evidence from a ToolCallLog."""

    tool_name = getattr(tool_log, "tool_name", "unknown_tool")
    content = {
        "success": getattr(tool_log, "success", None),
        "input_summary": getattr(tool_log, "input_summary", {}),
        "output_summary": getattr(tool_log, "output_summary", {}),
        "duration_ms": getattr(tool_log, "duration_ms", None),
        "error_message": getattr(tool_log, "error_message", None),
    }
    return _evidence(
        "tool_call_log",
        tool_name,
        content,
        reference_id=getattr(tool_log, "call_id", None),
        tool_name=tool_name,
    )


def evidence_from_schedule_plan(plan: SchedulePlan, metric_names: list[str] | None = None) -> EvidenceReference:
    """Build evidence from a SchedulePlan metrics summary."""

    selected_metrics = _select_metrics(plan.metrics, metric_names)
    content = {
        "plan_id": plan.plan_id,
        "strategy_name": plan.strategy_name,
        "assignment_count": len(plan.assignments),
        "metrics": selected_metrics,
        "violation_count": len(plan.violations),
    }
    return _evidence("schedule_plan", "SchedulePlan", content, plan_id=plan.plan_id, metric_names=metric_names)


def evidence_from_game_summary(summary: dict[str, Any], plan_id: str | None = None) -> EvidenceReference:
    """Build evidence from game scoring summary."""

    keys = ["best_plan_id", "best_strategy", "best_score", "pareto_front_plan_ids", "balanced_plan_count", "decision_reason"]
    content = {key: summary.get(key) for key in keys if key in summary}
    return _evidence("game_score", "GameScoringService", content, plan_id=plan_id)


def evidence_from_metrics(source_name: str, metrics: dict[str, Any], plan_id: str | None = None) -> EvidenceReference:
    """Build evidence from a compact metrics dictionary."""

    content = {"metrics": dict(list(to_jsonable(metrics).items())[:20])}
    return _evidence("system", source_name, content, plan_id=plan_id, metric_names=list(metrics.keys()))


def _select_metrics(metrics: dict[str, Any], metric_names: list[str] | None) -> dict[str, Any]:
    if metric_names:
        return {name: to_jsonable(metrics.get(name)) for name in metric_names if name in metrics}
    return dict(list(to_jsonable(metrics).items())[:20])


def _evidence(
    source_type: str,
    source_name: str,
    content: dict[str, Any],
    reference_id: str | None = None,
    plan_id: str | None = None,
    tool_name: str | None = None,
    metric_names: list[str] | None = None,
) -> EvidenceReference:
    return EvidenceReference(
        evidence_id=str(uuid.uuid4()),
        source_type=source_type,
        source_name=source_name,
        reference_id=reference_id,
        plan_id=plan_id,
        tool_name=tool_name,
        metric_names=metric_names or [],
        content=to_jsonable(content),
        confidence=1.0,
    )
