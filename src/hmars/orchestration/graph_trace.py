"""LangGraph trace serialization for H-MARS."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hmars.core.output_paths import resolve_output_path
from hmars.rag.serialization import to_jsonable
from hmars.utils.time_utils import utc_now_str


def summarize_graph_trace(state: dict[str, Any]) -> dict[str, Any]:
    """Summarize graph execution for trace headers and workflow output."""

    best_plan = state.get("best_plan") or {}
    return {
        "run_id": state.get("run_id"),
        "node_sequence": [event.get("event_type") for event in state.get("graph_events", [])],
        "event_count": len(state.get("graph_events", [])),
        "errors": state.get("errors", []),
        "warnings": state.get("warnings", []),
        "best_plan_id": best_plan.get("plan_id"),
        "judge_decision": state.get("judge_decision", {}),
    }


def save_graph_trace(state: dict[str, Any], output_dir: str = "outputs/agent_traces") -> str:
    """Save graph trace without secrets and return file path."""

    target_dir = resolve_output_path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    timestamp = utc_now_str().replace(":", "").replace("-", "").replace(".", "")
    output_path = target_dir / f"langgraph_trace_{timestamp}.json"
    best_plan = state.get("best_plan") if isinstance(state.get("best_plan"), dict) else {}
    plan_id = best_plan.get("plan_id") if isinstance(best_plan, dict) else None
    plan_version = (
        f"optimization_round_{best_plan.get('metrics', {}).get('optimization_round')}"
        if isinstance(best_plan.get("metrics"), dict)
        and best_plan.get("metrics", {}).get("optimization_round") is not None
        else "candidate_v0"
        if plan_id
        else None
    )
    payload = {
        "run_id": state.get("run_id"),
        "plan_id": plan_id,
        "plan_version": plan_version,
        "summary": summarize_graph_trace(state),
        "graph_events": state.get("graph_events", []),
        "errors": state.get("errors", []),
        "warnings": state.get("warnings", []),
        "best_plan": state.get("best_plan"),
        "judge_decision": state.get("judge_decision", {}),
        "metadata": {key: value for key, value in state.get("metadata", {}).items() if "key" not in key.lower()},
    }
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(to_jsonable(payload), file, ensure_ascii=False, indent=2)
    return str(output_path)
