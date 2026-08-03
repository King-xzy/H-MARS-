"""Serializable state helpers for the H-MARS LangGraph workflow."""

from __future__ import annotations

import uuid
from typing import Any, TypedDict

from hmars.rag.serialization import to_jsonable
from hmars.utils.time_utils import utc_now_str


class HMARSGraphState(TypedDict, total=False):
    """JSON-serializable LangGraph state for H-MARS multi-agent scheduling."""

    run_id: str
    user_goal: str
    data_dir: str
    current_step: str
    state_summary: dict[str, Any]
    warehouse_state: dict[str, Any] | None
    tasks: list[dict[str, Any]]
    waves: list[dict[str, Any]]
    candidate_plans: list[dict[str, Any]]
    deep_evaluated_plans: list[dict[str, Any]]
    best_plan: dict[str, Any] | None
    game_summary: dict[str, Any]
    rule_summary: dict[str, Any]
    traffic_summary: dict[str, Any]
    charging_summary: dict[str, Any]
    a2a_messages: list[dict[str, Any]]
    a2a_opinions: list[dict[str, Any]]
    a2a_debate: dict[str, Any]
    judge_decision: dict[str, Any]
    report_markdown: str | None
    initial_best_plan: dict[str, Any] | None
    initial_candidate_plan_ids: list[str]
    initial_candidate_plans: list[dict[str, Any]]
    judge_selected_candidate_id: str | None
    adopted_optimized_plan_id: str | None
    final_selected_plan_id: str | None
    final_executed_plan_id: str | None
    algorithmic_best_plan: dict[str, Any] | None
    agent_contribution_report: dict[str, Any]
    plan_quality_gate: dict[str, Any]
    initial_plan_quality_gate: dict[str, Any]
    optimization_trace: dict[str, Any]
    llm_optimization_advice: dict[str, Any]
    llm_score_adjustments: list[dict[str, Any]]
    simulation_feedback: dict[str, Any]
    final_plan_explanation: dict[str, Any]
    dispatcher_llm_analysis: dict[str, Any]
    order_priority_llm_analysis: dict[str, Any]
    robot_resource_llm_analysis: dict[str, Any]
    traffic_safety_llm_analysis: dict[str, Any]
    charging_resource_llm_analysis: dict[str, Any]
    rule_rag_llm_analysis: dict[str, Any]
    judge_llm_analysis: dict[str, Any]
    report_llm_analysis: dict[str, Any]
    agent_llm_sources: dict[str, str]
    tool_outputs: dict[str, Any]
    tool_logs: list[dict[str, Any]]
    llm_traces: list[dict[str, Any]]
    graph_events: list[dict[str, Any]]
    errors: list[str]
    warnings: list[str]
    metadata: dict[str, Any]


def create_initial_state(
    data_dir: str,
    user_goal: str,
    run_id: str | None = None,
) -> HMARSGraphState:
    """Create a JSON-serializable initial graph state."""

    return HMARSGraphState(
        run_id=str(run_id or uuid.uuid4()),
        user_goal=user_goal,
        data_dir=data_dir,
        current_step="initialized",
        state_summary={},
        warehouse_state=None,
        tasks=[],
        waves=[],
        candidate_plans=[],
        deep_evaluated_plans=[],
        best_plan=None,
        game_summary={},
        rule_summary={},
        traffic_summary={},
        charging_summary={},
        a2a_messages=[],
        a2a_opinions=[],
        a2a_debate={},
        judge_decision={},
        report_markdown=None,
        initial_best_plan=None,
        initial_candidate_plan_ids=[],
        initial_candidate_plans=[],
        judge_selected_candidate_id=None,
        adopted_optimized_plan_id=None,
        final_selected_plan_id=None,
        final_executed_plan_id=None,
        algorithmic_best_plan=None,
        agent_contribution_report={},
        plan_quality_gate={},
        initial_plan_quality_gate={},
        optimization_trace={},
        llm_optimization_advice={},
        llm_score_adjustments=[],
        simulation_feedback={},
        final_plan_explanation={},
        dispatcher_llm_analysis={},
        order_priority_llm_analysis={},
        robot_resource_llm_analysis={},
        traffic_safety_llm_analysis={},
        charging_resource_llm_analysis={},
        rule_rag_llm_analysis={},
        judge_llm_analysis={},
        report_llm_analysis={},
        agent_llm_sources={},
        tool_outputs={},
        tool_logs=[],
        llm_traces=[],
        graph_events=[],
        errors=[],
        warnings=[],
        metadata={},
    )


def append_event(state: dict[str, Any], event_type: str, message: str, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    """Append a serializable graph event and return state."""

    state.setdefault("graph_events", []).append(
        {
            "event_id": str(uuid.uuid4()),
            "event_type": event_type,
            "message": message,
            "metadata": to_jsonable(metadata or {}),
            "timestamp": utc_now_str(),
        }
    )
    state["current_step"] = event_type
    return state


def summarize_graph_state(state: dict[str, Any]) -> dict[str, Any]:
    """Return a compact summary of graph state."""

    best_plan = state.get("best_plan") or {}
    return {
        "run_id": state.get("run_id"),
        "current_step": state.get("current_step"),
        "best_plan_id": best_plan.get("plan_id"),
        "best_strategy": best_plan.get("strategy_name"),
        "a2a_opinion_count": len(state.get("a2a_opinions", [])),
        "a2a_message_count": len(state.get("a2a_messages", [])),
        "graph_event_count": len(state.get("graph_events", [])),
        "error_count": len(state.get("errors", [])),
        "warning_count": len(state.get("warnings", [])),
        "judge_decision": state.get("judge_decision", {}).get("decision"),
        "has_report": bool(state.get("report_markdown")),
    }
