"""Build the H-MARS LangGraph multi-agent workflow."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from hmars.orchestration.graph_nodes import (
    charging_resource_node,
    debate_node,
    dispatcher_node,
    error_handler_node,
    judge_node,
    order_priority_node,
    optimization_node,
    report_node,
    robot_resource_node,
    rule_rag_node,
    traffic_safety_node,
)


def route_after_dispatcher(state: dict[str, Any]) -> str:
    """Fail closed when the deterministic scheduling chain did not produce a plan.

    Agent nodes after Dispatcher all require a real candidate plan.  Routing a
    failed tool chain into those nodes replaces the original tool error with a
    secondary model-validation error, which makes both runtime recovery and
    research provenance misleading.
    """

    tool_outputs = state.get("tool_outputs", {})
    tool_chain = (
        tool_outputs.get("tool_chain", {})
        if isinstance(tool_outputs, dict)
        else {}
    )
    chain_failed = (
        isinstance(tool_chain, dict) and tool_chain.get("success") is False
    )
    if chain_failed or state.get("errors") or not state.get("best_plan"):
        return "error"
    return "continue"


def build_hmars_graph(agents: dict[str, Any] | None = None) -> StateGraph:
    """Build the H-MARS multi-agent StateGraph."""

    graph = StateGraph(dict)
    if agents:
        graph.add_node("dispatcher", lambda state: agents["dispatcher"].run(state))
        graph.add_node("order_priority", lambda state: agents["order_priority"].run(state))
        graph.add_node("robot_resource", lambda state: agents["robot_resource"].run(state))
        graph.add_node("traffic_safety", lambda state: agents["traffic_safety"].run(state))
        graph.add_node("charging_resource", lambda state: agents["charging_resource"].run(state))
        graph.add_node("rule_rag", lambda state: agents["rule_rag"].run(state))
        graph.add_node("optimization", lambda state: agents["optimization"].run(state))
        graph.add_node("debate", lambda state: agents["optimization"].run_debate(state))
        graph.add_node("judge", lambda state: agents["judge"].run(state))
        graph.add_node("report", lambda state: agents["report"].run(state))
    else:
        graph.add_node("dispatcher", lambda state: dispatcher_node(state))
        graph.add_node("order_priority", lambda state: order_priority_node(state))
        graph.add_node("robot_resource", lambda state: robot_resource_node(state))
        graph.add_node("traffic_safety", lambda state: traffic_safety_node(state))
        graph.add_node("charging_resource", lambda state: charging_resource_node(state))
        graph.add_node("rule_rag", lambda state: rule_rag_node(state))
        graph.add_node("optimization", lambda state: optimization_node(state))
        graph.add_node("debate", lambda state: debate_node(state))
        graph.add_node("judge", lambda state: judge_node(state))
        graph.add_node("report", lambda state: report_node(state))
    graph.add_node("error_handler", lambda state: error_handler_node(state))
    graph.add_edge(START, "dispatcher")
    graph.add_conditional_edges(
        "dispatcher",
        route_after_dispatcher,
        {"continue": "order_priority", "error": "error_handler"},
    )
    graph.add_edge("order_priority", "robot_resource")
    graph.add_edge("robot_resource", "traffic_safety")
    graph.add_edge("traffic_safety", "charging_resource")
    graph.add_edge("charging_resource", "rule_rag")
    graph.add_edge("rule_rag", "debate")
    graph.add_edge("debate", "judge")
    graph.add_edge("judge", "optimization")
    graph.add_edge("optimization", "report")
    graph.add_edge("report", END)
    graph.add_edge("error_handler", END)
    return graph


def compile_hmars_graph(agents: dict[str, Any] | None = None):
    """Compile the H-MARS LangGraph workflow."""

    return build_hmars_graph(agents).compile()
