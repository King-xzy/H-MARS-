"""LangGraph node functions for H-MARS agents."""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig

from hmars.orchestration.graph_state import append_event


def dispatcher_node(state: dict[str, Any], config: RunnableConfig | None = None) -> dict[str, Any]:
    """Run DispatcherAgent node."""

    return _run_agent_node("dispatcher", state, config)


def order_priority_node(state: dict[str, Any], config: RunnableConfig | None = None) -> dict[str, Any]:
    """Run OrderPriorityAgent node."""

    return _run_agent_node("order_priority", state, config)


def robot_resource_node(state: dict[str, Any], config: RunnableConfig | None = None) -> dict[str, Any]:
    """Run RobotResourceAgent node."""

    return _run_agent_node("robot_resource", state, config)


def traffic_safety_node(state: dict[str, Any], config: RunnableConfig | None = None) -> dict[str, Any]:
    """Run TrafficSafetyAgent node."""

    return _run_agent_node("traffic_safety", state, config)


def charging_resource_node(state: dict[str, Any], config: RunnableConfig | None = None) -> dict[str, Any]:
    """Run ChargingResourceAgent node."""

    return _run_agent_node("charging_resource", state, config)


def rule_rag_node(state: dict[str, Any], config: RunnableConfig | None = None) -> dict[str, Any]:
    """Run RuleRAGAgent node."""

    return _run_agent_node("rule_rag", state, config)


def optimization_node(state: dict[str, Any], config: RunnableConfig | None = None) -> dict[str, Any]:
    """Run the bounded optimization coordinator node."""

    return _run_agent_node("optimization", state, config)


def debate_node(state: dict[str, Any], config: RunnableConfig | None = None) -> dict[str, Any]:
    """Run A2A debate before Judge selection."""
    configurable = (config or {}).get("configurable", {})
    coordinator = configurable.get("agents", {})["optimization"]
    return coordinator.run_debate(state)


def judge_node(state: dict[str, Any], config: RunnableConfig | None = None) -> dict[str, Any]:
    """Run JudgeAgent node."""

    return _run_agent_node("judge", state, config)


def report_node(state: dict[str, Any], config: RunnableConfig | None = None) -> dict[str, Any]:
    """Run ReportAgent node."""

    return _run_agent_node("report", state, config)


def error_handler_node(state: dict[str, Any], config: RunnableConfig | None = None) -> dict[str, Any]:
    """Record graph errors and finish gracefully."""

    return append_event(state, "error_handler", "Graph entered error handler.", {"errors": state.get("errors", [])})


def _run_agent_node(agent_key: str, state: dict[str, Any], config: dict[str, Any] | None) -> dict[str, Any]:
    configurable = (config or {}).get("configurable", {})
    agents = configurable.get("agents", {})
    agent = agents[agent_key]
    try:
        return agent.run(state)
    except Exception as exc:
        state.setdefault("errors", []).append(f"{agent_key}: {type(exc).__name__}: {exc}")
        return append_event(state, f"{agent_key}_error", f"{agent_key} failed.", {"error": str(exc)})
