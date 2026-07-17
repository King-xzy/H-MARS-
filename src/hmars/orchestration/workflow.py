"""Command-line workflow entry for H-MARS LangGraph multi-agent orchestration."""

from __future__ import annotations

import logging

from hmars.a2a import A2AMessageBus, OpinionBuilder, save_a2a_messages, save_a2a_opinions
from hmars.core.config import AppConfig
from hmars.core.logging_config import setup_logging
from hmars.core.models import SchedulePlan, Task
from hmars.data.repository import WarehouseRepository
from hmars.llm import AgentLLMService, LLMClientFactory, PromptManager
from hmars.orchestration.graph_runner import HMARSLangGraphRunner
from hmars.rag.serialization import to_jsonable
from hmars.simulation import SimulationService, save_simulation_report, save_simulation_result

LOGGER = logging.getLogger(__name__)


def run_data_loading_workflow(config_path: str = "configs/app_config.yaml") -> dict[str, object]:
    """Run the H-MARS LangGraph multi-agent workflow."""

    config = AppConfig.from_yaml(config_path)
    setup_logging(config.output_dir, config.log_level)
    final_state = HMARSLangGraphRunner(data_dir=config.data_dir).run()
    final_state["simulation_result"] = _run_simulation(config.data_dir, final_state)
    LOGGER.info("LangGraph workflow completed with %s graph events", len(final_state.get("graph_events", [])))
    _print_langgraph_summary(config, final_state)
    return final_state


def _run_simulation(data_dir: str, final_state: dict[str, object]) -> dict[str, object]:
    """Run simulation after LangGraph scheduling."""

    best_plan_data = final_state.get("best_plan")
    if not best_plan_data:
        return {"success": False, "error": "No best_plan available for simulation."}
    warehouse_state = WarehouseRepository(data_dir).load_state()
    plan = SchedulePlan(**best_plan_data)
    result = SimulationService().run(warehouse_state, plan)
    result_path = save_simulation_result(result)
    report_path = save_simulation_report(result.report)
    return {
        "success": True,
        "simulation_id": result.simulation_id,
        "metrics": result.metrics,
        "completed_tasks": result.completed_tasks,
        "failed_tasks": result.failed_tasks,
        "replan_count": len(result.replan_results),
        "event_count": len(result.injected_events),
        "result_path": result_path,
        "report_path": report_path,
    }


def _print_langgraph_summary(config: AppConfig, state: dict[str, object]) -> None:
    metadata = state.get("metadata", {})
    best_plan = state.get("best_plan") or {}
    metrics = best_plan.get("metrics", {}) if isinstance(best_plan, dict) else {}
    judge = state.get("judge_decision", {})
    print("=" * 72)
    print(f"{config.project_name} v{config.version} - H-MARS LangGraph Multi-Agent Workflow")
    print("=" * 72)
    print(f"LLM provider requested: {metadata.get('llm_provider_requested')}")
    print(f"LLM provider actual: {metadata.get('llm_provider_actual')}")
    print(f"LLM model: {metadata.get('llm_model')}")
    print(f"mock_fallback: {metadata.get('mock_fallback')}")
    agent_sources = metadata.get("agent_llm_sources", state.get("agent_llm_sources", {}))
    print("Agent LLM Sources:")
    for agent_name in [
        "DispatcherAgent",
        "OrderPriorityAgent",
        "RobotResourceAgent",
        "TrafficSafetyAgent",
        "ChargingResourceAgent",
        "RuleRAGAgent",
        "JudgeAgent",
        "ReportAgent",
    ]:
        print(f"- {agent_name}: {agent_sources.get(agent_name)}")
    print(f"All agents using real_api: {metadata.get('all_agents_using_real_api')}")
    print(f"Mock fallback agents: {metadata.get('mock_fallback_agents', [])}")
    print(f"Real API failed agents: {metadata.get('real_api_failed_agents', [])}")
    if metadata.get("llm_last_error"):
        print(f"LLM last error: {metadata.get('llm_last_error')}")
    print(f"Judge decision source: {metadata.get('judge_decision_source')}")
    print(f"Report summary source: {metadata.get('report_summary_source')}")
    print(f"Graph node count: {metadata.get('graph_node_count')}")
    print(f"Executed graph events: {len(state.get('graph_events', []))}")
    print(f"MCP tool count: {metadata.get('tool_count')}")
    print("-" * 72)
    print(f"Best plan id: {best_plan.get('plan_id')}")
    print(f"Best strategy: {best_plan.get('strategy_name')}")
    print(f"Best score: {metrics.get('game_total_score')}")
    print(f"Rule compliance score: {metrics.get('rule_compliance_score')}")
    print(f"Traffic safety score: {metrics.get('game_traffic_safety_score')}")
    print(f"Energy safety score: {metrics.get('game_energy_safety_score')}")
    print(f"A2A opinion count: {len(state.get('a2a_opinions', []))}")
    print(f"A2A message count: {len(state.get('a2a_messages', []))}")
    print(f"Judge decision: {judge.get('decision') if isinstance(judge, dict) else None}")
    print(f"Judge reason: {judge.get('reason') if isinstance(judge, dict) else None}")
    print("-" * 72)
    print(f"Report path: {metadata.get('report_path')}")
    print(f"Graph trace path: {metadata.get('graph_trace_path')}")
    print(f"A2A messages path: {metadata.get('a2a_messages_path')}")
    print(f"LLM trace path: {metadata.get('llm_trace_path')}")
    print("-" * 72)
    simulation = state.get("simulation_result", {})
    if simulation:
        metrics = simulation.get("metrics", {})
        print("Simulation started: True")
        print(f"simulation_id: {simulation.get('simulation_id')}")
        print(f"total_time_steps: {metrics.get('total_time_steps')}")
        print(f"completed_task_count: {metrics.get('completed_task_count')}")
        print(f"failed_task_count: {metrics.get('failed_task_count')}")
        print(f"completion_rate: {metrics.get('completion_rate')}")
        print(f"total_replan_count: {metrics.get('total_replan_count')}")
        print(f"successful_replan_count: {metrics.get('successful_replan_count')}")
        print(f"event_count: {metrics.get('event_count')}")
        print(f"simulation result path: {simulation.get('result_path')}")
        print(f"simulation report path: {simulation.get('report_path')}")
    print("-" * 72)
    print("FastAPI backend available with: uvicorn hmars.api.app:app --reload")
    print("Next module: Streamlit monitoring dashboard.")


def _run_a2a_example(chain_result: dict[str, object]) -> dict[str, object]:
    """Compatibility helper from module 9/10: build A2A evidence from a tool-chain result."""

    best_plan_data = chain_result.get("best_plan")
    if not best_plan_data:
        return {"success": False, "reason": "No best plan available for A2A example."}
    best_plan = SchedulePlan(**best_plan_data)
    tasks = [Task(**item) for item in chain_result.get("tasks", [])]
    game_summary = dict(chain_result.get("game_scoring_summary", {}))
    builder = OpinionBuilder()
    opinions = [
        builder.build_order_priority_opinion(best_plan, tasks),
        builder.build_traffic_safety_opinion(best_plan),
        builder.build_charging_resource_opinion(best_plan),
        builder.build_robot_resource_opinion(best_plan),
        builder.build_rule_rag_opinion(best_plan),
        builder.build_judge_decision_opinion(best_plan, game_summary),
    ]
    messages = builder.opinions_to_messages(opinions, to_agent="JudgeAgent")
    bus = A2AMessageBus()
    for message in messages:
        bus.publish(message)
    return {
        "success": True,
        "opinion_count": len(opinions),
        "message_count": len(bus.get_messages()),
        "opinions": to_jsonable(opinions),
        "messages": to_jsonable(bus.get_messages()),
        "bus_summary": bus.summarize(),
        "messages_path": save_a2a_messages(bus.get_messages()),
        "opinions_path": save_a2a_opinions(opinions),
    }


def _run_llm_explanation(chain_result: dict[str, object], a2a_result: dict[str, object]) -> dict[str, object]:
    """Compatibility helper from module 11: generate Judge and Report explanations."""

    best_plan_data = chain_result.get("best_plan")
    if not best_plan_data:
        return {"success": False, "reason": "No best plan available for LLM explanation."}
    best_plan = SchedulePlan(**best_plan_data)
    client = LLMClientFactory.create()
    service = AgentLLMService(client=client, prompt_manager=PromptManager.create_default())
    judge_decision = service.explain_judge_decision(
        best_plan,
        dict(chain_result.get("game_scoring_summary", {})),
        a2a_result.get("opinions", []),
        dict(chain_result.get("rule_rag_summary", {})),
    )
    report_summary = service.generate_report_summary(
        best_plan,
        dict(chain_result.get("game_scoring_summary", {})),
        dict(chain_result.get("rule_rag_summary", {})),
        a2a_result.get("bus_summary", {}),
    )
    return {
        "success": True,
        "provider": service.client.provider,
        "model": service.client.model,
        "judge_decision": judge_decision,
        "report_summary": report_summary,
        "trace_path": service.trace_logger.save(),
        "trace_count": len(service.trace_logger.get_records()),
    }


if __name__ == "__main__":
    run_data_loading_workflow()
