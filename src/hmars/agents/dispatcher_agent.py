"""DispatcherAgent for orchestrating MCP tool-chain execution."""

from __future__ import annotations

from typing import Any

from hmars.agents.base_agent import BaseAgent
from hmars.agents.candidate_evaluation import apply_candidate_metadata, candidate_prompt_contract, enrich_candidate_analysis, evaluate_candidate_plans
from hmars.a2a import A2AAgentOpinion
from hmars.core.enums import AgentRole
from hmars.llm import AgentLLMService
from hmars.mcp_tools.tool_chain import ToolChainRunner
from hmars.mcp_tools.tool_registry import ToolRegistry
from hmars.orchestration.experiment_treatment import normalize_experiment_treatment
from hmars.orchestration.graph_state import append_event
from hmars.rag.serialization import to_jsonable


class DispatcherAgent(BaseAgent):
    """Run MCP ToolChainRunner and populate graph state."""

    def __init__(self, llm_service: AgentLLMService, tool_registry: ToolRegistry, tool_chain_runner: ToolChainRunner, message_bus=None):
        """Create DispatcherAgent."""

        super().__init__("DispatcherAgent", AgentRole.DISPATCHER, llm_service, message_bus)
        self.tool_registry = tool_registry
        self.tool_chain_runner = tool_chain_runner

    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        """Run the full scheduling tool chain via ToolChainRunner."""

        treatment = normalize_experiment_treatment(
            state.get("metadata", {}).get("experiment_treatment")
            if isinstance(state.get("metadata"), dict)
            else None
        )
        run_kwargs: dict[str, Any] = {
            "data_dir": state.get("data_dir", "data/sample"),
            "deep_evaluation_top_k": 5,
        }
        if treatment is not None:
            run_kwargs["optimization_profile"] = treatment.to_profile()
        result = self.tool_chain_runner.run_full_scheduling_chain(**run_kwargs)
        state.setdefault("tool_outputs", {})["tool_chain"] = to_jsonable(result)
        state["tool_logs"] = to_jsonable(self.tool_registry.get_call_logs())
        state["metadata"]["tool_count"] = len(self.tool_registry.list_tools())
        if not result.get("success"):
            state.setdefault("errors", []).append(f"Dispatcher tool chain failed: {result.get('failed_tool_name')}")
            response = self.call_llm(
                "dispatcher",
                {
                    "objective": state.get("user_goal", ""),
                    "tool_chain_summary": to_jsonable({"success": False, "failed_tool_name": result.get("failed_tool_name")}),
                },
                response_format="json",
            )
            analysis = self.build_llm_analysis(response, "Dispatcher tool chain failed and requires manual inspection.")
            self.record_llm_analysis(state, "dispatcher_llm_analysis", analysis)
            return append_event(state, "dispatcher", "Tool chain failed.", {"failed_tool_name": result.get("failed_tool_name")})
        summary = result.get("summary", {})
        best_plan = result.get("best_plan")
        scored_plans = result.get("scored_plans", [])
        state["best_plan"] = best_plan
        state["algorithmic_best_plan"] = to_jsonable(best_plan)
        state["tasks"] = result.get("tasks", [])
        state["candidate_plans"] = scored_plans
        candidate_evaluations = evaluate_candidate_plans(scored_plans, "dispatch")
        state["game_summary"] = result.get("game_scoring_summary", {})
        state["rule_summary"] = result.get("rule_rag_summary", {})
        state["state_summary"] = summary
        state["metadata"].update(
            {
                "best_plan_id": summary.get("best_plan_id"),
                "best_strategy": summary.get("best_strategy"),
                "best_score": summary.get("best_score"),
                "rule_rag_result_path": result.get("rule_rag_result_path"),
                "tool_log_path": result.get("tool_log_path"),
            }
        )
        if (
            treatment is not None
            and treatment.strict_role_ablation
            and AgentRole.DISPATCHER.value not in treatment.enabled_agent_roles
        ):
            state["metadata"].setdefault("observed_role_ablation", {})[
                AgentRole.DISPATCHER.value
            ] = "algorithm_stage_executed_agent_llm_skipped"
            state.setdefault("agent_llm_sources", {})["DispatcherAgent"] = (
                "disabled_by_experiment_treatment"
            )
            return append_event(
                state,
                "dispatcher",
                "Dispatcher algorithm stage completed; Agent/LLM decision role was disabled by experiment treatment.",
                summary,
            )
        response = self.call_llm(
            "dispatcher",
            {
                "objective": state.get("user_goal", ""),
                "tool_chain_summary": to_jsonable(
                    {
                        "warehouse_summary": summary,
                        "tool_chain_status": "success",
                        "available_tools": [tool.name for tool in self.tool_registry.list_tools()],
                        "run_metadata": state.get("metadata", {}),
                        **candidate_prompt_contract(candidate_evaluations),
                    }
                ),
            },
            response_format="json",
        )
        analysis = self.build_llm_analysis(response, f"Dispatcher completed MCP tool chain and selected {summary.get('best_plan_id')}.")
        analysis = enrich_candidate_analysis(analysis, candidate_evaluations, self.agent_name, "dispatch")
        self.record_llm_analysis(state, "dispatcher_llm_analysis", analysis)
        opinion = A2AAgentOpinion(
            opinion_id=f"dispatcher_{state.get('run_id')}",
            agent_name="DispatcherAgent",
            role=AgentRole.DISPATCHER,
            plan_id=summary.get("best_plan_id"),
            position="report",
            objective="dispatch_orchestration",
            reason=f"Dispatcher completed MCP tool chain with {len(result.get('steps', []))} steps and selected {summary.get('best_plan_id')}.",
            recommendation="continue_multi_agent_review",
            confidence=0.88,
            strengths=["MCP tool chain completed"],
            risks=[],
            metadata={"tool_chain_summary": summary},
        )
        opinion = self.apply_llm_to_opinion(opinion, analysis)
        opinion = apply_candidate_metadata(opinion, analysis)
        message = self.publish_opinion(opinion, to_agent="JudgeAgent")
        state.setdefault("a2a_opinions", []).append(to_jsonable(opinion))
        state.setdefault("a2a_messages", []).append(to_jsonable(message))
        return append_event(state, "dispatcher", "Dispatcher completed MCP tool chain.", summary)
