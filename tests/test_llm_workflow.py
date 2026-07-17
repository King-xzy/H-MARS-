"""Workflow-level tests for LLM layer integration."""

from pathlib import Path

from hmars.a2a.opinion_builder import OpinionBuilder
from hmars.core.models import SchedulePlan
from hmars.llm.agent_llm_service import AgentLLMService
from hmars.mcp_tools.tool_chain import ToolChainRunner
from hmars.mcp_tools.tool_registry import create_default_registry
from hmars.orchestration.workflow import _run_a2a_example, _run_llm_explanation


def test_llm_workflow_from_tool_chain(tmp_path) -> None:
    """ToolChainRunner output should feed A2A and LLM explanation layers."""

    chain_result = ToolChainRunner(create_default_registry("data/sample")).run_full_scheduling_chain("data/sample", deep_evaluation_top_k=2)
    best_plan = SchedulePlan(**chain_result["best_plan"])
    rule_opinion = OpinionBuilder().build_rule_rag_opinion(best_plan)
    a2a_result = _run_a2a_example(chain_result)
    llm_result = _run_llm_explanation(chain_result, a2a_result)
    service = AgentLLMService()
    decision = service.explain_judge_decision(best_plan, chain_result["game_scoring_summary"])
    trace_path = service.trace_logger.save(str(tmp_path))

    assert chain_result["success"] is True
    assert rule_opinion.agent_name == "RuleRAGAgent"
    assert llm_result["success"] is True
    assert llm_result["judge_decision"]["selected_plan_id"] == best_plan.plan_id
    assert decision["selected_plan_id"] == best_plan.plan_id
    assert Path(trace_path).exists()
