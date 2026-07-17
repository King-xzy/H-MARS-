"""Workflow tests for Rule RAG integration."""

from hmars.a2a.opinion_builder import OpinionBuilder
from hmars.core.models import SchedulePlan
from hmars.mcp_tools.tool_chain import ToolChainRunner
from hmars.mcp_tools.tool_registry import create_default_registry
from hmars.orchestration.workflow import _run_a2a_example


def test_rule_rag_full_tool_chain_and_a2a() -> None:
    """Full chain should include rule_rag_tool and produce RuleRAGAgent opinion."""

    registry = create_default_registry("data/sample")
    result = ToolChainRunner(registry).run_full_scheduling_chain("data/sample", deep_evaluation_top_k=2)
    tool_names = [log.tool_name for log in registry.get_call_logs()]
    best_plan = SchedulePlan(**result["best_plan"])
    opinion = OpinionBuilder().build_rule_rag_opinion(best_plan)
    a2a_result = _run_a2a_example(result)

    assert result["success"] is True
    assert result["summary"]["rule_checked_plan_count"] > 0
    assert "rule_rag_tool" in tool_names
    assert opinion.agent_name == "RuleRAGAgent"
    assert a2a_result["opinion_count"] >= 6
