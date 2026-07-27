"""End-to-end checks for all-agent LLM analysis in LangGraph."""

from __future__ import annotations

from hmars.orchestration.graph_runner import HMARSLangGraphRunner


def test_langgraph_final_state_contains_all_agent_llm_analysis():
    final_state = HMARSLangGraphRunner(
        use_real_llm_if_available=False,
        llm_execution_mode="mock",
    ).run()
    expected_fields = [
        "dispatcher_llm_analysis",
        "order_priority_llm_analysis",
        "robot_resource_llm_analysis",
        "traffic_safety_llm_analysis",
        "charging_resource_llm_analysis",
        "rule_rag_llm_analysis",
        "judge_llm_analysis",
        "report_llm_analysis",
    ]
    for field in expected_fields:
        assert final_state.get(field), field
    assert len(final_state.get("a2a_opinions", [])) >= 6
    assert len(final_state.get("agent_llm_sources", {})) == 8
    judge_raw = final_state["judge_llm_analysis"].get("raw", {})
    assert isinstance(judge_raw, dict)
    assert final_state["metadata"]["agent_llm_sources"]
