"""Tests for ReportAgent."""

from pathlib import Path

from hmars.a2a import A2AMessageBus
from hmars.agents.report_agent import ReportAgent
from hmars.core.models import SchedulePlan
from hmars.llm import AgentLLMService
from hmars.llm.schemas import LLMResponse


def test_report_agent_generates_and_saves_report(tmp_path) -> None:
    """ReportAgent should generate markdown and save it."""

    plan = SchedulePlan(plan_id="p-report", strategy_name="test", assignments=[], metrics={"game_total_score": 0.8})
    state = {"best_plan": plan.model_dump(mode="json"), "game_summary": {"best_score": 0.8}, "rule_summary": {}, "a2a_opinions": [], "a2a_messages": [], "metadata": {}, "graph_events": []}
    updated = ReportAgent(AgentLLMService(), A2AMessageBus(), output_dir=str(tmp_path)).run(state)

    assert updated["report_markdown"]
    assert Path(updated["metadata"]["report_path"]).exists()


def test_report_agent_deterministic_fallback_on_llm_failure(tmp_path) -> None:
    """ReportAgent should write a readable fallback report when LLM fails."""

    class FailingLLMService(AgentLLMService):
        def run_prompt(self, *args, **kwargs):  # noqa: ANN002, ANN003
            return LLMResponse(
                request_id="r1",
                provider="openai_compatible",
                model="deepseek-v4-pro",
                content="",
                success=False,
                error="ConnectionError: WinError 10013",
            )

    plan = SchedulePlan(
        plan_id="p-fallback",
        strategy_name="game_balanced",
        assignments=[],
        metrics={
            "game_total_score": 0.7,
            "traffic_conflict_count": 16,
            "energy_low_battery_robot_count": 2,
            "rule_violation_count": 3,
        },
    )
    state = {
        "best_plan": plan.model_dump(mode="json"),
        "game_summary": {"best_score": 0.7},
        "rule_summary": {},
        "a2a_opinions": [],
        "a2a_messages": [],
        "agent_llm_sources": {"ReportAgent": "real_api_failed"},
        "judge_decision": {"decision": "manual_review", "reason": "risk"},
        "metadata": {},
        "graph_events": [],
    }
    updated = ReportAgent(FailingLLMService(), A2AMessageBus(), output_dir=str(tmp_path)).run(state)
    assert "deterministic fallback" in updated["report_markdown"]
    assert "交通风险" in updated["report_markdown"]
    assert "ConnectionError: WinError 10013" in updated["report_markdown"]
