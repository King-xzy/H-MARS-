"""Tests for JudgeAgent."""

from hmars.a2a import A2AMessageBus
from hmars.agents.judge_agent import JudgeAgent
from hmars.core.models import SchedulePlan
from hmars.llm import AgentLLMService


def test_judge_agent_decision_reflects_critical_risk() -> None:
    """JudgeAgent should include critical risk in decision reason."""

    plan = SchedulePlan(
        plan_id="p-judge",
        strategy_name="test",
        assignments=[],
        metrics={"game_total_score": 0.5, "rule_violation_count": 2, "rule_critical_violation_count": 1},
    )
    state = {"best_plan": plan.model_dump(mode="json"), "game_summary": {"best_score": 0.5, "best_plan_id": "p-judge"}, "rule_summary": {}, "a2a_opinions": [], "a2a_messages": [], "graph_events": []}
    updated = JudgeAgent(AgentLLMService(), A2AMessageBus()).run(state)

    assert updated["judge_decision"]["decision"]
    assert updated["judge_decision"]["selected_plan_id"] == "p-judge"
    assert "Critical" in updated["judge_decision"]["reason"]
