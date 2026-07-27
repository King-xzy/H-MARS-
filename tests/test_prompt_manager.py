"""Tests for PromptManager."""

import pytest

from hmars.llm.prompt_manager import PromptManager
from hmars.llm.prompt_template import PromptRenderError, PromptTemplate


def test_prompt_manager_default_and_render() -> None:
    """Default manager should register all prompts and render judge."""

    manager = PromptManager.create_default()
    prompts = manager.list_prompts()
    messages = manager.render(
        "judge",
        {
            "best_plan": "plan",
            "game_summary": "score",
            "rule_summary": "rules",
            "candidate_plans": [{"plan_id": "plan"}],
            "agent_votes": [],
            "debate_arguments": [],
            "optimization_history": [],
        },
    )

    assert "judge" in prompts
    assert "report" in prompts
    assert len(messages) == 2
    with pytest.raises(ValueError):
        manager.render("judge", {"best_plan": "plan"})


def test_order_priority_prompt_escapes_json_example() -> None:
    """OrderPriorityAgent prompt should render literal JSON example braces."""

    manager = PromptManager.create_default()
    messages = manager.render("order_priority", {"order_evidence": "urgent=2", "plan_metrics": "plan=p1"})
    user_message = messages[1].content

    assert '"agent_name": "OrderPriorityAgent"' in user_message
    assert "{order_evidence}" not in user_message
    assert "urgent=2" in user_message


def test_prompt_render_error_explains_unescaped_json_braces() -> None:
    template = PromptTemplate(
        name="broken",
        description="broken template",
        system_prompt="system",
        user_template='{"agent_name": "BrokenAgent", "reason": "{reason}"}',
        required_variables=["reason"],
    )

    with pytest.raises(PromptRenderError, match="JSON 示例大括号未转义"):
        template.render({"reason": "x"})
