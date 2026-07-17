"""Tests for MCP tool chain plus A2A opinion workflow."""

from __future__ import annotations

from pathlib import Path

from hmars.a2a import A2AMessageBus, OpinionBuilder, save_a2a_messages, save_a2a_opinions
from hmars.core.models import SchedulePlan, Task
from hmars.mcp_tools.tool_chain import ToolChainRunner
from hmars.mcp_tools.tool_registry import create_default_registry


def test_a2a_workflow_from_tool_chain(tmp_path) -> None:
    """ToolChainRunner result should feed OpinionBuilder and message persistence."""

    result = ToolChainRunner(create_default_registry("data/sample")).run_full_scheduling_chain("data/sample", deep_evaluation_top_k=2)
    best_plan = SchedulePlan(**result["best_plan"])
    tasks = [Task(**item) for item in result["tasks"]]
    builder = OpinionBuilder()
    opinions = [
        builder.build_order_priority_opinion(best_plan, tasks),
        builder.build_traffic_safety_opinion(best_plan),
        builder.build_charging_resource_opinion(best_plan),
        builder.build_robot_resource_opinion(best_plan),
        builder.build_judge_decision_opinion(best_plan, result["game_scoring_summary"]),
    ]
    messages = builder.opinions_to_messages(opinions, thread_id="workflow-thread")
    bus = A2AMessageBus()
    for message in messages:
        assert bus.publish(message).valid

    message_path = save_a2a_messages(bus.get_messages(), str(tmp_path))
    opinion_path = save_a2a_opinions(opinions, str(tmp_path))

    assert result["success"] is True
    assert bus.summarize()["message_count"] == len(messages)
    assert Path(message_path).exists()
    assert Path(opinion_path).exists()
