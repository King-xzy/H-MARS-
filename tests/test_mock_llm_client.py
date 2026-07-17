"""Tests for deterministic MockLLMClient."""

from hmars.llm.mock_client import MockLLMClient
from hmars.llm.schemas import LLMMessage
from hmars.llm.structured_output import parse_json_response


def test_mock_llm_generate_text_and_agent_outputs() -> None:
    """Mock client should generate stable text, JSON, and markdown."""

    client = MockLLMClient()
    text = client.generate_text([LLMMessage(role="user", content="hello")])
    judge = client.generate_json(
        [LLMMessage(role="user", content="judge")],
        metadata={"agent_name": "JudgeAgent", "best_plan_id": "plan-1", "best_score": 0.7},
    )
    report = client.generate_text(
        [LLMMessage(role="user", content="report")],
        metadata={"agent_name": "ReportAgent", "best_plan_id": "plan-1"},
    )

    assert text.success is True
    assert judge.success is True
    assert parse_json_response(judge.content).success is True
    assert "decision" in parse_json_response(judge.content).data
    assert "调度报告摘要" in report.content
