"""Tests for AgentLLMService."""

from hmars.core.models import SchedulePlan
from hmars.llm.agent_llm_service import AgentLLMService, _sanitize_prompt_variables
from hmars.llm.base_client import BaseLLMClient
from hmars.llm.mock_client import MockLLMClient
from hmars.llm.schemas import LLMRequest, LLMResponse


class FailingClient(BaseLLMClient):
    """Client that always fails."""

    provider = "failing"
    model = "failing-model"

    def _generate(self, request: LLMRequest) -> LLMResponse:
        return LLMResponse(
            request_id=request.request_id,
            provider=self.provider,
            model=self.model,
            content="",
            success=False,
            error="forced failure",
        )


class EmptyThenSuccessClient(BaseLLMClient):
    """Client that returns empty content once and then succeeds."""

    provider = "openai_compatible"
    model = "model-a"

    def __init__(self):
        self.calls = 0

    def _generate(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        if self.calls == 1:
            return LLMResponse(
                request_id=request.request_id,
                provider=self.provider,
                model=self.model,
                content="",
                success=False,
                error="Empty assistant content in chat completion response (attempts=1)",
                metadata={"error_type": "empty_content", "finish_reason": "stop", "attempt_count": 1},
            )
        return LLMResponse(
            request_id=request.request_id,
            provider=self.provider,
            model=self.model,
            content='{"position":"support","reason":"retry ok","confidence":0.8}',
            success=True,
            metadata={"attempt_count": 1},
        )


class LengthTwiceThenSuccessClient(BaseLLMClient):
    """Reasoning-style client that needs the maximum token budget."""

    provider = "openai_compatible"
    model = "reasoning-model"

    def __init__(self):
        self.requests: list[LLMRequest] = []

    def _generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if len(self.requests) < 3:
            return LLMResponse(
                request_id=request.request_id,
                provider=self.provider,
                model=self.model,
                content="",
                success=False,
                error="Empty assistant content in chat completion response (attempts=1)",
                metadata={"error_type": "empty_content", "finish_reason": "length"},
            )
        return LLMResponse(
            request_id=request.request_id,
            provider=self.provider,
            model=self.model,
            content='{"position":"support","reason":"budget recovered","confidence":0.9}',
            success=True,
            metadata={"finish_reason": "stop"},
        )


class InvalidThenRepairedAdvisorClient(BaseLLMClient):
    """Return malformed advisor JSON once, then a valid directive."""

    provider = "openai_compatible"
    model = "repair-model"

    def __init__(self):
        self.requests: list[LLMRequest] = []

    def _generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        content = "not-json" if len(self.requests) == 1 else (
            '{"target_plan_id":"p1","optimization_directives":[{'
            '"agent":"LLMOptimizationAdvisor","target":"game_scoring","parameter":"traffic_safety_weight",'
            '"operation":"increase","value":0.1,"reason":"traffic risk",'
            '"confidence":0.9}]}'
        )
        return LLMResponse(
            request_id=request.request_id,
            provider=self.provider,
            model=self.model,
            content=content,
            success=True,
            metadata={"finish_reason": "stop"},
        )


def _plan() -> SchedulePlan:
    return SchedulePlan(
        plan_id="plan-llm",
        strategy_name="test",
        assignments=[],
        metrics={"game_total_score": 0.8, "rule_violation_count": 0, "rule_compliance_score": 1.0},
    )


def test_agent_llm_service_generates_outputs_and_traces() -> None:
    """AgentLLMService should generate judge/report/rule outputs."""

    service = AgentLLMService()
    decision = service.explain_judge_decision(_plan(), {"best_score": 0.8, "best_plan_id": "plan-llm"})
    report = service.generate_report_summary(_plan(), {"best_score": 0.8}, {"average_compliance_score": 1.0})
    rule = service.explain_rule_compliance({"total_rule_violation_count": 0}, [])

    assert decision["selected_plan_id"] == "plan-llm"
    assert report
    assert rule
    assert len(service.trace_logger.get_records()) == 3


def test_agent_llm_service_fallback_on_failed_client() -> None:
    """LLM failure should fallback instead of crashing."""

    service = AgentLLMService(client=FailingClient())
    decision = service.explain_judge_decision(_plan(), {"best_score": 0.8, "best_plan_id": "plan-llm"})

    assert decision["selected_plan_id"] == "plan-llm"
    assert service.trace_logger.get_records()


def test_agent_llm_service_retries_empty_content_without_mock() -> None:
    """Empty content should retry and keep real API source when retry succeeds."""

    client = EmptyThenSuccessClient()
    service = AgentLLMService(client=client, fallback_to_mock=False, require_real_api=True)
    response = service.run_prompt(
        "dispatcher",
        {"objective": "test", "tool_chain_summary": {"success": True}},
        response_format="json",
        metadata={"agent_name": "DispatcherAgent"},
    )

    assert response.success is True
    assert response.provider == "openai_compatible"
    assert client.calls == 2
    records = service.trace_logger.get_records()
    assert len(records) == 2
    assert records[-1].metadata["retry_count"] == 1
    assert records[-1].metadata["llm_source"] == "real_api"


def test_fast_real_expands_tokens_after_finish_reason_length() -> None:
    client = LengthTwiceThenSuccessClient()
    service = AgentLLMService(
        client=client,
        fallback_to_mock=False,
        require_real_api=True,
        execution_mode="fast_real",
        max_retry=2,
    )

    response = service.run_prompt(
        "dispatcher",
        {"objective": "test", "tool_chain_summary": {"success": True}},
        response_format="json",
        metadata={"agent_name": "DispatcherAgent"},
    )

    assert response.success is True
    assert [request.max_tokens for request in client.requests] == [2048, 3072, 4096]
    assert [request.metadata.get("retry_reason") for request in client.requests] == [None, "token_limit", "token_limit"]
    assert response.metadata["final_result_source"] == "real_api"


def test_explicit_max_tokens_is_not_capped_by_fast_real() -> None:
    client = EmptyThenSuccessClient()
    service = AgentLLMService(client=client, execution_mode="fast_real", max_retry=0)

    service.run_prompt(
        "dispatcher",
        {"objective": "test", "tool_chain_summary": {}},
        response_format="json",
        metadata={"max_tokens": 2500},
    )

    assert service.trace_logger.get_records()[0].prompt_summary["max_tokens"] == 2500


def test_trace_records_stable_prompt_and_context_hashes_without_raw_context() -> None:
    service = AgentLLMService(client=MockLLMClient())
    variables = {
        "objective": "验证调度上下文哈希",
        "tool_chain_summary": {
            "plan_id": "candidate-a",
            "secret_like_value": "not-persisted",
        },
    }

    service.run_prompt(
        "dispatcher",
        variables,
        response_format="json",
        metadata={"agent_name": "DispatcherAgent"},
    )
    service.run_prompt(
        "dispatcher",
        variables,
        response_format="json",
        metadata={"agent_name": "DispatcherAgent"},
    )
    first, second = service.trace_logger.get_records()

    assert len(first.metadata["prompt_hash"]) == 64
    assert len(first.metadata["context_hash"]) == 64
    assert first.metadata["trace_hash_algorithm"] == "sha256"
    assert first.metadata["prompt_hash"] == second.metadata["prompt_hash"]
    assert first.metadata["context_hash"] == second.metadata["context_hash"]
    assert "secret_like_value" not in str(first.model_dump(mode="json"))


def test_invalid_advisor_json_triggers_structured_repair() -> None:
    client = InvalidThenRepairedAdvisorClient()
    service = AgentLLMService(
        client=client,
        fallback_to_mock=False,
        require_real_api=True,
        execution_mode="fast_real",
        max_retry=2,
    )

    response = service.run_prompt(
        "optimization_advisor",
        {
            "user_goal": "test", "target_plan_id": "p1", "quality_gate": {},
            "plan_metrics": {}, "candidate_summary": [], "agent_guidance": [],
        },
        response_format="json",
        metadata={"agent_name": "LLMOptimizationAdvisor"},
    )

    assert response.success is True
    assert len(client.requests) == 2
    assert client.requests[-1].metadata["retry_reason"] == "json_repair"
    assert client.requests[-1].max_tokens == 6144


def test_real_prompt_sanitizer_omits_raw_spatial_payloads() -> None:
    sanitized, metadata = _sanitize_prompt_variables(
        {
            "plan": {
                "plan_id": "p1",
                "assignments": [{"task_id": "t1", "robot_id": "r1", "path": [{"x": 1, "y": 2}]}],
                "map": {"cells": [[0, 1]]},
            },
            "simulation": {"frames": [{"robot_positions": {"r1": [1, 2]}}]},
        },
        "fast_real",
    )

    assert sanitized["plan"]["assignments"][0]["task_id"] == "t1"
    assert sanitized["plan"]["assignments"][0]["path"] == "<omitted:path>"
    assert sanitized["plan"]["map"] == "<omitted:map>"
    assert sanitized["simulation"]["frames"] == "<omitted:frames>"
    assert metadata["context_original_char_count"] > metadata["context_char_count"]
