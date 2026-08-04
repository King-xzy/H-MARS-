"""Safe regression coverage for real-style versus Mock optimization advice."""

from __future__ import annotations

import json

from hmars.llm import AgentLLMService, MockLLMClient
from hmars.llm.agent_llm_service import _structured_schema_error
from hmars.llm.base_client import BaseLLMClient
from hmars.llm.schemas import LLMRequest, LLMResponse
from hmars.orchestration.llm_optimization_advisor import (
    LLMOptimizationAdvisor,
    _normalize_advice,
)
from hmars.orchestration.optimization_loop import _optimization_profile


class DirectiveLLMClient(BaseLLMClient):
    """Local stand-in for a successful OpenAI-compatible structured response."""

    provider = "openai_compatible"
    model = "directive-test-model"

    def _generate(self, request: LLMRequest) -> LLMResponse:
        content = json.dumps(
            {
                "advisor_source": "real_api",
                "target_plan_id": "global_game_balanced",
                "quality_problem": "deadline_risk_high",
                "optimization_goal": "rebalance global robot queues",
                "optimization_directives": [
                    {
                        "agent": "LLMOptimizationAdvisor",
                        "target": "mrta",
                        "parameter": "global_load_penalty",
                        "operation": "increase",
                        "value": 0.02,
                        "reason": "One robot has a substantially longer cross-wave queue.",
                        "evidence": {"maximum_robot_queue": 10},
                        "confidence": 0.91,
                        "expected_effect": "Reduce maximum queue length and makespan.",
                    }
                ],
                "directives": [],
                "score_adjustments": [],
                "constraints": [{"type": "preserve_hard_feasibility", "enabled": True}],
                "explanation": "Apply one bounded MRTA patch and revalidate the full chain.",
            }
        )
        return LLMResponse(
            request_id=request.request_id,
            provider=self.provider,
            model=self.model,
            content=content,
            success=True,
        )


def _plan() -> dict:
    return {
        "plan_id": "global_game_balanced",
        "strategy_name": "game_balanced",
        "assignments": [],
        "total_score": 0.70,
        "metrics": {
            "canonical_score": 0.70,
            "deadline_satisfaction_score": 0.10,
            "load_balance_score": 0.70,
        },
    }


def test_real_style_advice_produces_executable_patch_while_mock_remains_analysis_only() -> None:
    gate = {"quality_level": "acceptable", "observed_metrics": {}}
    real_advice = LLMOptimizationAdvisor(
        AgentLLMService(client=DirectiveLLMClient(), fallback_to_mock=False)
    ).advise("improve", _plan(), gate, [_plan()], [])
    mock_advice = LLMOptimizationAdvisor(
        AgentLLMService(client=MockLLMClient())
    ).advise("improve", _plan(), gate, [_plan()], [])

    profile = _optimization_profile(
        real_advice,
        gate,
        1,
        4,
        "real-style-test",
        candidate_plans=[_plan()],
        current_plan=_plan(),
    )

    assert real_advice["advisor_source"] == "real_api"
    assert real_advice["real_api_success"] is True
    assert real_advice["optimization_directives"]
    assert profile["global_load_penalty"] == 0.035
    assert mock_advice["advisor_source"] == "mock_fallback"
    assert mock_advice["optimization_directives"] == []
    assert mock_advice["target_plan_id"] == "global_game_balanced"
    assert mock_advice["llm_success"] is True
    assert mock_advice["real_api_success"] is False
    assert mock_advice["llm_error"] is None


def test_mock_advisor_uses_canonical_schema_without_executable_patch() -> None:
    service = AgentLLMService(client=MockLLMClient())

    response = service.run_prompt(
        "optimization_advisor",
        {
            "user_goal": "offline regression",
            "target_plan_id": "candidate-01",
            "quality_gate": {},
            "plan_metrics": {},
            "candidate_summary": [],
            "agent_guidance": [],
        },
        response_format="json",
        metadata={
            "agent_name": "LLMOptimizationAdvisor",
            "target_plan_id": "candidate-01",
        },
    )

    payload = json.loads(response.content)
    assert response.success is True
    assert payload["target_plan_id"] == "candidate-01"
    assert payload["optimization_directives"] == []
    assert payload["directives"] == []
    assert _structured_schema_error("optimization_advisor", payload) is None


def test_advisor_requested_target_is_audited_but_execution_is_current_plan() -> None:
    normalized = _normalize_advice(
        {
            "target_plan_id": "stale-or-invented-candidate",
            "optimization_directives": [],
        },
        _plan(),
        {"quality_level": "acceptable"},
    )

    assert normalized["target_plan_id"] == "global_game_balanced"
    assert normalized["execution_target_plan_id"] == "global_game_balanced"
    assert (
        normalized["llm_requested_target_plan_id"]
        == "stale-or-invented-candidate"
    )
    assert normalized["target_binding_status"] == (
        "llm_target_rebound_to_current_plan"
    )
