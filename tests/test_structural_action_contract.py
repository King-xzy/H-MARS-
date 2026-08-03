"""Regression coverage for parameter/structural Agent guidance separation."""

from __future__ import annotations

import json

from hmars.a2a import A2AMessageBus
from hmars.a2a.debate import A2ADebateCoordinator
from hmars.agents.candidate_evaluation import (
    apply_candidate_metadata,
    candidate_prompt_contract,
    enrich_candidate_analysis,
    evaluate_candidate_plans,
)
from hmars.agents.judge_agent import JudgeAgent
from hmars.core.enums import AgentRole
from hmars.core.models import SchedulePlan
from hmars.a2a.opinion import A2AAgentOpinion
from hmars.llm.agent_llm_service import AgentLLMService, _structured_schema_error
from hmars.llm.base_client import BaseLLMClient
from hmars.llm.schemas import LLMRequest, LLMResponse
from hmars.orchestration.optimization_coordinator import _judge_guidance


PARAMETER = {
    "agent": "RobotResourceAgent",
    "target": "mrta",
    "parameter": "global_load_penalty",
    "operation": "increase",
    "value": 0.01,
    "reason": "Reduce load concentration.",
    "confidence": 0.8,
}
ACTION = {
    "agent": "RobotResourceAgent",
    "action_type": "SET_MAPF_PRIORITY",
    "target_plan_id": "plan-safe",
    "robot_id": "robot-1",
    "priority": 4,
    "reason": "Prioritize the bottleneck robot.",
    "confidence": 0.85,
}


def _plan() -> dict:
    return SchedulePlan(
        plan_id="plan-safe",
        strategy_name="safe",
        assignments=[],
        metrics={
            "game_total_score": 0.8,
            "canonical_score": 0.8,
            "hard_constraint_feasible": True,
            "hard_violation_count": 0,
        },
    ).model_dump(mode="json")


def test_agent_metadata_and_debate_keep_two_guidance_types_separate() -> None:
    plan = _plan()
    evaluations = evaluate_candidate_plans([plan], "load_balance")
    analysis = enrich_candidate_analysis(
        {
            "raw": {
                "selected_plan_id": "plan-safe",
                # Deliberately use the old mixed field.  The internal contract
                # must normalize it before the opinion enters A2A.
                "optimization_actions": [PARAMETER, ACTION],
            }
        },
        evaluations,
        "RobotResourceAgent",
        "load_balance",
    )
    opinion = apply_candidate_metadata(
        A2AAgentOpinion(
            opinion_id="op-1",
            agent_name="RobotResourceAgent",
            role=AgentRole.ROBOT_RESOURCE,
            plan_id="plan-safe",
            position="suggest",
            objective="load_balance",
            reason="Auditable proposal.",
            confidence=0.8,
        ),
        analysis,
    )

    assert opinion.metadata["optimization_directives"][0]["parameter"] == PARAMETER["parameter"]
    assert opinion.metadata["optimization_actions"][0]["action_type"] == ACTION["action_type"]
    debate = A2ADebateCoordinator().run(
        plan, [plan], [opinion.model_dump(mode="json")], treatment_id="G4"
    )
    assert len(debate["compromise_directives"]) == 1
    assert len(debate["compromise_actions"]) == 1
    assert "action_type" not in debate["compromise_directives"][0]
    assert debate["compromise_actions"][0]["action_type"] == "SET_MAPF_PRIORITY"


class _LegacyMixedJudgeClient(BaseLLMClient):
    provider = "openai_compatible"
    model = "contract-test"

    def _generate(self, request: LLMRequest) -> LLMResponse:
        return LLMResponse(
            request_id=request.request_id,
            provider=self.provider,
            model=self.model,
            content=json.dumps(
                {
                    "decision": "accept_plan",
                    "selected_plan_id": "plan-safe",
                    "reason": "Evidence supports the candidate.",
                    "optimization_actions": [PARAMETER, ACTION],
                }
            ),
            success=True,
        )


def test_judge_canonicalizes_legacy_payload_and_coordinator_recognizes_both() -> None:
    plan = _plan()
    state = {
        "best_plan": plan,
        "algorithmic_best_plan": plan,
        "candidate_plans": [plan],
        "game_summary": {"best_score": 0.8, "best_plan_id": "plan-safe"},
        "rule_summary": {},
        "a2a_debate": {
            "status": "awaiting_judge_round_3",
            "recommended_candidate_id": "plan-safe",
            "judge_consumption_enabled": True,
            "utility_change_by_candidate": {},
        },
        "a2a_opinions": [],
        "a2a_messages": [],
        "graph_events": [],
        "metadata": {},
    }
    updated = JudgeAgent(
        AgentLLMService(client=_LegacyMixedJudgeClient(), fallback_to_mock=False),
        A2AMessageBus(),
    ).run(state)

    decision = updated["judge_decision"]
    assert decision["optimization_directives"][0]["parameter"] == PARAMETER["parameter"]
    assert decision["optimization_actions"][0]["action_type"] == ACTION["action_type"]
    directives, actions = _judge_guidance(decision)
    assert directives[0]["parameter"] == PARAMETER["parameter"]
    assert actions[0]["action_type"] == ACTION["action_type"]
    judge_metadata = updated["a2a_opinions"][-1]["metadata"]
    assert judge_metadata["optimization_directives"][0]["parameter"] == PARAMETER["parameter"]
    assert judge_metadata["optimization_actions"][0]["action_type"] == ACTION["action_type"]


def test_prompt_and_runtime_contract_support_new_and_legacy_judge_payloads() -> None:
    required = candidate_prompt_contract([])["required_output"]
    assert "optimization_directives" in required
    assert "optimization_actions" in required
    assert _structured_schema_error(
        "judge",
        {
            "decision": "accept_plan",
            "selected_plan_id": "plan-safe",
            "optimization_directives": [PARAMETER],
            "optimization_actions": [ACTION],
        },
    ) is None
    assert _structured_schema_error(
        "judge",
        {
            "decision": "accept_plan",
            "selected_plan_id": "plan-safe",
            "optimization_actions": [PARAMETER],
        },
    ) is None
