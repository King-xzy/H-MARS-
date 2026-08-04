"""Tests for JudgeAgent."""

import json

from hmars.a2a import A2AMessageBus
from hmars.a2a.debate import A2ADebateCoordinator
from hmars.agents.judge_agent import JudgeAgent
from hmars.core.models import SchedulePlan
from hmars.llm import AgentLLMService
from hmars.llm.base_client import BaseLLMClient
from hmars.llm.schemas import LLMRequest, LLMResponse


class _G0CapturingJudgeClient(BaseLLMClient):
    provider = "contract-test"
    model = "g0-central-judge"

    def __init__(self) -> None:
        self.prompt_text = ""

    def _generate(self, request: LLMRequest) -> LLMResponse:
        self.prompt_text = "\n".join(
            message.content for message in request.messages
        )
        return LLMResponse(
            request_id=request.request_id,
            provider=self.provider,
            model=self.model,
            content=json.dumps(
                {
                    "decision": "accept_plan",
                    # Deliberately request the infeasible candidate so the
                    # production Judge feasibility guard is exercised.
                    "selected_plan_id": "g0-infeasible",
                    "reason": "Central Judge reviewed independent opinions.",
                    "optimization_directives": [],
                    "optimization_actions": [],
                }
            ),
            success=True,
        )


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
    assert updated["judge_decision"]["llm_selected_plan_id"] == "p-judge"
    assert "Critical" in updated["judge_decision"]["reason"]


def test_g5_production_debate_state_is_bound_through_judge_resolution() -> None:
    """G5 must preserve its real pre-Judge state through Round 3 resolution.

    This deliberately executes the production debate coordinator before the
    production JudgeAgent.  A hand-authored ``a2a_debate`` mapping would not
    catch drift between the two state contracts.
    """

    plan = SchedulePlan(
        plan_id="g5-safe-candidate",
        strategy_name="safe",
        assignments=[],
        metrics={
            "game_total_score": 0.82,
            "canonical_score": 0.82,
            "hard_constraint_feasible": True,
            "hard_violation_count": 0,
            "game_traffic_safety_score": 0.9,
        },
    ).model_dump(mode="json")
    opinion = {
        "opinion_id": "g5-traffic-opinion",
        "agent_name": "TrafficSafetyAgent",
        "role": "traffic_safety",
        "plan_id": plan["plan_id"],
        "position": "support",
        "objective": "traffic_safety",
        "reason": "The feasible candidate has the strongest traffic evidence.",
        "confidence": 0.9,
        "evidence": [
            {
                "evidence_id": "g5-traffic-evidence",
                "source_type": "metric",
                "source_name": "candidate_evaluation",
                "plan_id": plan["plan_id"],
                "content": {"game_traffic_safety_score": 0.9},
            }
        ],
        "metadata": {
            "selected_plan_id": plan["plan_id"],
            "candidate_evaluations": [
                {"plan_id": plan["plan_id"], "agent_utility": 0.9}
            ],
        },
    }
    debate = A2ADebateCoordinator().run(
        plan,
        [plan],
        [opinion],
        treatment_id="G5",
    )

    assert debate["round_count"] == 3
    assert debate["status"] == "awaiting_judge_round_3"
    assert debate["judge_consumption_enabled"] is True

    state = {
        "best_plan": plan,
        "algorithmic_best_plan": plan,
        "candidate_plans": [plan],
        "game_summary": {
            "best_score": 0.82,
            "best_plan_id": plan["plan_id"],
        },
        "rule_summary": {},
        "a2a_debate": debate,
        "a2a_opinions": [opinion],
        "a2a_messages": list(debate["messages"]),
        "graph_events": [],
        "metadata": {},
    }
    updated = JudgeAgent(AgentLLMService(), A2AMessageBus()).run(state)

    resolved = updated["a2a_debate"]
    assert resolved["status"] == "judge_resolved"
    assert resolved["pre_judge_status"] == "awaiting_judge_round_3"
    assert resolved["judge_round"] == 3
    assert resolved["judge_resolution_stage"] == "debate_round_3"
    assert resolved["judge_consumed_debate"] is True
    assert (
        resolved["judge_selected_candidate_id"]
        == updated["judge_decision"]["selected_plan_id"]
        == plan["plan_id"]
    )
    assert updated["metadata"]["a2a_debate"] == resolved


def test_g0_independent_round0_opinions_flow_to_one_central_judge() -> None:
    infeasible = SchedulePlan(
        plan_id="g0-infeasible",
        strategy_name="shortest",
        assignments=[],
        total_score=0.95,
        metrics={
            "game_total_score": 0.95,
            "canonical_score": 0.95,
            "hard_constraint_feasible": False,
            "hard_violation_count": 1,
        },
    ).model_dump(mode="json")
    feasible = SchedulePlan(
        plan_id="g0-feasible",
        strategy_name="safe",
        assignments=[],
        total_score=0.82,
        metrics={
            "game_total_score": 0.82,
            "canonical_score": 0.82,
            "hard_constraint_feasible": True,
            "hard_violation_count": 0,
        },
    ).model_dump(mode="json")
    opinions = [
        {
            "opinion_id": "g0-order-opinion",
            "agent_name": "OrderPriorityAgent",
            "role": "order_priority",
            "plan_id": infeasible["plan_id"],
            "position": "support",
            "objective": "order_priority",
            "reason": "OrderPriorityAgent independently prefers throughput.",
            "recommendation": "review_feasibility",
            "confidence": 0.88,
            "metadata": {"selected_plan_id": infeasible["plan_id"]},
        },
        {
            "opinion_id": "g0-traffic-opinion",
            "agent_name": "TrafficSafetyAgent",
            "role": "traffic_safety",
            "plan_id": feasible["plan_id"],
            "position": "support",
            "objective": "traffic_safety",
            "reason": "TrafficSafetyAgent independently prefers feasibility.",
            "recommendation": "select_safe_candidate",
            "confidence": 0.92,
            "metadata": {"selected_plan_id": feasible["plan_id"]},
        },
    ]
    debate = A2ADebateCoordinator().run(
        infeasible,
        [infeasible, feasible],
        opinions,
        treatment_id="G0",
    )

    assert debate["status"] == "disabled_by_debate_treatment"
    assert debate["round_count"] == 0
    assert debate["eligible_opinion_count"] == 2
    assert debate["messages"] == []
    assert debate["round_message_counts"] == {"0": 0, "1": 0, "2": 0}
    assert debate["votes_by_candidate"] == {}
    assert debate["compromise_directives"] == []
    assert debate["compromise_actions"] == []
    assert debate["judge_consumption_enabled"] is False
    assert debate["deterministic_selection_enabled"] is False

    client = _G0CapturingJudgeClient()
    state = {
        "best_plan": infeasible,
        "algorithmic_best_plan": infeasible,
        "candidate_plans": [infeasible, feasible],
        "game_summary": {
            "best_score": 0.95,
            "best_plan_id": infeasible["plan_id"],
        },
        "rule_summary": {},
        "a2a_debate": debate,
        "a2a_opinions": opinions,
        "a2a_messages": [],
        "graph_events": [],
        "metadata": {},
    }
    updated = JudgeAgent(
        AgentLLMService(client=client, fallback_to_mock=False),
        A2AMessageBus(),
    ).run(state)

    # Independent specialist evidence is visible to the central Judge prompt.
    assert "OrderPriorityAgent" in client.prompt_text
    assert "TrafficSafetyAgent" in client.prompt_text
    assert "independently prefers throughput" in client.prompt_text
    assert "independently prefers feasibility" in client.prompt_text

    resolved = updated["a2a_debate"]
    assert resolved["status"] == "judge_resolved"
    assert resolved["pre_judge_status"] == "disabled_by_debate_treatment"
    assert resolved["judge_consumed_debate"] is False
    assert resolved["judge_round"] is None
    assert resolved["judge_resolution_stage"] == "post_treatment_selection"
    assert resolved["messages"] == []
    assert updated["judge_decision"]["llm_selected_plan_id"] == (
        "g0-infeasible"
    )
    assert updated["judge_decision"]["selected_plan_id"] == "g0-feasible"
    assert updated["judge_decision"]["effective_selection_reason"] == (
        updated["judge_decision"]["selection_reason"]
    )
    assert updated["judge_decision"]["reason"] == (
        "Central Judge reviewed independent opinions."
    )
    assert updated["judge_decision"]["optimization_directives"] == []
    assert updated["judge_decision"]["optimization_actions"] == []
    # Judge emits one central decision message; there are no specialist
    # Round1/2/3 inter-agent debate messages.
    assert all(
        message.get("from_agent") == "JudgeAgent"
        for message in updated["a2a_messages"]
        if isinstance(message, dict)
        and int(message.get("payload", {}).get("round_id", 0) or 0) > 0
    )
    decision_message = updated["a2a_messages"][-1]
    assert decision_message["payload"]["candidate_id"] == "g0-feasible"
    assert decision_message["payload"]["reason"] == (
        updated["judge_decision"]["selection_reason"]
    )
