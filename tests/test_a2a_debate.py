"""Strict tests for staged, auditable A2A debate treatments."""

from __future__ import annotations

import pytest

from hmars.a2a.debate import A2ADebateCoordinator
from hmars.agents.judge_agent import _select_judged_plan


def _candidate(
    plan_id: str,
    score: float,
    feasible: bool = True,
    *,
    include_feasibility: bool = True,
) -> dict:
    metrics = {
        "game_total_score": score,
        "canonical_score": score,
        "game_traffic_safety_score": score,
        "game_load_balance_score": score,
        "game_deadline_satisfaction_score": score,
    }
    if include_feasibility:
        metrics.update(
            {
                "hard_constraint_feasible": feasible,
                "hard_violation_count": 0 if feasible else 2,
            }
        )
    return {
        "plan_id": plan_id,
        "strategy_name": "test",
        "assignments": [],
        "total_score": score,
        "metrics": metrics,
    }


def _opinion(
    opinion_id: str,
    agent_name: str,
    role: str,
    selected: str,
    *,
    position: str = "suggest",
    confidence: float = 0.8,
    utilities: dict[str, float] | None = None,
    directives: list[dict] | None = None,
    actions: list[dict] | None = None,
) -> dict:
    return {
        "opinion_id": opinion_id,
        "agent_name": agent_name,
        "role": role,
        "plan_id": selected,
        "position": position,
        "objective": role,
        "reason": f"{agent_name} recorded evidence for {selected}.",
        "confidence": confidence,
        "evidence": [
            {
                "evidence_id": f"e-{opinion_id}",
                "source_type": "metric",
                "source_name": "candidate_evaluation",
                "plan_id": selected,
                "content": {"selected": selected},
            }
        ],
        "metadata": {
            "selected_plan_id": selected,
            "candidate_evaluations": [
                {"plan_id": plan_id, "agent_utility": utility}
                for plan_id, utility in (utilities or {}).items()
            ],
            "optimization_directives": directives or [],
            "optimization_actions": actions or [],
        },
    }


@pytest.fixture
def debate_inputs() -> tuple[list[dict], list[dict]]:
    candidates = [_candidate("fast", 0.84), _candidate("safe", 0.76)]
    opinions = [
        _opinion(
            "o-traffic",
            "TrafficSafetyAgent",
            "traffic_safety",
            "safe",
            position="oppose",
            confidence=0.95,
            utilities={"fast": 0.2, "safe": 0.9},
            directives=[
                {
                    "agent": "TrafficSafetyAgent",
                    "target": "traffic",
                    "parameter": "critical_conflict_threshold",
                    "operation": "decrease",
                    "value": 1,
                    "reason": "Reduce critical conflict tolerance.",
                }
            ],
        ),
        _opinion(
            "o-robot",
            "RobotResourceAgent",
            "robot_resource",
            "fast",
            confidence=0.80,
            utilities={"fast": 0.85, "safe": 0.55},
            actions=[
                {
                    "agent": "RobotResourceAgent",
                    "action_type": "SET_MAPF_PRIORITY",
                    "robot_id": "R1",
                    "priority": 5,
                    "reason": "Prioritize the bottleneck robot.",
                }
            ],
        ),
        _opinion(
            "o-order",
            "OrderPriorityAgent",
            "order_priority",
            "fast",
            confidence=0.70,
            utilities={"fast": 0.8, "safe": 0.6},
        ),
        _opinion(
            "o-charging",
            "ChargingResourceAgent",
            "charging_resource",
            "safe",
            confidence=0.90,
            utilities={"fast": 0.1, "safe": 0.95},
        ),
    ]
    return candidates, opinions


@pytest.mark.parametrize(
    ("treatment_id", "round_count", "round_ids", "judge_consumes"),
    [
        ("G0", 0, set(), False),
        ("G1", 1, {0}, False),
        ("G2", 1, {0}, False),
        ("G3", 2, {0, 1}, False),
        ("G4", 3, {0, 1, 2}, False),
        ("G5", 3, {0, 1, 2}, True),
    ],
)
def test_g0_g5_enable_only_preregistered_stages(
    debate_inputs: tuple[list[dict], list[dict]],
    treatment_id: str,
    round_count: int,
    round_ids: set[int],
    judge_consumes: bool,
) -> None:
    candidates, opinions = debate_inputs
    result = A2ADebateCoordinator().run(
        candidates[0],
        candidates,
        opinions,
        treatment_id=treatment_id,
    )

    assert result["treatment_id"] == treatment_id
    assert result["round_count"] == round_count
    assert {
        item["payload"]["round_id"] for item in result["messages"]
    } == round_ids
    assert result["judge_consumption_enabled"] is judge_consumes


def test_round0_message_binds_each_real_selected_candidate(
    debate_inputs: tuple[list[dict], list[dict]],
) -> None:
    candidates, opinions = debate_inputs
    result = A2ADebateCoordinator().run(
        candidates[0], candidates, opinions, treatment_id="G1"
    )

    bound = {
        item["from_agent"]: item["payload"]["candidate_id"]
        for item in result["messages"]
    }
    assert bound == {
        "TrafficSafetyAgent": "safe",
        "RobotResourceAgent": "fast",
        "OrderPriorityAgent": "fast",
        "ChargingResourceAgent": "safe",
    }


def test_missing_feasibility_is_fail_closed() -> None:
    unknown = _candidate("unknown", 0.99, include_feasibility=False)
    safe = _candidate("safe", 0.60)
    opinions = [
        _opinion(
            "o1",
            "TrafficSafetyAgent",
            "traffic_safety",
            "unknown",
            utilities={"unknown": 1.0, "safe": 0.0},
        )
    ]

    result = A2ADebateCoordinator().run(
        unknown, [unknown, safe], opinions, treatment_id="G2"
    )

    assert result["candidate_feasibility"]["unknown"]["feasible"] is False
    assert "missing_required_fields" in result["candidate_feasibility"]["unknown"]["reason"]
    assert result["recommended_candidate_id"] == "safe"


def test_round0_utility_really_changes_selection() -> None:
    high_score = _candidate("high_score", 0.95)
    specialist = _candidate("specialist", 0.60)
    opinions = [
        _opinion(
            "o1",
            "TrafficSafetyAgent",
            "traffic_safety",
            "specialist",
            utilities={"high_score": 0.0, "specialist": 1.0},
        ),
        _opinion(
            "o2",
            "ChargingResourceAgent",
            "charging_resource",
            "specialist",
            utilities={"high_score": 0.1, "specialist": 0.9},
        ),
    ]

    result = A2ADebateCoordinator().run(
        high_score,
        [high_score, specialist],
        opinions,
        treatment_id="G2",
    )

    assert result["recommended_candidate_id"] == "specialist"
    assert (
        result["utility_change_by_candidate"]["specialist"]
        > result["utility_change_by_candidate"]["high_score"]
    )
    assert "TrafficSafetyAgent" in result["utility_decomposition"]["specialist"]


def test_round1_challenges_have_evidence_based_target_responses(
    debate_inputs: tuple[list[dict], list[dict]],
) -> None:
    candidates, opinions = debate_inputs
    result = A2ADebateCoordinator().run(
        candidates[0], candidates, opinions, treatment_id="G3"
    )
    round1 = [
        item for item in result["messages"] if item["payload"]["round_id"] == 1
    ]
    challenges = [
        item for item in round1 if item["metadata"]["pair_kind"] == "challenge"
    ]
    responses = [
        item for item in round1 if item["metadata"]["pair_kind"] == "response"
    ]

    assert challenges
    assert len(challenges) == len(responses) == result["response_count"]
    by_pair = {item["metadata"]["pair_id"]: item for item in challenges}
    for response in responses:
        challenge = by_pair[response["metadata"]["pair_id"]]
        assert response["parent_message_id"] == challenge["message_id"]
        assert response["from_agent"] == challenge["to_agent"]
        assert response["evidence"]
        assert "recorded opinion" in response["payload"]["argument"]


def test_round2_proposes_actions_without_inventing_plan_id(
    debate_inputs: tuple[list[dict], list[dict]],
) -> None:
    candidates, opinions = debate_inputs
    result = A2ADebateCoordinator().run(
        candidates[0], candidates, opinions, treatment_id="G4"
    )
    candidate_ids = {item["plan_id"] for item in candidates}

    assert result["compromise_status"] == "proposed_not_executed"
    assert result["compromise_directives"]
    assert result["compromise_actions"]
    assert all(
        item["payload"]["candidate_id"] in candidate_ids
        for item in result["messages"]
    )
    assert all(
        item["payload"]["plan_version"] == "fast:v0"
        for item in result["messages"]
    )
    # Round 2 occurs before Judge selection.  An action that omitted a target
    # remains unbound rather than being relabelled as though it already applied
    # to the debate recommendation.
    assert any(
        item.get("target_plan_id") is None
        for item in result["compromise_actions"]
    )
    round2 = [
        item for item in result["messages"] if item["payload"]["round_id"] == 2
    ]
    assert round2[0]["metadata"]["execution_binding_status"] == (
        "pending_judge_target_reconciliation"
    )
    assert "no proposal applies to the Judge selection" in (
        round2[0]["payload"]["argument"]
    )


def test_round2_records_a_closed_auditable_no_compromise() -> None:
    candidates = [_candidate("fast", 0.84), _candidate("safe", 0.76)]
    opinions = [
        _opinion(
            "o-order-no-action",
            "OrderPriorityAgent",
            "order_priority",
            "fast",
            utilities={"fast": 0.8, "safe": 0.7},
        ),
        _opinion(
            "o-traffic-no-action",
            "TrafficSafetyAgent",
            "traffic_safety",
            "safe",
            position="oppose",
            utilities={"fast": 0.5, "safe": 0.9},
        ),
    ]

    result = A2ADebateCoordinator().run(
        candidates[0],
        candidates,
        opinions,
        treatment_id="G4",
    )

    assert result["compromise_directives"] == []
    assert result["compromise_actions"] == []
    assert result["compromise_status"] == "no_compromise_proposed"
    assert result["compromise_generation_status"] == (
        "no_compromise_proposed"
    )
    assert result["status"] == "no_compromise_proposed"
    audit = result["round2_no_compromise_audit"]
    assert audit["lifecycle_closed"] is True
    assert audit["eligible_opinion_ids"] == [
        "o-order-no-action",
        "o-traffic-no-action",
    ]
    assert len(audit["round0_message_ids"]) == 2
    assert len(audit["round1_message_ids"]) == 2 * result["conflict_count"]
    assert len(audit["round2_message_ids"]) == 1
    assert audit["conflict_count"] == result["conflict_count"]
    assert audit["response_count"] == result["response_count"]
    assert audit["native_executable_proposal_count"] == 0
    assert audit["native_accepted_count"] == 0
    assert audit["native_consumed_count"] == 0
    assert audit["native_changed_count"] == 0
    assert audit["native_adopted_count"] == 0
    assert audit["reason"] == (
        "no_valid_native_round2_compromise_guidance"
    )


def test_role_ablation_prevents_disabled_role_from_entering_debate(
    debate_inputs: tuple[list[dict], list[dict]],
) -> None:
    candidates, opinions = debate_inputs
    result = A2ADebateCoordinator().run(
        candidates[0],
        candidates,
        opinions,
        treatment_id="G3",
        enabled_agent_roles=("traffic_safety",),
    )

    assert {
        item["from_agent"] for item in result["messages"]
    } == {"TrafficSafetyAgent"}
    assert result["conflict_count"] == 0
    assert result["response_count"] == 0
    assert result["excluded_opinion_count"] == 3
    assert all(
        item["reason"] == "role_disabled_by_experiment_treatment"
        for item in result["excluded_opinions"]
    )


def test_round2_compromise_cannot_relabel_an_ablated_source_agent() -> None:
    candidates = [_candidate("safe", 0.8)]
    disabled = _opinion(
        "o-disabled-traffic",
        "TrafficSafetyAgent",
        "traffic_safety",
        "safe",
        directives=[
            {
                # Deliberately claim the identity of the enabled agent.  The
                # debate must use the enclosing opinion's actual identity.
                "agent": "ChargingResourceAgent",
                "target": "traffic",
                "parameter": "critical_conflict_threshold",
                "operation": "decrease",
                "value": 1,
                "reason": "A disabled source must not enter the compromise.",
            }
        ],
    )
    enabled = _opinion(
        "o-enabled-charging",
        "ChargingResourceAgent",
        "charging_resource",
        "safe",
        directives=[
            {
                "agent": "ChargingResourceAgent",
                "target": "charging",
                "parameter": "reserve_battery",
                "operation": "increase",
                "value": 2,
                "reason": "Retain an auditable enabled contribution.",
            }
        ],
    )

    result = A2ADebateCoordinator().run(
        candidates[0],
        candidates,
        [disabled, enabled],
        treatment_id="G4",
        enabled_agent_roles=("charging_resource",),
    )

    assert len(result["compromise_directives"]) == 1
    proposal = result["compromise_directives"][0]
    assert proposal["agent"] == "ChargingResourceAgent"
    assert proposal["debate_provenance"] == {
        "source_agent_name": "ChargingResourceAgent",
        "source_agent_role": "charging_resource",
        "source_opinion_id": "o-enabled-charging",
    }
    assert (
        proposal["evidence"]["debate_provenance"]
        == proposal["debate_provenance"]
    )
    assert result["excluded_opinions"] == [
        {
            "opinion_id": "o-disabled-traffic",
            "agent_name": "TrafficSafetyAgent",
            "role": "traffic_safety",
            "selected_candidate_id": "safe",
            "reason": "role_disabled_by_experiment_treatment",
        }
    ]


def test_judge_selection_cannot_choose_infeasible_candidate() -> None:
    unsafe = _candidate("unsafe", 0.95, False)
    safe = _candidate("safe", 0.70, True)
    selected, reason = _select_judged_plan(
        [unsafe, safe],
        unsafe,
        "unsafe",
        {
            "judge_consumption_enabled": True,
            "recommended_candidate_id": "safe",
            "utility_change_by_candidate": {"safe": 0.04},
        },
    )

    assert selected["plan_id"] == "safe"
    assert "debate" in reason


def test_judge_ignores_debate_when_treatment_disables_consumption() -> None:
    requested = _candidate("requested", 0.70)
    debate_pick = _candidate("debate", 0.95)
    selected, reason = _select_judged_plan(
        [requested, debate_pick],
        requested,
        "requested",
        {
            "judge_consumption_enabled": False,
            "recommended_candidate_id": "debate",
            "utility_change_by_candidate": {"debate": 100.0},
        },
    )

    assert selected["plan_id"] == "requested"
    assert "judge_llm" in reason


def test_non_g5_treatment_uses_its_deterministic_aggregator_result() -> None:
    majority = _candidate("majority", 0.70)
    llm_pick = _candidate("llm_pick", 0.95)
    selected, reason = _select_judged_plan(
        [majority, llm_pick],
        llm_pick,
        "llm_pick",
        {
            "treatment_id": "G1",
            "selection_policy": "majority_vote",
            "deterministic_selection_enabled": True,
            "judge_consumption_enabled": False,
            "recommended_candidate_id": "majority",
        },
    )

    assert selected["plan_id"] == "majority"
    assert "majority_vote" in reason


def test_judge_treats_missing_feasibility_as_unknown_not_safe() -> None:
    unknown = _candidate("unknown", 0.99, include_feasibility=False)
    safe = _candidate("safe", 0.50)
    selected, _ = _select_judged_plan(
        [unknown, safe],
        unknown,
        "unknown",
        {
            "judge_consumption_enabled": True,
            "recommended_candidate_id": "unknown",
        },
    )

    assert selected["plan_id"] == "safe"
