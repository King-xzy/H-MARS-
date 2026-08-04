from __future__ import annotations

from typing import Any

from hmars.orchestration.agent_contribution import build_agent_contribution_report


def _plan(
    plan_id: str,
    *,
    score: float,
    deadline_score: float = 0.5,
    traffic_conflicts: int = 2,
    sequence: tuple[str, ...] = ("t1", "t2"),
) -> dict[str, Any]:
    return {
        "plan_id": plan_id,
        "metrics": {
            "canonical_score": score,
            "game_deadline_satisfaction_score": deadline_score,
            "traffic_conflict_count": traffic_conflicts,
        },
        "assignments": [
            {"task_id": "t1", "robot_id": "r1"},
            {"task_id": "t2", "robot_id": "r1"},
        ],
        "robot_schedules": [
            {
                "robot_id": "r1",
                "task_sequence": list(sequence),
                "charging_actions": [],
            }
        ],
    }


def _contribution(report: dict[str, Any], agent: str) -> dict[str, Any]:
    return next(
        item for item in report["contributions"] if item["agent_name"] == agent
    )


def test_post_judge_builder_gain_is_joint_and_never_llm_authored() -> None:
    action = {
        "proposal_id": "cmp_builder_1",
        "agent": "OrderPriorityAgent",
        "action_type": "SWAP_TASK_ORDER",
        "target_plan_id": "plan_initial",
        "task_id": "t1",
        "other_task_id": "t2",
        "robot_id": "r1",
        "evidence": {
            "debate_provenance": {
                "source_agent_name": "OrderPriorityAgent",
                "materialization_stage": (
                    "post_judge_candidate_bound_action_builder"
                ),
            }
        },
    }
    trace = {
        "rounds": [
            {
                "round": 1,
                "adopted": True,
                "accepted_parameter_directives": [],
                "accepted_structural_actions": [action],
                "structural_action_report": {"accepted": [action]},
                "proposal_causality": [
                    {
                        "proposal_id": "cmp_builder_1",
                        "accepted": True,
                        "consumed": True,
                        "change_observed": True,
                        "adopted": True,
                        "change_attribution": "direct_structural_change",
                        "causal_claim_scope": "direct_plan_mutation_only",
                        "causal_status": "adopted_with_observed_joint_change",
                    }
                ],
            }
        ]
    }
    report = build_agent_contribution_report(
        _plan("plan_initial", score=0.8, deadline_score=0.5),
        _plan(
            "plan_optimized",
            score=0.9,
            deadline_score=0.7,
            sequence=("t2", "t1"),
        ),
        trace,
        [
            {
                "agent_name": "OrderPriorityAgent",
                "metadata": {
                    "llm_source": "real_api",
                    "multi_candidate_evaluation": True,
                },
            }
        ],
        {"selected_plan_id": "plan_initial"},
    )

    row = _contribution(report, "OrderPriorityAgent")
    assert row["accepted_directive_count"] == 0
    assert row["accepted_structural_action_count"] == 1
    assert row["effective"] is False
    assert row["joint_effective"] is True
    assert row["verification_status"] == "joint_verified"
    assert row["proposal_origin"] == "post_judge_candidate_bound_builder"
    assert (
        row["authorship"]
        == "deterministic_materialization_from_agent_evaluation"
    )
    assert row["llm_authored"] is False
    assert row["source_agent_llm_sources"] == ["real_api"]
    assert row["causal_claim_scope"] == "joint_validated_outcome_only"
    assert "not an LLM-authored action" in row["claim"]
    assert "individually causal Agent gain" in row["claim"]

    assert report["effective_agent_count"] == 0
    assert report["joint_verified_agent_count"] == 1
    assert report["llm_authored"] is False
    assert report["causal_claim_scope"] == "joint_validated_outcome_only"
    assert report["joint_outcome"] == (
        "deterministic_candidate_bound_materialization_improved_"
        "validated_joint_score"
    )
    proposal = report["accepted_proposals"][0]
    assert proposal["change_attribution"] == "direct_structural_change"
    # A direct mutation does not establish individual authorship of the quality
    # gain when a deterministic materializer authored the executable action.
    assert proposal["causal_claim_scope"] == "joint_validated_outcome_only"


def test_parameter_gain_without_counterfactual_is_joint_not_direct() -> None:
    directive = {
        "proposal_id": "cmp_parameter_1",
        "agent": "TrafficSafetyAgent",
        "canonical_parameter": "traffic.critical_conflict_threshold",
        "proposal_origin": "agent_llm_optimization_directive",
        "authorship": "agent_llm",
        "llm_authored": True,
    }
    trace = {
        "rounds": [
            {
                "round": 1,
                "adopted": True,
                "accepted_parameter_directives": [directive],
                "proposal_causality": [
                        {
                            "proposal_id": "cmp_parameter_1",
                            "accepted": True,
                            "consumed": True,
                            "adopted": True,
                            "change_observed": True,
                        "causal_claim_scope": "joint_round_association",
                    }
                ],
            }
        ]
    }
    report = build_agent_contribution_report(
        _plan("before", score=0.8, traffic_conflicts=2),
        _plan("after", score=0.82, traffic_conflicts=1),
        trace,
        [{"agent_name": "TrafficSafetyAgent", "metadata": {}}],
        {"selected_plan_id": "before"},
    )

    row = _contribution(report, "TrafficSafetyAgent")
    assert row["accepted_directive_count"] == 1
    assert row["accepted_parameters"] == [
        "traffic.critical_conflict_threshold"
    ]
    assert row["accepted_structural_action_count"] == 0
    assert row["effective"] is False
    assert row["joint_effective"] is True
    assert row["verification_status"] == "joint_verified"
    assert row["proposal_origin"] == "agent_llm_optimization_directive"
    assert row["authorship"] == "agent_llm"
    assert row["llm_authored"] is True
    assert row["causal_claim_scope"] == "joint_round_metric_association"
    assert "joint round traffic_conflicts metric improved" in row["claim"]
    assert "no individually causal Agent gain is claimed" in row["claim"]
    assert "TrafficSafetyAgent improved" not in row["claim"]
    assert report["effective_agent_count"] == 0
    assert report["joint_verified_agent_count"] == 1


def test_missing_proposal_identity_and_causal_row_fail_closed() -> None:
    directive = {
        "agent": "TrafficSafetyAgent",
        "canonical_parameter": "traffic.critical_conflict_threshold",
        "proposal_origin": "agent_llm_optimization_directive",
    }
    report = build_agent_contribution_report(
        _plan("before", score=0.8, traffic_conflicts=2),
        _plan("after", score=0.82, traffic_conflicts=1),
        {
            "rounds": [
                {
                    "round": 1,
                    "adopted": True,
                    "accepted_parameter_directives": [directive],
                    "proposal_causality": [],
                }
            ]
        },
        [{"agent_name": "TrafficSafetyAgent", "metadata": {}}],
        {"selected_plan_id": "before"},
    )

    row = _contribution(report, "TrafficSafetyAgent")
    assert row["verification_status"] == "causal_evidence_missing"
    assert row["effective"] is False
    assert row["joint_effective"] is False
    assert row["consumed_proposal_count"] == 0
    proposal = report["accepted_proposals"][0]
    assert proposal["proposal_id"] is None
    assert proposal["consumed"] is False
    assert proposal["consumption_status"] == "unknown"
    assert proposal["causal_evidence_status"] == "missing_proposal_id"


def test_agent_authored_counterfactual_flags_cannot_claim_direct_gain() -> None:
    directive = {
        "proposal_id": "cmp_parameter_isolated_1",
        "agent": "TrafficSafetyAgent",
        "canonical_parameter": "traffic.critical_conflict_threshold",
        "proposal_origin": "agent_llm_optimization_directive",
        "authorship": "agent_llm",
        "llm_authored": True,
        "isolated_counterfactual_verified": True,
        "causal_claim_scope": "isolated_counterfactual_quality_effect",
        "evidence": {
            "isolated_counterfactual_verified": True,
            "causal_claim_scope": "isolated_counterfactual_quality_effect",
            "debate_provenance": {
                "isolated_counterfactual_verified": True,
                "causal_claim_scope": (
                    "isolated_counterfactual_quality_effect"
                ),
            },
        },
    }
    trace = {
        "rounds": [
            {
                "round": 1,
                "adopted": True,
                "accepted_parameter_directives": [directive],
                "proposal_causality": [
                    {
                        "proposal_id": "cmp_parameter_isolated_1",
                        "accepted": True,
                        "consumed": True,
                        "change_observed": True,
                        "causal_claim_scope": (
                            "isolated_counterfactual_quality_effect"
                        ),
                        "isolated_counterfactual_verified": True,
                    }
                ],
            }
        ]
    }
    report = build_agent_contribution_report(
        _plan("before", score=0.8, traffic_conflicts=2),
        _plan("after", score=0.82, traffic_conflicts=1),
        trace,
        [{"agent_name": "TrafficSafetyAgent", "metadata": {}}],
        {"selected_plan_id": "before"},
    )

    row = _contribution(report, "TrafficSafetyAgent")
    assert row["effective"] is False
    assert row["joint_effective"] is True
    assert row["verification_status"] == "joint_verified"
    assert row["causal_claim_scope"] == (
        "joint_round_metric_association"
    )
    assert "Without isolated counterfactual evidence" in row["claim"]
    assert report["effective_agent_count"] == 0
    assert report["joint_verified_agent_count"] == 1
    proposal = report["accepted_proposals"][0]
    assert proposal["isolated_counterfactual_verified"] is False
    assert proposal["isolated_counterfactual_evidence"] is None


def test_accepted_but_unconsumed_proposal_cannot_claim_joint_gain() -> None:
    directive = {
        "proposal_id": "cmp_parameter_not_consumed_1",
        "agent": "TrafficSafetyAgent",
        "canonical_parameter": "traffic.critical_conflict_threshold",
        "proposal_origin": "agent_llm_optimization_directive",
        "authorship": "agent_llm",
        "llm_authored": True,
    }
    trace = {
        "rounds": [
            {
                "round": 1,
                "adopted": True,
                "accepted_parameter_directives": [directive],
                "proposal_causality": [
                    {
                        "proposal_id": "cmp_parameter_not_consumed_1",
                        "accepted": True,
                        "consumed": False,
                        "change_observed": False,
                        "causal_status": "accepted_not_consumed",
                    }
                ],
            }
        ]
    }
    report = build_agent_contribution_report(
        _plan("before", score=0.8, traffic_conflicts=2),
        # The joint metric improved for some unrelated reason.
        _plan("after", score=0.82, traffic_conflicts=1),
        trace,
        [{"agent_name": "TrafficSafetyAgent", "metadata": {}}],
        {"selected_plan_id": "before"},
    )

    row = _contribution(report, "TrafficSafetyAgent")
    assert row["accepted_directive_count"] == 1
    assert row["consumed_proposal_count"] == 0
    assert row["accepted_not_consumed_proposal_count"] == 1
    assert row["effective"] is False
    assert row["joint_effective"] is False
    assert row["verification_status"] == "accepted_not_consumed"
    assert row["causal_claim_scope"] == "accepted_not_consumed"
    assert "not consumed by an executed optimization stage" in row["claim"]
    assert report["effective_agent_count"] == 0
    assert report["joint_verified_agent_count"] == 0
    assert report["consumed_proposal_count"] == 0
    assert report["accepted_not_consumed_proposal_count"] == 1
    assert report["joint_outcome"] == (
        "multi_agent_guidance_was_evaluated_without_claiming_unmeasured_benefit"
    )


def test_executor_rejection_and_non_adopted_round_do_not_create_contribution() -> None:
    action = {
        "proposal_id": "cmp_not_executed",
        "agent": "RobotResourceAgent",
        "action_type": "REASSIGN_TASK",
        "evidence": {
            "debate_provenance": {
                "materialization_stage": (
                    "post_judge_candidate_bound_action_builder"
                )
            }
        },
    }
    trace = {
        "rounds": [
            {
                "round": 1,
                "adopted": True,
                "accepted_structural_actions": [action],
                "structural_action_report": {
                    "accepted": [],
                    "rejected": [{**action, "rejected_reason": "battery"}],
                },
            },
            {
                "round": 2,
                "adopted": False,
                "accepted_structural_actions": [action],
                "structural_action_report": {"accepted": [action]},
            },
        ]
    }
    report = build_agent_contribution_report(
        _plan("before", score=0.8),
        _plan("after", score=0.8),
        trace,
        [{"agent_name": "RobotResourceAgent", "metadata": {}}],
        {"selected_plan_id": "before"},
    )

    row = _contribution(report, "RobotResourceAgent")
    assert row["accepted_structural_action_count"] == 0
    assert row["accepted_proposal_count"] == 0
    assert row["verification_status"] is None
    assert row["llm_authored"] is None
    assert report["accepted_proposals"] == []
    assert report["proposal_origin"] is None
    assert report["llm_authored"] is None


def test_legacy_structural_trace_is_supported_without_inventing_llm_authorship() -> None:
    action = {
        "agent": "RobotResourceAgent",
        "action_type": "REASSIGN_TASK",
        "target_plan_id": "before",
        "task_id": "t1",
        "from_robot_id": "r1",
        "to_robot_id": "r2",
    }
    trace = {
        "rounds": [
            {
                "round": 1,
                "adopted": True,
                # Legacy traces did not persist the executor report.
                "accepted_structural_actions": [action],
            }
        ]
    }
    report = build_agent_contribution_report(
        _plan("before", score=0.8),
        _plan("after", score=0.81, sequence=("t2", "t1")),
        trace,
        [],
        {"selected_plan_id": "before"},
    )

    row = _contribution(report, "RobotResourceAgent")
    assert row["accepted_structural_action_count"] == 1
    assert row["proposal_origin"] == "legacy_agent_structural_action"
    assert row["authorship"] == "agent_guidance_origin_not_explicitly_recorded"
    assert row["llm_authored"] is None
    assert report["baseline_plan_id"] == "before"
    assert report["final_plan_id"] == "after"
