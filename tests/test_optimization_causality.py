"""Causal trace and deterministic optimization-version contracts."""

from __future__ import annotations

from copy import deepcopy

from hmars.orchestration.optimization_coordinator import (
    _bind_compromise_proposals,
    _finalize_compromise_execution,
    _optimization_session_context,
)
from hmars.orchestration.optimization_loop import (
    _accepted_guidance_was_consumed,
    _build_round_proposal_causality,
    _summarize_regenerated_candidates,
    _version_regenerated_plans,
)


def _candidate(plan_id: str = "global_game_balanced", score: float = 0.80) -> dict:
    return {
        "plan_id": plan_id,
        "plan_scope": "global",
        "strategy_name": "game_balanced",
        "assignments": [
            {
                "task_id": "task-1",
                "order_id": "order-1",
                "robot_id": "robot-1",
                "path": [{"x": 1, "y": 1}, {"x": 2, "y": 1}],
            }
        ],
        "metrics": {
            "game_total_score": score,
            "hard_constraint_feasible": True,
            "hard_violation_count": 0,
        },
    }


def _debate() -> dict:
    return {
        "treatment_id": "G4",
        "plan_version": "candidate:v0",
        "recommended_candidate_id": "global_game_balanced",
        "compromise_status": "proposed_not_executed",
        "compromise_directives": [
            {
                "agent": "TrafficSafetyAgent",
                "target": "traffic",
                "parameter": "critical_conflict_threshold",
                "operation": "decrease",
                "value": 1,
                "reason": "Observed traffic conflict.",
                "evidence": {
                    "selected_plan_id": "global_game_balanced",
                    "debate_provenance": {
                        "source_agent_name": "TrafficSafetyAgent",
                        "source_agent_role": "traffic_safety",
                        "source_opinion_id": "volatile-opinion-id",
                    },
                },
            }
        ],
        "compromise_actions": [
            {
                "agent": "RobotResourceAgent",
                "action_type": "SET_MAPF_PRIORITY",
                "target_plan_id": "global_game_balanced",
                "robot_id": "robot-1",
                "priority": 5,
                "reason": "Resolve a priority conflict.",
                "evidence": {},
            }
        ],
    }


def test_compromise_proposal_ids_are_unique_stable_and_evidence_bound() -> None:
    first = _debate()
    repeated = _debate()
    repeated["compromise_directives"][0]["evidence"]["debate_provenance"][
        "source_opinion_id"
    ] = "different-volatile-opinion-id"

    _bind_compromise_proposals(first)
    _bind_compromise_proposals(repeated)

    first_ids = [
        item["proposal_id"]
        for item in first["compromise_proposal_registry"]
    ]
    repeated_ids = [
        item["proposal_id"]
        for item in repeated["compromise_proposal_registry"]
    ]
    assert first_ids == repeated_ids
    assert len(first_ids) == len(set(first_ids)) == 2
    assert first["compromise_directives"][0]["evidence"]["proposal_id"] == first_ids[0]
    assert first["compromise_actions"][0]["evidence"]["proposal_id"] == first_ids[1]


def test_round_causality_separates_validation_consumption_change_and_adoption() -> None:
    proposal_id = "cmp_parameter"
    profile = {
        "accepted_parameter_directives": [
            {
                "proposal_id": proposal_id,
                "agent": "TrafficSafetyAgent",
                "canonical_parameter": "traffic.critical_conflict_threshold",
                "consumed_by": ["TrafficService"],
            }
        ],
        "rejected_parameter_directives": [],
        "structural_actions": [],
        "rejected_structural_actions": [],
    }
    rows = _build_round_proposal_causality(
        profile,
        {"success": True, "structural_action_report": {}},
        [
            {
                "regenerated_plan_id": "plan-r1",
                "score_delta": 0.02,
                "metric_deltas": {"traffic_safety_score": 0.1},
            }
        ],
        round_number=1,
        regenerated=True,
        adopted=False,
        proposed_plan_id="plan-r1",
        adopted_plan_id=None,
    )

    assert rows == [
        {
            **rows[0],
            "proposal_id": proposal_id,
            "accepted": True,
            "consumed": True,
            "change_observed": True,
            "change_attribution": "joint_round_change",
            "individual_causal_effect_proven": False,
            "adopted": False,
            "causal_status": "observed_change_not_adopted",
        }
    ]


def test_structural_proposal_records_direct_executor_change() -> None:
    proposal_id = "cmp_structural"
    action = {
        "agent": "RobotResourceAgent",
        "action_type": "SET_MAPF_PRIORITY",
        "target_plan_id": "global_game_balanced",
        "robot_id": "robot-1",
        "priority": 5,
        "reason": "Resolve priority conflict.",
        "evidence": {"proposal_id": proposal_id},
    }
    rows = _build_round_proposal_causality(
        {
            "accepted_parameter_directives": [],
            "rejected_parameter_directives": [],
            "structural_actions": [action],
            "rejected_structural_actions": [],
        },
        {
            "success": True,
            "structural_action_report": {
                "accepted": [
                    {**action, "applied_plan_id": "global_game_balanced"}
                ],
                "rejected": [],
                "changed_plan_ids": ["global_game_balanced"],
            },
        },
        [],
        round_number=1,
        regenerated=True,
        adopted=True,
        proposed_plan_id="optimized",
        adopted_plan_id="optimized",
    )

    assert rows[0]["proposal_id"] == proposal_id
    assert rows[0]["accepted"] is True
    assert rows[0]["consumed"] is True
    assert rows[0]["changed"] is True
    assert rows[0]["change_attribution"] == "direct_structural_change"
    assert rows[0]["individual_causal_effect_proven"] is True
    assert rows[0]["adopted"] is True


def test_compromise_final_status_uses_only_bound_proposal_evidence() -> None:
    debate = _debate()
    _bind_compromise_proposals(debate)
    parameter_id, action_id = [
        item["proposal_id"] for item in debate["compromise_proposal_registry"]
    ]
    result = {
        "best_plan": {"plan_id": "global_game_balanced__opt_r1_hash"},
        "optimization_trace": {
            "rounds": [
                {"round": 0},
                {
                    "round": 1,
                    "adopted": True,
                    "proposal_causality": [
                        {
                            "proposal_id": parameter_id,
                            "round": 1,
                            "accepted": True,
                            "consumed": True,
                            "change_observed": True,
                            "adopted": True,
                        },
                        {
                            "proposal_id": action_id,
                            "round": 1,
                            "accepted": False,
                            "consumed": False,
                            "change_observed": False,
                            "adopted": False,
                        },
                        {
                            "proposal_id": "unrelated-advisor-proposal",
                            "round": 1,
                            "accepted": True,
                            "consumed": True,
                            "change_observed": True,
                            "adopted": True,
                        },
                    ],
                },
            ]
        },
    }

    _finalize_compromise_execution(debate, result)

    assert debate["compromise_status"] == "executed_adopted"
    assert debate["compromise_adopted_rounds"] == [1]
    registry = {
        item["proposal_id"]: item
        for item in debate["compromise_proposal_registry"]
    }
    assert registry[parameter_id]["final_causal_status"] == (
        "adopted_with_observed_joint_change"
    )
    assert registry[action_id]["final_causal_status"] == "rejected_by_validator"


def test_unrelated_adopted_round_does_not_credit_rejected_compromise() -> None:
    debate = _debate()
    _bind_compromise_proposals(debate)
    proposal_ids = [
        item["proposal_id"] for item in debate["compromise_proposal_registry"]
    ]
    _finalize_compromise_execution(
        debate,
        {
            "best_plan": {"plan_id": "advisor-result"},
            "optimization_trace": {
                "rounds": [
                    {"round": 0},
                    {
                        "round": 1,
                        "adopted": True,
                        "proposal_causality": [
                            *[
                                {
                                    "proposal_id": proposal_id,
                                    "round": 1,
                                    "accepted": False,
                                    "consumed": False,
                                    "change_observed": False,
                                    "adopted": False,
                                }
                                for proposal_id in proposal_ids
                            ],
                            {
                                "proposal_id": "advisor-only",
                                "round": 1,
                                "accepted": True,
                                "consumed": True,
                                "change_observed": True,
                                "adopted": True,
                            },
                        ],
                    },
                ]
            },
        },
    )

    assert debate["compromise_status"] == "rejected_before_execution"
    assert debate["compromise_result_plan_id"] is None
    assert all(
        item["adopted"] is False
        for item in debate["compromise_proposal_registry"]
    )


def test_plan_version_binds_phase_profile_and_semantic_content() -> None:
    candidate = _candidate()
    common = dict(
        plans=[candidate],
        run_id="same-run",
        round_number=1,
        optimization_phase="traffic_and_score",
        optimization_content={"traffic_threshold": 2},
    )
    first = _version_regenerated_plans(**common)
    repeated = _version_regenerated_plans(**common)
    different_phase = _version_regenerated_plans(
        **{**common, "optimization_phase": "mrta_mapf_traffic_score"}
    )
    different_profile = _version_regenerated_plans(
        **{**common, "optimization_content": {"traffic_threshold": 1}}
    )
    changed_candidate = deepcopy(candidate)
    changed_candidate["assignments"][0]["robot_id"] = "robot-2"
    different_plan = _version_regenerated_plans(
        **{**common, "plans": [changed_candidate]}
    )

    assert first[0]["plan_id"] == repeated[0]["plan_id"]
    metrics = first[0]["metrics"]
    assert metrics["candidate_lineage_id"] == "global_game_balanced"
    assert metrics["base_plan_id"] == metrics["candidate_lineage_id"]
    assert metrics["parent_plan_id"] is None
    assert metrics["optimization_phase"] == "traffic_and_score"
    assert len(metrics["optimization_content_hash"]) == 64
    assert len(metrics["semantic_plan_hash"]) == 64
    assert len(metrics["plan_version_hash"]) == 64
    assert first[0]["plan_id"].endswith(metrics["plan_version_hash"][:12])
    assert len(
        {
            first[0]["plan_id"],
            different_phase[0]["plan_id"],
            different_profile[0]["plan_id"],
            different_plan[0]["plan_id"],
        }
    ) == 4


def test_primary_and_feedback_sessions_are_explicit_stable_and_distinct() -> None:
    primary_state = {
        "run_id": "same-run",
        "best_plan": {"plan_id": "source-plan"},
        "metadata": {},
    }
    feedback_state = {
        **primary_state,
        "simulation_feedback": {
            "feedback_round": 1,
            "completion_rate": 0.9,
        },
    }
    next_feedback_state = {
        **primary_state,
        "simulation_feedback": {
            "feedback_round": 2,
            "completion_rate": 0.9,
        },
    }

    primary = _optimization_session_context(primary_state)
    primary_repeat = _optimization_session_context(primary_state)
    feedback = _optimization_session_context(feedback_state)
    next_feedback = _optimization_session_context(next_feedback_state)

    assert primary == primary_repeat
    assert primary[0] == "primary"
    assert feedback[0] == "simulation_feedback"
    assert len({primary[1], feedback[1], next_feedback[1]}) == 3

    candidate = _candidate()
    common = {
        "plans": [candidate],
        "run_id": "same-run",
        "round_number": 1,
        "optimization_phase": "TRAFFIC",
    }
    primary_plan = _version_regenerated_plans(
        **common,
        optimization_content={"session": primary[1], "threshold": 2},
    )[0]
    feedback_plan = _version_regenerated_plans(
        **common,
        optimization_content={"session": feedback[1], "threshold": 2},
    )[0]
    assert primary_plan["plan_id"] != feedback_plan["plan_id"]


def test_agent_generated_marker_requires_consumed_guidance() -> None:
    candidate = _candidate()
    unbound = _version_regenerated_plans([candidate], "run", 1)[0]
    assert unbound["metrics"]["generated_by_agent_directives"] is False

    profile = {
        "accepted_parameter_directives": [
            {
                "target": "traffic",
                "canonical_parameter": "traffic.critical_conflict_threshold",
            }
        ]
    }
    consumed = _accepted_guidance_was_consumed(
        profile,
        {
            "success": True,
            "summary": {"executed_stages": ["TRAFFIC", "SCORING"]},
        },
    )
    not_consumed = _accepted_guidance_was_consumed(
        profile,
        {
            "success": False,
            "summary": {"executed_stages": ["SCORING"]},
        },
    )
    assert consumed is True
    assert not_consumed is False

    bound = _version_regenerated_plans(
        [candidate],
        "run",
        1,
        generated_by_agent_directives=consumed,
    )[0]
    assert bound["metrics"]["generated_by_agent_directives"] is True


def test_multiround_summary_matches_immediate_parent_not_initial_id() -> None:
    initial = _candidate(score=0.80)
    round_one_raw = _candidate(score=0.82)
    round_one = _version_regenerated_plans(
        [round_one_raw],
        "run-multi",
        1,
        optimization_content={"threshold": 2},
        previous_candidates=[initial],
    )[0]
    round_two_raw = _candidate(score=0.85)
    round_two_raw["assignments"][0]["robot_id"] = "robot-2"
    round_two = _version_regenerated_plans(
        [round_two_raw],
        "run-multi",
        2,
        optimization_content={"threshold": 1},
        previous_candidates=[round_one],
    )[0]

    rows = _summarize_regenerated_candidates([round_one], [round_two])

    assert rows[0]["before_candidate_found"] is True
    assert rows[0]["before_match_basis"] == "parent_plan_id"
    assert rows[0]["before_plan_id"] == round_one["plan_id"]
    assert rows[0]["regenerated_plan_id"] == round_two["plan_id"]
    assert rows[0]["before_score"] == 0.82
    assert rows[0]["after_score"] == 0.85
    assert rows[0]["score_delta"] == 0.03
    assert rows[0]["assignment_changed"] is True
    assert round_one["metrics"]["candidate_lineage_id"] == (
        "global_game_balanced"
    )
    assert round_one["metrics"]["parent_plan_id"] == initial["plan_id"]
    assert round_two["metrics"]["candidate_lineage_id"] == (
        round_one["metrics"]["candidate_lineage_id"]
    )
    assert round_two["metrics"]["parent_plan_id"] == round_one["plan_id"]
    assert round_two["metrics"]["optimization_round"] == 2
    assert round_two["metrics"]["optimization_phase"] == (
        "algorithm_regeneration"
    )
    assert (
        round_two["metrics"]["optimization_content_hash"]
        != round_one["metrics"]["optimization_content_hash"]
    )
    assert (
        rows[0]["before_semantic_plan_hash"]
        == round_one["metrics"]["semantic_plan_hash"]
    )
    assert (
        rows[0]["after_semantic_plan_hash"]
        == round_two["metrics"]["semantic_plan_hash"]
    )
    assert (
        round_two["metrics"]["plan_version_hash"]
        != round_one["metrics"]["plan_version_hash"]
    )


def test_summary_does_not_invent_zero_baseline_when_parent_is_missing() -> None:
    orphan = _candidate("orphan", score=0.73)
    orphan["metrics"]["base_plan_id"] = "missing-lineage"

    row = _summarize_regenerated_candidates([], [orphan])[0]

    assert row["before_candidate_found"] is False
    assert row["before_score"] is None
    assert row["score_delta"] is None
