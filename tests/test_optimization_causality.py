"""Causal trace and deterministic optimization-version contracts."""

from __future__ import annotations

from copy import deepcopy

from hmars.agents.candidate_evaluation import (
    evaluate_candidate_plans,
)
from hmars.orchestration.optimization_coordinator import (
    _bind_compromise_proposals,
    _capture_pre_reconciliation_derived_snapshots,
    _finalize_compromise_execution,
    _finalize_judge_execution_guidance_audit,
    _inject_reconciliation_rejections_into_optimization_trace,
    _merge_reconciliation_rejections_into_registry,
    _optimization_session_context,
    _project_reconciled_child_causality_to_source_ids,
    _materialize_candidate_bound_specialist_actions,
    _refresh_derived_candidate_bound_snapshots,
    _reground_parameter_evidence,
    _reconciled_judge_guidance,
    _reconcile_compromise_execution_targets,
)
from hmars.orchestration.experiment_treatment import ExperimentTreatment
from hmars.orchestration.optimization_loop import (
    _accepted_guidance_was_consumed,
    _bind_advisor_proposals,
    _build_round_proposal_causality,
    _finalize_advisor_proposal_registry,
    _guidance_change_flags,
    _optimization_profile,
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


def test_advisor_ids_are_namespaced_semantic_and_ignore_upstream_ids() -> None:
    advice = {
        "advisor_source": "real_api",
        "target_plan_id": "global_game_balanced",
        "optimization_directives": [
            {
                "proposal_id": "untrusted-a",
                "agent": "LLMOptimizationAdvisor",
                "target": "mrta",
                "parameter": "max_tasks_per_robot",
                "operation": "increase",
                "value": 1,
                "reason": "Increase capacity.",
            }
        ],
        "score_adjustments": [
            {"proposal_id": "score-a", "objective": "deadline", "delta": 0.1}
        ],
        "directives": [
            {"proposal_id": "legacy-a", "action": "increase_order_fulfillment_capacity"}
        ],
    }
    repeated = deepcopy(advice)
    repeated["optimization_directives"][0]["proposal_id"] = "untrusted-b"
    repeated["score_adjustments"][0]["proposal_id"] = "score-b"
    repeated["directives"][0]["proposal_id"] = "legacy-b"

    first = _bind_advisor_proposals(
        advice,
        run_id="run-advisor-id",
        round_number=1,
        formal_treatment=True,
    )
    second = _bind_advisor_proposals(
        repeated,
        run_id="run-advisor-id",
        round_number=1,
        formal_treatment=True,
    )

    first_directive = first["optimization_directives"][0]
    second_directive = second["optimization_directives"][0]
    assert first_directive["proposal_id"] == second_directive["proposal_id"]
    assert first_directive["proposal_id"].startswith("advisor::")
    assert first_directive["upstream_proposal_id"] == "untrusted-a"
    assert second_directive["upstream_proposal_id"] == "untrusted-b"
    assert len(first_directive["proposal_semantic_hash"]) == 64
    assert len(first["advisor_proposal_registry"]) == 1
    assert len(first["advisor_compatibility_proposal_registry"]) == 2
    changed = deepcopy(advice)
    changed["optimization_directives"][0]["value"] = 2
    changed_bound = _bind_advisor_proposals(
        changed,
        run_id="run-advisor-id",
        round_number=1,
        formal_treatment=True,
    )
    assert (
        changed_bound["optimization_directives"][0]["proposal_id"]
        != first_directive["proposal_id"]
    )


def test_advisor_id_survives_validator_causality_and_registry_lifecycle() -> None:
    candidate = _candidate()
    advice = _bind_advisor_proposals(
        {
            "advisor_source": "real_api",
            "target_plan_id": candidate["plan_id"],
            "optimization_directives": [
                {
                    "proposal_id": "ignore-me",
                    "agent": "LLMOptimizationAdvisor",
                    "target": "mrta",
                    "parameter": "max_tasks_per_robot",
                    "operation": "increase",
                    "value": 1,
                    "reason": "Increase capacity.",
                }
            ],
            "score_adjustments": [],
            "directives": [],
        },
        run_id="run-advisor-lifecycle",
        round_number=1,
        formal_treatment=False,
    )
    proposal_id = advice["optimization_directives"][0]["proposal_id"]
    profile = _optimization_profile(
        advice,
        {"observed_metrics": {"completion_rate": 0.5}},
        1,
        4,
        "run-advisor-lifecycle",
        candidate_plans=[candidate],
        current_plan=candidate,
    )
    assert profile["accepted_parameter_directives"][0]["proposal_id"] == proposal_id
    causal = _build_round_proposal_causality(
        profile,
        {
            "success": True,
            "summary": {"executed_stages": ["MRTA", "MAPF", "SCORING"]},
            "structural_action_report": {},
        },
        [
            {
                "regenerated_plan_id": "optimized",
                "score_delta": 0.1,
                "metric_deltas": {"completion_rate": 0.2},
            }
        ],
        round_number=1,
        regenerated=True,
        adopted=True,
        proposed_plan_id="optimized",
        adopted_plan_id="optimized",
    )
    assert causal[0]["proposal_id"] == proposal_id
    assert causal[0]["proposal_namespace"] == "optimization_advisor"
    assert causal[0]["accepted"] is True
    assert causal[0]["consumed"] is True
    finalized = _finalize_advisor_proposal_registry(
        advice["advisor_proposal_registry"], causal
    )
    assert finalized[0]["proposal_id"] == proposal_id
    assert finalized[0]["lifecycle_closed"] is True
    assert finalized[0]["adopted"] is True


def test_nonformal_advisor_score_and_legacy_ids_reach_validator_rows() -> None:
    candidate = _candidate()
    advice = _bind_advisor_proposals(
        {
            "advisor_source": "algorithmic_advisor",
            "target_plan_id": candidate["plan_id"],
            "optimization_directives": [],
            "score_adjustments": [
                {
                    "proposal_id": "untrusted-score",
                    "objective": "deadline_satisfaction",
                    "delta": 0.05,
                    "reason": "Improve deadline preference.",
                }
            ],
            "directives": [
                {
                    "proposal_id": "untrusted-legacy",
                    "action": "rebalance_global_robot_workload",
                    "reason": "Rebalance queues.",
                }
            ],
        },
        run_id="run-advisor-compat",
        round_number=1,
        formal_treatment=False,
    )
    expected_ids = {
        advice["score_adjustments"][0]["proposal_id"],
        advice["directives"][0]["proposal_id"],
    }
    profile = _optimization_profile(
        advice,
        {"observed_metrics": {"completion_rate": 0.5}},
        1,
        4,
        "run-advisor-compat",
        candidate_plans=[candidate],
        current_plan=candidate,
    )
    validator_ids = {
        str(row.get("proposal_id"))
        for row in [
            *profile["accepted_parameter_directives"],
            *profile["rejected_parameter_directives"],
        ]
    }
    assert expected_ids.issubset(validator_ids)


def test_changed_by_flags_require_closed_changed_causal_lifecycle() -> None:
    base = {
        "proposal_id": "advisor::run::r001::optimization_directive::hash::01",
        "proposal_origin": "optimization_advisor",
        "llm_authored": True,
        "source_agent_llm_source": "real_api",
        "accepted": True,
        "consumed": True,
        "change_observed": True,
        "adopted": True,
    }
    false_rows = [
        {**base, "proposal_id": None},
        {**base, "accepted": False},
        {**base, "consumed": False},
        {**base, "change_observed": False},
        {**base, "adopted": False},
    ]
    assert _guidance_change_flags(false_rows) == {
        "llm": False,
        "algorithmic": False,
        "agent": False,
    }
    assert _guidance_change_flags([base]) == {
        "llm": True,
        "algorithmic": False,
        "agent": False,
    }


def test_compromise_proposal_ids_are_unique_stable_and_evidence_bound() -> None:
    first = _debate()
    repeated = _debate()
    repeated["compromise_directives"][0]["evidence"]["debate_provenance"][
        "source_opinion_id"
    ] = "different-volatile-opinion-id"
    repeated["compromise_directives"][0]["evidence"][
        "source_opinion_hash"
    ] = "different-hash-caused-only-by-the-volatile-opinion-id"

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
    _bind_compromise_proposals(first)
    assert [
        item["proposal_id"]
        for item in first["compromise_proposal_registry"]
    ] == first_ids


def test_proposal_identity_ignores_untrusted_upstream_ids_and_namespaces_origin() -> None:
    round2 = _debate()
    judge = deepcopy(round2)
    for envelope in (round2, judge):
        envelope["compromise_directives"][0]["proposal_id"] = "shared"
        envelope["compromise_actions"][0]["proposal_id"] = "shared"

    _bind_compromise_proposals(round2, default_origin="native_round2")
    _bind_compromise_proposals(judge, default_origin="judge_decision")

    round2_ids = [
        item["proposal_id"]
        for item in round2["compromise_proposal_registry"]
    ]
    judge_ids = [
        item["proposal_id"] for item in judge["compromise_proposal_registry"]
    ]
    assert len(set(round2_ids)) == 2
    assert len(set(judge_ids)) == 2
    assert set(round2_ids).isdisjoint(judge_ids)
    assert all(item != "shared" for item in [*round2_ids, *judge_ids])
    assert all(
        proposal["evidence"]["upstream_proposal_id"] == "shared"
        for envelope in (round2, judge)
        for key in ("compromise_directives", "compromise_actions")
        for proposal in envelope[key]
    )
    assert all(
        row["upstream_proposal_id"] == "shared"
        for envelope in (round2, judge)
        for row in envelope["compromise_proposal_registry"]
    )


def test_g4_disables_post_judge_candidate_bound_builder() -> None:
    state = {
        "metadata": {
            "experiment_treatment": ExperimentTreatment.preset(
                "M4", debate_treatment_id="G4"
            ).model_dump(mode="json")
        }
    }
    debate = {
        "compromise_directives": [],
        "compromise_actions": [
            {
                "agent": "OrderPriorityAgent",
                "action_type": "SWAP_TASK_ORDER",
                "evidence": {"proposal_origin": "native_round2"},
            },
            {
                "agent": "RobotResourceAgent",
                "action_type": "REASSIGN_TASK",
                "evidence": {
                    "proposal_origin": (
                        "post_judge_candidate_bound_builder"
                    )
                },
            },
        ],
    }

    _materialize_candidate_bound_specialist_actions(
        state,
        debate,
        tool_chain_runner=None,
    )

    assert debate["candidate_bound_actions"] == []
    assert len(debate["compromise_actions"]) == 1
    assert debate["compromise_actions"][0]["evidence"][
        "proposal_origin"
    ] == "native_round2"
    assert debate["g4_stale_candidate_bound_action_cleanup"][
        "removed_count"
    ] == 1
    assert debate["candidate_bound_action_status"] == (
        "disabled_to_preserve_native_round2_treatment"
    )


def test_insert_charge_is_rebuilt_from_source_opinion_judge_candidate_evidence() -> None:
    source_action = {
        "agent": "ChargingResourceAgent",
        "action_type": "INSERT_CHARGE",
        "target_plan_id": "auction",
        "task_id": "auction-task",
        "robot_id": "robot-auction",
        "charging_position": {"x": 2, "y": 1},
        "target_battery": 90.0,
        "reason": "Source-candidate energy risk.",
        "evidence": {
            "selected_plan_id": "auction",
            "debate_provenance": {
                "source_agent_name": "ChargingResourceAgent",
                "source_agent_role": "charging_resource",
                "source_opinion_id": "charge-opinion",
            },
        },
    }
    debate = {
        "treatment_id": "G5",
        "plan_version": "candidate:v0",
        "recommended_candidate_id": "judge-plan",
        "compromise_status": "proposed_not_executed",
        "compromise_directives": [],
        "compromise_actions": [source_action],
        "compromise_rejections": [],
    }
    opinions = [
        {
            "opinion_id": "charge-opinion",
            "agent_name": "ChargingResourceAgent",
            "plan_id": "auction",
            "metadata": {
                "selected_plan_id": "auction",
                "candidate_evaluations": [
                    {
                        "plan_id": "judge-plan",
                        "evidence": {
                            "energy_risk_score": 0.42,
                            "energy_action_candidate": {
                                "task_id": "judge-task",
                                "robot_id": "robot-judge",
                                "charger_id": "charger-judge",
                                "charging_position": {"x": 8, "y": 3},
                                "static_path_distance": 7,
                                "selection_policy": (
                                    "nearest_registered_available_reachable_astar"
                                ),
                                "registered": True,
                                "available": True,
                                "reachable": True,
                                "target_battery": 88.0,
                                "risk_level": "low_battery",
                            },
                        },
                    }
                ],
            },
        }
    ]
    candidates = [
        {
            "plan_id": "auction",
            "assignments": [
                {"task_id": "auction-task", "robot_id": "robot-auction"}
            ],
        },
        {
            "plan_id": "judge-plan",
            "assignments": [
                {"task_id": "judge-task", "robot_id": "robot-judge"}
            ],
        },
    ]

    _reconcile_compromise_execution_targets(
        debate,
        judge_selected_candidate_id="judge-plan",
        opinions=opinions,
        candidate_plans=candidates,
    )
    _bind_compromise_proposals(debate)

    action = debate["compromise_actions"][0]
    assert action["target_plan_id"] == "judge-plan"
    assert action["task_id"] == "judge-task"
    assert action["robot_id"] == "robot-judge"
    assert action["charger_id"] == "charger-judge"
    assert action["charging_position"] == {"x": 8, "y": 3}
    assert action["source_target_plan_id"] == "auction"
    assert action["execution_target_plan_id"] == "judge-plan"
    assert action["binding_basis"] == (
        "judge_candidate_evaluation.energy_action_candidate"
    )
    assert action["binding_status"] == "reconstructed"
    assert action["evidence"]["energy_action_candidate"]["charger_id"] == (
        "charger-judge"
    )
    registry = debate["compromise_proposal_registry"][0]
    assert registry["source_target_plan_id"] == "auction"
    assert registry["execution_target_plan_id"] == "judge-plan"
    assert registry["binding_status"] == "reconstructed"
    assert action["evidence"]["proposal_id"] == registry["proposal_id"]


def test_insert_charge_binding_fails_closed_when_modern_evidence_has_no_charger_id() -> None:
    debate = {
        "compromise_directives": [],
        "compromise_actions": [
            {
                "agent": "ChargingResourceAgent",
                "action_type": "INSERT_CHARGE",
                "target_plan_id": "auction",
                "task_id": "auction-task",
                "robot_id": "robot-auction",
                "charging_position": {"x": 2, "y": 1},
                "target_battery": 90.0,
                "reason": "Source-candidate energy risk.",
                "evidence": {
                    "selected_plan_id": "auction",
                    "debate_provenance": {
                        "source_agent_name": "ChargingResourceAgent",
                        "source_opinion_id": "charge-opinion",
                    },
                },
            }
        ],
        "compromise_rejections": [],
    }
    opinions = [
        {
            "opinion_id": "charge-opinion",
            "agent_name": "ChargingResourceAgent",
            "metadata": {
                "selected_plan_id": "auction",
                "candidate_evaluations": [
                    {
                        "plan_id": "judge-plan",
                        "evidence": {
                            "energy_action_candidate": {
                                "task_id": "judge-task",
                                "robot_id": "robot-judge",
                                "charging_position": {"x": 8, "y": 3},
                                "static_path_distance": 7,
                                "selection_policy": (
                                    "nearest_registered_available_reachable_astar"
                                ),
                                "registered": True,
                                "available": True,
                                "reachable": True,
                            }
                        },
                    }
                ],
            },
        }
    ]

    _reconcile_compromise_execution_targets(
        debate,
        judge_selected_candidate_id="judge-plan",
        opinions=opinions,
        candidate_plans=[
            {
                "plan_id": "judge-plan",
                "assignments": [
                    {"task_id": "judge-task", "robot_id": "robot-judge"}
                ],
            }
        ],
    )

    assert debate["compromise_actions"] == []
    assert debate["binding_status"] == "no_executable_compromise_after_binding"
    rejection = debate["compromise_rejections"][0]
    assert rejection["reason"] == "judge_candidate_charger_id_missing"
    assert rejection["source_target_plan_id"] == "auction"
    assert rejection["execution_target_plan_id"] == "judge-plan"


def test_insert_charge_binding_fails_closed_without_judge_candidate_evidence() -> None:
    debate = {
        "compromise_directives": [],
        "compromise_actions": [
            {
                "agent": "ChargingResourceAgent",
                "action_type": "INSERT_CHARGE",
                "target_plan_id": "auction",
                "task_id": "auction-task",
                "robot_id": "robot-auction",
                "charging_position": {"x": 2, "y": 1},
                "target_battery": 90.0,
                "reason": "Source-candidate energy risk.",
                "evidence": {
                    "selected_plan_id": "auction",
                    "debate_provenance": {
                        "source_agent_name": "ChargingResourceAgent",
                        "source_opinion_id": "charge-opinion",
                    },
                },
            }
        ],
        "compromise_rejections": [],
    }
    opinions = [
        {
            "opinion_id": "charge-opinion",
            "agent_name": "ChargingResourceAgent",
            "metadata": {
                "selected_plan_id": "auction",
                "candidate_evaluations": [
                    {"plan_id": "judge-plan", "evidence": {}}
                ],
            },
        }
    ]

    _reconcile_compromise_execution_targets(
        debate,
        judge_selected_candidate_id="judge-plan",
        opinions=opinions,
        candidate_plans=[
            {
                "plan_id": "judge-plan",
                "assignments": [
                    {"task_id": "judge-task", "robot_id": "robot-judge"}
                ],
            }
        ],
    )

    assert debate["compromise_actions"] == []
    assert debate["binding_status"] == "no_executable_compromise_after_binding"
    rejection = debate["compromise_rejections"][0]
    assert rejection["reason"] == (
        "judge_candidate_energy_action_candidate_missing"
    )
    assert rejection["source_target_plan_id"] == "auction"
    assert rejection["execution_target_plan_id"] == "judge-plan"
    assert rejection["binding_status"].startswith("rejected:")


def test_non_reconstructable_structural_action_is_not_retargeted_by_id_only() -> None:
    debate = {
        "compromise_directives": [],
        "compromise_actions": [
            {
                "agent": "RobotResourceAgent",
                "action_type": "SET_MAPF_PRIORITY",
                "target_plan_id": "source-plan",
                "robot_id": "robot-1",
                "priority": 5,
                "reason": "Candidate-specific bottleneck.",
                "evidence": {"selected_plan_id": "source-plan"},
            }
        ],
    }

    _reconcile_compromise_execution_targets(
        debate,
        judge_selected_candidate_id="judge-plan",
        opinions=[],
        candidate_plans=[
            {
                "plan_id": "judge-plan",
                "assignments": [{"task_id": "task-1", "robot_id": "robot-1"}],
            }
        ],
    )

    assert debate["compromise_actions"] == []
    assert debate["compromise_rejections"][0]["reason"] == (
        "candidate_specific_action_cannot_be_retargeted_without_candidate_evidence"
    )


def test_matching_source_action_is_explicitly_bound_not_left_as_wildcard() -> None:
    debate = {
        "compromise_directives": [],
        "compromise_actions": [
            {
                "agent": "OrderPriorityAgent",
                "action_type": "SWAP_TASK_ORDER",
                "task_id": "task-1",
                "other_task_id": "task-2",
                "robot_id": "robot-1",
                "reason": "Repair a deadline inversion on the selected plan.",
                "evidence": {
                    "selected_plan_id": "judge-plan",
                    "debate_provenance": {
                        "source_agent_name": "OrderPriorityAgent",
                        "source_opinion_id": "order-opinion",
                    },
                },
            }
        ],
    }

    _reconcile_compromise_execution_targets(
        debate,
        judge_selected_candidate_id="judge-plan",
        opinions=[
            {
                "opinion_id": "order-opinion",
                "agent_name": "OrderPriorityAgent",
                "plan_id": "judge-plan",
                "metadata": {"selected_plan_id": "judge-plan"},
            }
        ],
        candidate_plans=[
            {
                "plan_id": "judge-plan",
                "assignments": [
                    {"task_id": "task-1", "robot_id": "robot-1"},
                    {"task_id": "task-2", "robot_id": "robot-1"},
                ],
            }
        ],
    )

    assert debate["compromise_rejections"] == []
    action = debate["compromise_actions"][0]
    assert action["target_plan_id"] == "judge-plan"
    assert action["source_target_plan_id"] == "judge-plan"
    assert action["execution_target_plan_id"] == "judge-plan"


def test_candidate_bound_specialist_actions_enter_compromise_before_registry() -> None:
    class CachedPlanningRunner:
        def cache_snapshot(self) -> dict:
            return {
                "state": {
                    "robots": [
                        {
                            "robot_id": "r1",
                            "position": {"x": 0, "y": 0},
                            "battery": 90,
                            "max_payload": 20,
                            "status": "idle",
                        },
                        {
                            "robot_id": "r2",
                            "position": {"x": 5, "y": 0},
                            "battery": 90,
                            "max_payload": 20,
                            "status": "idle",
                        },
                    ]
                }
            }

    tasks = [
        {
            "task_id": "t1",
            "order_id": "o1",
            "pickup_location": {"x": 1, "y": 0},
            "delivery_location": {"x": 2, "y": 0},
            "required_payload": 1,
            "priority": 2,
            "deadline": 100,
        },
        {
            "task_id": "t2",
            "order_id": "o2",
            "pickup_location": {"x": 1, "y": 0},
            "delivery_location": {"x": 2, "y": 0},
            "required_payload": 1,
            "priority": 8,
            "deadline": 8,
        },
        {
            "task_id": "t3",
            "order_id": "o3",
            "pickup_location": {"x": 1, "y": 0},
            "delivery_location": {"x": 2, "y": 0},
            "required_payload": 1,
            "priority": 3,
            "deadline": 100,
        },
    ]
    plan = {
        "plan_id": "judge-plan",
        "strategy_name": "ortools_cp_sat",
        "assignments": [
            {
                "task_id": task["task_id"],
                "order_id": task["order_id"],
                "robot_id": "r1",
                "planned_start_time": index * 10,
                "planned_end_time": index * 10 + 10,
                "status": "assigned",
            }
            for index, task in enumerate(tasks)
        ],
        "robot_schedules": [
            {"robot_id": "r1", "task_sequence": ["t1", "t2", "t3"]},
            {"robot_id": "r2", "task_sequence": []},
        ],
        "metrics": {
            "hard_constraint_feasible": True,
            "hard_violation_count": 0,
            "canonical_score": 0.8,
            "game_total_score": 0.8,
            "deadline_satisfaction_score": 0.5,
            "game_deadline_satisfaction_score": 0.5,
            "load_balance_score": 0.6,
            "game_load_balance_score": 0.6,
            "assigned_task_count": 3,
            "unassigned_task_count": 0,
            "robot_count": 2,
            "active_robot_count": 1,
            "assignment_distribution": {"r1": 3, "r2": 0},
        },
    }
    deadline_evaluation = evaluate_candidate_plans([plan], "deadline")[0]
    load_evaluation = evaluate_candidate_plans([plan], "load_balance")[0]
    state = {
        "judge_selected_candidate_id": "judge-plan",
        "judge_decision": {"selected_plan_id": "judge-plan"},
        "candidate_plans": [plan],
        "tasks": tasks,
        "a2a_opinions": [
            {
                "opinion_id": "order-opinion",
                "agent_name": "OrderPriorityAgent",
                "plan_id": "order-local-plan",
                "position": "support",
                "confidence": 0.8,
                "metadata": {
                    "selected_plan_id": "order-local-plan",
                    "llm_source": "real_api",
                    "candidate_evaluations": [deadline_evaluation],
                },
            },
            {
                "opinion_id": "robot-opinion",
                "agent_name": "RobotResourceAgent",
                "plan_id": "load-local-plan",
                "position": "suggest",
                "confidence": 0.8,
                "metadata": {
                    "selected_plan_id": "load-local-plan",
                    "llm_source": "real_api",
                    "candidate_evaluations": [load_evaluation],
                },
            },
        ],
        "metadata": {"experiment_treatment": "M4"},
    }
    debate = {"compromise_actions": [], "compromise_directives": []}

    _materialize_candidate_bound_specialist_actions(
        state,
        debate,
        tool_chain_runner=CachedPlanningRunner(),
    )
    _reconcile_compromise_execution_targets(
        debate,
        judge_selected_candidate_id="judge-plan",
        opinions=state["a2a_opinions"],
        candidate_plans=[plan],
    )
    _bind_compromise_proposals(debate)

    assert debate["candidate_bound_action_status"] == (
        "proposed_for_full_validation"
    ), debate
    assert debate["compromise_status"] == "proposed_not_executed"
    assert {item["action_type"] for item in debate["compromise_actions"]} == {
        "SWAP_TASK_ORDER",
        "REASSIGN_TASK",
    }
    assert all(
        item["target_plan_id"] == "judge-plan"
        for item in debate["compromise_actions"]
    )
    assert all(
        item["evidence"]["debate_provenance"]["source_agent_role"]
        in {"order_priority", "robot_resource"}
        for item in debate["compromise_actions"]
    )
    assert len(debate["compromise_proposal_registry"]) == 2


def test_derived_snapshots_follow_post_reconciliation_execution_identity() -> None:
    debate = {
        "treatment_id": "G5",
        "plan_version": "candidate:v0",
        "recommended_candidate_id": "judge-plan",
        "compromise_status": "proposed_not_executed",
        "compromise_directives": [],
        "compromise_actions": [
            {
                "agent": "OrderPriorityAgent",
                "action_type": "SWAP_TASK_ORDER",
                "target_plan_id": "judge-plan",
                "task_id": "task-1",
                "other_task_id": "task-2",
                "robot_id": "robot-1",
                "reason": "Repair the selected candidate's deadline order.",
                "evidence": {
                    "selected_plan_id": "judge-plan",
                    "proposal_origin": (
                        "post_judge_candidate_bound_builder"
                    ),
                    "debate_provenance": {
                        "materialization_stage": (
                            "post_judge_candidate_bound_action_builder"
                        )
                    },
                },
            }
        ],
    }
    target_plan = {
        "plan_id": "judge-plan",
        "assignments": [
            {"task_id": "task-1", "robot_id": "robot-1"},
            {"task_id": "task-2", "robot_id": "robot-1"},
        ],
    }

    _bind_compromise_proposals(debate, default_origin="native_round2")
    _capture_pre_reconciliation_derived_snapshots(debate)
    source_id = debate[
        "pre_reconciliation_derived_candidate_bound_proposals"
    ][0]["proposal_id"]
    _reconcile_compromise_execution_targets(
        debate,
        judge_selected_candidate_id="judge-plan",
        opinions=[],
        candidate_plans=[target_plan],
    )
    _bind_compromise_proposals(debate, default_origin="native_round2")
    _merge_reconciliation_rejections_into_registry(debate)
    _refresh_derived_candidate_bound_snapshots(debate)

    execution_id = debate["compromise_actions"][0]["proposal_id"]
    assert execution_id != source_id
    assert debate["compromise_actions"][0]["parent_proposal_id"] == source_id
    assert debate["compromise_actions"][0]["evidence"][
        "parent_proposal_id"
    ] == source_id
    assert debate["compromise_proposal_registry"][0][
        "parent_proposal_id"
    ] == source_id
    assert {
        item["proposal_id"]
        for item in debate[
            "pre_reconciliation_derived_candidate_bound_proposals"
        ]
    } == {source_id}
    assert {
        item["proposal_id"]
        for item in debate[
            "pre_reconciliation_derived_candidate_bound_proposal_registry"
        ]
    } == {source_id}
    assert {
        item["proposal_id"]
        for item in debate["derived_candidate_bound_proposals"]
    } == {execution_id}
    assert {
        item["proposal_id"]
        for item in debate[
            "derived_candidate_bound_proposal_registry"
        ]
    } == {execution_id}

    trace = {
        "rounds": [
            {
                "round": 1,
                "proposal_causality": [
                    {
                        "proposal_id": execution_id,
                        "accepted": True,
                        "consumed": True,
                        "change_observed": True,
                        "adopted": False,
                        "causal_status": "observed_direct_change_not_adopted",
                    }
                ],
            }
        ]
    }
    _finalize_compromise_execution(
        debate,
        {"best_plan": target_plan, "optimization_trace": trace},
    )
    _refresh_derived_candidate_bound_snapshots(debate)

    assert debate["compromise_status"] == "executed_not_adopted"
    assert debate["derived_candidate_bound_proposal_registry"][0][
        "final_causal_status"
    ] == "observed_joint_change_not_adopted"
    assert debate["derived_candidate_bound_proposals"][0][
        "proposal_id"
    ] == execution_id


def test_native_binding_projects_to_immediate_source_not_untrusted_upstream() -> None:
    debate = {
        "treatment_id": "G4",
        "plan_version": "candidate:v0",
        "recommended_candidate_id": "judge-plan",
        "compromise_directives": [],
        "compromise_actions": [
            {
                "agent": "TrafficSafetyAgent",
                "proposal_id": "untrusted-llm-id",
                "action_type": "SET_MAPF_PRIORITY",
                "target_plan_id": "judge-plan",
                "robot_id": "robot-1",
                "priority": 5,
                "evidence": {
                    "selected_plan_id": "judge-plan",
                    "proposal_origin": "native_round2",
                },
            }
        ],
    }
    target_plan = {
        "plan_id": "judge-plan",
        "assignments": [{"task_id": "task-1", "robot_id": "robot-1"}],
        "robot_schedules": [{"robot_id": "robot-1"}],
    }

    _bind_compromise_proposals(debate, default_origin="native_round2")
    source_id = debate["compromise_actions"][0]["proposal_id"]
    assert source_id != "untrusted-llm-id"
    _reconcile_compromise_execution_targets(
        debate,
        judge_selected_candidate_id="judge-plan",
        opinions=[],
        candidate_plans=[target_plan],
    )
    _bind_compromise_proposals(debate, default_origin="native_round2")
    child_id = debate["compromise_actions"][0]["proposal_id"]
    registry = debate["compromise_proposal_registry"][0]
    assert child_id != source_id
    assert registry["parent_proposal_id"] == source_id
    assert registry["upstream_proposal_id"] == "untrusted-llm-id"

    trace = {
        "rounds": [
            {
                "round": 1,
                "proposal_causality": [
                    {
                        "proposal_id": child_id,
                        "accepted": True,
                        "consumed": True,
                        "change_observed": True,
                        "adopted": False,
                        "causal_status": "observed_direct_change_not_adopted",
                    }
                ],
            }
        ]
    }
    _project_reconciled_child_causality_to_source_ids(debate, trace)

    projected_ids = {
        item["proposal_id"]
        for item in trace["rounds"][0]["proposal_causality"]
    }
    assert projected_ids == {source_id, child_id}
    assert "untrusted-llm-id" not in projected_ids


def test_rejected_derived_snapshot_keeps_declaration_and_terminal_registry() -> None:
    debate = {
        "treatment_id": "G5",
        "plan_version": "candidate:v0",
        "recommended_candidate_id": "judge-plan",
        "compromise_status": "proposed_not_executed",
        "compromise_directives": [],
        "compromise_actions": [
            {
                "agent": "RobotResourceAgent",
                "action_type": "SET_MAPF_PRIORITY",
                "target_plan_id": "source-plan",
                "robot_id": "robot-1",
                "priority": 5,
                "reason": "Candidate-specific priority proposal.",
                "evidence": {
                    "selected_plan_id": "source-plan",
                    "proposal_origin": (
                        "post_judge_candidate_bound_builder"
                    ),
                    "debate_provenance": {
                        "materialization_stage": (
                            "post_judge_candidate_bound_action_builder"
                        )
                    },
                },
            }
        ],
    }
    target_plan = {
        "plan_id": "judge-plan",
        "assignments": [{"task_id": "task-1", "robot_id": "robot-1"}],
        "robot_schedules": [{"robot_id": "robot-1"}],
    }

    _bind_compromise_proposals(debate, default_origin="native_round2")
    _capture_pre_reconciliation_derived_snapshots(debate)
    source_id = debate[
        "pre_reconciliation_derived_candidate_bound_proposals"
    ][0]["proposal_id"]
    _reconcile_compromise_execution_targets(
        debate,
        judge_selected_candidate_id="judge-plan",
        opinions=[],
        candidate_plans=[target_plan],
    )
    _bind_compromise_proposals(debate, default_origin="native_round2")
    _merge_reconciliation_rejections_into_registry(debate)
    _refresh_derived_candidate_bound_snapshots(debate)

    assert debate["compromise_actions"] == []
    assert {
        item["proposal_id"]
        for item in debate[
            "derived_candidate_bound_proposal_registry"
        ]
    } == {source_id}
    assert {
        item["proposal_id"]
        for item in debate["derived_candidate_bound_proposals"]
    } == {source_id}
    assert debate["derived_candidate_bound_proposal_registry"][0][
        "final_causal_status"
    ] == "rejected_target_reconciliation"
    assert debate["derived_candidate_bound_proposals"][0][
        "binding_status"
    ].startswith("rejected:")

    trace: dict = {"rounds": []}
    _inject_reconciliation_rejections_into_optimization_trace(debate, trace)
    _finalize_compromise_execution(
        debate,
        {"best_plan": target_plan, "optimization_trace": trace},
    )
    _refresh_derived_candidate_bound_snapshots(debate)

    assert debate["compromise_status"] == "rejected_before_execution"
    assert debate["derived_candidate_bound_proposal_registry"][0][
        "final_causal_status"
    ] == "rejected_target_reconciliation"
    assert trace["rounds"][0]["proposal_causality"][0][
        "proposal_id"
    ] == source_id


def test_judge_structural_guidance_cannot_bypass_guarded_candidate_binding() -> None:
    decision = {
        "llm_selected_plan_id": "unsafe",
        "selected_plan_id": "safe",
        "decision_source": "real_api",
        "candidate_evaluations": [
            {"plan_id": "unsafe", "evidence": {}},
            {"plan_id": "safe", "evidence": {}},
        ],
        "optimization_actions": [
            {
                "agent": "JudgeAgent",
                "action_type": "SET_MAPF_PRIORITY",
                "target_plan_id": "unsafe",
                "robot_id": "robot-1",
                "priority": 5,
                "reason": "Prefer the requested robot.",
                "evidence": {"selected_plan_id": "unsafe"},
            }
        ],
    }
    candidates = [
        {
            "plan_id": plan_id,
            "assignments": [
                {"task_id": "task-1", "robot_id": "robot-1"}
            ],
            "robot_schedules": [{"robot_id": "robot-1"}],
        }
        for plan_id in ("unsafe", "safe")
    ]

    directives, actions, audit = _reconciled_judge_guidance(
        decision,
        judge_selected_candidate_id="safe",
        opinions=[],
        candidate_plans=candidates,
    )

    assert directives == []
    assert actions == []
    assert audit["status"] == "no_executable_compromise_after_binding"
    assert audit["rejections"][0]["reason"] == (
        "candidate_specific_action_cannot_be_retargeted_without_candidate_evidence"
    )
    assert audit["proposal_registry"][0]["final_causal_status"] == (
        "rejected_target_reconciliation"
    )


def test_judge_guidance_bound_to_guarded_candidate_remains_executable() -> None:
    decision = {
        "llm_selected_plan_id": "safe",
        "selected_plan_id": "safe",
        "decision_source": "real_api",
        "candidate_evaluations": [{"plan_id": "safe", "evidence": {}}],
        "optimization_actions": [
            {
                "agent": "JudgeAgent",
                "action_type": "SET_MAPF_PRIORITY",
                "target_plan_id": "safe",
                "robot_id": "robot-1",
                "priority": 5,
                "reason": "Prefer the evidenced robot.",
                "evidence": {"selected_plan_id": "safe"},
            }
        ],
    }
    _, actions, audit = _reconciled_judge_guidance(
        decision,
        judge_selected_candidate_id="safe",
        opinions=[],
        candidate_plans=[
            {
                "plan_id": "safe",
                "assignments": [
                    {"task_id": "task-1", "robot_id": "robot-1"}
                ],
                "robot_schedules": [{"robot_id": "robot-1"}],
            }
        ],
    )

    assert actions[0]["target_plan_id"] == "safe"
    assert actions[0]["evidence"]["proposal_origin"] == "judge_decision"
    assert actions[0]["evidence"]["llm_authored"] is True
    assert audit["status"] == "bound_to_judge_candidate"


def test_judge_guidance_audit_lifecycle_closes_against_trace() -> None:
    audit = {
        "status": "bound_to_judge_candidate",
        "proposal_registry": [
            {
                "proposal_id": "judge-proposal-1",
                "binding_status": "bound",
                "accepted": False,
                "consumed": False,
                "changed": False,
                "adopted": False,
                "final_causal_status": "proposed_not_evaluated",
            }
        ],
        "rejections": [],
    }
    trace = {
        "rounds": [
            {
                "round": 1,
                "proposal_causality": [
                    {
                        "proposal_id": "judge-proposal-1",
                        "accepted": True,
                        "consumed": True,
                        "change_observed": True,
                        "adopted": True,
                        "causal_status": "adopted_with_observed_change",
                    }
                ],
            }
        ]
    }

    finalized = _finalize_judge_execution_guidance_audit(audit, trace)

    assert finalized["lifecycle_closed"] is True
    assert finalized["status"] == "executed_adopted"
    row = finalized["proposal_registry"][0]
    assert row["accepted"] is True
    assert row["consumed"] is True
    assert row["changed"] is True
    assert row["adopted"] is True
    assert row["final_causal_status"] == (
        "adopted_with_observed_joint_change"
    )
    assert finalized["proposal_causality"][0]["round"] == 1


def test_judge_guidance_audit_without_trace_remains_explicitly_open() -> None:
    audit = {
        "status": "bound_to_judge_candidate",
        "proposal_registry": [
            {
                "proposal_id": "judge-proposal-unreceived",
                "binding_status": "bound",
                "final_causal_status": "proposed_not_evaluated",
            }
        ],
        "rejections": [],
    }

    finalized = _finalize_judge_execution_guidance_audit(
        audit, {"rounds": []}
    )

    assert finalized["lifecycle_closed"] is False
    assert finalized["status"] == (
        "incomplete_not_received_by_optimization_loop"
    )
    assert finalized["proposal_registry"][0]["lifecycle_closed"] is False
    assert finalized["proposal_registry"][0]["final_causal_status"] == (
        "not_received_by_optimization_loop"
    )


def test_parameter_reground_preserves_authorship_and_execution_provenance() -> None:
    proposal = {
        "agent": "JudgeAgent",
        "target": "traffic",
        "parameter": "critical_conflict_threshold",
        "operation": "decrease",
        "value": 1,
        "reason": "Candidate-bound traffic control.",
        "evidence": {
            "execution_provenance": {
                "source_agent_name": "JudgeAgent",
                "source_agent_role": "judge",
                "materialization_stage": "post_judge_execution_binding",
            },
            "proposal_origin": "judge_decision",
            "authorship": "judge_execution_guidance",
            "llm_authored": True,
            "source_agent_llm_source": "real_api",
        },
    }

    rebuilt = _reground_parameter_evidence(
        proposal,
        target_evaluation={
            "plan_id": "guarded",
            "evidence": {"traffic_conflict_count": 2},
        },
        execution_target_plan_id="guarded",
    )

    evidence = rebuilt["evidence"]
    assert evidence["selected_plan_id"] == "guarded"
    assert evidence["traffic_conflict_count"] == 2
    assert evidence["proposal_origin"] == "judge_decision"
    assert evidence["authorship"] == "judge_execution_guidance"
    assert evidence["llm_authored"] is True
    assert evidence["source_agent_llm_source"] == "real_api"
    assert evidence["execution_provenance"]["source_agent_role"] == "judge"


def test_reconstructed_child_outcome_is_projected_to_round2_source_id() -> None:
    debate = {
        "compromise_proposal_registry": [
            {
                "proposal_id": "child",
                "parent_proposal_id": "source",
                "proposal_origin": "native_round2",
            }
        ]
    }
    trace = {
        "rounds": [
            {
                "round": 1,
                "proposal_causality": [
                    {
                        "proposal_id": "child",
                        "accepted": True,
                        "consumed": True,
                        "change_observed": True,
                        "adopted": True,
                        "causal_status": "adopted_with_observed_change",
                    }
                ],
            }
        ]
    }

    _project_reconciled_child_causality_to_source_ids(debate, trace)

    rows = trace["rounds"][0]["proposal_causality"]
    source = next(item for item in rows if item["proposal_id"] == "source")
    assert source["execution_child_proposal_id"] == "child"
    assert source["accepted"] is True
    assert source["adopted"] is True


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
                    {
                        **action,
                        "applied_plan_id": "global_game_balanced",
                        "individual_plan_change_observed": True,
                    }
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
    assert rows[0]["change_attribution"] == (
        "direct_sequential_structural_change"
    )
    assert rows[0]["individual_causal_effect_proven"] is False
    assert rows[0]["individual_plan_change_proven"] is True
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
