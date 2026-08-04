"""Tests for executable M0--M4 and role-ablation controls."""

from __future__ import annotations

from dataclasses import asdict

import pytest

from hmars.a2a import A2AMessageBus
from hmars.agents.dispatcher_agent import DispatcherAgent
from hmars.algorithms.game_scoring import GameScoringConfig
from hmars.llm import AgentLLMService
from hmars.mcp_tools.tool_registry import ToolRegistry
from hmars.orchestration.experiment_treatment import ExperimentTreatment
from hmars.orchestration.graph_state import create_initial_state
from hmars.orchestration.optimization_loop import (
    _filter_opinions_for_treatment,
    _optimization_profile,
)
from hmars.orchestration.optimization_coordinator import (
    _finalize_compromise_execution,
)


def test_m0_to_m4_presets_have_distinct_executable_semantics() -> None:
    m0 = ExperimentTreatment.preset("M0")
    m1 = ExperimentTreatment.preset("M1")
    m2 = ExperimentTreatment.preset("M2")
    m3 = ExperimentTreatment.preset("M3")
    m4 = ExperimentTreatment.preset("M4")

    assert m0.enabled_agent_roles == ()
    assert m0.max_optimization_rounds == 0
    assert m0.strict_role_ablation is True
    assert m1.enabled_agent_roles == ("dispatcher",)
    assert m1.optimization_advisor_enabled is False
    assert m1.directive_execution_enabled is True
    assert m1.structural_actions_enabled is True
    assert m1.regeneration_enabled is True
    assert m2.directive_execution_enabled is False
    assert m2.multi_candidate_evaluation is True
    assert m3.directive_execution_enabled is True
    assert m3.structural_actions_enabled is False
    assert m4.structural_actions_enabled is True
    assert all(
        treatment.freeze_evaluation_weights
        for treatment in (m0, m1, m2, m3, m4)
    )


def test_role_ablation_filters_opinions_before_optimization_input() -> None:
    treatment = ExperimentTreatment.preset(
        "M4",
        ablate_roles=("traffic_safety",),
    )
    opinions = [
        {"agent_name": "TrafficSafetyAgent", "role": "traffic_safety"},
        {"agent_name": "ChargingResourceAgent", "role": "charging_resource"},
    ]

    filtered = _filter_opinions_for_treatment(opinions, treatment)

    assert [item["role"] for item in filtered] == ["charging_resource"]
    assert "traffic_safety" not in treatment.enabled_agent_roles


def test_role_ablation_filters_each_aggregated_compromise_proposal() -> None:
    treatment = ExperimentTreatment.preset(
        "M4",
        ablate_roles=("traffic_safety",),
        debate_treatment_id="G4",
    )

    def proposal(agent_name: str, role: str, parameter: str) -> dict:
        provenance = {
            "source_agent_name": agent_name,
            "source_agent_role": role,
            "source_opinion_id": f"opinion-{role}",
        }
        return {
            "agent": agent_name,
            "target": "traffic" if role == "traffic_safety" else "charging",
            "parameter": parameter,
            "operation": "increase",
            "value": 1,
            "reason": "test",
            "debate_provenance": provenance,
            "evidence": {"debate_provenance": provenance},
        }

    compromise = {
        "agent_name": "A2ADebateCoordinator",
        "objective": "multi_agent_compromise",
        "metadata": {
            "optimization_directives": [
                proposal(
                    "TrafficSafetyAgent",
                    "traffic_safety",
                    "critical_conflict_threshold",
                ),
                proposal(
                    "ChargingResourceAgent",
                    "charging_resource",
                    "reserve_battery",
                ),
            ],
            "optimization_actions": [],
        },
    }

    filtered = _filter_opinions_for_treatment([compromise], treatment)

    assert len(filtered) == 1
    metadata = filtered[0]["metadata"]
    assert [
        item["agent"] for item in metadata["optimization_directives"]
    ] == ["ChargingResourceAgent"]
    audit = metadata["compromise_execution_filter"]
    assert audit["accepted_directive_count"] == 1
    assert audit["rejected_proposals"] == [
        {
            "proposal_kind": "optimization_directives",
            "proposal_index": 0,
            "source_agent_name": "TrafficSafetyAgent",
            "source_agent_role": "traffic_safety",
            "source_opinion_id": "opinion-traffic_safety",
            "reason": "source_role_disabled_by_experiment_treatment",
        }
    ]


def test_compromise_does_not_execute_when_directive_execution_is_disabled() -> None:
    treatment = ExperimentTreatment.preset("M4", debate_treatment_id="G3")
    provenance = {
        "source_agent_name": "TrafficSafetyAgent",
        "source_agent_role": "traffic_safety",
        "source_opinion_id": "opinion-traffic",
    }
    compromise = {
        "agent_name": "A2ADebateCoordinator",
        "objective": "multi_agent_compromise",
        "metadata": {
            "optimization_directives": [
                {
                    "agent": "TrafficSafetyAgent",
                    "target": "traffic",
                    "parameter": "critical_conflict_threshold",
                    "operation": "decrease",
                    "value": 1,
                    "reason": "test",
                    "debate_provenance": provenance,
                }
            ]
        },
    }

    assert treatment.directive_execution_enabled is False
    assert _filter_opinions_for_treatment([compromise], treatment) == []


@pytest.mark.parametrize(
    "treatment",
    [
        ExperimentTreatment.preset("M0"),
        ExperimentTreatment.preset("M2"),
        ExperimentTreatment.preset("M4", debate_treatment_id="G0"),
        ExperimentTreatment.preset("M4", debate_treatment_id="G2"),
    ],
    ids=("M0", "M2", "G0", "G2"),
)
def test_non_executable_treatments_reject_contextual_directives_fail_closed(
    treatment: ExperimentTreatment,
) -> None:
    candidate = {
        "plan_id": "traffic-risk",
        "strategy_name": "game_balanced",
        "metrics": {"traffic_conflict_count": 3},
    }
    profile = _optimization_profile(
        {
            "optimization_directives": [
                {
                    "agent": "TrafficSafetyAgent",
                    "target": "traffic",
                    "parameter": "critical_conflict_threshold",
                    "operation": "decrease",
                    "value": 1,
                    "reason": "Observed conflicts require escalation.",
                    "evidence": {"selected_plan_id": "traffic-risk"},
                }
            ]
        },
        {"observed_metrics": {"traffic_conflict_count": 3}},
        1,
        20,
        f"run-{treatment.treatment_id}-{treatment.debate_treatment_id}",
        treatment,
        candidate_plans=[candidate],
        current_plan=candidate,
    )

    assert profile["accepted_parameter_directives"] == []
    assert profile["traffic_parameters"]["critical_conflict_threshold"] == 3
    row = profile["rejected_parameter_directives"][0]
    assert row["rejected_reason"] == "directive_execution_disabled_by_treatment"
    assert row["applicability"] == "rejected"
    assert row["applicability_reason"] == "experiment_treatment_isolation"
    assert row["consumed_by"] == ["TrafficService"]


def test_frozen_experiment_evaluator_rejects_score_weight_changes() -> None:
    treatment = ExperimentTreatment.preset("M4")
    advice = {
        "optimization_directives": [
            {
                "agent": "TrafficSafetyAgent",
                "target": "game_scoring",
                "parameter": "traffic_safety_weight",
                "operation": "increase",
                "value": 0.2,
                "reason": "Do not allow this to change the experimental ruler.",
            }
        ],
        "optimization_actions": [
            {
                "agent": "TrafficSafetyAgent",
                "action_type": "SET_MAPF_PRIORITY",
                "target_plan_id": "p1",
                "robot_id": "r1",
                "priority": 10,
                "reason": "Change the algorithm, not the evaluator.",
            }
        ],
    }

    profile = _optimization_profile(
        advice,
        {"observed_metrics": {}},
        1,
        20,
        "run-research",
        treatment,
    )

    assert profile["evaluation_weights_frozen"] is True
    assert profile["scoring_weights"] == asdict(GameScoringConfig())
    assert any(
        item["rejected_reason"] == "evaluation_weight_frozen"
        for item in profile["rejected_parameter_directives"]
    )
    assert profile["structural_actions"][0]["action_type"] == "SET_MAPF_PRIORITY"
    assert profile["evaluate_all_candidates"] is True
    assert profile["strict_solver"] is True


def test_m3_rejects_structural_actions_instead_of_silently_applying_them() -> None:
    profile = _optimization_profile(
        {
            "optimization_actions": [
                {
                    "agent": "RobotResourceAgent",
                    "action_type": "REASSIGN_TASK",
                    "target_plan_id": "p1",
                    "task_id": "t1",
                    "to_robot_id": "r2",
                    "reason": "M3 is parameter-only.",
                }
            ]
        },
        {"observed_metrics": {}},
        1,
        20,
        "run-m3",
        ExperimentTreatment.preset("M3"),
    )

    assert profile["structural_actions"] == []
    assert (
        profile["rejected_structural_actions"][0]["rejected_reason"]
        == "structural_actions_disabled_by_treatment"
    )


class _CapturingChain:
    def __init__(self):
        self.kwargs = {}

    def run_full_scheduling_chain(self, **kwargs):
        self.kwargs = kwargs
        plan = {
            "plan_id": "p0",
            "strategy_name": "baseline",
            "assignments": [],
            "metrics": {
                "game_total_score": 0.5,
                "assigned_task_count": 0,
                "unassigned_task_count": 0,
            },
        }
        return {
            "success": True,
            "steps": [],
            "best_plan": plan,
            "scored_plans": [plan],
            "tasks": [],
            "summary": {
                "best_plan_id": "p0",
                "best_strategy": "baseline",
                "best_score": 0.5,
            },
            "game_scoring_summary": {},
            "rule_rag_summary": {},
        }


class _FailingCapturingChain:
    def run_full_scheduling_chain(self, **kwargs):
        return {
            "success": False,
            "failed_tool_name": "task_allocator_tool",
            "steps": [
                {
                    "tool_name": "task_allocator_tool",
                    "success": False,
                    "error": "strict solver unavailable",
                }
            ],
        }


def test_dispatcher_executes_algorithm_but_skips_agent_llm_in_m0() -> None:
    chain = _CapturingChain()
    agent = DispatcherAgent(
        AgentLLMService(),
        ToolRegistry(),
        chain,
        A2AMessageBus(),
    )
    state = create_initial_state("data/sample", "test")
    state["metadata"]["experiment_treatment"] = (
        ExperimentTreatment.preset("M0").model_copy(
            update={"strict_solver": False}
        ).model_dump(mode="json")
    )

    updated = agent.run(state)

    assert chain.kwargs["optimization_profile"]["evaluate_all_candidates"] is True
    assert updated["best_plan"]["plan_id"] == "p0"
    assert updated["a2a_opinions"] == []
    assert (
        updated["agent_llm_sources"]["DispatcherAgent"]
        == "disabled_by_experiment_treatment"
    )
    assert (
        updated["metadata"]["observed_role_ablation"]["dispatcher"]
        == "algorithm_stage_executed_agent_llm_skipped"
    )


def test_dispatcher_failure_does_not_leak_llm_call_into_m0() -> None:
    service = AgentLLMService()
    agent = DispatcherAgent(
        service,
        ToolRegistry(),
        _FailingCapturingChain(),
        A2AMessageBus(),
    )
    state = create_initial_state("data/sample", "test")
    state["metadata"]["experiment_treatment"] = (
        ExperimentTreatment.preset("M0").model_dump(mode="json")
    )

    updated = agent.run(state)

    assert service.trace_logger.get_records() == []
    assert "strict solver unavailable" in updated["errors"][0]
    assert (
        updated["metadata"]["observed_role_ablation"]["dispatcher"]
        == "algorithm_stage_failed_agent_llm_skipped"
    )
    assert (
        updated["agent_llm_sources"]["DispatcherAgent"]
        == "disabled_by_experiment_treatment"
    )


def test_debate_treatment_defaults_to_production_g5_and_can_be_overridden() -> None:
    assert ExperimentTreatment.preset("M4").debate_treatment_id == "G5"
    assert (
        ExperimentTreatment.preset("M4", debate_treatment_id="G2")
        .debate_treatment_id
        == "G2"
    )
    assert ExperimentTreatment.preset("M0").debate_treatment_id == "G0"


def test_g0_g4_are_real_cumulative_execution_ablations() -> None:
    g0 = ExperimentTreatment.preset("M4", debate_treatment_id="G0")
    g3 = ExperimentTreatment.preset("M4", debate_treatment_id="G3")
    g4 = ExperimentTreatment.preset("M4", debate_treatment_id="G4")
    g5 = ExperimentTreatment.preset("M4", debate_treatment_id="G5")

    assert g0.max_optimization_rounds == 0
    assert g0.regeneration_enabled is False
    assert g3.directive_execution_enabled is False
    assert g3.optimization_advisor_enabled is False
    assert g4.directive_execution_enabled is True
    assert g4.structural_actions_enabled is True
    assert g4.optimization_advisor_enabled is False
    assert g5.optimization_advisor_enabled is True
    assert g5.structural_actions_enabled is True


def test_g4_compromise_generation_and_final_execution_states_are_distinct() -> None:
    debate = {
        "treatment_id": "G4",
        "compromise_status": "proposed_not_executed",
    }

    _finalize_compromise_execution(
        debate,
        {
            "best_plan": {"plan_id": "regenerated-plan"},
            "optimization_trace": {
                "rounds": [
                    {"round": 0, "adopted": False},
                    {"round": 1, "adopted": True},
                ]
            },
        },
    )

    assert debate["compromise_generation_status"] == "proposed_not_executed"
    assert debate["compromise_status"] == "executed_adopted"
    assert debate["compromise_execution_status"] == "executed_adopted"
    assert debate["compromise_adopted_rounds"] == [1]
    assert debate["compromise_result_plan_id"] == "regenerated-plan"


def test_g4_compromise_records_executed_not_adopted() -> None:
    debate = {
        "treatment_id": "G4",
        "compromise_status": "proposed_not_executed",
    }

    _finalize_compromise_execution(
        debate,
        {
            "best_plan": {"plan_id": "baseline-plan"},
            "optimization_trace": {
                "rounds": [
                    {"round": 0, "adopted": False},
                    {"round": 1, "adopted": False},
                ]
            },
        },
    )

    assert debate["compromise_generation_status"] == "proposed_not_executed"
    assert debate["compromise_status"] == "executed_not_adopted"
    assert debate["compromise_execution_round_count"] == 1
    assert debate["compromise_result_plan_id"] is None


def test_component_ablation_disables_advisor_and_validator_fail_closed() -> None:
    advisor = ExperimentTreatment.preset(
        "M4",
        ablate_roles=("optimization_advisor",),
    )
    validator = ExperimentTreatment.preset(
        "M4",
        ablate_roles=("parameter_validator",),
    )

    assert advisor.optimization_advisor_enabled is False
    assert validator.parameter_validator_enabled is False
    assert validator.directive_execution_enabled is False
    assert validator.structural_actions_enabled is False

    profile = _optimization_profile(
        {
            "optimization_directives": [
                {
                    "agent": "TrafficSafetyAgent",
                    "target": "traffic",
                    "parameter": "critical_conflict_threshold",
                    "operation": "decrease",
                    "value": 1,
                    "reason": "Must not bypass an ablated validator.",
                }
            ],
            "optimization_actions": [
                {
                    "agent": "RobotResourceAgent",
                    "action_type": "SET_MAPF_PRIORITY",
                    "target_plan_id": "p1",
                    "robot_id": "r1",
                    "priority": 10,
                    "reason": "Must not bypass an ablated validator.",
                }
            ],
        },
        {"observed_metrics": {}},
        1,
        20,
        "run-validator-ablation",
        validator,
    )

    assert profile["structural_actions"] == []
    assert all(
        item["rejected_reason"] == "validator_disabled_fail_closed"
        for item in [
            *profile["rejected_parameter_directives"],
            *profile["rejected_structural_actions"],
        ]
    )
