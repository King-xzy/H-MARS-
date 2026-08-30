"""LangGraph optimization node connecting specialist opinions to algorithm regeneration."""

from __future__ import annotations

import hashlib
import json
import time
from copy import deepcopy
from typing import Any, Callable

from hmars.a2a.debate import A2ADebateCoordinator
from hmars.a2a.message_bus import A2AMessageBus
from hmars.llm import AgentLLMService
from hmars.mcp_tools.tool_chain import ToolChainRunner
from hmars.orchestration.graph_state import append_event
from hmars.orchestration.experiment_treatment import normalize_experiment_treatment
from hmars.orchestration.candidate_bound_actions import (
    build_candidate_bound_actions,
)
from hmars.orchestration.optimization_loop import OptimizationLoop
from hmars.orchestration.agent_contribution import build_agent_contribution_report, save_agent_contribution_report


_UNKNOWN_PROVENANCE = "unknown"
_IMMUTABLE_PROPOSAL_PROVENANCE_FIELDS = (
    "debate_provenance",
    "execution_provenance",
    "proposal_origin",
    "authorship",
    "llm_authored",
    "source_agent_llm_source",
    "triggered_by_agent_evidence",
    "source_opinion_hash",
    "source_opinion_hash_schema_version",
    "source_candidate_evaluation_hash",
    "causal_claim_scope",
)


def _known_provenance(value: Any, *, boolean: bool = False) -> Any:
    """Return explicit provenance or the fail-closed ``unknown`` marker."""

    if boolean:
        return value if isinstance(value, bool) else _UNKNOWN_PROVENANCE
    return value if value not in (None, "") else _UNKNOWN_PROVENANCE


class OptimizationCoordinator:
    """Translate multi-agent guidance into bounded, algorithm-validated optimization rounds."""

    def __init__(
        self,
        llm_service: AgentLLMService,
        tool_chain_runner: ToolChainRunner,
        message_bus: A2AMessageBus | None = None,
        lifecycle_callback: Callable[[str, dict[str, Any] | None], None] | None = None,
        execution_mode: str = "full",
    ):
        self.loop = OptimizationLoop(
            llm_service=llm_service,
            tool_chain_runner=tool_chain_runner,
            max_optimization_rounds=1 if execution_mode in {"fast", "fast_real"} else None,
        )
        self.debate = A2ADebateCoordinator(message_bus)
        self.lifecycle_callback = lifecycle_callback
        self.execution_mode = execution_mode

    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        if not state.get("initial_candidate_plan_ids"):
            state["initial_candidate_plan_ids"] = [
                str(item.get("plan_id"))
                for item in state.get("candidate_plans", [])
                if isinstance(item, dict) and item.get("plan_id")
            ]
        if not state.get("initial_candidate_plans"):
            state["initial_candidate_plans"] = [
                item for item in state.get("candidate_plans", []) if isinstance(item, dict)
            ]
        state["judge_selected_candidate_id"] = (
            state.get("judge_selected_candidate_id")
            or (state.get("judge_decision") or {}).get("selected_plan_id")
        )
        if self.lifecycle_callback is not None:
            self.lifecycle_callback("optimization_started", None)
        if not state.get("a2a_debate"):
            self.run_debate(state)
        debate = state.get("a2a_debate", {})
        _remove_stale_candidate_bound_actions_for_g4(state, debate)
        # Freeze the proposals authored by Debate Round 2 before any
        # post-Judge deterministic materializer is allowed to add actions.
        _bind_compromise_proposals(
            debate,
            default_origin="native_round2",
        )
        debate["round2_compromise_proposal_registry"] = deepcopy(
            debate.get("compromise_proposal_registry", [])
        )
        debate["round2_compromise_proposals"] = [
            deepcopy(item)
            for collection in (
                "compromise_directives",
                "compromise_actions",
            )
            for item in debate.get(collection, [])
            if isinstance(item, dict)
        ]
        _materialize_candidate_bound_specialist_actions(
            state,
            debate,
            tool_chain_runner=self.loop.tool_chain_runner,
        )
        _bind_compromise_proposals(
            debate,
            default_origin="native_round2",
        )
        debate["pre_reconciliation_proposal_registry"] = deepcopy(
            debate.get("compromise_proposal_registry", [])
        )
        _capture_pre_reconciliation_derived_snapshots(debate)
        _reconcile_compromise_execution_targets(
            debate,
            judge_selected_candidate_id=state.get("judge_selected_candidate_id"),
            opinions=state.get("a2a_opinions", []),
            candidate_plans=state.get("candidate_plans", []),
        )
        _bind_compromise_proposals(
            debate,
            default_origin="native_round2",
        )
        _merge_reconciliation_rejections_into_registry(debate)
        _refresh_derived_candidate_bound_snapshots(debate)
        treatment = normalize_experiment_treatment(
            state.get("metadata", {}).get("experiment_treatment")
            if isinstance(state.get("metadata"), dict)
            else None
        )
        optimization_opinions = _prepare_optimization_opinions(
            state.get("a2a_opinions", []),
            treatment,
        )
        if treatment is not None and treatment.treatment_id == "M1":
            state["m1_direct_proposal_audit"] = (
                _build_m1_direct_proposal_audit(optimization_opinions)
            )
        compromise_directives = [
            item
            for item in debate.get("compromise_directives", [])
            if isinstance(item, dict)
        ]
        compromise_actions = [
            item
            for item in debate.get("compromise_actions", [])
            if isinstance(item, dict)
        ]
        if compromise_directives or compromise_actions:
            # Round 2 is evidence only.  The proposals first become executable
            # here, where OptimizationLoop performs schema validation,
            # parameter/action validation, algorithm regeneration, and scoring.
            optimization_opinions.append(
                {
                    "agent_name": "A2ADebateCoordinator",
                    "objective": "multi_agent_compromise",
                    "position": "suggest",
                    "plan_id": debate.get("execution_target_plan_id"),
                    "recommendation": "validate_and_regenerate_compromise",
                    "confidence": 1.0,
                    "metadata": {
                        "proposal_status": "proposed_not_executed",
                        "debate_treatment_id": debate.get("treatment_id"),
                        "optimization_directives": compromise_directives,
                        "optimization_actions": compromise_actions,
                    },
                }
            )
        parameter_directives, structural_actions, judge_guidance_audit = (
            _reconciled_judge_guidance(
                state.get("judge_decision") or {},
                judge_selected_candidate_id=state.get(
                    "judge_selected_candidate_id"
                ),
                opinions=state.get("a2a_opinions", []),
                candidate_plans=state.get("candidate_plans", []),
            )
        )
        if isinstance(state.get("judge_decision"), dict):
            state["judge_decision"]["execution_guidance_audit"] = (
                judge_guidance_audit
            )
        if (parameter_directives or structural_actions) and debate.get("judge_consumption_enabled", True):
            optimization_opinions.append({
                "agent_name": "JudgeAgent", "objective": "judge_decision", "position": "decide",
                "recommendation": "apply_judge_optimization_actions",
                "metadata": {
                    "optimization_directives": parameter_directives,
                    "optimization_actions": structural_actions,
                },
            })
        workflow_phase, optimization_session_id = _optimization_session_context(
            state
        )
        result = self.loop.run(
            run_id=str(state.get("run_id", "")),
            user_goal=(
                f"{state.get('user_goal', '')}\nSimulation feedback: {state.get('simulation_feedback', {})}"
                if state.get("simulation_feedback")
                else str(state.get("user_goal", ""))
            ),
            best_plan=state.get("best_plan"),
            scored_plans=state.get("candidate_plans", []),
            game_summary=state.get("game_summary", {}),
            agent_opinions=optimization_opinions,
            data_dir=str(state.get("data_dir", "data/sample")),
            experiment_treatment=(
                state.get("metadata", {}).get("experiment_treatment")
                if isinstance(state.get("metadata"), dict)
                else None
            ),
            workflow_phase=workflow_phase,
            optimization_session_id=optimization_session_id,
        )
        _inject_reconciliation_rejections_into_optimization_trace(
            debate,
            result.get("optimization_trace", {}),
        )
        _project_reconciled_child_causality_to_source_ids(
            debate,
            result.get("optimization_trace", {}),
        )
        if (
            debate.get("compromise_status") == "proposed_not_executed"
            or debate.get("compromise_proposal_registry")
        ):
            _finalize_compromise_execution(debate, result)
            _refresh_derived_candidate_bound_snapshots(debate)
        artifact_paths = result.setdefault("artifact_paths", {})
        artifact_paths["optimization_trace_path"] = (
            self.loop.persist_optimization_trace(
                result.get("optimization_trace", {}),
                path=artifact_paths.get("optimization_trace_path"),
            )
        )
        best_plan = result.get("best_plan") or state.get("best_plan")
        state["initial_best_plan"] = state.get("algorithmic_best_plan") or state.get("best_plan")
        state["best_plan"] = best_plan
        state["final_selected_plan_id"] = (
            best_plan.get("plan_id") if isinstance(best_plan, dict) else None
        )
        state["adopted_optimized_plan_id"] = _adopted_optimized_plan_id(
            result.get("optimization_trace", {}),
            best_plan,
        )
        state["candidate_plans"] = result.get("candidate_plans", state.get("candidate_plans", []))
        state["plan_quality_gate"] = result.get("plan_quality_gate", {})
        state["initial_plan_quality_gate"] = result.get("initial_plan_quality_gate", {})
        state["llm_optimization_advice"] = result.get("llm_optimization_advice", {})
        state["llm_score_adjustments"] = result.get("llm_score_adjustments", [])
        state["optimization_trace"] = result.get("optimization_trace", {})
        if treatment is not None and treatment.treatment_id == "M1":
            m1_audit = state.get("m1_direct_proposal_audit", {})
            if not (
                isinstance(m1_audit, dict)
                and m1_audit.get("status") == "no_action_proposed"
            ):
                state["m1_direct_proposal_audit"] = (
                    _finalize_judge_execution_guidance_audit(
                        m1_audit,
                        state["optimization_trace"],
                    )
                )
        if isinstance(state.get("judge_decision"), dict):
            state["judge_decision"]["execution_guidance_audit"] = (
                _finalize_judge_execution_guidance_audit(
                    state["judge_decision"].get(
                        "execution_guidance_audit", {}
                    ),
                    state["optimization_trace"],
                )
            )
        state.setdefault("metadata", {}).update(result.get("artifact_paths", {}))
        _mark_opinion_adoption(state.get("a2a_opinions", []), state["optimization_trace"])
        contribution = build_agent_contribution_report(
            state.get("initial_best_plan") or {}, state.get("best_plan") or {}, state["optimization_trace"],
            state.get("a2a_opinions", []), state.get("judge_decision", {}),
        )
        state["agent_contribution_report"] = contribution
        state.setdefault("metadata", {})["agent_contribution_report_path"] = save_agent_contribution_report(contribution)
        state["metadata"]["agent_contribution_report"] = contribution

        metrics = best_plan.get("metrics", {}) if isinstance(best_plan, dict) else {}
        state["game_summary"] = {
            **state.get("game_summary", {}),
            "best_plan_id": best_plan.get("plan_id") if isinstance(best_plan, dict) else None,
            "best_strategy": best_plan.get("strategy_name") if isinstance(best_plan, dict) else None,
            "best_score": (
                metrics.get("canonical_score") or metrics.get("game_total_score")
                if isinstance(metrics, dict)
                else None
            ),
            "preference_score": metrics.get("game_total_score") if isinstance(metrics, dict) else None,
        }
        state["state_summary"] = {
            **state.get("state_summary", {}),
            "best_plan_id": best_plan.get("plan_id") if isinstance(best_plan, dict) else None,
            "best_strategy": best_plan.get("strategy_name") if isinstance(best_plan, dict) else None,
            "best_score": (
                metrics.get("canonical_score") or metrics.get("game_total_score")
                if isinstance(metrics, dict)
                else None
            ),
            "plan_quality_gate": state["plan_quality_gate"],
            "optimization_trace": state["optimization_trace"],
        }
        state["metadata"].update(
            {
                "best_plan_id": state["game_summary"].get("best_plan_id"),
                "final_selected_plan_id": state.get("final_selected_plan_id"),
                "adopted_optimized_plan_id": state.get("adopted_optimized_plan_id"),
                "best_strategy": state["game_summary"].get("best_strategy"),
                "best_score": state["game_summary"].get("best_score"),
                "plan_quality_gate": state["plan_quality_gate"],
                "optimization_trace": state["optimization_trace"],
                "llm_optimization_advice": state["llm_optimization_advice"],
                "llm_score_adjustments": state["llm_score_adjustments"],
                "a2a_debate": debate,
            }
        )
        state["metadata"].setdefault("performance", {})["optimization_time"] = round(
            time.perf_counter() - started,
            4,
        )
        return append_event(
            state,
            "optimization",
            "Multi-agent guidance was translated into bounded algorithm optimization rounds.",
            {
                "final_plan_id": state["game_summary"].get("best_plan_id"),
                "final_score": state["game_summary"].get("best_score"),
                "quality_level": state["plan_quality_gate"].get("quality_level"),
                "round_count": state["optimization_trace"].get("completed_optimization_rounds", 0),
            },
        )

    def run_debate(self, state: dict[str, Any]) -> dict[str, Any]:
        """Execute debate before Judge selection without running optimization."""
        treatment = normalize_experiment_treatment(
            state.get("metadata", {}).get("experiment_treatment")
            if isinstance(state.get("metadata"), dict)
            else None
        )
        if treatment is not None and not treatment.multi_candidate_evaluation:
            debate = {
                "treatment_id": "G0",
                "status": "disabled_by_experiment_treatment",
                "messages": [],
                "round_count": 0,
                "round_message_counts": {"0": 0, "1": 0, "2": 0},
                "conflict_count": 0,
                "response_count": 0,
                "recommended_candidate_id": None,
                "input_opinion_count": 0,
                "eligible_opinion_count": 0,
                "judge_consumption_enabled": False,
                "compromise_directives": [],
                "compromise_actions": [],
                "compromise_status": "not_generated",
            }
            state["a2a_debate"] = debate
            state.setdefault("metadata", {})["a2a_debate"] = debate
            return append_event(
                state,
                "debate",
                "A2A debate disabled by experiment treatment.",
                {"treatment_id": treatment.treatment_id},
            )
        debate = self.debate.run(
            state.get("best_plan") or {},
            state.get("candidate_plans", []),
            state.get("a2a_opinions", []),
            treatment_id=(
                treatment.debate_treatment_id if treatment is not None else "G5"
            ),
            enabled_agent_roles=(
                treatment.enabled_agent_roles if treatment is not None else None
            ),
        )
        state["a2a_debate"] = debate
        state.setdefault("a2a_messages", []).extend(debate.get("messages", []))
        state.setdefault("metadata", {})["a2a_debate"] = debate
        return append_event(state, "debate", "A2A debate produced challenges and compromise candidates.", {"recommended_candidate_id": debate.get("recommended_candidate_id"), "conflict_count": debate.get("conflict_count")})


def _adopted_optimized_plan_id(
    trace: dict[str, Any] | Any,
    best_plan: dict[str, Any] | Any,
) -> str | None:
    """Return an optimized plan ID only when a non-initial round was adopted."""

    if not isinstance(trace, dict) or not isinstance(best_plan, dict):
        return None
    rounds = trace.get("rounds", [])
    if not isinstance(rounds, list):
        return None
    adopted = any(
        isinstance(item, dict)
        and int(item.get("round", item.get("optimization_round", 0)) or 0) > 0
        and item.get("adopted") is True
        for item in rounds
    )
    return str(best_plan.get("plan_id")) if adopted and best_plan.get("plan_id") else None


def _materialize_candidate_bound_specialist_actions(
    state: dict[str, Any],
    debate: dict[str, Any],
    *,
    tool_chain_runner: ToolChainRunner | None,
) -> None:
    """Turn specialist risk objectives into references on the Judge plan.

    Agent text is never allowed to invent task or robot identifiers.  This
    post-Judge boundary uses the selected plan and the planning-stage robot
    state to construct at most one deadline-order action and one load action.
    They remain proposals: OptimizationLoop must still execute the complete
    algorithm/constraint/scoring chain and may reject the resulting plan.
    """

    if not isinstance(debate, dict):
        return
    treatment = normalize_experiment_treatment(
        state.get("metadata", {}).get("experiment_treatment")
        if isinstance(state.get("metadata"), dict)
        else None
    )
    if treatment is not None and (
        not treatment.directive_execution_enabled
        or not treatment.structural_actions_enabled
    ):
        debate["candidate_bound_action_status"] = (
            "disabled_by_experiment_treatment"
        )
        debate["candidate_bound_actions"] = []
        debate["candidate_bound_action_diagnostics"] = []
        debate["candidate_bound_action_rejections"] = []
        return
    if (
        treatment is not None
        and treatment.debate_treatment_id == "G4"
    ):
        # G4 is the native Round-2 execution treatment.  Post-Judge local
        # materialization is a distinct mechanism and is retained only in G5
        # (or an explicitly configured production M4/G5 run).
        _remove_stale_candidate_bound_actions_for_g4(state, debate)
        debate["candidate_bound_action_status"] = (
            "disabled_to_preserve_native_round2_treatment"
        )
        debate["candidate_bound_actions"] = []
        debate["candidate_bound_action_diagnostics"] = []
        debate["candidate_bound_action_rejections"] = []
        return

    target_id = str(
        state.get("judge_selected_candidate_id")
        or (state.get("judge_decision") or {}).get("selected_plan_id")
        or ""
    )
    candidates = [
        item for item in state.get("candidate_plans", [])
        if isinstance(item, dict)
    ]
    target_plan = next(
        (
            item for item in candidates
            if str(item.get("plan_id") or "") == target_id
        ),
        None,
    )
    if target_plan is None:
        debate["candidate_bound_action_status"] = (
            "judge_selected_candidate_unavailable"
        )
        debate["candidate_bound_actions"] = []
        debate["candidate_bound_action_diagnostics"] = []
        debate["candidate_bound_action_rejections"] = []
        return

    snapshot = (
        tool_chain_runner.cache_snapshot()
        if tool_chain_runner is not None
        else {}
    )
    planning_state = (
        snapshot.get("state", {}) if isinstance(snapshot, dict) else {}
    )
    robots = (
        planning_state.get("robots", [])
        if isinstance(planning_state, dict)
        else []
    )
    tasks = state.get("tasks", [])
    if not isinstance(tasks, list) or not isinstance(robots, list) or not robots:
        debate["candidate_bound_action_status"] = (
            "planning_context_unavailable"
        )
        debate["candidate_bound_actions"] = []
        debate["candidate_bound_action_diagnostics"] = []
        debate["candidate_bound_action_rejections"] = []
        return

    enabled_roles = (
        treatment.enabled_agent_roles if treatment is not None else None
    )
    existing = debate.get("compromise_actions", [])
    existing = list(existing) if isinstance(existing, list) else []
    reserved_existing_task_ids = {
        str(task_id)
        for action in existing
        if isinstance(action, dict)
        for task_id in (action.get("task_id"), action.get("other_task_id"))
        if task_id
    }
    result = build_candidate_bound_actions(
        target_plan,
        tasks,
        robots,
        state.get("a2a_opinions", []),
        enabled_roles=enabled_roles,
        reserved_action_task_ids=sorted(reserved_existing_task_ids),
    )
    actions = [item.model_dump(mode="json") for item in result.actions]
    seen = {
        json.dumps(
            _stable_proposal_content(item),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        for item in existing
        if isinstance(item, dict)
    }
    appended: list[dict[str, Any]] = []
    for action in actions:
        key = json.dumps(
            _stable_proposal_content(action),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        if key in seen:
            continue
        existing.append(action)
        appended.append(action)
        seen.add(key)
    debate["compromise_actions"] = existing
    debate["candidate_bound_action_proposals"] = deepcopy(appended)
    debate["candidate_bound_actions"] = deepcopy(appended)
    debate["candidate_bound_action_diagnostics"] = result.diagnostics
    debate["candidate_bound_action_rejections"] = result.rejections
    debate["candidate_bound_action_status"] = (
        "proposed_for_full_validation"
        if appended
        else "no_safe_candidate_bound_action"
    )
    if appended:
        debate.setdefault(
            "pre_candidate_bound_compromise_status",
            debate.get("compromise_status"),
        )
        debate["compromise_status"] = "proposed_not_executed"
    debate["candidate_bound_action_target_plan_id"] = result.target_plan_id


def _remove_stale_candidate_bound_actions_for_g4(
    state: dict[str, Any],
    debate: dict[str, Any],
) -> None:
    """Prevent resumed G4 state from carrying a post-Judge G5 mechanism."""

    if not isinstance(debate, dict):
        return
    treatment = normalize_experiment_treatment(
        state.get("metadata", {}).get("experiment_treatment")
        if isinstance(state.get("metadata"), dict)
        else None
    )
    if treatment is None or treatment.debate_treatment_id != "G4":
        return

    def is_derived(item: Any) -> bool:
        if not isinstance(item, dict):
            return False
        evidence = item.get("evidence")
        evidence = evidence if isinstance(evidence, dict) else {}
        provenance = evidence.get("debate_provenance")
        provenance = provenance if isinstance(provenance, dict) else {}
        return bool(
            item.get("proposal_origin")
            == "post_judge_candidate_bound_builder"
            or evidence.get("proposal_origin")
            == "post_judge_candidate_bound_builder"
            or provenance.get("materialization_stage")
            == "post_judge_candidate_bound_action_builder"
        )

    removed: list[dict[str, Any]] = []
    for key in (
        "compromise_actions",
        "compromise_proposal_registry",
        "round2_compromise_proposal_registry",
        "round2_compromise_proposals",
        "pre_reconciliation_derived_candidate_bound_proposal_registry",
        "pre_reconciliation_derived_candidate_bound_proposals",
        "derived_candidate_bound_proposal_registry",
        "derived_candidate_bound_proposals",
        "candidate_bound_action_proposals",
        "candidate_bound_actions",
    ):
        values = debate.get(key)
        if not isinstance(values, list):
            continue
        kept = []
        for item in values:
            if is_derived(item):
                removed.append(deepcopy(item))
            else:
                kept.append(item)
        debate[key] = kept
    debate["g4_stale_candidate_bound_action_cleanup"] = {
        "removed_count": len(removed),
        "status": "removed" if removed else "clean",
        "reason": "g4_native_round2_treatment_isolation",
    }


def _optimization_session_context(
    state: dict[str, Any],
) -> tuple[str, str]:
    """Return an idempotent primary/feedback optimization session identity."""

    feedback = state.get("simulation_feedback")
    workflow_phase = "simulation_feedback" if feedback else "primary"
    best_plan = state.get("best_plan")
    source_plan_id = (
        best_plan.get("plan_id") if isinstance(best_plan, dict) else None
    )
    metadata = state.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    payload = {
        "run_id": str(state.get("run_id") or ""),
        "workflow_phase": workflow_phase,
        "source_plan_id": source_plan_id,
        "feedback_ordinal": metadata.get("simulation_feedback_round")
        or metadata.get("feedback_iteration")
        or (
            feedback.get("feedback_round")
            if isinstance(feedback, dict)
            else None
        ),
        "simulation_feedback": feedback if feedback else None,
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return workflow_phase, f"opt_session_{hashlib.sha256(encoded).hexdigest()[:16]}"


def _inject_reconciliation_rejections_into_optimization_trace(
    debate: dict[str, Any],
    trace: dict[str, Any] | Any,
) -> None:
    """Persist pre-execution rejections as negative causal evidence."""

    if not isinstance(trace, dict):
        return
    registry = [
        item
        for item in debate.get(
            "reconciliation_rejected_proposal_registry", []
        )
        if isinstance(item, dict) and item.get("proposal_id")
    ]
    if not registry:
        return
    rounds = trace.get("rounds")
    if not isinstance(rounds, list):
        rounds = []
        trace["rounds"] = rounds
    if not rounds:
        rounds.append({"round": 0, "stage": "pre_execution_validation"})
    target_round = rounds[0]
    if not isinstance(target_round, dict):
        target_round = {"round": 0, "stage": "pre_execution_validation"}
        rounds[0] = target_round
    causal = target_round.get("proposal_causality", [])
    causal = list(causal) if isinstance(causal, list) else []
    seen = {
        str(item.get("proposal_id") or "")
        for item in causal
        if isinstance(item, dict)
    }
    for item in registry:
        proposal_id = str(item.get("proposal_id") or "")
        if not proposal_id or proposal_id in seen:
            continue
        causal.append(
            {
                "proposal_id": proposal_id,
                "proposal_kind": item.get("proposal_kind"),
                "round": 0,
                "proposed": True,
                "regeneration_completed": False,
                "schema_accepted": False,
                "accepted": False,
                "consumed": False,
                "changed": False,
                "change_observed": False,
                "change_attribution": "no_observed_change",
                "individual_causal_effect_proven": False,
                "individual_plan_change_proven": False,
                "individual_quality_gain_proven": False,
                "causal_claim_scope": "none",
                "adopted": False,
                "candidate_action_applied": False,
                "final_plan_adopted": False,
                "round_adopted": False,
                "rejected_reason": item.get("rejected_reason"),
                "consumed_by": [],
                "round_proposed_winner_id": None,
                "proposal_target_plan_id": item.get(
                    "execution_target_plan_id"
                )
                or item.get("source_target_plan_id"),
                "mutated_candidate_plan_id": None,
                "proposed_plan_id": item.get("execution_target_plan_id")
                or item.get("source_target_plan_id"),
                "proposed_plan_id_semantics": (
                    "mutated_candidate_or_proposal_target"
                ),
                "adopted_plan_id": None,
                "changed_candidate_ids": [],
                "causal_status": "rejected_by_target_reconciliation",
                "proposal_origin": item.get("proposal_origin"),
                "authorship": _known_provenance(item.get("authorship")),
                "llm_authored": _known_provenance(
                    item.get("llm_authored"), boolean=True
                ),
                "triggered_by_agent_evidence": _known_provenance(
                    item.get("triggered_by_agent_evidence"), boolean=True
                ),
                "source_opinion_hash": _known_provenance(
                    item.get("source_opinion_hash")
                ),
                "source_candidate_evaluation_hash": _known_provenance(
                    item.get("source_candidate_evaluation_hash")
                ),
            }
        )
        seen.add(proposal_id)
    target_round["proposal_causality"] = causal
    trace["proposal_causality"] = [
        deepcopy(item)
        for round_item in rounds
        if isinstance(round_item, dict)
        for item in round_item.get("proposal_causality", [])
        if isinstance(item, dict)
    ]


def _project_reconciled_child_causality_to_source_ids(
    debate: dict[str, Any],
    trace: dict[str, Any] | Any,
) -> None:
    """Link reconstructed executable children back to Round-2 source IDs."""

    if not isinstance(trace, dict):
        return
    source_by_child = {
        str(item.get("proposal_id")): str(
            item.get("parent_proposal_id")
            or item.get("upstream_proposal_id")
        )
        for item in debate.get("compromise_proposal_registry", [])
        if isinstance(item, dict)
        and item.get("proposal_id")
        and item.get("proposal_origin") == "native_round2"
        and (
            item.get("parent_proposal_id")
            or item.get("upstream_proposal_id")
        )
    }
    if not source_by_child:
        return
    rounds = trace.get("rounds", [])
    if not isinstance(rounds, list):
        return
    for round_item in rounds:
        if not isinstance(round_item, dict):
            continue
        rows = round_item.get("proposal_causality", [])
        rows = list(rows) if isinstance(rows, list) else []
        existing = {
            str(item.get("proposal_id") or "")
            for item in rows
            if isinstance(item, dict)
        }
        aliases: list[dict[str, Any]] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            child_id = str(row.get("proposal_id") or "")
            source_id = source_by_child.get(child_id)
            if not source_id or source_id in existing:
                continue
            aliases.append(
                {
                    **deepcopy(row),
                    "proposal_id": source_id,
                    "execution_child_proposal_id": child_id,
                    "parent_proposal_id": None,
                    "proposal_origin": "native_round2",
                    "causal_claim_scope": (
                        "source_proposal_outcome_via_reconciled_execution_child"
                    ),
                }
            )
            existing.add(source_id)
        if aliases:
            round_item["proposal_causality"] = [*rows, *aliases]
    trace["proposal_causality"] = [
        deepcopy(item)
        for round_item in rounds
        if isinstance(round_item, dict)
        for item in round_item.get("proposal_causality", [])
        if isinstance(item, dict)
    ]


def _finalize_compromise_execution(
    debate: dict[str, Any],
    optimization_result: dict[str, Any],
) -> None:
    """Resolve a Round-2 proposal against the actual optimization trace.

    Debate generation must remain honest: at that point the proposal has not
    executed.  Once ``OptimizationLoop`` returns, the canonical status is
    replaced with its observed outcome while the generation status is kept as
    separate provenance.
    """

    debate.setdefault(
        "compromise_generation_status",
        str(debate.get("compromise_status") or "proposed_not_executed"),
    )
    trace = optimization_result.get("optimization_trace", {})
    rounds = trace.get("rounds", []) if isinstance(trace, dict) else []
    proposal_registry = debate.get("compromise_proposal_registry", [])
    proposal_ids = {
        str(item.get("proposal_id"))
        for item in proposal_registry
        if isinstance(item, dict) and item.get("proposal_id")
    }
    all_causal_rows = [
        item
        for round_item in rounds
        if isinstance(round_item, dict)
        for item in round_item.get("proposal_causality", [])
        if isinstance(item, dict)
    ]
    causal_rows = [
        item
        for item in all_causal_rows
        if str(item.get("proposal_id") or "") in proposal_ids
    ]
    causal_by_id: dict[str, list[dict[str, Any]]] = {}
    for item in causal_rows:
        causal_by_id.setdefault(str(item["proposal_id"]), []).append(item)
    if proposal_ids:
        resolved_registry: list[dict[str, Any]] = []
        for proposed in proposal_registry:
            if not isinstance(proposed, dict):
                continue
            proposal_id = str(proposed.get("proposal_id") or "")
            outcomes = causal_by_id.get(proposal_id, [])
            accepted = any(item.get("accepted") is True for item in outcomes)
            consumed = any(item.get("consumed") is True for item in outcomes)
            candidate_action_applied = any(
                item.get("candidate_action_applied") is True
                or (
                    "candidate_action_applied" not in item
                    and item.get("consumed") is True
                )
                for item in outcomes
            )
            changed = any(item.get("change_observed") is True for item in outcomes)
            final_plan_adopted = any(
                item.get("final_plan_adopted") is True
                or (
                    "final_plan_adopted" not in item
                    and item.get("adopted") is True
                )
                for item in outcomes
            )
            reconciliation_rejected = str(
                proposed.get("binding_status") or ""
            ).startswith("rejected:") or proposed.get(
                "final_causal_status"
            ) == "rejected_target_reconciliation"
            resolved_registry.append(
                {
                    **proposed,
                    "accepted": accepted,
                    "consumed": consumed,
                    "candidate_action_applied": candidate_action_applied,
                    "changed": changed,
                    "change_observed": changed,
                    "adopted": final_plan_adopted,
                    "final_plan_adopted": final_plan_adopted,
                    "round_outcomes": outcomes,
                    "final_causal_status": (
                        "rejected_target_reconciliation"
                        if reconciliation_rejected
                        else _proposal_final_status(
                            outcomes,
                            accepted=accepted,
                            consumed=consumed,
                            changed=changed,
                            adopted=final_plan_adopted,
                        )
                    ),
                }
            )
        debate["compromise_proposal_registry"] = resolved_registry
        debate["compromise_proposal_causality"] = causal_rows
    execution_rounds = [
        item
        for item in rounds
        if isinstance(item, dict)
        and int(item.get("round", item.get("optimization_round", 0)) or 0) > 0
    ]
    adopted_rounds = [
        int(item.get("round", item.get("optimization_round", 0)) or 0)
        for item in causal_rows
        if item.get("final_plan_adopted") is True
        or (
            "final_plan_adopted" not in item
            and item.get("adopted") is True
        )
    ]
    adopted_rounds = sorted(set(adopted_rounds))
    consumed_rounds = sorted(
        {
            int(item.get("round", 0) or 0)
            for item in causal_rows
            if item.get("consumed") is True
        }
    )
    # Legacy callers without a proposal registry predate per-proposal causal
    # evidence.  Keep their aggregate status readable while production G4/G5
    # runs use the fail-closed proposal path above.
    formal_empty_registry = bool(
        not proposal_ids and debate.get("treatment_id") in {"G4", "G5"}
    )
    if not proposal_ids and not formal_empty_registry:
        adopted_rounds = [
            int(item.get("round", item.get("optimization_round", 0)) or 0)
            for item in execution_rounds
            if item.get("adopted") is True
        ]
        consumed_rounds = [
            int(item.get("round", item.get("optimization_round", 0)) or 0)
            for item in execution_rounds
        ]
    if formal_empty_registry:
        final_status = "no_compromise_proposed"
        adopted_rounds = []
        consumed_rounds = []
    elif adopted_rounds:
        final_status = "executed_adopted"
    elif consumed_rounds:
        final_status = "executed_not_adopted"
    elif any(item.get("accepted") is True for item in causal_rows):
        final_status = "accepted_not_consumed"
    elif causal_rows:
        final_status = "rejected_before_execution"
    else:
        final_status = "not_consumed"
    debate["compromise_status"] = final_status
    debate["compromise_execution_status"] = final_status
    native_source_ids = {
        str(item.get("proposal_id") or "")
        for item in debate.get("round2_compromise_proposal_registry", [])
        if isinstance(item, dict) and item.get("proposal_id")
    }
    native_execution_ids = {
        str(item.get("proposal_id") or "")
        for item in debate.get("compromise_proposal_registry", [])
        if isinstance(item, dict)
        and item.get("proposal_id")
        and (
            item.get("proposal_origin") == "native_round2"
            or str(item.get("parent_proposal_id") or "")
            in native_source_ids
        )
    }
    native_rows = [
        item
        for item in all_causal_rows
        if str(item.get("proposal_id") or "") in native_execution_ids
        or str(item.get("proposal_id") or "") in native_source_ids
        or str(item.get("parent_proposal_id") or "") in native_source_ids
    ]
    no_native_round2_compromise = bool(
        isinstance(debate.get("round2_no_compromise_audit"), dict)
        and debate["round2_no_compromise_audit"].get("status")
        == "no_compromise_proposed"
        and not native_source_ids
    )
    debate["round2_compromise_execution_status"] = (
        _proposal_group_status(native_rows)
        if native_source_ids
        else (
            "no_compromise_proposed"
            if formal_empty_registry or no_native_round2_compromise
            else "not_consumed"
        )
    )
    native_outcomes_by_id: dict[str, list[dict[str, Any]]] = {}
    for item in native_rows:
        native_outcomes_by_id.setdefault(
            str(item.get("proposal_id") or ""), []
        ).append(item)
    debate["round2_compromise_proposal_registry"] = [
        {
            **item,
            "round_outcomes": native_outcomes_by_id.get(
                str(item.get("proposal_id") or ""), []
            ),
            "final_causal_status": _proposal_final_status(
                native_outcomes_by_id.get(
                    str(item.get("proposal_id") or ""), []
                ),
                accepted=any(
                    row.get("accepted") is True
                    for row in native_outcomes_by_id.get(
                        str(item.get("proposal_id") or ""), []
                    )
                ),
                consumed=any(
                    row.get("consumed") is True
                    for row in native_outcomes_by_id.get(
                        str(item.get("proposal_id") or ""), []
                    )
                ),
                changed=any(
                    row.get("change_observed") is True
                    for row in native_outcomes_by_id.get(
                        str(item.get("proposal_id") or ""), []
                    )
                ),
                adopted=any(
                    row.get("final_plan_adopted") is True
                    or (
                        "final_plan_adopted" not in row
                        and row.get("adopted") is True
                    )
                    for row in native_outcomes_by_id.get(
                        str(item.get("proposal_id") or ""), []
                    )
                ),
            ),
        }
        for item in debate.get("round2_compromise_proposal_registry", [])
        if isinstance(item, dict)
    ]
    debate["compromise_execution_round_count"] = len(consumed_rounds)
    debate["compromise_evaluation_round_count"] = len(
        {
            int(item.get("round", 0) or 0) for item in causal_rows
        }
    )
    debate["compromise_consumed_rounds"] = consumed_rounds
    debate["compromise_adopted_rounds"] = adopted_rounds
    best_plan = optimization_result.get("best_plan")
    debate["compromise_result_plan_id"] = (
        best_plan.get("plan_id")
        if adopted_rounds and isinstance(best_plan, dict)
        else None
    )


def _bind_compromise_proposals(
    debate: dict[str, Any],
    *,
    default_origin: str = "native_round2",
) -> None:
    """Attach stable identities before Round-2 proposals enter execution.

    The identifier excludes volatile opinion UUIDs but includes the debate
    treatment, candidate, proposal kind, stable content, and occurrence index.
    This keeps retries deterministic while preserving distinct duplicate
    proposals should an upstream coordinator ever emit them.
    """

    if not isinstance(debate, dict):
        return
    registry: list[dict[str, Any]] = []
    context = {
        "treatment_id": debate.get("treatment_id"),
        "plan_version": debate.get("plan_version"),
        "recommended_candidate_id": debate.get("recommended_candidate_id"),
    }
    for collection, kind in (
        ("compromise_directives", "parameter_directive"),
        ("compromise_actions", "structural_action"),
    ):
        values = debate.get(collection, [])
        if not isinstance(values, list):
            continue
        for index, raw in enumerate(values):
            if not isinstance(raw, dict):
                continue
            evidence = raw.get("evidence")
            if not isinstance(evidence, dict):
                evidence = {"source_proposal_evidence": evidence}
                raw["evidence"] = evidence
            proposal_origin = str(
                raw.get("proposal_origin")
                or evidence.get("proposal_origin")
                or default_origin
            )
            evidence.setdefault("proposal_origin", proposal_origin)
            stable_content = _stable_proposal_content(raw)
            token_payload = {
                **context,
                "identity_namespace": default_origin,
                "proposal_origin": proposal_origin,
                "proposal_kind": kind,
                "proposal_index": index,
                "proposal": stable_content,
            }
            encoded = json.dumps(
                token_payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ).encode("utf-8")
            proposal_id = f"cmp_{hashlib.sha256(encoded).hexdigest()[:16]}"
            upstream_id = str(raw.get("proposal_id") or "")
            if upstream_id and upstream_id != proposal_id:
                evidence.setdefault("upstream_proposal_id", upstream_id)
            raw["proposal_id"] = proposal_id
            evidence["proposal_id"] = proposal_id
            evidence["proposal_identity_namespace"] = default_origin
            evidence["proposal_identity_version"] = "coordinator_v2"
            evidence.setdefault("proposal_origin", proposal_origin)
            authorship = raw.get("authorship") or evidence.get("authorship")
            llm_authored = (
                raw.get("llm_authored")
                if raw.get("llm_authored") is not None
                else evidence.get("llm_authored")
            )
            triggered_by_agent_evidence = (
                raw.get("triggered_by_agent_evidence")
                if raw.get("triggered_by_agent_evidence") is not None
                else evidence.get("triggered_by_agent_evidence")
            )
            registry.append(
                {
                    "proposal_id": proposal_id,
                    "proposal_kind": kind,
                    "source_agent": raw.get("agent"),
                    "target_plan_id": raw.get("target_plan_id")
                    or evidence.get("selected_plan_id")
                    or debate.get("recommended_candidate_id"),
                    "source_target_plan_id": raw.get("source_target_plan_id"),
                    "execution_target_plan_id": raw.get(
                        "execution_target_plan_id"
                    ),
                    "binding_basis": raw.get("binding_basis"),
                    "binding_status": raw.get("binding_status"),
                    "parent_proposal_id": raw.get("parent_proposal_id")
                    or evidence.get("parent_proposal_id"),
                    "upstream_proposal_id": raw.get("upstream_proposal_id")
                    or evidence.get("upstream_proposal_id"),
                    "proposal_origin": proposal_origin,
                    "authorship": _known_provenance(authorship),
                    "llm_authored": _known_provenance(
                        llm_authored, boolean=True
                    ),
                    "source_agent_llm_source": evidence.get(
                        "source_agent_llm_source"
                    ),
                    "triggered_by_agent_evidence": _known_provenance(
                        triggered_by_agent_evidence, boolean=True
                    ),
                    "causal_claim_scope": evidence.get(
                        "causal_claim_scope"
                    ),
                    "source_opinion_hash": _known_provenance(
                        evidence.get("source_opinion_hash")
                    ),
                    "source_candidate_evaluation_hash": _known_provenance(
                        evidence.get("source_candidate_evaluation_hash")
                    ),
                    "proposed": True,
                    "accepted": False,
                    "consumed": False,
                    "candidate_action_applied": False,
                    "changed": False,
                    "change_observed": False,
                    "adopted": False,
                    "final_plan_adopted": False,
                    "final_causal_status": "proposed_not_evaluated",
                }
            )
    debate["compromise_proposal_registry"] = registry


def _merge_reconciliation_rejections_into_registry(
    debate: dict[str, Any],
) -> None:
    """Keep fail-closed proposals in the same auditable lifecycle registry."""

    registry = [
        deepcopy(item)
        for item in debate.get("compromise_proposal_registry", [])
        if isinstance(item, dict)
    ]
    seen = {
        str(item.get("proposal_id") or "")
        for item in registry
        if item.get("proposal_id")
    }
    for item in debate.get(
        "reconciliation_rejected_proposal_registry", []
    ):
        if not isinstance(item, dict):
            continue
        proposal_id = str(item.get("proposal_id") or "")
        if proposal_id and proposal_id in seen:
            continue
        registry.append(deepcopy(item))
        if proposal_id:
            seen.add(proposal_id)
    debate["compromise_proposal_registry"] = registry


def _capture_pre_reconciliation_derived_snapshots(
    debate: dict[str, Any],
) -> None:
    """Preserve post-Judge builder proposals before candidate reconciliation.

    These fields are immutable audit snapshots.  They are deliberately named
    ``pre_reconciliation_*`` so research consumers cannot confuse their source
    identities with the proposal identities that actually enter validation and
    optimization after candidate binding.
    """

    debate[
        "pre_reconciliation_derived_candidate_bound_proposal_registry"
    ] = [
        deepcopy(item)
        for item in (
            debate.get("compromise_proposal_registry", [])
            if isinstance(
                debate.get("compromise_proposal_registry"), list
            )
            else []
        )
        if _is_post_judge_candidate_bound_proposal(item)
    ]
    debate["pre_reconciliation_derived_candidate_bound_proposals"] = [
        deepcopy(item)
        for collection in ("compromise_directives", "compromise_actions")
        for item in (
            debate.get(collection, [])
            if isinstance(debate.get(collection), list)
            else []
        )
        if _is_post_judge_candidate_bound_proposal(item)
    ]


def _refresh_derived_candidate_bound_snapshots(
    debate: dict[str, Any],
) -> None:
    """Publish the authoritative post-reconciliation derived proposal split.

    Reconciliation can change candidate-bound proposal content and therefore
    its stable ID.  Only the final execution registry and the corresponding
    executable or fail-closed declaration belong in the authoritative split.
    The earlier identities remain available solely in the explicitly named
    pre-reconciliation audit snapshots.
    """

    derived_registry = [
        deepcopy(item)
        for item in (
            debate.get("compromise_proposal_registry", [])
            if isinstance(
                debate.get("compromise_proposal_registry"), list
            )
            else []
        )
        if _is_post_judge_candidate_bound_proposal(item)
    ]
    proposals_by_id: dict[str, dict[str, Any]] = {}
    executable_derived_actions: list[dict[str, Any]] = []
    for collection in ("compromise_directives", "compromise_actions"):
        values = debate.get(collection, [])
        for item in values if isinstance(values, list) else []:
            if not _is_post_judge_candidate_bound_proposal(item):
                continue
            proposal_id = str(item.get("proposal_id") or "")
            if proposal_id:
                proposals_by_id[proposal_id] = deepcopy(item)
                if collection == "compromise_actions":
                    executable_derived_actions.append(deepcopy(item))
    rejections = debate.get("compromise_rejections", [])
    for rejection in rejections if isinstance(rejections, list) else []:
        if not isinstance(rejection, dict):
            continue
        proposal = rejection.get("proposal")
        if not isinstance(proposal, dict):
            continue
        if not (
            _is_post_judge_candidate_bound_proposal(rejection)
            or _is_post_judge_candidate_bound_proposal(proposal)
        ):
            continue
        proposal_id = str(
            rejection.get("proposal_id") or proposal.get("proposal_id") or ""
        )
        if not proposal_id:
            continue
        declaration = deepcopy(proposal)
        declaration["proposal_id"] = proposal_id
        evidence = declaration.get("evidence")
        if isinstance(evidence, dict):
            evidence["proposal_id"] = proposal_id
        proposals_by_id.setdefault(proposal_id, declaration)

    debate["derived_candidate_bound_proposal_registry"] = derived_registry
    debate["derived_candidate_bound_proposals"] = [
        proposals_by_id[proposal_id]
        for proposal_id in (
            str(item.get("proposal_id") or "") for item in derived_registry
        )
        if proposal_id in proposals_by_id
    ]
    # This legacy-named field is consumed by diagnostics and must describe the
    # same post-binding actions that actually enter OptimizationLoop.
    debate["candidate_bound_actions"] = executable_derived_actions


def _is_post_judge_candidate_bound_proposal(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    evidence = item.get("evidence")
    evidence = evidence if isinstance(evidence, dict) else {}
    provenance = item.get("debate_provenance")
    if not isinstance(provenance, dict):
        provenance = evidence.get("debate_provenance")
    provenance = provenance if isinstance(provenance, dict) else {}
    return bool(
        item.get("proposal_origin")
        == "post_judge_candidate_bound_builder"
        or evidence.get("proposal_origin")
        == "post_judge_candidate_bound_builder"
        or provenance.get("materialization_stage")
        == "post_judge_candidate_bound_action_builder"
    )


def _reconcile_compromise_execution_targets(
    debate: dict[str, Any],
    *,
    judge_selected_candidate_id: Any,
    opinions: Any,
    candidate_plans: Any,
) -> None:
    """Bind Round-2 proposals to the Judge-selected execution candidate.

    Round 2 collects candidate-specific specialist proposals before the Judge
    has selected the executable candidate.  A structural action therefore may
    not be made executable by merely replacing ``target_plan_id``.  In
    particular, ``INSERT_CHARGE`` references are rebuilt from the source
    opinion's evaluation of the Judge candidate and checked against that
    candidate's actual task assignment.  Unsupported or incomplete rebinding
    fails closed and remains visible in ``compromise_rejections``.
    """

    if not isinstance(debate, dict):
        return
    execution_target = str(judge_selected_candidate_id or "")
    debate["execution_target_plan_id"] = execution_target or None
    if not execution_target:
        _reject_all_unbound_compromise_proposals(
            debate,
            reason="judge_selected_candidate_missing",
        )
        return

    plans = {
        str(item.get("plan_id")): item
        for item in (candidate_plans if isinstance(candidate_plans, list) else [])
        if isinstance(item, dict) and item.get("plan_id")
    }
    target_plan = plans.get(execution_target)
    if target_plan is None:
        _reject_all_unbound_compromise_proposals(
            debate,
            reason="judge_selected_candidate_not_in_candidate_set",
            execution_target_plan_id=execution_target,
        )
        return

    opinion_rows = [
        item for item in (opinions if isinstance(opinions, list) else [])
        if isinstance(item, dict)
    ]
    rejected = debate.get("compromise_rejections", [])
    rejected = list(rejected) if isinstance(rejected, list) else []
    rejected_registry = debate.get(
        "reconciliation_rejected_proposal_registry", []
    )
    rejected_registry = (
        list(rejected_registry) if isinstance(rejected_registry, list) else []
    )

    for collection in ("compromise_directives", "compromise_actions"):
        rebound: list[dict[str, Any]] = []
        raw_values = debate.get(collection, [])
        for raw in raw_values if isinstance(raw_values, list) else []:
            if not isinstance(raw, dict):
                continue
            proposal = deepcopy(raw)
            source_proposal_id = str(proposal.get("proposal_id") or "")
            source_identity_content = _stable_proposal_content(proposal)
            source_opinion = _source_opinion_for_proposal(proposal, opinion_rows)
            source_target = _source_target_plan_id(proposal, source_opinion)
            target_evaluation = _candidate_evaluation(
                source_opinion,
                execution_target,
            )
            is_action = bool(proposal.get("action_type"))
            action_type = str(proposal.get("action_type") or "").upper()

            binding_basis = "source_target_matches_judge_selection"
            binding_status = "bound"
            content_reconstructed = False
            rejection_reason: str | None = None
            if action_type == "INSERT_CHARGE":
                rebuilt, rebuild_reason = _rebuild_insert_charge_for_candidate(
                    proposal,
                    target_evaluation=target_evaluation,
                    target_plan=target_plan,
                    execution_target_plan_id=execution_target,
                )
                if rebuilt is None:
                    rejection_reason = rebuild_reason
                else:
                    proposal = rebuilt
                    content_reconstructed = True
                    binding_basis = (
                        "judge_candidate_evaluation.energy_action_candidate"
                    )
                    binding_status = "reconstructed"
            elif is_action and source_target != execution_target:
                rejection_reason = (
                    "candidate_specific_action_cannot_be_retargeted_without_"
                    "candidate_evidence"
                )
            elif is_action:
                rejection_reason = _validate_action_target_references(
                    proposal,
                    target_plan,
                )
            elif source_target != execution_target:
                if target_evaluation is None:
                    rejection_reason = "judge_candidate_evaluation_missing"
                else:
                    proposal = _reground_parameter_evidence(
                        proposal,
                        target_evaluation=target_evaluation,
                        execution_target_plan_id=execution_target,
                    )
                    content_reconstructed = True
                    binding_basis = "judge_candidate_evaluation.evidence"
                    binding_status = "evidence_regrounded"

            binding = {
                "source_target_plan_id": source_target or None,
                "execution_target_plan_id": execution_target,
                "binding_basis": binding_basis,
                "binding_status": (
                    f"rejected:{rejection_reason}"
                    if rejection_reason
                    else binding_status
                ),
            }
            if is_action and not rejection_reason:
                # An action whose evidenced source target already equals the
                # Judge selection may be bound explicitly.  Leaving the field
                # empty would make ToolChain treat it as a wildcard and apply
                # the action to every candidate that happens to share the
                # referenced task/robot identifiers.
                proposal["target_plan_id"] = execution_target
            _set_proposal_binding(proposal, binding)
            if rejection_reason:
                rejection_row = {
                    "agent_name": proposal.get("agent"),
                    "proposal_id": source_proposal_id or None,
                    "proposal": proposal,
                    "reason": rejection_reason,
                    **binding,
                }
                rejected.append(rejection_row)
                evidence = proposal.get("evidence")
                evidence = evidence if isinstance(evidence, dict) else {}
                rejected_registry.append(
                    {
                        "proposal_id": source_proposal_id or None,
                        "proposal_kind": (
                            "structural_action"
                            if is_action
                            else "parameter_directive"
                        ),
                        "source_agent": proposal.get("agent"),
                        "target_plan_id": proposal.get("target_plan_id"),
                        **binding,
                        "proposal_origin": evidence.get(
                            "proposal_origin", "native_round2"
                        ),
                        "authorship": _known_provenance(
                            evidence.get("authorship")
                        ),
                        "llm_authored": _known_provenance(
                            evidence.get("llm_authored"), boolean=True
                        ),
                        "triggered_by_agent_evidence": _known_provenance(
                            evidence.get("triggered_by_agent_evidence"),
                            boolean=True,
                        ),
                        "source_opinion_hash": _known_provenance(
                            evidence.get("source_opinion_hash")
                        ),
                        "source_candidate_evaluation_hash": (
                            _known_provenance(
                                evidence.get(
                                    "source_candidate_evaluation_hash"
                                )
                            )
                        ),
                        "proposed": True,
                        "accepted": False,
                        "consumed": False,
                        "candidate_action_applied": False,
                        "changed": False,
                        "change_observed": False,
                        "adopted": False,
                        "final_plan_adopted": False,
                        "rejected_reason": rejection_reason,
                        "final_causal_status": (
                            "rejected_target_reconciliation"
                        ),
                    }
                )
                continue

            # Proposal identity must bind the final candidate-specific content
            # rather than an earlier source payload.  Binding metadata itself
            # is part of that auditable identity, so even a same-candidate
            # action receives an execution child when reconciliation changes
            # its stable content.  The immediate source ID is retained as the
            # parent; an older, untrusted upstream ID must never replace it.
            identity_content_changed = (
                _stable_proposal_content(proposal) != source_identity_content
            )
            if source_proposal_id and (
                content_reconstructed or identity_content_changed
            ):
                proposal["parent_proposal_id"] = source_proposal_id or None
                proposal.pop("proposal_id", None)
                evidence = proposal.get("evidence")
                if isinstance(evidence, dict):
                    evidence["parent_proposal_id"] = source_proposal_id or None
                    evidence.pop("proposal_id", None)
            rebound.append(proposal)
        debate[collection] = rebound

    debate["compromise_rejections"] = rejected
    debate["reconciliation_rejected_proposal_registry"] = rejected_registry
    debate["candidate_bound_actions"] = [
        deepcopy(item)
        for item in debate.get("compromise_actions", [])
        if isinstance(item, dict)
        and isinstance(item.get("evidence"), dict)
        and isinstance(item["evidence"].get("debate_provenance"), dict)
        and item["evidence"]["debate_provenance"].get(
            "materialization_stage"
        ) == "post_judge_candidate_bound_action_builder"
    ]
    debate["binding_status"] = (
        "bound_to_judge_candidate"
        if debate.get("compromise_directives") or debate.get("compromise_actions")
        else "no_executable_compromise_after_binding"
    )
    candidate_actions = debate.get("candidate_bound_actions", [])
    candidate_rejections = [
        item
        for item in rejected_registry
        if isinstance(item, dict)
        and item.get("proposal_origin")
        == "post_judge_candidate_bound_builder"
    ]
    debate["candidate_bound_action_post_reconciliation"] = {
        "accepted_count": len(candidate_actions),
        "rejected_count": len(candidate_rejections),
        "status": (
            "bound_for_full_validation"
            if candidate_actions
            else "rejected_during_target_reconciliation"
            if candidate_rejections
            else "no_candidate_bound_action"
        ),
    }
    if candidate_rejections and not candidate_actions:
        debate["candidate_bound_action_status"] = (
            "rejected_during_target_reconciliation"
        )


def _reject_all_unbound_compromise_proposals(
    debate: dict[str, Any],
    *,
    reason: str,
    execution_target_plan_id: str | None = None,
) -> None:
    rejected = debate.get("compromise_rejections", [])
    rejected = list(rejected) if isinstance(rejected, list) else []
    rejected_registry = debate.get(
        "reconciliation_rejected_proposal_registry", []
    )
    rejected_registry = (
        list(rejected_registry) if isinstance(rejected_registry, list) else []
    )
    for collection in ("compromise_directives", "compromise_actions"):
        values = debate.get(collection, [])
        for raw in values if isinstance(values, list) else []:
            if not isinstance(raw, dict):
                continue
            proposal = deepcopy(raw)
            source_target = _source_target_plan_id(proposal, None)
            binding = {
                "source_target_plan_id": source_target or None,
                "execution_target_plan_id": execution_target_plan_id,
                "binding_basis": "judge_selection",
                "binding_status": f"rejected:{reason}",
            }
            _set_proposal_binding(proposal, binding)
            rejected.append(
                {
                    "agent_name": proposal.get("agent"),
                    "proposal_id": proposal.get("proposal_id"),
                    "proposal": proposal,
                    "reason": reason,
                    **binding,
                }
            )
            evidence = proposal.get("evidence")
            evidence = evidence if isinstance(evidence, dict) else {}
            rejected_registry.append(
                {
                    "proposal_id": proposal.get("proposal_id"),
                    "proposal_kind": (
                        "structural_action"
                        if proposal.get("action_type")
                        else "parameter_directive"
                    ),
                    "source_agent": proposal.get("agent"),
                    "target_plan_id": proposal.get("target_plan_id"),
                    **binding,
                    "proposal_origin": evidence.get(
                        "proposal_origin", "native_round2"
                    ),
                    "authorship": _known_provenance(
                        evidence.get("authorship")
                    ),
                    "llm_authored": _known_provenance(
                        evidence.get("llm_authored"), boolean=True
                    ),
                    "triggered_by_agent_evidence": _known_provenance(
                        evidence.get("triggered_by_agent_evidence"),
                        boolean=True,
                    ),
                    "source_opinion_hash": _known_provenance(
                        evidence.get("source_opinion_hash")
                    ),
                    "source_candidate_evaluation_hash": _known_provenance(
                        evidence.get("source_candidate_evaluation_hash")
                    ),
                    "proposed": True,
                    "accepted": False,
                    "consumed": False,
                    "candidate_action_applied": False,
                    "changed": False,
                    "change_observed": False,
                    "adopted": False,
                    "final_plan_adopted": False,
                    "rejected_reason": reason,
                    "final_causal_status": "rejected_target_reconciliation",
                }
            )
        debate[collection] = []
    debate["compromise_rejections"] = rejected
    debate["reconciliation_rejected_proposal_registry"] = rejected_registry
    debate["candidate_bound_actions"] = []
    if debate.get("candidate_bound_action_proposals"):
        debate["candidate_bound_action_status"] = (
            "rejected_during_target_reconciliation"
        )
        debate["candidate_bound_action_post_reconciliation"] = {
            "accepted_count": 0,
            "rejected_count": len(
                [
                    item
                    for item in rejected_registry
                    if isinstance(item, dict)
                    and item.get("proposal_origin")
                    == "post_judge_candidate_bound_builder"
                ]
            ),
            "status": "rejected_during_target_reconciliation",
        }
    debate["binding_status"] = "no_executable_compromise_after_binding"


def _source_opinion_for_proposal(
    proposal: dict[str, Any],
    opinions: list[dict[str, Any]],
) -> dict[str, Any] | None:
    provenance = proposal.get("debate_provenance")
    if not isinstance(provenance, dict):
        provenance = proposal.get("execution_provenance")
    if not isinstance(provenance, dict):
        evidence = proposal.get("evidence")
        if isinstance(evidence, dict):
            provenance = evidence.get("debate_provenance")
            if not isinstance(provenance, dict):
                provenance = evidence.get("execution_provenance", {})
        else:
            provenance = {}
    opinion_id = str(provenance.get("source_opinion_id") or "")
    if opinion_id:
        for opinion in opinions:
            if str(opinion.get("opinion_id") or "") == opinion_id:
                return opinion
    source_agent = str(
        provenance.get("source_agent_name") or proposal.get("agent") or ""
    )
    matches = [
        opinion for opinion in opinions
        if str(opinion.get("agent_name") or "") == source_agent
    ]
    return matches[0] if len(matches) == 1 else None


def _source_target_plan_id(
    proposal: dict[str, Any],
    source_opinion: dict[str, Any] | None,
) -> str:
    evidence = proposal.get("evidence")
    evidence = evidence if isinstance(evidence, dict) else {}
    metadata = (
        source_opinion.get("metadata", {})
        if isinstance(source_opinion, dict)
        and isinstance(source_opinion.get("metadata"), dict)
        else {}
    )
    return str(
        proposal.get("source_target_plan_id")
        or proposal.get("target_plan_id")
        or evidence.get("selected_plan_id")
        or metadata.get("selected_plan_id")
        or (source_opinion or {}).get("plan_id")
        or ""
    )


def _candidate_evaluation(
    source_opinion: dict[str, Any] | None,
    candidate_id: str,
) -> dict[str, Any] | None:
    if not isinstance(source_opinion, dict):
        return None
    metadata = source_opinion.get("metadata")
    rows = metadata.get("candidate_evaluations", []) if isinstance(metadata, dict) else []
    for row in rows if isinstance(rows, list) else []:
        if isinstance(row, dict) and str(row.get("plan_id") or "") == candidate_id:
            return row
    return None


def _rebuild_insert_charge_for_candidate(
    proposal: dict[str, Any],
    *,
    target_evaluation: dict[str, Any] | None,
    target_plan: dict[str, Any],
    execution_target_plan_id: str,
) -> tuple[dict[str, Any] | None, str | None]:
    if target_evaluation is None:
        return None, "judge_candidate_evaluation_missing"
    candidate_evidence = target_evaluation.get("evidence")
    candidate_evidence = (
        candidate_evidence if isinstance(candidate_evidence, dict) else {}
    )
    action_candidate = candidate_evidence.get("energy_action_candidate")
    if not isinstance(action_candidate, dict):
        return None, "judge_candidate_energy_action_candidate_missing"
    task_id = str(action_candidate.get("task_id") or "")
    robot_id = str(action_candidate.get("robot_id") or "")
    assignments = {
        str(item.get("task_id")): str(item.get("robot_id"))
        for item in target_plan.get("assignments", [])
        if isinstance(item, dict) and item.get("task_id") and item.get("robot_id")
    }
    if not task_id or not robot_id:
        return None, "judge_candidate_energy_action_reference_missing"
    if assignments.get(task_id) != robot_id:
        return None, "judge_candidate_energy_action_assignment_mismatch"
    charging_position = action_candidate.get("charging_position")
    if not (
        isinstance(charging_position, dict)
        and {"x", "y"}.issubset(charging_position)
    ):
        return None, "judge_candidate_charging_position_missing"
    charger_id = str(action_candidate.get("charger_id") or "").strip()
    # Newly scored candidates carry a physical resource identity.  Historical
    # candidate evidence remains readable, but cannot be upgraded silently by
    # inventing an ID during Judge rebinding.
    modern_resource_evidence = any(
        key in action_candidate
        for key in (
            "charger_id",
            "selection_policy",
            "registered",
            "reachable",
        )
    )
    if modern_resource_evidence and not charger_id:
        return None, "judge_candidate_charger_id_missing"

    rebuilt = deepcopy(proposal)
    rebuilt.update(
        {
            "target_plan_id": execution_target_plan_id,
            "task_id": task_id,
            "robot_id": robot_id,
            "charger_id": charger_id or None,
            "charging_position": deepcopy(charging_position),
            "target_battery": action_candidate.get("target_battery", 90.0),
        }
    )
    original_evidence = rebuilt.get("evidence")
    original_evidence = (
        deepcopy(original_evidence) if isinstance(original_evidence, dict) else {}
    )
    rebuilt["evidence"] = {
        **original_evidence,
        **deepcopy(candidate_evidence),
        "selected_plan_id": execution_target_plan_id,
        "energy_action_candidate": deepcopy(action_candidate),
    }
    _restore_immutable_proposal_provenance(
        rebuilt["evidence"], original_evidence
    )
    return rebuilt, None


def _reground_parameter_evidence(
    proposal: dict[str, Any],
    *,
    target_evaluation: dict[str, Any],
    execution_target_plan_id: str,
) -> dict[str, Any]:
    rebuilt = deepcopy(proposal)
    original_evidence = rebuilt.get("evidence")
    original_evidence = (
        deepcopy(original_evidence) if isinstance(original_evidence, dict) else {}
    )
    target_evidence = target_evaluation.get("evidence")
    target_evidence = deepcopy(target_evidence) if isinstance(target_evidence, dict) else {}
    rebuilt["evidence"] = {
        **original_evidence,
        **target_evidence,
        "source_proposal_evidence": original_evidence,
        "selected_plan_id": execution_target_plan_id,
    }
    # Candidate-specific metrics may be refreshed, but immutable authorship
    # and execution provenance must remain attached to the proposal.
    _restore_immutable_proposal_provenance(
        rebuilt["evidence"], original_evidence
    )
    return rebuilt


def _restore_immutable_proposal_provenance(
    destination: dict[str, Any], source: dict[str, Any]
) -> None:
    """Prevent candidate re-grounding from overwriting proposal authorship."""

    for key in _IMMUTABLE_PROPOSAL_PROVENANCE_FIELDS:
        if key in source:
            destination[key] = deepcopy(source[key])


def _validate_action_target_references(
    proposal: dict[str, Any],
    target_plan: dict[str, Any],
) -> str | None:
    assignments = {
        str(item.get("task_id")): str(item.get("robot_id"))
        for item in target_plan.get("assignments", [])
        if isinstance(item, dict) and item.get("task_id") and item.get("robot_id")
    }
    robots = set(assignments.values()) | {
        str(item.get("robot_id"))
        for item in target_plan.get("robot_schedules", [])
        if isinstance(item, dict) and item.get("robot_id")
    }
    action_type = str(proposal.get("action_type") or "").upper()
    if action_type == "SET_MAPF_PRIORITY":
        return None if str(proposal.get("robot_id") or "") in robots else "target_robot_not_found"
    if action_type == "REASSIGN_TASK":
        task_id = str(proposal.get("task_id") or "")
        if task_id not in assignments:
            return "target_task_not_assigned"
        if proposal.get("from_robot_id") and str(proposal["from_robot_id"]) != assignments[task_id]:
            return "target_from_robot_mismatch"
        return None if str(proposal.get("to_robot_id") or "") in robots else "target_robot_not_found"
    if action_type == "SWAP_TASK_ORDER":
        first = assignments.get(str(proposal.get("task_id") or ""))
        second = assignments.get(str(proposal.get("other_task_id") or ""))
        if first is None or second is None:
            return "target_swap_task_not_assigned"
        return None if first == second else "target_swap_robot_mismatch"
    return None


def _set_proposal_binding(
    proposal: dict[str, Any], binding: dict[str, Any]
) -> None:
    proposal.update(binding)
    evidence = proposal.get("evidence")
    if not isinstance(evidence, dict):
        evidence = {"source_proposal_evidence": evidence}
        proposal["evidence"] = evidence
    evidence.update(binding)


def _stable_proposal_content(value: dict[str, Any]) -> dict[str, Any]:
    def scrub(item: Any) -> Any:
        if isinstance(item, dict):
            return {
                key: scrub(child)
                for key, child in item.items()
                if key not in {
                    "proposal_id",
                    "upstream_proposal_id",
                    "source_proposal_id",
                    "proposal_identity_namespace",
                    "proposal_identity_version",
                    "source_opinion_id",
                    "source_opinion_hash",
                    "opinion_id",
                    "message_id",
                    "request_id",
                    "created_at",
                    "updated_at",
                }
            }
        if isinstance(item, list):
            return [scrub(child) for child in item]
        return deepcopy(item)

    return scrub(value)


def _proposal_final_status(
    outcomes: list[dict[str, Any]],
    *,
    accepted: bool,
    consumed: bool,
    changed: bool,
    adopted: bool,
) -> str:
    if not outcomes:
        return "not_received_by_optimization_loop"
    if not accepted:
        return "rejected_by_validator"
    if not consumed:
        return "accepted_not_consumed"
    if changed and adopted:
        return "adopted_with_observed_joint_change"
    if changed:
        return "observed_joint_change_not_adopted"
    if adopted:
        return "adopted_no_individual_change_attribution"
    return "consumed_no_observed_change"


def _proposal_group_status(rows: list[dict[str, Any]]) -> str:
    if any(item.get("adopted") is True for item in rows):
        return "executed_adopted"
    if any(item.get("consumed") is True for item in rows):
        return "executed_not_adopted"
    if any(item.get("accepted") is True for item in rows):
        return "accepted_not_consumed"
    if rows:
        return "rejected_before_execution"
    return "not_consumed"


def _judge_guidance(
    decision: dict[str, Any] | Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Consume canonical Judge arrays while accepting legacy mixed actions."""

    if not isinstance(decision, dict):
        return [], []
    values: list[Any] = []
    for key in ("optimization_directives", "optimization_actions"):
        raw = decision.get(key, [])
        if isinstance(raw, list):
            values.extend(raw)
    directives: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []
    for raw in values:
        if not isinstance(raw, dict):
            continue
        (actions if raw.get("action_type") else directives).append(dict(raw))
    return directives, actions


def _reconciled_judge_guidance(
    decision: dict[str, Any] | Any,
    *,
    judge_selected_candidate_id: Any,
    opinions: Any,
    candidate_plans: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Apply the same candidate-binding boundary to Judge guidance.

    The LLM-requested candidate can differ from the feasibility-guarded Judge
    candidate.  Structural references are therefore bound to the former and
    rejected if they cannot be proven on the latter; no action can bypass the
    post-Judge target reconciliation used by Debate proposals.
    """

    directives, actions = _judge_guidance(decision)
    if not isinstance(decision, dict) or not (directives or actions):
        return directives, actions, {
            "status": "no_judge_execution_guidance",
            "proposal_registry": [],
            "rejections": [],
        }
    source_target = str(
        decision.get("llm_selected_plan_id")
        or decision.get("selected_plan_id")
        or ""
    )
    source = str(decision.get("decision_source") or "unknown")
    provenance = {
        "source_agent_name": "JudgeAgent",
        "source_agent_role": "judge",
        "source_opinion_id": "judge_decision_execution_guidance",
        "materialization_stage": "post_judge_execution_binding",
    }

    def annotated(raw: dict[str, Any]) -> dict[str, Any]:
        copied = deepcopy(raw)
        copied.setdefault("source_target_plan_id", source_target or None)
        if copied.get("action_type") and not copied.get("target_plan_id"):
            copied["target_plan_id"] = source_target or None
        evidence = copied.get("evidence")
        if not isinstance(evidence, dict):
            evidence = {"source_proposal_evidence": evidence}
            copied["evidence"] = evidence
        evidence.setdefault("selected_plan_id", source_target or None)
        evidence["execution_provenance"] = provenance
        evidence["proposal_origin"] = "judge_decision"
        evidence["authorship"] = "judge_execution_guidance"
        evidence["llm_authored"] = source == "real_api"
        evidence["source_agent_llm_source"] = source
        evidence["causal_claim_scope"] = (
            "judge_proposal_requires_target_reconciliation_and_full_validation"
        )
        return copied

    envelope = {
        "treatment_id": (decision.get("treatment_id") or "judge_execution"),
        "plan_version": decision.get("plan_version"),
        "recommended_candidate_id": source_target or None,
        "compromise_directives": [annotated(item) for item in directives],
        "compromise_actions": [annotated(item) for item in actions],
        "compromise_rejections": [],
    }
    _bind_compromise_proposals(envelope, default_origin="judge_decision")
    synthetic_judge_opinion = {
        "opinion_id": "judge_decision_execution_guidance",
        "agent_name": "JudgeAgent",
        "plan_id": source_target or None,
        "metadata": {
            "selected_plan_id": source_target or None,
            "candidate_evaluations": decision.get(
                "candidate_evaluations", []
            ),
        },
    }
    opinion_rows = [
        item for item in opinions if isinstance(item, dict)
    ] if isinstance(opinions, list) else []
    opinion_rows.append(synthetic_judge_opinion)
    _reconcile_compromise_execution_targets(
        envelope,
        judge_selected_candidate_id=judge_selected_candidate_id,
        opinions=opinion_rows,
        candidate_plans=candidate_plans,
    )
    _bind_compromise_proposals(envelope, default_origin="judge_decision")
    _merge_reconciliation_rejections_into_registry(envelope)
    rebound_directives = [
        item
        for item in envelope.get("compromise_directives", [])
        if isinstance(item, dict)
    ]
    rebound_actions = [
        item
        for item in envelope.get("compromise_actions", [])
        if isinstance(item, dict)
    ]
    return rebound_directives, rebound_actions, {
        "status": envelope.get("binding_status"),
        "source_target_plan_id": source_target or None,
        "execution_target_plan_id": str(
            judge_selected_candidate_id or ""
        )
        or None,
        "proposal_registry": envelope.get(
            "compromise_proposal_registry", []
        ),
        "rejections": envelope.get("compromise_rejections", []),
    }


def _finalize_judge_execution_guidance_audit(
    audit: dict[str, Any] | Any,
    trace: dict[str, Any] | Any,
) -> dict[str, Any]:
    """Close each Judge proposal lifecycle against OptimizationLoop evidence."""

    if not isinstance(audit, dict):
        return {
            "status": "no_judge_execution_guidance",
            "proposal_registry": [],
            "rejections": [],
        }
    finalized = deepcopy(audit)
    registry = [
        item
        for item in finalized.get("proposal_registry", [])
        if isinstance(item, dict)
    ]
    causal_rows: list[dict[str, Any]] = []
    for round_item in (
        trace.get("rounds", []) if isinstance(trace, dict) else []
    ):
        if not isinstance(round_item, dict):
            continue
        round_id = round_item.get(
            "round", round_item.get("optimization_round", 0)
        )
        for item in round_item.get("proposal_causality", []):
            if not isinstance(item, dict):
                continue
            copied = deepcopy(item)
            copied.setdefault("round", round_id)
            causal_rows.append(copied)
    by_id: dict[str, list[dict[str, Any]]] = {}
    for row in causal_rows:
        proposal_id = str(row.get("proposal_id") or "")
        if proposal_id:
            by_id.setdefault(proposal_id, []).append(deepcopy(row))

    resolved: list[dict[str, Any]] = []
    for proposed in registry:
        proposal_id = str(proposed.get("proposal_id") or "")
        outcomes = by_id.get(proposal_id, [])
        accepted = any(row.get("accepted") is True for row in outcomes)
        consumed = any(row.get("consumed") is True for row in outcomes)
        candidate_action_applied = any(
            row.get("candidate_action_applied") is True
            or (
                "candidate_action_applied" not in row
                and row.get("consumed") is True
            )
            for row in outcomes
        )
        changed = any(
            row.get("change_observed") is True for row in outcomes
        )
        final_plan_adopted = any(
            row.get("final_plan_adopted") is True
            or (
                "final_plan_adopted" not in row
                and row.get("adopted") is True
            )
            for row in outcomes
        )
        reconciliation_rejected = str(
            proposed.get("binding_status") or ""
        ).startswith("rejected:") or proposed.get(
            "final_causal_status"
        ) == "rejected_target_reconciliation"
        proposal_lifecycle_closed = bool(
            outcomes or reconciliation_rejected
        )
        resolved.append(
            {
                **deepcopy(proposed),
                "accepted": accepted,
                "consumed": consumed,
                "candidate_action_applied": candidate_action_applied,
                "changed": changed,
                "change_observed": changed,
                "adopted": final_plan_adopted,
                "final_plan_adopted": final_plan_adopted,
                "round_outcomes": outcomes,
                "lifecycle_closed": proposal_lifecycle_closed,
                "final_causal_status": (
                    "rejected_target_reconciliation"
                    if reconciliation_rejected
                    else _proposal_final_status(
                        outcomes,
                        accepted=accepted,
                        consumed=consumed,
                        changed=changed,
                        adopted=final_plan_adopted,
                    )
                ),
            }
        )
    finalized["proposal_registry"] = resolved
    finalized["proposal_causality"] = [
        row
        for proposal_id in {
            str(item.get("proposal_id") or "") for item in resolved
        }
        for row in by_id.get(proposal_id, [])
    ]
    lifecycle_closed = all(
        item.get("lifecycle_closed") is True for item in resolved
    ) if resolved else True
    finalized["lifecycle_closed"] = lifecycle_closed
    finalized["status"] = (
        "incomplete_not_received_by_optimization_loop"
        if not lifecycle_closed
        else "executed_adopted"
        if any(item.get("final_plan_adopted") is True for item in resolved)
        else "executed_not_adopted"
        if any(item.get("consumed") is True for item in resolved)
        else "accepted_not_consumed"
        if any(item.get("accepted") is True for item in resolved)
        else "rejected_before_execution"
        if resolved
        else str(finalized.get("status") or "no_judge_execution_guidance")
    )
    return finalized


def _mark_opinion_adoption(opinions: list[dict[str, Any]], trace: dict[str, Any]) -> None:
    adopted_actions = {
        str(item.get("action"))
        for round_item in trace.get("rounds", [])
        if round_item.get("adopted")
        for item in round_item.get("directives", [])
        if isinstance(item, dict) and item.get("action")
    }
    for opinion in opinions:
        if not isinstance(opinion, dict):
            continue
        metadata = opinion.setdefault("metadata", {})
        suggestion = metadata.get("optimization_suggestion")
        action = metadata.get("optimization_action")
        if action and action in adopted_actions:
            metadata["suggestion_adoption"] = "adopted"
            metadata["adoption_reason"] = "建议已转换为算法参数并用于已采纳的优化轮次。"
        elif suggestion:
            metadata["suggestion_adoption"] = "reviewed_not_adopted"
            metadata["adoption_reason"] = "建议已纳入博弈评估，但未带来更优的算法校验结果。"

        typed_directives = metadata.get("optimization_directives", [])
        if typed_directives:
            accepted_parameters = {
                str(item.get("canonical_parameter") or item.get("parameter"))
                for round_item in trace.get("rounds", [])
                if round_item.get("adopted")
                for item in round_item.get("accepted_parameter_directives", [])
                if isinstance(item, dict)
                and str(item.get("agent")) == str(opinion.get("agent_name"))
            }
            requested_parameters = {
                str(item.get("parameter")) for item in typed_directives if isinstance(item, dict)
            }
            metadata["accepted_parameter_count"] = len(accepted_parameters)
            metadata["suggestion_adoption"] = (
                "adopted" if accepted_parameters else "reviewed_not_adopted"
            )
            metadata["adoption_reason"] = (
                f"Accepted parameters: {sorted(accepted_parameters)}"
                if accepted_parameters
                else f"Reviewed parameters did not enter an adopted round: {sorted(requested_parameters)}"
            )


def _without_executable_guidance(opinion: dict[str, Any]) -> dict[str, Any]:
    """Retain analysis evidence while routing actions through Round2 only."""

    copied = deepcopy(opinion)
    metadata = copied.get("metadata")
    if isinstance(metadata, dict):
        metadata.pop("optimization_directives", None)
        metadata.pop("optimization_actions", None)
        metadata.pop("optimization_action", None)
    return copied


def _prepare_optimization_opinions(
    opinions: Any,
    treatment: Any,
) -> list[dict[str, Any]]:
    """Route direct specialist guidance only in the pure M1 treatment.

    M2--M4 execute proposals through the explicit Debate/Judge registries, so
    their Round-0 opinion payloads remain analysis evidence only.  M1 has no
    Judge or Advisor by design; stripping Dispatcher guidance there would turn
    the single-agent treatment into an unlabelled QualityGate baseline.
    """

    preserve_direct = bool(
        treatment is not None and treatment.treatment_id == "M1"
    )
    prepared = [
        deepcopy(item) if preserve_direct else _without_executable_guidance(item)
        for item in (opinions if isinstance(opinions, list) else [])
        if isinstance(item, dict)
    ]
    if preserve_direct:
        for opinion in prepared:
            _bind_m1_direct_agent_proposals(opinion)
    return prepared


def _bind_m1_direct_agent_proposals(opinion: dict[str, Any]) -> None:
    """Give the pure Dispatcher treatment a complete causal identity."""

    metadata = opinion.get("metadata")
    if not isinstance(metadata, dict):
        return
    agent_name = str(opinion.get("agent_name") or "DispatcherAgent")
    llm_source = str(metadata.get("llm_source") or "unknown")
    for collection, kind in (
        ("optimization_directives", "parameter_directive"),
        ("optimization_actions", "structural_action"),
    ):
        values = metadata.get(collection, [])
        if not isinstance(values, list):
            continue
        for index, proposal in enumerate(values):
            if not isinstance(proposal, dict):
                continue
            evidence = proposal.get("evidence")
            if not isinstance(evidence, dict):
                evidence = {"source_proposal_evidence": evidence}
                proposal["evidence"] = evidence
            evidence.setdefault("proposal_origin", "m1_direct_agent")
            evidence.setdefault("authorship", "dispatcher_direct_guidance")
            evidence.setdefault("llm_authored", llm_source == "real_api")
            evidence.setdefault("source_agent_llm_source", llm_source)
            evidence.setdefault(
                "causal_claim_scope",
                "single_agent_proposal_requires_full_pipeline_validation",
            )
            payload = {
                "identity_namespace": "m1_direct_agent",
                "proposal_kind": kind,
                "proposal_index": index,
                "agent_name": agent_name,
                "plan_id": opinion.get("plan_id")
                or metadata.get("selected_plan_id"),
                "proposal": _stable_proposal_content(proposal),
            }
            encoded = json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ).encode("utf-8")
            proposal_id = (
                f"m1_{hashlib.sha256(encoded).hexdigest()[:16]}"
            )
            upstream_id = str(proposal.get("proposal_id") or "")
            if upstream_id and upstream_id != proposal_id:
                evidence.setdefault("upstream_proposal_id", upstream_id)
            proposal["proposal_id"] = proposal_id
            evidence["proposal_id"] = proposal_id
            evidence["proposal_identity_namespace"] = "m1_direct_agent"
            evidence["proposal_identity_version"] = "coordinator_v2"


def _m1_direct_proposal_registry(
    opinions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    registry: list[dict[str, Any]] = []
    for opinion in opinions:
        if not isinstance(opinion, dict):
            continue
        metadata = opinion.get("metadata")
        if not isinstance(metadata, dict):
            continue
        for collection, kind in (
            ("optimization_directives", "parameter_directive"),
            ("optimization_actions", "structural_action"),
        ):
            for proposal in metadata.get(collection, []):
                if not isinstance(proposal, dict):
                    continue
                evidence = proposal.get("evidence")
                evidence = evidence if isinstance(evidence, dict) else {}
                proposal_id = str(
                    proposal.get("proposal_id")
                    or evidence.get("proposal_id")
                    or ""
                )
                if not proposal_id:
                    continue
                registry.append(
                    {
                        "proposal_id": proposal_id,
                        "proposal_kind": kind,
                        "source_agent": proposal.get("agent")
                        or opinion.get("agent_name"),
                        "target_plan_id": proposal.get("target_plan_id")
                        or opinion.get("plan_id")
                        or metadata.get("selected_plan_id"),
                        "proposal_origin": "m1_direct_agent",
                        "authorship": _known_provenance(
                            evidence.get("authorship")
                        ),
                        "llm_authored": _known_provenance(
                            evidence.get("llm_authored"), boolean=True
                        ),
                        "source_agent_llm_source": evidence.get(
                            "source_agent_llm_source"
                        ),
                        "triggered_by_agent_evidence": _known_provenance(
                            evidence.get("triggered_by_agent_evidence"),
                            boolean=True,
                        ),
                        "source_opinion_hash": _known_provenance(
                            evidence.get("source_opinion_hash")
                        ),
                        "source_candidate_evaluation_hash": (
                            _known_provenance(
                                evidence.get(
                                    "source_candidate_evaluation_hash"
                                )
                            )
                        ),
                        "proposed": True,
                        "accepted": False,
                        "consumed": False,
                        "candidate_action_applied": False,
                        "changed": False,
                        "change_observed": False,
                        "adopted": False,
                        "final_plan_adopted": False,
                        "final_causal_status": "proposed_not_evaluated",
                    }
                )
    return registry


def _build_m1_direct_proposal_audit(
    opinions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Describe either an executable Dispatcher proposal or a valid no-op.

    A healthy plan can legitimately leave the single Dispatcher treatment
    without a structural action or parameter directive.  That is different
    from losing the Dispatcher opinion entirely.  The explicit evidence below
    lets the research runner distinguish those cases without selecting only
    samples in which an action happened to be proposed.
    """

    dispatcher_opinions = [
        opinion
        for opinion in opinions
        if isinstance(opinion, dict)
        and str(opinion.get("agent_name") or "") == "DispatcherAgent"
        and str(opinion.get("opinion_id") or "")
    ]
    registry = _m1_direct_proposal_registry(dispatcher_opinions)
    if registry:
        return {
            "status": "proposed_not_evaluated",
            "proposal_registry": registry,
            "rejections": [],
            "lifecycle_closed": False,
        }

    no_action_evidence = {
        "source_agent": "DispatcherAgent",
        "dispatcher_opinion_count": len(dispatcher_opinions),
        "dispatcher_opinion_ids": [
            str(opinion.get("opinion_id"))
            for opinion in dispatcher_opinions
        ],
        "guidance_collections_inspected": [
            "metadata.optimization_directives",
            "metadata.optimization_actions",
        ],
        "executable_proposal_count": 0,
        "decision": "no_action_proposed",
        "reason": "dispatcher_returned_no_typed_executable_guidance",
    }
    if dispatcher_opinions:
        return {
            "status": "no_action_proposed",
            "proposal_registry": [],
            "rejections": [],
            "lifecycle_closed": True,
            "no_action_evidence": no_action_evidence,
        }
    return {
        "status": "missing_dispatcher_opinion",
        "proposal_registry": [],
        "rejections": [
            {
                "reason": "dispatcher_opinion_missing",
                "source_agent": "DispatcherAgent",
            }
        ],
        "lifecycle_closed": False,
        "no_action_evidence": no_action_evidence,
    }
