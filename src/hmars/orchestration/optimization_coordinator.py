"""LangGraph optimization node connecting specialist opinions to algorithm regeneration."""

from __future__ import annotations

import time
from copy import deepcopy
from typing import Any, Callable

from hmars.a2a.debate import A2ADebateCoordinator
from hmars.a2a.message_bus import A2AMessageBus
from hmars.llm import AgentLLMService
from hmars.mcp_tools.tool_chain import ToolChainRunner
from hmars.orchestration.graph_state import append_event
from hmars.orchestration.experiment_treatment import normalize_experiment_treatment
from hmars.orchestration.optimization_loop import OptimizationLoop
from hmars.orchestration.agent_contribution import build_agent_contribution_report, save_agent_contribution_report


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
        optimization_opinions = [
            _without_executable_guidance(item)
            for item in state.get("a2a_opinions", [])
            if isinstance(item, dict)
        ]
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
                    "plan_id": debate.get("recommended_candidate_id"),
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
        parameter_directives, structural_actions = _judge_guidance(
            state.get("judge_decision") or {}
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
        )
        if compromise_directives or compromise_actions:
            trace_rounds = (
                result.get("optimization_trace", {}).get("rounds", [])
                if isinstance(result.get("optimization_trace"), dict)
                else []
            )
            adopted = any(
                isinstance(item, dict)
                and item.get("round", item.get("optimization_round", 0)) != 0
                and bool(item.get("adopted"))
                for item in trace_rounds
            )
            debate["compromise_execution_status"] = (
                "adopted_after_algorithm_regeneration"
                if adopted
                else "reviewed_not_adopted"
            )
            debate["compromise_result_plan_id"] = (
                (result.get("best_plan") or {}).get("plan_id")
                if adopted and isinstance(result.get("best_plan"), dict)
                else None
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
