"""JudgeAgent implementation."""

from __future__ import annotations

from typing import Any

from hmars.agents.base_agent import BaseAgent
from hmars.agents.candidate_evaluation import (
    apply_candidate_metadata,
    enrich_candidate_analysis,
    evaluate_candidate_plans,
)
from hmars.a2a.schemas import A2AMessagePayload
from hmars.core.enums import AgentRole, MessageType
from hmars.core.models import SchedulePlan
from hmars.agents.judge_context_builder import JudgeContextBuilder
from hmars.orchestration.graph_state import append_event
from hmars.rag.serialization import to_jsonable


class JudgeAgent(BaseAgent):
    """Aggregate opinions, scores, rules, and LLM output into a decision."""

    def __init__(self, llm_service, message_bus=None):
        super().__init__("JudgeAgent", AgentRole.JUDGE, llm_service, message_bus)

    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        best_plan = SchedulePlan(**state["best_plan"])
        candidate_evaluations = evaluate_candidate_plans(
            state.get("candidate_plans", []),
            "dispatch",
            tasks=state.get("tasks", []),
        )
        judge_context, context_metadata = JudgeContextBuilder().build(
            state,
            candidate_evaluations,
            to_jsonable(best_plan),
        )
        response = self.call_llm(
            "judge",
            judge_context,
            response_format="json",
            metadata={
                "best_plan_id": best_plan.plan_id,
                "best_score": state.get("game_summary", {}).get("best_score", best_plan.metrics.get("game_total_score", 0)),
                "rule_violation_count": best_plan.metrics.get("rule_violation_count", 0),
                "rule_critical_violation_count": best_plan.metrics.get("rule_critical_violation_count", 0),
                "candidate_ids": [item["plan_id"] for item in candidate_evaluations],
                "debate_recommended_id": (
                    state.get("a2a_debate", {}).get("recommended_candidate_id")
                    if state.get("a2a_debate", {}).get(
                        "judge_consumption_enabled", True
                    )
                    else None
                ),
                **context_metadata,
            },
        )
        analysis = self.build_llm_analysis(response, "JudgeAgent decision generated.", response_format="json")
        analysis = enrich_candidate_analysis(analysis, candidate_evaluations, self.agent_name, "dispatch")
        decision = dict(analysis.get("raw", {})) if isinstance(analysis.get("raw"), dict) else {}
        if not decision:
            decision = {
                "decision": "manual_review",
                "selected_plan_id": best_plan.plan_id,
                "reason": analysis.get("reason", "JudgeAgent fallback decision."),
                "key_strengths": [],
                "key_risks": ["llm_response_unavailable"],
                "recommended_actions": ["manual_review"],
            }
        decision.setdefault("decision", "manual_review")
        decision.setdefault("selected_plan_id", best_plan.plan_id)
        decision.setdefault("reason", analysis.get("reason", "JudgeAgent decision generated."))
        decision.setdefault("key_strengths", [])
        decision.setdefault("key_risks", [])
        decision.setdefault("recommended_actions", [])
        # Canonical Judge contract: parameter patches and structural schedule
        # edits are distinct.  enrich_candidate_analysis already normalizes
        # legacy payloads that placed directives in optimization_actions.
        decision["optimization_directives"] = analysis.get(
            "optimization_directives", []
        )
        decision["optimization_actions"] = analysis.get(
            "optimization_actions", []
        )
        decision["candidate_evaluations"] = candidate_evaluations
        # Preserve the model-requested candidate separately.  The deterministic
        # feasibility guard below may replace it, and execution guidance must
        # never be silently rebound across those two candidate versions.
        decision["llm_selected_plan_id"] = decision.get("selected_plan_id")
        selected_plan, selection_reason = _select_judged_plan(
            state.get("candidate_plans", []),
            best_plan.model_dump(mode="json"),
            str(decision.get("selected_plan_id") or ""),
            state.get("a2a_debate", {}),
        )
        best_plan = SchedulePlan(**selected_plan)
        state["best_plan"] = selected_plan
        state.setdefault("game_summary", {}).update(
            {
                "best_plan_id": best_plan.plan_id,
                "best_strategy": best_plan.strategy_name,
                "best_score": best_plan.metrics.get("game_total_score", best_plan.total_score),
            }
        )
        decision["selected_plan_id"] = best_plan.plan_id
        decision["plan_replaced"] = best_plan.plan_id != str((state.get("algorithmic_best_plan") or {}).get("plan_id"))
        decision["selection_reason"] = selection_reason
        # ``reason`` is the immutable model-authored rationale for the model's
        # requested candidate.  The feasibility guard may select a different
        # authoritative candidate, so downstream evidence must use this
        # separate effective reason instead of silently rebinding the raw text.
        decision["effective_selection_reason"] = selection_reason
        decision["decision_source"] = analysis.get("llm_source")
        decision["llm_metadata"] = self.llm_metadata(analysis)
        if best_plan.metrics.get("rule_critical_violation_count", 0) or best_plan.metrics.get("traffic_severity_score", 0) >= 5:
            decision.setdefault("key_risks", []).append("critical safety or rule risk present")
            decision["reason"] = f"{decision.get('reason', '')} Critical rule or traffic risk is present.".strip()
        state["judge_decision"] = decision
        state.setdefault("metadata", {})["judge_selected_candidate_id"] = best_plan.plan_id
        debate = state.get("a2a_debate")
        if isinstance(debate, dict):
            pre_judge_status = debate.get("status")
            consumed_debate = bool(
                debate.get("judge_consumption_enabled", True)
            )
            debate.update(
                {
                    "status": "judge_resolved",
                    "pre_judge_status": pre_judge_status,
                    "judge_round": 3 if consumed_debate else None,
                    "judge_resolution_stage": (
                        "debate_round_3"
                        if consumed_debate
                        else "post_treatment_selection"
                    ),
                    "judge_selected_candidate_id": best_plan.plan_id,
                    "judge_consumed_debate": consumed_debate,
                }
            )
            state["metadata"]["a2a_debate"] = debate
        self.record_llm_analysis(state, "judge_llm_analysis", {**analysis, "decision": decision})
        effective_reason = str(
            decision.get("effective_selection_reason")
            or decision.get("selection_reason")
            or decision.get("reason")
            or "JudgeAgent decision generated."
        )
        payload = A2AMessagePayload(
            objective="global_game_balance",
            plan_id=best_plan.plan_id,
            position="decide",
            reason=effective_reason,
            recommendation=decision.get("decision"),
            risks=decision.get("key_risks", []),
            strengths=decision.get("key_strengths", []),
            action_items=decision.get("recommended_actions", []),
            metadata={
                **self.llm_metadata(analysis),
                "optimization_directives": decision.get(
                    "optimization_directives", []
                ),
                "optimization_actions": decision.get("optimization_actions", []),
            },
            round_id=3,
            plan_version=f"{best_plan.plan_id}:judge-final",
            candidate_id=best_plan.plan_id,
            argument=effective_reason,
            utility_change=float(
                state.get("a2a_debate", {}).get("utility_change_by_candidate", {}).get(best_plan.plan_id, 0.0)
            ),
        )
        opinion = self.opinion_builder.build_judge_decision_opinion(
            best_plan,
            {**state.get("game_summary", {}), "decision_reason": effective_reason},
        )
        opinion = self.apply_llm_to_opinion(
            opinion,
            {**analysis, "reason": effective_reason, "position": "decide"},
        )
        opinion = apply_candidate_metadata(opinion, analysis)
        message = self.opinion_builder.opinions_to_messages([opinion], to_agent="ReportAgent")[0]
        message.payload = payload
        message.message_type = MessageType.DECISION
        self.message_bus.publish(message)
        state.setdefault("a2a_opinions", []).append(to_jsonable(opinion))
        state.setdefault("a2a_messages", []).append(to_jsonable(message))
        return append_event(state, "judge", "JudgeAgent produced final decision.", decision)


def _select_judged_plan(
    candidates: list[dict[str, Any]],
    fallback: dict[str, Any],
    requested_plan_id: str,
    debate: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    """Apply Judge/debate evidence to candidate selection with feasibility priority."""

    valid = [item for item in candidates if isinstance(item, dict) and item.get("plan_id")]
    if not valid:
        return fallback, "No candidate list was available; retained the algorithmic best plan."
    by_id = {str(item["plan_id"]): item for item in valid}
    treatment_selected_id = (
        str(debate.get("recommended_candidate_id") or "")
        if debate.get("deterministic_selection_enabled") is True
        else ""
    )
    treatment_selected = by_id.get(treatment_selected_id)
    if treatment_selected and _explicitly_feasible(treatment_selected):
        return treatment_selected, (
            f"Selected feasible {treatment_selected_id} from deterministic "
            f"{debate.get('selection_policy') or 'debate treatment'} result."
        )
    debate_enabled = bool(debate.get("judge_consumption_enabled", True))
    debate_id = (
        str(debate.get("recommended_candidate_id") or "")
        if debate_enabled
        else ""
    )
    for source, plan_id in (("judge_llm", requested_plan_id), ("debate", debate_id)):
        candidate = by_id.get(plan_id)
        if candidate and _explicitly_feasible(candidate):
            return candidate, f"Selected feasible {plan_id} from {source} recommendation."
    utility = (
        debate.get("utility_change_by_candidate", {})
        if debate_enabled
        and isinstance(debate.get("utility_change_by_candidate"), dict)
        else {}
    )
    selected = max(
        valid,
        key=lambda item: (
            _explicitly_feasible(item),
            -_hard_violation_count(item),
            float((item.get("metrics") or {}).get("game_total_score", item.get("total_score", 0)))
            + float(utility.get(str(item.get("plan_id")), 0)),
        ),
    )
    return selected, (
        "Judge fallback maximized explicit feasibility, minimized hard "
        "violations, then applied debate-adjusted utility."
        if debate_enabled
        else "Judge fallback maximized explicit feasibility, minimized hard "
        "violations, and ignored debate evidence for this treatment."
    )


def _explicitly_feasible(candidate: dict[str, Any]) -> bool:
    """Fail closed when hard-constraint evidence is absent or malformed."""

    metrics = candidate.get("metrics")
    if not isinstance(metrics, dict):
        return False
    if metrics.get("hard_constraint_feasible") is not True:
        return False
    if "hard_violation_count" not in metrics:
        return False
    try:
        return float(metrics["hard_violation_count"]) == 0
    except (TypeError, ValueError):
        return False


def _hard_violation_count(candidate: dict[str, Any]) -> float:
    metrics = candidate.get("metrics")
    if not isinstance(metrics, dict) or "hard_violation_count" not in metrics:
        return float("inf")
    try:
        return float(metrics["hard_violation_count"])
    except (TypeError, ValueError):
        return float("inf")
