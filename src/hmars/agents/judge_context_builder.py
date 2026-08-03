"""Compact, evidence-preserving context for JudgeAgent LLM calls."""

from __future__ import annotations

import json
from typing import Any

from hmars.rag.serialization import to_jsonable


PLAN_METRICS = (
    "canonical_score",
    "game_total_score",
    "order_fulfillment_score",
    "deadline_satisfaction_score",
    "path_efficiency_score",
    "traffic_safety_score",
    "energy_safety_score",
    "charging_efficiency_score",
    "load_balance_score",
    "rule_compliance_score",
    "assigned_task_count",
    "unassigned_task_count",
    "traffic_conflict_count",
    "traffic_severity_score",
    "energy_risk_score",
    "energy_low_battery_robot_count",
    "rule_violation_count",
    "rule_critical_violation_count",
    "hard_constraint_feasible",
    "hard_violation_count",
)


class JudgeContextBuilder:
    """Remove paths/maps while retaining evidence needed for final selection."""

    def build(
        self,
        state: dict[str, Any],
        candidate_evaluations: list[dict[str, Any]],
        best_plan: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return prompt variables and measurable context-reduction metadata."""

        original = {
            "best_plan": best_plan,
            "candidate_plans": state.get("candidate_plans", []),
            "game_summary": state.get("game_summary", {}),
            "traffic_summary": state.get("traffic_summary", {}),
            "charging_summary": state.get("charging_summary", {}),
            "simulation_result": state.get("simulation_result", {}),
            "rule_summary": state.get("rule_summary", {}),
            "a2a_opinions": state.get("a2a_opinions", []),
            "a2a_debate": state.get("a2a_debate", {}),
            "optimization_trace": state.get("optimization_trace", {}),
        }
        candidate_summary = self._candidate_summary(state, candidate_evaluations)
        agent_votes = self._agent_votes(state)
        debate = (
            state.get("a2a_debate", {})
            if isinstance(state.get("a2a_debate"), dict)
            else {}
        )
        debate_arguments = (
            self._debate_arguments(debate)
            if debate.get("judge_consumption_enabled", True)
            else []
        )
        optimization_history = self._optimization_history(state.get("optimization_trace", {}))
        variables = {
            "best_plan": self._plan_summary(best_plan),
            "game_summary": self._metric_summary(state),
            "rule_summary": self._rule_summary(state.get("rule_summary", {}), best_plan),
            "candidate_plans": candidate_summary,
            "agent_votes": agent_votes,
            "debate_arguments": debate_arguments,
            "optimization_history": optimization_history,
            # Keep the legacy prompt variable for API/prompt compatibility, but
            # populate it with compact evidence rather than duplicated plans.
            "a2a_opinions": {
                "agent_votes": agent_votes,
                "debate_arguments": debate_arguments,
                "optimization_history": optimization_history,
            },
        }
        original_chars = _json_chars(original)
        context_chars = _json_chars(variables)
        reduction = 1.0 - (context_chars / max(original_chars, 1))
        return variables, {
            "judge_context_original_chars": original_chars,
            "judge_context_chars": context_chars,
            "judge_context_reduction_ratio": round(max(0.0, reduction), 4),
            "judge_context_excluded": ["assignments", "paths", "routes", "map", "frames"],
        }

    @staticmethod
    def _plan_summary(plan: dict[str, Any]) -> dict[str, Any]:
        metrics = plan.get("metrics", {}) if isinstance(plan.get("metrics"), dict) else {}
        return {
            "plan_id": plan.get("plan_id"),
            "strategy_name": plan.get("strategy_name"),
            "total_score": plan.get("total_score"),
            "feasible": (
                metrics.get("hard_constraint_feasible") is True
                and _is_zero_number(metrics.get("hard_violation_count"))
            ),
            "metrics": _pick(metrics, PLAN_METRICS),
            "violations": _compact_list(plan.get("violations", []), 8, 240),
        }

    def _candidate_summary(
        self,
        state: dict[str, Any],
        evaluations: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        plans = {
            str(item.get("plan_id")): item
            for item in state.get("candidate_plans", [])
            if isinstance(item, dict) and item.get("plan_id")
        }
        rows = []
        for evaluation in evaluations[:12]:
            plan = plans.get(str(evaluation.get("plan_id")), {})
            summary = self._plan_summary(plan)
            rows.append(
                {
                    **summary,
                    "objective_score": evaluation.get("objective_score"),
                    "agent_utility": evaluation.get("agent_utility"),
                    "risk": evaluation.get("risk"),
                    "evidence": evaluation.get("evidence", {}),
                    "assignment_count": evaluation.get("assignment_count"),
                    "robot_count": evaluation.get("robot_count"),
                }
            )
        return rows

    @staticmethod
    def _metric_summary(state: dict[str, Any]) -> dict[str, Any]:
        game = state.get("game_summary", {}) if isinstance(state.get("game_summary"), dict) else {}
        traffic = state.get("traffic_summary", {}) if isinstance(state.get("traffic_summary"), dict) else {}
        charging = state.get("charging_summary", {}) if isinstance(state.get("charging_summary"), dict) else {}
        simulation = state.get("simulation_result", {}) if isinstance(state.get("simulation_result"), dict) else {}
        simulation_metrics = simulation.get("metrics", {}) if isinstance(simulation.get("metrics"), dict) else {}
        return {
            "game": _pick(
                game,
                (
                    "best_plan_id", "best_strategy", "best_score", "preference_score",
                    "quality_level", "completion_rate",
                ),
            ),
            "traffic": _pick(
                traffic,
                ("traffic_conflict_count", "traffic_severity_score", "has_critical_conflict", "deadlock_risk_count"),
            ),
            "charging": _pick(
                charging,
                ("energy_risk_score", "energy_low_battery_robot_count", "queue_for_charging_count", "min_battery"),
            ),
            "simulation": _pick(
                {**simulation_metrics, **simulation},
                ("completion_rate", "completed_task_count", "failed_task_count", "collision_count", "total_replan_count", "min_battery"),
            ),
        }

    @staticmethod
    def _rule_summary(rule_summary: Any, best_plan: dict[str, Any]) -> dict[str, Any]:
        summary = rule_summary if isinstance(rule_summary, dict) else {}
        metrics = best_plan.get("metrics", {}) if isinstance(best_plan.get("metrics"), dict) else {}
        return {
            **_pick(
                summary,
                ("total_rule_violation_count", "critical_violation_count", "average_compliance_score", "recommendations"),
            ),
            "rule_compliance_score": metrics.get("rule_compliance_score"),
            "rule_violation_count": metrics.get("rule_violation_count"),
            "rule_critical_violation_count": metrics.get("rule_critical_violation_count"),
            "violations": _compact_list(summary.get("violations", best_plan.get("violations", [])), 8, 240),
        }

    @staticmethod
    def _agent_votes(state: dict[str, Any]) -> list[dict[str, Any]]:
        rows = []
        for opinion in state.get("a2a_opinions", [])[:16]:
            if not isinstance(opinion, dict):
                continue
            metadata = opinion.get("metadata", {}) if isinstance(opinion.get("metadata"), dict) else {}
            rows.append(
                {
                    "agent_name": opinion.get("agent_name"),
                    "selected_plan_id": metadata.get("selected_plan_id") or opinion.get("plan_id"),
                    "position": opinion.get("position"),
                    "confidence": opinion.get("confidence"),
                    "reason": _short(opinion.get("reason"), 420),
                    "recommendation": _short(opinion.get("recommendation"), 240),
                    "optimization_directives": _directive_summary(metadata.get("optimization_directives", [])),
                    "optimization_actions": _action_summary(metadata.get("optimization_actions", [])),
                }
            )
        return rows

    @staticmethod
    def _debate_arguments(debate: Any) -> list[dict[str, Any]]:
        if not isinstance(debate, dict):
            return []
        rows = []
        for message in debate.get("messages", [])[:24]:
            if not isinstance(message, dict):
                continue
            payload = message.get("payload", {}) if isinstance(message.get("payload"), dict) else {}
            rows.append(
                {
                    "round_id": payload.get("round_id", (message.get("metadata") or {}).get("round_id")),
                    "from_agent": message.get("from_agent"),
                    "to_agent": message.get("to_agent"),
                    "candidate_id": payload.get("candidate_id") or payload.get("plan_id"),
                    "position": payload.get("position"),
                    "argument": _short(payload.get("argument") or payload.get("reason"), 420),
                    "confidence": message.get("confidence"),
                    "utility_change": payload.get("utility_change"),
                }
            )
        return rows

    @staticmethod
    def _optimization_history(trace: Any) -> list[dict[str, Any]]:
        if not isinstance(trace, dict):
            return []
        rows = []
        for round_item in trace.get("rounds", [])[-6:]:
            if not isinstance(round_item, dict):
                continue
            rows.append(
                {
                    "optimization_round": round_item.get("optimization_round", round_item.get("round")),
                    "before_score": round_item.get("before_score"),
                    "after_score": round_item.get("after_score", round_item.get("best_score")),
                    "adopted": round_item.get("adopted"),
                    "changed_parameters": round_item.get("changed_parameters", []),
                    "accepted_reason": _short(round_item.get("accepted_reason"), 240),
                    "rejected_reason": _short(round_item.get("rejected_reason"), 240),
                }
            )
        return rows


def _pick(source: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {key: source.get(key) for key in keys if key in source}


def _short(value: Any, limit: int) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if len(text) <= limit else text[:limit] + "…"


def _compact_list(value: Any, limit: int, char_limit: int) -> list[Any]:
    if not isinstance(value, list):
        return []
    return [_short(item, char_limit) if not isinstance(item, dict) else to_jsonable(item) for item in value[:limit]]


def _directive_summary(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    keys = ("agent", "target", "parameter", "operation", "value", "reason", "confidence")
    return [_pick(item, keys) for item in value[:4] if isinstance(item, dict)]


def _action_summary(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    keys = (
        "agent",
        "action_type",
        "target_plan_id",
        "task_id",
        "other_task_id",
        "robot_id",
        "from_robot_id",
        "to_robot_id",
        "target_battery",
        "priority",
        "reason",
        "confidence",
    )
    return [_pick(item, keys) for item in value[:4] if isinstance(item, dict)]


def _json_chars(value: Any) -> int:
    return len(json.dumps(to_jsonable(value), ensure_ascii=False, default=str, separators=(",", ":")))


def _is_zero_number(value: Any) -> bool:
    try:
        return value is not None and float(value) == 0
    except (TypeError, ValueError):
        return False
