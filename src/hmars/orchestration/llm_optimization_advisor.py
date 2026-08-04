"""Controlled LLM optimization advice for the H-MARS orchestration layer."""

from __future__ import annotations

from typing import Any

from hmars.llm import AgentLLMService
from hmars.llm.mock_client import MockLLMClient
from hmars.llm.structured_output import parse_json_response
from hmars.rag.serialization import to_jsonable


class LLMOptimizationAdvisor:
    """Ask an LLM for optimization directives, with deterministic fallback."""

    def __init__(self, llm_service: AgentLLMService | None = None):
        self.llm_service = llm_service

    def advise(
        self,
        user_goal: str,
        target_plan: dict[str, Any],
        quality_gate: dict[str, Any],
        candidate_plans: list[dict[str, Any]] | None = None,
        agent_opinions: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Return normalized optimization advice."""

        fallback = _algorithmic_advice(user_goal, target_plan, quality_gate)
        if not self.llm_service:
            return fallback

        response = self.llm_service.run_prompt(
            "optimization_advisor",
            {
                "user_goal": user_goal,
                "target_plan_id": target_plan.get("plan_id"),
                "quality_gate": _compact(quality_gate),
                "plan_metrics": _compact(target_plan.get("metrics", {})),
                "candidate_summary": _compact(_candidate_summary(candidate_plans or [])),
                "agent_guidance": _compact(_agent_guidance(agent_opinions or [])),
            },
            response_format="json",
            metadata={
                "agent_name": "LLMOptimizationAdvisor",
                "target_plan_id": target_plan.get("plan_id"),
                "max_tokens": 3072,
            },
        )
        if response.success and response.content:
            parsed = parse_json_response(response.content)
            if parsed.success and parsed.data:
                normalized = _normalize_advice(parsed.data, target_plan, quality_gate)
                normalized["advisor_source"] = _advisor_source(response)
                normalized["llm_success"] = True
                normalized["real_api_success"] = (
                    normalized["advisor_source"] == "real_api"
                )
                normalized["llm_model"] = response.model
                normalized["llm_error"] = None
                normalized["algorithmic_fallback"] = fallback
                return normalized
            fallback["advisor_source"] = "algorithmic_advisor"
            fallback["real_api_success"] = False
            fallback["llm_error"] = parsed.error or "LLM advisor JSON parsing failed"
            fallback["llm_model"] = response.model
            return fallback

        fallback["advisor_source"] = _advisor_source(response)
        fallback["real_api_success"] = False
        fallback["llm_error"] = response.error or "LLM optimization advice unavailable"
        fallback["llm_model"] = response.model
        return fallback


def _advisor_source(response: Any) -> str:
    if isinstance(getattr(response, "provider", None), str) and response.provider == "mock":
        return "mock_fallback"
    if isinstance(getattr(response, "provider", None), str) and response.provider == "openai_compatible":
        return "real_api" if response.success else "real_api_failed"
    if isinstance(getattr(response, "provider", None), str):
        return response.provider if response.success else f"{response.provider}_failed"
    client = getattr(response, "client", None)
    if isinstance(client, MockLLMClient):
        return "mock_fallback"
    return "unknown"


def _algorithmic_advice(user_goal: str, target_plan: dict[str, Any], quality_gate: dict[str, Any]) -> dict[str, Any]:
    del user_goal
    metrics = target_plan.get("metrics", {}) if isinstance(target_plan.get("metrics"), dict) else {}
    directives: list[dict[str, Any]] = []
    score_adjustments: list[dict[str, Any]] = []
    constraints: list[dict[str, Any]] = []
    focus_global_load = (
        _num(metrics.get("deadline_satisfaction_score")) < 0.60
        or _num(metrics.get("load_balance_score")) < 0.75
    )

    if not focus_global_load and (
        _num(metrics.get("traffic_conflict_count")) > 0
        or _num(metrics.get("traffic_severity_score")) >= 3
    ):
        directives.append(
            {
                "action": "increase_traffic_safety_weight",
                "reason": "当前方案存在交通冲突、拥堵或窄通道风险",
                "expected_effect": "降低交通冲突概率",
                "strength": 0.12,
            }
        )
        score_adjustments.append({"objective": "traffic_safety", "delta": 0.10, "reason": "提高交通安全权重"})
        constraints.append({"type": "avoid_congestion_and_narrow_aisles", "enabled": True})
    if not focus_global_load and (
        _num(metrics.get("energy_risk_score")) > 0.4
        or _num(metrics.get("energy_low_battery_robot_count")) > 0
    ):
        directives.append(
            {
                "action": "penalize_low_battery_long_distance_assignment",
                "reason": "低电量机器人执行长距离任务会增加任务失败风险",
                "expected_effect": "减少电量耗尽和中途充电风险",
                "strength": 0.10,
            }
        )
        score_adjustments.append({"objective": "energy_safety", "delta": 0.08, "reason": "提高电量安全权重"})
        constraints.append({"type": "avoid_low_battery_long_distance", "enabled": True})
    if not focus_global_load and (
        _num(metrics.get("rule_violation_count")) > 0
        or _num(metrics.get("rule_critical_violation_count")) > 0
    ):
        directives.append(
            {
                "action": "increase_rule_compliance_weight",
                "reason": "当前方案存在规则违规风险",
                "expected_effect": "优先选择规则合规性更高的候选方案",
                "strength": 0.12,
            }
        )
        score_adjustments.append({"objective": "rule_compliance", "delta": 0.10, "reason": "提高规则合规权重"})
        constraints.append({"type": "respect_rule_rag_hard_constraints", "enabled": True})
    if focus_global_load:
        directives.append(
            {
                "action": "rebalance_global_robot_workload",
                "reason": "Deadline or cross-wave robot workload balance is below target.",
                "expected_effect": "Reduce overloaded robot task sequences and global makespan.",
                "strength": 0.08,
            }
        )
        constraints.append({"type": "rebalance_global_robot_workload", "enabled": True})
    completion_rate = _num(metrics.get("completion_rate"))
    if not completion_rate:
        assigned = _num(metrics.get("assigned_task_count"))
        unassigned = _num(metrics.get("unassigned_task_count"))
        completion_rate = assigned / max(assigned + unassigned, 1.0)
    if completion_rate < 0.9:
        directives.append(
            {
                "action": "increase_order_fulfillment_capacity",
                "reason": f"当前任务覆盖率仅为 {completion_rate:.2f}",
                "expected_effect": "允许机器人承担多个串行任务并提高订单履约率",
                "strength": 0.12,
            }
        )
        score_adjustments.append({"objective": "order_fulfillment", "delta": 0.10, "reason": "提高订单履约权重"})
        constraints.append({"type": "increase_tasks_per_robot", "enabled": True})
    if not directives:
        directives.append(
            {
                "action": "keep_algorithmic_best_plan",
                "reason": "质量门控未发现必须优化的硬风险",
                "expected_effect": "保持当前算法最优方案并进入多智能体复核",
                "strength": 0.0,
            }
        )

    return _normalize_advice(
        {
            "advisor_source": "algorithmic_advisor",
            "target_plan_id": target_plan.get("plan_id"),
            "quality_problem": _quality_problem(quality_gate),
            "optimization_goal": "提高交通安全、电量安全、规则合规与订单履约的综合表现",
            "directives": directives,
            "score_adjustments": score_adjustments,
            "constraints": constraints,
            "explanation": "真实大模型建议不可用或暂未调用时，系统基于质量门控和传统算法指标生成受控优化建议。",
            "llm_success": False,
        },
        target_plan,
        quality_gate,
    )


def _normalize_advice(data: dict[str, Any], target_plan: dict[str, Any], quality_gate: dict[str, Any]) -> dict[str, Any]:
    execution_target_plan_id = target_plan.get("plan_id")
    llm_requested_target_plan_id = data.get("target_plan_id")
    directives = []
    for item in data.get("directives", []) if isinstance(data.get("directives"), list) else []:
        if not isinstance(item, dict):
            continue
        copy = dict(item)
        copy["strength"] = round(_clip(_num(copy.get("strength")), 0.0, 0.20), 4)
        directives.append(copy)

    score_adjustments = []
    for item in data.get("score_adjustments", []) if isinstance(data.get("score_adjustments"), list) else []:
        if not isinstance(item, dict):
            continue
        copy = dict(item)
        copy["delta"] = round(_clip(_num(copy.get("delta")), 0.0, 0.20), 4)
        score_adjustments.append(copy)

    constraints = [item for item in data.get("constraints", []) if isinstance(item, dict)] if isinstance(data.get("constraints"), list) else []
    parameter_directives = (
        [item for item in data.get("optimization_directives", []) if isinstance(item, dict)]
        if isinstance(data.get("optimization_directives"), list)
        else []
    )
    return {
        "advisor_source": data.get("advisor_source", "unknown"),
        # The Advisor may recommend a target, but it cannot redirect execution
        # away from the plan version supplied by OptimizationLoop.  Preserve
        # the requested ID for audit and bind execution to the current plan.
        "target_plan_id": execution_target_plan_id,
        "execution_target_plan_id": execution_target_plan_id,
        "llm_requested_target_plan_id": llm_requested_target_plan_id,
        "target_binding_status": (
            "bound_to_current_plan"
            if not llm_requested_target_plan_id
            or str(llm_requested_target_plan_id)
            == str(execution_target_plan_id)
            else "llm_target_rebound_to_current_plan"
        ),
        "quality_problem": data.get("quality_problem") or _quality_problem(quality_gate),
        "optimization_goal": data.get("optimization_goal") or "提升综合调度质量",
        "directives": directives,
        "score_adjustments": score_adjustments,
        "constraints": constraints,
        "optimization_directives": parameter_directives,
        "explanation": data.get("explanation") or "优化建议已规范化为受控指令。",
        "llm_success": bool(data.get("llm_success", False)),
        "real_api_success": bool(data.get("real_api_success", False)),
    }


def _candidate_summary(candidate_plans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for plan in candidate_plans[:12]:
        metrics = plan.get("metrics", {}) if isinstance(plan.get("metrics"), dict) else {}
        rows.append(
            {
                "plan_id": plan.get("plan_id"),
                "strategy_name": plan.get("strategy_name"),
                "score": metrics.get("game_total_score") or plan.get("total_score"),
                "traffic_conflict_count": metrics.get("traffic_conflict_count"),
                "energy_risk_score": metrics.get("energy_risk_score"),
                "rule_violation_count": metrics.get("rule_violation_count"),
            }
        )
    return rows


def _agent_guidance(opinions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for opinion in opinions:
        if not isinstance(opinion, dict):
            continue
        metadata = opinion.get("metadata", {}) if isinstance(opinion.get("metadata"), dict) else {}
        rows.append(
            {
                "agent_name": opinion.get("agent_name"),
                "objective": opinion.get("objective"),
                "position": opinion.get("position"),
                "recommendation": opinion.get("recommendation"),
                "score_adjustment": metadata.get("score_adjustment"),
                "optimization_suggestion": metadata.get("optimization_suggestion"),
                "conflicts_with": metadata.get("conflicts_with", []),
            }
        )
    return rows


def _quality_problem(quality_gate: dict[str, Any]) -> str:
    if quality_gate.get("hard_violations"):
        return "hard_violation"
    risks = " ".join(str(item) for item in quality_gate.get("soft_risks", []))
    if "交通" in risks:
        return "traffic_risk_high"
    if "电量" in risks:
        return "energy_risk_high"
    if "规则" in risks:
        return "rule_risk_high"
    if quality_gate.get("quality_level") in {"poor", "rejected"}:
        return "score_low"
    return "quality_review"


def _compact(value: Any, max_chars: int = 3500) -> str:
    text = str(to_jsonable(value))
    return text if len(text) <= max_chars else text[:max_chars] + "...<truncated>"


def _num(value: Any) -> float:
    try:
        if value is None:
            return 0.0
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _clip(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))
