"""Quality gate for deciding whether a selected plan should be optimized."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

from hmars.core.config import load_yaml_file


@dataclass(frozen=True)
class PlanQualityGateConfig:
    """Thresholds for schedule quality classification."""

    excellent_score: float = 0.85
    good_score: float = 0.75
    acceptable_score: float = 0.70
    poor_score: float = 0.60
    max_traffic_conflicts: int = 3
    max_rule_violations: int = 0
    max_energy_risk: float = 0.70
    min_completion_rate: float = 0.90

    @classmethod
    def from_mapping(cls, values: dict[str, Any] | None) -> "PlanQualityGateConfig":
        allowed = cls.__dataclass_fields__
        data = {key: value for key, value in (values or {}).items() if key in allowed}
        return cls(**data)

    @classmethod
    def from_algorithm_config(cls, path: str | Path = "configs/algorithm_config.yaml") -> "PlanQualityGateConfig":
        data = load_yaml_file(path) if Path(path).exists() else {}
        return cls.from_mapping(data.get("quality_gate") if isinstance(data, dict) else {})


class PlanQualityGate:
    """Evaluate algorithm-generated plans before simulation and reporting."""

    def __init__(self, config: PlanQualityGateConfig | None = None):
        self.config = config or PlanQualityGateConfig()

    def evaluate(
        self,
        best_plan: dict[str, Any] | None,
        candidate_plans: list[dict[str, Any]] | None = None,
        game_scoring_result: dict[str, Any] | None = None,
        traffic_analysis_result: dict[str, Any] | None = None,
        charging_analysis_result: dict[str, Any] | None = None,
        rule_rag_result: dict[str, Any] | None = None,
        agent_opinions: list[dict[str, Any]] | None = None,
        simulation_result: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return a serializable quality decision for the current best plan."""

        del traffic_analysis_result, charging_analysis_result, rule_rag_result, agent_opinions, simulation_result
        plan = best_plan if isinstance(best_plan, dict) else {}
        metrics = plan.get("metrics", {}) if isinstance(plan.get("metrics"), dict) else {}
        score = _score(plan, game_scoring_result)
        rule_critical = _number(metrics, "rule_critical_violation_count", 0)
        rule_count = _number(metrics, "rule_violation_count", len(plan.get("violations", []) or []))
        traffic_conflicts = _number(metrics, "traffic_conflict_count", 0)
        traffic_severity = _number(metrics, "traffic_severity_score", 0)
        critical_traffic = bool(metrics.get("has_critical_conflict", False))
        energy_risk = _number(
            metrics,
            "energy_risk_normalized",
            _number(metrics, "energy_risk_score", 0),
        )
        low_battery = _number(metrics, "energy_low_battery_robot_count", 0)
        critical_battery = _number(metrics, "energy_critical_robot_count", 0)
        completion_rate = _completion_rate(metrics, plan)

        hard_violations: list[str] = []
        soft_risks: list[str] = []
        reasons: list[str] = []
        recommended_actions: list[str] = []

        validator_violations = metrics.get("hard_violations", []) if isinstance(metrics.get("hard_violations"), list) else []
        for violation in validator_violations:
            if isinstance(violation, dict):
                hard_violations.append(
                    f"{violation.get('code', 'hard_constraint')}: {violation.get('message', '')}".strip()
                )

        if rule_critical > 0:
            hard_violations.append(f"存在 {int(rule_critical)} 项严重规则违规")
            recommended_actions.append("先消除严重规则违规，再进入仿真验证")
        if critical_traffic:
            hard_violations.append("存在关键交通冲突")
            recommended_actions.append("重新执行 MAPF 和交通分析，消除关键交通冲突")
        if rule_count > self.config.max_rule_violations:
            soft_risks.append(f"存在 {int(rule_count)} 项规则违规")
            recommended_actions.append("提高规则合规权重并复查 RuleRAG 命中规则")
        if traffic_conflicts > self.config.max_traffic_conflicts or traffic_severity >= 5:
            soft_risks.append(f"交通冲突或严重度偏高：冲突 {int(traffic_conflicts)}，严重度 {traffic_severity:g}")
            recommended_actions.append("提高交通安全权重，避开拥堵区域和窄通道")
        if energy_risk > self.config.max_energy_risk or low_battery > 0 or critical_battery > 0:
            soft_risks.append(f"电量风险偏高：风险 {energy_risk:g}，低电量机器人 {int(low_battery)}")
            recommended_actions.append("避免低电量机器人执行远距离任务，并优先安排机会充电")
        if completion_rate < self.config.min_completion_rate:
            soft_risks.append(f"预计任务完成率偏低：{completion_rate:.2f}")
            recommended_actions.append("提高订单履约与紧急订单优先级权重")
        if score < self.config.poor_score:
            soft_risks.append(f"综合得分低于 {self.config.poor_score:.2f}")
            recommended_actions.append("触发大模型优化建议并对候选方案重新排序")

        if hard_violations:
            quality_level = "rejected"
            accepted = False
        elif score >= self.config.excellent_score and not soft_risks:
            quality_level = "excellent"
            accepted = True
        elif score >= self.config.good_score and len(soft_risks) <= 1:
            quality_level = "good"
            accepted = True
        elif score >= self.config.acceptable_score:
            quality_level = "acceptable"
            accepted = True
        elif score >= self.config.poor_score:
            quality_level = "poor"
            accepted = False
        else:
            quality_level = "poor"
            accepted = False

        if not reasons:
            reasons.extend(hard_violations or soft_risks)
        if not reasons:
            reasons.append("当前候选方案通过基础质量门控")

        should_optimize = quality_level in {"poor", "rejected"} or bool(soft_risks and score < self.config.good_score)
        manual_review_required = quality_level == "rejected" or (should_optimize and len(candidate_plans or []) <= 1)
        return {
            "accepted": accepted,
            "quality_level": quality_level,
            "base_score": round(score, 4),
            "plan_id": plan.get("plan_id"),
            "candidate_plan_count": len(candidate_plans or []),
            "reasons": reasons,
            "hard_violations": hard_violations,
            "soft_risks": soft_risks,
            "recommended_actions": _dedupe(recommended_actions),
            "should_optimize": should_optimize,
            "should_simulate": quality_level != "rejected",
            "manual_review_required": manual_review_required,
            "thresholds": asdict(self.config),
            "observed_metrics": {
                "rule_violation_count": rule_count,
                "rule_critical_violation_count": rule_critical,
                "traffic_conflict_count": traffic_conflicts,
                "traffic_severity_score": traffic_severity,
                "has_critical_conflict": critical_traffic,
                "energy_risk_score": energy_risk,
                "energy_risk_normalized": energy_risk,
                "energy_low_battery_robot_count": low_battery,
                "energy_critical_robot_count": critical_battery,
                "completion_rate": completion_rate,
            },
        }


def _score(plan: dict[str, Any], game_scoring_result: dict[str, Any] | None) -> float:
    metrics = plan.get("metrics", {}) if isinstance(plan.get("metrics"), dict) else {}
    for value in [
        metrics.get("canonical_score"),
        metrics.get("game_total_score"),
        metrics.get("final_score"),
        plan.get("total_score"),
    ]:
        number = _as_float(value)
        if number is not None:
            return number
    if isinstance(game_scoring_result, dict):
        number = _as_float(game_scoring_result.get("best_score"))
        if number is not None:
            return number
    return 0.0


def _completion_rate(metrics: dict[str, Any], plan: dict[str, Any]) -> float:
    explicit = _as_float(metrics.get("completion_rate"))
    if explicit is not None:
        return explicit
    assigned = _as_float(metrics.get("assigned_task_count"))
    unassigned = _as_float(metrics.get("unassigned_task_count"))
    if assigned is not None and unassigned is not None:
        return assigned / max(assigned + unassigned, 1.0)
    assignments = plan.get("assignments", [])
    return 1.0 if assignments else 0.0


def _number(metrics: dict[str, Any], key: str, default: float) -> float:
    value = _as_float(metrics.get(key))
    return default if value is None else value


def _as_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique
