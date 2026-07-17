"""Multi-objective game scoring for H-MARS schedule plans."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from statistics import pstdev
from typing import Any

from hmars.core.models import SchedulePlan, Task


@dataclass(frozen=True)
class GameScoringConfig:
    """Weights for H-MARS multi-objective utility."""

    order_fulfillment_weight: float = 0.20
    deadline_satisfaction_weight: float = 0.15
    path_efficiency_weight: float = 0.12
    traffic_safety_weight: float = 0.15
    energy_safety_weight: float = 0.14
    charging_efficiency_weight: float = 0.08
    load_balance_weight: float = 0.08
    rule_compliance_weight: float = 0.08
    replan_risk_weight: float = 0.0
    violation_penalty_weight: float = 0.0


@dataclass(frozen=True)
class GameScoreBreakdown:
    """Detailed score evidence for one SchedulePlan."""

    plan_id: str
    strategy_name: str
    total_score: float
    order_fulfillment_score: float
    deadline_satisfaction_score: float
    path_efficiency_score: float
    traffic_safety_score: float
    energy_safety_score: float
    charging_efficiency_score: float
    load_balance_score: float
    rule_compliance_score: float
    replan_risk_penalty: float
    violation_penalty: float
    weighted_components: dict[str, float]
    objective_details: dict[str, dict[str, Any]]
    raw_metrics: dict[str, Any]
    explanation: str


class GameScoring:
    """Compute deterministic multi-objective utility for schedule plans."""

    def __init__(self, config: GameScoringConfig | None = None):
        """Create a game scorer."""

        self.config = config or GameScoringConfig()

    def score_plan(self, plan: SchedulePlan, context: dict[str, Any] | None = None) -> GameScoreBreakdown:
        """Score one SchedulePlan using normalized objectives and penalties."""

        context = context or {}
        tasks_by_id = {task.task_id: task for task in context.get("tasks", [])}
        order_score = self._order_fulfillment_score(plan)
        deadline_score = self._deadline_satisfaction_score(plan, tasks_by_id)
        path_score = self._path_efficiency_score(plan)
        traffic_score = self._traffic_safety_score(plan)
        energy_score = self._energy_safety_score(plan)
        charging_score = self._charging_efficiency_score(plan)
        balance_score = self._load_balance_score(plan)
        rule_score = self._rule_compliance_score(plan)
        replan_penalty = self._replan_risk_penalty(plan)
        violation_penalty = self._violation_penalty(plan)

        values = {
            "order_fulfillment": order_score,
            "deadline_satisfaction": deadline_score,
            "path_efficiency": path_score,
            "traffic_safety": traffic_score,
            "energy_safety": energy_score,
            "charging_efficiency": charging_score,
            "load_balance": balance_score,
            "rule_compliance": rule_score,
        }
        raw_weights = {
            "order_fulfillment": self.config.order_fulfillment_weight,
            "deadline_satisfaction": self.config.deadline_satisfaction_weight,
            "path_efficiency": self.config.path_efficiency_weight,
            "traffic_safety": self.config.traffic_safety_weight,
            "energy_safety": self.config.energy_safety_weight,
            "charging_efficiency": self.config.charging_efficiency_weight,
            "load_balance": self.config.load_balance_weight,
            "rule_compliance": self.config.rule_compliance_weight,
        }
        weight_total = sum(max(0.0, weight) for weight in raw_weights.values()) or 1.0
        normalized_weights = {name: max(0.0, weight) / weight_total for name, weight in raw_weights.items()}
        weighted = {
            name: values[name] * normalized_weights[name]
            for name in values
        }
        total = round(_clamp(sum(weighted.values())), 4)
        objective_details = {
            name: {
                "raw_value": self._raw_objective_value(name, plan, tasks_by_id),
                "normalized_value": round(values[name], 4),
                "weight": round(normalized_weights[name], 4),
                "weighted_score": round(weighted[name], 4),
            }
            for name in values
        }
        explanation = self._build_explanation(
            plan,
            total,
            {
                "order": order_score,
                "deadline": deadline_score,
                "path": path_score,
                "traffic": traffic_score,
                "energy": energy_score,
                "charging": charging_score,
                "balance": balance_score,
                "rule": rule_score,
                "replan_penalty": replan_penalty,
                "violation_penalty": violation_penalty,
            },
        )
        return GameScoreBreakdown(
            plan_id=plan.plan_id,
            strategy_name=plan.strategy_name,
            total_score=total,
            order_fulfillment_score=order_score,
            deadline_satisfaction_score=deadline_score,
            path_efficiency_score=path_score,
            traffic_safety_score=traffic_score,
            energy_safety_score=energy_score,
            charging_efficiency_score=charging_score,
            load_balance_score=balance_score,
            rule_compliance_score=rule_score,
            replan_risk_penalty=replan_penalty,
            violation_penalty=violation_penalty,
            weighted_components={key: round(value, 4) for key, value in weighted.items()},
            objective_details=objective_details,
            raw_metrics=dict(plan.metrics),
            explanation=explanation,
        )

    def _raw_objective_value(
        self,
        name: str,
        plan: SchedulePlan,
        tasks_by_id: dict[str, Task],
    ) -> dict[str, Any]:
        """Return auditable, unnormalized evidence for one objective."""

        assignment_count = len(plan.assignments)
        if name == "order_fulfillment":
            return {
                "assigned": _metric(plan, "assigned_task_count", assignment_count),
                "unassigned": _metric(plan, "unassigned_task_count", 0),
                "path_planned": _metric(plan, "path_planned_count", assignment_count),
                "path_failed": _metric(plan, "path_failed_count", 0),
            }
        if name == "deadline_satisfaction":
            delays = []
            for assignment in plan.assignments:
                task = tasks_by_id.get(assignment.task_id)
                if task is None or assignment.planned_end_time is None:
                    continue
                delays.append(max(0, assignment.planned_end_time - task.deadline))
            return {
                "evaluated": len(delays),
                "on_time": sum(delay == 0 for delay in delays),
                "average_delay": round(sum(delays) / len(delays), 4) if delays else 0.0,
            }
        if name == "path_efficiency":
            return {
                "total_distance": _metric(plan, "total_path_distance", 0),
                "average_distance": _metric(plan, "total_path_distance", 0) / max(assignment_count, 1),
                "makespan": max((item.planned_end_time or 0 for item in plan.assignments), default=0),
            }
        if name == "traffic_safety":
            return {
                "conflicts": _metric(plan, "traffic_conflict_count", 0),
                "deadlock_risks": _metric(plan, "deadlock_risk_count", 0),
                "severity": _metric(plan, "traffic_severity_score", 0),
            }
        if name == "energy_safety":
            return {
                "infeasible_assignments": _metric(plan, "energy_infeasible_assignment_count", 0),
                "low_battery_robots": _metric(plan, "energy_low_battery_robot_count", 0),
                "critical_robots": _metric(plan, "energy_critical_robot_count", 0),
                "risk": _metric(plan, "energy_risk_score", 0),
            }
        if name == "charging_efficiency":
            return {
                "decisions": _metric(plan, "charging_decision_count", 0),
                "queued": _metric(plan, "queue_for_charging_count", 0),
                "opportunity": _metric(plan, "opportunity_charge_count", 0),
                "available_chargers": _metric(plan, "charger_available_count", 0),
            }
        if name == "load_balance":
            counts: dict[str, int] = {}
            for assignment in plan.assignments:
                counts[assignment.robot_id] = counts.get(assignment.robot_id, 0) + 1
            return {"task_count_by_robot": counts}
        return {
            "violations": _metric(plan, "rule_violation_count", 0),
            "critical_violations": _metric(plan, "rule_critical_violation_count", 0),
        }

    def apply_score_to_plan(self, plan: SchedulePlan, score: GameScoreBreakdown) -> SchedulePlan:
        """Return a copy of plan with game score metrics and explanation appended."""

        updated = deepcopy(plan)
        canonical_score = self._canonical_score(score.objective_details)
        # Before this stage total_score is the allocator's unbounded utility.
        # After GameScoring it must represent the public, normalized plan score.
        updated.total_score = score.total_score
        updated.metrics.update(
            {
                "game_total_score": score.total_score,
                "canonical_score": canonical_score,
                "game_score_breakdown": asdict(score),
                "game_objective_details": score.objective_details,
                "game_scoring_weights": asdict(self.config),
                "final_score": score.total_score,
                "order_fulfillment_score": score.order_fulfillment_score,
                "deadline_satisfaction_score": score.deadline_satisfaction_score,
                "path_efficiency_score": score.path_efficiency_score,
                "traffic_safety_score": score.traffic_safety_score,
                "energy_safety_score": score.energy_safety_score,
                "charging_efficiency_score": score.charging_efficiency_score,
                "load_balance_score": score.load_balance_score,
                "game_order_fulfillment_score": score.order_fulfillment_score,
                "game_deadline_satisfaction_score": score.deadline_satisfaction_score,
                "game_path_efficiency_score": score.path_efficiency_score,
                "game_traffic_safety_score": score.traffic_safety_score,
                "game_energy_safety_score": score.energy_safety_score,
                "game_charging_efficiency_score": score.charging_efficiency_score,
                "game_load_balance_score": score.load_balance_score,
                "game_rule_compliance_score": score.rule_compliance_score,
            }
        )
        updated.explanation = f"{updated.explanation} Game scoring: {score.explanation}".strip()
        return updated

    @staticmethod
    def _canonical_score(objective_details: dict[str, dict[str, Any]]) -> float:
        """Score objectives with the immutable baseline weights for fair round comparison."""

        baseline = GameScoringConfig()
        weights = {
            "order_fulfillment": baseline.order_fulfillment_weight,
            "deadline_satisfaction": baseline.deadline_satisfaction_weight,
            "path_efficiency": baseline.path_efficiency_weight,
            "traffic_safety": baseline.traffic_safety_weight,
            "energy_safety": baseline.energy_safety_weight,
            "charging_efficiency": baseline.charging_efficiency_weight,
            "load_balance": baseline.load_balance_weight,
            "rule_compliance": baseline.rule_compliance_weight,
        }
        total_weight = sum(weights.values()) or 1.0
        return round(
            _clamp(
                sum(
                    float(objective_details.get(name, {}).get("normalized_value", 0.0)) * weight
                    for name, weight in weights.items()
                )
                / total_weight
            ),
            4,
        )

    def _order_fulfillment_score(self, plan: SchedulePlan) -> float:
        assigned = _metric(plan, "assigned_task_count", len(plan.assignments))
        unassigned = _metric(plan, "unassigned_task_count", 0)
        planned = _metric(plan, "path_planned_count", assigned)
        failed = _metric(plan, "path_failed_count", 0)
        denominator = max(assigned + unassigned, 1.0)
        assignment_ratio = assigned / denominator
        path_ratio = planned / max(planned + failed, 1.0)
        return round(_clamp(0.65 * assignment_ratio + 0.35 * path_ratio), 4)

    def _deadline_satisfaction_score(self, plan: SchedulePlan, tasks_by_id: dict[str, Task]) -> float:
        if not plan.assignments:
            return 0.0
        values = []
        for assignment in plan.assignments:
            task = tasks_by_id.get(assignment.task_id)
            if task is None or assignment.planned_end_time is None:
                values.append(0.5)
                continue
            delay = max(0, assignment.planned_end_time - task.deadline)
            values.append(1.0 if delay == 0 else _clamp(1.0 - delay / max(task.deadline, 1)))
        return round(sum(values) / len(values), 4)

    def _path_efficiency_score(self, plan: SchedulePlan) -> float:
        total_distance = _metric(plan, "total_path_distance", _metric(plan, "total_estimated_distance", 0))
        assignment_count = max(len(plan.assignments), 1)
        average_distance = total_distance / assignment_count
        average_time = sum(
            assignment.path.estimated_time
            for assignment in plan.assignments
            if assignment.path is not None
        ) / max(sum(assignment.path is not None for assignment in plan.assignments), 1)
        distance_score = 1.0 / (1.0 + average_distance / 50.0)
        time_score = 1.0 / (1.0 + average_time / 50.0)
        return round(_clamp(0.65 * distance_score + 0.35 * time_score), 4)

    def _traffic_safety_score(self, plan: SchedulePlan) -> float:
        assignment_count = max(len(plan.assignments), 1)
        conflict_count = _metric(plan, "traffic_conflict_count", 0)
        severity = _metric(plan, "traffic_severity_score", 0)
        deadlock = _metric(plan, "deadlock_risk_count", 0)
        event_ratio = _clamp((conflict_count + deadlock) / assignment_count)
        severity_ratio = _clamp(severity / (assignment_count * 5.0))
        risk = 0.7 * event_ratio + 0.3 * severity_ratio
        return round(_clamp(1.0 - risk), 4)

    def _energy_safety_score(self, plan: SchedulePlan) -> float:
        assignment_count = max(len(plan.assignments), 1)
        risk = _metric(plan, "energy_risk_score", 0)
        infeasible = _metric(plan, "energy_infeasible_assignment_count", 0)
        low = _metric(plan, "energy_low_battery_robot_count", 0)
        critical = _metric(plan, "energy_critical_robot_count", 0)
        risk_ratio = risk / max(risk + assignment_count, 1.0)
        event_ratio = _clamp((infeasible + low * 0.5 + critical * 0.75) / assignment_count)
        penalty = 0.65 * event_ratio + 0.35 * risk_ratio
        return round(_clamp(1.0 - penalty), 4)

    def _charging_efficiency_score(self, plan: SchedulePlan) -> float:
        decisions = _metric(plan, "charging_decision_count", 0)
        queue = _metric(plan, "queue_for_charging_count", 0)
        opportunity = _metric(plan, "opportunity_charge_count", 0)
        available = _metric(plan, "charger_available_count", 0)
        if decisions <= 0:
            return 1.0
        queue_ratio = queue / decisions
        overload_ratio = max(0.0, decisions - available) / decisions
        opportunity_ratio = opportunity / decisions
        score = 1.0 - queue_ratio * 0.55 - overload_ratio * 0.25 + opportunity_ratio * 0.10
        return round(_clamp(score), 4)

    def _load_balance_score(self, plan: SchedulePlan) -> float:
        if not plan.assignments:
            return 0.0
        counts: dict[str, int] = {}
        for assignment in plan.assignments:
            counts[assignment.robot_id] = counts.get(assignment.robot_id, 0) + 1
        values = list(counts.values())
        if len(values) == 1:
            return 0.7 if values[0] <= 1 else 0.5
        return round(_clamp(1.0 - pstdev(values) / max(max(values), 1)), 4)

    def _rule_compliance_score(self, plan: SchedulePlan) -> float:
        if "rule_compliance_score" in plan.metrics:
            return round(_clamp(_metric(plan, "rule_compliance_score", 1.0)), 4)
        return round(_clamp(1.0 - len(plan.violations) * 0.03), 4)

    def _replan_risk_penalty(self, plan: SchedulePlan) -> float:
        next_step = str(plan.metrics.get("recommended_next_step", "accept_plan"))
        penalty = 0.0
        if next_step == "replan_required":
            penalty += 0.8
        elif next_step == "manual_review":
            penalty += 0.45
        elif next_step == "accept_with_wait_actions":
            penalty += 0.2
        if bool(plan.metrics.get("has_critical_conflict", False)):
            penalty += 0.25
        if _metric(plan, "energy_infeasible_assignment_count", 0) > 0:
            penalty += 0.25
        return round(_clamp(penalty), 4)

    def _violation_penalty(self, plan: SchedulePlan) -> float:
        rule_count = _metric(plan, "rule_violation_count", 0)
        critical_count = _metric(plan, "rule_critical_violation_count", 0)
        penalty = len(plan.violations) * 0.04 + rule_count * 0.03 + critical_count * 0.12
        return round(_clamp(penalty), 4)

    def _build_explanation(self, plan: SchedulePlan, total: float, values: dict[str, float]) -> str:
        strengths = sorted(
            [(name, value) for name, value in values.items() if "penalty" not in name],
            key=lambda item: item[1],
            reverse=True,
        )[:3]
        weaknesses = sorted(
            [(name, value) for name, value in values.items() if "penalty" not in name],
            key=lambda item: item[1],
        )[:3]
        return (
            f"Plan {plan.plan_id} scored {total:.4f}. "
            f"Strengths: {', '.join(f'{name}={value:.2f}' for name, value in strengths)}. "
            f"Weaknesses: {', '.join(f'{name}={value:.2f}' for name, value in weaknesses)}. "
            f"Penalties: replan={values['replan_penalty']:.2f}, violations={values['violation_penalty']:.2f}."
        )


def _metric(plan: SchedulePlan, name: str, default: float) -> float:
    value = plan.metrics.get(name, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, value))
