"""Comparison and selection for scored H-MARS schedule plans."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from hmars.algorithms.game_scoring import GameScoreBreakdown, GameScoring
from hmars.core.models import SchedulePlan


@dataclass(frozen=True)
class PlanComparisonResult:
    """Ranked plan comparison result."""

    ranked_plans: list[dict[str, Any]]
    best_plan_id: str | None
    best_strategy: str | None
    best_score: float
    comparison_summary: dict[str, Any]
    decision_reason: str


class PlanComparator:
    """Compare SchedulePlans with GameScoring and select the best plan."""

    def __init__(self, scorer: GameScoring | None = None):
        """Create a plan comparator."""

        self.scorer = scorer or GameScoring()

    def compare(self, plans: list[SchedulePlan], context: dict[str, Any] | None = None) -> PlanComparisonResult:
        """Score and rank all plans."""

        scored_pairs = []
        for plan in plans:
            score = self.scorer.score_plan(plan, context)
            scored_pairs.append((plan, score))
        scored_pairs.sort(
            key=lambda pair: (
                bool(pair[0].metrics.get("hard_constraint_feasible", True)),
                pair[1].total_score,
            ),
            reverse=True,
        )
        ranked = []
        for index, (plan, score) in enumerate(scored_pairs, start=1):
            ranked.append(
                {
                    "rank": index,
                    "plan_id": plan.plan_id,
                    "strategy_name": plan.strategy_name,
                    "total_score": score.total_score,
                    "key_strengths": _key_strengths(score),
                    "key_weaknesses": _key_weaknesses(score),
                    "recommended_next_step": plan.metrics.get("recommended_next_step", "unknown"),
                    "feasible": bool(plan.metrics.get("hard_constraint_feasible", True)),
                    "hard_violation_count": int(plan.metrics.get("hard_violation_count", 0)),
                }
            )
        best = scored_pairs[0] if scored_pairs else None
        decision_reason = self._decision_reason(best, scored_pairs[1:4])
        return PlanComparisonResult(
            ranked_plans=ranked,
            best_plan_id=best[0].plan_id if best else None,
            best_strategy=best[0].strategy_name if best else None,
            best_score=best[1].total_score if best else 0.0,
            comparison_summary={
                "plan_count": len(plans),
                "score_range": [
                    scored_pairs[-1][1].total_score if scored_pairs else 0.0,
                    scored_pairs[0][1].total_score if scored_pairs else 0.0,
                ],
                "top_plan_count": min(3, len(scored_pairs)),
                "feasible_plan_count": sum(
                    bool(plan.metrics.get("hard_constraint_feasible", True))
                    for plan, _ in scored_pairs
                ),
            },
            decision_reason=decision_reason,
        )

    def select_best_plan(self, plans: list[SchedulePlan], context: dict[str, Any] | None = None) -> SchedulePlan | None:
        """Return the highest-scoring plan after applying game score."""

        if not plans:
            return None
        comparison = self.compare(plans, context)
        for plan in plans:
            if plan.plan_id == comparison.best_plan_id:
                return plan
        return None

    def _decision_reason(
        self,
        best: tuple[SchedulePlan, GameScoreBreakdown] | None,
        alternatives: list[tuple[SchedulePlan, GameScoreBreakdown]],
    ) -> str:
        if best is None:
            return "No candidate plans were available for comparison."
        best_plan, best_score = best
        alt_text = "; ".join(
            f"{plan.plan_id} scored {score.total_score:.4f}" for plan, score in alternatives
        )
        strengths = ", ".join(_key_strengths(best_score))
        weaknesses = ", ".join(_key_weaknesses(best_score))
        return (
            f"Selected {best_plan.plan_id} ({best_plan.strategy_name}) with score {best_score.total_score:.4f}. "
            f"Main strengths: {strengths}. Remaining risks: {weaknesses}. "
            f"Nearest alternatives: {alt_text or 'none'}."
        )


def _key_strengths(score: GameScoreBreakdown) -> list[str]:
    values = {
        "order": score.order_fulfillment_score,
        "deadline": score.deadline_satisfaction_score,
        "path": score.path_efficiency_score,
        "traffic": score.traffic_safety_score,
        "energy": score.energy_safety_score,
        "charging": score.charging_efficiency_score,
        "balance": score.load_balance_score,
        "rules": score.rule_compliance_score,
    }
    return [name for name, _ in sorted(values.items(), key=lambda item: item[1], reverse=True)[:3]]


def _key_weaknesses(score: GameScoreBreakdown) -> list[str]:
    values = {
        "order": score.order_fulfillment_score,
        "deadline": score.deadline_satisfaction_score,
        "path": score.path_efficiency_score,
        "traffic": score.traffic_safety_score,
        "energy": score.energy_safety_score,
        "charging": score.charging_efficiency_score,
        "balance": score.load_balance_score,
        "rules": score.rule_compliance_score,
    }
    return [name for name, _ in sorted(values.items(), key=lambda item: item[1])[:3]]


def comparison_to_dict(comparison: PlanComparisonResult) -> dict[str, Any]:
    """Serialize comparison result."""

    return asdict(comparison)
