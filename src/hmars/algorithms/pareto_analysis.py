"""Pareto front analysis for H-MARS game scores."""

from __future__ import annotations

from hmars.algorithms.game_scoring import GameScoreBreakdown


class ParetoAnalyzer:
    """Analyze Pareto dominance among scored plans."""

    def extract_objectives(self, score: GameScoreBreakdown) -> dict[str, float]:
        """Extract positive objectives for Pareto comparison."""

        return {
            "order_fulfillment_score": score.order_fulfillment_score,
            "deadline_satisfaction_score": score.deadline_satisfaction_score,
            "path_efficiency_score": score.path_efficiency_score,
            "traffic_safety_score": score.traffic_safety_score,
            "energy_safety_score": score.energy_safety_score,
            "charging_efficiency_score": score.charging_efficiency_score,
            "load_balance_score": score.load_balance_score,
            "rule_compliance_score": score.rule_compliance_score,
        }

    def dominates(self, a: dict[str, float], b: dict[str, float]) -> bool:
        """Return whether objective vector a Pareto-dominates b."""

        return all(a[key] >= b[key] for key in a) and any(a[key] > b[key] for key in a)

    def analyze(self, scores: list[GameScoreBreakdown]) -> dict[str, object]:
        """Compute Pareto front and dominance pairs."""

        objectives = {score.plan_id: self.extract_objectives(score) for score in scores}
        dominated: set[str] = set()
        pairs: list[dict[str, str]] = []
        for a in scores:
            for b in scores:
                if a.plan_id == b.plan_id:
                    continue
                if self.dominates(objectives[a.plan_id], objectives[b.plan_id]):
                    dominated.add(b.plan_id)
                    pairs.append({"dominates": a.plan_id, "dominated": b.plan_id})
        front = [score.plan_id for score in scores if score.plan_id not in dominated]
        return {
            "pareto_front_plan_ids": front,
            "dominated_plan_ids": sorted(dominated),
            "dominance_pairs": pairs,
            "pareto_summary": {
                "front_count": len(front),
                "dominated_count": len(dominated),
                "objective_count": len(next(iter(objectives.values()), {})),
            },
        }
