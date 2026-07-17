"""Nash-like objective balance analysis for H-MARS game scores."""

from __future__ import annotations

from statistics import mean, pstdev

from hmars.algorithms.game_scoring import GameScoreBreakdown
from hmars.algorithms.pareto_analysis import ParetoAnalyzer


class BalanceAnalyzer:
    """Analyze whether a plan is balanced across objectives."""

    def __init__(self, min_objective_threshold: float = 0.35):
        """Create a balance analyzer."""

        self.min_objective_threshold = min_objective_threshold
        self.pareto = ParetoAnalyzer()

    def analyze_score(self, score: GameScoreBreakdown) -> dict[str, object]:
        """Analyze objective balance for one score."""

        objectives = self.pareto.extract_objectives(score)
        values = list(objectives.values())
        objective_min = min(values) if values else 0.0
        objective_mean = mean(values) if values else 0.0
        objective_std = pstdev(values) if len(values) > 1 else 0.0
        weak = [name for name, value in objectives.items() if value < self.min_objective_threshold]
        balance_score = max(0.0, min(1.0, objective_mean - objective_std * 0.35 - max(0.0, self.min_objective_threshold - objective_min)))
        return {
            "plan_id": score.plan_id,
            "objective_min": round(objective_min, 4),
            "objective_mean": round(objective_mean, 4),
            "objective_std": round(objective_std, 4),
            "balance_score": round(balance_score, 4),
            "weak_objectives": weak,
            "is_balanced": objective_min >= self.min_objective_threshold and len(weak) == 0,
            "explanation": (
                f"Plan {score.plan_id} balance={balance_score:.4f}, min={objective_min:.4f}, "
                f"std={objective_std:.4f}, weak={weak}."
            ),
        }

    def analyze_scores(self, scores: list[GameScoreBreakdown]) -> dict[str, object]:
        """Analyze balance for multiple scores."""

        details = [self.analyze_score(score) for score in scores]
        return {
            "balanced_plan_count": sum(bool(detail["is_balanced"]) for detail in details),
            "best_balanced_plan_id": max(details, key=lambda d: d["balance_score"])["plan_id"] if details else None,
            "balance_details": details,
        }
