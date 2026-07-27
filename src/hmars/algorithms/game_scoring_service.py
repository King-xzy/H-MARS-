"""Service layer for H-MARS multi-candidate game scoring."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from hmars.algorithms.balance_analysis import BalanceAnalyzer
from hmars.algorithms.game_scoring import GameScoreBreakdown, GameScoring, GameScoringConfig
from hmars.algorithms.hard_constraint_validator import HardConstraintValidator
from hmars.algorithms.pareto_analysis import ParetoAnalyzer
from hmars.algorithms.plan_comparator import PlanComparator
from hmars.core.models import SchedulePlan
from hmars.core.output_paths import resolve_output_path
from hmars.utils.time_utils import utc_now_str


@dataclass(frozen=True)
class GameScoringServiceConfig:
    """Configuration for game scoring service."""

    enable_pareto_analysis: bool = True
    enable_balance_analysis: bool = True
    min_objective_threshold: float = 0.35
    score_scale: str = "0_1"


class GameScoringService:
    """Unified entry point for scoring, comparison, Pareto, and balance analysis."""

    def __init__(
        self,
        config: GameScoringServiceConfig | None = None,
        scoring_config: GameScoringConfig | None = None,
    ):
        """Create game scoring service."""

        self.config = config or GameScoringServiceConfig()
        self.scorer = GameScoring(scoring_config)
        self.hard_validator = HardConstraintValidator()
        self.comparator = PlanComparator(self.scorer)
        self.pareto = ParetoAnalyzer()
        self.balance = BalanceAnalyzer(self.config.min_objective_threshold)

    def score_plans(self, plans: list[SchedulePlan], context: dict[str, Any] | None = None) -> dict[str, Any]:
        """Score and compare plans, returning structured evidence."""

        hard_results = [self.hard_validator.validate(plan, context) for plan in plans]
        validated_plans = [
            self.hard_validator.apply_result(plan, result)
            for plan, result in zip(plans, hard_results)
        ]
        scores = [self.scorer.score_plan(plan, context) for plan in validated_plans]
        scored_plans = [
            self.scorer.apply_score_to_plan(plan, score)
            for plan, score in zip(validated_plans, scores)
        ]
        comparison = self.comparator.compare(scored_plans, context)
        pareto_analysis = self.pareto.analyze(scores) if self.config.enable_pareto_analysis else {}
        balance_analysis = self.balance.analyze_scores(scores) if self.config.enable_balance_analysis else {}
        best_plan = next((plan for plan in scored_plans if plan.plan_id == comparison.best_plan_id), None)
        summary = self._build_summary(scores, comparison, pareto_analysis, balance_analysis)
        summary["feasible_plan_count"] = sum(result.feasible for result in hard_results)
        summary["infeasible_plan_count"] = sum(not result.feasible for result in hard_results)
        return {
            "scored_plans": scored_plans,
            "scores": scores,
            "comparison": comparison,
            "pareto_analysis": pareto_analysis,
            "balance_analysis": balance_analysis,
            "hard_constraint_results": hard_results,
            "best_plan": best_plan,
            "summary": summary,
        }

    def select_best_plan(self, plans: list[SchedulePlan], context: dict[str, Any] | None = None) -> SchedulePlan | None:
        """Return the best plan after game scoring."""

        return self.score_plans(plans, context)["best_plan"]

    def _build_summary(
        self,
        scores: list[GameScoreBreakdown],
        comparison,
        pareto_analysis: dict[str, Any],
        balance_analysis: dict[str, Any],
    ) -> dict[str, Any]:
        values = [score.total_score for score in scores]
        return {
            "plan_count": len(scores),
            "best_plan_id": comparison.best_plan_id,
            "best_strategy": comparison.best_strategy,
            "best_score": comparison.best_score,
            "pareto_front_plan_ids": pareto_analysis.get("pareto_front_plan_ids", []),
            "balanced_plan_count": balance_analysis.get("balanced_plan_count", 0),
            "average_score": round(mean(values), 4) if values else 0.0,
            "min_score": min(values) if values else 0.0,
            "max_score": max(values) if values else 0.0,
            "score_spread": round(max(values) - min(values), 4) if values else 0.0,
            "key_tradeoffs": _key_tradeoffs(scores),
            "decision_reason": comparison.decision_reason,
        }


def save_game_scoring_result(result: dict[str, Any], output_dir: str = "outputs/schedules") -> str:
    """Save game scoring result as JSON and return path."""

    target_dir = resolve_output_path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    timestamp = utc_now_str().replace(":", "").replace("-", "").replace(".", "")
    output_path = target_dir / f"game_scoring_result_{timestamp}.json"
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(_to_jsonable(result), file, ensure_ascii=False, indent=2)
    return str(output_path)


def _key_tradeoffs(scores: list[GameScoreBreakdown]) -> list[str]:
    if not scores:
        return []
    avg_traffic = mean(score.traffic_safety_score for score in scores)
    avg_energy = mean(score.energy_safety_score for score in scores)
    avg_path = mean(score.path_efficiency_score for score in scores)
    tradeoffs = []
    if avg_traffic < 0.6:
        tradeoffs.append("traffic safety is the dominant limiting factor")
    if avg_energy < 0.6:
        tradeoffs.append("energy safety requires charging or reassignment attention")
    if avg_path < 0.6:
        tradeoffs.append("path efficiency is constrained by route length or time")
    if not tradeoffs:
        tradeoffs.append("candidate plans are mainly differentiated by assignment utility and rule violations")
    return tradeoffs


def _to_jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, list):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: _to_jsonable(item) for key, item in value.items()}
    return value
