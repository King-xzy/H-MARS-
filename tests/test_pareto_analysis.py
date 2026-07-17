"""Tests for Pareto analysis."""

from hmars.algorithms.game_scoring import GameScoring
from hmars.algorithms.pareto_analysis import ParetoAnalyzer
from conftest import make_game_test_plan


def test_pareto_analyzer_detects_dominance() -> None:
    """ParetoAnalyzer should identify simple dominance relationships."""

    scorer = GameScoring()
    good = scorer.score_plan(make_game_test_plan("good"))
    bad = scorer.score_plan(make_game_test_plan("bad", traffic=10, energy=10))
    analyzer = ParetoAnalyzer()

    objectives = analyzer.extract_objectives(good)
    assert len(objectives) >= 8
    assert analyzer.dominates(analyzer.extract_objectives(good), analyzer.extract_objectives(bad))

    result = analyzer.analyze([good, bad])
    assert "good" in result["pareto_front_plan_ids"]
    assert "bad" in result["dominated_plan_ids"]
