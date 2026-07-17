"""Tests for Nash-like balance analysis."""

from hmars.algorithms.balance_analysis import BalanceAnalyzer
from hmars.algorithms.game_scoring import GameScoring
from conftest import make_game_test_plan


def test_balance_analyzer_flags_weak_objectives() -> None:
    """BalanceAnalyzer should identify weak objectives."""

    scorer = GameScoring()
    score = scorer.score_plan(make_game_test_plan("weak", traffic=20, energy=20))
    analyzer = BalanceAnalyzer(min_objective_threshold=0.35)
    detail = analyzer.analyze_score(score)
    summary = analyzer.analyze_scores([score])

    assert "balance_score" in detail
    assert detail["weak_objectives"]
    assert "balanced_plan_count" in summary
