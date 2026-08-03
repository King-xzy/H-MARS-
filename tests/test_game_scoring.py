"""Tests for game scoring."""

from dataclasses import asdict

from hmars.algorithms.game_scoring import GameScoreBreakdown, GameScoring
from hmars.algorithms.game_scoring import GameScoringConfig
from hmars.monitoring.research_campaign import hash_json
from conftest import make_game_test_plan


def test_game_scoring_components_and_plan_application() -> None:
    """GameScoring should produce bounded scores and write metrics."""

    scorer = GameScoring()
    safe_score = scorer.score_plan(make_game_test_plan("safe", traffic=0, energy=0))
    risky_traffic = scorer.score_plan(make_game_test_plan("traffic", traffic=5, energy=0))
    risky_energy = scorer.score_plan(make_game_test_plan("energy", traffic=0, energy=10))
    updated = scorer.apply_score_to_plan(make_game_test_plan("safe"), safe_score)

    assert isinstance(safe_score, GameScoreBreakdown)
    assert 0 <= safe_score.total_score <= 1
    assert safe_score.weighted_components
    assert risky_traffic.traffic_safety_score < safe_score.traffic_safety_score
    assert risky_energy.energy_safety_score < safe_score.energy_safety_score
    assert "game_total_score" in updated.metrics
    assert updated.metrics["canonical_score"] == updated.metrics["game_total_score"]
    assert updated.metrics["game_scoring_weights"] == asdict(GameScoringConfig())
    assert updated.metrics["evaluation_weight_hash"] == hash_json(
        asdict(GameScoringConfig())
    )
    assert (
        updated.metrics["game_scoring_evidence_schema_version"]
        == "game_scoring_evidence_v2"
    )
    assert updated.metrics["game_scoring_evidence_schema_hash"]
