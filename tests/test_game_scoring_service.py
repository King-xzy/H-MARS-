"""Tests for game scoring service."""

import json

from hmars.algorithms.game_scoring_service import GameScoringService, save_game_scoring_result
from conftest import make_game_test_plan


def test_game_scoring_service_scores_and_saves(tmp_path) -> None:
    """GameScoringService should return all structured result sections and save JSON."""

    result = GameScoringService().score_plans([make_game_test_plan("a"), make_game_test_plan("b", traffic=5)])
    output_path = save_game_scoring_result(result, output_dir=str(tmp_path))
    with open(output_path, "r", encoding="utf-8") as file:
        saved = json.load(file)

    assert result["scored_plans"]
    assert result["scores"]
    assert result["comparison"]
    assert result["summary"]["best_plan_id"]
    assert result["best_plan"] is not None
    assert saved["summary"]["best_plan_id"]
