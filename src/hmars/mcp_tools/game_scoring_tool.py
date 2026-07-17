"""MCP-style wrapper for GameScoringService."""

from __future__ import annotations

from typing import Any

from hmars.algorithms.game_scoring import GameScoringConfig
from hmars.algorithms.game_scoring_service import GameScoringService, save_game_scoring_result
from hmars.core.models import SchedulePlan, Task
from hmars.mcp_tools.base_tool import BaseTool


class GameScoringTool(BaseTool):
    """Run multi-objective game scoring on analyzed candidate plans."""

    name = "game_scoring_tool"
    description = "Score analyzed plans and select the best candidate."
    tags = ["game_scoring", "judge_evidence"]
    input_schema = {"type": "object", "properties": {"plans": {"type": "array"}, "tasks": {"type": "array"}}}
    output_schema = {"type": "object", "properties": {"summary": {"type": "object"}, "best_plan": {"type": "object"}}}

    def _run(self, payload: dict[str, Any], context: dict[str, Any] | None = None) -> dict[str, Any]:
        plans = [SchedulePlan(**item) for item in payload.get("plans", [])]
        tasks = [Task(**item) for item in payload.get("tasks", [])]
        scoring_context = dict(payload.get("context", {}))
        scoring_context.setdefault("tasks", tasks)
        weights = payload.get("scoring_weights", {})
        allowed = GameScoringConfig.__dataclass_fields__
        normalized_weights = {
            key: float(value)
            for key, value in weights.items()
            if key in allowed and isinstance(value, (int, float))
        } if isinstance(weights, dict) else {}
        scorer_config = GameScoringConfig(**normalized_weights) if normalized_weights else None
        result = GameScoringService(scoring_config=scorer_config).score_plans(plans, scoring_context)
        artifact_result = {
            "run_id": payload.get("run_id"),
            "optimization_round": payload.get("optimization_round", 0),
            "scoring_weights": normalized_weights,
            **result,
        }
        saved_path = save_game_scoring_result(artifact_result) if payload.get("save_result", False) else None
        return {**result, "saved_path": saved_path}
