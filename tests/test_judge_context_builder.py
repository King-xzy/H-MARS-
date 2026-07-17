"""Regression tests for compact Judge LLM evidence."""

import json

from hmars.agents.judge_context_builder import JudgeContextBuilder


def test_judge_context_excludes_paths_maps_and_reduces_more_than_half() -> None:
    huge_path = [{"x": index, "y": index, "marker": "PATH-MUST-NOT-LEAK"} for index in range(1000)]
    plan = {
        "plan_id": "p1",
        "strategy_name": "balanced",
        "assignments": [{"task_id": "t1", "robot_id": "r1", "path": huge_path}],
        "map": {"cells": huge_path},
        "metrics": {
            "game_total_score": 0.82,
            "completion_rate": 1.0,
            "hard_constraint_feasible": True,
            "traffic_conflict_count": 0,
        },
    }
    state = {
        "candidate_plans": [plan],
        "best_plan": plan,
        "game_summary": {"best_plan_id": "p1", "best_score": 0.82},
        "simulation_result": {"frames": huge_path, "metrics": {"completion_rate": 1.0}},
        "a2a_opinions": [{
            "agent_name": "TrafficSafetyAgent", "plan_id": "p1", "position": "support",
            "confidence": 0.9, "reason": "no conflicts", "metadata": {"selected_plan_id": "p1"},
        }],
        "a2a_debate": {"messages": []},
        "optimization_trace": {"rounds": []},
    }
    evaluations = [{
        "plan_id": "p1", "objective_score": 0.9, "agent_utility": 0.88,
        "risk": "low", "evidence": {"traffic_conflict_count": 0},
        "assignment_count": 1, "robot_count": 1,
    }]

    variables, metadata = JudgeContextBuilder().build(state, evaluations, plan)
    serialized = json.dumps(variables, ensure_ascii=False)

    assert metadata["judge_context_reduction_ratio"] > 0.5
    assert "PATH-MUST-NOT-LEAK" not in serialized
    assert variables["candidate_plans"][0]["plan_id"] == "p1"
    assert variables["agent_votes"][0]["agent_name"] == "TrafficSafetyAgent"
