"""Regression tests for multi-candidate Agent decisions and plan versioning."""

from hmars.a2a import A2AMessageBus
from hmars.agents import OrderPriorityAgent
from hmars.core.models import ScheduleAssignment, SchedulePlan
from hmars.llm import AgentLLMService, MockLLMClient
from hmars.orchestration.optimization_loop import (
    _summarize_regenerated_candidates,
    _version_regenerated_plans,
)


def _plan(plan_id: str, deadline: float, total: float) -> dict:
    return SchedulePlan(
        plan_id=plan_id,
        strategy_name=plan_id,
        assignments=[ScheduleAssignment(task_id="task_1", order_id="order_1", robot_id="robot_1")],
        metrics={
            "game_total_score": total,
            "deadline_satisfaction_score": deadline,
            "game_deadline_satisfaction_score": deadline,
            "assigned_task_count": 1,
            "unassigned_task_count": 0,
            "hard_constraint_feasible": True,
        },
    ).model_dump(mode="json")


def test_order_agent_compares_all_candidates_without_inventing_absent_risk() -> None:
    weak = _plan("plan_a", 0.55, 0.9)
    deadline_safe = _plan("plan_b", 0.98, 0.82)
    agent = OrderPriorityAgent(
        AgentLLMService(client=MockLLMClient(), execution_mode="full"), A2AMessageBus()
    )
    opinion = agent.build_opinion(
        {"best_plan": weak, "candidate_plans": [weak, deadline_safe], "tasks": [], "rule_summary": {}}
    )
    assert opinion.plan_id == "plan_b"
    assert len(opinion.metadata["candidate_evaluations"]) == 2
    assert opinion.metadata["multi_candidate_evaluation"] is True
    directives = opinion.metadata["optimization_directives"]
    # The selected candidate already has 0.98 deadline satisfaction.  A
    # fallback directive here would be a static role template rather than an
    # evidence-triggered intervention.
    assert directives == []


def test_regenerated_plan_gets_distinct_traceable_version() -> None:
    versioned = _version_regenerated_plans(
        [_plan("global_game_balanced", 0.9, 0.8)],
        "run-123",
        2,
        generated_by_agent_directives=True,
    )
    assert versioned[0]["plan_id"].startswith("global_game_balanced__opt_r2_")
    assert versioned[0]["metrics"]["base_plan_id"] == "global_game_balanced"
    assert versioned[0]["metrics"]["generated_by_agent_directives"] is True


def test_plan_version_hash_uses_complete_run_identity() -> None:
    candidate = _plan("global_game_balanced", 0.9, 0.8)

    first = _version_regenerated_plans([candidate], "shared-prefix-run-a", 1)
    repeated = _version_regenerated_plans([candidate], "shared-prefix-run-a", 1)
    other = _version_regenerated_plans([candidate], "shared-prefix-run-b", 1)

    assert first[0]["plan_id"] == repeated[0]["plan_id"]
    assert first[0]["plan_id"] != other[0]["plan_id"]


def test_regeneration_summary_preserves_rejected_candidate_changes() -> None:
    before = _plan("game-balanced", 0.9, 0.80)
    after = _plan("game-balanced__opt_r1_hash", 0.85, 0.82)
    before["assignments"][0]["robot_id"] = "robot-1"
    after["assignments"][0]["robot_id"] = "robot-2"
    after["metrics"]["base_plan_id"] = "game-balanced"

    rows = _summarize_regenerated_candidates([before], [after])

    assert rows[0]["base_plan_id"] == "game-balanced"
    assert rows[0]["regenerated_plan_id"] == "game-balanced__opt_r1_hash"
    assert rows[0]["assignment_changed"] is True
    assert rows[0]["score_delta"] == 0.02
    assert rows[0]["metric_deltas"]["game_total_score"] == 0.02
