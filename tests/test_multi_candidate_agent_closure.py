"""Regression tests for multi-candidate Agent decisions and plan versioning."""

from hmars.a2a import A2AMessageBus
from hmars.agents import OrderPriorityAgent
from hmars.core.models import ScheduleAssignment, SchedulePlan
from hmars.llm import AgentLLMService, MockLLMClient
from hmars.orchestration.optimization_loop import _version_regenerated_plans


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


def test_order_agent_compares_all_candidates_and_emits_mrta_directive() -> None:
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
    assert directives
    assert directives[0]["target"] == "mrta"


def test_regenerated_plan_gets_distinct_traceable_version() -> None:
    versioned = _version_regenerated_plans([_plan("global_game_balanced", 0.9, 0.8)], "run-123", 2)
    assert versioned[0]["plan_id"].startswith("global_game_balanced__opt_r2_")
    assert versioned[0]["metrics"]["base_plan_id"] == "global_game_balanced"
    assert versioned[0]["metrics"]["generated_by_agent_directives"] is True
