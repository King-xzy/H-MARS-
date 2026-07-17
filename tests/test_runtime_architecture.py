"""Runtime architecture regression tests."""

import json

from hmars.core.models import PathStep, Position, RobotPath, ScheduleAssignment, SchedulePlan
from hmars.llm.agent_llm_service import AgentLLMService
from hmars.llm.base_client import BaseLLMClient
from hmars.llm.schemas import LLMRequest, LLMResponse
from hmars.orchestration.optimization_scope import OptimizationScope
from hmars.simulation.simulation_service import derive_simulation_end_time


class CountingClient(BaseLLMClient):
    provider = "openai_compatible"
    model = "counting"

    def __init__(self):
        self.calls = 0

    def _generate(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        prompt_name = request.metadata.get("prompt_name")
        if prompt_name == "judge":
            content = json.dumps({
                "decision": "accept_plan", "selected_plan_id": "p1", "reason": "ok",
                "optimization_actions": [],
            })
        elif prompt_name == "optimization_advisor":
            content = json.dumps({
                "target_plan_id": "p1", "optimization_directives": [],
            })
        else:
            content = '{"position":"support","reason":"ok"}'
        return LLMResponse(
            request_id=request.request_id,
            provider=self.provider,
            model=self.model,
            content=content,
            success=True,
        )


def test_fast_mode_calls_real_llm_only_for_critical_prompts() -> None:
    client = CountingClient()
    service = AgentLLMService(client=client, execution_mode="fast")
    dispatcher = service.run_prompt("dispatcher", {"objective": "x", "tool_chain_summary": {}}, "json")
    advisor = service.run_prompt(
        "optimization_advisor",
        {
            "user_goal": "x",
            "target_plan_id": "p1",
            "quality_gate": {},
            "plan_metrics": {},
            "candidate_summary": [],
            "agent_guidance": [],
        },
        "json",
    )
    assert dispatcher.provider == "mock"
    assert advisor.provider == "openai_compatible"
    assert client.calls == 1


def test_fast_real_calls_every_agent_prompt_through_real_client() -> None:
    client = CountingClient()
    service = AgentLLMService(client=client, execution_mode="fast_real")
    dispatcher = service.run_prompt("dispatcher", {"objective": "x", "tool_chain_summary": {}}, "json")
    specialist = service.run_prompt("traffic_safety", {"traffic_evidence": {}, "plan_metrics": {}}, "json")
    advisor = service.run_prompt(
        "optimization_advisor",
        {
            "user_goal": "x", "target_plan_id": "p1", "quality_gate": {},
            "plan_metrics": {}, "candidate_summary": [], "agent_guidance": [],
        },
        "json",
    )
    judge = service.run_prompt(
        "judge",
        {
            "best_plan": {}, "game_summary": {}, "rule_summary": {},
            "a2a_opinions": {}, "candidate_plans": {}, "agent_votes": [],
            "debate_arguments": [], "optimization_history": [],
        },
        "json",
    )
    assert dispatcher.provider == "openai_compatible"
    assert specialist.provider == "openai_compatible"
    assert specialist.metadata["final_result_source"] == "real_api"
    assert advisor.provider == "openai_compatible"
    assert judge.provider == "openai_compatible"
    assert client.calls == 4


def test_fast_real_routes_all_eight_agents_and_advisor_to_real_api() -> None:
    client = CountingClient()
    service = AgentLLMService(client=client, execution_mode="fast_real")
    prompts = [
        "dispatcher", "order_priority", "robot_resource", "traffic_safety",
        "charging_resource", "rule_rag", "judge", "report", "optimization_advisor",
    ]

    for prompt_name in prompts:
        template = service.prompt_manager.get(prompt_name)
        variables = {name: {} for name in template.required_variables}
        response = service.run_prompt(
            prompt_name,
            variables,
            response_format="markdown" if prompt_name == "report" else "json",
            metadata={"agent_name": "LLMOptimizationAdvisor" if prompt_name == "optimization_advisor" else prompt_name},
        )
        assert response.provider == "openai_compatible", prompt_name
        assert response.success is True, prompt_name

    assert client.calls == 9


def test_optimization_scope_selects_earliest_invalidated_stage() -> None:
    profile = {
        "accepted_parameter_directives": [
            {"target": "game_scoring", "parameter": "traffic_safety_weight"},
            {"target": "traffic", "parameter": "critical_conflict_threshold"},
        ]
    }
    scope = OptimizationScope.from_profile(profile)
    assert scope == OptimizationScope.TRAFFIC
    assert scope.stages == ("TRAFFIC", "CHARGING", "RULE_RAG", "SCORING")


def test_simulation_horizon_cannot_end_before_plan_completion() -> None:
    plan = SchedulePlan(
        plan_id="horizon",
        strategy_name="test",
        assignments=[
            ScheduleAssignment(
                task_id="t1",
                order_id="o1",
                robot_id="r1",
                planned_end_time=350,
                path=RobotPath(
                    robot_id="r1",
                    path=[PathStep(t=0, position=Position(x=0, y=0)), PathStep(t=360, position=Position(x=1, y=0))],
                    distance=1,
                    estimated_time=360,
                ),
            )
        ],
    )
    assert derive_simulation_end_time(plan) == 360
    assert derive_simulation_end_time(plan, requested_end_time=200) == 360
