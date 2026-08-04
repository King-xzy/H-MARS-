"""Tests for LangGraph workflow construction."""

from hmars.orchestration.graph_runner import HMARSLangGraphRunner
from hmars.orchestration.graph_state import create_initial_state
from hmars.orchestration.langgraph_workflow import (
    build_hmars_graph,
    compile_hmars_graph,
    route_after_dispatcher,
)


def test_build_and_compile_hmars_graph() -> None:
    """Graph should contain core nodes and compile."""

    graph = build_hmars_graph()
    compiled = compile_hmars_graph()

    assert graph is not None
    assert compiled is not None


def test_langgraph_runner_mock_can_run() -> None:
    """Runner should execute with mock fallback."""

    state = HMARSLangGraphRunner(data_dir="data/sample", use_real_llm_if_available=False).run()

    assert state["best_plan"]
    assert state["judge_decision"]
    assert state["report_markdown"]


def test_dispatcher_failure_routes_to_error_handler_before_plan_agents() -> None:
    """A deterministic chain failure must not be replaced by an empty-plan error."""

    state = {
        "best_plan": {},
        "errors": ["Dispatcher tool chain failed: task_allocator_tool: missing solver"],
        "tool_outputs": {
            "tool_chain": {
                "success": False,
                "failed_tool_name": "task_allocator_tool",
            }
        },
    }

    assert route_after_dispatcher(state) == "error"


def test_successful_dispatcher_routes_to_order_priority() -> None:
    """A valid candidate plan should keep the established successful graph path."""

    state = {
        "best_plan": {"plan_id": "plan-1"},
        "errors": [],
        "tool_outputs": {"tool_chain": {"success": True}},
    }

    assert route_after_dispatcher(state) == "continue"


def test_compiled_graph_does_not_invoke_plan_agents_after_dispatch_failure() -> None:
    """The graph itself must preserve the deterministic tool failure as terminal."""

    calls: list[str] = []

    class FailingDispatcher:
        def run(self, state):
            calls.append("dispatcher")
            state["errors"].append(
                "Dispatcher tool chain failed: task_allocator_tool: missing solver"
            )
            state["tool_outputs"]["tool_chain"] = {
                "success": False,
                "failed_tool_name": "task_allocator_tool",
            }
            return state

    class ForbiddenAgent:
        def run(self, state):
            raise AssertionError("plan-dependent Agent must not run after Dispatcher failure")

        def run_debate(self, state):
            raise AssertionError("Debate must not run after Dispatcher failure")

    forbidden = ForbiddenAgent()
    graph = compile_hmars_graph(
        {
            "dispatcher": FailingDispatcher(),
            "order_priority": forbidden,
            "robot_resource": forbidden,
            "traffic_safety": forbidden,
            "charging_resource": forbidden,
            "rule_rag": forbidden,
            "optimization": forbidden,
            "judge": forbidden,
            "report": forbidden,
        }
    )
    state = create_initial_state("data/sample", "test fail-fast")

    final_state = graph.invoke(state)

    assert calls == ["dispatcher"]
    assert final_state["errors"] == [
        "Dispatcher tool chain failed: task_allocator_tool: missing solver"
    ]
    assert final_state["graph_events"][-1]["event_type"] == "error_handler"
