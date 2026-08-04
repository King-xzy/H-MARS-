"""Tests for DispatcherAgent."""

from hmars.a2a import A2AMessageBus
from hmars.agents.dispatcher_agent import DispatcherAgent
from hmars.llm import AgentLLMService
from hmars.mcp_tools.tool_chain import ToolChainRunner
from hmars.mcp_tools.tool_registry import ToolRegistry, create_default_registry
from hmars.orchestration.graph_state import create_initial_state


class FailingChain:
    """Failing chain double."""

    def run_full_scheduling_chain(self, data_dir="data/sample", deep_evaluation_top_k=5):
        return {
            "success": False,
            "failed_tool_name": "task_allocator_tool",
            "steps": [
                {
                    "tool_name": "task_allocator_tool",
                    "success": False,
                    "error": "CP-SAT strict mode requires an available OR-Tools solver",
                }
            ],
        }


def test_dispatcher_agent_runs_tool_chain() -> None:
    """Dispatcher should populate best_plan and tool_outputs."""

    registry = create_default_registry("data/sample")
    agent = DispatcherAgent(AgentLLMService(), registry, ToolChainRunner(registry), A2AMessageBus())
    state = create_initial_state("data/sample", "test")
    updated = agent.run(state)

    assert updated["best_plan"]
    assert "tool_chain" in updated["tool_outputs"]
    assert updated["a2a_opinions"]


def test_dispatcher_agent_records_chain_failure() -> None:
    """Dispatcher should record tool-chain failures."""

    agent = DispatcherAgent(AgentLLMService(), ToolRegistry(), FailingChain(), A2AMessageBus())
    state = create_initial_state("data/sample", "test")
    updated = agent.run(state)

    assert updated["errors"]
    assert "task_allocator_tool" in updated["errors"][0]
    assert "OR-Tools solver" in updated["errors"][0]
    assert updated["metadata"]["dispatcher_failure"] == {
        "failed_tool_name": "task_allocator_tool",
        "root_error": "CP-SAT strict mode requires an available OR-Tools solver",
        "failed_step": {
            "tool_name": "task_allocator_tool",
            "success": False,
            "error": "CP-SAT strict mode requires an available OR-Tools solver",
        },
    }
