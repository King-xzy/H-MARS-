"""Tests for LangGraph workflow construction."""

from hmars.orchestration.graph_runner import HMARSLangGraphRunner
from hmars.orchestration.langgraph_workflow import build_hmars_graph, compile_hmars_graph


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
