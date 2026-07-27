"""End-to-end LangGraph workflow test."""

from pathlib import Path

from hmars.orchestration.graph_runner import HMARSLangGraphRunner


def test_langgraph_workflow_e2e_mock_fallback() -> None:
    """Full LangGraph workflow should complete with mock fallback."""

    state = HMARSLangGraphRunner(
        data_dir="data/sample",
        use_real_llm_if_available=False,
        llm_execution_mode="mock",
    ).run()
    metadata = state["metadata"]

    assert not state["errors"]
    assert len(state["a2a_opinions"]) >= 6
    assert len(state["a2a_messages"]) >= 6
    assert state["best_plan"]
    assert state["report_markdown"]
    assert Path(metadata["graph_trace_path"]).exists()
    assert Path(metadata["llm_trace_path"]).exists()
