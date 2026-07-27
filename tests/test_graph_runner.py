"""Tests for HMARSLangGraphRunner."""

from pathlib import Path

from hmars.orchestration.graph_runner import HMARSLangGraphRunner


def test_graph_runner_returns_final_state_and_paths() -> None:
    """Runner final_state should include artifacts and metadata."""

    state = HMARSLangGraphRunner(
        data_dir="data/sample",
        use_real_llm_if_available=False,
        llm_execution_mode="mock",
    ).run()
    metadata = state["metadata"]

    assert state["best_plan"]
    assert state["judge_decision"]
    assert state["report_markdown"]
    assert metadata["llm_provider_actual"]
    assert Path(metadata["graph_trace_path"]).exists()
