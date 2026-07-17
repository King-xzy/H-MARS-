"""Tests for graph state helpers."""

import json

from hmars.orchestration.graph_state import append_event, create_initial_state, summarize_graph_state


def test_graph_state_helpers_are_jsonable() -> None:
    """Initial state, events, and summary should serialize."""

    state = create_initial_state("data/sample", "goal")
    append_event(state, "test_node", "message", {"x": 1})
    summary = summarize_graph_state(state)

    assert state["run_id"]
    assert summary["graph_event_count"] == 1
    json.dumps(state, ensure_ascii=False)
