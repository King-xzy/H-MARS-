"""Tests for dashboard session state helpers."""

from hmars.dashboard import session_state


def test_session_state_helpers(monkeypatch):
    fake_state = {}
    monkeypatch.setattr(session_state.st, "session_state", fake_state, raising=False)
    session_state.init_session_state()
    assert "api_base_url" in fake_state
    session_state.set_last_full_run_result({"run_id": "r1"})
    assert session_state.get_last_full_run_result()["run_id"] == "r1"
    session_state.set_api_base_url("http://example")
    assert session_state.get_api_base_url() == "http://example"
    session_state.set_selected_artifact("reports", "x.md")
    assert session_state.get_selected_artifact()["filename"] == "x.md"
