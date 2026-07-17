"""Tests for dashboard artifact parsing."""

from pathlib import Path

from hmars.dashboard.data_adapters import (
    extract_artifact_list,
    parse_graph_trace,
    parse_report_markdown,
    parse_schedule_artifact,
)


def test_streamlit_auto_pages_navigation_hidden():
    content = Path(".streamlit/config.toml").read_text(encoding="utf-8")
    assert "showSidebarNavigation = false" in content


def test_parse_report_markdown():
    assert parse_report_markdown({"data": {"content": "# Report"}}) == "# Report"
    assert parse_report_markdown("plain") == "plain"


def test_extract_artifact_list():
    artifacts = extract_artifact_list({"data": {"artifacts": [{"filename": "a.json"}]}})
    assert artifacts[0]["filename"] == "a.json"


def test_parse_graph_trace():
    trace = parse_graph_trace({"data": {"content": {"graph_events": [{"node": "dispatcher"}], "best_plan_id": "p1"}}})
    assert trace["best_plan_id"] == "p1"
    assert trace["graph_events"]


def test_parse_schedule_artifact_fallback():
    assert parse_schedule_artifact({"data": {"content": {"plan_id": "p1"}}})["plan_id"] == "p1"
    assert parse_schedule_artifact({}) == {}
