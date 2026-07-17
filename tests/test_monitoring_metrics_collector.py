"""Tests for MetricsCollector."""

import json

from hmars.monitoring.metrics_collector import MetricsCollector


def test_metrics_collector_latest_metrics_with_empty_dirs(tmp_path):
    collector = MetricsCollector(str(tmp_path / "schedules"), str(tmp_path / "reports"), str(tmp_path / "traces"))
    metrics = collector.collect_latest_metrics()
    assert isinstance(metrics, dict)
    assert metrics["artifact_count"] == 0


def test_metrics_collector_collects_system_and_simulation_metrics(tmp_path):
    schedules = tmp_path / "schedules"
    reports = tmp_path / "reports"
    traces = tmp_path / "traces"
    schedules.mkdir()
    reports.mkdir()
    traces.mkdir()
    (reports / "report.md").write_text("# report", encoding="utf-8")
    (schedules / "simulation_result_demo.json").write_text(
        json.dumps({"metrics": {"completion_rate": 1.0, "total_replan_count": 2}}),
        encoding="utf-8",
    )
    collector = MetricsCollector(str(schedules), str(reports), str(traces))
    assert collector.collect_simulation_metrics()["completion_rate"] == 1.0
    assert collector.collect_system_metrics()["report_count"] == 1
