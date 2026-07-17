"""Tests for LogCollector."""

from pathlib import Path

from hmars.monitoring.log_collector import LogCollector


def test_log_collector_list_and_summary(tmp_path):
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    (log_dir / "app.log").write_text("INFO ok\nWARNING careful\nERROR bad\n", encoding="utf-8")
    collector = LogCollector(str(log_dir))
    assert collector.list_logs()
    summary = collector.summarize_logs()
    assert summary["log_count"] == 1
    assert summary["warning_count"] == 1
    assert summary["error_count"] == 1


def test_log_collector_path_traversal_rejected(tmp_path):
    collector = LogCollector(str(tmp_path))
    try:
        collector.read_log_tail("../secret.log")
    except ValueError:
        assert True
    else:
        raise AssertionError("path traversal should be rejected")
