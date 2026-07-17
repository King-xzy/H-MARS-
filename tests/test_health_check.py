"""Tests for HealthCheckService."""

from hmars.monitoring.health_check import HealthCheckService


def test_health_check_run_all_checks():
    result = HealthCheckService().run_all_checks()
    assert result["overall_status"] in {"ok", "warning", "failed"}
    assert result["checks"]


def test_sample_data_check_exists():
    result = HealthCheckService().check_sample_data()
    assert result["name"] == "sample_data"
    assert result["status"] == "ok"
