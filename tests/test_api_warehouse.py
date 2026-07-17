"""Tests for warehouse API routes."""

from fastapi.testclient import TestClient

from hmars.api.app import create_app


def test_warehouse_summary_returns_counts():
    response = TestClient(create_app()).get("/api/v1/warehouse/summary")
    assert response.status_code == 200
    summary = response.json()["summary"]
    assert summary["order_count"] > 0
    assert summary["robot_count"] > 0


def test_warehouse_summary_bad_data_dir_returns_error():
    response = TestClient(create_app()).get("/api/v1/warehouse/summary", params={"data_dir": "missing/data"})
    assert response.status_code == 400
    assert "error" in response.json()
