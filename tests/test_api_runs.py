"""Tests for run status API routes."""

from fastapi.testclient import TestClient

from hmars.api.app import create_app
from hmars.api.dependencies import get_run_store


def test_runs_list_and_get_run():
    store = get_run_store()
    record = store.create_run("unit_test")
    store.mark_completed(record.run_id, result_summary={"ok": True})
    client = TestClient(create_app())
    list_response = client.get("/api/v1/runs")
    assert list_response.status_code == 200
    assert any(item["run_id"] == record.run_id for item in list_response.json())
    get_response = client.get(f"/api/v1/runs/{record.run_id}")
    assert get_response.status_code == 200
    assert get_response.json()["status"] == "completed"


def test_missing_run_returns_404():
    response = TestClient(create_app()).get("/api/v1/runs/not-a-run")
    assert response.status_code == 404
