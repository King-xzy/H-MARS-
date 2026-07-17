"""Tests for artifact API and service."""

from pathlib import Path

from fastapi import HTTPException
from fastapi.testclient import TestClient

from hmars.api.app import create_app
from hmars.api.artifact_service import ArtifactService


def test_artifact_service_lists_and_reads_files(tmp_path, monkeypatch):
    reports = tmp_path / "reports"
    schedules = tmp_path / "schedules"
    reports.mkdir()
    schedules.mkdir()
    (reports / "sample.md").write_text("# Report", encoding="utf-8")
    (schedules / "sample.json").write_text('{"ok": true}', encoding="utf-8")
    monkeypatch.setattr(
        ArtifactService,
        "OUTPUT_DIRS",
        {"reports": reports, "schedules": schedules, "traces": tmp_path, "logs": tmp_path, "metrics": tmp_path},
    )
    service = ArtifactService()
    row = service.list_artifacts("reports")[0]
    assert row["filename"] == "sample.md"
    assert row["artifact_type"] == "reports"
    assert row["artifact_role"] == "sample"
    assert row["modified_time_iso"]
    assert row["size_bytes"] > 0
    assert service.read_artifact("schedules", "sample.json").content == {"ok": True}


def test_artifact_routes_and_invalid_type():
    client = TestClient(create_app())
    response = client.get("/api/v1/artifacts/reports")
    assert response.status_code == 200
    assert response.json()["artifact_type"] == "reports"
    invalid = client.get("/api/v1/artifacts/private")
    assert invalid.status_code == 400


def test_artifact_path_traversal_rejected():
    service = ArtifactService()
    try:
        service.read_artifact("reports", "../secrets.txt")
    except HTTPException as exc:
        assert exc.status_code == 400
    else:
        raise AssertionError("Path traversal should be rejected")
