"""Regression tests for retryable run-manifest API reads."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from hmars.api.app import create_app
from hmars.api.routes.runs import _run_evidence_store
from hmars.core.run_evidence import RunEvidenceStore


def _write_raw_manifest(run_id: str, content: str) -> RunEvidenceStore:
    store = RunEvidenceStore(run_id)
    store.manifest_path.write_text(content, encoding="utf-8")
    return store


@pytest.mark.parametrize(
    ("content", "expected_error_type"),
    [
        ('{"run_id": "partial-run"', "JSONDecodeError"),
        (json.dumps({"run_id": "invalid-contract"}), "ValidationError"),
    ],
)
def test_present_but_unreadable_manifest_is_retryable_503(
    content: str,
    expected_error_type: str,
) -> None:
    run_id = "partial-run" if "partial-run" in content else "invalid-contract"
    _write_raw_manifest(run_id, content)

    response = TestClient(create_app()).get(f"/api/v1/runs/{run_id}/manifest")

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert "run_manifest_unavailable" in detail
    assert run_id in detail
    assert expected_error_type in detail
    assert "being written or is invalid" in detail


def test_manifest_os_error_is_retryable_503(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_id = "locked-run"
    _write_raw_manifest(run_id, "{}")

    def _raise_locked(_store: RunEvidenceStore):
        raise PermissionError("manifest is temporarily locked")

    monkeypatch.setattr(RunEvidenceStore, "load_manifest", _raise_locked)

    response = TestClient(create_app()).get(f"/api/v1/runs/{run_id}/manifest")

    assert response.status_code == 503
    assert "PermissionError" in response.json()["detail"]


def test_artifact_endpoint_returns_503_when_its_manifest_is_partial() -> None:
    run_id = "artifact-partial-run"
    _write_raw_manifest(run_id, '{"run_id":')

    response = TestClient(create_app()).get(
        f"/api/v1/runs/{run_id}/artifacts/reports/final_report.md"
    )

    assert response.status_code == 503
    assert "run_manifest_unavailable" in response.json()["detail"]


def test_missing_manifest_and_unregistered_artifact_keep_404_semantics(
    tmp_path: Path,
) -> None:
    client = TestClient(create_app())

    missing = client.get("/api/v1/runs/missing-run/manifest")
    assert missing.status_code == 404

    data_dir = tmp_path / "dataset"
    data_dir.mkdir()
    store = RunEvidenceStore("valid-run")
    store.initialize(
        data_dir=data_dir,
        config={},
        execution_mode="fast_real",
        model="deepseek-v4-pro",
    )
    unregistered = client.get(
        "/api/v1/runs/valid-run/artifacts/reports/not-registered.json"
    )
    assert unregistered.status_code == 404
    assert "not registered" in unregistered.json()["detail"]


@pytest.mark.parametrize("run_id", ["..", "../other-run", r"..\other-run"])
def test_run_id_path_escape_keeps_400_security_semantics(run_id: str) -> None:
    with pytest.raises(HTTPException) as exc_info:
        _run_evidence_store(run_id)

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == "Invalid run_id"
