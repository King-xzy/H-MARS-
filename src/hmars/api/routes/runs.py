"""Run status routes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query

from hmars.api.dependencies import get_run_store
from hmars.api.run_store import InMemoryRunStore
from hmars.api.schemas import RunStatusResponse
from hmars.core.output_paths import resolve_output_path
from hmars.core.run_evidence import RunEvidenceStore

router = APIRouter(prefix="/api/v1/runs", tags=["runs"])


def _to_response(record) -> RunStatusResponse:
    return RunStatusResponse(**record.model_dump(mode="json"))


@router.get("", response_model=list[RunStatusResponse])
def list_runs(limit: int = Query(20, ge=1, le=100), store: InMemoryRunStore = Depends(get_run_store)) -> list[RunStatusResponse]:
    """Return recent run records."""

    return [_to_response(record) for record in store.list_runs(limit=limit)]


@router.get("/persisted")
def list_persisted_runs(limit: int = Query(100, ge=1, le=500)) -> dict:
    """List run manifests; historical artifacts require an explicit run choice."""

    runs_root = resolve_output_path("outputs/runs")
    manifests = []
    if runs_root.exists():
        for path in sorted(
            runs_root.glob("*/run_manifest.json"),
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        )[:limit]:
            try:
                with path.open("r", encoding="utf-8") as file:
                    content = json.load(file)
                manifests.append(
                    {
                        "run_id": content.get("run_id", path.parent.name),
                        "created_at": content.get("created_at"),
                        "updated_at": content.get("updated_at"),
                        "status": content.get("status"),
                        "execution_mode": content.get("execution_mode"),
                        "initial_best_plan_id": content.get("initial_best_plan_id"),
                        "simulation_final_plan_id": content.get("simulation_final_plan_id"),
                        "final_report_artifact": content.get("final_report_artifact"),
                    }
                )
            except (OSError, ValueError, TypeError):
                manifests.append(
                    {
                        "run_id": path.parent.name,
                        "status": "invalid_manifest",
                        "error": "run_manifest.json could not be parsed",
                    }
                )
    return {"count": len(manifests), "runs": manifests}


@router.get("/{run_id}/manifest")
def get_run_manifest(run_id: str) -> dict:
    """Read exactly the selected run manifest; never fall back to latest."""

    store = _run_evidence_store(run_id)
    if not store.manifest_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Current run manifest is missing: {run_id}",
        )
    return _load_manifest_or_503(store).model_dump(mode="json")


@router.get("/{run_id}/artifacts/{artifact_path:path}")
def get_run_artifact(run_id: str, artifact_path: str) -> dict:
    """Read a manifest-selected artifact below one run directory."""

    store = _run_evidence_store(run_id)
    if not store.manifest_path.is_file():
        raise HTTPException(status_code=404, detail=f"Run manifest not found: {run_id}")
    manifest = _load_manifest_or_503(store)
    registered = set(manifest.artifact_index.values())
    registered.update(manifest.schedule_artifacts)
    registered.update(
        path
        for path in [
            manifest.planning_quality_artifact,
            manifest.simulation_quality_artifact,
            manifest.final_acceptance_artifact,
            manifest.a2a_messages_artifact,
            manifest.a2a_opinions_artifact,
            manifest.optimization_trace_artifact,
            manifest.simulation_artifact,
            manifest.runtime_conflict_artifact,
            manifest.final_report_artifact,
            manifest.planning_report_artifact,
            manifest.llm_trace_artifact,
        ]
        if path
    )
    normalized = Path(artifact_path).as_posix()
    if normalized not in registered:
        raise HTTPException(
            status_code=404,
            detail=f"Artifact is not registered for run {run_id}: {normalized}",
        )
    try:
        content_type, content = store.read_artifact(normalized)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "run_id": run_id,
        "artifact_path": normalized,
        "content_type": content_type,
        "content": content,
    }


def _run_evidence_store(run_id: str) -> RunEvidenceStore:
    """Validate an opaque run identifier before resolving its directory."""

    if (
        not run_id
        or run_id in {".", ".."}
        or Path(run_id).name != run_id
        or "/" in run_id
        or "\\" in run_id
    ):
        raise HTTPException(status_code=400, detail="Invalid run_id")
    return RunEvidenceStore(run_id, create=False)


def _load_manifest_or_503(store: RunEvidenceStore) -> Any:
    """Load a present manifest without leaking transient read failures as 500s.

    Manifest replacement and reads can briefly overlap on Windows, while a
    partial or contract-invalid document is likewise not safe evidence for the
    selected run.  Both cases are explicitly retryable at the API boundary.
    The caller performs the existence check first so a genuinely absent
    manifest retains its 404 semantics.
    """

    try:
        return store.load_manifest()
    except (OSError, ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                "run_manifest_unavailable: Run manifest for "
                f"{store.run_id!r} is temporarily unavailable because it is "
                f"being written or is invalid ({type(exc).__name__}); retry "
                "the same run_id."
            ),
        ) from exc


@router.get("/{run_id}", response_model=RunStatusResponse)
def get_run(run_id: str, store: InMemoryRunStore = Depends(get_run_store)) -> RunStatusResponse:
    """Return one run record."""

    record = store.get(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    return _to_response(record)
