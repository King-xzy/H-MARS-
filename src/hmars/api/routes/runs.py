"""Run status routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from hmars.api.dependencies import get_run_store
from hmars.api.run_store import InMemoryRunStore
from hmars.api.schemas import RunStatusResponse

router = APIRouter(prefix="/api/v1/runs", tags=["runs"])


def _to_response(record) -> RunStatusResponse:
    return RunStatusResponse(**record.model_dump(mode="json"))


@router.get("", response_model=list[RunStatusResponse])
def list_runs(limit: int = Query(20, ge=1, le=100), store: InMemoryRunStore = Depends(get_run_store)) -> list[RunStatusResponse]:
    """Return recent run records."""

    return [_to_response(record) for record in store.list_runs(limit=limit)]


@router.get("/{run_id}", response_model=RunStatusResponse)
def get_run(run_id: str, store: InMemoryRunStore = Depends(get_run_store)) -> RunStatusResponse:
    """Return one run record."""

    record = store.get(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    return _to_response(record)
