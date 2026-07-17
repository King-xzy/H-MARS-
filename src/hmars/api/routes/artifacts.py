"""Artifact listing and content routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from hmars.api.artifact_service import ArtifactService
from hmars.api.dependencies import get_artifact_service
from hmars.api.schemas import ArtifactContentResponse, ArtifactListResponse

router = APIRouter(prefix="/api/v1/artifacts", tags=["artifacts"])


@router.get("/{artifact_type}", response_model=ArtifactListResponse)
def list_artifacts(
    artifact_type: str,
    limit: int = Query(20, ge=1, le=100),
    service: ArtifactService = Depends(get_artifact_service),
) -> ArtifactListResponse:
    """List output artifacts."""

    artifacts = service.list_artifacts(artifact_type, limit=limit)
    return ArtifactListResponse(artifact_type=artifact_type, count=len(artifacts), artifacts=artifacts)


@router.get("/{artifact_type}/{filename}", response_model=ArtifactContentResponse)
def read_artifact(
    artifact_type: str,
    filename: str,
    service: ArtifactService = Depends(get_artifact_service),
) -> ArtifactContentResponse:
    """Read one output artifact."""

    return service.read_artifact(artifact_type, filename)
