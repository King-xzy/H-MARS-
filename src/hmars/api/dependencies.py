"""FastAPI dependency providers for H-MARS API services."""

from __future__ import annotations

from hmars.api.artifact_service import ArtifactService
from hmars.api.run_store import InMemoryRunStore

_RUN_STORE = InMemoryRunStore()
_ARTIFACT_SERVICE = ArtifactService()


def get_run_store() -> InMemoryRunStore:
    """Return the process-local run store."""

    return _RUN_STORE


def get_artifact_service() -> ArtifactService:
    """Return the artifact service."""

    return _ARTIFACT_SERVICE


def get_default_data_dir() -> str:
    """Return the default sample data directory."""

    return "data/sample"
