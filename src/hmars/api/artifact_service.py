"""Safe output artifact listing and reading for the H-MARS API."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from hmars.api.schemas import ArtifactContentResponse
from hmars.core.output_paths import resolve_output_path


class ArtifactService:
    """Read whitelisted files from H-MARS output directories."""

    OUTPUT_DIRS = {
        "schedules": Path("outputs/schedules"),
        "reports": Path("outputs/reports"),
        "traces": Path("outputs/agent_traces"),
        "logs": Path("outputs/logs"),
        "metrics": Path("outputs/metrics"),
    }

    def __init__(self, max_chars: int = 20000):
        """Create an artifact service with a text truncation limit."""

        self.max_chars = max_chars

    def get_output_dir(self, artifact_type: str) -> Path:
        """Return the allowed output directory for an artifact type."""

        if artifact_type not in self.OUTPUT_DIRS:
            raise HTTPException(status_code=400, detail=f"Unsupported artifact_type: {artifact_type}")
        return resolve_output_path(self.OUTPUT_DIRS[artifact_type])

    def list_artifacts(self, artifact_type: str, limit: int = 20) -> list[dict[str, Any]]:
        """List recent files for an artifact type."""

        output_dir = self.get_output_dir(artifact_type)
        output_dir.mkdir(parents=True, exist_ok=True)
        files = [path for path in output_dir.iterdir() if path.is_file()]
        files.sort(key=lambda path: path.stat().st_mtime, reverse=True)
        artifacts = []
        for path in files[:limit]:
            stat = path.stat()
            metadata = self._file_metadata(artifact_type, path, stat.st_mtime)
            artifacts.append(
                {
                    "filename": path.name,
                    "path": str(path),
                    "size": stat.st_size,
                    "size_bytes": stat.st_size,
                    "modified_time": stat.st_mtime,
                    "modified_time_iso": _iso_from_timestamp(stat.st_mtime),
                    "suffix": path.suffix,
                    **metadata,
                }
            )
        return artifacts

    def read_artifact(self, artifact_type: str, filename: str) -> ArtifactContentResponse:
        """Read a whitelisted output file."""

        output_dir = self.get_output_dir(artifact_type)
        output_dir.mkdir(parents=True, exist_ok=True)
        if Path(filename).name != filename:
            raise HTTPException(status_code=400, detail="Path traversal is not allowed")
        candidate = (output_dir / filename).resolve()
        allowed_root = output_dir.resolve()
        if allowed_root not in candidate.parents and candidate != allowed_root:
            raise HTTPException(status_code=400, detail="Path traversal is not allowed")
        if not candidate.exists() or not candidate.is_file():
            raise HTTPException(status_code=404, detail=f"Artifact not found: {filename}")
        text = candidate.read_text(encoding="utf-8", errors="replace")
        truncated = len(text) > self.max_chars
        visible_text = text[: self.max_chars] if truncated else text
        if candidate.suffix.lower() == ".json":
            content: dict[str, Any] | str
            try:
                content = json.loads(visible_text if not truncated else text)
            except json.JSONDecodeError:
                content = visible_text
            content_type = "application/json"
        elif candidate.suffix.lower() in {".md", ".txt", ".log"}:
            content = visible_text
            content_type = "text/markdown" if candidate.suffix.lower() == ".md" else "text/plain"
        else:
            content = visible_text
            content_type = "text/plain"
        return ArtifactContentResponse(
            artifact_type=artifact_type,
            filename=filename,
            content_type=content_type,
            content=content,
            metadata={
                "path": str(candidate),
                "size": candidate.stat().st_size,
                "size_bytes": candidate.stat().st_size,
                "truncated": truncated,
                "modified_time_iso": _iso_from_timestamp(candidate.stat().st_mtime),
                **self._file_metadata(artifact_type, candidate, candidate.stat().st_mtime),
            },
        )

    def _file_metadata(self, artifact_type: str, path: Path, modified_time: float) -> dict[str, Any]:
        """Infer artifact metadata without exposing arbitrary files."""

        role = _artifact_role(path.name)
        metadata: dict[str, Any] = {
            "artifact_type": artifact_type,
            "artifact_role": role,
            "generated_at_iso": _timestamp_from_filename(path.name) or _iso_from_timestamp(modified_time),
            "run_id": None,
        }
        if path.suffix.lower() == ".json":
            try:
                data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
                metadata["run_id"] = _extract_run_id(data)
            except (OSError, json.JSONDecodeError):
                metadata["run_id"] = None
        return metadata


def _iso_from_timestamp(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat()


def _artifact_role(filename: str) -> str:
    stem = Path(filename).stem
    known_prefixes = [
        "dispatch_report",
        "simulation_report",
        "simulation_result",
        "langgraph_trace",
        "llm_traces",
        "a2a_messages",
        "a2a_opinions",
        "rule_rag_result",
        "game_scoring_result",
        "traffic_analysis_result",
        "charging_result",
        "artifact_index",
    ]
    for prefix in known_prefixes:
        if stem.startswith(prefix):
            return prefix
    return stem.split("_")[0] if "_" in stem else stem


def _timestamp_from_filename(filename: str) -> str | None:
    stem = Path(filename).stem
    parts = stem.split("_")
    token = parts[-1] if parts else ""
    if "T" not in token:
        return None
    for fmt in ("%Y%m%dT%H%M%S%f%z", "%Y%m%dT%H%M%S%z"):
        try:
            return datetime.strptime(token, fmt).isoformat()
        except ValueError:
            continue
    return None


def _extract_run_id(data: Any) -> str | None:
    if isinstance(data, dict):
        for key in ("run_id",):
            if data.get(key):
                return str(data[key])
        summary = data.get("summary")
        if isinstance(summary, dict) and summary.get("run_id"):
            return str(summary["run_id"])
        metadata = data.get("metadata")
        if isinstance(metadata, dict) and metadata.get("run_id"):
            return str(metadata["run_id"])
    if isinstance(data, list):
        for item in data:
            run_id = _extract_run_id(item)
            if run_id:
                return run_id
    return None
