"""Build a safe index of H-MARS output artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hmars.core.output_paths import resolve_output_path
from hmars.utils.time_utils import utc_now_str


class ArtifactIndexer:
    """Index whitelisted artifact directories under outputs."""

    ARTIFACT_DIRS = {
        "schedules": "schedules",
        "reports": "reports",
        "traces": "agent_traces",
        "logs": "logs",
        "metrics": "metrics",
    }

    def __init__(self, outputs_dir: str = "outputs"):
        """Create indexer rooted at outputs."""

        self.outputs_dir = resolve_output_path(outputs_dir)

    def build_index(self) -> dict[str, Any]:
        """Build a JSON-serializable artifact index."""

        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        artifacts_by_type: dict[str, list[dict[str, Any]]] = {}
        artifact_counts: dict[str, int] = {}
        latest_artifacts: dict[str, dict[str, Any] | None] = {}
        total_size = 0
        for artifact_type, dirname in self.ARTIFACT_DIRS.items():
            directory = self._safe_dir(dirname)
            directory.mkdir(parents=True, exist_ok=True)
            files = [path for path in directory.iterdir() if path.is_file()]
            files.sort(key=lambda path: path.stat().st_mtime, reverse=True)
            rows = [self._file_row(path) for path in files]
            artifacts_by_type[artifact_type] = rows
            artifact_counts[artifact_type] = len(rows)
            latest_artifacts[artifact_type] = rows[0] if rows else None
            total_size += sum(int(row["size"]) for row in rows)
        return {
            "generated_at": utc_now_str(),
            "artifact_counts": artifact_counts,
            "latest_artifacts": latest_artifacts,
            "artifacts_by_type": artifacts_by_type,
            "total_size": total_size,
        }

    def save_index(self, output_path: str = "outputs/metrics/artifact_index.json") -> str:
        """Save artifact index to JSON."""

        path = resolve_output_path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        index = self.build_index()
        path.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
        return str(path)

    def find_latest(self, artifact_type: str, pattern: str | None = None) -> dict[str, Any] | None:
        """Find the latest artifact for a type and optional filename pattern."""

        if artifact_type not in self.ARTIFACT_DIRS:
            return None
        rows = self.build_index()["artifacts_by_type"].get(artifact_type, [])
        if pattern:
            rows = [row for row in rows if pattern in row["filename"]]
        return rows[0] if rows else None

    def _safe_dir(self, dirname: str) -> Path:
        root = self.outputs_dir.resolve()
        directory = (self.outputs_dir / dirname).resolve()
        if root not in directory.parents and directory != root:
            raise ValueError("Artifact directory must stay under outputs")
        return directory

    def _file_row(self, path: Path) -> dict[str, Any]:
        stat = path.stat()
        return {
            "filename": path.name,
            "relative_path": str(path.resolve().relative_to(self.outputs_dir.resolve())),
            "size": stat.st_size,
            "modified_time": stat.st_mtime,
            "suffix": path.suffix,
        }
