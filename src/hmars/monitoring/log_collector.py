"""Safe log collection helpers for H-MARS outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any


class LogCollector:
    """List and summarize logs under outputs/logs."""

    def __init__(self, log_dir: str = "outputs/logs"):
        """Create a log collector."""

        self.log_dir = Path(log_dir)

    def list_logs(self, limit: int = 20) -> list[dict[str, Any]]:
        """List recent log files."""

        self.log_dir.mkdir(parents=True, exist_ok=True)
        files = [path for path in self.log_dir.iterdir() if path.is_file()]
        files.sort(key=lambda path: path.stat().st_mtime, reverse=True)
        return [
            {
                "filename": path.name,
                "path": str(path),
                "size": path.stat().st_size,
                "modified_time": path.stat().st_mtime,
            }
            for path in files[:limit]
        ]

    def read_log_tail(self, filename: str, lines: int = 100) -> dict[str, Any]:
        """Read the last N lines from one log file."""

        path = self._safe_path(filename)
        if not path.exists() or not path.is_file():
            return {"filename": filename, "lines": [], "line_count": 0, "error": "log file not found"}
        content = path.read_text(encoding="utf-8", errors="replace").splitlines()
        tail = content[-max(lines, 0) :]
        return {"filename": filename, "lines": tail, "line_count": len(tail), "error": None}

    def summarize_logs(self) -> dict[str, Any]:
        """Summarize logs and count warning/error lines."""

        logs = self.list_logs(limit=1000)
        warning_count = 0
        error_count = 0
        total_size = 0
        for item in logs:
            path = self.log_dir / item["filename"]
            total_size += int(item["size"])
            text = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
            warning_count += text.lower().count("warning")
            error_count += text.lower().count("error")
        return {
            "log_count": len(logs),
            "latest_log": logs[0]["filename"] if logs else None,
            "total_size": total_size,
            "warning_count": warning_count,
            "error_count": error_count,
        }

    def _safe_path(self, filename: str) -> Path:
        """Resolve a log file and reject path traversal."""

        if Path(filename).name != filename:
            raise ValueError("Path traversal is not allowed")
        root = self.log_dir.resolve()
        candidate = (self.log_dir / filename).resolve()
        if root not in candidate.parents and candidate != root:
            raise ValueError("Path traversal is not allowed")
        return candidate
