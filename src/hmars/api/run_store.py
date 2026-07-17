"""In-memory run tracking for the H-MARS API."""

from __future__ import annotations

import threading
import uuid
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from hmars.utils.time_utils import utc_now_str


class RunStatus(str, Enum):
    """Lifecycle states exposed by asynchronous full runs."""

    CREATED = "CREATED"
    RUNNING = "RUNNING"
    WES_DONE = "WES_DONE"
    OPTIMIZATION_RUNNING = "OPTIMIZATION_RUNNING"
    SIMULATION_RUNNING = "SIMULATION_RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class RunRecord(BaseModel):
    """One API-triggered workflow or simulation run."""

    run_id: str
    run_type: str
    status: str
    started_at: str
    finished_at: str | None = None
    error: str | None = None
    result_summary: dict[str, Any] = Field(default_factory=dict)
    artifact_paths: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    progress_percent: int = 0
    stage_message: str = ""
    status_history: list[dict[str, Any]] = Field(default_factory=list)
    performance_report: dict[str, float] = Field(default_factory=dict)


class InMemoryRunStore:
    """Thread-safe in-memory run store for local API usage."""

    def __init__(self):
        """Create an empty run store."""

        self._records: dict[str, RunRecord] = {}
        self._lock = threading.Lock()

    def create_run(
        self,
        run_type: str,
        metadata: dict[str, Any] | None = None,
        initial_status: str = "pending",
    ) -> RunRecord:
        """Create a pending run record."""

        record = RunRecord(
            run_id=str(uuid.uuid4()),
            run_type=run_type,
            status=initial_status,
            started_at=utc_now_str(),
            metadata=metadata or {},
            status_history=[{"status": initial_status, "timestamp": utc_now_str(), "message": "Run created."}],
        )
        with self._lock:
            self._records[record.run_id] = record
        return record

    def mark_running(self, run_id: str) -> None:
        """Mark a run as running."""

        with self._lock:
            record = self._records[run_id]
            record.status = "running"

    def mark_stage(
        self,
        run_id: str,
        status: RunStatus | str,
        progress_percent: int,
        message: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Atomically publish a full-run stage for dashboard polling."""

        value = status.value if isinstance(status, RunStatus) else str(status)
        with self._lock:
            record = self._records[run_id]
            record.status = value
            record.progress_percent = max(record.progress_percent, max(0, min(int(progress_percent), 100)))
            record.stage_message = message
            if metadata:
                record.metadata.update(metadata)
            record.status_history.append(
                {
                    "status": value,
                    "timestamp": utc_now_str(),
                    "progress_percent": record.progress_percent,
                    "message": message,
                }
            )

    def update_performance(self, run_id: str, report: dict[str, float]) -> None:
        """Publish a partial or final performance report."""

        with self._lock:
            self._records[run_id].performance_report = dict(report)

    def mark_completed(
        self,
        run_id: str,
        result_summary: dict[str, Any] | None = None,
        artifact_paths: dict[str, Any] | None = None,
    ) -> None:
        """Mark a run as completed."""

        with self._lock:
            record = self._records[run_id]
            record.status = "completed"
            record.finished_at = utc_now_str()
            record.result_summary = result_summary or {}
            record.artifact_paths = artifact_paths or {}

    def mark_failed(self, run_id: str, error: str) -> None:
        """Mark a run as failed."""

        with self._lock:
            record = self._records[run_id]
            record.status = "failed"
            record.finished_at = utc_now_str()
            record.error = error

    def get(self, run_id: str) -> RunRecord | None:
        """Return one run record."""

        with self._lock:
            return self._records.get(run_id)

    def list_runs(self, limit: int = 20) -> list[RunRecord]:
        """Return recent runs in newest-first order."""

        with self._lock:
            records = list(self._records.values())
        records.sort(key=lambda item: item.started_at, reverse=True)
        return records[:limit]
