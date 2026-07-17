"""Process-local executor for non-blocking API workflow runs."""

from __future__ import annotations

import os
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Lock
from typing import Any, Callable


class RunExecutor:
    """Submit long H-MARS workflows without tying them to an HTTP response."""

    def __init__(self, max_workers: int | None = None):
        workers = max_workers or int(os.getenv("HMARS_RUN_WORKERS", "2"))
        self._executor = ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="hmars-run")
        self._futures: dict[str, Future[Any]] = {}
        self._lock = Lock()

    def submit(self, run_id: str, function: Callable[..., Any], *args: Any, **kwargs: Any) -> Future[Any]:
        """Submit one run and retain its future for process-local inspection."""

        future = self._executor.submit(function, *args, **kwargs)
        with self._lock:
            self._futures[run_id] = future
        future.add_done_callback(lambda _future: self._discard(run_id))
        return future

    def _discard(self, run_id: str) -> None:
        with self._lock:
            self._futures.pop(run_id, None)


RUN_EXECUTOR = RunExecutor()
