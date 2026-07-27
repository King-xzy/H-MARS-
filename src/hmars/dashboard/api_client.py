"""HTTP client for the H-MARS FastAPI backend."""

from __future__ import annotations

from typing import Any
from urllib.parse import urljoin

import requests


class HmarsApiClient:
    """Small requests-based client used by the Streamlit dashboard."""

    def __init__(self, base_url: str = "http://127.0.0.1:8000", timeout: int = 120):
        """Create API client."""

        self.base_url = base_url.rstrip("/") + "/"
        self.timeout = timeout

    def health(self) -> dict[str, Any]:
        """Call GET /health."""

        return self._get("health")

    def status(self) -> dict[str, Any]:
        """Call GET /api/v1/status."""

        return self._get("api/v1/status")

    def llm_status(self) -> dict[str, Any]:
        """Call GET /api/v1/llm/status."""

        return self._get("api/v1/llm/status")

    def llm_smoke_test(self) -> dict[str, Any]:
        """Call GET /api/v1/llm/smoke-test."""

        return self._get("api/v1/llm/smoke-test")

    def warehouse_summary(self, data_dir: str = "data/sample") -> dict[str, Any]:
        """Call GET /api/v1/warehouse/summary."""

        return self._get("api/v1/warehouse/summary", params={"data_dir": data_dir})

    def list_tools(self) -> dict[str, Any]:
        """Call GET /api/v1/tools."""

        return self._get("api/v1/tools")

    def run_scheduling(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Call POST /api/v1/scheduling/run."""

        return self._post("api/v1/scheduling/run", payload)

    def run_simulation(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Call POST /api/v1/simulation/run."""

        return self._post("api/v1/simulation/run", payload)

    def run_full(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Call POST /api/v1/full-run."""

        return self._post("api/v1/full-run", payload)

    def list_runs(self, limit: int = 20) -> dict[str, Any]:
        """Call GET /api/v1/runs."""

        return self._get("api/v1/runs", params={"limit": limit})

    def get_run(self, run_id: str) -> dict[str, Any]:
        """Call GET /api/v1/runs/{run_id}."""

        return self._get(f"api/v1/runs/{run_id}")

    def list_persisted_runs(self, limit: int = 100) -> dict[str, Any]:
        """List manifest-backed historical runs."""

        return self._get("api/v1/runs/persisted", params={"limit": limit})

    def get_run_manifest(self, run_id: str) -> dict[str, Any]:
        """Read exactly one run manifest."""

        return self._get(f"api/v1/runs/{run_id}/manifest")

    def get_run_artifact(self, run_id: str, artifact_path: str) -> dict[str, Any]:
        """Read one artifact registered by the selected run manifest."""

        return self._get(f"api/v1/runs/{run_id}/artifacts/{artifact_path}")

    def list_artifacts(self, artifact_type: str, limit: int = 20) -> dict[str, Any]:
        """Call GET /api/v1/artifacts/{artifact_type}."""

        return self._get(f"api/v1/artifacts/{artifact_type}", params={"limit": limit})

    def get_artifact(self, artifact_type: str, filename: str) -> dict[str, Any]:
        """Call GET /api/v1/artifacts/{artifact_type}/{filename}."""

        return self._get(f"api/v1/artifacts/{artifact_type}/{filename}")

    def _url(self, path: str) -> str:
        """Build an absolute URL for a backend path."""

        return urljoin(self.base_url, path.lstrip("/"))

    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Run a GET request and normalize the response."""

        try:
            response = requests.get(self._url(path), params=params, timeout=self.timeout)
            return self._normalize_response(response)
        except requests.RequestException as exc:
            return {"success": False, "data": None, "error": f"Backend request failed: {exc}"}

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Run a POST request and normalize the response."""

        try:
            response = requests.post(self._url(path), json=payload, timeout=self.timeout)
            return self._normalize_response(response)
        except requests.RequestException as exc:
            return {"success": False, "data": None, "error": f"Backend request failed: {exc}"}

    @staticmethod
    def _normalize_response(response: requests.Response) -> dict[str, Any]:
        """Convert requests response to a stable dashboard dictionary."""

        try:
            data = response.json()
        except ValueError:
            data = {"text": response.text}
        if response.ok:
            return {"success": True, "data": data, "error": None}
        detail = data.get("detail") if isinstance(data, dict) else None
        error = data.get("error") if isinstance(data, dict) else None
        return {"success": False, "data": data if isinstance(data, dict) else None, "error": detail or error or response.text}
