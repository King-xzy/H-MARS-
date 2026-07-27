"""System health checks for H-MARS."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from hmars.core.output_paths import resolve_output_path


class HealthCheckService:
    """Run lightweight project and dependency health checks."""

    def __init__(self):
        """Create health check service."""

        self.required_output_dirs = [
            resolve_output_path("outputs/schedules"),
            resolve_output_path("outputs/reports"),
            resolve_output_path("outputs/agent_traces"),
            resolve_output_path("outputs/logs"),
            resolve_output_path("outputs/metrics"),
        ]

    def check_directories(self) -> dict[str, Any]:
        """Check required directories."""

        paths = [Path("data/sample"), Path("configs"), *self.required_output_dirs]
        missing = [str(path) for path in paths if not path.exists()]
        return self._check("directories", not missing, f"missing: {missing}" if missing else "all required directories exist")

    def check_sample_data(self) -> dict[str, Any]:
        """Check sample data and rules file."""

        required = [Path("data/sample"), Path("data/sample/rules.md")]
        missing = [str(path) for path in required if not path.exists()]
        return self._check("sample_data", not missing, f"missing: {missing}" if missing else "sample data is available")

    def check_required_modules(self) -> dict[str, Any]:
        """Check H-MARS core module imports."""

        modules = ["hmars.api.app", "hmars.dashboard.app", "hmars.orchestration.graph_runner"]
        failures = []
        for module_name in modules:
            try:
                importlib.import_module(module_name)
            except Exception as exc:
                failures.append(f"{module_name}: {exc}")
        return self._check("required_modules", not failures, "; ".join(failures) if failures else "required modules import")

    def check_fastapi_import(self) -> dict[str, Any]:
        """Check FastAPI import."""

        return self._check_import("fastapi")

    def check_streamlit_import(self) -> dict[str, Any]:
        """Check Streamlit import."""

        return self._check_import("streamlit")

    def check_langgraph_import(self) -> dict[str, Any]:
        """Check LangGraph import."""

        return self._check_import("langgraph")

    def run_all_checks(self) -> dict[str, Any]:
        """Run all checks and summarize health."""

        checks = [
            self.check_directories(),
            self.check_sample_data(),
            self.check_required_modules(),
            self.check_fastapi_import(),
            self.check_streamlit_import(),
            self.check_langgraph_import(),
        ]
        error_count = sum(1 for check in checks if check["status"] == "failed")
        warning_count = sum(1 for check in checks if check["status"] == "warning")
        overall_status = "failed" if error_count else "warning" if warning_count else "ok"
        return {
            "overall_status": overall_status,
            "checks": checks,
            "warning_count": warning_count,
            "error_count": error_count,
            "summary": f"{len(checks) - error_count} checks passed, {error_count} failed",
        }

    def _check_import(self, module_name: str) -> dict[str, Any]:
        try:
            importlib.import_module(module_name)
            return self._check(f"import:{module_name}", True, "import ok")
        except Exception as exc:
            return self._check(f"import:{module_name}", False, str(exc))

    @staticmethod
    def _check(name: str, ok: bool, message: str) -> dict[str, Any]:
        return {"name": name, "status": "ok" if ok else "failed", "message": message}
