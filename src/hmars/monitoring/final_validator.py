"""Final project validation utilities."""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from hmars.core.output_paths import resolve_output_path
from hmars.utils.time_utils import utc_now_str


class FinalValidator:
    """Run final non-destructive project validation checks."""

    def __init__(self):
        """Create final validator."""

        self.output_dir = resolve_output_path("outputs/metrics")

    def validate_project_structure(self) -> dict[str, Any]:
        """Validate key directories and docs."""

        required = ["src/hmars", "tests", "configs", "data/sample", "README.md", "docs/final_system_summary.md"]
        checks = [{"name": path, "ok": Path(path).exists()} for path in required]
        return {"name": "project_structure", "checks": checks, "ok": all(item["ok"] for item in checks)}

    def validate_core_modules(self) -> dict[str, Any]:
        """Validate core module imports."""

        modules = [
            "hmars.mcp_tools.tool_registry",
            "hmars.a2a",
            "hmars.rag",
            "hmars.llm",
            "hmars.orchestration.graph_runner",
            "hmars.simulation",
            "hmars.api.app",
            "hmars.dashboard.app",
        ]
        checks = []
        for module in modules:
            try:
                importlib.import_module(module)
                checks.append({"name": module, "ok": True, "error": None})
            except Exception as exc:
                checks.append({"name": module, "ok": False, "error": str(exc)})
        return {"name": "core_modules", "checks": checks, "ok": all(item["ok"] for item in checks)}

    def validate_cli_workflow(self, run_workflow: bool = False) -> dict[str, Any]:
        """Optionally run CLI workflow."""

        if not run_workflow:
            return {"name": "cli_workflow", "ok": True, "skipped": True, "message": "workflow execution skipped"}
        result = subprocess.run([sys.executable, "-m", "hmars.orchestration.workflow"], capture_output=True, text=True, timeout=120)
        return {
            "name": "cli_workflow",
            "ok": result.returncode == 0,
            "skipped": False,
            "stdout_tail": result.stdout[-1000:],
            "stderr_tail": result.stderr[-1000:],
        }

    def validate_api_app(self) -> dict[str, Any]:
        """Validate FastAPI app import."""

        return self._validate_import("api_app", "hmars.api.app")

    def validate_dashboard_import(self) -> dict[str, Any]:
        """Validate dashboard import."""

        return self._validate_import("dashboard_app", "hmars.dashboard.app")

    def validate_tests_summary(self) -> dict[str, Any]:
        """Return lightweight tests presence summary."""

        tests = list(Path("tests").glob("test_*.py")) if Path("tests").exists() else []
        return {"name": "tests_summary", "ok": bool(tests), "test_file_count": len(tests)}

    def run_validation(self, run_workflow: bool = False) -> dict[str, Any]:
        """Run final validation and save JSON result."""

        checks = [
            self.validate_project_structure(),
            self.validate_core_modules(),
            self.validate_cli_workflow(run_workflow=run_workflow),
            self.validate_api_app(),
            self.validate_dashboard_import(),
            self.validate_tests_summary(),
        ]
        failed_count = sum(1 for check in checks if not check.get("ok"))
        warning_count = sum(1 for check in checks if check.get("skipped"))
        passed_count = len(checks) - failed_count
        result = {
            "overall_status": "failed" if failed_count else "warning" if warning_count else "ok",
            "passed_count": passed_count,
            "warning_count": warning_count,
            "failed_count": failed_count,
            "checks": checks,
            "recommendations": self._recommendations(failed_count, warning_count),
            "generated_at": utc_now_str(),
            "saved_path": None,
        }
        result["saved_path"] = self._save(result)
        return result

    def _validate_import(self, name: str, module: str) -> dict[str, Any]:
        try:
            importlib.import_module(module)
            return {"name": name, "ok": True, "module": module}
        except Exception as exc:
            return {"name": name, "ok": False, "module": module, "error": str(exc)}

    def _save(self, result: dict[str, Any]) -> str:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = utc_now_str().replace(":", "").replace("-", "").replace(".", "")
        path = self.output_dir / f"final_validation_{timestamp}.json"
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return str(path)

    @staticmethod
    def _recommendations(failed_count: int, warning_count: int) -> list[str]:
        recommendations = []
        if failed_count:
            recommendations.append("Fix failed checks before final demonstration.")
        if warning_count:
            recommendations.append("Run full workflow validation before submission if time permits.")
        if not recommendations:
            recommendations.append("Project is ready for demo-level validation.")
        return recommendations
