"""Run a lightweight full demo preparation flow."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hmars.monitoring import ArtifactIndexer, FinalValidator, HealthCheckService
from hmars.orchestration.workflow import run_data_loading_workflow


def main() -> None:
    """Run health check, CLI workflow, artifact index, and final validation."""

    print("Running H-MARS health checks...")
    health = HealthCheckService().run_all_checks()
    print(json.dumps({"overall_status": health["overall_status"], "summary": health["summary"]}, ensure_ascii=False, indent=2))
    print("Running CLI workflow...")
    run_data_loading_workflow()
    print("Building artifact index...")
    index_path = ArtifactIndexer().save_index()
    print(f"Artifact index: {index_path}")
    print("Running final validation...")
    validation = FinalValidator().run_validation(run_workflow=False)
    print(json.dumps({"overall_status": validation["overall_status"], "saved_path": validation["saved_path"]}, ensure_ascii=False, indent=2))
    print("To start API: uvicorn hmars.api.app:app --reload")
    print("To start dashboard: streamlit run src/hmars/dashboard/app.py")


if __name__ == "__main__":
    main()
