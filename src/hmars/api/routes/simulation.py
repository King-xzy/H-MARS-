"""Simulation run routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException

from hmars.api.dependencies import get_run_store
from hmars.api.run_store import InMemoryRunStore
from hmars.api.schemas import SimulationRunRequest, SimulationRunResponse
from hmars.core.models import SchedulePlan
from hmars.data.repository import WarehouseRepository
from hmars.orchestration.graph_runner import HMARSLangGraphRunner
from hmars.core.run_evidence import plan_version_for
from hmars.simulation import SimulationConfig, SimulationService, save_simulation_report, save_simulation_result

router = APIRouter(prefix="/api/v1/simulation", tags=["simulation"])


def _get_plan_for_simulation(request: SimulationRunRequest) -> SchedulePlan:
    """Resolve a simulation plan from request data or a fresh scheduling run."""

    if request.plan:
        return SchedulePlan(**request.plan)
    if request.use_latest_best_plan:
        final_state = HMARSLangGraphRunner(data_dir=request.data_dir).run()
        best_plan = final_state.get("best_plan")
        if best_plan:
            return SchedulePlan(**best_plan)
    raise ValueError("No plan provided and no latest best plan could be generated.")


def _summarize_simulation(result, result_path: str, report_path: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Create API-safe simulation summary and artifact paths."""

    metrics = result.metrics
    quality_report = getattr(result, "quality_report", {}) or {}
    quality_gate = getattr(result, "quality_gate", {}) or {}
    runtime_conflicts = getattr(result, "runtime_conflict_report", {}) or {}
    task_metrics = getattr(result, "task_metrics", {}) or metrics.get("task_metrics", {})
    deadline_metrics = getattr(result, "deadline_metrics", {}) or metrics.get("deadline_metrics", {})
    energy_metrics = getattr(result, "energy_metrics", {}) or metrics.get("energy_metrics", {})
    summary = {
        "run_id": getattr(result, "run_id", None),
        "simulation_id": result.simulation_id,
        "completed_task_count": int(metrics.get("completed_task_count", 0)),
        "failed_task_count": int(metrics.get("failed_task_count", 0)),
        "completion_rate": float(metrics.get("completion_rate", 0.0)),
        "total_replan_count": int(metrics.get("total_replan_count", 0)),
        "result_path": result_path,
        "report_path": report_path,
        "quality_report": quality_report,
        "quality_gate": quality_gate,
        "runtime_conflict_report": runtime_conflicts,
        "task_metrics": task_metrics,
        "deadline_metrics": deadline_metrics,
        "energy_metrics": energy_metrics,
        "data_source": "simulation",
        "metadata": {
            "initial_plan_id": result.initial_plan_id,
            "final_plan_id": result.final_plan_id,
            "event_count": metrics.get("event_count", len(result.injected_events)),
            "effective_end_time": metrics.get("effective_end_time"),
            "requested_end_time": metrics.get("requested_end_time"),
            "early_stop_reason": metrics.get("early_stop_reason"),
            "replan_time_seconds": metrics.get("replan_time_seconds", 0.0),
        },
    }
    artifacts = {"simulation_result_path": result_path, "simulation_report_path": report_path}
    return summary, artifacts


def _run_simulation(record_id: str, request: SimulationRunRequest, store: InMemoryRunStore) -> dict[str, Any]:
    """Execute simulation and update run store."""

    store.mark_running(record_id)
    try:
        warehouse_state = WarehouseRepository(request.data_dir).load_state()
        plan = _get_plan_for_simulation(request)
        config = SimulationConfig(
            end_time=request.end_time,
            enable_event_injection=request.enable_event_injection,
            enable_replanning=request.enable_replanning,
        )
        result = SimulationService(config).run(warehouse_state, plan)
        result.run_id = record_id
        result.plan_version = plan_version_for(result.final_plan_id)
        result_path = save_simulation_result(result)
        report_path = save_simulation_report(result.report)
        summary, artifacts = _summarize_simulation(result, result_path, report_path)
        store.mark_completed(record_id, result_summary=summary, artifact_paths=artifacts)
        return summary
    except Exception as exc:
        store.mark_failed(record_id, str(exc))
        raise


@router.post("/run", response_model=SimulationRunResponse)
def run_simulation(
    request: SimulationRunRequest,
    background_tasks: BackgroundTasks,
    store: InMemoryRunStore = Depends(get_run_store),
) -> SimulationRunResponse:
    """Run simulation for a provided or freshly generated plan."""

    record = store.create_run("simulation", metadata=request.model_dump(mode="json"))
    if request.run_async:
        background_tasks.add_task(_run_simulation, record.run_id, request, store)
        return SimulationRunResponse(run_id=record.run_id, status="pending")
    try:
        summary = _run_simulation(record.run_id, request, store)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Simulation run failed: {exc}") from exc
    return SimulationRunResponse(**{**summary, "run_id": record.run_id, "status": "completed"})
