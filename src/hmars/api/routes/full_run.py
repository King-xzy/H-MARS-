"""One-click full H-MARS run route."""

from __future__ import annotations

import logging
import time
from typing import Any, Callable

from fastapi import APIRouter, Depends

from hmars.api.dependencies import get_run_store
from hmars.api.run_executor import RUN_EXECUTOR
from hmars.api.run_store import InMemoryRunStore, RunStatus
from hmars.api.routes.scheduling import _summarize_scheduling
from hmars.api.routes.simulation import _summarize_simulation
from hmars.api.schemas import FullRunRequest, FullRunResponse
from hmars.core.models import SchedulePlan
from hmars.data.repository import WarehouseRepository
from hmars.orchestration.graph_runner import HMARSLangGraphRunner
from hmars.simulation import SimulationConfig, SimulationService, save_simulation_report, save_simulation_result

router = APIRouter(prefix="/api/v1", tags=["full-run"])
LOGGER = logging.getLogger(__name__)


def _run_full(record_id: str, request: FullRunRequest, store: InMemoryRunStore) -> dict[str, Any]:
    """Run scheduling and optional simulation."""

    started = time.perf_counter()
    performance = _empty_performance_report()
    wes_reported = False
    store.mark_stage(record_id, RunStatus.RUNNING, 5, "LangGraph workflow started.")

    def workflow_event(event: str, payload: dict[str, Any] | None = None) -> None:
        nonlocal wes_reported
        details = payload or {}
        if event == "wes_done" and not wes_reported:
            wes_reported = True
            store.mark_stage(record_id, RunStatus.WES_DONE, 25, "WES task waves generated.")
        elif event == "optimization_started":
            store.mark_stage(record_id, RunStatus.OPTIMIZATION_RUNNING, 50, "OptimizationLoop is running.")
        elif event == "tool_completed":
            performance["algorithm_time"] += float(details.get("duration_seconds", 0.0) or 0.0)
            store.update_performance(record_id, _rounded_performance(performance, started))

    try:
        workflow_started = time.perf_counter()
        final_state = _build_runner(request, workflow_event).run()
        performance["llm_time"] += _llm_time(final_state)
        performance["optimization_time"] += _optimization_time(final_state)
        performance["workflow_time"] += time.perf_counter() - workflow_started
        scheduling_summary, scheduling_artifacts = _summarize_scheduling(final_state)
        simulation_summary: dict[str, Any] = {}
        simulation_artifacts: dict[str, Any] = {}
        gate = scheduling_summary.get("plan_quality_gate", {})
        rejected = isinstance(gate, dict) and gate.get("quality_level") == "rejected"
        simulation_allowed = request.run_simulation and (not rejected or request.allow_low_quality_simulation)
        if simulation_allowed:
            store.mark_stage(record_id, RunStatus.SIMULATION_RUNNING, 75, "Digital-twin simulation is running.")
            best_plan = final_state.get("best_plan")
            if not best_plan:
                raise ValueError("Scheduling completed without a best_plan.")
            warehouse_state = WarehouseRepository(request.data_dir).load_state()
            simulation_started = time.perf_counter()
            result = SimulationService(SimulationConfig(end_time=request.simulation_end_time)).run(
                warehouse_state,
                SchedulePlan(**best_plan),
            )
            performance["simulation_time"] += time.perf_counter() - simulation_started
            performance["replan_time"] += float(result.metrics.get("replan_time_seconds", 0.0) or 0.0)
            feedback_trace: dict[str, Any] = {
                "triggered": False,
                "adopted": False,
                "initial_plan_id": best_plan.get("plan_id"),
            }
            simulation_gate = getattr(result, "quality_gate", {}) or {}
            if simulation_gate.get("return_to_optimization"):
                feedback_trace["triggered"] = True
                feedback_started = time.perf_counter()
                feedback_state = _build_runner(
                    request,
                    workflow_event,
                    simulation_feedback={
                        "quality_report": getattr(result, "quality_report", {}),
                        "quality_gate": simulation_gate,
                        "source_plan_id": best_plan.get("plan_id"),
                    },
                ).run()
                performance["workflow_time"] += time.perf_counter() - feedback_started
                performance["llm_time"] += _llm_time(feedback_state)
                performance["optimization_time"] += _optimization_time(feedback_state)
                feedback_plan = feedback_state.get("best_plan")
                if feedback_plan:
                    store.mark_stage(
                        record_id,
                        RunStatus.SIMULATION_RUNNING,
                        85,
                        "Simulation-feedback candidate is being validated.",
                    )
                    feedback_simulation_started = time.perf_counter()
                    feedback_result = SimulationService(
                        SimulationConfig(end_time=request.simulation_end_time)
                    ).run(warehouse_state, SchedulePlan(**feedback_plan))
                    performance["simulation_time"] += time.perf_counter() - feedback_simulation_started
                    performance["replan_time"] += float(feedback_result.metrics.get("replan_time_seconds", 0.0) or 0.0)
                    feedback_trace.update(
                        {
                            "candidate_plan_id": feedback_plan.get("plan_id"),
                            "before_quality": getattr(result, "quality_report", {}),
                            "after_quality": getattr(feedback_result, "quality_report", {}),
                        }
                    )
                    if _simulation_quality_key(feedback_result) > _simulation_quality_key(result):
                        result = feedback_result
                        final_state = feedback_state
                        scheduling_summary, scheduling_artifacts = _summarize_scheduling(final_state)
                        feedback_trace["adopted"] = True
                        feedback_trace["accepted_reason"] = "Simulation-observed quality improved."
                    else:
                        feedback_trace["rejected_reason"] = "Simulation-observed quality did not improve."
            result_path = save_simulation_result(result)
            report_path = save_simulation_report(result.report)
            simulation_summary, simulation_artifacts = _summarize_simulation(result, result_path, report_path)
            simulation_summary["feedback_optimization"] = feedback_trace
        elif request.run_simulation and rejected:
            simulation_summary = {
                "skipped": True,
                "skipped_reason": "quality_gate_rejected",
                "message": "当前方案被质量门控拒绝；如需风险验证，请显式允许仿真低质量方案。",
            }
        artifacts = {**scheduling_artifacts, **simulation_artifacts}
        run_metadata = {
            "run_simulation": request.run_simulation,
            "simulation_allowed": simulation_allowed,
            "allow_low_quality_simulation": request.allow_low_quality_simulation,
            "agent_llm_sources": scheduling_summary.get("metadata", {}).get("agent_llm_sources", {}),
            "all_agents_using_real_api": scheduling_summary.get("metadata", {}).get("all_agents_using_real_api", False),
            "all_agents_using_mock": scheduling_summary.get("metadata", {}).get("all_agents_using_mock", False),
            "all_agents_failed_real_api": scheduling_summary.get("metadata", {}).get("all_agents_failed_real_api", False),
            "mock_fallback_agents": scheduling_summary.get("metadata", {}).get("mock_fallback_agents", []),
            "real_api_failed_agents": scheduling_summary.get("metadata", {}).get("real_api_failed_agents", []),
            "unknown_llm_agents": scheduling_summary.get("metadata", {}).get("unknown_llm_agents", []),
            "agent_llm_source": scheduling_summary.get("metadata", {}).get("agent_llm_source"),
            "agent_llm_source_summary": scheduling_summary.get("metadata", {}).get("agent_llm_source_summary"),
            "llm_last_error": scheduling_summary.get("metadata", {}).get("llm_last_error"),
            "llm_provider_requested": scheduling_summary.get("metadata", {}).get("llm_provider_requested"),
            "llm_provider_actual": scheduling_summary.get("metadata", {}).get("llm_provider_actual"),
            "llm_model": scheduling_summary.get("metadata", {}).get("llm_model"),
            "active_client_type": scheduling_summary.get("metadata", {}).get("active_client_type"),
            "mock_fallback": scheduling_summary.get("metadata", {}).get("mock_fallback"),
            "judge_decision_source": scheduling_summary.get("metadata", {}).get("judge_decision_source"),
            "report_summary_source": scheduling_summary.get("metadata", {}).get("report_summary_source"),
            "plan_quality_gate": scheduling_summary.get("plan_quality_gate"),
            "optimization_trace": scheduling_summary.get("optimization_trace"),
            "llm_optimization_advice": scheduling_summary.get("llm_optimization_advice"),
            "llm_score_adjustments": scheduling_summary.get("llm_score_adjustments"),
            "quality_level": scheduling_summary.get("quality_level"),
            "changed_by_llm_guidance": scheduling_summary.get("changed_by_llm_guidance"),
            "changed_by_agent_guidance": scheduling_summary.get("optimization_trace", {}).get(
                "changed_by_agent_guidance"
            ),
            "agent_contribution_report": scheduling_summary.get("agent_contribution_report", {}),
            "final_plan_explanation": scheduling_summary.get("final_plan_explanation"),
            "llm_execution_mode": request.llm_execution_mode,
        }
        final_performance = _rounded_performance(performance, started)
        summary = {
            "scheduling": scheduling_summary,
            "simulation": simulation_summary,
            "artifacts": artifacts,
            "metadata": run_metadata,
            "performance_report": final_performance,
        }
        store.mark_completed(record_id, result_summary=summary, artifact_paths=artifacts)
        store.update_performance(record_id, final_performance)
        store.mark_stage(record_id, RunStatus.COMPLETED, 100, "Full run completed.")
        return summary
    except Exception as exc:
        store.mark_failed(record_id, str(exc))
        store.update_performance(record_id, _rounded_performance(performance, started))
        store.mark_stage(record_id, RunStatus.FAILED, 100, f"Full run failed: {type(exc).__name__}.")
        LOGGER.exception("Full run %s failed", record_id)
        raise


@router.post("/full-run", response_model=FullRunResponse)
def full_run(
    request: FullRunRequest,
    store: InMemoryRunStore = Depends(get_run_store),
) -> FullRunResponse:
    """Create a full run and return immediately while it executes in the background."""

    record = store.create_run(
        "full_run",
        metadata={**request.model_dump(mode="json"), "execution_architecture": "background_executor"},
        initial_status=RunStatus.CREATED.value,
    )
    RUN_EXECUTOR.submit(record.run_id, _run_full, record.run_id, request, store)
    return FullRunResponse(
        run_id=record.run_id,
        status=RunStatus.CREATED.value,
        metadata={"poll_url": f"/api/v1/runs/{record.run_id}", "llm_execution_mode": request.llm_execution_mode},
    )


def _build_runner(
    request: FullRunRequest,
    lifecycle_callback: Callable[[str, dict[str, Any] | None], None],
    simulation_feedback: dict[str, Any] | None = None,
) -> HMARSLangGraphRunner:
    """Construct the workflow runner while tolerating older test doubles."""

    kwargs = {
        "data_dir": request.data_dir,
        "user_goal": request.user_goal,
        "use_real_llm_if_available": request.use_real_llm_if_available,
        "simulation_feedback": simulation_feedback,
        "llm_execution_mode": request.llm_execution_mode,
        "llm_timeout_seconds": request.llm_timeout_seconds,
        "llm_max_retry": request.llm_max_retry,
        "llm_fallback": request.llm_fallback,
        "lifecycle_callback": lifecycle_callback,
    }
    try:
        return HMARSLangGraphRunner(**kwargs)
    except TypeError as exc:
        if "unexpected keyword" not in str(exc):
            raise
        legacy = {
            "data_dir": request.data_dir,
            "user_goal": request.user_goal,
            "use_real_llm_if_available": request.use_real_llm_if_available,
        }
        if simulation_feedback:
            legacy["simulation_feedback"] = simulation_feedback
        return HMARSLangGraphRunner(**legacy)


def _empty_performance_report() -> dict[str, float]:
    return {
        "total_time": 0.0,
        "llm_time": 0.0,
        "algorithm_time": 0.0,
        "simulation_time": 0.0,
        "optimization_time": 0.0,
        "replan_time": 0.0,
        "workflow_time": 0.0,
    }


def _rounded_performance(performance: dict[str, float], started: float) -> dict[str, float]:
    report = {key: round(float(value), 4) for key, value in performance.items()}
    report["total_time"] = round(time.perf_counter() - started, 4)
    return report


def _llm_time(state: dict[str, Any]) -> float:
    return sum(float(item.get("duration_ms", 0.0) or 0.0) for item in state.get("llm_traces", [])) / 1000.0


def _optimization_time(state: dict[str, Any]) -> float:
    metadata = state.get("metadata", {}) if isinstance(state.get("metadata"), dict) else {}
    performance = metadata.get("performance", {}) if isinstance(metadata.get("performance"), dict) else {}
    return float(performance.get("optimization_time", 0.0) or 0.0)


def _simulation_quality_key(result: Any) -> tuple[float, ...]:
    """Compare observed execution quality without trusting planning score alone."""

    report = getattr(result, "quality_report", {}) or {}
    gate = getattr(result, "quality_gate", {}) or {}
    return (
        float(bool(gate.get("accepted", False))),
        float(report.get("actual_completion", 0.0)),
        -float(report.get("collision_count", 0)),
        -float(report.get("energy_failure", 0)),
        float(report.get("replan_success", 0.0)),
        -float(report.get("deadline_delay", 0.0)),
    )
