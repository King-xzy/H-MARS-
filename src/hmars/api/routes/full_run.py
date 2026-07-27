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
from hmars.core.run_evidence import (
    FinalAcceptanceResolver,
    RunEvidenceManifest,
    RunEvidenceStore,
    build_final_report,
    plan_version_for,
)
from hmars.data.repository import WarehouseRepository
from hmars.llm import load_llm_runtime_config
from hmars.orchestration.graph_runner import HMARSLangGraphRunner
from hmars.simulation import SimulationConfig, SimulationService, save_simulation_report, save_simulation_result

router = APIRouter(prefix="/api/v1", tags=["full-run"])
LOGGER = logging.getLogger(__name__)


def _run_full(record_id: str, request: FullRunRequest, store: InMemoryRunStore) -> dict[str, Any]:
    """Run scheduling and optional simulation."""

    started = time.perf_counter()
    performance = _empty_performance_report()
    wes_reported = False
    evidence_store: RunEvidenceStore | None = None
    try:
        evidence_store = RunEvidenceStore(record_id)
        runtime_config = load_llm_runtime_config()
        evidence_store.initialize(
            data_dir=request.data_dir,
            config=request.model_dump(mode="json"),
            execution_mode=request.llm_execution_mode,
            model=runtime_config.env_model,
        )
        evidence_store.update_manifest(status="running")
        store.mark_stage(record_id, RunStatus.RUNNING, 5, "LangGraph workflow started.")
    except Exception as exc:
        _mark_full_run_failed(
            record_id=record_id,
            store=store,
            evidence_store=evidence_store,
            performance=performance,
            started=started,
            error=exc,
        )
        LOGGER.exception("Full run %s failed during evidence initialization", record_id)
        raise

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
        final_state = _build_runner(request, workflow_event, run_id=record_id).run()
        performance["llm_time"] += _llm_time(final_state)
        performance["optimization_time"] += _optimization_time(final_state)
        performance["workflow_time"] += time.perf_counter() - workflow_started
        scheduling_summary, scheduling_artifacts = _summarize_scheduling(final_state)
        primary_judge_decision = dict(
            scheduling_summary.get("judge_decision", {})
            if isinstance(scheduling_summary.get("judge_decision"), dict)
            else {}
        )
        primary_a2a_debate = dict(
            scheduling_summary.get("a2a_debate", {})
            if isinstance(scheduling_summary.get("a2a_debate"), dict)
            else {}
        )
        scheduling_summary["primary_judge_decision"] = primary_judge_decision
        scheduling_summary["primary_a2a_debate"] = primary_a2a_debate
        _persist_scheduling_evidence(
            evidence_store,
            final_state,
            scheduling_summary,
            phase="primary",
        )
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
                    run_id=record_id,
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
                        scheduling_summary["primary_judge_decision"] = (
                            primary_judge_decision
                        )
                        scheduling_summary["primary_a2a_debate"] = (
                            primary_a2a_debate
                        )
                        _persist_scheduling_evidence(
                            evidence_store,
                            final_state,
                            scheduling_summary,
                            phase="simulation_feedback",
                        )
                        feedback_trace["adopted"] = True
                        feedback_trace["accepted_reason"] = "Simulation-observed quality improved."
                    else:
                        feedback_trace["rejected_reason"] = "Simulation-observed quality did not improve."
            result.run_id = record_id
            result.plan_version = plan_version_for(result.final_plan_id)
            result_path = save_simulation_result(result)
            report_path = save_simulation_report(result.report)
            simulation_summary, simulation_artifacts = _summarize_simulation(result, result_path, report_path)
            simulation_summary["feedback_optimization"] = feedback_trace
            final_state["final_executed_plan_id"] = result.final_plan_id
        elif request.run_simulation and rejected:
            simulation_summary = {
                "skipped": True,
                "skipped_reason": "quality_gate_rejected",
                "message": "当前方案被质量门控拒绝；如需风险验证，请显式允许仿真低质量方案。",
            }
        final_acceptance, final_report_path, run_scoped_artifacts = _finalize_run_evidence(
            evidence_store=evidence_store,
            final_state=final_state,
            scheduling_summary=scheduling_summary,
            simulation_result=result if simulation_allowed else None,
            simulation_summary=simulation_summary,
        )
        evidence_store.update_manifest(status="completed")
        manifest = evidence_store.load_manifest()
        scheduling_summary["final_executed_plan_id"] = manifest.simulation_final_plan_id
        scheduling_summary["final_executed_plan_version"] = plan_version_for(
            manifest.simulation_final_plan_id
        )
        scheduling_summary["planning_quality"] = {
            "source": "planning",
            "plan_id": manifest.adopted_optimized_plan_id,
            **(scheduling_summary.get("plan_quality_gate") or {}),
        }
        if simulation_allowed:
            simulation_summary["execution_quality"] = final_acceptance.get(
                "execution_quality_detail", {}
            )
            simulation_summary["final_plan_id"] = manifest.simulation_final_plan_id
        artifacts = {
            **scheduling_artifacts,
            **simulation_artifacts,
            **run_scoped_artifacts,
            "run_manifest_path": str(evidence_store.manifest_path),
            "final_report_path": final_report_path,
        }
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
            "run_id": record_id,
            "run_manifest_path": str(evidence_store.manifest_path),
            "planning_quality": scheduling_summary.get("planning_quality"),
            "execution_quality": simulation_summary.get("execution_quality"),
            "final_acceptance": final_acceptance,
        }
        final_performance = _rounded_performance(performance, started)
        summary = {
            "scheduling": scheduling_summary,
            "simulation": simulation_summary,
            "artifacts": artifacts,
            "metadata": run_metadata,
            "performance_report": final_performance,
            "run_manifest": manifest.model_dump(mode="json"),
            "final_acceptance": final_acceptance,
        }
        store.mark_completed(record_id, result_summary=summary, artifact_paths=artifacts)
        store.update_performance(record_id, final_performance)
        store.mark_stage(record_id, RunStatus.COMPLETED, 100, "Full run completed.")
        return summary
    except Exception as exc:
        _mark_full_run_failed(
            record_id=record_id,
            store=store,
            evidence_store=evidence_store,
            performance=performance,
            started=started,
            error=exc,
        )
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
    run_id: str | None = None,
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
        "run_id": run_id,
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


def _persist_scheduling_evidence(
    evidence_store: RunEvidenceStore,
    final_state: dict[str, Any],
    scheduling_summary: dict[str, Any],
    *,
    phase: str,
) -> RunEvidenceManifest:
    """Persist one workflow phase without losing the run's primary evidence."""

    manifest = evidence_store.load_manifest()
    best_plan = final_state.get("best_plan") if isinstance(final_state.get("best_plan"), dict) else {}
    initial_plan = (
        final_state.get("algorithmic_best_plan")
        if isinstance(final_state.get("algorithmic_best_plan"), dict)
        else final_state.get("initial_best_plan")
        if isinstance(final_state.get("initial_best_plan"), dict)
        else {}
    )
    initial_candidates = [
        item
        for item in final_state.get("initial_candidate_plans", [])
        if isinstance(item, dict) and item.get("plan_id")
    ]
    initial_ids = [
        str(item)
        for item in (
            final_state.get("initial_candidate_plan_ids")
            or [candidate.get("plan_id") for candidate in initial_candidates]
        )
        if item
    ]
    judge_id = (
        final_state.get("judge_selected_candidate_id")
        or (final_state.get("judge_decision") or {}).get("selected_plan_id")
    )
    adopted_id = final_state.get("adopted_optimized_plan_id") or best_plan.get("plan_id")
    optimized_ids = list(manifest.optimized_plan_ids)
    trace = (
        final_state.get("optimization_trace", {})
        if isinstance(final_state.get("optimization_trace"), dict)
        else {}
    )
    for plan_id in [
        trace.get("final_plan_id"),
        adopted_id,
        *[
            item.get("new_best_plan_id")
            for item in trace.get("rounds", [])
            if isinstance(item, dict) and item.get("adopted")
        ],
    ]:
        if plan_id and str(plan_id) not in optimized_ids:
            optimized_ids.append(str(plan_id))

    prefix = "" if phase == "primary" else f"{phase}_"
    schedule_artifacts = list(manifest.schedule_artifacts)
    artifact_index = dict(manifest.artifact_index)
    if phase == "primary":
        candidates_path = evidence_store.write_json(
            "schedules/initial_candidates.json",
            {
                "candidate_plans": initial_candidates,
                "candidate_plan_ids": initial_ids,
                "candidate_plan_versions": {
                    plan_id: plan_version_for(plan_id) for plan_id in initial_ids
                },
            },
            plan_id=initial_plan.get("plan_id"),
            source="planning.initial_candidates",
        )
        initial_plan_path = evidence_store.write_json(
            "schedules/initial_best_plan.json",
            initial_plan,
            plan_id=initial_plan.get("plan_id"),
            source="planning.initial_best_plan",
        )
        for path in (candidates_path, initial_plan_path):
            if path not in schedule_artifacts:
                schedule_artifacts.append(path)
        artifact_index.update(
            {
                "initial_candidates": candidates_path,
                "initial_best_plan": initial_plan_path,
            }
        )
    adopted_path = evidence_store.write_json(
        f"schedules/{prefix}adopted_optimized_plan.json",
        best_plan,
        plan_id=adopted_id,
        source=f"planning.{phase}.adopted_plan",
    )
    planning_quality_path = evidence_store.write_json(
        f"metrics/{prefix}planning_quality.json",
        {
            "quality_type": "planning",
            "plan_id": adopted_id,
            "quality_gate": scheduling_summary.get("plan_quality_gate", {}),
            "initial_quality_gate": scheduling_summary.get("initial_plan_quality_gate", {}),
        },
        plan_id=adopted_id,
        source=f"planning.{phase}.quality",
    )
    optimization_path = evidence_store.write_json(
        f"agent_traces/{prefix}optimization_trace.json",
        trace,
        plan_id=adopted_id,
        source=f"planning.{phase}.optimization_trace",
    )
    messages_path = evidence_store.write_json(
        f"agent_traces/{prefix}a2a_messages.json",
        {"messages": final_state.get("a2a_messages", [])},
        plan_id=judge_id,
        source=f"planning.{phase}.a2a_messages",
    )
    opinions_path = evidence_store.write_json(
        f"agent_traces/{prefix}a2a_opinions.json",
        {"opinions": final_state.get("a2a_opinions", [])},
        plan_id=judge_id,
        source=f"planning.{phase}.a2a_opinions",
    )
    llm_trace_path = evidence_store.write_json(
        f"agent_traces/{prefix}llm_traces.json",
        {"traces": final_state.get("llm_traces", [])},
        plan_id=adopted_id,
        source=f"planning.{phase}.llm_traces",
    )
    planning_report_path = evidence_store.write_markdown(
        f"reports/{prefix}planning_report.md",
        str(final_state.get("report_markdown") or "当前运行缺少规划阶段报告。"),
        plan_id=adopted_id,
        source=f"planning.{phase}.pre_simulation_report",
    )
    if adopted_path not in schedule_artifacts:
        schedule_artifacts.append(adopted_path)
    artifact_index.update(
        {
            f"{prefix}adopted_optimized_plan": adopted_path,
            f"{prefix}planning_quality": planning_quality_path,
            f"{prefix}optimization_trace": optimization_path,
            f"{prefix}a2a_messages": messages_path,
            f"{prefix}a2a_opinions": opinions_path,
            f"{prefix}llm_traces": llm_trace_path,
            f"{prefix}planning_report": planning_report_path,
        }
    )
    planning_cycle = {
        "phase": phase,
        "candidate_plan_ids": initial_ids,
        "initial_best_plan_id": initial_plan.get("plan_id"),
        "judge_selected_candidate_id": str(judge_id) if judge_id else None,
        "optimized_plan_ids": [
            plan_id
            for plan_id in optimized_ids
            if plan_id not in manifest.optimized_plan_ids
        ],
        "adopted_optimized_plan_id": str(adopted_id) if adopted_id else None,
        "planning_quality_artifact": planning_quality_path,
        "optimization_trace_artifact": optimization_path,
        "a2a_messages_artifact": messages_path,
        "a2a_opinions_artifact": opinions_path,
        "llm_trace_artifact": llm_trace_path,
        "planning_report_artifact": planning_report_path,
    }
    planning_cycles = [
        item
        for item in manifest.planning_cycles
        if isinstance(item, dict) and item.get("phase") != phase
    ]
    planning_cycles.append(planning_cycle)
    is_primary = phase == "primary"
    return evidence_store.update_manifest(
        initial_candidate_plan_ids=(
            manifest.initial_candidate_plan_ids
            or (initial_ids if is_primary else [])
        ),
        initial_best_plan_id=(
            manifest.initial_best_plan_id
            or (initial_plan.get("plan_id") if is_primary else None)
        ),
        judge_selected_candidate_id=(
            manifest.judge_selected_candidate_id
            or (str(judge_id) if is_primary and judge_id else None)
        ),
        optimized_plan_ids=optimized_ids,
        adopted_optimized_plan_id=str(adopted_id) if adopted_id else None,
        planning_quality_artifact=planning_quality_path,
        a2a_messages_artifact=(
            manifest.a2a_messages_artifact
            or (messages_path if is_primary else None)
        ),
        a2a_opinions_artifact=(
            manifest.a2a_opinions_artifact
            or (opinions_path if is_primary else None)
        ),
        optimization_trace_artifact=optimization_path,
        planning_report_artifact=planning_report_path,
        llm_trace_artifact=llm_trace_path,
        schedule_artifacts=schedule_artifacts,
        artifact_index=artifact_index,
        planning_cycles=planning_cycles,
    )


def _finalize_run_evidence(
    *,
    evidence_store: RunEvidenceStore,
    final_state: dict[str, Any],
    scheduling_summary: dict[str, Any],
    simulation_result: Any | None,
    simulation_summary: dict[str, Any],
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    """Persist execution evidence, resolve acceptance, then build final report."""

    manifest = evidence_store.load_manifest()
    adopted_id = manifest.adopted_optimized_plan_id
    artifact_index = dict(manifest.artifact_index)
    run_artifacts: dict[str, Any] = {}
    if simulation_result is not None:
        if hasattr(simulation_result, "run_id"):
            simulation_result.run_id = evidence_store.run_id
        runtime_conflicts = dict(
            getattr(simulation_result, "runtime_conflict_report", {}) or {}
        )
        metrics = (
            simulation_result.metrics
            if isinstance(getattr(simulation_result, "metrics", None), dict)
            else {}
        )
        task_metrics = dict(metrics.get("task_metrics", {}) or {})
        deadline_metrics = dict(metrics.get("deadline_metrics", {}) or {})
        energy_metrics = dict(metrics.get("energy_metrics", {}) or {})
        if not task_metrics:
            completed_items = list(
                getattr(simulation_result, "completed_tasks", []) or []
            )
            failed_items = list(getattr(simulation_result, "failed_tasks", []) or [])
            completed_count = int(
                metrics.get("completed_task_count", len(completed_items)) or 0
            )
            failed_count = int(
                metrics.get("failed_task_count", len(failed_items)) or 0
            )
            task_metrics = {
                "source": "simulation",
                "planned_tasks": len((final_state.get("best_plan") or {}).get("assignments", [])),
                "simulated_tasks": completed_count + failed_count,
                "completed_tasks": completed_count,
                "failed_tasks": failed_count,
                "unassigned_tasks": 0,
                "inserted_runtime_tasks": 0,
                "completion_rate": metrics.get("completion_rate", 0.0),
            }
        if not energy_metrics:
            energy_metrics = {
                "source": "simulation",
                "minimum_battery": metrics.get("min_battery", metrics.get("min_robot_battery")),
                "robots_below_warning_threshold": metrics.get(
                    "robots_below_warning_threshold", 0
                ),
                "robots_below_critical_threshold": metrics.get(
                    "robots_below_critical_threshold", 0
                ),
                "energy_failure_count": metrics.get("battery_failure_count", 0),
                "charging_action_count": metrics.get("charging_action_count", 0),
                "unserved_charging_request_count": metrics.get(
                    "unserved_charging_request_count", 0
                ),
            }
        quality_payload = {
            "quality_type": "execution",
            "plan_id": simulation_result.final_plan_id,
            "quality_report": getattr(simulation_result, "quality_report", {}) or {},
            "quality_gate": getattr(simulation_result, "quality_gate", {}) or {},
            "task_metrics": task_metrics,
            "deadline_metrics": deadline_metrics,
            "energy_metrics": energy_metrics,
        }
        simulation_payload = (
            simulation_result.model_dump(mode="json")
            if hasattr(simulation_result, "model_dump")
            else vars(simulation_result)
            if hasattr(simulation_result, "__dict__")
            else {"simulation_id": getattr(simulation_result, "simulation_id", None)}
        )
        simulation_path = evidence_store.write_json(
            "simulation/simulation_result.json",
            simulation_payload,
            plan_id=simulation_result.final_plan_id,
            source="simulation.final_result",
        )
        conflict_path = evidence_store.write_json(
            "simulation/runtime_conflict_report.json",
            runtime_conflicts,
            plan_id=simulation_result.final_plan_id,
            source="simulation.runtime_conflicts",
        )
        simulation_quality_path = evidence_store.write_json(
            "metrics/simulation_quality.json",
            quality_payload,
            plan_id=simulation_result.final_plan_id,
            source="simulation.quality",
        )
        simulation_report_path = evidence_store.write_markdown(
            "reports/simulation_report.md",
            str(simulation_result.report),
            plan_id=simulation_result.final_plan_id,
            source="simulation.report",
        )
        replan_ids = _simulation_replan_plan_ids(simulation_result)
        simulation_summary.update(
            {
                "run_id": evidence_store.run_id,
                "initial_plan_id": simulation_result.initial_plan_id,
                "final_plan_id": simulation_result.final_plan_id,
                "final_plan_version": plan_version_for(simulation_result.final_plan_id),
                "replan_plan_ids": replan_ids,
                "runtime_conflict_report": runtime_conflicts,
                "task_metrics": task_metrics,
                "deadline_metrics": deadline_metrics,
                "energy_metrics": energy_metrics,
                "data_source": "simulation",
            }
        )
        artifact_index.update(
            {
                "simulation_result": simulation_path,
                "runtime_conflict_report": conflict_path,
                "simulation_quality": simulation_quality_path,
                "simulation_report": simulation_report_path,
            }
        )
        evidence_store.update_manifest(
            simulation_initial_plan_id=simulation_result.initial_plan_id,
            simulation_replan_plan_ids=replan_ids,
            simulation_final_plan_id=simulation_result.final_plan_id,
            simulation_artifact=simulation_path,
            runtime_conflict_artifact=conflict_path,
            simulation_quality_artifact=simulation_quality_path,
            artifact_index=artifact_index,
            status="finalizing",
        )
        final_acceptance = FinalAcceptanceResolver().resolve(
            run_id=evidence_store.run_id,
            planning_plan_id=adopted_id,
            executed_plan_id=simulation_result.final_plan_id,
            planning_gate=scheduling_summary.get("plan_quality_gate", {}),
            simulation_quality=getattr(simulation_result, "quality_report", {}) or {},
            runtime_conflicts=runtime_conflicts,
            task_metrics=task_metrics,
            deadline_metrics=deadline_metrics,
            energy_metrics=energy_metrics,
            initial_judge_risks=(
                (
                    scheduling_summary.get("primary_judge_decision")
                    or scheduling_summary.get("judge_decision")
                    or {}
                ).get("key_risks", [])
            ),
            manual_review_requirements=_manual_review_requirements(final_state),
        )
    else:
        simulation_quality_path = evidence_store.write_json(
            "metrics/simulation_quality.json",
            {
                "quality_type": "execution",
                "quality_level": "unknown",
                "missing": True,
                "reason": "simulation_not_executed_for_current_run",
            },
            plan_id=None,
            source="simulation.missing",
        )
        final_acceptance = {
            "run_id": evidence_store.run_id,
            "planning_plan_id": adopted_id,
            "executed_plan_id": None,
            "planning_quality": (
                scheduling_summary.get("plan_quality_gate", {}).get("quality_level")
            ),
            "execution_quality": "unknown",
            "final_status": (
                "rejected"
                if scheduling_summary.get("plan_quality_gate", {}).get("quality_level")
                == "rejected"
                else "manual_review"
            ),
            "manual_review_required": True,
            "manual_review_reasons": ["simulation_evidence_missing"],
            "resolved_planning_risks": [],
            "remaining_risks": ["simulation_evidence_missing"],
            "execution_quality_detail": {
                "quality_level": "unknown",
                "accepted": False,
                "reasons": ["simulation_evidence_missing"],
            },
            "evidence": [],
        }
        evidence_store.update_manifest(
            simulation_quality_artifact=simulation_quality_path,
            missing_artifacts=["simulation_artifact", "runtime_conflict_artifact"],
            status="finalizing",
        )
        run_artifacts["simulation_quality_artifact"] = simulation_quality_path

    acceptance_path = evidence_store.write_json(
        "final_acceptance.json",
        final_acceptance,
        plan_id=final_acceptance.get("executed_plan_id")
        or final_acceptance.get("planning_plan_id"),
        source="final_acceptance.resolver",
    )
    artifact_index = dict(evidence_store.load_manifest().artifact_index)
    artifact_index["final_acceptance"] = acceptance_path
    evidence_store.update_manifest(
        final_acceptance_artifact=acceptance_path,
        artifact_index=artifact_index,
    )
    manifest = evidence_store.load_manifest()
    final_report = build_final_report(
        manifest=manifest,
        scheduling=scheduling_summary,
        simulation=simulation_summary,
        final_acceptance=final_acceptance,
        runtime_conflicts=simulation_summary.get("runtime_conflict_report", {}),
    )
    report_plan_id = manifest.simulation_final_plan_id or manifest.adopted_optimized_plan_id
    final_report_path = evidence_store.write_markdown(
        "reports/final_report.md",
        final_report,
        plan_id=report_plan_id,
        source="final_acceptance.post_simulation_report",
    )
    artifact_index = dict(evidence_store.load_manifest().artifact_index)
    artifact_index["final_report"] = final_report_path
    evidence_store.update_manifest(
        report_plan_id=report_plan_id,
        final_report_artifact=final_report_path,
        artifact_index=artifact_index,
    )
    run_artifacts.update(
        {
            "run_manifest_path": str(evidence_store.manifest_path),
            "planning_quality_artifact": evidence_store.load_manifest().planning_quality_artifact,
            "simulation_quality_artifact": evidence_store.load_manifest().simulation_quality_artifact,
            "runtime_conflict_artifact": evidence_store.load_manifest().runtime_conflict_artifact,
            "final_acceptance_artifact": acceptance_path,
            "final_report_artifact": final_report_path,
        }
    )
    return final_acceptance, final_report_path, run_artifacts


def _manual_review_requirements(state: dict[str, Any]) -> list[str]:
    """Collect only manual-review requirements still present on the final plan."""

    plan = state.get("best_plan") if isinstance(state.get("best_plan"), dict) else {}
    metrics = plan.get("metrics", {}) if isinstance(plan.get("metrics"), dict) else {}
    gate = state.get("plan_quality_gate") if isinstance(state.get("plan_quality_gate"), dict) else {}
    requirements: list[str] = []
    if gate.get("manual_review_required"):
        requirements.append("final_plan_quality_gate.manual_review_required")

    def walk(value: Any, path: str) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                walk(child, f"{path}.{key}" if path else str(key))
        elif isinstance(value, list):
            for index, child in enumerate(value):
                walk(child, f"{path}[{index}]")
        elif str(value).strip().lower() in {
            "manual_review",
            "manual review",
            "requires_manual_review",
        }:
            requirements.append(path)

    walk(metrics, "final_plan.metrics")
    walk(plan.get("violations", []), "final_plan.violations")
    return list(dict.fromkeys(requirements))


def _simulation_replan_plan_ids(result: Any) -> list[str]:
    """Return only the continuous chain of replans applied by the simulator.

    A successful replan proposal is not execution evidence by itself.  The
    simulator must explicitly mark it as applied, and every transition must
    continue from the previously active plan.  A declared final plan that
    cannot be reached through that chain is rejected as inconsistent evidence.
    """

    initial_plan_id = _field_value(result, "initial_plan_id")
    final_plan_id = _field_value(result, "final_plan_id")
    current_plan_id = str(initial_plan_id) if initial_plan_id else None
    plan_ids: list[str] = []
    for item in _field_value(result, "replan_results", []) or []:
        metadata = _field_value(item, "metadata", {}) or {}
        applied = (
            metadata.get("execution_plan_applied") is True
            if isinstance(metadata, dict)
            else False
        )
        if not _field_value(item, "success", False) or not applied:
            continue
        old_plan_id = _field_value(item, "old_plan_id")
        new_plan_id = _field_value(item, "new_plan_id")
        if not old_plan_id or not new_plan_id or old_plan_id == new_plan_id:
            continue
        old_plan_id = str(old_plan_id)
        new_plan_id = str(new_plan_id)
        if current_plan_id is None:
            current_plan_id = old_plan_id
        if old_plan_id != current_plan_id:
            LOGGER.warning(
                "Ignored non-contiguous applied replan transition %s -> %s; active plan is %s.",
                old_plan_id,
                new_plan_id,
                current_plan_id,
            )
            continue
        plan_ids.append(new_plan_id)
        current_plan_id = new_plan_id

    if final_plan_id:
        final_plan_id = str(final_plan_id)
        effective_plan_id = current_plan_id or (
            str(initial_plan_id) if initial_plan_id else None
        )
        if effective_plan_id != final_plan_id:
            raise ValueError(
                "Simulation final_plan_id is not reachable through the applied "
                f"replan chain: expected {final_plan_id!r}, reached "
                f"{effective_plan_id!r}."
            )
    return plan_ids


def _field_value(value: Any, field: str, default: Any = None) -> Any:
    """Read a field from either a model-like object or a serialized mapping."""

    if isinstance(value, dict):
        return value.get(field, default)
    return getattr(value, field, default)


def _mark_full_run_failed(
    *,
    record_id: str,
    store: InMemoryRunStore,
    evidence_store: RunEvidenceStore | None,
    performance: dict[str, float],
    started: float,
    error: Exception,
) -> None:
    """Publish failure without allowing secondary persistence errors to escape."""

    if evidence_store is not None:
        try:
            if evidence_store.manifest_path.exists():
                evidence_store.update_manifest(status="failed")
        except Exception:
            LOGGER.exception(
                "Could not mark evidence manifest failed for run %s; preserving "
                "the original %s.",
                record_id,
                type(error).__name__,
            )
    try:
        store.mark_failed(record_id, str(error))
        store.update_performance(
            record_id,
            _rounded_performance(performance, started),
        )
        store.mark_stage(
            record_id,
            RunStatus.FAILED,
            100,
            f"Full run failed: {type(error).__name__}.",
        )
    except Exception:
        LOGGER.exception(
            "Could not publish FAILED state for full run %s while handling %s.",
            record_id,
            type(error).__name__,
        )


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
        -float(report.get("runtime_collision_events", report.get("collision_count", 0))),
        -float(report.get("edge_swap_events", 0)),
        -float(report.get("energy_failure", 0)),
        float(report.get("replan_success", 0.0)),
        -float(report.get("deadline_delay", 0.0)),
    )
