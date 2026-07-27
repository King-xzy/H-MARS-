"""Scheduling run routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException

from hmars.api.dependencies import get_run_store
from hmars.api.run_store import InMemoryRunStore
from hmars.api.schemas import SchedulingRunRequest, SchedulingRunResponse
from hmars.orchestration.graph_runner import HMARSLangGraphRunner
from hmars.core.run_evidence import plan_version_for

router = APIRouter(prefix="/api/v1/scheduling", tags=["scheduling"])


def _summarize_scheduling(final_state: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Create API-safe scheduling summary and artifact paths."""

    best_plan = final_state.get("best_plan") or {}
    metrics = best_plan.get("metrics", {}) if isinstance(best_plan, dict) else {}
    metadata = final_state.get("metadata", {}) if isinstance(final_state.get("metadata"), dict) else {}
    initial_plan = final_state.get("initial_best_plan") or {}
    initial_metrics = initial_plan.get("metrics", {}) if isinstance(initial_plan, dict) else {}
    judge_selected_candidate_id = (
        final_state.get("judge_selected_candidate_id")
        or (final_state.get("judge_decision") or {}).get("selected_plan_id")
    )
    adopted_optimized_plan_id = final_state.get("adopted_optimized_plan_id") or (
        best_plan.get("plan_id") if isinstance(best_plan, dict) else None
    )
    summary = {
        "run_id": final_state.get("run_id"),
        "best_plan_id": best_plan.get("plan_id") if isinstance(best_plan, dict) else None,
        "best_plan_version": plan_version_for(
            best_plan.get("plan_id") if isinstance(best_plan, dict) else None
        ),
        "initial_candidate_plan_ids": final_state.get("initial_candidate_plan_ids", []),
        "initial_best_plan_id": (
            initial_plan.get("plan_id") if isinstance(initial_plan, dict) else None
        ),
        "judge_selected_candidate_id": judge_selected_candidate_id,
        "judge_selected_candidate_version": plan_version_for(judge_selected_candidate_id),
        "adopted_optimized_plan_id": adopted_optimized_plan_id,
        "adopted_optimized_plan_version": plan_version_for(adopted_optimized_plan_id),
        "strategy_name": best_plan.get("strategy_name") if isinstance(best_plan, dict) else None,
        "best_score": (
            metrics.get("canonical_score")
            or metrics.get("game_total_score")
            or best_plan.get("total_score")
            if isinstance(best_plan, dict)
            else None
        ),
        "preference_score": metrics.get("game_total_score"),
        "metrics": metrics,
        "assignments": best_plan.get("assignments", []) if isinstance(best_plan, dict) else [],
        "violations": best_plan.get("violations", []) if isinstance(best_plan, dict) else [],
        "plan_scope": best_plan.get("plan_scope") if isinstance(best_plan, dict) else None,
        "wave_ids": best_plan.get("wave_ids", []) if isinstance(best_plan, dict) else [],
        "task_records": best_plan.get("task_records", []) if isinstance(best_plan, dict) else [],
        "robot_schedules": best_plan.get("robot_schedules", []) if isinstance(best_plan, dict) else [],
        "baseline_plan": {
            "plan_id": initial_plan.get("plan_id") if isinstance(initial_plan, dict) else None,
            "strategy_name": initial_plan.get("strategy_name") if isinstance(initial_plan, dict) else None,
            "score": (
                initial_metrics.get("canonical_score") or initial_metrics.get("game_total_score")
                if isinstance(initial_metrics, dict)
                else None
            ),
            "preference_score": initial_metrics.get("game_total_score") if isinstance(initial_metrics, dict) else None,
        },
        "rule_violation_count": metrics.get("rule_violation_count", 0),
        "rule_critical_violation_count": metrics.get("rule_critical_violation_count", 0),
        "traffic_conflict_count": metrics.get("traffic_conflict_count", 0),
        "energy_low_battery_robot_count": metrics.get("energy_low_battery_robot_count", 0),
        "judge_decision": final_state.get("judge_decision", {}),
        "plan_quality_gate": final_state.get("plan_quality_gate", metadata.get("plan_quality_gate", {})),
        "initial_plan_quality_gate": final_state.get("initial_plan_quality_gate", {}),
        "optimization_trace": final_state.get("optimization_trace", metadata.get("optimization_trace", {})),
        "llm_optimization_advice": final_state.get("llm_optimization_advice", metadata.get("llm_optimization_advice", {})),
        "llm_score_adjustments": final_state.get("llm_score_adjustments", metadata.get("llm_score_adjustments", [])),
        "a2a_debate": final_state.get("a2a_debate", metadata.get("a2a_debate", {})),
        "agent_contribution_report": final_state.get(
            "agent_contribution_report", metadata.get("agent_contribution_report", {})
        ),
        "quality_level": (final_state.get("plan_quality_gate") or metadata.get("plan_quality_gate", {})).get("quality_level"),
        "should_optimize": (final_state.get("plan_quality_gate") or metadata.get("plan_quality_gate", {})).get("should_optimize"),
        "changed_by_llm_guidance": (final_state.get("optimization_trace") or metadata.get("optimization_trace", {})).get(
            "changed_by_llm_guidance"
        ),
        "llm_adjusted_score": metrics.get("llm_adjusted_score"),
        "score_delta": metrics.get("score_delta"),
        "final_plan_explanation": final_state.get("final_plan_explanation", {}),
        "report_path": metadata.get("report_path"),
        "graph_trace_path": metadata.get("graph_trace_path"),
        "metadata": {
            **metadata,
            "agent_llm_sources": final_state.get("agent_llm_sources", metadata.get("agent_llm_sources", {})),
            "all_agents_using_real_api": metadata.get("all_agents_using_real_api", False),
            "all_agents_using_mock": metadata.get("all_agents_using_mock", False),
            "all_agents_failed_real_api": metadata.get("all_agents_failed_real_api", False),
            "mock_fallback_agents": metadata.get("mock_fallback_agents", []),
            "real_api_failed_agents": metadata.get("real_api_failed_agents", []),
            "unknown_llm_agents": metadata.get("unknown_llm_agents", []),
            "agent_llm_source_summary": metadata.get("agent_llm_source_summary", "unknown"),
            "judge_decision_source": metadata.get("judge_decision_source", "unknown"),
            "report_summary_source": metadata.get("report_summary_source", "unknown"),
        },
    }
    artifacts = {
        "report_path": metadata.get("report_path"),
        "graph_trace_path": metadata.get("graph_trace_path"),
        "a2a_messages_path": metadata.get("a2a_messages_path"),
        "a2a_opinions_path": metadata.get("a2a_opinions_path"),
        "llm_trace_path": metadata.get("llm_trace_path"),
        "plan_quality_gate_path": metadata.get("plan_quality_gate_path"),
        "optimization_trace_path": metadata.get("optimization_trace_path"),
        "llm_optimization_advice_path": metadata.get("llm_optimization_advice_path"),
        "llm_score_adjustments_path": metadata.get("llm_score_adjustments_path"),
        "final_plan_explanation_path": metadata.get("final_plan_explanation_path"),
        "agent_contribution_report_path": metadata.get("agent_contribution_report_path"),
    }
    return summary, artifacts


def _run_scheduling(record_id: str, request: SchedulingRunRequest, store: InMemoryRunStore) -> dict[str, Any]:
    """Execute LangGraph scheduling and update run store."""

    store.mark_running(record_id)
    try:
        final_state = _build_scheduling_runner(request, run_id=record_id).run()
        summary, artifacts = _summarize_scheduling(final_state)
        store.mark_completed(record_id, result_summary=summary, artifact_paths=artifacts)
        return summary
    except Exception as exc:
        store.mark_failed(record_id, str(exc))
        raise


def _build_scheduling_runner(
    request: SchedulingRunRequest,
    run_id: str | None = None,
) -> HMARSLangGraphRunner:
    """Build the runner while preserving compatibility with older integrations and test doubles."""

    kwargs = {
        "data_dir": request.data_dir,
        "user_goal": request.user_goal,
        "use_real_llm_if_available": request.use_real_llm_if_available,
        "llm_execution_mode": request.llm_execution_mode,
        "llm_timeout_seconds": request.llm_timeout_seconds,
        "llm_max_retry": request.llm_max_retry,
        "llm_fallback": request.llm_fallback,
        "run_id": run_id,
    }
    try:
        return HMARSLangGraphRunner(**kwargs)
    except TypeError as exc:
        if "unexpected keyword" not in str(exc):
            raise
        return HMARSLangGraphRunner(
            data_dir=request.data_dir,
            user_goal=request.user_goal,
            use_real_llm_if_available=request.use_real_llm_if_available,
        )


@router.post("/run", response_model=SchedulingRunResponse)
def run_scheduling(
    request: SchedulingRunRequest,
    background_tasks: BackgroundTasks,
    store: InMemoryRunStore = Depends(get_run_store),
) -> SchedulingRunResponse:
    """Run LangGraph multi-agent scheduling."""

    record = store.create_run("scheduling", metadata=request.model_dump(mode="json"))
    if request.run_async:
        background_tasks.add_task(_run_scheduling, record.run_id, request, store)
        return SchedulingRunResponse(run_id=record.run_id, status="pending")
    try:
        summary = _run_scheduling(record.run_id, request, store)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Scheduling run failed: {exc}") from exc
    return SchedulingRunResponse(**{**summary, "run_id": record.run_id, "status": "completed"})
