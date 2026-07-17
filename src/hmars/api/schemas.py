"""Pydantic schemas for the H-MARS FastAPI backend."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class APIStatusResponse(BaseModel):
    """Generic API health/status response."""

    service_name: str
    version: str
    status: str
    message: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class WarehouseSummaryResponse(BaseModel):
    """Warehouse state summary response."""

    data_dir: str
    summary: dict[str, Any]
    validation_messages: list[str] = Field(default_factory=list)


class ToolListResponse(BaseModel):
    """Registered MCP tools response."""

    tool_count: int
    tools: list[dict[str, Any]]


class SchedulingRunRequest(BaseModel):
    """Request to run LangGraph scheduling."""

    data_dir: str = "data/sample"
    user_goal: str = "Generate an optimized warehouse robot scheduling plan."
    use_real_llm_if_available: bool = True
    llm_execution_mode: Literal["full", "fast", "full_real", "fast_real", "mock"] = "full_real"
    llm_timeout_seconds: int | None = Field(default=None, ge=1, le=600)
    llm_max_retry: int | None = Field(default=None, ge=0, le=10)
    llm_fallback: bool = True
    run_async: bool = False


class SchedulingRunResponse(BaseModel):
    """Summary response for a scheduling run."""

    run_id: str
    status: str
    best_plan_id: str | None = None
    best_score: float | None = None
    judge_decision: dict[str, Any] = Field(default_factory=dict)
    report_path: str | None = None
    graph_trace_path: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class SimulationRunRequest(BaseModel):
    """Request to run simulation for a plan."""

    data_dir: str = "data/sample"
    plan: dict[str, Any] | None = None
    use_latest_best_plan: bool = True
    end_time: int | None = Field(default=None, ge=0)
    enable_event_injection: bool = True
    enable_replanning: bool = True
    run_async: bool = False


class SimulationRunResponse(BaseModel):
    """Summary response for a simulation run."""

    run_id: str
    status: str
    simulation_id: str | None = None
    completed_task_count: int = 0
    failed_task_count: int = 0
    completion_rate: float = 0.0
    total_replan_count: int = 0
    result_path: str | None = None
    report_path: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class FullRunRequest(BaseModel):
    """Request to run scheduling and optional simulation."""

    data_dir: str = "data/sample"
    user_goal: str = "Generate an optimized warehouse robot scheduling plan."
    run_simulation: bool = True
    allow_low_quality_simulation: bool = False
    simulation_end_time: int | None = Field(default=None, ge=0)
    use_real_llm_if_available: bool = True
    llm_execution_mode: Literal["full", "fast", "full_real", "fast_real", "mock"] = "full_real"
    llm_timeout_seconds: int | None = Field(default=None, ge=1, le=600)
    llm_max_retry: int | None = Field(default=None, ge=0, le=10)
    llm_fallback: bool = True
    run_async: bool = True


class RunPerformanceReport(BaseModel):
    """Wall-clock categories collected during one full platform run."""

    total_time: float = 0.0
    llm_time: float = 0.0
    algorithm_time: float = 0.0
    simulation_time: float = 0.0
    optimization_time: float = 0.0
    replan_time: float = 0.0
    workflow_time: float = 0.0


class FullRunResponse(BaseModel):
    """Summary response for a complete H-MARS run."""

    run_id: str
    status: str
    scheduling: dict[str, Any] = Field(default_factory=dict)
    simulation: dict[str, Any] = Field(default_factory=dict)
    artifacts: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    performance_report: RunPerformanceReport = Field(default_factory=RunPerformanceReport)


class RunStatusResponse(BaseModel):
    """Stored run status response."""

    run_id: str
    status: str
    run_type: str
    started_at: str
    finished_at: str | None = None
    error: str | None = None
    result_summary: dict[str, Any] = Field(default_factory=dict)
    artifact_paths: dict[str, Any] = Field(default_factory=dict)
    progress_percent: int = 0
    stage_message: str = ""
    status_history: list[dict[str, Any]] = Field(default_factory=list)
    performance_report: RunPerformanceReport = Field(default_factory=RunPerformanceReport)


class ArtifactListResponse(BaseModel):
    """List of saved output artifacts."""

    artifact_type: str
    count: int
    artifacts: list[dict[str, Any]]


class ArtifactContentResponse(BaseModel):
    """Content response for one output artifact."""

    artifact_type: str
    filename: str
    content_type: str
    content: dict[str, Any] | str
    metadata: dict[str, Any] = Field(default_factory=dict)


class APIErrorResponse(BaseModel):
    """Structured API error response."""

    error: str
    detail: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
