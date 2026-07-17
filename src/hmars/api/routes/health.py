"""Health and status routes."""

from __future__ import annotations

import uuid
import time
from datetime import datetime, timezone

from fastapi import APIRouter, Depends

from hmars.api.artifact_service import ArtifactService
from hmars.api.dependencies import get_artifact_service
from hmars.api.schemas import APIStatusResponse
from hmars.llm import LLMClientFactory, load_llm_runtime_config
from hmars.llm.schemas import LLMMessage, LLMRequest

router = APIRouter()


@router.get("/health", response_model=APIStatusResponse)
def health() -> APIStatusResponse:
    """Return basic service health."""

    return APIStatusResponse(service_name="H-MARS API", version="0.1.0", status="ok", message="H-MARS API is running.")


@router.get("/api/v1/status", response_model=APIStatusResponse)
def status(artifact_service: ArtifactService = Depends(get_artifact_service)) -> APIStatusResponse:
    """Return API status plus compact module/output summary."""

    output_counts = {
        artifact_type: len(artifact_service.list_artifacts(artifact_type, limit=1000))
        for artifact_type in ["schedules", "reports", "traces", "logs", "metrics"]
    }
    return APIStatusResponse(
        service_name="H-MARS API",
        version="0.1.0",
        status="ok",
        message="H-MARS backend modules are available.",
        metadata={
            "current_time": datetime.now(timezone.utc).isoformat(),
            "modules": [
                "warehouse",
                "mcp_tools",
                "langgraph",
                "simulation",
                "artifacts",
            ],
            "output_counts": output_counts,
        },
    )


@router.get("/api/v1/llm/status")
def llm_status() -> dict:
    """Return effective LLM configuration and active client type."""

    runtime = load_llm_runtime_config()
    active_client_type = None
    last_error = None
    try:
        client = LLMClientFactory.create_from_runtime(runtime)
        active_client_type = client.__class__.__name__
    except Exception as exc:
        last_error = f"{type(exc).__name__}: {exc}"
    return runtime.status(active_client_type=active_client_type, last_error=last_error)


@router.get("/api/v1/llm/smoke-test")
def llm_smoke_test() -> dict:
    """Run a tiny real LLM request without project data to verify connectivity."""

    runtime = load_llm_runtime_config()
    started = time.perf_counter()
    try:
        client = LLMClientFactory.create_from_runtime(runtime)
        response = client.generate(
            LLMRequest(
                request_id=str(uuid.uuid4()),
                model=client.model,
                messages=[LLMMessage(role="user", content="Reply only: ok")],
                temperature=0.1,
                max_tokens=32,
                response_format="text",
                metadata={"source": "llm_smoke_test"},
            )
        )
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        category = response.metadata.get("error_category") or response.metadata.get("error_type")
        return {
            **runtime.status(active_client_type=client.__class__.__name__),
            "success": response.success,
            "real_llm_success": bool(response.success and response.provider != "mock"),
            "provider": response.provider,
            "response_model": response.model,
            "content_preview": response.content[:80],
            "error": response.error,
            "failure_category": category,
            "http_status_code": response.metadata.get("http_status_code"),
            "network_reachable": category not in {"connection_error", "timeout", "configuration_missing"},
            "simple_test_success": response.success,
            "attempt_count": response.metadata.get("attempt_count"),
            "retry_count": max(0, int(response.metadata.get("attempt_count", 1) or 1) - 1),
            "duration_ms": duration_ms,
            "final_result_source": "real_api" if response.success and response.provider != "mock" else "mock_local" if response.provider == "mock" else "real_api_failed",
        }
    except Exception as exc:
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        return {
            **runtime.status(active_client_type=None, last_error=f"{type(exc).__name__}: {exc}"),
            "success": False,
            "real_llm_success": False,
            "provider": runtime.provider,
            "response_model": runtime.env_model,
            "content_preview": "",
            "error": f"{type(exc).__name__}: {exc}",
            "failure_category": "client_initialization_error",
            "http_status_code": None,
            "network_reachable": False,
            "simple_test_success": False,
            "attempt_count": 0,
            "retry_count": 0,
            "duration_ms": duration_ms,
            "final_result_source": "none",
        }
