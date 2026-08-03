"""LLM trace logging with compact prompt and response summaries."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from hmars.core.output_paths import resolve_output_path
from hmars.llm.schemas import LLMRequest, LLMResponse, LLMTraceRecord
from hmars.utils.time_utils import utc_now_str


class LLMTraceLogger:
    """Collect and save compact LLM trace records."""

    def __init__(self):
        """Create trace logger."""

        self.records: list[LLMTraceRecord] = []

    def add_record(self, request: LLMRequest, response: LLMResponse, duration_ms: float | None = None) -> None:
        """Add one compact trace record."""

        self.records.append(
            LLMTraceRecord(
                trace_id=str(uuid.uuid4()),
                request_id=request.request_id,
                provider=response.provider,
                model=response.model,
                prompt_summary=_summarize_request(request),
                response_summary=_summarize_response(response),
                success=response.success,
                error=response.error,
                timestamp=response.timestamp,
                duration_ms=duration_ms if duration_ms is not None else response.metadata.get("duration_ms"),
                metadata={
                    **{key: value for key, value in request.metadata.items() if "key" not in key.lower()},
                    **{
                        key: value
                        for key, value in response.metadata.items()
                        if "key" not in key.lower()
                        and key
                        in {
                            "attempt_count",
                            "error_type",
                            "error_message",
                            "finish_reason",
                            "response_id",
                            "response_model",
                            "raw_response_preview",
                            "reasoning_content_preview",
                            "fallback_from_provider",
                            "fallback_reason",
                            "execution_mode",
                            "error_category",
                            "http_status_code",
                            "timeout_seconds",
                            "retryable",
                            "duration_ms",
                            "context_char_count",
                            "context_original_char_count",
                            "context_truncated",
                            "context_limit",
                            "final_result_source",
                            "prompt_hash",
                            "context_hash",
                            "context_original_hash",
                            "trace_hash_algorithm",
                        }
                    },
                    "llm_success": response.success,
                    "llm_source": _llm_source(response),
                    "llm_error": response.error,
                },
            )
        )

    def get_records(self) -> list[LLMTraceRecord]:
        """Return trace records."""

        return list(self.records)

    def save(self, output_dir: str = "outputs/agent_traces", run_id: str | None = None) -> str:
        """Save trace records to JSON and return path."""

        target_dir = resolve_output_path(output_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        timestamp = utc_now_str().replace(":", "").replace("-", "").replace(".", "")
        output_path = target_dir / f"llm_traces_{timestamp}.json"
        with output_path.open("w", encoding="utf-8") as file:
            json.dump(_with_run_id(_to_jsonable(self.records), run_id), file, ensure_ascii=False, indent=2)
        return str(output_path)


def _summarize_request(request: LLMRequest) -> dict[str, Any]:
    return {
        "requested_model": request.model,
        "max_tokens": request.max_tokens,
        "message_count": len(request.messages),
        "roles": [message.role for message in request.messages],
        "char_count": sum(len(message.content) for message in request.messages),
        "response_format": request.response_format,
        "metadata_keys": sorted(request.metadata.keys()),
    }


def _summarize_response(response: LLMResponse) -> dict[str, Any]:
    return {
        "content_preview": response.content[:240],
        "content_length": len(response.content),
        "usage": response.usage.model_dump(mode="json"),
        "error_type": response.metadata.get("error_type"),
        "error_category": response.metadata.get("error_category"),
        "http_status_code": response.metadata.get("http_status_code"),
        "finish_reason": response.metadata.get("finish_reason"),
        "response_id": response.metadata.get("response_id"),
        "response_model": response.metadata.get("response_model"),
        "token_used": response.usage.total_tokens,
    }


def _llm_source(response: LLMResponse) -> str:
    if response.provider == "mock":
        if response.metadata.get("fallback_from_provider"):
            if response.metadata.get("fallback_reason") == "fast_mode_noncritical_prompt":
                return "fast_local"
            return "mock_fallback"
        return "mock_local"
    if response.provider == "openai_compatible" and response.success:
        return "real_api"
    if response.provider == "openai_compatible":
        return "real_api_failed"
    if response.success:
        return response.provider
    return f"{response.provider}_failed"


def _to_jsonable(obj: Any) -> Any:
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    if is_dataclass(obj):
        return _to_jsonable(asdict(obj))
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, list | tuple | set):
        return [_to_jsonable(item) for item in obj]
    if isinstance(obj, dict):
        return {str(key): _to_jsonable(value) for key, value in obj.items()}
    return obj


def _with_run_id(items: Any, run_id: str | None) -> Any:
    if not run_id or not isinstance(items, list):
        return items
    enriched = []
    for item in items:
        if isinstance(item, dict):
            copy = dict(item)
            copy.setdefault("run_id", run_id)
            metadata = copy.get("metadata", {})
            copy["metadata"] = {**metadata, "run_id": metadata.get("run_id", run_id)} if isinstance(metadata, dict) else {"run_id": run_id}
            enriched.append(copy)
        else:
            enriched.append(item)
    return enriched
