"""OpenAI-compatible Chat Completions client using requests."""

from __future__ import annotations

import os
import time
from typing import Any

import requests

from hmars.llm.base_client import BaseLLMClient
from hmars.llm.schemas import LLMRequest, LLMResponse, LLMUsage
from hmars.utils.time_utils import utc_now_str


class OpenAICompatibleLLMClient(BaseLLMClient):
    """HTTP client for OpenAI-compatible chat completions APIs."""

    provider = "openai_compatible"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str = "default-model",
        timeout: int = 60,
        max_retries: int = 3,
    ):
        """Create OpenAI-compatible client, reading env vars when values are absent."""

        self.api_key = _clean(api_key if api_key is not None else os.getenv("HMARS_LLM_API_KEY"))
        self.base_url = _clean(base_url if base_url is not None else os.getenv("HMARS_LLM_BASE_URL"))
        self.model = _clean(os.getenv("HMARS_LLM_MODEL")) or _clean(model) or "default-model"
        self.timeout = timeout
        self.max_retries = max(1, max_retries)

    def _generate(self, request: LLMRequest) -> LLMResponse:
        """Call a compatible /chat/completions endpoint."""

        if not self.api_key or not self.base_url:
            return LLMResponse(
                request_id=request.request_id,
                provider=self.provider,
                model=request.model or self.model,
                content="",
                success=False,
                error="API key or base URL is missing",
                timestamp=utc_now_str(),
            )
        url = self.base_url.rstrip("/") + "/chat/completions"
        body: dict[str, Any] = {
            "model": request.model or self.model,
            "messages": [
                {"role": message.role, "content": message.content, **({"name": message.name} if message.name else {})}
                for message in request.messages
            ],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        if request.response_format == "json":
            body["response_format"] = {"type": "json_object"}
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "H-MARS/0.1 OpenAICompatibleLLMClient",
            "Connection": "close",
        }
        last_error: str | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = requests.post(url, json=body, headers=headers, timeout=self.timeout)
                status_code = int(getattr(response, "status_code", 200) or 200)
                if status_code >= 400:
                    return _failure_response(
                        request,
                        self.provider,
                        self.model,
                        f"HTTP {status_code}: {_response_text(response)}",
                        attempt,
                    )
                response.raise_for_status()
                data = response.json()
                content = _extract_content(data)
                if not content:
                    return _failure_response(
                        request,
                        self.provider,
                        self.model,
                        "Empty assistant content in chat completion response",
                        attempt,
                        {
                            "error_type": "empty_content",
                            "error_message": "Empty assistant content in chat completion response",
                            "finish_reason": _finish_reason(data),
                            "response_id": data.get("id"),
                            "response_model": data.get("model"),
                            "raw_response_preview": _safe_raw_preview(data),
                            "reasoning_content_preview": _reasoning_preview(data),
                        },
                    )
                usage_data = data.get("usage", {})
                usage = LLMUsage(
                    prompt_tokens=int(usage_data.get("prompt_tokens", 0) or 0),
                    completion_tokens=int(usage_data.get("completion_tokens", 0) or 0),
                    total_tokens=int(usage_data.get("total_tokens", 0) or 0),
                )
                return LLMResponse(
                    request_id=request.request_id,
                    provider=self.provider,
                    model=request.model or self.model,
                    content=content,
                    success=True,
                    usage=usage,
                    raw_response={
                        "id": data.get("id"),
                        "object": data.get("object"),
                        "created": data.get("created"),
                        "model": data.get("model"),
                        "finish_reason": _finish_reason(data),
                    },
                    metadata={
                        "attempt_count": attempt,
                        "error_type": None,
                        "finish_reason": _finish_reason(data),
                        "response_id": data.get("id"),
                        "response_model": data.get("model"),
                    },
                    timestamp=utc_now_str(),
                )
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt < self.max_retries:
                    time.sleep(_retry_delay(attempt))
                    continue
        return _failure_response(request, self.provider, self.model, last_error or "Unknown LLM request error", self.max_retries)


def _extract_content(data: dict[str, Any]) -> str:
    """Extract assistant content from common OpenAI-compatible response shapes."""

    choices = data.get("choices", [])
    if not choices or not isinstance(choices, list):
        return ""
    first = choices[0] if isinstance(choices[0], dict) else {}
    message = first.get("message", {}) if isinstance(first, dict) else {}
    if isinstance(message, dict):
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(str(item.get("text", "")) if isinstance(item, dict) else str(item) for item in content)
    delta = first.get("delta", {}) if isinstance(first, dict) else {}
    if isinstance(delta, dict):
        delta_content = delta.get("content")
        if isinstance(delta_content, str):
            return delta_content
        if isinstance(delta_content, list):
            return "".join(str(item.get("text", "")) if isinstance(item, dict) else str(item) for item in delta_content)
    text = first.get("text") if isinstance(first, dict) else None
    return text if isinstance(text, str) else ""


def _clean(value: str | None) -> str:
    """Strip accidental whitespace/quotes from env/config values."""

    return str(value or "").strip().strip('"').strip("'").strip()


def _finish_reason(data: dict[str, Any]) -> str | None:
    choices = data.get("choices", [])
    if not choices or not isinstance(choices, list) or not isinstance(choices[0], dict):
        return None
    value = choices[0].get("finish_reason")
    return str(value) if value is not None else None


def _reasoning_preview(data: dict[str, Any]) -> str:
    choices = data.get("choices", [])
    if not choices or not isinstance(choices, list) or not isinstance(choices[0], dict):
        return ""
    message = choices[0].get("message", {})
    if not isinstance(message, dict):
        return ""
    reasoning = message.get("reasoning_content")
    return str(reasoning or "")[:500]


def _safe_raw_preview(data: dict[str, Any]) -> dict[str, Any]:
    choices = data.get("choices", [])
    first = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    message = first.get("message", {}) if isinstance(first, dict) else {}
    return {
        "id": data.get("id"),
        "object": data.get("object"),
        "model": data.get("model"),
        "finish_reason": first.get("finish_reason") if isinstance(first, dict) else None,
        "choice_count": len(choices) if isinstance(choices, list) else 0,
        "message_keys": sorted(message.keys()) if isinstance(message, dict) else [],
        "content_length": len(str(message.get("content") or "")) if isinstance(message, dict) else 0,
        "reasoning_content_length": len(str(message.get("reasoning_content") or "")) if isinstance(message, dict) else 0,
    }


def _response_text(response: requests.Response) -> str:
    text = getattr(response, "text", "")
    return str(text)[:1000] if text else "<empty response body>"


def _retry_delay(attempt: int) -> float:
    return min(2.0, 0.5 * attempt)


def _failure_response(
    request: LLMRequest,
    provider: str,
    model: str,
    error: str,
    attempts: int,
    metadata: dict[str, Any] | None = None,
) -> LLMResponse:
    response_metadata = {"attempt_count": attempts, **(metadata or {})}
    return LLMResponse(
        request_id=request.request_id,
        provider=provider,
        model=request.model or model,
        content="",
        success=False,
        error=f"{error} (attempts={attempts})",
        metadata=response_metadata,
        timestamp=utc_now_str(),
    )


def _observable_generate(self: OpenAICompatibleLLMClient, request: LLMRequest) -> LLMResponse:
    """Generate with stable retries and machine-readable failure diagnostics."""
    started = time.perf_counter()
    if not self.api_key or not self.base_url:
        return _diagnostic_failure(
            request, self, "API key or base URL is missing", 0, "configuration_missing",
            duration_ms=(time.perf_counter() - started) * 1000,
        )
    url = self.base_url.rstrip("/") + "/chat/completions"
    body: dict[str, Any] = {
        "model": request.model or self.model,
        "messages": [{"role": m.role, "content": m.content, **({"name": m.name} if m.name else {})} for m in request.messages],
        "temperature": request.temperature, "max_tokens": request.max_tokens,
    }
    if request.response_format == "json":
        body["response_format"] = {"type": "json_object"}
    headers = {
        "Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json",
        "Accept": "application/json", "User-Agent": "H-MARS/0.1", "Connection": "close",
    }
    last_error = "Unknown LLM request error"
    last_category = "request_error"
    for attempt in range(1, self.max_retries + 1):
        try:
            response = requests.post(url, json=body, headers=headers, timeout=self.timeout)
            status = int(getattr(response, "status_code", 200) or 200)
            if status >= 400:
                body_text = _response_text(response)
                category, retryable = _classify_http_failure(status, body_text)
                last_error = f"HTTP {status}: {body_text}"
                last_category = category
                if retryable and attempt < self.max_retries:
                    time.sleep(_retry_delay(attempt)); continue
                return _diagnostic_failure(request, self, last_error, attempt, category, status, retryable, (time.perf_counter()-started)*1000)
            try:
                data = response.json()
            except Exception as exc:
                last_error = f"Invalid JSON response: {type(exc).__name__}: {exc}"
                last_category = "invalid_response_json"
                if attempt < self.max_retries:
                    time.sleep(_retry_delay(attempt)); continue
                return _diagnostic_failure(request, self, last_error, attempt, last_category, status, False, (time.perf_counter()-started)*1000)
            content = _extract_content(data)
            if not content:
                return _diagnostic_failure(
                    request, self, "Empty assistant content in chat completion response", attempt,
                    "empty_response", status, False, (time.perf_counter()-started)*1000,
                    {"error_type": "empty_content", "finish_reason": _finish_reason(data),
                     "response_id": data.get("id"), "response_model": data.get("model"),
                     "raw_response_preview": _safe_raw_preview(data),
                     "reasoning_content_preview": _reasoning_preview(data)},
                )
            usage_data = data.get("usage", {})
            return LLMResponse(
                request_id=request.request_id, provider=self.provider, model=request.model or self.model,
                content=content, success=True,
                usage=LLMUsage(prompt_tokens=int(usage_data.get("prompt_tokens", 0) or 0), completion_tokens=int(usage_data.get("completion_tokens", 0) or 0), total_tokens=int(usage_data.get("total_tokens", 0) or 0)),
                raw_response={"id": data.get("id"), "model": data.get("model"), "finish_reason": _finish_reason(data)},
                metadata={"attempt_count": attempt, "error_type": None, "error_category": None,
                          "http_status_code": status, "timeout_seconds": self.timeout,
                          "retryable": False, "finish_reason": _finish_reason(data),
                          "response_id": data.get("id"), "response_model": data.get("model"),
                          "duration_ms": (time.perf_counter()-started)*1000},
                timestamp=utc_now_str(),
            )
        except requests.Timeout as exc:
            last_error = f"Timeout: {exc}"; last_category = "timeout"
        except requests.ConnectionError as exc:
            last_error = f"ConnectionError: {exc}"; last_category = "connection_error"
        except requests.RequestException as exc:
            last_error = f"RequestException: {exc}"; last_category = "network_request_error"
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"; last_category = "unexpected_client_error"
        if attempt < self.max_retries and last_category in {"timeout", "connection_error", "network_request_error"}:
            time.sleep(_retry_delay(attempt)); continue
        break
    return _diagnostic_failure(request, self, last_error, attempt, last_category, None, last_category in {"timeout", "connection_error", "network_request_error"}, (time.perf_counter()-started)*1000)


def _classify_http_failure(status: int, body: str) -> tuple[str, bool]:
    text = body.lower()
    if status in {401, 403}: return "authentication_error", False
    if status == 429: return "rate_limited", True
    if status == 413 or any(token in text for token in ["context length", "context_length", "too many tokens", "maximum context"]): return "context_too_large", False
    if any(token in text for token in ["content filter", "safety policy", "safety_policy", "moderation"]): return "safety_policy_rejected", False
    if 500 <= status: return "provider_server_error", True
    if status in {400, 404, 405, 422}: return "invalid_request", False
    return "http_error", False


def _diagnostic_failure(
    request: LLMRequest, client: OpenAICompatibleLLMClient, error: str, attempts: int,
    category: str, status: int | None = None, retryable: bool = False,
    duration_ms: float = 0.0, extra: dict[str, Any] | None = None,
) -> LLMResponse:
    metadata = {
        "attempt_count": attempts, "error_type": (extra or {}).get("error_type", category),
        "error_category": category, "error_message": error, "http_status_code": status,
        "timeout_seconds": client.timeout, "retryable": retryable, "duration_ms": duration_ms,
        **(extra or {}),
    }
    return LLMResponse(request_id=request.request_id, provider=client.provider, model=request.model or client.model,
                       content="", success=False, error=f"{error} (attempts={attempts})",
                       metadata=metadata, timestamp=utc_now_str())


# Preserve the public client API while replacing only its transport behavior.
OpenAICompatibleLLMClient._generate = _observable_generate
