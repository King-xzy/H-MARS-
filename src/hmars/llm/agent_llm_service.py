"""Agent-facing LLM service using prompts, clients, parsing, and traces."""

from __future__ import annotations

import hashlib
import json
import uuid
from typing import Any

from hmars.core.models import SchedulePlan
from hmars.llm.base_client import BaseLLMClient
from hmars.llm.client_factory import LLMClientFactory
from hmars.llm.mock_client import MockLLMClient
from hmars.llm.prompt_manager import PromptManager
from hmars.llm.schemas import LLMMessage, LLMRequest, LLMResponse
from hmars.llm.structured_output import parse_json_response
from hmars.llm.trace_logger import LLMTraceLogger
from hmars.rag.serialization import to_jsonable


DEFAULT_AGENT_TOKEN_BUDGETS: dict[str, dict[str, int]] = {
    "dispatcher": {"default": 2048, "retry": 3072, "maximum": 4096},
    "optimization_advisor": {"default": 3072, "retry": 4096, "maximum": 6144},
    "judge": {"default": 2048, "retry": 3072, "maximum": 4096},
    "order_priority": {"default": 1280, "retry": 2048, "maximum": 3072},
    "robot_resource": {"default": 1280, "retry": 2048, "maximum": 3072},
    "traffic_safety": {"default": 1280, "retry": 2048, "maximum": 3072},
    "charging_resource": {"default": 1280, "retry": 2048, "maximum": 3072},
    "rule_rag": {"default": 1280, "retry": 2048, "maximum": 3072},
    "report": {"default": 1536, "retry": 2048, "maximum": 3072},
}


class AgentLLMService:
    """High-level LLM operations for H-MARS agents."""

    def __init__(
        self,
        client: BaseLLMClient | None = None,
        prompt_manager: PromptManager | None = None,
        trace_logger: LLMTraceLogger | None = None,
        fallback_to_mock: bool = True,
        require_real_api: bool = False,
        execution_mode: str = "full",
        max_retry: int = 2,
        token_budgets: dict[str, dict[str, int]] | None = None,
    ):
        """Create service with mock defaults."""

        self.client = client or LLMClientFactory.create()
        self.prompt_manager = prompt_manager or PromptManager.create_default()
        self.trace_logger = trace_logger or LLMTraceLogger()
        self.fallback_to_mock = fallback_to_mock
        self.require_real_api = require_real_api
        self.execution_mode = execution_mode
        self.max_retry = max(0, int(max_retry))
        self.token_budgets = _merge_token_budgets(token_budgets)
        self.last_error: str | None = None

    def explain_judge_decision(
        self,
        best_plan: SchedulePlan,
        game_summary: dict,
        a2a_opinions: list | None = None,
        rule_summary: dict | None = None,
    ) -> dict:
        """Use judge prompt and parse structured decision JSON."""

        response = self.run_prompt(
            "judge",
            {
                "best_plan": _compact(best_plan),
                "game_summary": _compact(game_summary),
                "rule_summary": _compact(rule_summary or {}),
                "a2a_opinions": _compact(a2a_opinions or []),
                "candidate_plans": _compact([to_jsonable(best_plan)]),
                "agent_votes": _compact(a2a_opinions or []),
                "debate_arguments": [],
                "optimization_history": [],
            },
            response_format="json",
            metadata={
                "agent_name": "JudgeAgent",
                "best_plan_id": best_plan.plan_id,
                "best_score": game_summary.get("best_score", best_plan.metrics.get("game_total_score", 0)),
                "rule_violation_count": best_plan.metrics.get("rule_violation_count", 0),
                "rule_critical_violation_count": best_plan.metrics.get("rule_critical_violation_count", 0),
            },
        )
        parsed = parse_json_response(response.content) if response.success else None
        if parsed and parsed.success and parsed.data:
            return parsed.data
        return {
            "decision": "manual_review",
            "selected_plan_id": best_plan.plan_id,
            "reason": response.error or "LLM JSON parsing failed; fallback decision returned.",
            "key_strengths": [],
            "key_risks": ["llm_response_unavailable"],
            "recommended_actions": ["manual_review"],
        }

    def generate_report_summary(
        self,
        best_plan: SchedulePlan,
        game_summary: dict,
        rule_summary: dict | None = None,
        a2a_summary: dict | None = None,
    ) -> str:
        """Generate markdown report summary."""

        response = self.run_prompt(
            "report",
            {
                "best_plan": _compact(best_plan),
                "game_summary": _compact(game_summary),
                "rule_summary": _compact(rule_summary or {}),
                "a2a_summary": _compact(a2a_summary or {}),
            },
            response_format="markdown",
            metadata={
                "agent_name": "ReportAgent",
                "best_plan_id": best_plan.plan_id,
                "best_score": game_summary.get("best_score", best_plan.metrics.get("game_total_score", 0)),
                "rule_compliance_score": best_plan.metrics.get("rule_compliance_score", "unknown"),
            },
        )
        return response.content if response.success and response.content else f"LLM report unavailable: {response.error}"

    def explain_rule_compliance(self, rule_summary: dict, violations: list | None = None) -> dict:
        """Generate rule compliance explanation with fallback structure."""

        response = self.run_prompt(
            "rule_rag",
            {"rule_summary": _compact(rule_summary), "violations": _compact(violations or [])},
            response_format="json",
            metadata={"agent_name": "RuleRAGAgent"},
        )
        parsed = parse_json_response(response.content) if response.success else None
        if parsed and parsed.success and parsed.data:
            return parsed.data
        return {
            "decision": "review_rules",
            "reason": response.content or response.error or "Rule compliance explanation unavailable.",
            "recommended_actions": ["review_rule_violations"],
        }

    def run_prompt(
        self,
        prompt_name: str,
        variables: dict,
        response_format: str = "text",
        metadata: dict | None = None,
    ) -> LLMResponse:
        """Render and run a prompt, recording a trace."""

        metadata = {
            **(metadata or {}),
            "context_hash": _stable_hash(to_jsonable(variables)),
            "trace_hash_algorithm": "sha256",
        }
        try:
            messages = self.prompt_manager.render(prompt_name, variables)
            request = self._build_request(prompt_name, messages, response_format, metadata, retry_count=0)
            if self.execution_mode == "fast" and prompt_name != "optimization_advisor":
                return self._fast_fallback(request)
            response = self.client.generate(request)
            self.trace_logger.add_record(request, response)
            if self._is_empty_content(response) and not isinstance(self.client, MockLLMClient):
                response = self._retry_empty_content(prompt_name, variables, response_format, metadata)
            if not response.success:
                self.last_error = response.error
            if (
                not response.success
                and not isinstance(self.client, MockLLMClient)
                and self.fallback_to_mock
                and not self.require_real_api
            ):
                fallback = MockLLMClient()
                request.model = fallback.model
                response = fallback.generate(request)
                response.metadata["fallback_from_provider"] = self.client.provider
                response.metadata["fallback_reason"] = self.last_error
                response.metadata["execution_mode"] = self.execution_mode
                self.trace_logger.add_record(request, response)
            return response
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            fallback_request = LLMRequest(
                request_id=str(uuid.uuid4()),
                model=self.client.model,
                messages=[],
                response_format=response_format,
                metadata={"prompt_name": prompt_name, **metadata},
            )
            fallback_response = LLMResponse(
                request_id=fallback_request.request_id,
                provider=self.client.provider,
                model=self.client.model,
                content="",
                success=False,
                error=self.last_error,
            )
            if not isinstance(self.client, MockLLMClient) and self.fallback_to_mock and not self.require_real_api:
                fallback = MockLLMClient()
                fallback_request.model = fallback.model
                fallback_response = fallback.generate(fallback_request)
                fallback_response.metadata["fallback_from_provider"] = self.client.provider
                fallback_response.metadata["fallback_reason"] = self.last_error
            self.trace_logger.add_record(fallback_request, fallback_response)
            return fallback_response

    def _fast_fallback(self, request: LLMRequest) -> LLMResponse:
        """Use deterministic agent output for non-critical prompts in fast mode."""

        fallback = MockLLMClient()
        request.model = fallback.model
        response = fallback.generate(request)
        response.metadata.update(
            {
                "fallback_from_provider": self.client.provider,
                "fallback_reason": "fast_mode_noncritical_prompt",
                "execution_mode": self.execution_mode,
                "final_result_source": "fast_local",
            }
        )
        self.trace_logger.add_record(request, response)
        return response

    def _build_request(
        self,
        prompt_name: str,
        messages: list[LLMMessage],
        response_format: str,
        metadata: dict[str, Any],
        retry_count: int,
        retry_strategy: str = "none",
        max_tokens_override: int | None = None,
        retry_reason: str | None = None,
    ) -> LLMRequest:
        """Build one traceable LLM request."""

        default_tokens = self.token_budgets.get(prompt_name, {}).get("default", 1536)
        requested_tokens = _positive_int(metadata.get("max_tokens"), default_tokens)
        max_tokens = _positive_int(max_tokens_override, requested_tokens)
        request_metadata = {
            "prompt_name": prompt_name,
            **metadata,
            "prompt_hash": _stable_hash(
                [
                    {
                        "role": message.role,
                        "name": message.name,
                        "content": message.content,
                    }
                    for message in messages
                ]
            ),
            "retry_count": retry_count,
            "retry_strategy": retry_strategy,
            "retry_reason": retry_reason,
            "request_max_tokens": max_tokens,
            "requested_model": self.client.model,
        }
        return LLMRequest(
            request_id=str(uuid.uuid4()),
            model=self.client.model,
            messages=messages,
            temperature=0.1 if response_format == "json" else 0.2,
            max_tokens=max_tokens,
            response_format=response_format,
            metadata=request_metadata,
        )

    def token_schedule(self, prompt_name: str, metadata: dict[str, Any] | None = None) -> tuple[int, int, int]:
        """Return initial, expanded, and maximum budgets for one prompt."""

        metadata = metadata or {}
        configured = self.token_budgets.get(prompt_name, {})
        configured_default = configured.get("default", 1536)
        explicit = metadata.get("max_tokens")
        initial = _positive_int(explicit, configured_default)
        if explicit is not None:
            expanded = max(_scaled_token_budget(initial, 1.5), configured.get("retry", initial))
            maximum = max(_scaled_token_budget(initial, 2.0), configured.get("maximum", expanded), expanded)
        else:
            expanded = max(configured.get("retry", initial), initial)
            maximum = max(configured.get("maximum", expanded), expanded)
        return initial, expanded, maximum

    def _retry_empty_content(
        self,
        prompt_name: str,
        variables: dict,
        response_format: str,
        metadata: dict[str, Any],
    ) -> LLMResponse:
        """Retry empty-content responses once with original prompt and once simplified."""

        self.last_error = "Empty assistant content in chat completion response"
        original_messages = self.prompt_manager.render(prompt_name, variables)
        retry_request = self._build_request(
            prompt_name,
            _force_non_empty_messages(original_messages),
            response_format,
            metadata,
            retry_count=1,
            retry_strategy="force_non_empty_original_prompt",
        )
        if self.max_retry <= 0:
            return LLMResponse(
                request_id=retry_request.request_id,
                provider=self.client.provider,
                model=self.client.model,
                content="",
                success=False,
                error=self.last_error,
                metadata={"retry_count": 0, "retry_strategy": "disabled"},
            )
        retry_response = self.client.generate(retry_request)
        self.trace_logger.add_record(retry_request, retry_response)
        if not self._is_empty_content(retry_response):
            return retry_response

        if self.max_retry == 1:
            return retry_response
        simplified_request = self._build_request(
            prompt_name,
            _simplified_non_empty_messages(prompt_name, variables),
            response_format,
            metadata,
            retry_count=2,
            retry_strategy="simplified_non_empty_prompt",
        )
        simplified_response = self.client.generate(simplified_request)
        self.trace_logger.add_record(simplified_request, simplified_response)
        return simplified_response

    @staticmethod
    def _is_empty_content(response: LLMResponse) -> bool:
        """Return whether a response failed because the provider returned empty content."""

        return response.metadata.get("error_type") == "empty_content" or "Empty assistant content" in str(response.error or "")


def _compact(value: Any, max_chars: int = 4000) -> str:
    text = str(to_jsonable(value))
    return text if len(text) <= max_chars else text[:max_chars] + "...<truncated>"


def _stable_hash(value: Any) -> str:
    """Return a deterministic SHA-256 digest without persisting prompt contents."""

    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _force_non_empty_messages(messages: list[LLMMessage]) -> list[LLMMessage]:
    """Append a non-empty-output instruction to the existing prompt."""

    if not messages:
        return messages
    copied = [message.model_copy(deep=True) for message in messages]
    copied[-1].content += (
        "\n\n重要：上一次响应为空。请务必输出非空内容。"
        "如果证据不足，也必须输出简短 JSON，不要返回空消息。"
    )
    return copied


def _simplified_non_empty_messages(prompt_name: str, variables: dict) -> list[LLMMessage]:
    """Build a short fallback prompt for providers that returned empty content."""

    context = _compact(variables, max_chars=1800)
    agent_name = str(variables.get("agent_name") or _agent_name_from_prompt(prompt_name))
    return [
        LLMMessage(
            role="system",
            content=(
                f"你是 H-MARS 的 {agent_name}。请根据给定调度上下文，用中文输出简短意见。"
                "必须输出非空内容，不要只返回空消息。不能编造未提供的数据。"
            ),
        ),
        LLMMessage(
            role="user",
            content=(
                f"调度上下文摘要：{context}\n"
                '请输出 JSON：{"agent_name":"'
                + agent_name
                + '","position":"support","reason":"一句话说明判断","confidence":0.8,'
                '"key_findings":[],"risks":[],"recommendations":[],"evidence_used":[]}'
            ),
        ),
    ]


def _agent_name_from_prompt(prompt_name: str) -> str:
    mapping = {
        "dispatcher": "DispatcherAgent",
        "order_priority": "OrderPriorityAgent",
        "robot_resource": "RobotResourceAgent",
        "traffic_safety": "TrafficSafetyAgent",
        "charging_resource": "ChargingResourceAgent",
        "rule_rag": "RuleRAGAgent",
        "judge": "JudgeAgent",
        "report": "ReportAgent",
        "optimization_advisor": "LLMOptimizationAdvisor",
    }
    return mapping.get(prompt_name, prompt_name)


def _stable_run_prompt(
    self: AgentLLMService,
    prompt_name: str,
    variables: dict,
    response_format: str = "text",
    metadata: dict | None = None,
) -> LLMResponse:
    """Run one prompt with bounded context and reason-aware recovery."""
    metadata = dict(metadata or {})
    sanitized, context_meta = _sanitize_prompt_variables(variables, self.execution_mode)
    metadata.update(context_meta)
    metadata.update({
        "execution_mode": self.execution_mode,
        "timeout_seconds": getattr(self.client, "timeout", None),
        "context_hash": _stable_hash(to_jsonable(sanitized)),
        "context_original_hash": _stable_hash(to_jsonable(variables)),
        "trace_hash_algorithm": "sha256",
    })
    request: LLMRequest | None = None
    try:
        messages = self.prompt_manager.render(prompt_name, sanitized)
        request = self._build_request(prompt_name, messages, response_format, metadata, retry_count=0)
        if self.execution_mode == "fast" and prompt_name != "optimization_advisor":
            return self._fast_fallback(request)
        # fast_real keeps the compact context/one-round optimization policy,
        # but every Agent still uses the configured real API. This makes the
        # multi-agent opinions and final report genuinely model-backed.
        token_schedule = self.token_schedule(prompt_name, metadata)
        response = _validate_structured_response(self.client.generate(request), response_format, prompt_name)
        _mark_real_result_source(response)
        self.trace_logger.add_record(request, response)

        # Reasoning models can spend the whole completion budget before writing
        # assistant.content. Recover with progressively larger budgets instead
        # of repeating the same 512-token request.
        token_retry_count = 0
        while (
            _is_token_limit_response(response)
            and not isinstance(self.client, MockLLMClient)
            and token_retry_count < min(self.max_retry, 2)
        ):
            token_retry_count += 1
            retry_request = self._build_request(
                prompt_name,
                _force_non_empty_messages(messages),
                response_format,
                metadata,
                retry_count=token_retry_count,
                retry_strategy="increase_token_budget",
                max_tokens_override=token_schedule[token_retry_count],
                retry_reason="token_limit",
            )
            response = _validate_structured_response(
                self.client.generate(retry_request), response_format, prompt_name
            )
            _mark_real_result_source(response)
            self.trace_logger.add_record(retry_request, response)
            request = retry_request

        if (
            self._is_empty_content(response)
            and not _is_token_limit_response(response)
            and not isinstance(self.client, MockLLMClient)
            and self.max_retry > 0
        ):
            retry_request = self._build_request(
                prompt_name, _force_non_empty_messages(messages), response_format, metadata,
                retry_count=token_retry_count + 1,
                retry_strategy="force_non_empty_once",
                max_tokens_override=token_schedule[min(token_retry_count + 1, 2)],
                retry_reason="empty_content",
            )
            response = _validate_structured_response(
                self.client.generate(retry_request), response_format, prompt_name
            )
            _mark_real_result_source(response)
            self.trace_logger.add_record(retry_request, response)
            request = retry_request

        if (
            _is_structured_output_failure(response)
            and not _is_token_limit_response(response)
            and not isinstance(self.client, MockLLMClient)
            and self.max_retry > 0
        ):
            repair_request = self._build_request(
                prompt_name,
                _json_repair_messages(messages, response.content, response.error),
                response_format,
                metadata,
                retry_count=token_retry_count + 1,
                retry_strategy="repair_structured_json",
                max_tokens_override=token_schedule[2],
                retry_reason="json_repair",
            )
            response = _validate_structured_response(
                self.client.generate(repair_request), response_format, prompt_name
            )
            _mark_real_result_source(response)
            self.trace_logger.add_record(repair_request, response)
            request = repair_request
        if not response.success:
            self.last_error = response.error
        if not response.success and not isinstance(self.client, MockLLMClient) and self.fallback_to_mock and not self.require_real_api:
            fallback = MockLLMClient()
            fallback_request = request.model_copy(deep=True)
            fallback_request.model = fallback.model
            fallback_response = fallback.generate(fallback_request)
            fallback_response.metadata.update({
                "fallback_from_provider": self.client.provider,
                "fallback_reason": self.last_error,
                "fallback_error_category": response.metadata.get("error_category"),
                "fallback_http_status_code": response.metadata.get("http_status_code"),
                "execution_mode": self.execution_mode,
                "final_result_source": "mock_fallback",
                "requested_model": request.metadata.get("requested_model", self.client.model),
            })
            self.trace_logger.add_record(fallback_request, fallback_response)
            return fallback_response
        response.metadata.setdefault("execution_mode", self.execution_mode)
        response.metadata.setdefault("final_result_source", "real_api" if response.provider == "openai_compatible" and response.success else "mock_local" if response.provider == "mock" else response.provider)
        return response
    except Exception as exc:
        self.last_error = f"{type(exc).__name__}: {exc}"
        fallback_request = request or LLMRequest(
            request_id=str(uuid.uuid4()), model=self.client.model, messages=[],
            response_format=response_format,
            metadata={"prompt_name": prompt_name, **metadata},
        )
        failure = LLMResponse(
            request_id=fallback_request.request_id, provider=self.client.provider, model=self.client.model,
            content="", success=False, error=self.last_error,
            metadata={"error_category": "prompt_or_service_error", "execution_mode": self.execution_mode},
        )
        self.trace_logger.add_record(fallback_request, failure)
        if not isinstance(self.client, MockLLMClient) and self.fallback_to_mock and not self.require_real_api:
            fallback = MockLLMClient(); fallback_request.model = fallback.model
            result = fallback.generate(fallback_request)
            result.metadata.update({"fallback_from_provider": self.client.provider, "fallback_reason": self.last_error,
                                    "execution_mode": self.execution_mode, "final_result_source": "mock_fallback"})
            self.trace_logger.add_record(fallback_request, result)
            return result
        return failure


def _sanitize_prompt_variables(variables: dict[str, Any], mode: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Bound prompt context without changing scheduling state or stored artifacts."""
    limit = 6000 if mode in {"fast", "fast_real"} else 12000
    excluded_keys = {
        "path", "paths", "route", "routes", "map", "warehouse_map", "grid",
        "frames", "reservations", "robot_paths", "historical_paths", "replanned_paths",
    }
    original_text = str(to_jsonable(variables))
    budget = [limit]

    def sanitize(value: Any, depth: int = 0) -> Any:
        if budget[0] <= 0:
            return "<context-truncated>"
        if depth > 6:
            return "<max-depth>"
        if isinstance(value, str):
            cap = min(2500 if mode in {"full", "full_real"} else 1200, budget[0])
            text = value if len(value) <= cap else value[:cap] + "...<truncated>"
            budget[0] -= len(text)
            return text
        if isinstance(value, dict):
            max_items = 50 if mode in {"full", "full_real"} else 24
            result = {
                str(key): (
                    f"<omitted:{str(key)}>"
                    if str(key).strip().lower() in excluded_keys
                    else sanitize(item, depth + 1)
                )
                for key, item in list(value.items())[:max_items]
            }
            if len(value) > max_items: result["_truncated_items"] = len(value) - max_items
            return result
        if isinstance(value, (list, tuple, set)):
            values = list(value); max_items = 40 if mode in {"full", "full_real"} else 18
            result = [sanitize(item, depth + 1) for item in values[:max_items]]
            if len(values) > max_items: result.append(f"<{len(values)-max_items} items truncated>")
            return result
        text = str(value); budget[0] -= len(text)
        return value

    sanitized = sanitize(variables)
    sanitized_text = str(to_jsonable(sanitized))
    return sanitized, {
        "context_original_char_count": len(original_text),
        "context_char_count": len(sanitized_text),
        "context_truncated": len(sanitized_text) < len(original_text),
        "context_limit": limit,
    }


def _validate_structured_response(
    response: LLMResponse,
    response_format: str,
    prompt_name: str | None = None,
) -> LLMResponse:
    if not response.success or response_format != "json":
        return response
    parsed = parse_json_response(response.content)
    if parsed.success and parsed.data is not None:
        schema_error = _structured_schema_error(prompt_name, parsed.data)
        if not schema_error:
            if parsed.repaired:
                response.metadata["json_repaired_locally"] = True
            return response
        metadata = {
            **response.metadata,
            "error_type": "structured_schema_failure",
            "error_category": "structured_schema_failure",
            "schema_error": schema_error,
            "raw_content_preview": response.content[:500],
        }
        return response.model_copy(
            update={"success": False, "error": f"Structured schema failure: {schema_error}", "metadata": metadata}
        )
    metadata = {**response.metadata, "error_type": "json_parse_failure", "error_category": "json_parse_failure",
                "parse_error": parsed.error, "raw_content_preview": response.content[:500]}
    return response.model_copy(update={"success": False, "error": f"JSON parse failure: {parsed.error}", "metadata": metadata})


def _merge_token_budgets(configured: dict[str, dict[str, int]] | None) -> dict[str, dict[str, int]]:
    """Merge validated runtime budgets over safe Agent defaults."""

    merged = {name: dict(values) for name, values in DEFAULT_AGENT_TOKEN_BUDGETS.items()}
    for prompt_name, raw in (configured or {}).items():
        if not isinstance(raw, dict):
            continue
        current = merged.setdefault(str(prompt_name), {"default": 1536, "retry": 2048, "maximum": 3072})
        for key in ("default", "retry", "maximum"):
            parsed = _positive_int(raw.get(key), current.get(key, 1536))
            current[key] = parsed
        current["retry"] = max(current["default"], current["retry"])
        current["maximum"] = max(current["retry"], current["maximum"])
    return merged


def _positive_int(value: Any, default: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return int(default)
    return parsed if parsed > 0 else int(default)


def _scaled_token_budget(value: int, factor: float) -> int:
    return max(value + 1, int(round(value * factor)))


def _is_token_limit_response(response: LLMResponse) -> bool:
    return str(response.metadata.get("finish_reason") or "").lower() == "length"


def _is_structured_output_failure(response: LLMResponse) -> bool:
    return response.metadata.get("error_category") in {
        "json_parse_failure",
        "structured_schema_failure",
    }


def _mark_real_result_source(response: LLMResponse) -> None:
    if response.provider == "openai_compatible" and response.success:
        response.metadata.setdefault("final_result_source", "real_api")


def _json_repair_messages(
    messages: list[LLMMessage],
    invalid_content: str,
    validation_error: str | None,
) -> list[LLMMessage]:
    """Ask the provider to repair one invalid structured response."""

    copied = [message.model_copy(deep=True) for message in messages]
    copied.append(
        LLMMessage(
            role="user",
            content=(
                "上一次输出不是可接受的严格 JSON。请只返回修复后的 JSON 对象，不要输出 Markdown 或解释。\n"
                f"校验错误：{str(validation_error or 'unknown')[:500]}\n"
                f"待修复输出：{str(invalid_content or '<empty>')[:2500]}"
            ),
        )
    )
    return copied


def _structured_schema_error(prompt_name: str | None, data: dict[str, Any]) -> str | None:
    """Validate the runtime contract for Judge and OptimizationAdvisor JSON."""

    if prompt_name not in {"judge", "optimization_advisor"}:
        return None
    required_top_level = (
        {"decision", "selected_plan_id"}
        if prompt_name == "judge"
        else {"target_plan_id", "optimization_directives"}
    )
    missing_top_level = sorted(key for key in required_top_level if key not in data)
    if missing_top_level:
        return f"missing top-level fields: {missing_top_level}"
    if prompt_name == "judge" and not any(
        key in data for key in ("optimization_directives", "optimization_actions")
    ):
        return "missing top-level fields: ['optimization_actions', 'optimization_directives']"
    directives = data.get("optimization_directives", [])
    if not isinstance(directives, list):
        return "optimization_directives must be a list"
    required_directive = {"agent", "target", "parameter", "operation", "value", "reason", "confidence"}
    for index, directive in enumerate(directives):
        if not isinstance(directive, dict):
            return f"optimization_directives[{index}] must be an object"
        missing = sorted(required_directive - set(directive))
        if missing:
            return f"optimization_directives[{index}] missing fields: {missing}"
    if prompt_name == "judge":
        actions = data.get("optimization_actions", [])
        if not isinstance(actions, list):
            return "optimization_actions must be a list"
        for index, action in enumerate(actions):
            if not isinstance(action, dict):
                return f"optimization_actions[{index}] must be an object"
            # Legacy Judge payloads used optimization_actions for parameter
            # directives.  Accept them at the boundary; Agent/Judge
            # normalization immediately moves them to the canonical array.
            required = (
                {"agent", "action_type", "reason", "confidence"}
                if action.get("action_type")
                else required_directive
            )
            missing = sorted(required - set(action))
            if missing:
                return f"optimization_actions[{index}] missing fields: {missing}"
    return None


# Keep callers and prompt methods unchanged; only execution policy is replaced.
AgentLLMService.run_prompt = _stable_run_prompt
