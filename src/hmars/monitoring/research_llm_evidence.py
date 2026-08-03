"""Fail-closed evidence validation for formal real-LLM research runs.

The dashboard-facing LLM source summary is intentionally not sufficient for a
research result.  This module binds every enabled subject to its final trace
and validates the provider, model, run, token, hash, and response-format
contracts without reading credentials or contacting an external service.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any


REAL_RUN_MODES = frozenset({"fast_real", "full_real"})

ROLE_TO_AGENT = {
    "dispatcher": "DispatcherAgent",
    "order_priority": "OrderPriorityAgent",
    "robot_resource": "RobotResourceAgent",
    "traffic_safety": "TrafficSafetyAgent",
    "charging_resource": "ChargingResourceAgent",
    "rule_compliance": "RuleRAGAgent",
    "rule_rag": "RuleRAGAgent",
    "judge": "JudgeAgent",
    "report": "ReportAgent",
}

AGENT_TO_ROLE = {
    "DispatcherAgent": "dispatcher",
    "OrderPriorityAgent": "order_priority",
    "RobotResourceAgent": "robot_resource",
    "TrafficSafetyAgent": "traffic_safety",
    "ChargingResourceAgent": "charging_resource",
    "RuleRAGAgent": "rule_compliance",
    "JudgeAgent": "judge",
    "ReportAgent": "report",
}

ALL_AGENT_NAMES = tuple(AGENT_TO_ROLE)
ADVISOR_NAME = "LLMOptimizationAdvisor"

EXPECTED_RESPONSE_FORMAT = {
    **{agent: "json" for agent in ALL_AGENT_NAMES},
    "ReportAgent": "markdown",
    ADVISOR_NAME: "json",
}

_SHA256_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")
_REAL_SOURCE = "real_api"
_FALLBACK_SOURCES = frozenset(
    {
        "mock",
        "mock_local",
        "mock_fallback",
        "fast_local",
        "algorithmic_advisor",
    }
)
_SUCCESS_TERMINAL_REASONS = frozenset(
    {"stop", "completed", "complete", "success", "end_turn"}
)


def validate_research_llm_evidence(
    workflow: Mapping[str, Any],
    run_mode: str,
    *,
    configured_treatment: Mapping[str, Any] | Any | None = None,
    expected_run_id: str | None = None,
    expected_provider: str | None = None,
    expected_model: str | None = None,
) -> dict[str, Any]:
    """Validate trace-level evidence for one formal real-LLM workflow.

    Intermediate provider failures are retained in ``attempts`` and are
    accepted when a later real trace for the same subject terminates
    successfully.  A fallback/mock trace is never accepted as real evidence.
    In a real mode, omitted expected provider/model values must be available in
    workflow metadata; they are not inferred from the traces being audited.
    """

    workflow_dict = dict(workflow) if isinstance(workflow, Mapping) else {}
    metadata = _mapping(workflow_dict.get("metadata"))
    treatment = _resolve_treatment(configured_treatment, metadata)
    real_run_required = str(run_mode) in REAL_RUN_MODES

    identity_errors: list[str] = []
    resolved_run_id = _resolve_run_id(
        workflow_dict,
        metadata,
        expected_run_id,
        identity_errors,
    )
    resolved_provider = _resolve_identity(
        "provider",
        expected_provider,
        _first_text(
            metadata.get("llm_provider_actual"),
            metadata.get("llm_provider"),
        ),
        real_run_required,
        identity_errors,
    )
    resolved_model = _resolve_identity(
        "model",
        expected_model,
        _first_text(metadata.get("llm_model"), metadata.get("model")),
        real_run_required,
        identity_errors,
    )

    required_agents, treatment_errors = _required_agents(treatment)
    advisor_required = _advisor_required(treatment)
    required_subjects = list(required_agents)
    if advisor_required:
        required_subjects.append(ADVISOR_NAME)

    raw_traces = workflow_dict.get("llm_traces")
    traces = (
        [dict(item) for item in raw_traces if isinstance(item, Mapping)]
        if isinstance(raw_traces, Sequence)
        and not isinstance(raw_traces, (str, bytes, bytearray))
        else []
    )
    traces_by_subject: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    unbound_traces: list[dict[str, Any]] = []
    for trace_index, trace in enumerate(traces):
        trace_metadata = _mapping(trace.get("metadata"))
        subject = _text(trace_metadata.get("agent_name"))
        if not subject:
            unbound_traces.append(
                _attempt_evidence(trace, trace_index, expected_subject=None)
            )
            continue
        traces_by_subject.setdefault(subject, []).append((trace_index, trace))

    subject_evidence: dict[str, dict[str, Any]] = {}
    missing_subjects: list[str] = []
    contract_failures: list[dict[str, Any]] = []
    recovered_failures: list[dict[str, Any]] = []
    unrecovered_failures: list[dict[str, Any]] = []
    retries: list[dict[str, Any]] = []
    fallback_or_mock_traces: list[dict[str, Any]] = []

    for subject in required_subjects:
        records = traces_by_subject.get(subject, [])
        evidence = _validate_subject(
            subject,
            records,
            resolved_run_id=resolved_run_id,
            resolved_provider=resolved_provider,
            resolved_model=resolved_model,
        )
        subject_evidence[subject] = evidence
        if not records:
            missing_subjects.append(subject)
        contract_failures.extend(evidence["contract_failures"])
        recovered_failures.extend(evidence["recovered_failures"])
        unrecovered_failures.extend(evidence["unrecovered_failures"])
        retries.extend(evidence["retries"])
        fallback_or_mock_traces.extend(evidence["fallback_or_mock_traces"])

    required_set = set(required_subjects)
    known_set = set(ALL_AGENT_NAMES) | {ADVISOR_NAME}
    unexpected_subjects = sorted(set(traces_by_subject) - required_set)
    unexpected_disabled_subjects = sorted(
        subject for subject in unexpected_subjects if subject in known_set
    )
    unknown_subjects = sorted(
        subject for subject in unexpected_subjects if subject not in known_set
    )
    for subject in unexpected_subjects:
        for trace_index, trace in traces_by_subject[subject]:
            attempt = _attempt_evidence(trace, trace_index, expected_subject=subject)
            if _is_fallback_or_mock(trace):
                fallback_or_mock_traces.append(attempt)

    source_binding_errors = _validate_source_bindings(
        workflow_dict,
        metadata,
        required_agents,
        advisor_required,
        subject_evidence,
    )
    if unbound_traces:
        contract_failures.extend(
            {
                "subject": None,
                "trace_index": item["trace_index"],
                "errors": ["missing_agent_name"],
            }
            for item in unbound_traces
        )

    all_required_valid = bool(required_subjects) and all(
        subject_evidence[subject]["valid"] for subject in required_subjects
    )
    real_run_valid = bool(
        real_run_required
        and all_required_valid
        and not identity_errors
        and not treatment_errors
        and not missing_subjects
        and not contract_failures
        and not unrecovered_failures
        and not fallback_or_mock_traces
        and not source_binding_errors
        and not unexpected_disabled_subjects
        and not unknown_subjects
        and not unbound_traces
    )

    return {
        "schema_version": 1,
        "run_mode": str(run_mode),
        "real_run_required": real_run_required,
        "expected_identity": {
            "run_id": resolved_run_id,
            "provider": resolved_provider,
            "model": resolved_model,
        },
        "required_agent_names": list(required_agents),
        "optimization_advisor_required": advisor_required,
        "required_subjects": required_subjects,
        "subject_evidence": subject_evidence,
        "trace_count": len(traces),
        "missing_subjects": missing_subjects,
        "unexpected_disabled_subjects": unexpected_disabled_subjects,
        "unknown_subjects": unknown_subjects,
        "unbound_traces": unbound_traces,
        "identity_errors": identity_errors,
        "treatment_errors": treatment_errors,
        "source_binding_errors": source_binding_errors,
        "contract_failures": contract_failures,
        "recovered_failures": recovered_failures,
        "unrecovered_failures": unrecovered_failures,
        "retries": retries,
        "fallback_or_mock_traces": fallback_or_mock_traces,
        "real_run_valid": real_run_valid,
    }


def _validate_subject(
    subject: str,
    records: list[tuple[int, dict[str, Any]]],
    *,
    resolved_run_id: str | None,
    resolved_provider: str | None,
    resolved_model: str | None,
) -> dict[str, Any]:
    attempts = [
        _attempt_evidence(trace, trace_index, expected_subject=subject)
        for trace_index, trace in records
    ]
    expected_format = EXPECTED_RESPONSE_FORMAT[subject]
    contract_failures: list[dict[str, Any]] = []
    retries: list[dict[str, Any]] = []
    fallback_or_mock: list[dict[str, Any]] = []

    for (trace_index, trace), attempt in zip(records, attempts):
        if _is_retry(trace, trace_index, records):
            retries.append(attempt)
        if _is_fallback_or_mock(trace):
            fallback_or_mock.append(attempt)

    if not records:
        return {
            "subject": subject,
            "expected_response_format": expected_format,
            "trace_count": 0,
            "attempts": [],
            "terminal_trace": None,
            "terminal_errors": ["missing_trace"],
            "contract_failures": [],
            "recovered_failures": [],
            "unrecovered_failures": [
                {"subject": subject, "reason": "missing_trace"}
            ],
            "retries": [],
            "fallback_or_mock_traces": [],
            "valid": False,
        }

    terminal_index, terminal = records[-1]
    terminal_attempt = attempts[-1]
    terminal_errors = _terminal_contract_errors(
        terminal,
        subject=subject,
        expected_response_format=expected_format,
        expected_run_id=resolved_run_id,
        expected_provider=resolved_provider,
        expected_model=resolved_model,
    )
    if terminal_errors:
        contract_failures.append(
            {
                "subject": subject,
                "trace_index": terminal_index,
                "trace_id": terminal_attempt.get("trace_id"),
                "errors": terminal_errors,
            }
        )

    recovered_failures = []
    unrecovered_failures = []
    terminal_valid = not terminal_errors
    for attempt in attempts[:-1]:
        if not attempt["success"] or attempt["finish_reason"] == "length":
            recovered_failures.append(
                {
                    **attempt,
                    "recovered_by_trace_id": terminal_attempt.get("trace_id")
                    if terminal_valid
                    else None,
                }
            )
    if not terminal_valid:
        unrecovered_failures.append(
            {
                **terminal_attempt,
                "reason": "terminal_trace_contract_failed",
                "errors": terminal_errors,
            }
        )

    return {
        "subject": subject,
        "expected_response_format": expected_format,
        "trace_count": len(records),
        "attempts": attempts,
        "terminal_trace": terminal_attempt,
        "terminal_errors": terminal_errors,
        "contract_failures": contract_failures,
        "recovered_failures": recovered_failures,
        "unrecovered_failures": unrecovered_failures,
        "retries": retries,
        "fallback_or_mock_traces": fallback_or_mock,
        "valid": terminal_valid and not fallback_or_mock,
    }


def _terminal_contract_errors(
    trace: Mapping[str, Any],
    *,
    subject: str,
    expected_response_format: str,
    expected_run_id: str | None,
    expected_provider: str | None,
    expected_model: str | None,
) -> list[str]:
    errors: list[str] = []
    metadata = _mapping(trace.get("metadata"))
    prompt = _mapping(trace.get("prompt_summary"))
    response = _mapping(trace.get("response_summary"))
    usage = _mapping(response.get("usage"))

    if _text(metadata.get("agent_name")) != subject:
        errors.append("agent_name_mismatch")
    if trace.get("success") is not True:
        errors.append("terminal_not_successful")
    if _text(metadata.get("llm_source")) != _REAL_SOURCE:
        errors.append("terminal_source_not_real_api")
    if _is_fallback_or_mock(trace):
        errors.append("terminal_fallback_or_mock")

    provider = _text(trace.get("provider"))
    if not expected_provider:
        errors.append("missing_expected_provider")
    elif provider != expected_provider:
        errors.append("provider_mismatch")

    requested_values = _distinct_texts(
        metadata.get("requested_model"), prompt.get("requested_model")
    )
    response_values = _distinct_texts(
        metadata.get("response_model"), response.get("response_model")
    )
    trace_model = _text(trace.get("model"))
    if len(requested_values) > 1:
        errors.append("requested_model_fields_disagree")
    if len(response_values) > 1:
        errors.append("response_model_fields_disagree")
    if not expected_model:
        errors.append("missing_expected_model")
    else:
        if not requested_values or requested_values[0] != expected_model:
            errors.append("requested_model_mismatch")
        if not response_values or response_values[0] != expected_model:
            errors.append("response_model_mismatch")
        if trace_model != expected_model:
            errors.append("trace_model_mismatch")

    trace_run_ids = _distinct_texts(trace.get("run_id"), metadata.get("run_id"))
    if len(trace_run_ids) > 1:
        errors.append("trace_run_id_fields_disagree")
    if not expected_run_id:
        errors.append("missing_expected_run_id")
    elif not trace_run_ids:
        errors.append("missing_run_id")
    elif trace_run_ids[0] != expected_run_id:
        errors.append("run_id_mismatch")

    if not _is_sha256(metadata.get("prompt_hash")):
        errors.append("invalid_prompt_hash")
    if not _is_sha256(metadata.get("context_hash")):
        errors.append("invalid_context_hash")

    finish_reason = _finish_reason(trace)
    explicit_terminal = _first_text(
        metadata.get("terminal_status"),
        metadata.get("response_status"),
        response.get("status"),
    )
    if finish_reason not in _SUCCESS_TERMINAL_REASONS and (
        explicit_terminal or ""
    ).lower() not in _SUCCESS_TERMINAL_REASONS:
        errors.append("finish_reason_not_success_terminal")

    response_format = _text(prompt.get("response_format"))
    if response_format != expected_response_format:
        errors.append("response_format_mismatch")
    content_length = _strict_int(response.get("content_length"))
    if content_length is None or content_length <= 0:
        errors.append("empty_terminal_content")
    if expected_response_format == "json":
        for marker in (
            "structured_output_valid",
            "response_contract_valid",
            "json_parse_success",
        ):
            if metadata.get(marker) is False:
                errors.append(f"{marker}_false")
        if _text(metadata.get("error_category")) in {
            "json_parse_failure",
            "structured_schema_failure",
        }:
            errors.append("structured_output_failure")

    prompt_tokens = _strict_int(usage.get("prompt_tokens"))
    completion_tokens = _strict_int(usage.get("completion_tokens"))
    total_tokens = _strict_int(usage.get("total_tokens"))
    if prompt_tokens is None or prompt_tokens <= 0:
        errors.append("invalid_prompt_tokens")
    if completion_tokens is None or completion_tokens <= 0:
        errors.append("invalid_completion_tokens")
    if total_tokens is None or total_tokens <= 0:
        errors.append("invalid_total_tokens")
    if (
        prompt_tokens is not None
        and completion_tokens is not None
        and total_tokens is not None
        and prompt_tokens + completion_tokens != total_tokens
    ):
        errors.append("token_total_mismatch")
    reported_token_used = _strict_int(response.get("token_used"))
    if (
        reported_token_used is not None
        and total_tokens is not None
        and reported_token_used != total_tokens
    ):
        errors.append("token_used_mismatch")

    return list(dict.fromkeys(errors))


def _attempt_evidence(
    trace: Mapping[str, Any],
    trace_index: int,
    *,
    expected_subject: str | None,
) -> dict[str, Any]:
    metadata = _mapping(trace.get("metadata"))
    prompt = _mapping(trace.get("prompt_summary"))
    response = _mapping(trace.get("response_summary"))
    usage = _mapping(response.get("usage"))
    return {
        "trace_index": trace_index,
        "trace_id": _text(trace.get("trace_id")),
        "request_id": _text(trace.get("request_id")),
        "agent_name": _text(metadata.get("agent_name")),
        "expected_subject": expected_subject,
        "run_id": _first_text(trace.get("run_id"), metadata.get("run_id")),
        "provider": _text(trace.get("provider")),
        "source": _text(metadata.get("llm_source")),
        "requested_model": _first_text(
            metadata.get("requested_model"), prompt.get("requested_model")
        ),
        "response_model": _first_text(
            metadata.get("response_model"), response.get("response_model")
        ),
        "trace_model": _text(trace.get("model")),
        "success": trace.get("success") is True,
        "finish_reason": _finish_reason(trace),
        "response_format": _text(prompt.get("response_format")),
        "prompt_tokens": _strict_int(usage.get("prompt_tokens")),
        "completion_tokens": _strict_int(usage.get("completion_tokens")),
        "total_tokens": _strict_int(usage.get("total_tokens")),
        "prompt_hash": _text(metadata.get("prompt_hash")),
        "context_hash": _text(metadata.get("context_hash")),
        "retry_count": _strict_int(metadata.get("retry_count")) or 0,
        "retry_reason": _text(metadata.get("retry_reason")),
        "retry_strategy": _text(metadata.get("retry_strategy")),
        "error": trace.get("error"),
        "error_type": metadata.get("error_type") or response.get("error_type"),
    }


def _validate_source_bindings(
    workflow: Mapping[str, Any],
    metadata: Mapping[str, Any],
    required_agents: tuple[str, ...],
    advisor_required: bool,
    subject_evidence: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    errors: list[str] = []
    source_map = _mapping(workflow.get("agent_llm_sources"))
    if not source_map:
        source_map = _mapping(metadata.get("agent_llm_sources"))
    for agent in required_agents:
        source = _text(source_map.get(agent))
        if source != _REAL_SOURCE:
            errors.append(f"agent_source_not_real_api:{agent}:{source or 'missing'}")
        terminal = subject_evidence.get(agent, {}).get("terminal_trace")
        terminal_source = (
            _text(terminal.get("source")) if isinstance(terminal, Mapping) else None
        )
        if source and terminal_source and source != terminal_source:
            errors.append(f"stale_agent_source:{agent}:{source}->{terminal_source}")
    if advisor_required:
        advisor_source = _text(metadata.get("optimization_advisor_source"))
        if advisor_source != _REAL_SOURCE:
            errors.append(
                "advisor_source_not_real_api:"
                f"{advisor_source or 'missing'}"
            )
        terminal = subject_evidence.get(ADVISOR_NAME, {}).get("terminal_trace")
        terminal_source = (
            _text(terminal.get("source")) if isinstance(terminal, Mapping) else None
        )
        if advisor_source and terminal_source and advisor_source != terminal_source:
            errors.append(
                "stale_advisor_source:"
                f"{advisor_source}->{terminal_source}"
            )
    return errors


def _resolve_run_id(
    workflow: Mapping[str, Any],
    metadata: Mapping[str, Any],
    explicit: str | None,
    errors: list[str],
) -> str | None:
    workflow_values = _distinct_texts(workflow.get("run_id"), metadata.get("run_id"))
    if len(workflow_values) > 1:
        errors.append("workflow_run_id_fields_disagree")
    observed = workflow_values[0] if workflow_values else None
    requested = _text(explicit)
    if requested and observed and requested != observed:
        errors.append("expected_run_id_mismatches_workflow")
    resolved = requested or observed
    if not resolved:
        errors.append("missing_expected_run_id")
    return resolved


def _resolve_identity(
    label: str,
    explicit: str | None,
    observed: str | None,
    required: bool,
    errors: list[str],
) -> str | None:
    requested = _text(explicit)
    observed_text = _text(observed)
    if requested and observed_text and requested != observed_text:
        errors.append(f"expected_{label}_mismatches_workflow")
    resolved = requested or observed_text
    if required and not resolved:
        errors.append(f"missing_expected_{label}")
    return resolved


def _resolve_treatment(
    configured_treatment: Mapping[str, Any] | Any | None,
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    value = configured_treatment
    if value is None:
        value = metadata.get("experiment_treatment")
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    return dict(value) if isinstance(value, Mapping) else {}


def _required_agents(treatment: Mapping[str, Any]) -> tuple[tuple[str, ...], list[str]]:
    raw_roles = treatment.get("enabled_agent_roles")
    if raw_roles is None:
        return ALL_AGENT_NAMES, []
    if not isinstance(raw_roles, Sequence) or isinstance(
        raw_roles, (str, bytes, bytearray)
    ):
        return (), ["enabled_agent_roles_not_a_sequence"]
    agents: list[str] = []
    errors: list[str] = []
    for raw_role in raw_roles:
        role = str(raw_role)
        agent = ROLE_TO_AGENT.get(role)
        if agent is None:
            errors.append(f"unknown_enabled_agent_role:{role}")
        elif agent not in agents:
            agents.append(agent)
    return tuple(agent for agent in ALL_AGENT_NAMES if agent in agents), errors


def _advisor_required(treatment: Mapping[str, Any]) -> bool:
    return treatment.get("optimization_advisor_enabled", True) is not False


def _is_fallback_or_mock(trace: Mapping[str, Any]) -> bool:
    metadata = _mapping(trace.get("metadata"))
    provider = (_text(trace.get("provider")) or "").lower()
    source = (_text(metadata.get("llm_source")) or "").lower()
    final_source = (_text(metadata.get("final_result_source")) or "").lower()
    return bool(
        provider == "mock"
        or source in _FALLBACK_SOURCES
        or final_source in _FALLBACK_SOURCES
        or metadata.get("fallback_from_provider")
    )


def _is_retry(
    trace: Mapping[str, Any],
    trace_index: int,
    records: list[tuple[int, dict[str, Any]]],
) -> bool:
    metadata = _mapping(trace.get("metadata"))
    retry_count = _strict_int(metadata.get("retry_count")) or 0
    if retry_count > 0 or metadata.get("retry_reason") or metadata.get("retry_strategy") not in {None, "", "none"}:
        return True
    local_position = next(
        (position for position, (index, _) in enumerate(records) if index == trace_index),
        0,
    )
    return local_position > 0 and _finish_reason(records[local_position - 1][1]) == "length"


def _finish_reason(trace: Mapping[str, Any]) -> str | None:
    metadata = _mapping(trace.get("metadata"))
    response = _mapping(trace.get("response_summary"))
    value = _first_text(metadata.get("finish_reason"), response.get("finish_reason"))
    return value.lower() if value else None


def _is_sha256(value: Any) -> bool:
    text = _text(value)
    return bool(text and _SHA256_PATTERN.fullmatch(text))


def _strict_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    return None


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _first_text(*values: Any) -> str | None:
    for value in values:
        text = _text(value)
        if text:
            return text
    return None


def _distinct_texts(*values: Any) -> list[str]:
    result: list[str] = []
    for value in values:
        text = _text(value)
        if text and text not in result:
            result.append(text)
    return result


__all__ = [
    "ADVISOR_NAME",
    "ALL_AGENT_NAMES",
    "EXPECTED_RESPONSE_FORMAT",
    "REAL_RUN_MODES",
    "validate_research_llm_evidence",
]
