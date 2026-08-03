"""Research-grade real-LLM evidence gate tests."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest

from hmars.monitoring.research_llm_evidence import (
    ADVISOR_NAME,
    ALL_AGENT_NAMES,
    EXPECTED_RESPONSE_FORMAT,
    validate_research_llm_evidence,
)


RUN_ID = "formal-run-001"
PROVIDER = "openai_compatible"
MODEL = "deepseek-v4-pro"


def _trace(
    subject: str,
    index: int,
    *,
    success: bool = True,
    finish_reason: str = "stop",
    provider: str = PROVIDER,
    source: str = "real_api",
    requested_model: str = MODEL,
    response_model: str = MODEL,
    trace_model: str = MODEL,
    run_id: str = RUN_ID,
    prompt_hash: str = "a" * 64,
    context_hash: str = "b" * 64,
    prompt_tokens: int = 100,
    completion_tokens: int = 40,
    total_tokens: int = 140,
    response_format: str | None = None,
    content_length: int = 128,
    retry_count: int = 0,
    retry_reason: str | None = None,
    retry_strategy: str = "none",
    fallback_from_provider: str | None = None,
) -> dict[str, Any]:
    metadata = {
        "agent_name": subject,
        "run_id": run_id,
        "llm_source": source,
        "requested_model": requested_model,
        "response_model": response_model,
        "prompt_hash": prompt_hash,
        "context_hash": context_hash,
        "finish_reason": finish_reason,
        "retry_count": retry_count,
        "retry_reason": retry_reason,
        "retry_strategy": retry_strategy,
    }
    if fallback_from_provider:
        metadata["fallback_from_provider"] = fallback_from_provider
    return {
        "trace_id": f"trace-{subject}-{index}",
        "request_id": f"request-{subject}-{index}",
        "run_id": run_id,
        "provider": provider,
        "model": trace_model,
        "success": success,
        "error": None if success else "provider response was not terminal",
        "prompt_summary": {
            "requested_model": requested_model,
            "response_format": response_format
            or EXPECTED_RESPONSE_FORMAT[subject],
        },
        "response_summary": {
            "response_model": response_model,
            "finish_reason": finish_reason,
            "content_length": content_length,
            "token_used": total_tokens,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
            },
        },
        "metadata": metadata,
    }


def _valid_workflow(*, advisor_enabled: bool = True) -> dict[str, Any]:
    subjects = list(ALL_AGENT_NAMES)
    if advisor_enabled:
        subjects.append(ADVISOR_NAME)
    return {
        "run_id": RUN_ID,
        "metadata": {
            "run_id": RUN_ID,
            "llm_provider_actual": PROVIDER,
            "llm_model": MODEL,
            "optimization_advisor_source": (
                "real_api" if advisor_enabled else "disabled_by_experiment_treatment"
            ),
        },
        "agent_llm_sources": {agent: "real_api" for agent in ALL_AGENT_NAMES},
        "llm_traces": [
            _trace(subject, index) for index, subject in enumerate(subjects)
        ],
    }


def _validate(
    workflow: dict[str, Any],
    *,
    advisor_enabled: bool = True,
) -> dict[str, Any]:
    return validate_research_llm_evidence(
        workflow,
        "fast_real",
        configured_treatment={
            "enabled_agent_roles": [
                "dispatcher",
                "order_priority",
                "robot_resource",
                "traffic_safety",
                "charging_resource",
                "rule_compliance",
                "judge",
                "report",
            ],
            "optimization_advisor_enabled": advisor_enabled,
        },
        expected_run_id=RUN_ID,
    )


def test_all_eight_agents_and_advisor_have_bound_real_terminal_traces() -> None:
    evidence = _validate(_valid_workflow())

    assert evidence["real_run_valid"] is True
    assert evidence["required_agent_names"] == list(ALL_AGENT_NAMES)
    assert evidence["required_subjects"][-1] == ADVISOR_NAME
    assert evidence["trace_count"] == 9
    assert all(item["valid"] for item in evidence["subject_evidence"].values())
    assert evidence["fallback_or_mock_traces"] == []
    assert evidence["unrecovered_failures"] == []


def test_missing_enabled_role_fails_even_when_source_summary_claims_real() -> None:
    workflow = _valid_workflow()
    workflow["llm_traces"] = [
        trace
        for trace in workflow["llm_traces"]
        if trace["metadata"]["agent_name"] != "TrafficSafetyAgent"
    ]

    evidence = _validate(workflow)

    assert evidence["real_run_valid"] is False
    assert evidence["missing_subjects"] == ["TrafficSafetyAgent"]
    assert evidence["subject_evidence"]["TrafficSafetyAgent"]["valid"] is False


def test_stale_agent_source_is_rejected() -> None:
    workflow = _valid_workflow()
    workflow["agent_llm_sources"]["DispatcherAgent"] = "mock_fallback"

    evidence = _validate(workflow)

    assert evidence["real_run_valid"] is False
    assert any(
        item.startswith("stale_agent_source:DispatcherAgent")
        for item in evidence["source_binding_errors"]
    )


@pytest.mark.parametrize(
    ("field", "value", "expected_error"),
    (
        ("provider", "other_provider", "provider_mismatch"),
        ("response_model", "other-model", "response_model_mismatch"),
        ("trace_model", "other-model", "trace_model_mismatch"),
    ),
)
def test_provider_and_model_mismatch_fail_closed(
    field: str,
    value: str,
    expected_error: str,
) -> None:
    workflow = _valid_workflow()
    target = workflow["llm_traces"][0]
    if field == "provider":
        target["provider"] = value
    elif field == "trace_model":
        target["model"] = value
    else:
        target["metadata"][field] = value
        target["response_summary"][field] = value

    evidence = _validate(workflow)

    assert evidence["real_run_valid"] is False
    assert expected_error in evidence["subject_evidence"]["DispatcherAgent"][
        "terminal_errors"
    ]


@pytest.mark.parametrize(
    ("mutate", "expected_error"),
    (
        (lambda trace: trace["metadata"].update(prompt_hash="short"), "invalid_prompt_hash"),
        (lambda trace: trace["metadata"].update(context_hash="bad"), "invalid_context_hash"),
        (lambda trace: trace["metadata"].update(run_id="old-run"), "trace_run_id_fields_disagree"),
        (
            lambda trace: trace["response_summary"]["usage"].update(total_tokens=141),
            "token_total_mismatch",
        ),
        (
            lambda trace: trace["response_summary"]["usage"].update(prompt_tokens=0),
            "invalid_prompt_tokens",
        ),
    ),
)
def test_hash_run_and_token_contracts_are_required(mutate, expected_error: str) -> None:
    workflow = _valid_workflow()
    mutate(workflow["llm_traces"][0])

    evidence = _validate(workflow)

    assert evidence["real_run_valid"] is False
    assert expected_error in evidence["subject_evidence"]["DispatcherAgent"][
        "terminal_errors"
    ]


def test_mock_fallback_terminal_trace_is_never_real_evidence() -> None:
    workflow = _valid_workflow()
    workflow["llm_traces"][0] = _trace(
        "DispatcherAgent",
        99,
        provider="mock",
        source="mock_fallback",
        trace_model="mock-llm",
        response_model="mock-llm",
        fallback_from_provider=PROVIDER,
    )

    evidence = _validate(workflow)

    assert evidence["real_run_valid"] is False
    assert evidence["fallback_or_mock_traces"]
    assert "terminal_fallback_or_mock" in evidence["subject_evidence"][
        "DispatcherAgent"
    ]["terminal_errors"]


def test_unsuccessful_or_length_terminal_trace_is_unrecovered() -> None:
    workflow = _valid_workflow()
    workflow["llm_traces"][0] = _trace(
        "DispatcherAgent",
        99,
        success=False,
        finish_reason="length",
        prompt_tokens=100,
        completion_tokens=512,
        total_tokens=612,
        content_length=0,
    )

    evidence = _validate(workflow)

    assert evidence["real_run_valid"] is False
    assert evidence["unrecovered_failures"]
    assert "terminal_not_successful" in evidence["subject_evidence"][
        "DispatcherAgent"
    ]["terminal_errors"]
    assert "finish_reason_not_success_terminal" in evidence["subject_evidence"][
        "DispatcherAgent"
    ]["terminal_errors"]


@pytest.mark.parametrize("intermediate_success", (False, True))
def test_length_then_token_retry_then_stop_is_valid_and_preserves_attempt(
    intermediate_success: bool,
) -> None:
    workflow = _valid_workflow()
    terminal = deepcopy(workflow["llm_traces"][0])
    terminal["trace_id"] = "trace-DispatcherAgent-recovered"
    terminal["metadata"].update(
        retry_count=1,
        retry_reason="token_limit",
        retry_strategy="increase_token_budget",
    )
    length = _trace(
        "DispatcherAgent",
        88,
        success=intermediate_success,
        finish_reason="length",
        prompt_tokens=100 if intermediate_success else 0,
        completion_tokens=512 if intermediate_success else 0,
        total_tokens=612 if intermediate_success else 0,
        content_length=20 if intermediate_success else 0,
    )
    workflow["llm_traces"] = [
        length,
        terminal,
        *workflow["llm_traces"][1:],
    ]

    evidence = _validate(workflow)

    assert evidence["real_run_valid"] is True
    dispatcher = evidence["subject_evidence"]["DispatcherAgent"]
    assert dispatcher["trace_count"] == 2
    assert dispatcher["terminal_trace"]["finish_reason"] == "stop"
    assert dispatcher["recovered_failures"][0]["finish_reason"] == "length"
    assert dispatcher["recovered_failures"][0]["recovered_by_trace_id"] == (
        "trace-DispatcherAgent-recovered"
    )
    assert dispatcher["retries"][0]["retry_reason"] == "token_limit"


def test_report_length_success_may_recover_to_final_markdown_stop() -> None:
    workflow = _valid_workflow()
    report_position = next(
        index
        for index, trace in enumerate(workflow["llm_traces"])
        if trace["metadata"]["agent_name"] == "ReportAgent"
    )
    terminal = workflow["llm_traces"][report_position]
    terminal["metadata"].update(
        retry_count=1,
        retry_reason="token_limit",
        retry_strategy="increase_token_budget",
    )
    workflow["llm_traces"].insert(
        report_position,
        _trace(
            "ReportAgent",
            77,
            success=True,
            finish_reason="length",
            response_format="markdown",
        ),
    )

    evidence = _validate(workflow)

    assert evidence["real_run_valid"] is True
    report = evidence["subject_evidence"]["ReportAgent"]
    assert report["expected_response_format"] == "markdown"
    assert len(report["recovered_failures"]) == 1


def test_json_subject_rejects_wrong_response_format_and_failed_contract_marker() -> None:
    workflow = _valid_workflow()
    dispatcher = workflow["llm_traces"][0]
    dispatcher["prompt_summary"]["response_format"] = "text"
    dispatcher["metadata"]["structured_output_valid"] = False

    evidence = _validate(workflow)

    assert evidence["real_run_valid"] is False
    errors = evidence["subject_evidence"]["DispatcherAgent"]["terminal_errors"]
    assert "response_format_mismatch" in errors
    assert "structured_output_valid_false" in errors


def test_enabled_advisor_is_required_but_disabled_advisor_is_not() -> None:
    enabled_workflow = _valid_workflow()
    enabled_workflow["llm_traces"] = [
        trace
        for trace in enabled_workflow["llm_traces"]
        if trace["metadata"]["agent_name"] != ADVISOR_NAME
    ]
    enabled_evidence = _validate(enabled_workflow, advisor_enabled=True)

    disabled_workflow = _valid_workflow(advisor_enabled=False)
    disabled_evidence = _validate(disabled_workflow, advisor_enabled=False)

    assert enabled_evidence["real_run_valid"] is False
    assert ADVISOR_NAME in enabled_evidence["missing_subjects"]
    assert disabled_evidence["real_run_valid"] is True
    assert ADVISOR_NAME not in disabled_evidence["required_subjects"]


def test_disabled_advisor_trace_is_treatment_violation() -> None:
    workflow = _valid_workflow(advisor_enabled=False)
    workflow["llm_traces"].append(_trace(ADVISOR_NAME, 99))

    evidence = _validate(workflow, advisor_enabled=False)

    assert evidence["real_run_valid"] is False
    assert evidence["unexpected_disabled_subjects"] == [ADVISOR_NAME]


def test_formal_real_identity_is_derived_from_workflow_metadata() -> None:
    workflow = _valid_workflow()
    evidence = validate_research_llm_evidence(
        workflow,
        "full_real",
        configured_treatment={"optimization_advisor_enabled": True},
    )

    assert evidence["real_run_valid"] is True
    assert evidence["expected_identity"] == {
        "run_id": RUN_ID,
        "provider": PROVIDER,
        "model": MODEL,
    }


@pytest.mark.parametrize(
    ("metadata_field", "expected_error"),
    (
        ("llm_provider_actual", "missing_expected_provider"),
        ("llm_model", "missing_expected_model"),
    ),
)
def test_formal_real_identity_is_not_inferred_from_the_traces_under_audit(
    metadata_field: str,
    expected_error: str,
) -> None:
    workflow = _valid_workflow()
    workflow["metadata"].pop(metadata_field)

    evidence = validate_research_llm_evidence(
        workflow,
        "fast_real",
        configured_treatment={"optimization_advisor_enabled": True},
    )

    assert evidence["real_run_valid"] is False
    assert expected_error in evidence["identity_errors"]


def test_missing_trace_run_id_is_reported_for_graph_runner_integration() -> None:
    workflow = _valid_workflow()
    target = workflow["llm_traces"][0]
    target.pop("run_id")
    target["metadata"].pop("run_id")

    evidence = _validate(workflow)

    assert evidence["real_run_valid"] is False
    assert "missing_run_id" in evidence["subject_evidence"]["DispatcherAgent"][
        "terminal_errors"
    ]
