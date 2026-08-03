"""Integration checks for GraphRunner and campaign LLM evidence binding."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from hmars.orchestration.graph_runner import _bind_llm_trace_run_id
from scripts.research.run_campaign import _llm_evidence


def _trace(
    *,
    trace_id: str,
    success: bool,
    finish_reason: str,
    retry_count: int,
) -> dict[str, Any]:
    total_tokens = 140 if success else 0
    return {
        "trace_id": trace_id,
        "request_id": f"request-{trace_id}",
        "provider": "openai_compatible",
        "model": "deepseek-v4-pro",
        "success": success,
        "error": None if success else "completion budget exhausted",
        "prompt_summary": {
            "requested_model": "deepseek-v4-pro",
            "response_format": "json",
        },
        "response_summary": {
            "response_model": "deepseek-v4-pro",
            "finish_reason": finish_reason,
            "content_length": 80 if success else 0,
            "token_used": total_tokens,
            "usage": {
                "prompt_tokens": 100 if success else 0,
                "completion_tokens": 40 if success else 0,
                "total_tokens": total_tokens,
            },
        },
        "metadata": {
            "agent_name": "DispatcherAgent",
            "llm_source": "real_api" if success else "real_api_failed",
            "requested_model": "deepseek-v4-pro",
            "response_model": "deepseek-v4-pro",
            "prompt_hash": "a" * 64,
            "context_hash": "b" * 64,
            "finish_reason": finish_reason,
            "retry_count": retry_count,
            "retry_reason": "token_limit" if retry_count else None,
            "retry_strategy": (
                "increase_token_budget" if retry_count else "none"
            ),
        },
    }


def _workflow(traces: list[dict[str, Any]], run_id: str) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "metadata": {
            "run_id": run_id,
            "llm_provider_actual": "openai_compatible",
            "llm_model": "deepseek-v4-pro",
            "optimization_advisor_source": (
                "disabled_by_experiment_treatment"
            ),
        },
        "agent_llm_sources": {"DispatcherAgent": "real_api"},
        "llm_traces": traces,
    }


def _treatment() -> dict[str, Any]:
    return {
        "enabled_agent_roles": ["dispatcher"],
        "optimization_advisor_enabled": False,
    }


def test_graph_runner_binding_writes_top_level_and_metadata_without_mutation() -> None:
    original = [_trace(
        trace_id="initial",
        success=True,
        finish_reason="stop",
        retry_count=0,
    )]
    snapshot = deepcopy(original)

    bound = _bind_llm_trace_run_id(original, "run-bound")

    assert original == snapshot
    assert bound[0]["run_id"] == "run-bound"
    assert bound[0]["metadata"]["run_id"] == "run-bound"


def test_campaign_compatibility_summary_accepts_recovered_length_attempt() -> None:
    run_id = "run-recovered"
    traces = _bind_llm_trace_run_id(
        [
            _trace(
                trace_id="length",
                success=False,
                finish_reason="length",
                retry_count=0,
            ),
            _trace(
                trace_id="stop",
                success=True,
                finish_reason="stop",
                retry_count=1,
            ),
        ],
        run_id,
    )

    evidence = _llm_evidence(
        _workflow(traces, run_id),
        "fast_real",
        configured_treatment=_treatment(),
        expected_run_id=run_id,
    )

    assert evidence["real_run_valid"] is True
    assert evidence["failed_llm_call_count"] == 1
    assert evidence["real_api_call_count"] == 1
    assert evidence["llm_retry_count"] == 1
    assert evidence["llm_trace_contract_valid"] is True
    assert len(evidence["llm_recovered_failures"]) == 1
    assert evidence["llm_recovered_failures"][0]["finish_reason"] == "length"
    assert evidence["llm_unrecovered_failures"] == []


def test_campaign_real_run_uses_strict_gate_not_legacy_source_counts() -> None:
    run_id = "run-wrong-hash"
    traces = _bind_llm_trace_run_id(
        [
            _trace(
                trace_id="apparently-real",
                success=True,
                finish_reason="stop",
                retry_count=0,
            )
        ],
        run_id,
    )
    traces[0]["metadata"]["prompt_hash"] = "not-a-sha256"

    evidence = _llm_evidence(
        _workflow(traces, run_id),
        "fast_real",
        configured_treatment=_treatment(),
        expected_run_id=run_id,
    )

    assert evidence["real_api_call_count"] == 1
    assert evidence["real_run_valid"] is False
    assert evidence["llm_trace_contract_valid"] is False
    assert evidence["llm_contract_failures"][0]["errors"] == [
        "invalid_prompt_hash"
    ]

