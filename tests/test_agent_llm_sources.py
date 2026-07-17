"""Tests for agent LLM source metadata."""

from __future__ import annotations

from hmars.orchestration.graph_runner import HMARSLangGraphRunner


def test_complete_agent_sources_mock_fallback():
    sources = HMARSLangGraphRunner._complete_agent_sources({})
    assert len(sources) == 8
    assert set(sources.values()) == {"not_called"}


def test_complete_agent_sources_from_actual_analysis():
    sources = HMARSLangGraphRunner._complete_agent_sources({"judge_llm_analysis": {"llm_source": "real_api_failed"}})
    assert len(sources) == 8
    assert sources["JudgeAgent"] == "real_api_failed"
    assert sources["ReportAgent"] == "not_called"


def test_missing_sources_are_not_backfilled_as_real_api(monkeypatch):
    runner = HMARSLangGraphRunner()
    sources = runner._complete_agent_sources({"agent_llm_sources": {"JudgeAgent": "real_api"}})
    assert sources["JudgeAgent"] == "real_api"
    assert sources["ReportAgent"] == "not_called"
    assert not all(source == "real_api" for source in sources.values())


def test_source_summary_all_real_api_failed():
    sources = {
        agent: "real_api_failed"
        for agent in HMARSLangGraphRunner._complete_agent_sources({}).keys()
    }
    assert HMARSLangGraphRunner._source_summary(sources) == "all_real_api_failed"


def test_judge_and_report_sources_from_actual_analysis():
    state = {
        "judge_llm_analysis": {"llm_source": "real_api_failed"},
        "report_llm_analysis": {"llm_source": "real_api_failed"},
    }
    assert HMARSLangGraphRunner._analysis_source(state, "judge_llm_analysis") == "real_api_failed"
    assert HMARSLangGraphRunner._analysis_source(state, "report_llm_analysis") == "real_api_failed"


def test_runtime_diagnostics_include_optimization_advisor_and_token_recovery():
    class Runtime:
        provider = "openai_compatible"
        env_model = "deepseek-v4-pro"
        timeout = 30

    traces = [
        {
            "provider": "openai_compatible", "model": "deepseek-v4-pro", "success": False,
            "duration_ms": 10,
            "prompt_summary": {"requested_model": "deepseek-v4-pro", "max_tokens": 3072},
            "response_summary": {"finish_reason": "length", "usage": {"total_tokens": 3072, "prompt_tokens": 1000, "completion_tokens": 2072}},
            "metadata": {
                "agent_name": "LLMOptimizationAdvisor", "retry_count": 0,
                "error_type": "empty_content", "finish_reason": "length",
            },
            "error": "empty content",
        },
        {
            "provider": "openai_compatible", "model": "deepseek-v4-pro", "success": True,
            "duration_ms": 12,
            "prompt_summary": {"requested_model": "deepseek-v4-pro", "max_tokens": 4096},
            "response_summary": {"finish_reason": "stop", "usage": {"total_tokens": 2500, "prompt_tokens": 1000, "completion_tokens": 1500}},
            "metadata": {
                "agent_name": "LLMOptimizationAdvisor", "retry_count": 1,
                "retry_reason": "token_limit", "response_model": "deepseek-v4-pro",
            },
        },
    ]

    diagnostics = HMARSLangGraphRunner._agent_llm_diagnostics(traces, {}, "fast_real", Runtime())
    advisor = diagnostics["LLMOptimizationAdvisor"]

    assert advisor["request_result"] == "real_recovered"
    assert advisor["final_result_source"] == "real_api"
    assert advisor["requested_model"] == "deepseek-v4-pro"
    assert advisor["finish_reason"] == "stop"
    assert advisor["token_used"] == 5572
    assert advisor["retry_reason"] == "token_limit"
    assert advisor["request_max_tokens"] == 4096
