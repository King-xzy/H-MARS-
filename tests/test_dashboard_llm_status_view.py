"""Tests for frontend LLM provenance rows."""

from hmars.dashboard.components.llm_status_view import llm_source_rows


def test_llm_source_rows_exposes_failure_and_fallback() -> None:
    metadata = {
        "agent_llm_sources": {"TrafficSafetyAgent": "mock_fallback"},
        "agent_llm_diagnostics": {
            "TrafficSafetyAgent": {
                "execution_mode": "full", "request_result": "real_failed",
                "failure_category": "timeout", "failure_reason": "Timeout after 30 seconds",
                "http_status_code": None, "timeout_seconds": 30, "attempt_count": 2,
                "retry_count": 1, "fallback_used": True, "final_result_source": "mock_fallback",
                "requested_model": "deepseek-v4-pro", "final_model": "mock-llm",
                "finish_reason": "length", "token_used": 512, "retry_reason": "token_limit",
            }
        },
    }
    row = llm_source_rows(metadata)[0]
    assert row["请求结果"] == "真实 LLM 失败"
    assert row["失败类型"] == "请求超时"
    assert row["发生 fallback"] == "是"
    assert row["最终结果来源"] == "失败后 Mock fallback"
    assert row["请求模型"] == "deepseek-v4-pro"
    assert row["最终模型"] == "mock-llm"
    assert row["finish_reason"] == "length"
    assert row["Token使用"] == 512
    assert row["重试原因"] == "Token不足自动扩容"
