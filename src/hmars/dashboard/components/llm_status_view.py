"""Frontend presentation for real-LLM diagnostics and result provenance."""

from __future__ import annotations

from typing import Any

import streamlit as st


def llm_source_rows(metadata: dict[str, Any]) -> list[dict[str, Any]]:
    """Build one provenance/diagnostic row per agent."""
    diagnostics = metadata.get("agent_llm_diagnostics", {}) if isinstance(metadata, dict) else {}
    sources = metadata.get("agent_llm_sources", {}) if isinstance(metadata, dict) else {}
    rows = []
    subjects = list(sources)
    subjects.extend(agent for agent in diagnostics if agent not in sources)
    for agent in subjects:
        detail = diagnostics.get(agent, {}) if isinstance(diagnostics, dict) else {}
        source = sources.get(agent) or detail.get("final_result_source") or "unknown"
        category = detail.get("failure_category")
        rows.append({
            "智能体": agent,
            "运行模式": detail.get("execution_mode", metadata.get("llm_execution_mode", "-")),
            "请求结果": _request_result(detail.get("request_result"), source),
            "失败类型": _failure_label(category),
            "失败原因": _short(detail.get("failure_reason") or metadata.get("llm_last_error") if str(source).endswith("_failed") else detail.get("failure_reason")),
            "HTTP 状态": detail.get("http_status_code"),
            "超时(秒)": detail.get("timeout_seconds", metadata.get("llm_timeout_seconds")),
            "请求尝试": detail.get("attempt_count", 0),
            "服务重试": detail.get("retry_count", 0),
            "重试原因": _retry_reason_label(detail.get("retry_reason")),
            "发生 fallback": "是" if detail.get("fallback_used") or source == "mock_fallback" else "否",
            "最终结果来源": _source_label(str(detail.get("final_result_source") or source)),
            "请求模型": detail.get("requested_model", metadata.get("llm_model")),
            "响应模型": detail.get("response_model"),
            "最终模型": detail.get("final_model", detail.get("model")),
            "finish_reason": detail.get("finish_reason"),
            "Token使用": detail.get("token_used", 0),
            "最大Token预算": detail.get("request_max_tokens", 0),
            "耗时(ms)": detail.get("duration_ms"),
            "上下文字符": detail.get("context_char_count"),
            "上下文截断": "是" if detail.get("context_truncated") else "否",
            "_raw_error": detail.get("failure_reason"),
        })
    return rows


def render_llm_run_banner(metadata: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    """State clearly whether this run is a real-LLM result."""
    sources = set((metadata.get("agent_llm_sources") or {}).values())
    real_count = sum(1 for source in sources if source == "real_api")
    fallback_agents = metadata.get("mock_fallback_agents", []) or []
    if sources and sources <= {"mock_fallback"}:
        st.error("本次未成功调用真实 LLM，当前结果来自备用/Mock 逻辑，不应视为真实 LLM 优化结果。")
    elif sources and sources <= {"mock_local", "fast_local"}:
        st.info("本次采用 Mock/本地确定性模式，未请求真实 LLM；结果不是“真实 LLM 优化结果”。")
    elif fallback_agents:
        st.warning(f"本次为混合来源：{len(fallback_agents)} 个 Agent 在真实调用失败后使用 fallback。请按表格核对失败原因。")
    elif metadata.get("all_agents_using_real_api"):
        st.success("本次所有 Agent 均成功采用真实 LLM 响应。")
    elif real_count:
        st.warning("本次仅部分 Agent 使用真实 LLM，其余调用为本地、未调用或失败。")
    with st.expander("LLM 失败详情", expanded=False):
        failures = [row for row in rows if row.get("_raw_error")]
        if not failures:
            st.write("没有记录到真实 LLM 请求失败。")
        for row in failures:
            st.markdown(f"**{row['智能体']} · {row['失败类型']}**")
            st.code(str(row["_raw_error"]), language="text")


def render_llm_connection_result(data: dict[str, Any]) -> None:
    """Render a detailed smoke-test checklist without exposing the API key."""
    st.subheader("真实 LLM 连接测试")
    cols = st.columns(4)
    cols[0].metric("Provider", data.get("provider") or data.get("llm_provider") or "-")
    cols[1].metric("Model", data.get("response_model") or data.get("model") or "-")
    cols[2].metric("耗时", f"{float(data.get('duration_ms', 0) or 0):.0f} ms")
    cols[3].metric("尝试 / 重试", f"{data.get('attempt_count', 0)} / {data.get('retry_count', 0)}")
    checks = {
        "base_url": data.get("base_url"), "api_key_present": data.get("api_key_present"),
        "network_reachable": data.get("network_reachable"),
        "simple_test_success": data.get("simple_test_success"),
        "real_llm_success": data.get("real_llm_success"),
        "http_status_code": data.get("http_status_code"),
        "failure_category": _failure_label(data.get("failure_category")),
        "final_result_source": _source_label(str(data.get("final_result_source", "none"))),
    }
    st.json(checks)
    if data.get("real_llm_success"):
        st.success(f"真实 LLM 最小调用成功：{data.get('content_preview', '')}")
    elif data.get("provider") == "mock":
        st.error("连接测试实际使用了 Mock 客户端，没有验证真实 LLM 连通性。")
    else:
        st.error(f"真实 LLM 调用失败：{_failure_label(data.get('failure_category'))}；{data.get('error') or '未返回错误正文'}")


def render_run_quality_alerts(scheduling: dict[str, Any], simulation: dict[str, Any]) -> None:
    """Explain execution-quality failures on the Run page."""
    metrics = simulation.get("metrics", {}) if isinstance(simulation.get("metrics"), dict) else {}
    completion = metrics.get("completion_rate", simulation.get("completion_rate"))
    failed = simulation.get("failed_tasks", []) or metrics.get("failed_tasks", [])
    replan_count = len(simulation.get("replan_results", [])) or metrics.get("replan_count", 0)
    battery = metrics.get("min_battery", metrics.get("minimum_battery"))
    warnings = []
    if completion is not None and float(completion) < 1:
        warnings.append(f"执行完成率 {float(completion):.1%}，存在未完成任务")
    if failed:
        warnings.append(f"失败任务 {len(failed) if isinstance(failed, list) else failed}")
    if replan_count:
        warnings.append(f"发生重规划 {replan_count} 次")
    try:
        if battery is not None and float(battery) < 0:
            st.error(f"执行层失败信号：min battery = {float(battery):.2f}，表示能源不可持续 / 调度质量不足。")
        elif battery is not None and float(battery) < 20:
            warnings.append(f"最低电量 {float(battery):.2f}，存在低电量风险")
    except (TypeError, ValueError):
        pass
    if warnings:
        st.warning("运行结果告警：" + "；".join(warnings) + "。这些是仿真执行质量信号，不等同于算法评分字段。")


def _request_result(value: Any, source: Any) -> str:
    return {"real_success": "真实 LLM 成功", "real_recovered": "真实 LLM 重试后成功", "real_failed": "真实 LLM 失败", "local_not_requested": "未请求真实 LLM"}.get(str(value), "真实 LLM 成功" if source == "real_api" else "真实 LLM 失败后回退" if source == "mock_fallback" else "本地/Mock")


def _source_label(source: str) -> str:
    return {"real_api": "真实 LLM", "real_api_failed": "真实 LLM 失败", "mock_fallback": "失败后 Mock fallback", "mock_local": "Mock / 本地模式", "fast_local": "Fast 本地非关键调用", "not_called": "未调用", "none": "无"}.get(source, source)


def _failure_label(value: Any) -> str:
    labels = {"connection_error": "连接失败", "authentication_error": "认证失败", "empty_response": "响应为空", "empty_content": "响应为空", "timeout": "请求超时", "json_parse_failure": "JSON 解析失败", "structured_schema_failure": "JSON 结构不符合契约", "safety_policy_rejected": "安全策略拒绝", "context_too_large": "上下文过大", "rate_limited": "请求限流", "provider_server_error": "模型服务端错误", "invalid_request": "请求格式错误", "configuration_missing": "配置缺失", "client_initialization_error": "客户端初始化失败"}
    return labels.get(str(value), str(value or ""))


def _retry_reason_label(value: Any) -> str:
    labels = {
        "token_limit": "Token不足自动扩容",
        "json_repair": "结构化JSON修复",
        "empty_content": "空响应恢复",
    }
    values = [item for item in str(value or "").split(",") if item]
    return "、".join(labels.get(item, item) for item in values)


def _short(value: Any, limit: int = 150) -> str:
    text = str(value or "")
    return text if len(text) <= limit else text[:limit] + "…"
