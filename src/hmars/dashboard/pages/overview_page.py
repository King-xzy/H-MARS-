"""Overview page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from hmars.dashboard.api_client import HmarsApiClient
from hmars.dashboard.layout import render_section_title, render_warning_box
from hmars.dashboard.session_state import get_last_full_run_result
from hmars.presentation.display_labels import display_status, short_id


def render_overview_page(client: HmarsApiClient) -> None:
    """Render dashboard overview."""

    render_section_title("概览", "项目状态、后端连接、LLM 状态和最近运行结果。")
    st.info(
        "H-MARS 是一个融合传统调度算法和大模型多智能体的智能仓储机器人调度、"
        "规则审查、动态重规划与仿真验证平台。"
    )
    st.markdown(
        "**系统流程：** 仓库数据 -> WES 任务波次 -> MRTA 任务分配 -> MAPF 路径规划 -> "
        "交通分析 -> 充电调度 -> RuleRAG 规则检查 -> GameScoring 博弈评分 -> "
        "多智能体裁决 -> 仿真执行 -> 报告输出"
    )
    st.subheader("系统模块分工")
    st.dataframe(
        pd.DataFrame(
            [
                {"模块": "传统算法", "职责": "任务分配、路径规划、交通冲突、充电分析、评分和仿真执行"},
                {"模块": "大模型 Agent", "职责": "解释证据、协作讨论、风险审查、裁决和报告生成"},
                {"模块": "RuleRAG", "职责": "检索仓库规则并判断调度方案是否合规"},
                {"模块": "A2A", "职责": "记录 Agent 间结构化消息和意见，形成协作证据链"},
                {"模块": "MCP 工具链", "职责": "统一封装并调用底层 WES/MRTA/MAPF/Traffic/Charging/GameScoring 工具"},
            ]
        ),
        use_container_width=True,
    )

    health = client.health()
    if health["success"]:
        st.success("FastAPI 后端已连接。")
        st.json(health["data"])
    else:
        render_warning_box("FastAPI 后端未连接。请先运行：uvicorn hmars.api.app:app --reload")

    _render_llm_status(client)
    _render_latest_run_summary()
    _render_module_summary()

    runs = client.list_runs(limit=10)
    if runs["success"]:
        st.write("最近运行任务")
        frame = pd.DataFrame(runs["data"])
        if "run_id" in frame:
            frame["运行编号"] = frame["run_id"].map(
                lambda value: short_id(value, "run")
            )
        if "status" in frame:
            frame["运行状态"] = frame["status"].map(display_status)
        frame = frame.drop(columns=["run_id", "status"], errors="ignore")
        st.dataframe(frame, use_container_width=True)


def _render_module_summary() -> None:
    modules = [
        "Data loading",
        "WES",
        "MRTA",
        "MAPF",
        "Traffic",
        "Charging",
        "RuleRAG",
        "LLM",
        "LangGraph",
        "Simulation",
        "FastAPI",
        "Streamlit",
    ]
    st.subheader("模块完成情况")
    st.dataframe(pd.DataFrame({"模块": modules, "状态": ["已完成"] * len(modules)}), use_container_width=True)


def _render_latest_run_summary() -> None:
    """Render summary from the latest full-run in session state."""

    result = get_last_full_run_result()
    st.subheader("最新运行摘要")
    if not result:
        st.info("暂无运行结果，请先进入“运行 H-MARS”页面执行一次调度。")
        return
    scheduling = result.get("scheduling", {}) if isinstance(result, dict) else {}
    simulation = result.get("simulation", {}) if isinstance(result, dict) else {}
    metadata = result.get("metadata", {}) if isinstance(result, dict) else {}
    sched_meta = scheduling.get("metadata", {}) if isinstance(scheduling, dict) else {}
    metrics = scheduling.get("metrics", {}) if isinstance(scheduling, dict) else {}
    cards = {
        "最佳方案": short_id(
            scheduling.get("best_plan_id") or scheduling.get("plan_id"),
            "plan",
        ),
        "完成率": simulation.get("completion_rate", "-") if isinstance(simulation, dict) else "-",
        "规则风险": scheduling.get("rule_violation_count", metrics.get("rule_violation_count", "-")),
        "交通风险": scheduling.get("traffic_conflict_count", metrics.get("traffic_conflict_count", "-")),
        "低电量风险": scheduling.get("energy_low_battery_robot_count", metrics.get("energy_low_battery_robot_count", "-")),
        "LLM 状态": metadata.get("agent_llm_source_summary", sched_meta.get("agent_llm_source_summary", "-")),
    }
    cols = st.columns(3)
    for index, (label, value) in enumerate(cards.items()):
        cols[index % 3].metric(label, value)


def _render_llm_status(client: HmarsApiClient) -> None:
    """Render current backend LLM runtime status."""

    response = client.llm_status()
    st.subheader("LLM 状态")
    if not response["success"]:
        render_warning_box(response["error"] or "无法加载 LLM 状态。")
        return
    data = response["data"] or {}
    cols = st.columns(4)
    cols[0].metric("use_llm", str(data.get("use_llm")))
    cols[1].metric("provider", str(data.get("llm_provider")))
    cols[2].metric("active client", str(data.get("active_client_type")))
    cols[3].metric("model", str(data.get("model")))
    details = {
        "api_key_present": data.get("api_key_present"),
        "base_url": data.get("base_url"),
        "fallback_to_mock": data.get("fallback_to_mock"),
        "require_real_api": data.get("require_real_api"),
        "last_error": data.get("last_error"),
    }
    if data.get("active_client_type") == "OpenAICompatibleLLMClient":
        st.success("当前真实 LLM client 已启用。")
    elif data.get("fallback_to_mock"):
        st.warning("当前允许 MockLLM fallback。")
    else:
        st.info("当前未启用真实 LLM client。")
    if data.get("last_error"):
        st.error("LLM client 状态检查发现错误。")
        with st.expander("LLM status last_error", expanded=False):
            st.code(str(data.get("last_error")), language="text")
    st.json(details)
