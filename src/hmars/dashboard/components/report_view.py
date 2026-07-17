"""Report viewer component."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from hmars.dashboard.api_client import HmarsApiClient
from hmars.dashboard.data_adapters import extract_artifact_list, parse_report_markdown
from hmars.dashboard.layout import render_warning_box
from hmars.dashboard.plan_display import plan_display_fields
from hmars.dashboard.session_state import get_last_full_run_result


def _report_type(filename: str) -> str:
    if filename.startswith("dispatch_report"):
        return "调度报告"
    if filename.startswith("simulation_report"):
        return "仿真报告"
    if "a2a" in filename or "agent" in filename:
        return "Agent 协作报告"
    if "rule" in filename:
        return "规则报告"
    return "报告"


def _current_report_files() -> list[str]:
    result = get_last_full_run_result() or {}
    artifacts = result.get("artifacts", {}) if isinstance(result, dict) else {}
    paths = [artifacts.get("report_path"), artifacts.get("simulation_report_path")]
    return [Path(str(path)).name for path in paths if path]


def _risk_rows(markdown: str) -> list[dict]:
    rows = []
    for line in markdown.splitlines():
        text = line.strip(" -")
        if any(token in text for token in ["风险", "违规", "失败", "冲突", "低电量", "人工审核"]):
            rows.append({"风险说明": text})
    return rows[:20]


def _summary_cards(filename: str, markdown: str) -> None:
    cols = st.columns(4)
    cols[0].metric("报告类型", _report_type(filename))
    cols[1].metric("字符数", len(markdown))
    cols[2].metric("风险条目", len(_risk_rows(markdown)))
    cols[3].metric("文件名", filename[:24] + ("..." if len(filename) > 24 else ""))


def render_report_view(client: HmarsApiClient, limit: int = 20) -> None:
    """Render markdown report artifacts."""

    st.markdown("本页用于查看调度报告、仿真报告和规则/Agent 复盘材料，便于老师汇报和问题追踪。")
    response = client.list_artifacts("reports", limit=limit)
    if not response["success"]:
        render_warning_box(response["error"] or "Cannot list reports.")
        return
    reports = extract_artifact_list(response)
    if not reports:
        st.info("暂无报告文件。请先运行 H-MARS。")
        return
    current = _current_report_files()
    filenames = [item["filename"] for item in reports]
    ordered = [name for name in current if name in filenames] + [name for name in filenames if name not in current]
    filename = st.selectbox("报告文件", ordered)
    selected_meta = next((item for item in reports if item["filename"] == filename), {})
    st.caption(f"报告类型：{_report_type(filename)} | 修改时间：{selected_meta.get('modified_time_iso', '-')}")
    content_response = client.get_artifact("reports", filename)
    if not content_response["success"]:
        render_warning_box(content_response["error"] or "Cannot read report.")
        return
    markdown = parse_report_markdown(content_response)
    _summary_cards(filename, markdown)
    _render_optimization_recap()
    risk_rows = _risk_rows(markdown)
    if risk_rows:
        st.subheader("风险摘要")
        st.dataframe(pd.DataFrame(risk_rows), use_container_width=True)
    st.download_button("下载完整报告", markdown, file_name=filename)
    st.markdown(markdown)


def _render_optimization_recap() -> None:
    result = get_last_full_run_result() or {}
    scheduling = result.get("scheduling", {}) if isinstance(result, dict) else {}
    if not isinstance(scheduling, dict):
        return
    gate = scheduling.get("plan_quality_gate") or {}
    initial_gate = scheduling.get("initial_plan_quality_gate") or {}
    advice = scheduling.get("llm_optimization_advice") or {}
    trace = scheduling.get("optimization_trace") or {}
    if not any([gate, advice, trace]):
        return
    st.subheader("调度优化闭环复盘")
    plan_fields = plan_display_fields(trace.get("final_plan_id") or scheduling.get("best_plan_id"))
    cols = st.columns(5)
    cols[0].metric("最终方案名称", plan_fields["方案名称"])
    cols[1].metric("最终方案编号", plan_fields["方案编号"])
    cols[2].metric("初始质量", initial_gate.get("quality_level", "-") if isinstance(initial_gate, dict) else "-")
    cols[3].metric("最终质量", gate.get("quality_level", "-") if isinstance(gate, dict) else "-")
    cols[4].metric("得分变化", trace.get("score_improvement", scheduling.get("score_delta", "-")) if isinstance(trace, dict) else "-")
    if isinstance(gate, dict) and gate.get("reasons"):
        st.markdown("**质量门控原因：** " + "；".join(str(item) for item in gate.get("reasons", [])))
    if isinstance(advice, dict) and advice.get("directives"):
        rows = [
            {
                "优化动作": item.get("action"),
                "原因": item.get("reason"),
                "预期效果": item.get("expected_effect"),
                "强度": item.get("strength"),
            }
            for item in advice.get("directives", [])
            if isinstance(item, dict)
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    if isinstance(trace, dict) and trace.get("algorithm_boundary"):
        st.info(trace["algorithm_boundary"])
