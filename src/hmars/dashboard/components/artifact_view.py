"""Artifact browser component."""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

import pandas as pd
import streamlit as st

from hmars.dashboard.api_client import HmarsApiClient
from hmars.dashboard.data_adapters import extract_artifact_list
from hmars.dashboard.layout import render_warning_box
from hmars.dashboard.session_state import set_selected_artifact

ALLOWED_TYPES = ["schedules", "reports", "traces", "logs", "metrics"]
TYPE_LABELS = {
    "schedules": "调度与仿真结果",
    "reports": "报告",
    "traces": "Agent traces",
    "logs": "日志",
    "metrics": "指标",
}


def _collect_artifacts(client: HmarsApiClient, limit: int) -> list[dict[str, Any]]:
    rows = []
    for artifact_type in ALLOWED_TYPES:
        response = client.list_artifacts(artifact_type, limit=limit)
        if not response["success"]:
            continue
        for item in extract_artifact_list(response):
            rows.append(
                {
                    "文件名": item.get("filename"),
                    "类型": TYPE_LABELS.get(artifact_type, artifact_type),
                    "artifact_type": artifact_type,
                    "角色": item.get("artifact_role", "-"),
                    "run_id": item.get("run_id") or "latest_run",
                    "大小": item.get("size_bytes", item.get("size", 0)),
                    "修改时间": item.get("modified_time_iso", item.get("modified_time", "-")),
                    "路径": item.get("path"),
                }
            )
    rows.sort(key=lambda item: str(item.get("修改时间", "")), reverse=True)
    return rows


def _content_to_download(content: Any) -> str:
    if isinstance(content, str):
        return content
    return json.dumps(content, ensure_ascii=False, indent=2)


def _content_summary(content: Any) -> Any:
    if isinstance(content, list):
        return {"类型": "list", "条目数": len(content), "前 3 条": content[:3]}
    if isinstance(content, dict):
        return {"类型": "dict", "字段": sorted(content.keys())[:30]}
    text = str(content)
    return text[:1200] + ("..." if len(text) > 1200 else "")


def render_artifact_view(client: HmarsApiClient, limit: int = 20) -> None:
    """Render artifact list and selected content."""

    st.markdown("本页汇总 outputs 下的调度、仿真、Agent 协作、LLM trace、规则和报告文件，用于复盘完整运行过程。")
    rows = _collect_artifacts(client, limit)
    if not rows:
        render_warning_box("暂无输出文件。请先运行 H-MARS。")
        return

    groups = defaultdict(list)
    for row in rows:
        groups[row["run_id"]].append(row)
    run_id = st.selectbox("运行分组", list(groups.keys()))
    visible = groups[run_id]
    st.dataframe(pd.DataFrame(visible), use_container_width=True)

    filename = st.selectbox("文件", [item["文件名"] for item in visible])
    selected = next(item for item in visible if item["文件名"] == filename)
    if "/" in filename or "\\" in filename or ".." in filename:
        render_warning_box("文件名非法。")
        return
    set_selected_artifact(selected["artifact_type"], filename)
    content_response = client.get_artifact(selected["artifact_type"], filename)
    if not content_response["success"]:
        render_warning_box(content_response["error"] or "Cannot read artifact.")
        return
    data = content_response["data"]
    content = data.get("content") if isinstance(data, dict) else data
    metadata = data.get("metadata", {}) if isinstance(data, dict) else {}

    cols = st.columns(3)
    cols[0].metric("文件角色", metadata.get("artifact_role", selected.get("角色")))
    cols[1].metric("大小 bytes", metadata.get("size_bytes", selected.get("大小")))
    cols[2].metric("是否截断", metadata.get("truncated", False))
    st.text_input("复制路径", value=str(metadata.get("path", selected.get("路径", ""))))
    st.download_button("下载完整文件", _content_to_download(content), file_name=filename)

    st.subheader("预览摘要")
    summary = _content_summary(content)
    if isinstance(summary, dict):
        st.json(summary)
    else:
        st.text(summary)
    if metadata.get("truncated"):
        st.warning("当前预览已截断；请使用下载按钮获取完整文件内容。")
    with st.expander("查看内容", expanded=False):
        if isinstance(content, (dict, list)):
            st.json(content)
        elif filename.endswith(".md"):
            st.markdown(content or "")
        else:
            st.text(content or "")
