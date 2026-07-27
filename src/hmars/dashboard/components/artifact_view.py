"""Manifest-bound artifact browser component."""

from __future__ import annotations

import json
from pathlib import PurePosixPath
from typing import Any

import pandas as pd
import streamlit as st

from hmars.dashboard.api_client import HmarsApiClient
from hmars.dashboard.layout import render_warning_box
from hmars.dashboard.session_state import (
    get_selected_evidence_run_id,
    set_selected_artifact,
    set_selected_evidence_run_id,
)


ARTIFACT_FIELDS = (
    "planning_quality_artifact",
    "simulation_quality_artifact",
    "final_acceptance_artifact",
    "a2a_messages_artifact",
    "a2a_opinions_artifact",
    "optimization_trace_artifact",
    "simulation_artifact",
    "runtime_conflict_artifact",
    "final_report_artifact",
    "planning_report_artifact",
    "llm_trace_artifact",
)


def _manifest_artifact_rows(manifest: dict[str, Any]) -> list[dict[str, str]]:
    """Return de-duplicated artifacts registered by one run manifest."""

    roles_by_path: dict[str, set[str]] = {}
    for role, path in (manifest.get("artifact_index") or {}).items():
        if path:
            roles_by_path.setdefault(str(path), set()).add(str(role))
    for path in manifest.get("schedule_artifacts", []) or []:
        if path:
            roles_by_path.setdefault(str(path), set()).add("schedule_artifact")
    for field in ARTIFACT_FIELDS:
        path = manifest.get(field)
        if path:
            roles_by_path.setdefault(str(path), set()).add(field)

    rows: list[dict[str, str]] = []
    for path in sorted(roles_by_path):
        relative = PurePosixPath(path)
        rows.append(
            {
                "文件": relative.name,
                "目录": relative.parts[0] if relative.parts else "-",
                "证据角色": ", ".join(sorted(roles_by_path[path])),
                "相对路径": path,
                "run_id": str(manifest.get("run_id") or ""),
            }
        )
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


def render_artifact_view(client: HmarsApiClient, limit: int = 100) -> None:
    """Render artifacts from one explicitly selected manifest-backed run."""

    st.markdown(
        "本页只浏览所选 run manifest 已登记的证据；缺失文件不会由其他运行的 "
        "latest artifact 补齐。"
    )
    persisted = client.list_persisted_runs(limit=limit)
    if not persisted["success"]:
        render_warning_box(persisted["error"] or "无法读取历史运行清单。")
        return
    run_rows = (persisted.get("data") or {}).get("runs", [])
    run_ids = [
        str(row.get("run_id"))
        for row in run_rows
        if row.get("run_id") and row.get("status") != "invalid_manifest"
    ]
    if not run_ids:
        render_warning_box("当前没有可读取的 run manifest。")
        return

    selected = get_selected_evidence_run_id()
    default_index = run_ids.index(selected) if selected in run_ids else 0
    run_id = st.selectbox(
        "运行 ID",
        run_ids,
        index=default_index,
        help="历史证据必须显式选择 run_id。",
    )
    set_selected_evidence_run_id(run_id)
    manifest_response = client.get_run_manifest(run_id)
    if not manifest_response["success"]:
        render_warning_box(
            manifest_response["error"] or f"当前运行缺失 manifest：{run_id}"
        )
        return
    manifest = manifest_response.get("data") or {}
    rows = _manifest_artifact_rows(manifest)
    if not rows:
        render_warning_box("当前运行的 manifest 未登记 artifact。")
        return

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    artifact_path = st.selectbox("证据文件", [row["相对路径"] for row in rows])
    selected_row = next(row for row in rows if row["相对路径"] == artifact_path)
    set_selected_artifact("run_manifest", artifact_path)
    content_response = client.get_run_artifact(run_id, artifact_path)
    if not content_response["success"]:
        render_warning_box(
            content_response["error"]
            or f"当前运行缺失 artifact：{artifact_path}"
        )
        return

    envelope = content_response.get("data") or {}
    content = envelope.get("content")
    cols = st.columns(3)
    cols[0].metric("run_id", run_id)
    cols[1].metric("证据角色", selected_row["证据角色"])
    cols[2].metric("内容类型", envelope.get("content_type", "-"))
    st.text_input("证据相对路径", value=artifact_path)
    st.download_button(
        "下载当前运行证据",
        _content_to_download(content),
        file_name=PurePosixPath(artifact_path).name,
    )

    st.subheader("预览摘要")
    summary = _content_summary(content)
    if isinstance(summary, dict):
        st.json(summary)
    else:
        st.text(summary)
    with st.expander("查看内容", expanded=False):
        if isinstance(content, (dict, list)):
            st.json(content)
        elif artifact_path.endswith(".md"):
            st.markdown(content or "")
        else:
            st.text(content or "")
