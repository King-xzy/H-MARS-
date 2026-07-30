"""Manifest-bound final report viewer component."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import pandas as pd
import streamlit as st

from hmars.dashboard.api_client import HmarsApiClient
from hmars.dashboard.data_adapters import parse_report_markdown, parse_schedule_artifact
from hmars.dashboard.layout import render_warning_box
from hmars.dashboard.session_state import (
    get_last_full_run_result,
    get_selected_evidence_run_id,
    set_selected_evidence_run_id,
)
from hmars.presentation.display_labels import (
    artifact_display,
    display_ref,
    display_status,
    project_display_text,
    short_id,
)


STATUS_LABELS = {
    "manual_review": "需要人工复核",
    "approved": "已批准执行",
    "approved_with_warnings": "已批准，保留风险提示",
    "rejected": "已拒绝",
    "judge_resolved": "裁决已完成",
}


def _status_label(value: object) -> str:
    return display_status(value)


def _report_type(filename: str) -> str:
    if filename.startswith("dispatch_report"):
        return "调度报告"
    if filename.startswith("simulation_report"):
        return "仿真报告"
    if "a2a" in filename or "agent" in filename:
        return "智能体协作报告"
    if "rule" in filename:
        return "规则报告"
    return "最终运行证据报告"


def _selected_run_id() -> str | None:
    selected = get_selected_evidence_run_id()
    if selected:
        return str(selected)
    result = get_last_full_run_result() or {}
    run_id = result.get("run_id") if isinstance(result, dict) else None
    return str(run_id) if run_id else None


def _manifest_from_response(response: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(response, dict) or response.get("success") is False:
        return {}
    data = response.get("data", response)
    return data if isinstance(data, dict) else {}


def _load_run_manifest(
    client: HmarsApiClient,
    run_id: str,
) -> tuple[dict[str, Any], str | None]:
    response = client.get_run_manifest(run_id)
    manifest = _manifest_from_response(response)
    if manifest:
        return manifest, None
    return {}, response.get("error") or (
        f"当前运行 {short_id(run_id, 'run')} 缺失运行证据清单"
    )


def _load_json_artifact(
    client: HmarsApiClient,
    run_id: str,
    artifact_path: object,
) -> tuple[dict[str, Any], str | None]:
    if not artifact_path:
        return {}, "当前运行证据清单未登记该证据文件。"
    response = client.get_run_artifact(run_id, str(artifact_path))
    if not response.get("success"):
        return {}, response.get("error") or "读取当前运行证据文件失败"
    parsed = parse_schedule_artifact(response)
    return (parsed, None) if isinstance(parsed, dict) else ({}, "当前运行证据文件格式无效")


def _risk_rows(markdown: str) -> list[dict]:
    rows = []
    for line in markdown.splitlines():
        text = line.strip(" -")
        if any(token in text for token in ["风险", "违规", "失败", "冲突", "低电量", "人工审核", "人工复核"]):
            rows.append({"风险说明": text})
    return rows[:20]


def _summary_cards(filename: str, markdown: str) -> None:
    cols = st.columns(4)
    cols[0].metric("报告类型", _report_type(filename))
    cols[1].metric("字符数", len(markdown))
    cols[2].metric("风险条目", len(_risk_rows(markdown)))
    cols[3].metric("证据名称", artifact_display(filename))


def _render_run_selector() -> str | None:
    run_id = _selected_run_id()
    with st.expander("按运行编号查看历史报告", expanded=run_id is None):
        historical_run_id = st.text_input(
            "历史运行原始标识",
            value="",
            placeholder="必须明确输入；不会自动读取其他运行的最新证据",
            key="reports_explicit_historical_run_id",
        )
        if st.button("读取该次运行的最终报告", key="reports_select_historical_run"):
            requested = historical_run_id.strip()
            if requested:
                set_selected_evidence_run_id(requested)
                run_id = requested
            else:
                st.warning("请输入明确的历史运行原始标识。")
    return run_id


def render_report_view(client: HmarsApiClient, limit: int = 20) -> None:
    """Render only the selected run's manifest-bound final report."""

    del limit  # Legacy signature compatibility; reports no longer use a latest list.
    st.markdown("本页只读取当前选定运行的最终报告，不会使用其他运行的最新证据补齐缺失项。")
    run_id = _render_run_selector()
    if not run_id:
        render_warning_box("尚未选定运行。请先完成一次运行，或明确输入历史运行原始标识。")
        return

    manifest, manifest_error = _load_run_manifest(client, run_id)
    if manifest_error:
        render_warning_box(manifest_error)
        return
    if str(manifest.get("run_id") or "") != run_id:
        render_warning_box(
            "运行证据绑定不一致：请求 "
            f"{short_id(run_id, 'run')}，返回 "
            f"{short_id(manifest.get('run_id'), 'run')}。"
        )
        return

    report_path = manifest.get("final_report_artifact")
    if not report_path:
        render_warning_box(
            "当前运行缺失最终报告证据；未使用其他运行的最新报告补齐。"
        )
        return
    content_response = client.get_run_artifact(run_id, str(report_path))
    if not content_response.get("success"):
        render_warning_box(
            content_response.get("error")
            or "当前运行缺失最终报告证据"
        )
        return
    markdown = parse_report_markdown(content_response)
    if not markdown:
        render_warning_box(
            "当前运行的最终报告为空或格式无效；未读取其他运行补齐。"
        )
        return

    final_acceptance, acceptance_error = _load_json_artifact(
        client,
        run_id,
        manifest.get("final_acceptance_artifact"),
    )
    filename = Path(str(report_path)).name
    st.caption(
        f"运行证据：{display_ref(run_id, 'run')} | "
        f"报告绑定方案：{display_ref(manifest.get('report_plan_id'), 'plan')} | "
        f"证据类型：{artifact_display(report_path)}"
    )
    with st.expander("技术追溯信息", expanded=False):
        st.json({
            "运行原始标识": run_id,
            "报告方案原始标识": manifest.get("report_plan_id"),
            "证据文件路径": report_path,
        })
    _summary_cards(filename, markdown)
    _render_evidence_recap(manifest, final_acceptance)
    if acceptance_error:
        st.warning(f"当前运行的最终验收证据缺失：{acceptance_error}")
    projected_markdown = _project_report_markdown(markdown, manifest)
    risk_rows = _risk_rows(projected_markdown)
    if risk_rows:
        st.subheader("风险摘要")
        st.dataframe(pd.DataFrame(risk_rows), use_container_width=True)
    st.download_button(
        "下载当前运行最终报告",
        projected_markdown,
        file_name="H-MARS最终运行报告.md",
    )
    st.markdown(projected_markdown)


def _build_evidence_recap(
    manifest: dict[str, Any],
    final_acceptance: dict[str, Any],
) -> dict[str, Any]:
    return {
        "initial_plan_id": manifest.get("initial_best_plan_id") or "-",
        "judge_selected_candidate_id": manifest.get("judge_selected_candidate_id") or "-",
        "optimized_plan_id": manifest.get("adopted_optimized_plan_id") or "-",
        "final_executed_plan_id": manifest.get("simulation_final_plan_id") or "-",
        "planning_quality": final_acceptance.get("planning_quality") or "-",
        "execution_quality": final_acceptance.get("execution_quality") or "-",
        "final_acceptance": final_acceptance.get("final_status") or "-",
    }


def _render_evidence_recap(
    manifest: dict[str, Any],
    final_acceptance: dict[str, Any],
) -> None:
    summary = _build_evidence_recap(manifest, final_acceptance)
    st.subheader("同一运行证据链")
    plan_cols = st.columns(4)
    plan_cols[0].metric("初始方案", short_id(summary["initial_plan_id"], "plan"))
    plan_cols[1].metric(
        "综合裁决候选",
        short_id(summary["judge_selected_candidate_id"], "candidate"),
    )
    plan_cols[2].metric("优化后方案", short_id(summary["optimized_plan_id"], "plan"))
    plan_cols[3].metric(
        "最终执行方案",
        short_id(summary["final_executed_plan_id"], "plan"),
    )
    quality_cols = st.columns(3)
    quality_cols[0].metric("规划质量", _status_label(summary["planning_quality"]))
    quality_cols[1].metric("执行质量", _status_label(summary["execution_quality"]))
    quality_cols[2].metric("最终验收状态", _status_label(summary["final_acceptance"]))


def _project_report_markdown(
    markdown: str,
    manifest: dict[str, Any],
) -> str:
    """Project report evidence by semantic role, never by ambiguous global ID."""

    projected = str(markdown)
    roles = [
        (
            manifest.get("judge_selected_candidate_id"),
            "candidate",
            (
                "judge_selected_candidate_id",
                "selected_plan_id",
                "Judge 选择候选",
                "综合裁决候选",
                "裁决候选",
            ),
        ),
        (
            manifest.get("initial_best_plan_id"),
            "plan",
            (
                "initial_best_plan_id",
                "initial_plan_id",
                "初始最优方案",
                "初始方案",
            ),
        ),
        (
            manifest.get("adopted_optimized_plan_id"),
            "plan",
            (
                "adopted_optimized_plan_id",
                "optimized_plan_id",
                "采纳的优化方案",
                "优化后方案",
            ),
        ),
        (
            manifest.get("simulation_final_plan_id"),
            "plan",
            (
                "simulation_final_plan_id",
                "final_executed_plan_id",
                "仿真最终方案",
                "最终执行方案",
            ),
        ),
        (
            manifest.get("report_plan_id"),
            "plan",
            ("report_plan_id", "报告绑定方案"),
        ),
        (
            manifest.get("run_id"),
            "run",
            ("run_id", "运行编号"),
        ),
    ]
    for raw_value, kind, labels in roles:
        if not raw_value:
            continue
        raw = str(raw_value)
        rendered = display_ref(raw, kind)
        for label in labels:
            escaped_label = re.escape(label)
            escaped_raw = re.escape(raw)
            # Inline key/value and normal prose forms.
            projected = re.sub(
                rf"({escaped_label}\s*(?:(?:[:=：]|为)\s*)?)"
                rf"`?{escaped_raw}`?",
                lambda match, value=rendered: match.group(1) + value,
                projected,
            )
            # Markdown table cells: | field | raw-value |
            projected = re.sub(
                rf"(\|\s*{escaped_label}\s*\|\s*)`?{escaped_raw}`?(?=\s*\|)",
                lambda match, value=rendered: match.group(1) + value,
                projected,
            )

    # Unlabelled occurrences use plan semantics when a value has multiple
    # roles. Candidate-specific contexts above have already received C- refs.
    fallback_roles: dict[str, set[str]] = {}
    for raw_value, kind, _ in roles:
        if raw_value:
            fallback_roles.setdefault(str(raw_value), set()).add(kind)
    for raw, kinds in sorted(
        fallback_roles.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    ):
        kind = "plan" if "plan" in kinds else next(iter(kinds))
        projected = re.sub(
            rf"(?<![A-Za-z0-9_])`?{re.escape(raw)}`?(?![A-Za-z0-9_])",
            display_ref(raw, kind),
            projected,
        )
    return project_display_text(projected)
