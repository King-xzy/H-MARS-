"""Schedule plan summary component."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from hmars.dashboard.charts import make_metrics_bar_chart
from hmars.dashboard.layout import render_json_expander
from hmars.dashboard.plan_display import plan_display_fields
from hmars.presentation.display_labels import (
    display_field_name,
    display_status,
    display_strategy_name,
    project_display_text,
    short_id,
)


def render_plan_view(plan_summary: dict) -> None:
    """Render best plan summary from API or artifact data."""

    if not plan_summary:
        st.info("暂无最佳方案摘要。")
        return
    st.subheader("最佳调度方案")
    metrics = plan_summary.get("metrics", {}) if isinstance(plan_summary.get("metrics"), dict) else {}
    if not metrics:
        metrics = {
            "best_score": plan_summary.get("best_score", 0),
            "rule_compliance_score": plan_summary.get("rule_compliance_score", 0),
            "traffic_severity_score": plan_summary.get("traffic_severity_score", 0),
            "energy_risk_score": plan_summary.get("energy_risk_score", 0),
        }
    plan_id = plan_summary.get("best_plan_id") or plan_summary.get("plan_id")
    plan_fields = plan_display_fields(plan_id)
    cols = st.columns(5)
    cols[0].metric("方案名称", plan_fields["方案名称"])
    cols[1].metric("调度方案编号", plan_fields["调度方案编号"])
    cols[2].metric(
        "策略",
        display_strategy_name(
            plan_summary.get("strategy_name") or plan_id
        ),
    )
    cols[3].metric("综合得分", plan_summary.get("best_score") or metrics.get("llm_adjusted_score") or metrics.get("game_total_score", "-"))
    cols[4].metric("规则合规分", metrics.get("rule_compliance_score", "-"))
    if metrics.get("llm_adjusted_score") is not None:
        st.caption(
            f"基础得分：{metrics.get('base_score', metrics.get('game_total_score', '-'))} | "
            f"LLM 调整后得分：{metrics.get('llm_adjusted_score')} | "
            f"调整幅度：{metrics.get('score_delta', 0)}"
        )
    st.plotly_chart(make_metrics_bar_chart(metrics), use_container_width=True, key="plan_metrics_bar_chart")
    _render_breakdown(metrics)
    _render_assignments(plan_summary)
    _render_conflicts(metrics)
    violations = plan_summary.get("violations", [])
    if violations:
        st.warning("\n".join(project_display_text(item) for item in violations))
    render_json_expander("方案详情 JSON", plan_summary)


def _render_breakdown(metrics: dict) -> None:
    breakdown = metrics.get("game_score_breakdown", {}) if isinstance(metrics, dict) else {}
    if not isinstance(breakdown, dict) or not breakdown:
        return
    st.subheader("综合评分拆解")
    rows = [
        {"维度": "订单完成", "得分": breakdown.get("order_fulfillment_score")},
        {"维度": "截止时间", "得分": breakdown.get("deadline_satisfaction_score")},
        {"维度": "路径效率", "得分": breakdown.get("path_efficiency_score")},
        {"维度": "交通安全", "得分": breakdown.get("traffic_safety_score")},
        {"维度": "电量安全", "得分": breakdown.get("energy_safety_score")},
        {"维度": "充电效率", "得分": breakdown.get("charging_efficiency_score")},
        {"维度": "负载均衡", "得分": breakdown.get("load_balance_score")},
        {"维度": "规则合规", "得分": breakdown.get("rule_compliance_score")},
        {"维度": "最终综合得分", "得分": breakdown.get("total_score")},
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _render_assignments(plan_summary: dict) -> None:
    assignments = plan_summary.get("assignments", [])
    if assignments:
        st.subheader("任务分配")
        rows = _assignment_rows(assignments)
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _assignment_rows(assignments: list[object]) -> list[dict[str, object]]:
    """Build reader-facing assignment rows from legacy and nested paths."""

    rows: list[dict[str, object]] = []
    for item in assignments:
        if not isinstance(item, dict):
            continue
        path_value = item.get("path") or item.get("route") or []
        if isinstance(path_value, dict):
            path = (
                path_value.get("path")
                or path_value.get("nodes")
                or path_value.get("waypoints")
                or []
            )
        else:
            path = path_value
        rows.append({
            "任务编号": short_id(item.get("task_id"), "task"),
            "订单编号": short_id(item.get("order_id"), "order"),
            "分配机器人": short_id(item.get("robot_id"), "robot"),
            "计划开始时刻": item.get("planned_start_time", item.get("start_time")),
            "计划完成时刻": item.get("planned_end_time", item.get("finish_time")),
            "路径节点数": len(path) if isinstance(path, list) else "-",
            "状态": display_status(item.get("status")),
        })
    return rows


def _render_conflicts(metrics: dict) -> None:
    conflict_details = metrics.get("traffic_conflict_details", []) if isinstance(metrics, dict) else []
    if conflict_details:
        st.subheader("交通冲突详情")
        frame = pd.DataFrame(conflict_details)
        for column in frame.columns:
            frame[column] = frame[column].map(
                lambda value: project_display_text(value)
                if isinstance(value, str)
                else value
            )
        frame = frame.rename(
            columns={key: display_field_name(key) for key in frame.columns}
        )
        st.dataframe(frame, use_container_width=True, hide_index=True)
