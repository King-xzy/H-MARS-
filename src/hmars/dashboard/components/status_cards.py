"""Status card components."""

from __future__ import annotations

import streamlit as st

from hmars.presentation.display_labels import display_status, short_id


def _metric_grid(items: list[tuple[str, object]]) -> None:
    cols = st.columns(max(1, min(4, len(items))))
    for index, (label, value) in enumerate(items):
        cols[index % len(cols)].metric(label, value)


def render_status_cards(summary: dict) -> None:
    """Render warehouse status cards."""

    _metric_grid(
        [
            ("订单数", summary.get("order_count", 0)),
            ("机器人数量", summary.get("robot_count", 0)),
            ("充电桩数量", summary.get("charger_count", 0)),
            ("事件数", summary.get("event_count", 0)),
        ]
    )


def render_run_summary_cards(run_result: dict) -> None:
    """Render scheduling summary cards."""

    _metric_grid(
        [
            ("最佳方案", short_id(run_result.get("best_plan_id"), "plan")),
            ("最佳得分", run_result.get("best_score", "-")),
            (
                "裁决结果",
                display_status(
                    (run_result.get("judge_decision") or {}).get("decision", "-")
                ),
            ),
            ("状态", display_status(run_result.get("status", "-"))),
        ]
    )


def render_simulation_summary_cards(sim_result: dict) -> None:
    """Render simulation summary cards."""

    _metric_grid(
        [
            ("任务完成率", sim_result.get("completion_rate", 0)),
            ("完成任务数", sim_result.get("completed_task_count", 0)),
            ("失败任务数", sim_result.get("failed_task_count", 0)),
            ("重规划次数", sim_result.get("total_replan_count", 0)),
        ]
    )
