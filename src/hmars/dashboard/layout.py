"""Shared Streamlit layout helpers."""

from __future__ import annotations

from typing import Any

import streamlit as st


def render_header() -> None:
    """Render dashboard header."""

    st.title("H-MARS：基于多智能体协作与博弈的智能仓储机器人调度平台")
    st.caption("融合传统调度算法、RuleRAG、大模型多智能体、动态仿真、质量门控和报告复盘的可视化平台。")


def render_footer() -> None:
    """Render dashboard footer."""

    st.caption("H-MARS 看板通过 FastAPI 和 outputs 输出文件读取结果；大模型建议只影响受控评分、约束偏好和候选方案排序。")


def render_section_title(title: str, description: str | None = None) -> None:
    """Render a page section title."""

    st.subheader(title)
    if description:
        st.caption(description)


def render_json_expander(title: str, data: dict[str, Any]) -> None:
    """Render JSON inside an expander."""

    with st.expander(title):
        st.json(data)


def render_warning_box(message: str) -> None:
    """Render warning message."""

    st.warning(message)


def render_success_box(message: str) -> None:
    """Render success message."""

    st.success(message)


def render_error_box(message: str) -> None:
    """Render error message."""

    st.error(message)
