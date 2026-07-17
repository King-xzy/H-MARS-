"""Sidebar component for the dashboard."""

from __future__ import annotations

import streamlit as st

from hmars.dashboard.api_client import HmarsApiClient
from hmars.dashboard.session_state import get_api_base_url, set_api_base_url

PAGES = {
    "概览": "Overview",
    "仓库": "Warehouse",
    "运行 H-MARS": "Run H-MARS",
    "仿真": "Simulation",
    "智能体": "Agents",
    "报告": "Reports",
    "输出文件": "Artifacts",
}


def render_sidebar(client: HmarsApiClient) -> str:
    """Render sidebar controls and return selected page."""

    st.sidebar.title("H-MARS")
    api_url = st.sidebar.text_input("API 地址", value=get_api_base_url())
    set_api_base_url(api_url)
    if st.sidebar.button("检查后端连接"):
        health = client.health()
        if health["success"]:
            st.sidebar.success("后端已连接")
        else:
            st.sidebar.error(health["error"] or "后端不可用")
    health = client.health()
    if health["success"]:
        st.sidebar.caption("后端状态：正常")
    else:
        st.sidebar.warning("后端未连接，请先启动 FastAPI。")
    label = st.sidebar.radio("页面", list(PAGES.keys()))
    return PAGES[label]
