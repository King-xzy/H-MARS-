"""Simulation page."""

from __future__ import annotations

from hmars.dashboard.api_client import HmarsApiClient
from hmars.dashboard.components.simulation_view import render_simulation_view
from hmars.dashboard.layout import render_section_title


def render_simulation_page(client: HmarsApiClient) -> None:
    """Render simulation page."""

    render_section_title("动态仿真与异常重规划", "播放机器人随时间执行任务的过程，并查看异常事件、重规划触发和完整轨迹复盘。")
    render_simulation_view(client)
