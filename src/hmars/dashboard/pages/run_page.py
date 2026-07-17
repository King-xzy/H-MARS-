"""Run H-MARS page."""

from __future__ import annotations

from hmars.dashboard.api_client import HmarsApiClient
from hmars.dashboard.components.run_panel import render_run_panel
from hmars.dashboard.layout import render_section_title


def render_run_page(client: HmarsApiClient) -> None:
    """Render full-run page."""

    render_section_title("H-MARS 调度优化闭环", "一键执行传统算法、智能体协作、质量门控、LLM 优化建议、仿真和报告生成。")
    render_run_panel(client)
