"""Reports page."""

from __future__ import annotations

from hmars.dashboard.api_client import HmarsApiClient
from hmars.dashboard.components.report_view import render_report_view
from hmars.dashboard.layout import render_section_title


def render_reports_page(client: HmarsApiClient) -> None:
    """Render reports page."""

    render_section_title("调度优化报告与复盘分析", "查看调度报告、仿真报告、质量门控、LLM 优化建议和风险复盘说明。")
    render_report_view(client)
