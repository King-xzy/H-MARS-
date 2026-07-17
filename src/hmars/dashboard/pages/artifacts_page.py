"""Artifacts page."""

from __future__ import annotations

from hmars.dashboard.api_client import HmarsApiClient
from hmars.dashboard.components.artifact_view import render_artifact_view
from hmars.dashboard.layout import render_section_title


def render_artifacts_page(client: HmarsApiClient) -> None:
    """Render artifacts page."""

    render_section_title("输出文件", "浏览 schedules、reports、agent_traces、logs 和 metrics 输出文件。")
    render_artifact_view(client)
