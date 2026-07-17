"""Agents page."""

from __future__ import annotations

from hmars.dashboard.api_client import HmarsApiClient
from hmars.dashboard.components.agent_view import render_agent_view
from hmars.dashboard.layout import render_section_title


def render_agents_page(client: HmarsApiClient) -> None:
    """Render agents page."""

    render_section_title(
        "多智能体协作、博弈与优化建议",
        "展示 8 个 LangGraph 智能体的协作意见、目标冲突、资源博弈、LLM 优化建议和 JudgeAgent 裁决依据。",
    )
    render_agent_view(client)
