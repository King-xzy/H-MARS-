"""Warehouse page."""

from __future__ import annotations

from hmars.dashboard.api_client import HmarsApiClient
from hmars.dashboard.components.warehouse_view import render_warehouse_view
from hmars.dashboard.layout import render_section_title


def render_warehouse_page(client: HmarsApiClient) -> None:
    """Render warehouse page."""

    render_section_title("智能仓储地图与资源状态", "查看仓库地图、机器人、订单、充电桩、工作站和任务交付点。")
    render_warehouse_view(client)
