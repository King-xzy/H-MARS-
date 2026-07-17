"""Streamlit app entry point for the H-MARS dashboard."""

from __future__ import annotations

import streamlit as st

from hmars.dashboard.api_client import HmarsApiClient
from hmars.dashboard.components.sidebar import render_sidebar
from hmars.dashboard.config import DashboardConfig
from hmars.dashboard.layout import render_footer, render_header
from hmars.dashboard.pages.agents_page import render_agents_page
from hmars.dashboard.pages.artifacts_page import render_artifacts_page
from hmars.dashboard.pages.overview_page import render_overview_page
from hmars.dashboard.pages.reports_page import render_reports_page
from hmars.dashboard.pages.run_page import render_run_page
from hmars.dashboard.pages.simulation_page import render_simulation_page
from hmars.dashboard.pages.warehouse_page import render_warehouse_page
from hmars.dashboard.session_state import get_api_base_url, init_session_state


def main() -> None:
    """Run the Streamlit dashboard."""

    config = DashboardConfig.from_env()
    st.set_page_config(page_title=config.page_title, page_icon=config.page_icon, layout=config.layout)
    init_session_state()
    client = HmarsApiClient(base_url=get_api_base_url(), timeout=config.request_timeout)
    render_header()
    page = render_sidebar(client)
    client = HmarsApiClient(base_url=get_api_base_url(), timeout=config.request_timeout)
    if page == "Overview":
        render_overview_page(client)
    elif page == "Warehouse":
        render_warehouse_page(client)
    elif page == "Run H-MARS":
        render_run_page(client)
    elif page == "Simulation":
        render_simulation_page(client)
    elif page == "Agents":
        render_agents_page(client)
    elif page == "Reports":
        render_reports_page(client)
    elif page == "Artifacts":
        render_artifacts_page(client)
    render_footer()


if __name__ == "__main__":
    main()
