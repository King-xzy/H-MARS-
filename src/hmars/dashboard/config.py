"""Dashboard configuration for the H-MARS Streamlit app."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class DashboardConfig:
    """Runtime configuration for the Streamlit dashboard."""

    api_base_url: str = "http://127.0.0.1:8000"
    default_data_dir: str = "data/sample"
    page_title: str = "H-MARS 智能仓储机器人调度平台"
    page_icon: str = "H"
    layout: str = "wide"
    request_timeout: int = 30
    max_artifacts: int = 20

    @classmethod
    def from_env(cls) -> "DashboardConfig":
        """Create config from environment variables."""

        return cls(api_base_url=os.getenv("HMARS_API_BASE_URL", cls.api_base_url))
