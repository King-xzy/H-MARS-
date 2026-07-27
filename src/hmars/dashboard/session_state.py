"""Session state helpers for Streamlit pages."""

from __future__ import annotations

from typing import Any

import streamlit as st

DEFAULT_KEYS = {
    "last_full_run_result": None,
    "active_full_run_id": None,
    "selected_evidence_run_id": None,
    "selected_artifact": {"artifact_type": "reports", "filename": None},
    "api_base_url": "http://127.0.0.1:8000",
}


def init_session_state() -> None:
    """Initialize dashboard session keys."""

    for key, value in DEFAULT_KEYS.items():
        if key not in st.session_state:
            st.session_state[key] = value.copy() if isinstance(value, dict) else value


def set_last_full_run_result(result: dict[str, Any]) -> None:
    """Store the latest full-run result."""

    st.session_state["last_full_run_result"] = result
    if isinstance(result, dict) and result.get("run_id"):
        st.session_state["selected_evidence_run_id"] = str(result["run_id"])


def get_last_full_run_result() -> dict[str, Any] | None:
    """Return the latest full-run result."""

    return st.session_state.get("last_full_run_result")


def set_active_full_run_id(run_id: str | None) -> None:
    """Track the asynchronous full run currently being polled."""

    st.session_state["active_full_run_id"] = run_id


def get_active_full_run_id() -> str | None:
    """Return the active asynchronous full-run identifier."""

    return st.session_state.get("active_full_run_id")


def set_selected_evidence_run_id(run_id: str | None) -> None:
    """Select the only run whose evidence pages may read."""

    st.session_state["selected_evidence_run_id"] = run_id


def get_selected_evidence_run_id() -> str | None:
    """Return the explicitly selected evidence run."""

    return st.session_state.get("selected_evidence_run_id")


def set_selected_artifact(artifact_type: str, filename: str) -> None:
    """Store the currently selected artifact."""

    st.session_state["selected_artifact"] = {"artifact_type": artifact_type, "filename": filename}


def get_selected_artifact() -> dict[str, Any]:
    """Return selected artifact information."""

    return st.session_state.get("selected_artifact", {"artifact_type": "reports", "filename": None})


def set_api_base_url(url: str) -> None:
    """Store API base URL."""

    st.session_state["api_base_url"] = url


def get_api_base_url() -> str:
    """Return API base URL."""

    return st.session_state.get("api_base_url", "http://127.0.0.1:8000")
