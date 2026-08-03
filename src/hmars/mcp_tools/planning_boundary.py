"""Information boundary between offline scheduling and runtime events."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from hmars.mcp_tools.serialization import to_jsonable


PLANNING_EVENT_VISIBILITY_POLICY = "simulation_trigger_time_only"


def project_planning_state(state: Any) -> dict[str, Any]:
    """Return a scheduling view that contains no future event payloads.

    ``events.json`` is an exogenous simulation script.  WES, MRTA, MAPF,
    scoring, and planning-time Agents must not condition their decisions on
    events that have not happened.  SimulationService loads the complete
    warehouse state separately and injects each event at ``trigger_time``.
    """

    payload = deepcopy(to_jsonable(state))
    if not isinstance(payload, dict):
        raise TypeError("Warehouse planning state must serialize to an object")
    payload["events"] = []
    return payload


def planning_boundary_audit() -> dict[str, Any]:
    """Return non-sensitive evidence of the enforced information boundary."""

    return {
        "future_event_visibility_policy": PLANNING_EVENT_VISIBILITY_POLICY,
        "future_event_payloads_visible": False,
        "planning_consumers": [
            "WES",
            "MRTA",
            "MAPF",
            "Traffic",
            "Charging",
            "RuleRAG",
            "GameScoring",
            "planning_agents",
        ],
        "runtime_consumer": "SimulationService.EventInjector",
    }
