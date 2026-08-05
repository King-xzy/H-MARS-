"""Stable identities for physical charging actions across plan versions."""

from __future__ import annotations

from hmars.core.models import ChargingAction


def charging_action_id(robot_id: str, action: ChargingAction) -> str:
    """Return a plan-version-independent identity for one physical action.

    The legacy representation is deliberately preserved when ``charger_id``
    is absent.  Modern actions append the registered physical charger so two
    co-located resources remain distinct throughout execution and metrics.
    """

    position = action.charging_position
    legacy_identity = (
        f"charge:{robot_id}:"
        f"{int(action.planned_start_time)}-{int(action.planned_end_time)}:"
        f"{int(position.x) if position is not None else 'na'},"
        f"{int(position.y) if position is not None else 'na'}:"
        f"{float(action.battery_before):.4f}-{float(action.battery_after):.4f}"
    )
    if action.charger_id is None:
        return legacy_identity
    return f"{legacy_identity}:charger={action.charger_id}"
