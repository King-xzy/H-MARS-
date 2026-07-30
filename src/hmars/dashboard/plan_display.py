"""Backward-compatible dashboard wrappers for presentation labels."""

from __future__ import annotations

from typing import Any

from hmars.presentation.display_labels import (
    display_ref,
    display_strategy_name,
    short_id,
)


def display_plan_name(plan_id: str | None, metadata: dict[str, Any] | None = None) -> str:
    """Return a Chinese display name without changing the underlying ID."""

    return display_strategy_name(plan_id, metadata)


def plan_display_fields(
    plan_id: str | None,
    metadata: dict[str, Any] | None = None,
    *,
    include_technical: bool = False,
) -> dict[str, str]:
    """Return standard fields, optionally including the raw technical ID."""

    short_reference = short_id(plan_id, "plan")
    fields = {
        "方案名称": display_plan_name(plan_id, metadata),
        "调度方案编号": short_reference,
        # Compatibility alias for older dashboard extensions. Both values are
        # presentation-safe short references, never the internal raw ID.
        "方案编号": short_reference,
    }
    if include_technical:
        fields["技术原始标识"] = str(plan_id or "-")
    return fields


def format_plan_display(plan_id: str | None, metadata: dict[str, Any] | None = None) -> str:
    """Return a compact two-part plan label."""

    return display_ref(plan_id, "plan", metadata=metadata)
