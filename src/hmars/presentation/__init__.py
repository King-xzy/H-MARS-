"""Presentation-only projections for H-MARS domain values.

The helpers in this package never mutate model objects, API payloads, or
persisted artifacts. They provide concise human-facing labels while original
values remain available for technical traceability.
"""

from hmars.presentation.display_labels import (
    artifact_display,
    display_agent_name,
    display_event_name,
    display_field_name,
    display_label,
    display_ref,
    display_status,
    display_strategy_name,
    project_display_text,
    short_id,
)

__all__ = [
    "artifact_display",
    "display_agent_name",
    "display_event_name",
    "display_field_name",
    "display_label",
    "display_ref",
    "display_status",
    "display_strategy_name",
    "project_display_text",
    "short_id",
]
