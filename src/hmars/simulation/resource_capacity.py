"""Compatibility exports for the canonical core capacity parser.

New code should import from :mod:`hmars.core.resource_capacity`.  This module
remains so older integrations importing ``hmars.simulation.resource_capacity``
continue to work unchanged.
"""

from hmars.core.resource_capacity import (
    DEFAULT_RESOURCE_CAPACITIES,
    canonical_resource_type,
    capacity_for,
    normalized_capacity_schema,
    resource_capacity_map,
)

__all__ = [
    "DEFAULT_RESOURCE_CAPACITIES",
    "canonical_resource_type",
    "capacity_for",
    "normalized_capacity_schema",
    "resource_capacity_map",
]
