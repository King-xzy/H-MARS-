"""Canonical shared-resource capacity parsing for planning and simulation.

Warehouse datasets historically used two equivalent metadata schemas:
``resource_capacities`` (usually singular resource names) and
``facility_capacities`` (usually plural facility names).  Planning and runtime
must resolve both through this module so neither side silently applies a
different capacity default.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any


DEFAULT_RESOURCE_CAPACITIES: dict[str, int] = {
    "workstation": 2,
    "delivery": 2,
    "charging_zone": 2,
    "charger": 1,
}

_RESOURCE_ALIASES: dict[str, tuple[str, ...]] = {
    "workstation": ("workstation", "workstations"),
    "delivery": ("delivery", "deliveries", "delivery_point", "delivery_points"),
    "charging_zone": ("charging_zone", "charging_zones"),
    "charger": ("charger", "chargers"),
}
_CANONICAL_GROUPS: dict[str, str] = {
    "workstation": "workstations",
    "delivery": "delivery_points",
    "charging_zone": "charging_zones",
    "charger": "chargers",
}
_SCHEMA_FIELDS = ("resource_capacities", "facility_capacities")


def capacity_for(
    metadata: Mapping[str, Any] | None,
    resource_type: str,
    location: tuple[int, int],
    default: int | None = None,
) -> int:
    """Resolve one positive resource capacity from either supported schema.

    An exact location entry wins over a group default.  When both schemas
    contain the same specificity, ``resource_capacities`` remains the
    compatibility-preferred source.  Physical chargers may inherit a
    charging-zone entry when legacy data has no charger-specific setting.
    """

    canonical = canonical_resource_type(resource_type)
    aliases = _aliases(canonical, include_charging_zone_fallback=True)
    sources = _capacity_sources(metadata)

    for exact_only in (True, False):
        for source in sources:
            value = _lookup_source(
                source,
                aliases,
                location,
                exact_only=exact_only,
            )
            parsed = _positive_int(value)
            if parsed is not None:
                return parsed

    fallback = (
        DEFAULT_RESOURCE_CAPACITIES.get(canonical, 1)
        if default is None
        else default
    )
    return _positive_int(fallback) or 1


def physical_charger_capacity_for(
    metadata: Mapping[str, Any] | None,
    location: tuple[int, int],
    default: int = 1,
) -> int:
    """Resolve the service capacity of one physical charger identity.

    A charging-zone capacity describes how many robots may occupy the shared
    facility cell.  It must not silently turn one physical ``charger_id`` into
    that many independent energy sources.  Per-charger capacity therefore
    reads only the explicit ``charger``/``chargers`` schema and otherwise
    defaults to one.  Location capacity remains the separate responsibility
    of :func:`resource_capacity_map`.
    """

    sources = _capacity_sources(metadata)
    aliases = _aliases("charger", include_charging_zone_fallback=False)
    for exact_only in (True, False):
        for source in sources:
            parsed = _positive_int(
                _lookup_source(
                    source,
                    aliases,
                    location,
                    exact_only=exact_only,
                )
            )
            if parsed is not None:
                return parsed
    return _positive_int(default) or 1


def resource_capacity_map(
    warehouse_map: Any,
    chargers: Iterable[Any] = (),
    *,
    defaults: Mapping[str, int] | None = None,
) -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], str]]:
    """Build the canonical per-cell capacity and resource-type maps.

    The function intentionally uses a small duck-typed surface so this core
    parser does not import planning or simulation modules and cannot create a
    package cycle.
    """

    if warehouse_map is None:
        return {}, {}
    resolved_defaults = dict(DEFAULT_RESOURCE_CAPACITIES)
    if isinstance(defaults, Mapping):
        for raw_type, value in defaults.items():
            parsed = _positive_int(value)
            if parsed is not None:
                resolved_defaults[canonical_resource_type(raw_type)] = parsed

    metadata = getattr(warehouse_map, "metadata", {})
    physical_chargers = tuple(chargers)
    groups = (
        ("workstation", getattr(warehouse_map, "workstations", ())),
        ("delivery", getattr(warehouse_map, "delivery_points", ())),
        ("charging_zone", getattr(warehouse_map, "charging_zones", ())),
    )
    capacities: dict[tuple[int, int], int] = {}
    resource_types: dict[tuple[int, int], str] = {}
    for resource_type, positions in groups:
        for position in positions:
            location = (int(position.x), int(position.y))
            capacities[location] = capacity_for(
                metadata,
                resource_type,
                location,
                resolved_defaults[resource_type],
            )
            resource_types[location] = resource_type

    # Spatial facility capacity and physical service capacity are independent.
    # Co-located AVAILABLE chargers can raise the cell capacity to the sum of
    # their explicit per-device capacities, but an explicitly larger charging-
    # zone capacity remains valid for waiting/transit occupancy.  A separate
    # charger-ID reservation prevents that spatial allowance from multiplying
    # one energy source.  Resources outside a declared charging zone are
    # excluded here and rejected by charging-contract validators.
    registered_zone_locations = {
        (int(position.x), int(position.y))
        for position in getattr(warehouse_map, "charging_zones", ())
    }
    chargers_by_location: dict[tuple[int, int], list[Any]] = {}
    charger_id_counts = Counter(
        str(getattr(item, "charger_id", ""))
        for item in physical_chargers
    )
    for item in physical_chargers:
        if charger_id_counts[str(getattr(item, "charger_id", ""))] != 1:
            continue
        position = getattr(item, "position", None)
        if position is None:
            continue
        location = (int(position.x), int(position.y))
        if location not in registered_zone_locations:
            continue
        chargers_by_location.setdefault(location, []).append(item)
    for location, resources in chargers_by_location.items():
        available = [item for item in resources if _resource_is_available(item)]
        capacities[location] = max(
            capacities.get(location, 1),
            sum(
                physical_charger_capacity_for(
                    metadata,
                    location,
                    resolved_defaults["charger"],
                )
                for _ in available
            ),
        )
        resource_types[location] = "charger"
    return capacities, resource_types


def normalized_capacity_schema(
    metadata: Mapping[str, Any] | None,
) -> dict[str, dict[str, int]]:
    """Return canonical plural groups containing valid per-location values."""

    result = {group: {} for group in _CANONICAL_GROUPS.values()}
    if not isinstance(metadata, Mapping):
        return result

    # Apply the lower-priority historical schema first, then let the canonical
    # resource schema overwrite an equally specific entry.
    for field in reversed(_SCHEMA_FIELDS):
        source = metadata.get(field)
        if not isinstance(source, Mapping):
            continue
        for resource_type, group in _CANONICAL_GROUPS.items():
            for alias in _aliases(resource_type):
                raw_value = source.get(alias)
                if not isinstance(raw_value, Mapping):
                    continue
                for raw_location, capacity in raw_value.items():
                    if str(raw_location) == "default":
                        continue
                    parsed = _positive_int(capacity)
                    if parsed is not None:
                        result[group][str(raw_location)] = parsed
            for raw_key, capacity in source.items():
                prefix = str(raw_key).split(":", 1)[0].split("@", 1)[0]
                if prefix not in _aliases(resource_type):
                    continue
                location_key = _flat_location_key(str(raw_key))
                parsed = _positive_int(capacity)
                if location_key is not None and parsed is not None:
                    result[group][location_key] = parsed
    return result


def canonical_resource_type(resource_type: Any) -> str:
    """Return the canonical singular name used by runtime evidence."""

    normalized = str(resource_type).strip().lower()
    for canonical, aliases in _RESOURCE_ALIASES.items():
        if normalized in aliases:
            return canonical
    return normalized


def _aliases(
    resource_type: str,
    *,
    include_charging_zone_fallback: bool = False,
) -> tuple[str, ...]:
    canonical = canonical_resource_type(resource_type)
    aliases = _RESOURCE_ALIASES.get(canonical, (canonical,))
    if canonical == "charger" and include_charging_zone_fallback:
        return aliases + _RESOURCE_ALIASES["charging_zone"]
    return aliases


def _capacity_sources(
    metadata: Mapping[str, Any] | None,
) -> list[Mapping[str, Any]]:
    if not isinstance(metadata, Mapping):
        return []
    return [
        value
        for field in _SCHEMA_FIELDS
        if isinstance((value := metadata.get(field)), Mapping)
    ]


def _lookup_source(
    source: Mapping[str, Any],
    aliases: tuple[str, ...],
    location: tuple[int, int],
    *,
    exact_only: bool,
) -> Any:
    location_keys = (
        f"{location[0]},{location[1]}",
        f"{location[0]}:{location[1]}",
        f"({location[0]},{location[1]})",
    )
    for alias in aliases:
        if exact_only:
            for location_key in location_keys:
                for exact_key in (
                    f"{alias}:{location_key}",
                    f"{alias}@{location_key}",
                ):
                    if exact_key in source:
                        return source[exact_key]
        if alias not in source:
            continue
        value = source[alias]
        if isinstance(value, Mapping):
            if exact_only:
                for location_key in location_keys:
                    if location_key in value:
                        return value[location_key]
            elif "default" in value:
                return value["default"]
        elif not exact_only:
            return value
    return None


def _flat_location_key(raw_key: str) -> str | None:
    for delimiter in (":", "@"):
        if delimiter in raw_key:
            return raw_key.split(delimiter, 1)[1]
    return None


def _positive_int(value: Any) -> int | None:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _resource_is_available(resource: Any) -> bool:
    status = getattr(resource, "status", "available")
    normalized = getattr(status, "value", status)
    return str(normalized).strip().lower() == "available"
