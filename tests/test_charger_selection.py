"""Tests for physical, static-path-aware charger selection."""

import pytest

from hmars.algorithms.charger_selection import (
    STATIC_CHARGER_SELECTION_POLICY,
    rank_reachable_chargers,
    select_nearest_reachable_charger,
)
from hmars.core.enums import ChargerStatus
from hmars.core.models import Charger, Position, WarehouseMap


def _warehouse_map(
    *,
    width: int = 8,
    height: int = 6,
    obstacles: list[Position] | None = None,
    charging_zones: list[Position] | None = None,
) -> WarehouseMap:
    return WarehouseMap(
        width=width,
        height=height,
        obstacles=obstacles or [],
        narrow_aisles=[],
        workstations=[],
        delivery_points=[],
        charging_zones=charging_zones or [],
        congestion_zones=[],
    )


def _charger(
    charger_id: str,
    x: int,
    y: int,
    *,
    status: ChargerStatus = ChargerStatus.AVAILABLE,
) -> Charger:
    return Charger(charger_id=charger_id, position=Position(x=x, y=y), status=status)


def test_v8a_reduced_layout_selects_charger_004_at_static_distance_26() -> None:
    """The reduced fixture preserves v8a's real origin and four charger coordinates.

    The fixed shelf block is an equivalent reduction of the original synthetic
    storage obstacles: it preserves the east-side aisle from workstation origin
    ``(35, 26)`` to physical charger ``(36, 1)`` and therefore its measured A*
    distance of 26, without depending on ignored campaign artifacts.
    """

    zones = [Position(x=x, y=1) for x in (2, 12, 27, 36)]
    shelf_block = [Position(x=x, y=y) for x in range(4, 33) for y in range(5, 25)]
    warehouse_map = _warehouse_map(
        width=40,
        height=30,
        obstacles=shelf_block,
        charging_zones=zones,
    )
    chargers = [
        _charger("charger_001", 2, 1),
        _charger("charger_002", 12, 1),
        _charger("charger_003", 27, 1),
        _charger("charger_004", 36, 1),
    ]

    selected = select_nearest_reachable_charger(Position(x=35, y=26), chargers, warehouse_map)

    assert selected is not None
    assert selected.charger.charger_id == "charger_004"
    assert selected.path_distance == 26
    assert selected.path[0] == Position(x=35, y=26)
    assert selected.path[-1] == Position(x=36, y=1)
    assert selected.policy == STATIC_CHARGER_SELECTION_POLICY
    assert selected.selection_key == (26, "charger_004", 36, 1)


def test_obstacle_partition_excludes_unreachable_registered_charger() -> None:
    wall = [Position(x=3, y=y) for y in range(5)]
    reachable = _charger("charger_reachable", 1, 4)
    unreachable = _charger("charger_unreachable", 5, 2)
    warehouse_map = _warehouse_map(
        width=6,
        height=5,
        obstacles=wall,
        charging_zones=[reachable.position, unreachable.position],
    )

    ranked = rank_reachable_chargers(
        Position(x=1, y=2),
        [unreachable, reachable],
        warehouse_map,
    )

    assert [candidate.charger.charger_id for candidate in ranked] == ["charger_reachable"]
    assert ranked[0].path_distance == 2


def test_phantom_charging_zone_and_unregistered_charger_are_not_synthesized() -> None:
    registered = _charger("charger_registered", 1, 1)
    unregistered = _charger("charger_unregistered", 2, 1)
    phantom_zone = Position(x=6, y=4)
    warehouse_map = _warehouse_map(
        charging_zones=[registered.position, phantom_zone],
    )

    ranked = rank_reachable_chargers(
        Position(x=0, y=1),
        [unregistered, registered],
        warehouse_map,
    )

    assert [candidate.charger.charger_id for candidate in ranked] == ["charger_registered"]
    assert all(candidate.charger.position != phantom_zone for candidate in ranked)


def test_empty_or_all_unavailable_chargers_return_no_selection() -> None:
    position = Position(x=1, y=1)
    warehouse_map = _warehouse_map(charging_zones=[position])

    assert select_nearest_reachable_charger(Position(x=0, y=0), [], warehouse_map) is None
    assert (
        select_nearest_reachable_charger(
            Position(x=0, y=0),
            [
                _charger("charger_fault", 1, 1, status=ChargerStatus.FAULT),
                _charger("charger_occupied", 1, 1, status=ChargerStatus.OCCUPIED),
            ],
            warehouse_map,
        )
        is None
    )


def test_equal_distance_candidates_use_stable_unique_id_order() -> None:
    origin = Position(x=2, y=2)
    candidates = [
        _charger("charger_b", 2, 3),
        _charger("charger_a", 3, 2),
        _charger("charger_c", 1, 2),
    ]
    warehouse_map = _warehouse_map(charging_zones=[charger.position for charger in candidates])

    forward = rank_reachable_chargers(origin, candidates, warehouse_map)
    reversed_input = rank_reachable_chargers(origin, list(reversed(candidates)), warehouse_map)

    expected_keys = [
        (1, "charger_a", 3, 2),
        (1, "charger_b", 2, 3),
        (1, "charger_c", 1, 2),
    ]
    assert [candidate.selection_key for candidate in forward] == expected_keys
    assert [candidate.selection_key for candidate in reversed_input] == expected_keys


def test_duplicate_physical_charger_identity_is_fail_closed() -> None:
    origin = Position(x=0, y=0)
    duplicates = [
        _charger("duplicate", 1, 0),
        _charger("duplicate", 2, 0),
    ]
    warehouse_map = _warehouse_map(
        charging_zones=[charger.position for charger in duplicates]
    )

    assert rank_reachable_chargers(origin, duplicates, warehouse_map) == ()
    assert (
        select_nearest_reachable_charger(
            origin,
            duplicates,
            warehouse_map,
        )
        is None
    )


def test_charger_identity_is_trimmed_before_selection_and_duplicate_check() -> None:
    origin = Position(x=0, y=0)
    spaced = _charger(" c1 ", 1, 0)
    assert spaced.charger_id == "c1"
    duplicate = _charger("c1", 2, 0)
    warehouse_map = _warehouse_map(
        charging_zones=[spaced.position, duplicate.position]
    )

    assert rank_reachable_chargers(
        origin,
        [spaced, duplicate],
        warehouse_map,
    ) == ()


def test_charger_identity_rejects_whitespace_only_values() -> None:
    with pytest.raises(ValueError, match="charger_id"):
        _charger("   ", 1, 0)
