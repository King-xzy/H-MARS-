"""Geometry helpers for grid-based warehouse planning."""

from hmars.core.models import Position


def manhattan_distance(a: Position, b: Position) -> int:
    """Return Manhattan distance between two grid positions."""

    return abs(a.x - b.x) + abs(a.y - b.y)


def is_same_position(a: Position, b: Position) -> bool:
    """Return whether two positions have the same coordinates."""

    return a.x == b.x and a.y == b.y


def position_to_tuple(p: Position) -> tuple[int, int]:
    """Convert a Position model to a tuple."""

    return (p.x, p.y)
