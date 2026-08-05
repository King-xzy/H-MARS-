"""Canonical physical charging arithmetic for planning and execution.

All public helpers convert numeric inputs with ``Decimal(str(value))``.  This
keeps duration decisions deterministic at decimal boundaries and avoids
binary-float rounding changing a ceiling by one time step.
"""

from __future__ import annotations

import operator
from decimal import Decimal, InvalidOperation, ROUND_CEILING
from typing import Any


PHYSICAL_CHARGING_POLICY = "physical_charger_rate_decimal_v1"

__all__ = [
    "PHYSICAL_CHARGING_POLICY",
    "charging_step_gain",
    "physically_achievable_battery",
    "required_charging_steps",
]

_MIN_BATTERY = Decimal("0")
_MAX_BATTERY = Decimal("100")


def required_charging_steps(
    before: Any,
    after: Any,
    rate: Any,
) -> int:
    """Return the minimum whole time steps needed to reach ``after``.

    A positive gain uses ``ceil((after - before) / rate)``.  A zero-gain
    request returns zero so callers can distinguish a mathematical no-op from
    a valid positive-duration charging action.  Negative gain is invalid:
    charging physics never models battery discharge.
    """

    before_value = _battery_decimal(before, "before")
    after_value = _battery_decimal(after, "after")
    rate_value = _positive_rate_decimal(rate)
    gain = after_value - before_value
    if gain < 0:
        raise ValueError("charging_negative_gain")
    if gain == 0:
        return 0
    return int(
        (gain / rate_value).to_integral_value(rounding=ROUND_CEILING)
    )


def physically_achievable_battery(
    before: Any,
    target: Any,
    rate: Any,
    steps: int,
) -> float:
    """Return the greatest battery reachable without exceeding ``target``.

    This helper represents observed execution as well as plan analysis.  If
    the observed battery already meets or exceeds the target, charging is a
    no-op and the current battery is preserved; it is never reduced to the
    declared target.
    """

    before_value = _battery_decimal(before, "before")
    target_value = _battery_decimal(target, "target")
    rate_value = _positive_rate_decimal(rate)
    step_count = _nonnegative_steps(steps)
    if target_value <= before_value:
        return float(before_value)
    attainable = min(
        target_value,
        before_value + rate_value * step_count,
        _MAX_BATTERY,
    )
    return float(attainable)


def charging_step_gain(
    current: Any,
    target: Any,
    rate: Any,
) -> float:
    """Return energy physically receivable in one charging time step.

    The result is bounded by both the physical charger rate and the remaining
    distance to the absolute target.  A robot already at or above the target
    receives zero energy.
    """

    current_value = _battery_decimal(current, "current")
    target_value = _battery_decimal(target, "target")
    rate_value = _positive_rate_decimal(rate)
    remaining = target_value - current_value
    if remaining <= 0:
        return 0.0
    return float(min(rate_value, remaining))


def _decimal(value: Any, field: str) -> Decimal:
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ValueError(f"charging_{field}_not_numeric") from exc
    if not parsed.is_finite():
        raise ValueError(f"charging_{field}_nonfinite")
    return parsed


def _battery_decimal(value: Any, field: str) -> Decimal:
    parsed = _decimal(value, field)
    if not _MIN_BATTERY <= parsed <= _MAX_BATTERY:
        raise ValueError(f"charging_{field}_out_of_range")
    return parsed


def _positive_rate_decimal(value: Any) -> Decimal:
    parsed = _decimal(value, "rate")
    if parsed <= 0:
        raise ValueError("charging_rate_nonpositive")
    return parsed


def _nonnegative_steps(value: int) -> Decimal:
    if isinstance(value, bool):
        raise ValueError("charging_steps_not_nonnegative_integer")
    try:
        parsed = operator.index(value)
    except TypeError as exc:
        raise ValueError("charging_steps_not_nonnegative_integer") from exc
    if parsed < 0:
        raise ValueError("charging_steps_not_nonnegative_integer")
    return Decimal(parsed)
