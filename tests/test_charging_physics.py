"""Tests for the canonical physical charging arithmetic."""

from __future__ import annotations

from decimal import Decimal

import pytest

from hmars.algorithms.charging_physics import (
    PHYSICAL_CHARGING_POLICY,
    charging_step_gain,
    physically_achievable_battery,
    required_charging_steps,
)


def test_policy_and_decimal_ceiling_are_stable() -> None:
    assert PHYSICAL_CHARGING_POLICY == "physical_charger_rate_decimal_v1"
    assert required_charging_steps(61.504, 90, 1.5) == 19
    assert required_charging_steps(
        Decimal("0.1"),
        Decimal("0.3"),
        Decimal("0.1"),
    ) == 2
    assert required_charging_steps(20, 40, 6) == 4


def test_zero_gain_is_an_explicit_noop_and_negative_gain_is_invalid() -> None:
    assert required_charging_steps(40, 40, 10) == 0
    with pytest.raises(ValueError, match="charging_negative_gain"):
        required_charging_steps(40, 20, 10)


@pytest.mark.parametrize("rate", [0, -1, float("nan"), float("inf"), float("-inf")])
def test_required_steps_rejects_nonphysical_rates(rate: float) -> None:
    with pytest.raises(ValueError, match="charging_rate_(nonpositive|nonfinite)"):
        required_charging_steps(20, 40, rate)


@pytest.mark.parametrize(
    ("before", "after", "message"),
    [
        (-0.1, 40, "charging_before_out_of_range"),
        (20, 100.1, "charging_after_out_of_range"),
        (float("nan"), 40, "charging_before_nonfinite"),
        (20, float("inf"), "charging_after_nonfinite"),
    ],
)
def test_required_steps_rejects_nonfinite_or_out_of_range_battery(
    before: float,
    after: float,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        required_charging_steps(before, after, 10)


def test_physically_achievable_battery_never_creates_excess_energy() -> None:
    assert physically_achievable_battery(20, 40, 6, 3) == 38.0
    assert physically_achievable_battery(20, 40, 6, 4) == 40.0
    assert physically_achievable_battery(20, 40, 6, 10) == 40.0
    assert physically_achievable_battery(50, 40, 6, 10) == 50.0


@pytest.mark.parametrize("steps", [-1, 1.5, True])
def test_physically_achievable_battery_requires_nonnegative_integer_steps(
    steps: object,
) -> None:
    with pytest.raises(ValueError, match="charging_steps_not_nonnegative_integer"):
        physically_achievable_battery(20, 40, 10, steps)  # type: ignore[arg-type]


def test_charging_step_gain_is_rate_and_target_bounded() -> None:
    assert charging_step_gain(20, 40, 6) == 6.0
    assert charging_step_gain(38, 40, 6) == 2.0
    assert charging_step_gain(40, 40, 6) == 0.0
    assert charging_step_gain(50, 40, 6) == 0.0
