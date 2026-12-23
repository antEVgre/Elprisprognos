"""Battery value: the plan is feasible, optimal in simple cases and blind to the future."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from elprisprognos.battery import Battery, mean_from_errors, optimise, settle, trade  # noqa: E402


def _state_of_charge(v, b):
    eta = np.sqrt(b.efficiency)
    return np.cumsum(np.where(v < 0, -v * eta, -v / eta))


def test_simple_day_by_hand():
    b = Battery(power=1, energy=1, efficiency=1.0, wear=5)
    p = np.full(24, 50.0)
    p[3], p[18] = 10, 100
    v = optimise(p, b)
    assert v[3] == pytest.approx(-1) and v[18] == pytest.approx(1)
    assert settle(v, p, b)["profit"] == pytest.approx(100 - 10 - 5)


def test_does_nothing_when_the_spread_does_not_pay():
    p = np.full(24, 50.0)
    p[18] = 60      # 60 - 50 / 0.85 < wear
    assert np.abs(optimise(p)).max() == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize("shift", [0, -60])     # -60: many negative prices
def test_plan_respects_the_battery(shift):
    b, rng = Battery(), np.random.default_rng(1)
    for _ in range(20):
        v = optimise(rng.normal(50 + shift, 40, 24), b)
        soc = _state_of_charge(v, b)
        assert np.abs(v).max() <= b.power + 1e-6
        assert soc.min() > -1e-6 and soc.max() < b.energy + 1e-6
        assert soc[-1] == pytest.approx(0, abs=1e-6)


def test_no_simultaneous_charge_and_discharge_at_negative_prices():
    """At a constant negative price the only honest gain is the energy lost in one cycle set."""
    b = Battery(power=1, energy=2, efficiency=0.85, wear=0)
    p = np.full(24, -10.0)
    v = optimise(p, b)
    eta = np.sqrt(b.efficiency)
    bought, sold = -v[v < 0].sum(), v[v > 0].sum()
    assert sold == pytest.approx(bought * eta ** 2)
    # grid power of 1 MW per hour in one direction only: hours used cannot exceed 24
    assert bought + sold <= 24 + 1e-6


def test_perfect_foresight_is_an_upper_bound_and_level_shifts_hardly_matter():
    rng, days = np.random.default_rng(2), pd.date_range("2025-01-01", periods=30)
    actual = pd.DataFrame(rng.normal(80, 30, (30, 24)), index=days)
    fc = actual + rng.normal(0, 20, (30, 24))
    best, real = (trade(f, actual, n_jobs=1).profit for f in (actual, fc))
    assert (best >= real - 1e-6).all()
    lossless = Battery(efficiency=1.0)
    a, b = (trade(f, actual, lossless, n_jobs=1).profit for f in (fc, fc + 25))
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_expected_price_uses_past_errors_only():
    rng, days = np.random.default_rng(3), pd.date_range("2025-01-01", periods=200)
    actual = pd.DataFrame(rng.normal(80, 30, (200, 24)), index=days)
    point = actual + rng.normal(0, 10, (200, 24))
    d = days[190]
    poisoned = actual.copy()
    poisoned.loc[d:] = 1e5
    pd.testing.assert_frame_equal(mean_from_errors(point, actual, days[190:191]),
                                  mean_from_errors(point, poisoned, days[190:191]))
