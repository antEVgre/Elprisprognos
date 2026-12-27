"""Faster bands: same as the published ones without settings, no leakage, and they do adapt."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from elprisprognos.adaptive import Bands, bands, weighted_quantiles  # noqa: E402
from elprisprognos.probabilistic import QUANTILES, quantile_forecasts  # noqa: E402
from elprisprognos.quarter_bands import day_bands  # noqa: E402

ALL = [Bands(), Bands(half_life=30), Bands(size_half_life=5), Bands(step=0.05),
       Bands(half_life=30, size_half_life=5)]


def world(n=320, k=1, sd=None, seed=0):
    """(hourly prices, prices, forecasts) with normal errors of standard deviation ``sd`` per day."""
    rng = np.random.default_rng(seed)
    point = 80 + rng.normal(0, 20, (n, 24, k))
    sd = np.full(n, 10.0) if sd is None else sd
    actual = point + rng.normal(0, 1, point.shape) * sd[:, None, None]
    return actual.mean(axis=2), actual, point


def test_equal_weights_give_the_ordinary_quantiles():
    x = np.append(np.random.default_rng(1).normal(size=50), np.nan)
    np.testing.assert_allclose(weighted_quantiles(x, np.ones(51), QUANTILES), np.nanquantile(x, QUANTILES))


@pytest.mark.parametrize("horizon", [1, 4])
def test_without_settings_the_bands_are_the_published_ones(horizon):
    ha, a, p = world()
    days = pd.date_range("2025-01-01", periods=len(a))
    fc = pd.DataFrame({"delivery_day": np.repeat(days, 24), "hour": np.tile(range(24), len(a)),
                       "actual": a.ravel(), "model": p.ravel()})
    old = quantile_forecasts(fc, ["model"], "empirical_asinh", days[300], days[-1], n_jobs=1, horizon=horizon)
    new = bands(ha, a, p, Bands(), horizon=horizon, first=300)[300:]
    np.testing.assert_allclose(new.reshape(-1, 19), old.filter(like="q0.").to_numpy())


def test_quarters_without_settings_are_the_published_ones():
    ha, a, p = world(200, k=4)
    old = day_bands("pooled", ha[17:199], p[17:199].mean(axis=2), a[17:199], p[17:199], p[199].mean(axis=1), p[199])
    np.testing.assert_allclose(bands(ha, a, p, Bands(), first=199)[199].reshape(96, 19), old)


@pytest.mark.parametrize("b", ALL)
@pytest.mark.parametrize("horizon", [1, 4])
def test_only_prices_known_at_the_issue_day_are_used(b, horizon):
    ha, a, p = world()
    before = bands(ha, a, p, b, horizon=horizon)[300]
    ha2, a2 = ha.copy(), a.copy()
    ha2[301 - horizon:], a2[301 - horizon:] = np.nan, np.nan        # unknown, as in the live run
    np.testing.assert_array_equal(before, bands(ha2, a2, p, b, horizon=horizon)[300])
    ha2[301 - horizon:], a2[301 - horizon:] = 1e6, 1e6
    np.testing.assert_array_equal(before, bands(ha2, a2, p, b, horizon=horizon)[300])
    a2[300 - horizon] = 1e6                                          # and the check has teeth
    assert not np.allclose(before, bands(ha2, a2, p, b, horizon=horizon)[300])
    assert (np.diff(before, axis=-1) >= 0).all()


@pytest.mark.parametrize("b", ALL)
def test_coverage_in_a_steady_market(b):
    ha, a, p = world(700, seed=2)
    q = bands(ha, a, p, b, first=200)[200:]
    assert abs(((a[200:] >= q[..., 0]) & (a[200:] <= q[..., -1])).mean() - 0.9) < 0.035


def test_faster_bands_follow_a_change_in_volatility():
    ha, a, p = world(300, sd=np.where(np.arange(300) < 240, 5.0, 15.0), seed=3)
    def cover(b):
        q = bands(ha, a, p, b)[255:]
        return ((a[255:] >= q[..., 0]) & (a[255:] <= q[..., -1])).mean()
    assert cover(Bands()) < 0.75
    for b in ALL[1:]:
        assert cover(b) > cover(Bands()) + 0.05
    assert cover(ALL[-1]) > 0.82


def test_missing_days_and_short_history():
    ha, a, p = world(120)
    a[60:70] = np.nan
    q = bands(ha, a, p, ALL[-1])
    assert np.isnan(q[:30]).all() and np.isfinite(q[50:]).all()
