"""Quantile forecasts: no leakage, no crossing, sensible coverage."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from elprisprognos.probabilistic import interval_metrics, quantile_forecasts  # noqa: E402


@pytest.fixture
def fc():
    rng = np.random.default_rng(1)
    days = pd.date_range("2024-01-01", periods=300, freq="D")
    point = 50 + rng.normal(0, 20, (len(days), 24))
    actual = point + rng.normal(0, 10, point.shape)
    return pd.DataFrame({"delivery_day": np.repeat(days, 24), "hour": np.tile(np.arange(24), len(days)),
                         "actual": actual.ravel(), "model": point.ravel()})


@pytest.mark.parametrize("method", ["empirical", "empirical_asinh", "qra"])
def test_quantiles_ignore_target_day_and_future(fc, method):
    day = fc.delivery_day.unique()[250]
    q1 = quantile_forecasts(fc, ["model"], method, day, day, window=100, n_jobs=1)
    poisoned = fc.copy()
    poisoned.loc[poisoned.delivery_day >= day, "actual"] = 1e6
    q2 = quantile_forecasts(poisoned, ["model"], method, day, day, window=100, n_jobs=1)
    cols = [c for c in q1 if c.startswith("q")]
    np.testing.assert_allclose(q1[cols], q2[cols])
    assert (np.diff(q1[cols].to_numpy(), axis=1) >= 0).all()   # no crossing


def test_empirical_coverage_close_to_nominal(fc):
    days = fc.delivery_day.unique()
    q = quantile_forecasts(fc, ["model"], "empirical", days[150], days[-1], window=150, n_jobs=1)
    m = interval_metrics(q)
    assert abs(m["cover90"] - 0.9) < 0.03 and abs(m["cover50"] - 0.5) < 0.05


def test_multi_day_calibration_ends_at_issue_day(fc):
    """Issued 3 days ahead, the quantiles may not use actuals after D-3."""
    day = fc.delivery_day.unique()[250]
    q1 = quantile_forecasts(fc, ["model"], "empirical_asinh", day, day, window=100, n_jobs=1, horizon=3)
    poisoned = fc.copy()
    poisoned.loc[poisoned.delivery_day > day - pd.Timedelta(days=3), "actual"] = 1e6
    q2 = quantile_forecasts(poisoned, ["model"], "empirical_asinh", day, day, window=100, n_jobs=1, horizon=3)
    cols = [c for c in q1 if c.startswith("q")]
    np.testing.assert_allclose(q1[cols], q2[cols])
