"""Guard rails: a forecast for day D must not depend on prices from day D or later."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from elprisprognos.data import to_daily_matrix  # noqa: E402
from elprisprognos.evaluate import forecast_day  # noqa: E402
from elprisprognos.models import GBM, LEAR, default_models  # noqa: E402


@pytest.fixture
def matrix():
    rng = np.random.default_rng(0)
    days = pd.date_range("2023-01-01", periods=500, freq="D")
    base = 50 + 20 * np.sin(np.arange(24) / 24 * 2 * np.pi)
    vals = base + rng.normal(0, 10, (len(days), 24)).cumsum(axis=0) * 0.1
    return pd.DataFrame(vals, index=days, columns=range(24))


def test_forecast_ignores_target_and_future(matrix):
    models = default_models()[:4] + [LEAR(120), GBM(200)]
    day = matrix.index[400]
    before = forecast_day(models, matrix, day)

    tampered = matrix.copy()
    tampered.loc[day:] = 1e6  # poison target day and everything after it
    after = forecast_day(models, tampered, day)

    for m in models:
        np.testing.assert_allclose(before[m.name], after[m.name])
    assert (after["actual"] == 1e6).all()  # only the 'actual' column may change


def test_dst_days_have_24_hours():
    idx = pd.date_range("2025-03-29", "2025-04-01", freq="15min", tz="UTC", inclusive="left")
    m = to_daily_matrix(pd.Series(1.0, index=idx))
    assert m.shape[1] == 24
    assert pd.Timestamp("2025-03-30") in m.index  # 23-hour spring day kept
    assert not m.isna().any().any()


def test_neighbour_prices_for_target_day_are_not_used(matrix):
    neighbour = matrix * 1.1
    model = LEAR(300, price_exog={"SE4": neighbour})
    day = matrix.index[400]
    before = model.predict(matrix.loc[: day - pd.Timedelta(days=1)], day)
    poisoned = neighbour.copy()
    poisoned.loc[day:] = 1e6  # neighbour prices for D clear in the same auction
    model_p = LEAR(300, price_exog={"SE4": poisoned})
    after = model_p.predict(matrix.loc[: day - pd.Timedelta(days=1)], day)
    np.testing.assert_allclose(before, after)
