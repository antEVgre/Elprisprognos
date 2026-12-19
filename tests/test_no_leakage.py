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


def test_entsoe_features_respect_publication_lags(tmp_path):
    """Nuclear output for D must come from D-2; a weekly reservoir value must not
    be visible before the week has ended and been published (3rd working day)."""
    from elprisprognos.entsoe_data import load_entsoe

    idx = pd.date_range("2024-01-01", "2024-03-01", freq="1h", tz="UTC", inclusive="left")
    days_local = idx.tz_convert("Europe/Stockholm").normalize().tz_localize(None)
    marker = pd.Series(days_local.dayofyear.astype(float), index=idx)  # value = day of year
    weeks = pd.date_range("2023-12-31 23:00", "2024-03-01", freq="7D", tz="UTC")
    for name in ["load_fc_SE_3", "price_SE_2", "price_NO_1", "price_FI",
                 "nuclear_SE_3", "nuclear_FI"]:
        marker.rename("value").to_frame().to_parquet(tmp_path / f"entsoe_{name}.parquet")
    for a in ["SE", "NO"]:
        pd.Series(np.arange(len(weeks), dtype=float), index=weeks).rename("value") \
            .to_frame().to_parquet(tmp_path / f"entsoe_reservoir_{a}.parquet")

    ent = load_entsoe("2024-01-01", "2024-03-01", tmp_path)
    d = pd.Timestamp("2024-02-15")
    assert ent["daily"].loc[d, "nuclear_d-2_SE_3"] == (d - pd.Timedelta(days=2)).dayofyear
    # week k starts on Monday weeks[k] (local); it ends 7 days later and is published
    # at the earliest on the 3rd working day after, i.e. >= 9 days after week start + 7
    visible = ent["daily"].loc[d, "reservoir_SE"]
    week_start = weeks[int(visible)].tz_convert("Europe/Stockholm").tz_localize(None).normalize()
    assert d >= week_start + pd.Timedelta(days=7 + 3)


def test_gas_features_use_closes_up_to_d_minus_2():
    from elprisprognos.gas import gas_features
    trading = pd.bdate_range("2026-01-01", "2026-02-27")
    ttf = pd.Series(np.arange(len(trading), dtype=float) + 30, index=trading)
    days = pd.date_range("2026-01-20", "2026-02-20")
    before = gas_features(ttf, days)
    for d in days:
        poisoned = ttf.copy()
        poisoned[poisoned.index > d - pd.Timedelta(days=2)] = 1e6  # D-1 close is not known at gate closure
        after = gas_features(poisoned, pd.DatetimeIndex([d]))
        pd.testing.assert_frame_equal(before.loc[[d]], after)
    # Monday delivery: forecast made on Sunday uses Friday's close (2026-02-13 for 2026-02-16)
    assert before.loc["2026-02-16", "ttf_d2"] == ttf["2026-02-13"]


def test_multi_day_horizon_uses_only_prices_up_to_issue_day(matrix):
    """A forecast issued h days ahead may only see prices (own and neighbour) up to D-h."""
    h = 3
    neighbour = matrix * 0.9 + 5
    models = [LEAR(250, price_exog={"nb": neighbour}, horizon=h, name="lear_h3"),
              GBM(200, price_exog={"nb": neighbour}, horizon=h, name="gbm_h3")]
    day = matrix.index[400]
    before = forecast_day(models, matrix, day, horizon=h)

    issue = day - pd.Timedelta(days=h)
    tampered, nb_t = matrix.copy(), neighbour.copy()
    tampered.loc[issue + pd.Timedelta(days=1):] = 1e6
    nb_t.loc[issue + pd.Timedelta(days=1):] = 1e6
    models_t = [LEAR(250, price_exog={"nb": nb_t}, horizon=h, name="lear_h3"),
                GBM(200, price_exog={"nb": nb_t}, horizon=h, name="gbm_h3")]
    after = forecast_day(models_t, tampered, day, horizon=h)
    for m in models:
        np.testing.assert_allclose(before[m.name], after[m.name])


def test_lear_short_window_fewer_days_than_features(matrix):
    """A 28-day window has fewer training days than LEAR's 103 features; the AIC
    falls back to var(y) as noise variance instead of failing, and stays leak-free."""
    model = LEAR(28)
    day = matrix.index[400]
    before = model.predict(matrix.loc[: day - pd.Timedelta(days=1)], day)
    tampered = matrix.copy()
    tampered.loc[day:] = 1e6
    after = model.predict(tampered.loc[: day - pd.Timedelta(days=1)], day)
    assert np.isfinite(before).all()
    np.testing.assert_allclose(before, after)
