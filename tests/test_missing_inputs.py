"""A source that is down must give a slightly worse forecast, not none."""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from elprisprognos import entsoe_data, renewables  # noqa: E402
from elprisprognos.live import note_missing, without_missing  # noqa: E402
from elprisprognos.models import GBM, LEAR  # noqa: E402

DAYS = pd.date_range("2026-01-01", periods=200, freq="D")
DAY = DAYS[-1]


def _matrix(seed):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(50 + 10 * np.sin(np.arange(24) / 4) + rng.normal(0, 5, (200, 24)), DAYS, range(24))


@pytest.mark.parametrize("cls", [LEAR, GBM])
def test_missing_inputs_are_dropped_and_the_model_still_forecasts(cls):
    price, wind, load, fi = (_matrix(i) for i in range(4))
    wind.loc[DAY] = np.nan                                    # no value for the delivery day
    fi.loc[DAY - pd.Timedelta(days=1)] = np.nan               # yesterday's auction not fetched
    daily = pd.DataFrame({"holiday": 0.0, "nuclear": np.arange(200.0)}, DAYS)
    daily.loc[DAY, "nuclear"] = np.nan
    model = cls(150, daily_exog=daily, hourly_exog={"wind": wind, "load": load},
                price_exog={"FI": fi, "SE4": price * 1.1})
    used, dropped = without_missing(model, DAY)
    assert dropped == ["wind", "price_FI", "nuclear"]
    history = price.loc[:DAY - pd.Timedelta(days=1)]
    assert np.isfinite(used.predict(history, DAY)).all()
    # same as a model that never had those inputs, and the original is untouched
    never = cls(150, daily_exog=daily[["holiday"]], hourly_exog={"load": load}, price_exog={"SE4": price * 1.1})
    np.testing.assert_array_equal(used.predict(history, DAY), never.predict(history, DAY))
    assert set(model.hourly_exog) == {"wind", "load"}


def test_complete_inputs_leave_the_model_alone():
    model = LEAR(150, hourly_exog={"load": _matrix(1)})
    assert without_missing(model, DAY) == (model, [])


def test_missing_inputs_are_logged(tmp_path):
    with pytest.warns(UserWarning, match="without missing inputs: wind"):
        note_missing(tmp_path, DAY, 1, ["wind"])
        note_missing(tmp_path, DAY, 2, ["wind", "price_FI"])
    log = pd.read_csv(tmp_path / "missing_inputs.csv")
    assert list(log.horizon) == [1, 2] and log.dropped[1] == "wind price_FI"


def _solar():
    t = pd.date_range("2026-01-01", "2026-12-31 23:00", freq="h", tz="UTC")
    sun = np.clip(np.sin((t.hour - 6) / 12 * np.pi), 0, None) * 500
    weather = pd.DataFrame({"DK_1|solar|0": sun}, t)
    return weather, (weather["DK_1|solar|0"].shift(-1) * 2).dropna()


def test_solar_forecast_survives_a_source_that_stopped():
    weather, actual = _solar()
    days = pd.date_range("2026-12-01", "2026-12-28")
    full = renewables.forecast_generation(weather, actual, "DK_1", "solar", days)
    stopped = renewables.forecast_generation(weather, actual[:"2026-08-01"], "DK_1", "solar", days)
    assert len(stopped) == len(full)
    np.testing.assert_allclose(stopped, full, atol=1e-6)


def test_stopped_source_fallback_uses_no_later_output():
    weather, actual = _solar()
    days = pd.date_range("2026-05-20", "2026-05-26")
    actual = actual[(actual.index < "2026-02-20") | (actual.index > "2026-05-19")]
    before = renewables.forecast_generation(weather, actual, "DK_1", "solar", days)
    poisoned = actual.where(actual.index < "2026-05-19", 1e6)
    after = renewables.forecast_generation(weather, poisoned, "DK_1", "solar", days)
    assert len(before) and before.equals(after)


def test_entsoe_refresh_stops_at_the_deadline(tmp_path, monkeypatch):
    called = []
    pd.DataFrame({"value": [1.0]}, pd.DatetimeIndex(["2026-01-01"], tz="UTC")).to_parquet(tmp_path / "x.parquet")
    monkeypatch.setattr(entsoe_data, "_client", lambda: None)
    monkeypatch.setattr(entsoe_data, "_queries", lambda *a: {"x": lambda: called.append(1)})
    with pytest.warns(UserWarning, match="no time left"):
        entsoe_data.update_entsoe("2026-01-01", "2026-01-02", tmp_path, deadline=time.monotonic() - 1)
    assert not called
