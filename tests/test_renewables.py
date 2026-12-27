"""The weather-to-MW mapping for day D may only learn from realised output up to D-2."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from elprisprognos import renewables  # noqa: E402
from elprisprognos.renewables import forecast_generation, forecast_load, power_curve  # noqa: E402


def _toy():
    idx = pd.date_range("2025-01-01", "2025-06-30 23:00", freq="h", tz="UTC")
    rng = np.random.default_rng(1)
    ws = pd.DataFrame({"X|wind|0": rng.uniform(0, 20, len(idx)),
                       "X|wind|1": rng.uniform(0, 20, len(idx))}, index=idx)
    gen = pd.Series(3000 * power_curve(ws["X|wind|0"]) + 1000 * power_curve(ws["X|wind|1"]),
                    index=idx)
    return ws, gen


def test_mapping_is_point_in_time():
    ws, gen = _toy()
    day = pd.Timestamp("2025-05-10")
    before = forecast_generation(ws, gen, "X", "wind", pd.DatetimeIndex([day]))
    poisoned = gen.copy()
    # everything from local day D-1 on is unknown at gate closure
    cut = (day - pd.Timedelta(days=1)).tz_localize("Europe/Stockholm").tz_convert("UTC")
    poisoned[poisoned.index >= cut] = 1e6
    after = forecast_generation(ws, poisoned, "X", "wind", pd.DatetimeIndex([day]))
    assert len(before) == 24
    np.testing.assert_allclose(before.to_numpy(), after.to_numpy())


def test_mapping_recovers_fleet():
    ws, gen = _toy()
    fc = forecast_generation(ws, gen, "X", "wind", pd.date_range("2025-06-01", "2025-06-07"))
    err = (fc - gen.reindex(fc.index)).abs().mean()
    assert err < 1.0  # noiseless toy: the mapping is exact


def test_mapping_ends_before_the_issue_day_for_longer_horizons():
    ws, gen = _toy()
    day = pd.Timestamp("2025-05-10")
    for h in (2, 5, 7):
        before = forecast_generation(ws, gen, "X", "wind", pd.DatetimeIndex([day]), horizon=h)
        poisoned = gen.copy()     # output on the issue day D-h is not complete
        cut = (day - pd.Timedelta(days=h)).tz_localize("Europe/Stockholm").tz_convert("UTC")
        poisoned[poisoned.index >= cut] = 1e6
        after = forecast_generation(ws, poisoned, "X", "wind", pd.DatetimeIndex([day]), horizon=h)
        np.testing.assert_allclose(before.to_numpy(), after.to_numpy())


def _toy_load():
    days = pd.date_range("2025-01-01", "2025-06-30")
    level = np.where(days.dayofweek == 6, 40.0, np.where(days.dayofweek == 5, 45.0, 55.0))
    return pd.DataFrame(level[:, None] + np.arange(24), index=days)


def test_load_forecast_uses_nothing_after_the_issue_day():
    load, day = _toy_load(), pd.Timestamp("2025-06-18")
    for h in (2, 7):
        before = forecast_load(load, pd.DatetimeIndex([day]), h)
        poisoned = load.copy()
        poisoned.loc[day - pd.Timedelta(days=h - 1):] = 1e6
        pd.testing.assert_frame_equal(before, forecast_load(poisoned, pd.DatetimeIndex([day]), h))


def test_load_forecast_treats_holidays_as_sundays():
    load = _toy_load()
    fc = forecast_load(load, pd.DatetimeIndex(["2025-06-08", "2025-06-09", "2025-06-10"]), 3)
    sunday, whit_monday, tuesday = fc.mean(axis=1)
    np.testing.assert_allclose(whit_monday, sunday)
    assert tuesday > sunday + 10


def test_each_lead_gets_its_own_weather(monkeypatch, tmp_path):
    """One request returns every lead: they must not be mixed up, and a gap in the cache is filled."""
    asked = []

    class Reply:
        status_code, text = 200, ""

        def __init__(self, params):
            self.params = params

        def raise_for_status(self):
            pass

        def json(self):
            time = pd.date_range(self.params["start_date"], pd.Timestamp(self.params["end_date"])
                                 + pd.Timedelta(hours=23), freq="h").strftime("%Y-%m-%dT%H:%M").tolist()
            n = len(self.params["latitude"].split(","))
            return [{"hourly": {"time": time, **{v: [int(v[-1]) * 100 + i] * len(time)
                                                 for v in self.params["hourly"].split(",")}}} for i in range(n)]

    def get(url, params, timeout):
        asked.append(params)
        return Reply(params)

    monkeypatch.setattr(renewables.requests, "get", get)
    monkeypatch.setattr(renewables, "SEED_DIR", tmp_path / "none")
    monkeypatch.setattr(renewables, "WEATHER_START", "2026-01-01")
    for lead in (3, 7):
        assert (renewables.load_res_weather("2026-01-10", tmp_path, lead=lead)["DE_LU|wind|1"] == lead * 100 + 1).all()
    assert len(asked) == 2                      # wind and solar once, not once per lead
    renewables.update_res_weather("2026-02-01", "2026-02-05", tmp_path)
    assert asked[-1]["start_date"] == "2026-01-10"
    df = renewables.load_res_weather("2026-02-05", tmp_path, lead=5)
    assert len(df) == 36 * 24 and df.notna().all(axis=None) and (df["SE_4|solar|0"] == 511).all()
