"""The weather-to-MW mapping for day D may only learn from realised output up to D-2."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from elprisprognos.renewables import forecast_generation, power_curve  # noqa: E402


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
