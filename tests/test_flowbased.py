"""Flow-based inputs use only JAO rows modified before the cutoff on D-1."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from elprisprognos.flowbased import COLUMNS, flowbased_features  # noqa: E402


def _rows(day: str, modified: str, value: float) -> pd.DataFrame:
    hours = pd.date_range(pd.Timestamp(day).tz_localize("Europe/Stockholm"), periods=24, freq="h")
    df = pd.DataFrame({"dateTimeUtc": hours.tz_convert("UTC"),
                       "lastModifiedOn": pd.Timestamp(modified, tz="UTC")})
    for c in COLUMNS:
        df[c] = value
    return df


def test_cutoff_and_fill_from_previous_day():
    fb = pd.concat([_rows("2025-06-10", "2025-06-09T08:00", -12000.0),
                    # D-1 for 2025-06-11 is 06-10; 11:00 CEST = 09:00 UTC
                    _rows("2025-06-11", "2025-06-10T09:30", -9000.0)])
    days = pd.DatetimeIndex(["2025-06-10", "2025-06-11"])
    raw = flowbased_features(fb, days, fill=False)["fb_min_SE3"]
    assert (raw.loc["2025-06-10"] == -12000).all()
    assert raw.loc["2025-06-11"].isna().all()          # published after the cutoff
    filled = flowbased_features(fb, days)["fb_min_SE3"]
    assert (filled.loc["2025-06-11"] == -12000).all()  # same hour of D-1 instead
    # on time it is used as is
    fb.loc[fb.lastModifiedOn == pd.Timestamp("2025-06-10T09:30", tz="UTC"), "lastModifiedOn"] = \
        pd.Timestamp("2025-06-10T08:30", tz="UTC")
    assert (flowbased_features(fb, days)["fb_min_SE3"].loc["2025-06-11"] == -9000).all()


def test_nan_before_go_live():
    fb = _rows("2025-06-10", "2025-06-09T08:00", 1.0)
    f = flowbased_features(fb, pd.DatetimeIndex(["2024-10-01"]))["fb_max_SE4"]
    assert np.isnan(f.to_numpy()).all()
