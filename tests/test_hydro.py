"""The hydro balance must only use reservoir data published before gate closure."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from elprisprognos.hydro import (KNOWN_AFTER_DAYS, deviation_from_normal,  # noqa: E402
                                 hydro_balance_features)


def _weekly(seed=0):
    idx = pd.date_range("2015-01-05", "2026-12-07", freq="7D")   # Mondays
    rng = np.random.default_rng(seed)
    season = 30 + 20 * np.sin(2 * np.pi * idx.dayofyear / 365)
    return pd.Series(season + rng.normal(0, 3, len(idx)), index=idx)


def _write_cache(tmp_path, weekly_by_area):
    for a, s in weekly_by_area.items():
        utc = s.index.tz_localize("Europe/Stockholm").tz_convert("UTC")
        old, new = utc < "2023-01-01", utc >= "2023-01-01"
        pd.DataFrame({"value": s.values[old] * 1e6}, index=utc[old]).to_parquet(
            tmp_path / f"entsoe_reservoir_hist_{a}.parquet")
        pd.DataFrame({"value": s.values[new] * 1e6}, index=utc[new]).to_parquet(
            tmp_path / f"entsoe_reservoir_{a}.parquet")


def test_normal_uses_only_earlier_years():
    s = _weekly()
    dev = deviation_from_normal(s)
    assert dev[: "2017-12-31"].isna().all()              # fewer than 3 earlier years
    s2 = s.copy()
    s2["2024-01-01":] += 50                               # change the future
    pd.testing.assert_series_equal(deviation_from_normal(s2)[:"2023-12-31"], dev[:"2023-12-31"])


def test_features_ignore_unpublished_weeks(tmp_path):
    days = pd.date_range("2024-01-01", "2026-12-20", freq="D")
    base = {"SE": _weekly(1), "NO": _weekly(2)}
    _write_cache(tmp_path, base)
    f1 = hydro_balance_features(days, tmp_path)
    cut = pd.Timestamp("2025-06-02")                      # perturb weeks stamped from here on
    pert = {a: s.where(s.index < cut, s + 100) for a, s in base.items()}
    _write_cache(tmp_path, pert)
    f2 = hydro_balance_features(days, tmp_path)
    first_known = cut + pd.Timedelta(days=KNOWN_AFTER_DAYS)
    pd.testing.assert_frame_equal(f1[f1.index < first_known], f2[f2.index < first_known])
    assert (f1.loc[first_known] != f2.loc[first_known]).any()
    # issued h days ahead: the same value shifts h - 1 more days
    f7 = hydro_balance_features(days, tmp_path, lead_days=7)
    pd.testing.assert_frame_equal(f7.iloc[6:].reset_index(drop=True),
                                  f2.iloc[:-6].reset_index(drop=True))
