"""Nordic hydro balance from reservoir filling, as known at gate closure.

Why: about half of Nordic generation is hydro, and reservoir water is priced
at its *water value*, the expected future price the producer gives up by
using it now. When the reservoirs are fuller than normal for the time of
year, the water value falls and so does the whole Nordic price level; a dry
year does the opposite. Market analysts summarise this as the *hydro
balance*: the deviation from normal of the energy stored as reservoir water,
snow and ground water, in TWh. We have only the reservoir part (ENTSO-E,
article 16.1.d, weekly), which is the largest and best measured component.

The raw filling level, which the models used before, mixes two things: the
seasonal cycle (reservoirs are always low in April and full in October) and
the anomaly. For a linear model only the anomaly says something about the
price level that the calendar does not, so here the filling is turned into

* ``hydro_dev_SE``, ``hydro_dev_NO``: filling minus normal for the same ISO
  week, TWh. Normal = mean of the same week over *earlier* years only
  (2015 up to the year before), so no later reservoir data is used;
* ``hydro_dev_chg4w``: change of the Swedish + Norwegian deviation over the
  last four published weeks, TWh (is the balance improving or worsening?).

Timing: a weekly value is stamped with the start of its week and must be
published by the third working day after the week ends (Reg. 543/2013), i.e.
by Wednesday, nine days after the stamp. As for the raw levels
(``entsoe_data.py``), a value is treated as known from 17 days after its
stamp, which leaves a week of margin for holidays and late publication.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

AREAS = ("SE", "NO")
HIST_START, HIST_END = "2014-12-20", "2023-01-10"   # the main ENTSO-E cache starts in 2023
KNOWN_AFTER_DAYS = 17
MIN_YEARS = 3                                       # years needed before a normal is defined


def download_reservoir_history(cache_dir: Path | str = "data") -> None:
    """One-off download of 2015-2022 reservoir filling (static, ~30 minutes).

    The history never changes, so a copy is kept in ``seed/`` (a few kB) and
    used when present: the live run then needs no download at all."""
    import shutil
    from .entsoe_data import _client
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    seed = Path(__file__).resolve().parents[2] / "seed"
    client = None
    for a in AREAS:
        path = cache / f"entsoe_reservoir_hist_{a}.parquet"
        if path.exists():
            continue
        if (seed / path.name).exists():
            shutil.copy(seed / path.name, path)
            continue
        client = client or _client()
        parts = []
        for y in range(int(HIST_START[:4]) + 1, int(HIST_END[:4])):
            for attempt in range(4):   # ENTSO-E times out now and then
                try:
                    s = client.query_aggregate_water_reservoirs_and_hydro_storage(
                        a, start=pd.Timestamp(f"{y - 1}-12-20", tz="UTC"),
                        end=pd.Timestamp(f"{y}-12-31", tz="UTC"))
                    parts.append(s.squeeze() if isinstance(s, pd.DataFrame) else s)
                    break
                except Exception:
                    if attempt == 3:
                        raise
                    time.sleep(20 * (attempt + 1))
        s = pd.concat(parts)
        s = s[~s.index.duplicated()].sort_index()
        s.rename("value").to_frame().to_parquet(path)


def weekly_filling(area: str, cache_dir: Path | str = "data") -> pd.Series:
    """Weekly reservoir filling in TWh, indexed by local week start (Monday)."""
    cache = Path(cache_dir)
    parts = [pd.read_parquet(cache / f"entsoe_reservoir_hist_{area}.parquet")["value"],
             pd.read_parquet(cache / f"entsoe_reservoir_{area}.parquet")["value"]]
    s = pd.concat(parts)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    s.index = s.index.tz_convert("Europe/Stockholm").tz_localize(None).normalize()
    # regular weekly grid: a missing week (e.g. 2024-01-01) stays NaN, so that the
    # 4-week change never silently spans five weeks
    return (s / 1e6).asfreq("7D").rename(area)


def deviation_from_normal(weekly: pd.Series, min_years: int = MIN_YEARS) -> pd.Series:
    """Filling minus the mean of the same ISO week in earlier years (NaN if too few)."""
    iso = weekly.index.isocalendar()
    week = np.minimum(iso.week.to_numpy(), 52)          # fold week 53 into 52
    year = iso.year.to_numpy()
    df = pd.DataFrame({"v": weekly.to_numpy(), "week": week, "year": year}, index=weekly.index)
    out = pd.Series(np.nan, index=weekly.index)
    for i, (v, w, y) in enumerate(zip(df.v, df.week, df.year)):
        past = df[(df.week == w) & (df.year < y)].groupby("year").v.mean()
        if len(past) >= min_years:
            out.iloc[i] = v - past.mean()
    return out


def hydro_balance_features(days: pd.DatetimeIndex, cache_dir: Path | str = "data",
                           lead_days: int = 1) -> pd.DataFrame:
    """Daily (delivery day x feature) frame, each value known before gate closure.

    ``lead_days`` = h for a forecast issued on D-h: the value used for D is the
    one known on D-h, i.e. shifted h - 1 more days than the day-ahead case.
    """
    dev = {a: deviation_from_normal(weekly_filling(a, cache_dir)) for a in AREAS}
    weekly = pd.DataFrame({f"hydro_dev_{a}": d for a, d in dev.items()})
    weekly["hydro_dev_chg4w"] = (weekly["hydro_dev_SE"] + weekly["hydro_dev_NO"]).diff(4)
    # weekly value -> the day it becomes known (+ issue lead) -> carried forward daily
    weekly.index = weekly.index + pd.Timedelta(days=KNOWN_AFTER_DAYS + lead_days - 1)
    full = pd.date_range(min(weekly.index.min(), days.min()), max(weekly.index.max(), days.max()),
                         freq="D")
    return weekly.reindex(full).ffill().reindex(days)
