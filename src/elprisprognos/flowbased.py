"""Nordic flow-based capacity (JAO) as it was known at gate closure.

Background
----------
Since 30 October 2024 the Nordic day-ahead market is coupled flow-based. The
TSOs (via the Nordic RCC) compute a flow-based domain for every hour of D on
D-1 morning: a set of constraints on critical network elements, each with a
PTDF row (how much one MW of net position in each zone loads the element) and
a remaining available margin (RAM). The auction picks the net positions of all
zones inside that domain. JAO publishes the domain before gate closure, plus
simpler summaries of it. We use one summary, the **min / max net position**
per zone: the largest import (min, negative) and export (max) that the domain
allows SE3 or SE4 when every other zone adapts. It is the closest flow-based
analogue of "how much can SE3 import tomorrow at 18:00".

Leakage control
---------------
Each hourly row carries ``lastModifiedOn``. A row is used for delivery day D
only if it was last modified before 11:00 Europe/Brussels on D-1 (the same
cutoff as the outage messages). The timestamp is read as UTC, which is the
conservative reading if JAO actually stamps local time. Rows modified later
(e.g. a re-publication after a fallback) are dropped and the hour is missing.

Limits
------
* History starts at go-live (30 October 2024): less than half of the 728-day
  training window at the start of the test year. LEAR drops days with missing
  inputs, so the flow-based variant of LEAR trains on fewer days; LightGBM
  keeps them and treats the inputs as missing.
* Only the published *final* domain summary is used. Hours where the domain
  was later replaced by a fallback are not distinguished.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

API = "https://publicationtool.jao.eu/nordic/api/data/maxNetPos"
GO_LIVE = "2024-10-29"         # first delivery day: 30 October 2024 (data from 29 Oct 23:00 UTC)
CUTOFF_HOUR = 11               # Europe/Brussels on D-1
CACHE = "jao_nordic_maxnetpos.parquet"
# Four hourly inputs, fixed before the experiment: largest import (min, MW,
# negative) and export (max) net position of SE3 and SE4.
COLUMNS = ["min_SE3", "max_SE3", "min_SE4", "max_SE4"]


def _fetch(day: pd.Timestamp, tries: int = 6) -> list[dict]:
    """Rows for [day, day + 2 days) UTC (the API serves at most two days per call)."""
    import requests
    params = {"FromUtc": day.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
              "ToUtc": (day + pd.Timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%S.000Z")}
    for attempt in range(tries):
        try:
            r = requests.get(API, params=params, timeout=90)
            if r.status_code == 200:
                return r.json().get("data", [])
        except requests.exceptions.RequestException:
            pass
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"JAO maxNetPos failed for {day:%Y-%m-%d}")


def download_maxnetpos(start: str, end: str, cache_dir: Path | str = "data",
                       refresh: bool = False) -> pd.DataFrame:
    """Hourly min/max net positions (all zones) with ``lastModifiedOn``, cached."""
    path = Path(cache_dir) / CACHE
    old = pd.read_parquet(path) if path.exists() and not refresh else None
    s = pd.Timestamp(max(pd.Timestamp(start), pd.Timestamp(GO_LIVE)), tz="UTC")
    if old is not None and len(old):
        s = max(s, old.dateTimeUtc.max().floor("D") - pd.Timedelta(days=2))
    days = pd.date_range(s, pd.Timestamp(end, tz="UTC"), freq="2D")
    with ThreadPoolExecutor(8) as pool:
        rows = [r for res in pool.map(_fetch, days) for r in res]
    new = pd.DataFrame(rows)
    if len(new):
        new["dateTimeUtc"] = pd.to_datetime(new.dateTimeUtc, utc=True)
        new["lastModifiedOn"] = pd.to_datetime(new.lastModifiedOn, format="ISO8601").dt.tz_localize("UTC")
    df = pd.concat([old, new]) if old is not None else new
    df = (df.sort_values(["dateTimeUtc", "lastModifiedOn"])
          .drop_duplicates("dateTimeUtc", keep="last").reset_index(drop=True))
    df.to_parquet(path)
    return df


def flowbased_features(fb: pd.DataFrame, days: pd.DatetimeIndex,
                       cutoff_hour: int = CUTOFF_HOUR, fill: bool = True) -> dict[str, pd.DataFrame]:
    """{f'fb_{col}': (delivery day x hour) MW} for ``COLUMNS``, NaN where unknown.

    Hours follow the project's 24-local-hours convention (DST spring: the
    missing hour repeats the previous one; autumn: the extra hour is ignored)."""
    idx = pd.DatetimeIndex(days, name="delivery_day")
    out = {f"fb_{c}": np.full((len(idx), 24), np.nan) for c in COLUMNS}
    if fb.empty:
        return {k: pd.DataFrame(v, index=idx, columns=range(24)) for k, v in out.items()}
    t = fb.dateTimeUtc.dt.tz_convert("UTC").dt.tz_localize(None).values.astype("datetime64[ns]")
    mod = fb.lastModifiedOn.dt.tz_convert("UTC").dt.tz_localize(None).values.astype("datetime64[ns]")
    pos = pd.Index(t)
    vals = {c: fb[c].to_numpy(dtype=float) for c in COLUMNS}
    for i, d in enumerate(idx):
        cutoff = (pd.Timestamp(d) - pd.Timedelta(days=1) + pd.Timedelta(hours=cutoff_hour)) \
            .tz_localize("Europe/Brussels").tz_convert("UTC").tz_localize(None)
        hours = pd.date_range(pd.Timestamp(d).tz_localize("Europe/Stockholm"), periods=24, freq="h")
        h_utc = hours.tz_convert("UTC").tz_localize(None).values.astype("datetime64[ns]")
        j = pos.get_indexer(h_utc)
        ok = (j >= 0)
        ok[ok] = mod[j[ok]] <= np.datetime64(cutoff)
        for c in COLUMNS:
            row = np.full(24, np.nan)
            row[ok] = vals[c][j[ok]]
            out[f"fb_{c}"][i] = row
    frames = {k: pd.DataFrame(v, index=idx, columns=range(24)) for k, v in out.items()}
    if not fill:
        return frames
    # An hour without a row known at the cutoff (not yet published, or re-published
    # later) gets the same hour of the previous delivery day, which was known: the
    # domain changes slowly from day to day. Before go-live the inputs stay NaN.
    live = idx >= pd.Timestamp(GO_LIVE) + pd.Timedelta(days=1)
    return {k: f.ffill(limit=7).where(np.repeat(live[:, None], 24, axis=1)) for k, f in frames.items()}
