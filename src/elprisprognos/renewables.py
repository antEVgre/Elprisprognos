"""Wind and solar generation forecasts and German residual load, known at gate closure.

Why not simply use the TSOs' day-ahead wind/solar forecasts from ENTSO-E (A69)?
Regulation 543/2013 (art. 14.1.d) only requires them by 18:00 on D-1, six hours
*after* the auction has closed, and in practice they are not there in time: on
2026-12-19 at 10:30 CET the API had the German day-ahead *load* forecast for the
next day but no wind or solar forecast for DE-LU, DK1, DK2, SE3 or SE4. Using
them would leak information a trader did not have.

So we build our own, the way a trading desk does: a weather forecast that was
available before gate closure, turned into MW with a model fitted on realised
generation.

  * Weather: Open-Meteo Previous Runs API, the run issued >= 2 days before each
    valid hour (same conservative lead as ``weather.py``): 100 m wind speed at
    points where the wind fleets are, surface solar radiation (GHI) where the
    solar fleets are.
  * Wind: realised generation (ENTSO-E A75, onshore + offshore) regressed on a
    generic turbine power curve evaluated at each point, non-negative weights.
    Solar: realised generation regressed on GHI at each point.
  * Point-in-time: the mapping for delivery day D is fitted only on days up to
    D-2 (realised generation for D-1 is not complete at gate closure), and
    refitted weekly on a rolling window, so it follows new capacity.

German residual load = TSO day-ahead load forecast (A65, published before gate
closure, verified) minus our wind and solar forecast for DE-LU.

Two to seven days ahead (``horizon`` = h, issued on D-h) three things change:
the weather is the run issued >= h + 1 days before each hour, the mapping is
fitted on output up to D-h-1, and the German load is our own forecast
(``forecast_load``), because the TSO publishes one for D+1 only.

The TSO forecasts (A69) are still downloaded, for two purposes only: to measure
how good our generation forecasts are, and as a clearly labelled *oracle*
experiment that shows how much better wind information would be worth. They
are never used in a model that is evaluated as a real forecast or run live.
"""

from __future__ import annotations

import os
import shutil
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .data import to_daily_matrix

AREAS = ["DE_LU", "DK_1", "DK_2", "SE_3", "SE_4"]
TECHS = {"wind": ["Wind Onshore", "Wind Offshore"], "solar": ["Solar"]}
START = "2024-01-01"
WEATHER_START = "2024-03-08"  # first day of the lead-2 archive (as in weather.py)
API = "https://previous-runs-api.open-meteo.com/v1/forecast"
LEAD = 2
MAX_LEAD = 7  # Open-Meteo keeps no older runs
SEED_DIR = Path(__file__).resolve().parents[2] / "seed"

# Points chosen where the fleets are (rough centres of installed capacity), not tuned.
WIND_POINTS = {
    "DE_LU": [(53.5, 8.5), (54.3, 9.7), (53.7, 12.5), (52.5, 12.2), (51.8, 11.5),
              (51.6, 7.5), (50.3, 9.2), (54.4, 6.5), (54.8, 14.0)],  # last two offshore
    "DK_1": [(56.3, 8.6), (55.5, 9.0), (57.2, 9.8), (55.5, 7.8)],           # Horns Rev
    "DK_2": [(55.4, 11.8), (54.8, 11.5), (55.0, 12.9)],                     # Kriegers Flak
    "SE_3": [(58.4, 13.0), (59.4, 15.0), (57.3, 12.6), (60.4, 16.5)],
    "SE_4": [(55.8, 13.5), (56.6, 14.5), (56.2, 12.9)],
}
SOLAR_POINTS = {
    "DE_LU": [(48.5, 10.5), (48.8, 12.5), (49.5, 9.0), (51.3, 12.2), (52.5, 13.5),
              (51.5, 7.5), (53.0, 9.0)],
    "DK_1": [(56.0, 9.3)],
    "DK_2": [(55.5, 11.8)],
    "SE_3": [(58.5, 14.5), (59.5, 17.5)],
    "SE_4": [(56.0, 13.5)],
}


# --------------------------------------------------------------------------- #
# ENTSO-E downloads (monthly chunks in parallel; ~20 s per request)
# --------------------------------------------------------------------------- #
def _client():
    from entsoe import EntsoePandasClient
    key = os.environ.get("ENTSOE_API_KEY")
    if not key:
        raise RuntimeError("Set the ENTSOE_API_KEY environment variable (see README).")
    return EntsoePandasClient(api_key=key, retry_count=1, timeout=120)  # retries: _fetch_one


def _tech_sum(df: pd.DataFrame) -> pd.DataFrame:
    """Sum A75/A69 columns into 'wind' and 'solar' (generation only, not consumption)."""
    if isinstance(df.columns, pd.MultiIndex):
        df = df.xs("Actual Aggregated", axis=1, level=1) if "Actual Aggregated" in \
            df.columns.get_level_values(1) else df.droplevel(1, axis=1)
    out = {}
    for tech, cols in TECHS.items():
        have = [c for c in cols if c in df.columns]
        out[tech] = df[have].sum(axis=1, min_count=1) if have else pd.Series(np.nan, df.index)
    return pd.DataFrame(out)


def _fetch_one(kind: str, area: str, s: pd.Timestamp, e: pd.Timestamp) -> pd.DataFrame:
    from entsoe.exceptions import NoMatchingDataError
    c = _client()
    for attempt in range(4):
        try:
            if kind == "gen":
                df = _tech_sum(c.query_generation(area, start=s, end=e))
            elif kind == "tso_fc":
                df = _tech_sum(c.query_wind_and_solar_forecast(area, start=s, end=e))
            else:  # load forecast
                df = c.query_load_forecast(area, start=s, end=e, process_type="A01")
                df = df.iloc[:, 0].rename("load").to_frame()
            return df.tz_convert("UTC")
        except NoMatchingDataError:
            return pd.DataFrame()
        except (requests.exceptions.RequestException, ConnectionError) as err:
            if attempt == 3:
                warnings.warn(f"ENTSO-E {kind} {area} {s.date()} failed: {err}")
                return pd.DataFrame()
            time.sleep(20 * (attempt + 1))


def _series_list() -> list[tuple[str, str]]:
    return [("gen", a) for a in AREAS] + [("tso_fc", a) for a in AREAS] + [("load_fc", "DE_LU")]


def _path(data_dir: Path, kind: str, area: str) -> Path:
    return Path(data_dir) / f"entsoe_{kind}_{area}.parquet"


def download_entsoe_res(start: str, end: str, data_dir: Path | str = "data",
                        refresh: bool = False, workers: int = 6, tso: bool = True) -> None:
    """Download [start, end) of every series that is not cached yet (or all, if refresh).

    ``tso=False`` skips the TSO wind/solar forecasts, which only the experiment needs."""
    data_dir = Path(data_dir)
    todo = [(k, a) for k, a in _series_list() if (tso or k != "tso_fc")
            and (refresh or not _path(data_dir, k, a).exists())]
    if not todo:
        return
    months = pd.date_range(start, end, freq="MS", tz="UTC")
    edges = list(months) + [pd.Timestamp(end, tz="UTC")]
    jobs = [(k, a, s, e) for k, a in todo for s, e in zip(edges[:-1], edges[1:]) if s < e]
    with ThreadPoolExecutor(workers) as ex:
        parts = list(ex.map(lambda j: _fetch_one(*j), jobs))
    for k, a in todo:
        got = [p for (k2, a2, _, _), p in zip(jobs, parts) if (k2, a2) == (k, a) and len(p)]
        df = pd.concat(got).sort_index()
        df = df[~df.index.duplicated(keep="last")]
        df.to_parquet(_path(data_dir, k, a))


def update_entsoe_res(start: str, end: str, data_dir: Path | str = "data",
                      deadline: float | None = None) -> None:
    """Incremental refresh for the live run (newer values overwrite cached ones).
    Nothing new is started after ``deadline`` (``time.monotonic()``)."""
    data_dir = Path(data_dir)
    s, e = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    for k, a in _series_list():
        path = _path(data_dir, k, a)
        if not path.exists() or k == "tso_fc":  # TSO forecasts are not needed live
            continue
        if deadline is not None and time.monotonic() > deadline:
            warnings.warn(f"no time left to refresh ENTSO-E {k} {a}, using cached data")
            continue
        new = _fetch_one(k, a, s, e)
        if not len(new):
            continue
        old = pd.read_parquet(path)
        pd.concat([old[~old.index.isin(new.index)], new]).sort_index().to_parquet(path)


# --------------------------------------------------------------------------- #
# Weather (Open-Meteo Previous Runs, lead >= 2 days)
# --------------------------------------------------------------------------- #
def _points() -> list[tuple[str, str, float, float]]:
    """(column name, variable, lat, lon) for every point."""
    pts = []
    for area, ll in WIND_POINTS.items():
        pts += [(f"{area}|wind|{i}", "wind_speed_100m", la, lo) for i, (la, lo) in enumerate(ll)]
    for area, ll in SOLAR_POINTS.items():
        pts += [(f"{area}|solar|{i}", "shortwave_radiation", la, lo) for i, (la, lo) in enumerate(ll)]
    return pts


def _weather_chunk(start: str, end: str, variable: str, pts: list,
                   leads: list[int]) -> dict[int, pd.DataFrame]:
    """{lead: hours x points}. All leads in one request: the API counts up to ten variables
    as one call, so seven leads cost no more of the daily allowance than one."""
    params = {
        "latitude": ",".join(str(p[2]) for p in pts),
        "longitude": ",".join(str(p[3]) for p in pts),
        "hourly": ",".join(f"{variable}_previous_day{n}" for n in leads),
        "start_date": start, "end_date": end, "timezone": "GMT", "wind_speed_unit": "ms",
    }
    for attempt in range(6):
        try:
            r = requests.get(API, params=params, timeout=180)
            if r.status_code not in (429, 502, 503, 504) or "Daily" in r.text[:200]:
                break       # done, or no calls left today: waiting a minute does not help
        except requests.exceptions.RequestException:
            if attempt == 5:
                raise
        time.sleep(5 * 2 ** attempt)
    r.raise_for_status()
    payload = r.json()
    payload = payload if isinstance(payload, list) else [payload]
    idx = pd.to_datetime(payload[0]["hourly"]["time"]).tz_localize("UTC")
    return {n: pd.DataFrame({p[0]: pd.Series(loc["hourly"][f"{variable}_previous_day{n}"], index=idx, dtype=float)
                             for p, loc in zip(pts, payload)}) for n in leads}


def download_res_weather(start: str, end: str, leads: list[int], chunk_days: int = 90
                         ) -> dict[int, pd.DataFrame]:
    """{lead: hourly frame, one column per point} for [start, end]."""
    pts = _points()
    edges = list(pd.date_range(start, end, freq=f"{chunk_days}D")) + [pd.Timestamp(end) + pd.Timedelta(days=1)]
    parts = {n: [] for n in leads}
    for var in ("wind_speed_100m", "shortwave_radiation"):
        sub = [p for p in pts if p[1] == var]
        chunks = [_weather_chunk(a.strftime("%Y-%m-%d"), (b - pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                                 var, sub, leads) for a, b in zip(edges[:-1], edges[1:])]
        for n in leads:
            parts[n].append(pd.concat([c[n] for c in chunks]))
    return {n: pd.concat(p, axis=1).sort_index() for n, p in parts.items()}


def _weather_path(data_dir: Path | str, lead: int) -> Path:
    return Path(data_dir) / f"weather_res_lead{lead}.parquet"


def ensure_res_seed(data_dir: Path | str = "data") -> None:
    """Copy the committed lead 3-7 history into ``data_dir`` if it is not cached, so that a
    fresh runner needs only the weeks since then."""
    for lead in range(LEAD, MAX_LEAD + 1):
        dst = _weather_path(data_dir, lead)
        src = SEED_DIR / dst.name
        if not dst.exists() and src.exists():
            shutil.copy(src, dst)


def write_res_seed(data_dir: Path | str = "data") -> None:
    """Store the lead 3-7 history (float32) under ``seed/``: downloading it takes about a quarter
    of the free API's daily allowance and, when the server is busy, hours. Open-Meteo, CC BY 4.0."""
    for lead in range(LEAD + 1, MAX_LEAD + 1):
        src = _weather_path(data_dir, lead)
        pd.read_parquet(src).astype("float32").to_parquet(SEED_DIR / src.name, compression="zstd")


def load_res_weather(end: str, data_dir: Path | str = "data", refresh: bool = False,
                     lead: int = LEAD) -> pd.DataFrame:
    """Wind and radiation at every point, forecast ``lead`` days before each hour."""
    path = _weather_path(data_dir, lead)
    if not refresh:
        ensure_res_seed(data_dir)
    if refresh or not path.exists():
        missing = [n for n in range(LEAD, MAX_LEAD + 1)
                   if n == lead or not _weather_path(data_dir, n).exists()]
        for n, df in download_res_weather(WEATHER_START, end, missing).items():
            df.to_parquet(_weather_path(data_dir, n))
    return pd.read_parquet(path)


def update_res_weather(start: str, end: str, data_dir: Path | str = "data") -> None:
    """Refresh [start, end] of every cached lead; starts earlier if a cache ends before ``start``."""
    ensure_res_seed(data_dir)
    old = {n: pd.read_parquet(_weather_path(data_dir, n)) for n in range(LEAD, MAX_LEAD + 1)
           if _weather_path(data_dir, n).exists()}
    if not old:
        return
    first = min([pd.Timestamp(start), *(df.index.max().tz_localize(None).normalize() for df in old.values())])
    new = download_res_weather(first.strftime("%Y-%m-%d"), end, list(old))
    for n, df in new.items():
        df = df.dropna(how="all")
        pd.concat([old[n][~old[n].index.isin(df.index)], df]).sort_index().to_parquet(_weather_path(data_dir, n))


# --------------------------------------------------------------------------- #
# Weather -> MW, point-in-time
# --------------------------------------------------------------------------- #
def power_curve(ws: np.ndarray) -> np.ndarray:
    """Generic normalised turbine curve: cut-in 3 m/s, rated 12 m/s, cut-out 25 m/s.

    Applied to NWP grid-point wind speed it is only a shape; the regression
    weights scale it to each fleet."""
    ws = np.asarray(ws, dtype=float)
    p = np.clip((ws ** 3 - 27.0) / (12.0 ** 3 - 27.0), 0.0, 1.0)
    return np.where(ws > 25.0, 0.0, p)


WINDOW_DAYS = {"wind": 365, "solar": 90}  # solar capacity grows fast: short window
MIN_DAYS = 45
REFIT_DAYS = 7


def _design(weather: pd.DataFrame, area: str, tech: str) -> pd.DataFrame:
    cols = [c for c in weather if c.startswith(f"{area}|{tech}|")]
    x = weather[cols]
    if tech == "wind":
        return x.apply(power_curve)
    # Open-Meteo radiation is the mean over the *preceding* hour (stamp 12:00 =
    # 11-12), ENTSO-E stamps the start of the period: move it back one hour.
    # Same forecast run, so no information from later runs enters.
    return x.shift(-1, freq="h").reindex(x.index)


def forecast_generation(weather: pd.DataFrame, actual: pd.Series, area: str, tech: str,
                        days: pd.DatetimeIndex, horizon: int = 1) -> pd.Series:
    """Hourly MW forecast (UTC index) for the local delivery days ``days``.

    For each block of ``REFIT_DAYS`` delivery days the weights are fitted on hours of
    local days <= first day of the block - ``horizon`` - 1 (point-in-time: output on the
    issue day itself is not complete).

    If the source has stopped reporting, so that the window holds too little output, the last
    ``WINDOW_DAYS`` days that do have output are used: an older mapping rather than none
    (Danish output is missing on ENTSO-E from 2026-11-04)."""
    from sklearn.linear_model import LinearRegression

    X = _design(weather, area, tech).dropna()
    y = actual.resample("1h").mean().reindex(X.index)
    local_day = X.index.tz_convert("Europe/Stockholm").tz_localize(None).normalize()
    out = []
    days = pd.DatetimeIndex(sorted(days))
    for i in range(0, len(days), REFIT_DAYS):
        block = days[i:i + REFIT_DAYS]
        last_known = block[0] - pd.Timedelta(days=horizon + 1)
        first = last_known - pd.Timedelta(days=WINDOW_DAYS[tech] - 1)
        known = (local_day <= last_known) & y.notna().to_numpy()
        tr = (local_day >= first) & known
        if tr.sum() < MIN_DAYS * 24 and known.any():
            tr = (local_day >= local_day[known].unique()[-WINDOW_DAYS[tech]:][0]) & known
        pr = local_day.isin(block)
        if tr.sum() < MIN_DAYS * 24 or not pr.any():
            continue
        m = LinearRegression(positive=True).fit(X[tr], y[tr])
        out.append(pd.Series(np.clip(m.predict(X[pr]), 0, None), index=X.index[pr]))
    return pd.concat(out).sort_index() if out else pd.Series(dtype=float)


def _actual(data_dir: Path, kind: str, area: str, tech: str) -> pd.Series:
    df = pd.read_parquet(_path(data_dir, kind, area))
    return df[tech].dropna()


LOAD_WEEKS = 4       # similar days averaged
LOAD_HISTORY = 70    # days that the day-type levels are estimated on


def forecast_load(known: pd.DataFrame, days: pd.DatetimeIndex, horizon: int) -> pd.DataFrame:
    """German load (day x hour, MW) for ``days``, issued ``horizon`` days ahead.

    ``known`` holds the TSO's day-ahead load forecasts; those up to D-h are used, all
    published by the day before the issue day. The forecast is the mean profile of the last
    ``LOAD_WEEKS`` days of the same type (weekday; public holidays count as Sundays), after
    adjusting each for how high load was that week and scaling to the last seven days.
    Chosen among six such rules on April 2024 - 14 December 2025, before the test year:
    MAE 1.1-1.3 GW against the TSO forecast (2 % of mean load), 1.7 GW for "same as last week"."""
    import holidays
    known = known.dropna()
    off = {pd.Timestamp(d) for d in holidays.Germany(years=range(known.index.min().year, days.max().year + 1))}
    day_type = lambda idx: np.array([6 if d in off else d.dayofweek for d in idx])  # noqa: E731
    known_type, out = day_type(known.index), []
    for day, kind in zip(days, day_type(days)):
        end = known.index.searchsorted(day - pd.Timedelta(days=horizon), side="right")
        past, types = known.iloc[max(end - LOAD_HISTORY, 0):end], known_type[max(end - LOAD_HISTORY, 0):end]
        same = types == kind
        if not same.any():
            out.append(np.full(24, np.nan))
            continue
        mean = past.mean(axis=1)
        ratio = mean / mean.groupby(types).transform("mean")      # 1 = normal for its day type
        level = ratio.rolling(7, min_periods=1).mean()
        profile = past[same].div(level[same], axis=0).iloc[-LOAD_WEEKS:].mean()
        out.append(profile.to_numpy() * level.iloc[-1])
    return pd.DataFrame(out, index=days, columns=known.columns)


def build_res_features(days: pd.DatetimeIndex, data_dir: Path | str = "data",
                       oracle: bool = False, weather: pd.DataFrame | None = None,
                       horizon: int = 1) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Hourly (day x hour) features for delivery days ``days``.

    Returns ({name: matrix}, hourly MW frame used for diagnostics). Features:
      * ``res_load_DE``     DE-LU load forecast minus wind and solar forecast
      * ``vre_nordic_south`` wind + solar forecast summed over SE3, SE4, DK1, DK2
    ``weather`` replaces the default lead-2 point frame (same column names),
    e.g. the 00 UTC run of D-1 from ``weather_runs.py``.
    With ``oracle=True`` the TSO forecasts (A69, published *after* gate closure)
    replace ours: an upper bound on the value of better wind information, never
    a real forecast.
    ``horizon`` > 1: see the module docstring."""
    data_dir = Path(data_dir)
    if weather is None:  # default: runs issued >= horizon + 1 days ahead (Previous Runs API)
        weather = load_res_weather(str(days.max().date()), data_dir, lead=min(horizon + 1, MAX_LEAD))
    gen = {}
    for area in AREAS:
        for tech in TECHS:
            s = forecast_generation(weather, _actual(data_dir, "gen", area, tech), area, tech, days,
                                    horizon)
            if oracle:  # TSO forecast; its few missing hours are filled with ours
                tso = _actual(data_dir, "tso_fc", area, tech).resample("1h").mean()
                s = tso.interpolate(limit=3).reindex(s.index).fillna(s) if len(s) else s
            gen[f"{tech}_{area}"] = s.resample("1h").mean() if len(s) else s
    gen = pd.DataFrame(gen)
    gen = gen.dropna(axis=1, how="all")  # a zone may not report a technology at all
    load = pd.read_parquet(_path(data_dir, "load_fc", "DE_LU"))["load"].resample("1h").mean()
    # A missing load forecast (a gap at the source, or tomorrow's not published yet
    # when the live run starts) is filled with the forecast one week earlier, which
    # is also known at gate closure, as for the SE3 load forecast.
    end = (days.max() + pd.Timedelta(days=1)).tz_localize("Europe/Stockholm").tz_convert("UTC")
    load = load.reindex(pd.date_range(load.index.min(), end, freq="h", inclusive="left"))
    for _ in range(4):
        load = load.fillna(load.shift(168))
    vre_de = gen["wind_DE_LU"] + gen["solar_DE_LU"]
    if horizon == 1:
        res_load = to_daily_matrix((load - vre_de).dropna()).reindex(days)
    else:   # the TSO's load forecast exists for D+1 only
        own = forecast_load(to_daily_matrix(load.dropna()), days, horizon)
        res_load = own - to_daily_matrix(vre_de.dropna()).reindex(days)
    cols = [c for c in gen if not c.endswith("DE_LU")]
    south = gen[cols].sum(axis=1, min_count=len(cols))
    feats = {"res_load_DE": res_load,
             "vre_nordic_south": to_daily_matrix(south.dropna()).reindex(days)}
    gen["load_DE_LU"] = load
    return feats, gen
