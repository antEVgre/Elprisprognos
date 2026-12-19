"""Weather forecasts from the freshest model run available at gate closure.

``weather.py`` uses Open-Meteo's Previous Runs API, which only offers values
predicted a whole number of days before each valid hour. Lead 1 (24 h) would
leak for the evening hours of D (the run 24 h before 22:00 on D starts at
22:00 on D-1, after gate closure), so the model used lead 2 (48 h): safe, but
on average about a day staler than what a trader had.

Here we instead take one specific run, ECMWF IFS HRES (9 km) initialised at
00 UTC on D-1, from Open-Meteo's Single Runs API (archived since March 2024).
Open-Meteo reports it complete at about 06:30 UTC (checked 2026-12-19:
06:32 UTC), well before gate closure at 11:00 UTC (10:00 UTC in summer). The
next run, 06 UTC, arrives around 12:30 UTC, after gate closure, so 00 UTC on
D-1 is the freshest run a forecaster could use. Lead times for D are 23-47 h
instead of 48 h and more.

Each run is downloaded once with three days of hours, which also gives, for
the same delivery day, the run from 00 UTC on D-2 (``old``): the same model
one day staler. Comparing the two separates the value of freshness from the
switch of weather model.
"""

from __future__ import annotations

import time
import warnings
from concurrent.futures import ThreadPoolExecutor
import shutil
from pathlib import Path

import pandas as pd
import requests

from .data import to_daily_matrix
from .renewables import SOLAR_POINTS, WIND_POINTS
from .weather import FEATURES as BASE_FEATURES
from .weather import POINTS as BASE_POINTS

API = "https://single-runs-api.open-meteo.com/v1/forecast"
MODEL = "ecmwf_ifs"
START = "2024-03-15"  # first 00 UTC run in the archive used here
# Models in the multi-model blend of the shadow forecast. Open-Meteo metadata on
# 2026-12-19: the 06 UTC runs of ECMWF, GFS, ARPEGE and UKMO were complete
# 4.5-7 h after initialisation, so their 00 UTC runs are in by about 07:00 UTC,
# before the 08:45 UTC forecast run (ICON-EU not checked). A model whose run is
# missing is left out of that day's blend. Most are archived from 2026-04-02.
BLEND_MODELS = ["ecmwf_ifs", "icon_eu", "gfs_global", "meteofrance_arpege_europe",
                "ukmo_global_deterministic_10km"]
BLEND_START = "2026-04-02"
VARIABLES = ["temperature_2m", "wind_speed_100m", "shortwave_radiation"]
TZ = "Europe/Stockholm"


def all_points() -> dict[str, tuple[float, float]]:
    """Base weather points (``weather.py``) and the wind/solar fleet points."""
    pts = {name: ll for name, ll in BASE_POINTS.items()}
    for area, ll in WIND_POINTS.items():
        pts.update({f"{area}|wind|{i}": p for i, p in enumerate(ll)})
    for area, ll in SOLAR_POINTS.items():
        pts.update({f"{area}|solar|{i}": p for i, p in enumerate(ll)})
    return pts


def fetch_run(run_day: pd.Timestamp, tries: int = 8, model: str = MODEL) -> pd.DataFrame | None:
    """All points and variables of the 00 UTC run of ``run_day`` (72 hours), or
    None if Open-Meteo does not have that run."""
    pts = all_points()
    params = {
        "latitude": ",".join(str(v[0]) for v in pts.values()),
        "longitude": ",".join(str(v[1]) for v in pts.values()),
        "hourly": ",".join(VARIABLES), "models": model,
        "run": f"{run_day:%Y-%m-%d}T00:00", "forecast_days": 3,
        "timezone": "GMT", "wind_speed_unit": "ms",
    }
    for attempt in range(tries):
        try:
            r = requests.get(API, params=params, timeout=120)
            if r.status_code == 400:  # run (or model) not available
                return None
            if r.status_code not in (429, 500, 502, 503, 504):
                break
        except requests.exceptions.RequestException:
            pass
        time.sleep(min(10 * 2 ** attempt, 600))
    r.raise_for_status()
    payload = r.json()
    payload = payload if isinstance(payload, list) else [payload]
    cols = {}
    for name, loc in zip(pts, payload):
        h = loc["hourly"]
        idx = pd.to_datetime(h["time"]).tz_localize("UTC")
        for v in VARIABLES:
            cols[f"{name}|{v}"] = pd.Series(h[v], index=idx, dtype=float)
    df = pd.DataFrame(cols)
    df.index.name = "valid_utc"
    return df


def _split(run_day: pd.Timestamp, df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Hours of local delivery day run_day+1 ('fresh') and run_day+2 ('old')."""
    local = df.index.tz_convert(TZ).tz_localize(None).normalize()
    return {"fresh": df[local == run_day + pd.Timedelta(days=1)],
            "old": df[local == run_day + pd.Timedelta(days=2)]}


def _path(data_dir: Path, kind: str, model: str = MODEL) -> Path:
    return Path(data_dir) / f"weather_{model}_{kind}.parquet"


def download_runs(start: str, end: str, data_dir: Path | str = "data", workers: int = 3,
                  model: str = MODEL, max_new: int | None = None) -> None:
    """Fetch every 00 UTC run of ``model`` in [start, end] not yet cached and merge
    into ``weather_<model>_fresh.parquet`` / ``..._old.parquet``.

    ``max_new`` caps the number of runs fetched in one call, newest first (the
    free API allows about 10,000 location-calls a day; one run is 40)."""
    data_dir = Path(data_dir)
    have = set()
    if _path(data_dir, "fresh", model).exists():
        idx = pd.read_parquet(_path(data_dir, "fresh", model), columns=[]).index
        have = set(idx.tz_convert(TZ).tz_localize(None).normalize() - pd.Timedelta(days=1))
    days = [d for d in pd.date_range(start, end, freq="D")[::-1] if d not in have][:max_new]
    if not days:
        return
    out = {"fresh": [], "old": []}

    def one(d):
        try:
            return d, fetch_run(d, model=model)
        except Exception as err:  # keep going; the gap is retried next time
            warnings.warn(f"ECMWF run {d:%Y-%m-%d} failed: {err}")
            return d, None

    with ThreadPoolExecutor(workers) as ex:
        for i, (d, df) in enumerate(ex.map(one, days)):
            if df is not None:
                for k, v in _split(d, df).items():
                    out[k].append(v)
            if (i + 1) % 50 == 0 or i + 1 == len(days):  # checkpoint
                for k in out:
                    if out[k]:
                        _merge(_path(data_dir, k, model), pd.concat(out[k]))
                        out[k] = []


def _merge(path: Path, new: pd.DataFrame) -> None:
    if path.exists():
        old = pd.read_parquet(path)
        new = pd.concat([old[~old.index.isin(new.index)], new])
    new.sort_index().to_parquet(path)


def load_runs(data_dir: Path | str = "data", kind: str = "fresh", raw: pd.DataFrame | None = None
              ) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """(base weather features as in ``weather.load_weather``, wind/solar point
    frame as in ``renewables.load_res_weather``) from the cached ECMWF runs, or
    from ``raw`` (same columns) if given."""
    if raw is None:
        raw = pd.read_parquet(_path(data_dir, kind))
    base = {}
    for feat, (var, pts) in BASE_FEATURES.items():
        s = raw[[f"{p}|{var}" for p in pts]].mean(axis=1)
        base[feat] = to_daily_matrix(s.dropna())
    res = {}
    for c in raw:
        name, var = c.rsplit("|", 1)
        if name.count("|") == 2:  # area|tech|i
            tech = name.split("|")[1]
            if (tech == "wind" and var == "wind_speed_100m") or \
                    (tech == "solar" and var == "shortwave_radiation"):
                res[name] = raw[c]
    return base, pd.DataFrame(res)



def blend_raw(data_dir: Path | str = "data", kind: str = "fresh",
              models: list[str] = BLEND_MODELS) -> pd.DataFrame:
    """Hour-by-hour mean over the models whose run is cached (a missing model or
    variable is skipped, not filled). Before the other models' archive starts,
    or on a morning where only ECMWF is in, this is ECMWF alone."""
    frames = [pd.read_parquet(_path(data_dir, kind, mo)) for mo in models
              if _path(data_dir, kind, mo).exists()]
    stacked = pd.concat(frames, keys=range(len(frames)))
    return stacked.groupby(level=1).mean()


def shadow_weather(data_dir: Path | str = "data", variant: str = "ecmwf_fresh"
                   ) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Weather inputs of a shadow model.

      * ``ecmwf_fresh``: ECMWF 00 UTC run of D-1 (as in the backtest);
      * ``blend_fresh``: mean of the 00 UTC runs of D-1 of ``BLEND_MODELS``.

    Any hour the fresh run does not cover (e.g. a run started before it is
    published) falls back to the ECMWF run of D-2, which is older and so also
    known at gate closure."""
    old = pd.read_parquet(_path(data_dir, "old"))
    fresh = pd.read_parquet(_path(data_dir, "fresh")) if variant == "ecmwf_fresh" \
        else blend_raw(data_dir, "fresh")
    return load_runs(raw=fresh.combine_first(old))


SEED_DIR = Path(__file__).resolve().parents[2] / "seed"


def used_columns(columns) -> list[str]:
    """The columns the models read (keeps the committed seed small)."""
    keep = {f"{p}|{var}" for var, pts in BASE_FEATURES.values() for p in pts}
    keep |= {c for c in columns if c.count("|") == 3 and
             ((c.split("|")[1] == "wind" and c.endswith("wind_speed_100m")) or
              (c.split("|")[1] == "solar" and c.endswith("shortwave_radiation")))}
    return [c for c in columns if c in keep]


def write_seed(data_dir: Path | str = "data") -> None:
    """Store the ECMWF history (only used columns, float32) under ``seed/``: the
    free API allows ~250 full runs a day, so a fresh runner could not rebuild
    the ~1,000-run history in one go. Open-Meteo data, CC BY 4.0."""
    SEED_DIR.mkdir(exist_ok=True)
    for kind in ("fresh", "old"):
        raw = pd.read_parquet(_path(data_dir, kind))
        raw[used_columns(raw.columns)].astype("float32").to_parquet(SEED_DIR / _path(".", kind).name)


def ensure_seed(data_dir: Path | str = "data") -> None:
    """Copy the committed ECMWF history into ``data_dir`` if it is not cached."""
    for kind in ("fresh", "old"):
        dst = _path(data_dir, kind)
        src = SEED_DIR / dst.name
        if not dst.exists() and src.exists():
            shutil.copy(src, dst)
