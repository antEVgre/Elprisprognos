"""A separate model for price spikes: does it know more than the production forecast?

Usage:
    python scripts/run_spike_experiment.py --validation   # validation year only
    python scripts/run_spike_experiment.py                # validation and test year

The first run back-tests the production members (~15 min on 4 cores) and caches them in
reports/forecasts_spike_base.parquet; after that each year takes about two minutes.

A spike is an hour that clears above the 95th percentile of the last 90 days' hourly
prices (``elprisprognos.spikes``), a threshold known before gate closure.

Selection, on the validation year only (2024-12-15 .. 2025-12-14):
  * nine ways to get a probability (implied by the production forecast, LightGBM on
    fundamentals, logistic with and without the implied probability, LightGBM stacked on the
    production forecast, and averages of these) and three ways to use it in the point
    forecast were compared. Lowest Brier score: the average of implied, LightGBM and
    logistic. Lowest MAE with that probability: move the point forecast towards the typical
    spike price in proportion to the probability. "Typical" is the median spike of the last
    365 days; the mean was tried first and overshoots (validation MAE 14.55 vs 14.48).
  * The live LEAR cannot be trained before the validation year (weather archive from March
    2024), so the validation base is the no-weather LEAR averaged with the live LightGBM.

Decision rules for the test year, fixed before it was run (DM tests on daily mean losses):
  1. Probability: useful only if its Brier score beats the probability implied by the
     production forecast and its past errors with p < 0.05.
  2. Point forecast: the corrected ensemble replaces the live one only if its MAE is lower
     with p < 0.05.
Controls, reported but not part of the rules: the same correction driven by the implied
probability alone (is the classifier needed?) and the production forecast plus the median of
its past errors (is it only a level shift?).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elprisprognos.evaluate import backtest  # noqa: E402
from elprisprognos.pipeline import build_horizon_models, build_models  # noqa: E402
from elprisprognos.probabilistic import quantile_forecasts  # noqa: E402
from elprisprognos.spikes import (brier, corrected_point, dm_daily, spike_forecast,  # noqa: E402
                                  spike_metrics)

PERIODS = {"validation": ("2024-12-15", "2025-12-14"), "test": ("2025-12-15", "2026-12-14")}
BURN_IN = "2024-06-16"          # first out-of-sample day of the members
LIVE_LEAR_START = "2025-06-09"  # from here the live LEAR has more training days than features
LEAR_NO_WX = "lear_728d_cal_nb_ent_umm"


def base_forecasts(m, models, data_dir: Path, path: Path) -> pd.DataFrame:
    """Out-of-sample forecasts of the production members (and the no-weather LEAR)."""
    if path.exists():
        return pd.read_parquet(path)
    by_name = {x.name: x for x in models}
    end = PERIODS["test"][1]
    gbm = backtest([by_name["gbm_h1"]], m, BURN_IN, end)
    lear = backtest([by_name["lear_h1"]], m, LIVE_LEAR_START, end)
    m2, ms2 = build_models("SE3", data_dir)
    nowx = backtest([x for x in ms2 if x.name == LEAR_NO_WX], m2, BURN_IN, PERIODS["validation"][1])
    key = ["delivery_day", "hour"]
    base = gbm.merge(lear.drop(columns="actual"), on=key, how="left") \
              .merge(nowx.drop(columns="actual"), on=key, how="left")
    base.to_parquet(path)
    return base


def evaluate(period: str, r: pd.DataFrame, base: pd.DataFrame) -> dict:
    y = r.spike
    probs = {"implied by production": r.p_implied, "LightGBM, fundamentals": r.p_gbm,
             "logistic": r.p_logit, "average (spike model)": r.p_spike}
    tbl = pd.DataFrame({k: spike_metrics(p, y) for k, p in probs.items()}).T
    for k, p in probs.items():
        if p is not r.p_implied:
            tbl.loc[k, "dm_p_vs_implied"] = dm_daily(brier(p, y), brier(r.p_implied, y))[1]
    print(f"\n== {period}: probability of a spike ({int(y.sum())} spike hours on "
          f"{int(y.groupby(level=0).max().sum())} days) ==\n{tbl.round(4).to_string()}")

    # control: production point + median of its past errors (the published q0.50)
    long = pd.DataFrame({"delivery_day": base.index.get_level_values(0),
                         "hour": base.index.get_level_values(1),
                         "actual": base.actual.to_numpy(), "point": base.point.to_numpy()})
    q = quantile_forecasts(long, ["point"], "empirical_asinh", *PERIODS[period], window=182,
                           taus=np.array([0.5]))
    points = {"production": r.point, "production + spike model": r.point_spike,
              "control: implied probability": corrected_point(r.point, r.p_implied,
                                                              r.threshold * r.height),
              "control: median shift": pd.Series(q["q0.50"].to_numpy(), index=r.index)}
    rows, spike = {}, y == 1
    for k, f in points.items():
        e = f - r.actual
        rows[k] = {"MAE": e.abs().mean(), "bias": e.mean(), "RMSE": np.sqrt((e ** 2).mean()),
                   "MAE_spike": e[spike].abs().mean(), "bias_spike": e[spike].mean(),
                   "MAE_other": e[~spike].abs().mean()}
        if k != "production":
            rows[k]["dm_p"] = dm_daily(e.abs(), (r.point - r.actual).abs())[1]
    pts = pd.DataFrame(rows).T
    print(f"\n== {period}: point forecast, EUR/MWh ==\n{pts.round(3).to_string()}")
    return {"spike_hours": int(y.sum()), "probability": tbl.round(5).to_dict("index"),
            "point": pts.round(4).to_dict("index")}


def main() -> None:
    data_dir, out = ROOT / "data", ROOT / "reports"
    m, models = build_horizon_models(1, data_dir=data_dir)
    gbm = next(x for x in models if x.name == "gbm_h1")
    base = base_forecasts(m, models, data_dir, out / "forecasts_spike_base.parquet")
    wide = lambda c: base.pivot(index="delivery_day", columns="hour", values=c)  # noqa: E731
    live_lear = wide("lear_h1")
    lears = {"validation": wide(LEAR_NO_WX), "test": live_lear.fillna(wide(LEAR_NO_WX))}

    path, summary = out / "summary_spikes.json", {}
    for period in ["validation"] if "--validation" in sys.argv else PERIODS:
        t0 = time.time()
        end = PERIODS[period][1]
        members = {"lear": lears[period].loc[:end], "gbm": wide("gbm_h1").loc[:end]}
        r = spike_forecast(m.loc[:end], gbm.hourly_exog, gbm.daily_exog, gbm.price_exog, members,
                           *PERIODS[period])
        r.to_parquet(out / f"forecasts_spikes_{period}.parquet")
        point = (members["lear"] + members["gbm"]).stack() / 2
        summary[period] = evaluate(period, r, pd.DataFrame({
            "actual": m.stack().reindex(point.index), "point": point}))
        path.write_text(json.dumps(summary, indent=2))
        print(f"({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
