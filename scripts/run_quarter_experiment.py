"""15-minute SE3 forecast: hourly forecast + a model for the shape within the hour.

Usage:
    python scripts/run_spike_experiment.py                # first: hourly forecasts for the year
    python scripts/run_quarter_experiment.py --validation # validation half only
    python scripts/run_quarter_experiment.py              # both halves, figure

Design, fixed before the test half was run
------------------------------------------
15-minute prices exist from 2025-10-01 only, so the year with out-of-sample hourly forecasts is
split in two: validation 2025-12-15 .. 2026-06-14, test 2026-06-15 .. 2026-12-14. Models are
refitted every day on all 15-minute days before it. The two clock-change days are left out.

Candidates (``elprisprognos.quarters``): interpolation of the hourly forecast, mean shape of the
last 14 days, ridge regression, LightGBM, and the mean of the last two. The one with the lowest
MAE per quarter on the validation half is tested.

Decision rules for the test half (DM test on daily values, Newey-West, p < 0.05):
  1. Accuracy: the chosen model has a lower MAE per quarter than the flat hourly forecast.
  2. Money: a battery (1 MW / 2 MWh, as in ``run_battery_value.py``) that plans on it earns more
     than one that plans on the hourly forecast, both paid the actual 15-minute prices.
The 15-minute forecast is published only if both hold. It never changes the hourly forecast.
Also reported, not a rule: whether it beats the best simple shape (interpolated or recent mean).

Outcome of the validation half: ridge + LightGBM, MAE 14.59 against 15.26 for the flat hourly
forecast (best simple shape: mean of the last 14 days, 14.74).

Caveat: the hourly forecast underneath was itself chosen on this year.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elprisprognos.battery import Battery, optimise, settle  # noqa: E402
from elprisprognos.data import load_matrix  # noqa: E402
from elprisprognos.pipeline import build_horizon_models  # noqa: E402
from elprisprognos.quarters import (START, BoostedShape, Flat, Interpolated,  # noqa: E402
                                    RecentMean, RidgeShape, add_shape, clock_change,
                                    forecast_shapes, quarter_matrix, shape_inputs, shape_of)
from elprisprognos.spikes import dm_daily  # noqa: E402

PERIODS = {"validation": ("2025-12-15", "2026-06-14"), "test": ("2026-06-15", "2026-12-14")}
SIMPLE = [Interpolated(), RecentMean(14)]
RIDGE, BOOSTED = RidgeShape(), BoostedShape()
BOTH = "ridge + LightGBM"       # their mean; the live model is ``quarters.live_model``
CANDIDATES = [*(m.name for m in SIMPLE), RIDGE.name, BOOSTED.name, BOTH]
FLAT, WEEK, PERFECT = Flat.name, "mean of last 7 days, per quarter", "perfect foresight"


def hourly_forecasts(out: Path) -> pd.DataFrame:
    """Out-of-sample production forecast per day and hour. The LEAR member has no weather
    before 2025-12-15 (too little history then); that part is only used for training."""
    b = pd.read_parquet(out / "forecasts_spike_base.parquet")
    b["point"] = (b.lear_h1.fillna(b.lear_728d_cal_nb_ent_umm) + b.gbm_h1) / 2
    return b.pivot(index="delivery_day", columns="hour", values="point")


def battery_profit(fc: dict[str, pd.DataFrame], actual: pd.DataFrame, b: Battery) -> pd.DataFrame:
    """Daily profit at the actual 15-minute prices, EUR. The flat forecast plans whole hours."""
    def one(name, f, a):
        plan = np.repeat(optimise(f[::4], b), 4) / 4 if name == FLAT else optimise(f, b, dt=0.25)
        return settle(plan, a, b)["profit"]
    jobs = [(k, f, a) for k, x in fc.items() for f, a in zip(x.to_numpy(), actual.to_numpy())]
    p = Parallel(n_jobs=-1, batch_size=16)(delayed(one)(*j) for j in jobs)
    return pd.DataFrame(np.reshape(p, (len(fc), -1)).T, index=actual.index, columns=list(fc))


def plot(t: pd.DataFrame, actual: pd.DataFrame, fc: pd.DataFrame, hourly: pd.DataFrame,
         day: pd.Timestamp, chosen: str, path: Path) -> None:
    """Left: the day with the median profit gain (not a picked example). Right: battery capture."""
    blue, orange, ink, grey = "#257de0", "#f47230", "#191919", "#b8b8b8"
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    edge = np.arange(97) / 4
    for v, c, lw, label in [(actual.loc[day], ink, 1.4, "actual, 15 min"),
                            (np.repeat(hourly.loc[day].to_numpy(), 4), orange, 1.6, "hourly forecast"),
                            (fc.loc[day], blue, 1.8, "15-minute forecast")]:
        ax.stairs(v, edge, baseline=None, color=c, lw=lw, label=label)
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 3))
    ax.set_xlabel("Hour of the day")
    ax.set_ylabel("EUR/MWh")
    ax.set_title(f"SE3 on {day:%Y-%m-%d}, the day with the median gain", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8)
    b = 100 * t.capture.drop(PERFECT).sort_values()
    bx.barh(b.index, b, height=0.62, color=[blue if k == chosen else orange if k == FLAT else grey for k in b.index])
    for i, v in enumerate(b):
        bx.text(v + 1, i, f"{v:.1f} %", va="center", fontsize=8)
    bx.set_xlim(0, 100)
    bx.set_xlabel("Share of perfect-foresight profit on 15-minute prices, %")
    bx.set_title("Test half: battery, 1 MW / 2 MWh", fontsize=10, loc="left")
    for a in (ax, bx):
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main() -> None:
    data_dir, out = ROOT / "data", ROOT / "reports"
    m = load_matrix("SE3", data_dir)
    quarters = quarter_matrix(pd.read_parquet(data_dir / "prices_SE3_raw.parquet").iloc[:, 0])
    ramps = build_horizon_models(1, "SE3", data_dir)[1][-1].hourly_exog
    hourly = hourly_forecasts(out)
    end = PERIODS["validation" if "--validation" in sys.argv else "test"][1]
    days = pd.date_range(START, end)
    days = days[~clock_change(days)]
    x = shape_inputs(hourly, m, ramps, days)
    shapes = shape_of(quarters.loc[days].to_numpy().reshape(-1, 24, 4))

    summary, models = {}, [Flat(), *SIMPLE, RIDGE, BOOSTED]
    for period in ["validation"] if "--validation" in sys.argv else PERIODS:
        target = days[(days >= PERIODS[period][0]) & (days <= PERIODS[period][1])]
        actual = quarters.loc[target]
        shape_fc = forecast_shapes(models, x, shapes, days, target)
        shape_fc[BOTH] = (shape_fc[RIDGE.name] + shape_fc[BOOSTED.name]) / 2
        fc = {k: add_shape(hourly, s) for k, s in shape_fc.items()}
        true_shape = pd.DataFrame(shapes[days.get_indexer(target)].reshape(len(target), 96), target, actual.columns)
        loss = pd.DataFrame({k: (f - actual).abs().mean(axis=1) for k, f in fc.items()})
        shape_err = {k: (f - add_shape(hourly, true_shape)).abs().to_numpy().mean() for k, f in fc.items()}
        if period == "validation":
            chosen = loss[CANDIDATES].mean().idxmin()
        week = pd.DataFrame([quarters.loc[:d - pd.Timedelta(days=1)].iloc[-7:].mean() for d in target], target)
        plans = fc | {WEEK: week, PERFECT: actual}
        profit = battery_profit(plans, actual, Battery())
        loss[WEEK] = (week - actual).abs().mean(axis=1)
        t = pd.DataFrame({"MAE": loss.mean(), "shape_MAE": pd.Series(shape_err),
                          "p_vs_flat": {k: dm_daily(loss[k], loss[FLAT])[1] for k in loss if k != FLAT},
                          "profit_eur_year": profit.mean() * 365,
                          "capture": profit.sum() / profit[PERFECT].sum(),
                          "p_profit_vs_flat": {k: dm_daily(-profit[k], -profit[FLAT])[1]
                                               for k in profit if k != FLAT}}).loc[list(plans)]
        versus = pd.DataFrame({k: {"mae_p": dm_daily(loss[chosen], loss[k])[1],
                                   "profit_eur_year": (profit[chosen] - profit[k]).mean() * 365,
                                   "profit_p": dm_daily(-profit[chosen], -profit[k])[1]}
                               for k in [FLAT, *(m.name for m in SIMPLE), WEEK]}).T
        months = pd.DataFrame({k: loss[k].groupby(loss.index.to_period("M")).mean() for k in (FLAT, chosen)})
        months["profit_gain_eur"] = (profit[chosen] - profit[FLAT]).groupby(profit.index.to_period("M")).sum()
        print(f"\n== {period}: {len(target)} days ==\n{t.round(3).to_string()}")
        print(f"chosen on validation: {chosen}; compared with\n{versus.round(4).to_string()}")
        print(months.round(2).to_string(), flush=True)
        months.index = months.index.astype(str)
        summary[period] = {"days": len(target), "chosen": chosen,
                           "models": json.loads(t.round(4).to_json(orient="index")),
                           "chosen_vs": versus.round(4).to_dict("index"), "by_month": months.round(3).to_dict("index")}
        pd.concat(fc | {"actual": actual}, axis=1).stack([1, 2], future_stack=True) \
            .to_parquet(out / f"forecasts_quarters_{period}.parquet")
    if "test" in summary:
        (out / "summary_quarters.json").write_text(json.dumps(summary, indent=2))
        gain = profit[chosen] - profit[FLAT]
        plot(t, actual, fc[chosen], hourly, gain.sort_values().index[len(gain) // 2], chosen,
             out / "quarters.png")


if __name__ == "__main__":
    main()
