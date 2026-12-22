"""What is the SE3 forecast worth in money? A battery that trades day-ahead on it.

Usage:
    python scripts/run_spike_experiment.py               # first: forecasts for both years
    python scripts/run_battery_value.py --validation     # validation year only
    python scripts/run_battery_value.py                  # both years, sensitivities, figure

Design, fixed before the test year was run
------------------------------------------
Battery: 1 MW / 2 MWh, 85 % round trip, 10 EUR per MWh discharged for wear, empty at midnight.
Every forecast plans the day before gate closure and is settled at the actual prices
(``elprisprognos.battery``). Score: profit after wear, as a share of perfect foresight.

Simple alternatives: the prices of D-1, of D-7, the weekday rule, and the mean of the last 7
days. The best of them *on the validation year* is the benchmark on the test year.

A battery wants the expected price, the production forecast is closer to the median. Two
candidates add the upside: ``production + spike risk`` (moved towards the typical spike price
in proportion to the spike probability) and ``production, expected price`` (averaged over its
own past errors). The one with the higher profit on the validation year is tested.

Outcome of the validation year (2024-12-15 .. 2025-12-14): benchmark = mean of the last 7
days (76.9 % of perfect foresight), candidate = production + spike risk (84.8 %, against
84.5 % for production).

Decision rules for the test year (DM test on daily profit, Newey-West, p < 0.05):
  1. The forecast has value: production earns more than the benchmark.
  2. The battery should plan on the chosen candidate instead of production: it earns more.

Caveats that no rule removes: the test year has been used for many model comparisons, and
the validation year's base forecast is the no-weather LEAR + LightGBM, as in the spike
experiment, because the weather archive is too short for the live LEAR.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elprisprognos.battery import (Battery, capture_interval, mean_from_errors, optimise,  # noqa: E402
                                   rank_correlation, settle, trade)
from elprisprognos.data import TZ, load_matrix  # noqa: E402
from elprisprognos.models import MeanLastWeek, NaiveDayBefore, NaiveWeekBefore, NaiveWeekday  # noqa: E402
from elprisprognos.spikes import dm_daily  # noqa: E402

PERIODS = {"validation": ("2024-12-15", "2025-12-14"), "test": ("2025-12-15", "2026-12-14")}
SEK_PER_EUR = 11.0      # Nord Pool's rate averaged about 11.0 in both years; presentation only
SIMPLE = {"yesterday (D-1)": NaiveDayBefore(), "last week (D-7)": NaiveWeekBefore(),
          "weekday rule": NaiveWeekday(), "mean of last 7 days": MeanLastWeek()}
PROD, SPIKE, MEAN = "production", "production + spike risk", "production, expected price"
PERFECT = "perfect foresight"
SENSITIVITY = {
    "1 h battery (1 MWh)": Battery(energy=1.0), "4 h battery (4 MWh)": Battery(energy=4.0),
    "round trip 90 %": Battery(efficiency=0.90), "round trip 80 %": Battery(efficiency=0.80),
    "no wear cost": Battery(wear=0.0), "wear 30 EUR/MWh": Battery(wear=30.0),
}


def load_forecasts(period: str, m: pd.DataFrame, out: Path) -> dict[str, pd.DataFrame]:
    """Day x hour forecasts for one year, all known before gate closure."""
    days = pd.date_range(*PERIODS[period])
    r = pd.read_parquet(out / f"forecasts_spikes_{period}.parquet")
    base = pd.read_parquet(out / "forecasts_spike_base.parquet")
    wide = lambda c: base.pivot(index="delivery_day", columns="hour", values=c)  # noqa: E731
    nowx = wide("lear_728d_cal_nb_ent_umm")
    lear = nowx if period == "validation" else wide("lear_h1").fillna(nowx)
    gbm = wide("gbm_h1")
    point = ((lear + gbm) / 2).loc[:days[-1]]
    assert np.allclose(point.loc[days].to_numpy().ravel(), r.point)     # same production forecast

    fc = {name: pd.DataFrame([x.predict(m.loc[:d - pd.Timedelta(days=1)], d) for d in days],
                             index=days, columns=range(24)) for name, x in SIMPLE.items()}
    return fc | {"LEAR alone": lear.loc[days], "LightGBM alone": gbm.loc[days], PROD: point.loc[days],
                 SPIKE: r.point_spike.unstack(), MEAN: mean_from_errors(point, m, days)}


def evaluate(fc: dict, actual: pd.DataFrame, b: Battery = Battery()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(summary per forecast, daily profit per forecast)."""
    runs = {k: trade(f, actual, b) for k, f in (fc | {PERFECT: actual}).items()}
    profit = pd.DataFrame({k: r.profit for k, r in runs.items()})
    years, rows = len(actual) / 365, {}
    for k, r in runs.items():
        f = fc.get(k, actual)
        lo, hi = capture_interval(profit[k], profit[PERFECT])
        rows[k] = {"profit_eur": r.profit.sum() / years, "capture": r.profit.sum() / profit[PERFECT].sum(),
                   "capture_lo": lo, "capture_hi": hi, "MAE": (f - actual).abs().to_numpy().mean(),
                   "rank_corr": rank_correlation(f, actual),
                   "cycles_per_day": r.discharged.mean() / (b.energy * np.sqrt(b.efficiency)),
                   "loss_days": int((r.profit < -1e-6).sum())}
    return pd.DataFrame(rows).T, profit


def dm(profit: pd.DataFrame, a: str, b: str) -> dict:
    """Difference in yearly profit, a minus b, and the DM p-value (a loss is minus a profit)."""
    return {"a": a, "b": b, "eur_per_year": float((profit[a] - profit[b]).mean() * 365),
            "p": dm_daily(-profit[a], -profit[b])[1]}


def quarter_hour_value(m: pd.DataFrame, days: pd.DatetimeIndex, data_dir: Path, b: Battery) -> dict:
    """Perfect foresight on 15-minute prices against perfect foresight on their hourly means."""
    raw = pd.read_parquet(data_dir / "prices_SE3_raw.parquet").iloc[:, 0].tz_convert(TZ)
    by_day = {d: g.to_numpy() for d, g in raw.groupby(raw.index.tz_localize(None).normalize())}
    days = [d for d in days if len(by_day.get(d, [])) == 96]        # skips the two DST days
    one = lambda p: settle(optimise(p, b, dt=0.25), p, b)["profit"]     # noqa: E731
    quarter = float(sum(Parallel(n_jobs=-1)(delayed(one)(by_day[d]) for d in days)))
    hourly = trade(m.loc[days], m.loc[days], b).profit.sum()
    return {"days": len(days), "quarter_eur": quarter, "hourly_eur": float(hourly),
            "gain": quarter / float(hourly) - 1}


def plot(tables: dict, profit: pd.DataFrame, bench: str, path: Path) -> None:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})
    t = tables["test"].drop(PERFECT).sort_values("capture")
    colors = ["#B8B8B8" if k in SIMPLE else "#1F5FA8" for k in t.index]
    ax.barh(t.index, 100 * t.capture, color=colors, height=0.65)
    ax.errorbar(100 * t.capture, range(len(t)), fmt="none", ecolor="#333333", lw=1, capsize=2,
                xerr=[100 * (t.capture - t.capture_lo), 100 * (t.capture_hi - t.capture)])
    for i, r in enumerate(t.itertuples()):
        ax.text(2, i, f"{100 * r.capture:.0f} %", va="center", fontsize=8,
                color="black" if t.index[i] in SIMPLE else "white")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of perfect-foresight profit, % (95 % interval)")
    ax.set_title("Test year: how much each forecast captures", fontsize=10, loc="left")
    cum = profit[[PERFECT, PROD, bench]].cumsum() * SEK_PER_EUR / 1000
    for c, color, dy in zip(cum, ["#333333", "#1F5FA8", "#8C8C8C"], [0, 5, -9]):
        bx.plot(cum.index, cum[c], color=color, lw=1.6)
        bx.annotate(f"{c}\n{cum[c].iloc[-1]:.0f} kSEK", (cum.index[-1], cum[c].iloc[-1]), xytext=(5, dy),
                    textcoords="offset points", va="center", color=color, fontsize=8)
    bx.set_xlim(cum.index[0], cum.index[-1] + pd.Timedelta(days=95))
    bx.set_xticks(pd.date_range("2026-01-01", cum.index[-1], freq="2MS"))
    bx.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %Y"))
    bx.set_ylabel("kSEK, cumulative")
    bx.set_title("Profit after wear, 1 MW / 2 MWh in SE3", fontsize=10, loc="left")
    for x in (ax, bx):
        x.spines[["top", "right"]].set_visible(False)
        x.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main() -> None:
    data_dir, out = ROOT / "data", ROOT / "reports"
    m = load_matrix("SE3", data_dir)
    tables, daily, summary = {}, {}, {"battery": vars(Battery()), "sek_per_eur": SEK_PER_EUR}
    for period in ["validation"] if "--validation" in sys.argv else PERIODS:
        days = pd.date_range(*PERIODS[period])
        fc = load_forecasts(period, m, out)
        tables[period], daily[period] = evaluate(fc, m.loc[days])
        t, profit = tables[period], daily[period]
        if period == "validation":                      # both choices are made here
            bench = t.loc[list(SIMPLE), "profit_eur"].idxmax()
            candidate = t.loc[[SPIKE, MEAN], "profit_eur"].idxmax()
        tests = [dm(profit, PROD, bench), dm(profit, candidate, PROD)]
        print(f"\n== {period} ==\n{t.round(3).to_string()}\nbenchmark: {bench}; candidate: {candidate}")
        print(pd.DataFrame(tests).round(4).to_string(index=False), flush=True)
        summary[period] = {"benchmark": bench, "candidate": candidate, "rules": tests,
                           "forecasts": t.round(4).to_dict("index")}
    if "test" in tables:
        rows = {}
        for name, b in SENSITIVITY.items():
            t, p = evaluate({k: fc[k] for k in (bench, PROD, candidate)}, m.loc[days], b)
            rows[name] = {"perfect_eur": t.profit_eur[PERFECT], "production_eur": t.profit_eur[PROD],
                          "production": t.capture[PROD], "benchmark": t.capture[bench],
                          "candidate": t.capture[candidate], "p_rule1": dm(p, PROD, bench)["p"],
                          "p_rule2": dm(p, candidate, PROD)["p"], "cycles_per_day": t.cycles_per_day[PROD]}
        sens = pd.DataFrame(rows).T
        print(f"\n== test, other batteries ==\n{sens.round(3).to_string()}")
        summary["sensitivity"] = sens.round(4).to_dict("index")
        summary["quarter_hour"] = quarter_hour_value(m, days, data_dir, Battery())
        print("15-minute prices, perfect foresight:", summary["quarter_hour"])
        by_q = profit.groupby(profit.index.to_period("Q"))[[PERFECT, PROD, bench, candidate]].sum()
        print(f"\n== test, EUR per quarter ==\n{by_q.round(0).to_string()}")
        summary["by_quarter"] = {str(k): v for k, v in by_q.round(1).to_dict("index").items()}
        plot(tables, profit, bench, out / "battery_value.png")
        (out / "summary_battery.json").write_text(json.dumps(summary, indent=2))
        pd.concat(daily, names=["period"]).to_parquet(out / "battery_daily_profit.parquet")


if __name__ == "__main__":
    main()
