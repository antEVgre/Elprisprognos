"""Day-ahead trading, FCR-D or both? One battery that chooses hour by hour.

Usage:
    python scripts/run_spike_experiment.py            # first: forecasts for both years
    python scripts/run_horizons.py --horizons 2       # and the two-day-ahead forecast
    python scripts/run_fcr_experiment.py --validation # validation year only
    python scripts/run_fcr_experiment.py              # both years, sensitivities, figure

Design, fixed before the test year was run
------------------------------------------
Battery: the one in run_battery_value.py (1 MW / 2 MWh, 85 %, 10 EUR/MWh wear). FCR-D follows the
rules in ``elprisprognos.fcr``. Three strategies: day-ahead only, FCR-D only, and both,
decided at the three gate closures with what is known at each. Hourly prices.

Chosen on the validation year (2024-12-15 .. 2025-12-14), by profit:
  * how to expect FCR-D prices: the last day, or the mean or median of the last 7 or 28 days;
  * the state of charge at midnight, per strategy: 0, 0.5 or 1 MWh;
  * the price view at 00:30, before our day-ahead forecast exists: mean of the last 7 days or
    the forecast for two days ahead (only on the days that forecast covers, from 2025-06-16).
The simple rule for day-ahead prices is the mean of the last 7 days, the best one in
run_battery_value.py.

Outcome of the validation year: FCR-D expected at the last day's prices, 0.5 MWh at midnight for
"both" (0 for day-ahead only), the 7-day mean at 00:30. Profit per MW: day-ahead 38.8, FCR-D 92.3,
both 106.0 thousand EUR, so FCR-D only is the single strategy to beat.

Decision rules for the test year (DM test on daily profit, Newey-West, p < 0.05):
  1. Combining pays: "both" earns more than the better single strategy of the validation year.
  2. The forecast has value here too: "both" planned on our forecasts earns more than "both"
     planned on the simple rule.

Caveats that no rule removes: monthly average FCR-D prices for the whole period were seen when
the data were checked, before the rules were fixed. The test year has been used for many model
comparisons, and the validation year's forecast has no weather in LEAR (see
run_battery_value.py).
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

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from elprisprognos.battery import Battery  # noqa: E402
from elprisprognos.data import load_matrix  # noqa: E402
from elprisprognos.fcr import Reserve, expected_fcr, load_fcr, run  # noqa: E402
from run_battery_value import PERIODS, PROD, SEK_PER_EUR, dm, load_forecasts  # noqa: E402

SIMPLE = "mean of last 7 days"
VIEWS = {"last day": (1, "mean"), "7-day mean": (7, "mean"), "7-day median": (7, "median"),
         "28-day mean": (28, "mean"), "28-day median": (28, "median")}
SOC = (0.0, 0.5, 1.0)
H2_FROM = "2025-06-16"
DA, FCR, BOTH = "day-ahead only", "FCR-D only", "both"
KEY = {DA: "day-ahead", FCR: "fcr", BOTH: "both"}


def load_h2(out: Path) -> pd.DataFrame:
    """Forecast for D issued on the morning of D-2: the newest one that exists at 00:30 on D-1."""
    f = pd.read_parquet(out / "forecasts_h2.parquet")
    f["point"] = (f.lear_h2 + f.gbm_h2) / 2
    return f.pivot(index="delivery_day", columns="hour", values="point")


def choose(night: pd.DataFrame, h2: pd.DataFrame, noon: pd.DataFrame, fcr: dict, spot: pd.DataFrame) -> dict:
    """The three choices, on the validation year."""
    table = {}
    for view, (window, how) in VIEWS.items():
        e = expected_fcr(fcr, spot.index, window, how)
        for s in SOC:
            table[BOTH, view, s] = run(night, noon, e, spot, fcr, "both", s).profit.sum()
        table[FCR, view, 1.0] = run(night, noon, e, spot, fcr, "fcr", 1.0).profit.sum()
    for s in SOC:
        table[DA, "-", s] = run(night, noon, e, spot, fcr, "day-ahead", s).profit.sum()
    t = pd.Series(table).rename("eur").rename_axis(["strategy", "fcr_view", "soc0"])
    print(t.unstack("soc0").round(0).to_string())
    view, soc = t[BOTH].idxmax()
    late = spot.loc[H2_FROM:]
    e = expected_fcr(fcr, late.index, *VIEWS[view])
    by_night = {k: float(run(x, noon, e, late, fcr, "both", soc).profit.sum())
                for k, x in {SIMPLE: night, "two days ahead": h2}.items()}
    print("price view at 00:30, second half:", by_night)
    return {"fcr_view": view, "soc0": {DA: float(t[DA].idxmax()[1]), FCR: 1.0, BOTH: float(soc)},
            "night": max(by_night, key=by_night.get), "night_eur": by_night,
            "table": {" | ".join(map(str, k)): round(v) for k, v in t.items()}}


def day_switch(simple: pd.DataFrame, e: dict, spot: pd.DataFrame, fcr: dict, soc: float) -> pd.DataFrame:
    """Rule of thumb: all FCR-D or all day-ahead, whichever the simple price views favour that day."""
    expected = {k: run(simple, simple, e, simple.loc[spot.index], e, KEY[k], soc).profit for k in (DA, FCR)}
    actual = {k: run(simple, simple, e, spot, fcr, KEY[k], soc) for k in (DA, FCR)}
    return actual[FCR].where(expected[FCR] >= expected[DA], actual[DA])


def summarise(runs: dict[str, pd.DataFrame], perfect: str = "perfect foresight") -> pd.DataFrame:
    years = len(next(iter(runs.values()))) / 365
    rows = {}
    for k, r in runs.items():
        top = r.profit.nlargest(max(1, round(0.05 * len(r)))).sum() / r.profit.sum()
        rows[k] = {**(r[["profit", "day_ahead", "fcr_early", "fcr_late"]].sum() / years).to_dict(),
                   "share_of_perfect": r.profit.sum() / runs[perfect].profit.sum(),
                   "up_mw": r.up_mw.mean(), "down_mw": r.down_mw.mean(),
                   "sold_mwh_per_day": r.discharged.mean(), "top_5pct_days": top}
    return pd.DataFrame(rows).T


def evaluate(simple: pd.DataFrame, night: pd.DataFrame, noon: pd.DataFrame, fcr: dict, spot: pd.DataFrame,
             pick: dict, b: Battery = Battery(), r: Reserve = Reserve(), full: bool = True) -> dict:
    """Strategies and, with ``full``, the value of better information in the combination."""
    e = expected_fcr(fcr, spot.index, *VIEWS[pick["fcr_view"]])
    act = {k: v.loc[spot.index] for k, v in fcr.items()}
    soc = {k: v * b.energy / 2 for k, v in pick["soc0"].items()}       # chosen for 2 MWh
    go = lambda n, d, x, k: run(n, d, x, spot, act, KEY[k], soc[k], b, r)      # noqa: E731
    runs = {DA: go(night, noon, e, DA), FCR: go(night, noon, e, FCR), BOTH: go(night, noon, e, BOTH),
            "both, simple price rule": go(simple, simple, e, BOTH)}
    if full:
        runs["one market per day (rule)"] = day_switch(simple, e, spot, act, soc[BOTH])
        runs["both, day-ahead known"] = go(spot, spot, e, BOTH)
        runs["both, FCR-D known"] = go(night, noon, act, BOTH)
    runs["perfect foresight"] = go(spot, spot, act, BOTH)
    return runs


def plot(runs: dict, single: str, path: Path) -> None:
    parts = {"day_ahead": ("Day-ahead", "#1F5FA8"), "fcr_early": ("FCR-D, first auction", "#E08A2E"),
             "fcr_late": ("FCR-D, second auction", "#F3C48B")}
    t = summarise(runs) * SEK_PER_EUR / 1000
    order = ["perfect foresight", BOTH, "both, simple price rule", "one market per day (rule)", FCR, DA][::-1]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1.2, 1]})
    left = np.zeros(len(order))
    for c, (label, color) in parts.items():
        ax.barh(order, t.loc[order, c], left=left, color=color, height=0.62, label=label)
        left += t.loc[order, c].to_numpy()
    for i, x in enumerate(left):
        ax.text(x + 10, i, f"{x:.0f}", va="center", fontsize=8)
    ax.set_xlim(0, left.max() * 1.12)
    ax.set_xlabel("kSEK per MW and year, after wear")
    ax.set_title("Test year: where the money comes from", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    for k, color in {BOTH: "#333333", FCR: "#E08A2E", DA: "#1F5FA8"}.items():
        s = runs[k].profit.groupby(runs[k].index.to_period("M")).mean()
        s = s[s.index > s.index[0]]             # the first month has only 17 days
        x = np.arange(len(s))
        bx.plot(x, s * SEK_PER_EUR / 1000, color=color, lw=1.8, marker="o", ms=3, label=k)
    bx.set_xticks(x, [p.strftime("%b") for p in s.index])
    bx.set_ylim(0)
    bx.set_ylabel("kSEK per MW and day")
    bx.set_title("Average daily profit per month, 2026 (December: 14 days)", fontsize=10, loc="left")
    bx.legend(frameon=False, fontsize=8)
    for x in (ax, bx):
        x.spines[["top", "right"]].set_visible(False)
        x.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main() -> None:
    data_dir, out = ROOT / "data", ROOT / "reports"
    m, fcr, h2 = load_matrix("SE3", data_dir), load_fcr(data_dir), load_h2(out)
    summary = {"battery": vars(Battery()), "reserve": vars(Reserve()), "sek_per_eur": SEK_PER_EUR}
    for period in ["validation"] if "--validation" in sys.argv else PERIODS:
        spot = m.loc[pd.date_range(*PERIODS[period])]
        fc = load_forecasts(period, m, out)
        simple, noon = fc[SIMPLE], fc[PROD]
        print(f"\n== {period} ==")
        if period == "validation":                      # every choice is made here
            pick = choose(simple, h2, noon, fcr, spot)
            summary["choices"] = pick
        night = h2.reindex(spot.index).where(spot.index.to_series() >= H2_FROM).fillna(simple) \
            if pick["night"] == "two days ahead" else simple
        runs = evaluate(simple, night, noon, fcr, spot, pick)
        t, profit = summarise(runs), pd.DataFrame({k: r.profit for k, r in runs.items()})
        if period == "validation":
            single = t.loc[[DA, FCR], "profit"].idxmax()
        tests = [dm(profit, BOTH, single), dm(profit, BOTH, "both, simple price rule"),
                 dm(profit, BOTH, "one market per day (rule)")]
        print({k: v for k, v in pick.items() if k != "table"}, "\n", t.round(3).to_string())
        print(pd.DataFrame(tests).round(4).to_string(index=False), flush=True)
        summary[period] = {"single": single, "rules": tests[:2], "other": tests[2:],
                           "strategies": t.round(4).to_dict("index")}
    if period == "test":
        cap = {k: v.clip(upper=50) for k, v in fcr.items()}
        no_late = {k: v * (k[0] == "early") for k, v in fcr.items()}
        cases = {"1 h battery (1 MWh)": dict(b=Battery(energy=1.0)), "4 h battery (4 MWh)": dict(b=Battery(energy=4.0)),
                 "FCR-D costs 0.50 EUR/MW,h": dict(r=Reserve(cost=0.5)),
                 "trades never free room for FCR-D": dict(r=Reserve(netting=False)),
                 "FCR-D prices capped at 50 EUR": dict(fcr=cap), "first FCR auction only": dict(fcr=no_late),
                 "FCR-D prices halved": dict(fcr={k: v / 2 for k, v in fcr.items()})}
        rows = {}
        for name, c in cases.items():
            x = evaluate(simple, night, noon, c.pop("fcr", fcr), spot, pick, full=False, **c)
            p = pd.DataFrame({k: r.profit for k, r in x.items()})
            r1, r2 = dm(p, BOTH, p[[DA, FCR]].sum().idxmax()), dm(p, BOTH, "both, simple price rule")
            rows[name] = {**p[[DA, FCR, BOTH]].sum().to_dict(), "gain_combining": r1["eur_per_year"], "p1": r1["p"],
                          "gain_forecast": r2["eur_per_year"], "p2": r2["p"]}
        sens = pd.DataFrame(rows).T
        print(f"\n== test, sensitivities ==\n{sens.round(3).to_string()}")
        by_q = profit.groupby(profit.index.to_period("Q")).sum()
        print(f"\n== test, EUR per quarter ==\n{by_q.round(0).T.to_string()}")
        summary["sensitivity"] = sens.round(4).to_dict("index")
        summary["by_quarter"] = {str(k): v for k, v in by_q.round(1).to_dict("index").items()}
        plot(runs, single, out / "battery_fcr.png")
        (out / "summary_fcr.json").write_text(json.dumps(summary, indent=2))
        profit.to_parquet(out / "fcr_daily_profit.parquet")


if __name__ == "__main__":
    main()
