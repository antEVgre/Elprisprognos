"""Is a forecast of the FCR-D price worth anything to the battery?

Usage (after the runs listed in run_fcr_experiment.py):
    python scripts/run_fcr_forecast.py --validation   # validation year only
    python scripts/run_fcr_forecast.py                # both years, sensitivities, figure

Design, fixed before the test year was run
------------------------------------------
Battery, reserve rules, day-ahead forecasts and the strategy "both" are those of
run_fcr_experiment.py. Only the view of FCR-D prices changes, and two things are new:
  * the view is updated at 12:00 and 18:00 with what the closed auctions showed;
  * bids in the first auction may carry a price limit: the price expected for the same hour in
    the second auction. An hour that clears lower is kept for the later markets.

Compared on the validation year (2024-12-15 .. 2025-12-14), each without and with limits:
  * last day: yesterday's prices, never updated (the plan of run_fcr_experiment.py);
  * last day, then first auction: from 12:00 the second auction is expected to pay what the first
    did. Nothing is estimated;
  * ridge, LightGBM and their mean, as fitted and moved from a typical price to a mean price
    (``to_mean``).
An average of the ridge forecast and the simple rule was also tried there and was no better.

Outcome of the validation year, EUR per MW: last day 106.0 thousand, last day then first auction
113.8 (112.8 with limits), ridge moved to the mean with limits 114.2, the highest. A handful of
days decides that ranking: 60 % of the second auction's income downwards came from 130 hours
above 50 EUR.

Decision rules for the test year (DM test on daily profit, Newey-West, p < 0.05):
  1. The forecast pays: ridge moved to the mean, with limits, earns more than "last day".
  2. The model is needed: it also earns more than "last day, then first auction" without limits,
     the best rule that needs no model.
The forecast goes live only if both hold. Reported beside them, not deciding: the same
comparisons with FCR-D prices capped at 50 EUR, which show ordinary days without the spikes.

Caveats: yearly and quarterly FCR-D income of the test year was known from run_fcr_experiment.py,
as was the size of its spikes. No forecast had been run on it.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from elprisprognos.battery import Battery  # noqa: E402
from elprisprognos.data import load_matrix  # noqa: E402
from elprisprognos.fcr import AUCTIONS, MARKETS, expected_fcr, run  # noqa: E402
from elprisprognos.fcr_forecast import STAGES, load_market, to_mean, walk_forward  # noqa: E402
from run_battery_value import PERIODS, PROD, SEK_PER_EUR, dm, load_forecasts  # noqa: E402
from run_fcr_experiment import SIMPLE  # noqa: E402

BURN_IN = pd.Timedelta(days=136)        # forecasts before the first scored day, for ``to_mean``
SOC = 0.5                               # chosen in run_fcr_experiment.py
LAST, FIRST = "last day", "last day, then first auction"
LIMITS = " + limits"
NAMES = {"ridge": "ridge", "gbm": "LightGBM", "mean": "ridge + LightGBM"}
CHOSEN = "ridge, mean price" + LIMITS
KNOWN = "FCR-D prices known"
CAP = 50.0


def views(wf: dict, fcr: dict, days: pd.DatetimeIndex) -> dict[str, dict[str, dict]]:
    """{view: {stage: {market: day x hour expected prices}}}"""
    last = expected_fcr(fcr, days, 1, "mean")
    seen = {("late", p): fcr["early", p].loc[days] for p in ("up", "down")}
    out = {LAST: {s: last for s in STAGES}, FIRST: {"night": last, "noon": seen, "evening": seen}}
    for k, name in NAMES.items():
        out[name] = {s: {q: v.loc[days] for q, v in wf[k, s].items()} for s in STAGES}
        out[f"{name}, mean price"] = {s: {q: to_mean(v, fcr[q]).loc[days] for q, v in wf[k, s].items()}
                                      for s in STAGES}
    return out


def accuracy(view: dict, fcr: dict, days: pd.DatetimeIndex) -> pd.DataFrame:
    """MAE and bias of what each auction was expected to pay when it closed; capped at ``CAP``."""
    rows = {}
    for name, v in view.items():
        for k in MARKETS:
            f, a = v["night" if k[0] == "early" else "evening"][k].loc[days], fcr[k].loc[days]
            err = f.clip(upper=CAP) - a.clip(upper=CAP)
            rows[name, f"{k[0]} {k[1]}"] = {"mae": (f - a).abs().to_numpy().mean(),
                                            "mae_cap": err.abs().to_numpy().mean(), "bias_cap": err.to_numpy().mean()}
    return pd.DataFrame(rows).T


def trade(view: dict, night: pd.DataFrame, noon: pd.DataFrame, spot: pd.DataFrame, fcr: dict,
          names: list[str], b: Battery = Battery()) -> dict[str, pd.DataFrame]:
    """The combined strategy with each view in ``names``."""
    out = {}
    for n in names:
        v = view[n.removesuffix(LIMITS)]
        out[n] = run(night, noon, v["night"], spot, fcr, "both", SOC * b.energy / 2, b,
                     fcr_noon=v["noon"], fcr_evening=v["evening"], limits=n.endswith(LIMITS))
    return out


def table(runs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    years = len(runs[LAST]) / 365
    rows = {}
    for k, r in runs.items():
        diff = r.profit - runs[LAST].profit
        rows[k] = {**(r[["profit", "day_ahead", "fcr_early", "fcr_late"]].sum() / years).to_dict(),
                   "better_days": (diff > 0.01).mean(), "worse_days": (diff < -0.01).mean()}
        if KNOWN in runs:
            rows[k]["share_of_gap"] = diff.sum() / (runs[KNOWN].profit - runs[LAST].profit).sum()
    return pd.DataFrame(rows).T


def rules(runs: dict[str, pd.DataFrame]) -> list[dict]:
    p = pd.DataFrame({k: r.profit for k, r in runs.items()})
    return [dm(p, CHOSEN, LAST), dm(p, CHOSEN, FIRST), dm(p, FIRST, LAST)]


def plot(acc: pd.DataFrame, runs: dict, path: Path) -> None:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1, 1.2]})
    colors = {LAST: "#B8B8B8", FIRST: "#E08A2E", CHOSEN: "#1F5FA8"}
    labels = {LAST: "Yesterday's prices", FIRST: "Yesterday, then first auction", CHOSEN: "Forecast with price limits"}
    auctions = [f"{a} {p}" for a, p in MARKETS]
    for i, k in enumerate(colors):
        v = acc.loc[k.removesuffix(LIMITS)].loc[auctions, "mae_cap"]
        x = np.arange(4) + (i - 1) * 0.27
        ax.bar(x, v, width=0.25, color=colors[k], label=labels[k].replace(" with price limits", ""))
        for a, h in zip(x, v):
            ax.text(a, h + 0.05, f"{h:.1f}", ha="center", fontsize=7)
    ax.set_xticks(range(4), ["1st auction\nup", "1st auction\ndown", "2nd auction\nup", "2nd auction\ndown"])
    ax.set_ylim(0, acc.loc[[LAST, FIRST, CHOSEN.removesuffix(LIMITS)], "mae_cap"].max() * 1.3)
    ax.set_ylabel(f"Mean absolute error, EUR/MW,h (prices capped at {CAP:.0f})")
    ax.set_title("Test year: error in the FCR-D price", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    for k in (FIRST, CHOSEN):
        gain = (runs[k].profit - runs[LAST].profit).cumsum() * SEK_PER_EUR / 1000
        bx.plot(gain.index, gain, color=colors[k], lw=1.8, label=labels[k])
    bx.axhline(0, color="#888888", lw=0.8)
    bx.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
    bx.set_ylabel("kSEK per MW, cumulative")
    bx.set_title("Extra profit compared with planning on yesterday's FCR-D prices", fontsize=10, loc="left")
    bx.legend(frameon=False, fontsize=8, loc="upper left")
    for x in (ax, bx):
        x.spines[["top", "right"]].set_visible(False)
        x.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main() -> None:
    data_dir, out = ROOT / "data", ROOT / "reports"
    m, market = load_matrix("SE3", data_dir), load_market(data_dir)
    fcr = {(a, p): market[f"price_{a}_{p}"] for a in AUCTIONS for p in ("up", "down")}
    summary = {}
    for period in ["validation"] if "--validation" in sys.argv else PERIODS:
        days = pd.date_range(*PERIODS[period])
        spot, act = m.loc[days], {k: v.loc[days] for k, v in fcr.items()}
        known_m, known = m.loc[:days[-1]], {k: v.loc[:days[-1]] for k, v in market.items()}
        wf = walk_forward(known, known_m, pd.date_range(days[0] - BURN_IN, days[-1]))
        view = views(wf, {k: v.loc[:days[-1]] for k, v in fcr.items()}, days)
        acc = accuracy(view, fcr, days)
        fc = load_forecasts(period, m, out)
        night, noon = fc[SIMPLE], fc[PROD]
        view[KNOWN] = {s: act for s in STAGES}
        names = [n + x for n in view if n != KNOWN for x in ("", LIMITS)] + [KNOWN]
        runs = trade(view, night, noon, spot, act, names)
        t, tests = table(runs), rules(runs)
        capped = {k: v.clip(upper=CAP) for k, v in act.items()}
        few = [LAST, FIRST, CHOSEN]
        cap_runs = trade(view, night, noon, spot, capped, few)      # same views, spikes not paid
        cases = {"main case": runs, "prices paid up to 50 EUR": cap_runs}
        if period == "test":
            for name, b in {"1 h battery (1 MWh)": Battery(energy=1.0), "4 h battery (4 MWh)": Battery(energy=4.0)}.items():
                cases[name] = trade(view, night, noon, spot, act, few, b)
        sens = {k: {**{n: float(r[n].profit.sum()) for n in few}, "rules": rules(r)} for k, r in cases.items()}
        gain = (runs[CHOSEN].profit - runs[LAST].profit).sort_values()
        print(f"\n== {period} ==\n{acc.unstack().round(2).to_string()}\n{t.round(3).to_string()}")
        for k, v in sens.items():
            print(k, {n: round(v[n]) for n in few}, [(round(x["eur_per_year"]), round(x["p"], 4)) for x in v["rules"]])
        print("five best and worst days against last day:", gain.tail(5).round().to_dict(), gain.head(5).round().to_dict())
        by_q = pd.DataFrame({k: r.profit for k, r in runs.items() if k in few}).groupby(days.to_period("Q")).sum()
        print(by_q.round().T.to_string(), flush=True)
        summary[period] = {
            "strategies": t.round(4).to_dict("index"), "rules": tests, "sensitivity": sens,
            "accuracy": {f"{a} | {b}": r for (a, b), r in acc.round(3).to_dict("index").items()},
            "by_quarter": {str(k): v for k, v in by_q.round(1).to_dict("index").items()},
            "best_5_days": float(gain.tail(5).sum()), "worst_5_days": float(gain.head(5).sum())}
        if period == "test":
            plot(acc, runs, out / "fcr_forecast.png")
            (out / "summary_fcr_forecast.json").write_text(json.dumps(summary, indent=2))
            pd.DataFrame({k: r.profit for k, r in runs.items()}).to_parquet(out / "fcr_forecast_daily_profit.parquet")


if __name__ == "__main__":
    main()
