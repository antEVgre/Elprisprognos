"""End-to-end run: download -> daily matrix -> walk-forward backtest -> report.

Usage:
    python scripts/run_backtest.py [--refresh] [--area SE3]

Periods (fixed in advance, see docs/decisions.md):
    validation  2024-12-15 .. 2025-12-14   used to compare/choose models
    test        2025-12-15 .. 2026-12-14   held out, reported once
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elprisprognos.data import load_matrix, data_quality_report  # noqa: E402
from elprisprognos.evaluate import backtest, metrics, diebold_mariano  # noqa: E402
from elprisprognos.calendar_features import calendar_features  # noqa: E402
from elprisprognos.models import GBM, LEAR, Ensemble, default_models  # noqa: E402
from elprisprognos.entsoe_data import load_entsoe  # noqa: E402
from elprisprognos.outages import download_nuclear_umm, nuclear_outage_features  # noqa: E402
from elprisprognos.weather import load_weather  # noqa: E402

WEATHER_START = "2024-03-08"  # first day with all lead-2 variables
NEIGHBOURS = ["SE4", "NO2", "DK1", "DK2", "DE"]

PERIODS = {
    "validation": ("2024-12-15", "2025-12-14"),
    "test": ("2025-12-15", "2026-12-14"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", default="SE3")
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    m = load_matrix(args.area, ROOT / "data", refresh=args.refresh)
    dq = data_quality_report(m)
    print(json.dumps(dq, indent=2))

    calendar = calendar_features(m.index.append(pd.DatetimeIndex([m.index.max() + pd.Timedelta(days=1)])))
    # Neighbouring zones available from Energinet without a key. Only their D-1
    # prices are used by the models (they clear in the same auction as SE3).
    neighbours = {a: load_matrix(a, ROOT / "data", refresh=args.refresh) for a in NEIGHBOURS}
    # Weather forecasts (lead >= 48 h). Open-Meteo's archive of past runs starts
    # in March 2024, so weather models are only evaluated on the test period:
    # the validation year would leave too few training days.
    weather = load_weather(WEATHER_START, pd.Timestamp.now().strftime("%Y-%m-%d"),
                           ROOT / "data", refresh=args.refresh)
    all_models = default_models(calendar=calendar, neighbours=neighbours, weather=weather)

    # ENTSO-E fundamentals (needs ENTSOE_API_KEY): load forecast, nuclear, hydro,
    # and more neighbouring zones. Added on top of the best stage-2 inputs.
    if os.environ.get("ENTSOE_API_KEY"):
        ent = load_entsoe("2023-01-01", pd.Timestamp.now().strftime("%Y-%m-%d"),
                          ROOT / "data", refresh=args.refresh)
        daily_full = calendar.join(ent["daily"], how="left")
        hourly_full = {**weather, **ent["hourly"]}
        prices_full = {**neighbours, **ent["prices"]}
        lear = LEAR(728, daily_exog=daily_full, hourly_exog=hourly_full, price_exog=prices_full,
                    name="lear_full")
        gbm = GBM(728, daily_exog=daily_full, hourly_exog=hourly_full, price_exog=prices_full,
                  name="gbm_full_wx")
        lear.name = "lear_full_wx"
        # Same ENTSO-E inputs without weather: ENTSO-E history starts in 2023, early
        # enough to train before the validation year, so this one can be judged on
        # validation *before* looking at the test year.
        lear_ent = LEAR(728, daily_exog=daily_full, hourly_exog=ent["hourly"],
                        price_exog=prices_full, name="lear_728d_cal_nb_ent")
        all_models += [lear_ent, lear, gbm, Ensemble([lear, gbm], name="ens_full_wx")]

        # Nuclear outages (REMIT UMMs) as known at gate closure: the daily mean of
        # announced unavailable MW in SE3 and FI. Two variants, fixed before any
        # price results were seen:
        #   *_umm     replaces realised nuclear output from D-2 by the UMM signal
        #   *_umm_d2  keeps realised D-2 output and adds the UMM signal (UMMs
        #             catch starts/ends of outages, D-2 output catches the level:
        #             reactors run ~300 MW below nominal on average)
        # Judged first on the validation year (no-weather LEAR), then on test.
        umm_start = "2022-10-01"
        umm = download_nuclear_umm(umm_start, pd.Timestamp.now().strftime("%Y-%m-%d"),
                                   ROOT / "data", refresh=args.refresh)
        nuc_out = nuclear_outage_features(umm, daily_full.index[daily_full.index >= umm_start])
        daily_umm_d2 = daily_full.copy()
        for name, mat in nuc_out.items():
            daily_umm_d2[name] = mat.mean(axis=1).reindex(daily_full.index)  # NaN before umm_start
        daily_umm = daily_umm_d2.drop(columns=[c for c in daily_full if c.startswith("nuclear_d-2")])
        for tag, dex in [("umm", daily_umm), ("umm_d2", daily_umm_d2)]:
            lear_e = LEAR(728, daily_exog=dex, hourly_exog=ent["hourly"], price_exog=prices_full,
                          name=f"lear_728d_cal_nb_ent_{tag}")
            lear_w = LEAR(728, daily_exog=dex, hourly_exog=hourly_full, price_exog=prices_full,
                          name=f"lear_full_{tag}_wx")
            gbm_w = GBM(728, daily_exog=dex, hourly_exog=hourly_full, price_exog=prices_full,
                        name=f"gbm_full_{tag}_wx")
            all_models += [lear_e, lear_w, gbm_w, Ensemble([lear_w, gbm_w], name=f"ens_full_{tag}_wx")]
    else:
        print("ENTSOE_API_KEY not set: skipping ENTSO-E models")
    summary = {"data_quality": dq, "periods": PERIODS, "results": {}}
    for period, (start, end) in PERIODS.items():
        t0 = time.time()
        models = [mod for mod in all_models if period == "test" or "_wx" not in mod.name]
        fc = backtest(models, m, start, end)
        fc.to_parquet(out / f"forecasts_{period}.parquet")
        tbl = metrics(fc)
        best = tbl.index[0]
        dm = {name: diebold_mariano(fc, best, name) for name in tbl.index if name != best}
        print(f"\n== {period} {start}..{end} ({time.time() - t0:.0f}s) ==")
        print(tbl.round(3).to_string())
        print("DM test, best vs others (stat, p):", {k: (round(s, 2), round(p, 4)) for k, (s, p) in dm.items()})
        summary["results"][period] = {"metrics": tbl.round(4).reset_index().to_dict("records"),
                                      "dm_best_vs": dm}
        _plots(fc, tbl, period, out)

    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))


def _plots(fc, tbl, period, out):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    tbl["MAE"].sort_values().plot.barh(ax=ax, color="#4C72B0")
    ax.set_xlabel("MAE (EUR/MWh)")
    ax.set_title(f"SE3 day-ahead, {period} period")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(out / f"mae_{period}.png", dpi=120)
    plt.close(fig)

    # example fortnight: the one with the highest price variance
    daily = fc.groupby("delivery_day")["actual"].std()
    end_day = daily.rolling(14).mean().idxmax()
    sel = fc[(fc.delivery_day > end_day - pd.Timedelta(days=14))
             & (fc.delivery_day <= end_day)]
    t = sel.delivery_day + pd.to_timedelta(sel.hour, unit="h")
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(t, sel.actual, color="black", lw=1.4, label="actual")
    for name, c in [("naive_weekday", "#DD8452"), (tbl.index[0], "#4C72B0")]:
        ax.plot(t, sel[name], lw=1, color=c, label=name)
    ax.set_ylabel("EUR/MWh")
    ax.set_title(f"Most volatile 14 days in {period} period")
    ax.legend(frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out / f"example_{period}.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
