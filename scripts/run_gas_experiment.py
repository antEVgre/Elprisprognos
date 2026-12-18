"""Does the TTF gas price improve the SE3 forecast? A pre-registered comparison.

Usage:
    python scripts/run_gas_experiment.py [--refresh-gas]

Design (fixed before any result was seen):
  * Gas features: TTF front-month close on or before D-2 (level) and its
    5-trading-day log change, see ``elprisprognos.gas``.
  * Each gas model is the existing model plus these two daily columns, nothing
    else changed, and compared with its own baseline by a Diebold-Mariano test.
  * Validation year first, with the models that can be trained before it
    (no weather): if gas helps there, the test-year result is a confirmation.
  * Test year: the production ensemble (LEAR + LightGBM, UMM variant), plus
    the no-weather models.
  * Two "ablation" pairs without neighbour prices show how much of the gas
    signal is already carried by the D-1 prices of DE, DK and the rest.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elprisprognos.calendar_features import calendar_features  # noqa: E402
from elprisprognos.data import load_matrix  # noqa: E402
from elprisprognos.entsoe_data import load_entsoe  # noqa: E402
from elprisprognos.evaluate import backtest, diebold_mariano, metrics  # noqa: E402
from elprisprognos.gas import gas_features, load_ttf  # noqa: E402
from elprisprognos.models import GBM, LEAR, Ensemble, NaiveWeekday  # noqa: E402
from elprisprognos.outages import download_nuclear_umm, nuclear_outage_features  # noqa: E402
from elprisprognos.pipeline import NEIGHBOURS, WEATHER_START  # noqa: E402
from elprisprognos.weather import load_weather  # noqa: E402

PERIODS = {"validation": ("2024-12-15", "2025-12-14"), "test": ("2025-12-15", "2026-12-14")}
END = "2026-12-16"


def build(data_dir: Path, refresh_gas: bool):
    m = load_matrix("SE3", data_dir)
    days = m.index.append(pd.DatetimeIndex([m.index.max() + pd.Timedelta(days=1)]))
    cal = calendar_features(days)
    nb = {a: load_matrix(a, data_dir) for a in NEIGHBOURS}
    wx = load_weather(WEATHER_START, END, data_dir)
    ent = load_entsoe("2023-01-01", END, data_dir)
    umm = download_nuclear_umm("2022-10-01", END, data_dir)
    gas = gas_features(load_ttf(data_dir, refresh=refresh_gas), days)

    daily = cal.join(ent["daily"], how="left")
    for name, mat in nuclear_outage_features(umm, daily.index[daily.index >= "2022-10-01"]).items():
        daily[name] = mat.mean(axis=1).reindex(daily.index)
    daily_umm = daily.drop(columns=[c for c in daily if c.startswith("nuclear_d-2")])
    hourly_full = {**wx, **ent["hourly"]}
    prices_full = {**nb, **ent["prices"]}

    def pair(cls, base_name, **kw):
        dex = kw.pop("daily_exog")
        return (cls(728, daily_exog=dex, name=base_name, **kw),
                cls(728, daily_exog=dex.join(gas), name=base_name + "_gas", **kw))

    models = {"both": [NaiveWeekday()], "test": []}
    # no neighbour prices: does gas add anything when DE etc. are absent?
    models["both"] += pair(LEAR, "lear_cal", daily_exog=cal)
    # neighbour prices, no fundamentals
    models["both"] += pair(LEAR, "lear_cal_nb", daily_exog=cal, price_exog=nb)
    # best no-weather model (judged on validation)
    models["both"] += pair(LEAR, "lear_cal_nb_ent_umm", daily_exog=daily_umm,
                           hourly_exog=ent["hourly"], price_exog=prices_full)
    # production ensemble (test only: weather archive starts March 2024)
    lw, lw_g = pair(LEAR, "lear_full_umm_wx", daily_exog=daily_umm, hourly_exog=hourly_full,
                    price_exog=prices_full)
    gw, gw_g = pair(GBM, "gbm_full_umm_wx", daily_exog=daily_umm, hourly_exog=hourly_full,
                    price_exog=prices_full)
    models["test"] += [lw, lw_g, gw, gw_g, Ensemble([lw, gw], "ens_full_umm_wx"),
                       Ensemble([lw_g, gw_g], "ens_full_umm_wx_gas")]
    return m, models


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh-gas", action="store_true")
    args = ap.parse_args()
    out = ROOT / "reports"
    m, models = build(ROOT / "data", args.refresh_gas)

    summary = {}
    for period, (start, end) in PERIODS.items():
        t0 = time.time()
        mods = models["both"] + (models["test"] if period == "test" else [])
        fc = backtest(mods, m, start, end)
        fc.to_parquet(out / f"forecasts_gas_{period}.parquet")
        tbl = metrics(fc)
        pairs = [c for c in tbl.index if c.endswith("_gas")]
        dm = {c: diebold_mariano(fc, c, c[:-4]) for c in pairs}
        print(f"\n== {period} {start}..{end} ({time.time() - t0:.0f}s) ==")
        print(tbl.round(3).to_string())
        for c, (s, p) in dm.items():
            print(f"{c:28s} MAE {tbl.loc[c, 'MAE']:.2f} vs {tbl.loc[c[:-4], 'MAE']:.2f}"
                  f"  DM stat {s:+.2f}  p {p:.3f}")
        summary[period] = {"metrics": tbl.round(4).reset_index().to_dict("records"),
                           "dm_gas_vs_base": dm}
    (out / "summary_gas.json").write_text(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
