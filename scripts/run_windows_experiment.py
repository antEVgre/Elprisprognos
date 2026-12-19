"""Does averaging LEAR over several calibration windows improve the SE3 forecast?

Usage:
    python scripts/run_windows_experiment.py            # validation check, then test
    python scripts/run_windows_experiment.py --only test

Background: a LEAR fitted on a short window (weeks) adapts quickly to a new price
level but is noisy; one fitted on a long window (years) is stable but slow to
follow a level shift. Averaging forecasts from models fitted on different windows
is one of the cheapest robust gains reported in the EPF literature (Marcjasz,
Serafin & Weron 2018; Hubicka, Marcjasz & Weron 2019; Lago et al. 2021 average
LEAR over 56, 84, 1092 and 1456 days).

Design (fixed before any price result was seen):
  * Windows W = {56, 84, 364, 728} days, two short and two long, equal weights.
    The live LEAR uses 728 days. Longer windows (e.g. 3 years) are not possible
    with the live inputs: the wind/solar and weather archive starts in spring 2024,
    so at the start of the test year even the 728-day window only has ~600 days.
  * Short windows have fewer training days than features (472 in the live LEAR),
    so the AIC noise variance falls back to var(y) (see ``LEAR.predict``).
  * Validation year (not used for this question before): LEAR with price lags,
    calendar and neighbour D-1 prices, whose data go back to 2016, so every
    window is genuinely the length it says. This tests the mechanism on data
    that the test-year experiments have not touched.
  * Test year: the live day-ahead inputs (``build_horizon_models(1)``). Baseline
    LEAR and LightGBM are re-run in the same job on the same data snapshot, so
    the comparison is like for like.
  * Primary comparison: ``ens_lear_win_gbm`` = mean(LEAR window average, LightGBM)
    against the live ensemble = mean(LEAR 728, LightGBM).
  * Decision rule: goes live only if the primary comparison gives DM p < 0.05 on
    the test year. The test year has been used for many earlier comparisons, so a
    pass is weaker evidence than it looks; the live scores are the real check.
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
from elprisprognos.evaluate import backtest, diebold_mariano, metrics  # noqa: E402
from elprisprognos.models import LEAR, NaiveDayBefore, NaiveWeekday  # noqa: E402
from elprisprognos.pipeline import NEIGHBOURS, build_horizon_models  # noqa: E402

WINDOWS = (56, 84, 364, 728)
PERIODS = {"validation": ("2024-12-15", "2025-12-14"), "test": ("2025-12-15", "2026-12-14")}


def lear_family(prefix: str, **inputs) -> list:
    """One LEAR per window. Their equal-weight average is added after the backtest
    (see ``ENSEMBLES``): identical to ``models.Ensemble``, without refitting."""
    return [LEAR(w, name=f"{prefix}_{w}d", **inputs) for w in WINDOWS]


ENSEMBLES = {
    "validation": {"lear_cal_nb_win": [f"lear_cal_nb_{w}d" for w in WINDOWS]},
    "test": {"lear_live_win": [f"lear_live_{w}d" for w in WINDOWS],
             "ens_live": ["lear_live_728d", "gbm_live"],                 # current live model
             "ens_lear_win_gbm": ["lear_live_win", "gbm_live"]},
}


def validation_models(data_dir: Path) -> tuple[pd.DataFrame, list]:
    m = load_matrix("SE3", data_dir)
    days = m.index.append(pd.DatetimeIndex([m.index.max() + pd.Timedelta(days=1)]))
    cal = calendar_features(days)
    nb = {a: load_matrix(a, data_dir) for a in NEIGHBOURS}
    return m, [NaiveWeekday(), NaiveDayBefore(),
               *lear_family("lear_cal_nb", daily_exog=cal, price_exog=nb)]


def test_models(data_dir: Path) -> tuple[pd.DataFrame, list]:
    m, models = build_horizon_models(1, "SE3", data_dir)
    lear = next(x for x in models if x.name == "lear_h1")
    gbm = next(x for x in models if x.name == "gbm_h1")
    gbm.name = "gbm_live"
    fam = lear_family("lear_live", daily_exog=lear.daily_exog, hourly_exog=lear.hourly_exog,
                      price_exog=lear.price_exog)
    return m, [NaiveWeekday(), NaiveDayBefore(), gbm, *fam]


def comparisons(period: str) -> list[tuple[str, str]]:
    if period == "validation":
        return [("lear_cal_nb_win", "lear_cal_nb_728d"),
                *[(f"lear_cal_nb_{w}d", "lear_cal_nb_728d") for w in WINDOWS[:-1]],
                ("lear_cal_nb_win", "naive_weekday")]
    return [("ens_lear_win_gbm", "ens_live"),          # primary, decides go-live
            ("lear_live_win", "lear_live_728d"),
            *[(f"lear_live_{w}d", "lear_live_728d") for w in WINDOWS[:-1]],
            ("ens_lear_win_gbm", "naive_weekday")]


def by_quarter(fc: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    q = fc.delivery_day.dt.to_period("Q").astype(str)
    return fc.groupby(q).apply(lambda d: pd.Series(
        {"price": d.actual.mean(),
         **{f"MAE {c}": (d[c] - d.actual).abs().mean() for c in cols},
         **{f"bias {c}": (d[c] - d.actual).mean() for c in cols}}))


def run(period: str, data_dir: Path, out: Path) -> dict:
    m, models = (validation_models if period == "validation" else test_models)(data_dir)
    t0 = time.time()
    fc = backtest(models, m, *PERIODS[period])
    for name, members in ENSEMBLES[period].items():   # in order: later ones may use earlier
        fc[name] = fc[members].mean(axis=1)
    fc.to_parquet(out / f"forecasts_windows_{period}.parquet")
    tbl = metrics(fc)
    print(f"\n== {period} {PERIODS[period]} ({time.time() - t0:.0f}s) ==\n", tbl.round(3).to_string())
    dm = {}
    for a, b in comparisons(period):
        s, p = diebold_mariano(fc, a, b)
        dm[f"{a} vs {b}"] = {"MAE": tbl.loc[a, "MAE"], "MAE_ref": tbl.loc[b, "MAE"],
                             "bias": tbl.loc[a, "bias"], "bias_ref": tbl.loc[b, "bias"],
                             "dm_stat": s, "p": p}
        print(f"{a:22s} {tbl.loc[a, 'MAE']:6.2f} vs {b:18s} {tbl.loc[b, 'MAE']:6.2f}"
              f"  DM {s:+.2f}  p {p:.3f}")
    cols = ([f"lear_cal_nb_{w}d" for w in WINDOWS] + ["lear_cal_nb_win"] if period == "validation"
            else ["lear_live_728d", "lear_live_win", "ens_live", "ens_lear_win_gbm"])
    bq = by_quarter(fc, cols)
    print("\nBy quarter:\n", bq.round(2).T.to_string())
    return {"period": PERIODS[period], "windows": WINDOWS,
            "metrics": tbl.round(4).reset_index().to_dict("records"), "dm": dm,
            "by_quarter": bq.round(3).reset_index().to_dict("records")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(PERIODS))
    args = ap.parse_args()
    data_dir, out = ROOT / "data", ROOT / "reports"
    summary = {}
    for period in ([args.only] if args.only else list(PERIODS)):
        summary[period] = run(period, data_dir, out)
    path = out / "summary_windows.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**old, **summary}, indent=2, default=str))


if __name__ == "__main__":
    main()
