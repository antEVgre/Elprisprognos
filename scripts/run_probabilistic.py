"""Quantile forecasts (uncertainty intervals) on top of the point forecasts.

Usage:
    python scripts/run_backtest.py        # first: point forecasts for both periods
    python scripts/run_probabilistic.py

Every method calibrates on the model's own out-of-sample errors over the last
182 days before the delivery day. Those errors need point forecasts *before*
each evaluation period, so this script first back-tests the required models
over a 182-day burn-in (cached in reports/forecasts_burnin_*.parquet).

Protocol (fixed before running):
  * validation year: methods compared on the no-weather LEAR (the best model
    that can be trained before the validation year); the method with the
    lowest pinball loss is the pre-registered choice;
  * test year: all methods on the ensemble (LEAR + LightGBM), reported once.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elprisprognos.evaluate import backtest  # noqa: E402
from elprisprognos.pipeline import build_models  # noqa: E402
from elprisprognos.probabilistic import (dm_pinball, interval_metrics,  # noqa: E402
                                         quantile_forecasts)

WINDOW = 182
PERIODS = {"validation": ("2024-12-15", "2025-12-14"), "test": ("2025-12-15", "2026-12-14")}
LEAR = "lear_728d_cal_nb_ent_umm"
LEAR_WX, GBM_WX, ENS = "lear_full_umm_wx", "gbm_full_umm_wx", "ens_full_umm_wx"


def burn_in(models, m, period, names, out):
    path = out / f"forecasts_burnin_{period}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    start = pd.Timestamp(PERIODS[period][0])
    sel = [mod for mod in models if mod.name in names]
    fc = backtest(sel, m, str((start - pd.Timedelta(days=WINDOW)).date()),
                  str((start - pd.Timedelta(days=1)).date()))
    fc.to_parquet(path)
    return fc


def main() -> None:
    out = ROOT / "reports"
    m, models = build_models("SE3", ROOT / "data")
    val = pd.read_parquet(out / "forecasts_validation.parquet")
    test = pd.read_parquet(out / "forecasts_test.parquet")

    # --- assemble point forecasts incl. burn-in --------------------------------
    b_val = burn_in(models, m, "validation", {"naive_weekday", LEAR}, out)
    fc_val = pd.concat([b_val, val[b_val.columns]], ignore_index=True)

    b_test = burn_in(models, m, "test", {LEAR_WX, GBM_WX}, out)
    b_test[ENS] = (b_test[LEAR_WX] + b_test[GBM_WX]) / 2      # = Ensemble([lear, gbm])
    prev = val[val.delivery_day.isin(b_test.delivery_day)][["delivery_day", "hour", "naive_weekday"]]
    b_test = b_test.merge(prev, on=["delivery_day", "hour"])
    cols = ["delivery_day", "hour", "actual", "naive_weekday", LEAR_WX, GBM_WX, ENS]
    fc_test = pd.concat([b_test[cols], test[cols]], ignore_index=True)

    specs = {
        "validation": (fc_val, {
            "naive_empirical": ("empirical", ["naive_weekday"]),
            "lear_empirical": ("empirical", [LEAR]),
            "lear_empirical_asinh": ("empirical_asinh", [LEAR]),
            "lear_qra": ("qra", [LEAR]),
        }),
        "test": (fc_test, {
            "naive_empirical": ("empirical", ["naive_weekday"]),
            "ens_empirical": ("empirical", [ENS]),
            "ens_empirical_asinh": ("empirical_asinh", [ENS]),
            "ens_qra": ("qra", [ENS]),
            "qra_lear_gbm": ("qra", [LEAR_WX, GBM_WX]),
        }),
    }

    summary = {"window_days": WINDOW, "results": {}}
    chosen = None   # method picked on validation, applied to the ensemble on test
    for period, (fc, methods) in specs.items():
        start, end = PERIODS[period]
        qs = {}
        for name, (method, inputs) in methods.items():
            print(f"{period}: {name}", flush=True)
            qs[name] = quantile_forecasts(fc, inputs, method, start, end, window=WINDOW)
            qs[name].to_parquet(out / f"quantiles_{period}_{name}.parquet")
        tbl = pd.DataFrame({k: interval_metrics(v) for k, v in qs.items()}).T.sort_values("pinball")
        best = tbl.index[0]
        dm = {k: dm_pinball(qs[best], qs[k]) for k in tbl.index if k != best}
        print(f"\n== {period} ==\n{tbl.round(3).to_string()}")
        print("DM (pinball), best vs others:", {k: (round(s, 2), round(p, 4)) for k, (s, p) in dm.items()})
        summary["results"][period] = {"metrics": tbl.round(4).reset_index(names="method")
                                      .to_dict("records"), "dm_best_vs": dm}
        if period == "validation":
            chosen = best.removeprefix("lear_")
            summary["chosen_on_validation"] = chosen
        show = best if period == "validation" else f"ens_{chosen}"
        _plot(qs[show], period, show, out)
    (out / "summary_probabilistic.json").write_text(json.dumps(summary, indent=2, default=str))


def _plot(q, period, name, out):
    """Fan chart for the most volatile 14 days of the period."""
    daily = q.groupby("delivery_day")["actual"].std()
    end_day = daily.rolling(14).mean().idxmax()
    s = q[(q.delivery_day > end_day - pd.Timedelta(days=14)) & (q.delivery_day <= end_day)]
    t = s.delivery_day + pd.to_timedelta(s.hour, unit="h")
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.fill_between(t, s["q0.05"], s["q0.95"], color="#4C72B0", alpha=0.2, lw=0, label="90 % interval")
    ax.fill_between(t, s["q0.25"], s["q0.75"], color="#4C72B0", alpha=0.45, lw=0, label="50 % interval")
    ax.plot(t, s["q0.50"], color="#4C72B0", lw=1, label="median")
    ax.plot(t, s["actual"], color="black", lw=1.2, label="actual")
    ax.set_ylabel("EUR/MWh")
    ax.set_title(f"SE3 quantile forecast ({name}), most volatile 14 days of {period} period")
    ax.legend(frameon=False, ncol=4, fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out / f"quantiles_{period}.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
