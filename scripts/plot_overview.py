"""The figure at the top of the README: error per model step, and one ordinary week.

The week is not hand-picked: it is the calendar week of the test year whose error is
the median of all full weeks. Its band is the live method (errors on an asinh scale, last
182 days). Run after run_backtest.py, run_res_experiment.py and run_spike_experiment.py:
    python scripts/plot_overview.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elprisprognos.probabilistic import interval_metrics, quantile_forecasts  # noqa: E402

TEST = ("2025-12-15", "2026-12-14")
MODEL, SIMPLE, INK = "#1F5FA8", "#B8B8B8", "#333333"
STEPS = {   # label: (summary file, model name), simplest first
    "Yesterday's price (best simple rule)": ("base", "naive_d-1"),
    "Linear model (LEAR), past prices only": ("base", "lear_728d"),
    "+ calendar and neighbouring zones": ("base", "lear_728d_cal_nb"),
    "+ weather forecasts": ("base", "lear_728d_cal_wx_nb"),
    "+ average with LightGBM": ("base", "ens_lear_gbm_cal_wx_nb"),
    "+ load, nuclear and reservoirs": ("base", "ens_full_umm_wx"),
    "+ own wind/solar and German residual load": ("res", "ens_full_umm_wx_res"),
}


def step_errors(reports: Path) -> pd.Series:
    base = json.loads((reports / "summary.json").read_text())["results"]["test"]["metrics"]
    res = json.loads((reports / "summary_res.json").read_text())["metrics"]
    mae = {"base": {r["model"]: r["MAE"] for r in base}, "res": {r["model"]: r["MAE"] for r in res}}
    return pd.Series({label: mae[src][name] for label, (src, name) in STEPS.items()})


def production_quantiles(reports: Path) -> pd.DataFrame:
    fc = pd.read_parquet(reports / "forecasts_spike_base.parquet").dropna(subset=["lear_h1", "gbm_h1"])
    fc["point"] = (fc.lear_h1 + fc.gbm_h1) / 2
    q = quantile_forecasts(fc, ["point"], "empirical_asinh", *TEST)
    return q.merge(fc[["delivery_day", "hour", "point"]], on=["delivery_day", "hour"])


def median_week(q: pd.DataFrame) -> pd.DataFrame:
    week = q.delivery_day.dt.to_period("W")
    err = (q.point - q.actual).abs().groupby(week).agg(["mean", "size"])
    err = err.loc[err["size"] == 7 * 24, "mean"].sort_values()
    return q[week == err.index[(len(err) - 1) // 2]]


def main() -> None:
    reports = ROOT / "reports"
    mae, q = step_errors(reports), production_quantiles(reports)
    print(mae.round(2).to_string())
    print("production, test year: MAE", round((q.point - q.actual).abs().mean(), 2), interval_metrics(q))

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.35]})
    colors = [SIMPLE] + [MODEL] * (len(mae) - 1)
    ax.barh(mae.index, mae, color=colors, height=0.62)
    for i, v in enumerate(mae):
        ax.text(v + 0.5, i, f"{v:.1f}", va="center", fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 36)
    ax.set_xticks([])
    ax.set_title("Mean absolute error, test year, EUR/MWh", fontsize=10, loc="left")
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=9)

    w = median_week(q)
    t = w.delivery_day + pd.to_timedelta(w.hour, unit="h")
    bx.fill_between(t, w["q0.05"], w["q0.95"], color=MODEL, alpha=0.15, lw=0, label="90 % interval")
    bx.plot(t, w.point, color=MODEL, lw=2, label="forecast, made the day before")
    bx.plot(t, w.actual, color=INK, lw=1.4, label="actual price")
    err = (w.point - w.actual).abs().mean()
    bx.set_title(f"A typical week: {t.iloc[0]:%-d %b} to {t.iloc[-1]:%-d %b %Y} "
                 f"(average error {err:.1f})", fontsize=10, loc="left")
    bx.set_ylabel("EUR/MWh", fontsize=9)
    bx.set_xlim(t.iloc[0], t.iloc[-1])
    bx.xaxis.set_major_locator(mdates.DayLocator())
    bx.xaxis.set_major_formatter(mdates.DateFormatter("%a"))
    bx.grid(axis="y", color="#E6E6E6", lw=0.8)
    bx.set_axisbelow(True)
    bx.spines[["top", "right"]].set_visible(False)
    bx.tick_params(labelsize=9)
    bx.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3)
    fig.tight_layout()
    fig.savefig(reports / "overview.png", dpi=150)


if __name__ == "__main__":
    main()
