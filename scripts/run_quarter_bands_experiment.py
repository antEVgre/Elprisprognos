"""Uncertainty bands per 15 minutes: which past errors should they be built on?

Usage (after run_spike_experiment.py):
    python scripts/run_quarter_bands_experiment.py --validation   # validation half only
    python scripts/run_quarter_bands_experiment.py                # both halves, figure

Design, fixed before the test half was run
------------------------------------------
Same halves as the 15-minute point forecast: validation 2025-12-15 .. 2026-06-14, test
2026-06-15 .. 2026-12-14. Quantiles 5, 10, ..., 95 %. The point forecast is the live one and is
not changed. The candidates are described in ``elprisprognos.quarter_bands``; the one with the
lowest pinball loss on the validation half is tested.

Decision rules for the test half; the bands are published only if both hold:
  1. Lower pinball loss than the published hourly band used for all four quarters
     (DM test on daily means, Newey-West, p < 0.05).
  2. Honest coverage: the 50 % band holds 45-55 % and the 90 % band 85-95 % of the quarters.
Also reported, not a rule: whether the chosen method beats the simple ``shifted`` band.

Outcome of the validation half: ``pooled``, pinball 5.672 against 6.035 for the hourly band. ``own``
is as good (5.673). Their lead over ``shifted`` (5.798) may come from the shorter, more recent error
history rather than from the method; on the test half all methods use the same 182 days.

Caveats: the hourly forecast underneath was itself chosen on this year. At the start of the
validation half the 15-minute errors only go back to November 2025, which handicaps ``own`` and
``pooled`` there; from May 2026 on they have the full 182 days.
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

from run_quarter_experiment import PERIODS, hourly_forecasts  # noqa: E402  (same folder)

from elprisprognos.data import load_matrix  # noqa: E402
from elprisprognos.pipeline import build_horizon_models  # noqa: E402
from elprisprognos.probabilistic import QUANTILES, dm_pinball, interval_metrics, pinball  # noqa: E402
from elprisprognos.quarter_bands import METHODS, WINDOW, day_bands  # noqa: E402
from elprisprognos.quarters import (COLUMNS, START, add_shape, clock_change, forecast_shapes,  # noqa: E402
                                    live_model, quarter_matrix, shape_inputs, shape_of)

FIRST = pd.Timestamp("2025-11-10")      # first out-of-sample 15-minute forecast (40 training days)
QCOLS = [f"q{t:.2f}" for t in QUANTILES]
BASE = "hourly"


def quarter_points(path: Path, m: pd.DataFrame, quarters: pd.DataFrame, hourly: pd.DataFrame,
                   data_dir: Path) -> pd.DataFrame:
    """Walk-forward 15-minute point forecasts of the live model, FIRST .. end of test (cached).
    Also written to ``seed/``: the live bands start from these forecasts' errors."""
    if path.exists():
        return pd.read_parquet(path)
    ramps = build_horizon_models(1, "SE3", data_dir)[1][-1].hourly_exog
    days = pd.date_range(START, PERIODS["test"][1])
    days = days[~clock_change(days)]
    shapes = shape_of(quarters.loc[days].to_numpy().reshape(-1, 24, 4))
    shape = forecast_shapes([live_model()], shape_inputs(hourly, m, ramps, days), shapes, days,
                            days[days >= FIRST]).popitem()[1]
    fc = add_shape(hourly, shape)
    fc.to_parquet(path)
    fc.rename_axis("delivery_day").stack([0, 1], future_stack=True).rename("price").round(3) \
        .reset_index().to_parquet(ROOT / "seed" / "quarter_points.parquet", index=False)
    return fc


def bands(method: str, m, hourly, quarters, points, targets) -> pd.DataFrame:
    """Long frame (delivery_day, hour, quarter, actual, q0.05 .. q0.95)."""
    def one(day):
        past = pd.date_range(end=day - pd.Timedelta(days=1), periods=WINDOW)
        qp = points.index.intersection(past)
        return day_bands(method, m.reindex(past).to_numpy(), hourly.reindex(past).to_numpy(),
                         quarters.loc[qp].to_numpy().reshape(-1, 24, 4),
                         points.loc[qp].to_numpy().reshape(-1, 24, 4),
                         hourly.loc[day].to_numpy(dtype=float), points.loc[day].to_numpy().reshape(24, 4))
    q = np.concatenate(Parallel(n_jobs=-1)(delayed(one)(d) for d in targets))
    out = pd.DataFrame(q, columns=QCOLS)
    out.insert(0, "actual", quarters.loc[targets].to_numpy().ravel())
    for name, v in (("quarter", np.tile(range(4), 24 * len(targets))),
                    ("hour", np.tile(np.repeat(range(24), 4), len(targets))),
                    ("delivery_day", np.repeat(targets, 96))):
        out.insert(0, name, v)
    return out


def ramp_hours(points: pd.DataFrame, targets) -> np.ndarray:
    """True for the quarters in the 25 % of hours with the largest forecast change within the hour."""
    p = points.loc[targets].to_numpy().reshape(-1, 24, 4)
    size = np.ptp(p, axis=2)
    return np.repeat((size >= np.quantile(size, 0.75)).ravel(), 4)


def plot(q: dict, points, chosen: str, path: Path) -> None:
    """Left: the test day with the median pinball loss (not a picked example). Right: calibration."""
    blue, orange, ink, grey = "#257de0", "#f47230", "#191919", "#b8b8b8"
    b = q[chosen]
    daily = pinball(b).groupby(b.delivery_day).mean().sort_values()
    day = daily.index[len(daily) // 2]
    d = b[b.delivery_day == day]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    edge = np.arange(97) / 4
    for lo, hi, a, label in (("q0.05", "q0.95", 0.18, "90 % band"), ("q0.25", "q0.75", 0.38, "50 % band")):
        ax.stairs(d[hi], edge, baseline=d[lo].to_numpy(), fill=True, color=blue, alpha=a, lw=0, label=label)
    ax.stairs(points.loc[day], edge, baseline=None, color=blue, lw=1.7, label="15-minute forecast")
    ax.stairs(d.actual, edge, baseline=None, color=ink, lw=1.4, label="actual")
    ax.set(xlim=(0, 24), xticks=range(0, 25, 3), xlabel="Hour of the day", ylabel="EUR/MWh")
    ax.set_title(f"SE3 on {day:%Y-%m-%d}, the test day with the median loss", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8)
    bx.plot([0, 100], [0, 100], color=grey, lw=1, label="perfect")
    for k, c in ((BASE, orange), (chosen, blue)):
        share = [(q[k].actual <= q[k][c_]).mean() * 100 for c_ in QCOLS]
        bx.plot(QUANTILES * 100, share, "o-", ms=3.5, lw=1.5, color=c, label=k)
    bx.set(xlim=(0, 100), ylim=(0, 100), xlabel="Forecast quantile, %", ylabel="Quarters below it, %")
    bx.set_title("Test half: calibration", fontsize=10, loc="left")
    bx.legend(frameon=False, fontsize=8)
    for a in (ax, bx):
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main() -> None:
    data_dir, out = ROOT / "data", ROOT / "reports"
    m = load_matrix("SE3", data_dir)
    quarters = quarter_matrix(pd.read_parquet(data_dir / "prices_SE3_raw.parquet").iloc[:, 0])
    hourly = hourly_forecasts(out)
    points = quarter_points(out / "forecasts_quarters_points.parquet", m, quarters, hourly, data_dir)
    points.columns = COLUMNS
    summary = {}
    for period in ["validation"] if "--validation" in sys.argv else PERIODS:
        start, end = PERIODS[period]
        targets = points.loc[start:end].index
        q = {k: bands(k, m, hourly, quarters, points, targets) for k in METHODS}
        ramp = ramp_hours(points, targets)
        rows = {}
        for k, b in q.items():
            r = {c: v for c, v in interval_metrics(b).items() if not c.startswith("kupiec")}
            r["below5"], r["above95"] = (b.actual < b["q0.05"]).mean(), (b.actual > b["q0.95"]).mean()
            r["pinball_ramp"] = pinball(b)[ramp].mean()
            r["cover90_ramp"] = interval_metrics(b[ramp])["cover90"]
            for ref in (BASE, "shifted"):
                r[f"p_vs_{ref}"] = dm_pinball(b, q[ref])[1] if k != ref else np.nan
            rows[k] = r
        t = pd.DataFrame(rows).T
        if period == "validation":
            chosen = t.pinball.drop(BASE).idxmin()
        b = q[chosen]
        month = b.delivery_day.dt.to_period("M").astype(str)
        by_month = pd.DataFrame({"pinball_hourly": pinball(q[BASE]).groupby(month).mean(),
                                 "pinball": pinball(b).groupby(month).mean(),
                                 "cover50": b.actual.between(b["q0.25"], b["q0.75"]).groupby(month).mean(),
                                 "cover90": b.actual.between(b["q0.05"], b["q0.95"]).groupby(month).mean()})
        print(f"\n== {period}: {len(targets)} days, chosen on validation: {chosen} ==")
        print(t.round(4).to_string(), "\n", by_month.round(3).to_string(), flush=True)
        summary[period] = {"days": len(targets), "chosen": chosen,
                           "methods": json.loads(t.round(4).to_json(orient="index")),
                           "by_month": by_month.round(3).to_dict("index")}
    if "test" in summary:
        r = t.loc[chosen]
        summary["rules"] = {"lower_pinball": bool(r.pinball < t.pinball[BASE] and r[f"p_vs_{BASE}"] < 0.05),
                            "coverage": bool(0.45 <= r.cover50 <= 0.55 and 0.85 <= r.cover90 <= 0.95)}
        print("\nrules:", summary["rules"])
        (out / "summary_quarter_bands.json").write_text(json.dumps(summary, indent=2))
        plot(q, points, chosen, out / "quarter_bands.png")


if __name__ == "__main__":
    main()
