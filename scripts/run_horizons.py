"""Multi-day forecasts: back-test direct models for horizons 1..7 days ahead.

Usage:
    python scripts/run_horizons.py [--horizons 1 2 3 4 5 6 7]

For horizon h the forecast for delivery day D is issued on D-h before 11:00
CET, using only what was known then (see pipeline.build_horizon_models).
Specification fixed before running (same models as day-ahead, no tuning);
evaluated on the test year, with a 182-day burn-in for the quantiles.
Per-horizon forecasts are cached in reports/forecasts_h{h}.parquet.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elprisprognos.evaluate import backtest, diebold_mariano  # noqa: E402
from elprisprognos.pipeline import MAX_HORIZON, build_horizon_models  # noqa: E402
from elprisprognos.probabilistic import interval_metrics, quantile_forecasts  # noqa: E402

TEST = ("2025-12-15", "2026-12-14")
WINDOW = 182
BENCH = ["naive_last_known", "naive_same_weekday", "mean_last_7_known"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", type=int, nargs="*", default=list(range(1, MAX_HORIZON + 1)))
    args = ap.parse_args()
    out = ROOT / "reports"
    start = pd.Timestamp(TEST[0]) - pd.Timedelta(days=WINDOW + MAX_HORIZON)

    rows, quant = [], {}
    for h in args.horizons:
        path = out / f"forecasts_h{h}.parquet"
        if path.exists():
            fc = pd.read_parquet(path)
        else:
            print(f"horizon {h}: back-testing {start.date()}..{TEST[1]}", flush=True)
            m, models = build_horizon_models(h, "SE3", ROOT / "data")
            fc = backtest(models, m, str(start.date()), TEST[1], horizon=h)
            fc.to_parquet(path)
        fc[f"ens_h{h}"] = (fc[f"lear_h{h}"] + fc[f"gbm_h{h}"]) / 2
        ens = f"ens_h{h}"
        q = quantile_forecasts(fc, [ens], "empirical_asinh", *TEST, window=WINDOW, horizon=h)
        q.to_parquet(out / f"quantiles_h{h}.parquet")
        test = fc[(fc.delivery_day >= TEST[0]) & (fc.delivery_day <= TEST[1])]
        mae = {c: (test[c] - test.actual).abs().mean() for c in [ens, f"lear_h{h}", f"gbm_h{h}", *BENCH]}
        best_naive = min(BENCH, key=mae.get)
        stat, p = diebold_mariano(test, ens, best_naive)
        im = interval_metrics(q)
        rows.append({"horizon": h, "ensemble": mae[ens], "lear": mae[f"lear_h{h}"], "gbm": mae[f"gbm_h{h}"],
                     **{b: mae[b] for b in BENCH}, "best_naive": best_naive,
                     "skill_vs_best_naive": 1 - mae[ens] / mae[best_naive], "dm_p": p,
                     "pinball": im["pinball"], "cover50": im["cover50"], "cover90": im["cover90"],
                     "width90": im["width90"]})
        quant[h] = q
        print(pd.DataFrame(rows).round(3).to_string(index=False), flush=True)

    tbl = pd.DataFrame(rows)
    (out / "summary_horizons.json").write_text(json.dumps(tbl.round(4).to_dict("records"), indent=2))
    _plot(tbl, out)
    write_backtest_seed(args.horizons, out)


def write_backtest_seed(horizons: list[int], out: Path) -> None:
    """Back-tested forecasts of days 2-7 for the live store (``live.with_current_backtest``)."""
    parts = []
    for h in [h for h in horizons if h > 1]:
        fc = pd.read_parquet(out / f"forecasts_h{h}.parquet")
        fc["point"] = (fc[f"lear_h{h}"] + fc[f"gbm_h{h}"]) / 2
        q = pd.read_parquet(out / f"quantiles_h{h}.parquet").drop(columns="actual")
        df = fc[["delivery_day", "hour", "point"]].merge(q, on=["delivery_day", "hour"], how="left")
        df.insert(0, "horizon", h)
        parts.append(df)
    if len(parts) == MAX_HORIZON - 1:
        df = pd.concat(parts, ignore_index=True)
        values = df.columns.difference(["delivery_day", "hour", "horizon"])
        df[values] = df[values].round(2)
        df.to_parquet(ROOT / "seed" / "backtest_horizons.parquet", index=False, compression="zstd")


def _plot(tbl, out):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(tbl.horizon, tbl.ensemble, "o-", color="#257de0", lw=2, label="ensemble (LEAR + LightGBM)")
    for c, ls in [("naive_last_known", "--"), ("naive_same_weekday", ":"), ("mean_last_7_known", "-.")]:
        ax.plot(tbl.horizon, tbl[c], ls, color="#666666", lw=1.2, label=c.replace("_", " "))
    ax.set_xlabel("days ahead (1 = tomorrow, issued before gate closure)")
    ax.set_ylabel("test MAE (EUR/MWh)")
    ax.set_title("SE3 forecast error by horizon, test year 2025-12-15 – 2026-12-14", fontsize=10)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "mae_by_horizon.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
