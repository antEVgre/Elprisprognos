"""Wind/solar forecasts and German residual load in the 2-7 day models: a pre-registered test.

Usage:
    python scripts/run_res_horizons.py

Background: the two inputs lowered the day-ahead MAE by 4.6 % (``run_res_experiment.py``).
The further ahead, the worse the weather forecast, but also the older the newest known
price. This script decides for days 2-7 and shows where the gain ends.

Design (fixed before any price result for days 2-7 was seen):
  * For each horizon h = 2..7: the live direct model (``build_horizon_models(h)``,
    LEAR + LightGBM ensemble) without and with the same two hourly inputs as day-ahead:
      - ``res_load_DE``: German load minus our own wind and solar forecast for DE-LU;
      - ``vre_nordic_south``: our wind + solar forecast summed over SE3, SE4, DK1, DK2.
    Wind and solar come from weather runs issued >= h + 1 days ahead, with the weather-to-MW
    mapping fitted on output up to D-h-1. German load is our own forecast, since the TSO's
    exists for D+1 only. Nothing else changes.
  * Decision test: ONE pooled Diebold-Mariano test over h = 2..6 (daily loss differentials
    averaged over the horizons, Newey-West, lag 7). h = 7 is left out of the test: the archive
    has no weather run older than 7 days, so its later hours use runs from after the issue time
    (both with and without the new inputs).
  * Decision rule: days 2-7 get the inputs together if
      (a) the pooled test favours them with p < 0.05, and
      (b) no single horizon 2..7 is significantly worse (per-horizon DM, p < 0.05).
    Otherwise all keep the present inputs. Day-ahead is unchanged either way.
  * Oracle (NOT a valid forecast): the same two inputs from the TSOs' day-ahead forecasts of
    wind, solar and load. Shows what a perfect improvement of the weather information, up to
    day-ahead quality, would be worth at each horizon.
  * Reported besides: LEAR and LightGBM alone, bias, error of the wind and solar forecasts per
    horizon, and for h = 7 the gain in hours 0-5, where the archived runs were known in time.

Forecasts are cached per horizon and variant in reports/, about 10-15 minutes each on 4 cores.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elprisprognos.evaluate import backtest, diebold_mariano, diebold_mariano_pooled  # noqa: E402
from elprisprognos.pipeline import WEATHER_START, build_horizon_models  # noqa: E402
from elprisprognos.renewables import _actual, build_res_features  # noqa: E402

TEST = ("2025-12-15", "2026-12-14")
HORIZONS = (2, 3, 4, 5, 6, 7)
DECISION_HORIZONS = (2, 3, 4, 5, 6)
VARIANTS = {"none": "", "forecast": "_res", "oracle": "_res_oracle"}
KINDS = ("ens", "lear", "gbm")
KEYS = ["delivery_day", "hour", "actual"]


def variant_forecasts(h: int, variant: str) -> pd.DataFrame:
    """Test-year forecasts of one variant, columns ``lear``/``gbm``/``ens`` + the variant's suffix."""
    path = ROOT / "reports" / f"forecasts_res_h{h}_{variant}.parquet"
    tag = VARIANTS[variant]
    if path.exists():
        return pd.read_parquet(path)
    t0 = time.time()
    m, models = build_horizon_models(h, "SE3", ROOT / "data", renewables=variant)
    fc = backtest([x for x in models if x.name.startswith(("lear", "gbm"))], m, *TEST, horizon=h)
    fc = fc.rename(columns=lambda c: c.replace(f"_h{h}", ""))
    fc["ens" + tag] = (fc["lear" + tag] + fc["gbm" + tag]) / 2
    fc.to_parquet(path)
    print(f"h={h} {variant}: {time.time() - t0:.0f} s", flush=True)
    return fc


def generation_errors(h: int) -> dict:
    """MAE in MW of our wind and solar forecasts for DE-LU over the test year."""
    _, gen = build_res_features(pd.date_range(WEATHER_START, TEST[1]), ROOT / "data", horizon=h)
    s, e = pd.Timestamp(TEST[0], tz="Europe/Stockholm"), pd.Timestamp("2026-12-15", tz="Europe/Stockholm")
    out = {}
    for tech in ("wind", "solar"):
        act = _actual(ROOT / "data", "gen", "DE_LU", tech).resample("1h").mean()
        err = (gen[f"{tech}_DE_LU"] - act).loc[s:e].dropna()
        out[f"{tech}_DE_MAE_MW"] = float(err.abs().mean())
    return out


def compare(fc: pd.DataFrame, a: str, b: str) -> dict:
    s, p = diebold_mariano(fc, a, b)
    ea, eb = fc[a] - fc.actual, fc[b] - fc.actual
    return {"MAE_base": eb.abs().mean(), "MAE": ea.abs().mean(), "change": ea.abs().mean() / eb.abs().mean() - 1,
            "bias_base": eb.mean(), "bias": ea.mean(), "dm_stat": s, "p": p}


def plot(per_h: dict, out: Path) -> None:
    hs = list(per_h)
    own = [-100 * per_h[h]["ens"]["change"] for h in hs]
    orc = [-100 * per_h[h]["oracle_ens"]["change"] for h in hs]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(hs, orc, "o--", color="#8a8a8a", lw=1.5, label="with day-ahead quality wind, solar and load (not available in time)")
    ax.plot(hs, own, "o-", color="#257de0", lw=2, label="with our own forecasts")
    ax.axhline(0, color="#444444", lw=0.8)
    ax.set_xlabel("days ahead")
    ax.set_ylabel("lower price error (%)")
    ax.set_title("What wind and solar forecasts add to the SE3 forecast, test year", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "res_by_horizon.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(VARIANTS), nargs="*", help="just make these forecasts, no results")
    args = ap.parse_args()
    if args.only:
        for h in HORIZONS:
            for v in args.only:
                variant_forecasts(h, v)
        return

    out = ROOT / "reports"
    fcs, per_h = {}, {}
    for h in HORIZONS:
        parts = [variant_forecasts(h, v) for v in VARIANTS]
        fc = parts[0]
        for p in parts[1:]:
            fc = fc.merge(p.drop(columns="actual"), on=KEYS[:2], validate="1:1")
        fcs[h] = fc
        row = {k: compare(fc, f"{k}_res", k) for k in KINDS}
        row.update({f"oracle_{k}": compare(fc, f"{k}_res_oracle", k) for k in KINDS})
        row.update(generation_errors(h))
        per_h[h] = row
        e, o = row["ens"], row["oracle_ens"]
        print(f"h={h}: ensemble {e['MAE_base']:.2f} -> {e['MAE']:.2f} ({e['change']:+.1%})  bias {e['bias_base']:+.2f}"
              f" -> {e['bias']:+.2f}  DM {e['dm_stat']:+.2f} p {e['p']:.4f} | LEAR {row['lear']['MAE_base']:.2f} ->"
              f" {row['lear']['MAE']:.2f}  GBM {row['gbm']['MAE_base']:.2f} -> {row['gbm']['MAE']:.2f} | oracle"
              f" {o['MAE']:.2f} | DE wind MAE {row['wind_DE_MAE_MW']:.0f} MW, solar {row['solar_DE_MAE_MW']:.0f} MW", flush=True)

    pooled = {k: diebold_mariano_pooled([fcs[h] for h in DECISION_HORIZONS], f"{k}_res", k) for k in KINDS}
    s, p = pooled["ens"]
    worse = [h for h in HORIZONS if per_h[h]["ens"]["dm_stat"] > 0 and per_h[h]["ens"]["p"] < 0.05]
    switch = bool(s < 0 and p < 0.05 and not worse)
    known = fcs[7][fcs[7].hour < 6]
    night = {"hours 0-5, runs known in time": compare(known, "ens_res", "ens"),
             "hours 6-23": compare(fcs[7][fcs[7].hour >= 6], "ens_res", "ens")}
    print(f"\npooled h=2..6: " + ", ".join(f"{k} DM {v[0]:+.2f} p {v[1]:.4f}" for k, v in pooled.items()))
    print("h=7: " + "; ".join(f"{k} {v['change']:+.1%}" for k, v in night.items()))
    print("significantly worse horizons:", worse)
    print("DECISION:", "days 2-7 get the wind/solar inputs" if switch else "keep the present inputs")
    summary = {"per_horizon": per_h, "pooled": {k: {"dm_stat": v[0], "p": v[1]} for k, v in pooled.items()},
               "h7_by_hours": night, "significantly_worse": worse, "switch": switch}
    (out / "summary_res_horizons.json").write_text(json.dumps(summary, indent=2, default=float))
    plot(per_h, out)


if __name__ == "__main__":
    main()
