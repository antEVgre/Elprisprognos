"""Does the Nordic flow-based domain (JAO) explain the SE3 spike errors?

Usage:
    python scripts/run_flowbased_experiment.py

Design (fixed before any price result was seen):
  * Inputs: four hourly series from JAO's Nordic publication tool, the min
    and max net position of SE3 and SE4 (largest import / export the
    flow-based domain allows), only rows last modified before 11:00 CET on
    D-1 (``elprisprognos.flowbased``). Added on top of the live day-ahead
    inputs; nothing else changes.
  * No validation year: flow-based history starts on 30 October 2024, six
    weeks before the validation year begins.
  * Test year, decision: the live day-ahead ensemble (LEAR + LightGBM,
    ``build_horizon_models(1)``) with and without the four series, re-run side
    by side on the same data. DM test on daily MAE. Rule: the flow-based
    inputs go into the live day-ahead model only if their ensemble beats the
    live ensemble with DM p < 0.05.
  * Control, reported but not part of the rule: LEAR drops training days with
    missing inputs, so the flow-based LEAR trains only on days after go-live.
    ``lear_h1_short`` is the live LEAR restricted to the same days, which
    separates the effect of the inputs from the effect of the shorter window.
  * Diagnostics: MAE and bias in the 5 % highest-price hours, and the share of
    hours whose JAO row was modified after the cutoff (dropped).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elprisprognos.evaluate import backtest, diebold_mariano, metrics  # noqa: E402
from elprisprognos.flowbased import GO_LIVE, download_maxnetpos, flowbased_features  # noqa: E402
from elprisprognos.models import GBM, LEAR, Ensemble  # noqa: E402
from elprisprognos.pipeline import build_horizon_models  # noqa: E402

TEST = ("2025-12-15", "2026-12-14")
END = "2026-12-18"


def models(data_dir: Path):
    m, base = build_horizon_models(1, data_dir=data_dir)
    pick = lambda k: next(x for x in base if x.name == k)  # noqa: E731
    lear, gbm, naive = pick("lear_h1"), pick("gbm_h1"), pick("naive_last_known")
    fb_raw = download_maxnetpos(GO_LIVE, END, data_dir)
    days = pd.date_range(GO_LIVE, END, freq="D")
    fb = flowbased_features(fb_raw, days)
    # NaN before go-live: a constant marker that only restricts LEAR's training days
    marker = {"fb_available": fb["fb_min_SE3"].notna().astype(float)
              .where(fb["fb_min_SE3"].notna())}
    kw = dict(daily_exog=lear.daily_exog, price_exog=lear.price_exog, horizon=1)
    lear_fb = LEAR(728, hourly_exog={**lear.hourly_exog, **fb}, name="lear_h1_fb", **kw)
    gbm_fb = GBM(728, hourly_exog={**gbm.hourly_exog, **fb}, name="gbm_h1_fb", **kw)
    lear_short = LEAR(728, hourly_exog={**lear.hourly_exog, **marker}, name="lear_h1_short", **kw)
    raw = flowbased_features(fb_raw, days, fill=False)["fb_min_SE3"]
    return m, raw, [naive, lear, gbm, Ensemble([lear, gbm], "ens_h1"),
                   lear_fb, gbm_fb, Ensemble([lear_fb, gbm_fb], "ens_h1_fb"),
                   lear_short, Ensemble([lear_short, gbm], "ens_h1_short")]


def main() -> None:
    data_dir, out = ROOT / "data", ROOT / "reports"
    t0 = time.time()
    m, raw, ms = models(data_dir)
    test_days = pd.date_range(*TEST)
    dropped = float(raw.reindex(test_days).isna().to_numpy().mean())
    print(f"test-year hours without a JAO row known at the cutoff (filled from D-1): {dropped:.2%}")
    fc = backtest(ms, m, *TEST)
    fc.to_parquet(out / "forecasts_fb_h1_test.parquet")
    tbl = metrics(fc, reference="naive_last_known")
    print(f"\n== test h=1 {TEST} ({time.time() - t0:.0f}s) ==\n", tbl.round(3).to_string())
    summary = {"missing_share_test": dropped, "metrics": tbl.round(4).reset_index().to_dict("records"),
               "dm": {}, "spikes": {}}
    spike = fc.actual >= fc.actual.quantile(0.95)
    for a, b in [("ens_h1_fb", "ens_h1"), ("lear_h1_fb", "lear_h1"), ("gbm_h1_fb", "gbm_h1"),
                 ("lear_h1_fb", "lear_h1_short"), ("lear_h1_short", "lear_h1"),
                 ("ens_h1_fb", "ens_h1_short")]:
        s, p = diebold_mariano(fc, a, b)
        summary["dm"][f"{a} vs {b}"] = {"MAE": tbl.loc[a, "MAE"], "MAE_ref": tbl.loc[b, "MAE"],
                                        "bias": tbl.loc[a, "bias"], "bias_ref": tbl.loc[b, "bias"],
                                        "dm_stat": s, "p": p}
        print(f"{a:16s} {tbl.loc[a, 'MAE']:.2f} (bias {tbl.loc[a, 'bias']:+.2f}) vs "
              f"{b:16s} {tbl.loc[b, 'MAE']:.2f} (bias {tbl.loc[b, 'bias']:+.2f})  DM {s:+.2f}  p {p:.3f}")
    for k in ("ens_h1", "ens_h1_fb", "lear_h1", "lear_h1_fb", "lear_h1_short", "gbm_h1", "gbm_h1_fb"):
        e = fc.loc[spike, k] - fc.loc[spike, "actual"]
        summary["spikes"][k] = {"MAE": e.abs().mean(), "bias": e.mean()}
    print("\n5 % highest-price hours:\n", pd.DataFrame(summary["spikes"]).T.round(2).to_string())
    (out / "summary_flowbased.json").write_text(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
