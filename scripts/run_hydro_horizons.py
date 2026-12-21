"""Hydro balance in the 2-7 day models: a pre-registered test.

Usage:
    python scripts/run_hydro_horizons.py

Background: in ``run_hydro_experiment.py`` the hydro balance (reservoir
deviation from normal + 4-week change, ``elprisprognos.hydro``) did not help
the day-ahead model (p = 0.22) but helped the 7-day ensemble in an exploratory
test (33.74 -> 32.98, p = 0.036). This script decides for horizons 2-7.

Design (fixed before any result for horizons 2-6 was seen):
  * For each horizon h = 2..6: the live direct model (``build_horizon_models(h)``,
    LEAR + LightGBM ensemble, raw reservoir levels) against the same model with
    the hydro balance instead (``reservoir="hydro"``), re-run side by side on
    the same data and test year. Nothing else changes.
  * Decision test: ONE pooled Diebold-Mariano test over h = 2..6 (daily loss
    differentials averaged over the five horizons, Newey-West, lag 7).
    h = 7 is left out of the decision because its result was already seen.
  * Decision rule: horizons 2-7 switch to the hydro balance together if
      (a) the pooled test favours the hydro ensemble with p < 0.05, and
      (b) no single horizon 2..6 is significantly worse (per-horizon DM, p < 0.05).
    Otherwise all horizons keep raw levels. Day-ahead (h = 1) is unchanged
    either way (already decided).
  * Reported besides: per-horizon MAE, bias and DM p, LEAR and LightGBM alone.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from elprisprognos.evaluate import backtest, diebold_mariano, diebold_mariano_pooled, metrics  # noqa: E402
from run_hydro_experiment import TEST, horizon_models  # noqa: E402

DECISION_HORIZONS = (2, 3, 4, 5, 6)


def main() -> None:
    data_dir, out = ROOT / "data", ROOT / "reports"
    fcs, per_h = {}, {}
    for h in DECISION_HORIZONS:
        path = out / f"forecasts_hydro_h{h}_test.parquet"
        t0 = time.time()
        if path.exists():
            fc = pd.read_parquet(path)
        else:
            m, models = horizon_models(h, data_dir)
            fc = backtest(models, m, *TEST, horizon=h)
            fc.to_parquet(path)
        fcs[h] = fc
        tbl = metrics(fc, reference="mean_last_7_known")
        row = {}
        for k in ("ens", "lear", "gbm"):
            a, b = f"{k}_h{h}_hydro", f"{k}_h{h}"
            s, p = diebold_mariano(fc, a, b)
            row[k] = {"MAE": tbl.loc[b, "MAE"], "MAE_hydro": tbl.loc[a, "MAE"],
                      "bias": tbl.loc[b, "bias"], "bias_hydro": tbl.loc[a, "bias"],
                      "dm_stat": s, "p": p}
        per_h[h] = row
        e = row["ens"]
        print(f"h={h} ({time.time() - t0:.0f}s): ensemble {e['MAE']:.2f} -> {e['MAE_hydro']:.2f}"
              f"  bias {e['bias']:+.2f} -> {e['bias_hydro']:+.2f}  DM {e['dm_stat']:+.2f} p {e['p']:.3f}",
              flush=True)

    # pooled test: rename columns to horizon-free names so frames line up
    def strip(fc, h):
        return fc.rename(columns=lambda c: c.replace(f"_h{h}", ""))
    pooled = {k: diebold_mariano_pooled([strip(fcs[h], h) for h in DECISION_HORIZONS],
                                        f"{k}_hydro", k) for k in ("ens", "lear", "gbm")}
    s, p = pooled["ens"]
    worse = [h for h in DECISION_HORIZONS
             if per_h[h]["ens"]["dm_stat"] > 0 and per_h[h]["ens"]["p"] < 0.05]
    switch = s < 0 and p < 0.05 and not worse
    print(f"\npooled ensemble h=2..6: DM {s:+.2f}  p {p:.4f}; significantly worse horizons: {worse}")
    for k in ("lear", "gbm"):
        print(f"pooled {k}: DM {pooled[k][0]:+.2f}  p {pooled[k][1]:.4f}")
    print("DECISION:", "switch horizons 2-7 to the hydro balance" if switch else "keep raw levels")
    summary = {"per_horizon": per_h, "pooled": {k: {"dm_stat": v[0], "p": v[1]} for k, v in pooled.items()},
               "significantly_worse": worse, "switch": switch}
    (out / "summary_hydro_horizons.json").write_text(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
