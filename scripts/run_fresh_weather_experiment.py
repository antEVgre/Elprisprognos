"""Does a fresher weather run improve the SE3 day-ahead forecast?

Usage:
    python scripts/run_fresh_weather_experiment.py

Design (fixed before any price result was seen):
  * Production model (LEAR + LightGBM ensemble with wind/solar forecasts and
    German residual load, ``*_res``) against two variants that change only
    where the weather comes from, for all weather inputs at once (temperature,
    wind speeds, and the weather behind our wind/solar MW forecasts):
      - ``*_ecmwf_fresh``: ECMWF IFS run of 00 UTC on D-1, the freshest run
        published before gate closure (lead 23-47 h);
      - ``*_ecmwf_old``:   the same model, run of 00 UTC on D-2 (lead 47-71 h),
        to separate the value of freshness from the change of weather model.
  * Test year only, DM tests on daily MAE. The baseline forecasts are taken
    from ``reports/forecasts_res_test.parquet`` (``run_res_experiment.py``) so
    that they are exactly the ones reported for the production model.
  * Decision rule: the fresh run goes live only if its ensemble beats the
    production ensemble with DM p < 0.05.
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

from elprisprognos.calendar_features import calendar_features  # noqa: E402
from elprisprognos.data import load_matrix  # noqa: E402
from elprisprognos.entsoe_data import load_entsoe  # noqa: E402
from elprisprognos.evaluate import backtest, diebold_mariano, metrics  # noqa: E402
from elprisprognos.models import GBM, LEAR, Ensemble  # noqa: E402
from elprisprognos.outages import download_nuclear_umm, nuclear_outage_features  # noqa: E402
from elprisprognos.pipeline import NEIGHBOURS  # noqa: E402
from elprisprognos.renewables import build_res_features  # noqa: E402
from elprisprognos.weather_runs import START as RUNS_START  # noqa: E402
from elprisprognos.weather_runs import load_runs  # noqa: E402
from run_res_experiment import generation_skill  # noqa: E402

TEST = ("2025-12-15", "2026-12-14")
END = "2026-12-16"
BASE = "forecasts_res_test.parquet"


def main() -> None:
    data_dir, out = ROOT / "data", ROOT / "reports"
    m = load_matrix("SE3", data_dir)
    days = m.index.append(pd.DatetimeIndex([m.index.max() + pd.Timedelta(days=1)]))
    cal = calendar_features(days)
    nb = {a: load_matrix(a, data_dir) for a in NEIGHBOURS}
    ent = load_entsoe("2023-01-01", END, data_dir)
    umm = download_nuclear_umm("2022-10-01", END, data_dir)
    daily = cal.join(ent["daily"], how="left")
    for name, mat in nuclear_outage_features(umm, daily.index[daily.index >= "2022-10-01"]).items():
        daily[name] = mat.mean(axis=1).reindex(daily.index)
    daily_umm = daily.drop(columns=[c for c in daily if c.startswith("nuclear_d-2")])
    prices = {**nb, **ent["prices"]}

    res_days = pd.date_range(pd.Timestamp(RUNS_START) + pd.Timedelta(days=2), END, freq="D")
    models, summary = [], {"generation_skill_MW": {}}
    for kind in ("fresh", "old"):
        base_wx, pts = load_runs(data_dir, kind)
        res, gen = build_res_features(res_days, data_dir, weather=pts)
        skill = generation_skill(gen, data_dir)
        print(f"\nGeneration forecasts from ECMWF {kind}, test year (MW):\n", skill.round(1).to_string())
        summary["generation_skill_MW"][kind] = skill.round(2).reset_index().to_dict("records")
        h = {**base_wx, **ent["hourly"], **res}
        lear = LEAR(728, daily_exog=daily_umm, hourly_exog=h, price_exog=prices,
                    name=f"lear_full_umm_wx_res_ecmwf_{kind}")
        gbm = GBM(728, daily_exog=daily_umm, hourly_exog=h, price_exog=prices,
                  name=f"gbm_full_umm_wx_res_ecmwf_{kind}")
        models += [lear, gbm, Ensemble([lear, gbm], f"ens_full_umm_wx_res_ecmwf_{kind}")]

    t0 = time.time()
    fc = backtest(models, m, *TEST)
    base = pd.read_parquet(out / BASE)
    keep = ["delivery_day", "hour", "naive_weekday", "naive_d-1",
            *[f"{k}_full_umm_wx" for k in ("lear", "gbm", "ens")],
            *[f"{k}_full_umm_wx_res" for k in ("lear", "gbm", "ens")]]
    fc = fc.merge(base[keep], on=["delivery_day", "hour"], how="left")
    fc.to_parquet(out / "forecasts_fresh_weather_test.parquet")
    tbl = metrics(fc)
    print(f"\n== test {TEST} ({time.time() - t0:.0f}s) ==\n", tbl.round(3).to_string())

    dm = {}
    for k in ("lear", "gbm", "ens"):
        ref = f"{k}_full_umm_wx_res"
        for a, b in [(f"{ref}_ecmwf_fresh", ref), (f"{ref}_ecmwf_old", ref),
                     (f"{ref}_ecmwf_fresh", f"{ref}_ecmwf_old")]:
            s, p = diebold_mariano(fc, a, b)
            dm[f"{a} vs {b}"] = {"MAE": tbl.loc[a, "MAE"], "MAE_ref": tbl.loc[b, "MAE"],
                                 "dm_stat": s, "p": p}
            print(f"{a:40s} {tbl.loc[a, 'MAE']:.2f} vs {b:30s} {tbl.loc[b, 'MAE']:.2f}"
                  f"  DM {s:+.2f}  p {p:.3f}")

    # by hour of day: freshness should matter most late in the day (largest lead gain)
    by_hour = fc.groupby("hour").apply(lambda d: pd.Series(
        {c: (d[c] - d.actual).abs().mean() for c in
         ("ens_full_umm_wx_res", "ens_full_umm_wx_res_ecmwf_old", "ens_full_umm_wx_res_ecmwf_fresh")}))
    print("\nMAE by hour:\n", by_hour.round(2).to_string())

    summary.update({"metrics": tbl.round(4).reset_index().to_dict("records"), "dm": dm,
                    "mae_by_hour": by_hour.round(3).reset_index().to_dict("records")})
    (out / "summary_fresh_weather.json").write_text(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
