"""Do wind/solar forecasts and German residual load improve the SE3 forecast?

Usage:
    python scripts/run_res_experiment.py

Design (fixed before any price result was seen):
  * Two hourly inputs are added to the production models (LEAR, LightGBM and
    their ensemble, UMM variant), nothing else changes:
      - ``res_load_DE``: German TSO day-ahead load forecast minus our own wind
        and solar forecast for DE-LU;
      - ``vre_nordic_south``: our wind + solar forecast summed over SE3, SE4,
        DK1 and DK2.
    Our generation forecasts come from weather runs issued >= 48 h ahead and a
    weather-to-MW mapping fitted on realised generation up to D-2
    (see ``elprisprognos.renewables``). Everything is known at gate closure.
  * Oracle (NOT a valid forecast): the same two inputs built from the TSOs'
    day-ahead wind/solar forecasts, which are published after gate closure.
    It bounds what better wind information could be worth.
  * Test year only (the weather archive starts in March 2024, too late for the
    validation year), compared with Diebold-Mariano tests on daily MAE.
  * Decision rule: the new inputs go live only if the ensemble improves on the
    production ensemble with DM p < 0.05.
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

from elprisprognos.calendar_features import calendar_features  # noqa: E402
from elprisprognos.data import load_matrix  # noqa: E402
from elprisprognos.entsoe_data import load_entsoe  # noqa: E402
from elprisprognos.evaluate import backtest, diebold_mariano, metrics  # noqa: E402
from elprisprognos.models import GBM, LEAR, Ensemble, NaiveDayBefore, NaiveWeekday  # noqa: E402
from elprisprognos.outages import download_nuclear_umm, nuclear_outage_features  # noqa: E402
from elprisprognos.pipeline import NEIGHBOURS, WEATHER_START  # noqa: E402
from elprisprognos.renewables import AREAS, TECHS, _actual, build_res_features  # noqa: E402
from elprisprognos.weather import load_weather  # noqa: E402

TEST = ("2025-12-15", "2026-12-14")
END = "2026-12-16"


def generation_skill(gen: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    """MAE (MW) of our forecast and of the TSO forecast against realised output, test year."""
    rows = []
    s, e = (pd.Timestamp(t).tz_localize("Europe/Stockholm").tz_convert("UTC") for t in TEST)
    for area in AREAS:
        for tech in TECHS:
            col = f"{tech}_{area}"
            if col not in gen:
                continue
            act = _actual(data_dir, "gen", area, tech).resample("1h").mean()
            tso = _actual(data_dir, "tso_fc", area, tech).resample("1h").mean()
            df = pd.concat({"ours": gen[col], "tso": tso, "act": act}, axis=1, sort=True).loc[s:e].dropna()
            rows.append({"series": col, "hours": len(df), "mean_MW": df.act.mean(),
                         "MAE_ours": (df.ours - df.act).abs().mean(),
                         "MAE_tso": (df.tso - df.act).abs().mean(),
                         "corr_ours": df.ours.corr(df.act), "corr_tso": df.tso.corr(df.act)})
    return pd.DataFrame(rows).set_index("series")


def main() -> None:
    data_dir, out = ROOT / "data", ROOT / "reports"
    m = load_matrix("SE3", data_dir)
    days = m.index.append(pd.DatetimeIndex([m.index.max() + pd.Timedelta(days=1)]))
    cal = calendar_features(days)
    nb = {a: load_matrix(a, data_dir) for a in NEIGHBOURS}
    wx = load_weather(WEATHER_START, END, data_dir)
    ent = load_entsoe("2023-01-01", END, data_dir)
    umm = download_nuclear_umm("2022-10-01", END, data_dir)

    daily = cal.join(ent["daily"], how="left")
    for name, mat in nuclear_outage_features(umm, daily.index[daily.index >= "2022-10-01"]).items():
        daily[name] = mat.mean(axis=1).reindex(daily.index)
    daily_umm = daily.drop(columns=[c for c in daily if c.startswith("nuclear_d-2")])
    hourly = {**wx, **ent["hourly"]}
    prices = {**nb, **ent["prices"]}

    res_days = pd.date_range(WEATHER_START, END, freq="D")
    res, gen = build_res_features(res_days, data_dir)
    orc, _ = build_res_features(res_days, data_dir, oracle=True)
    skill = generation_skill(gen, data_dir)
    print("Generation forecasts, test year (MW):\n", skill.round(2).to_string())

    def trio(tag: str, extra: dict) -> list:
        h = {**hourly, **extra}
        lear = LEAR(728, daily_exog=daily_umm, hourly_exog=h, price_exog=prices,
                    name=f"lear_full_umm_wx{tag}")
        gbm = GBM(728, daily_exog=daily_umm, hourly_exog=h, price_exog=prices,
                  name=f"gbm_full_umm_wx{tag}")
        return [lear, gbm, Ensemble([lear, gbm], f"ens_full_umm_wx{tag}")]

    models = [NaiveWeekday(), NaiveDayBefore(), *trio("", {}), *trio("_res", res),
              *trio("_res_oracle", orc)]
    t0 = time.time()
    fc = backtest(models, m, *TEST)
    fc.to_parquet(out / "forecasts_res_test.parquet")
    tbl = metrics(fc)
    print(f"\n== test {TEST} ({time.time() - t0:.0f}s) ==\n", tbl.round(3).to_string())

    dm = {}
    for kind in ("lear", "gbm", "ens"):
        base = f"{kind}_full_umm_wx"
        for tag in ("_res", "_res_oracle"):
            s, p = diebold_mariano(fc, base + tag, base)
            dm[base + tag] = {"vs": base, "MAE": tbl.loc[base + tag, "MAE"],
                              "MAE_base": tbl.loc[base, "MAE"], "dm_stat": s, "p": p}
            print(f"{base + tag:32s} {tbl.loc[base + tag, 'MAE']:.2f} vs {tbl.loc[base, 'MAE']:.2f}"
                  f"  DM {s:+.2f}  p {p:.3f}")

    # where does it matter? error by quartile of German residual load (ours)
    rl = res["res_load_DE"].stack().rename("res_load_DE")
    rl.index.names = ["delivery_day", "hour"]
    f2 = fc.join(rl, on=["delivery_day", "hour"])
    f2["q"] = pd.qcut(f2.res_load_DE, 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"])
    by_q = f2.groupby("q", observed=True).apply(
        lambda d: pd.Series({"price": d.actual.mean(),
                             **{c: (d[c] - d.actual).abs().mean() for c in
                                ("ens_full_umm_wx", "ens_full_umm_wx_res", "ens_full_umm_wx_res_oracle")}}))
    print("\nMAE by quartile of German residual load:\n", by_q.round(2).to_string())

    summary = {"metrics": tbl.round(4).reset_index().to_dict("records"), "dm": dm,
               "generation_skill_MW": skill.round(2).reset_index().to_dict("records"),
               "mae_by_res_load_quartile": by_q.round(3).reset_index().to_dict("records")}
    (out / "summary_res.json").write_text(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
