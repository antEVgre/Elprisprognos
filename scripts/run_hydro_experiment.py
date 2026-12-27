"""Does the Nordic hydro balance reduce the level error of the SE3 forecast?

Usage:
    python scripts/run_hydro_experiment.py

Design (fixed before any price result was seen):
  * Variant ``*_hydro``: the raw reservoir filling of Sweden and Norway (TWh)
    is replaced by the hydro balance from ``elprisprognos.hydro``: deviation of
    each country's filling from its normal for the same week (mean over earlier
    years from 2015), plus the 4-week change of the summed deviation. Same
    publication delay as before (17 days after the week starts). Nothing else
    changes.
  * Validation year, as a first check that can be run cleanly because no
    hydro question has been asked of it: the best no-weather LEAR (calendar,
    neighbour prices, ENTSO-E, nuclear UMMs), raw reservoirs vs hydro balance.
  * Test year, decision: the live day-ahead model (``build_horizon_models(1)``,
    LEAR + LightGBM ensemble), raw vs hydro, re-run side by side on the same
    data. DM test on daily MAE.
  * Exploratory, no decision attached: the live 7-day-ahead model, where
    information about the coming price level should matter most.
  * Decision rule: the hydro balance replaces the raw reservoir levels in the
    live day-ahead model only if its ensemble beats the live ensemble on the
    test year with DM p < 0.05. Horizons 2-7 change only after their own test.
  * Reported besides MAE: bias (mean error, the "level error" this is meant
    to reduce), overall and by quarter.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elprisprognos.calendar_features import calendar_features  # noqa: E402
from elprisprognos.data import load_matrix  # noqa: E402
from elprisprognos.entsoe_data import load_entsoe  # noqa: E402
from elprisprognos.evaluate import backtest, diebold_mariano, metrics  # noqa: E402
from elprisprognos.hydro import download_reservoir_history, hydro_balance_features  # noqa: E402
from elprisprognos.models import LEAR, Ensemble, NaiveWeekday  # noqa: E402
from elprisprognos.outages import download_nuclear_umm, nuclear_outage_features  # noqa: E402
from elprisprognos.pipeline import NEIGHBOURS, build_horizon_models  # noqa: E402

VALIDATION = ("2024-12-15", "2025-12-14")
TEST = ("2025-12-15", "2026-12-14")
END = "2026-12-16"


def validation_models(data_dir: Path):
    m = load_matrix("SE3", data_dir)
    days = m.index.append(pd.DatetimeIndex([m.index.max() + pd.Timedelta(days=1)]))
    cal = calendar_features(days)
    nb = {a: load_matrix(a, data_dir) for a in NEIGHBOURS}
    ent = load_entsoe("2023-01-01", END, data_dir)
    umm = download_nuclear_umm("2022-10-01", END, data_dir)
    daily = cal.join(ent["daily"], how="left")
    for name, mat in nuclear_outage_features(umm, daily.index[daily.index >= "2022-10-01"]).items():
        daily[name] = mat.mean(axis=1).reindex(daily.index)
    daily = daily.drop(columns=[c for c in daily if c.startswith("nuclear_d-2")])
    daily_hydro = daily.drop(columns=[c for c in daily if c.startswith("reservoir")]) \
        .join(hydro_balance_features(daily.index, data_dir))
    prices = {**nb, **ent["prices"]}
    kw = dict(hourly_exog=ent["hourly"], price_exog=prices)
    return m, [NaiveWeekday(),
               LEAR(728, daily_exog=daily, name="lear_cal_nb_ent_umm", **kw),
               LEAR(728, daily_exog=daily_hydro, name="lear_cal_nb_ent_umm_hydro", **kw)]


def horizon_models(h: int, data_dir: Path):
    then = None if h == 1 else "none"     # the 2-7 day models had no wind/solar inputs at the time
    m, base = build_horizon_models(h, data_dir=data_dir, reservoir="raw", renewables=then)
    _, hyd = build_horizon_models(h, data_dir=data_dir, reservoir="hydro", renewables=then)
    pick = lambda ms, k: next(x for x in ms if x.name.startswith(k))  # noqa: E731
    models = [pick(base, "naive_last"), pick(base, "mean_last")]
    for ms in (base, hyd):
        lear, gbm = pick(ms, "lear"), pick(ms, "gbm")
        models += [lear, gbm, Ensemble([lear, gbm], lear.name.replace("lear", "ens"))]
    return m, models


def report(fc: pd.DataFrame, label: str, pairs: list[tuple[str, str]], ref: str) -> dict:
    tbl = metrics(fc, reference=ref)
    print(f"\n== {label} ==\n", tbl.round(3).to_string())
    q = fc.assign(q=pd.PeriodIndex(fc.delivery_day, freq="Q").astype(str))
    out = {"metrics": tbl.round(4).reset_index().to_dict("records"), "dm": {}, "by_quarter": {}}
    for a, b in pairs:
        s, p = diebold_mariano(fc, a, b)
        out["dm"][f"{a} vs {b}"] = {"MAE": tbl.loc[a, "MAE"], "MAE_ref": tbl.loc[b, "MAE"],
                                    "bias": tbl.loc[a, "bias"], "bias_ref": tbl.loc[b, "bias"],
                                    "dm_stat": s, "p": p}
        print(f"{a:34s} {tbl.loc[a, 'MAE']:.2f} (bias {tbl.loc[a, 'bias']:+.2f}) vs "
              f"{b:28s} {tbl.loc[b, 'MAE']:.2f} (bias {tbl.loc[b, 'bias']:+.2f})  DM {s:+.2f}  p {p:.3f}")
        byq = q.groupby("q").apply(lambda d: pd.Series({
            "price": d.actual.mean(),
            f"MAE {b}": (d[b] - d.actual).abs().mean(), f"MAE {a}": (d[a] - d.actual).abs().mean(),
            f"bias {b}": (d[b] - d.actual).mean(), f"bias {a}": (d[a] - d.actual).mean()}))
        print(byq.round(2).to_string())
        out["by_quarter"][a] = byq.round(3).reset_index().to_dict("records")
    return out


def main() -> None:
    data_dir, out = ROOT / "data", ROOT / "reports"
    download_reservoir_history(data_dir)
    summary = {}

    t0 = time.time()
    m, models = validation_models(data_dir)
    fc = backtest(models, m, *VALIDATION)
    fc.to_parquet(out / "forecasts_hydro_validation.parquet")
    summary["validation"] = report(fc, f"validation {VALIDATION} ({time.time() - t0:.0f}s)",
                                   [("lear_cal_nb_ent_umm_hydro", "lear_cal_nb_ent_umm")],
                                   "naive_weekday")

    for h in (1, 7):
        t0 = time.time()
        m, models = horizon_models(h, data_dir)
        fc = backtest(models, m, *TEST, horizon=h)
        fc.to_parquet(out / f"forecasts_hydro_h{h}_test.parquet")
        pairs = [(f"{k}_h{h}_hydro", f"{k}_h{h}") for k in ("ens", "lear", "gbm")]
        ref = "naive_last_known" if h == 1 else "mean_last_7_known"
        summary[f"test_h{h}"] = report(fc, f"test h={h} {TEST} ({time.time() - t0:.0f}s)", pairs, ref)
        (out / "summary_hydro.json").write_text(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
