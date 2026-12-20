"""Do announced transmission outages around SE3 reduce the spike errors of the forecast?

Usage:
    python scripts/run_transmission_experiment.py            # everything (~1 h on 4 cores)
    python scripts/run_transmission_experiment.py --only-h7  # resume: 7-day test only

Design (fixed before any price result was seen):
  * Inputs: four hourly series of announced capacity reductions (MW) from the
    TSOs' REMIT outage messages, as known at 11:00 CET on D-h
    (``elprisprognos.transmission``): the SE2->SE3 cut, other imports into
    SE3, exports out of SE3, and SE4's links to the continent and Baltics.
    Added on top of the existing inputs; nothing else changes.
  * Validation year, a first check on a year no transmission question has
    been asked of: the best no-weather LEAR (calendar, neighbour prices,
    ENTSO-E, nuclear UMMs), with and without the four series.
  * Test year, decision: the live day-ahead model (``build_horizon_models(1)``,
    LEAR + LightGBM ensemble), with and without, re-run side by side on the
    same data. DM test on daily MAE.
  * Decision rule: the transmission inputs go into the live day-ahead model
    only if its ensemble beats the live ensemble on the test year with
    DM p < 0.05.
  * Diagnostics, reported but not part of the rule: MAE and bias in the 5 %
    of hours with the highest actual price (the spikes this is meant to catch)
    and on days with / without an announced SE2->SE3 reduction.
  * Exploratory, no decision attached: the 7-day-ahead model (outages are
    announced weeks in advance, so the signal exists at every horizon).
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
from elprisprognos.models import LEAR, Ensemble, NaiveWeekday  # noqa: E402
from elprisprognos.outages import download_nuclear_umm, nuclear_outage_features  # noqa: E402
from elprisprognos.pipeline import NEIGHBOURS, build_horizon_models  # noqa: E402
from elprisprognos.transmission import download_transmission_umm, transmission_features  # noqa: E402

VALIDATION = ("2024-12-15", "2025-12-14")
TEST = ("2025-12-15", "2026-12-14")
END = "2026-12-16"
UMM_START = "2022-10-01"


def validation_models(data_dir: Path):
    m = load_matrix("SE3", data_dir)
    days = m.index.append(pd.DatetimeIndex([m.index.max() + pd.Timedelta(days=1)]))
    cal = calendar_features(days)
    nb = {a: load_matrix(a, data_dir) for a in NEIGHBOURS}
    ent = load_entsoe("2023-01-01", END, data_dir)
    umm = download_nuclear_umm(UMM_START, END, data_dir)
    daily = cal.join(ent["daily"], how="left")
    for name, mat in nuclear_outage_features(umm, daily.index[daily.index >= UMM_START]).items():
        daily[name] = mat.mean(axis=1).reindex(daily.index)
    daily = daily.drop(columns=[c for c in daily if c.startswith("nuclear_d-2")])
    tx = download_transmission_umm(UMM_START, END, data_dir)
    tx_feat = {k: v.reindex(daily.index) for k, v in
               transmission_features(tx, daily.index[daily.index >= UMM_START]).items()}
    prices = {**nb, **ent["prices"]}
    return m, [NaiveWeekday(),
               LEAR(728, daily_exog=daily, hourly_exog=ent["hourly"], price_exog=prices,
                    name="lear_cal_nb_ent_umm"),
               LEAR(728, daily_exog=daily, hourly_exog={**ent["hourly"], **tx_feat},
                    price_exog=prices, name="lear_cal_nb_ent_umm_tx")], tx_feat


def horizon_models(h: int, data_dir: Path):
    m, base = build_horizon_models(h, data_dir=data_dir)
    _, txm = build_horizon_models(h, data_dir=data_dir, transmission=True)
    pick = lambda ms, k: next(x for x in ms if x.name.startswith(k))  # noqa: E731
    models = [pick(base, "naive_last"), pick(base, "mean_last")]
    for ms in (base, txm):
        lear, gbm = pick(ms, "lear"), pick(ms, "gbm")
        models += [lear, gbm, Ensemble([lear, gbm], lear.name.replace("lear", "ens"))]
    return m, models


def diagnostics(fc: pd.DataFrame, a: str, b: str, se2: pd.DataFrame) -> dict:
    """MAE / bias in spike hours and on days with an announced SE2->SE3 reduction."""
    spike = fc.actual >= fc.actual.quantile(0.95)
    red_days = se2.index[(se2 > 0).any(axis=1)]
    red = fc.delivery_day.isin(red_days)
    out = {}
    for label, mask in [("all", np.ones(len(fc), bool)), ("top5%_price", spike),
                        ("SE2-SE3_reduced_days", red), ("no_SE2-SE3_reduction", ~red)]:
        d = fc[mask]
        out[label] = {"n_hours": int(mask.sum()), "price": d.actual.mean()}
        for k in (b, a):
            e = d[k] - d.actual
            out[label][f"MAE {k}"], out[label][f"bias {k}"] = e.abs().mean(), e.mean()
    print(pd.DataFrame(out).T.round(2).to_string())
    return out


def report(fc: pd.DataFrame, label: str, pairs: list[tuple[str, str]], ref: str,
           se2: pd.DataFrame) -> dict:
    tbl = metrics(fc, reference=ref)
    print(f"\n== {label} ==\n", tbl.round(3).to_string())
    out = {"metrics": tbl.round(4).reset_index().to_dict("records"), "dm": {}, "diagnostics": {}}
    for a, b in pairs:
        s, p = diebold_mariano(fc, a, b)
        out["dm"][f"{a} vs {b}"] = {"MAE": tbl.loc[a, "MAE"], "MAE_ref": tbl.loc[b, "MAE"],
                                    "bias": tbl.loc[a, "bias"], "bias_ref": tbl.loc[b, "bias"],
                                    "dm_stat": s, "p": p}
        print(f"{a:30s} {tbl.loc[a, 'MAE']:.2f} (bias {tbl.loc[a, 'bias']:+.2f}) vs "
              f"{b:26s} {tbl.loc[b, 'MAE']:.2f} (bias {tbl.loc[b, 'bias']:+.2f})  DM {s:+.2f}  p {p:.3f}")
        out["diagnostics"][a] = diagnostics(fc, a, b, se2)
    return out


def main() -> None:
    data_dir, out = ROOT / "data", ROOT / "reports"
    only_h7 = "--only-h7" in sys.argv
    path = out / "summary_transmission.json"
    summary = json.loads(path.read_text()) if only_h7 else {}

    if only_h7:
        _, _, tx_feat = validation_models(data_dir)
        run_test(summary, (7,), tx_feat["tx_red_SE2_SE3"], data_dir, out, path)
        return

    t0 = time.time()
    m, models, tx_feat = validation_models(data_dir)
    se2 = tx_feat["tx_red_SE2_SE3"]
    fc = backtest(models, m, *VALIDATION)
    fc.to_parquet(out / "forecasts_tx_validation.parquet")
    summary["validation"] = report(fc, f"validation {VALIDATION} ({time.time() - t0:.0f}s)",
                                   [("lear_cal_nb_ent_umm_tx", "lear_cal_nb_ent_umm")],
                                   "naive_weekday", se2)
    path.write_text(json.dumps(summary, indent=2, default=str))
    run_test(summary, (1, 7), se2, data_dir, out, path)


def run_test(summary: dict, horizons, se2: pd.DataFrame, data_dir: Path, out: Path,
             path: Path) -> None:
    for h in horizons:
        t0 = time.time()
        m, models = horizon_models(h, data_dir)
        fc = backtest(models, m, *TEST, horizon=h)
        fc.to_parquet(out / f"forecasts_tx_h{h}_test.parquet")
        pairs = [(f"{k}_h{h}_tx", f"{k}_h{h}") for k in ("ens", "lear", "gbm")]
        ref = "naive_last_known" if h == 1 else "mean_last_7_known"
        summary[f"test_h{h}"] = report(fc, f"test h={h} {TEST} ({time.time() - t0:.0f}s)",
                                       pairs, ref, se2)
        path.write_text(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
