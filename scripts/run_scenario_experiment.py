"""How uncertain is a battery's daily profit? Price scenarios for the whole day.

Usage (after run_quarter_bands_experiment.py):
    python scripts/run_scenario_experiment.py --validation   # validation half only
    python scripts/run_scenario_experiment.py                # both halves, figure

Design, fixed before the test half was run
------------------------------------------
Same halves, 15-minute point forecast, 182-day window and battery (1 MW / 2 MWh) as before. The plan
is made on the point forecast and is not changed; only the forecast of its profit is judged. The
methods are described in ``elprisprognos.scenarios``. The scenario method with the lowest pinball loss
of the daily profit on the validation half is tested.

Decision rules for the test half; the profit range is published only if both hold:
  1. Lower pinball loss of the daily profit than ``independent``, which is what adding up the published
     bands amounts to (DM test on days, Newey-West, p < 0.05).
  2. Honest coverage: the 50 % range holds 40-60 % and the 90 % range 85-95 % of the days. Wider than
     for the bands, because there is one profit per day: with 182 days the standard error of
     a perfect method's coverage is 3.7 and 2.2 percentage points.
Also reported, not rules: the comparison with ``history``, which needs no scenarios; the variogram
score of the price paths; other batteries.

Outcome of the validation half: ``copula``, pinball 20.02 EUR against 21.76 for ``independent``, whose
90 % range held only 56 % of the days. ``schaake`` (20.07) and ``paths`` (20.08) are practically as good, and
``history`` (20.37) is not significantly worse (p = 0.24).

Caveat: at the start of the validation half the errors only go back to November 2025.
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

from elprisprognos.battery import Battery, optimise  # noqa: E402
from elprisprognos.data import load_matrix  # noqa: E402
from elprisprognos.probabilistic import QUANTILES, interval_metrics, pinball  # noqa: E402
from elprisprognos.quarter_bands import WINDOW  # noqa: E402
from elprisprognos.quarters import quarter_matrix  # noqa: E402
from elprisprognos.scenarios import (METHODS, day_scenarios, history_quantiles, plan_profit,  # noqa: E402
                                     profit_quantiles, variogram_score)
from elprisprognos.spikes import dm_daily  # noqa: E402

PERIODS = {"validation": ("2025-12-15", "2026-06-14"), "test": ("2026-06-15", "2026-12-14")}
QCOLS = [f"q{t:.2f}" for t in QUANTILES]
BASE, DIRECT = "independent", "history"
BATTERIES = {"1 MW / 2 MWh": Battery(), "1 h battery (1 MWh)": Battery(energy=1.0),
             "4 h battery (4 MWh)": Battery(energy=4.0), "wear 30 EUR/MWh": Battery(wear=30.0)}


def plans(points: pd.DataFrame, b: Battery) -> pd.DataFrame:
    """Volumes per quarter (day x 96), planned on the 15-minute forecast."""
    v = Parallel(n_jobs=-1, batch_size=16)(delayed(optimise)(p, b, 0.25) for p in points.to_numpy())
    return pd.DataFrame(v, points.index)


def forecast_day(day, m, quarters, points, volumes: dict, methods) -> tuple[dict, dict]:
    """({(battery, method): profit quantiles}, {method: variogram score}) for one delivery day."""
    past = pd.date_range(end=day - pd.Timedelta(days=1), periods=WINDOW)
    qp = points.index.intersection(past)
    actual, point = quarters.loc[qp].to_numpy(), points.loc[qp].to_numpy()
    new = points.loc[day].to_numpy()
    q, vs = {}, {}
    for k in methods:
        x = day_scenarios(k, m.reindex(past).to_numpy(), actual, point, new)
        vs[k] = variogram_score(x, quarters.loc[day].to_numpy())
        for name, v in volumes.items():
            q[name, k] = profit_quantiles(v.loc[day].to_numpy(), x, BATTERIES[name])
    for name, v in volumes.items():
        w, b = v.loc[qp].to_numpy(), BATTERIES[name]
        planned = np.array([plan_profit(i, j, b) for i, j in zip(w, point)])
        real = np.array([plan_profit(i, j, b) for i, j in zip(w, actual)])
        q[name, DIRECT] = history_quantiles(planned, real, float(plan_profit(v.loc[day].to_numpy(), new, b)))
    return q, vs


def score(q: dict[str, pd.DataFrame], vs: pd.DataFrame) -> pd.DataFrame:
    loss = {k: pinball(b) for k, b in q.items()}
    rows = {}
    for k, b in q.items():
        r = {c: v for c, v in interval_metrics(b).items() if not c.startswith("kupiec")}
        r["below5"], r["above95"] = (b.actual < b["q0.05"]).mean(), (b.actual > b["q0.95"]).mean()
        r["variogram"] = vs[k].mean() if k in vs else np.nan
        for ref in (BASE, DIRECT):
            r[f"p_vs_{ref}"] = dm_daily(loss[k], loss[ref])[1] if k != ref else np.nan
        rows[k] = r
    return pd.DataFrame(rows).T


def plot(q: dict, chosen: str, path: Path) -> None:
    """Left: every test day's profit against its range. Right: calibration."""
    blue, orange, ink, grey = "#257de0", "#f47230", "#191919", "#b8b8b8"
    b = q[chosen]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1.7, 1]})
    ax.fill_between(b.index, b["q0.05"], b["q0.95"], step="mid", color=blue, alpha=0.18, lw=0, label="90 % range")
    ax.fill_between(b.index, b["q0.25"], b["q0.75"], step="mid", color=blue, alpha=0.38, lw=0, label="50 % range")
    out = ~b.actual.between(b["q0.05"], b["q0.95"])
    ax.plot(b.index[~out], b.actual[~out], "o", ms=2.6, color=ink, label="actual profit")
    ax.plot(b.index[out], b.actual[out], "o", ms=3.6, color=orange, label="outside the 90 % range")
    ax.axhline(0, color=grey, lw=0.8)
    ax.set_xlim(b.index[0], b.index[-1])
    ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator())
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
    ax.set_ylabel("EUR per day")
    ax.set_title("Test half: daily profit, 1 MW / 2 MWh, range set the day before", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    bx.plot([0, 100], [0, 100], color=grey, lw=1, label="perfect")
    for k, c in ((BASE, orange), (chosen, blue)):
        bx.plot(QUANTILES * 100, [(q[k].actual <= q[k][c_]).mean() * 100 for c_ in QCOLS], "o-", ms=3.5,
                lw=1.5, color=c, label=k)
    bx.set(xlim=(0, 100), ylim=(0, 100), xlabel="Forecast quantile, %", ylabel="Days below it, %")
    bx.set_title("Calibration", fontsize=10, loc="left")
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
    points = pd.read_parquet(out / "forecasts_quarters_points.parquet")
    quarters = quarters.loc[points.index]
    volumes = {name: plans(points, b) for name, b in BATTERIES.items()}
    summary = {}
    for period in ["validation"] if "--validation" in sys.argv else PERIODS:
        days = points.loc[slice(*PERIODS[period])].index
        res = Parallel(n_jobs=-1)(delayed(forecast_day)(d, m, quarters, points, volumes, METHODS) for d in days)
        vs = pd.DataFrame([r[1] for r in res], days)
        tables, q = {}, {}
        for name, b in BATTERIES.items():
            real = [float(plan_profit(volumes[name].loc[d].to_numpy(), quarters.loc[d].to_numpy(), b)) for d in days]
            q[name] = {}
            for k in (*METHODS, DIRECT):
                q[name][k] = pd.DataFrame([r[0][name, k] for r in res], days, QCOLS)
                q[name][k].insert(0, "actual", real)
            tables[name] = score(q[name], vs)
        main_battery = next(iter(BATTERIES))
        t = tables[main_battery]
        if period == "validation":
            chosen = t.pinball.drop([BASE, DIRECT]).idxmin()
        b = q[main_battery][chosen]
        month = b.index.to_period("M").astype(str)
        by_month = pd.DataFrame({"profit": b.actual.groupby(month).mean(), "width90": (b["q0.95"] - b["q0.05"]).groupby(month).mean(),
                                 "cover50": b.actual.between(b["q0.25"], b["q0.75"]).groupby(month).mean(),
                                 "cover90": b.actual.between(b["q0.05"], b["q0.95"]).groupby(month).mean()})
        others = pd.DataFrame({name: {"pinball": x.pinball[chosen], "pinball_independent": x.pinball[BASE],
                                      "p": x.loc[chosen, f"p_vs_{BASE}"], "cover50": x.cover50[chosen],
                                      "cover90": x.cover90[chosen], "cover90_independent": x.cover90[BASE]}
                               for name, x in tables.items()}).T
        print(f"\n== {period}: {len(days)} days, chosen on validation: {chosen} ==")
        print(f"mean profit {b.actual.mean():.1f} EUR/day, median forecast {b['q0.50'].mean():.1f}")
        print(t.round(4).to_string(), "\n", by_month.round(2).to_string(), "\n", others.round(3).to_string(), flush=True)
        summary[period] = {"days": len(days), "chosen": chosen, "mean_profit": round(b.actual.mean(), 2),
                           "mean_median_forecast": round(b["q0.50"].mean(), 2),
                           "methods": json.loads(t.round(4).to_json(orient="index")),
                           "by_month": by_month.round(3).to_dict("index"), "batteries": others.round(4).to_dict("index")}
    if "test" in summary:
        r = t.loc[chosen]
        summary["rules"] = {"lower_pinball": bool(r.pinball < t.pinball[BASE] and r[f"p_vs_{BASE}"] < 0.05),
                            "coverage": bool(0.40 <= r.cover50 <= 0.60 and 0.85 <= r.cover90 <= 0.95)}
        print("\nrules:", summary["rules"])
        (out / "summary_scenarios.json").write_text(json.dumps(summary, indent=2))
        plot(q[main_battery], chosen, out / "battery_scenarios.png")


if __name__ == "__main__":
    main()
