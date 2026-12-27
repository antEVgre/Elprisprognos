"""Do uncertainty bands that react faster to a restless market beat the 182-day window?

Usage (after run_spike_experiment.py and run_quarter_bands_experiment.py):
    python scripts/run_adaptive_bands_experiment.py --validation   # choose the settings
    python scripts/run_adaptive_bands_experiment.py                # test year, figure
    python scripts/run_adaptive_bands_experiment.py --live         # follow-up on live forecasts

Design, fixed before anything was run on the test year
------------------------------------------------------
Why: in the test year the 90 % band per quarter held 82 % of the prices in September 2026 and 98 % in
November. The question therefore comes from the test year; the choice of settings does not.

Candidates (``elprisprognos.adaptive``): shorter windows, weights that favour fresh errors, scaling by
the recent error size, bands that track their own misses, and combinations; 31 including
the live one. The combinations were added after a first look at the single settings on the validation year.
The one with the lowest pinball loss for the day-ahead hours of the validation year 2024-12-15 ..
2025-12-14 is tested. The same settings are used for every product, without tuning again.

Outcome of the validation year: fresh errors count more (half-life 30 days) and all errors are scaled
by the recent error size (half-life 5 days). Pinball 5.413 against 5.548 for the live bands (-2.4 %). The
settings around it do nearly as well (5.41-5.45), so the exact numbers matter little.

Decision rules, one decision for the day-ahead bands and one for days 2-7. New bands go live only if all hold:
  1. Lower pinball loss than the live bands, DM p < 0.05 (daily means, Newey-West). Day-ahead: the hours of
     the test year. Days 2-7: one pooled test, the daily difference averaged over the six horizons.
  2. The monthly coverage of the 90 % band is closer to 90 % (mean absolute distance over the months).
  3. Honest coverage: the 50 % band holds 45-55 % and the 90 % band 85-95 %, for days 2-7 on average.
For day-ahead, the 15-minute bands must also have a lower pinball loss and pass rule 2 on their test half
(2026-06-15 .. 2026-12-14). They are half as long and get no significance test of their own.
Also reported, not rules: each ingredient on its own, and the coverage on restless and calm days.

Caveats: the point forecasts were chosen on this test year. On the validation year the LEAR member has no
weather inputs, and days 2-7 have no validation data, so they rely on settings chosen for day-ahead.

Outcome of the test year: rule 1 fails for both decisions (day-ahead -1.3 %, p = 0.17; days 2-7 +0.7 %,
p = 0.58), rules 2 and 3 hold. The live bands are unchanged.

Follow-up (``--live``), fixed 2026-12-27 with four settled live days: scaling by the recent error size *alone* was best on the test year
(-1.5 %, p = 0.047), but choosing it there would be tuning on the test year. It gets a test of its own on live
forecasts. It replaces the day-ahead bands if, after at least 90 settled live days, it has both a lower
pinball loss and a monthly 90 % coverage closer to 90 % than the bands with equal weights. No significance is
required, because 90 days are too few to show a difference of this size; the test year is the other half of
the evidence. Nothing extra needs storing: the bands follow from the stored point forecasts and the prices.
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

from elprisprognos.adaptive import Bands, bands  # noqa: E402
from elprisprognos.data import load_matrix  # noqa: E402
from elprisprognos.live_eval import live_only  # noqa: E402
from elprisprognos.probabilistic import QUANTILES, dm_pinball, interval_metrics, pinball  # noqa: E402
from elprisprognos.quarters import quarter_matrix  # noqa: E402
from elprisprognos.spikes import dm_daily  # noqa: E402

VALIDATION = ("2024-12-15", "2025-12-14")
TEST, TEST_QUARTERS = ("2025-12-15", "2026-12-14"), PERIODS["test"]
LIVE = "182 days, equal weights (live)"
CANDIDATES = {
    LIVE: Bands(),
    **{f"last {d} days": Bands(window=d) for d in (30, 60, 90, 120)},
    **{f"weighted, half-life {d}": Bands(half_life=d) for d in (5, 10, 15, 30, 60, 120)},
    **{f"error size, half-life {d}": Bands(size_half_life=d) for d in (5, 10, 20, 40)},
    **{f"tracked, step {g}": Bands(step=g) for g in (0.01, 0.02, 0.05, 0.1)},
    **{f"weighted {d} + tracked {g}": Bands(half_life=d, step=g) for d in (15, 30, 60) for g in (0.02, 0.05)},
    **{f"weighted {d} + error size {z}": Bands(half_life=d, size_half_life=z) for d in (15, 30, 60) for z in (5, 10)},
}
CHOSEN = "weighted 30 + error size 5"        # lowest pinball loss on the validation year
REPORTED = [LIVE, "last 90 days", "weighted, half-life 30", "error size, half-life 5", "tracked, step 0.05", CHOSEN]
QCOLS = [f"q{t:.2f}" for t in QUANTILES]


def long_bands(m: pd.DataFrame, actual: pd.DataFrame, point: pd.DataFrame, spec: Bands, start: str,
               end: str, horizon: int = 1) -> pd.DataFrame:
    """Bands for the delivery days start..end that have a forecast and a price: one row per hour or
    quarter with delivery_day, actual, q0.05 .. q0.95. ``actual`` and ``point``: days x 24k columns."""
    days = pd.date_range(point.index.min(), end)
    a, p = (x.reindex(days).to_numpy(dtype=float).reshape(len(days), 24, -1) for x in (actual, point))
    first = days.get_loc(pd.Timestamp(start))
    q = bands(m.reindex(days).to_numpy(), a, p, spec, horizon=horizon, first=first)[first:]
    out = pd.DataFrame(q.reshape(-1, len(QCOLS)), columns=QCOLS)
    out.insert(0, "actual", a[first:].ravel())
    out.insert(0, "delivery_day", np.repeat(days[first:], a[0].size))
    return out.dropna().reset_index(drop=True)


def monthly(q: pd.DataFrame, lo: str = "q0.05", hi: str = "q0.95") -> pd.Series:
    return q.actual.between(q[lo], q[hi]).groupby(q.delivery_day.dt.to_period("M").astype(str)).mean()


def table(qs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per method. ``swing90``: mean distance of the monthly 90 % coverage from 90 %.
    ``jump``: median day-to-day change of the 90 % width, in per cent."""
    rows = {}
    for k, q in qs.items():
        r = {c: v for c, v in interval_metrics(q).items() if not c.startswith("kupiec")}
        r["swing90"] = (monthly(q) - 0.9).abs().mean()
        r["swing50"] = (monthly(q, "q0.25", "q0.75") - 0.5).abs().mean()
        width = (q["q0.95"] - q["q0.05"]).groupby(q.delivery_day).mean()
        r["jump"] = 100 * np.log(width).diff().abs().median()
        r["p_vs_live"] = dm_pinball(q, qs[LIVE])[1] if k != LIVE else np.nan
        rows[k] = r
    return pd.DataFrame(rows).T


def run(m, actual, point, period, horizon=1, names=REPORTED) -> dict[str, pd.DataFrame]:
    jobs = (delayed(long_bands)(m, actual, point, CANDIDATES[k], *period, horizon) for k in names)
    return dict(zip(names, Parallel(n_jobs=-1)(jobs)))


def restless(m: pd.DataFrame, point: pd.DataFrame, q: pd.DataFrame) -> pd.Series:
    """Per row of ``q``: mean absolute error of the last 14 known days over that of the last 182,
    in quarters of the days (0 = calmest, 3 = most restless). Known before gate closure."""
    e = (m.reindex(point.index) - point).abs().mean(axis=1).shift(1)
    ratio = (e.rolling(14).mean() / e.rolling(182).mean()).loc[q.delivery_day.unique()]
    return q.delivery_day.map(pd.qcut(ratio, 4, labels=False))


def plot(q: dict[str, pd.DataFrame], path: Path) -> None:
    """Coverage of the 90 % band over the last 30 days, and its mean width, live against new."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True)
    for k, c, label in ((LIVE, "#f47230", "182 days, equal weights"), (CHOSEN, "#257de0", "faster bands")):
        d = q[k].assign(hit=100.0 * q[k].actual.between(q[k]["q0.05"], q[k]["q0.95"]), width=q[k]["q0.95"] - q[k]["q0.05"])
        d = d.groupby("delivery_day")[["hit", "width"]].mean().rolling(30).mean()
        axes[0].plot(d.index, d.hit, color=c, lw=1.7, label=label)
        axes[1].plot(d.index, d.width, color=c, lw=1.7)
    axes[0].axhline(90, color="#8a8a8a", lw=1, ls="--")
    axes[0].set_ylabel("Hours inside the 90 % band, %")
    axes[1].set_ylabel("Width of the 90 % band, EUR/MWh")
    axes[1].set_ylim(0)
    axes[0].legend(frameon=False, fontsize=9)
    axes[0].set_title("SE3 day-ahead, test year, mean of the last 30 days", fontsize=10, loc="left")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


FOLLOW_UP, FOLLOW_UP_DAYS = "error size, half-life 5", 90


def live_check(m: pd.DataFrame) -> None:
    """The follow-up test on day-ahead forecasts that were finished before gate closure."""
    fc = pd.read_parquet(ROOT / "live" / "forecasts.parquet")
    fc = fc[(fc.horizon == 1) & (fc.delivery_day <= m.index.max())]
    days = live_only(fc).delivery_day.unique()
    if not len(days):
        print("no settled live days yet")
        return
    point = fc.pivot(index="delivery_day", columns="hour", values="point")
    q = run(m, m, point, (min(days), max(days)), names=[LIVE, FOLLOW_UP])
    t = table({k: v[v.delivery_day.isin(days)] for k, v in q.items()})
    new, old = t.loc[FOLLOW_UP], t.loc[LIVE]
    print(f"{len(days)} settled live days of {FOLLOW_UP_DAYS}\n{t.drop(columns='p_vs_live').round(3).to_string()}")
    if len(days) >= FOLLOW_UP_DAYS:
        print("switch:", bool(new.pinball < old.pinball and new.swing90 < old.swing90))


def main() -> None:
    out = ROOT / "reports"
    m = load_matrix("SE3", ROOT / "data")
    if "--live" in sys.argv:
        live_check(m)
        return
    hourly = hourly_forecasts(out)
    t = table(run(m, m, hourly, VALIDATION, names=list(CANDIDATES)))
    print(f"== validation, day-ahead hours ==\n{t.round(4).to_string()}", flush=True)
    if t.pinball.idxmin() != CHOSEN:
        raise RuntimeError(f"validation now favours {t.pinball.idxmin()}, not {CHOSEN}")
    summary = {"chosen": CHOSEN, "validation": json.loads(t.round(4).to_json(orient="index"))}
    if "--validation" in sys.argv:
        return

    # --- day-ahead: hours, then quarters ---------------------------------------------------------
    quarters = quarter_matrix(pd.read_parquet(ROOT / "data" / "prices_SE3_raw.parquet").iloc[:, 0])
    points = pd.read_parquet(out / "forecasts_quarters_points.parquet")
    points.columns = quarters.columns
    tables, months = {}, {}
    for name, args in {"hours": (m, m, hourly, TEST), "quarters": (m, quarters, points, TEST_QUARTERS)}.items():
        q = run(*args)
        tables[name] = table(q)
        months[name] = pd.DataFrame({k: monthly(q[k]) for k in (LIVE, CHOSEN)})
        print(f"\n== test, {name} ==\n{tables[name].round(4).to_string()}\n{months[name].round(3).to_string()}", flush=True)
        if name == "hours":
            state = restless(m, hourly, q[LIVE])
            calm = pd.DataFrame({f"{k}: {c}": v for k in (LIVE, CHOSEN) for c, v in {
                "cover90": q[k].actual.between(q[k]["q0.05"], q[k]["q0.95"]).groupby(state).mean(),
                "pinball": pinball(q[k]).groupby(state).mean()}.items()})
            print("\nby restlessness, calmest to most restless quarter of the days\n", calm.round(3).to_string())
            plot(q, out / "adaptive_bands.png")
            summary["restlessness"] = json.loads(calm.round(4).to_json(orient="index"))

    # --- days 2-7 --------------------------------------------------------------------------------
    seed = pd.read_parquet(ROOT / "seed" / "backtest_horizons.parquet")
    losses, swings = {k: [] for k in REPORTED}, {}
    for h, g in seed.groupby("horizon"):
        q = run(m, m, g.pivot(index="delivery_day", columns="hour", values="point"), TEST, h)
        tables[f"day {h}"] = table(q)
        swings[h] = pd.DataFrame({k: monthly(q[k]) for k in (LIVE, CHOSEN)})
        for k in REPORTED:
            losses[k].append(pinball(q[k]).groupby(q[k].delivery_day).mean())
        print(f"\n== test, day {h} ==\n{tables[f'day {h}'].round(4).to_string()}", flush=True)
    pooled = {k: pd.concat(v, axis=1).dropna().mean(axis=1) for k, v in losses.items()}
    ahead = pd.concat([tables[f"day {h}"] for h in swings]).groupby(level=0, sort=False).mean()
    ahead["p_vs_live"] = [np.nan if k == LIVE else dm_daily(pooled[k], pooled[LIVE])[1] for k in ahead.index]
    tables["days 2-7"] = ahead
    print(f"\n== test, days 2-7 pooled ==\n{ahead.round(4).to_string()}")
    print(pd.concat(swings).groupby(level=1).mean().round(3).to_string())

    def rules(t: pd.DataFrame, significant: bool = True) -> dict[str, bool]:
        new, old = t.loc[CHOSEN], t.loc[LIVE]
        return {"lower_pinball": bool(new.pinball < old.pinball and (new.p_vs_live < 0.05 or not significant)),
                "steadier_coverage": bool(new.swing90 < old.swing90),
                "honest_coverage": bool(0.45 <= new.cover50 <= 0.55 and 0.85 <= new.cover90 <= 0.95)}
    r = {"day-ahead, hours": rules(tables["hours"]), "days 2-7": rules(ahead)}
    r["day-ahead, quarters"] = {k: v for k, v in rules(tables["quarters"], False).items() if k != "honest_coverage"}
    summary |= {"test": {k: json.loads(t.round(4).to_json(orient="index")) for k, t in tables.items()},
                "months": {k: json.loads(t.round(3).to_json(orient="index")) for k, t in months.items()}, "rules": r}
    print("\nrules:", json.dumps(r, indent=2))
    (out / "summary_adaptive_bands.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
