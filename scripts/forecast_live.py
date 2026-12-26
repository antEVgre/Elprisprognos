"""Daily live forecast for the next 7 days, then rebuild the dashboard.

Usage:
    python scripts/forecast_live.py                 # issue today: tomorrow .. +7 days
    python scripts/forecast_live.py --issue-day 2026-12-16 --no-update
    python scripts/forecast_live.py --seed          # (re)initialise live/ from the backtest
    python scripts/forecast_live.py --actuals-only  # after ~13:00: add the published prices

Run it before 12:00 CET; forecasts issued later are stored as "backfill" and
are kept out of the live track record.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elprisprognos.live import TZ, forecast, seed_from_backtest  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--issue-day", help="issue day (default: today, Europe/Stockholm)")
    ap.add_argument("--horizons", type=int, default=7, help="days ahead (1..7)")
    ap.add_argument("--no-update", action="store_true", help="use cached data as is")
    ap.add_argument("--seed", action="store_true", help="seed live/ from the test-year backtest")
    ap.add_argument("--actuals-only", action="store_true",
                    help="only fetch newly published SE3 prices and rebuild the dashboard")
    args = ap.parse_args()

    live = ROOT / "live"
    if args.seed:
        seed_from_backtest(ROOT / "reports", live)
        print("seeded live/forecasts.parquet from the backtest")
        return
    if args.actuals_only:
        from elprisprognos.data import update_prices
        start = (pd.Timestamp.now(tz=TZ).tz_localize(None).normalize() - pd.Timedelta(days=7))
        update_prices("SE3", start.strftime("%Y-%m-%d"), ROOT / "data")
        try:        # FCR-D prices only score that forecast: never let them stop the update
            from elprisprognos.fcr_forecast import load_market
            load_market(ROOT / "data", refresh=True)
        except Exception as err:
            print(f"FCR prices not refreshed: {err}")
        from build_dashboard import build
        build(ROOT)
        return
    issue = pd.Timestamp(args.issue_day) if args.issue_day else \
        pd.Timestamp.now(tz=TZ).tz_localize(None).normalize()
    rows = forecast(issue, ROOT / "data", live, update=not args.no_update,
                    horizons=range(1, args.horizons + 1))
    for (day, h), r in rows.groupby(["delivery_day", "horizon"]):
        print(f"{day:%Y-%m-%d} (h={h}, {r.source.iloc[0]}): mean {r.point.mean():.1f} EUR/MWh, "
              f"90 % band {r['q0.05'].mean():.1f}-{r['q0.95'].mean():.1f}")

    from build_dashboard import build  # same folder
    build(ROOT)


if __name__ == "__main__":
    main()
