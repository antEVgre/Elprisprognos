"""Daily live forecast for tomorrow (or a given day), then rebuild the dashboard.

Usage:
    python scripts/forecast_live.py                 # forecast tomorrow, refresh data
    python scripts/forecast_live.py --day 2026-12-17 --no-update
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
    ap.add_argument("--day", help="delivery day (default: tomorrow, Europe/Stockholm)")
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
        from build_dashboard import build
        build(ROOT)
        return
    day = pd.Timestamp(args.day) if args.day else \
        pd.Timestamp.now(tz=TZ).tz_localize(None).normalize() + pd.Timedelta(days=1)
    row = forecast(day, ROOT / "data", live, update=not args.no_update)
    print(f"{day:%Y-%m-%d} ({row.source.iloc[0]}): mean {row.point.mean():.1f} EUR/MWh, "
          f"90 % band {row['q0.05'].mean():.1f}-{row['q0.95'].mean():.1f}")

    from build_dashboard import build  # same folder
    build(ROOT)


if __name__ == "__main__":
    main()
