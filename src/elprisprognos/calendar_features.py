"""Calendar features for Swedish delivery days.

All of these are known years in advance, so they can never leak.

Why they matter: on public holidays industrial and commercial load drops and the
price profile looks like a Sunday. A price-only model also gets confused *after*
a holiday, because its D-1 / D-7 lags then describe an unusually cheap day.
"""

from __future__ import annotations

import holidays
import pandas as pd


def swedish_non_working_days(years: range) -> set[pd.Timestamp]:
    """Official public holidays plus the de facto 'eves' when most of Sweden is off."""
    days = {pd.Timestamp(d) for d in holidays.Sweden(years=years, include_sundays=False)}
    for y in years:
        days.add(pd.Timestamp(y, 12, 24))  # julafton
        days.add(pd.Timestamp(y, 12, 31))  # nyårsafton
        midsummer_day = next(d for d, n in holidays.Sweden(years=y, include_sundays=False).items()
                             if "Midsommardagen" in n)
        days.add(pd.Timestamp(midsummer_day) - pd.Timedelta(days=1))  # midsommarafton
    return days


def calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Daily calendar features indexed by delivery day."""
    years = range(index.min().year - 1, index.max().year + 2)
    off = swedish_non_working_days(years)

    def is_off(d: pd.Timestamp) -> bool:
        return d in off

    def is_weekend(d: pd.Timestamp) -> bool:
        return d.dayofweek >= 5

    rows = []
    for d in index:
        prev_d, next_d = d - pd.Timedelta(days=1), d + pd.Timedelta(days=1)
        workday = not (is_off(d) or is_weekend(d))
        # 'klämdag': a working day squeezed between a day off and a weekend/holiday
        bridge = workday and (is_off(prev_d) or is_weekend(prev_d)) and (is_off(next_d) or is_weekend(next_d))
        rows.append({
            "holiday": float(is_off(d) and not is_weekend(d)),
            "bridge_day": float(bridge),
            "holiday_d-1": float(is_off(prev_d) and not is_weekend(prev_d)),
            "holiday_d-7": float(is_off(d - pd.Timedelta(days=7)) and not is_weekend(d - pd.Timedelta(days=7))),
            "christmas_period": float((d.month == 12 and d.day >= 23) or (d.month == 1 and d.day <= 6)),
        })
    return pd.DataFrame(rows, index=index)
