"""Inputs and model line-up shared by the backtest and the probabilistic scripts."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from .calendar_features import calendar_features
from .data import load_matrix
from .entsoe_data import load_entsoe
from .models import GBM, LEAR, Ensemble, Model, default_models
from .outages import download_nuclear_umm, nuclear_outage_features
from .weather import load_weather

WEATHER_START = "2024-03-08"  # first day with all lead-2 variables
NEIGHBOURS = ["SE4", "NO2", "DK1", "DK2", "DE"]


def build_models(area: str = "SE3", data_dir: Path | str = "data",
                 refresh: bool = False) -> tuple[pd.DataFrame, list[Model]]:
    """Download/read all inputs and return (price matrix, list of models)."""
    data_dir = Path(data_dir)
    m = load_matrix(area, data_dir, refresh=refresh)

    calendar = calendar_features(m.index.append(pd.DatetimeIndex([m.index.max() + pd.Timedelta(days=1)])))
    # Neighbouring zones available from Energinet without a key. Only their D-1
    # prices are used by the models (they clear in the same auction as SE3).
    neighbours = {a: load_matrix(a, data_dir, refresh=refresh) for a in NEIGHBOURS}
    # Weather forecasts (lead >= 48 h). Open-Meteo's archive of past runs starts
    # in March 2024, so weather models are only evaluated on the test period:
    # the validation year would leave too few training days.
    # end two days ahead: the live run needs the forecast for tomorrow
    ahead = (pd.Timestamp.now() + pd.Timedelta(days=2)).strftime("%Y-%m-%d")
    weather = load_weather(WEATHER_START, ahead,
                           data_dir, refresh=refresh)
    all_models = default_models(calendar=calendar, neighbours=neighbours, weather=weather)

    # ENTSO-E fundamentals (needs ENTSOE_API_KEY): load forecast, nuclear, hydro,
    # and more neighbouring zones. Added on top of the best stage-2 inputs.
    if os.environ.get("ENTSOE_API_KEY"):
        ent = load_entsoe("2023-01-01", ahead,
                          data_dir, refresh=refresh)
        daily_full = calendar.join(ent["daily"], how="left")
        hourly_full = {**weather, **ent["hourly"]}
        prices_full = {**neighbours, **ent["prices"]}
        lear = LEAR(728, daily_exog=daily_full, hourly_exog=hourly_full, price_exog=prices_full,
                    name="lear_full")
        gbm = GBM(728, daily_exog=daily_full, hourly_exog=hourly_full, price_exog=prices_full,
                  name="gbm_full_wx")
        lear.name = "lear_full_wx"
        # Same ENTSO-E inputs without weather: ENTSO-E history starts in 2023, early
        # enough to train before the validation year, so this one can be judged on
        # validation *before* looking at the test year.
        lear_ent = LEAR(728, daily_exog=daily_full, hourly_exog=ent["hourly"],
                        price_exog=prices_full, name="lear_728d_cal_nb_ent")
        all_models += [lear_ent, lear, gbm, Ensemble([lear, gbm], name="ens_full_wx")]

        # Nuclear outages (REMIT UMMs) as known at gate closure: the daily mean of
        # announced unavailable MW in SE3 and FI. Two variants, fixed before any
        # price results were seen:
        #   *_umm     replaces realised nuclear output from D-2 by the UMM signal
        #   *_umm_d2  keeps realised D-2 output and adds the UMM signal (UMMs
        #             catch starts/ends of outages, D-2 output catches the level:
        #             reactors run ~300 MW below nominal on average)
        # Judged first on the validation year (no-weather LEAR), then on test.
        umm_start = "2022-10-01"
        umm = download_nuclear_umm(umm_start, pd.Timestamp.now().strftime("%Y-%m-%d"),
                                   data_dir, refresh=refresh)
        nuc_out = nuclear_outage_features(umm, daily_full.index[daily_full.index >= umm_start])
        daily_umm_d2 = daily_full.copy()
        for name, mat in nuc_out.items():
            daily_umm_d2[name] = mat.mean(axis=1).reindex(daily_full.index)  # NaN before umm_start
        daily_umm = daily_umm_d2.drop(columns=[c for c in daily_full if c.startswith("nuclear_d-2")])
        for tag, dex in [("umm", daily_umm), ("umm_d2", daily_umm_d2)]:
            lear_e = LEAR(728, daily_exog=dex, hourly_exog=ent["hourly"], price_exog=prices_full,
                          name=f"lear_728d_cal_nb_ent_{tag}")
            lear_w = LEAR(728, daily_exog=dex, hourly_exog=hourly_full, price_exog=prices_full,
                          name=f"lear_full_{tag}_wx")
            gbm_w = GBM(728, daily_exog=dex, hourly_exog=hourly_full, price_exog=prices_full,
                        name=f"gbm_full_{tag}_wx")
            all_models += [lear_e, lear_w, gbm_w, Ensemble([lear_w, gbm_w], name=f"ens_full_{tag}_wx")]
    else:
        print("ENTSOE_API_KEY not set: skipping ENTSO-E models")
    return m, all_models
