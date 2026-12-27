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


MAX_HORIZON = 7
RES_HORIZONS = (1, 2, 3, 4, 5, 6, 7)    # horizons whose live model uses our wind/solar forecasts


def build_horizon_models(horizon: int, area: str = "SE3", data_dir: Path | str = "data",
                         weather_variant: str | None = None,
                         reservoir: str | None = None,
                         transmission: bool = False,
                         renewables: str | None = None) -> tuple[pd.DataFrame, list[Model]]:
    """LEAR + LightGBM issued ``horizon`` days ahead (direct strategy), plus benchmarks.

    Everything is aligned to what is known at 11:00 CET on the issue day D-h:
      * prices of SE3 and neighbours up to D-h (handled inside the models);
      * weather forecasts issued ``horizon + 1`` days before the valid time
        (for h = 1 the same lead-2 forecasts as the day-ahead model). Open-Meteo
        keeps runs back to 7 days, so h = 7 has to use lead 7. In the archive
        that means runs up to the evening of the issue day for the later hours of
        D, a few hours after the forecast is made, so back-tested errors for
        h = 7 are slightly optimistic. A live forecast gets the newest run there is;
      * the TSO load forecast only for h = 1 (it is published for D+1 only);
      * hydro reservoir levels as known on D-h, nuclear outages as announced
        before 11:00 on D-h;
      * calendar of D.

    ``weather_variant`` (day-ahead only) swaps every weather input for a shadow
    variant from ``weather_runs.shadow_weather`` ("ecmwf_fresh" or
    "blend_fresh"); the model names get the variant as suffix.

    ``reservoir`` = "raw" uses the reservoir filling in TWh; "hydro" replaces it by the hydro balance (deviation from the normal filling
    for the time of year and its 4-week change, see ``hydro.py``); the model
    names get the suffix "_hydro". Default (None): the production choice,
    raw for day-ahead and hydro for h = 2..7 (``scripts/run_hydro_horizons.py``),
    without a suffix.

    ``renewables`` = "none", "forecast" or "oracle": leave out our wind/solar forecasts
    and German residual load, add them (``renewables.py``), or add the day-ahead
    versions with the TSOs' own forecasts, which are not known in time (experiment only);
    the last two give the names the suffix "_res" / "_res_oracle". Default (None): the production choice, "forecast"
    for the horizons in ``RES_HORIZONS``, without a suffix.

    ``transmission`` adds the announced transmission capacity reductions around
    SE3 (``transmission.py``, as known at 11:00 on D-h) as four hourly inputs;
    the model names get the suffix ``_tx``. Experimental, see
    ``scripts/run_transmission_experiment.py``.
    """
    from .models import MeanLastWeek, NaiveDayBefore, NaiveWeekBefore

    data_dir = Path(data_dir)
    h = horizon
    m = load_matrix(area, data_dir)
    end = m.index.max() + pd.Timedelta(days=MAX_HORIZON + 1)
    calendar = calendar_features(pd.date_range(m.index.min(), end, freq="D"))
    neighbours = {a: load_matrix(a, data_dir) for a in NEIGHBOURS}
    ahead = (pd.Timestamp.now() + pd.Timedelta(days=MAX_HORIZON + 1)).strftime("%Y-%m-%d")
    lead = min(h + 1, 7)
    weather = load_weather(WEATHER_START, ahead, data_dir, lead=lead)
    res_pts = None
    if weather_variant is not None:
        if h != 1:
            raise ValueError("shadow weather variants exist for the day-ahead model only")
        from .weather_runs import shadow_weather
        weather, res_pts = shadow_weather(data_dir, weather_variant)
    ent = load_entsoe("2023-01-01", ahead, data_dir)
    prices_full = {**neighbours, **ent["prices"]}
    hourly = dict(weather)
    if h == 1:
        hourly.update(ent["hourly"])
    explicit_res = renewables
    if renewables is None:
        renewables = "forecast" if h in RES_HORIZONS else "none"
    if renewables != "none":
        # wind/solar forecasts and German residual load (scripts/run_res_experiment.py for
        # h = 1: test MAE 18.3 -> 17.4; scripts/run_res_horizons.py for h = 2..7: 2-7 % lower)
        from .renewables import START as RES_START, build_res_features, download_entsoe_res
        oracle = renewables == "oracle"
        download_entsoe_res(RES_START, ahead, data_dir, tso=oracle)  # no-op once cached
        res, _ = build_res_features(pd.date_range(WEATHER_START, end, freq="D"), data_dir,
                                    weather=res_pts, horizon=1 if oracle else h, oracle=oracle)
        hourly.update(res)

    days = calendar.index
    daily = calendar.copy()
    explicit = reservoir
    if reservoir is None:
        reservoir = "raw" if h == 1 else "hydro"
    if reservoir == "raw":
        res = ent["daily"][[c for c in ent["daily"] if c.startswith("reservoir")]]
        # value usable for D = value known on D-h; the frame is already "known on D-1"
        res = res.reindex(pd.date_range(res.index.min(), end, freq="D")).ffill()
        daily = daily.join(res.shift(h - 1, freq="D").reindex(days))
    elif reservoir == "hydro":
        from .hydro import download_reservoir_history, hydro_balance_features
        download_reservoir_history(data_dir)  # no-op once cached
        daily = daily.join(hydro_balance_features(days, data_dir, lead_days=h))
    else:
        raise ValueError(f"unknown reservoir variant {reservoir!r}")
    umm_start = "2022-10-01"
    umm = download_nuclear_umm(umm_start, pd.Timestamp.now().strftime("%Y-%m-%d"), data_dir)
    for name, mat in nuclear_outage_features(umm, days[days >= umm_start], lead_days=h).items():
        daily[name] = mat.mean(axis=1).reindex(days)

    if transmission:
        from .transmission import download_transmission_umm, transmission_features
        tx = download_transmission_umm(umm_start, pd.Timestamp.now().strftime("%Y-%m-%d"), data_dir)
        tx_days = days[days >= umm_start]
        hourly.update({k: v.reindex(days) for k, v in
                       transmission_features(tx, tx_days, lead_days=h).items()})

    tag = (f"_{weather_variant}" if weather_variant else "") + \
        ("_hydro" if explicit == "hydro" else "") + ("_tx" if transmission else "") + \
        {"forecast": "_res", "oracle": "_res_oracle"}.get(explicit_res, "")
    lear = LEAR(728, daily_exog=daily, hourly_exog=hourly, price_exog=prices_full,
                name=f"lear_h{h}{tag}", horizon=h)
    gbm = GBM(728, daily_exog=daily, hourly_exog=hourly, price_exog=prices_full,
              name=f"gbm_h{h}{tag}", horizon=h)
    naive_last, naive_week, mean7 = NaiveDayBefore(), NaiveWeekBefore(), MeanLastWeek()
    naive_last.name, naive_week.name, mean7.name = "naive_last_known", "naive_same_weekday", "mean_last_7_known"
    return m, [naive_last, naive_week, mean7, lear, gbm]
