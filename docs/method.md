# Method, data and limitations

## Method

**Target.** Hourly average day-ahead price per local (Europe/Stockholm) delivery day.
Since 2025-10-01 SDAC clears in 15-minute MTUs; these are averaged to hours so that the
history back to 2016 has one consistent resolution. DST days are mapped to 24 hours
(autumn: duplicated hour averaged, spring: missing hour interpolated).

**Information set / no leakage.** The forecast for delivery day D is issued on D-1
before 12:00 CET. Prices for D-1 are known then (published on D-2). The backtest
passes each model a history slice that ends at D-1, and `tests/test_no_leakage.py`
checks that poisoning day D and later does not change any forecast.

**Nuclear outages, point-in-time.** Producers must publish every planned or unplanned
unavailability ≥ 100 MW as an Urgent Market Message (REMIT, EU 1227/2011); ENTSO-E
republishes them (documents A77, production units: Vattenfall's Forsmark and Ringhals;
A80, generation units: OKG's Oskarshamn 3 and Finnish units). Each update of an outage
is a new revision. The list API only returns the latest revision, so
`outages.py` downloads the full revision history of each of the 411 nuclear outages in
SE3 and Finland since October 2022 (query by mRID) and, for delivery day D, uses for each
outage the latest revision created before 11:00 CET on D-1 (one hour of margin before
gate closure). Overlapping messages are capped at the plant's nominal capacity. The
feature is the daily mean of announced unavailable MW in SE3 and in Finland.
`tests/test_outages.py` checks that an extension published after the cutoff is not used.

**Benchmarks.** D-1, D-7, mean of last 7 days and the standard EPF "weekday" naive
(Mon/Sat/Sun use D-7, other days D-1; Nowotarski & Weron 2018), which is used as the
rMAE reference.

**LightGBM**: one global model over all hours in long format (hour, weekday, price lags,
exogenous values for the hour and daily means), L1 loss on the same asinh-scaled target,
re-trained daily on a 2-year window with fixed hyper-parameters.

**LEAR** (Lago, De Ridder & De Schutter 2021): 24 hour-specific linear models on all
24 prices of D-1, D-2, D-3, D-7 plus weekday dummies; prices are robustly
standardised and asinh-transformed (handles negative prices and spikes); LASSO penalty
chosen by AIC per hour, so no hyper-parameters are tuned on the test year.

**Metrics.** MAE, RMSE, rMAE and bias; Diebold-Mariano test on daily mean absolute
errors. MAPE is not used because prices near zero make it meaningless.

## Data

| Source | Use | Key? |
|---|---|---|
| Energinet Energi Data Service (`api.energidataservice.dk`) | SE3 day-ahead prices: `Elspotprices` (hourly, to 2025-09-30) + `DayAheadPrices` (15-min, from 2025-10-01) | no |
| elprisetjustnu.se | cross-check (identical values on spot checks) | no |
| ENTSO-E Transparency Platform (`entsoe-py`) | SE3 day-ahead load forecast, nuclear output (SE3, FI), reservoir filling (SE, NO), D-1 prices SE2/NO1/FI | yes (free) |
| ENTSO-E reservoir filling 2015–2022 (`entsoe_reservoir_hist_*`, downloaded once) | normals for the hydro balance (live models for days 2–7); static copy in `seed/` | same key |
| ENTSO-E unavailability of production/generation units (A77/A80) | nuclear outage UMMs with full revision history, SE3 and FI | same key |
| JAO Nordic publication tool (`publicationtool.jao.eu`), `maxNetPos` | flow-based min/max net positions per zone, hourly, with last-modified time (experiment only) | no |
| ENTSO-E unavailability of transmission infrastructure (A78) | transmission outage UMMs on SE3's borders and SE4's interconnectors, full revision history (experiment only) | same key |
| Energinet, `FcrNdDK2` | FCR-D up and down, both auctions, joint price for Sweden and DK2 (used from February 2024, when marginal pricing began) | no |
| Energinet, same datasets | D-1 prices for SE4, NO2, DK1, DK2, DE (only these zones are published there) | no |
| ENTSO-E actual generation per type (A75), wind and solar forecasts (A69), load forecast (A65) | realised wind/solar in DE-LU, DK1, DK2, SE3, SE4 (to fit our weather → MW mapping), German load forecast; TSO forecasts only for comparison and the oracle | same key |
| Open-Meteo Single Runs API (`single-runs-api.open-meteo.com`) | 00 UTC runs of D-1/D-2 (ECMWF IFS, ICON-EU, GFS, ARPEGE, UKMO): fresh-weather experiment and shadow forecasts | no |
| Open-Meteo Previous Runs API, 35 more points | 100 m wind and solar radiation (≥ 48 h) for our own wind/solar forecasts | no |
| Yahoo Finance `TTF=F` (`yfinance`) | TTF gas front-month closes, gas experiment only; cached locally, not redistributed | no |
| Open-Meteo Previous Runs API | weather forecasts issued ≥ 48 h before delivery (no leakage) | no |
| `holidays` package | Swedish public holidays | no |

## Run it

```bash
pip install -r requirements.txt
python scripts/run_backtest.py          # downloads data to data/, writes reports/
python scripts/run_probabilistic.py     # quantile forecasts (after run_backtest.py)
python scripts/run_res_experiment.py    # wind/solar + residual load experiment (~25 min download first)
python scripts/run_res_horizons.py      # the same inputs 2–7 days ahead (~2 h; the weather history is in seed/)
python scripts/run_spike_experiment.py  # price-spike model (~15 min first time)
python scripts/plot_overview.py         # the figure at the top of the README
python scripts/run_battery_value.py     # what the forecast is worth to a battery (after the spike experiment)
python scripts/run_quarter_experiment.py  # 15-minute forecast (~2 min, after the spike experiment)
python scripts/run_quarter_bands_experiment.py  # 15-minute bands (~2 min, after the spike experiment)
python scripts/run_adaptive_bands_experiment.py  # faster bands (~1 min, after the 15-minute bands)
python scripts/run_scenario_experiment.py  # range of a battery's daily profit (~1 min, after the bands)
python scripts/run_horizons.py --horizons 2  # two-day-ahead forecast, needed by the next line
python scripts/run_fcr_experiment.py    # day-ahead, FCR-D or both (~2 min, after the spike experiment)
python scripts/run_fcr_forecast.py      # FCR-D price forecast and price-limited bids (~5 min, after the one above)
python -m pytest tests
```

Set `ENTSOE_API_KEY` to include the ENTSO-E models (otherwise they are skipped).
The first ENTSO-E download takes close to an hour (the API answers one month per
request, ~15 s each); later runs read the cache in `data/`. The nuclear UMM history (all revisions) takes
another ~45 minutes the first time. The backtest itself takes
about 25 minutes on 4 cores.

## Layout

```
src/elprisprognos/data.py      download + reshape to (day x hour) matrix
src/elprisprognos/models.py    benchmarks and LEAR
src/elprisprognos/evaluate.py  walk-forward backtest, metrics, DM test
src/elprisprognos/calendar_features.py  Swedish holidays, bridge days
src/elprisprognos/weather.py   leakage-free weather forecasts (Open-Meteo)
src/elprisprognos/entsoe_data.py  ENTSO-E fundamentals aligned to gate closure
src/elprisprognos/outages.py   nuclear outage UMMs, point-in-time (revision history)
src/elprisprognos/transmission.py transmission outage UMMs around SE3, point-in-time (experiment)
src/elprisprognos/flowbased.py JAO Nordic flow-based min/max net positions, point-in-time (experiment)
src/elprisprognos/probabilistic.py  quantile forecasts (empirical, asinh, QRA) + pinball/coverage
src/elprisprognos/gas.py       TTF gas price aligned to gate closure (Yahoo Finance)
src/elprisprognos/renewables.py own wind/solar forecasts, German residual load (point-in-time)
src/elprisprognos/weather_runs.py 00 UTC runs of D-1 and D-2 per model, multi-model blend (Single Runs API)
src/elprisprognos/hydro.py     hydro balance: reservoir deviation from normal (point-in-time)
src/elprisprognos/spikes.py    price-spike probability: threshold, features, classifiers, scores
src/elprisprognos/battery.py   battery plan on a forecast, settled at actual prices
src/elprisprognos/fcr.py       FCR-D prices, and a battery choosing between day-ahead and FCR-D
src/elprisprognos/fcr_forecast.py  FCR-D price forecast, updated at each gate closure
src/elprisprognos/quarters.py  15-minute forecast: shape within the hour on top of the hourly forecast
src/elprisprognos/quarter_bands.py  uncertainty bands for the 15-minute forecast
src/elprisprognos/adaptive.py  uncertainty bands that react faster (experiment)
src/elprisprognos/scenarios.py  price scenarios for a whole day, range of a battery's daily profit
src/elprisprognos/pipeline.py  inputs and model line-up shared by the scripts
scripts/run_backtest.py        end-to-end run and plots
scripts/run_gas_experiment.py  TTF gas price: with vs without, DM tests
scripts/run_res_experiment.py  wind/solar + German residual load: with vs without vs oracle
scripts/run_fresh_weather_experiment.py  fresher weather run vs production
scripts/run_windows_experiment.py  LEAR averaged over several calibration windows
scripts/run_hydro_experiment.py  hydro balance vs raw reservoir levels, DM tests
scripts/run_hydro_horizons.py  hydro balance in the 2–7 day models, pooled DM test
scripts/plot_hydro.py          hydro balance vs SE3 price figure
scripts/run_res_horizons.py    wind/solar + German residual load in the 2–7 day models, pooled DM test
scripts/run_transmission_experiment.py  transmission outages: with vs without, DM tests
scripts/run_flowbased_experiment.py  flow-based net positions: with vs without vs short-window control
scripts/run_spike_experiment.py  price-spike model vs the production forecast
scripts/run_battery_value.py   battery profit per forecast, sensitivities, figure
scripts/run_fcr_experiment.py  day-ahead, FCR-D or both: three strategies, value of the forecast
scripts/run_fcr_forecast.py    FCR-D price forecast: error, battery profit, price-limited bids
scripts/run_quarter_experiment.py  15-minute forecast vs the flat hourly one, error and battery profit
scripts/run_quarter_bands_experiment.py  15-minute bands: five methods, pinball loss and coverage
scripts/run_adaptive_bands_experiment.py  faster bands vs the 182-day window, and their follow-up on live data
scripts/run_scenario_experiment.py  range of a battery's daily profit: five kinds of scenarios
scripts/plot_outages.py        nuclear UMM figure
scripts/plot_overview.py       figure at the top of the README (after the backtest, wind/solar and spike runs)
scripts/run_probabilistic.py   quantile forecasts: burn-in, calibration, evaluation
scripts/forecast_live.py       daily live forecast (incremental data update + forecast)
scripts/run_horizons.py        back-test of the 1–7 day direct models
scripts/build_dashboard.py     live/dashboard.html
src/elprisprognos/live.py      live forecast store, gate-closure timing, scorecard
src/elprisprognos/live_eval.py live out-of-sample scoring against benchmarks
.github/workflows/             daily schedule
tests/                         leakage and DST tests
```

## Limitations

* The TSOs' wind/solar day-ahead forecasts on ENTSO-E are not used as inputs: they are
  published after gate closure. Our own wind/solar forecasts use weather runs ≥ 48 h old and a
  linear power-curve mapping; they are roughly twice as far off as the TSOs' for German wind.
  The German load forecast is stored as currently published (possible later revisions, as for SE3).
  For days 2–7 the German load is our own forecast, about 2 % from the TSO's.
* Day 7 in the backtest is slightly optimistic: the weather archive goes back seven days, so the later hours of the day use runs
  from up to 18:00 UTC on the issue day, after the forecast was made. Days 1–6 are not affected.
* ENTSO-E has no generation data for Denmark after 2026-11-04. The Danish wind and solar mappings are fitted on
  output up to then until the source resumes or is replaced (Energinet publishes the same kind of data).
* UMM revision histories are fetched per outage over a one-year window around its latest
  start date; for 0.5 % of outages some early revisions fall outside it (then the earliest
  revision found is used from its publication time on, which is conservative).
* ENTSO-E's `createdDateTime` is used as the publication time. UMMs normally reach the
  public within an hour; the one-hour margin before gate closure covers that.
* Only nuclear outages are used in production. Transmission outage UMMs were tested and gave
  no gain (see [the experiment](experiments.md#transmission-outages-around-se3-no-gain-not-live)); large hydro and CHP outages are not yet tried.
  The flow-based min/max net positions from JAO were tested too and gave no gain either.
* Outages enter linearly as a daily mean; an interaction with tightness (low wind, high
  load) might reveal effects that the linear model averages away.
* The ENTSO-E load forecast is stored as currently published; if the TSO revised a
  forecast after gate closure the history may be slightly better than what was known in
  real time. One missing day at the source (2025-12-04) is filled with the forecast from
  one week earlier.
* Reservoir filling is used with a conservative 17-day delay after week start (the
  regulation allows publication on the third working day after the week).
* The hydro balance covers reservoirs only, not snow or ground water, and the "normal" rests on
  8–11 earlier years, so it is noisy for single weeks. Day-ahead still uses raw reservoir levels, days 2–7 the hydro balance.
* No CO2 (EUA) price: no free source with daily history was found; its effect enters only
  through the German price. Gas (TTF, from Yahoo Finance) was tested and gave no gain on top of
  the neighbour prices (see [the experiment](experiments.md#gas-price-ttf-as-an-input-no-gain)).
* Quantiles are post-processed from point forecasts with a fixed 182-day window; they react
  to a new volatility regime only as fast as the window fills
  ([faster bands](experiments.md#faster-uncertainty-bands-steadier-coverage-but-not-a-better-score-not-live) were tested and are being followed on live data). Intervals are per hour, so
  they say nothing about the joint behaviour of hours. A risk-neutral battery does not need it
  (its profit is linear in prices), but the *risk* of a plan does; the [price scenarios](battery.md#how-sure-is-a-batterys-daily-profit-price-scenarios) cover that.
* Hourly averages hide the 15-minute shape after October 2025. For a battery that shape was worth
  13.6 % extra profit with perfect foresight in the test year.
* One validation year and one test year; results may differ in other regimes
  (e.g. the 2022 energy crisis).
