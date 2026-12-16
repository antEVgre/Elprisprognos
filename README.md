# SE3 day-ahead electricity price forecasting

A from-scratch system for forecasting the Nordic day-ahead (SDAC) electricity price
in bidding zone **SE3** (Stockholm/central Sweden), built step by step with an
honest, leakage-free evaluation.

**Status:** stage 1 (price-only pipeline, naive benchmarks, LEAR) and stage 2a
(calendar, neighbouring-zone prices, weather forecasts) and a LightGBM + LEAR ensemble done;
ENTSO-E fundamentals (load forecast, nuclear, hydro reservoirs) are being added.

## Results

Hourly-average SE3 day-ahead price, EUR/MWh. Each day is forecast using only prices
that were public before gate closure (12:00 CET on D-1). Models are re-estimated every day.

| Model | Validation MAE<br>2024-12-15 – 2025-12-14 | Test MAE<br>2025-12-15 – 2026-12-14 | Test rMAE |
|---|---|---|---|
| **Ensemble: mean of LEAR and LightGBM (all inputs below)** | n/a¹ | **18.8** | **0.55** |
| LEAR + calendar + neighbour prices D-1 + weather | n/a¹ | 19.7 | 0.58 |
| LightGBM, same inputs | n/a¹ | 20.3 | 0.60 |
| LEAR + calendar + weather | n/a¹ | 20.6 | 0.61 |
| LEAR + calendar + neighbour prices D-1 | 17.4 | 22.0 | 0.65 |
| LEAR + calendar | 17.9 | 22.8 | 0.67 |
| LEAR, 2-year window (price only) | 18.0 | 22.9 | 0.68 |
| LEAR, 1-year window | 18.3 | 23.1 | 0.68 |
| Naive: D-1 | 25.0 | 32.3 | 0.95 |
| Naive: weekday rule (reference) | 26.1 | 33.8 | 1.00 |
| Mean of last 7 days | 28.0 | 33.5 | 0.99 |
| Naive: D-7 | 34.9 | 40.9 | 1.21 |

¹ The archive of past weather-forecast runs starts in March 2024, too late to train on
before the validation year. The weather specification was fixed before the test run
(no tuning), but the test year has now been used for four model comparisons; the daily
live run (stage 4) will provide genuinely fresh out-of-sample data.

* An equal-weight average of LEAR and LightGBM beats both (18.8 vs 19.7, DM p < 0.001),
  although LightGBM alone is worse than LEAR: their errors are only partly correlated.
  Equal weights mean nothing was fitted on the test year.
* Weather forecasts (temperature in Stockholm/Gothenburg, 100 m wind in SE2, SE3 and
  DK/DE, all issued ≥ 48 h before delivery) give the largest gain so far: test MAE
  22.0 → 19.7 EUR/MWh (−11 %, DM p < 0.001).
* Adding the D-1 prices of SE4, NO2, DK1, DK2 and Germany lowers test MAE by 3.5 % and the
  bias from −8.2 to −5.3 EUR/MWh; the gain is significant (DM p = 0.002). The German price
  carries gas and CO2 cost information, which has no free daily history of its own.
* Swedish calendar effects (holidays, bridge days, Christmas) add almost nothing
  (22.81 vs 22.86, not significant); weekday dummies and lags already capture most of it.
* LEAR beats every naive benchmark by about 30 % in MAE in both periods; a
  Diebold-Mariano test rejects equal accuracy (p < 0.001). The 1- vs 2-year window
  difference is **not** significant (p ≈ 0.16).
* The test year was much more expensive than the validation year (mean price
  81 vs 46 EUR/MWh), so absolute errors are not comparable across periods; rMAE is.
* LEAR under-forecasts on average in the test year (bias −8 EUR/MWh): a
  price-only model cannot see the drivers behind a level shift. This is the main
  motivation for stage 2 (fundamentals).

![MAE](reports/mae_test.png)
![Example](reports/example_test.png)

## Method

**Target.** Hourly average day-ahead price per local (Europe/Stockholm) delivery day.
Since 2025-10-01 SDAC clears in 15-minute MTUs; these are averaged to hours so that the
history back to 2016 has one consistent resolution. DST days are mapped to 24 hours
(autumn: duplicated hour averaged, spring: missing hour interpolated).

**Information set / no leakage.** The forecast for delivery day D is issued on D-1
before 12:00 CET. Prices for D-1 are known then (published on D-2). The backtest
passes each model a history slice that ends at D-1, and `tests/test_no_leakage.py`
checks that poisoning day D and later does not change any forecast.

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
| ENTSO-E Transparency Platform | stage 2: load/wind forecasts, hydro reservoirs, outages, flows | yes |
| Energinet, same datasets | D-1 prices for SE4, NO2, DK1, DK2, DE (only these zones are published there) | no |
| Open-Meteo Previous Runs API | weather forecasts issued ≥ 48 h before delivery (no leakage) | no |
| `holidays` package | Swedish public holidays | no |

## Run it

```bash
pip install -r requirements.txt
python scripts/run_backtest.py          # downloads data to data/, writes reports/
python -m pytest tests
```

A full run takes about 8 minutes on 4 cores.

## Layout

```
src/elprisprognos/data.py      download + reshape to (day x hour) matrix
src/elprisprognos/models.py    benchmarks and LEAR
src/elprisprognos/evaluate.py  walk-forward backtest, metrics, DM test
src/elprisprognos/calendar_features.py  Swedish holidays, bridge days
src/elprisprognos/weather.py   leakage-free weather forecasts (Open-Meteo)
scripts/run_backtest.py        end-to-end run and plots
tests/                         leakage and DST tests
```

## Limitations

* No load, wind power, hydrology or nuclear availability yet (needs ENTSO-E key).
* No direct gas (TTF) or CO2 (EUA) prices: no free source with daily history was found;
  their effect enters only through the German price.
* Point forecasts only; no uncertainty intervals yet.
* Hourly averages hide the 15-minute shape after October 2025.
* One validation year and one test year; results may differ in other regimes
  (e.g. the 2022 energy crisis).
