# SE3 day-ahead electricity price forecasting

A from-scratch system for forecasting the Nordic day-ahead (SDAC) electricity price
in bidding zone **SE3** (Stockholm/central Sweden), built step by step with an
honest, leakage-free evaluation.

**Stage 1 status:** price-only pipeline, naive benchmarks and a LEAR model, evaluated
walk-forward on a held-out year.

## Results (stage 1)

Hourly-average SE3 day-ahead price, EUR/MWh. Each day is forecast using only prices
that were public before gate closure (12:00 CET on D-1). Models are re-estimated every day.

| Model | Validation MAE<br>2024-12-15 – 2025-12-14 | Test MAE<br>2025-12-15 – 2026-12-14 | Test rMAE |
|---|---|---|---|
| **LEAR, 2-year window** | **18.0** | **22.9** | **0.68** |
| LEAR, 1-year window | 18.3 | 23.1 | 0.68 |
| Naive: D-1 | 25.0 | 32.3 | 0.95 |
| Naive: weekday rule (reference) | 26.1 | 33.8 | 1.00 |
| Mean of last 7 days | 28.0 | 33.5 | 0.99 |
| Naive: D-7 | 34.9 | 40.9 | 1.21 |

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
| Open-Meteo historical forecasts | stage 2: archived weather *forecasts* (avoids using observed weather) | no |

## Run it

```bash
pip install -r requirements.txt
python scripts/run_backtest.py          # downloads data to data/, writes reports/
python -m pytest tests
```

A full run takes about 3 minutes on 4 cores.

## Layout

```
src/elprisprognos/data.py      download + reshape to (day x hour) matrix
src/elprisprognos/models.py    benchmarks and LEAR
src/elprisprognos/evaluate.py  walk-forward backtest, metrics, DM test
scripts/run_backtest.py        end-to-end run and plots
tests/                         leakage and DST tests
```

## Limitations

* Price-only: no information about load, wind, hydrology, nuclear availability,
  fuel or CO2 prices, or neighbouring zones yet.
* Point forecasts only; no uncertainty intervals yet.
* Hourly averages hide the 15-minute shape after October 2025.
* One validation year and one test year; results may differ in other regimes
  (e.g. the 2022 energy crisis).
