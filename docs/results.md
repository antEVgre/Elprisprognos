# Results in full

Every model on the validation and test years, the uncertainty intervals and the forecasts 2–7 days ahead.
The short version is in the [README](../README.md); the experiments behind each step are in [experiments.md](experiments.md).

## Day-ahead: all models

Hourly-average SE3 day-ahead price, EUR/MWh. Each day is forecast using only prices
that were public before gate closure (12:00 CET on D-1). Models are re-estimated every day.

| Model | Validation MAE<br>2024-12-15 – 2025-12-14 | Test MAE<br>2025-12-15 – 2026-12-14 | Test rMAE |
|---|---|---|---|
| **Ensemble, all inputs + own wind/solar forecasts and German residual load (live model)** | n/a¹ | **17.4** | **0.52** |
| *Oracle, not a valid forecast: same, with TSO wind/solar forecasts published after gate closure* | n/a | *16.9* | *0.50* |
| Ensemble, all inputs, nuclear as UMM outages known at gate closure | n/a¹ | 18.3 | 0.54 |
| Ensemble, all inputs, UMM outages *and* realised nuclear D-2 | n/a¹ | 18.4 | 0.54 |
| Ensemble: mean of LEAR and LightGBM, all inputs incl. ENTSO-E (nuclear = realised D-2) | n/a¹ | 18.4 | 0.54 |
| LEAR, all inputs incl. ENTSO-E | n/a¹ | 19.2 | 0.57 |
| LightGBM, all inputs incl. ENTSO-E | n/a¹ | 20.4 | 0.60 |
| Ensemble: mean of LEAR and LightGBM (inputs below, no ENTSO-E) | n/a¹ | 18.8 | 0.56 |
| LEAR + calendar + neighbour prices D-1 + weather | n/a¹ | 19.6 | 0.58 |
| LightGBM, same inputs | n/a¹ | 20.5 | 0.60 |
| LEAR + calendar + weather | n/a¹ | 20.6 | 0.61 |
| LEAR + calendar + neighbour prices D-1 + ENTSO-E, nuclear as UMM outages (no weather) | 17.3 | 21.0 | 0.62 |
| LEAR + calendar + neighbour prices D-1 + ENTSO-E (no weather) | 17.3 | 21.1 | 0.62 |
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
(no tuning), but the test year has now been used for more than a dozen model comparisons; the daily
live run (stage 4) will provide genuinely fresh out-of-sample data.

* **Nuclear outages (UMMs) give no measurable gain.** Replacing realised nuclear output
  from D-2 by the unavailability announced in REMIT UMMs *as known at gate closure* leaves
  the error unchanged: validation 17.27 → 17.26 (DM p = 0.93), test ensemble 18.36 → 18.28
  (p = 0.37). Keeping both signals is no better (18.41). Even on the 115 days where the
  announced availability differed by more than 500 MW from the last observed output
  (a reactor tripping, returning or starting its annual outage), the gain is nil
  (ensemble 17.96 → 17.90, p = 0.83). The UMM signal itself is good: it predicts
  realised output better than D-2 on exactly those days (MAE 678 vs 837 MW). The price
  impact is what is small: D-1 prices of SE3 and its neighbours already reflect ongoing
  outages, and a 1 GW change in SE3 is absorbed by hydro and interconnectors in most
  hours. We still use the UMM variant from here on: it was (marginally) best on the
  validation year, needs no realised data with a publication lag, and is the input a
  trading desk would actually use.
* **ENTSO-E fundamentals** (SE3 day-ahead load forecast, nuclear output in SE3 and Finland,
  Swedish and Norwegian reservoir filling, D-1 prices of SE2, NO1 and FI) give a modest
  but real gain on top of weather: ensemble test MAE 18.8 → 18.4 EUR/MWh (−2.4 %,
  DM p = 0.009). For LEAR alone the gain is 19.6 → 19.2 (p = 0.05), for LightGBM it is
  not significant (20.5 → 20.4, p = 0.77).
* The most honest check is the model without weather, because ENTSO-E history starts in
  2023 and it could therefore be judged on the validation year *before* the test year was
  looked at: there the gain is small and not significant (17.4 → 17.3, p = 0.62), while
  on the test year it is clearer (22.0 → 21.1, p = 0.05) and the bias shrinks from −5.3 to
  −3.3 EUR/MWh. A plausible reading: the test year had larger supply-side swings (nuclear
  outages, a drier hydro balance) that the fundamentals capture, while much of the load
  signal was already in our temperature forecasts. The improvement is therefore real but
  smaller than the effect of weather, and should be confirmed on live data.
* An equal-weight average of LEAR and LightGBM beats both (18.8 vs 19.6, DM p < 0.001),
  although LightGBM alone is worse than LEAR: their errors are only partly correlated.
  Equal weights mean nothing was fitted on the test year.
* Weather forecasts (temperature in Stockholm/Gothenburg, 100 m wind in SE2, SE3 and
  DK/DE, all issued ≥ 48 h before delivery) give the largest gain so far: test MAE
  22.0 → 19.6 EUR/MWh (−11 %, DM p < 0.001).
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

## Uncertainty intervals (stage 3)

Quantiles 5 %, 10 %, …, 95 % for every hour, built on top of the point forecasts by learning
the model's own error distribution over the last 182 days (all known before gate closure).
Scored with the pinball loss averaged over the 19 quantiles (lower is better; it rewards
both calibration and narrow intervals) and the coverage of the central 50 % and 90 % intervals.

| Method | Val. pinball | Val. cover 50 / 90 % | Test pinball | Test cover 50 / 90 % | Test width 90 % |
|---|---|---|---|---|---|
| **Errors on asinh scale (chosen on validation)** | **6.60** | **49.6 / 89.5** | 7.08 | **50.0 / 88.5** | 88 |
| QRA on LEAR and LightGBM | n/a | n/a | **6.97** | 48.9 / 85.3 | 75 |
| QRA on one model | 6.61 | 48.9 / 89.0 | 6.99 | 48.7 / 86.3 | 77 |
| Empirical errors | 6.76 | 45.9 / 87.1 | 7.04 | 45.4 / 84.5 | 68 |
| Naive weekday + empirical errors | 10.55 | 46.0 / 87.2 | 13.25 | 45.5 / 84.1 | 127 |

Validation uses the no-weather LEAR as base model, test the LEAR + LightGBM ensemble
(UMM variant). Width in EUR/MWh.

* Every method beats the naive benchmark clearly: pinball loss −37 % on validation and −47 % on
  test (DM p < 0.001).
* The method was chosen on the validation year *before* the test run: errors measured on an
  asinh scale, so intervals widen when prices are high and narrow near zero (price errors
  are strongly heteroscedastic). On test it is the best calibrated (50.0 % and 88.5 %
  coverage) but its pinball loss is slightly higher than QRA's (7.08 vs 6.97, DM p = 0.06,
  not significant at 5 %): QRA gives narrower intervals that cover too little (85 % instead
  of 90 %). For a risk user (a battery bidding into the auction, a trader sizing a
  position) honest coverage matters more than a marginally lower score, so the asinh
  method stays the default.
* Every method covers somewhat less than 90 % on test. The test year was more volatile than
  the 182 days each forecast calibrates on; coverage varies by quarter between 85 % and
  93 %. Misses are symmetric (6.1 % below the 5 % quantile, 5.5 % above the 95 %).
* The Kupiec coverage test rejects 90 % coverage for all methods on test, but with 8,760
  correlated hourly observations it rejects even small deviations; treat it as indicative.
* QRA follows Nowotarski & Weron (2015); the empirical methods are a form of split
  conformal prediction with a rolling calibration window.

![Quantiles](../reports/quantiles_test.png)

![MAE](../reports/mae_test.png)
![Nuclear UMMs](../reports/nuclear_umm.png)

*Left: the 2025 annual outage of Oskarshamn 3 was announced in 2021 for three weeks and
extended 13 times to seven months. Using only the final revision would leak that
knowledge into April. Right: available SE3 nuclear capacity as the model sees it
(nominal minus announced outages, using only revisions published before 11:00 on D-1)
against realised output.*
![Example](../reports/example_test.png)

## Forecasts 2–7 days ahead

Day-ahead is what the auction needs, but a trader or a battery operator also plans the rest of
the week. Days 2–7 use **direct models**: a separate LEAR and LightGBM for each horizon h,
trained on what is known on the issue day D-h (prices up to D-h, weather forecasts issued
h + 1 days before delivery, reservoir levels compared with normal and nuclear UMMs as known on D-h; the TSO load
forecast only exists for tomorrow and is left out). Iterating the day-ahead model on its own
forecasts was rejected: errors compound and the weather inputs it was trained on do not exist
that far ahead. The table is a rerun of the present models on the test year. The specification was fixed before the first run; two inputs
have been added since, each after a test with a rule set in advance: the [hydro balance](experiments.md#hydro-balance-in-the-27-day-models-0923--lower-error-live)
and our own [wind, solar and German load forecasts](experiments.md#wind-solar-and-german-residual-load-27-days-ahead-27--lower-error-live).

| Days ahead | Ensemble MAE | Best naive MAE | Skill | Pinball | Cover 50 / 90 % |
|---|---|---|---|---|---|
| 1 | 18.3¹ | 32.3 (D-1) | 43 % | 7.1 | 50 / 88 |
| 2 | 22.4 | 34.9 (mean of last 7 known days) | 36 % | 8.3 | 48 / 87 |
| 3 | 24.9 | 35.7 | 30 % | 9.2 | 48 / 87 |
| 4 | 27.4 | 36.3 | 24 % | 10.2 | 49 / 86 |
| 5 | 30.2 | 36.9 | 18 % | 11.1 | 49 / 86 |
| 6 | 32.2 | 37.6 | 14 % | 11.7 | 48 / 86 |
| 7 | 32.4 | 38.0 | 15 % | 11.7 | 48 / 87 |

¹ Before the wind and solar inputs were added; 17.4 with them.

* The model beats every naive forecast at every horizon (DM p ≤ 0.002), but the skill falls
  from 43 % to about 14 %. Most of the drop happens from day 1 to day 2, when yesterday's price
  for the same auction and the TSO load forecast are no longer available, and after day 4,
  when weather forecasts lose skill.
* The ensemble beats both its members on every day.
* Day 7 is slightly optimistic: some of its archived weather runs are from after the issue time
  ([why](experiments.md#wind-solar-and-german-residual-load-27-days-ahead-27--lower-error-live)).
* Intervals widen with the horizon (90 % width 88 → 136 EUR/MWh) and stay close to nominal
  coverage, again slightly below 90 % as for day-ahead.

![MAE by horizon](../reports/mae_by_horizon.png)
