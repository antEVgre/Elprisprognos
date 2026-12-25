# SE3 day-ahead electricity price forecasting

A from-scratch system for forecasting the Nordic day-ahead (SDAC) electricity price
in bidding zone **SE3** (Stockholm/central Sweden), built step by step with an
honest, leakage-free evaluation.

**Status:** stage 1 (price-only pipeline, naive benchmarks, LEAR) and stage 2a
(calendar, neighbouring-zone prices, weather forecasts), a LightGBM + LEAR ensemble and
stage 2b (ENTSO-E fundamentals: load forecast, nuclear output, hydro reservoirs, more
neighbouring zones), stage 2c (nuclear outages from REMIT UMMs, point-in-time) and
stage 3 (probabilistic forecasts: quantiles and uncertainty intervals) and stage 2d (own wind/solar
forecasts and German residual load, see *Wind, solar and German residual load*) done. Stage 4, a
daily live forecast with a dashboard, runs on GitHub Actions (see *Live forecast*). A battery that
trades on the forecast captures 84 % of the profit of perfect foresight (see *What the forecast is worth*). Tomorrow's price is also
forecast per 15 minutes (see *A price per 15 minutes*), with a range for what a battery could earn (see *How sure is a battery's daily profit?*).

A step-by-step walkthrough of the code, the market mechanisms behind each choice and exercises (in Swedish) is in [`docs/walkthrough.md`](docs/walkthrough.md).

## Results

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
| LEAR + calendar + neighbour prices D-1 + weather | n/a¹ | 19.7 | 0.58 |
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
(no tuning), but the test year has now been used for nine rounds of model comparisons; the daily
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

### Uncertainty intervals (stage 3)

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

![Quantiles](reports/quantiles_test.png)

![MAE](reports/mae_test.png)
![Nuclear UMMs](reports/nuclear_umm.png)

*Left: the 2025 annual outage of Oskarshamn 3 was announced in 2021 for three weeks and
extended 13 times to seven months. Using only the final revision would leak that
knowledge into April. Right: available SE3 nuclear capacity as the model sees it
(nominal minus announced outages, using only revisions published before 11:00 on D-1)
against realised output.*
![Example](reports/example_test.png)

### Wind, solar and German residual load: −4.6 %

German **residual load** (load minus wind and solar) is the textbook driver of continental prices:
it is the demand that thermal plants, imports and storage must cover, so it decides how far up the
German merit order the price goes. SE3 couples to Germany through SE4 and DK in many hours, so it
should matter here too. Day-ahead wind and solar forecasts for the zones around SE3 are the
other half of the same story.

**The obvious source leaks.** ENTSO-E publishes the TSOs' day-ahead wind and solar forecasts
(article 14.1.d), but only by 18:00 on D-1, after the auction. Checked on 2026-12-19 at 10:30,
11:07 and 11:31 CET: the German day-ahead *load* forecast for the next day was there, the wind
and solar forecasts for DE-LU, DK1, DK2, SE3 and SE4 were not. So we build our own, as a trading
desk would ([`renewables.py`](src/elprisprognos/renewables.py)):

* **Weather:** Open-Meteo runs issued ≥ 48 h before each hour (as for the other weather inputs):
  100 m wind at 23 points where the wind fleets are, onshore and offshore, and solar radiation at
  12 points where the solar fleets are.
* **Weather → MW:** realised generation (ENTSO-E A75) regressed on a generic turbine power curve
  at each point (wind) or on radiation (solar), non-negative weights, refitted weekly on data up to
  D-2 (365 days for wind, 90 for solar, which grows fast). `tests/test_renewables.py` checks that
  output from D-1 on is never used. The one setting chosen by looking at data (radiation is a
  preceding-hour mean and has to be moved back one hour, which halved the German solar error) was
  chosen on April–December 2025, before the test year.
* **Two new hourly inputs**, nothing else changed: `res_load_DE` = German TSO load forecast minus
  our DE wind and solar forecast, and `vre_nordic_south` = our wind + solar summed over SE3, SE4,
  DK1 and DK2. Day-ahead model only (the load forecast exists for D+1 only).

Design and decision rule (go live only if the ensemble improves with DM p < 0.05) fixed before
the run ([`scripts/run_res_experiment.py`](scripts/run_res_experiment.py)). Test year:

| Model | Without | With own forecasts | DM p | Oracle (TSO forecasts, leaks) |
|---|---|---|---|---|
| **Ensemble (production)** | 18.28 | **17.44** | < 0.001 | 16.88 |
| LEAR | 19.21 | 18.54 | 0.011 | 18.13 |
| LightGBM | 20.33 | 18.98 | < 0.001 | 18.44 |

| Generation forecast, test year, MAE in MW | Mean output | Ours (≥ 48 h, before gate closure) | TSO (after gate closure) |
|---|---|---|---|
| Wind DE-LU | 16,218 | 3,235 | 1,462 |
| Solar DE-LU | 9,721 | 1,295 | 672 |
| Wind DK1 | 1,895 | 462 | 536 |
| Wind DK2 | 538 | 143 | 122 |
| Wind SE3 | 1,302 | 301 | 61² |
| Wind SE4 | 621 | 162 | 28² |

* **The largest gain since weather was added:** ensemble 18.28 → 17.44 EUR/MWh (−4.6 %,
  DM p < 0.001), rMAE 0.54 → 0.52. Both members improve; LightGBM most, as expected for
  an input whose effect is non-linear (residual load matters most when it is high).
* The gain is largest when German residual load is high (MAE 25.8 → 24.2 in the top quartile of
  hours, mean price 132 EUR/MWh) but present in all quartiles (13.7 → 13.1 in the lowest).
  The bias does not improve (−4.5 → −5.8 EUR/MWh): the new inputs sharpen the hour-to-hour shape,
  not the level.
* **Why it helps when our wind speeds already were in the model:** the old inputs were four wind
  speeds at single points. The new ones are capacity-weighted MW over whole fleets including
  offshore and solar, combined with the TSO's load forecast into the quantity the German merit
  order actually responds to.
* **The oracle** shows how much better wind information is worth: TSO forecasts would give
  16.88. Our own forecasts capture 60 % of that gain. The rest is mostly forecast age (ours are
  ≥ 48 h old, the TSO's a few hours) and a crude mapping. A fresher weather run (the 00 UTC run of
  D-1 is available hours before gate closure) is the obvious next step.
* ² The Swedish "forecasts" on ENTSO-E are suspiciously close to realised output (solar MAE 6 MW,
  correlation 1.00), probably overwritten after the fact. One more reason not to use them.
* The test year has now been used for eight comparisons; the live track record is the real check.

### Fresher weather run: real, but not significant on its own (not live)

Our weather inputs are at least 48 h old because the Previous Runs API only offers whole-day
lags, and the 24 h lag leaks (for 22:00 on D it is the run from 22:00 on D-1, after gate
closure). The freshest run a forecaster really has at gate closure is the **00 UTC run of D-1**:
Open-Meteo reports ECMWF's 00 UTC run complete at about 06:30 UTC (06:32 on 2026-12-19), and the
06 UTC run only around 12:30 UTC. [`weather_runs.py`](src/elprisprognos/weather_runs.py) fetches
exactly that run (ECMWF IFS 9 km, Open-Meteo Single Runs API, archived from March 2024) for all
40 points, and from the same download the 00 UTC run of D-2 as a control: same model, one day
staler. All weather inputs change at once (temperature, wind speeds and the wind/solar MW
forecasts). Design and decision rule (live only if the ensemble beats production with
DM p < 0.05) fixed before the run ([`scripts/run_fresh_weather_experiment.py`](scripts/run_fresh_weather_experiment.py)).

| Test MAE, EUR/MWh | Production (best-match blend, ≥ 48 h) | ECMWF, run D-2 00 UTC | **ECMWF, run D-1 00 UTC** | Fresh vs production, DM p | Fresh vs D-2, DM p |
|---|---|---|---|---|---|
| Ensemble | 17.44 | 17.79 | **17.15** | 0.064 | < 0.001 |
| LEAR | 18.54 | 18.90 | 18.48 | 0.71 | 0.012 |
| LightGBM | 18.98 | 19.03 | 18.40 | 0.007 | 0.001 |

* **Freshness is worth about 3.6 %:** with the model held fixed, one day fresher lowers the
  ensemble MAE from 17.79 to 17.15 (p < 0.001), and our German wind forecast from 3,419 to 2,885 MW
  MAE. The gain is largest in the evening peak (hours 17–21, up to 1.8 EUR/MWh at 19:00).
* **But a single model is worse than Open-Meteo's blend:** at the same staleness, ECMWF alone is
  2 % worse than the multi-model "best match" we use now (17.79 vs 17.44). The two effects partly
  cancel, and the fresh run beats production by only 1.6 % (17.44 → 17.15, p = 0.064). That misses
  the rule, so **production is unchanged**. Choosing now to go live anyway, after seeing the
  number, would be exactly the test-set tuning the rule is there to prevent.
* The clear next step is to get both: a fresh run *and* several models. Most other models are only
  archived in the Single Runs API from April 2026, too short to backtest, so this is now tested
  forward on live data (*Shadow test*, below).

### Several calibration windows for LEAR: worse, not live

In the EPF literature, averaging LEAR forecasts fitted on different calibration windows is one of
the cheapest robust gains (Marcjasz, Serafin & Weron 2018; Hubicka, Marcjasz & Weron 2019; Lago et
al. 2021 average 56, 84, 1092 and 1456 days). The idea: a short window adapts quickly to a new
price level, a long one is stable, and their errors partly cancel. Tested with windows of
**56, 84, 364 and 728 days**, equal weights, fixed before any result was seen, together with the
decision rule (live only if the ensemble beats production with DM p < 0.05)
([`scripts/run_windows_experiment.py`](scripts/run_windows_experiment.py)). A 3-year window is not
possible with the live inputs: the weather and wind/solar archive starts in spring 2024.

| MAE, EUR/MWh (bias) | 56 d | 84 d | 364 d | 728 d (production) | **Average of the four** | DM p, average vs 728 d |
|---|---|---|---|---|---|---|
| Validation: LEAR + calendar + neighbour prices | 20.86 (−3.4) | 20.29 (−3.5) | 17.93 (−3.7) | **17.44** (−3.7) | 18.29 (−3.6) | 0.001 (worse) |
| Test: LEAR, live inputs | 23.00 (−4.9) | 21.94 (−5.2) | 20.86 (−9.8) | **18.53** (−4.5) | 19.54 (−6.1) | 0.028 (worse) |
| Test: ensemble with LightGBM | | | | **17.39** (−5.7) | 18.20 (−6.6) | 0.004 (worse) |

* **Averaging over windows makes the forecast worse in both years**, so production is unchanged.
  The validation year had not been used for this question, which makes it the cleaner evidence;
  the test year agrees.
* **Short windows are far worse here than in the literature** (56 days: +20 % on validation,
  +24 % on test). Two reasons, both specific to this setup. SE3 prices follow seasonal hydro and
  weather patterns that a two-month window never sees, so the short model has to extrapolate from
  the last eight weeks. And the live LEAR has 472 features: with 56 training days the AIC must
  assume a noise variance (we use var(y), what the original LEAR implementation did), and the
  resulting models are both sparse and noisy. On validation, where the 364-day window has more days
  than features and needs no such assumption, it is still worse than 728 days.
* **The level bias does not shrink, it grows** (ensemble −5.7 → −6.6 EUR/MWh). Short windows
  over-forecast in calm quarters and under-forecast when prices jump: in Q4 2026 (mean price
  128 EUR/MWh) the window average is −14.7 against −6.9 for 728 days. They chase the last weeks'
  level rather than anticipate the next. Fixing the bias needs information about the coming level
  (hydro balance, forward prices), not faster adaptation.
* Short windows need fewer training days than features, so
  [`LEAR`](src/elprisprognos/models.py) now falls back to var(y) as the AIC noise variance when
  n ≤ p. The production model (728 days, n > p) is unaffected.
* The test year has now been used for about ten comparisons. A negative result costs nothing in
  that respect, but it is one more reason to let the live scores judge the next change.

### Gas price (TTF) as an input: no gain

Tested whether the Dutch TTF gas price, Europe's gas benchmark, improves the forecast. Source:
Yahoo Finance `TTF=F` (front-month future, daily close from October 2017, free but unofficial).
Only the last close **on or before D-2** is used, because the D-1 settlement is published after
gate closure. Two daily columns were added to each model, nothing else changed: the level and the
5-trading-day log change. Design fixed before any result was seen
([`scripts/run_gas_experiment.py`](scripts/run_gas_experiment.py)).

| Model (with vs without gas) | Validation MAE | DM p | Test MAE | DM p |
|---|---|---|---|---|
| **Ensemble, all inputs (production)** | n/a | | 18.22 vs 18.28 | 0.40 |
| LEAR, all inputs | n/a | | 19.32 vs 19.21 | 0.19 |
| LightGBM, all inputs | n/a | | 20.11 vs 20.33 | 0.08 |
| LEAR + calendar + neighbours + ENTSO-E (no weather) | 17.32 vs 17.26 | 0.15 | 21.10 vs 21.00 | 0.49 |
| LEAR + calendar + neighbour prices | 17.49 vs 17.44 | 0.48 | 22.05 vs 22.03 | 0.85 |
| LEAR + calendar only (no neighbour prices) | 17.97 vs 17.89 | 0.36 | 22.44 vs 22.81 | 0.07 |

* **Gas adds nothing measurable** once the D-1 prices of Germany and the other neighbours are in
  the model. On the validation year it is marginally worse for every model; on the test year the
  production ensemble moves 18.28 → 18.22 EUR/MWh (−0.3 %, p = 0.40). The model stays without gas.
* The only hint of a gain is in the model **without** neighbour prices (test 22.81 → 22.44,
  p = 0.07, bias −8.2 → −6.5): gas does carry level information, but the German D-1 price
  already prices it in, one day fresher and translated into power prices by the actual merit order.
* Why so little for SE3: gas sets the price only in the hours when SE3 imports the continental
  marginal cost; most of the time hydro, nuclear and wind set it. Daily changes of TTF and of
  the daily mean SE3 price are uncorrelated (ρ = 0.01; DE: 0.05), and yearly correlations
  between the levels swing from −0.07 (2024) to 0.70 (2019).
* Data caveats: about nine missing trading days a year (ICE holidays, handled by taking the last
  known close), and month-end jumps when the front-month contract rolls (e.g. +37 % on
  2019-09-30). A day-ahead gas price would be the cleaner signal but has no free history.

### Hydro balance instead of raw reservoir levels: not for day-ahead, live for days 2–7

About half of Nordic generation is hydro, and reservoir water is offered at its **water value**:
the expected future price a producer gives up by using the water now. When reservoirs are fuller
than normal for the time of year, water values fall and with them the whole Nordic price level.
Market analysts follow this as the **hydro balance**, the deviation from normal of the energy
stored as reservoir water, snow and ground water. Our forecasts are on average too low
(bias −5.7 EUR/MWh on the test year), so the hydro balance was the obvious candidate.

The model already had the raw Swedish and Norwegian reservoir filling (TWh). A raw level mixes
the seasonal cycle (reservoirs are always low in April and full in October) with the anomaly, and
only the anomaly says something the calendar does not. [`hydro.py`](src/elprisprognos/hydro.py)
therefore turns it into the hydro balance we can measure:

* **Deviation from normal**, Sweden and Norway separately, TWh: filling minus the mean of the same
  ISO week in *earlier* years only (ENTSO-E history from 2015, downloaded once; at least three
  years before a normal is defined). Using all years would let 2026 reservoirs shape the "normal"
  that a 2024 forecast sees.
* **Its 4-week change** (SE + NO): is the balance improving or worsening?
* Same publication delay as before: a weekly value is known 17 days after the week starts
  (the regulation deadline is the third working day after the week, nine days; the extra week is
  margin for holidays). `tests/test_hydro.py` checks both the normal and the delay.
* Snow and soil water, the rest of the hydro balance, are not included: there is no free official
  series, and an ERA5 snow proxy from Open-Meteo is the obvious extension.

![Hydro balance](reports/hydro_balance.png)

The relationship is real: monthly SE3 prices and the Nordic deviation correlate at −0.42 over
2018–2026 (−0.39 for 12-month changes). The wet spring of 2025 (+20 TWh) came with low prices, and
the dry autumn of 2026 (−10 TWh) with the highest prices since 2022. But 2021–2022 shows the limit:
the gas crisis drove prices regardless of water.

Design and decision rule (live only if the day-ahead ensemble beats production with DM p < 0.05)
fixed before the run ([`scripts/run_hydro_experiment.py`](scripts/run_hydro_experiment.py)). Each
model is re-run with raw levels and with the hydro balance on the same data, nothing else changed.

| MAE, EUR/MWh (bias) | Raw reservoir levels | Hydro balance | DM p |
|---|---|---|---|
| Validation: LEAR + calendar + neighbours + ENTSO-E (no weather) | **17.26** (−3.3) | 17.64 (−2.3) | 0.04 (worse) |
| **Test: day-ahead ensemble (production)** | 17.39 (−5.7) | **17.26** (−4.9) | 0.22 |
| Test: day-ahead LEAR | **18.53** (−4.5) | 18.69 (−3.9) | 0.12 |
| Test: day-ahead LightGBM | 18.86 (−7.0) | **18.43** (−5.9) | 0.013 |
| *Exploratory, 7 days ahead: ensemble* | 33.74 (−17.2) | **32.98** (−14.2) | 0.036 |
| *7 days ahead: LEAR* | 33.22 (−14.8) | **33.20** (−14.2) | 0.97 |
| *7 days ahead: LightGBM* | 36.33 (−19.6) | **34.54** (−14.2) | 0.006 |

* **Production is unchanged.** The ensemble improves by 0.7 % (17.39 → 17.26, p = 0.22), well
  short of the rule. The cleaner evidence, the validation year, points the other way: LEAR gets
  slightly but significantly worse. (The test year has now been used for about eleven comparisons.)
* **Trees gain, the linear model loses.** LightGBM improves significantly (p = 0.013); LEAR gets
  worse in both years. The likely reason is extrapolation. The 2025 hydro surplus (+20 to +30 TWh)
  was far outside the two years LEAR trained on, and a linear coefficient extrapolates it straight
  into the price; in Q1 2025 the hydro LEAR flips from under- to over-forecasting (bias −4.4 →
  +1.6). A tree can only say "wetter than anything seen", which is the safer answer. Since the
  ensemble is an equal average, a gain in one member is halved and a loss in the other subtracts.
* **The bias shrinks a little, but it is not mainly a level problem.** Bias −5.7 → −4.9 on test,
  −3.3 → −2.3 on validation, and in every test quarter except the last two weeks of 2025. But 62 % of the test-year bias
  comes from the 5 % of hours with the largest under-forecasts, i.e. price spikes; without them
  the bias is −2.3. The median error is −3.6. Part of a negative mean error is built in: the models
  fit a median-like target (asinh scale, L1 loss for LightGBM), and SE3 prices are right-skewed,
  so the mean of the errors is pulled down by the spikes even for an unbiased median forecast.
  The remaining under-forecasting sits in Q4 2026 (bias −10, mean price 128 EUR/MWh), where the
  hydro balance changes nothing: the slow water state is already in yesterday's price; what the
  model misses is when the system gets tight.
* **A week ahead the hydro balance helps more** (ensemble 33.74 → 32.98, −2.2 %, p = 0.036; bias
  −17.2 → −14.2), as expected: the further ahead, the older the newest known price and the more a
  slow state variable has to say about the level. This was exploratory, so horizons 2–7 got
  their own pre-registered test (*Hydro balance in the 2–7 day models*, below), which they passed.
* **What this suggests next:** spikes are driven by scarcity in specific hours, mostly when
  imports into SE3 are capped, so transmission capacity (flow-based domain, NTCs, SE2→SE3
  outages) targets the actual error better than more slow-moving fundamentals. For the level, the
  forward curve is the market's own aggregate of hydro, fuel and outlook.

### Transmission outages around SE3: no gain, not live

The previous experiment (hydro balance, PR 15) found that most of the remaining under-forecasting
comes from a few spike hours, and the obvious suspect is transmission: SE3 is a transit zone
between cheap northern hydro (via the SE2→SE3 cut, ~7 GW) and the continent (via SE4 and its
cables to Germany, Poland, Lithuania and Denmark). When the cut to the north is reduced, SE3
decouples from the cheap zones; when the export cables are reduced, it decouples from Germany.

**What capacity data is known before the auction.** Since 30 October 2024 the Nordic market uses
**flow-based market coupling**: there is no single capacity per border any more, but a set of
constraints on critical network elements (PTDFs and remaining available margins) inside which
the auction chooses the net positions of all zones. The Nordic TSOs no longer publish day-ahead
NTCs on ENTSO-E (the API returns nothing for any SE3 border, before or after the switch). The
flow-based parameters themselves are published by JAO each morning before gate closure, but
their history starts at go-live, less than half of a 728-day training window. What ENTSO-E does have for the whole period is the
TSOs' **REMIT outage messages for transmission** (document type A78): Svenska kraftnät reports
every planned reduction of a corridor as the remaining capacity per direction, e.g. "SE2→SE3
5,700 MW from 19 April to 17 September 2025", usually weeks or months ahead.

[`transmission.py`](src/elprisprognos/transmission.py) downloads them with the same
leakage control as the nuclear UMMs: the full revision history of every message (3,156
messages, about 18,000 revisions, up to 168 for one message), and for delivery day D only the
latest revision created before 11:00 CET on D-h. `tests/test_transmission.py` checks the cutoff,
revisions and cancellations. Four hourly inputs, fixed before the run, in MW of announced
reduction from nominal capacity: the SE2→SE3 cut, all other imports into SE3 (NO1, FI, DK1,
SE4), exports out of SE3, and SE4's links to the continent and the Baltics.

Design and decision rule (live only if the day-ahead ensemble beats production with DM p < 0.05)
fixed before the run ([`scripts/run_transmission_experiment.py`](scripts/run_transmission_experiment.py)).
Each model is re-run with and without the four series on the same data.

| MAE, EUR/MWh (bias) | Without | With transmission outages | DM p |
|---|---|---|---|
| Validation: LEAR + calendar + neighbours + ENTSO-E (no weather) | 17.26 (−3.3) | **17.19** (−3.4) | 0.41 |
| **Test: day-ahead ensemble (production)** | **17.39** (−5.7) | 17.41 (−6.3) | 0.86 |
| Test: day-ahead LEAR | **18.53** (−4.5) | 18.58 (−5.9) | 0.62 |
| Test: day-ahead LightGBM | 18.86 (−7.0) | **18.67** (−6.7) | 0.20 |
| *Exploratory, 7 days ahead: ensemble* | **33.74** (−17.2) | 35.00 (−20.1) | < 0.001 (worse) |
| *7 days ahead: LEAR* | **33.22** (−14.8) | 34.49 (−19.6) | 0.001 (worse) |
| *7 days ahead: LightGBM* | **36.33** (−19.6) | 37.04 (−20.7) | 0.03 (worse) |
| *Test ensemble, 5 % highest-price hours (438 h, mean 245 EUR/MWh)* | 52.7 (−44.9) | 51.8 (−44.7) | – |

* **Production is unchanged.** The ensemble is flat (17.39 → 17.41, p = 0.86), and the
  validation year shows no significant gain either. The spike hours, which this was meant to fix,
  improve by under 2 % and their bias does not move. (The test year has now been used for about
  twelve comparisons, so a small gain here would have needed live confirmation anyway.)
* **Why it does not help: the signal is slow.** The announced SE2→SE3 reduction changes by more
  than 100 MW from one day to the next on only 7 % of test-year days, and within a day on 5 %.
  Most messages are long "operational security" reductions that run for months. A state that
  persists is already in yesterday's SE3 and neighbour prices, which the model sees. This is the
  same lesson as for nuclear outages and the hydro balance: a fundamental helps a day-ahead model
  only if it changes overnight in a way the price has not yet absorbed.
* **The days with reductions are harder, but not because of the reduction.** The ensemble error
  is 19.7 on days with an announced SE2→SE3 reduction against 13.6 on days without; that gap is
  the same with and without the new inputs, so the reductions mark difficult periods (high
  prices, tight system) rather than explain the errors within them.
* **Flow-based makes outage messages a weaker proxy.** Under flow-based coupling the binding
  constraint in a given hour is a network element and its margin, which depends on the whole
  Nordic dispatch; an NTC-style "5,700 MW" on one corridor is only an approximation of what the
  auction actually allows. LightGBM, which can use the inputs non-linearly, gains a little
  (18.86 → 18.67, p = 0.20); LEAR, which must use them linearly, loses a little.
* **A week ahead it hurts** (ensemble 33.74 → 35.00, p < 0.001; worse for both members and in
  spike hours). Outage messages are known that far ahead, so the information is there, but the
  week-ahead models have only old prices to anchor on and 96 extra hourly columns to fit; the
  long reductions correlate with price levels in the training window (e.g. summer maintenance)
  in ways that do not carry over. The bias grows from −17 to −20, i.e. the inputs push the level
  the wrong way. Exploratory, no decision attached, and the multi-day models are unchanged.
* **What would target the spikes better:** the flow-based parameters themselves, tested below.

#### Follow-up: the flow-based domain itself (JAO): worse, not live

The direct capacity signal is the flow-based domain. JAO's Nordic publication tool gives, for every
hour, the **min and max net position** of each zone: the largest import and export the domain
allows that zone when all others adapt (for SE3 on average −12 GW to +15 GW, with a standard deviation
of about 1.2–1.4 GW). [`flowbased.py`](src/elprisprognos/flowbased.py) downloads it from go-live
(30 October 2024) and keeps a row only if JAO last modified it before 11:00 CET on D-1; the 3 % of
test-year hours that were published or revised later get the same hour of the day before
(`tests/test_flowbased.py`). Four hourly inputs: min and max net position of SE3 and SE4.

There is no validation year (the history starts six weeks before it). Rule fixed before the run
([`scripts/run_flowbased_experiment.py`](scripts/run_flowbased_experiment.py)): live only if the
day-ahead ensemble beats production with DM p < 0.05. Because LEAR drops training days with
missing inputs, the flow-based LEAR trains only on days after go-live (about 410 days at the start
of the test year instead of 728); a control, `lear_h1_short`, is the production LEAR on exactly
those days.

| Test year, day-ahead, MAE (bias) | Production | Same, short window (control) | + flow-based | DM p vs production / vs control |
|---|---|---|---|---|
| **Ensemble** | **17.39** (−5.7) | 17.77 (−7.1) | 17.82 (−7.2) | 0.015 (worse) / 0.71 |
| LEAR | **18.53** (−4.5) | 19.05 (−7.2) | 19.38 (−7.3) | 0.003 (worse) / 0.02 (worse) |
| LightGBM | 18.86 (−7.0) | – | **18.78** (−7.1) | 0.52 |
| *Ensemble, 5 % highest-price hours* | 52.7 (−44.9) | – | 52.7 (−46.2) | – |

* **Production is unchanged.** The ensemble gets significantly worse, and the control shows why:
  almost all of the loss is the shorter training window (17.39 → 17.77), not the new inputs
  (17.77 → 17.82, p = 0.71). LightGBM, which keeps the full window and treats the pre-go-live
  inputs as missing, is flat. The spike hours do not improve at all.
* **Why a capacity bound does not predict the price.** Min/max net position says how far SE3
  *could* go, not where the auction ends up. Our reading (not tested here): the bound binds in
  few hours, a bound that does not bind carries no price information, and when it does bind,
  the D-1 prices of SE3 and its neighbours often already show the congestion. A linear model
  cannot tell binding from non-binding hours.
* **What is left for the spikes.** Both capacity experiments point the same way: what the
  day-ahead model misses is not *how much* SE3 can import but *whether the system is tight*, i.e.
  the interaction of low wind, high load, nuclear availability and constrained imports in the
  same hours. That calls for a target-specific model (e.g. a spike classifier or quantile
  regression on the upper tail with interaction features) rather than one more input to the
  mean model, and for fresher information on the day (the weather shadow test).

### A separate model for price spikes: the probability is live, the price correction is not

Four experiments (gas, hydro balance, transmission outages, flow-based) left the spike hours
unexplained. This one changes the question instead of the inputs: not "what is the price?" but "**will
this hour be a spike?**" ([`spikes.py`](src/elprisprognos/spikes.py)).

**Definition.** An hour is a spike when it clears above the 95th percentile of the last 90 days' hourly
prices. That threshold is known before gate closure and follows the price level (on average 142
EUR/MWh in late 2025, 195 in Q4 2026).

**Benchmark.** The production forecast already implies a probability: its point forecast plus its own
errors over the last 182 days. A spike model is only worth having if it beats that.

**Model.** The plain average of three probabilities: the implied one; a LightGBM classifier on
load, wind, solar, German residual load, nuclear outages, *their change since yesterday* and
yesterday's prices relative to the threshold; and a small logistic regression that also sees the
production forecast. Nine probability variants were compared on the validation year only, and this one had
the lowest Brier score. The model and two decision rules (p < 0.05 for each) were committed before the
test year was run ([`scripts/run_spike_experiment.py`](scripts/run_spike_experiment.py)).

| Probability of a spike | Validation Brier | Test Brier | Test AUC | Test: alarms at p > 50 % that were right / spike hours caught |
|---|---|---|---|---|
| Implied by the production forecast | 0.0333 | 0.0399 | 0.958 | 70 % / 59 % |
| LightGBM on fundamentals | 0.0339 | 0.0399 | 0.960 | 73 % / 46 % |
| Logistic | 0.0313 | 0.0407 | 0.957 | 69 % / 60 % |
| **Average (spike model)** | **0.0307** | **0.0376** | **0.964** | 74 % / 56 % |
| *DM p, average vs implied* | 0.023 | 0.023 | | |

| Point forecast, MAE in EUR/MWh (bias) | Validation | Test | DM p (test) |
|---|---|---|---|
| Production | 14.97 (−3.6) | 17.39 (−5.7) | |
| **Moved towards the typical spike price in proportion to the probability** | **14.48** (−0.2) | 17.16 (−2.2) | 0.24 |
| Control: same correction, implied probability only | 14.86 (−0.6) | 17.40 (−1.9) | 0.97 |
| Control: production plus the median of its past errors | 15.10 (−5.2) | **16.99** (−1.3) | 0.13 |

* **Rule 1 passes: the probability goes live.** It beats what the price forecast already says by
  about 6 % in Brier score on the test year and 8 % on validation. No member is significantly better
  than the implied probability alone; the gain comes from averaging models that err differently.
* **It is well calibrated on the test year.** Hours given 50–70 % became spikes 61 % of the time, hours given more
  than 70 % did so 87 % of the time, and hours below 2 % practically never.
* **Rule 2 fails: the price forecast is unchanged.** The correction was significant on validation
  (p = 0.02) but not on test (17.39 → 17.16, p = 0.24). Errors in spike hours fall (44.1 → 36.1), but
  part of that is automatic, since any upward shift helps in hours selected for being expensive. The
  cost shows in all other hours (15.0 → 15.5).
* **A warning from the controls.** On the test year, simply adding the median past error does at least as well
  (16.99), yet it was *worse* than production on validation. Neither is a reliable improvement, and
  picking the shift now would be tuning on the test year.
* **How strong is the evidence?** There were 706 spike hours but only 110 spike days, in clusters, and the test
  year has been used for more than a dozen comparisons. p = 0.023 is moderate evidence. The gain is
  also uneven: in Q3 2026 the spike model was slightly worse than the benchmark. The live score decides.
* The validation base differs from production: the live LEAR could not be trained that early, so the
  no-weather LEAR took its place in the ensemble.

**Live.** Every morning run stores tomorrow's risk per hour in `live/spikes.parquet` (day-ahead only), shows it on
the dashboard and scores it against the implied probability. The members' own out-of-sample forecasts,
which the model learns from, start in `seed/spike_members.parquet` and continue in
`live/members.parquet`.

### Hydro balance in the 2–7 day models: −1.9 %, live

The 7-day result above was exploratory, so the multi-day models got their own test. Design and
decision rule fixed and committed before the run
([`scripts/run_hydro_horizons.py`](scripts/run_hydro_horizons.py)): for each horizon 2–6, the live
direct model with raw reservoir levels against the same model with the hydro balance, re-run side
by side. **One** pooled Diebold-Mariano test over the five horizons (daily loss differentials
averaged over h = 2..6, Newey-West), so there is one decision and no multiple-testing problem.
Day 7 was left out because its result had already been seen. Rule: horizons 2–7 switch together
if the pooled test favours the hydro ensemble with p < 0.05 and no single horizon is significantly
worse.

| Days ahead | Ensemble, raw levels (bias) | **Ensemble, hydro balance** (bias) | DM p | LEAR raw → hydro | LightGBM raw → hydro |
|---|---|---|---|---|---|
| 2 | 24.30 (−9.9) | **24.08** (−8.7) | 0.15 | 25.40 → 25.39 | 25.57 → 25.34 |
| 3 | 26.71 (−12.3) | **26.33** (−10.7) | 0.052 | 28.02 → 27.81 | 27.54 → 27.22 |
| 4 | 29.22 (−14.2) | **28.77** (−12.2) | 0.053 | 30.11 → 29.86 | 30.56 → 30.04 |
| 5 | 31.89 (−15.9) | **31.20** (−13.3) | 0.029 | 32.20 → 32.32 | 33.61 → 32.51 |
| 6 | 33.54 (−17.0) | **32.88** (−14.5) | 0.052 | 32.98 → 32.92 | 36.20 → 35.06 |
| **Pooled 2–6** | | | **0.018** | p = 0.66 | p = 0.022 |
| *7 (seen before, not in the test)* | *33.74 (−17.2)* | ***32.98*** *(−14.2)* | *0.036* | 33.22 → 33.20 | 36.33 → 34.54 |

* **The rule is met, so days 2–7 now use the hydro balance** (the default of
  [`build_horizon_models`](src/elprisprognos/pipeline.py) for h ≥ 2); day-ahead keeps raw levels.
  Every horizon improves, by 0.9 % on day 2 growing to 2.3 % on day 7, and the level bias shrinks
  by 1.2 to 3 EUR/MWh. No single horizon passes p < 0.05 on its own except day 5, which is why the
  pooled test was chosen in advance: five consistent small gains are stronger evidence together.
* **The gain grows with the horizon**, which is what the water-value story predicts: the further
  ahead, the older the newest known price and the more a slow state variable has to add about the
  level. On day 1 yesterday's price already carries it.
* **It comes from LightGBM** (pooled p = 0.022); LEAR is unchanged (p = 0.66). Same pattern as
  day-ahead: trees use "wetter or drier than anything in the window" safely, a linear coefficient
  extrapolates it.
* The table *Forecasts 2–7 days ahead* below is the original run with raw levels; the column
  *Ensemble, hydro balance* here is what the live models now do. The quantiles calibrate on each
  horizon's stored forecasts of the last 182 days, which were made with raw levels; their errors are
  about 2 % larger, so the intervals are marginally conservative until the window has refilled
  (half a year).
* The 2015–2022 reservoir history is static and kept in `seed/` (17 kB), so the daily run needs no
  extra download.
* The test year has now been used for about fourteen comparisons. The live scores per horizon on
  the dashboard are the real check.

### What the forecast is worth: a battery trading on it

MAE says how far off the forecast is, not what it is good for. Here a battery plans its day on each
forecast before gate closure and is paid the prices the auction actually gave
([`battery.py`](src/elprisprognos/battery.py),
[`scripts/run_battery_value.py`](scripts/run_battery_value.py)). The yardstick is the same battery
with perfect foresight.

**Battery:** 1 MW / 2 MWh, 85 % round trip, 10 EUR per MWh discharged for wear (our assumption),
empty at midnight, price taker, day-ahead only. The plan is a small linear programme per day.
SEK at 11.0 per EUR, about the average rate in both years.

**Fixed before the test year:** the simple benchmark (the mean of the last 7 days earned most of the
four on validation), the candidate using the spike risk, and two decision rules.

| Forecast behind the plan | Validation: share of perfect foresight | Test: share of perfect foresight (95 % interval) | Test profit, kSEK per MW and year | Test MAE, EUR/MWh |
|---|---|---|---|---|
| Perfect foresight | 100 % | 100 % | 534 | 0 |
| **Production (LEAR + LightGBM)** | **84.5 %** | **84.2 %** (82–87) | **449** | 17.4 |
| Production + spike risk | 84.8 % | 84.2 % (82–87) | 449 | 17.2 |
| Production, expected price | 83.5 % | 84.9 % (83–87) | 453 | 17.2 |
| LEAR alone | 79.2 % | 82.9 % (80–86) | 442 | 18.5 |
| LightGBM alone | 81.7 % | 79.5 % (76–83) | 424 | 18.9 |
| Benchmark: mean of last 7 days | 76.9 % | 77.3 % (73–81) | 412 | 33.5 |
| Weekday rule | 71.6 % | 68.7 % (65–73) | 367 | 33.8 |
| Yesterday (D-1) | 66.1 % | 66.0 % (62–70) | 352 | 32.3 |
| Last week (D-7) | 66.6 % | 65.3 % (62–70) | 348 | 40.9 |

![Battery value](reports/battery_value.png)

* **Rule 1 passes: the forecast earns money.** 3,356 EUR (about 37 kSEK) more per MW and year than
  the best simple plan, +9 % (DM p < 0.001; validation +10 %, p < 0.001). It captures 84 % of what
  was possible in both years.
* **Half the error is worth 9 % more money.** MAE is 48 % lower than the benchmark's, profit 9 % higher.
  A battery needs to know *which* hours are cheap and expensive, not the price itself, and the average
  daily shape already gives most of that. D-7 has a 27 % higher MAE than D-1 and earns practically the same.
* **Rule 2 fails: the spike risk adds nothing here** (+10 EUR per year, p = 0.95; validation +134,
  p = 0.52). The riskiest hour is nearly always one the plan already sells in (96 % of the 132 days with a
  risk above 30 %), so raising its price changes little: the plan is identical on 75 % of all days. The probability may still matter where a choice has to be made *between* uses, such as
  holding energy back for the intraday or reserve markets. That is not tested.
* **The edge disappeared in Q4 2026**, the most expensive quarter: both plans captured 74 %. The
  model was better in Q1–Q3 (88 % against 79 % over the three quarters). Losses against perfect
  foresight are concentrated: the 18 worst days (5 %) make up 28 % of them.
* **It is an average, not a daily win.** The forecast beat the benchmark on 57 % of days and lost to it on
  39 %. It lost money outright on 24 days of the year, the benchmark on 44.

| Test year, other batteries | Perfect foresight, kSEK per MW | Production captures | Benchmark captures | p, rule 1 | p, rule 2 |
|---|---|---|---|---|---|
| 1 h (1 MWh) | 288 | 82 % | 75 % | 0.001 | 0.48 |
| 4 h (4 MWh) | 890 | 86 % | 79 % | < 0.001 | 0.46 |
| Round trip 90 % / 80 % | 587 / 482 | 86 % / 82 % | 79 % / 75 % | < 0.001 | 0.75 / 0.015 |
| Wear 0 / 30 EUR per MWh | 643 / 357 | 87 % / 72 % | 83 % / 62 % | < 0.001 | 0.71 / 0.026 |

* Rule 1 holds for every battery tried. The spike risk helps only when trading is expensive (80 %
  efficiency or high wear cost), when the question becomes *whether* to trade at all. Two low p-values out of
  six in a sensitivity table are a hint, not a result.
* **15-minute prices are worth more than our edge over the benchmark.** Perfect foresight on quarter-hours earns
  13.6 % more than on hourly means. Our forecast is hourly and collects none of it, which made
  the shape within the hour the next step (see *A price per 15 minutes*).
* **Not a business case.** No grid fees, taxes, balancing costs, investment or outages, and no reserve
  or intraday markets. A real plan would also look past midnight. The comparison *between* forecasts is the
  result; the level is not a revenue estimate. In a German study with the same size and
  efficiency, [Electricity Maps](https://www.electricitymaps.com/resources/publications/bess-forecast-accuracy-day-ahead-revenue-capture)
  reports 90.7 % for its forecast and also finds MAE a poor guide to revenue; market and rules differ, so
  the figures are not directly comparable.
* The validation base differs from production (no-weather LEAR, as in the spike experiment), and the
  test year has been used for many model comparisons before this one.

### A price per 15 minutes: +5.5 % battery profit, live

The auction has cleared in 15-minute steps since 1 October 2025, and prices move a lot *within* the hour:
about 5 EUR/MWh from the hourly mean on average, most in the morning and evening ramps. Demand and solar
ramp through the hour while many plants and much of the cross-border trade move in hourly blocks. When the price is rising,
the first quarter of the hour is cheap and the last one expensive; when it is falling, the reverse.

Fifteen months of history is too little to retrain the hourly models on, so the forecast is split
([`quarters.py`](src/elprisprognos/quarters.py),
[`scripts/run_quarter_experiment.py`](scripts/run_quarter_experiment.py)): **hourly forecast + shape within the
hour**, where the shape sums to zero. The hourly forecast is unchanged. The shape is learnt from the
steps between hours in the price, load, German residual load and wind/solar forecasts, and from the shapes of the last 14 days,
with a refit every day on earlier days only.

**Fixed before the test half:** the model (lowest validation MAE) and two rules, both of which had to hold for publication.

| Shape within the hour | Validation MAE<br>15 Dec 2025 – 14 Jun 2026 | Test MAE<br>15 Jun – 14 Dec 2026 | Test shape error¹ | Test battery profit, EUR per MW and year² | Share of perfect foresight |
|---|---|---|---|---|---|
| None: hourly forecast held flat | 15.26 | 21.96 | 5.79 | 45,065 | 72.5 % |
| Interpolated between hours (nothing estimated) | 14.81 | 21.61 | 4.71 | 47,109 | 75.8 % |
| Mean shape of the last 14 days | 14.74 | 21.61 | 5.00 | 45,853 | 73.7 % |
| Ridge regression | 14.60 | 21.50 | 4.59 | 47,306 | 76.1 % |
| LightGBM | 14.62 | 21.50 | 4.45 | 47,236 | 76.0 % |
| **Ridge + LightGBM (chosen, live)** | **14.59** | **21.48** | **4.45** | **47,559** | **76.5 %** |
| *Mean of the last 7 days, per quarter* | 27.31 | 40.26 | – | 45,047 | 72.4 % |

¹ MAE of the shape alone, as if the hourly forecast were perfect. ² Same battery as above, planned per quarter and paid 15-minute
prices; half a year scaled to a full one. Perfect foresight: 62,178 EUR.

![15-minute forecast](reports/quarters.png)

* **Rule 1 passes: lower error per quarter** (21.96 → 21.48, −2.2 %, DM p < 0.001; validation −4.4 %). The shape error
  falls by 23 %, but the total is dominated by the error in the hourly level, which this does not touch.
* **Rule 2 passes: more money** (+2,494 EUR, about 27 kSEK, per MW and year, +5.5 %, p < 0.001; validation +8.9 %). It was
  positive in every month.
* **Most of the gain needs no machine learning.** Interpolating the hourly forecast gives 82 % of the extra
  profit on the test half. The learnt shape adds 450 EUR per year on top (p = 0.013).
* **Without the shape, the hourly forecast had lost its edge.** Paid at 15-minute prices, a plan on the flat hourly forecast earned the same as
  one on the plain 7-day mean per quarter in the second half of 2026 (p = 0.99). With the shape it earns 5.6 % more (p = 0.013).
* **Limits.** One year of data, so each season is seen once, and validation (winter–spring) and test (summer–autumn)
  are different seasons. The hourly forecast underneath was itself chosen on this year. The two
  clock-change days are left out of training and scoring.

### Uncertainty bands per 15 minutes

The published 50 % and 90 % ranges were hourly. A single quarter is harder to hit than the mean of its hour,
because the shape within the hour can be wrong too
([`quarter_bands.py`](src/elprisprognos/quarter_bands.py),
[`scripts/run_quarter_bands_experiment.py`](scripts/run_quarter_bands_experiment.py)). Five ways to build the
bands were compared on the same two halves. **Fixed before the test half:** the method (lowest validation pinball loss) and two
rules: lower pinball loss than the hourly band (p < 0.05), and coverage of 45–55 % and 85–95 %.

| Band per quarter, from past errors over 182 days | Validation pinball | Test pinball | Test cover 50 / 90 % | Test 90 % width |
|---|---|---|---|---|
| Hourly band used for all four quarters | 6.03 | 8.07 | 44 / 86 | 91 |
| Hourly band moved by the forecast shape | 5.80 | 7.86 | 45 / 87 | 91 |
| Own 15-minute errors, per quarter of the day | 5.67 | 7.87 | 46 / 88 | 95 |
| **Own 15-minute errors, shared within the hour (chosen, live)** | **5.67** | **7.86** | **46 / 89** | **96** |
| Hourly errors combined with shape errors | 5.80 | 7.87 | 48 / 89 | 96 |

![15-minute bands](reports/quarter_bands.png)

* **Both rules pass.** Pinball loss falls 2.6 % on the test half (p < 0.001; validation −6.0 %).
* **The gain comes from the shape, not from the choice of method.** Moving the hourly band along with the 15-minute
  forecast does as well on the test half (p = 0.95). The chosen method's lead on validation probably came from its shorter
  error history there. What it adds is slightly better coverage: 89 % against 87 % for the 90 % band.
* **The bands are still a little too narrow**, the 50 % band most (46 %). Coverage swings by month: the 90 % band held 82 % of the quarters in
  September 2026 and 98 % in November, because a 182-day window follows a change in volatility slowly.
* **Limits.** One year of data, on which the hourly forecast was also chosen. Each quarter is described on its own; how quarters
  move together, which decides the range of a battery's daily profit, is the next section.

### How sure is a battery's daily profit? Price scenarios

A battery's profit adds up 96 prices, so its uncertainty depends on how their errors move *together*, which the bands do not say.
A forecast error lasts: errors one hour apart have a rank correlation of 0.85, six hours apart 0.38. A **scenario** is one
possible price path for the whole day, and the profit of the plan over many scenarios gives its range
([`scenarios.py`](src/elprisprognos/scenarios.py),
[`scripts/run_scenario_experiment.py`](scripts/run_scenario_experiment.py)). Same battery, plan, halves and 182-day window as above.
**Fixed before the test half:** the method (lowest validation pinball loss of the daily profit) and two rules: lower loss than
independent quarters (p < 0.05), and coverage of 40–60 % and 85–95 % of the days (one profit a day makes coverage noisier than for the bands).

| How the quarters move together | Validation pinball, EUR | Test pinball, EUR | Test cover 50 / 90 % | Test 90 % width, EUR |
|---|---|---|---|---|
| Independently (what adding up the bands assumes) | 21.8 | 27.2 | 24 / 51 | 125 |
| All at the same quantile | 20.7 | 26.4 | 25 / 64 | 177 |
| Whole error paths of past days | 20.1 | 24.8 | 50 / 84 | 273 |
| Published bands, ordered like past days (Schaake shuffle) | 20.1 | 24.7 | 49 / 84 | 271 |
| **Published bands, Gaussian copula (chosen, live)** | **20.0** | **24.5** | **49 / 86** | **286** |
| *No scenarios: how far past plans ended from their expected profit* | 20.4 | 24.2 | 44 / 86 | 238 |

![Battery profit range](reports/battery_scenarios.png)

* **Both rules pass.** Pinball loss is 9.9 % lower than with independent quarters (p < 0.001; validation −8.0 %), also for the other
  batteries tried (1 h, 4 h, higher wear cost).
* **Independence is badly wrong.** Its "90 %" range held 51 % of the days: errors that last for hours do not
  average out over the plan's few charging and discharging blocks.
* **The opposite extreme fails too.** If the whole day is high or low together, buying and selling errors largely cancel and the range is again
  too narrow. What matters is the *difference* between the hours bought and the hours sold.
* **A far simpler range does as well.** Adding past profit misses to the expected profit has a slightly lower loss on the test half (24.2 against 24.5,
  p = 0.43). Scenarios are not needed for this one battery. They are used because the same scenarios serve any battery or plan, and the
  simple range has to be rebuilt for each.
* **The three methods with a realistic dependence are practically equal**, on both halves. The choice between them is not a finding.
* **The middle is too optimistic.** The median forecast profit was 142 EUR a day on the test half, the outcome 130 (validation: 107
  against 110). The plan's profit at the forecast prices, 127 EUR, was closer.
* **It cannot tell which days will lose money.** The scenarios gave a loss 5.5 % probability on average; 14 of 182 days (7.7 %) lost. As a daily warning the
  probability was no better than a constant (Brier 0.071 for both), so it is not published.
* **The coverage rule passed narrowly.** With two other random seeds the 90 % range held 85.2 % and 86.3 %; the limit was 85 %. In August
  2026 it held only 68 %, when volatility rose faster than a 182-day window follows.
* **Limits.** One year of data, on which the forecast underneath was also chosen; no grid fees, taxes or other markets.

## Forecasts 2–7 days ahead

Day-ahead is what the auction needs, but a trader or a battery operator also plans the rest of
the week. Days 2–7 use **direct models**: a separate LEAR and LightGBM for each horizon h,
trained on what is known on the issue day D-h (prices up to D-h, weather forecasts issued
h + 1 days before delivery, reservoir levels (since PR 18: the hydro balance) and nuclear UMMs as known on D-h; the TSO load
forecast only exists for tomorrow and is left out). Iterating the day-ahead model on its own
forecasts was rejected: errors compound and the weather inputs it was trained on do not exist
that far ahead. Specification fixed before running, evaluated once on the test year:

| Days ahead | Ensemble MAE | Best naive MAE | Skill | Pinball | Cover 50 / 90 % |
|---|---|---|---|---|---|
| 1 | 18.3 | 32.3 (D-1) | 43 % | 7.1 | 50 / 89 |
| 2 | 24.3 | 34.9 (mean of last 7 known days) | 30 % | 9.0 | 48 / 87 |
| 3 | 26.7 | 35.7 | 25 % | 9.7 | 48 / 86 |
| 4 | 29.2 | 36.3 | 20 % | 10.5 | 49 / 86 |
| 5 | 31.9 | 36.9 | 14 % | 11.6 | 48 / 85 |
| 6 | 33.5 | 37.6 | 11 % | 12.0 | 47 / 86 |
| 7 | 33.7 | 38.0 | 11 % | 12.0 | 47 / 86 |

* The model beats every naive forecast at every horizon (DM p ≤ 0.002), but the skill falls
  from 43 % to 11 %. Most of the drop happens from day 1 to day 2, when yesterday's price
  for the same auction and the TSO load forecast are no longer available, and after day 4,
  when weather forecasts lose skill.
* From 5 days ahead the linear LEAR is as good as or better than the ensemble: LightGBM has
  less to learn from when the inputs are weak.
* Intervals widen with the horizon (90 % width 88 → 137 EUR/MWh) and stay close to nominal
  coverage, again slightly below 90 % as for day-ahead.

![MAE by horizon](reports/mae_by_horizon.png)

## Live forecast

Every morning before gate closure a GitHub Actions job
([`daily_forecast.yml`](.github/workflows/daily_forecast.yml)) refreshes the last three
weeks of every source, re-estimates the models, forecasts the next 7 days with 5–95 %
quantiles and commits the result to [`live/`](live/). A second run at 13:20 CET adds the
published auction prices to the dashboard. GitHub starts scheduled jobs hours late
and drops most of them, so the workflow has many slots from the evening before. A run that starts early
waits until 07:00 UTC ([`plan_run.py`](scripts/plan_run.py)); once a live forecast exists the others stop.

* `live/forecasts.parquet`: every forecast with its horizon and issue time. Seeded with
  the backtest of every horizon so that the quantiles have 182 days to calibrate on. Only
  forecasts issued before 12:00 CET on the issue day are labelled `live`; anything made later (e.g. a manual re-run)
  is `backfill` and kept out of the live track record.
* `live/dashboard.html`, published at **https://antevgre.github.io/Elprisprognos/**. The top half is
  written for any reader: tomorrow's forecast with its likely and wide range, the cheapest and most
  expensive hours, the coming week as day cards with the typical miss per horizon, the test-year
  accuracy against a rule of thumb, the last 14 days against outcomes and the live track record in one
  sentence. Collapsible sections below hold the analyst detail: the live scoreboard (MAE against three
  benchmarks, pinball loss, interval coverage) per horizon next to the backtest, the shadow test,
  the method and a glossary.
* From December 2026 the day-ahead model also uses our wind/solar forecasts and German residual
  load. Its quantiles still calibrate on the stored errors of the previous model until the
  182-day window has refilled (about June 2027), so the day-ahead bands are slightly
  conservative until then.
* `live/spikes.parquet`: tomorrow's probability of a price spike per hour (see *A separate model for price spikes*).
* `live/quarters.parquet`: tomorrow's price per 15 minutes with 5–95 % quantiles; every hour averages to the published hourly forecast.
* `live/battery.parquet`: the plan of a 1 MW / 2 MWh battery for tomorrow and the 5–95 % quantiles of its profit.
* `live/scores.csv`: one row per settled live forecast (delivery day x horizon).

```bash
python scripts/forecast_live.py                    # forecast the next 7 days
python scripts/forecast_live.py --issue-day 2026-12-16 --no-update
python scripts/forecast_live.py --actuals-only     # after the auction: add published prices
```

The job needs the repository secret `ENTSOE_API_KEY`.

**When a source is down** the job still forecasts. ENTSO-E gets at most about 45 minutes, after which cached values are
used. An input with no value for the delivery day is left out and the models are estimated without it; this is logged in
`live/missing_inputs.csv`. In the backtest, a day-ahead model without any ENTSO-E inputs had an MAE of 18.8 against 17.4
EUR/MWh with all of them. SE3's own prices are the one input that has no fallback.

### Shadow test: fresher weather on live data

From the first morning run after this change, two shadow versions of the day-ahead model run every morning next to the live
model ([`live.shadow_forecast`](src/elprisprognos/live.py)). They are the same model with every
weather input taken from the 00 UTC runs of the issue day instead of runs ≥ 48 h old:

* `ecmwf_fresh`: ECMWF IFS alone, exactly as in the backtest above;
* `blend_fresh`: the hour-by-hour mean of five models' 00 UTC runs (ECMWF IFS, ICON-EU, GFS,
  ARPEGE Europe, UK Met Office 10 km). On 2026-12-19 Open-Meteo had ECMWF, GFS, ARPEGE and UKMO
  runs complete 4.5–7 hours after initialisation, so the 00 UTC runs are normally in when the
  forecast is made (ICON-EU's timing was not checked); a model whose run is missing on a morning is
  simply left out of that day's blend. Before the other models' archive starts (April 2026)
  the training history is ECMWF alone; each morning also backfills 12 older runs per model, so
  the blend's own history fills in over about three weeks.

If the issue day's run is not out yet when the forecast is made, the run from the day before is
used for those hours. Shadow forecasts never
feed the published forecast. They are stored in `live/shadow.parquet` with the same gate-closure
rule as live forecasts and scored on the dashboard against the live day-ahead forecast
(`live/shadow_scores.csv`). **Decision rule, fixed before the first shadow forecast:** a variant
replaces the live weather inputs once it has at least 90 settled days and beats the live model
with Diebold-Mariano p < 0.05. With the expected gain of 1–2 %, that may well take longer than 90
days, or never happen; either answer is a result.

The ECMWF history the shadow models train on (~1,000 runs) is committed under `seed/` (used
columns only, float32; Open-Meteo data, CC BY 4.0), because the free API allows about 250 such
runs a day and a fresh runner could not rebuild it in one go.

### Live evaluation

The live track record is the only evaluation that no modelling choice can have been
tuned on, so it is scored automatically
([`live_eval.py`](src/elprisprognos/live_eval.py)). Every time the dashboard is rebuilt
(after the morning forecast and after the auction at 13:20 CET), each forecast whose
delivery day has a published price is scored, per horizon:

* **What counts:** only forecasts labelled `live` *and* finished before 12:00 CET on the
  issue day. The deadline is re-checked from the stored issue time rather than trusting
  the label. Backtest and backfill rows are never mixed in.
* **Point forecast:** MAE against three benchmarks that use only prices known on the
  issue day: the naive forecast that was best in the backtest (weekday rule for day-ahead,
  mean of the last 7 known days for 2+ days), the same weekday one week back, and the
  latest known day. Skill = 1 − MAE / naive MAE.
* **Intervals:** pinball loss over the 5–95 % quantiles and the coverage of the 50 % and
  90 % intervals. The benchmark is the naive forecast with empirical quantiles of its own
  errors over the last 182 known days, so the quantiles face a probabilistic benchmark,
  not just a point one.
* **Significance:** with a handful of days, differences are mostly noise. A
  Diebold-Mariano p-value (daily MAE, model vs naive) is shown once a horizon has 30
  settled days.

Results: the *Live scoreboard* on the dashboard, and one row per delivery day and
horizon in [`live/scores.csv`](live/scores.csv). The first settled live forecast
(18 December 2026, day-ahead) had an MAE of 8.5 EUR/MWh against 47.8 for the naive
benchmark. One day says nothing about skill; it shows that the pipeline works end to end.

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
python scripts/run_spike_experiment.py  # price-spike model (~15 min first time)
python scripts/run_battery_value.py     # what the forecast is worth to a battery (after the spike experiment)
python scripts/run_quarter_experiment.py  # 15-minute forecast (~2 min, after the spike experiment)
python scripts/run_quarter_bands_experiment.py  # 15-minute bands (~2 min, after the spike experiment)
python scripts/run_scenario_experiment.py  # range of a battery's daily profit (~1 min, after the bands)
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
src/elprisprognos/quarters.py  15-minute forecast: shape within the hour on top of the hourly forecast
src/elprisprognos/quarter_bands.py  uncertainty bands for the 15-minute forecast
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
scripts/run_transmission_experiment.py  transmission outages: with vs without, DM tests
scripts/run_flowbased_experiment.py  flow-based net positions: with vs without vs short-window control
scripts/run_spike_experiment.py  price-spike model vs the production forecast
scripts/run_battery_value.py   battery profit per forecast, sensitivities, figure
scripts/run_quarter_experiment.py  15-minute forecast vs the flat hourly one, error and battery profit
scripts/run_quarter_bands_experiment.py  15-minute bands: five methods, pinball loss and coverage
scripts/run_scenario_experiment.py  range of a battery's daily profit: five kinds of scenarios
scripts/plot_outages.py        nuclear UMM figure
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
  Day-ahead only; the 2–7 day models do not have these inputs yet.
* ENTSO-E has no generation data for Denmark after 2026-11-04. The Danish wind and solar mappings are fitted on
  output up to then until the source resumes or is replaced (Energinet publishes the same kind of data).
* UMM revision histories are fetched per outage over a one-year window around its latest
  start date; for 0.5 % of outages some early revisions fall outside it (then the earliest
  revision found is used from its publication time on, which is conservative).
* ENTSO-E's `createdDateTime` is used as the publication time. UMMs normally reach the
  public within an hour; the one-hour margin before gate closure covers that.
* Only nuclear outages are used in production. Transmission outage UMMs were tested and gave
  no gain (see *Transmission outages around SE3*); large hydro and CHP outages are not yet tried.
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
  the neighbour prices (see *Gas price*).
* Quantiles are post-processed from point forecasts with a fixed 182-day window; they react
  to a new volatility regime only as fast as the window fills. Intervals are per hour, so
  they say nothing about the joint behaviour of hours. A risk-neutral battery does not need it
  (its profit is linear in prices), but the *risk* of a plan does; that would need scenarios (e.g. a copula over hours).
* Hourly averages hide the 15-minute shape after October 2025. For a battery that shape was worth
  13.6 % extra profit with perfect foresight in the test year.
* One validation year and one test year; results may differ in other regimes
  (e.g. the 2022 energy crisis).
