# Experiments

What was tried to improve the forecast, what it gave and whether it went live. The design of each one was fixed
before the test run. So was the condition for going live, except in the gas test: normally a lower error than the live model
with p < 0.05 in a Diebold-Mariano test.
MAE is the mean absolute error in EUR/MWh; negative bias means the forecast was too low. The experiments were run one after the
other, so the live model's MAE differs slightly between sections. Earlier steps (calendar, neighbouring zones, weather, load, nuclear outages) are in [results.md](results.md),
and the battery and 15-minute experiments in [battery.md](battery.md).

| Experiment | Test result | Live? |
|---|---|---|
| [Own wind/solar forecasts and German residual load](#wind-solar-and-german-residual-load-46-) | MAE 18.28 → 17.44, p < 0.001 | Yes |
| [The same inputs, days 2–7](#wind-solar-and-german-residual-load-27-days-ahead-27--lower-error-live) | 6.9 % lower error on day 2, falling to 1.7 % on day 7, pooled p < 0.001 | Yes |
| [Reservoirs compared with normal, days 2–7](#hydro-balance-in-the-27-day-models-0923--lower-error-live) | Lower error on every day, pooled p = 0.018 | Yes |
| [Separate model for price spikes](#a-separate-model-for-price-spikes-the-probability-is-live-the-price-correction-is-not) | Better spike risk, p = 0.023; price forecast not significantly better, p = 0.24 | Risk only |
| [Fresher weather run](#fresher-weather-run-real-but-not-significant-on-its-own-not-live) | MAE 17.44 → 17.15, p = 0.064 | No, being tested on live data |
| [Reservoirs compared with normal, day-ahead](#hydro-balance-instead-of-raw-reservoir-levels-not-for-day-ahead-live-for-days-27) | MAE 17.39 → 17.26, p = 0.22 | No |
| [Faster uncertainty bands](#faster-uncertainty-bands-steadier-coverage-but-not-a-better-score-not-live) | Coverage much steadier from month to month, but pinball loss only 1.3 % lower, p = 0.17 | No, a simpler variant is being tested on live data |
| [Gas price](#gas-price-ttf-as-an-input-no-gain) | MAE 18.28 → 18.22, p = 0.40 | No |
| [Transmission outages](#transmission-outages-around-se3-no-gain-not-live) | MAE 17.39 → 17.41, p = 0.86 | No |
| [Flow-based capacity limits](#follow-up-the-flow-based-domain-itself-jao-worse-not-live) | MAE 17.39 → 17.82, worse | No |
| [Several training windows for LEAR](#several-calibration-windows-for-lear-worse-not-live) | MAE 17.39 → 18.20, worse | No |
## Wind, solar and German residual load: −4.6 %

German **residual load** (load minus wind and solar) is the textbook driver of continental prices:
it is the demand that thermal plants, imports and storage must cover, so it decides how far up the
German merit order the price goes. SE3 couples to Germany through SE4 and DK in many hours, so it
should matter here too. Day-ahead wind and solar forecasts for the zones around SE3 are the
other half of the same story.

**The obvious source leaks.** ENTSO-E publishes the TSOs' day-ahead wind and solar forecasts
(article 14.1.d), but only by 18:00 on D-1, after the auction. Checked on 2026-12-19 at 10:30,
11:07 and 11:31 CET: the German day-ahead *load* forecast for the next day was there, the wind
and solar forecasts for DE-LU, DK1, DK2, SE3 and SE4 were not. So we build our own, as a trading
desk would ([`renewables.py`](../src/elprisprognos/renewables.py)):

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
the run ([`scripts/run_res_experiment.py`](../scripts/run_res_experiment.py)). Test year:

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

## Wind, solar and German residual load 2–7 days ahead: 2–7 % lower error, live

The two inputs above were day-ahead only. Further ahead two things pull in opposite directions: the wind forecast gets
worse, but the newest known price gets older, so there is more left to explain. How far ahead do the inputs still help?

**What had to change** ([`renewables.py`](../src/elprisprognos/renewables.py)). For a forecast h days ahead, the weather comes from
runs at least h + 1 days old, and the weather-to-MW mapping is fitted on output up to the day before the issue day. The TSO's
German load forecast exists for the next day only, so load is our own forecast: the profile of the last four days of the same
type (holidays count as Sundays), scaled to the current level. It is 1.1–1.3 GW (about 2 %) from the TSO's, chosen among six simple rules on data
before the test year.

The design and the decision rule were committed before the run
([`scripts/run_res_horizons.py`](../scripts/run_res_horizons.py)): days 2–7 switch together if one pooled Diebold-Mariano test over days 2–6
gives p < 0.05 and no single day is significantly worse.

| Days ahead | Without | **With own forecasts** | Change | DM p | *With day-ahead quality forecasts (not available in time)* | German wind, MAE in GW |
|---|---|---|---|---|---|---|
| 2 | 24.08 | **22.43** | −6.9 % | < 0.001 | *21.45* | 4.0 |
| 3 | 26.33 | **24.89** | −5.5 % | < 0.001 | *22.97* | 4.9 |
| 4 | 28.77 | **27.40** | −4.7 % | 0.002 | *23.95* | 6.2 |
| 5 | 31.20 | **30.25** | −3.0 % | 0.012 | *25.10* | 7.2 |
| 6 | 32.88 | **32.21** | −2.0 % | 0.047 | *25.95* | 7.7 |
| **Pooled 2–6** | | | | **< 0.001** | | |
| 7 (not in the test) | 32.98 | 32.42 | −1.7 % | 0.15 | *26.44* | 7.7 |

![Gain per day ahead](../reports/res_by_horizon.png)

* **The rule is met, so days 2–7 now use the inputs.** Both members improve on every day, LightGBM more than LEAR.
* **There is no sharp limit, but a steady decline.** Most of the gain is on days 2–4. On day 6 it is barely significant and on day 7 it is not.
* **The relative gain is larger two days ahead (6.9 %) than one day ahead (4.6 %)**, although the wind forecast is worse. The likely reason is
  that the latest known price is a day older and says less.
* **The grey line shows what weather uncertainty costs.** With the TSOs' day-ahead forecasts of wind, solar and load, the day-6
  error would be 21 % lower instead of 2 %. Much of the error a week ahead is therefore weather nobody knows yet, not something a better price model
  would remove. German wind averages 16 GW, and our forecast six days ahead is off by almost half of that.
* **Too low forecasts remain:** the bias is about the same as before (−8.9 on day 2, −14.6 on day 6).
* **Day 7 is slightly flattered.** The archive goes back seven days, so for the later hours of day 7 it returns weather runs from up to 18:00 UTC
  on the issue day, after the forecast is made. This has been so since the 2–7 day models were built and affects the figures both with and without
  the new inputs. In hours 0–5, where the runs were known in time, the gain is 1.0 % against 1.9 % for the rest of the day. That is why day 7 was kept out of the test.
  Days 2–6 are not affected: checked against single ECMWF runs, the archive returns the latest run at least the stated number of days old.
* The test year has now been used for about fifteen comparisons. The live scores per horizon are the real check.

## Faster uncertainty bands: steadier coverage, but not a better score (not live)

The bands are quantiles of the forecast's own errors over the last 182 days, all weighted the same, so they follow a change in
volatility slowly. In September 2026 the 90 % band per quarter held 82 % of the prices, in November 98 %. Can bands that react faster
do better? The point forecast is not touched ([`adaptive.py`](../src/elprisprognos/adaptive.py),
[`scripts/run_adaptive_bands_experiment.py`](../scripts/run_adaptive_bands_experiment.py)).

**Four ideas and their combinations**, 31 settings in all, compared on the validation year only: shorter windows; fresh errors count
more; every error is divided by the typical error size when it was made and multiplied by today's; and bands that correct
themselves when they miss too often (adaptive conformal inference, Gibbs & Candès 2021). The lowest pinball loss came from combining
the second and third: weights that halve every 30 days, and an error size averaged with a half-life of 5 days (5.41 against 5.55).

**Rules fixed and committed before the test run:** lower pinball loss with p < 0.05, monthly 90 % coverage closer to 90 %, and honest
coverage overall. One decision for day-ahead, one for days 2–7.

| Test period | Pinball, live → faster | DM p | Coverage of the 90 % band | Mean distance of its monthly coverage from 90 % |
|---|---|---|---|---|
| Day-ahead, hours (test year) | 6.57 → **6.49** | 0.17 | 88.0 → 88.7 % | 5.6 → **2.6** points |
| Day-ahead, quarters (June–December) | **7.86** → 7.88 | 0.74 | 88.5 → 90.0 % | 5.2 → **1.9** points |
| Days 2–7, mean | **10.37** → 10.44 | 0.58 | 86.5 → 87.9 % | 7.3 → **5.8** points |

![Faster bands](../reports/adaptive_bands.png)

* **The rule on the score fails, so the live bands are unchanged.** The coverage rules hold for every product.
* **The coverage problem itself is largely solved.** Per quarter, September goes from 82 to 90 % and November from 98 to 93 %. Per hour, coverage
  is closer to 90 % in 12 of 13 months. The bands are on average within 6 % as wide as before, but the width is spent at other times: narrower in
  February and December, when the old window still remembered large errors, wider in April–May and August–October.
* **Why the score hardly moves.** The pinball loss averages 19 quantiles and is dominated by the size of the point forecast's errors, which
  no band can change. The gain is on calm days (−7 % in the calmest quarter of days, though coverage there falls to 85 %); on the most
  restless days the score is 1 % worse.
* **Weighting fresh errors is what disappoints.** It gave the most on validation and little on the test year, and it is somewhat worse on days 5–7,
  where a few recent errors say little about next week. Bands that correct their own misses are significantly worse for days 2–7 (p = 0.007).
* **Scaling by the error size alone was best on the test year** (hours 6.47, −1.5 %, p = 0.047; monthly distance 2.8 points). Choosing it now would be tuning
  on the test year, so it gets a test on [live forecasts](live.md#follow-up-faster-uncertainty-bands).
* The question came from the test year, which makes the improvement in coverage there somewhat less surprising. The validation year,
  where the settings were chosen, shows the same (3.8 → 2.1 points).

## Hydro balance in the 2–7 day models: 0.9–2.3 % lower error, live

The 7-day result in [the first hydro test](#hydro-balance-instead-of-raw-reservoir-levels-not-for-day-ahead-live-for-days-27) was exploratory, so the multi-day models got their own test. Design and
decision rule fixed and committed before the run
([`scripts/run_hydro_horizons.py`](../scripts/run_hydro_horizons.py)): for each horizon 2–6, the live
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
  [`build_horizon_models`](../src/elprisprognos/pipeline.py) for h ≥ 2); day-ahead keeps raw levels.
  Every horizon improves, by 0.9 % on day 2 growing to 2.3 % on day 7, and the level bias shrinks
  by 1.2 to 3 EUR/MWh. No single horizon passes p < 0.05 on its own except day 5, which is why the
  pooled test was chosen in advance: five consistent small gains are stronger evidence together.
* **The gain grows with the horizon**, which is what the water-value story predicts: the further
  ahead, the older the newest known price and the more a slow state variable has to add about the
  level. On day 1 yesterday's price already carries it.
* **It comes from LightGBM** (pooled p = 0.022); LEAR is unchanged (p = 0.66). Same pattern as
  day-ahead: trees use "wetter or drier than anything in the window" safely, a linear coefficient
  extrapolates it.
* The table [Forecasts 2–7 days ahead](results.md#forecasts-27-days-ahead) has since been re-run with the hydro balance and
  the [wind and solar inputs](#wind-solar-and-german-residual-load-27-days-ahead-27--lower-error-live).
* The 2015–2022 reservoir history is static and kept in `seed/` (17 kB), so the daily run needs no
  extra download.
* The test year has now been used for about fourteen comparisons. The live scores per horizon on
  the dashboard are the real check.

## A separate model for price spikes: the probability is live, the price correction is not

Four experiments (gas, hydro balance, transmission outages, flow-based) left the spike hours
unexplained. This one changes the question instead of the inputs: not "what is the price?" but "**will
this hour be a spike?**" ([`spikes.py`](../src/elprisprognos/spikes.py)).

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
test year was run ([`scripts/run_spike_experiment.py`](../scripts/run_spike_experiment.py)).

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

## Fresher weather run: real, but not significant on its own (not live)

Our weather inputs are at least 48 h old because the Previous Runs API only offers whole-day
lags, and the 24 h lag leaks (for 22:00 on D it is the run from 22:00 on D-1, after gate
closure). The freshest run a forecaster really has at gate closure is the **00 UTC run of D-1**:
Open-Meteo reports ECMWF's 00 UTC run complete at about 06:30 UTC (06:32 on 2026-12-19), and the
06 UTC run only around 12:30 UTC. [`weather_runs.py`](../src/elprisprognos/weather_runs.py) fetches
exactly that run (ECMWF IFS 9 km, Open-Meteo Single Runs API, archived from March 2024) for all
40 points, and from the same download the 00 UTC run of D-2 as a control: same model, one day
staler. All weather inputs change at once (temperature, wind speeds and the wind/solar MW
forecasts). Design and decision rule (live only if the ensemble beats production with
DM p < 0.05) fixed before the run ([`scripts/run_fresh_weather_experiment.py`](../scripts/run_fresh_weather_experiment.py)).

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
  forward on live data ([shadow test](live.md#shadow-test-fresher-weather-on-live-data)).

## Hydro balance instead of raw reservoir levels: not for day-ahead, live for days 2–7

About half of Nordic generation is hydro, and reservoir water is offered at its **water value**:
the expected future price a producer gives up by using the water now. When reservoirs are fuller
than normal for the time of year, water values fall and with them the whole Nordic price level.
Market analysts follow this as the **hydro balance**, the deviation from normal of the energy
stored as reservoir water, snow and ground water. Our forecasts are on average too low
(bias −5.7 EUR/MWh on the test year), so the hydro balance was the obvious candidate.

The model already had the raw Swedish and Norwegian reservoir filling (TWh). A raw level mixes
the seasonal cycle (reservoirs are always low in April and full in October) with the anomaly, and
only the anomaly says something the calendar does not. [`hydro.py`](../src/elprisprognos/hydro.py)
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

![Hydro balance](../reports/hydro_balance.png)

The relationship is real: monthly SE3 prices and the Nordic deviation correlate at −0.42 over
2018–2026 (−0.39 for 12-month changes). The wet spring of 2025 (+20 TWh) came with low prices, and
the dry autumn of 2026 (−10 TWh) with the highest prices since 2022. But 2021–2022 shows the limit:
the gas crisis drove prices regardless of water.

Design and decision rule (live only if the day-ahead ensemble beats production with DM p < 0.05)
fixed before the run ([`scripts/run_hydro_experiment.py`](../scripts/run_hydro_experiment.py)). Each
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
  their own pre-registered test ([Hydro balance in the 2–7 day models](#hydro-balance-in-the-27-day-models-0923--lower-error-live)), which they passed.
* **What this suggests next:** spikes are driven by scarcity in specific hours, mostly when
  imports into SE3 are capped, so transmission capacity (flow-based domain, NTCs, SE2→SE3
  outages) targets the actual error better than more slow-moving fundamentals. For the level, the
  forward curve is the market's own aggregate of hydro, fuel and outlook.

## Several calibration windows for LEAR: worse, not live

In the EPF literature, averaging LEAR forecasts fitted on different calibration windows is one of
the cheapest robust gains (Marcjasz, Serafin & Weron 2018; Hubicka, Marcjasz & Weron 2019; Lago et
al. 2021 average 56, 84, 1092 and 1456 days). The idea: a short window adapts quickly to a new
price level, a long one is stable, and their errors partly cancel. Tested with windows of
**56, 84, 364 and 728 days**, equal weights, fixed before any result was seen, together with the
decision rule (live only if the ensemble beats production with DM p < 0.05)
([`scripts/run_windows_experiment.py`](../scripts/run_windows_experiment.py)). A 3-year window is not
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
  [`LEAR`](../src/elprisprognos/models.py) now falls back to var(y) as the AIC noise variance when
  n ≤ p. The production model (728 days, n > p) is unaffected.
* The test year has now been used for about ten comparisons. A negative result costs nothing in
  that respect, but it is one more reason to let the live scores judge the next change.

## Gas price (TTF) as an input: no gain

Tested whether the Dutch TTF gas price, Europe's gas benchmark, improves the forecast. Source:
Yahoo Finance `TTF=F` (front-month future, daily close from October 2017, free but unofficial).
Only the last close **on or before D-2** is used, because the D-1 settlement is published after
gate closure. Two daily columns were added to each model, nothing else changed: the level and the
5-trading-day log change. Design fixed before any result was seen
([`scripts/run_gas_experiment.py`](../scripts/run_gas_experiment.py)).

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

## Transmission outages around SE3: no gain, not live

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

[`transmission.py`](../src/elprisprognos/transmission.py) downloads them with the same
leakage control as the nuclear UMMs: the full revision history of every message (3,156
messages, about 18,000 revisions, up to 168 for one message), and for delivery day D only the
latest revision created before 11:00 CET on D-h. `tests/test_transmission.py` checks the cutoff,
revisions and cancellations. Four hourly inputs, fixed before the run, in MW of announced
reduction from nominal capacity: the SE2→SE3 cut, all other imports into SE3 (NO1, FI, DK1,
SE4), exports out of SE3, and SE4's links to the continent and the Baltics.

Design and decision rule (live only if the day-ahead ensemble beats production with DM p < 0.05)
fixed before the run ([`scripts/run_transmission_experiment.py`](../scripts/run_transmission_experiment.py)).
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

### Follow-up: the flow-based domain itself (JAO): worse, not live

The direct capacity signal is the flow-based domain. JAO's Nordic publication tool gives, for every
hour, the **min and max net position** of each zone: the largest import and export the domain
allows that zone when all others adapt (for SE3 on average −12 GW to +15 GW, with a standard deviation
of about 1.2–1.4 GW). [`flowbased.py`](../src/elprisprognos/flowbased.py) downloads it from go-live
(30 October 2024) and keeps a row only if JAO last modified it before 11:00 CET on D-1; the 3 % of
test-year hours that were published or revised later get the same hour of the day before
(`tests/test_flowbased.py`). Four hourly inputs: min and max net position of SE3 and SE4.

There is no validation year (the history starts six weeks before it). Rule fixed before the run
([`scripts/run_flowbased_experiment.py`](../scripts/run_flowbased_experiment.py)): live only if the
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
