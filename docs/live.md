# Live forecast and evaluation

How the daily forecast runs, what it stores and how it is scored. Dashboard: https://antevgre.github.io/Elprisprognos/

## The daily run

Every morning before gate closure a GitHub Actions job
([`daily_forecast.yml`](../.github/workflows/daily_forecast.yml)) refreshes the last three
weeks of every source, re-estimates the models, forecasts the next 7 days with 5–95 %
quantiles and commits the result to [`live/`](../live/). A second run at 13:20 CET adds the
published auction prices to the dashboard. GitHub starts scheduled jobs hours late
and drops most of them, so the workflow has many slots from the evening before. A run that starts
after midnight waits until 07:00 UTC ([`plan_run.py`](../scripts/plan_run.py)). The next run queues behind it: it stops if a
live forecast exists, and otherwise tries again.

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
* From the end of December 2026 days 2–7 use them too. Their back-tested rows in the store were replaced by a new backtest of the present
  models (`seed/backtest_horizons.parquet`), so their bands calibrate on the right errors at once. Forecasts already
  made live are unchanged.
* `live/spikes.parquet`: tomorrow's probability of a price spike per hour (see [the spike model](experiments.md#a-separate-model-for-price-spikes-the-probability-is-live-the-price-correction-is-not)).
* `live/quarters.parquet`: tomorrow's price per 15 minutes with 5–95 % quantiles; every hour averages to the published hourly forecast.
* `live/battery.parquet`: the plan of a 1 MW / 2 MWh battery for tomorrow and the 5–95 % quantiles of its profit.
* `live/fcr.parquet`: tomorrow's FCR-D prices per hour: the first auction's result and our forecast for the second, which closes at 18:00 (see [the experiment](battery.md#forecasting-the-fcr-d-price-19--profit)).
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

## Shadow test: fresher weather on live data

From the first morning run after this change, two shadow versions of the day-ahead model run every morning next to the live
model ([`live.shadow_forecast`](../src/elprisprognos/live.py)). They are the same model with every
weather input taken from the 00 UTC runs of the issue day instead of runs ≥ 48 h old:

* `ecmwf_fresh`: ECMWF IFS alone, exactly as in [the backtest](experiments.md#fresher-weather-run-real-but-not-significant-on-its-own-not-live);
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

## Follow-up: faster uncertainty bands

[Bands that react faster](experiments.md#faster-uncertainty-bands-steadier-coverage-but-not-a-better-score-not-live) gave steadier coverage in the
backtest but missed the rule on the score. The simplest variant, past errors scaled by the recent error size (half-life 5 days), did best on the test
year, where it must not be chosen. It is therefore followed on live forecasts. **Rule, fixed 2026-12-27, when four live days had settled:** it replaces the
day-ahead bands if, after at least 90 settled live days, it has both a lower pinball loss and a monthly 90 % coverage closer to 90 % than the
live bands. No significance is required, since 90 days cannot show a difference of 1–2 %; the test year is the other half of the evidence.

Nothing extra runs in the morning: the bands follow from the stored point forecasts and the prices, so the comparison can be made
at any time with `python scripts/run_adaptive_bands_experiment.py --live`.

## Live evaluation

The live track record is the only evaluation that no modelling choice can have been
tuned on, so it is scored automatically
([`live_eval.py`](../src/elprisprognos/live_eval.py)). Every time the dashboard is rebuilt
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
horizon in [`live/scores.csv`](../live/scores.csv). The first settled live forecast
(18 December 2026, day-ahead) had an MAE of 8.5 EUR/MWh against 47.8 for the naive
benchmark. One day says nothing about skill; it shows that the pipeline works end to end.
