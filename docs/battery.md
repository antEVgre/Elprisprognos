# Battery value and 15-minute prices

What the forecast is worth to a battery, how the price is forecast per 15 minutes, and how uncertain the profit is.
In short: planning on the forecast captures 84 % of the profit possible with perfect foresight, against 77 % for the best simple
rule. Forecasting the shape within each hour adds 5.5 %.
## What the forecast is worth: a battery trading on it

MAE says how far off the forecast is, not what it is good for. Here a battery plans its day on each
forecast before gate closure and is paid the prices the auction actually gave
([`battery.py`](../src/elprisprognos/battery.py),
[`scripts/run_battery_value.py`](../scripts/run_battery_value.py)). The yardstick is the same battery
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

![Battery value](../reports/battery_value.png)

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
  the shape within the hour the next step (see [A price per 15 minutes](#a-price-per-15-minutes-55--battery-profit-live)).
* **Not a business case.** No grid fees, taxes, balancing costs, investment or outages, and no reserve
  or intraday markets. A real plan would also look past midnight. The comparison *between* forecasts is the
  result; the level is not a revenue estimate. In a German study with the same size and
  efficiency, [Electricity Maps](https://www.electricitymaps.com/resources/publications/bess-forecast-accuracy-day-ahead-revenue-capture)
  reports 90.7 % for its forecast and also finds MAE a poor guide to revenue; market and rules differ, so
  the figures are not directly comparable.
* The validation base differs from production (no-weather LEAR, as in the spike experiment), and the
  test year has been used for many model comparisons before this one.

## A price per 15 minutes: +5.5 % battery profit, live

The auction has cleared in 15-minute steps since 1 October 2025, and prices move a lot *within* the hour:
about 5 EUR/MWh from the hourly mean on average, most in the morning and evening ramps. Demand and solar
ramp through the hour while many plants and much of the cross-border trade move in hourly blocks. When the price is rising,
the first quarter of the hour is cheap and the last one expensive; when it is falling, the reverse.

Fifteen months of history is too little to retrain the hourly models on, so the forecast is split
([`quarters.py`](../src/elprisprognos/quarters.py),
[`scripts/run_quarter_experiment.py`](../scripts/run_quarter_experiment.py)): **hourly forecast + shape within the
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

![15-minute forecast](../reports/quarters.png)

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

## Uncertainty bands per 15 minutes

The published 50 % and 90 % ranges were hourly. A single quarter is harder to hit than the mean of its hour,
because the shape within the hour can be wrong too
([`quarter_bands.py`](../src/elprisprognos/quarter_bands.py),
[`scripts/run_quarter_bands_experiment.py`](../scripts/run_quarter_bands_experiment.py)). Five ways to build the
bands were compared on the same two halves. **Fixed before the test half:** the method (lowest validation pinball loss) and two
rules: lower pinball loss than the hourly band (p < 0.05), and coverage of 45–55 % and 85–95 %.

| Band per quarter, from past errors over 182 days | Validation pinball | Test pinball | Test cover 50 / 90 % | Test 90 % width |
|---|---|---|---|---|
| Hourly band used for all four quarters | 6.03 | 8.07 | 44 / 86 | 91 |
| Hourly band moved by the forecast shape | 5.80 | 7.86 | 45 / 87 | 91 |
| Own 15-minute errors, per quarter of the day | 5.67 | 7.87 | 46 / 88 | 95 |
| **Own 15-minute errors, shared within the hour (chosen, live)** | **5.67** | **7.86** | **46 / 89** | **96** |
| Hourly errors combined with shape errors | 5.80 | 7.87 | 48 / 89 | 96 |

![15-minute bands](../reports/quarter_bands.png)

* **Both rules pass.** Pinball loss falls 2.6 % on the test half (p < 0.001; validation −6.0 %).
* **The gain comes from the shape, not from the choice of method.** Moving the hourly band along with the 15-minute
  forecast does as well on the test half (p = 0.95). The chosen method's lead on validation probably came from its shorter
  error history there. What it adds is slightly better coverage: 89 % against 87 % for the 90 % band.
* **The bands are still a little too narrow**, the 50 % band most (46 %). Coverage swings by month: the 90 % band held 82 % of the quarters in
  September 2026 and 98 % in November, because a 182-day window follows a change in volatility slowly.
* **Limits.** One year of data, on which the hourly forecast was also chosen. Each quarter is described on its own; how quarters
  move together, which decides the range of a battery's daily profit, is the next section.

## How sure is a battery's daily profit? Price scenarios

A battery's profit adds up 96 prices, so its uncertainty depends on how their errors move *together*, which the bands do not say.
A forecast error lasts: errors one hour apart have a rank correlation of 0.85, six hours apart 0.38. A **scenario** is one
possible price path for the whole day, and the profit of the plan over many scenarios gives its range
([`scenarios.py`](../src/elprisprognos/scenarios.py),
[`scripts/run_scenario_experiment.py`](../scripts/run_scenario_experiment.py)). Same battery, plan, halves and 182-day window as above.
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

![Battery profit range](../reports/battery_scenarios.png)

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
