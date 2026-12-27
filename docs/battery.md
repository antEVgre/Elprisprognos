# Battery value and 15-minute prices

What the forecast is worth to a battery, how the price is forecast per 15 minutes, how uncertain the profit is, and what changes when the battery can also sell the reserve FCR-D, with a forecast of that price too.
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
  holding energy back for the intraday market. That is not tested; the choice between day-ahead and FCR-D is
  [below](#day-ahead-or-fcr-d-letting-the-battery-choose), without the spike risk.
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
  [Faster bands](experiments.md#faster-uncertainty-bands-steadier-coverage-but-not-a-better-score-not-live) even that out, but did not lower the pinball loss.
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

## Day-ahead or FCR-D? Letting the battery choose

FCR-D pays a battery for standing ready to catch a large frequency disturbance, upwards (deliver power below 49.9 Hz) or
downwards (absorb it above 50.1 Hz). The same megawatts can trade day-ahead, so the owner weighs two uncertain incomes
([`fcr.py`](../src/elprisprognos/fcr.py), [`scripts/run_fcr_experiment.py`](../scripts/run_fcr_experiment.py)).
In short: doing both earns 34 % more than the better market alone, but in that combination our price forecast adds almost nothing.

**The order of the auctions decides what the battery knows.** For delivery day D:

| Closes on D-1 | Market | Known by then |
|---|---|---|
| 00:30 | FCR-D, first auction | FCR-D prices to D-1; our forecast for D does not exist yet |
| 12:00 | Day-ahead | our forecast, and what was sold in the first auction |
| 18:00 | FCR-D, second auction | the day-ahead prices for D |

At each closing the whole day is optimised again and only the volumes of that market are locked. Both FCR-D auctions pay the marginal
price, common to Sweden and eastern Denmark; Energinet publishes it openly, SE3 included.

**What FCR-D takes from the battery:** each MW sold needs 20 minutes of energy (or room) and 0.2 MW free in the opposite direction, so 1 MW can
sell at most 0.83 MW up and 0.83 MW down at once. Sources: Svenska kraftnät on
[auctions and endurance](https://www.svk.se/aktorsportalen/bidra-med-reserver/om-olika-reserver/fcr-d-ned/) and
[limited energy storage](https://www.svk.se/en/stakeholders-portal/electricity-market/provision-of-ancillary-services/questions-and-answers-about-reserves/limited-energy-reservoirs-ler/can-a-ler-bid-its-entire-capacity-on-the-fcr-markets/).

**Fixed before the test year:** the expected FCR-D price (the last day's, best of five on validation), the energy in the battery at midnight, the price
view at 00:30 (7-day mean; our two-day-ahead forecast of the time, before it got wind and solar inputs, was no better) and two decision rules. Hourly prices, same battery as in the first section.

| kSEK per MW and year | Validation | Test | of which day-ahead | FCR-D, first | FCR-D, second |
|---|---|---|---|---|---|
| Day-ahead only | 427 | 449 | 449 | – | – |
| FCR-D only | 1,015 | 600 | – | 371 | 229 |
| One market per day, by a rule of thumb | 971 | 594 | 168 | 256 | 171 |
| Both, day-ahead prices from the 7-day mean | 1,147 | 797 | 301 | 315 | 181 |
| **Both, our forecast** | **1,166** | **805** | **316** | **315** | **174** |
| *Both, day-ahead prices known in advance* | 1,281 | 899 | 440 | 308 | 151 |
| *Both, FCR-D prices known in advance* | 1,907 | 1,263 | 308 | 442 | 514 |
| *Perfect foresight* | 2,019 | 1,374 | 435 | 437 | 502 |

![Day-ahead and FCR-D](../reports/battery_fcr.png)

* **Rule 1 passes: combining pays.** 205 kSEK more per MW and year than FCR-D alone (+34 %, p < 0.001; validation +15 %), and better on 85 % of
  the days. The markets hardly compete: the combination keeps 70 % of the day-ahead profit while selling on average 0.76 MW up and 0.61 MW down.
  Choosing one market per day gains nothing over FCR-D alone. The value is in the mix within the day.
* **Rule 2 fails: the forecast adds 8 kSEK, not significant** (+1 %, p = 0.26; validation +1.6 %, p = 0.001). In day-ahead trading alone it is worth 37 kSEK.
  One reason is structural: the first auction closes before the forecast exists, so both plans sell the same volumes there. The
  forecast only improves the trades that still fit. In six of the seven variants below its gain is significant, but the largest, for a 4 h battery, is 33 kSEK.
* **The FCR-D price is the bigger unknown.** Knowing it in advance would add 459 kSEK, against 95 kSEK for the day-ahead price. Much of this sits in rare
  spikes in the second auction (median price 1 EUR, maximum in the hundreds), so little of it may be predictable. The [next section](#forecasting-the-fcr-d-price-19--profit) tries.
* **FCR-D income is falling.** FCR-D alone fell from 1,015 to 600 kSEK between the two years, and in Q4 2026 day-ahead
  trading alone earned more.

| Test year, EUR per MW and year | Day-ahead only | FCR-D only | Both | Gain from combining (p) | Gain from our forecast (p) |
|---|---|---|---|---|---|
| Main case | 40,835 | 54,506 | 73,149 | 18,642 (< 0.001) | 732 (0.26) |
| 1 h battery | 21,509 | 54,506 | 58,021 | 3,515 (0.011) | −462 (0.54) |
| 4 h battery | 69,955 | 54,506 | 94,874 | 24,919 (< 0.001) | 2,973 (< 0.001) |
| FCR-D costs 0.50 instead of 0.07 EUR per MW and hour | 40,835 | 48,115 | 67,376 | 19,261 (< 0.001) | 1,335 (0.031) |
| Trades never free room for FCR-D | 40,835 | 54,506 | 70,531 | 16,025 (< 0.001) | 1,429 (0.019) |
| FCR-D prices capped at 50 EUR | 40,835 | 48,035 | 69,139 | 21,104 (< 0.001) | 1,291 (0.001) |
| First FCR-D auction only | 40,835 | 51,661 | 70,575 | 18,914 (< 0.001) | 850 (< 0.001) |
| FCR-D prices halved | 40,835 | 26,748 | 51,728 | 10,893 (< 0.001) | 2,192 (< 0.001) |

*Gain from combining* is against the better single market in that row. Charging lowers the baseline and so frees power for FCR-D up in the same hour; the
row "Trades never free room" removes that.

* **Limits.** Every bid is assumed accepted without moving the price. That is reasonable for 1 MW, not for a portfolio: the second auction buys only
  about 150 MW per product. Bids carry no price limits. Activation is an average cost (0.3 % of the volume, derived from the cycle counts in a
  [Chalmers thesis](https://research.chalmers.se/publication/551968/file/551968_Fulltext.pdf)), so its effect on the energy left in the battery is not simulated. Prequalification, penalties, aggregator
  fees, grid fees, investment, mFRR and FCR-N are left out. Monthly average FCR-D prices for both years were seen during data checks, before the rules were fixed.

## Forecasting the FCR-D price: +19 % profit

The section above planned on yesterday's FCR-D prices and never updated them. Two changes ([`fcr_forecast.py`](../src/elprisprognos/fcr_forecast.py),
[`scripts/run_fcr_forecast.py`](../scripts/run_fcr_forecast.py)):

**1. A forecast that is updated as the auctions close.** At 00:30 it uses prices and volumes up to D-1. At 12:00 it adds the first
auction's result for D, at 18:00 the day-ahead prices for D. The model is a ridge regression on the logarithm of the price,
re-estimated weekly on the last year. The logarithm keeps rare spikes from steering the fit but gives a forecast close to the *median*. Profit depends
on the *mean*, which is higher because prices have a long upper tail, so the forecast is scaled up by the ratio of actual to
forecast prices over the last 182 days (actual prices capped at 50 EUR in that ratio).

**2. Bids with a price limit.** The same megawatt can be sold in the first auction or kept for the second. A bid in the first auction therefore
asks at least what the second is expected to pay for that hour. If the first clears lower, the bid is not accepted and the capacity is planned again. Bids to Svenska kraftnät carry
their own price ([implementation guide](https://www.svk.se/siteassets/aktorsportalen/dokument-for-aktorer/dokument-for-reserver/implementationsguide_fcr_sv_2025.pdf)).

**Fixed before the test year:** the model (highest validation profit of eight views of the price, each with and without limits) and two decision rules, both of which had to hold for
the forecast to go live. Same battery and day-ahead forecasts as above.

| Test year | Error, 2nd auction up / down¹ | Profit, kSEK per MW | Share of the gap to known FCR-D prices |
|---|---|---|---|
| Yesterday's prices (the plan above) | 3.3 / 2.0 | 805 | 0 % |
| Yesterday's prices, with limits | 3.3 / 2.0 | 884 | 17 % |
| Yesterday's, then the first auction's prices | 3.8 / 2.2 | 824 | 4 % |
| Forecast, no limits | 3.0 / 1.9 | 859 | 12 % |
| **Forecast with limits (chosen)** | **3.0 / 1.9** | **958** | **33 %** |
| *FCR-D prices known in advance* | 0 | 1,263 | 100 % |

¹ Mean absolute error at 18:00 (12:00 for the third row), EUR per MW and hour, prices capped at 50 EUR.

![FCR-D forecast](../reports/fcr_forecast.png)

* **Rule 1 passes: the forecast pays.** 153 kSEK more per MW and year than planning on yesterday's prices (+19 %, p = 0.005; validation +8 %, p = 0.03).
* **Rule 2 passes: the model is needed.** 133 kSEK more than the best rule without a model (p = 0.015). That gap did not exist on validation (+5 kSEK, p = 0.93), so
  this result rests on the test year alone.
* **A few days make most of the money.** Three days with spikes (18 June, 4 August, 11 June 2026) gave 56 % of the gain. Everyday trading gains too: without those
  days the gain is 68 kSEK, and with all prices capped at 50 EUR it is 77 kSEK (both p < 0.001; validation, capped: 86 kSEK, p < 0.001).
* **Forecast and limits work together.** Limits on yesterday's prices give 79 kSEK, the forecast without limits 54, both 153. The limit is only as good as
  the price expected in the second auction. On validation, limits on yesterday's prices gained nothing (−13 kSEK, p = 0.55). Against that variant the chosen one earns 73 kSEK more on
  the test year (p = 0.001); this comparison was made afterwards.
* **Lower error was not enough.** On validation the forecast cut the error of the second auction by 31–43 % and still, without limits, earned *less* than yesterday's prices until it was
  scaled from median to mean: it sold everything early and missed the spikes.
* **LightGBM is no better.** It was marginally ahead on the test year (967 kSEK) and behind on validation.
* **Two thirds of the gap remains**, mostly spikes that nothing in these inputs announces.

| Test year, EUR per MW and year | Yesterday's prices | Yesterday, then first auction | Forecast with limits | Gain, rule 1 (p) | Gain, rule 2 (p) |
|---|---|---|---|---|---|
| Main case | 73,149 | 74,953 | 87,068 | 13,919 (0.005) | 12,115 (0.015) |
| FCR-D prices paid up to 50 EUR | 69,109 | 69,833 | 76,090 | 6,981 (< 0.001) | 6,257 (< 0.001) |
| 1 h battery | 58,021 | 59,475 | 71,948 | 13,927 (0.007) | 12,473 (0.019) |
| 4 h battery | 94,874 | 96,909 | 107,198 | 12,323 (< 0.001) | 10,288 (0.007) |

**Live:** the morning run publishes the first auction's prices for tomorrow and the forecast for the second ([`live/fcr.parquet`](live.md)). The forecast for the *first* auction,
and with it the price limits, would need a run in the evening between the two auctions, and is not live.

* **Limits.** As in the section above: every bid at or below the clearing price is accepted in full, 1 MW does not move the price, and penalties and fees are left out. Outages at large
  producers and hydro conditions are not among the inputs. The quarterly FCR-D income of the test year was known before the rules were fixed, but no forecast had been run on it.
