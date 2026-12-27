# SE3 day-ahead electricity price forecast

Forecasts tomorrow's power price in **SE3** (Stockholm and central Sweden) before the
day-ahead auction closes at 12:00, and the six days after that. It runs every morning on public data.

**[See today's forecast →](https://antevgre.github.io/Elprisprognos/)**

![Error by model step, and forecast against actual price in a typical week](reports/overview.png)

## Results

Test year 15 December 2025 – 14 December 2026. Each day is forecast using only what was known before the auction closed.

| | This model | Best simple rule |
|---|---|---|
| Average error, day-ahead | **17.4 EUR/MWh** | 32.3 (yesterday's price) |
| Average error, 2 days ahead | **22.4 EUR/MWh** | 34.9 (mean of last 7 days) |
| Average error, 7 days ahead | **32.4 EUR/MWh** | 38.0 (mean of last 7 days) |
| Battery profit, share of the maximum possible¹ | **84 %** | 77 % (mean of last 7 days) |

¹ A 1 MW / 2 MWh battery that plans its day on the forecast and is paid the actual auction prices, compared with
knowing the prices in advance. Grid fees, taxes and investment are not included.

The average price in the test year was 81 EUR/MWh. The 90 % uncertainty interval contained the actual price in 88 % of hours.

## What I learned about the market

* **Weather matters most from one day to the next.** Weather forecasts cut the error by 11 %, and my own wind and
  solar forecasts combined with German demand cut it by another 4.6 %.
  Two days ahead they cut it by 7 %, but seven days ahead by only 2 %, because the wind forecast itself is much worse by then.
* **Important is not the same as useful.** Gas prices, nuclear outages and grid outages gave no measurable
  improvement. They change slowly, so yesterday's prices already reflect most of their effect.
* **Half the error does not mean twice the profit.** The battery earned 9 % more than with the simple rule, because it
  needs to know which hours are cheap, not the exact price.
* **A reserve market changes what the forecast is worth.** A battery that also sells the frequency reserve FCR-D earned 34 % more than
  with FCR-D alone, but the price forecast added almost nothing there: the first reserve auction closes before the forecast is made.
  A separate forecast of the *reserve* price, used to set price limits on the bids, raised the profit by 19 %, though three days with price spikes gave more than half of that.

More in [What drives the SE3 price](docs/what-drives-se3-prices.md).

## How it works

1. **Data:** prices from Energinet; demand, generation and outages from ENTSO-E; weather forecasts from Open-Meteo.
2. **Model:** the average of a regularised linear model for each hour (LEAR) and gradient-boosted trees (LightGBM), re-estimated every day.
3. **Uncertainty:** intervals built from the model's own errors over the last 182 days.
4. **Daily run:** GitHub Actions makes the forecast, publishes it and scores it when the auction result arrives.

Two rules keep the results honest. Automated tests check that later information cannot reach a forecast. For the
later experiments, the condition for going live was set before the test run, and [several ideas failed it](docs/experiments.md).

## How it was built

I built this with Claude, an AI assistant, which wrote most of the code and documentation. I set the goals, the principles for an
honest evaluation and the direction of the work.

## Limitations

* The test year has been used for more than a dozen model comparisons, so its results may be somewhat optimistic. The
  [live scores](live/scores.csv) are the cleanest check, but they only began in December 2026 and are still too few to judge.
* Price spikes are underestimated. In the most expensive 5 % of hours, the average error is 53 EUR/MWh.
* In October–December 2026, the most expensive quarter, the battery did no better than with the simple rule.
* The daily job runs on GitHub, which starts scheduled jobs late and skips many. The job allows for that, but some December 2026 forecasts still came after the auction had closed. Such forecasts are marked and left out of the live scores.

## Run it

```bash
pip install -r requirements.txt
python scripts/run_backtest.py    # downloads the data, writes results to reports/
python -m pytest tests
```

This compares the main models; [Method and data](docs/method.md#run-it) lists the other scripts. The full model needs a free ENTSO-E API key in `ENTSOE_API_KEY`. Without one, the models that use ENTSO-E data are skipped.
The first download takes about two hours.

## Read more

| Document | Contents |
|---|---|
| [What drives the SE3 price](docs/what-drives-se3-prices.md) | The market behind the results, in two pages |
| [Results in full](docs/results.md) | Every model, uncertainty intervals, 2–7 days ahead |
| [Experiments](docs/experiments.md) | What was tried, what worked and what did not |
| [Battery and 15-minute prices](docs/battery.md) | What the forecast is worth, and day-ahead against the reserve FCR-D |
| [Live forecast](docs/live.md) | The daily run and how it is scored |
| [Method and data](docs/method.md) | Models, data sources, code layout, all limitations |
| [Code walkthrough](docs/walkthrough.md) (in Swedish) | The code and the reasoning, step by step |
