# What drives the SE3 price

What this project showed about the day-ahead price in SE3, and where the evidence stops. All figures are from the test
year (15 December 2025 – 14 December 2026) unless stated. Details are in [experiments.md](experiments.md).

## How the price is set

All bids in Europe are matched in one auction at noon the day before delivery. In each zone, the most expensive bid needed
to meet demand sets the price for everyone. Zones share a price until the grid between them is full.

SE3 sits between two very different systems. To the north is hydropower, which reaches SE3 through a connection of about
7 GW. To the south, through SE4 and Denmark, is the continent, where coal and gas plants often set the price. Much of the
SE3 price comes down to which of the two it follows in a given hour.

## From one day to the next: weather

Wind and solar have almost no running cost, so more of them pushes expensive plants out of the auction. Cold weather
raises demand, since much Swedish heating is electric.

Tomorrow's weather is also news: yesterday's price cannot contain it. That is why it helped the forecast more than any other input.

* Temperature and wind forecasts cut the error by 11 %.
* My own wind and solar forecasts, combined with the German demand forecast, cut it by another 4.6 %.
* The same inputs help further ahead too, but less each day: 7 % lower error two days ahead, 2 % six days ahead. Six days ahead the forecast of
  German wind is off by almost half the average output. With wind, solar and demand known as well as they are the day before, the error on day 6 would be 21 % lower.

The useful quantity is German **residual load**: demand minus wind and solar, the part that other plants, imports and storage have to cover.
SE3's price rises steeply with it:

| German residual load | Average SE3 price, EUR/MWh |
|---|---|
| Lowest quarter of hours | 35 |
| Second | 68 |
| Third | 88 |
| Highest quarter of hours | 132 |

This is a correlation. Cold, calm weather often covers both countries at once, so not all of the difference is caused by Germany.

## Over weeks and months: water

Water in a reservoir costs nothing to use, but it can only be used once. Producers therefore bid the price they expect to
get by saving it, the **water value**. Full reservoirs lower it and dry years raise it.

* In spring 2025, Swedish and Norwegian reservoirs held about 20 TWh more than normal, and prices were low.
* In autumn 2026 they held about 10 TWh less, and prices were the highest since 2022.
* Since 2018, monthly prices and the reservoir deviation have had a correlation of −0.42.

In 2021–2022 the gas crisis drove prices up regardless of water.

## Why important drivers did not improve the forecast

| Input | Effect on the day-ahead error |
|---|---|
| Gas price | None measurable |
| Nuclear outages | None measurable |
| Grid outages around SE3 | None measurable |
| Reservoirs compared with normal | None measurable day-ahead, 1–2 % lower error 2–7 days ahead |

These drivers matter for the price level, but they move slowly. A reactor that has been off for a week is already in yesterday's
price, and yesterday's German price already contains the gas price. **An input helps only if it says something
yesterday's prices do not.**

The reservoir result supports this. Further ahead, the latest known price is older, and the reservoirs begin to add information.

## Price spikes

The model's largest errors come in a few very expensive hours. Data on grid capacity did not explain them. My interpretation, which is
not proven, is that spikes need several things at once: little wind, high demand and limited imports.

A separate model estimates the *risk* of a spike for each hour, and does so better than the price forecast alone. Of the
hours it gave more than a 50 % risk, 74 % became spikes, and it caught 56 % of all spike hours.

## What a forecast is worth

A battery earns the difference between cheap and expensive hours, so the order of the hours matters more than the price level.
My forecast had about half the error of a 7-day average but earned only 9 % more, because the
shape of a normal day is already a good guide.

Since October 2025 the auction sets a price for every 15 minutes. Forecasting the shape within each hour raised the battery's
profit by 5.5 % in the second half of the test year. Most of that gain came from simply interpolating between the hours.
