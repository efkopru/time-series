# Hourly electricity load around Dallas-Fort Worth

**Final report, by [Esad Kopru](https://www.ekopru.com/), 24 December 2026.** It covers the data, the
test method and the two simple forecasts that set the yardstick. No forecasting model has been built
yet.

Interactive results map: https://efkopru.github.io/time-series/results.html. Code, tests and data
notes: https://github.com/efkopru/time-series. If you copy from this
report, credit it: see section 13.

## In short

- **The project studies North Central, one of Texas's eight electricity weather zones.** No public
  source measures hourly load for Dallas, Tarrant, Collin and Denton counties. North Central is the
  smallest measured area that holds all four.
- **The data is ready to use.** It has 130,031 hours of load and weather, from January 2012 to
  October 2026. Every hour carries a quality code, and 127,117 of them have no known problem.
- **The yardstick is 8.0 percent.** Over the year to 31 October 2026, a forecast that repeats
  yesterday's load misses North Central's load by 8.0 percent on average. Repeating last week's load
  misses by 12.2 percent.
- **North Central is one of the two hardest zones to forecast this way.** Repeating yesterday misses
  by only 3.3 percent in Far West, and by 8.2 percent in East.
- **North Central also has the most consistent data.** ERCOT, which runs the grid for most of Texas,
  publishes two hourly series for every zone. They differ by 0.9 percent in North Central, but by
  8.2 percent in West and 14.9 percent in North. That is more than the forecasts miss by there.

![Map of Texas by electricity weather zone, shaded by how far a forecast that repeats yesterday's load misses](figures/zone-map.png)

*Figure 1. The mean miss of "repeat yesterday" in each zone, in percent of the load, 1 November 2025
to 31 October 2026. A county is drawn in the zone where ERCOT's ZIP-code table puts most of its
land. Load data: ERCOT. Outlines: U.S. Census Bureau.*

## 1. The question

How much electricity will the area around Dallas-Fort Worth use tomorrow, hour by hour? This project
prepares that question for practice: it gathers public data, checks it, and builds a fair test for
any forecast.

The four counties had 7,276,388 people in 2025, about three quarters of the zone's roughly
9.7 million. (The zone's figure is an estimate made from ERCOT's ZIP-code table.) The rest live
mostly in 31 other counties, including those around Waco and Killeen-Temple. Nothing here forecasts
the four counties' own load.

## 2. The data

| source | what it gives | period |
|---|---|---|
| ERCOT, hourly load archive | load of all eight weather zones | January 2012 to October 2026 |
| Open-Meteo, ERA5 reanalysis | hourly weather at the four counties' centres of population | the same |
| U.S. Census Bureau | yearly population of the four counties, to weight their weather | 2010 to 2025 |
| U.S. Energy Information Administration | ERCOT's second hourly series for each zone | from 27 May 2019 |

**The load grows.** North Central's mean load rose from 12,568 MW in 2012 to 15,307 MW in 2025.
January to October 2026 averaged 16,865 MW, 7.7 percent above the same months of 2025.

![Line chart of North Central's daily mean load since 2012 with the mean of each year](figures/load-since-2012.png)

*Figure 2. Daily means (light) and the mean of each year (dark). Load data: ERCOT.*

**The load follows the weather.** It is lowest on days around 15 to 20 &deg;C, and rises on hotter
and on colder days. At any temperature, 2025 lies above 2013: the same weather now comes with more
load.

![Scatter chart of daily load against temperature in 2013 and 2025](figures/load-vs-temperature.png)

*Figure 3. One dot per day, from hours without a warning. Load data: ERCOT. [Weather data by
Open-Meteo.com](https://open-meteo.com/), licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), from the ERA5 reanalysis; averaged here
over the four counties with population weights.*

**The load is not always what it seems.** Nothing in the data was filled, smoothed or dropped.
Instead, every hour of North Central's load carries a code:

| code | hours | meaning |
|---|---:|---|
| `ok` | 127,117 | no known problem |
| `sources_disagree` | 1,656 | ERCOT's two series differ markedly, and it is not known which is right |
| `suspect` | 1,151 | the value is known or very likely to be wrong |
| `load_shed` | 106 | the outages of February 2021: the load served, not the demand |
| `missing` | 1 | the archive has no value |

![Two charts of February 2021: load with the outage hours and doubtful hours shaded, and temperature](figures/february-2021.png)

*Figure 4. Winter Storm Uri. During the outages the archive shows the load that was served, which
was less than people needed. Load data: ERCOT. Weather data by Open-Meteo.com, CC BY 4.0, from the
ERA5 reanalysis; four-county average with population weights.*

## 3. How a forecast is tested

The test replays the past, one day at a time, over 365 days. Each day is forecast at 14:00 the day
before, using only what was known by then. The forecast never sees the ten hours between 14:00 and
midnight. It is then compared with what really happened.

The score is the **mean miss**: the average difference between the forecast and the actual load, in
percent of the actual load. (Its technical name is mean absolute percentage error, MAPE.)

Two simple forecasts set the yardstick:

- **Repeat yesterday** copies the latest known load at the same time of day: the day before for the
  hours up to 14:00, and two days before for the later hours.
- **Repeat last week** copies the same hour seven days earlier.

Neither knows about weather, holidays or growth, so a model that does worse than they do is of no
use.

![Drawing of one test day, showing what is known at 14:00 the day before and which hours each baseline copies](figures/day-ahead-test.png)

*Figure 5. What each simple forecast copies, for a Tuesday.*

## 4. The yardstick in North Central

Over the year, "repeat yesterday" misses by 8.0 percent, or 1,276 MW on average, and "repeat last
week" by 12.2 percent, or 1,909 MW. Leaving out the 216 hours of that year that carry a warning
changes little: the figures are then 8.1 and 12.2 percent.

![Line chart of the actual load and both simple forecasts, hour by hour, in one July week](figures/sample-week.png)

*Figure 6. The last full week of July 2026. Both forecasts copy the past, so they are late whenever
the load changes from one day to the next. Load data: ERCOT.*

The miss depends on the season. "Repeat yesterday" missed by less than 5 percent in July, August and
September 2026, but by more than 10 percent in December, January and April. "Repeat last week" was
at its worst in October 2026, at 19.5 percent.

![Line chart of the mean miss of both simple forecasts in North Central by month](figures/error-by-month.png)

*Figure 7. The mean miss in each month of the test year.*

## 5. The same test in all eight zones

ERCOT's archive holds the load of all eight zones, so the same test works for each of them.

<!-- the zones, written by `uv run dfwload report` -->

| zone | repeat yesterday | repeat last week | gap between the two series | mean load, MW | highest hour, MW |
|---|---:|---:|---:|---:|---:|
| East | 8.2% | 12.0% | 4.6% | 1,902 | 3,322 |
| **North Central** | 8.0% | 12.2% | 0.9% | 16,305 | 29,755 |
| South Central | 7.4% | 10.9% | 2.3% | 9,183 | 15,934 |
| North | 6.4% | 8.7% | 14.9% | 1,655 | 2,529 |
| Coast | 6.2% | 8.7% | 1.9% | 14,994 | 24,221 |
| South | 5.8% | 8.6% | 2.4% | 4,735 | 7,352 |
| West | 5.7% | 8.1% | 8.2% | 1,722 | 2,887 |
| Far West | 3.3% | 3.9% | 2.5% | 7,632 | 8,725 |
| All eight zones | 5.1% | 7.9% | 0.4% | 58,127 | 91,134 |

<!-- end of the zones -->

![Chart of the mean miss of both simple forecasts in every zone](figures/zones-ranked.png)

*Figure 8. Both simple forecasts in every zone, 1 November 2025 to 31 October 2026.*

![Grid of the mean miss of repeat yesterday by zone and month](figures/zones-by-month.png)

*Figure 9. "Repeat yesterday" by zone and month. Darker means a larger miss.*

Far West is the easiest zone in every month. Its load hardly changes: its highest hour of the year
was 1.1 times its mean load, against 1.8 times in North Central. Across the zones, the more the load
swings, the further a copy of the past tends to miss.

![Scatter chart of the mean miss in each zone against how much its load swings](figures/swing-and-error.png)

*Figure 10. Eight zones, one dot each.*

## 6. How sure are the numbers?

ERCOT publishes two hourly series for every zone: the settled archive, which this project uses, and
an operational series, which the U.S. Energy Information Administration republishes. For all eight
zones together they differ by only 0.4 percent on average, but they divide that total between the
zones differently.

![Chart of the gap between ERCOT's two official series in every zone, beside the mean miss of repeat yesterday](figures/two-series-gap.png)

*Figure 11. The mean gap between the two series, in percent of the archive, over the test year.*

- **North Central has the smallest gap, 0.9 percent.** Its scores are the ones to rely on.
- **In North and West the gap is larger than the miss of both forecasts.** The scores there say
  little about how predictable the load really is. In North most of the gap is steady: the second
  series runs about 14 percent higher nearly all year.
- It is not known which of the two series is right.

The quality codes of section 2 cover North Central only. The other zones' values are as ERCOT
published them.

## 7. What a model has to beat

![A line from 0 to 14 percent with four marks: the gap between ERCOT's two series, ERCOT's own forecast, repeat yesterday and repeat last week](figures/yardsticks.png)

*Figure 12. The yardsticks for North Central on one line.*

A useful model has to do better than 8.0 percent. ERCOT's own forecast for the zone missed by
3.9 percent on average from January to November 2025. That comparison is rough: it covers another
period, and ERCOT's forecast is scored against its operational series.

In ordinary periods the two series differ by 0.8 to 1.8 percent, so the target itself is no more
certain than that. A difference of less than about half a percentage point between two models means
little.

## 8. Growth since 2012

![Line chart of the mean load of every zone since 2012, with 2012 set to 100](figures/growth-by-zone.png)

*Figure 13. Mean load in each full year, with 2012 set to 100. Load data: ERCOT.*

Far West's mean load grew from 1,484 MW in 2012 to 7,478 MW in 2025, five times as much. North
Central's grew by 22 percent, the least of the eight. The data does not say why. A model that
ignores growth will forecast too low.

## 9. Limits

- **One year was tested.** Another year would give other figures.
- **The weather is a reconstruction, not a forecast.** A model that uses it for the day being
  forecast knows the weather in advance, and will look better than it could in practice.
- **Only North Central was checked hour by hour.** Section 6 shows how uncertain some other zones
  are.
- **The zones on the maps are approximate.** Each county is drawn in one zone, and part of a zone
  may be served by utilities outside ERCOT.
- **ERCOT does not define the figure it publishes.** That "Native Load" is the mean load of the hour
  in MW is inferred from how the values behave.

## 10. What comes next

The next step is the first forecasting model, scored on the same 365 days. The project's notebook
sets out the stages: seasonal patterns, classical models, a model with weather and calendar inputs,
and forecasts that give a range instead of a single number.

## 11. Making this report again

With the data downloaded and built, one command works out every score, draws the graphs and prints
both PDFs:

```
uv run dfwload report
```

The scores are in [zone-scores.csv](zone-scores.csv), by zone and month, and
[zone-load-by-year.csv](zone-load-by-year.csv). The
[full details](https://github.com/efkopru/time-series/blob/main/DETAILS.md) of the project describe
the data, the rules behind the quality codes and the test in depth.

## 12. Sources and licences

- **Load:** ERCOT hourly load archive, yearly files for 2012 to 2026, fetched on 4 December 2026.
- **Second series:** Source: U.S. Energy Information Administration (Dec 2026), EIA-930 hourly
  demand for ERCOT's sub-regions.
- **Weather:** [Weather data by Open-Meteo.com](https://open-meteo.com/), licensed
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), from the ERA5 reanalysis. Changed here:
  averaged over the four counties with population weights. Zippenfenig, P. (2023). Open-Meteo.com
  Weather API. Zenodo. DOI 10.5281/ZENODO.7970649. Hersbach, H., et al. (2023). ERA5 hourly data on
  single levels from 1940 to present. ECMWF. https://doi.org/10.24381/cds.adbb2d47.
- **Population and maps:** U.S. Census Bureau: county population estimates, 2020 centres of
  population, county outlines of 2025, and the 2020 ZCTA-to-county relationship file. The zone of
  each county comes from ERCOT's ZIP-code-to-weather-zone table.

The data keep their sources' terms. This project is independent: it is not affiliated with or
endorsed by ERCOT or any other data provider.

## 13. Credit and reuse

Copyright 2026 Esad Kopru. The text, graphs and tables of this report are licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). You may copy, share and adapt them, but
you must name Esad Kopru, link to the project and to the licence, and say what you changed. The
reference to use:

> Kopru, Esad (2026). *Hourly electricity load around Dallas-Fort Worth: final report*.
> https://efkopru.github.io/time-series/reports/final-report.pdf. Licensed CC BY 4.0.

Under a single graph, with the source of its data:

> Graph: Esad Kopru, CC BY 4.0, https://github.com/efkopru/time-series. Data: ERCOT.

The project's code is under the MIT licence: every copy keeps the licence and the line "Copyright (c)
2026 Esad Kopru".
[CREDITS.md](https://github.com/efkopru/time-series/blob/main/CREDITS.md) covers every part of the
project.
