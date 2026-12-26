# Electricity load around Dallas-Fort Worth: a summary

**By [Esad Kopru](https://www.ekopru.com/), 24 December 2026.** The two-page version of the
[final report](final-report.pdf). It covers the data and the yardstick; no forecasting model has been
built yet.

**The question.** How much electricity will the area around Dallas-Fort Worth use tomorrow, hour by
hour? No public source measures that for its four main counties, so the project studies North
Central, the electricity weather zone that holds all four.

**The data.** 130,031 hours of load and weather, January 2012 to October 2026, each with a quality
code. 127,117 hours have no known problem.

**The test.** Each day of the year to 31 October 2026 is forecast at 14:00 the day before, by
copying yesterday's load or last week's. The score is the mean miss, in percent of the actual load.

**The results.**

- Repeating yesterday misses North Central's load by **8.0 percent**, and repeating last week misses
  by 12.2 percent. A model has to beat that.
- North Central is one of the two hardest zones. Across Texas, repeating yesterday misses by
  3.3 percent (Far West) to 8.2 percent (East).
- Winter and spring are harder than summer: in North Central the miss was over 10 percent in
  December, January and April, and under 5 percent from July to September.
- ERCOT publishes two hourly series for every zone. They differ least in North Central, by
  0.9 percent. In North and West they differ by more than the forecasts miss, so the scores there
  say little.

**What comes next.** The first forecasting model, scored on the same 365 days.

![Map of Texas by electricity weather zone, shaded by how far a forecast that repeats yesterday's load misses](figures/zone-map.png)

*Figure 1. The mean miss of "repeat yesterday" in each zone, 1 November 2025 to 31 October 2026.
[Open the interactive map.](https://efkopru.github.io/time-series/results.html) Load data: ERCOT.
Outlines: U.S. Census Bureau.*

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

![Grid of the mean miss of repeat yesterday by zone and month](figures/zones-by-month.png)

*Figure 2. "Repeat yesterday" by zone and month. Darker means a larger miss.*

![A line from 0 to 14 percent with four marks: the gap between ERCOT's two series, ERCOT's own forecast, repeat yesterday and repeat last week](figures/yardsticks.png)

*Figure 3. The yardsticks for North Central. ERCOT's forecast covers another period (January to
November 2025) and is scored against its other series, so that comparison is rough.*

**Sources.** Load: ERCOT hourly load archive. Second series: U.S. Energy Information Administration
(Dec 2026), EIA-930. [Weather data by Open-Meteo.com](https://open-meteo.com/),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), from the ERA5 reanalysis; averaged here
over the four counties with population weights. Population and outlines: U.S. Census Bureau. The
project is not affiliated with or endorsed by ERCOT or any other data provider.
Code and full details: https://github.com/efkopru/time-series.

**Credit.** Copyright 2026 Esad Kopru, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). If
you copy or adapt any of it, name Esad Kopru, link to the project and the licence, and say what you
changed. Reference: Kopru, Esad (2026). *Electricity load around Dallas-Fort Worth: a
summary*. https://efkopru.github.io/time-series/reports/summary-report.pdf. Licensed CC BY 4.0.
