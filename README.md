# Hourly electricity load around Dallas-Fort Worth: a forecasting practice project

[![checks](https://github.com/efkopru/time-series/actions/workflows/checks.yml/badge.svg)](https://github.com/efkopru/time-series/actions/workflows/checks.yml)

This project is for practising time-series forecasting on real data. No public source measures
hourly electricity demand for Dallas, Tarrant, Collin and Denton counties, separately or together.
The smallest publicly measured area that contains all four is ERCOT's North Central weather zone, so
the target here is that zone's hourly load, from 2012 to the latest month ERCOT has published. The
four counties hold about three quarters of the zone's population: 7,276,388 people in 2025, out of
roughly 9.7 million in the zone (the zone figure is an estimate built from ERCOT's ZIP-code table of
the zone and has not been checked independently). Nothing here forecasts the four counties' own
load, and no forecasting model is built yet: so far there are the data, its checks, a backtest
harness and the baselines that a model has to beat.

[![Map of Texas counties with the North Central electricity weather zone in blue and Dallas, Tarrant, Collin and Denton counties in a darker blue](docs/images/map.png)](https://efkopru.github.io/time-series/)

*The project's zone and its four counties. The picture links to the interactive map.*

What is here:

- a downloader and a build step that turn ERCOT, Open-Meteo and Census Bureau files into four
  tidy tables (`data/processed`);
- reference tables: data-quality windows with their evidence, a day-by-day comparison of
  ERCOT's two official series for the zone, and a table of events;
- a rolling-origin backtest harness, error measures and two naive baselines (`dfwload.backtest`,
  `dfwload.metrics`, `dfwload.baselines`);
- yardsticks, measured with the harness from 14:00 the day before (`lead_hours=10`) over 1 Nov
  2025 to 31 Oct 2026: `SeasonalNaive(24)` 1,276 MW MAE and 8.03 % MAPE (8.09 % without flagged
  hours), `SeasonalNaive(168)` 1,909 MW and 12.22 % (12.19 % without flagged hours);
- `notebooks/01_starter.ipynb`: a tour of the data, the baselines scored day-ahead, and staged
  exercises;
- an interactive map of Texas counties by electricity weather zone:
  https://efkopru.github.io/time-series/.

![Line chart of the actual hourly load and the day-ahead forecasts of the two baselines, 20 to 26 July 2026](docs/images/baseline-week.png)

*The yardstick in one summer week. Both baselines are issued at 14:00 the day before:
`SeasonalNaive(24)` repeats the same hour of the day before (of two days before, for the hours not
yet known at 14:00), and `SeasonalNaive(168)` the same hour of the week before. Load data: ERCOT.*

## Getting started

These commands are for PowerShell on Windows and need git and `uv` (https://docs.astral.sh/uv/).

```powershell
git clone https://github.com/efkopru/time-series.git
```

```powershell
cd time-series
```

```powershell
uv sync
```

A fresh copy has no data: the `data` folder is not in version control. Before you run `download`,
read ERCOT's Terms of Use (https://www.ercot.com/help/terms): they state that using the site
constitutes acceptance of them.

```powershell
uv run dfwload download
```

```powershell
uv run dfwload build
```

`uv run pytest` runs the tests: with the data, 868 tests pass and 1 is skipped until EIA's files
are in `data/raw/eia` too (then all 869 pass); without `data/processed`, 813 pass and 56 are
skipped. GitHub runs lint and those 813 on every push. `uv run jupyter lab` opens JupyterLab: start with `notebooks/01_starter.ipynb`.
[DETAILS.md](DETAILS.md#getting-started) has the full instructions.

## Known limits

- **The weather is reanalysis.** In a backtest, ERA5 for the day being forecast is perfect
  foresight: a real day-ahead forecast only has weather forecasts, and does worse.
- **The noise floor.** ERCOT's two official series for this zone differ by 0.8 to 1.8 percent MAPE
  in ordinary periods, and by 3 to 11 percent in multi-day windows around extreme events. The
  target is uncertain by that much, so a difference of less than about half a percentage point of
  MAPE between two models means little.
- **Flagged hours.** Every hour carries a code in `quality`. `load_shed` values are the load
  served, not the demand; `suspect` values are known or very likely to be wrong; in
  `sources_disagree` hours ERCOT's two official series for the zone differ markedly, and it is not
  known which is right. Not every fault of the archive has a `suspect` window. Score with and
  without the flagged hours and report both.
- **"Native Load" has no published definition.** ERCOT's glossary has no entry for it. That the
  values are hourly averages in MW is inferred from how they behave.
- **Access from outside the United States.** ERCOT's page on the known limits of its public API
  (https://developer.ercot.com/applications/pubapi/known-limits/, dated 30 November 2026) says
  "regions outside the United States of America are restricted" from `*.ercot.com` sites, where the
  downloader gets its files. The downloader has not been tried from outside the US.

## Sources, licences and attribution

The code, tests, documents and the project's own text in `reference/` are under the MIT licence
(`LICENSE`); that licence covers none of the data. Open-Meteo's free API, which the downloader
uses, is for non-commercial use only (https://open-meteo.com/en/terms). This project is not
affiliated with or endorsed by ERCOT or any other data provider; their names are used only to say
where the data comes from.

- **ERCOT.** Hourly load archive, under ERCOT's Terms of Use (https://www.ercot.com/help/terms):
  read them yourself before running the downloader.
- **Open-Meteo.** ERA5 weather, licensed CC BY 4.0 (https://open-meteo.com/en/licence): wherever
  you show it, credit it as "Weather data by Open-Meteo.com" and say what was changed.
- **U.S. Census Bureau.** County population estimates: cite the U.S. Census Bureau as the source.
- **U.S. Energy Information Administration.** EIA-930 hourly demand for sub-region NCEN, public
  domain (https://www.eia.gov/about/copyrights_reuse.php); EIA asks for an acknowledgment with a
  date, such as "Source: U.S. Energy Information Administration (Dec 2026)".

[DETAILS.md](DETAILS.md#sources-licences-and-attribution) has the full text.

## More detail

[DETAILS.md](DETAILS.md) keeps the complete write-up: getting and refreshing the data, what is
where (every table and its columns), time, data quality and the rule behind `sources_disagree`,
things that bite, the backtest harness, all the yardsticks, ERCOT's terms in short, and known
limits.
