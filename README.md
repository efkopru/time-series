# Hourly electricity load around Dallas-Fort Worth: a forecasting practice project

This project is for practising time-series forecasting on real data. No public source measures
hourly electricity demand for Dallas, Tarrant, Collin and Denton counties, separately or together.
The smallest publicly measured area that contains all four is ERCOT's North Central weather zone, so
the target here is that zone's hourly load, from 2012 to the latest month ERCOT has published. The
four counties hold about three quarters of the zone's population: 7,276,388 people in 2025, out of
roughly 9.7 million in the zone (the zone figure is an estimate built from ERCOT's ZIP-code table of
the zone and has not been checked independently). Nothing here forecasts the four counties' own
load, and there are no forecasting models: those are yours to build.

What you get:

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
skipped. `uv run jupyter lab` opens JupyterLab: start with `notebooks/01_starter.ipynb`.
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

The code, tests and documents in this repository are under the MIT licence (`LICENSE`), and so is
the project's own text in `reference/`: the notes, and the event table, which names its sources.
That licence covers none of the data. The files the downloader fetches, the tables made from them,
and the figures in `reference/` taken from ERCOT's archive and EIA's files keep their sources'
terms, set out below; so does the data the map in `docs/` draws, whose sources the map lists.
Open-Meteo's free API, which the downloader uses, is for non-commercial use only, whatever this
code's licence. This project is not affiliated with or endorsed by ERCOT or any other data
provider; their names are used only to say where the data comes from.

**ERCOT.** The load data is ERCOT's hourly load archive
(https://www.ercot.com/gridinfo/load/load_hist). The Terms of Use are at
https://www.ercot.com/help/terms; read on 4 December 2026, they were marked "Last updated:
07/20/2023". [DETAILS.md](DETAILS.md#sources-licences-and-attribution) has a summary of them for
orientation, not legal advice: only the terms themselves count, so read them yourself before running
the downloader. Each row of the event table and of the flags file names its own source: ERCOT's
reports, workbooks, news releases and peak-demand records pages, Oncor's storm articles, NASA's
eclipse page, ERCOT's archive files or the comparison with EIA's data.

**Open-Meteo.** The weather comes from Open-Meteo's historical weather API, with the ERA5 reanalysis
pinned. Open-Meteo's licence page (https://open-meteo.com/en/licence) offers the data under the
CC BY 4.0 licence (https://creativecommons.org/licenses/by/4.0/). Wherever you show it, credit it as
"Weather data by Open-Meteo.com", linked to https://open-meteo.com/, with a link to the CC BY 4.0
licence, and say what was changed: in `dataset_hourly.parquet` the weather columns without a county
in their name are population-weighted averages of the four county series, and precipitation and
radiation are moved to the start of the hour. The free API is for non-commercial use only
(https://open-meteo.com/en/terms; private, non-profit, personal, public-research and educational
uses count as non-commercial), with limits per IP address on calls per minute, hour and day that a
full download stays within. For research, Open-Meteo suggests citing: Zippenfenig, P. (2023).
Open-Meteo.com Weather API [Computer software]. Zenodo. DOI 10.5281/ZENODO.7970649. Its
documentation (https://open-meteo.com/en/docs/historical-weather-api, section "Citation &
Acknowledgement") also encourages researchers to cite its sources; for ERA5, the reanalysis produced
by ECMWF for the Copernicus Climate Change Service: Hersbach, H., et al. (2023). ERA5 hourly data on
single levels from 1940 to present [Data set]. ECMWF. https://doi.org/10.24381/cds.adbb2d47.

**U.S. Census Bureau.** County population estimates: the 2010-2020 intercensal estimates for
Texas and the Vintage 2025 county estimates (the two URLs are in `src/dfwload/config.py`). Cite
the U.S. Census Bureau as the source.

**U.S. Energy Information Administration.** The operational series behind
`reference/archive_vs_operational_daily.csv` is EIA-930 hourly demand for sub-region NCEN,
available from 27 May 2019. EIA data is public domain; EIA asks for an acknowledgment with a
date, such as "Source: U.S. Energy Information Administration (Dec 2026)"
(https://www.eia.gov/about/copyrights_reuse.php). `uv run dfwload download --only eia` fetches it
from EIA's bulk files of six months each, which need no account or key
(https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/), and prints that acknowledgment with
the month of the download. Each file holds the sub-regions of every balancing authority that has
them; only ERCOT's NCEN is used.

## More detail

[DETAILS.md](DETAILS.md) keeps the complete write-up: getting and refreshing the data, what is
where (every table and its columns), time, data quality and the rule behind `sources_disagree`,
things that bite, the backtest harness, all the yardsticks, ERCOT's terms in short, and known
limits. Where the code, the tests, the notebook or the event table refer to the README, the text
they mean is in DETAILS.md.
