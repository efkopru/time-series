# Hourly electricity load around Dallas-Fort Worth: a forecasting practice project: full details

By [Esad Kopru](https://www.ekopru.com/). This file keeps the project's complete write-up;
[README.md](README.md) has the short summary, and [CREDITS.md](CREDITS.md) says how to credit the
project if you copy or use any part of it.

This project is for practising time-series forecasting on real data. No public source measures
hourly electricity demand for Dallas, Tarrant, Collin and Denton counties, separately or together.
The smallest publicly measured area that contains all four is ERCOT's North Central weather zone, so
the target here is that zone's hourly load, from 2012 to the latest month ERCOT has published. The
four counties hold about three quarters of the zone's population: 7,276,388 people in 2025, out of
roughly 9.7 million in the zone (the zone figure is an estimate built from ERCOT's ZIP-code table of
the zone and has not been checked independently). The rest live mostly in 31 other counties,
including those around Waco and Killeen-Temple. The four counties come in where real county data
exists: hourly ERA5 weather at each county's 2020 Census centre of population, and Census population
estimates used as weights for averaging it. Nothing here forecasts the four counties' own load, and
no forecasting model is built yet.

What you get:

- a downloader and a build step that turn ERCOT, Open-Meteo and Census Bureau files into four
  tidy tables (`data/processed`);
- reference tables: data-quality windows with their evidence, a day-by-day comparison of
  ERCOT's two official series for the zone (which `uv run dfwload compare` can extend with
  EIA's data), and a table of events;
- a rolling-origin backtest harness, error measures and two naive baselines (`dfwload.backtest`,
  `dfwload.metrics`, `dfwload.baselines`);
- `notebooks/01_starter.ipynb`: a tour of the data, the baselines scored day-ahead, and staged
  exercises;
- a final report and a two-page summary of the results so far, each in Markdown and as a PDF
  (`docs/reports`);
- two interactive maps, each one self-contained page. The results map shows how far the baselines
  miss in all eight weather zones, month by month and hour by hour:
  https://efkopru.github.io/time-series/results.html (`docs/results.html`, works offline). The map
  of the counties shows which weather zone each one falls in, with the four counties, their ERA5
  weather cells and the airport weather stations: https://efkopru.github.io/time-series/
  (`docs/index.html`, works offline unless a basemap is chosen).

## Getting started

These commands are for PowerShell on Windows and need git and `uv` (https://docs.astral.sh/uv/).
`uv` uses Python 3.12 (pinned in `.python-version`) and installs the exact package versions in
`uv.lock` into `.venv`.

```powershell
git clone https://github.com/efkopru/time-series.git
```

```powershell
cd time-series
```

```powershell
uv sync
```

A fresh copy has no data: the `data` folder is not in version control. The notebook needs the data,
so get it before you open the notebook; the next section says how (about 5 minutes; read ERCOT's
terms first). The tests run either way: with the data, 935 tests pass and 4 are skipped until EIA's
files are in `data/raw/eia` too (then all 939 pass); without any data, 880 pass and 59 are skipped.

```powershell
uv run pytest
```

This takes a minute or two on the machine the project was built on. The tests that check the
processed data files are skipped until `data/processed` exists, and so are those that need years a
partial build left out. The tests of the rule behind `sources_disagree` read only `reference/`, so
they always run; the one that checks the daily table against EIA's own files, and the three that
work the published scores out again, run once `data/raw/eia` holds them (see "Extending the
comparison with EIA's data").

Once you have the data (next section), start JupyterLab:

```powershell
uv run jupyter lab
```

JupyterLab opens in the browser. Start with `notebooks/01_starter.ipynb`; running all of it takes
well under a minute.

## Getting and refreshing the data

Before you run `download`, read ERCOT's Terms of Use (https://www.ercot.com/help/terms; a summary is
under "Sources, licences and attribution" below): they state that using the site constitutes
acceptance of them. The download also uses Open-Meteo's free API, which is for non-commercial use
only (https://open-meteo.com/en/terms); the MIT licence of this code does not change that.

```powershell
uv run dfwload download
```

```powershell
uv run dfwload build
```

`download` fills `data/raw` from the three sources the build needs; EIA's files, which only the
comparison behind `sources_disagree` uses, are fetched when asked for (see "Extending the comparison
with EIA's data" below). `build` turns `data/raw` into the parquet files in `data/processed`; it
contacts no site, so it can be repeated at will. The build takes `data/raw` as it finds it: it
reads in full every file it uses and stops with an error at one it cannot use, but it does not
compare the files with the hashes in `data/raw/manifest.json`, so a changed file that can still be
read is built as it is. A plain `uv run dfwload download` does compare them: it treats a file that
does not match the manifest (one cut short, edited or put there by hand) like a missing one and
fetches it again. Without `--force`, though, it stops rather than replace an ERCOT file with one
that has fewer hours.

### What a full download fetches

- From ERCOT (www.ercot.com): the page that lists the yearly archive files, then one "Native
  Load" file per year from 2012 to the current year (15 files).
- From Open-Meteo (archive-api.open-meteo.com): a small file that says how far ERA5 reaches, then
  one file per year with hourly ERA5 weather at the four county points (15 files).
- From the U.S. Census Bureau (www2.census.gov): two county population files.

In all: 32 files, about 56 MB, 34 requests. On 4 December 2026 it took about 5 minutes, most of
it the 15-second pauses between Open-Meteo requests. No account, registration or key is needed.
EIA's files are not part of it (see "Extending the comparison with EIA's data").

Before its first request to ERCOT the downloader prints a notice: ERCOT's Terms of Use state that
using the site constitutes acceptance of them. Before its first request to Open-Meteo it prints the
licence and terms of that data.

### Refreshing

Run the same two commands again. A refresh asks only for what can have changed:

- the Census files are not requested again once an intact copy of each is on disk, unless
  `src/dfwload/config.py` now names another file;
- ERCOT's list page is read on every run. Years older than the two newest on it are skipped if an
  intact copy is on disk, even if the page no longer lists them. The two newest are asked for again
  with a conditional request, so an unchanged file costs no download (ERCOT has replaced a year's
  file as late as 4 February of the next year, and the files for 2012 to 2020 all carry a
  Last-Modified date of 13 November 2021; whether that re-post changed any values is not known, and
  only `--force` fetches an intact older year again);
- Open-Meteo's ERA5 extent is read on every run. A year that is complete on disk is not fetched
  again, unless `src/dfwload/config.py` now asks for it differently (another model, point or
  variable): then it is fetched again, so that no year is left from other settings than the
  rest. The current year is fetched again on every run until ERA5 covers all of it.

On 4 December 2026 a refresh made 5 requests: the ERCOT list page, the two newest ERCOT years
(both unchanged on the server), the ERA5 extent and the 2026 weather.

Options: `--years 2015-2020` (or one year) limits the years, `--only ercot`, `--only weather`,
`--only census` or `--only eia` fetches from one source, and `--force` fetches again even what is
on disk. Only `--force` lets an ERCOT or EIA file replace a longer copy of the same year or
half-year, and only `--force` picks up later revisions of a weather year that is already complete
on disk. On a first download leave `--years` out: the build needs every year from 2012 to the
newest on disk, and the notebook uses the years up to 2026.

### Extending the comparison with EIA's data

The daily table `reference/archive_vs_operational_daily.csv` and the `sources_disagree` windows
compare the archive with ERCOT's operational series, which EIA publishes as EIA-930 sub-region NCEN
(see "The rule behind `sources_disagree`"). As shipped they run from 27 May 2019 to 31 October 2026
and were made from EIA's files of 4 December 2026. Hours that a refresh adds after the last day of
the table carry no `sources_disagree` code, and the build says how many there are. To extend the
comparison over them, or to check it against EIA's current files, run:

```powershell
uv run dfwload download --only eia
```

```powershell
uv run dfwload compare
```

`download --only eia` fetches EIA's list of its files, then one file per half-year from
`2019_Jan_Jun` to the current one, and keeps each compressed, as sent, in `data/raw/eia`: the first
time 17 requests and about 35 MB, 5 seconds apart, with no account or key. Before its first request
it prints EIA's terms of reuse (see "Sources, licences and attribution"). Later runs ask again only
for the list and the two newest half-years, with a conditional request; EIA rewrites its files
every day, so these usually come again. An older half-year that is complete on disk is not fetched
again, and, as with ERCOT, a new copy never replaces one with more values unless `--force` is
given. On 5 December 2026 such a refresh made 3 requests: the list and the two newest half-years,
both of which EIA had rewritten that day. For North Central no value differed from the copies of
4 December; the 48 hours of 2 and 3 December had been added, and `compare` still said
`up to date`.

`compare` contacts no site and changes nothing. It works the table and the `sources_disagree` rows
out again from `data/raw`, by the rule written out in `src/dfwload/config.py`. The report says
where each input comes from, names any file in `data/raw` that has changed on disk since it was
fetched, and says where the comparison ends: where the archive ends, where EIA's values end, or at
a gap in one of the two. Then it says how the result differs from the files in `reference/`,
sorted by cause: new days, data that EIA or ERCOT revised, days that a changed `suspect` or
`load_shed` window makes usable or not, the knock-on of those on the usual level of the days around
them, and windows added, removed or rewritten. A usual level or a deviation that differs with none
of those causes within 60 days of its day is not put down to them. The report then quotes the row
as the file has it and as the rule gives it, on a line that starts `unexplained:` if it names
causes for other days: the table may have been edited by hand, and `--write` puts back what the
rule gives. The usual level of a day takes in the 60 days after it, so the last 60 days of the
table can still change when the next days arrive, and a window that ends among them is marked
provisional. The report also sets the median ratio of the new days (by month too, when they span
more than one) against the last usual level that the table has on their side of the step of
December 2025: a new step in the ratio, like that one, would show there first (see "Two official
series, and a step").

If the report is what you expect, write it and build again:

```powershell
uv run dfwload compare --write
```

```powershell
uv run dfwload build
```

`--write` replaces both reference files or neither, and keeps the pair it replaced in
`data/reference_previous/`; if it is refused, or stops before the new files are in, both folders
stay as they were. It refuses to write a table that would lack days of the current one
(`data/raw` holds fewer of EIA's half-years, or fewer ERCOT years, than the table was made from):
the last line of a plain `compare` already says so, and what to fetch. `--write --force` writes
such a table anyway; if it no longer covers 27 May 2019 to 31 October 2026, three tests then fail
and say why, until the data is back and `compare --write` has been run again.

When the report has a paragraph that starts `Pinned figures move`, the write would move something
that tests pin: a day up to 1 September 2026 would become flagged or stop being flagged, or
1 September 2026 itself would come to be, or stop being, usable and 2 percent or more from its
usual level. The paragraph names the tests: the ones that fail after the build need new values,
which their failure messages give. If 1 September 2026 is the day that moved, the first of those
tests may need more than new values, and its failure message then says what. Then run
`uv run pytest`.

Run these commands one at a time, never two at once in two terminals: each download rewrites
`data/raw/manifest.json`, so two at once lose each other's entries, and those files are fetched
again on the next run.

### Making the report again

```powershell
uv run dfwload report
```

It scores both baselines in all eight weather zones over the latest twelve complete months, and
writes the results into `docs/`: the tables of scores, the graphs, the table in each report, the
data of the results map and the two PDFs. It needs the output of `build` and EIA's files
(`uv run dfwload download --only eia`), contacts no site, and takes about half a minute. A file that
would not change is left alone. The PDFs are printed by Microsoft Edge, Google Chrome or Chromium,
whichever it finds; the environment variable `DFWLOAD_BROWSER` names another one, and `--no-pdf`
leaves the PDFs as they are.

The words of the reports and of the map are written by hand. After a refresh that brings a new
month, the scored year moves and some of their figures with it. Run the command, then
`uv run pytest tests/test_report.py`: each failure names a sentence whose figure has changed. Mend
the texts and run the command once more, so that the PDFs follow.

### When a site says no

The downloader is deliberately tame. It identifies itself as `dfwload-practice/0.1`, pauses
between requests (2 seconds for ERCOT and the Census Bureau, 5 for EIA, 15 for Open-Meteo),
follows no redirects and never retries. Every file is checked and parsed in full before it is
stored, and `data/raw/manifest.json` records where each file came from, when, its size and its
hash.

If a site answers with anything but the file (a refusal, a rate limit, a "prove you are human"
page), the run stops at once, prints what came back and requests nothing more. Files saved before
that point are kept. Do not run the command in a loop: wait, and run it again later.
Exit codes, of every command: 0 done, 1 a problem it reported, 2 a command line it could not read,
130 interrupted with Ctrl+C.

### Interrupting a command

After Ctrl+C, `download` prints `interrupted; every file saved so far is kept. Run the same
command again to fetch the rest.` Each file is written to `data/raw/.partial/` first and moved
into its folder only once it is complete, and `manifest.json` is replaced the same way, so an
interruption leaves the old copy of a year or the new one, never half a file. In the instant
between moving in a file under a new name and deleting the copy it replaces, both can be left;
the build then refuses that year's folder by name, and `compare` one of EIA's half-year folders.
The first save of a half-year can also leave its folder empty, which `compare` names as well. Either
way, the same download command, run again, leaves the one copy that the folder should hold, unless
the copy it replaced had been put there by hand: then both stay, and the one to delete is the one
that `data/raw/manifest.json` does not list.

`build` prints ``interrupted; run `uv run dfwload build` again before using data/processed.`` It
writes the four tables under temporary names and moves them into place only after all four are
written, and then all four or none, so an interruption leaves the files of the last complete build.
To make room, it first moves each file of the last build aside, to a name ending in `.old`, and at
the end it deletes these copies, along with any that an earlier build left behind.

Windows does not let the build replace a file that another program has open. If one of the four is
open elsewhere, the build undoes the moves it has made, prints an error that names the file and says
that `data/processed` is unchanged, and exits with code 1: close the file there and run the build
again. A file marked read-only stops the build the same way, before anything is moved: clear the
read-only setting and run it again. Only if the undo fails too does the error say that
`data/processed` may mix this build and the last one, and that some files may be left only under a
name ending in `.old`; then run the build again as well. If the build cannot delete a `.old` file at
the end (another program may have it open), it says so and exits with code 1, although the new files
are all in place: delete that file by hand once no program has it open.

`compare` prints `interrupted; nothing was written.` With `--write` it prints ``interrupted; the
two reference files were either both replaced or both left as they were. Run `uv run dfwload
compare` to see which.`` It writes the two new files under temporary names in `reference/`, moves
them in the way the build moves its four, both or neither, and only then puts the pair they
replaced into `data/reference_previous/`. A file in `reference/` that another program has open, or
that is marked read-only, stops the write as it stops the build, and both folders are then as they
were. Two messages differ from the build's. If the undo fails too, running the command again cannot
mend `reference/`, so the message says how to put the files back by hand. And if the new files are
in but something is left to do by hand (a file in `data/reference_previous/` that could not be
replaced, or a `.old` file that could not be deleted), `compare` reports the write first and then
ends with an error that says what to do, with exit code 1.

`report` prints ``interrupted; run `uv run dfwload report` again before using the files in docs.``
It writes its files one after the other, so an interruption can leave some of them new and some old.

## What is where

```
data/raw/         the downloads exactly as served (EIA's files still compressed, as sent),
                  manifest.json, and .partial/ (made by the first download: where a file is
                  written before it takes its place; normally empty)
data/processed/   the four parquet files made by `uv run dfwload build`
data/reference_previous/
                  the two reference files as they were before the last `compare --write`
reference/        load_quality_flags.csv, archive_vs_operational_daily.csv, events.csv
notebooks/        01_starter.ipynb
docs/             what GitHub Pages serves at https://efkopru.github.io/time-series/:
                  index.html, the map of the counties: a static page, edited by hand since a
                  one-off script that is not in this repository put its data together on
                  7 December 2026 from the public files it lists; results.html, the results map:
                  written by hand, with a data block that `dfwload report` fills; reports/, see
                  below; images/, the pictures that links to the two maps show; and .nojekyll,
                  which tells GitHub Pages to serve the folder as it is
.github/workflows/
                  checks.yml: lint, and the tests that need no data, on every push
CREDITS.md        how to credit the project, and which licence covers which part
CITATION.cff      the same reference for programs: GitHub shows it as "Cite this repository"
LICENSE           the MIT licence, for the code
src/dfwload/      the package: config, download, ercot, eia, weather, population, build,
                  compare, backtest, metrics, baselines, results, zone_shapes, charts, report, cli
tests/            unit tests, checks of the reference tables, and data checks that run once
                  data/processed exists
```

Every path comes from `dfwload.config`. To point the package at another copy of the project,
set the environment variable `DFWLOAD_ROOT`.

### data/processed/dataset_hourly.parquet

The table a model starts from: one row per hour, with nothing filled, smoothed or dropped. As
built on 4 December 2026 it has 130,031 hours, from 1 January 2012 00:00 to 31 October 2026 23:00
Central time.

| column | type | meaning |
|---|---|---|
| `ts_utc` | datetime, UTC | start of the hour; unique and in order |
| `ts_local` | datetime, America/Chicago | the same instant in Central time |
| `load_mw` | float | North Central load for the hour, MW: the target (empty in 1 hour) |
| `quality` | string | `ok` or a warning code, see "Data quality" |
| `temp_c_dallas`, `temp_c_tarrant`, `temp_c_collin`, `temp_c_denton` | float | ERA5 temperature at 2 m at each county's centre of population, deg C |
| `temp_c`, `dew_point_c`, `rel_humidity_pct`, `apparent_temp_c`, `precip_mm`, `cloud_cover_pct`, `shortwave_wm2`, `wind_speed_ms`, `pressure_hpa` | float | the four counties averaged, each weighted by its share of the four-county population in that local calendar year |

The units are in the names: deg C, percent, mm, W/m2, m/s, hPa. Precipitation and shortwave
radiation are the total and the mean over the hour; the other weather values are the state at
its start. Wind direction is not averaged (a mean of 350 and 10 degrees would point south); it
is in `weather_hourly.parquet`. Weather columns stay empty for hours ERA5 does not reach yet
(none at present).

### data/processed/load_hourly.parquet

ERCOT's archive as one hourly table: 130,031 rows, the same hours as the dataset.

| column | type | meaning |
|---|---|---|
| `ts_utc`, `ts_local` | datetime | as in the dataset |
| `coast`, `east`, `far_west`, `north`, `north_central`, `south`, `south_central`, `west` | float | the eight ERCOT weather zones, MW |
| `ercot` | float | the ERCOT total, MW |
| `quality` | string | quality code of the `north_central` value |
| `quality_note` | string | the evidence behind the code (empty for `ok`) |

The zones add up to the total, to within rounding, in every hour except on 17 and 18 May 2021, a
defect of the archive file that is flagged `suspect`.

### data/processed/weather_hourly.parquet

One row per hour and county. As built on 4 December 2026: 522,816 rows, from 1 January 2012 00:00 to
28 November 2026 23:00 UTC.

| column | type | meaning |
|---|---|---|
| `ts_utc` | datetime, UTC | the stamp exactly as Open-Meteo gives it |
| `county` | string | dallas, tarrant, collin or denton |
| `temp_c`, `dew_point_c`, `rel_humidity_pct`, `apparent_temp_c`, `precip_mm`, `cloud_cover_pct`, `shortwave_wm2`, `wind_speed_ms`, `wind_dir_deg`, `pressure_hpa` | float | ERA5 at the county's centre of population |

Open-Meteo stamps precipitation and radiation at the end of the hour they describe; the dataset
moves them to the start of that hour.

### data/processed/population_annual.parquet

64 rows, four counties from 2010 to 2025. Hours in years after the newest estimate use the
newest one.

| column | type | meaning |
|---|---|---|
| `county` | string | dallas, tarrant, collin or denton |
| `fips` | string | five-digit state and county code |
| `year` | integer | 2010 to 2025 |
| `population` | integer | the Census Bureau's estimate for the year |
| `source` | string | the Census file it comes from: the 2010-2020 intercensal estimates (2010 to 2019) or the Vintage 2025 estimates (2020 to 2025) |

### reference/load_quality_flags.csv

30 windows as shipped. The build applies the rows in file order, a later row overriding an earlier
one, so editing this file and running `uv run dfwload build` changes the `quality` column. As
shipped, though, the rows are in time order and none covers part of another, and the test
`test_the_flags_file_in_the_repository_reads_cleanly` keeps them so: put a new row where its start
belongs, not at the end of the file, and the test names the line of a row that is out of place. The
`sources_disagree` rows are made by `uv run dfwload compare --write` (see "Extending the comparison
with EIA's data"), which keeps every other row exactly as it is and where it is in the file, and
puts each `sources_disagree` row before the first other row that starts later.

| column | meaning |
|---|---|
| `start_local` | first hour inside the window, local wall clock, on the hour, like `2021-02-15 01:00` |
| `end_local` | first hour after the window (end excluded) |
| `quality` | `load_shed`, `suspect` or `sources_disagree` |
| `note` | the evidence |
| `source` | where the evidence comes from |

The build refuses a window with a missing time, a time that does not look like `2021-02-15 01:00`, a
time that is not on the hour, or an end that does not come after its start. It also refuses a row
with more fields than the header (a note with a comma in it needs double quotes around it) and a
double quote out of place: a note that starts with a double quote must end with one, followed by a
comma or the end of the line, and a double quote inside it is written twice (`""`). Each of these
messages names the line of the file on which the row starts, counted as a text editor counts them (a
blank line counts, and so does each line of a note that runs over several). A quality code other
than the three above is refused too, without a line, and so are a header that lacks `start_local`,
`end_local`, `quality` or `note` (checked before any row) and a file that cannot be read at all (an
empty file, or one not saved as UTF-8). The build lists, without refusing them, windows that cover
no hour of the data: one after the end of the data, or one on the hour the clock skips in March.

### reference/archive_vs_operational_daily.csv

As shipped, one row per day from 27 May 2019 to 31 October 2026: 2,715 rows.

| column | meaning |
|---|---|
| `day` | local calendar day |
| `paired_hours` | hours of the day in which both series give a value above 0 |
| `ratio` | daily mean of operational / archive; empty below 20 paired hours |
| `eligible` | 1 if the day is usable for the rule, 0 if not |
| `usual` | the usual level of the ratio at the time |
| `deviation` | ratio / usual - 1 |
| `flagged` | 1 if the day is in a `sources_disagree` window |

`usual` and `deviation` are worked out from the `ratio` column as written, with 6 decimals, so the
table can be checked on its own. The operational values behind `paired_hours` and `ratio` come from
EIA's half-year files `EIA930_SUBREGION_2019_Jan_Jun.csv` to `EIA930_SUBREGION_2026_Jul_Dec.csv`,
downloaded on 4 December 2026 between 05:08 and 05:10 UTC. `uv run dfwload download --only eia`
fetches EIA's current copies, and `uv run dfwload compare` works the whole table out again from
them and the archive (see "Extending the comparison with EIA's data"). Once they are in
`data/raw/eia`, the test `test_the_ratio_column_is_what_the_files_in_data_raw_give` checks the
`paired_hours` and `ratio` columns on its own, against them and the archive in the load file that
the build made. If those no longer give the two columns (EIA or ERCOT have revised their data
since, or a file has changed on disk), it reports an expected failure (xfail), and `compare` lists
the days and says what changed. If `compare` says `up to date` all the same, the load file may be
older than the archive in `data/raw`: run `uv run dfwload build`.

Adding or moving a `suspect` or `load_shed` window inside the period of the table changes which days
the rule may use, and the test `test_the_daily_table_is_what_the_rule_makes_of_its_ratio_column`
then fails and names the days. `uv run dfwload compare --from-table` shows what the change does to
the table and to the `sources_disagree` windows. It starts from the table's own `paired_hours` and
`ratio` columns, so it needs nothing in `data/raw`. `uv run dfwload compare --from-table --write`
writes both files, and `uv run dfwload build` then carries them into the load file.

Two kinds of pinned figures can then move. A window in 2012-2025 changes the hour counts in
`test_hours_per_quality_code_in_the_finished_years` by its own hours, whether or not it moves a
flagged day; the report does not say so, and the test fails after the build. A change that makes a
day up to 1 September 2026 flagged, or no longer flagged, moves more, and the report then says so
and names the days: the 69 days in 23 windows up to 1 September 2026
(`test_the_flagged_days_and_windows_up_to_1_september_2026`), the hours that
`test_flagged_periods_carry_their_quality_code` pins in some windows, and the `sources_disagree`
hours among those hour counts. Take the new figures from the failure messages; the hour counts
cover 2012-2025 only, unlike the counts the build prints.

### reference/events.csv

40 rows about things that could move North Central load or matter for reading it, from 2012 on.
Most of them describe the whole ERCOT system and say nothing about how much they moved this
zone.

The table is a selection. The `weather_extreme` rows are Winter Storms Elliott and Fern, each with
an ERCOT post-event report (Fern's window is its Weather Watch). Winter Storm Uri has no such row:
it is in the table through its appeal, record and `grid_emergency` rows. ERCOT's other Weather
Watches, such as those issued in January 2024 and in January and February 2025, are not listed, and
the cold itself is in the weather data. The `record` rows are a selection too: ERCOT also set
all-time records in 2015, 2016, 2018, 2019 and 2022, and new winter highs on several days that have
no `record` row, among them 17 January 2018 and 15 January 2024 (ERCOT's figure for 15 January 2024
is in the note of that day's `conservation_appeal` row). Read yearly peaks from the data. Appeals
before 2021 are not complete: those of 6 January 2014 and 13 August 2019 appear only in the notes of
`grid_emergency` rows, and the alerts of 6-7 February and 3-4 March 2014 are not listed.

| column | meaning |
|---|---|
| `start_local`, `end_local` | the window, same convention as the flags |
| `event` | short name |
| `kind` | `weather_extreme`, `grid_emergency`, `conservation_appeal`, `storm_outage`, `behaviour`, `astronomical`, `record` or `market_change` |
| `note` | what happened, in a few factual sentences |
| `source` | link(s) to the source; several are separated by "; " |

### docs/reports

Made by `uv run dfwload report`, apart from the words of the two reports.

| file | what it holds |
|---|---|
| `final-report.md`, `final-report.pdf` | the final report |
| `summary-report.md`, `summary-report.pdf` | its two-page summary |
| `zone-scores.csv` | the scores: one row per zone (and the total, `ercot`) and period (`year`, then each month) |
| `zone-load-by-year.csv` | the mean load of every zone in every calendar year, MW, with the hours it covers |
| `figures/` | the graphs of both reports |
| `made.json` | what each PDF was printed from, so that a test can tell when one is out of date |

The columns of `zone-scores.csv`: `hours` scored; `mean_mw`, `peak_mw` and `peak_local`, the mean
load, the highest hour and its local start; `mae_yesterday_mw`, `mape_yesterday_pct`,
`mae_last_week_mw` and `mape_last_week_pct`, the errors of `SeasonalNaive(24)` and
`SeasonalNaive(168)` at a 14:00 origin; and `gap_pct`, the mean gap between ERCOT's two hourly
series in percent of the archive, over the `gap_hours` in which both have a value.

## Time

- `ts_utc` is the START of the hour. ERCOT labels its hours by their END in Central prevailing
  time ("hour ending 01:00" is 00:00 to 01:00), with 23 rows on the spring clock-change day and
  25 on the autumn one. The build places each row by its position in the file and only checks
  the labels.
- Sort, join and slice on `ts_utc`. Use `ts_local` for calendar features: the local clock skips
  an hour in March and shows 01:00 twice in November.
- Windows in the reference files are local wall-clock times. On the autumn day both 01:00 hours
  are inside a window or outside it together.

## Data quality

Every hour carries a code in `quality`. Hours over the whole dataset, as built on 4 December 2026:

| code | hours | meaning |
|---|---|---|
| `ok` | 127,117 | no known problem |
| `missing` | 1 | the cell is empty in ERCOT's archive (6 November 2016, 23:00) |
| `load_shed` | 106 | Winter Storm Uri, 15 to 19 February 2021: ERCOT's rotating outages (orders from 01:21 on 15 February to 00:42 on 18 February), then the outages that remained until ERCOT returned to normal operations at 10:35 on 19 February. The value is the load served, not the demand |
| `suspect` | 1,151 | the archive value is known or very likely to be wrong; the note of each window gives the evidence |
| `sources_disagree` | 1,656 | ERCOT's two official series for the zone differ markedly, and it is not known which is right |

`config.QUALITY_FLAGGED` lists the last three.

Not every fault of the archive has a `suspect` window. Some faults of the archive alone are left
`ok`: days on which its North Central share of the ERCOT total steps at midnight by 0.8 to 1.6
percentage points more (or less) than the operational series' share. `src/dfwload/config.py` gives
examples, not a complete list: 4 March 2020, 28 April 2021, 7 January 2022, 20 January 2022 to about
10:00 on 22 January, 9, 16 and 17 January 2023 (on 16 January the operational share steps too), 1
and 17 February 2023, 6 January 2025 and 15 October 2026. They are worth 1.7 to 2.9 percent by the
daily deviation of the rule below, and up to about 6 percent against the operational series in
single hours. A window can mark a smaller fault: the one hour of 22 January 2025 is 4.1 percent
above the operational series, on a day that deviates by 0.68 percent.

### The rule behind `sources_disagree`

ERCOT publishes two hourly series for this zone: the settled archive used here, and an
operational series that EIA republishes as EIA-930 sub-region NCEN. They never agree exactly.
For each day the operational value is divided by the archive value hour by hour, in the hours
where both give a value above 0, and the ratios are averaged over the day (on days with at least
20 such hours). A day's usual level is
the median daily ratio of the 121 calendar days centred on it, computed separately on either
side of the step of December 2025 (see "Things that bite"). A run of consecutive usable days
that all sit 2 percent or more off their usual level, with at least one day at 3 percent or
more anywhere in it, becomes a window of whole days: the days at 2 percent or more joined to a
3 percent day without a break, before it or after it, belong to its window. Days with a
`suspect` or `load_shed` hour are not used for any usual level and are never flagged; the daily
table still shows their usual level and deviation, with `eligible` 0. Three days in four stay
within 1 percent of their usual level. The full rule, and why 121 days, is written out in
`src/dfwload/config.py`. `uv run dfwload compare` applies it in exact arithmetic and writes the
daily table and the windows; `tests/test_data_integrity.py` applies it to the daily table again,
on its own.

Limits of the rule:

- As shipped, it covers 27 May 2019 to 31 October 2026. Hours after the last day of the daily
  table carry no `sources_disagree` code until `uv run dfwload download --only eia` and
  `uv run dfwload compare --write` extend it and the build is run again (see "Extending the
  comparison with EIA's data").
  The last 60 days of the table are provisional: their usual level draws on days that have not
  arrived yet, so their deviations, and any window among them, can change when the table is
  extended.
- The cut is a convention through a continuous spread. 139 usable days sit 2 percent or more off
  their usual level: 69 are flagged and 70 are not, 24 of those at 2.5 percent or more (the
  largest, -2.90 percent, on 4 March 2020 and on 6 January 2025, two of the archive faults left
  `ok` above).
- On a flagged day nobody knows which series is right.

### Using the codes

- Score with and without the flagged hours and report both:
  `score(results, exclude_quality=config.QUALITY_FLAGGED)`. `skill` takes the same argument;
  give it the same codes, so that it describes the same hours (as long as the baseline has a
  forecast for each of them and your quantile columns, if any, have no gaps).
- `load_shed` and `suspect` hours do not describe ordinary demand. Leave them out of the
  training targets, or give them little weight. They can still reach a model as inputs, through
  a lag for example, so check what your features do with them.
- Leaving out `sources_disagree` is your call. On those days the target itself is in doubt by
  several percent, and nobody knows in which direction. Keeping them charges a model for what
  may be a measurement problem; leaving them out also removes some hard days: 16 of the 23
  windows fall in December to February, among them Winter Storm Elliott (December 2022) and the
  cold of mid-January 2024. Decide, and say which you did.

### Using the event table

Use it to explain large errors, to choose periods to leave out of an evaluation, or as model inputs.
As inputs, mind when each event was known: the appeals in the table were announced the day before or
on the day itself; Energy Emergency Alerts and rotating outages were declared as they happened;
storm outages and records are known only afterwards.

Not in the table: 4CP response. In June to September some large customers cut their load in the
15-minute intervals they expect to be the month's system peak, because those four intervals set
their share of transmission costs. ERCOT's COVID-19 analysis (the source of the COVID row) says that
loads on 8 and 9 June 2020 were likely reduced by it, and notes 4CP impacts in three weeks of August
2020; past 4CP intervals are in ERCOT's 4CP calculations at
https://www.ercot.com/mktinfo/data_agg/4cp. No source used here gives its size for North Central.

## Things that bite

- **The level rises.** The yearly mean was 12,568 MW in 2012 and 15,307 MW in 2025, and January
  to October 2026 averaged 16,865 MW, 7.7 percent above the same months of 2025 (15,667 MW).
  The rest of the ERCOT system grew faster still: the zone's share of ERCOT's energy fell from
  34.0 percent in 2012 to 27.5 percent in 2025. A model that is told nothing about growth
  forecasts too low.
- **February 2021.** ERCOT's rotating outages from 15 to 18 February and the outages left after them
  until 19 February (`load_shed`), then archive values that disagree with the operational series by
  several percent until early April (`suspect`).
- **Other flagged windows.** Single hours on 15 May 2018 (12:00) and 22 January 2025 (07:00), 17
  and 18 May 2021 (the zones do not add up), 7 February 2023 to 09:00 on 8 February, and the 23
  `sources_disagree` windows. The notes in `reference/load_quality_flags.csv` give the evidence
  for each.
- **"Native Load" has no published definition.** ERCOT's glossary has no entry for it. That the
  values are hourly averages in MW is inferred from how they behave.
- **Two official series, and a step.** The archive is ERCOT's settled data; the operational
  series is what ERCOT's control systems recorded at the time. Their daily ratio drifts (yearly
  medians range from 0.987 in 2019 to 1.014 in 2025) and stepped down in early December 2025: the
  median was 1.0145 over the 365 days up to 2 December and 0.998 from 5 December to 31 October
  2026, and the operational series has no values for 3 and 4 December. One explanation is that
  battery charging was counted in the operational series until then and apparently not in the
  archive, but that is an inference from EIA's notes on the system total, not something
  documented for this zone. ERCOT's RTC+B market change went live on 5 December 2025 (it is in
  the event table); whether it has anything to do with the step is not documented. Do not
  splice one series onto the other. The rule knows only this step: its two sides are dates in
  `src/dfwload/config.py` (`DISAGREE_LAST_DAY_BEFORE_STEP`, `DISAGREE_FIRST_DAY_AFTER_STEP`),
  and `tests/test_data_integrity.py` restates them. When `uv run dfwload compare` takes the
  comparison further, its report sets the median ratio of the new days against the usual level
  at the old end of the table, where a new step would show first. A new step would need new
  dates in both places; until then, days on either side of it can read as far off their usual
  level and be flagged.
- **The archive arrives late.** ERCOT adds to the current year's file in batches, not daily:
  the file posted on 6 November 2026 ran to 31 October, the one posted on 18 August to the end
  of July. Expect the newest hour to be one to seven weeks old. The January to July 2026 values
  were the same in both of those postings.
- **Why 2012.** ERCOT's files go back to 2002, but before 2012 the split of the system total
  between the weather zones steps at midnight on many days, so the North Central values of those
  years are not clean hourly measurements. From 2012 such steps are about 20 times rarer, but
  not absent. Counted as the change of North Central's share of the total at 00:00 minus the
  mean of its changes at 23:00 and 01:00, steps of 0.75 percentage points or more number 67 to
  107 a year in 2002-2010, 31 in 2011 and 0 to 11 a year from 2012. Before 27 May 2019 there is
  no second series to confirm or flag them; the 29 from 2012 up to then all fall on days
  labelled `ok`. The downloader fetches no year before `config.FIRST_YEAR`, and the build
  ignores any ERCOT folder of an earlier year and says so.
- **The weather is reanalysis.** ERA5 is a model's reconstruction of past weather on a grid of
  about 25 km. It reaches about five days behind real time (on 4 December 2026 it ended on 28
  November), and its latest months are preliminary. In a backtest, ERA5 for the day being
  forecast is perfect foresight: a real day-ahead forecast only has weather forecasts, and does
  worse. Without an account or key, archived real forecasts are available from Open-Meteo's
  "previous runs" (from early 2024, according to its documentation) or as station MOS guidance;
  this project uses neither.

## The backtest harness

`dfwload.backtest` replays the past without letting the future in:

- `operating_day_folds(first_day, last_day, *, lead_hours=0, tz="America/Chicago")` makes one
  fold per local calendar day of the time zone `tz`. The test window is that day, midnight to
  midnight (23 or 25 hours on the clock-change days). The forecast origin is the midnight minus
  `lead_hours`: 10 gives 14:00 the day before, like a day-ahead forecast. Hours between the origin
  and the start of the day are neither shown to the model nor scored.
- `backtest(data, model, folds, *, target="load_mw", time_col="ts_utc", known_future=(),
  refit_every=1, train_hours=None)` forecasts the column `target`, with the hours read from
  `time_col`. It calls `model.fit(history)` on the first fold and on every `refit_every`-th one
  after it, and `model.predict(history, future)` on every fold. `history` holds every column of
  the hours before the origin (or only the last `train_hours` of them). `future` holds the
  `time_col` column (`ts_utc` by default), `ts_local` if the data has it, and the columns named in
  `known_future`, never the target. Listing a weather column there (the actual weather, from ERA5
  reanalysis) assumes a perfect weather forecast. With `refit_every` above 1, `predict()` must
  forecast from the end of the `history` it is given.
- The result has one row per forecast hour: `fold`, `origin`, `ts_utc`, `ts_local`, `step` (1 +
  whole hours from the start of the test window), `horizon_h` (hours from the origin to the end
  of the forecast hour), `y`, `yhat`, any quantile columns (`q0.05`, ...) and `quality`.
- `dfwload.metrics.score(results, *, by=None, exclude_quality=())` gives `n`, `n_missing_forecast`,
  `mae`, `rmse`, `mape_pct` and `bias`; with quantile columns also `pinball_<q>`, `coverage_<level>`
  and `width_<level>`. `by` takes a result column, `"year"`, `"month"`, `"hour"`, `"day_of_week"`
  (Monday is 0), or a list of these.
  `skill(results, baseline_results, metric="mae", *, exclude_quality=())` is 1 - error / error of
  the baseline, with `metric` `"mae"`, `"rmse"` or `"mape"`, on the hours both have. With the same
  `exclude_quality`, `score` and `skill` describe the same hours as long as the baseline has a
  forecast for each of them and the model's quantile columns, if any, have no gaps.
- A model is any object with `fit(history)` returning itself and `predict(history, future)`
  returning one value per row of `future` (or a DataFrame with `yhat` and quantile columns).
  Build features such as lags inside the model, from `history`; the module docstring of
  `dfwload.backtest` explains why.

Arguments after `*` are given by name.

An example that scores both baselines on January 2026, day-ahead:

```python
import pandas as pd

from dfwload import config
from dfwload.backtest import backtest, operating_day_folds
from dfwload.baselines import SeasonalNaive
from dfwload.metrics import score, skill

data = pd.read_parquet(config.DATASET_PARQUET)
folds = operating_day_folds("2026-01-01", "2026-01-31", lead_hours=10)
yesterday = backtest(data, SeasonalNaive(season_hours=24), folds)
last_week = backtest(data, SeasonalNaive(season_hours=168), folds)
print(score(yesterday, exclude_quality=config.QUALITY_FLAGGED))
print(skill(yesterday, last_week, exclude_quality=config.QUALITY_FLAGGED))
```

Run it in a notebook cell, or save it as a script and run it with `uv run python <script>`. It
prints a one-row table for 744 hours with `mape_pct` about 10.4, then a skill of about 0.27:
"yesterday" misses by about a quarter less than "last week". January 2026 has no flagged hour,
so here leaving them out changes nothing.

## Yardsticks

Numbers to compare a model with, measured with the harness unless stated otherwise:

| forecast | origin | test period | MAE | MAPE |
|---|---|---|---|---|
| `SeasonalNaive(24)` | 14:00 the day before (`lead_hours=10`) | 1 Nov 2025 to 31 Oct 2026 | 1,276 MW | 8.03 % (8.09 % without flagged hours) |
| `SeasonalNaive(168)` | 14:00 the day before | 1 Nov 2025 to 31 Oct 2026 | 1,909 MW | 12.22 % (12.19 % without flagged hours) |
| `SeasonalNaive(24)`, same hour yesterday | midnight (`lead_hours=0`) | Jan to Oct 2026 | 1,059 MW | 6.57 % |
| `SeasonalNaive(24)`, same hour yesterday | midnight | each calendar year 2022 to 2025 | | 7.1 to 8.4 % |
| ERCOT's own North Central forecast | not stated (see below) | each month of Jan to Nov 2025 and Jan to Feb 2026 | | 2.8 to 5.3 % per month, 3.9 % mean over Jan to Nov 2025 |

At a 14:00 origin, "24 hours earlier" is not yet known for the afternoon and evening hours, so
`SeasonalNaive(24)` falls back to two days earlier for them. A midnight origin is easier, and
less honest: the model sees ten hours that a real day-ahead forecaster has not.

The ERCOT row is computed from ERCOT's monthly Mid-Term Load Forecast Metrics workbooks
(https://www.ercot.com/gridinfo/load/forecast), which hold its hourly forecast ("Selected") and the
actual load for each weather zone. The page labels those for January to November 2025 as "Metrics"
for each month, but lists the January and February 2026 ones (`MidTerm_Load_Metrics_Jan26.xlsx`,
`MidTerm_Load_Metrics_Feb26.xlsx`) as "DayAhead Backcast Report"; go by the file name. There is no
metrics workbook for December 2025: the page lists only a Day-Ahead Backcast Report for that month,
a monthly summary. It is not like for like. The workbooks do not say when "Selected" was issued; it
is taken to be day-ahead because ERCOT's system-wide figures in the same files match its published
day-ahead error. Their actuals are the operational series, not the archive (in four months scored
against the archive as well, the MAPE moved by about 0.2 points, either way). And ERCOT forecast
with real weather forecasts, while a backtest on ERA5 weather has perfect foresight.

The same two baselines, scored the same way in all eight weather zones, are in
`docs/reports/zone-scores.csv`; the final report and the results map show them. "Yesterday" misses
by 3.3 % in Far West to 8.2 % in East. Read them beside the gap between ERCOT's two series: it is
0.9 % in North Central, but 8.2 % in West and 14.9 % in North, more than the baselines miss by
there. The quality codes describe North Central alone, so no hour is left out of these scores.

The noise floor: ERCOT's two official series for this zone differ by 0.8 to 1.8 percent MAPE in
ordinary periods, and by 3 to 11 percent in multi-day windows around extreme events. The target
is uncertain by that much, so a difference of less than about half a percentage point of MAPE
between two models means little.

## Sources, licences and attribution

Copyright (c) 2026 Esad Kopru. The code and the tests are under the MIT licence (`LICENSE`): every
copy keeps its text and the copyright line. The documents, the graphs, the two maps and the
project's own text in `reference/` (the notes, and the event table, which names its sources) are
licensed CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/): whoever copies or adapts them
must name Esad Kopru, link to the project and to the licence, and say what was changed. The
reference to use:

> Kopru, Esad (2026). *Hourly electricity load around Dallas-Fort Worth*.
> https://github.com/efkopru/time-series. Licensed CC BY 4.0.

[CREDITS.md](CREDITS.md) lists what is under which licence, with a reference for the report, for
each map and for a single graph.

Neither licence covers the data. The files the downloader fetches, the tables made from them,
and the figures in `reference/` taken from ERCOT's archive and EIA's files keep their sources'
terms, set out below; so does the data that the maps in `docs/` draw, whose sources each map lists.
Open-Meteo's free API, which the downloader uses, is for non-commercial use only, whatever this
code's licence. This project is not affiliated with or endorsed by ERCOT or any other data
provider; their names are used only to say where the data comes from.

**ERCOT.** The load data is ERCOT's hourly load archive
(https://www.ercot.com/gridinfo/load/load_hist). The Terms of Use are at
https://www.ercot.com/help/terms; read on 4 December 2026, they were marked "Last updated:
07/20/2023". In short:

- Accessing the site counts as agreeing to the terms; if you do not agree, do not access it. In the
  terms, the site includes the documents, reports and data posted on it. ERCOT may change the terms
  at any time without notice, and a change takes effect when it is posted. You are responsible for
  reviewing them each time you use the site, and continuing to use it counts as agreeing to all of
  them.
- The site and all its information are provided as is, without any warranty, including of accuracy
  or completeness. Linked sites that ERCOT does not maintain are used at your own risk.
- By using the site you waive and release any claims against ERCOT for losses or harm relating to
  that use. You also agree to indemnify ERCOT for any claims, damages or losses arising from or
  relating to that use, whether they were caused by you or by ERCOT.
- Use that degrades the performance of the site or of ERCOT's systems is prohibited, and ERCOT may
  monitor use of the site and block access. You may not use the site for anything unlawful or
  against the terms, and ERCOT may end your access at any time without notice.
- Public content may be reused unmodified, with its copyright and other notices kept, the terms
  included. Raw data may be used and redistributed in compilations, charts and analyses without
  those notices.
- ERCOT's e-mail lists may not be used for marketing.
- Texas law governs the terms, and you irrevocably agree that any suit or other proceeding arising
  from or relating to them is heard only by the U.S. District Court for the Western District of
  Texas or a Texas state court in Travis County.
- ERCOT's logo, the name "ERCOT" and "The Texas Connection" are its trademarks and may not be used
  without ERCOT's prior written permission.

This is a summary for orientation, not legal advice: only the terms themselves count, so read them
yourself before running the downloader. Each row of the event table and of the flags file names its
own source: ERCOT's reports, workbooks, news releases and peak-demand records pages, Oncor's storm
articles, NASA's eclipse page, ERCOT's archive files or the comparison with EIA's data.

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

## Known limits

- **Access from outside the United States.** ERCOT's page on the known limits of its public API
  (https://developer.ercot.com/applications/pubapi/known-limits/, dated 30 November 2026) says: "For
  security reasons, certain regions may be blocked from accessing `*.ercot.com` sites. Currently,
  regions outside the United States of America are restricted." That covers www.ercot.com, where the
  downloader gets its files. The downloader has not been tried from outside the US. If ERCOT sends a
  web page instead of a file, the downloader stops and says so.
- **Only sources without an account or key.** ERCOT's public API, for example, needs an account
  and a subscription key, so it is not used.
- **No forecasting models, on purpose.** The harness, the metrics and the two baselines are the
  measuring instrument; `statsmodels`, `scikit-learn`, `lightgbm` and `holidays` are installed for
  the exercises in the notebook.
- **No real weather forecasts.** Every backtest that uses weather for the day being forecast has
  perfect foresight (see "Things that bite").
