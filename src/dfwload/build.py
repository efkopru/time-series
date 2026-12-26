# Copyright (c) 2026 Esad Kopru
# SPDX-License-Identifier: MIT
"""Turn the raw downloads into the four processed parquet files.

    data/raw/ercot/<year>/...      ->  load_hourly.parquet
    data/raw/openmeteo/<year>/...  ->  weather_hourly.parquet
    data/raw/census/...            ->  population_annual.parquet
    all three                      ->  dataset_hourly.parquet

The first three are the sources, checked and tidied but not combined. The fourth
is the table a model starts from: one row per hour with the target (North
Central load), a data-quality flag and the weather of that same hour. It holds
no calendar features and no lags, because those are modelling decisions.

Nothing here fills, smooths or drops an hour. An hour whose value is missing,
doubtful or disputed between ERCOT's own two series stays in the table and is
marked in the `quality` column (config lists the codes), so that what to do
about it is decided in the open by whoever fits a model.

How it is run: `uv run dfwload build` (cli.py calls build_all below). It
contacts no site; `uv run dfwload download` must have filled data/raw first.
`uv run dfwload compare` uses parts of this module as well: build_load, to read
the archive exactly as the build reads it; read_quality_flags, to read the
windows of the flags file and to check a new flags file before it takes its
place; _replace_all, to put its two reference files in place; and
_cannot_be_read and _left_behind, for some of its messages.

What is read (every path comes from config):

    data/raw/ercot/<year>/         the one archive file of each year, from
                                   config.FIRST_YEAR to the newest on disk
    data/raw/openmeteo/<year>/     the one weather file of each year on disk
                                   (era5.json)
    data/raw/census/county_2010s/  the intercensal file: estimates for 2010 to 2019
    data/raw/census/county_2020s/  the vintage file: estimates from 2020 on
    reference/load_quality_flags.csv
                                   the windows behind the codes load_shed, suspect
                                   and sources_disagree
    reference/archive_vs_operational_daily.csv
                                   only the day on its last line is used, for
                                   one line of the log

data/raw/manifest.json is not read: a raw file that has changed on disk since
it was fetched, and can still be read, is built as it is. data/raw/eia is not
read either.

What is written, to data/processed. Times are stored to the microsecond. No
value is rounded: loads and weather are 64-bit floats as read from the raw
files, the averages of the dataset are worked out in 64-bit floats, and years
and populations are whole numbers.

load_hourly.parquet: one row per hour of the archive, in time order.

    ts_utc         the start of the hour, UTC. ERCOT labels an hour by its END,
                   in Central time; ercot.py places each row by its position in
                   the file and only checks the label, so the clock-change days
                   (23 and 25 rows) need no guessing
    ts_local       the same instant in config.LOCAL_TZ (America/Chicago: US
                   Central time, with daylight saving time)
    coast, east, far_west, north, north_central, south, south_central, west
                   the eight ERCOT weather zones (config.ZONES), MW
    ercot          the ERCOT total, MW
    quality        the code of the north_central value: ok, missing, load_shed,
                   suspect or sources_disagree (config, "data quality")
    quality_note   the evidence behind the code: the note of its window in the
                   flags file, one fixed sentence for missing, "" for ok

weather_hourly.parquet: one row per hour and county, sorted by ts_utc, then by
county. It ends with the last hour for which ERA5 has published a value.

    ts_utc         the stamp exactly as Open-Meteo gives it, UTC
    county         dallas, tarrant, collin or denton (config.COUNTY_KEYS)
    temp_c, dew_point_c, apparent_temp_c
                   degrees Celsius, the state at ts_utc
    rel_humidity_pct, cloud_cover_pct
                   percent, the state at ts_utc
    wind_speed_ms, wind_dir_deg
                   m/s and degrees, the state at ts_utc
    pressure_hpa   hPa, the state at ts_utc
    precip_mm      mm, the total of the hour that ENDS at ts_utc
    shortwave_wm2  W/m2, the mean of the hour that ENDS at ts_utc

config.WEATHER_VARIABLES gives Open-Meteo's own name of each column, which says
the height where there is one (2 m, 10 m, the surface).

population_annual.parquet: one row per county and year, sorted by county, then
by year.

    county         as in the weather table
    fips           the five-digit state and county code, as text
    year           from 2010 to the newest year of the vintage file
    population     the Census Bureau's estimate of the residents on 1 July
    source         the name of the Census file that the row comes from

dataset_hourly.parquet: one row per hour of the load table, the same hours in
the same order.

    ts_utc, ts_local, quality
                   as in the load table
    load_mw        north_central of the load table, MW: the target
    temp_c_dallas, temp_c_tarrant, temp_c_collin, temp_c_denton
                   temp_c of each county, degrees Celsius
    temp_c, dew_point_c, rel_humidity_pct, apparent_temp_c, precip_mm,
    cloud_cover_pct, shortwave_wm2, wind_speed_ms, pressure_hpa
                   MEAN_COLUMNS: the four counties averaged, each weighted by
                   its share of the four-county population in the local
                   calendar year of the hour; units as in the weather table

In the dataset every weather value describes the hour that STARTS at ts_utc:
precip_mm and shortwave_wm2 are moved back by one hour
(weather.align_to_hour_start), and the others are the state at its start.

The order of the steps, and why:

1. build_load joins the yearly files in year order, adds ts_local and applies
   the windows of the flags file. Only then does it check that the zones add
   up: that check needs the quality codes, to tell a gap that a suspect window
   explains from one that nobody has looked at.
2. build_weather and build_population, each from its own source.
3. build_dataset, from those three tables.
4. Only when all four tables stand is anything written: under temporary names
   first, then moved into place together (build_all, _replace_all).

Missing and flagged hours:

- An empty load cell stays empty (NaN). If it is North Central's, the hour gets
  the code missing.
- A flagged hour keeps the value of the archive. Only quality and quality_note
  say what is known against it.
- A load hour that ERA5 does not reach yet keeps empty weather columns. In the
  last hour that ERA5 has, precip_mm and shortwave_wm2 are empty too: their
  values for that hour are stamped at its end, which ERA5 has not published.
- What cannot be marked stops the build: a year of the archive that is not on
  disk or not complete (only the newest may stop early), weather that starts
  after the first load hour (build_dataset), an hour or a value missing from
  the weather before its end (weather.check_complete), a county without an
  estimate for every year (population.combine), and an hour in which the zones
  do not add up outside a suspect window (_check_zone_sums).

Repeating a build. Nothing here reads the clock or draws a random number; every
time is read or converted with a zone that the code names (UTC or
config.LOCAL_TZ), never with the computer's own; and the rows of every table
are in a fixed order. So the same raw files, the same flags file, the same
config and the same installed packages give the same four files, byte for
byte. Checked on 8 December 2026: the four tables, built again in memory and
written as build_all writes them, were byte for byte the files that a build had
left in data/processed on 4 December 2026 (both with pandas 3.1.2 and pyarrow
26.0.1, the versions in uv.lock). To check it again, take the hash of each file
before and after `uv run dfwload build`; in PowerShell,
`Get-FileHash data/processed/*.parquet` prints the four.

What does change the files:

- other raw files: a download adds the months that ERCOT and the days that ERA5
  have published since, and may bring a file that its source has revised
  (data/raw/manifest.json records when each file was fetched, and its hash);
- another flags file, edited by hand or written by `uv run dfwload compare
  --write`: it changes quality and quality_note;
- other values in config;
- another version of pandas or pyarrow: each parquet file names the versions
  that wrote it, so its bytes differ even where every value is the same.

Background: DETAILS.md, "What is where" (each table, with its row counts as
built on 4 December 2026), "Time", "Data quality" and "Interrupting a command"
(what a build that is stopped leaves behind). tests/test_build.py tests this
module on small hand-made inputs; tests/test_data_integrity.py checks the four
files themselves once they exist.
"""

from __future__ import annotations

import contextlib
import csv
import os
import re
import stat
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from dfwload import config, ercot, population, weather

# A compass direction cannot be averaged like a number: 350 and 10 degrees are
# both northerly, and their plain mean, 180, points south.
_NOT_AVERAGED = ("wind_dir_deg",)
# The nine weather columns of the dataset that are averaged over the four counties, in the
# order of config.WEATHER_VARIABLES.
MEAN_COLUMNS: tuple[str, ...] = tuple(c for c in weather.VALUE_COLUMNS if c not in _NOT_AVERAGED)

# The columns of reference/load_quality_flags.csv that the build needs. The file has a fifth,
# source (where the evidence comes from), which is for the reader: the build does not use it.
_FLAG_COLUMNS = ("start_local", "end_local", "quality", "note")
# The quality_note of an hour with the code missing.
_MISSING_NOTE = "The cell is empty in the ERCOT archive file."
# The end of the messages about a raw file that is not on disk. (build_dataset, on weather
# that starts after the first load hour, gives its own advice.)
_HOW_TO_DOWNLOAD = "run `uv run dfwload download` first"
# A pattern for Path.glob, not a regular expression: a name of exactly four digits.
_YEAR_FOLDER = "[0-9][0-9][0-9][0-9]"  # the folder of one year under data/raw/<source>


class BuildError(ValueError):
    """The files on disk cannot be turned into a consistent dataset.

    The command line prints the message after `error:` and exits with code 1, with no
    traceback (cli._EXPECTED_ERRORS). The readers that the build calls raise errors of
    their own in the same way: ercot.ArchiveError, weather.WeatherError and
    population.PopulationError.
    """


def build_all(log: Callable[[str], None] = print) -> None:
    """Rebuild all four processed files from the raw files on disk.

    Every table is built and checked before the first file is written, so a
    problem in one source does not leave a half-updated data/processed behind.
    The files are then written under temporary names and take their places only
    once all four are written, and then all four or none (see _replace_all). So
    an interrupted build (Ctrl+C, a full disk), or one that cannot replace a file
    (another program has it open, which Windows forbids, or it is marked
    read-only), leaves the files of the last complete build, not a mix of two
    builds.

    `log` is called with each line of the report (print by default): the lines
    of build_load, then where the weather and the population end, how many hours
    of the dataset have no weather yet, and for each file written its rows and
    its size. The module docstring describes the four tables and says what makes
    two builds give the same bytes.
    """
    load = build_load(log)
    weather_table = build_weather()
    people = build_population()
    dataset = build_dataset(load, weather_table, people)

    stamps, years = weather_table["ts_utc"], people["year"]
    # Counted on temp_c, which is empty in exactly the hours after the last one that ERA5
    # has (weather.check_complete allows no gap before it). That last hour lacks only
    # precip_mm and shortwave_wm2, and is not counted.
    no_weather = int(dataset["temp_c"].isna().sum())
    log(f"weather: {stamps.min():%Y-%m-%d %H:%M} to {stamps.max():%Y-%m-%d %H:%M} UTC")
    log(f"population: {years.min()} to {years.max()}; later years reuse {years.max()}")
    log(f"dataset: {len(dataset):,} hours, {no_weather:,} of them with no weather yet")
    tables = {
        config.LOAD_PARQUET: load,
        config.WEATHER_PARQUET: weather_table,
        config.POPULATION_PARQUET: people,
        config.DATASET_PARQUET: dataset,
    }
    # Not ending in .parquet, so that nothing takes a half-written file for a table.
    partial = {path: path.with_name(path.name + ".partial") for path in tables}
    try:
        for path, table in tables.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            # index=False: the row numbers are not stored, only the columns. Everything else
            # is left to pandas and to pyarrow, the one parquet library installed (they
            # compress with snappy). The file names the versions of both that wrote it, and
            # holds no date: see "Repeating a build" in the module docstring.
            table.to_parquet(partial[path], index=False)
        _replace_all(partial)
    finally:
        # After a build that went through, the temporary files have moved into place and
        # there is nothing to delete. After one that stopped, this takes away what it wrote.
        for path in partial.values():
            path.unlink(missing_ok=True)
    for path, table in tables.items():
        # The size in millions of bytes, as the file now is on disk.
        log(f"wrote {path.name} ({len(table):,} rows, {path.stat().st_size / 1e6:.1f} MB)")


def _replace_all(
    new_files: dict[Path, Path],
    *,
    what: str = "data/processed",
    command: str = "uv run dfwload build",
    error: type[Exception] = BuildError,
    job: str = "build",
    recover: str | None = None,
    leftovers: list[str] | None = None,
) -> None:
    """Move each new file (a value) onto its destination (its key): all of them, or none.

    On Windows a file that another program has open can be neither replaced nor moved.
    So each file already in place is first moved aside, to <name>.old, and only then do
    the new files move in. If a move fails, or the run is interrupted, the moves that
    took place are undone, last first, and the folder is as it was. The .old files are
    deleted once all the new files are in.

    A file marked read-only is not replaced: the run stops before the first move and
    says so. A <name>.old left behind by a run that crashed, even a read-only one, is
    overwritten by the move aside or deleted at the end. One that another program has
    open stops the move aside, and the message then names it beside the file.

    The messages are the build's unless the caller says otherwise: they name the folder
    (`what`), the command to run again (`command`) and what stopped (`job`), and are
    raised as `error`. `uv run dfwload compare --write` replaces the two reference files
    this way, with two more differences. Running it again cannot mend a folder whose
    moves could not be undone, because it reads the files it replaces: `recover` then
    takes the place of that advice. And it has work of its own left once the new files
    are in: given a list as `leftovers`, the .old files that cannot be deleted at the
    end go into it, each with the reason, and no error is raised for them, so that the
    caller can report them (see _left_behind) when it has finished.
    """
    read_only = [path.name for path in new_files if path.exists() and not os.access(path, os.W_OK)]
    if read_only:
        raise error(
            f"{', '.join(read_only)} {'is' if len(read_only) == 1 else 'are'} read-only; clear "
            f"the read-only setting and run `{command}` again. {what} is unchanged."
        )
    old = {path: path.with_name(path.name + ".old") for path in new_files}
    for copy in old.values():
        if copy.exists() and not os.access(copy, os.W_OK):
            # Windows neither replaces nor deletes a read-only file. Should this fail, the
            # move or the delete that needs it reports the problem.
            with contextlib.suppress(OSError):
                os.chmod(copy, stat.S_IREAD | stat.S_IWRITE)
    # Each move as (the file it is for, from, to): every file in place goes aside first.
    moves = [(path, path, old[path]) for path in new_files if path.exists()]
    moves += [(path, new, path) for path, new in new_files.items()]
    begun: list[tuple[Path, Path, Path]] = []
    try:
        for path, source, target in moves:
            # Noted before it is made, as Ctrl+C could come between the move and the note.
            begun.append((path, source, target))
            # os.replace overwrites a target that is already there. Here that is only ever a
            # .old file left by an earlier run: when the new files move in, every file that
            # was in place has gone aside.
            os.replace(source, target)
    except BaseException as exc:
        # BaseException, not Exception: Ctrl+C (KeyboardInterrupt) must undo the moves too.
        try:
            for _, source, target in reversed(begun):
                if not source.exists():  # the move took place
                    os.replace(target, source)
        except OSError as undo:
            advice = f"Run `{command}` again." if recover is None else recover
            raise error(
                f"the {job} stopped while replacing {path.name}, and the files moved before "
                f"it could not all be put back ({undo.strerror or undo}): {what} may mix this "
                f"{job} and the last one, and some files may be there only under a name ending "
                f"in .old. {advice}"
            ) from exc
        if not isinstance(exc, OSError):
            raise  # Ctrl+C: the command line says what to do next
        held = "have it open"
        _, _, target = begun[-1]  # of the move that failed; the undo has used the name since
        if target == old[path] and target.exists():
            # The file could not be moved aside, onto a <name>.old that this run did not
            # make: Windows refuses that move as well when it is the .old file that is open.
            held += f", or have {target.name} open, a copy that an earlier {job} left behind"
        raise error(
            f"{path.name} could not be replaced ({exc.strerror or exc}); another program may "
            f"{held}. Close it and run `{command}` again. {what} is unchanged."
        ) from exc
    left = []
    for copy in old.values():
        try:
            copy.unlink(missing_ok=True)
        except OSError as exc:
            left.append(f"{copy.name} ({exc.strerror or exc})")
    if leftovers is not None:
        leftovers.extend(left)
    elif left:
        raise error(_left_behind(left, job))


def _left_behind(left: list[str], job: str) -> str:
    """What to say when the new files are in but the .old files in `left` could not be deleted."""
    them = "it" if len(left) == 1 else "them"
    return (
        f"the new files are all in place, but what is left of the last {job} could not be "
        f"deleted: {', '.join(left)}. Nothing needs {them}: delete {them} by hand once no "
        f"program has {them} open."
    )


def build_load(log: Callable[[str], None] = print) -> pd.DataFrame:
    """Join the yearly ERCOT files into one hourly table and add the quality columns.

    Every file but the newest must be a complete year. Each one starts at the
    first hour of its year, so complete years in a row leave no gap between them.
    Folders of years before config.FIRST_YEAR are left alone: the dataset starts
    in that year, and the download never fetches anything earlier.

    The result is the load table that the module docstring describes: ts_utc
    (the start of each hour, UTC), ts_local, the eight zones and the total in
    MW, quality and quality_note, with the hours in time order. Besides
    data/raw/ercot it reads two tables of reference/: the flags file, for the
    quality columns, and the last line of the daily table, for one line of the
    report. `log` gets the lines of the report. `uv run dfwload compare` calls
    this function too, with a `log` that prints nothing, to get the archive as
    the build reads it.
    """
    earlier = sorted(
        folder.name
        for folder in config.RAW_ERCOT_DIR.glob(_YEAR_FOLDER)
        if int(folder.name) < config.FIRST_YEAR
    )
    if earlier:
        log(
            f"load: the ERCOT folders {', '.join(earlier)} are ignored, because "
            f"config.FIRST_YEAR is {config.FIRST_YEAR}"
        )
    files = _yearly_files(config.RAW_ERCOT_DIR, "ERCOT", first_year=config.FIRST_YEAR)
    if config.FIRST_YEAR not in files:
        raise BuildError(
            f"there is no ERCOT file for {config.FIRST_YEAR}, the first year of the dataset; "
            f"{_HOW_TO_DOWNLOAD}"
        )
    newest = max(files)
    years = range(config.FIRST_YEAR, newest + 1)
    # In year order, which is time order: each file starts at the first hour of its local
    # year, and every year but the newest must hold all of its hours (`complete`).
    load = pd.concat(
        [ercot.read_year(files[year], year, complete=year < newest) for year in years],
        ignore_index=True,
    )
    # The same instants on the Central clock, as the second column, next to ts_utc.
    load.insert(1, "ts_local", load["ts_utc"].dt.tz_convert(config.LOCAL_TZ))
    flags = read_quality_flags(config.QUALITY_FLAGS_CSV)
    load = apply_quality_flags(load, flags)

    local = load["ts_local"]
    # The two times are the starts of the first and of the last hour.
    log(
        f"load: {len(years)} yearly files, {len(load):,} hours, "
        f"{local.iloc[0]:%Y-%m-%d %H:%M} to {local.iloc[-1]:%Y-%m-%d %H:%M} Central time"
    )
    # Hours per quality code, the most frequent code first.
    counts = load["quality"].value_counts()
    log("load: quality " + ", ".join(f"{name} {count:,}" for name, count in counts.items()))
    # Not an error: a build of the early years leaves the later windows empty, and a
    # window on the hour skipped in spring is empty by nature. Anything else is a typo.
    # The index of `flags` holds the line of the file each window starts on.
    empty = [
        f"line {flag.Index}, {flag.start_local_as_written!r} to {flag.end_local_as_written!r}"
        for flag, inside in zip(flags.itertuples(), _hours_inside(load, flags), strict=True)
        if not inside.any()
    ]
    if empty:
        log(
            f"load: in {config.QUALITY_FLAGS_CSV.name} these windows cover no hour of the load "
            "data (expected for a window after the data or on the hour skipped in spring): "
            + "; ".join(empty)
        )
    after_comparison = _after_the_comparison(local)
    if after_comparison:
        log(after_comparison)
    # After the flags: the check goes by the quality column, which they have just set.
    _check_zone_sums(load, files, log)
    return load


def read_quality_flags(path: Path) -> pd.DataFrame:
    """The hand-kept list of periods in which the North Central value needs a warning.

    Each row is a window in local wall-clock time: start_local is the first hour
    inside it and end_local the first hour after it. Its quality code says what
    kind of warning: load was shed, the archive value is very likely wrong, or
    ERCOT's two series disagree and nothing shows which is right. The codes and
    their exact meaning are in config, next to QUALITY_FLAGGED.

    A window is made of whole hours, so both of its times must be on the hour: a
    start at 01:21 would leave out the hour in which the event began. A mistake
    is reported with the line of the file on which its row starts, which is where
    a person has to fix it. Lines are counted as a text editor counts them: a
    blank line counts, and so does each line of a note that runs over several.
    The windows come back with that line number as their index, and with their
    two times also as written in the file (start_local_as_written and
    end_local_as_written), so that a message can quote what a person can search for.

    In the result start_local and end_local are times without a time zone, the
    reading of a clock on the wall in Central time; every other column of the
    file is text as written. The rows keep the order of the file, which is the
    order in which apply_quality_flags applies them. The only quality codes a
    row may carry are those of config.QUALITY_FLAGGED: ok and missing are set by
    the build itself. `path` is config.QUALITY_FLAGS_CSV in the build;
    `uv run dfwload compare --write` also reads a new flags file with this
    function before it lets the file take its place.
    """
    records = _records(path)  # first: pandas would report some mistakes on another line
    try:
        # dtype=str and keep_default_na=False: every field stays the text that the file
        # holds. pandas would otherwise read a number where it sees one, and take an empty
        # field or a word such as NA for a missing value.
        flags = pd.read_csv(path, dtype=str, keep_default_na=False)
    except (OSError, ValueError) as exc:
        raise BuildError(f"{path.name}: cannot be read ({str(exc).strip()})") from exc
    missing = [column for column in _FLAG_COLUMNS if column not in flags.columns]
    if missing:
        raise BuildError(f"{path.name}: columns {missing} are missing")
    flags.index = _lines(path, records, flags)
    for column in ("start_local", "end_local"):
        flags[f"{column}_as_written"] = flags[column]
        # What does not parse becomes NaT here, and is reported below with its line. The
        # pattern is year-month-day, then the hour (0 to 23) and the minute, with no seconds
        # and no time zone; pandas also takes one digit for the month, the day, the hour or
        # the minute (2021-2-15 1:00), and any run of white space between the date and the
        # time. compare.py reads the file with the same pattern (_TIME_FORMAT).
        times = pd.to_datetime(flags[column], format="%Y-%m-%d %H:%M", errors="coerce")
        for line, text, time in zip(flags.index, flags[column], times, strict=True):
            if pd.isna(text) or not text.strip():
                raise BuildError(
                    f"{path.name}: line {line}: every window needs a start_local and an "
                    "end_local time"
                )
            if pd.isna(time):
                raise BuildError(
                    f"{path.name}: line {line}: times must look like 2021-02-15 01:00, not {text!r}"
                )
            if time.minute:
                raise BuildError(
                    f"{path.name}: line {line}: {text!r} is not on the hour, and a window "
                    "is made of whole hours"
                )
        flags[column] = times
    # Sorted, so that the message names the same codes in the same order on every run.
    unknown = sorted(set(flags["quality"]) - set(config.QUALITY_FLAGGED))
    if unknown:
        raise BuildError(
            f"{path.name}: quality {unknown} is not one of {list(config.QUALITY_FLAGGED)}"
        )
    for flag in flags.itertuples():
        if flag.start_local >= flag.end_local:
            raise BuildError(
                f"{path.name}: line {flag.Index}: a window must end after it starts, but this "
                f"one runs from {flag.start_local_as_written!r} to {flag.end_local_as_written!r}"
            )
    return flags


def apply_quality_flags(load: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """Add `quality` and `quality_note`, which describe the North Central value of each hour.

    Every hour starts as "ok". The windows are then applied in the order of the
    file, so a later row overrides an earlier one, and last of all every hour
    whose North Central cell is empty becomes "missing", inside a window or not.

    Windows are compared with the local wall clock, start included and end
    excluded. On the autumn day the clock shows 01:00 twice; both of those hours
    are in a window or out of it together, which is what a person writing
    "01:00 to 02:00" on that day would mean.
    """
    quality = pd.Series(config.QUALITY_OK, index=load.index)
    note = pd.Series("", index=load.index)
    for flag, inside in zip(flags.itertuples(), _hours_inside(load, flags), strict=True):
        quality = quality.mask(inside, flag.quality)
        note = note.mask(inside, flag.note)
    empty = load[config.TARGET_ZONE].isna()
    quality = quality.mask(empty, config.QUALITY_MISSING)
    note = note.mask(empty, _MISSING_NOTE)
    return load.assign(quality=quality, quality_note=note)


def build_weather() -> pd.DataFrame:
    """Join the yearly Open-Meteo files into one long table that ends where ERA5 ends.

    Reads the one file in each year's folder under data/raw/openmeteo. The
    result is the weather table that the module docstring describes: one row
    per hour and county, with ts_utc exactly as Open-Meteo stamps it (UTC), so
    precip_mm and shortwave_wm2 still describe the hour that ENDS at ts_utc.
    build_dataset moves them; this table stays comparable with the raw files.
    """
    files = _yearly_files(config.RAW_WEATHER_DIR, "weather")
    # The third argument is the name that a message of the reader gives the file.
    years = [
        weather.parse_year(path.read_bytes(), year, f"openmeteo/{year}/{path.name}")
        for year, path in files.items()
    ]
    # In this order: the newest file can end in hours that ERA5 has not published yet, which
    # are empty. They are cut first, and the check that no hour and no value is missing
    # comes after, or it would take that tail for a hole.
    table = weather.drop_unpublished_tail(pd.concat(years, ignore_index=True))
    weather.check_complete(table)
    # A fixed row order, whatever order the files and their counties came in: by hour, then
    # by county name (collin, dallas, denton, tarrant). No two rows share both, as
    # check_complete refuses an hour twice for a county, so no tie is left to the sort.
    return table.sort_values(["ts_utc", "county"], ignore_index=True)


def build_population() -> pd.DataFrame:
    """Annual population of the four counties from the two Census files.

    The files are the two that config names by their addresses
    (CENSUS_COUNTY_2010S_URL and CENSUS_COUNTY_2020S_URL), kept under the names
    the Census Bureau gives them. The result is the population table that the
    module docstring describes: county, fips, year, population (the estimate
    for 1 July of the year) and source, sorted by county, then by year, with
    2010 to 2019 from the first file and 2020 on from the second.
    """
    return population.combine(
        population.parse_intercensal(
            _census_file(config.RAW_CENSUS_2010S_DIR / population.INTERCENSAL_FILE)
        ),
        population.parse_vintage(
            _census_file(config.RAW_CENSUS_2020S_DIR / population.VINTAGE_FILE)
        ),
    )


def build_dataset(
    load: pd.DataFrame, weather_table: pd.DataFrame, people: pd.DataFrame
) -> pd.DataFrame:
    """One row per load hour: the target, its quality flag and the weather of that hour.

    The weather is first re-keyed so that every value describes the hour that
    starts at ts_utc (see weather.align_to_hour_start). The four counties are
    then averaged with weights equal to their share of the four-county
    population in that calendar year (local time), so the average follows where
    people actually live as the northern suburbs grow. Hours for which ERA5 has
    nothing yet keep NaN in the weather columns.

    The three arguments are the tables of build_load, build_weather and
    build_population. The rows of the result are the rows of `load`, in the
    same order: weather before the first load hour or after the last gives no
    row. The columns, in order: ts_utc, ts_local, load_mw, quality, temp_c of
    each county in the order of config.COUNTY_KEYS, then the averages of
    MEAN_COLUMNS. An hour in a year after the newest population estimate is
    weighted with the newest (population.county_shares).
    """
    if weather_table["ts_utc"].min() > load["ts_utc"].min():
        raise BuildError(
            f"the weather starts at {weather_table['ts_utc'].min()}, after the first load hour "
            f"({load['ts_utc'].min()}); download the weather for the earlier years too"
        )
    # One row per hour, with a column for each pair of (weather column, county). The join
    # to the load hours is on ts_utc alone, an exact match of UTC instants: a load hour
    # without weather gets a row of NaN, and no row is added or dropped.
    by_county = (
        weather.align_to_hour_start(weather_table)
        .pivot(index="ts_utc", columns="county")
        .reindex(pd.DatetimeIndex(load["ts_utc"]))
    )
    # One row of four weights per load hour, the counties in the order of
    # config.COUNTY_KEYS (county_shares puts them so). The year is read off the Central
    # clock: the last hours of 31 December are already the next year in UTC.
    local_year = load["ts_local"].dt.year
    shares = population.county_shares(people, local_year.unique()).loc[local_year].to_numpy()

    dataset = pd.DataFrame(
        {
            "ts_utc": load["ts_utc"],
            "ts_local": load["ts_local"],
            "load_mw": load[config.TARGET_ZONE],
            "quality": load["quality"],
        }
    )
    for county in config.COUNTY_KEYS:
        dataset[f"temp_c_{county}"] = by_county[("temp_c", county)].to_numpy()
    for column in MEAN_COLUMNS:
        # The counties in the order of config.COUNTY_KEYS, as in `shares`: the pivot above
        # puts them in the order of the alphabet, which would pair values with the weights
        # of other counties.
        values = by_county[column][list(config.COUNTY_KEYS)].to_numpy()
        dataset[column] = (values * shares).sum(axis=1)  # NaN as soon as one county is NaN
    return dataset


def _after_the_comparison(ts_local: pd.Series) -> str:
    """A line about the load hours after the comparison behind sources_disagree, or "".

    That code comes from a comparison that the build does not extend (`uv run dfwload
    compare --write` does), so an hour after its last day never carries it. The last
    day is read from the last line of the daily table; if the table is missing, or that
    line does not start with a day, there is nothing to say.
    """
    try:
        # split() with no argument cuts at every run of white space, line ends of either kind
        # included, and gives no empty piece, so blank lines at the end are left out. As
        # compare writes it, the table has no space in any field (day,paired_hours,ratio,...).
        lines = config.ARCHIVE_VS_OPERATIONAL_CSV.read_bytes().decode("utf-8").split()
    except (OSError, UnicodeDecodeError):
        # The table adds one line to the report and nothing else, so a table that is
        # missing or cannot be read is no reason to stop the build.
        return ""
    first_field = lines[-1].split(",")[0] if len(lines) > 1 else ""  # not the header
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", first_field, re.ASCII):
        return ""
    try:
        last_day = date.fromisoformat(first_field)
    except ValueError:  # such as 2026-02-30
        return ""
    # A day of the table is a calendar day in Central time (config, step 1 of the rule), so
    # the hours after it start at 00:00 Central time on the next day.
    day_after = last_day + timedelta(days=1)
    midnight = pd.Timestamp(
        year=day_after.year, month=day_after.month, day=day_after.day, tz=config.LOCAL_TZ
    )
    after = int((ts_local >= midnight).sum())
    if not after:
        return ""
    hours = "the hour after it carries" if after == 1 else f"the {after:,} hours after it carry"
    # compare --write rewrites only reference/: the code reaches data/processed with the
    # build after it.
    return (
        f"load: the comparison behind sources_disagree ends on {last_day}; {hours} no "
        "sources_disagree code until `uv run dfwload download --only eia`, `uv run dfwload "
        "compare --write` and `uv run dfwload build` are run"
    )


def _hours_inside(load: pd.DataFrame, flags: pd.DataFrame) -> list[pd.Series]:
    """For each window, in file order, which hours of `load` it covers (start in, end out)."""
    # The reading of the Central clock at the start of each hour, with the time zone taken
    # off: the windows are written that way. On the autumn day two hours read 01:00, and on
    # the spring day none reads 02:00.
    wall_clock = load["ts_local"].dt.tz_localize(None)
    return [
        (wall_clock >= flag.start_local) & (wall_clock < flag.end_local)
        for flag in flags.itertuples()
    ]


def _records(path: Path) -> list[tuple[int, list[str]]]:
    """The records of the flags file, as pandas reads them too, each with its first line.

    Lines are counted from the top of the file, as a text editor counts them. pandas
    skips a line that is empty or holds nothing but spaces and tabs, so such a line
    gives no record here either. (A line of just "" is a row of one empty field to both.)
    The first record is the header.

    Two mistakes are refused here, with the line on which the row starts, because
    pandas would name another line or none: a row with more fields than the header,
    and a double quote out of place. A header that lacks one of _FLAG_COLUMNS is
    refused before any row is counted against it: the mistake is then in the header,
    not in the rows.
    """
    records: list[tuple[int, list[str]]] = []
    last = 0  # the last line of the record before
    try:
        # utf-8-sig: a byte order mark at the start of the file is dropped, as pandas drops
        # it. newline="": the csv module asks for it, so that line ends reach it as the file
        # has them, also those inside a quoted note that runs over several lines.
        with path.open(encoding="utf-8-sig", newline="") as file:
            # strict: a quote that never closes, or text after a closing one, raises csv.Error
            reader = csv.reader(file, strict=True)
            for record in reader:
                # reader.line_num is the number of lines read so far, so a record starts on
                # the line after the last line of the record before it.
                first, last = last + 1, reader.line_num
                if not record or (len(record) == 1 and record[0] and not record[0].strip(" \t")):
                    continue  # a blank line
                if not records:  # the header, checked before any row is held against it
                    missing = [column for column in _FLAG_COLUMNS if column not in record]
                    if missing:
                        raise BuildError(f"{path.name}: columns {missing} are missing")
                elif len(record) > len(records[0][1]):
                    # pandas stops at such a row with a line count of its own, or, in the first
                    # row, takes the first field for a row label and reads every column one
                    # place along.
                    raise BuildError(
                        f"{path.name}: line {first} has more fields than the header; a note "
                        "with a comma in it needs double quotes around it"
                    )
                records.append((first, record))
    except csv.Error as exc:
        raise BuildError(
            f"{path.name}: line {last + 1}: a double quote is out of place. A note that starts "
            "with a double quote must end with one, followed by a comma or the end of the "
            'line, and a double quote inside it is written twice ("").'
        ) from exc
    except OSError as exc:
        # `from exc` is relied on: compare._write tells a new flags file that could not be
        # read back from one whose rows are wrong by this cause.
        raise BuildError(_cannot_be_read(path.name, exc)) from exc
    except UnicodeError as exc:
        raise BuildError(f"{path.name}: cannot be read ({exc})") from exc
    return records


def _cannot_be_read(name: str, exc: OSError) -> str:
    """What to say of a reference file that the system will not open or read.

    Only a refusal of permission gets advice. On Windows that is a file which another
    program holds open without sharing it, and closing it there is all it takes. Any
    other reason is given as it is: a file that is missing is not open anywhere.
    """
    message = f"{name}: cannot be read ({exc.strerror or exc})"
    if isinstance(exc, PermissionError):
        message += "; another program may have it open. Close it and run the same command again."
    return message


def _lines(path: Path, records: list[tuple[int, list[str]]], flags: pd.DataFrame) -> pd.Index:
    """The line on which each window of `flags` starts, from the records of the same file.

    That the records are the rows pandas read is checked first: otherwise a message
    could send a person to the wrong line.
    """
    header, rows = (records[0][1], records[1:]) if records else ([], [])
    # By name, as pandas reads them; a row too short to reach start_local gives "" in both.
    starts = [dict(zip(header, record, strict=False)).get("start_local", "") for _, record in rows]
    if starts != flags["start_local"].fillna("").tolist():
        raise BuildError(
            f"{path.name}: its rows could not be matched to its lines, so a mistake could "
            "not be placed on its line; look for a stray double quote"
        )
    return pd.Index([line for line, _ in rows], name="line")


def _yearly_files(root: Path, what: str, first_year: int = 0) -> dict[int, Path]:
    """The one raw file kept for each year under `root`, for an unbroken run of years.

    Folders of years before `first_year` are not looked at.

    `root` is data/raw/ercot or data/raw/openmeteo, and `what` names the source
    in a message. The file is taken whatever its name: ERCOT's names change
    from year to year, and the downloader keeps each as served. A folder with
    two files is refused, because nothing here could say which is the year's: a
    download that was stopped while it replaced a file can leave both (DETAILS.md,
    "Interrupting a command"). An empty folder counts as a year that is not
    there. The result maps each year to its file, the years in rising order.
    """
    files = {}
    # Sorted: the folders come from the system in no promised order, and so the same folder
    # is the first to be refused on every run.
    for folder in sorted(root.glob(_YEAR_FOLDER)):
        if int(folder.name) < first_year:
            continue
        inside = [path for path in folder.iterdir() if path.is_file()]
        if len(inside) > 1:
            raise BuildError(f"{folder}: holds {len(inside)} files, expected exactly one")
        if inside:
            files[int(folder.name)] = inside[0]
    if not files:
        raise BuildError(f"no {what} files under {root}; {_HOW_TO_DOWNLOAD}")
    missing = sorted(set(range(min(files), max(files) + 1)) - set(files))
    if missing:
        raise BuildError(f"the {what} files for {missing} are missing; {_HOW_TO_DOWNLOAD}")
    return files


def _census_file(path: Path) -> bytes:
    """The bytes of one Census file as downloaded; a file that is not there is refused."""
    if not path.is_file():
        raise BuildError(f"{path} is missing; {_HOW_TO_DOWNLOAD}")
    return path.read_bytes()


def _check_zone_sums(
    load: pd.DataFrame, files: dict[int, Path], log: Callable[[str], None]
) -> None:
    """Report the hours in which the zones do not add up; refuse any that nobody has explained.

    A gap means the split between zones is wrong in that hour, so the North
    Central value cannot be trusted either. Only a suspect window says that:
    the other codes are about load that was shed or about two series that
    differ, so a window of theirs leaves a gap unexplained. The known cases are
    suspect windows in the quality flags file. A new one has to be looked at by
    a person and added there; passing it on would hide it from everyone after.

    A gap is an hour in which the ERCOT column and the sum of the eight zones
    differ by more than config.ZONE_SUM_TOLERANCE_MW (ercot.zone_sum_gaps); an
    hour with an empty cell cannot be judged and is not one. With the archive
    files fetched on 4 December 2026 the gaps are the 48 hours of 17 and 18 May
    2021, of 681.8 to 2,359.8 MW, all inside a suspect window: the build prints
    these figures in its line "load: the zones differ ...". `files` maps each
    year to its archive file, to name the file in a refusal.
    """
    gaps = ercot.zone_sum_gaps(load)
    if gaps.empty:
        log("load: the eight zones add up to the ERCOT total in every hour")
        return
    unexplained = gaps.index[load.loc[gaps.index, "quality"] != config.QUALITY_SUSPECT]
    if len(unexplained):
        first = unexplained[0]
        local = load.loc[first, "ts_local"]
        # Counted as in ercot's own messages: the header is sheet row 1, so hour n of the
        # year sits on sheet row n + 1 (no ERCOT file has a blank row inside its data).
        sheet_row = int((load.loc[:first, "ts_local"].dt.year == local.year).sum()) + 1
        raise BuildError(
            f"{files[local.year].name}: sheet row {sheet_row}, the hour starting "
            f"{local:%Y-%m-%d %H:%M} Central (the file labels each hour by its end; use the "
            "start as start_local): the eight zones differ from the ERCOT total by "
            f"{gaps.loc[first, 'gap_mw']:,.1f} MW, and {config.QUALITY_FLAGS_CSV.name} has no "
            f"suspect window for this hour ({len(unexplained)} such hours in all). Look at the "
            "file, then add one."
        )
    local = load.loc[gaps.index, "ts_local"]
    log(
        f"load: the zones differ from the ERCOT total in {len(gaps)} hours, "
        f"{local.min():%Y-%m-%d %H:%M} to {local.max():%Y-%m-%d %H:%M}, by "
        f"{gaps['gap_mw'].abs().min():,.1f} to {gaps['gap_mw'].abs().max():,.1f} MW; "
        "all of them are inside suspect windows"
    )
