# Copyright (c) 2026 Esad Kopru
# SPDX-License-Identifier: MIT
"""Read Open-Meteo's ERA5 answers: one JSON file per year, four county points.

ERA5 is a reanalysis: a weather model re-run over the past with observations
fed in, so it has a value for every hour and every place, with no station gaps.
Each file is a list of four locations in the order the points were requested,
which is the order of config.COUNTIES. Times are UTC because the request asks
for timezone=GMT; any other choice makes Open-Meteo apply one fixed offset to
the whole answer and ignore daylight saving.

Two things about the values matter later:

* ERA5 runs five to six days behind the calendar. Hours it has not published
  yet come back as nulls, not as an error, so the newest file can end in an
  all-null tail that has to be cut off. (The request already stops on the
  last day ERA5 has anything for: the 2026 file fetched on 4 December 2026
  ends there, at 23:00 UTC on 28 November, with no such tail.)
* Most variables are instantaneous: the value stamped 14:00 is the state AT
  14:00. Precipitation and solar radiation are a sum and a mean over the hour
  that ENDS at the stamp. align_to_hour_start() deals with that difference.

What is read and what is made. `uv run dfwload download` asks for one file per
UTC calendar year (download.weather_url builds the request) and keeps each as
data/raw/openmeteo/<year>/era5.json. A file starts at 00:00 UTC on 1 January,
which is 18:00 Central time on 31 December: a year here is not the local year of
ERCOT's files. `uv run dfwload build` reads every year on disk with parse_year,
cuts the unpublished tail, checks that nothing is missing (build.build_weather)
and writes data/processed/weather_hourly.parquet with the stamps as Open-Meteo
gives them. Precipitation and radiation are moved to the start of their hour
only on the way into dataset_hourly.parquet (align_to_hour_start, called by
build.build_dataset). The downloader uses parse_year to check an answer before
it stores it, and covers_whole_year to see whether a year on disk has to be
fetched again. Nothing here writes a file or contacts a site.

In DETAILS.md: "data/processed/weather_hourly.parquet", "Things that bite" (the
weather is reanalysis) and "Sources, licences and attribution" (how to credit
Open-Meteo, and what was changed).
"""

from __future__ import annotations

import json

import pandas as pd

from dfwload import config

# The ten value columns, in the order of config.WEATHER_VARIABLES. Every table
# made here has them in this order after its keys, and so does
# weather_hourly.parquet.
VALUE_COLUMNS: tuple[str, ...] = tuple(config.WEATHER_VARIABLES.values())

_ONE_HOUR = pd.Timedelta(hours=1)
# One row per hour and county: these two columns together identify a row.
_KEYS = ["ts_utc", "county"]
# How the answers write a time when the request says timeformat=iso8601: to the
# minute, with no seconds and no time zone, such as 2026-01-01T00:00. That it is
# UTC is not in the text; it follows from timezone=GMT in the request, and
# _location_problem checks that the answer says an offset of 0 seconds.
_TIME_FORMAT = "%Y-%m-%dT%H:%M"
# The column names promise these units, and the API would quietly use km/h for
# wind if the request ever lost its unit parameter. So the answer is checked.
# These three are the units that the request sets by a parameter
# (download.weather_url). In the files fetched on 4 December 2026 the dew
# point and the apparent temperature come in degrees Celsius like the
# temperature, and the rest in percent, W/m2, degrees of the compass and hPa,
# as the column names say.
_EXPECTED_UNITS = {
    "temperature_2m": "\N{DEGREE SIGN}C",
    "wind_speed_10m": "m/s",
    "precipitation": "mm",
}
# ERA5 cells are a quarter of a degree wide. The answer names the cell it used,
# which must be the one around the point that was asked for. In the files
# fetched on 4 December 2026 the cells are 32.75, -96.75 (Dallas), 32.75, -97.25
# (Tarrant), 33.0, -96.75 (Collin) and 33.0, -97.0 (Denton), each less than 0.12
# degrees from its point in latitude and in longitude. The check allows a whole
# cell width.
_ERA5_GRID_DEGREES = 0.25


class WeatherError(ValueError):
    """An Open-Meteo answer does not have the shape or content the pipeline expects."""


def parse_year(raw: bytes, year: int, name: str) -> pd.DataFrame:
    """Long table for one downloaded file: ts_utc, county, one float column per variable.

    ts_utc is the instant exactly as Open-Meteo stamps it. Nothing is shifted
    or trimmed here, so the table can always be compared with the raw file.

    `raw` is the file as stored, and `year` the UTC calendar year in which
    every stamp must lie. `name` only names the file in an error message. The
    county of a location is the one at the same position in config.COUNTIES
    (_locations checks the order). An hour that ERA5 has not published yet is
    a row of NaN.
    """
    frames = []
    for county, location in zip(config.COUNTIES, _locations(raw, name), strict=True):
        hourly = location["hourly"]
        try:
            stamps = pd.to_datetime(hourly["time"], format=_TIME_FORMAT, utc=True).as_unit("us")
            frame = pd.DataFrame({"ts_utc": stamps, "county": county.key})
            for variable, column in config.WEATHER_VARIABLES.items():
                frame[column] = pd.Series(hourly[variable], dtype="float64")  # null -> NaN
        except (ValueError, TypeError) as exc:
            raise WeatherError(f"{name}: {county.key}: unreadable time or value ({exc})") from exc
        frames.append(frame)
    table = pd.concat(frames, ignore_index=True)
    if not (table["ts_utc"].dt.year == year).all():
        raise WeatherError(f"{name}: holds hours that are not in {year}")
    return table


def covers_whole_year(raw: bytes, year: int) -> bool:
    """True if a cached file has every hour of `year` (UTC) with values to the very end.

    Such a file never needs fetching again. A file for a year that ERA5 had not
    finished when it was fetched stops short of 31 December, or ends in nulls,
    and does.

    Three things are looked at: the first stamp (00:00 UTC on 1 January), the
    last stamp (23:00 UTC on 31 December) and the rows of that last hour, in
    which no value may be empty. A hole between the two ends is not looked for
    here: the build finds it (check_complete).
    """
    try:
        weather = parse_year(raw, year, "cached file")
    except WeatherError:
        return False
    first, last = weather["ts_utc"].min(), weather["ts_utc"].max()
    final_hour = weather.loc[weather["ts_utc"] == last, list(VALUE_COLUMNS)]
    return (
        first == pd.Timestamp(year=year, month=1, day=1, tz="UTC")
        and last == pd.Timestamp(year=year, month=12, day=31, hour=23, tz="UTC")
        and bool(final_hour.notna().all(axis=None))
    )


def drop_unpublished_tail(weather: pd.DataFrame) -> pd.DataFrame:
    """Cut the hours at the end for which ERA5 has published nothing yet.

    The end is the last hour at which any county has any value, and it is the
    same for all four counties. An empty row before it is kept: that is a hole,
    and check_complete() reports it.
    """
    has_values = weather[list(VALUE_COLUMNS)].notna().any(axis=1)
    if not has_values.any():
        raise WeatherError("the weather files hold no values at all")
    end = weather.loc[has_values, "ts_utc"].max()
    return weather[weather["ts_utc"] <= end].reset_index(drop=True)


def check_complete(weather: pd.DataFrame) -> None:
    """Raise unless every hour from first to last has all four counties and no empty value.

    Run this after drop_unpublished_tail(). Reanalysis has no gaps by design,
    so a hole here means a download went wrong, and it is better to stop than
    to let NaN weather leak into a model as if it were normal.
    """
    stamps = weather["ts_utc"]
    hours = int((stamps.max() - stamps.min()) / _ONE_HOUR) + 1
    if weather.duplicated(_KEYS).any():
        raise WeatherError("the weather files hold the same hour twice for one county")
    if stamps.nunique() != hours or len(weather) != hours * len(config.COUNTIES):
        raise WeatherError(
            f"the weather files do not hold every hour for every county between "
            f"{stamps.min()} and {stamps.max()}; download the missing years"
        )
    empty = weather[list(VALUE_COLUMNS)].isna().any(axis=1)
    if empty.any():
        raise WeatherError(
            f"{int(empty.sum())} weather rows have empty values before the end of the data, "
            f"first at {stamps[empty].min()}; download that year again with --force"
        )


def align_to_hour_start(weather: pd.DataFrame) -> pd.DataFrame:
    """Re-key the weather so that every row describes the hour that STARTS at ts_utc.

    The load in hour t is the average over t to t + 1 h. An instantaneous value
    stamped t is the state at the start of that hour, so it stays where it is.
    Precipitation and radiation stamped t + 1 h cover t to t + 1 h, the same
    hour, so they move back by one step. Leaving them where Open-Meteo puts
    them would pair each load hour with the sunshine of the hour before.
    The last hour gets NaN for those two: its sum is not published yet.
    The two values stamped at the very first hour describe the hour before the
    table starts, which has no row, so they are dropped. Each county is moved
    on its own: the rows are matched on ts_utc and county.
    """
    preceding = list(config.WEATHER_PRECEDING_HOUR)
    over_the_hour = weather[[*_KEYS, *preceding]].copy()
    over_the_hour["ts_utc"] = over_the_hour["ts_utc"] - _ONE_HOUR
    aligned = weather.drop(columns=preceding).merge(over_the_hour, on=_KEYS, how="left")
    return aligned[[*_KEYS, *VALUE_COLUMNS]]


def _locations(raw: bytes, name: str) -> list[dict]:
    """Decode a file and check that it is four well-formed locations in county order."""
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise WeatherError(f"{name}: not valid JSON ({exc})") from exc
    if not isinstance(data, list) or len(data) != len(config.COUNTIES):
        raise WeatherError(f"{name}: expected a list of {len(config.COUNTIES)} locations")
    for position, (county, location) in enumerate(zip(config.COUNTIES, data, strict=True)):
        problem = _location_problem(location, county, position)
        if problem:
            raise WeatherError(f"{name}: location {position} ({county.key}): {problem}")
    return data


def _location_problem(location: object, county: config.County, position: int) -> str | None:
    """Say what is wrong with one location, or None if it is what was asked for."""
    if not isinstance(location, dict):
        return "not a JSON object"
    hourly, units = location.get("hourly"), location.get("hourly_units")
    if not isinstance(hourly, dict) or not isinstance(units, dict):
        return "no hourly values or no units"
    # Open-Meteo numbers the locations after the first one: 1, 2, 3.
    if location.get("location_id", position) != position:
        return f"location_id is {location.get('location_id')}, so the order is not as requested"
    if location.get("utc_offset_seconds") != 0:
        return "times are not UTC (the request must say timezone=GMT)"
    try:
        off_grid = max(
            abs(location["latitude"] - county.lat), abs(location["longitude"] - county.lon)
        )
    except (KeyError, TypeError):
        return "no coordinates"
    if off_grid > _ERA5_GRID_DEGREES:
        return "grid cell is too far from the requested point"
    for variable, unit in _EXPECTED_UNITS.items():
        if units.get(variable) != unit:
            return f"{variable} is in {units.get(variable)!r}, expected {unit!r}"
    times = hourly.get("time")
    if not isinstance(times, list) or not times:
        return "no time stamps"
    for variable in config.WEATHER_VARIABLES:
        values = hourly.get(variable)
        if not isinstance(values, list) or len(values) != len(times):
            return f"variable {variable} is missing or has the wrong length"
    return None
