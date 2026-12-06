"""Read Open-Meteo's ERA5 answers: one JSON file per year, four county points.

ERA5 is a reanalysis: a weather model re-run over the past with observations
fed in, so it has a value for every hour and every place, with no station gaps.
Each file is a list of four locations in the order the points were requested,
which is the order of config.COUNTIES. Times are UTC because the request asks
for timezone=GMT; any other choice makes Open-Meteo apply one fixed offset to
the whole answer and ignore daylight saving.

Two things about the values matter later:

* ERA5 runs five to six days behind the calendar. Hours it has not published
  yet come back as nulls, not as an error, so the end of the newest file is an
  all-null tail that has to be cut off.
* Most variables are instantaneous: the value stamped 14:00 is the state AT
  14:00. Precipitation and solar radiation are a sum and a mean over the hour
  that ENDS at the stamp. align_to_hour_start() deals with that difference.
"""

from __future__ import annotations

import json

import pandas as pd

from dfwload import config

VALUE_COLUMNS: tuple[str, ...] = tuple(config.WEATHER_VARIABLES.values())

_ONE_HOUR = pd.Timedelta(hours=1)
_KEYS = ["ts_utc", "county"]
_TIME_FORMAT = "%Y-%m-%dT%H:%M"
# The column names promise these units, and the API would quietly use km/h for
# wind if the request ever lost its unit parameter. So the answer is checked.
_EXPECTED_UNITS = {
    "temperature_2m": "\N{DEGREE SIGN}C",
    "wind_speed_10m": "m/s",
    "precipitation": "mm",
}
# ERA5 cells are a quarter of a degree wide. The answer names the cell it used,
# which must be the one around the point that was asked for.
_ERA5_GRID_DEGREES = 0.25


class WeatherError(ValueError):
    """An Open-Meteo answer does not have the shape or content the pipeline expects."""


def parse_year(raw: bytes, year: int, name: str) -> pd.DataFrame:
    """Long table for one downloaded file: ts_utc, county, one float column per variable.

    ts_utc is the instant exactly as Open-Meteo stamps it. Nothing is shifted
    or trimmed here, so the table can always be compared with the raw file.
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
    finished when it was fetched ends in nulls and does.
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
    """Cut the hours at the end for which ERA5 has published nothing yet."""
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
