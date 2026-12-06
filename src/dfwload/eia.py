"""Read EIA's half-year EIA-930 files: ERCOT's operational series for North Central.

EIA republishes the hourly demand that each US balancing authority reports, and
for ERCOT (balancing authority ERCO) it gives each weather zone as a sub-region.
North Central's is NCEN. That is ERCOT's operational series for the zone, the
second of ERCOT's two official series; the settled archive that the build reads
is the first. Comparing the two gives the quality code sources_disagree (config,
"data quality"). The build does not read these files; `uv run dfwload compare`
does.

EIA publishes one file per half-year, EIA930_SUBREGION_<year>_<Jan_Jun|Jul_Dec>.csv,
with one row per hour for every sub-region it covers, and writes every file anew
each day. The downloader keeps a file gzip-compressed as EIA sends it, so gzip is
undone here, in memory and within a size limit, never on disk.

A row gives the end of its hour twice, as text such as 05/27/2019 6:00:00 AM: in
UTC and in Central time. Times are read with a fixed pattern and never with a date
parser, whose AM and PM follow the language settings of the computer. Each North
Central row is checked against everything else it says about its hour: its local
time, its Data Date (the local day on which the hour starts) and its place in the
file, where North Central's rows run hour by hour from the first hour of the
half-year, with no gap and no repeat. Anything that does not fit raises EIAError,
with the file and the line in the message.
"""

from __future__ import annotations

import csv
import gzip
import io
import math
import re
import zlib
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from dfwload import config

HALVES: tuple[str, ...] = ("Jan_Jun", "Jul_Dec")
FILE_NAME = re.compile(r"EIA930_SUBREGION_([0-9]{4})_(Jan_Jun|Jul_Dec)[.]csv", re.ASCII)

# The columns read from a half-year file. Others (such as Hour Number) may be there too.
_BA = "Balancing Authority"
_DAY = "Data Date"
_SUB_REGION = "Sub-Region"
_DEMAND = "Demand (MW)"
_LOCAL_END = "Local Time at End of Hour"
_UTC_END = "UTC Time at End of Hour"
_COLUMNS = (_BA, _DAY, _SUB_REGION, _DEMAND, _LOCAL_END, _UTC_END)
# The columns read from EIA's file list.
_LIST_COLUMNS = ("FILENAME", "DESCRIPTION", "YEAR", "MONTHS")

_GZIP_MAGIC = b"\x1f\x8b"
_ONE_HOUR = timedelta(hours=1)
# The 12-hour clock is turned into a 24-hour one by hand: 12 AM is 0 and 12 PM is 12.
_TIME = re.compile(r"([0-9]{2})/([0-9]{2})/([0-9]{4}) ([0-9]{1,2}):00:00 (AM|PM)", re.ASCII)
_DATE = re.compile(r"([0-9]{2})/([0-9]{2})/([0-9]{4})", re.ASCII)
# int() alone would also take "1_000", " 12", "+12" and the digits of other scripts.
_WHOLE_NUMBER = re.compile(r"-?[0-9]+", re.ASCII)
# North Central's demand is tens of thousands of MW, so nothing real comes near this. Up to
# it a whole number is exact as a float; a run of hundreds of digits would read as inf, which
# no comparison can use.
_LARGEST_DEMAND = 9_999_999  # MW, above or below zero
# Matched in any letter case, so that a folder such as 2025_jul_dec is found and refused: on
# Windows the downloader saves into it as into 2025_Jul_Dec.
_HALF_YEAR_FOLDER = re.compile(r"([0-9]{4})_(Jan_Jun|Jul_Dec)", re.ASCII | re.IGNORECASE)
_MAX_QUOTED = 60  # the most of a field from a file that a message quotes


class EIAError(ValueError):
    """An EIA file, or the folder of EIA files, is not what this project expects."""


def file_name(year: int, half: str) -> str:
    """The name of one half-year file, such as EIA930_SUBREGION_2019_Jan_Jun.csv."""
    _months(half)
    return f"EIA930_SUBREGION_{year}_{half}.csv"


def first_hour_start(year: int, half: str) -> pd.Timestamp:
    """The UTC start of the half-year's first local hour (00:00 on 1 Jan or 1 Jul)."""
    first_month, _ = _months(half)
    return _utc(datetime(year, first_month, 1))


def last_hour_start(year: int, half: str) -> pd.Timestamp:
    """The UTC start of the half-year's last local hour (23:00 on 30 Jun or 31 Dec)."""
    _, last_month = _months(half)
    return _utc(datetime(year, last_month, 30 if last_month == 6 else 31, 23))


def csv_text(payload: bytes, name: str) -> str:
    """The text of a file as stored: gzip undone (within a size limit), UTF-8 decoded.

    A payload that starts like gzip (1f 8b) is unpacked in memory, and refused if it
    is damaged or cut short, or if it holds more than config.EIA_MAX_CSV_BYTES: a
    few kilobytes of gzip can unpack to gigabytes. Anything else is taken as text
    as it is. One byte order mark at the start is dropped.
    """
    if payload.startswith(_GZIP_MAGIC):
        cap = config.EIA_MAX_CSV_BYTES
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(payload)) as stream:
                payload = stream.read(cap + 1)
        except EOFError as exc:  # gzip says "...ended before the end-of-stream marker..."
            raise EIAError(f"{name}: damaged gzip file (its data stops short)") from exc
        except (OSError, zlib.error) as exc:
            raise EIAError(f"{name}: damaged gzip file ({_reason(exc)})") from exc
        if len(payload) > cap:
            raise EIAError(f"{name}: unpacks to more than {cap:,} bytes, so not the file expected")
    return _decoded(payload, name)


def parse_half_year(
    payload: bytes, year: int, half: str, name: str, *, complete: bool
) -> pd.Series:
    """North Central's operational demand in MW by UTC hour start; NaN where EIA has none.

    Only the rows of balancing authority config.EIA_BALANCING_AUTHORITY and
    sub-region config.EIA_SUB_REGION are read. Every other row must have as many
    fields as the header, and nothing else is asked of it: some of them hold zeros
    and negative numbers. Each North Central row is checked as the module docstring
    says. Its demand is taken as written, 0 and negative numbers included; whether
    such a number counts as a value is decided by the comparison (config, "data
    quality", step 1). Only a demand of 10,000,000 MW or more, above or below
    zero, is refused: no real one comes near.

    `complete` says whether the half-year is over, which is so for every file but
    the newest. Such a file must run to the half-year's last hour. The newest may
    stop at any hour, and may hold no North Central row yet: the result is then
    empty.
    """
    first, last = first_hour_start(year, half), last_hour_start(year, half)
    span = _Span(f"{year}_{half}", _local_day(first), _local_day(last), ZoneInfo(config.LOCAL_TZ))
    wanted = (config.EIA_BALANCING_AUTHORITY, config.EIA_SUB_REGION)
    columns: dict[str, int] | None = None
    width = 0
    values: list[float] = []
    after = first.to_pydatetime()  # the start of the hour that the next North Central row has
    reader = csv.reader(io.StringIO(csv_text(payload, name), newline=""), strict=True)
    last_line = 0  # the last line of the record before
    try:
        for record in reader:
            line, last_line = last_line + 1, reader.line_num
            if _blank(record):
                continue
            if columns is None:
                columns, width = _header(record, _COLUMNS, name, line), len(record)
                continue
            if len(record) != width:
                raise EIAError(
                    f"{name}: line {line} has {len(record)} fields, but the header has {width}"
                )
            if (record[columns[_BA]], record[columns[_SUB_REGION]]) != wanted:
                continue
            start = _hour_start(record, columns, name, line, span)
            if start != after:
                raise EIAError(_out_of_step(name, line, start, after, first))
            after = start + _ONE_HOUR
            values.append(_demand(record[columns[_DEMAND]], name, line))
    except csv.Error as exc:
        raise EIAError(f"{name}: line {last_line + 1}: {exc}") from exc
    if columns is None:
        raise EIAError(f"{name}: no header; the file is empty")
    if complete and not values:
        raise EIAError(
            f"{name}: no row for sub-region {wanted[1]} of {wanted[0]}, and only the newest "
            "half-year may have none yet"
        )
    if complete and after - _ONE_HOUR != last:
        raise EIAError(
            f"{name}: North Central's rows stop at the hour starting "
            f"{_utc_text(after - _ONE_HOUR)}, but {span.label} runs to the hour starting "
            f"{_utc_text(last)}, and only the newest half-year may stop early"
        )
    index = pd.date_range(first, periods=len(values), freq="h", name="ts_utc").as_unit("us")
    return pd.Series(values, index=index, dtype="float64", name="operational")


def covers_half_year(payload: bytes, year: int, half: str) -> bool:
    """Whether the file has a value for the last hour of its half-year.

    Such a copy is final: the downloader does not ask for it again unless it is one
    of the two newest on EIA's list, or `--force` says so. A copy fetched before EIA
    had a value for that hour is not final, and neither is one that cannot be read.
    """
    try:
        series = parse_half_year(payload, year, half, file_name(year, half), complete=False)
    except EIAError:
        return False
    return (
        len(series) > 0
        and series.index[-1] == last_hour_start(year, half)
        and not math.isnan(series.iloc[-1])
    )


def parse_file_list(payload: bytes) -> list[tuple[int, str]]:
    """The (year, half) of every SUBREGION file on EIA's file list, oldest first.

    The list is untrusted: a SUBREGION row must name its file exactly as file_name()
    writes it, agree with its YEAR and MONTHS, and be the only row for its
    half-year, and the half-years from config.EIA_FIRST_YEAR on must run without a
    gap to the newest. Older ones are allowed and passed on. The downloader builds
    each address from its base URL and file_name(), never from the list's text.
    """
    name = config.EIA_FILE_LIST_URL.rsplit("/", 1)[-1]
    listed: dict[tuple[int, str], int] = {}  # half-year -> the line that lists it
    columns: dict[str, int] | None = None
    width = 0
    reader = csv.reader(io.StringIO(_decoded(payload, name), newline=""), strict=True)
    last_line = 0  # the last line of the record before
    try:
        for record in reader:
            line, last_line = last_line + 1, reader.line_num
            if _blank(record):
                continue
            if columns is None:
                columns, width = _header(record, _LIST_COLUMNS, name, line), len(record)
                continue
            if len(record) != width:
                raise EIAError(
                    f"{name}: line {line} has {len(record)} fields, but the header has {width}"
                )
            if record[columns["DESCRIPTION"]] != "SUBREGION":
                continue
            listed_name = record[columns["FILENAME"]]
            match = FILE_NAME.fullmatch(listed_name)
            if not match or file_name(int(match[1]), match[2]) != listed_name:
                raise EIAError(
                    f"{name}: line {line}: {_shown(listed_name)} is not the name of a half-year "
                    "file, such as EIA930_SUBREGION_2019_Jan_Jun.csv"
                )
            year, half = int(match[1]), match[2]
            said = (record[columns["YEAR"]], record[columns["MONTHS"]])
            if said != (str(year), half):
                raise EIAError(
                    f"{name}: line {line}: {listed_name} is listed with YEAR {_shown(said[0])} "
                    f"and MONTHS {_shown(said[1])}"
                )
            if (year, half) in listed:
                raise EIAError(
                    f"{name}: line {line}: {listed_name} is listed a second time (first on line "
                    f"{listed[year, half]})"
                )
            listed[year, half] = line
    except csv.Error as exc:
        raise EIAError(f"{name}: line {last_line + 1}: {exc}") from exc
    if not listed:
        raise EIAError(f"{name}: lists no SUBREGION file")
    found = sorted(listed)
    missing = [h for h in _run((config.EIA_FIRST_YEAR, HALVES[0]), found[-1]) if h not in listed]
    if missing:
        raise EIAError(
            f"{name}: lists half-year files up to {_label(found[-1])} but not {_listing(missing)}"
        )
    return found


def read_operational(folder: Path | None = None) -> pd.Series:
    """Every half-year file under data/raw/eia, joined into one series.

    `folder` is config.RAW_EIA_DIR unless given. Only its folders named
    <year>_<Jan_Jun|Jul_Dec> are read, from config.EIA_FIRST_YEAR on; anything else
    there is left alone. Each must hold exactly one file, named after its half-year,
    with .gz added exactly when the file is gzip-compressed, and the half-years must
    run without a gap to the newest. Every half-year but the newest must be whole
    (see parse_half_year). The result is parse_half_year's series for all of them,
    sorted, with no hour twice.

    Every refusal says what to run or do about it. A folder whose name differs
    from <year>_<Jan_Jun|Jul_Dec> only in its capital letters, such as
    2025_jul_dec, is refused too, not left alone: on Windows the downloader saves
    into it as into 2025_Jul_Dec, so skipping it would hide a half-year that is on
    disk.
    """
    folder = config.RAW_EIA_DIR if folder is None else folder
    found: dict[tuple[int, str], Path] = {}
    for path in sorted(folder.iterdir()) if folder.is_dir() else []:
        match = _HALF_YEAR_FOLDER.fullmatch(path.name)
        if not match or not path.is_dir() or int(match[1]) < config.EIA_FIRST_YEAR:
            continue
        year, half = int(match[1]), next(h for h in HALVES if h.lower() == match[2].lower())
        if path.name != _label((year, half)):
            raise EIAError(
                f"{path}: rename this folder to {_label((year, half))} (the capital letters in "
                "its name matter)"
            )
        found[year, half] = path
    if not found:
        raise EIAError(
            f"no EIA files under {folder}; run `uv run dfwload download --only eia` first "
            "(or use `uv run dfwload compare --from-table`)"
        )
    halves = sorted(found)
    missing = [h for h in _run((config.EIA_FIRST_YEAR, HALVES[0]), halves[-1]) if h not in found]
    if missing:
        years = sorted({year for year, _ in missing})
        span = str(years[0]) if len(years) == 1 else f"{years[0]}-{years[-1]}"
        raise EIAError(
            f"the EIA files for {_listing(missing)} are missing under {folder}; run "
            f"`uv run dfwload download --only eia --years {span}`"
        )
    # The files of every folder are counted and named before any file is read. An empty
    # folder for a new half-year, say, makes the one before it an older half-year, whose
    # file must then be whole: read first, that file would be blamed for stopping early.
    paths = [_the_file(found[when], *when) for when in halves]
    parts = [
        _read_half_year(path, year, half, complete=(year, half) != halves[-1])
        for path, (year, half) in zip(paths, halves, strict=True)
    ]
    filled = [part for part in parts if len(part)]
    series = pd.concat(filled) if filled else parts[-1]
    if not (series.index.is_monotonic_increasing and series.index.is_unique):
        raise EIAError(
            f"the EIA files under {folder} hold an hour twice or out of order; fetch them "
            "again with `uv run dfwload download --only eia --force`"
        )
    return series


@dataclass(frozen=True)
class _Span:
    """What every North Central row of one file is checked against."""

    label: str  # such as 2019_Jan_Jun
    first_day: date  # the first and the last local day of the half-year
    last_day: date
    central: ZoneInfo


def _months(half: str) -> tuple[int, int]:
    """The first and the last month of a half-year."""
    if half not in HALVES:
        raise ValueError(f"a half-year is one of {HALVES}, not {half!r}")
    return (1, 6) if half == HALVES[0] else (7, 12)


def _utc(wall_clock: datetime) -> pd.Timestamp:
    """The UTC instant at which a clock in Dallas shows `wall_clock` (a time it shows once)."""
    local = pd.Timestamp(wall_clock.replace(tzinfo=ZoneInfo(config.LOCAL_TZ)))
    return local.tz_convert("UTC").as_unit("us")


def _local_day(instant: pd.Timestamp) -> date:
    return instant.tz_convert(config.LOCAL_TZ).date()


def _utc_text(instant: datetime | pd.Timestamp) -> str:
    return f"{instant:%Y-%m-%d %H:%M} UTC"


def _decoded(payload: bytes, name: str) -> str:
    """Strict UTF-8, with one byte order mark at the start dropped."""
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise EIAError(f"{name}: not UTF-8 text (byte {exc.start:,}: {exc.reason})") from exc
    return text.removeprefix("\ufeff")


def _reason(exc: BaseException) -> str:
    reason = str(exc).strip() or type(exc).__name__
    return reason if len(reason) <= 200 else reason[:200] + "..."


def _shown(text: str) -> str:
    """A field from a file, quoted for a message, and cut short if it is long."""
    return repr(text if len(text) <= _MAX_QUOTED else text[:_MAX_QUOTED] + "...")


def _blank(record: list[str]) -> bool:
    """A line with nothing on it, or nothing but spaces and tabs."""
    return not record or (len(record) == 1 and bool(record[0]) and not record[0].strip(" \t"))


def _header(record: list[str], wanted: tuple[str, ...], name: str, line: int) -> dict[str, int]:
    """Where each wanted column is in the header; refuses a header without one, or with two."""
    missing = [column for column in wanted if column not in record]
    if missing:
        raise EIAError(f"{name}: line {line}: columns {missing} are missing from the header")
    twice = [column for column in wanted if record.count(column) > 1]
    if twice:
        raise EIAError(f"{name}: line {line}: the header names {twice} more than once")
    return {column: record.index(column) for column in wanted}


def _hour_start(
    record: list[str], columns: dict[str, int], name: str, line: int, span: _Span
) -> datetime:
    """The UTC start of a North Central row's hour, once all the row says about it agrees."""
    utc_end = _clock(record[columns[_UTC_END]], _UTC_END, name, line).replace(tzinfo=UTC)
    # Before any arithmetic on the time: in a year such as 0001, going to Central time or an
    # hour back would leave the range of dates that Python can hold.
    if not span.first_day.year <= utc_end.year <= span.last_day.year + 1:
        raise EIAError(
            f"{name}: line {line}: {_UTC_END} {_shown(record[columns[_UTC_END]])} is not in "
            f"{span.label}"
        )
    local_end = _clock(record[columns[_LOCAL_END]], _LOCAL_END, name, line)
    if utc_end.astimezone(span.central).replace(tzinfo=None) != local_end:
        raise EIAError(
            f"{name}: line {line}: {_LOCAL_END} {_shown(record[columns[_LOCAL_END]])} is not "
            f"{_UTC_END} {_shown(record[columns[_UTC_END]])} in Central time"
        )
    start = utc_end - _ONE_HOUR
    text = record[columns[_DAY]]
    day = _day(text)
    if day is None:
        raise EIAError(
            f"{name}: line {line}: {_DAY} {_shown(text)} is not a date such as 05/27/2019"
        )
    if not span.first_day <= day <= span.last_day:
        raise EIAError(f"{name}: line {line}: {_DAY} {text} is not in {span.label}")
    local_start = start.astimezone(span.central)
    if day != local_start.date():
        raise EIAError(
            f"{name}: line {line}: {_DAY} {text}, but the hour ending {_utc_text(utc_end)} "
            f"starts on {local_start:%m/%d/%Y} in Central time"
        )
    return start


def _clock(text: str, column: str, name: str, line: int) -> datetime:
    """A time as EIA writes it, such as 05/27/2019 6:00:00 AM, with no time zone attached."""
    match = _TIME.fullmatch(text)
    try:
        if not match or not 1 <= int(match[4]) <= 12:
            raise ValueError("not a time")
        hour = int(match[4]) % 12 + (12 if match[5] == "PM" else 0)
        return datetime(int(match[3]), int(match[1]), int(match[2]), hour)
    except ValueError as exc:
        raise EIAError(
            f"{name}: line {line}: {column} {_shown(text)} is not a time such as "
            "05/27/2019 6:00:00 AM"
        ) from exc


def _day(text: str) -> date | None:
    """A Data Date such as 05/27/2019, or None if it is not one."""
    match = _DATE.fullmatch(text)
    try:
        return date(int(match[3]), int(match[1]), int(match[2])) if match else None
    except ValueError:
        return None


def _demand(text: str, name: str, line: int) -> float:
    if not text:
        return math.nan
    if not _WHOLE_NUMBER.fullmatch(text):
        raise EIAError(f"{name}: line {line}: {_DEMAND} {_shown(text)} is not a whole number")
    value = float(text)  # inf for a run of hundreds of digits
    if abs(value) > _LARGEST_DEMAND:
        raise EIAError(
            f"{name}: line {line}: {_DEMAND} {_shown(text)} is out of range: it must lie "
            f"between {-_LARGEST_DEMAND:,} and {_LARGEST_DEMAND:,} MW"
        )
    return value


def _out_of_step(
    name: str, line: int, start: datetime, after: datetime, first: pd.Timestamp
) -> str:
    """Say how a North Central row breaks the run of hours."""
    if after == first:
        return (
            f"{name}: line {line}: North Central's first row is the hour starting "
            f"{_utc_text(start)}, but the half-year starts with the hour starting "
            f"{_utc_text(first)}"
        )
    before = after - _ONE_HOUR
    if start > after:
        return (
            f"{name}: line {line}: North Central jumps from the hour starting "
            f"{_utc_text(before)} to the hour starting {_utc_text(start)}; the hours between "
            "have no row"
        )
    return (
        f"{name}: line {line}: North Central's hour starting {_utc_text(start)} comes again, or "
        f"out of order, after the hour starting {_utc_text(before)}"
    )


def _run(first: tuple[int, str], last: tuple[int, str]) -> list[tuple[int, str]]:
    """Every half-year from `first` to `last`, both included."""
    return [
        (year, half)
        for year in range(first[0], last[0] + 1)
        for half in HALVES
        if first <= (year, half) <= last
    ]


def _label(half_year: tuple[int, str]) -> str:
    return f"{half_year[0]}_{half_year[1]}"


def _listing(half_years: list[tuple[int, str]]) -> str:
    """Name a few half-years, and count the rest."""
    return _named([_label(half_year) for half_year in half_years])


def _named(texts: list[str]) -> str:
    """Name a few things, and count the rest."""
    named = ", ".join(texts[:5])
    more = len(texts) - 5
    return f"{named} and {more:,} more" if more > 0 else named


def _the_file(folder: Path, year: int, half: str) -> Path:
    """The one file in a half-year's folder, which must hold it and no other file.

    Only the names are looked at here, not what the files hold. A refusal says
    what to do: fetch the file, rename it, or take out what does not belong there.
    """
    name = file_name(year, half)
    fetch = f"`uv run dfwload download --only eia --years {year}`"
    inside = sorted(path.name for path in folder.iterdir() if path.is_file())
    copies = [found for found in inside if found in (name + ".gz", name)]
    others = [found for found in inside if found not in copies]
    if not inside:
        # What a first download of a half-year leaves when it is interrupted or refused.
        raise EIAError(
            f"{folder}: holds no file; run {fetch}, or delete the folder if EIA has not "
            f"published {year}_{half} yet"
        )
    if len(inside) == 1 and copies:
        return folder / inside[0]
    if len(inside) == 1:
        raise EIAError(
            f"{folder / inside[0]}: the file in this folder must be named {name}.gz (or {name}, "
            f"if it is not gzip-compressed); rename it, or delete it and run {fetch}"
        )
    if not others:  # both names: one copy that came plain and one that came gzip-compressed
        advice = "delete the one that data/raw/manifest.json does not list"
    elif copies:
        advice = f"move {_named(others)} out of it"
    else:
        advice = f"move {_named(others)} out of it, then run {fetch}"
    raise EIAError(
        f"{folder}: holds {len(inside)} files, but must hold only {name}.gz or {name}; {advice}"
    )


def _read_half_year(path: Path, year: int, half: str, *, complete: bool) -> pd.Series:
    """parse_half_year on a file on disk, whose name must say whether it is gzip-compressed."""
    payload = _read(path)
    gzipped = payload.startswith(_GZIP_MAGIC)
    if gzipped != path.name.endswith(".gz"):
        state = "is" if gzipped else "is not"
        ending = "does not end" if gzipped else "ends"
        raise EIAError(
            f"{path}: the file {state} gzip-compressed, but its name {ending} in .gz; fetch it "
            f"again with `uv run dfwload download --only eia --years {year} --force`"
        )
    try:
        return parse_half_year(payload, year, half, path.name, complete=complete)
    except EIAError as exc:
        # parse_half_year says only what is wrong: it also checks a file just fetched, for
        # which "fetch it again" would be no advice. A copy on disk that it refuses is not
        # final (see covers_half_year), so the downloader asks EIA for that half-year again.
        raise EIAError(
            f"{exc}; fetch it again with `uv run dfwload download --only eia --years {year}`"
        ) from exc


def _read(path: Path) -> bytes:
    """The bytes of a file on disk; one that the system will not let be read is refused."""
    try:
        return path.read_bytes()
    except OSError as exc:
        raise EIAError(
            f"{path} could not be read ({exc.strerror or exc}); another program may have it "
            "open. Close it and run the same command again."
        ) from exc
