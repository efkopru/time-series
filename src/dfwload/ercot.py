"""Read ERCOT's yearly "Native Load" archive files.

One workbook per calendar year, one row per hour, eight weather zones plus the
system total. The files look simple and are not: sheet names, headers and the
way the hour is written all change over the years, and the two daylight-saving
days are labelled by two different conventions. Labels are hour-ENDING Central
prevailing time, with an hour "24:00" that ordinary date parsers reject.

So this module never turns a label into a time. Every file starts at the first
hour of the local year and has exactly one row per elapsed hour, in order (23
rows on the spring day, 25 on the autumn day). Row i of year Y is therefore the
hour that starts at (Y-01-01 00:00 Central, as UTC) + i hours. Time comes from
the row's POSITION, and the labels are used for one thing only: to check that
every row really sits where that rule says it should. Anything that does not
fit raises ArchiveError, with the file and the sheet row in the message.
"""

from __future__ import annotations

import io
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd
from python_calamine import CalamineError

from dfwload import config

VALUE_COLUMNS: tuple[str, ...] = (*config.ZONES, config.TOTAL)

_ONE_HOUR = pd.Timedelta(hours=1)
_ZIP_MAGIC = b"PK\x03\x04"
_XLS_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"  # the old binary .xls container
# Files up to 2016 call the time column Hour_End and store Excel date cells in
# it; later files store text. The two eras also label the DST days differently.
_EXCEL_DATE_HEADER = "Hour_End"
# The most of a library's error text that a message quotes. zipfile can quote up to 64 kB
# of a damaged file in one error.
_MAX_QUOTED = 200


class ArchiveError(ValueError):
    """A yearly file does not look the way the known formats say it should."""


def workbook_bytes(payload: bytes, name: str) -> bytes:
    """Return the Excel workbook held in a file exactly as ERCOT serves it.

    2002-2015 are bare .xls files; later years are a zip with one .xlsx inside.
    The zip is opened in memory and never unpacked to disk, and anything other
    than exactly one workbook of a sane size is refused: these bytes come from
    the internet, so they are checked before any parser sees them.
    """
    if payload.startswith(_XLS_MAGIC):
        return payload
    if not payload.startswith(_ZIP_MAGIC):
        raise ArchiveError(f"{name}: neither a zip nor an .xls workbook (starts {payload[:8]!r})")
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            members = [member for member in archive.infolist() if not member.is_dir()]
            if len(members) != 1:
                raise ArchiveError(f"{name}: zip holds {len(members)} files, expected one workbook")
            if members[0].file_size > config.MAX_WORKBOOK_BYTES:
                raise ArchiveError(
                    f"{name}: zip member claims {members[0].file_size:,} bytes, refusing to unpack"
                )
            # zipfile never returns more than the size the header claims, checked above.
            # But a header can lie, and asked for everything at once zipfile inflates up
            # to a gigabyte before it cuts the result to that size. For a deflated member
            # (what ERCOT serves) a limit on the read also limits what is inflated.
            with archive.open(members[0]) as member:
                workbook = member.read(config.MAX_WORKBOOK_BYTES)
    except ArchiveError:
        raise  # the two refusals above are ValueErrors too, and already say what is wrong
    except EOFError as exc:  # zipfile gives this one no text of its own
        raise ArchiveError(f"{name}: damaged zip file (its data stops short)") from exc
    except Exception as exc:
        # The block above reads bytes in memory and nothing else, so whatever it raises is
        # about those bytes. Damage shows up as many kinds of error: a bad structure or
        # checksum, a broken stream, a method byte that now names another decompressor, an
        # offset outside the file (ValueError or OverflowError). Which kinds appear depends
        # on the damage and on the Python version, so every one is taken as damage.
        reason = str(exc).strip() or type(exc).__name__
        if len(reason) > _MAX_QUOTED:
            reason = reason[:_MAX_QUOTED] + "..."
        raise ArchiveError(f"{name}: damaged zip file ({reason})") from exc
    if not workbook.startswith((_ZIP_MAGIC, _XLS_MAGIC)):
        raise ArchiveError(f"{name}: the file inside the zip is not an Excel workbook")
    return workbook


def read_first_sheet(workbook: bytes, name: str) -> pd.DataFrame:
    """Read the first sheet, whatever it is called (the name changes by year).

    calamine reads both .xls and .xlsx, so one engine covers every year.
    pandas 3 wants a file-like object here, not raw bytes. A workbook without any
    sheet makes pandas raise a plain ValueError rather than calamine's error.
    """
    try:
        return pd.read_excel(io.BytesIO(workbook), sheet_name=0, engine="calamine")
    except (CalamineError, ValueError) as exc:
        raise ArchiveError(f"{name}: cannot be read as an Excel workbook ({exc})") from exc


def hours_in_local_year(year: int) -> int:
    """8760 or 8784: the lost spring hour and the extra autumn hour cancel out."""
    return int((_year_start_utc(year + 1) - _year_start_utc(year)) / _ONE_HOUR)


def hour_starts_utc(year: int, count: int) -> pd.DatetimeIndex:
    """UTC start of each of the first `count` hours of a local (Central) year.

    Adding whole hours to a UTC instant is always safe. Doing the same sum on
    local wall-clock times is what goes wrong on the two DST days.
    """
    starts = pd.date_range(_year_start_utc(year), periods=count, freq="h", name="ts_utc")
    return starts.as_unit("us")


def expected_text_labels(starts_utc: pd.DatetimeIndex) -> pd.Index:
    """Labels the 2017+ files should carry for the hours starting at `starts_utc`.

    The form is 'MM/DD/YYYY HH:MM': the local date on which the hour STARTS and
    the local start hour plus one, so 01:00 to 24:00 (24:00 is the last hour of
    that same date). On the spring day the clock never shows 02:00 to 03:00 and
    the labels run 01:00, 02:00, 04:00. On the autumn day the clock shows 01:00
    to 02:00 twice; the second time is marked: '02:00', then '02:00 DST'.
    """
    start = _wall_clock(starts_utc)
    repeated = start == _wall_clock(starts_utc - _ONE_HOUR)
    hour_ending = (start.hour + 1).astype(str).str.zfill(2)
    labels = start.strftime("%m/%d/%Y ") + hour_ending + ":00"
    return labels.where(~repeated, labels + " DST")


def expected_excel_labels(starts_utc: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Date cells the 2002-2016 files should carry, once their noise is rounded off.

    The cell is the local start of the hour plus one hour, so the last hour of
    a day is written as 00:00 of the next day. The DST days differ from the
    later files. On the spring day the hour that starts at 01:00 ends at 03:00
    on the clock and is labelled 03:00 (01:00, 03:00, 04:00). On the autumn day
    both repeated hours are labelled 02:00 and nothing tells them apart.
    """
    start = _wall_clock(starts_utc)
    end = _wall_clock(starts_utc + _ONE_HOUR)
    spring_hour = (end - start) == 2 * _ONE_HOUR
    return (start + _ONE_HOUR).where(~spring_hour, end)


def parse_year(sheet: pd.DataFrame, year: int, name: str, *, complete: bool) -> pd.DataFrame:
    """Turn one raw sheet into ts_utc plus nine float columns in MW.

    `complete` says whether the year is finished. A finished year must have
    exactly one row per hour of the local year; the newest file is still
    growing month by month and may stop early, but may never be longer.
    Empty load cells stay NaN: nothing is filled in or dropped here.
    """
    table, excel_dates = _named_columns(sheet, name)
    table = _drop_unlabelled_rows(table, name)

    expected_rows = hours_in_local_year(year)
    if not 0 < len(table) <= expected_rows:
        raise ArchiveError(f"{name}: {len(table)} hourly rows; {year} has {expected_rows} hours")
    if complete and len(table) < expected_rows:
        # Only the fact: the build reads this about a copy on disk and the
        # downloader about a file it has just fetched, so no advice fits both.
        raise ArchiveError(
            f"{name}: {len(table)} hourly rows, but {year} has {expected_rows} hours and only "
            "the newest year may be incomplete"
        )

    starts = hour_starts_utc(year, len(table))
    _check_labels(table["label"], starts, excel_dates, name)

    loads = _as_float(table, name).reset_index(drop=True)
    loads.insert(0, "ts_utc", starts)
    return loads


def read_year(path: Path, year: int, *, complete: bool) -> pd.DataFrame:
    """Read one downloaded archive file (zip or xls) from disk and parse it.

    A file that the system will not let be read is refused in words, as EIA's reader
    refuses one. On Windows that is a file which another program holds open without
    sharing it, and closing it there is all it takes.
    """
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise ArchiveError(
            f"{path} could not be read ({exc.strerror or exc}); another program may have it "
            "open. Close it and run the same command again."
        ) from exc
    return parse_file(payload, year, path.name, complete=complete)


def parse_file(payload: bytes, year: int, name: str, *, complete: bool) -> pd.DataFrame:
    """Parse one archive file (zip or xls) from its bytes, under the name it is known by."""
    workbook = workbook_bytes(payload, name)
    return parse_year(read_first_sheet(workbook, name), year, name, complete=complete)


def zone_sum_gaps(loads: pd.DataFrame) -> pd.DataFrame:
    """Rows where the eight zones do not add up to the ERCOT column.

    Returns ts_utc and gap_mw (ERCOT minus the zone sum). In a sound row the
    two agree to a few millionths of a MW, so a gap means the zone split is
    wrong somewhere, and a single zone may be off even though the total is not.
    Rows with an empty cell cannot be judged and are left out.
    """
    gap = loads[config.TOTAL] - loads[list(config.ZONES)].sum(axis=1, skipna=False)
    off = gap.abs() > config.ZONE_SUM_TOLERANCE_MW
    return pd.DataFrame({"ts_utc": loads.loc[off, "ts_utc"], "gap_mw": gap[off]})


def _year_start_utc(year: int) -> pd.Timestamp:
    return pd.Timestamp(year=year, month=1, day=1, tz=config.LOCAL_TZ).tz_convert("UTC")


def _wall_clock(instants_utc: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """What a clock on the wall in Dallas shows at these instants (no time zone attached)."""
    return instants_utc.tz_convert(config.LOCAL_TZ).tz_localize(None)


def _named_columns(sheet: pd.DataFrame, name: str) -> tuple[pd.DataFrame, bool]:
    """Pick the time column and the nine load columns by header, in a fixed order.

    Also says whether the time column holds Excel date cells (the older era).
    The frame keeps the spreadsheet row number as its index (the header is row
    1), so that error messages can point at the row a person would open.
    """
    headers = {column: str(column).strip() for column in sheet.columns}
    time_columns = [c for c, header in headers.items() if header in config.ERCOT_TIME_HEADERS]
    if len(time_columns) != 1:
        raise ArchiveError(
            f"{name}: expected one time column named one of {config.ERCOT_TIME_HEADERS}, "
            f"found headers {list(headers.values())}"
        )
    canonical = {
        column: config.ERCOT_COLUMN_ALIASES[header]
        for column, header in headers.items()
        if header in config.ERCOT_COLUMN_ALIASES
    }
    if sorted(canonical.values()) != sorted(VALUE_COLUMNS):
        raise ArchiveError(
            f"{name}: expected one column for each of {VALUE_COLUMNS}, "
            f"found headers {list(headers.values())}"
        )
    for column in sheet.columns:
        unknown = column not in canonical and column != time_columns[0]
        if unknown and sheet[column].notna().any():
            raise ArchiveError(f"{name}: unexpected column {headers[column]!r} with data in it")

    table = sheet.rename(columns={time_columns[0]: "label", **canonical})
    table = table[["label", *VALUE_COLUMNS]]
    table.index = pd.RangeIndex(2, len(table) + 2, name="sheet_row")
    return table, headers[time_columns[0]] == _EXCEL_DATE_HEADER


def _drop_unlabelled_rows(table: pd.DataFrame, name: str) -> pd.DataFrame:
    """Drop padding rows; keep rows that have a label but no values.

    The 2025 file ends with rows that are entirely empty: they are not hours.
    A row with a label and empty cells (hour 24 of 6 Nov 2016) IS an hour whose
    value is missing, and dropping it would shift every later row by one hour.
    """
    unlabelled = table["label"].isna()
    stray = unlabelled & table[list(VALUE_COLUMNS)].notna().any(axis=1)
    if stray.any():
        raise ArchiveError(
            f"{name}: sheet row {table.index[stray][0]} has load values but no hour label"
        )
    return table[~unlabelled]


def _check_labels(
    cells: pd.Series, starts_utc: pd.DatetimeIndex, excel_dates: bool, name: str
) -> None:
    """Raise unless every label is the one its position calls for."""
    if excel_dates:
        found = [_to_the_minute(cell) for cell in cells]
        expected = list(expected_excel_labels(starts_utc))
    else:
        found = [_as_text_label(cell) for cell in cells]
        expected = list(expected_text_labels(starts_utc))

    wrong = [i for i, (have, want) in enumerate(zip(found, expected, strict=True)) if have != want]
    if wrong:
        first = wrong[0]
        local_start = starts_utc[first].tz_convert(config.LOCAL_TZ)
        raise ArchiveError(
            f"{name}: {len(wrong)} label(s) disagree with their position in the file. First: "
            f"sheet row {cells.index[first]} reads {cells.iloc[first]!r}, but row {first + 1} "
            f"of the data is the hour starting {local_start} and should read {expected[first]!r}."
        )


def _to_the_minute(cell: object) -> object:
    """Round an Excel date cell to the minute.

    The 2002-2016 cells sit up to 3 ms off the hour (01:00:00.003, then
    01:59:59.997), an artefact of how Excel stores times as fractions of a day.
    """
    if isinstance(cell, datetime):
        return pd.Timestamp(cell).round("min")
    return cell


def _as_text_label(cell: object) -> object:
    """Write a label cell the way the 2017+ files write their text labels.

    Nearly every cell already is such text. One cell in the 2022 file is a real
    date cell instead (2022-12-01 01:00). It is rewritten in the same form and
    then checked like every other label, not waved through.
    """
    if isinstance(cell, str):
        return cell.strip()
    if isinstance(cell, datetime):
        stamp = pd.Timestamp(cell).round("min")
        if stamp == stamp.normalize():  # midnight is hour-ending 24 of the day before
            return (stamp - pd.Timedelta(days=1)).strftime("%m/%d/%Y") + " 24:00"
        return stamp.strftime("%m/%d/%Y %H:%M")
    return cell


def _as_float(table: pd.DataFrame, name: str) -> pd.DataFrame:
    """Load columns as float64; a cell that is neither empty nor a number is an error."""
    values = table[list(VALUE_COLUMNS)]
    numbers = values.apply(pd.to_numeric, errors="coerce")
    unreadable = numbers.isna() & values.notna()
    if unreadable.any(axis=None):
        row = unreadable.any(axis=1).idxmax()
        column = unreadable.loc[row].idxmax()
        raise ArchiveError(
            f"{name}: sheet row {row}, column {column}: {values.loc[row, column]!r} is not a number"
        )
    return numbers.astype("float64")
