# Copyright (c) 2026 Esad Kopru
# SPDX-License-Identifier: MIT
"""EIA-930 half-year files: reading North Central, what gets refused, the file list, the folder.

The files here are synthetic but written the way EIA writes them: a quoted header,
unquoted rows, times such as 05/27/2019 6:00:00 AM, and around North Central's rows
those of another balancing authority and of other ERCOT sub-regions, which hold
zeros and negative numbers. Times are worked out here, hour by hour in UTC, and not
by the code under test. North Central's value in hour number i of the half-year is
10000 + i, so a value read into the wrong hour cannot hide.

These are the tests of dfwload.eia, the reader that `uv run dfwload compare` uses and
that the downloader runs over every file before it stores it (DETAILS.md, "Extending the
comparison with EIA's data"). They need nothing in data/ and reach no site: every file
is made here, in memory or under pytest's tmp_path, and no test is skipped. To run
them alone: `uv run pytest tests/test_eia.py`.

Copied from EIA's own files, the copies in data/raw/eia (fetched on 4 and 5 December
2026, as data/raw/manifest.json records): the header line (HEADER), the form of a row
and of its times, how the hours of a day are numbered, and the names ERCO, NCEN, COAS,
WEST, PNM and KCEC. The header of the file list (LIST_HEADER) and the form of its rows
are those of EIA's list as it was on 4 December 2026; the downloader reads the list on
every run and does not keep it. Everything else is made up, the values above all. In
those copies zeros and negative numbers stand only in rows of other balancing
authorities (PNM's sub-region KCEC has both), never in ERCOT's; here Coast and West
hold them too, so that a row of the wrong sub-region would show in the result. The
figures that the tests expect (hours, line numbers, counts) follow from the calendar
and from how the files are built here, and the comments beside them say how.
"""

from __future__ import annotations

import functools
import gzip
import re
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from dfwload import config, eia

# Any warning fails the test that triggers it.
pytestmark = pytest.mark.filterwarnings("error")

# US Central time, the zone that config.LOCAL_TZ names. It is named here again, so that
# the times in the made-up files do not pass through the code under test.
CENTRAL = ZoneInfo("America/Chicago")
HOUR = timedelta(hours=1)
# The first line of every half-year file in data/raw/eia, as fetched on 4 and 5 December
# 2026. To see it again, unpack one of them and read its first line.
HEADER = (
    '"Balancing Authority","Data Date","Hour Number","Sub-Region","Demand (MW)",'
    '"Local Time at End of Hour","UTC Time at End of Hour"'
)
# The fields of a row, by position.
BA, DAY, NUMBER, SUB_REGION, DEMAND, LOCAL_END, UTC_END = range(7)


def utc(text: str) -> pd.Timestamp:
    """The UTC instant that `text` names, such as 2026-01-01 06:00."""
    return pd.Timestamp(text, tz="UTC")


def clock(moment: datetime) -> str:
    """A time as EIA writes it: a 12-hour clock without a leading zero, AM or PM."""
    hour = moment.hour % 12 or 12
    return f"{moment:%m/%d/%Y} {hour}:00:00 {'AM' if moment.hour < 12 else 'PM'}"


def first_hour(year: int, half: str) -> datetime:
    """The UTC start of a half-year: 00:00 Central time on 1 January or 1 July."""
    return datetime(year, 1 if half == "Jan_Jun" else 7, 1, tzinfo=CENTRAL).astimezone(UTC)


def hours_in(year: int, half: str) -> int:
    """How many hours a half-year has, from midnight to midnight in Central time.

    January to June: 181 days of 24 hours less the hour that the clock skips in March,
    which is 4,343 (4,367 in a leap year). July to December: 184 days and the hour that
    comes twice in November, which is 4,417.
    """
    end = datetime(year, 7, 1) if half == "Jan_Jun" else datetime(year + 1, 1, 1)
    return (end.replace(tzinfo=CENTRAL).astimezone(UTC) - first_hour(year, half)) // HOUR


def row(ba: str, sub_region: str, start: datetime, demand: str) -> str:
    """One row for the hour that starts at `start` (UTC).

    As in EIA's files, the Data Date is the local day on which the hour starts, and
    the Hour Number counts the hours of that day as they pass: 1 to 24, 1 to 23 on the
    day the clock goes forward and 1 to 25 on the day it goes back (seen in EIA's rows
    for 8 March 2026 and 2 November 2025). The reader does not read the Hour Number.
    """
    end = start + HOUR
    local_start = start.astimezone(CENTRAL)
    midnight = datetime.combine(local_start.date(), time(0), tzinfo=CENTRAL)
    # `start` is in UTC and `midnight` in Central time. Python subtracts two times of
    # different zones as instants, so this is the time that really passed since midnight.
    number = (start - midnight) // HOUR + 1  # Hour 1 is 00:00 to 01:00 local
    fields = [
        ba,
        f"{local_start:%m/%d/%Y}",
        str(number),
        sub_region,
        demand,
        clock(end.astimezone(CENTRAL)),
        clock(end),
    ]
    return ",".join(fields)


@functools.cache
def half_year(year: int, half: str, hours: int | None = None, blank: frozenset = frozenset()):
    """The lines of a half-year file with North Central's first `hours` hours (all by default).

    As in EIA's files, another balancing authority comes first, then ERCOT's
    sub-regions hour by hour. North Central's value is empty in the hours of `blank`.

    The result is cached, because a whole half-year is some 13,000 lines and many
    tests ask for the same one. It is a tuple, which no test can change by mistake:
    a test that edits the lines makes a list of them first.
    """
    start = first_hour(year, half)
    hours = hours_in(year, half) if hours is None else hours
    lines = [HEADER]
    # Three rows of balancing authority PNM's sub-region KCEC, which has zeros and negative
    # numbers in EIA's files: here a negative number, a zero and an empty demand.
    lines += [row("PNM", "KCEC", start + i * HOUR, ("-5", "0", "")[i]) for i in range(3)]
    for i in range(hours):
        hour = start + i * HOUR
        # Three of ERCOT's eight sub-regions, in the order of EIA's files (by code).
        lines.append(row("ERCO", "COAS", hour, "0"))
        lines.append(row("ERCO", "NCEN", hour, "" if i in blank else str(10000 + i)))
        lines.append(row("ERCO", "WEST", hour, "-12"))
    return tuple(lines)


def payload(lines, *, gz: bool = False) -> bytes:
    """The lines as the bytes of a file, gzip-compressed if `gz`.

    Like EIA's files: UTF-8, each line ended by a line feed, the last one too.
    mtime=0 writes a time of 0 into the gzip header, as EIA's own files have it, so the
    same lines give the same bytes on every run.
    """
    text = ("\n".join(lines) + "\n").encode()
    return gzip.compress(text, mtime=0) if gz else text


def line_of(lines, hour: int) -> int:
    """The line (counted from 1) of North Central's row for hour number `hour`."""
    return [n for n, text in enumerate(lines, 1) if ",NCEN," in text][hour]


def edited(lines, hour: int, field: int, text: str) -> list[str]:
    """The lines with one field of North Central's row for hour number `hour` changed."""
    lines = list(lines)
    fields = lines[line_of(lines, hour) - 1].split(",")
    fields[field] = text
    lines[line_of(lines, hour) - 1] = ",".join(fields)
    return lines


def parse(lines, year=2026, half="Jan_Jun", *, complete=False, gz=False) -> pd.Series:
    """eia.parse_half_year on `lines`, read as the file of the half-year given.

    Unless `complete` is set, the file is read as the newest one is: it may stop early.
    """
    return eia.parse_half_year(
        payload(lines, gz=gz), year, half, eia.file_name(year, half), complete=complete
    )


# --- names and hours --------------------------------------------------------------------------


def test_names_and_the_first_and_last_hour_of_a_half_year():
    assert eia.file_name(2019, "Jan_Jun") == "EIA930_SUBREGION_2019_Jan_Jun.csv"
    assert eia.FILE_NAME.fullmatch(eia.file_name(2026, "Jul_Dec"))
    # 00:00 and 23:00 Central time: standard time in winter, daylight time in summer.
    assert eia.first_hour_start(2026, "Jan_Jun") == utc("2026-01-01 06:00")
    assert eia.last_hour_start(2026, "Jan_Jun") == utc("2026-07-01 04:00")
    assert eia.first_hour_start(2026, "Jul_Dec") == utc("2026-07-01 05:00")
    assert eia.last_hour_start(2026, "Jul_Dec") == utc("2027-01-01 05:00")
    with pytest.raises(ValueError, match="Jan_Dec"):
        eia.file_name(2026, "Jan_Dec")


# --- csv_text ---------------------------------------------------------------------------------

# Two lines in the style of a half-year file. csv_text only unpacks and decodes, so what the
# text says does not matter in this section, nor do the names f.csv and f.csv.gz, which only
# appear in the messages.
TEXT = b'"Balancing Authority","Data Date"\nERCO,05/27/2019\n'


def test_gzip_is_undone_and_plain_text_is_taken_as_it_is():
    assert eia.csv_text(gzip.compress(TEXT, mtime=0), "f.csv.gz") == TEXT.decode()
    assert eia.csv_text(TEXT, "f.csv") == TEXT.decode()


def test_one_byte_order_mark_is_dropped():
    bom = "\ufeff".encode()  # the three bytes EF BB BF
    assert eia.csv_text(bom + TEXT, "f.csv") == TEXT.decode()
    assert eia.csv_text(gzip.compress(bom + TEXT), "f.csv.gz") == TEXT.decode()
    # Of two marks only the first is dropped.
    assert eia.csv_text(bom + bom + TEXT, "f.csv") == "\ufeff" + TEXT.decode()


# 2,500 bytes of text as a gzip stream of under 100 bytes, to be damaged in four ways. A gzip
# stream starts with the bytes 1F 8B and ends with eight bytes: a checksum (CRC-32) of the
# text, then its length. GZ[-8] is the first byte of the checksum.
GZ = gzip.compress(TEXT * 50, mtime=0)


@pytest.mark.parametrize(
    "damaged",
    [
        GZ[: len(GZ) // 2],  # cut short
        GZ[:-8] + bytes([GZ[-8] ^ 1]) + GZ[-7:],  # a wrong checksum
        GZ + b"<html>",  # something after the end
        b"\x1f\x8b" + b"x" * 100,  # not gzip after the first two bytes
    ],
    ids=["cut short", "bad CRC", "trailing garbage", "junk"],
)
def test_a_damaged_gzip_stream_is_refused(damaged):
    with pytest.raises(eia.EIAError, match=r"^f\.csv\.gz: damaged gzip file \(.+\)$"):
        eia.csv_text(damaged, "f.csv.gz")


def test_gzip_that_unpacks_to_more_than_the_limit_is_refused(monkeypatch):
    # config's limit is 64,000,000 bytes; 1,000 here keeps the test small. Text of exactly
    # that length is still taken.
    monkeypatch.setattr(config, "EIA_MAX_CSV_BYTES", 1000)
    assert len(eia.csv_text(gzip.compress(b"x" * 1000), "f.csv.gz")) == 1000
    bomb = gzip.compress(b"\0" * 10_000_000)  # about 10 kB that unpack to 10 MB
    with pytest.raises(eia.EIAError, match="f.csv.gz: unpacks to more than 1,000 bytes"):
        eia.csv_text(bomb, "f.csv.gz")


def test_text_that_is_not_utf8_is_refused():
    # FF is a byte that UTF-8 never uses, and E9 is how Latin-1 writes an e with an acute
    # accent, which UTF-8 writes in two bytes.
    for data in (b"ERCO,\xff\n", gzip.compress(b"ERCO,\xe9t\xe9\n")):
        with pytest.raises(eia.EIAError, match="f.csv: not UTF-8 text"):
            eia.csv_text(data, "f.csv")


# --- parse_half_year: what is read ------------------------------------------------------------

# In the files of 2026_Jan_Jun used below, hour number i starts at 06:00 UTC on 1 January
# (00:00 Central Standard Time) plus i hours, and North Central's value in it is 10000 + i.


def test_north_central_is_read_by_hour_start_and_the_rest_left_alone():
    series = parse(half_year(2026, "Jan_Jun", 48))
    assert series.name == "operational"
    assert series.dtype == "float64"
    assert series.index.name == "ts_utc"
    # Times in UTC, counted in microseconds: the unit ercot.hour_starts_utc gives too.
    assert str(series.index.dtype) == "datetime64[us, UTC]"
    assert series.index.is_unique and series.index.is_monotonic_increasing
    # The first row ends at 07:00 UTC (01:00 Central), so its hour starts at 06:00.
    assert series.index[0] == utc("2026-01-01 06:00")
    assert list(series) == [10000.0 + i for i in range(48)]  # no other sub-region leaks in
    assert (series.index == pd.date_range("2026-01-01 06:00", periods=48, freq="h", tz="UTC")).all()


def test_an_empty_demand_is_nan():
    series = parse(half_year(2026, "Jan_Jun", 24, blank=frozenset({3, 4})))
    assert series.isna().sum() == 2
    assert pd.isna(series.loc[utc("2026-01-01 09:00")])  # hour 3
    assert series.loc[utc("2026-01-01 11:00")] == 10005


def test_twelve_am_is_midnight_and_twelve_pm_is_noon():
    lines = half_year(2026, "Jan_Jun", 24)
    # Hour 5 ends at 12:00 UTC (noon) and hour 17 at 00:00 UTC on 2 January (midnight).
    assert lines[line_of(lines, 5) - 1].endswith(",01/01/2026 12:00:00 PM")
    assert lines[line_of(lines, 17) - 1].endswith(",01/02/2026 12:00:00 AM")
    # In Central time hour 11 ends at noon and hour 23 at midnight.
    assert ",01/01/2026 12:00:00 PM," in lines[line_of(lines, 11) - 1]
    assert ",01/02/2026 12:00:00 AM," in lines[line_of(lines, 23) - 1]
    series = parse(lines)
    assert series.loc[utc("2026-01-01 11:00")] == 10005
    assert series.loc[utc("2026-01-01 23:00")] == 10017
    assert series.loc[utc("2026-01-01 17:00")] == 10011
    assert series.loc[utc("2026-01-02 05:00")] == 10023


def test_the_clock_change_days_have_23_and_25_hours():
    # 8 March 2026 skips 02:00 to 03:00; 2 November 2025 has 01:00 to 02:00 twice.
    # 70 days' worth of hours from 1 January end on 12 March, and 127 days' worth from 1 July
    # on 4 November: each file runs a few days past its clock change.
    spring = parse(half_year(2026, "Jan_Jun", 24 * 70))
    autumn = parse(half_year(2025, "Jul_Dec", 24 * 127), 2025, "Jul_Dec")
    for series, day, hours in ((spring, date(2026, 3, 8), 23), (autumn, date(2025, 11, 2), 25)):
        local = series.index.tz_convert("America/Chicago")
        assert (local.date == day).sum() == hours
        assert (series.index[1:] - series.index[:-1] == pd.Timedelta(hours=1)).all()
    # The hour from 01:00 to 02:00 comes twice in autumn, an hour apart in UTC.
    local = autumn.index.tz_convert("America/Chicago")
    repeated = autumn[(local.date == date(2025, 11, 2)) & (local.hour == 1)]
    assert list(repeated.index) == [utc("2025-11-02 06:00"), utc("2025-11-02 07:00")]


def test_zero_and_negative_values_are_kept_as_written():
    # The reader passes them on. It is the comparison that leaves out an hour at 0 or below
    # (config, "The rule for sources_disagree", step 1).
    lines = edited(edited(half_year(2026, "Jan_Jun", 24), 2, DEMAND, "0"), 3, DEMAND, "-7")
    series = parse(lines)
    assert series.loc[utc("2026-01-01 08:00")] == 0.0
    assert series.loc[utc("2026-01-01 09:00")] == -7.0


def test_other_rows_are_left_as_they_are_even_with_odd_values():
    lines = list(half_year(2026, "Jan_Jun", 24))
    lines[1] = lines[1].replace(",-5,", ",12.5,")  # a value that would be refused for NCEN
    assert lines[1].startswith("PNM,") and ",12.5," in lines[1]
    assert len(parse(lines)) == 24


def test_blank_lines_are_skipped_and_gzip_with_a_byte_order_mark_reads_the_same():
    lines = list(half_year(2026, "Jan_Jun", 24))
    expected = parse(lines)
    with_blanks = lines[:10] + ["", "   "] + lines[10:] + [""]
    pd.testing.assert_series_equal(parse(with_blanks), expected)
    bom = gzip.compress(b"\xef\xbb\xbf" + payload(lines), mtime=0)
    got = eia.parse_half_year(bom, 2026, "Jan_Jun", "f.csv.gz", complete=False)
    pd.testing.assert_series_equal(got, expected)


def test_the_header_may_be_quoted_or_not_and_may_have_more_columns():
    lines = list(half_year(2026, "Jan_Jun", 24))
    expected = parse(lines)
    unquoted = [lines[0].replace('"', ""), *lines[1:]]
    pd.testing.assert_series_equal(parse(unquoted), expected)
    wider = [lines[0] + ',"Note"', *(line + ",x" for line in lines[1:])]
    pd.testing.assert_series_equal(parse(wider), expected)


# --- parse_half_year: what is refused, with the line -----------------------------------------

# The first two days of 2026_Jan_Jun, in which the tests below spoil one thing at a time,
# and the name under which parse() hands them over, which starts every message. A line
# number in a message is counted as a text editor counts: the header is line 1, three rows
# of PNM follow, and each hour then takes three lines, North Central's in the middle. So
# North Central's row for hour number i is on line 6 + 3 * i, which is what line_of gives.
LINES = half_year(2026, "Jan_Jun", 48)
NAME = "EIA930_SUBREGION_2026_Jan_Jun.csv"


def refused(lines, match: str, **kwargs) -> None:
    """parse() must refuse `lines` with a message in which the pattern `match` is found."""
    with pytest.raises(eia.EIAError, match=match):
        parse(lines, **kwargs)


# Nine texts that are not a whole number as EIA writes one. Python's int() or float() would
# read the first seven as a number all the same (the fifth is 12 in Arabic-Indic digits).
@pytest.mark.parametrize(
    "demand", ["1_000", " 12", "+12", "12.5", "\u0661\u0662", "1e3", "12 ", "0x1F", "--1"]
)
def test_a_demand_that_is_not_a_whole_number_is_refused_with_its_line(demand):
    line = line_of(LINES, 7)
    refused(edited(LINES, 7, DEMAND, demand), f"^{NAME}: line {line}: Demand \\(MW\\) .* is not a")


# 9,999,999 MW is eia._LARGEST_DEMAND, and 60 characters, the most of a field that a message
# quotes, is eia._MAX_QUOTED; both are written out again here.
@pytest.mark.parametrize("demand", ["9" * 400, "-" + "9" * 400, "10000000", "-10000000"])
def test_a_demand_of_ten_million_mw_or_more_is_refused_with_its_line(demand):
    # float() turns 400 digits into inf without complaining, and no comparison can use inf.
    assert float("9" * 400) == float("inf")
    with pytest.raises(eia.EIAError) as caught:
        parse(edited(LINES, 7, DEMAND, demand))
    shown = repr(demand) if len(demand) <= 60 else repr(demand[:60] + "...")  # never 400 digits
    assert str(caught.value) == (
        f"{NAME}: line {line_of(LINES, 7)}: Demand (MW) {shown} is out of range: it must lie "
        "between -9,999,999 and 9,999,999 MW"
    )


def test_the_range_of_a_demand_is_asked_of_north_central_only():
    lines = edited(edited(LINES, 2, DEMAND, "9999999"), 3, DEMAND, "-9999999")
    lines[1] = lines[1].replace(",-5,", "," + "9" * 400 + ",")  # another balancing authority
    assert lines[1].startswith("PNM,") and "9" * 400 in lines[1]
    series = parse(lines)
    assert series.loc[utc("2026-01-01 08:00")] == 9_999_999.0
    assert series.loc[utc("2026-01-01 09:00")] == -9_999_999.0
    assert series.abs().max() == 9_999_999.0  # nothing of the other row, and no inf


@pytest.mark.parametrize(
    "text",
    [
        "01/01/2026 13:00:00 PM",  # no hour 13 on a 12-hour clock
        "01/01/2026 0:00:00 AM",  # nor an hour 0
        "01/01/2026 7:30:00 AM",  # not on the hour
        "1/1/2026 7:00:00 AM",  # the month and the day without their leading zeros
        "01/01/2026 07:00",  # a 24-hour clock
        "01/01/2026 7:00:00 am",  # small letters
        "02/30/2026 7:00:00 AM",  # no such day
        "\uff10\uff11/01/2026 7:00:00 AM",  # full-width digits
    ],
)
def test_a_time_not_written_as_eia_writes_it_is_refused(text):
    # The time that is right for this row, the first of North Central, is 01/01/2026 7:00:00 AM.
    line = line_of(LINES, 0)
    refused(edited(LINES, 0, UTC_END, text), f"line {line}: UTC Time at End of Hour .* not a time")


@pytest.mark.parametrize(
    "text",
    [
        # In year 1 Python cannot go to Central time, or an hour back: there is no year 0.
        "01/01/0001 12:00:00 AM",
        "01/01/0001 5:00:00 AM",
        "12/31/9999 11:00:00 PM",
        "12/31/2025 11:00:00 PM",  # the year before the half-year
        "01/01/2028 7:00:00 AM",  # two years on
    ],
)
def test_a_utc_time_in_a_year_the_half_year_does_not_touch_is_refused_with_its_line(text):
    # The year may be the half-year's own or the next: in UTC the last hours of a July to
    # December file end on 1 January. Tried in North Central's first row and in a later one.
    for hour in (0, 7):
        where = f"line {line_of(LINES, hour)}: UTC Time at End of Hour '{text}'"
        refused(edited(LINES, hour, UTC_END, text), f"^{NAME}: {where} is not in 2026_Jan_Jun$")


def test_a_local_time_that_is_not_the_utc_time_in_central_time_is_refused():
    lines = edited(LINES, 9, LOCAL_END, "01/01/2026 5:00:00 AM")  # it is 10:00 AM
    refused(lines, f"line {line_of(LINES, 9)}: Local Time at End of Hour '01/01/2026 5:00:00 AM'")


def test_a_data_date_outside_the_half_year_is_refused():
    refused(edited(LINES, 0, DAY, "12/31/2025"), f"line {line_of(LINES, 0)}: Data Date 12/31/2025")
    refused(edited(LINES, 0, DAY, "12/31/2025"), "is not in 2026_Jan_Jun")


def test_a_data_date_that_is_not_the_local_day_on_which_the_hour_starts_is_refused():
    # Hour 18 starts at 00:00 UTC on 2 January, which is 6 PM on 1 January in Central time.
    lines = edited(LINES, 18, DAY, "01/02/2026")
    refused(lines, f"line {line_of(LINES, 18)}: Data Date 01/02/2026, but .* starts on 01/01/2026")
    refused(edited(LINES, 18, DAY, "2026-01-01"), "Data Date '2026-01-01' is not a date such as")


def test_a_row_with_the_wrong_number_of_fields_is_refused_with_its_line():
    lines = list(LINES)
    lines[19] += ",extra"  # not a North Central row: every row is counted
    assert ",COAS," in lines[19]
    # The list counts from 0 and the message from 1, so lines[19] is line 20.
    refused(lines, f"^{NAME}: line 20 has 8 fields, but the header has 7$")
    lines = list(LINES)
    lines[line_of(LINES, 3) - 1] = lines[line_of(LINES, 3) - 1].rsplit(",", 1)[0]
    refused(lines, f"line {line_of(LINES, 3)} has 6 fields")


# The six columns that the reader reads (eia._COLUMNS): all seven of the header but Hour
# Number.
@pytest.mark.parametrize(
    "column",
    [
        "Balancing Authority",
        "Data Date",
        "Sub-Region",
        "Demand (MW)",
        "Local Time at End of Hour",
        "UTC Time at End of Hour",
    ],
)
def test_a_header_without_a_column_that_is_read_is_refused(column):
    lines = [LINES[0].replace(f'"{column}"', '"Something Else"'), *LINES[1:]]
    missing = re.escape(f"columns ['{column}'] are missing from the header")
    refused(lines, f"^{NAME}: line 1: {missing}$")


def test_a_header_naming_a_column_twice_is_refused():
    lines = [LINES[0].replace('"Hour Number"', '"Demand (MW)"'), *LINES[1:]]
    refused(lines, r"line 1: the header names \['Demand \(MW\)'\] more than once")


def test_a_double_quote_out_of_place_is_refused_with_its_line():
    lines = list(LINES)
    lines[30] = lines[30].replace("ERCO,", 'ERCO,"', 1)
    # After the line number comes the wording of Python's csv module, which is not pinned.
    refused(lines, f"^{NAME}: line 31: ")
    # No bytes at all: there is no line to name.
    with pytest.raises(eia.EIAError, match="no header; the file is empty"):
        eia.parse_half_year(b"", 2026, "Jan_Jun", NAME, complete=False)


def test_a_gap_a_repeat_or_a_late_start_is_refused_with_its_line():
    # Without hour 5, the gap shows at the row of hour 6, which is one line further up now.
    lines = list(LINES)
    del lines[line_of(LINES, 5) - 1]
    refused(lines, f"line {line_of(LINES, 6) - 1}: North Central jumps from the hour starting")
    # Hour 5 twice: the second copy sits on the line after the first.
    lines = list(LINES)
    lines.insert(line_of(LINES, 5), lines[line_of(LINES, 5) - 1])
    refused(lines, f"line {line_of(LINES, 5) + 1}: North Central's hour starting .* comes again")
    # Without hour 0, North Central's first row is hour 1, which starts at 07:00 UTC.
    lines = list(LINES)
    del lines[line_of(LINES, 0) - 1]
    refused(lines, "North Central's first row is the hour starting 2026-01-01 07:00 UTC, but")


def test_a_finished_half_year_must_run_to_its_last_hour():
    whole = half_year(2025, "Jul_Dec")
    series = parse(whole, 2025, "Jul_Dec", complete=True)
    assert len(series) == 4417  # 184 days and the extra hour of November
    assert series.index[-1] == utc("2026-01-01 05:00")  # 23:00 Central time on 31 December
    short = whole[:-3]  # the rows of the last hour are gone
    with pytest.raises(eia.EIAError) as caught:
        parse(short, 2025, "Jul_Dec", complete=True)
    assert str(caught.value) == (
        "EIA930_SUBREGION_2025_Jul_Dec.csv: North Central's rows stop at the hour starting "
        "2026-01-01 04:00 UTC, but 2025_Jul_Dec runs to the hour starting 2026-01-01 05:00 UTC, "
        "and only the newest half-year may stop early"
    )
    assert len(parse(short, 2025, "Jul_Dec")) == 4416  # fine for the newest one


def test_a_half_year_without_north_central():
    """Refused once the half-year is over; the newest one is read as an empty series."""
    lines = [line for line in LINES if ",NCEN," not in line]
    refused(lines, "no row for sub-region NCEN of ERCO", complete=True)
    series = parse(lines)
    assert series.empty and series.dtype == "float64" and series.name == "operational"
    assert str(series.index.dtype) == "datetime64[us, UTC]" and series.index.name == "ts_utc"


# --- covers_half_year -------------------------------------------------------------------------


def test_a_half_year_is_final_only_with_a_value_in_its_last_hour():
    hours = hours_in(2025, "Jan_Jun")
    whole = payload(half_year(2025, "Jan_Jun"), gz=True)
    assert eia.covers_half_year(whole, 2025, "Jan_Jun")
    # Rows to the end, but the last day only half published.
    half_done = half_year(2025, "Jan_Jun", blank=frozenset(range(hours - 12, hours)))
    assert not eia.covers_half_year(payload(half_done), 2025, "Jan_Jun")
    assert not eia.covers_half_year(
        payload(half_year(2025, "Jan_Jun", hours - 24)), 2025, "Jan_Jun"
    )
    assert not eia.covers_half_year(whole[:-100], 2025, "Jan_Jun")  # damaged
    assert not eia.covers_half_year(whole, 2025, "Jul_Dec")  # another half-year's file


# --- the file list ----------------------------------------------------------------------------

# The first line of EIA's file list, EIA930_File_List_Meta.csv (config.EIA_FILE_LIST_URL), as
# it was on 4 December 2026: nine column names, each in double quotes.
LIST_HEADER = (
    '"#SURVEY","FILENAME","CONTENT_FILENAME","DESCRIPTION","YEAR","PERIOD","MONTHS",'
    '"LAST_UPDATED","LAST_REVISED"'
)


def list_row(kind: str, year: int, half: str, name: str | None = None) -> str:
    """One row of the file list, in the form of the rows of EIA's own, without quotes.

    `kind` is BALANCE, INTERCHANGE or SUBREGION, the three kinds of file on EIA's
    list; the reader passes over the rows of the first two. `name` puts another file
    name in the row than the one that goes with `kind`, `year` and `half`. The reader
    reads FILENAME, DESCRIPTION, YEAR and MONTHS (eia._LIST_COLUMNS). The other fields
    are only there to give the row its nine fields: the two time stamps at the end are
    written as EIA writes them, and their value plays no part. They are the ones that
    EIA's list of 4 December 2026 gave EIA930_SUBREGION_2019_Jan_Jun.csv, in US Eastern
    time (data/raw/manifest.json has the same instant as that file's Last-Modified).
    """
    name = name or f"EIA930_{kind}_{year}_{half}.csv"
    period = "1" if half == "Jan_Jun" else "2"
    stamp = "12/03/2026 10:41:28"
    return f"EIA-930 OC,{name},{name},{kind},{year},{period},{half},{stamp}.000000,{stamp}.000"


def file_list(halves, *, kinds=("BALANCE", "INTERCHANGE", "SUBREGION"), extra=()) -> bytes:
    """The bytes of a file list: its header, then its rows.

    Each half-year of `halves`, in the order given, gets one row of each kind in
    `kinds`. The rows of `extra` follow as they are.
    """
    lines = [LIST_HEADER]
    for year, half in halves:
        lines += [list_row(kind, year, half) for kind in kinds]
    lines += list(extra)
    return ("\n".join(lines) + "\n").encode()


def every_half_year(first, last):
    """Every (year, half) from `first` to `last`, both included, oldest first."""
    return [
        (y, h) for y in range(first[0], last[0] + 1) for h in eia.HALVES if first <= (y, h) <= last
    ]


# The half-years that had a SUBREGION file on EIA's list on 4 December 2026: 17 of them.
# The first, 2018_Jul_Dec, has no value for North Central, which is why config.EIA_FIRST_YEAR
# is 2019 and a first download fetches the other 16 (DETAILS.md, "Extending the comparison with
# EIA's data"). The list made here has 1 + 17 * 3 = 52 lines.
LISTED = every_half_year((2018, "Jul_Dec"), (2026, "Jul_Dec"))


def test_the_file_list_gives_every_subregion_half_year_oldest_first():
    shuffled = LISTED[5:] + LISTED[:5]
    assert eia.parse_file_list(file_list(shuffled)) == LISTED
    assert len(LISTED) == 17
    assert eia.parse_file_list(file_list(LISTED[1:])) == LISTED[1:]  # 2018 is not needed


# None of these is the name exactly as eia.file_name() writes it. In the first two the year
# still reads as 2019 to Python's int(), which takes the digits of any script.
@pytest.mark.parametrize(
    "name",
    [
        "EIA930_SUBREGION_\uff12\uff10\uff11\uff19_Jan_Jun.csv",  # full-width digits
        "EIA930_SUBREGION_\u0662\u0660\u0661\u0669_Jan_Jun.csv",  # Arabic-Indic digits
        "../EIA930_SUBREGION_2019_Jan_Jun.csv",
        "EIA930_SUBREGION_2019_Jan_Jun.csv ",
        "EIA930_SUBREGION_2019_Jan_Jun.csv.gz",
        "EIA930_SUBREGION_2019_jan_jun.csv",
        "https://example.org/EIA930_SUBREGION_2019_Jan_Jun.csv",
    ],
)
def test_an_odd_name_on_the_file_list_is_refused(name):
    # The row takes the place of the true row for 2019_Jan_Jun, at the end of the list.
    extra = [list_row("SUBREGION", 2019, "Jan_Jun", name)]
    halves = [h for h in LISTED if h != (2019, "Jan_Jun")]
    with pytest.raises(eia.EIAError, match="is not the name of a half-year file"):
        eia.parse_file_list(file_list(halves, extra=extra))


def test_a_file_list_that_does_not_add_up_is_refused():
    def refused(data: bytes, match: str) -> None:
        """parse_file_list must refuse `data` with a message in which `match` is found."""
        with pytest.raises(eia.EIAError, match=match):
            eia.parse_file_list(data)

    # A row added to the 52 lines of the list is line 53.
    short = list_row("SUBREGION", 2027, "Jan_Jun").rsplit(",", 1)[0]
    refused(file_list(LISTED, extra=[short]), "line 53 has 8 fields, but the header has 9")
    # 2020_Jan_Jun is the fourth half-year listed, so its three rows are lines 11 to 13, and
    # the SUBREGION row is the last of them.
    again = list_row("SUBREGION", 2020, "Jan_Jun")
    refused(file_list(LISTED, extra=[again]), r"listed a second time \(first on line 13\)")
    gap = [h for h in LISTED if h != (2021, "Jul_Dec")]
    refused(file_list(gap), "lists half-year files up to 2026_Jul_Dec but not 2021_Jul_Dec$")
    year = list_row("SUBREGION", 2027, "Jan_Jun").replace(",2027,", ",2028,")
    refused(file_list(LISTED, extra=[year]), "listed with YEAR '2028' and MONTHS 'Jan_Jun'")
    months = list_row("SUBREGION", 2027, "Jan_Jun").replace(",Jan_Jun,", ",Jul_Dec,")
    refused(file_list(LISTED, extra=[months]), "listed with YEAR '2027' and MONTHS 'Jul_Dec'")
    refused(file_list(LISTED, kinds=("BALANCE", "INTERCHANGE")), "lists no SUBREGION file")
    no_months = file_list(LISTED).replace(b'"MONTHS"', b'"PERIODS"', 1)
    refused(no_months, r"columns \['MONTHS'\] are missing from the header")
    # The client undoes gzip on the way, so the reader of the list takes text only.
    refused(gzip.compress(file_list(LISTED)), "not UTF-8 text")


def test_a_gap_on_the_file_list_is_named_but_never_listed_in_full():
    # From 2027_Jan_Jun to 9999_Jan_Jun, 15,945 half-years are missing. The message names
    # the first five and counts the other 15,940.
    far = [*LISTED, (9999, "Jul_Dec")]
    with pytest.raises(eia.EIAError, match=r"but not 2027_Jan_Jun, .* and 15,940 more$"):
        eia.parse_file_list(file_list(far))


# --- reading the folder -----------------------------------------------------------------------


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """Where data/raw/eia goes, in pytest's temporary folder, with EIA's first year at 2025.

    Moving the first year keeps the files few. The folder itself is not made here: put()
    makes it, and one test reads it while it is not there.
    """
    monkeypatch.setattr(config, "EIA_FIRST_YEAR", 2025)
    return tmp_path / "raw" / "eia"


def put(folder: Path, year: int, half: str, lines, *, gz=True, name=None) -> Path:
    """Write `lines` as the file of a half-year, in its folder <year>_<half> under `folder`.

    As the downloader keeps it: gzip-compressed and named .csv.gz, or with `gz` false as
    plain text named .csv. `name` gives the file another name, whatever its bytes.
    """
    path = folder / f"{year}_{half}" / (name or eia.file_name(year, half) + (".gz" if gz else ""))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload(lines, gz=gz))
    return path


def three_half_years(folder: Path) -> None:
    """Fill `folder` as a download would: two finished half-years and the start of a third.

    2025_Jan_Jun is whole and gzip-compressed, 2025_Jul_Dec whole and uncompressed, and
    2026_Jan_Jun has its first 100 hours.
    """
    put(folder, 2025, "Jan_Jun", half_year(2025, "Jan_Jun"))
    put(folder, 2025, "Jul_Dec", half_year(2025, "Jul_Dec"), gz=False)
    put(folder, 2026, "Jan_Jun", half_year(2026, "Jan_Jun", 100))  # the newest, still growing


def test_every_half_year_on_disk_is_read_into_one_series(folder):
    three_half_years(folder)
    series = eia.read_operational(folder)
    assert len(series) == hours_in(2025, "Jan_Jun") + hours_in(2025, "Jul_Dec") + 100
    assert series.index[0] == utc("2025-01-01 06:00")
    assert series.index[-1] == utc("2026-01-01 06:00") + pd.Timedelta(hours=99)
    assert (series.index[1:] - series.index[:-1] == pd.Timedelta(hours=1)).all()
    assert series.index.is_unique and series.index.name == "ts_utc"
    assert series.name == "operational" and series.dtype == "float64"
    # 00:00 Central Daylight Time on 1 July is 05:00 UTC.
    assert series.loc[utc("2025-07-01 05:00")] == 10000  # the first hour of the second file


def test_the_default_folder_is_the_one_config_names_when_called(folder, monkeypatch):
    three_half_years(folder)
    monkeypatch.setattr(config, "RAW_EIA_DIR", folder)
    pd.testing.assert_series_equal(eia.read_operational(), eia.read_operational(folder))


def test_no_eia_files_says_how_to_get_them(folder):
    expected = (
        f"no EIA files under {folder}; run `uv run dfwload download --only eia` first (or "
        "use `uv run dfwload compare --from-table`)"
    )
    with pytest.raises(eia.EIAError) as caught:
        eia.read_operational(folder)  # no folder at all
    assert str(caught.value) == expected
    folder.mkdir(parents=True)
    with pytest.raises(eia.EIAError) as caught:
        eia.read_operational(folder)  # an empty one
    assert str(caught.value) == expected


# The command that the refusals below give for a half-year of 2025, as they print it.
FETCH_2025 = "`uv run dfwload download --only eia --years 2025`"
JUL_DEC = "EIA930_SUBREGION_2025_Jul_Dec.csv"  # the uncompressed copy of three_half_years


def refusal(folder: Path) -> str:
    """What read_operational says when it refuses `folder`."""
    with pytest.raises(eia.EIAError) as caught:
        eia.read_operational(folder)
    return str(caught.value)


def test_both_copies_in_a_folder_are_refused_with_which_one_to_delete(folder):
    three_half_years(folder)
    put(folder, 2025, "Jul_Dec", half_year(2025, "Jul_Dec"))  # now as .csv.gz beside the .csv
    assert refusal(folder) == (
        f"{folder / '2025_Jul_Dec'}: holds 2 files, but must hold only {JUL_DEC}.gz or {JUL_DEC}; "
        "delete the one that data/raw/manifest.json does not list"
    )


def test_other_files_in_a_half_year_folder_are_named_to_be_moved_out(folder):
    three_half_years(folder)
    inside = folder / "2025_Jul_Dec"
    # The settings file that Windows may put in a folder, and a second download.
    (inside / "desktop.ini").write_bytes(b"[.ShellClassInfo]\n")
    (inside / "a second download.csv").write_bytes(b"x")
    (inside / "old").mkdir()  # a folder in there is not counted
    held = f"{inside}: holds 3 files, but must hold only {JUL_DEC}.gz or {JUL_DEC}"
    assert refusal(folder) == f"{held}; move a second download.csv, desktop.ini out of it"
    # Without the half-year's own file the folder is empty once they are out: fetch it then.
    (inside / JUL_DEC).unlink()
    assert refusal(folder) == (
        f"{inside}: holds 2 files, but must hold only {JUL_DEC}.gz or {JUL_DEC}; move a second "
        f"download.csv, desktop.ini out of it, then run {FETCH_2025}"
    )
    # Many files are counted, and only the first few named.
    for n in range(6):
        (inside / f"note {n}.txt").write_bytes(b"x")
    named = "a second download.csv, desktop.ini, note 0.txt, note 1.txt, note 2.txt and 3 more"
    assert refusal(folder).endswith(f"; move {named} out of it, then run {FETCH_2025}")
    assert ": holds 8 files, but must hold only " in refusal(folder)


def test_an_empty_half_year_folder_is_refused_with_the_command_that_fills_it(folder):
    three_half_years(folder)
    for path in (folder / "2025_Jul_Dec").iterdir():
        path.unlink()
    assert refusal(folder) == (
        f"{folder / '2025_Jul_Dec'}: holds no file; run {FETCH_2025}, or delete the folder if "
        "EIA has not published 2025_Jul_Dec yet"
    )


def test_an_empty_folder_for_a_new_half_year_is_named_before_any_file_is_blamed(folder):
    # With 2026_Jul_Dec there, 2026_Jan_Jun is no longer the newest and its file, which stops
    # early, is not whole. But what is wrong is the empty folder, so that is what is named.
    three_half_years(folder)
    (folder / "2026_Jul_Dec").mkdir()
    assert refusal(folder) == (
        f"{folder / '2026_Jul_Dec'}: holds no file; run `uv run dfwload download --only eia "
        "--years 2026`, or delete the folder if EIA has not published 2026_Jul_Dec yet"
    )


@pytest.mark.parametrize(
    ("gz", "name", "problem"),
    [
        (
            False,
            "EIA930_SUBREGION_2025_Jul_Dec.csv.gz",
            "is not gzip-compressed, but its name ends",
        ),
        (
            True,
            "EIA930_SUBREGION_2025_Jul_Dec.csv",
            "is gzip-compressed, but its name does not end",
        ),
    ],
)
def test_a_name_that_disagrees_with_the_bytes_is_refused(folder, gz, name, problem):
    three_half_years(folder)
    (folder / "2025_Jul_Dec" / "EIA930_SUBREGION_2025_Jul_Dec.csv").unlink()
    put(folder, 2025, "Jul_Dec", half_year(2025, "Jul_Dec"), gz=gz, name=name)
    with pytest.raises(eia.EIAError, match=f"{name}: the file {problem} in .gz; fetch it again"):
        eia.read_operational(folder)


@pytest.mark.parametrize(
    "copy",
    [
        "EIA930_SUBREGION_2025_Jan_Jun (1).csv.gz",  # what a browser calls a second download
        "EIA930_SUBREGION_2025_Jan_Jun.CSV.GZ",
        "EIA930_SUBREGION_2025_Jan_Jun.csv.gz.part",
        "EIA930_SUBREGION_2025_Jul_Dec.csv.gz",  # another half-year's file
    ],
)
def test_a_file_under_another_name_is_refused_with_what_to_do(folder, copy):
    path = put(folder, 2025, "Jan_Jun", half_year(2025, "Jan_Jun"), name=copy)
    name = "EIA930_SUBREGION_2025_Jan_Jun.csv"
    assert refusal(folder) == (
        f"{path}: the file in this folder must be named {name}.gz (or {name}, if it is not "
        f"gzip-compressed); rename it, or delete it and run {FETCH_2025}"
    )


def test_a_file_that_the_system_will_not_let_be_read_is_refused_by_name(folder, monkeypatch):
    three_half_years(folder)
    locked = folder / "2025_Jul_Dec" / JUL_DEC
    real = Path.read_bytes

    def read_bytes(self):
        """Path.read_bytes, but the locked file cannot be read."""
        # 13 is the error number that goes with "Permission denied" (errno.EACCES).
        if self == locked:  # as Windows answers while another program holds the file
            raise PermissionError(13, "Permission denied", str(self))
        return real(self)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    assert refusal(folder) == (
        f"{locked} could not be read (Permission denied); another program may have it open. "
        "Close it and run the same command again."
    )


def test_a_missing_half_year_is_refused_with_the_command_that_fetches_it(folder):
    put(folder, 2025, "Jan_Jun", half_year(2025, "Jan_Jun"))
    put(folder, 2026, "Jan_Jun", half_year(2026, "Jan_Jun", 100))
    with pytest.raises(eia.EIAError) as caught:
        eia.read_operational(folder)
    assert str(caught.value) == (
        f"the EIA files for 2025_Jul_Dec are missing under {folder}; run "
        "`uv run dfwload download --only eia --years 2025`"
    )


def test_older_and_stray_folders_and_files_are_left_alone(folder):
    three_half_years(folder)
    put(folder, 2024, "Jul_Dec", ["not even a header"])  # before EIA_FIRST_YEAR
    (folder / "2024_jan_jun").mkdir()  # before it too, so its small letters do not matter
    (folder / "notes").mkdir()
    (folder / "notes" / "a.txt").write_bytes(b"x")
    (folder / "2026_Jul-Dec").mkdir()
    (folder / "2026_Jul_Dec.txt").write_bytes(b"x")
    (folder / "2026_Jul_Dec_old").mkdir()
    hours = hours_in(2025, "Jan_Jun") + hours_in(2025, "Jul_Dec") + 100
    assert len(eia.read_operational(folder)) == hours


@pytest.mark.parametrize("name", ["2025_jul_dec", "2025_JUL_DEC", "2025_Jul_dec"])
def test_a_half_year_folder_with_other_capital_letters_is_refused_not_skipped(folder, name):
    # On Windows the downloader finds 2025_jul_dec when it looks for 2025_Jul_Dec and saves
    # into it. Skipped here, the half-year would count as missing though it is on disk, or,
    # as the newest one, drop out of the comparison without a word.
    three_half_years(folder)
    (folder / "2025_Jul_Dec").rename(folder / name)
    assert {path.name for path in folder.iterdir()} == {"2025_Jan_Jun", name, "2026_Jan_Jun"}
    assert refusal(folder) == (
        f"{folder / name}: rename this folder to 2025_Jul_Dec (the capital letters in its name "
        "matter)"
    )
    # The same for the newest half-year, which no gap would give away.
    (folder / name).rename(folder / "2025_Jul_Dec")
    (folder / "2026_Jan_Jun").rename(folder / "2026_jan_jun")
    assert refusal(folder) == (
        f"{folder / '2026_jan_jun'}: rename this folder to 2026_Jan_Jun (the capital letters in "
        "its name matter)"
    )


def test_only_the_newest_half_year_may_be_incomplete(folder):
    put(folder, 2025, "Jan_Jun", half_year(2025, "Jan_Jun", 200))
    assert len(eia.read_operational(folder)) == 200  # the newest: fine
    put(folder, 2025, "Jul_Dec", half_year(2025, "Jul_Dec", 24))
    # EIA has finished that half-year since, so the refusal says how to get the whole file.
    # The last of its 200 hours, hour number 199, starts 8 days and 7 hours after 06:00 UTC
    # on 1 January 2025.
    assert refusal(folder) == (
        "EIA930_SUBREGION_2025_Jan_Jun.csv.gz: North Central's rows stop at the hour starting "
        "2025-01-09 13:00 UTC, but 2025_Jan_Jun runs to the hour starting 2025-07-01 04:00 UTC, "
        f"and only the newest half-year may stop early; fetch it again with {FETCH_2025}"
    )


def test_a_file_that_cannot_be_parsed_is_refused_with_the_command_that_fetches_it(folder):
    three_half_years(folder)
    (folder / "2025_Jul_Dec" / JUL_DEC).write_bytes(b"")
    assert refusal(folder) == (
        f"{JUL_DEC}: no header; the file is empty; fetch it again with {FETCH_2025}"
    )
    three_half_years(folder)  # whole again
    newest = folder / "2026_Jan_Jun" / "EIA930_SUBREGION_2026_Jan_Jun.csv.gz"
    newest.write_bytes(newest.read_bytes()[:-20])  # the newest file is given the advice too
    assert refusal(folder) == (
        "EIA930_SUBREGION_2026_Jan_Jun.csv.gz: damaged gzip file (its data stops short); fetch "
        "it again with `uv run dfwload download --only eia --years 2026`"
    )


def test_hours_twice_or_out_of_order_across_files_are_refused_with_what_to_run(folder, monkeypatch):
    # No file read by parse_half_year can bring this about, as each is held to its own
    # half-year; the check is there in case that ever stops being so.
    three_half_years(folder)
    same = parse(half_year(2026, "Jan_Jun", 48))
    monkeypatch.setattr(eia, "parse_half_year", lambda *args, **kwargs: same)
    assert refusal(folder) == (
        f"the EIA files under {folder} hold an hour twice or out of order; fetch them again "
        "with `uv run dfwload download --only eia --force`"
    )


def test_a_newest_half_year_without_north_central_yet_adds_nothing(folder):
    put(folder, 2025, "Jan_Jun", half_year(2025, "Jan_Jun"))
    put(folder, 2025, "Jul_Dec", [HEADER])
    series = eia.read_operational(folder)
    assert len(series) == hours_in(2025, "Jan_Jun") and series.index[-1] == utc("2025-07-01 04:00")
