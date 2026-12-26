# Copyright (c) 2026 Esad Kopru
# SPDX-License-Identifier: MIT
"""ERCOT archive files: label rules, time by position, and what gets refused.

The sheets here are synthetic but built the way the real files are written,
with labels generated day by day from the rules seen in those files, not by the
code under test. Every load cell holds its own row number, so a value says
which row it came from and a shifted row cannot hide. The download tests at
the end serve the same sheets as real .xlsx workbooks, because the downloader
reads a new file in full before it stores it.

These are the tests of dfwload.ercot, the reader of the yearly files, and of
download.find_archive_links, download.download_ercot and download.read_manifest,
which fetch them and keep track of them (DETAILS.md, "Time" and "Getting and
refreshing the data"). They need nothing in data/ and reach no site: the sheets
are made in memory, the downloads are answered by FakeClient and written under
pytest's tmp_path, and no test is skipped. To run them alone:
`uv run pytest tests/test_ercot.py`.

Taken from ERCOT's own files, the copies in data/raw/ercot (fetched on 4
December 2026, as data/raw/manifest.json records): the two header rows, the way
each of the two eras labels its hours (the labels of six days of 2016 and 2021
are pinned below as those files have them), and the oddities named in the
comments (date cells a few milliseconds off the hour in 2012 to 2016, a date
cell in 2022, an hour without values in 2016, zones that do not add up in 2021,
empty rows at the end of 2025). Taken from data/raw/manifest.json: the
addresses of the yearly files from 2012 on, and the Last-Modified date of the
2026 file. The load values, the ETags and the address a file moves to are made
up. The figures that the tests expect (hours, sheet rows, counts) follow from
the calendar and from how the sheets are built here, and the comments beside
them say how.
"""

from __future__ import annotations

import functools
import hashlib
import io
import itertools
import json
import os
import shutil
import struct
import tracemalloc
import zipfile
from datetime import date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dfwload import build, config, download, ercot

# Any warning fails the test that triggers it.
pytestmark = pytest.mark.filterwarnings("error")

# The header rows of the two eras, without the last column, ERCOT (the total), which sheet()
# and workbook_zip() add. The first is that of the 2017 and 2021 to 2026 files (those of
# 2018 to 2020 spell the time column HourEnding), the second that of the 2012 to 2016 files.
# config.ERCOT_COLUMN_ALIASES and config.ERCOT_TIME_HEADERS list every spelling.
TEXT_HEADERS = ["Hour Ending", "COAST", "EAST", "FWEST", "NORTH", "NCENT", "SOUTH", "SCENT", "WEST"]
EXCEL_HEADERS = [
    "Hour_End",
    "COAST",
    "EAST",
    "FAR_WEST",
    "NORTH",
    "NORTH_C",
    "SOUTHERN",
    "SOUTH_C",
    "WEST",
]
# The days on which US clocks changed in the years used below: the second Sunday of March
# and the first Sunday of November. They are written out, not asked of a time-zone library,
# so that the labels made here do not rest on the conversion they are there to check. (The
# zone America/Chicago of Python's zoneinfo changes on the same days.)
SPRING = {
    2016: date(2016, 3, 13),
    2021: date(2021, 3, 14),
    2024: date(2024, 3, 10),
    2025: date(2025, 3, 9),
    2026: date(2026, 3, 8),
}
AUTUMN = {
    2016: date(2016, 11, 6),
    2021: date(2021, 11, 7),
    2024: date(2024, 11, 3),
    2025: date(2025, 11, 2),
    2026: date(2026, 11, 1),
}


def utc(text: str) -> pd.Timestamp:
    """The UTC instant that `text` names, such as 2021-01-01 06:00."""
    return pd.Timestamp(text, tz="UTC")


def text_labels(year: int) -> list[str]:
    """Hour labels of a whole year as the 2017+ files write them.

    A label is the hour on the Central clock at which its hour starts, plus one, written
    MM/DD/YYYY HH:00 with the date of that start, so the hours of a day run from 01:00 to
    24:00. That is the END of the hour on the clock, except for the hour that starts at
    01:00 on the spring day: it ends at 03:00 and is labelled 02:00.
    """
    labels = []
    day = date(year, 1, 1)
    while day.year == year:
        for hour in range(1, 25):
            if day == SPRING[year] and hour == 3:
                continue  # no hour starts at 02:00, which the clock skips: no label 03:00
            labels.append(f"{day:%m/%d/%Y} {hour:02d}:00")
            if day == AUTUMN[year] and hour == 2:
                labels.append(f"{day:%m/%d/%Y} 02:00 DST")  # 01:00 to 02:00 happens twice
        day += timedelta(days=1)
    return labels


def excel_cells(year: int) -> list[datetime]:
    """Date cells of a whole year as the 2002-2016 files hold them, noise included."""
    cells = []
    day = date(year, 1, 1)
    while day.year == year:
        for hour in range(1, 25):
            if day == SPRING[year] and hour == 2:
                continue  # these files label the spring hours 01:00, 03:00, 04:00
            cell = datetime.combine(day, time()) + timedelta(hours=hour)  # hour 24 = next 00:00
            cells.append(cell)
            if day == AUTUMN[year] and hour == 2:
                cells.append(cell)  # the repeated hour gets the very same label
        day += timedelta(days=1)
    # Excel stores times as fractions of a day; the real cells sit up to 3 ms off the hour:
    # in the files of 2012 to 2016 a third of them 3 ms after it, a third 3 ms before it and
    # a third on it.
    return [cell + timedelta(milliseconds=(3, -3, 0)[i % 3]) for i, cell in enumerate(cells)]


def sheet(headers: list[str], labels: list) -> pd.DataFrame:
    """A sheet as pandas.read_excel returns it; every zone cell holds its row number."""
    rows = np.arange(len(labels), dtype="float64")
    table = pd.DataFrame({headers[0]: pd.Series(labels)})
    for header in headers[1:]:
        table[header] = rows
    table["ERCOT"] = rows * 8  # the total: what the eight zones add up to
    return table


def labels_on(expected_labels, year: int, day: str) -> list:
    """What the module expects the labels of one local day to be."""
    starts = ercot.hour_starts_utc(year, ercot.hours_in_local_year(year))
    on_day = starts.tz_convert(config.LOCAL_TZ).strftime("%Y-%m-%d") == day
    return list(expected_labels(starts)[on_day])


# --- the calendar -----------------------------------------------------------------------


def test_a_local_year_has_8760_or_8784_hours():
    # The hour lost in spring and the hour gained in autumn cancel out. 365 days of 24 hours
    # are 8,760; 2016 and 2024 are leap years, with 24 hours more.
    assert ercot.hours_in_local_year(2021) == 8760
    assert ercot.hours_in_local_year(2016) == 8784
    assert ercot.hours_in_local_year(2024) == 8784


def test_hours_are_counted_from_local_midnight_on_1_january():
    starts = ercot.hour_starts_utc(2021, 3)
    # Midnight Central Standard Time is 06:00 UTC.
    assert list(starts) == [
        utc("2021-01-01 06:00"),
        utc("2021-01-01 07:00"),
        utc("2021-01-01 08:00"),
    ]
    assert str(starts.dtype) == "datetime64[us, UTC]"


# --- label rules, against labels copied from real files -----------------------------------

# The labels expected below are those that ERCOT's own 2021 file (text labels) and 2016 file
# (date cells, rounded to the minute) have on these days: an ordinary day, the day the clock
# goes forward and the day it goes back. To see them again, read the file in
# data/raw/ercot/2021 or data/raw/ercot/2016 (a zip that holds one workbook) with
# ercot.workbook_bytes and ercot.read_first_sheet.


def test_text_era_normal_day_runs_from_0100_to_2400():
    labels = labels_on(ercot.expected_text_labels, 2021, "2021-06-15")
    assert labels == [f"06/15/2021 {hour:02d}:00" for hour in range(1, 25)]
    assert labels[-1] == "06/15/2021 24:00"  # the last hour belongs to the day it started on


def test_text_era_spring_day_has_no_0300():
    labels = labels_on(ercot.expected_text_labels, 2021, "2021-03-14")
    assert len(labels) == 23
    assert labels[:4] == [
        "03/14/2021 01:00",
        "03/14/2021 02:00",
        "03/14/2021 04:00",
        "03/14/2021 05:00",
    ]


def test_text_era_autumn_day_marks_the_second_repeated_hour():
    labels = labels_on(ercot.expected_text_labels, 2021, "2021-11-07")
    assert len(labels) == 25
    assert labels[:4] == [
        "11/07/2021 01:00",
        "11/07/2021 02:00",
        "11/07/2021 02:00 DST",
        "11/07/2021 03:00",
    ]


def test_excel_era_normal_day_ends_at_midnight_of_the_next_day():
    labels = labels_on(ercot.expected_excel_labels, 2016, "2016-06-15")
    assert len(labels) == 24
    assert labels[0] == pd.Timestamp("2016-06-15 01:00")
    assert labels[-1] == pd.Timestamp("2016-06-16 00:00")  # this era has no "24:00"


def test_excel_era_spring_day_has_no_0200():
    labels = labels_on(ercot.expected_excel_labels, 2016, "2016-03-13")
    assert len(labels) == 23
    assert labels[:3] == [
        pd.Timestamp("2016-03-13 01:00"),
        pd.Timestamp("2016-03-13 03:00"),
        pd.Timestamp("2016-03-13 04:00"),
    ]


def test_excel_era_autumn_day_repeats_0200_without_a_mark():
    labels = labels_on(ercot.expected_excel_labels, 2016, "2016-11-06")
    assert len(labels) == 25
    assert labels[:4] == [
        pd.Timestamp("2016-11-06 01:00"),
        pd.Timestamp("2016-11-06 02:00"),
        pd.Timestamp("2016-11-06 02:00"),
        pd.Timestamp("2016-11-06 03:00"),
    ]


# --- whole years: time comes from the row's position ----------------------------------------


def test_text_era_year_gets_its_times_from_row_positions():
    labels = text_labels(2021)
    loads = ercot.parse_year(sheet(TEXT_HEADERS, labels), 2021, "y2021.zip", complete=True)

    assert list(loads.columns) == ["ts_utc", *config.ZONES, "ercot"]
    assert len(loads) == 8760
    assert (loads["ts_utc"].diff().dropna() == pd.Timedelta(hours=1)).all()
    assert (loads["north_central"] == np.arange(8760)).all()  # no row moved
    assert (loads.dtypes.iloc[1:] == "float64").all()

    start_of = dict(zip(labels, loads["ts_utc"], strict=True))
    assert start_of["01/01/2021 01:00"] == utc("2021-01-01 06:00")  # 00:00 CST
    assert start_of["01/01/2021 24:00"] == utc("2021-01-02 05:00")  # 23:00 CST, same day
    assert start_of["03/14/2021 02:00"] == utc("2021-03-14 07:00")  # 01:00 CST
    assert start_of["03/14/2021 04:00"] == utc("2021-03-14 08:00")  # 03:00 CDT, the next hour
    assert start_of["11/07/2021 02:00"] == utc("2021-11-07 06:00")  # 01:00 CDT
    assert start_of["11/07/2021 02:00 DST"] == utc("2021-11-07 07:00")  # 01:00 CST, an hour later
    assert start_of["11/07/2021 03:00"] == utc("2021-11-07 08:00")


def test_excel_era_year_parses_despite_millisecond_noise():
    cells = excel_cells(2016)
    assert cells[0].microsecond == 3000 and cells[1].second == 59  # the noise is really there
    loads = ercot.parse_year(sheet(EXCEL_HEADERS, cells), 2016, "y2016.xls", complete=True)

    assert len(loads) == 8784
    assert (loads["north_central"] == np.arange(8784)).all()
    exact = [pd.Timestamp(cell).round("min") for cell in cells]
    first = exact.index
    assert loads["ts_utc"][first(pd.Timestamp("2016-01-01 01:00"))] == utc("2016-01-01 06:00")
    # Hour 24 is written as midnight of the next day and still starts at 23:00.
    assert loads["ts_utc"][first(pd.Timestamp("2016-01-02 00:00"))] == utc("2016-01-02 05:00")
    # Spring: the hour labelled 03:00 started at 01:00 standard time.
    assert loads["ts_utc"][first(pd.Timestamp("2016-03-13 03:00"))] == utc("2016-03-13 07:00")
    # Autumn: two rows read 02:00; the first is daylight time, the second standard time.
    repeated = first(pd.Timestamp("2016-11-06 02:00"))
    assert exact[repeated + 1] == exact[repeated]
    assert loads["ts_utc"][repeated] == utc("2016-11-06 06:00")
    assert loads["ts_utc"][repeated + 1] == utc("2016-11-06 07:00")


def test_a_date_cell_inside_a_text_column_is_checked_like_any_label():
    # The real 2022 file has one such cell, 2022-12-01 01:00 on sheet row 8018. Here: an
    # ordinary hour and an hour 24.
    labels: list = text_labels(2021)
    labels[labels.index("12/01/2021 01:00")] = datetime(2021, 12, 1, 1, 0)
    labels[labels.index("12/01/2021 24:00")] = datetime(2021, 12, 2, 0, 0)
    loads = ercot.parse_year(sheet(TEXT_HEADERS, labels), 2021, "y2021.zip", complete=True)
    assert len(loads) == 8760

    labels[labels.index("12/05/2021 07:00")] = datetime(2021, 12, 5, 8, 0)  # an hour off
    with pytest.raises(ercot.ArchiveError, match="disagree"):
        ercot.parse_year(sheet(TEXT_HEADERS, labels), 2021, "y2021.zip", complete=True)


def test_the_newest_year_may_stop_early():
    labels = text_labels(2021)[:1000]
    loads = ercot.parse_year(sheet(TEXT_HEADERS, labels), 2021, "y2021.zip", complete=False)
    assert len(loads) == 1000
    assert loads["ts_utc"].iloc[-1] == utc("2021-01-01 06:00") + pd.Timedelta(hours=999)


# --- what gets refused ----------------------------------------------------------------------

# A message counts sheet rows as a spreadsheet program does: the header is row 1, so the
# label at index i of a list made here is on sheet row i + 2.


def test_a_finished_year_that_stops_early_is_refused():
    labels = text_labels(2021)[:-1]
    with pytest.raises(ercot.ArchiveError) as caught:
        ercot.parse_year(sheet(TEXT_HEADERS, labels), 2021, "y2021.zip", complete=True)
    # The fact and nothing else. The build reads this about a copy on disk and the
    # downloader about a file it has just fetched, so no advice would be right for both.
    assert str(caught.value) == (
        "y2021.zip: 8759 hourly rows, but 2021 has 8760 hours and only the newest year "
        "may be incomplete"
    )


@pytest.mark.parametrize("complete", [True, False])
def test_more_rows_than_the_year_has_hours_is_refused_for_every_year(complete):
    labels = [*text_labels(2021), "01/01/2022 01:00"]
    with pytest.raises(ercot.ArchiveError) as caught:
        ercot.parse_year(sheet(TEXT_HEADERS, labels), 2021, "y2021.zip", complete=complete)
    assert str(caught.value) == "y2021.zip: 8761 hourly rows; 2021 has 8760 hours"


def test_a_label_that_disagrees_with_its_position_names_file_and_row():
    labels = text_labels(2021)
    labels[10] = "01/01/2021 12:00"  # row 11 of the data is hour 11, on sheet row 12
    with pytest.raises(ercot.ArchiveError) as caught:
        ercot.parse_year(sheet(TEXT_HEADERS, labels), 2021, "y2021.zip", complete=True)
    message = str(caught.value)
    assert message.startswith("y2021.zip: 1 label(s) disagree")
    assert "sheet row 12 reads '01/01/2021 12:00'" in message
    assert "should read '01/01/2021 11:00'" in message


def test_a_dropped_row_is_caught_at_the_first_label_after_it():
    labels = text_labels(2021)[:2000]
    del labels[500]
    with pytest.raises(ercot.ArchiveError, match="sheet row 502 "):
        ercot.parse_year(sheet(TEXT_HEADERS, labels), 2021, "y2021.zip", complete=False)


def test_the_marked_autumn_hour_must_be_the_second_one():
    labels = text_labels(2021)
    first, second = labels.index("11/07/2021 02:00"), labels.index("11/07/2021 02:00 DST")
    labels[first], labels[second] = labels[second], labels[first]
    with pytest.raises(ercot.ArchiveError, match=r"2 label\(s\) disagree"):
        ercot.parse_year(sheet(TEXT_HEADERS, labels), 2021, "y2021.zip", complete=True)


def test_an_excel_era_label_that_is_an_hour_off_is_refused():
    cells = excel_cells(2016)
    cells[40] += timedelta(hours=1)
    with pytest.raises(ercot.ArchiveError, match="sheet row 42 "):
        ercot.parse_year(sheet(EXCEL_HEADERS, cells), 2016, "y2016.xls", complete=True)


def test_a_row_with_a_label_and_no_values_stays_as_a_missing_hour():
    # Hour 24 of 6 Nov 2016 looks like this in the real file (sheet row 7465 there).
    table = sheet(EXCEL_HEADERS, excel_cells(2016))
    table.loc[7000, table.columns[1:]] = np.nan
    loads = ercot.parse_year(table, 2016, "y2016.xls", complete=True)
    assert len(loads) == 8784
    assert loads.loc[7000, list(ercot.VALUE_COLUMNS)].isna().all()
    assert loads.loc[6999, "north_central"] == 6999 and loads.loc[7001, "north_central"] == 7001


def test_rows_with_no_label_at_all_are_padding_and_are_dropped():
    # The real 2025 file has 23 rows of empty cells after its last hour (sheet rows 8762 to
    # 8784). The reader used here does not hand them on; any that reach parse_year go.
    table = sheet(TEXT_HEADERS, [*text_labels(2021), None, None])
    table.loc[8760:, table.columns[1:]] = np.nan
    loads = ercot.parse_year(table, 2021, "y2021.zip", complete=True)
    assert len(loads) == 8760


def test_values_without_a_label_are_refused():
    table = sheet(TEXT_HEADERS, [*text_labels(2021)[:100], None])
    with pytest.raises(ercot.ArchiveError, match="sheet row 102 has load values but no hour"):
        ercot.parse_year(table, 2021, "y2021.zip", complete=False)


def test_a_sheet_without_all_nine_load_columns_is_refused():
    table = sheet(TEXT_HEADERS, text_labels(2021)[:24]).drop(columns="NCENT")
    with pytest.raises(ercot.ArchiveError, match="expected one column for each"):
        ercot.parse_year(table, 2021, "y2021.zip", complete=False)


def test_an_unknown_column_is_refused_only_if_it_holds_data():
    table = sheet(TEXT_HEADERS, text_labels(2021)[:24])
    # pandas names a column without a header "Unnamed: " and its place: 10 is after ERCOT.
    table["Unnamed: 10"] = np.nan
    assert len(ercot.parse_year(table, 2021, "y2021.zip", complete=False)) == 24
    table["Unnamed: 10"] = 1.0
    with pytest.raises(ercot.ArchiveError, match="unexpected column 'Unnamed: 10'"):
        ercot.parse_year(table, 2021, "y2021.zip", complete=False)


def test_text_in_a_load_cell_is_refused_with_its_row_and_column():
    table = sheet(TEXT_HEADERS, text_labels(2021)[:24]).astype({"NCENT": object})
    table.loc[5, "NCENT"] = "n/a"
    with pytest.raises(ercot.ArchiveError, match="sheet row 7, column north_central: 'n/a'"):
        ercot.parse_year(table, 2021, "y2021.zip", complete=False)


# --- zones against the total ------------------------------------------------------------------


def test_zone_sum_gaps_lists_only_rows_that_do_not_add_up():
    loads = ercot.parse_year(
        sheet(TEXT_HEADERS, text_labels(2021)[:6]), 2021, "y2021.zip", complete=False
    )
    assert ercot.zone_sum_gaps(loads).empty  # eight zones of i each, total 8 i

    loads.loc[2, "ercot"] += 700.0  # the kind of gap seen on 17 and 18 May 2021
    loads.loc[3, "ercot"] += 0.000003  # rounding noise, as in about half the rows of 2021
    loads.loc[4, "north"] = np.nan  # cannot be judged
    gaps = ercot.zone_sum_gaps(loads)
    assert list(gaps["ts_utc"]) == [utc("2021-01-01 08:00")]
    assert gaps["gap_mw"].iloc[0] == pytest.approx(700.0)


# --- the container: bare .xls or a zip with one workbook --------------------------------------

# Not workbooks, only their first bytes: the signature of the old binary .xls file and that
# of a zip (an .xlsx is a zip), by which ercot.workbook_bytes tells them apart, each with a
# few words after it.
XLS = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"old binary workbook"
XLSX = b"PK\x03\x04" + b"new zipped workbook"


def zipped(**members: str | bytes) -> bytes:
    """A zip made in memory that holds `members` (name: content), deflated as ERCOT's are.

    zipfile stamps each member with the time it is written, so the bytes depend on when
    they are made; the tests compare a file only with the bytes it was made from.
    """
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def test_a_bare_xls_file_is_passed_through():
    assert ercot.workbook_bytes(XLS, "y2012.xls") == XLS


def test_the_single_workbook_in_a_zip_is_read_in_memory():
    assert ercot.workbook_bytes(zipped(**{"Native_Load_2021.xlsx": XLSX}), "y2021.zip") == XLSX


def test_a_zip_with_two_members_is_refused():
    payload = zipped(**{"a.xlsx": XLSX, "b.xlsx": XLSX})
    with pytest.raises(ercot.ArchiveError, match="zip holds 2 files"):
        ercot.workbook_bytes(payload, "y2021.zip")


def test_a_zip_member_that_is_not_a_workbook_is_refused():
    with pytest.raises(ercot.ArchiveError, match="not an Excel workbook"):
        ercot.workbook_bytes(zipped(**{"readme.txt": b"hello"}), "y2021.zip")


def test_a_zip_member_of_absurd_size_is_refused_before_unpacking(monkeypatch):
    # config's limit is 50,000,000 bytes; with 10, the 23 bytes of XLSX are too many.
    monkeypatch.setattr(config, "MAX_WORKBOOK_BYTES", 10)
    with pytest.raises(ercot.ArchiveError, match="refusing to unpack"):
        ercot.workbook_bytes(zipped(**{"big.xlsx": XLSX}), "y2021.zip")


def test_a_web_page_is_not_a_workbook():
    with pytest.raises(ercot.ArchiveError, match="neither a zip nor an .xls"):
        ercot.workbook_bytes(b"<!DOCTYPE html><html>Access denied</html>", "y2021.zip")


def test_unreadable_workbook_bytes_raise_an_archive_error():
    with pytest.raises(ercot.ArchiveError, match="cannot be read as an Excel workbook"):
        ercot.read_first_sheet(XLSX, "y2021.zip")


# The numbers in lying_about_its_size and damaged_zip are places of fields in the zip format
# (PKWARE's APPNOTE.TXT, which Python's zipfile follows), in bytes from the start of a record.
# In a member's entry in the central directory, which starts b"PK\x01\x02": 8 the flags, 10
# the method, 20 and 24 the packed and the unpacked size, 28 and 30 the lengths of the name
# and of the extra field, 42 where the member's own header starts, 46 the name. In the end
# record, b"PK\x05\x06": 12 the size of the directory, 16 where it starts. In the member's
# own header, at the start of the file: 26 the length of the name, which starts at 30, with
# the member's data after it.


def lying_about_its_size(content: bytes, claimed: int) -> bytes:
    """A zip whose one member says it unpacks to `claimed` bytes but really holds `content`."""
    payload = bytearray(zipped(**{"big.xlsx": content}))
    central = payload.index(b"PK\x01\x02")  # zipfile takes the sizes from this directory entry
    struct.pack_into("<I", payload, central + 24, claimed)
    return bytes(payload)


def test_a_zip_member_that_lies_about_its_size_is_not_unpacked_in_full(monkeypatch):
    monkeypatch.setattr(config, "MAX_WORKBOOK_BYTES", 1000)
    payload = lying_about_its_size(bytes(5_000_000), claimed=100)  # 5 MB in a 5 kB zip
    tracemalloc.start()
    try:
        with pytest.raises(ercot.ArchiveError, match="y2021.zip: damaged zip file"):
            ercot.workbook_bytes(payload, "y2021.zip")
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 1_000_000  # unpacked in full, the member alone would take 5 MB


# The ways in which zipfile and pandas report damage that the parsers cannot get past.
DAMAGE = [
    "broken deflate stream",
    "flagged as encrypted",
    "unknown method",
    "cut short",
    "no sheet",
    "directory offset raised",
    "bzip2 method",
    "header offset out of reach",
    "name length in the header",
]


def damaged_zip(damage: str) -> bytes:
    """A yearly zip with one workbook in it, damaged in the way named."""
    if damage == "no sheet":
        empty = WORKBOOK_PARTS["xl/workbook.xml"].replace(
            '<sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets>', "<sheets/>"
        )
        return zipped(
            **{"Native_Load.xlsx": zipped(**{**WORKBOOK_PARTS, "xl/workbook.xml": empty})}
        )
    buffer = io.BytesIO()
    stored = damage in ("cut short", "name length in the header")
    method = zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED
    with zipfile.ZipFile(buffer, "w", method) as archive:
        archive.writestr("Native_Load.xlsx", XLSX * 100)
    payload = bytearray(buffer.getvalue())
    central = payload.index(b"PK\x01\x02")  # zipfile takes flags, method and sizes from here
    if damage == "broken deflate stream":
        payload[30 + len("Native_Load.xlsx")] = 0xFF  # a block type that deflate does not have
    elif damage == "flagged as encrypted":
        struct.pack_into("<H", payload, central + 8, 1)
    elif damage == "unknown method":
        struct.pack_into("<H", payload, central + 10, 9)  # Deflate64, which zipfile cannot unpack
    elif damage == "cut short":
        struct.pack_into("<II", payload, central + 20, 10**6, 10**6)  # far more than is there
    elif damage == "directory offset raised":
        # The end record says where the directory starts. Said to start further on, it
        # makes zipfile place the member before the start of the file.
        end = payload.rindex(b"PK\x05\x06")
        (offset,) = struct.unpack_from("<I", payload, end + 16)
        struct.pack_into("<I", payload, end + 16, offset + 0x10000)
    elif damage == "bzip2 method":
        struct.pack_into("<H", payload, central + 10, 12)  # the deflated data goes to bz2
    elif damage == "header offset out of reach":
        # A zip64 field in the directory entry puts the member's header 2**63 bytes in,
        # further than a position in a file can be (zipfile's seek overflows).
        name_length, extra_length = struct.unpack_from("<HH", payload, central + 28)
        extra = struct.pack("<HHQ", 1, 8, 2**63)  # field 1 (zip64), 8 bytes: the offset
        struct.pack_into("<H", payload, central + 30, extra_length + len(extra))
        struct.pack_into("<I", payload, central + 42, 0xFFFFFFFF)  # "see the zip64 field"
        payload[central + 46 + name_length : central + 46 + name_length] = extra
        end = payload.rindex(b"PK\x05\x06")
        (size,) = struct.unpack_from("<I", payload, end + 12)
        struct.pack_into("<I", payload, end + 12, size + len(extra))  # the directory grew
    elif damage == "name length in the header":
        # Said to be 65,535 bytes long, the name in the member's own header takes in the rest
        # of the file, and zipfile quotes all of it when the name differs from the directory's.
        struct.pack_into("<H", payload, 26, 0xFFFF)
    return bytes(payload)


@pytest.mark.parametrize("damage", DAMAGE)
def test_a_damaged_file_is_an_archive_error_that_names_the_file(tmp_path, damage):
    path = tmp_path / "Native_Load_2026.zip"
    path.write_bytes(damaged_zip(damage))
    with pytest.raises(ercot.ArchiveError, match=r"^Native_Load_2026\.zip: "):
        ercot.read_year(path, 2026, complete=False)


def test_a_zip_whose_data_stops_short_says_so():
    # zipfile reports this in two ways, and neither would tell a reader what happened. Python
    # 3.12.1 raises an EOFError that has no text of its own, which would leave the message
    # ending in an empty pair of brackets; 3.12.10 calls the member an overlap and "possible
    # zip bomb".
    with pytest.raises(ercot.ArchiveError) as caught:
        ercot.workbook_bytes(damaged_zip("cut short"), "Native_Load_2026.zip")
    assert str(caught.value) == "Native_Load_2026.zip: damaged zip file (its data stops short)"
    assert "()" not in str(caught.value)


def test_a_damaged_zip_is_described_in_one_short_line():
    # zipfile's own text here quotes every byte after the header, up to 64 kB of a real
    # file: only its start is kept, 200 characters (ercot._MAX_QUOTED).
    with pytest.raises(ercot.ArchiveError) as caught:
        ercot.workbook_bytes(damaged_zip("name length in the header"), "Native_Load_2026.zip")
    message = str(caught.value)
    assert message.startswith("Native_Load_2026.zip: damaged zip file (File name in directory ")
    assert message.endswith("...)") and len(message) < 300


# --- finding the yearly files on the archive page ---------------------------------------------

# Anchors copied from the real page: the 2022 text ends in a space, and the two
# 1997 links share one title (they are ignored: only FIRST_YEAR onwards counts).
ARCHIVE_PAGE = """
<html><body><h1>Hourly Load Data Archives</h1>
<a class="active" href="/gridinfo/load/load_hist">Hourly Load Data Archives</a>
<a download href="https://www.ercot.com/files/docs/2026/02/10/Native_Load_2026.zip"
   title="2026 ERCOT Hourly Load Data" class="d-block pb-2">2026 ERCOT Hourly Load Data</a>
<a download href="https://www.ercot.com/files/docs/2025/02/11/Native_Load_2025.zip"
   title="2025 ERCOT Hourly Load Data" class="d-block pb-2">2025 ERCOT Hourly Load Data</a>
<a download href="/files/docs/2022/02/08/Native_Load_2022.zip"
   title="2022 ERCOT Hourly Load Data " class="d-block pb-2">2022 ERCOT Hourly Load Data </a>
<a download href="https://www.ercot.com/files/docs/2015/10/22/2012_ercot_hourly_load_data.xls"
   title="2012 ERCOT Hourly Load Data" class="d-block pb-2">2012 ERCOT Hourly Load Data</a>
<a download href="https://www.ercot.com/files/docs/2015/10/22/2011_ercot_hourly_load_data.xls"
   title="2011 ERCOT Hourly Load Data" class="d-block pb-2">2011 ERCOT Hourly Load Data</a>
<a download href="https://www.ercot.com/files/docs/2002/12/11/97frc714.zip"
   title="1997 ERCOT Hourly Load Data" class="d-block pb-2">1997 ERCOT Hourly Load Data</a>
<a download href="https://www.ercot.com/files/docs/2004/07/26/erceei97.xls"
   title="1997 ERCOT Hourly Load Data" class="d-block pb-2">1997 ERCOT Hourly Load Data</a>
</body></html>
"""


def test_yearly_links_are_read_from_the_page_by_their_visible_text():
    assert download.find_archive_links(ARCHIVE_PAGE) == {
        2026: "https://www.ercot.com/files/docs/2026/02/10/Native_Load_2026.zip",
        2025: "https://www.ercot.com/files/docs/2025/02/11/Native_Load_2025.zip",
        2022: "https://www.ercot.com/files/docs/2022/02/08/Native_Load_2022.zip",
        2012: "https://www.ercot.com/files/docs/2015/10/22/2012_ercot_hourly_load_data.xls",
    }


@pytest.mark.parametrize(
    "href",
    [
        "https://example.org/files/Native_Load_2026.zip",  # another site
        "http://www.ercot.com/files/Native_Load_2026.zip",  # not https
        "https://www.ercot.com/files/Native_Load_2026.zip?x=1",  # not a plain file
        "https://www.ercot.com/files/Native_Load_2026.exe",  # not a workbook or zip
    ],
)
def test_a_link_that_is_not_plainly_a_yearly_file_is_refused(href):
    page = f'<a href="{href}">2026 ERCOT Hourly Load Data</a>'
    with pytest.raises(download.DownloadError, match="not a yearly file"):
        download.find_archive_links(page)


def test_two_different_files_for_one_year_are_refused():
    # The two 1997 links, to two different files, become links for 2020.
    page = ARCHIVE_PAGE.replace("1997 ERCOT", "2020 ERCOT")
    with pytest.raises(download.DownloadError, match="two different files for 2020"):
        download.find_archive_links(page)


# --- downloading: what is asked for, what is kept ----------------------------------------------

# The addresses of the last three yearly files, as data/raw/manifest.json records them, and
# an archive page that links them by the text that find_archive_links looks for.
LINKS = {
    2024: "https://www.ercot.com/files/docs/2024/02/06/Native_Load_2024.zip",
    2025: "https://www.ercot.com/files/docs/2025/02/11/Native_Load_2025.zip",
    2026: "https://www.ercot.com/files/docs/2026/02/10/Native_Load_2026.zip",
}
PAGE = "".join(f'<a href="{url}">{year} ERCOT Hourly Load Data</a>' for year, url in LINKS.items())


def fetched(url: str, body: bytes, content_type: str = "application/zip") -> download.Fetched:
    """What the client returns for `body`, with an ETag made up from the body's length.

    The Last-Modified date is the one that ERCOT sent with the 2026 file now in data/raw
    (see data/raw/manifest.json).
    """
    return download.Fetched(
        url=url,
        body=body,
        content_type=content_type,
        etag=f'"tag-{len(body)}"',
        last_modified="Fri, 06 Nov 2026 19:50:00 GMT",
    )


# The fixed parts of the smallest workbook that Excel readers accept; a sheet is added to them.
WORKBOOK_PARTS = {
    "[Content_Types].xml": (
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" '
        'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType='
        '"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType='
        '"application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        "</Types>"
    ),
    "_rels/.rels": (
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Target="xl/workbook.xml" Type="http://schemas.openxmlformats.org'
        '/officeDocument/2006/relationships/officeDocument"/></Relationships>'
    ),
    "xl/workbook.xml": (
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets></workbook>'
    ),
    "xl/_rels/workbook.xml.rels": (
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Target="worksheets/sheet1.xml" Type="http://schemas.openxmlformats'
        '.org/officeDocument/2006/relationships/worksheet"/></Relationships>'
    ),
}
# Hours of 2026 up to the end of August, September and October; one hour is lost in March.
# The 2026 file in data/raw, posted on 6 November 2026, runs to the end of October: 7,295 rows.
TO_AUGUST, TO_SEPTEMBER, TO_OCTOBER = 5831, 6551, 7295


def workbook_zip(labels: list[str], offset: float = 0.0) -> bytes:
    """A yearly file as ERCOT serves it: a zip that holds one real .xlsx in the 2017+ layout.

    One row per label. As in sheet(), every zone cell holds its row number (plus
    `offset`, which makes a revised file of the same hours), so the eight zones
    add up to the total.
    """

    def text(value: str) -> str:
        """A cell that holds `value` as text, written into the cell itself."""
        return f'<c t="inlineStr"><is><t>{value}</t></is></c>'

    rows = ["".join(text(header) for header in [*TEXT_HEADERS, "ERCOT"])]
    for i, label in enumerate(labels):
        value = i + offset
        rows.append(text(label) + f"<c><v>{value}</v></c>" * 8 + f"<c><v>{8.0 * value}</v></c>")
    sheet = (
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
        + "".join(f"<row>{row}</row>" for row in rows)
        + "</sheetData></worksheet>"
    )
    workbook = zipped(**WORKBOOK_PARTS, **{"xl/worksheets/sheet1.xml": sheet})
    return zipped(**{"Native_Load.xlsx": workbook})


@functools.cache
def yearly_file(year: int, hours: int | None = None) -> bytes:
    """The file of one year with its first `hours` hours, or with all of them.

    Cached: each is built once, and the same arguments give the very same bytes
    throughout a run, whatever the time stamps in the zips (see zipped).
    """
    return workbook_zip(text_labels(year)[:hours])


class FakeClient:
    """Stands in for download.Client: answers from a dict and records what it was asked."""

    def __init__(self, answers: dict):
        self.answers = {config.ERCOT_ARCHIVE_PAGE: PAGE.encode(), **answers}
        self.asked: list[tuple[str, dict | None]] = []

    def get(self, url, *, pause, known=None):
        self.asked.append((url, known))
        answer = self.answers[url]
        if answer is None:  # "304 Not Modified"
            assert known, "a 304 is only possible for a conditional request"
            return None
        # The page comes as a web page; a file with no Content-Type, so that only its first
        # bytes could give a web page away.
        return fetched(url, answer, "text/html" if url == config.ERCOT_ARCHIVE_PAGE else "")


@pytest.fixture
def raw(tmp_path, monkeypatch):
    """Point the downloader at a raw folder in pytest's temporary folder.

    The folder is not made here: the downloader makes it when it starts to save a file.
    """
    folder = tmp_path / "raw"
    monkeypatch.setattr(config, "RAW_DIR", folder)
    monkeypatch.setattr(config, "RAW_ERCOT_DIR", folder / "ercot")
    monkeypatch.setattr(config, "MANIFEST_JSON", folder / "manifest.json")
    return folder


def served_at_first() -> dict[int, bytes]:
    """What the server holds at first: 2024 and 2025 whole, 2026 up to the end of September."""
    return {
        2024: yearly_file(2024),
        2025: yearly_file(2025),
        2026: yearly_file(2026, TO_SEPTEMBER),
    }


def first_run(raw) -> dict[int, bytes]:
    """Download 2024 to 2026 once, from what the server holds at first; return those files."""
    bodies = served_at_first()
    client = FakeClient({LINKS[year]: bodies[year] for year in LINKS})
    download.download_ercot(range(2024, 2027), force=False, client=client, log=lambda line: None)
    return bodies


def saved_2026(raw) -> tuple[bytes, dict]:
    """The 2026 file on disk and its manifest entry."""
    manifest = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
    name = "Native_Load_2026.zip"
    return (raw / "ercot" / "2026" / name).read_bytes(), manifest[f"ercot/2026/{name}"]


def test_first_run_saves_each_file_as_served_and_records_it(raw):
    bodies = served_at_first()
    client = FakeClient({LINKS[year]: bodies[year] for year in LINKS})
    lines: list[str] = []
    download.download_ercot(range(2024, 2028), force=False, client=client, log=lines.append)

    assert [url for url, _ in client.asked] == [config.ERCOT_ARCHIVE_PAGE, *LINKS.values()]
    assert all(known is None for _, known in client.asked)
    for year in LINKS:
        assert (raw / "ercot" / str(year) / f"Native_Load_{year}.zip").read_bytes() == bodies[year]
    assert "ercot 2027: not published yet (the newest file on the page is 2026)" in lines

    manifest = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
    assert sorted(manifest) == [f"ercot/{year}/Native_Load_{year}.zip" for year in LINKS]
    entry = manifest["ercot/2026/Native_Load_2026.zip"]
    assert entry["url"] == LINKS[2026]
    assert entry["bytes"] == len(bodies[2026])
    assert len(entry["sha256"]) == 64
    assert entry["last_modified"] == "Fri, 06 Nov 2026 19:50:00 GMT"
    assert entry["etag"] == f'"tag-{len(bodies[2026])}"'
    assert entry["fetched_at_utc"].endswith("Z")


def test_second_run_skips_settled_years_and_only_rechecks_the_two_newest(raw):
    bodies = first_run(raw)
    client = FakeClient({LINKS[2025]: None, LINKS[2026]: None})  # both unchanged
    download.download_ercot(range(2024, 2027), force=False, client=client, log=lambda line: None)

    asked = dict(client.asked)
    assert list(asked) == [config.ERCOT_ARCHIVE_PAGE, LINKS[2025], LINKS[2026]]  # not 2024
    assert asked[LINKS[2026]]["etag"] == f'"tag-{len(bodies[2026])}"'  # a conditional request
    assert (raw / "ercot" / "2026" / "Native_Load_2026.zip").read_bytes() == bodies[2026]


def test_a_newer_version_of_the_newest_year_replaces_the_old_file(raw):
    first_run(raw)
    newer = yearly_file(2026, TO_OCTOBER)  # one more month
    client = FakeClient({LINKS[2025]: None, LINKS[2026]: newer})
    download.download_ercot(range(2024, 2027), force=False, client=client, log=lambda line: None)

    assert [path.name for path in (raw / "ercot" / "2026").iterdir()] == ["Native_Load_2026.zip"]
    on_disk, entry = saved_2026(raw)
    assert on_disk == newer and entry["bytes"] == len(newer)


def test_a_file_that_moved_to_a_new_name_leaves_one_file_in_the_folder(raw, monkeypatch):
    first_run(raw)
    moved = "https://www.ercot.com/files/docs/2027/01/08/native_load_2026_final.zip"
    monkeypatch.setitem(LINKS, 2026, moved)
    page = "".join(
        f'<a href="{url}">{year} ERCOT Hourly Load Data</a>' for year, url in LINKS.items()
    )
    client = FakeClient(
        {config.ERCOT_ARCHIVE_PAGE: page.encode(), LINKS[2025]: None, moved: yearly_file(2026)}
    )
    download.download_ercot(range(2024, 2027), force=False, client=client, log=lambda line: None)

    assert dict(client.asked)[moved] is None  # a new address gets a plain request
    assert [p.name for p in (raw / "ercot" / "2026").iterdir()] == ["native_load_2026_final.zip"]
    manifest = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
    assert [key for key in manifest if key.startswith("ercot/2026/")] == [
        "ercot/2026/native_load_2026_final.zip"
    ]


def test_force_fetches_every_year_again_with_plain_requests(raw):
    bodies = first_run(raw)
    again = {LINKS[year]: bodies[year] for year in LINKS}
    client = FakeClient(again)
    download.download_ercot(range(2024, 2027), force=True, client=client, log=lambda line: None)
    assert client.asked == [(config.ERCOT_ARCHIVE_PAGE, None), *((url, None) for url in again)]


def test_a_file_changed_on_disk_no_longer_counts_as_downloaded(raw):
    bodies = first_run(raw)
    (raw / "ercot" / "2024" / "Native_Load_2024.zip").write_bytes(b"cut short")
    client = FakeClient({LINKS[2024]: bodies[2024], LINKS[2025]: None, LINKS[2026]: None})
    download.download_ercot(range(2024, 2027), force=False, client=client, log=lambda line: None)
    assert (LINKS[2024], None) in client.asked
    assert (raw / "ercot" / "2024" / "Native_Load_2024.zip").read_bytes() == bodies[2024]


def test_a_web_page_in_place_of_a_file_stops_the_run_and_saves_nothing(raw):
    blocked = b"<!DOCTYPE html><html><body>Please verify you are human</body></html>"
    client = FakeClient({LINKS[2024]: blocked, LINKS[2025]: yearly_file(2025)})  # never asked for
    with pytest.raises(download.DownloadError, match="web page instead of the file"):
        download.download_ercot(range(2024, 2027), force=False, client=client, log=print)
    assert [url for url, _ in client.asked] == [config.ERCOT_ARCHIVE_PAGE, LINKS[2024]]
    assert not (raw / "ercot").exists()


def test_bytes_that_are_not_a_workbook_are_not_saved(raw):
    client = FakeClient({LINKS[2024]: zipped(**{"a.xlsx": XLSX, "b.xlsx": XLSX})})
    with pytest.raises(download.DownloadError, match="zip holds 2 files.*Nothing was saved"):
        download.download_ercot([2024], force=False, client=client, log=print)
    assert not (raw / "ercot").exists()


def test_a_page_without_yearly_links_is_treated_as_a_refusal(raw):
    client = FakeClient({config.ERCOT_ARCHIVE_PAGE: b"<html><body>Access denied</body></html>"})
    with pytest.raises(download.DownloadError, match="no yearly file links found"):
        download.download_ercot([2024], force=False, client=client, log=print)
    assert len(client.asked) == 1


def test_a_wanted_year_that_the_page_does_not_list_is_an_error(raw):
    client = FakeClient({})
    with pytest.raises(download.DownloadError, match="ercot 2023: the archive page has no file"):
        download.download_ercot([2023], force=False, client=client, log=print)


def test_a_settled_year_that_the_page_no_longer_lists_keeps_its_copy(raw):
    first_run(raw)
    page = "".join(
        f'<a href="{LINKS[year]}">{year} ERCOT Hourly Load Data</a>' for year in (2025, 2026)
    )
    client = FakeClient(
        {config.ERCOT_ARCHIVE_PAGE: page.encode(), LINKS[2025]: None, LINKS[2026]: None}
    )
    lines: list[str] = []
    download.download_ercot(range(2024, 2027), force=False, client=client, log=lines.append)
    assert "ercot 2024: not on the archive page any more; keeping the copy on disk" in lines
    assert [url for url, _ in client.asked] == [config.ERCOT_ARCHIVE_PAGE, LINKS[2025], LINKS[2026]]

    # One of the two newest years is still checked on every run, so it has to be listed.
    page = "".join(
        f'<a href="{LINKS[year]}">{year} ERCOT Hourly Load Data</a>' for year in (2024, 2026)
    )
    client = FakeClient({config.ERCOT_ARCHIVE_PAGE: page.encode()})
    with pytest.raises(download.DownloadError, match="ercot 2025: the archive page has no file"):
        download.download_ercot(range(2024, 2027), force=False, client=client, log=print)


# --- downloading: a new file is read in full before it is stored ---------------------------------


def test_a_finished_year_that_is_not_whole_is_not_saved(raw):
    # 2024 is older than the newest year on the page, so the build would insist on all of it.
    client = FakeClient({LINKS[2024]: yearly_file(2024, 8000)})
    with pytest.raises(download.DownloadError) as caught:
        download.download_ercot([2024], force=False, client=client, log=print)
    # The parser's message is quoted whole. It must not send the reader off to fetch the
    # file again: this is the file the server has.
    assert str(caught.value) == (
        f"{LINKS[2024]}: not the file expected (Native_Load_2024.zip: 8000 hourly rows, but "
        "2024 has 8784 hours and only the newest year may be incomplete). Nothing was saved."
    )
    assert not (raw / "ercot").exists()


def test_a_file_the_build_could_not_read_does_not_replace_the_copy_on_disk(raw):
    first_run(raw)
    before = saved_2026(raw)
    # One hour has dropped out of the new file, so every label after it is an hour early.
    labels = text_labels(2026)[:TO_OCTOBER]
    del labels[5000]
    client = FakeClient({LINKS[2025]: None, LINKS[2026]: workbook_zip(labels)})
    with pytest.raises(download.DownloadError, match=r"label\(s\) disagree.*Nothing was saved"):
        download.download_ercot(range(2024, 2027), force=False, client=client, log=print)
    assert saved_2026(raw) == before


# --- downloading: a shorter file is not an update ------------------------------------------------


def test_a_shorter_file_does_not_replace_a_longer_copy(raw):
    first_run(raw)  # 2026 up to the end of September
    before = saved_2026(raw)
    client = FakeClient({LINKS[2025]: None, LINKS[2026]: yearly_file(2026, TO_AUGUST)})
    with pytest.raises(download.DownloadError) as caught:
        download.download_ercot(range(2024, 2027), force=False, client=client, log=print)
    message = str(caught.value)
    assert message.startswith("ercot 2026: the file on the server has 5,831 hourly rows")
    assert "the copy on disk (Native_Load_2026.zip) has 6,551" in message
    assert "The local copy was kept" in message
    assert "--only ercot --years 2026 --force" in message
    assert saved_2026(raw) == before


def test_a_revised_file_with_as_many_hours_replaces_the_copy_on_disk(raw):
    # ERCOT revises a year's file until early February of the next year: the same hours,
    # some of them with other values. Only a file with fewer hours is held back.
    first_run(raw)
    revised = workbook_zip(text_labels(2025), offset=0.5)
    client = FakeClient({LINKS[2025]: revised, LINKS[2026]: None})
    download.download_ercot(range(2024, 2027), force=False, client=client, log=lambda line: None)
    assert (raw / "ercot" / "2025" / "Native_Load_2025.zip").read_bytes() == revised


def test_force_takes_the_shorter_file_anyway(raw):
    first_run(raw)
    shorter = yearly_file(2026, TO_AUGUST)
    client = FakeClient({LINKS[2026]: shorter})
    download.download_ercot([2026], force=True, client=client, log=lambda line: None)
    on_disk, entry = saved_2026(raw)
    assert on_disk == shorter and entry["bytes"] == len(shorter)


def copied_by_hand(raw, body: bytes, name: str = "Native_Load_2026.zip") -> Path:
    """Put a 2026 file into the raw folder the way a person would: no manifest entry for it."""
    path = raw / "ercot" / "2026" / name
    path.parent.mkdir(parents=True)
    path.write_bytes(body)
    return path


def test_a_copy_the_manifest_does_not_list_is_not_given_up_for_a_shorter_file_either(raw):
    by_hand = yearly_file(2026, TO_SEPTEMBER)
    path = copied_by_hand(raw, by_hand)
    client = FakeClient({LINKS[2026]: yearly_file(2026, TO_AUGUST)})
    with pytest.raises(download.DownloadError, match="has 6,551. The local copy was kept"):
        download.download_ercot([2026], force=False, client=client, log=print)
    assert client.asked[-1] == (LINKS[2026], None)  # asked for like a file that is not there
    assert path.read_bytes() == by_hand
    assert not (raw / "manifest.json").exists()


def test_a_copy_the_manifest_does_not_list_gives_way_to_a_file_that_is_no_shorter(raw):
    copied_by_hand(raw, yearly_file(2026, TO_SEPTEMBER))
    newer = yearly_file(2026, TO_OCTOBER)
    client = FakeClient({LINKS[2026]: newer})
    download.download_ercot([2026], force=False, client=client, log=lambda line: None)
    on_disk, entry = saved_2026(raw)
    assert on_disk == newer and entry["bytes"] == len(newer)


def test_a_copy_on_disk_that_cannot_be_read_does_not_block_a_file_that_can(raw):
    # Such a copy can date from before new files were read in full: only its container is sound.
    unreadable = zipped(**{"load.xlsx": XLSX})
    path = raw / "ercot" / "2026" / "Native_Load_2026.zip"
    path.parent.mkdir(parents=True)
    path.write_bytes(unreadable)
    entry = {"url": LINKS[2026], "sha256": hashlib.sha256(unreadable).hexdigest()}
    manifest = {f"ercot/2026/{path.name}": entry}
    (raw / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    readable = yearly_file(2026, TO_AUGUST)
    client = FakeClient({LINKS[2026]: readable})
    download.download_ercot([2026], force=False, client=client, log=lambda line: None)
    assert client.asked[-1] == (LINKS[2026], entry)  # the copy counted as intact
    assert saved_2026(raw)[0] == readable


@pytest.mark.parametrize("damage", DAMAGE)
def test_a_damaged_copy_on_disk_does_not_block_a_sound_file(raw, damage):
    path = copied_by_hand(raw, damaged_zip(damage))
    sound = yearly_file(2026, TO_AUGUST)
    client = FakeClient({LINKS[2026]: sound})
    download.download_ercot([2026], force=False, client=client, log=lambda line: None)
    assert path.read_bytes() == sound


def refuse_to_read(monkeypatch, target: Path, *, after: int = 0) -> None:
    """Make reading `target` fail, as Windows does while another program holds the file
    open without sharing it. The first `after` reads of it still succeed."""
    reads = 0
    real = Path.read_bytes

    def read_bytes(self):
        nonlocal reads
        if self == target:
            reads += 1
            if reads > after:
                # 13 is the error number that goes with "Permission denied" (errno.EACCES).
                raise PermissionError(13, "Permission denied", str(self))
        return real(self)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)


# What every reader of a copy in data/raw says of one that the system will not let be read.
HELD = (
    "{path} could not be read (Permission denied); another program may have it open. Close it "
    "and run the same command again."
)


def test_a_yearly_file_that_the_system_will_not_let_be_read_is_refused_in_words(
    tmp_path, monkeypatch
):
    # As the build reads it, and with it `uv run dfwload compare`: a refusal that the
    # command line prints in one line, not a traceback.
    path = tmp_path / "Native_Load_2026.zip"
    path.write_bytes(yearly_file(2026, TO_AUGUST))
    refuse_to_read(monkeypatch, path)
    with pytest.raises(ercot.ArchiveError) as caught:
        ercot.read_year(path, 2026, complete=False)
    assert str(caught.value) == HELD.format(path=path)


@pytest.mark.parametrize(
    ("listed", "after"),
    [(False, 0), (True, 1)],
    ids=["put there by hand", "listed, once its checksum has been read"],
)
def test_a_copy_that_the_system_will_not_let_be_read_stops_the_run_and_stays(
    raw, monkeypatch, listed, after
):
    if listed:
        first_run(raw)  # 2026 up to the end of September, listed in the manifest
        path = raw / "ercot" / "2026" / "Native_Load_2026.zip"
    else:
        path = copied_by_hand(raw, yearly_file(2026, TO_SEPTEMBER))
    before = path.read_bytes()
    manifest = (raw / "manifest.json").read_bytes() if listed else None
    # Whether the new file has fewer hours cannot be told, and the copy may be whole: it is
    # neither taken as nothing to lose nor replaced.
    client = FakeClient({LINKS[2026]: yearly_file(2026, TO_AUGUST)})
    with monkeypatch.context() as patch:
        refuse_to_read(patch, path, after=after)
        with pytest.raises(download.DownloadError) as caught:
            download.download_ercot([2026], force=False, client=client, log=lambda line: None)
    assert str(caught.value) == HELD.format(path=path)
    assert path.read_bytes() == before
    if listed:
        assert (raw / "manifest.json").read_bytes() == manifest
    else:
        assert not (raw / "manifest.json").exists()
    partial = raw / ".partial"
    assert not partial.exists() or not any(partial.iterdir())  # nothing was half saved


# --- downloading: a copy under another name ------------------------------------------------------

# What a browser calls a second download of Native_Load_2026.zip, the name the server uses.
OTHER_NAME = "Native_Load_2026 (1).zip"


def in_2026_folder(raw) -> list[str]:
    """The names of everything in ercot/2026 of the test's own raw folder, sorted."""
    return sorted(path.name for path in (raw / "ercot" / "2026").iterdir())


def test_a_copy_under_another_name_does_not_stay_beside_the_new_file(raw):
    # The build reads the one file in a year's folder and refuses a folder that holds two.
    copied_by_hand(raw, yearly_file(2026, TO_SEPTEMBER), OTHER_NAME)
    newer = yearly_file(2026, TO_OCTOBER)
    client = FakeClient({LINKS[2026]: newer})
    lines: list[str] = []
    download.download_ercot([2026], force=False, client=client, log=lines.append)

    assert in_2026_folder(raw) == ["Native_Load_2026.zip"]
    assert saved_2026(raw)[0] == newer
    assert lines[-1].endswith(f"bytes), in place of {OTHER_NAME}")  # removing it is not silent


def test_a_copy_under_another_name_is_not_given_up_for_a_shorter_file_either(raw):
    by_hand = yearly_file(2026, TO_SEPTEMBER)
    path = copied_by_hand(raw, by_hand, OTHER_NAME)
    client = FakeClient({LINKS[2026]: yearly_file(2026, TO_AUGUST)})
    with pytest.raises(download.DownloadError) as caught:
        download.download_ercot([2026], force=False, client=client, log=print)
    assert f"the copy on disk ({OTHER_NAME}) has 6,551. The local copy was kept" in str(
        caught.value
    )
    assert in_2026_folder(raw) == [OTHER_NAME]
    assert path.read_bytes() == by_hand


def test_force_replaces_a_copy_under_another_name_too(raw):
    copied_by_hand(raw, yearly_file(2026, TO_SEPTEMBER), OTHER_NAME)
    shorter = yearly_file(2026, TO_AUGUST)
    client = FakeClient({LINKS[2026]: shorter})
    download.download_ercot([2026], force=True, client=client, log=lambda line: None)
    assert in_2026_folder(raw) == ["Native_Load_2026.zip"]
    assert saved_2026(raw)[0] == shorter


def test_several_files_in_a_year_folder_are_left_for_a_person_to_sort_out(raw):
    # With two files there the downloader cannot tell which one is the copy, so it removes
    # neither. The build then refuses the folder by name.
    copied_by_hand(raw, yearly_file(2026, TO_SEPTEMBER), OTHER_NAME)
    (raw / "ercot" / "2026" / "notes.txt").write_bytes(b"where the copy came from")
    client = FakeClient({LINKS[2026]: yearly_file(2026, TO_OCTOBER)})
    download.download_ercot([2026], force=False, client=client, log=lambda line: None)
    assert in_2026_folder(raw) == [OTHER_NAME, "Native_Load_2026.zip", "notes.txt"]


def test_a_copy_under_the_servers_name_among_several_files_is_not_given_up_for_a_shorter_one(raw):
    # The new file would be written over it, so it gets the same protection as a lone copy.
    by_hand = yearly_file(2026, TO_SEPTEMBER)
    path = copied_by_hand(raw, by_hand)
    (raw / "ercot" / "2026" / "notes.txt").write_bytes(b"where the copy came from")
    client = FakeClient({LINKS[2026]: yearly_file(2026, TO_AUGUST)})
    with pytest.raises(download.DownloadError, match="has 6,551. The local copy was kept"):
        download.download_ercot([2026], force=False, client=client, log=print)
    assert path.read_bytes() == by_hand


# --- downloading: an interrupted run --------------------------------------------------------------


class Interruption:
    """Turns the n-th call that changes the disk (a write, a rename, a delete) into Ctrl+C."""

    def __init__(self, monkeypatch, n: int) -> None:
        self.n, self.calls = n, 0
        for owner, name in ((Path, "write_bytes"), (Path, "unlink"), (os, "replace")):
            monkeypatch.setattr(owner, name, self.counted(getattr(owner, name)))

    def counted(self, real):
        def call(*args, **kwargs):
            self.calls += 1
            if self.calls == self.n:
                raise KeyboardInterrupt
            return real(*args, **kwargs)

        return call


def test_an_interrupted_save_leaves_a_copy_of_the_year_and_a_readable_manifest(
    raw, tmp_path, monkeypatch
):
    # The server has moved the file to a new name, so the old copy and the new one can both
    # be there for a moment. Each step of the save that changes the disk is interrupted in turn.
    client = FakeClient({LINKS[2026]: yearly_file(2026, TO_SEPTEMBER)})
    download.download_ercot([2026], force=False, client=client, log=lambda line: None)
    shutil.copytree(raw, tmp_path / "before")
    moved = "https://www.ercot.com/files/docs/2027/01/08/native_load_2026_final.zip"
    page = f'<a href="{moved}">2026 ERCOT Hourly Load Data</a>'
    answers = {config.ERCOT_ARCHIVE_PAGE: page.encode(), moved: yearly_file(2026, TO_OCTOBER)}
    old, new = ["Native_Load_2026.zip"], ["native_load_2026_final.zip"]
    both = [*old, *new]
    left_behind = []
    for n in itertools.count(1):
        shutil.rmtree(raw)
        shutil.copytree(tmp_path / "before", raw)
        with monkeypatch.context() as patch:
            Interruption(patch, n)
            try:
                download.download_ercot(
                    [2026], force=False, client=FakeClient(answers), log=lambda line: None
                )
            except KeyboardInterrupt:
                finished = False
            else:
                finished = True
        in_folder = in_2026_folder(raw)
        left_behind.append(in_folder)
        download.read_manifest()  # never half written
        if in_folder == both:
            # Not a state that goes unnoticed: the build refuses the folder by name.
            with pytest.raises(build.BuildError, match="2026: holds 2 files, expected exactly one"):
                build.build_load(log=lambda line: None)
        if finished:
            break
    # Never an empty folder, which the build would take for a year that is simply not there.
    assert {tuple(state) for state in left_behind} == {tuple(old), tuple(both), tuple(new)}
    assert list(download.read_manifest()) == ["ercot/2026/native_load_2026_final.zip"]


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("", "not valid JSON"),  # what an interrupted write of the old kind could leave
        ('["ercot/2026/Native_Load_2026.zip"]', "expected one entry per file"),
        ('{"ercot/2026/Native_Load_2026.zip": "edited by hand"}', "is not an object"),
    ],
)
def test_a_manifest_that_cannot_be_read_stops_the_run_and_says_what_to_do(raw, text, problem):
    raw.mkdir()
    (raw / "manifest.json").write_text(text, encoding="utf-8")
    with pytest.raises(download.DownloadError) as caught:
        download.read_manifest()
    assert problem in str(caught.value)
    assert str(caught.value).endswith("; delete it; the next run fetches everything again")


# --- downloading: whose data this is -------------------------------------------------------------


def test_ercots_terms_of_use_are_named_before_the_first_request(raw):
    client = FakeClient({LINKS[2026]: yearly_file(2026, TO_SEPTEMBER)})
    lines: list[tuple[int, str]] = []  # each line with the number of requests made before it
    download.download_ercot(
        [2026],
        force=False,
        client=client,
        log=lambda line: lines.append((len(client.asked), line)),
    )
    requests_before, notice = lines[0]
    assert requests_before == 0
    assert "www.ercot.com" in notice
    assert "Terms of Use (https://www.ercot.com/help/terms)" in notice
    assert "constitutes acceptance" in notice
    assert sum("Terms of Use" in line for _, line in lines) == 1
