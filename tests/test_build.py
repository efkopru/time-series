# Copyright (c) 2026 Esad Kopru
# SPDX-License-Identifier: MIT
"""Building the processed tables: quality flags, population weights, the hourly dataset.

Small hand-made inputs throughout, so every expected number can be checked in
the head. The part headed "a complete miniature project" builds one (two days
of load, three of weather) through the same entry points as the real pipeline.

What is tested: dfwload.build (reading and applying the flags file, the
dataset with its population-weighted weather, build_all and the way it replaces
the four files), the parsers and the shares of dfwload.population, and, in the
last part, the download of the two Census files and the command line in
dfwload.cli.

Nothing in data/ is read or written, so no test here is skipped. The miniature
project is made in pytest's temporary folder, and the `project` fixture points
config there. One test reads a file of the repository,
reference/load_quality_flags.csv, to keep its rows in order. No test reaches
the network (tests/conftest.py sees to that).

How to run: `uv run pytest tests/test_build.py` for this file alone. DETAILS.md
describes the flags file under "reference/load_quality_flags.csv", the four
processed files under "What is where", and what an interrupted or refused build
leaves behind under "Interrupting a command".
"""

from __future__ import annotations

import errno
import io
import json
import os
import stat
import sys
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
import pytest

from dfwload import build, cli, config, download, ercot, population, weather

# Any warning fails the test that triggers it.
pytestmark = pytest.mark.filterwarnings("error")

# The four columns that the build needs of a flags file (build._FLAG_COLUMNS). The file in
# reference/ has a fifth, source, which the build reads but does not use.
FLAG_COLUMNS = ["start_local", "end_local", "quality", "note"]


def utc(text: str) -> pd.Timestamp:
    """The instant that `text`, such as "2021-03-13 06:00", names in UTC."""
    return pd.Timestamp(text, tz="UTC")


def hourly_load(first_local: str, count: int) -> pd.DataFrame:
    """A stretch of the load table; the North Central value of hour i is 10,000 + i.

    `first_local` is the start of hour 0 on the wall clock of US Central time. The hours
    after it follow one another in UTC, so a stretch across a clock change has the hours
    that existed, as the real table does. ts_utc is the start of the hour, in microseconds
    like the parquet files.
    """
    start = pd.Timestamp(first_local, tz=config.LOCAL_TZ).tz_convert("UTC")
    ts_utc = pd.date_range(start, periods=count, freq="h").as_unit("us")
    return pd.DataFrame(
        {
            "ts_utc": ts_utc,
            "ts_local": ts_utc.tz_convert(config.LOCAL_TZ),
            "north_central": 10_000.0 + np.arange(count),
        }
    )


def flags(*rows: tuple[str, str, str, str]) -> pd.DataFrame:
    """Windows for build.apply_quality_flags, one per tuple, in the order of FLAG_COLUMNS.

    The two times become wall-clock times without a time zone, as build.read_quality_flags
    returns them. The line numbers and the times as written, which that function adds for
    its messages, are left out: applying the windows does not need them.
    """
    table = pd.DataFrame(list(rows), columns=FLAG_COLUMNS)
    return table.assign(
        start_local=pd.to_datetime(table["start_local"]),
        end_local=pd.to_datetime(table["end_local"]),
    )


# No window at all: every hour that has a value stays "ok".
NO_FLAGS = flags()


# --- quality flags ------------------------------------------------------------------------


def test_a_window_marks_its_first_hour_but_not_its_end():
    load = hourly_load("2021-02-14 23:00", 6)  # 23:00, then 00:00 to 04:00 on the 15th
    window = flags(("2021-02-15 01:00", "2021-02-15 03:00", "load_shed", "rotating outages"))
    marked = build.apply_quality_flags(load, window)

    assert list(marked["quality"]) == ["ok", "ok", "load_shed", "load_shed", "ok", "ok"]
    assert list(marked["quality_note"]) == ["", "", "rotating outages", "rotating outages", "", ""]
    assert list(marked.columns) == [*load.columns, "quality", "quality_note"]


def test_windows_apply_in_file_order_so_a_later_one_wins():
    load = hourly_load("2021-02-15 00:00", 4)
    both = flags(
        ("2021-02-15 00:00", "2021-02-15 03:00", "load_shed", "first"),
        ("2021-02-15 02:00", "2021-02-15 04:00", "suspect", "second"),
    )
    marked = build.apply_quality_flags(load, both)
    assert list(marked["quality"]) == ["load_shed", "load_shed", "suspect", "suspect"]
    assert list(marked["quality_note"]) == ["first", "first", "second", "second"]


def test_a_window_across_the_spring_clock_change_covers_the_hours_that_existed():
    load = hourly_load("2021-03-12 00:00", 96)
    window = flags(("2021-03-13 00:00", "2021-03-15 00:00", "suspect", "two calendar days"))
    marked = build.apply_quality_flags(load, window)

    inside = marked[marked["quality"] == "suspect"]
    assert len(inside) == 47  # 24 hours on the 13th, 23 on the 14th
    assert inside["ts_utc"].iloc[0] == utc("2021-03-13 06:00")  # 00:00 CST
    assert inside["ts_utc"].iloc[-1] == utc("2021-03-15 04:00")  # 23:00 CDT on the 14th
    assert (inside["ts_utc"].diff().dropna() == pd.Timedelta(hours=1)).all()


def test_a_window_on_the_repeated_autumn_hour_takes_both_of_them():
    load = hourly_load("2021-11-07 00:00", 5)  # 00:00, 01:00 CDT, 01:00 CST, 02:00, 03:00
    window = flags(("2021-11-07 01:00", "2021-11-07 02:00", "suspect", "the 01:00 hour"))
    marked = build.apply_quality_flags(load, window)
    assert list(marked["quality"]) == ["ok", "suspect", "suspect", "ok", "ok"]


def test_an_hour_without_a_value_is_missing_whatever_the_windows_say():
    load = hourly_load("2021-02-15 00:00", 4)
    load.loc[[1, 3], "north_central"] = np.nan
    window = flags(("2021-02-15 00:00", "2021-02-15 02:00", "load_shed", "rotating outages"))
    marked = build.apply_quality_flags(load, window)
    assert list(marked["quality"]) == ["load_shed", "missing", "ok", "missing"]
    assert marked["quality_note"].iloc[1] == marked["quality_note"].iloc[3] != ""


def test_a_flags_file_may_use_each_of_the_three_codes(tmp_path):
    path = tmp_path / "flags.csv"
    path.write_text(
        "start_local,end_local,quality,note\n"
        "2021-02-15 01:00,2021-02-15 02:00,load_shed,rotating outages\n"
        "2021-02-15 02:00,2021-02-15 03:00,suspect,wrong in the archive\n"
        "2021-02-15 03:00,2021-02-15 05:00,sources_disagree,the two series differ\n",
        encoding="utf-8",
    )
    assert config.QUALITY_FLAGGED == ("load_shed", "suspect", "sources_disagree")
    load = hourly_load("2021-02-15 00:00", 6)
    marked = build.apply_quality_flags(load, build.read_quality_flags(path))
    assert list(marked["quality"]) == [
        "ok",
        "load_shed",
        "suspect",
        "sources_disagree",
        "sources_disagree",
        "ok",
    ]
    assert marked["quality_note"].iloc[4] == "the two series differ"


def test_the_flags_file_in_the_repository_reads_cleanly():
    windows = build.read_quality_flags(config.QUALITY_FLAGS_CSV)
    assert set(windows["quality"]) <= set(config.QUALITY_FLAGGED)
    assert (windows["start_local"] < windows["end_local"]).all()
    # In time order and never overlapping, so no row overrides part of another. The build
    # takes a file that is not, and applies its rows in file order; this test keeps the file
    # that comes with the project in the order in which a person reads it.
    starts, ends = windows["start_local"].to_numpy(), windows["end_local"].to_numpy()
    early = starts[1:] < ends[:-1]
    assert not early.any(), (
        f"{config.QUALITY_FLAGS_CSV.name}: the row on line {windows.index[1:][early][0]} starts "
        "before the row above it ends. Put each row where its start belongs, in time order, and "
        "let no row cover part of another: shorten or split the earlier one instead."
    )
    # Every row says what was measured and where the evidence is.
    assert (windows[["note", "source"]] != "").all(axis=None)
    uri = windows[windows["quality"] == "load_shed"].iloc[0]  # the February 2021 outages
    # The two times pinned below: the first hour of the window is the one of ERCOT's first
    # order to shed load (01:21 on 15 February), and its last hour the one in which ERCOT
    # returned to normal operations (10:35 on 19 February). The note of the row gives both.
    span = (uri["start_local"], uri["end_local"])
    assert span == (pd.Timestamp("2021-02-15 01:00"), pd.Timestamp("2021-02-19 11:00")), (
        f"{config.QUALITY_FLAGS_CSV.name}: the first load_shed row runs from "
        f"{span[0]:%Y-%m-%d %H:%M} to {span[1]:%Y-%m-%d %H:%M}, not from 2021-02-15 01:00 to "
        "2021-02-19 11:00, the outages of February 2021 as shipped, which this test pins. Their "
        "hours are load_shed: a window with another code starts where they end, as the suspect "
        "row of 19 February 2021 does. To change the outages row all the same, change these two "
        "times in this test with it."
    )


# Two rows in time order for the made-up flags files below: the outages of February 2021
# with the two times that the test above pins, and a made-up window of one hour after them.
OUTAGES = "2021-02-15 01:00,2021-02-19 11:00,load_shed,rotating outages,ERCOT"
LATER = "2023-02-06 23:00,2023-02-07 00:00,suspect,wrong in the archive,ERCOT"


@pytest.mark.parametrize(
    ("rows", "line"),
    [
        # `line` is the line of the row that is out of place. The header is line 1.
        ([OUTAGES, LATER, "2019-08-10 00:00,2019-08-11 00:00,suspect,added at the end,me"], 4),
        ([OUTAGES, "2021-02-16 00:00,2021-02-16 01:00,suspect,an hour of it,me", LATER], 3),
        # The line of the file, as a text editor counts it: blank lines count, and so does
        # each line of a note that runs over two.
        ([OUTAGES, LATER, "", "2019-08-10 00:00,2019-08-11 00:00,suspect,after a gap,me"], 5),
        (
            [
                OUTAGES,
                '2022-01-01 00:00,2022-01-02 00:00,suspect,"a note\nover two lines",me',
                LATER,
                "2019-08-10 00:00,2019-08-11 00:00,suspect,added at the end,me",
            ],
            6,
        ),
    ],
    ids=["added at the end", "inside the row above", "after a blank line", "after a long note"],
)
def test_a_row_out_of_place_in_the_flags_file_is_named_by_its_line(
    tmp_path, monkeypatch, rows, line
):
    # A row that a person adds at the end of the file, or that overrides part of an earlier
    # one: the build takes either, and the test above says which line is out of place.
    path = tmp_path / "load_quality_flags.csv"
    header = "start_local,end_local,quality,note,source"
    path.write_text("".join(f"{text}\n" for text in [header, *rows]), encoding="utf-8")
    monkeypatch.setattr(config, "QUALITY_FLAGS_CSV", path)
    with pytest.raises(AssertionError) as failure:
        test_the_flags_file_in_the_repository_reads_cleanly()
    assert str(failure.value).partition("\n")[0] == (
        f"load_quality_flags.csv: the row on line {line} starts before the row above it ends. "
        "Put each row where its start belongs, in time order, and let no row cover part of "
        "another: shorten or split the earlier one instead."
    )


def test_the_outages_of_february_2021_split_around_an_hour_are_named_as_pinned(
    tmp_path, monkeypatch
):
    # What the message above leads to for an hour inside the outages: the rows are then in
    # time order, and the test says that it pins the outages row as shipped.
    path = tmp_path / "load_quality_flags.csv"
    rows = [
        "start_local,end_local,quality,note,source",
        "2021-02-15 01:00,2021-02-16 00:00,load_shed,rotating outages,ERCOT",
        "2021-02-16 00:00,2021-02-16 01:00,suspect,an hour of it,me",
        "2021-02-16 01:00,2021-02-19 11:00,load_shed,rotating outages,ERCOT",
        LATER,
    ]
    path.write_text("".join(f"{row}\n" for row in rows), encoding="utf-8")
    monkeypatch.setattr(config, "QUALITY_FLAGS_CSV", path)
    with pytest.raises(AssertionError) as failure:
        test_the_flags_file_in_the_repository_reads_cleanly()
    assert str(failure.value).partition("\n")[0] == (
        "load_quality_flags.csv: the first load_shed row runs from 2021-02-15 01:00 to "
        "2021-02-16 00:00, not from 2021-02-15 01:00 to 2021-02-19 11:00, the outages of "
        "February 2021 as shipped, which this test pins. Their hours are load_shed: a window "
        "with another code starts where they end, as the suspect row of 19 February 2021 does. "
        "To change the outages row all the same, change these two times in this test with it."
    )


@pytest.mark.parametrize(
    ("row", "message"),
    [
        # Each `row` is line 2 of a file, below the header. Each `message` is a pattern for
        # pytest.raises(match=...), in which a dot stands for any one character: in the first
        # it stands where the message has the square brackets of a list.
        (
            "2021-02-15 01:00,2021-02-15 03:00,dubious,x",
            "quality .'dubious'. is not one of .'load_shed', 'suspect', 'sources_disagree'.",
        ),
        (
            "2021-02-15 03:00,2021-02-15 01:00,suspect,x",
            "line 2: a window must end after it starts",
        ),
        ("15/02/2021 01:00,2021-02-15 03:00,suspect,x", "line 2: times must look like"),
        # An empty cell, or one that pandas would read as "no time", must not flag nothing.
        (
            ",2021-02-15 03:00,suspect,x",
            "line 2: every window needs a start_local and an end_local",
        ),
        (
            "2021-02-15 01:00,,suspect,x",
            "line 2: every window needs a start_local and an end_local",
        ),
        (
            "2021-02-15 01:00,NaT,suspect,x",
            "line 2: times must look like 2021-02-15 01:00, not 'NaT'",
        ),
        (
            "nan,2021-02-15 03:00,suspect,x",
            "line 2: times must look like 2021-02-15 01:00, not 'nan'",
        ),
        (
            "2021-02-15 01:21,2021-02-15 03:00,suspect,x",
            "line 2: '2021-02-15 01:21' is not on the hour",
        ),
    ],
)
def test_a_flags_file_with_a_mistake_in_it_is_refused(tmp_path, row, message):
    path = tmp_path / "flags.csv"
    path.write_text("start_local,end_local,quality,note\n" + row + "\n", encoding="utf-8")
    with pytest.raises(build.BuildError, match=message):
        build.read_quality_flags(path)


def test_a_mistake_in_the_flags_file_is_reported_with_its_line_and_value(tmp_path):
    path = tmp_path / "flags.csv"
    sound = "2021-02-15 01:00,2021-02-15 03:00,suspect,x\n"
    path.write_text(
        "start_local,end_local,quality,note\n"
        + sound
        + "2021-02-15 03:00,2021-02-15 3 pm,suspect,x\n",
        encoding="utf-8",
    )
    with pytest.raises(build.BuildError) as caught:
        build.read_quality_flags(path)
    # The file and the value a person has to correct; nothing about how pandas parses dates.
    assert str(caught.value) == (
        "flags.csv: line 3: times must look like 2021-02-15 01:00, not '2021-02-15 3 pm'"
    )


# Pieces of the made-up flags files below: the header, a sound row, a sound row whose quoted
# note runs over two lines of the file, and a row whose start is not on the hour, which is
# the mistake that the build has to place on its line.
HEADER = "start_local,end_local,quality,note\n"
SOUND = "2021-02-15 01:00,2021-02-15 03:00,suspect,x\n"
TWO_LINE_NOTE = '2021-02-15 05:00,2021-02-15 06:00,suspect,"a note\nover two lines"\n'
OFF_THE_HOUR = "2021-02-15 03:21,2021-02-15 05:00,suspect,x\n"


@pytest.mark.parametrize(
    ("text", "line"),
    [
        (HEADER + SOUND + "\n" + OFF_THE_HOUR, 4),
        (HEADER + SOUND + "   \n" + OFF_THE_HOUR, 4),
        (HEADER + SOUND + "\t\n" + OFF_THE_HOUR, 4),
        (HEADER + TWO_LINE_NOTE + OFF_THE_HOUR, 4),
        ("\n" + HEADER + SOUND + "\n \n" + TWO_LINE_NOTE + OFF_THE_HOUR, 8),
        # chr(0xFEFF) is the byte-order mark that Excel puts first; Excel also ends every
        # line with a carriage return and a line feed.
        ((chr(0xFEFF) + HEADER + SOUND + "\n" + OFF_THE_HOUR).replace("\n", "\r\n"), 4),
        (
            "end_local,start_local,quality,note\n"
            "2021-02-15 03:00,2021-02-15 01:00,suspect,x\n"
            "\n"
            "2021-02-15 05:00,2021-02-15 03:21,suspect,x\n",
            4,
        ),
    ],
    ids=[
        "a blank line above",
        "a line of spaces above",
        "a line with a tab above",
        "a note over two lines above",
        "all of them",
        "saved by excel",
        "columns in another order",
    ],
)
def test_a_mistake_is_reported_on_the_line_where_its_row_starts(tmp_path, text, line):
    # pandas skips blank lines and reads a note over several lines as one row, but a person
    # looks for the mistake in an editor, which counts every line.
    path = tmp_path / "flags.csv"
    path.write_bytes(text.encode("utf-8"))
    with pytest.raises(build.BuildError) as caught:
        build.read_quality_flags(path)
    assert str(caught.value).startswith(f"flags.csv: line {line}: '2021-02-15 03:21' is not on")


def test_a_window_that_ends_before_it_starts_is_quoted_as_written(tmp_path):
    # The end is written without its leading zeros. The build reads it all the same, and
    # the message quotes it as it stands in the file, on line 3: line 2 is blank.
    path = tmp_path / "flags.csv"
    path.write_bytes((HEADER + "\n2021-02-15 03:00,2021-2-15 1:00,suspect,x\n").encode())
    with pytest.raises(build.BuildError) as caught:
        build.read_quality_flags(path)
    assert str(caught.value) == (
        "flags.csv: line 3: a window must end after it starts, but this one runs from "
        "'2021-02-15 03:00' to '2021-2-15 1:00'"
    )


# A note with a comma in it and no double quotes around it: five fields under a header of four.
COMMA_IN_NOTE = "2021-02-15 06:00,2021-02-15 08:00,suspect,a, b\n"


@pytest.mark.parametrize(
    ("text", "line"),
    [
        (HEADER + COMMA_IN_NOTE + SOUND, 2),
        (HEADER + SOUND + COMMA_IN_NOTE, 3),
        (HEADER + TWO_LINE_NOTE + COMMA_IN_NOTE, 4),
    ],
    ids=["in the first row", "in the last row", "below a note over two lines"],
)
def test_a_row_with_more_fields_than_the_header_is_refused_on_its_line(tmp_path, text, line):
    # In the first row, pandas would take the first field for a row label and read every
    # column one place along. Below it, pandas stops with a line count that leaves out the
    # extra lines of a note.
    path = tmp_path / "flags.csv"
    path.write_bytes(text.encode())
    with pytest.raises(build.BuildError) as caught:
        build.read_quality_flags(path)
    assert str(caught.value) == (
        f"flags.csv: line {line} has more fields than the header; a note with a comma in it "
        "needs double quotes around it"
    )


@pytest.mark.parametrize(
    ("text", "line"),
    [
        (HEADER + SOUND + '2021-02-15 06:00,2021-02-15 08:00,suspect,"never closed\n' + SOUND, 3),
        (HEADER + TWO_LINE_NOTE + '2021-02-15 06:00,2021-02-15 08:00,suspect,"a "big" one"\n', 4),
    ],
    ids=["a quote that never closes", "a quote inside a note not written twice"],
)
def test_a_double_quote_out_of_place_is_refused_on_its_line(tmp_path, text, line):
    # pandas reads the first to the end of the file and names a row by a count of its own;
    # it takes the second without a word and keeps a garbled note.
    path = tmp_path / "flags.csv"
    path.write_bytes(text.encode())
    with pytest.raises(build.BuildError) as caught:
        build.read_quality_flags(path)
    assert str(caught.value) == (
        f"flags.csv: line {line}: a double quote is out of place. A note that starts with a "
        "double quote must end with one, followed by a comma or the end of the line, and a "
        'double quote inside it is written twice ("").'
    )


def test_a_flags_file_that_pandas_cannot_read_is_named_without_its_folder(tmp_path):
    path = tmp_path / "flags.csv"
    path.write_bytes(b"")
    with pytest.raises(build.BuildError) as caught:
        build.read_quality_flags(path)
    assert str(caught.value) == "flags.csv: cannot be read (No columns to parse from file)"


def test_a_flags_file_that_another_program_holds_unshared_is_to_be_closed_there(
    tmp_path, monkeypatch
):
    # On Windows a file that another program has opened without sharing it cannot even be
    # read. The system's error carries the whole path; the message keeps the reason, names
    # the file as every other message does, and says what to do.
    path = tmp_path / "flags.csv"
    path.write_bytes((HEADER + SOUND).encode())
    opened = Path.open

    def refused_by_the_system(self, *args, **options):
        """Path.open, but the flags file is refused as if another program held it unshared."""
        if self == path:
            raise PermissionError(errno.EACCES, "Permission denied", str(self))
        return opened(self, *args, **options)

    monkeypatch.setattr(Path, "open", refused_by_the_system)
    with pytest.raises(build.BuildError) as caught:
        build.read_quality_flags(path)
    assert str(caught.value) == (
        "flags.csv: cannot be read (Permission denied); another program may have it open. Close "
        "it and run the same command again."
    )


def test_a_flags_file_that_is_not_there_or_not_utf_8_gets_the_reason_and_no_advice(tmp_path):
    path = tmp_path / "flags.csv"
    with pytest.raises(build.BuildError) as caught:
        build.read_quality_flags(path)
    # A file that is missing is not open in another program.
    assert str(caught.value) == f"flags.csv: cannot be read ({os.strerror(errno.ENOENT)})"

    # The byte-order mark with which a file saved as UTF-16, low byte first, starts.
    path.write_bytes(b"\xff\xfe")
    with pytest.raises(build.BuildError) as caught:
        build.read_quality_flags(path)
    assert str(caught.value) == (
        "flags.csv: cannot be read ('utf-8' codec can't decode byte 0xff in position 0: invalid "
        "start byte)"
    )


def test_rows_that_cannot_be_matched_to_their_lines_are_refused(tmp_path):
    # A quoted run of spaces is a row to pandas, while a line of bare spaces is skipped. Rather
    # than name a line that might be the wrong one, the file is refused.
    path = tmp_path / "flags.csv"
    path.write_bytes((HEADER + '"  "\n' + SOUND).encode())
    with pytest.raises(build.BuildError, match="its rows could not be matched to its lines"):
        build.read_quality_flags(path)


def test_a_flags_file_with_only_its_header_or_saved_by_excel_is_read(tmp_path):
    path = tmp_path / "flags.csv"
    path.write_text("start_local,end_local,quality,note\n", encoding="utf-8")
    assert build.read_quality_flags(path).empty
    # Excel writes a byte-order mark first and ends its lines with \r\n.
    path.write_bytes(
        b"\xef\xbb\xbfstart_local,end_local,quality,note\r\n"
        b"2021-02-15 01:00,2021-02-15 03:00,suspect,x\r\n"
    )
    windows = build.read_quality_flags(path)
    assert windows["start_local"].tolist() == [pd.Timestamp("2021-02-15 01:00")]
    assert windows["note"].tolist() == ["x"]


def test_a_flags_file_without_its_columns_is_refused(tmp_path):
    path = tmp_path / "flags.csv"
    path.write_text("from,to,why\n2021-02-15 01:00,2021-02-15 03:00,x\n", encoding="utf-8")
    with pytest.raises(build.BuildError, match="columns .* are missing"):
        build.read_quality_flags(path)


def test_a_header_that_lost_a_name_is_named_before_the_rows_are_counted(tmp_path):
    # The rows still have four fields, one more than this header: the mistake is in line 1,
    # and a hint about quoting a note in line 2 would send the person to the wrong place.
    path = tmp_path / "flags.csv"
    path.write_text("start_local,end_local,quality\n" + SOUND, encoding="utf-8")
    with pytest.raises(build.BuildError) as caught:
        build.read_quality_flags(path)
    assert str(caught.value) == "flags.csv: columns ['note'] are missing"


# --- population -----------------------------------------------------------------------------

# County key -> five-digit state and county code, in the order of config.COUNTIES: Dallas,
# Tarrant, Collin, Denton.
FIPS = {county.key: county.fips for county in config.COUNTIES}


def intercensal_csv(drop: str | None = None) -> bytes:
    """Texas rows in the layout of the intercensal file; population = 1000 * code + county.

    The header is the first eight columns of the real file. `code` is the file's YEAR code
    and `county` a number from 1 to 5 (see below). `drop` leaves out the rows of the county
    with that five-digit code.
    """
    lines = ["SUMLEV,STATE,COUNTY,STNAME,CTYNAME,YEAR,POPESTIMATE,POPEST_MALE"]
    # County number 1 is 48001, a Texas county that is not one of the four: the parser has
    # to leave it out. The four are numbers 2 to 5, in the order of config.COUNTIES.
    codes = {"48001": 1, **{fips: n for n, fips in enumerate(FIPS.values(), start=2)}}
    for fips, n in codes.items():
        if fips != drop:
            for code in range(1, 13):  # 1 = April 2010 base, 12 = April 2020 census
                lines.append(f"050,48,{fips[2:]},Texas,Some County,{code},{1000 * code + n},1")
    return "\n".join(lines).encode("ascii")


def vintage_csv(years: range = range(2020, 2023)) -> bytes:
    """Rows in the layout of the vintage file, Latin-1 like the real one.

    The estimate of county number n for a year is 100 * (year - 2000) + n, with the four
    counties numbered 2 to 5 as in intercensal_csv. The row of the state (SUMLEV 040) and
    a county of another state come first; the parser has to leave both out.
    """
    header = "SUMLEV,REGION,DIVISION,STATE,COUNTY,STNAME,CTYNAME,ESTIMATESBASE2020,"
    header += ",".join(f"POPESTIMATE{year}" for year in years) + ",NPOPCHG2020"
    lines = [header, "040,3,7,48,000,Texas,Texas,1," + ",".join("9" for _ in years) + ",0"]
    # One county name in the real file has a letter outside ASCII, which is why it is Latin-1.
    name = "Do\N{LATIN SMALL LETTER N WITH TILDE}a Ana County"
    lines.append(f"050,4,8,35,013,New Mexico,{name},1," + ",".join("7" for _ in years) + ",0")
    for n, fips in enumerate(FIPS.values(), start=2):
        values = ",".join(str(100 * (year - 2000) + n) for year in years)
        lines.append(f"050,3,7,48,{fips[2:]},Texas,Some County,1,{values},0")
    return "\n".join(lines).encode("latin-1")


def people(by_year: dict[int, tuple[int, int, int, int]]) -> pd.DataFrame:
    """A population table; each tuple is in the order of config.COUNTIES."""
    rows = [
        (county.key, county.fips, year, count, "hand-made")
        for year, counts in by_year.items()
        for county, count in zip(config.COUNTIES, counts, strict=True)
    ]
    return pd.DataFrame(rows, columns=list(population.COLUMNS))


def test_intercensal_file_gives_the_ten_july_estimates_of_the_four_counties():
    table = population.parse_intercensal(intercensal_csv())
    assert len(table) == 4 * 10
    assert sorted(table["year"].unique()) == list(range(2010, 2020))
    dallas = table[table["fips"] == "48113"].set_index("year")["population"]
    # YEAR code 2 is 1 July 2010 and code 11 is 1 July 2019. Dallas is county number 2 here.
    assert dallas[2010] == 2002 and dallas[2019] == 11002


def test_vintage_file_is_read_as_latin_1_and_takes_its_years_from_the_header():
    table = population.parse_vintage(vintage_csv())
    assert len(table) == 4 * 3  # no state row, no other county
    assert sorted(table["year"].unique()) == [2020, 2021, 2022]
    denton = table[table["fips"] == "48121"].set_index("year")["population"]
    assert denton[2022] == 2205  # 100 * 22 + county number 5


def test_the_two_files_join_into_one_table_per_county_and_year():
    table = population.combine(
        population.parse_intercensal(intercensal_csv()), population.parse_vintage(vintage_csv())
    )
    assert list(table.columns) == ["county", "fips", "year", "population", "source"]
    assert len(table) == 4 * 13  # four counties, 2010 to 2022
    assert sorted(table["county"].unique()) == sorted(config.COUNTY_KEYS)
    assert not table.duplicated(["county", "year"]).any()
    sources = table.groupby("source")["year"].agg(["min", "max"])
    assert sources.loc[population.INTERCENSAL_FILE].tolist() == [2010, 2019]
    assert sources.loc[population.VINTAGE_FILE].tolist() == [2020, 2022]


def test_a_census_file_without_one_of_the_counties_is_refused():
    # 48439 is Tarrant County.
    with pytest.raises(population.PopulationError, match="no rows for county codes .'48439'."):
        population.parse_intercensal(intercensal_csv(drop="48439"))


def test_a_gap_between_the_two_census_files_is_refused():
    # The intercensal rows end in 2019 and the vintage rows start in 2021 here: 2020 is in
    # neither file.
    with pytest.raises(population.PopulationError, match="expected one estimate for each year"):
        population.combine(
            population.parse_intercensal(intercensal_csv()),
            population.parse_vintage(vintage_csv(range(2021, 2023))),
        )


def test_a_file_that_is_not_a_census_table_is_refused():
    with pytest.raises(population.PopulationError, match="columns .* are missing"):
        population.parse_vintage(b"<html><body>Access denied</body></html>")


def test_shares_sum_to_one_and_later_years_reuse_the_last_estimate():
    table = people({2020: (100, 100, 100, 100), 2021: (400, 200, 200, 200)})
    shares = population.county_shares(table, [2020, 2021, 2023])

    assert list(shares.columns) == list(config.COUNTY_KEYS)
    assert list(shares.index) == [2020, 2021, 2023]
    assert shares.sum(axis=1).tolist() == pytest.approx([1.0, 1.0, 1.0])
    assert shares.loc[2020].tolist() == pytest.approx([0.25, 0.25, 0.25, 0.25])
    assert shares.loc[2021].tolist() == pytest.approx([0.4, 0.2, 0.2, 0.2])
    assert shares.loc[2023].tolist() == pytest.approx([0.4, 0.2, 0.2, 0.2])  # 2021 again


def test_shares_for_a_year_before_the_first_estimate_are_refused():
    table = people({2020: (100, 100, 100, 100)})
    with pytest.raises(population.PopulationError, match="no population estimate before 2020"):
        population.county_shares(table, [2019])


# --- the hourly dataset ------------------------------------------------------------------------

TEMPS = (10.0, 20.0, 30.0, 40.0)  # Dallas, Tarrant, Collin, Denton


def weather_table(first_utc: str, count: int) -> pd.DataFrame:
    """Weather as Open-Meteo stamps it, the same in all four counties except for temperature.

    Rain stamped on hour number i is i, sunshine is 100 i, temperature is fixed per county.
    `first_utc` is the stamp of hour number 0, and every other weather column holds 0.
    """
    stamps = pd.date_range(first_utc, periods=count, freq="h", tz="UTC").as_unit("us")
    frames = []
    for key, temp in zip(config.COUNTY_KEYS, TEMPS, strict=True):
        frame = pd.DataFrame({"ts_utc": stamps, "county": key})
        for column in weather.VALUE_COLUMNS:
            frame[column] = 0.0
        frame["temp_c"] = temp
        frame["precip_mm"] = np.arange(count, dtype="float64")
        frame["shortwave_wm2"] = 100.0 * np.arange(count)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def dataset_for(load: pd.DataFrame, weather_hours: tuple[str, int], by_year: dict) -> pd.DataFrame:
    """The dataset that the build makes of `load`, with no window in the flags file.

    `weather_hours` is the first stamp (UTC) and the number of hours of weather_table, and
    `by_year` the population given to people().
    """
    marked = build.apply_quality_flags(load, NO_FLAGS)
    return build.build_dataset(marked, weather_table(*weather_hours), people(by_year))


def test_dataset_has_exactly_the_promised_columns():
    load = hourly_load("2021-01-01 00:00", 3)
    dataset = dataset_for(load, ("2021-01-01 00:00", 24), {2021: (1, 1, 1, 1)})
    # The columns of DETAILS.md's table under "data/processed/dataset_hourly.parquet", in order.
    assert list(dataset.columns) == [
        "ts_utc",
        "ts_local",
        "load_mw",
        "quality",
        "temp_c_dallas",
        "temp_c_tarrant",
        "temp_c_collin",
        "temp_c_denton",
        "temp_c",
        "dew_point_c",
        "rel_humidity_pct",
        "apparent_temp_c",
        "precip_mm",
        "cloud_cover_pct",
        "shortwave_wm2",
        "wind_speed_ms",
        "pressure_hpa",
    ]  # no wind direction: a compass angle cannot be averaged
    assert dataset["ts_utc"].tolist() == load["ts_utc"].tolist()
    assert dataset["load_mw"].tolist() == [10_000.0, 10_001.0, 10_002.0]
    assert str(dataset["ts_local"].dtype) == "datetime64[us, America/Chicago]"


def test_counties_are_weighted_by_their_population_in_that_local_year():
    # Local hours 22:00 and 23:00 on 31 Dec 2020, then 00:00 and 01:00 on 1 Jan 2021.
    load = hourly_load("2020-12-31 22:00", 4)
    by_year = {2020: (100, 100, 100, 100), 2021: (400, 200, 200, 200)}
    dataset = dataset_for(load, ("2021-01-01 00:00", 24), by_year)

    assert dataset["temp_c_dallas"].tolist() == [10.0] * 4
    assert dataset["temp_c_denton"].tolist() == [40.0] * 4
    # 2020: a plain mean of 10, 20, 30, 40. 2021: 0.4 * 10 + 0.2 * (20 + 30 + 40).
    assert dataset["temp_c"].tolist() == pytest.approx([25.0, 25.0, 22.0, 22.0])


def test_years_after_the_last_estimate_use_the_last_weights():
    load = hourly_load("2023-06-01 00:00", 2)
    by_year = {2020: (100, 100, 100, 100), 2021: (400, 200, 200, 200)}
    dataset = dataset_for(load, ("2023-06-01 00:00", 24), by_year)
    assert dataset["temp_c"].tolist() == pytest.approx([22.0, 22.0])  # the shares of 2021


def test_rain_and_sunshine_come_from_the_stamp_at_the_end_of_the_hour():
    # The load hour 00:00 to 01:00 CST starts at 06:00 UTC, hour number 6 of this weather.
    load = hourly_load("2021-01-01 00:00", 3)
    dataset = dataset_for(load, ("2021-01-01 00:00", 24), {2021: (1, 1, 1, 1)})
    assert dataset["precip_mm"].tolist() == pytest.approx([7.0, 8.0, 9.0])  # stamped 07, 08, 09
    assert dataset["shortwave_wm2"].tolist() == pytest.approx([700.0, 800.0, 900.0])
    assert dataset["temp_c"].tolist() == pytest.approx([25.0, 25.0, 25.0])  # stamped 06, 07, 08


def test_hours_that_have_no_weather_yet_stay_empty():
    load = hourly_load("2021-01-01 00:00", 5)  # 06:00 to 10:00 UTC
    dataset = dataset_for(load, ("2021-01-01 00:00", 9), {2021: (1, 1, 1, 1)})  # ends at 08:00 UTC
    assert dataset["temp_c"].notna().tolist() == [True, True, True, False, False]
    assert dataset["temp_c_collin"].notna().tolist() == [True, True, True, False, False]
    # The total over 08:00 to 09:00 would be stamped 09:00, which is not published yet.
    assert dataset["precip_mm"].notna().tolist() == [True, True, False, False, False]
    assert len(dataset) == 5  # the load hours are all still there


def test_weather_that_starts_after_the_load_is_refused():
    load = hourly_load("2021-01-01 00:00", 3)
    with pytest.raises(build.BuildError, match="download the weather for the earlier years"):
        dataset_for(load, ("2021-01-01 12:00", 24), {2021: (1, 1, 1, 1)})


# --- a complete miniature project ---------------------------------------------------------------

# An .xlsx workbook is a zip of XML files. These are the four that say what the zip holds and
# where its one sheet is, the same in every workbook made here; xlsx() adds the sheet. ERCOT's
# own Native_Load_2021.xlsx has these four, with the same namespace addresses, and more parts
# (among them styles, a theme and a table of shared strings) that calamine, the reader the
# build uses, does without.
XLSX_PARTS = {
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


def zipped(members: dict[str, str | bytes]) -> bytes:
    """A zip file, made in memory, with one member for each name and its content."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def xlsx(rows: list[list]) -> bytes:
    """The smallest workbook Excel readers accept: one sheet, text and number cells."""

    def cell(value) -> str:
        """One cell. Text is written inside the cell (inlineStr): no table of shared strings."""
        if value is None:
            return "<c/>"
        if isinstance(value, str):
            return f'<c t="inlineStr"><is><t>{escape(value)}</t></is></c>'
        return f"<c><v>{value!r}</v></c>"

    body = "".join("<row>" + "".join(cell(value) for value in row) + "</row>" for row in rows)
    sheet = (
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"<sheetData>{body}</sheetData></worksheet>"
    )
    return zipped({**XLSX_PARTS, "xl/worksheets/sheet1.xml": sheet})


def ercot_zip(hours: int, wrong_total_in_row: int | None = None) -> bytes:
    """The first `hours` hours of 2021 as ERCOT would post them: an .xlsx inside a zip.

    Every zone holds 100 + i in hour i, except that hour 30 has no values at all.
    The ERCOT column holds the sum of the eight zones, except in the hour given as
    `wrong_total_in_row`, where it is 500 MW more. Hours are counted from 0, and hour i is
    on sheet row i + 2. The zone headers are those of the files from 2017 on, and the hour
    labels are text, as in those files. The zip and the workbook inside it have the names
    of ERCOT's own 2021 file.
    """
    header = ["Hour Ending", "COAST", "EAST", "FWEST", "NORTH", "NCENT", "SOUTH", "SCENT", "WEST"]
    rows: list[list] = [[*header, "ERCOT"]]
    for i in range(hours):
        # Labelled by the end of the hour, as ERCOT does: 01:00 to 24:00 of the local day on
        # which the hour starts. That is enough for January, which has no clock change.
        label = f"01/{1 + i // 24:02d}/2021 {1 + i % 24:02d}:00"
        zone, total = 100.0 + i, 8 * (100.0 + i)
        if i == wrong_total_in_row:
            total += 500.0
        rows.append([label] + ([None] * 9 if i == 30 else [zone] * 8 + [total]))
    return zipped({"Native_Load_2021.xlsx": xlsx(rows)})


def open_meteo_json(first_utc: str, count: int) -> bytes:
    """A four-county answer; every variable of county number c is 10 c + 1 in every hour.

    Counties are numbered from 0 in the order of config.COUNTIES, so Dallas holds 1, Tarrant
    11, Collin 21 and Denton 31. `first_utc` is the first of `count` hourly stamps, in UTC.
    """
    times = pd.date_range(first_utc, periods=count, freq="h").strftime("%Y-%m-%dT%H:%M")
    # The three units that the reader of these files checks (weather._EXPECTED_UNITS).
    units = {"temperature_2m": "\N{DEGREE SIGN}C", "wind_speed_10m": "m/s", "precipitation": "mm"}
    locations = []
    for c, county in enumerate(config.COUNTIES):
        hourly = {variable: [10.0 * c + 1] * count for variable in config.WEATHER_VARIABLES}
        # Among other things, the reader checks in each location the point asked for (to within
        # one ERA5 cell), times in UTC, the units above, and a value of each variable per stamp.
        locations.append(
            {
                "latitude": county.lat,
                "longitude": county.lon,
                "utc_offset_seconds": 0,
                "hourly_units": units,
                "hourly": {"time": list(times), **hourly},
            }
        )
    return json.dumps(locations).encode()


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A project folder with two days of load, three of weather, and a study that starts in 2021."""
    # Every path of config that the build and the Census download read or write is pointed
    # into pytest's temporary folder, so the project's own data/ and reference/ are untouched.
    # monkeypatch puts config back as it was when the test ends.
    raw, processed = tmp_path / "data" / "raw", tmp_path / "data" / "processed"
    paths = {
        "RAW_DIR": raw,
        "MANIFEST_JSON": raw / "manifest.json",
        "RAW_ERCOT_DIR": raw / "ercot",
        "RAW_WEATHER_DIR": raw / "openmeteo",
        "RAW_CENSUS_2010S_DIR": raw / "census" / "county_2010s",
        "RAW_CENSUS_2020S_DIR": raw / "census" / "county_2020s",
        "QUALITY_FLAGS_CSV": tmp_path / "reference" / "load_quality_flags.csv",
        # No table is put there: a build in this folder must not read the one that comes
        # with the project, or its log would depend on where that table happens to end.
        "ARCHIVE_VS_OPERATIONAL_CSV": tmp_path / "reference" / "archive_vs_operational_daily.csv",
        "LOAD_PARQUET": processed / "load_hourly.parquet",
        "WEATHER_PARQUET": processed / "weather_hourly.parquet",
        "POPULATION_PARQUET": processed / "population_annual.parquet",
        "DATASET_PARQUET": processed / "dataset_hourly.parquet",
    }
    for name, path in paths.items():
        monkeypatch.setattr(config, name, path)
    monkeypatch.setattr(config, "FIRST_YEAR", 2021)

    # One raw file per source, each where the download would put it (see "raw file layout"
    # in config), and a flags file with one window.
    files = {
        raw / "ercot" / "2021" / "Native_Load_2021.zip": ercot_zip(48),
        raw / "openmeteo" / "2021" / "era5.json": open_meteo_json("2021-01-01 00:00", 72),
        paths["RAW_CENSUS_2010S_DIR"] / population.INTERCENSAL_FILE: intercensal_csv(),
        paths["RAW_CENSUS_2020S_DIR"] / population.VINTAGE_FILE: vintage_csv(),
        paths["QUALITY_FLAGS_CSV"]: (
            b"start_local,end_local,quality,note,source\n"
            b"2021-01-01 10:00,2021-01-01 12:00,suspect,made up for the test,nobody\n"
        ),
    }
    for path, content in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return tmp_path


def test_build_writes_the_four_files_with_the_promised_shapes(project):
    lines: list[str] = []
    build.build_all(log=lines.append)

    load = pd.read_parquet(config.LOAD_PARQUET)
    assert list(load.columns) == [
        "ts_utc",
        "ts_local",
        *config.ZONES,
        "ercot",
        "quality",
        "quality_note",
    ]
    assert len(load) == 48
    assert str(load["ts_utc"].dtype) == "datetime64[us, UTC]"
    assert str(load["ts_local"].dtype) == "datetime64[us, America/Chicago]"
    assert load["ts_utc"].iloc[0] == utc("2021-01-01 06:00")  # 00:00 CST on 1 January
    assert load["north_central"].iloc[5] == 105.0  # 100 + i in hour i (see ercot_zip)
    # The window of the fixture covers the hours that start at 10:00 and 11:00 on 1 January,
    # and hour 30 of ercot_zip has no values.
    assert load["quality"].value_counts().to_dict() == {"ok": 45, "suspect": 2, "missing": 1}
    assert load.loc[load["quality"] == "suspect", "ts_local"].dt.hour.tolist() == [10, 11]
    assert load.loc[30, list(config.ZONES)].isna().all() and load.loc[30, "quality"] == "missing"

    hourly = pd.read_parquet(config.WEATHER_PARQUET)
    assert list(hourly.columns) == ["ts_utc", "county", *config.WEATHER_VARIABLES.values()]
    assert len(hourly) == 72 * 4
    assert hourly["ts_utc"].iloc[0] == utc("2021-01-01 00:00")  # as stamped, not shifted

    people_table = pd.read_parquet(config.POPULATION_PARQUET)
    assert list(people_table.columns) == ["county", "fips", "year", "population", "source"]
    assert len(people_table) == 4 * 13  # four counties, 2010 to 2022

    dataset = pd.read_parquet(config.DATASET_PARQUET)
    assert len(dataset) == 48 and dataset["ts_utc"].tolist() == load["ts_utc"].tolist()
    assert dataset["load_mw"].iloc[5] == 105.0 and np.isnan(dataset["load_mw"].iloc[30])
    assert dataset["quality"].tolist() == load["quality"].tolist()
    assert dataset["temp_c_tarrant"].iloc[0] == 11.0  # county number 1 of open_meteo_json
    # Shares in 2021 are 2102, 2103, 2104, 2105 out of 8414 (see vintage_csv).
    # The temperatures of the four counties are 1, 11, 21 and 31 (see open_meteo_json).
    expected = (1 * 2102 + 11 * 2103 + 21 * 2104 + 31 * 2105) / 8414
    assert dataset["temp_c"].tolist() == pytest.approx([expected] * 48)
    assert dataset.drop(columns="load_mw").notna().all(axis=None)

    assert any(line.startswith("wrote ") and "dataset_hourly.parquet" in line for line in lines)


def test_the_build_command_returns_0_and_1_and_reports_what_is_wrong(project, capsys):
    assert cli.main(["build"]) == 0
    assert "wrote " in capsys.readouterr().out

    (config.RAW_WEATHER_DIR / "2021" / "era5.json").unlink()
    assert cli.main(["build"]) == 1
    assert "error: no weather files under" in capsys.readouterr().err


def test_a_zone_gap_that_nobody_has_explained_stops_the_build(project):
    path = config.RAW_ERCOT_DIR / "2021" / "Native_Load_2021.zip"
    path.write_bytes(ercot_zip(48, wrong_total_in_row=20))  # 20:00 on 1 January, not flagged
    with pytest.raises(build.BuildError) as caught:
        build.build_all(log=lambda line: None)
    message = str(caught.value)
    # The header is sheet row 1, so hour 21 of the year (00:00 is hour 1) is on sheet row 22.
    assert message.startswith(
        "Native_Load_2021.zip: sheet row 22, the hour starting 2021-01-01 20:00 Central"
    )
    assert "500.0 MW" in message
    assert not config.LOAD_PARQUET.exists()  # nothing is written when a check fails


def test_a_zone_gap_inside_a_suspect_window_is_reported_and_kept(project):
    path = config.RAW_ERCOT_DIR / "2021" / "Native_Load_2021.zip"
    path.write_bytes(ercot_zip(48, wrong_total_in_row=11))  # 11:00, inside the suspect window
    lines: list[str] = []
    build.build_all(log=lines.append)
    reported = [line for line in lines if "differ from the ERCOT total in 1 hours" in line]
    assert len(reported) == 1 and reported[0].endswith("all of them are inside suspect windows")
    assert config.LOAD_PARQUET.exists()


@pytest.mark.parametrize("code", ["load_shed", "sources_disagree"])
def test_a_window_with_another_code_does_not_explain_a_zone_gap(project, code):
    # A gap says that the split between zones is wrong, and only "suspect" says that too.
    flags_csv = config.QUALITY_FLAGS_CSV
    flags_csv.write_bytes(flags_csv.read_bytes().replace(b"suspect", code.encode()))
    path = config.RAW_ERCOT_DIR / "2021" / "Native_Load_2021.zip"
    path.write_bytes(ercot_zip(48, wrong_total_in_row=11))  # 11:00, inside that window
    with pytest.raises(build.BuildError) as caught:
        build.build_all(log=lambda line: None)
    message = str(caught.value)
    assert message.startswith(
        "Native_Load_2021.zip: sheet row 13, the hour starting 2021-01-01 11:00 Central"
    )
    assert "load_quality_flags.csv has no suspect window for this hour (1 such hours" in message
    assert not config.LOAD_PARQUET.exists()


def test_a_raw_file_in_an_unknown_layout_is_named_in_the_error(project):
    path = config.RAW_ERCOT_DIR / "2021" / "Native_Load_2021.zip"
    path.write_bytes(
        zipped({"Native_Load_2021.xlsx": xlsx([["Hour Ending"], ["01/01/2021 01:00"]])})
    )
    with pytest.raises(ercot.ArchiveError, match="Native_Load_2021.zip: expected one column"):
        build.build_all(log=lambda line: None)


def test_missing_or_surplus_raw_files_are_explained(project):
    (config.RAW_ERCOT_DIR / "2021" / "stray copy.zip").write_bytes(b"x")
    with pytest.raises(build.BuildError, match="holds 2 files, expected exactly one"):
        build.build_all(log=lambda line: None)
    for path in (config.RAW_ERCOT_DIR / "2021").iterdir():
        path.unlink()
    with pytest.raises(
        build.BuildError, match="no ERCOT files under .* run `uv run dfwload download`"
    ):
        build.build_all(log=lambda line: None)


def test_a_year_missing_in_the_middle_is_named(project):
    # What the two files hold does not matter: the gap between the folders is found before
    # any file is read.
    for year in ("2019", "2021"):
        folder = config.RAW_WEATHER_DIR / year
        folder.mkdir(exist_ok=True)
        (folder / "era5.json").write_bytes(b"[]")
    with pytest.raises(build.BuildError, match=r"the weather files for \[2020\] are missing"):
        build.build_weather()


def test_ercot_folders_from_before_the_first_year_are_ignored(project):
    # The download never fetches them, so telling the reader to run it would not help.
    early = config.RAW_ERCOT_DIR / "2005"
    early.mkdir()
    (early / "ercot_2005.xls").write_bytes(b"never read")
    lines: list[str] = []
    build.build_all(log=lines.append)
    assert "load: the ERCOT folders 2005 are ignored, because config.FIRST_YEAR is 2021" in lines
    assert len(pd.read_parquet(config.LOAD_PARQUET)) == 48


def test_windows_that_cover_no_hour_are_named_but_not_refused(project):
    # One window after the two days of load, one on the hour that the spring change skips,
    # after a blank line (which counts, as it does in an editor). Their times are quoted as
    # written, so that they can be searched for.
    flags_csv = config.QUALITY_FLAGS_CSV
    flags_csv.write_bytes(
        flags_csv.read_bytes()
        + b"\n"
        + b"2021-06-01 00:00,2021-06-02 00:00,suspect,after the data,nobody\n"
        + b"2021-3-14 2:00,2021-03-14 03:00,suspect,the skipped hour,nobody\n"
    )
    lines: list[str] = []
    build.build_all(log=lines.append)
    assert (
        "load: in load_quality_flags.csv these windows cover no hour of the load data (expected "
        "for a window after the data or on the hour skipped in spring): line 4, "
        "'2021-06-01 00:00' to '2021-06-02 00:00'; line 5, '2021-3-14 2:00' to '2021-03-14 03:00'"
    ) in lines
    assert config.LOAD_PARQUET.exists()


# The header of reference/archive_vs_operational_daily.csv. Of the rows below it, the build
# reads one thing only: the day at the start of the last line that is not blank.
COMPARISON_HEADER = b"day,paired_hours,ratio,eligible,usual,deviation,flagged\n"


def comparison_table(project: Path, content: bytes | None) -> None:
    """Put a daily table of the comparison behind sources_disagree in `project`, or none.

    It goes where the `project` fixture points config, in the folder of the test itself.
    """
    if content is not None:
        (project / "reference" / "archive_vs_operational_daily.csv").write_bytes(content)


def test_the_build_names_the_load_hours_after_the_comparison(project):
    # The two days of load run one day past a comparison that ends on 1 January 2021.
    without_table = build.build_load(log=lambda line: None)
    comparison_table(
        project, COMPARISON_HEADER + b"2020-12-31,0,,0,,,0\n2021-01-01,24,1.000000,1,,,0\n"
    )
    lines: list[str] = []
    load = build.build_load(log=lines.append)
    # The code reaches data/processed with the build that follows the write, so the line
    # names all three commands.
    assert (
        "load: the comparison behind sources_disagree ends on 2021-01-01; the 24 hours after it "
        "carry no sources_disagree code until `uv run dfwload download --only eia`, `uv run "
        "dfwload compare --write` and `uv run dfwload build` are run"
    ) in lines
    pd.testing.assert_frame_equal(load, without_table)  # a line in the log, nothing more


def test_a_single_hour_after_the_comparison_is_named_as_one(project):
    path = config.RAW_ERCOT_DIR / "2021" / "Native_Load_2021.zip"
    path.write_bytes(ercot_zip(25))  # 1 January 2021 and the first hour of 2 January
    comparison_table(project, COMPARISON_HEADER + b"2021-01-01,24,1.000000,1,,,0\n")
    lines: list[str] = []
    build.build_load(log=lines.append)
    assert (
        "load: the comparison behind sources_disagree ends on 2021-01-01; the hour after it "
        "carries no sources_disagree code until `uv run dfwload download --only eia`, `uv run "
        "dfwload compare --write` and `uv run dfwload build` are run"
    ) in lines


@pytest.mark.parametrize(
    "content",
    [
        None,
        COMPARISON_HEADER + b"2021-01-02,24,1.000000,1,,,0\n",
        COMPARISON_HEADER + b"2021-01-05,24,1.000000,1,,,0\n\n",
        COMPARISON_HEADER,
        COMPARISON_HEADER + b"2021-02-30,24,1.000000,1,,,0\n",
        COMPARISON_HEADER + b"2021-1-01,24,1.000000,1,,,0\n",
        COMPARISON_HEADER + b"written by hand\n",
        b"\xff\xfe\x00",
    ],
    ids=[
        "no table",
        "ends with the load",
        "ends after the load",
        "only a header",
        "not a day of the calendar",
        "not a day as the table writes it",
        "not a day at all",
        "not UTF-8",
    ],
)
def test_the_build_says_nothing_of_a_comparison_that_covers_the_load_or_that_it_cannot_read(
    project, content
):
    comparison_table(project, content)
    lines: list[str] = []
    build.build_all(log=lines.append)
    assert not any("the comparison behind sources_disagree" in line for line in lines)
    assert config.LOAD_PARQUET.exists()


def test_an_interrupted_build_leaves_the_files_of_the_last_complete_one(project, monkeypatch):
    build.build_all(log=lambda line: None)
    processed = config.LOAD_PARQUET.parent
    before = {path.name: path.read_bytes() for path in processed.iterdir()}
    # A longer window makes another load table, and that is the first file to be written.
    flags_csv = config.QUALITY_FLAGS_CSV
    flags_csv.write_bytes(flags_csv.read_bytes().replace(b"12:00", b"13:00"))
    written = []
    to_parquet = pd.DataFrame.to_parquet

    def stopped_at_the_third_file(table, path, **options):
        """DataFrame.to_parquet, except that Ctrl+C comes before the third file is written.

        The first two of the four new files are then on disk under their temporary names,
        which the build has to clear away.
        """
        if len(written) == 2:
            raise KeyboardInterrupt
        written.append(path)
        to_parquet(table, path, **options)

    with monkeypatch.context() as patch:
        patch.setattr(pd.DataFrame, "to_parquet", stopped_at_the_third_file)
        with pytest.raises(KeyboardInterrupt):
            build.build_all(log=lambda line: None)
    assert {path.name: path.read_bytes() for path in processed.iterdir()} == before

    build.build_all(log=lambda line: None)  # the same build, this time to the end
    assert config.LOAD_PARQUET.read_bytes() != before["load_hourly.parquet"]


# The names of the four processed files, in the order in which sorted() puts them: what
# data/processed holds after a build that left nothing else behind.
PROCESSED_FILES = [
    "dataset_hourly.parquet",
    "load_hourly.parquet",
    "population_annual.parquet",
    "weather_hourly.parquet",
]


def processed_files() -> dict[str, bytes]:
    """Every file in data/processed, by name, with its bytes."""
    return {path.name: path.read_bytes() for path in config.LOAD_PARQUET.parent.iterdir()}


def a_second_build_waiting() -> dict[str, bytes]:
    """Build once, then change the flags file so that the next build makes another load file.

    Returns data/processed as the first build left it.
    """
    build.build_all(log=lambda line: None)
    flags_csv = config.QUALITY_FLAGS_CSV
    flags_csv.write_bytes(flags_csv.read_bytes().replace(b"12:00", b"13:00"))
    return processed_files()


def replace_except(stopped, error, after: bool = False):
    """os.replace, except that the moves `stopped(source, target)` picks raise `error()`.

    With `after`, such a move is made first and the error comes just after it.
    """
    real = os.replace

    def replace(source, target):
        stop = stopped(Path(source), Path(target))
        if after or not stop:
            real(source, target)
        if stop:
            raise error()

    return replace


def access_denied() -> PermissionError:
    """A refusal by the system to move a file; the build's messages quote its text."""
    return PermissionError(errno.EACCES, "Access is denied")


def test_a_file_another_program_holds_open_stops_the_build_and_changes_nothing(
    project, monkeypatch, capsys
):
    # On Windows a file that another program has open (a pyarrow ParquetFile kept in a
    # notebook, say) can be neither moved nor replaced. The dataset is the last of the four.
    before = a_second_build_waiting()
    with monkeypatch.context() as patch:
        held = config.DATASET_PARQUET
        patch.setattr(os, "replace", replace_except(lambda s, t: held in (s, t), access_denied))
        with pytest.raises(build.BuildError) as caught:
            build.build_all(log=lambda line: None)
        assert cli.main(["build"]) == 1
    assert str(caught.value) == (
        "dataset_hourly.parquet could not be replaced (Access is denied); another program may "
        "have it open. Close it and run `uv run dfwload build` again. data/processed is "
        "unchanged."
    )
    assert capsys.readouterr().err == f"error: {caught.value}\n"
    assert processed_files() == before  # the same files, byte for byte, and nothing beside them

    build.build_all(log=lambda line: None)  # once the file is free, the build goes through
    assert config.LOAD_PARQUET.read_bytes() != before["load_hourly.parquet"]


# What a made-up .old file holds, so that a test can tell that the build left it as it was.
CRASHED = b"from a build that crashed"


def test_a_copy_left_by_a_crashed_build_may_be_the_file_that_is_open(project, monkeypatch):
    # Each file in place is moved aside onto <name>.old. A file of that name left by a build
    # that crashed is replaced by the move, unless another program has it open: Windows
    # then refuses the move, and nothing tells which of the two files is the one held. The
    # dataset is the last of the four, so the three moves before its own are undone first.
    before = a_second_build_waiting()
    left = config.DATASET_PARQUET.with_name("dataset_hourly.parquet.old")
    left.write_bytes(CRASHED)
    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", replace_except(lambda s, t: t == left, access_denied))
        with pytest.raises(build.BuildError) as caught:
            build.build_all(log=lambda line: None)
    assert str(caught.value) == (
        "dataset_hourly.parquet could not be replaced (Access is denied); another program may "
        "have it open, or have dataset_hourly.parquet.old open, a copy that an earlier build left "
        "behind. Close it and run `uv run dfwload build` again. data/processed is unchanged."
    )
    assert processed_files() == {**before, left.name: CRASHED}

    build.build_all(log=lambda line: None)  # once the copy is free, the build goes through
    assert sorted(processed_files()) == PROCESSED_FILES


def test_a_copy_left_by_a_crashed_build_is_not_blamed_for_a_move_that_spares_it(
    project, monkeypatch
):
    # A build that crashed between its moves left the dataset under its .old name only. The
    # next build has no dataset to move aside, so nothing is moved onto that copy: when the
    # new dataset cannot move in, the copy is not what stands in its way.
    before = a_second_build_waiting()
    dataset = config.DATASET_PARQUET
    left = dataset.with_name("dataset_hourly.parquet.old")
    os.replace(dataset, left)
    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", replace_except(lambda s, t: t == dataset, access_denied))
        with pytest.raises(build.BuildError) as caught:
            build.build_all(log=lambda line: None)
    assert str(caught.value) == (
        "dataset_hourly.parquet could not be replaced (Access is denied); another program may "
        "have it open. Close it and run `uv run dfwload build` again. data/processed is "
        "unchanged."
    )
    before[left.name] = before.pop(dataset.name)  # where it lay before that build, too
    assert processed_files() == before


@pytest.mark.parametrize(
    ("source", "error", "after"),
    [
        # `source` names the file whose move is stopped: a name ending in .partial is a new
        # file on its way in, a plain name a file of the last build on its way aside. With
        # `after`, the move is made and the error comes just after it (see replace_except).
        ("dataset_hourly.parquet.partial", access_denied, False),
        ("dataset_hourly.parquet", KeyboardInterrupt, False),
        ("weather_hourly.parquet.partial", KeyboardInterrupt, False),
        ("population_annual.parquet", KeyboardInterrupt, True),
    ],
    ids=[
        "moving the new dataset in fails",
        "ctrl+c moving files aside",
        "ctrl+c moving files in",
        "ctrl+c just after a move",
    ],
)
def test_a_build_stopped_while_moving_its_files_undoes_every_move(
    project, monkeypatch, source, error, after
):
    before = a_second_build_waiting()
    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", replace_except(lambda s, t: s.name == source, error, after))
        with pytest.raises(build.BuildError if error is access_denied else KeyboardInterrupt):
            build.build_all(log=lambda line: None)
    assert processed_files() == before


def test_a_build_that_cannot_undo_its_moves_says_so(project, monkeypatch):
    a_second_build_waiting()
    load = config.LOAD_PARQUET
    with monkeypatch.context() as patch:
        held = config.DATASET_PARQUET
        stuck = load.with_name(load.name + ".old")  # cannot go back to its place
        patch.setattr(
            os, "replace", replace_except(lambda s, t: held in (s, t) or s == stuck, access_denied)
        )
        with pytest.raises(build.BuildError) as caught:
            build.build_all(log=lambda line: None)
    assert str(caught.value) == (
        "the build stopped while replacing dataset_hourly.parquet, and the files moved before "
        "it could not all be put back (Access is denied): data/processed may mix this build "
        "and the last one, and some files may be there only under a name ending in .old. Run "
        "`uv run dfwload build` again."
    )
    build.build_all(log=lambda line: None)  # what is left behind does not stop the next build
    assert sorted(processed_files()) == PROCESSED_FILES


def test_files_left_by_a_crashed_build_are_cleared_by_the_next_one(project):
    processed = config.LOAD_PARQUET.parent
    build.build_all(log=lambda line: None)
    (processed / "load_hourly.parquet.old").write_bytes(b"from a build that crashed")
    (processed / "weather_hourly.parquet.partial").write_bytes(b"half written")
    # On Windows a read-only file can be neither replaced nor deleted.
    read_only = processed / "dataset_hourly.parquet.old"
    read_only.write_bytes(b"from a build that crashed")
    read_only.chmod(stat.S_IREAD)
    build.build_all(log=lambda line: None)
    assert sorted(processed_files()) == PROCESSED_FILES


def test_a_read_only_file_is_not_replaced_and_the_build_says_so(project, monkeypatch, capsys):
    before = a_second_build_waiting()
    access = os.access

    def load_file_read_only(path, mode, **options):
        """os.access, except that the load file is said not to be writable."""
        if Path(path) == config.LOAD_PARQUET and mode & os.W_OK:
            return False
        return access(path, mode, **options)

    with monkeypatch.context() as patch:
        patch.setattr(os, "access", load_file_read_only)
        with pytest.raises(build.BuildError) as caught:
            build.build_all(log=lambda line: None)
        assert cli.main(["build"]) == 1
    assert str(caught.value) == (
        "load_hourly.parquet is read-only; clear the read-only setting and run `uv run dfwload "
        "build` again. data/processed is unchanged."
    )
    assert capsys.readouterr().err == f"error: {caught.value}\n"
    assert processed_files() == before


def test_a_copy_of_the_last_build_that_cannot_be_deleted_is_named(project, monkeypatch, capsys):
    before = a_second_build_waiting()
    unlink = Path.unlink

    def held_open(self, missing_ok=False):
        """Path.unlink, except that the copy of the last load file cannot be deleted."""
        if self.name == "load_hourly.parquet.old":
            raise PermissionError(errno.EACCES, "Access is denied", str(self))
        unlink(self, missing_ok=missing_ok)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", held_open)
        with pytest.raises(build.BuildError) as caught:
            build.build_all(log=lambda line: None)
        assert cli.main(["build"]) == 1
    assert str(caught.value) == (
        "the new files are all in place, but what is left of the last build could not be "
        "deleted: load_hourly.parquet.old (Access is denied). Nothing needs it: delete it by "
        "hand once no program has it open."
    )
    assert capsys.readouterr().err == f"error: {caught.value}\n"
    assert config.LOAD_PARQUET.read_bytes() != before["load_hourly.parquet"]  # the new build

    build.build_all(log=lambda line: None)  # the copy left behind does not stop the next build
    assert sorted(processed_files()) == PROCESSED_FILES


def test_several_copies_that_cannot_be_deleted_are_named_together(project, monkeypatch):
    a_second_build_waiting()
    held = {"load_hourly.parquet.old", "weather_hourly.parquet.old"}
    unlink = Path.unlink

    def held_open(self, missing_ok=False):
        """Path.unlink, except that the two copies named in `held` cannot be deleted."""
        if self.name in held:
            raise PermissionError(errno.EACCES, "Access is denied", str(self))
        unlink(self, missing_ok=missing_ok)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", held_open)
        with pytest.raises(build.BuildError) as caught:
            build.build_all(log=lambda line: None)
    assert str(caught.value) == (
        "the new files are all in place, but what is left of the last build could not be "
        "deleted: load_hourly.parquet.old (Access is denied), weather_hourly.parquet.old "
        "(Access is denied). Nothing needs them: delete them by hand once no program has them "
        "open."
    )


# --- census files and the command line -----------------------------------------------------------


class FakeClient:
    """Stands in for download.Client: answers from a dict and records what it was asked."""

    def __init__(self, answers: dict[str, bytes]):
        self.answers = answers
        self.asked: list[str] = []

    def get(self, url, *, pause, known=None):
        """The answer kept for `url`, as download.Client.get returns one; no pause is made.

        Every answer is called text/csv and has neither an ETag nor a Last-Modified date. An
        address that is not in `answers` raises a KeyError, which fails the test. It takes
        neither keep_gzip nor max_bytes: download._fetch_file passes those for EIA's
        half-year files only.
        """
        self.asked.append(url)
        return download.Fetched(url, self.answers[url], "text/csv", None, None)


def test_census_files_are_fetched_once_and_kept_under_their_own_names(project):
    for folder in (config.RAW_CENSUS_2010S_DIR, config.RAW_CENSUS_2020S_DIR):
        for path in folder.iterdir():
            path.unlink()
    answers = {
        config.CENSUS_COUNTY_2010S_URL: intercensal_csv(),
        config.CENSUS_COUNTY_2020S_URL: vintage_csv(),
    }
    client = FakeClient(answers)
    download.download_census(force=False, client=client, log=lambda line: None)
    assert client.asked == list(answers)
    # Each file keeps the name it has in its address in config (population.VINTAGE_FILE,
    # population.INTERCENSAL_FILE), and the manifest names it by its path under data/raw.
    saved = config.RAW_CENSUS_2020S_DIR / "co-est2025-alldata.csv"
    assert saved.read_bytes() == vintage_csv()
    manifest = json.loads(config.MANIFEST_JSON.read_text(encoding="utf-8"))
    assert sorted(manifest) == [
        "census/county_2010s/cc-est2020int-agesex-48.csv",
        "census/county_2020s/co-est2025-alldata.csv",
    ]

    again = FakeClient(answers)
    download.download_census(force=False, client=again, log=lambda line: None)
    assert again.asked == []  # both are on disk and intact


def test_a_census_answer_that_is_not_the_table_is_not_saved(project):
    # FakeClient calls every answer text/csv, so the web page is known by how its body starts.
    for path in config.RAW_CENSUS_2010S_DIR.iterdir():
        path.unlink()
    client = FakeClient(
        {config.CENSUS_COUNTY_2010S_URL: b"<html><body>Access denied</body></html>"}
    )
    with pytest.raises(download.DownloadError, match="web page instead of the file"):
        download.download_census(force=False, client=client, log=lambda line: None)
    assert list(config.RAW_CENSUS_2010S_DIR.iterdir()) == []


def test_download_command_passes_years_and_options_on(monkeypatch):
    calls = []
    monkeypatch.setattr(
        download, "download_all", lambda years, *, only, force: calls.append((years, only, force))
    )
    assert cli.main(["download", "--years", "2015-2017", "--only", "weather", "--force"]) == 0
    assert cli.main(["download", "--years", "2020"]) == 0
    assert cli.main(["download"]) == 0

    # Both ends of --years are included; without it the years run from config.FIRST_YEAR to
    # the current year (UTC).
    assert calls[0] == (range(2015, 2018), "weather", True)
    assert calls[1] == (range(2020, 2021), None, False)
    years, only, force = calls[2]
    assert years[0] == config.FIRST_YEAR and years[-1] == pd.Timestamp.now(tz="UTC").year
    assert (only, force) == (None, False)


@pytest.mark.parametrize("years", ["2011-2015", "2020-2019", "2012-2999", "twenty", "2012-"])
def test_download_command_refuses_years_outside_the_study_window(years, capsys):
    # In turn: a start before config.FIRST_YEAR (2012), the last year before the first, an
    # end after the current year, and two that read neither as a year nor as FIRST-LAST. 2 is
    # the exit code for a command line that could not be read (DETAILS.md, "When a site says no").
    with pytest.raises(SystemExit) as stopped:
        cli.main(["download", "--years", years])
    assert stopped.value.code == 2
    assert "--years" in capsys.readouterr().err


def test_a_refused_download_is_reported_without_a_traceback(monkeypatch, capsys):
    def refuse(years, *, only, force):
        raise download.DownloadError("https://example.org/x: HTTP 403 Forbidden. Stopped.")

    monkeypatch.setattr(download, "download_all", refuse)
    assert cli.main(["download"]) == 1
    assert capsys.readouterr().err == "error: https://example.org/x: HTTP 403 Forbidden. Stopped.\n"


def test_ctrl_c_ends_the_command_quietly(monkeypatch, capsys):
    def interrupted(years, *, only, force):
        raise KeyboardInterrupt

    monkeypatch.setattr(download, "download_all", interrupted)
    assert cli.main(["download"]) == 130  # the exit code of every command after Ctrl+C
    assert "interrupted" in capsys.readouterr().err


def test_ctrl_c_during_a_build_says_to_build_again(monkeypatch, capsys):
    def interrupted():
        raise KeyboardInterrupt

    monkeypatch.setattr(build, "build_all", interrupted)
    assert cli.main(["build"]) == 130
    assert "run `uv run dfwload build` again" in capsys.readouterr().err


def test_text_that_the_console_cannot_show_does_not_stop_the_command(monkeypatch):
    # A redirected stdout on Windows has a code page without most letters, and a folder
    # name in a printed path can hold any of them.
    # Code page 1252 has no L with a stroke, the first letter of the folder name below, so
    # the command prints the escape for it (a backslash, u and four digits) and goes on.
    console = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", console)
    monkeypatch.setattr(build, "build_all", lambda: print("wrote C:\\Users\\\u0141ukasz\\x"))
    assert cli.main(["build"]) == 0
    console.flush()
    assert b"C:\\Users\\\\u0141ukasz\\x" in console.buffer.getvalue()


def test_only_limits_a_download_to_one_source(project, monkeypatch):
    answers = {
        config.CENSUS_COUNTY_2010S_URL: intercensal_csv(),
        config.CENSUS_COUNTY_2020S_URL: vintage_csv(),
    }
    client = FakeClient(answers)  # knows no ERCOT or Open-Meteo address: asking would fail
    monkeypatch.setattr(download, "Client", lambda: client)
    lines: list[str] = []
    download.download_all([2021], only="census", log=lines.append)
    assert client.asked == list(answers)
    # The notices about ERCOT's and Open-Meteo's terms belong to runs that contact those sites.
    assert not any("ercot" in line.lower() or "open-meteo" in line.lower() for line in lines)
