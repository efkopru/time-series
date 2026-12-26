# Copyright (c) 2026 Esad Kopru
# SPDX-License-Identifier: MIT
"""Work out the comparison behind the quality code sources_disagree again, and say what changed.

Two reference files hold the comparison of ERCOT's settled archive (the target)
with ERCOT's operational series, which EIA publishes as EIA-930 sub-region NCEN:

    reference/archive_vs_operational_daily.csv   one row per day: paired hours, daily
                                                 ratio, usual level, deviation, verdict
    reference/load_quality_flags.csv             one sources_disagree row per window,
                                                 among the hand-set suspect and load_shed rows

config states the rule in five steps, and this module applies it in exact
arithmetic. Every hourly ratio, daily mean, median and deviation is a Fraction,
and a figure is rounded only when it is written, with 6 decimals and a tie going
to the even neighbour. Floating point is used nowhere in the rule: a median of two
written ratios often ends exactly on half a millionth, and a float rolling median
writes 68 of today's usual levels one millionth off.

`compare` reads the archive from data/raw/ercot, through the build's own reader,
and the operational series from data/raw/eia. It works both files out again and
reports how they differ from the files in reference/. It contacts no site and
changes nothing unless it is asked to write. With `from_table` it starts from the
table's own paired_hours and ratio columns instead, which is all a change to a
suspect or load_shed window needs, and reads nothing in data/raw.

A write replaces both files or neither, and keeps the pair it replaced in
data/reference_previous/. A write that is refused, fails or is interrupted before
the new files are in leaves that folder as it was too.

How it is run: `uv run dfwload compare [--from-table] [--write [--force]]`. The
command line (cli.py) calls `compare` below, which prints the report. What it
reads is fetched by `uv run dfwload download` (the archive) and `uv run dfwload
download --only eia` (EIA's files); after a write, `uv run dfwload build` puts
the new windows into the quality columns of the load and dataset files in
data/processed.

What is read, and what is written:

    reference/load_quality_flags.csv            read: the hand-set suspect and load_shed
                                                windows, and every row to keep as it is
    reference/archive_vs_operational_daily.csv  read: the current table, to compare with
    data/raw/ercot/<year>/                      read: the archive, from config.FIRST_YEAR
    data/raw/eia/<year>_<Jan_Jun|Jul_Dec>/      read: EIA's half-year files, from
                                                config.EIA_FIRST_YEAR
    data/raw/manifest.json                      read: when each raw file was posted or
                                                fetched, its size and its hash
    the two reference files                     written, with `write` only: UTF-8, LF
                                                line ends, no byte-order mark
    data/reference_previous/                    written, with `write` only: the pair
                                                that was replaced

With `from_table` nothing under data/raw is read, the manifest included.

The same inputs give the same two files, byte for byte. Nothing that goes into
them reads the clock or draws a random number, and no float arithmetic does
either: the two readers hand over each hour's MW as a float, and from there on
every figure is an exact fraction until it is written. The table's rows are in
day order and the new sources_disagree rows in date order. The manifest goes
into the report only, never into the files.

The 68 usual levels above can be counted again on the table as shipped (27 May
2019 to 31 October 2026: 2,713 usual levels, 202 of them exactly on half a
millionth). Take the usual level with a pandas rolling median, as apply_the_rule
in tests/test_data_integrity.py does, write it with 6 decimals and set it against
the table's usual column.

Background: config.py has the rule itself and why its numbers are what they are
(under "data quality"), and says at ARCHIVE_VS_OPERATIONAL_CSV which of EIA's
files the table as shipped was made from. In DETAILS.md, "The rule behind
`sources_disagree`" gives the rule and its limits, "Extending the comparison
with EIA's data" this command and how to read its report,
"reference/archive_vs_operational_daily.csv" the table and the tests that pin
its figures, and "Interrupting a command" what a write that is stopped leaves
behind. tests/test_compare.py tests this module on made-up series, and its last
tests remake the two files in reference/ from the table's own columns.
tests/test_data_integrity.py applies the rule to the table again, in pandas,
without this module (apply_the_rule), and holds the table's paired_hours and
ratio columns against EIA's files in data/raw and the load file that the build
made.
"""

from __future__ import annotations

import bisect
import contextlib
import csv
import dataclasses
import hashlib
import io
import itertools
import math
import os
import re
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import ROUND_HALF_EVEN, Decimal
from email.utils import parsedate_to_datetime
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from dfwload import build, config, download, eia

# Line 1 of the daily table. DETAILS.md describes the seven columns under
# "reference/archive_vs_operational_daily.csv". Day.line and Written.line write the fields of
# a row in this order, and read_table refuses a file whose first line is anything else.
TABLE_HEADER = "day,paired_hours,ratio,eligible,usual,deviation,flagged"
# The one quality code whose rows this module makes. config.QUALITY_FLAGGED lists it beside
# the two that are set by hand (load_shed and suspect), whose rows are read here and kept.
DISAGREE = "sources_disagree"
# The flags file must name these columns: the sources_disagree rows fill all five.
# The build asks for the first four only (build._FLAG_COLUMNS); the fifth takes
# config.DISAGREE_SOURCE.
FLAG_COLUMNS = ("start_local", "end_local", "quality", "note", "source")

# The table writes its figures in millionths, which is 6 decimals, and a value exactly
# halfway between two millionths is a tie (see round6).
_MILLION = 1_000_000
_HALF = Fraction(1, 2)
# Steps of the calendar (a `date`, always a local day) and of a clock: the naive wall clock
# in blocked_days, UTC in _end.
_ONE_DAY = timedelta(days=1)
_ONE_HOUR = timedelta(hours=1)
_TIME_FORMAT = "%Y-%m-%d %H:%M"  # the flags file's times, read as build.read_quality_flags does
# A day as the table writes it, such as 2019-05-27. _written holds a text against this before
# it gives it to date.fromisoformat, which also reads other spellings of a date (20190527,
# 2019-W22-1).
_DAY = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", re.ASCII)
# The figures of the table as it writes them: no sign on a count or a ratio, no leading
# zeros, 6 decimals.
_WHOLE_NUMBER = re.compile(r"0|[1-9][0-9]*", re.ASCII)
_RATIO = re.compile(r"(0|[1-9][0-9]*)[.][0-9]{6}", re.ASCII)
_SIGNED = re.compile(r"-?(0|[1-9][0-9]*)[.][0-9]{6}", re.ASCII)
_MOST_HOURS = 25  # of a local day: the one on which the clocks go back
_QUOTED = 80  # how many characters of a line that is not the header an error message quotes
# The folders of the raw files, as config lays them out under "raw file layout":
# data/raw/ercot/<year> and data/raw/eia/<year>_<Jan_Jun|Jul_Dec>. Group 1 is the year. Only
# _raw_files uses them, to find the files whose dates the report gives; the two readers
# (build.build_load and eia.read_operational) find their files on their own.
_YEAR_FOLDER = re.compile(r"([0-9]{4})", re.ASCII)
_HALF_YEAR_FOLDER = re.compile(r"([0-9]{4})_(Jan_Jun|Jul_Dec)", re.ASCII)
# The manifest's fetched_at_utc as download._store writes it, such as 2026-12-04T05:08:51Z.
# Group 1 is the day and group 2 the time to the minute, both UTC (see _stamp).
_FETCHED_AT = re.compile(r"([0-9]{4}-[0-9]{2}-[0-9]{2})T([0-9]{2}:[0-9]{2}):[0-9]{2}Z", re.ASCII)
_SHOWN = 5  # how many hours, runs of days, months, files or revised days the report lists at most
# tests/test_data_integrity.py pins figures of the table as shipped, and the report says
# when a write would move them. The pinned figures all follow from which days up to
# _PINNED_UNTIL are flagged: the count of those days and of their windows, the hour 2023-02-06
# 23:00 (the day is flagged or not) and the sources_disagree hours of 2012-2025 (24 for
# each flagged day, but for the days of 23 and 25). The first test counts up to
# _PINNED_UNTIL because that day is not far from its usual level, so no window runs across
# it: that is pinned too. Days after it are within 60 days of the end of the table as
# shipped, and so can still change when the comparison is taken further. (The day itself is
# 60 days, config.DISAGREE_HALF_SPAN_DAYS, before 31 October 2026, the last day of _SHIPPED.)
_PINNED_UNTIL = date(2026, 9, 1)
# The report quotes these names. tests/test_compare.py checks that each of them, and of those
# in _WHOLE_TABLE_TESTS, is the name of a test in tests/test_data_integrity.py.
_PINNED_TESTS = (
    "test_the_flagged_days_and_windows_up_to_1_september_2026 (the flagged days and windows "
    "up to 2026-09-01), test_flagged_periods_carry_their_quality_code (the hour 2023-02-06 "
    "23:00) and test_hours_per_quality_code_in_the_finished_years (the hours per quality code "
    "in 2012-2025)"
)
# The first and the last day of the table as shipped. Three tests read days of that span, so
# a table that does not cover it (only --write --force writes one) fails them until it is
# whole again: the first of the three whatever is missing, the others when a day they read is.
# The two days are EIA's first North Central value and the end of the archive file that
# ERCOT posted on 6 November 2026 (config, under "data quality"; DETAILS.md, "The archive
# arrives late" under "Things that bite"). tests/test_data_integrity.py holds the same two
# days as SHIPPED.
_SHIPPED = (date(2019, 5, 27), date(2026, 10, 31))
_WHOLE_TABLE_TESTS = (
    "test_the_daily_table_has_one_row_for_every_day_of_the_comparison, "
    "test_the_flagged_days_and_windows_up_to_1_september_2026 and "
    "test_dfwload_applies_the_same_rule_as_this_file"
)
# What to fetch so that a table need not lose days, by the input that falls short. A plain
# `download` does not fetch EIA's files, and `--only eia` fetches nothing else.
_FETCH = {
    "archive": "every year with `uv run dfwload download` (without --years)",
    "EIA": "EIA's files with `uv run dfwload download --only eia`",
}
# Both keys of _FETCH: for an end at which both inputs stop, or which is a gap (see _end).
_BOTH_INPUTS = tuple(_FETCH)


class CompareError(ValueError):
    """The comparison cannot be worked out or written as things stand.

    The command line prints its message after "error: " and ends with exit code 1
    (cli.main), as it does for the errors of the readers that this module calls.
    """


@dataclass(frozen=True)
class Day:
    """One row of the daily table: its texts as written, and the exact values behind them."""

    day: date  # a local (Central time) calendar day
    paired_hours: int  # step 1: the hours of the day in which both series give a value above 0
    ratio_text: str  # "" for a day with too few paired hours
    eligible: bool  # step 2: the day has a ratio and no hour in a suspect or load_shed window
    usual: Fraction | None  # step 3, not rounded; None for a day without a usual level
    usual_text: str  # `usual` with 6 decimals, "" for None
    deviation: Fraction | None  # step 4: the written ratio over the unrounded `usual`, minus 1
    deviation_text: str  # `deviation` with 6 decimals, "" for None
    flagged: bool  # step 5: the day is in a sources_disagree window

    def line(self) -> str:
        """The row as the table writes it, without its line end."""
        return (
            f"{self.day.isoformat()},{self.paired_hours},{self.ratio_text},{int(self.eligible)},"
            f"{self.usual_text},{self.deviation_text},{int(self.flagged)}"
        )


@dataclass(frozen=True)
class Pairing:
    """Step 1 of the rule: the hours both series have, counted and averaged by local day."""

    days: list[date]  # every calendar day from the first paired one to the last
    paired: dict[date, int]  # paired hours of each day, 0 for a day without any
    ratio_text: dict[date, str]  # the daily ratio as written, "" below the minimum of hours
    # Hours left out because a series gives 0 or less: (UTC start, archive, operational).
    set_aside: list[tuple[pd.Timestamp, float, float]]


@dataclass(frozen=True)
class Written:
    """One row of the daily table as it stands in reference/, read but not recomputed."""

    day: date
    paired_hours: int
    # The other five stay the text of the file, so that a row can be held against what the
    # rule writes character for character.
    ratio: str
    eligible: str
    usual: str
    deviation: str
    flagged: str

    def line(self) -> str:
        """The row as the file holds it, without its line end (read_table lets no other by)."""
        return (
            f"{self.day.isoformat()},{self.paired_hours},{self.ratio},{self.eligible},"
            f"{self.usual},{self.deviation},{self.flagged}"
        )


@dataclass(frozen=True)
class Outcome:
    """What `compare` found, and whether it wrote: for the command line and for tests."""

    # Whether the new files hold what the current ones hold. Line ends, a byte-order mark,
    # quoting and blank lines do not count (see compare).
    up_to_date: bool
    written: bool = False
    # What differs, sorted by cause (see _differences). Days are local calendar days in date
    # order; a window is (its first day, its last day), both of them inside it.
    new_days: tuple[date, ...] = ()
    removed_days: tuple[date, ...] = ()
    revised_days: tuple[date, ...] = ()
    eligibility_changed: tuple[date, ...] = ()
    knock_on: tuple[date, ...] = ()
    windows_added: tuple[tuple[date, date], ...] = ()
    windows_removed: tuple[tuple[date, date], ...] = ()
    windows_rewritten: tuple[tuple[date, date], ...] = ()
    # Whether writing the new files would move a figure that tests pin (see _PINNED_UNTIL).
    pinned_moved: bool = False


class _End(NamedTuple):
    """Why the comparison goes no further at one of its ends."""

    reason: str  # "the archive ends", "EIA's values start", ...
    short: tuple[str, ...]  # the inputs that would have to go further: keys of _FETCH


# --- the rule ----------------------------------------------------------------------------


def round6(value: Fraction) -> str:
    """`value` written with 6 decimals: correctly rounded, a tie going to the even neighbour.

    Exact for any fraction, however large its denominator. A value that rounds to zero
    is written "0.000000", never "-0.000000".
    """
    scaled = value * _MILLION
    whole = scaled.numerator // scaled.denominator  # rounded down
    rest = scaled - whole
    if rest > _HALF or (rest == _HALF and whole % 2):
        whole += 1
    # The sign is that of the rounded figure, not of `value`: a small negative value that
    # rounds to zero has none, which is why "-0.000000" cannot come out of here.
    sign = "-" if whole < 0 else ""
    whole = abs(whole)
    return f"{sign}{whole // _MILLION}.{whole % _MILLION:06d}"


def pair_hours(archive: pd.Series, operational: pd.Series) -> Pairing:
    """Step 1: pair the two series hour by hour and take each local day's mean ratio, exactly.

    Both are MW by the UTC start of the hour. An hour is paired when both series give
    a number above 0 for it. A number of 0 or less is a fault (the load of this zone is
    never that low), so such an hour is left out and listed in `set_aside`; an hour
    that one series leaves empty is simply not paired. The hour's ratio is operational
    / archive as an exact fraction of the two floats (a float is an exact binary
    fraction, so nothing is rounded here), and the hour belongs to the local day on
    which it starts. The calendar runs from the first day with a paired hour to the
    last, every day in between included.
    """
    hours = archive.index.intersection(operational.index).sort_values()
    arch = archive.reindex(hours).to_numpy(dtype="float64")
    oper = operational.reindex(hours).to_numpy(dtype="float64")
    both = ~np.isnan(arch) & ~np.isnan(oper)
    paired_hour = both & (arch > 0) & (oper > 0)
    set_aside_hour = both & ~paired_hour
    local_days = hours.tz_convert(config.LOCAL_TZ).date
    # The sums are exact fractions, so the order in which the hours are added cannot change
    # a daily ratio.
    sums: dict[date, Fraction] = {}
    counts: Counter[date] = Counter()
    for day, archive_mw, operational_mw in zip(
        local_days[paired_hour].tolist(),
        arch[paired_hour].tolist(),
        oper[paired_hour].tolist(),
        strict=True,
    ):
        sums[day] = sums.get(day, 0) + Fraction(operational_mw) / Fraction(archive_mw)
        counts[day] += 1
    if not counts:
        raise CompareError(
            "the archive and EIA's values have no hour in common in which both give a number "
            "above 0, so there is nothing to compare; check what data/raw/ercot and "
            "data/raw/eia hold"
        )
    first, last = min(counts), max(counts)
    days = [first + _ONE_DAY * offset for offset in range((last - first).days + 1)]
    least = config.DISAGREE_MIN_PAIRED_HOURS
    return Pairing(
        days=days,
        paired={day: counts[day] for day in days},
        ratio_text={
            day: round6(sums[day] / counts[day]) if counts[day] >= least else "" for day in days
        },
        set_aside=list(
            zip(
                hours[set_aside_hour],
                arch[set_aside_hour].tolist(),
                oper[set_aside_hour].tolist(),
                strict=True,
            )
        ),
    )


def blocked_days(windows: pd.DataFrame) -> set[date]:
    """Step 2: the days with an hour inside a suspect or load_shed window, off the wall clock.

    `windows` is the flags file as build.read_quality_flags reads it. Its times are
    walked one hour at a time on the naive wall clock, from start_local up to but not
    including end_local, and the date of every hour met is blocked. So a window on the
    hour that the clock skips in spring still blocks its day, and a window that ends at
    00:00 does not block the day on which it ends.
    """
    hand_set = [code for code in config.QUALITY_FLAGGED if code != DISAGREE]
    blocked: set[date] = set()
    for window in windows[windows["quality"].isin(hand_set)].itertuples():
        hour, end = window.start_local.to_pydatetime(), window.end_local.to_pydatetime()
        while hour < end:
            blocked.add(hour.date())
            hour += _ONE_HOUR
    return blocked


def rule_rows(
    days: Sequence[date],
    paired: Mapping[date, int],
    ratio_text: Mapping[date, str],
    blocked: Collection[date],
) -> list[Day]:
    """Steps 2 to 5 on daily ratios as written: one row of the table for each of `days`.

    `days` must be consecutive calendar days. A day without an entry in `ratio_text`,
    or with "", has no ratio. Each step as config states it:

    - eligible: the day has a ratio and is not blocked. The step of December 2025 plays
      no part here, so a ratio on 3 or 4 December 2025 is eligible.
    - usual level: for every day on a side of the step, whatever its own ratio, the
      median of the written ratios of the eligible days on the same side within
      DISAGREE_HALF_SPAN_DAYS of it, if there are at least DISAGREE_MIN_USABLE_DAYS.
      The median of an even number of them is the mean of the middle two.
    - deviation: for a day with a ratio and a usual level, the written ratio over the
      unrounded usual level, minus 1. A day without a usual level has none.
    - far: eligible, with a deviation of at least DISAGREE_EXTEND_AT either way. A day
      without a deviation is never far, so it ends a run.
    - flagged: a maximal run of far days that holds a day at DISAGREE_START_AT or more.
    """
    if any(later - earlier != _ONE_DAY for earlier, later in zip(days, days[1:], strict=False)):
        raise ValueError("rule_rows needs consecutive calendar days")
    half_span = _ONE_DAY * config.DISAGREE_HALF_SPAN_DAYS
    least = config.DISAGREE_MIN_USABLE_DAYS
    ratio = {day: Fraction(ratio_text[day]) for day in days if ratio_text.get(day)}
    eligible = {day for day in ratio if day not in blocked}
    # The medians are taken on whole numbers: every ratio over one common denominator.
    scale = math.lcm(*(value.denominator for value in ratio.values()))
    pools: dict[str, tuple[list[date], list[int]]] = {}
    for side in ("before", "after"):
        members = sorted(day for day in eligible if _side(day) == side)
        scaled = [ratio[day].numerator * (scale // ratio[day].denominator) for day in members]
        pools[side] = (members, scaled)
    usual: dict[date, Fraction] = {}
    for day in days:
        side = _side(day)
        if side is None:
            continue
        members, scaled = pools[side]
        # Both ends are in the span: the day DISAGREE_HALF_SPAN_DAYS before this one and
        # the day as many after it. With 60 that makes the 121 calendar days of step 3.
        low = bisect.bisect_left(members, day - half_span)
        high = bisect.bisect_right(members, day + half_span)
        if high - low >= least:
            usual[day] = _median(scaled[low:high], scale)
    deviation = {day: ratio[day] / usual[day] - 1 for day in ratio if day in usual}
    far = {
        day
        for day in eligible
        if day in deviation and abs(deviation[day]) >= config.DISAGREE_EXTEND_AT
    }
    flagged: set[date] = set()
    run: list[date] = []
    # None stands for the day after the last one: it ends a run that reaches the last day.
    for day in [*days, None]:
        if day is not None and day in far:
            run.append(day)
            continue
        if run and max(abs(deviation[member]) for member in run) >= config.DISAGREE_START_AT:
            flagged.update(run)
        run = []
    return [
        Day(
            day=day,
            paired_hours=paired.get(day, 0),
            ratio_text=ratio_text.get(day) or "",
            eligible=day in eligible,
            usual=usual.get(day),
            usual_text=round6(usual[day]) if day in usual else "",
            deviation=deviation.get(day),
            deviation_text=round6(deviation[day]) if day in deviation else "",
            flagged=day in flagged,
        )
        for day in days
    ]


def table_text(rows: Sequence[Day]) -> str:
    """The daily table as reference/ holds it: a header, one line per day, LF line ends."""
    return "".join(f"{line}\n" for line in [TABLE_HEADER, *(row.line() for row in rows)])


def flagged_runs(rows: Sequence[Day]) -> list[list[Day]]:
    """The runs of flagged days, each one window of sources_disagree."""
    runs: list[list[Day]] = []
    current: list[Day] = []
    for row in rows:
        if row.flagged:
            current.append(row)
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    return runs


def note(run: Sequence[Day]) -> str:
    """The note of one window, from the ratios, usual levels and deviations as written.

    Each range quotes the lowest and the highest of the written figures, each taken to
    3 decimals with a tie going to the even neighbour (0.998500 gives 0.998), or one
    figure when both round alike. Days below and above the usual level are counted by
    the sign of their written deviation.
    """
    below = sum(Decimal(row.deviation_text) < 0 for row in run)
    above = sum(Decimal(row.deviation_text) > 0 for row in run)
    ratios = _figures([row.ratio_text for row in run])
    if len(run) == 1:
        opening = (
            "On this one day ERCOT's operational series (EIA-930 sub-region NCEN) divided "
            f"by the archive has a daily mean of {ratios}"
        )
    else:
        opening = (
            f"On these {len(run)} days ERCOT's operational series (EIA-930 sub-region NCEN) "
            f"divided by the archive has daily means of {ratios}"
        )
    sides = ""
    if below and above and len(run) == 2:
        sides = "; it is below that level on one day and above it on the other"
    elif below and above:
        sides = f"; it is below that level on {below} of the days and above it on {above}"
    return (
        f"{opening}, against a usual level of {_figures([row.usual_text for row in run])} at "
        f"the time{sides}. It is not known which series is right."
    )


def disagree_rows(rows: Sequence[Day]) -> list[dict[str, str]]:
    """One sources_disagree row per run of flagged days, by column name, in date order.

    A window covers whole days (step 5 of the rule). Its start_local is 00:00 on its first
    day, and its end_local, the first hour after the window, is 00:00 on the day after its
    last. Both are local wall-clock times, written as the flags file writes its times.
    """
    return [
        {
            "start_local": f"{run[0].day.isoformat()} 00:00",
            "end_local": f"{(run[-1].day + _ONE_DAY).isoformat()} 00:00",
            "quality": DISAGREE,
            "note": note(run),
            "source": config.DISAGREE_SOURCE,
        }
        for run in flagged_runs(rows)
    ]


# --- the two files -----------------------------------------------------------------------


def read_flags(path: Path) -> list[list[str]]:
    """The records of the flags file, header first, with the blank lines left out.

    The file is read as the build reads it (UTF-8 with or without a byte-order mark,
    either line end), so a copy saved by a spreadsheet program gives the same records.
    """
    records: list[list[str]] = []
    try:
        with path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.reader(file, strict=True)
            for record in reader:
                if not record or (len(record) == 1 and record[0] and not record[0].strip(" \t")):
                    continue  # a blank line, skipped as build._records skips it
                records.append(record)
    except csv.Error as exc:
        raise CompareError(f"{path.name}: line {reader.line_num}: {exc}") from exc
    except OSError as exc:
        raise CompareError(build._cannot_be_read(path.name, exc)) from exc
    except UnicodeError as exc:
        raise CompareError(f"{path.name}: cannot be read ({exc})") from exc
    if not records:
        raise CompareError(f"{path.name}: the file is empty; it needs at least its header")
    missing = [column for column in FLAG_COLUMNS if column not in records[0]]
    if missing:
        raise CompareError(
            f"{path.name}: columns {missing} are missing; the sources_disagree rows fill "
            f"{', '.join(FLAG_COLUMNS)}"
        )
    return records


def merge_flags(records: list[list[str]], disagree: list[dict[str, str]]) -> list[list[str]]:
    """The flags file's records with its sources_disagree rows replaced by `disagree`.

    Every other row is kept exactly, field for field, and in its place in the file:
    the build applies the rows in file order, so their order is the person's choice,
    and a row out of date order is never refused. Each new row (in date order) goes
    before the first of those rows that starts later than it does, or at the end. A
    column that the new rows do not fill is left empty in them.
    """
    header, rows = records[0], records[1:]
    # A name that the header holds twice stands for the first column of that name.
    position: dict[str, int] = {}
    for index, name in enumerate(header):
        position.setdefault(name, index)

    def field(row: list[str], name: str) -> str:
        """The field of `row` in the column `name`; "" for a row that stops short of it."""
        index = position[name]
        return row[index] if index < len(row) else ""

    new = [[values.get(name, "") for name in header] for values in disagree]
    new_starts = [_wall_time(values["start_local"]) for values in disagree]
    merged = [header]
    waiting = 0
    for row in rows:
        if field(row, "quality") == DISAGREE:
            continue
        starts = _wall_time(field(row, "start_local"))
        while waiting < len(new) and starts is not None and starts > new_starts[waiting]:
            merged.append(new[waiting])
            waiting += 1
        merged.append(row)
    merged.extend(new[waiting:])
    return merged


def flags_text(records: list[list[str]]) -> str:
    """The flags file as written: minimal quoting, LF line ends (no byte-order mark)."""
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator="\n").writerows(records)
    return buffer.getvalue()


def read_table(path: Path) -> tuple[str, list[Written]]:
    """The daily table as it stands, checked: its text and its rows.

    The text comes back as `table_text` writes it: CRLF line ends made LF, a byte-order
    mark and empty lines at the end dropped, and one line end after the last line. That
    is how it is compared, so a copy that a spreadsheet program or an editor saved in
    its own style still counts as the same table.

    The rows must be every day once, in order, and every field must read as the table
    writes it: paired_hours a whole number, a ratio of 6 decimals exactly when there
    are enough paired hours, eligible and flagged 0 or 1, usual and deviation empty or
    a figure of 6 decimals. Whether the last four hold what the rule gives is not
    checked here: `compare` works them out again and reports any difference.
    """
    name = path.name
    try:
        text = path.read_bytes().decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CompareError(f"{name}: not UTF-8 text ({exc})") from exc
    except OSError as exc:
        raise CompareError(build._cannot_be_read(name, exc)) from exc
    lines = text.removeprefix("\ufeff").replace("\r\n", "\n").split("\n")
    while lines and lines[-1] == "":
        lines.pop()  # what follows the last line end, and any empty line before that
    if not lines or lines[0] != TABLE_HEADER:
        raise CompareError(f"{name}: line 1: {_not_the_header(lines[0] if lines else '')}")
    rows: list[Written] = []
    for number, line in enumerate(lines[1:], start=2):
        where = f"{name}: line {number}"
        if not line:
            raise CompareError(
                f"{where} is empty; the table has one line for every day and none between "
                "them, so delete that line"
            )
        fields = line.split(",")
        if len(fields) != 7:
            raise CompareError(f"{where}: expected 7 fields, found {len(fields)}")
        row = _written(fields, where)
        if rows and row.day != rows[-1].day + _ONE_DAY:
            raise CompareError(
                f"{where}: {row.day} does not follow {rows[-1].day}; the table has every day "
                "of the comparison, each once and in order"
            )
        rows.append(row)
    if not rows:
        raise CompareError(f"{name}: the table has no days")
    return "".join(f"{line}\n" for line in lines), rows


def _not_the_header(found: str) -> str:
    """What to say of a first line that is not the header, quoting only its start."""
    shown = found if len(found) <= _QUOTED else f"{found[:_QUOTED]}..."
    message = f"the header must be {TABLE_HEADER!r}, not {shown!r}"
    if "\r" in found.rstrip("\r"):
        # No line end was found where the first line should stop: the whole file is one
        # line, which is why only its start is quoted.
        message += "; the file has CR-only line ends, so save it with LF or CRLF line ends"
    return message


def _written(fields: list[str], where: str) -> Written:
    """One line of the table, each of its 7 fields checked against how the table writes it."""
    # The examples in the messages are figures of the table as shipped: 2019-05-27 is its
    # first day and 0.995285 the ratio of that day, and 0.997256 is one of its usual levels
    # (that of 4 July 2026, for one). The deviation -0.012345 is made up.
    day_text, paired_text, ratio, eligible, usual, deviation, flagged = fields
    if not _DAY.fullmatch(day_text):
        raise CompareError(f"{where}: {day_text!r} is not a day such as 2019-05-27")
    try:
        day = date.fromisoformat(day_text)
    except ValueError as exc:
        raise CompareError(f"{where}: {day_text!r} is not a day of the calendar") from exc
    if not _WHOLE_NUMBER.fullmatch(paired_text):
        raise CompareError(
            f"{where}: paired_hours {paired_text!r} is not a whole number as the table writes "
            "it, such as 0 or 24"
        )
    # The length is looked at first: int() refuses a number of several thousand digits.
    if len(paired_text) > 2 or int(paired_text) > _MOST_HOURS:
        raise CompareError(
            f"{where}: paired_hours is {paired_text}, but a day has {_MOST_HOURS} hours at most"
        )
    paired = int(paired_text)
    if ratio and not _RATIO.fullmatch(ratio):
        raise CompareError(
            f"{where}: ratio {ratio!r} is neither empty nor a number as the table writes it, "
            "with 6 decimals, such as 0.995285"
        )
    if ratio == "0.000000":
        raise CompareError(f"{where}: a ratio of 0 is not a ratio of two loads")
    least = config.DISAGREE_MIN_PAIRED_HOURS
    if bool(ratio) != (paired >= least):
        raise CompareError(
            f"{where}: a day with {paired} paired hours {'has' if ratio else 'lacks'} a "
            f"ratio, but a day has one exactly when it has {least} paired hours or more"
        )
    for column, value in (("eligible", eligible), ("flagged", flagged)):
        if value not in ("0", "1"):
            raise CompareError(f"{where}: {column} {value!r} is neither 0 nor 1")
    if flagged == "1" and eligible == "0":
        raise CompareError(
            f"{where}: flagged is 1 and eligible is 0, but the rule flags no day that it does "
            "not use"
        )
    for column, value, example in (
        ("usual", usual, "0.997256"),
        ("deviation", deviation, "-0.012345"),
    ):
        # A zero is written without a sign, so "-0.000000" is not a figure of the table.
        if value and (not _SIGNED.fullmatch(value) or value == "-0.000000"):
            raise CompareError(
                f"{where}: {column} {value!r} is neither empty nor a number as the table "
                f"writes it, with 6 decimals, such as {example}"
            )
    return Written(day, paired, ratio, eligible, usual, deviation, flagged)


# --- compare -----------------------------------------------------------------------------


def compare(
    *,
    from_table: bool = False,
    write: bool = False,
    force: bool = False,
    log: Callable[[str], None] = print,
) -> Outcome:
    """Work out the daily table and the sources_disagree rows again, and report the change.

    By default the inputs are the archive, read from data/raw/ercot by the build's own
    reader, and EIA's operational series from data/raw/eia; with `from_table`, the
    paired_hours and ratio columns of the current table (nothing in data/raw is read).
    Either way the suspect and load_shed windows come from the flags file. The report
    says where the inputs come from, where the comparison ends, and how the new files
    differ from those in reference/, sorted by cause: new days, data that EIA or ERCOT
    revised, days that another window makes usable or not, and the knock-on of those on
    the usual level of the days around them. It also says when a write would move a
    figure that tests/test_data_integrity.py pins (see _PINNED_UNTIL).

    Nothing is written unless `write` is set, and then only if something changed. A
    write that would drop days from the table (the inputs on disk end earlier, or start
    later, than those behind it) is refused unless `force` is set too, and the report
    of a run without `write` says so, with what to fetch. A write that gets its new
    files in but leaves something to put right by hand (a kept file that could not be
    replaced, a .old file that could not be deleted) is reported like any other, and
    then ends with a CompareError that says what to do.

    `log` is given the report one line at a time (print by default; the tests collect
    the lines), and the Outcome that comes back says the same in fields. The readers
    raise errors of their own for an input they cannot use (build.BuildError,
    ercot.ArchiveError, eia.EIAError); the command line prints those as it prints a
    CompareError (cli._EXPECTED_ERRORS).
    """
    table_path, flags_path = config.ARCHIVE_VS_OPERATIONAL_CSV, config.QUALITY_FLAGS_CSV
    command = "uv run dfwload compare" + (" --from-table" if from_table else "")
    if table_path.is_file():
        current_text, current = read_table(table_path)
    elif from_table:
        raise CompareError(
            f"reference/{table_path.name} does not exist, so there is no table to start from; "
            "`uv run dfwload compare --write` makes it from data/raw"
        )
    else:
        current_text, current = None, []
    # The flags file is read twice: by the build's reader, which checks the windows and gives
    # their times (step 2 needs them), and record by record, so that every row that is kept
    # can be written back field for field.
    windows = build.read_quality_flags(flags_path)
    records = read_flags(flags_path)

    vintage: list[str] = []
    changed_on_disk = False
    # With from_table the days are the table's own, so neither end of it is ever cut short.
    ends = (_End("the table ends", ()), _End("the table starts", ()))
    if from_table:
        days = [row.day for row in current]
        paired = {row.day: row.paired_hours for row in current}
        ratio_text = {row.day: row.ratio for row in current}
        log(
            f"inputs: the paired_hours and ratio columns of reference/{table_path.name} and "
            f"the suspect and load_shed windows of reference/{flags_path.name}; nothing in "
            "data/raw is read"
        )
        log(
            f"the comparison runs from {days[0]} to {days[-1]} ({_count(len(days), 'day')}), "
            "as in the current table"
        )
    else:
        # Both series are MW by the UTC start of the hour, though ERCOT and EIA both label
        # an hour by its end (see ercot.py and eia.py). The archive is read exactly as the
        # build reads it, with the same checks; the build's own lines about it are left out
        # of this report.
        operational = eia.read_operational()
        load = build.build_load(log=lambda line: None)
        archive = pd.Series(
            load[config.TARGET_ZONE].to_numpy(dtype="float64"),
            index=pd.DatetimeIndex(load["ts_utc"]),
        )
        pairing = pair_hours(archive, operational)
        days, paired, ratio_text = pairing.days, pairing.paired, pairing.ratio_text
        vintage, changed_on_disk = _vintage(archive, operational)
        for line in vintage:
            log(line)
        ends = _ends(archive, operational)
        log(
            f"the comparison runs from {days[0]} to {days[-1]} ({_count(len(days), 'day')}); "
            f"it ends where {ends[0].reason}"
        )
        if pairing.set_aside:
            # The archive's values for the zone, read as floats, have up to 13 decimals, of
            # which one is enough to know the hour by; EIA gives whole MW.
            listed = "; ".join(
                f"{_local(start)} (archive {archive_mw:,.1f} MW, "
                f"operational {operational_mw:,.0f} MW)"
                for start, archive_mw, operational_mw in pairing.set_aside[:_SHOWN]
            )
            more = "; ..." if len(pairing.set_aside) > _SHOWN else ""
            log(
                f"set aside: {_count(len(pairing.set_aside), 'hour')} in which a series gives "
                f"0 MW or less, left out of the pairing (step 1 of the rule in config), "
                f"Central time: {listed}{more}"
            )

    rows = rule_rows(days, paired, ratio_text, blocked_days(windows))
    new_text = table_text(rows)
    new_records = merge_flags(records, disagree_rows(rows))
    new_texts = {table_path: new_text, flags_path: flags_text(new_records)}
    _warn_of_a_partial_last_day(rows[-1], current, log)

    # The table is compared as text, which read_table has put into the style of table_text,
    # and the flags file record by record. So line ends, a byte-order mark, quoting and
    # blank lines are no change; the lines further down say when a file differs only in those.
    outcome = dataclasses.replace(
        _differences(current, rows, records, new_records),
        up_to_date=new_text == current_text and new_records == records,
    )
    for line in _report(
        outcome,
        current,
        rows,
        records,
        new_records,
        command=command,
        changed_on_disk=changed_on_disk,
    ):
        log(line)
    if outcome.up_to_date:
        restyled = [
            f"reference/{path.name}"
            for path, text in new_texts.items()
            if path.read_bytes() != text.encode("utf-8")
        ]
        if restyled:
            log(
                f"{' and '.join(restyled)} differ{'s' if len(restyled) == 1 else ''} from what "
                "--write writes only in line ends, a byte-order mark, quoting or blank lines; "
                "that alone is not a change, and --write rewrites such a file only together "
                "with a real change"
            )
        log("nothing to change; nothing was written" if write else "up to date")
        return outcome
    summary = _summary(outcome)
    forced = f"`{command} --write --force` writes the shorter table anyway"
    if outcome.removed_days and not (write and force):
        # A write would be refused, so the last line does not promise one: it says what to
        # fetch, in the same words whether or not the write was asked for.
        happens, fetch = _shorter_table(outcome, rows, ends)
        if not write:
            log(
                f"{summary}: `{command} --write` refuses to drop days of the current table. "
                f"{fetch}; {forced}"
            )
            return outcome
        removed = outcome.removed_days
        raise CompareError(
            f"the new table would lack {_count(len(removed), 'day')} of the current one "
            f"({_days_text(removed)}): it would {happens}. {fetch}. Nothing was written; {forced}."
        )
    if not write:
        log(f"{summary}: `{command} --write` replaces both files")
        return outcome
    previous, by_hand = _write(
        new_texts, command=f"{command} --write" + (" --force" if force else ""), log=log
    )
    wrote = f"wrote reference/{table_path.name} and reference/{flags_path.name} ({summary})"
    log("; ".join(part for part in (wrote, previous) if part))
    if outcome.removed_days and (rows[0].day > _SHIPPED[0] or rows[-1].day < _SHIPPED[1]):
        # Only a forced write gets here with days removed. The tests then fail for want of
        # days, not because a figure moved, and new values are not what they need.
        log(
            f"tests/test_data_integrity.py pins the table as shipped ({_SHIPPED[0]} to "
            f"{_SHIPPED[1]}) and fails on this shorter one until the missing data is fetched "
            f"and `uv run dfwload compare --write` is run again: see {_WHOLE_TABLE_TESTS}"
        )
    elif outcome.removed_days:
        # The shorter table still has every day that the tests read, so a test that fails on
        # it does so because a figure moved. The report left that out, since the days could
        # still be fetched (see _report); now that the table is written, it is said here.
        moves = _pinned_moves(current, rows)
        if moves:
            log(_pinned_paragraph(moves, after="`uv run dfwload build`"))
    log("next: `uv run dfwload build`")
    # Where the inputs come from, a second time, now below the write that they went into.
    # The two files do not say which raw files they were made from, and the manifest says it
    # only until a later download fetches a file again and rewrites its entry.
    for line in vintage:
        log(line)
    if by_hand:
        # The new files are in, and the lines above say so. What is left for a person to do
        # still ends the command with an error, as it does the build.
        raise CompareError(by_hand)
    return dataclasses.replace(outcome, written=True)


# --- helpers -----------------------------------------------------------------------------


def _side(day: date) -> str | None:
    """Which side of the step of December 2025 a day is on; 3 and 4 December are on none."""
    if day <= config.DISAGREE_LAST_DAY_BEFORE_STEP:
        return "before"
    if day >= config.DISAGREE_FIRST_DAY_AFTER_STEP:
        return "after"
    return None


def _median(scaled: list[int], scale: int) -> Fraction:
    """The exact median of whole numbers that stand for fractions over `scale`."""
    ordered = sorted(scaled)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return Fraction(ordered[middle], scale)
    return Fraction(ordered[middle - 1] + ordered[middle], 2 * scale)


def _figures(texts: list[str]) -> str:
    """The lowest and highest of 6-decimal texts to 3 decimals: "a to b", or one figure."""
    low, high = (
        str(Decimal(text).quantize(Decimal("0.001"), rounding=ROUND_HALF_EVEN))
        for text in (min(texts, key=Decimal), max(texts, key=Decimal))
    )
    return low if low == high else f"{low} to {high}"


def _wall_time(text: str) -> pd.Timestamp | None:
    """A time of the flags file, read as build.read_quality_flags reads it; None if it fails."""
    time = pd.to_datetime(text, format=_TIME_FORMAT, errors="coerce")
    return None if pd.isna(time) else time


def _count(number: int, noun: str) -> str:
    """A count with its noun, such as "1 day" or "2,715 days"."""
    return f"{number:,} {noun}{'' if number == 1 else 's'}"


def _span(first: date, last: date) -> str:
    """One day, or "<first> to <last>", each as YYYY-MM-DD; both days are inside the span."""
    return f"{first}" if first == last else f"{first} to {last}"


def _days_text(days: Sequence[date]) -> str:
    """Days as runs, such as "2026-01-07 to 2026-01-09, 2026-02-01"; the first few only."""
    runs: list[list[date]] = []
    for day in sorted(days):
        if runs and day - runs[-1][-1] == _ONE_DAY:
            runs[-1].append(day)
        else:
            runs.append([day])
    texts = [_span(run[0], run[-1]) for run in runs]
    more = f" and {len(texts) - _SHOWN:,} more" if len(texts) > _SHOWN else ""
    return ", ".join(texts[:_SHOWN]) + more


def _hours_in_day(day: date) -> int:
    """23, 24 or 25: how many hours the local calendar day has."""
    start, end = (
        pd.Timestamp(year=moment.year, month=moment.month, day=moment.day, tz=config.LOCAL_TZ)
        for moment in (day, day + _ONE_DAY)
    )
    return int((end - start) / pd.Timedelta(hours=1))


def _values(series: pd.Series) -> pd.DatetimeIndex:
    """The hours in which a series gives a value: a number above 0 (step 1 of the rule)."""
    return series.index[series.to_numpy(dtype="float64") > 0]


def _local(moment: pd.Timestamp) -> str:
    """An instant on the Central wall clock, such as 2026-10-31 23:00; the zone is not written.

    The lines of the report that use it say "Central" themselves. On the day the clocks
    go back, the two hours that start at 01:00 read alike.
    """
    return f"{moment.tz_convert(config.LOCAL_TZ):%Y-%m-%d %H:%M}"


def _ends(archive: pd.Series, operational: pd.Series) -> tuple[_End, _End]:
    """Why the comparison ends where it does, and why it starts where it does.

    Both are read off the last and the first hour in which both series give a value,
    since that is where the comparison stops. The input with no value beyond that hour
    is the one that ends (or starts) it. If both have values beyond it, they are never
    in the same hour: the comparison stops at a gap, the hours that one of them leaves
    empty until the other has run out. Where the two series end as such does not decide
    it: EIA's values can go on for a month after the archive and still be the ones
    missing where the comparison stops.
    """
    archive_hours, operational_hours = _values(archive), _values(operational)
    paired = archive_hours.intersection(operational_hours)
    if paired.empty:  # pair_hours refuses such series before this is asked
        return _End("both series end", _BOTH_INPUTS), _End("both series start", _BOTH_INPUTS)
    last, first = paired.max(), paired.min()
    return (
        _end(
            "end",
            last,
            archive_hours[archive_hours > last].min(),
            operational_hours[operational_hours > last].min(),
        ),
        _end(
            "start",
            first,
            archive_hours[archive_hours < first].max(),
            operational_hours[operational_hours < first].max(),
        ),
    )


def _end(
    verb: str, edge: pd.Timestamp, archive_next: pd.Timestamp, operational_next: pd.Timestamp
) -> _End:
    """One end of the comparison; `verb` is "end" or "start".

    `edge` is the paired hour at which the comparison stops there. The other two are
    the nearest hour beyond it in which each series gives a value, NaT for none.
    """
    if pd.isna(archive_next) and pd.isna(operational_next):
        return _End(f"both series {verb}", _BOTH_INPUTS)
    if pd.isna(archive_next):
        return _End(f"the archive {verb}s", ("archive",))
    if pd.isna(operational_next):
        return _End(f"EIA's values {verb}", ("EIA",))
    # Both have values beyond the edge, though never in the same hour, or that hour would
    # be paired. The one that stays away for longer is named, with the hours it leaves empty.
    if abs(archive_next - edge) > abs(operational_next - edge):
        series, back = "the archive is", archive_next
    else:
        series, back = "EIA's values are", operational_next
    step = _ONE_HOUR if back > edge else -_ONE_HOUR
    gap = sorted([edge + step, back - step])
    when = (
        f"at {_local(gap[0])}" if gap[0] == gap[1] else f"from {_local(gap[0])} to {_local(gap[1])}"
    )
    return _End(f"{series} empty {when} Central", _BOTH_INPUTS)


def _vintage(archive: pd.Series, operational: pd.Series) -> tuple[list[str], bool | None]:
    """Where the two inputs come from, in lines for the report, and whether a file changed.

    Each line gives the span of an input's values and when its files were made: the
    Last-Modified date ERCOT gave each yearly file, and when each of EIA's files was
    fetched (EIA rewrites them every day). The dates come from data/raw/manifest.json.
    It also records the size and the SHA-256 of each file as it was fetched, so a file
    that was edited, cut short or swapped since then is named: the second value says
    whether there is one, as a difference such a file makes is not EIA's or ERCOT's doing.
    It is None when that is not known: the manifest cannot be read, or does not list
    every file. A manifest that cannot be read is said once, on a line of its own.
    """
    trouble = ""
    try:
        manifest = download.read_manifest()
    except (download.DownloadError, OSError) as exc:
        # Without the downloader's advice, which is for a command that stops: to delete a
        # damaged manifest and fetch everything again, or to close the program that holds
        # the manifest open and run the command again. This command needs the manifest for
        # the dates only, fetches nothing and goes on without them.
        cause = exc if isinstance(exc, OSError) else exc.__cause__
        if isinstance(cause, OSError):
            # The system would not let the file be read (see download._read).
            reason = (
                f"{config.MANIFEST_JSON}: {cause.strerror or cause}; another program may have "
                "it open"
            )
        else:
            reason = str(exc).removesuffix(f"; {download._START_AFRESH}")
        manifest = None
        trouble = (
            f"the manifest cannot be read ({reason}), so the dates of the files are not known, "
            "nor whether a file has changed since it was fetched"
        )
    ercot_files = _raw_files(config.RAW_ERCOT_DIR, _YEAR_FOLDER, config.FIRST_YEAR)
    eia_files = _raw_files(config.RAW_EIA_DIR, _HALF_YEAR_FOLDER, config.EIA_FIRST_YEAR)
    ercot_dates, ercot_changed = _dates(
        ercot_files, manifest, "last_modified", "ERCOT's files last modified", ""
    )
    eia_dates, eia_changed = _dates(eia_files, manifest, "fetched_at_utc", "fetched", " UTC")
    lines = [
        _vintage_line("archive: data/raw/ercot", _values(archive), ercot_dates),
        _vintage_line("operational: data/raw/eia", _values(operational), eia_dates),
    ]
    if ercot_changed or eia_changed:
        changed = True
    elif ercot_changed is None or eia_changed is None:
        changed = None
    else:
        changed = False
    return [*lines, *([trouble] if trouble else [])], changed


def _vintage_line(label: str, values: pd.DatetimeIndex, dates: str) -> str:
    """One line on an input: its label, its first and last hour with a value, and `dates`.

    `values` are the hours in which the input gives a value (see _values), in time order.
    Each is given by its start on the Central wall clock. `dates` is what _dates says of
    the input's files, "" for nothing.
    """
    span = f"{_local(values[0])} to {_local(values[-1])} Central" if len(values) else "no values"
    return "; ".join(part for part in (f"{label}, {span}", dates) if part)


def _dates(
    files: list[Path], manifest: dict[str, dict] | None, field: str, what: str, zone: str
) -> tuple[str, bool | None]:
    """When the manifest says `files` were made or fetched, as "<what> <first> to <last>".

    The files it does not list, or gives no date for, are named after that, and so are
    those that are no longer the bytes it recorded; the second value says whether there
    is any of that last kind. It is None when that is not known of every file: there is no
    manifest (None, and then nothing else to say), or the manifest does not list a file.
    """
    if manifest is None:
        return "", None
    stamps, unrecorded, undated, changed = [], [], [], []
    for path in files:
        key = _manifest_key(path)
        entry = manifest.get(key)
        if entry is None:
            unrecorded.append(key)
            continue
        stamp = _stamp(entry.get(field))
        if stamp is None:
            undated.append(key)
        else:
            stamps.append(stamp)
        if _changed_on_disk(path, entry):
            changed.append(key)
    parts = []
    if stamps:
        low, high = min(stamps), max(stamps)
        parts.append(f"{what} {low}{zone}" if low == high else f"{what} {low} to {high}{zone}")
    for keys, problem in ((unrecorded, "no manifest entry"), (undated, f"no {field} recorded")):
        # One or two files are named; of more, the first and the last (the files come in the
        # order of _raw_files).
        if len(keys) > 2:
            parts.append(f"{problem} for {len(keys)} files, {keys[0]} to {keys[-1]}")
        elif keys:
            parts.append(f"{problem} for {' and '.join(keys)}")
    if changed:
        # Not "first to last" as above: these are seldom files in a row, so each is named.
        since = "it was" if len(changed) == 1 else "they were"
        more = f" and {len(changed) - _SHOWN:,} more" if len(changed) > _SHOWN else ""
        parts.append(f"changed on disk since {since} fetched: {', '.join(changed[:_SHOWN])}{more}")
    if not files:
        parts.append("no files found")
    return "; ".join(parts), True if changed else (None if unrecorded else False)


def _changed_on_disk(path: Path, entry: dict) -> bool:
    """Whether a raw file is no longer the bytes that its manifest entry records.

    The size is compared first, which reads nothing; only a file of the recorded size is
    read and hashed (the files of both inputs together, some 55 MB, take a fraction of a
    second). An entry that records neither says nothing about its file, and neither does
    a file that cannot be read here: the reader of that source has its own message for
    such a file.
    """
    size, digest = entry.get("bytes"), entry.get("sha256")
    try:
        if isinstance(size, int) and path.stat().st_size != size:
            return True
        if isinstance(digest, str):
            return hashlib.sha256(path.read_bytes()).hexdigest() != digest
    except OSError:
        return False
    return False


def _raw_files(folder: Path, name: re.Pattern[str], first_year: int) -> list[Path]:
    """The files in the year or half-year folders under `folder`, from `first_year` on."""
    if not folder.is_dir():
        return []
    files: list[Path] = []
    # Sorted both times, as iterdir promises no order: the report then names the same files
    # in the same order on every run, oldest year or half-year first.
    for inside in sorted(folder.iterdir()):
        match = name.fullmatch(inside.name)
        if inside.is_dir() and match and int(match[1]) >= first_year:
            files += sorted(path for path in inside.iterdir() if path.is_file())
    return files


def _manifest_key(path: Path) -> str:
    """How the manifest names a raw file: its path under data/raw, with forward slashes."""
    try:
        return path.relative_to(config.RAW_DIR).as_posix()
    except ValueError:
        return path.as_posix()


def _stamp(value: object) -> str | None:
    """A manifest date as YYYY-MM-DD (a Last-Modified date) or YYYY-MM-DD HH:MM (fetched_at)."""
    if not isinstance(value, str):
        return None
    fetched = _FETCHED_AT.fullmatch(value)
    if fetched:
        return f"{fetched[1]} {fetched[2]}"
    try:
        # An HTTP date such as "Fri, 06 Nov 2026 19:50:00 GMT"; the email module reads its
        # English day and month names itself, whatever the locale.
        return parsedate_to_datetime(value).date().isoformat()
    except (TypeError, ValueError, IndexError):
        return None


def _warn_of_a_partial_last_day(
    last: Day, current: list[Written], log: Callable[[str], None]
) -> None:
    """Warn of a last day that lacks hours, and of a fuller row that a write would replace.

    Such a day is not a removed one, so --write needs no --force for it. The table may
    already hold that day with more of its hours, though: the inputs on disk then stop
    earlier than those behind the table, and the warning says what a write would do.
    """
    hours = _hours_in_day(last.day)
    if last.paired_hours >= hours:
        return
    warning = (
        f"warning: the last day of the comparison, {last.day}, has {last.paired_hours} of "
        f"its {hours} hours in both series; its row, and the usual level of the days "
        "before it, will change when the rest arrive"
    )
    had = next((row.paired_hours for row in current if row.day == last.day), 0)
    if had > last.paired_hours:
        warning += (
            f". The current table has that day with {had} paired hours, so the inputs on "
            "disk stop earlier than those behind it, and --write would replace that fuller row"
        )
    log(warning)


def _differences(
    current: list[Written],
    rows: list[Day],
    records: list[list[str]],
    new_records: list[list[str]],
) -> Outcome:
    """How the new files differ from the current ones, sorted by cause."""
    old = {row.day: row for row in current}
    new = {row.day: row for row in rows}
    both = sorted(old.keys() & new.keys())
    # A day of both tables goes under the first cause that fits it: other inputs (revised),
    # then another eligibility, then another usual level or deviation (knock-on). So no day
    # is counted under two causes.
    revised = [
        day
        for day in both
        if (old[day].paired_hours, old[day].ratio) != (new[day].paired_hours, new[day].ratio_text)
    ]
    explained = set(revised)
    eligibility = [
        day
        for day in both
        if day not in explained and old[day].eligible != str(int(new[day].eligible))
    ]
    explained.update(eligibility)
    knock_on = [
        day
        for day in both
        if day not in explained
        and (old[day].usual, old[day].deviation) != (new[day].usual_text, new[day].deviation_text)
    ]
    old_windows, new_windows = _windows(records), _windows(new_records)
    added = sorted(new_windows.keys() - old_windows.keys())
    removed = sorted(old_windows.keys() - new_windows.keys())
    rewritten = sorted(
        span
        for span in old_windows.keys() & new_windows.keys()
        if old_windows[span] != new_windows[span]
    )
    return Outcome(
        up_to_date=False,
        new_days=tuple(sorted(new.keys() - old.keys())),
        removed_days=tuple(sorted(old.keys() - new.keys())),
        revised_days=tuple(revised),
        eligibility_changed=tuple(eligibility),
        knock_on=tuple(knock_on),
        windows_added=tuple(added),
        windows_removed=tuple(removed),
        windows_rewritten=tuple(rewritten),
        pinned_moved=bool(_pinned_moves(current, rows)),
    )


def _pinned_moves(current: list[Written], rows: list[Day]) -> list[str]:
    """What a write would move of what the tests pin, in words; nothing if it moves nothing.

    Two things are pinned (see _PINNED_UNTIL): which days up to that day are flagged,
    and that the day itself is not far from its usual level. So a usual level or a
    deviation that changes without moving either, a note that is worded anew and a new
    day at the end of the table are all left out, however old the days they touch.

    Both tables are read as written, which is how the tests read them: a day is far
    when it is eligible and its written deviation is DISAGREE_EXTEND_AT or more either
    way. A day that a table does not have counts as not flagged. With no table yet
    there is nothing that could have moved.
    """
    if not current:
        return []
    was = {row.day: row for row in current if row.day <= _PINNED_UNTIL}
    now = {row.day: row for row in rows if row.day <= _PINNED_UNTIL}
    flagged_before = {day for day, row in was.items() if row.flagged == "1"}
    flagged_after = {day for day, row in now.items() if row.flagged}
    moved = sorted(flagged_before ^ flagged_after)
    moves = []
    if moved:
        moves.append(
            f"{_count(len(moved), 'day')} up to {_PINNED_UNTIL} would change between flagged "
            f"and not flagged ({_days_text(moved)})"
        )
    if _PINNED_UNTIL in was:
        far_before = _far(was[_PINNED_UNTIL].eligible == "1", was[_PINNED_UNTIL].deviation)
        if _PINNED_UNTIL not in now:
            # Only a table that loses days comes here. Its report gives other advice than
            # new values (see _report), but the figure does move, and Outcome says so.
            moves.append(f"{_PINNED_UNTIL} would not be in the table")
        elif far_before != _far(now[_PINNED_UNTIL].eligible, now[_PINNED_UNTIL].deviation_text):
            moves.append(_far_move(becomes=not far_before))
    return moves


def _far(eligible: bool, deviation_text: str) -> bool:
    """One row as written held against step 5 of the rule: usable, and far enough for a window.

    Far enough is a deviation (step 4) of DISAGREE_EXTEND_AT or more, either way.
    """
    return (
        eligible
        and deviation_text != ""
        and abs(Fraction(deviation_text)) >= config.DISAGREE_EXTEND_AT
    )


def _far_move(*, becomes: bool) -> str:
    """In words: _PINNED_UNTIL would start (`becomes`) or stop being far from its usual level.

    A day is far when it is usable and its deviation is large enough, and it can start or
    stop being so on either count: a suspect window set on it leaves its deviation where
    it was. So both sentences name both conditions.
    """
    percent = f"{float(config.DISAGREE_EXTEND_AT * 100):g} percent"
    if becomes:
        return f"{_PINNED_UNTIL} would be usable and {percent} or more from its usual level"
    return (
        f"{_PINNED_UNTIL} would no longer be both usable and {percent} or more from its usual level"
    )


def _pinned_paragraph(moves: list[str], *, after: str) -> str:
    """The paragraph on the pinned figures that move, with the tests that pin them.

    `moves` is what _pinned_moves gives, and `after` names the commands after which the
    tests are run. The tests that fail then need new values, with one exception: the
    first of them counts up to _PINNED_UNTIL only because that day is not far from its
    usual level. Once the day is far, a window could run across it, and no new value
    mends that: the test has to count up to another day, which a last sentence says.
    """
    paragraph = (
        f"Pinned figures move: {'; '.join(moves)}. In tests/test_data_integrity.py, "
        f"{_PINNED_TESTS} pin figures of those days: the ones that fail after {after} will "
        "need new values."
    )
    if _far_move(becomes=True) in moves:
        paragraph += (
            f" The first of them counts the days up to {_PINNED_UNTIL} because that day is not "
            "far from its usual level: once it is, the test needs another day to count up to, "
            "and its failure message says so."
        )
    return paragraph


def _windows(records: list[list[str]]) -> dict[tuple[date, date], list[str]]:
    """The sources_disagree rows of the flags file, by their first and last day."""
    header = records[0]
    windows = {}
    for record in records[1:]:
        values = dict(zip(header, record, strict=False))
        start = _wall_time(values.get("start_local", ""))
        end = _wall_time(values.get("end_local", ""))
        if values.get("quality") == DISAGREE and start is not None and end is not None:
            # end_local is the first hour after the window, so the hour before it is in the
            # window's last day.
            windows[start.date(), (end - pd.Timedelta(hours=1)).date()] = record
    return windows


def _report(
    outcome: Outcome,
    current: list[Written],
    rows: list[Day],
    records: list[list[str]],
    new_records: list[list[str]],
    *,
    command: str,
    changed_on_disk: bool | None,
) -> list[str]:
    """The lines that explain the differences, one cause at a time.

    `command` is the command that was run, which the advice names with --write added;
    `changed_on_disk` says that a file in data/raw is no longer what was fetched, or with
    None that the manifest cannot tell (see _vintage).
    """
    lines = []
    old = {row.day: row for row in current}
    new = {row.day: row for row in rows}
    if outcome.new_days:
        lines.append(_new_days_line(outcome.new_days, current, new))
    if outcome.removed_days:
        lines.append(
            f"removed days: {_count(len(outcome.removed_days), 'day')} of the current table "
            f"would not be in the new one: {_days_text(outcome.removed_days)}"
        )
    if outcome.revised_days:
        lines += _revised_lines(outcome.revised_days, old, new, changed_on_disk)
    if outcome.eligibility_changed:
        days = outcome.eligibility_changed
        # The table is the only record of the windows behind it, so a window that was
        # changed and an eligible column that was edited cannot be told apart.
        lines.append(
            f"eligibility: {_count(len(days), 'day')} changed ({_days_text(days)}): the suspect "
            "or load_shed windows differ from those behind the table, or the eligible column "
            "of the table was edited by hand"
        )
    days, without_cause = _knock_on_by_cause(outcome)
    if days:
        # A usual level draws on the days around it, so it also moves where the table is
        # cut: the days near the new first or last day lose the days beyond it.
        removed = outcome.removed_days
        cut = [
            *(["start"] if removed and removed[0] < rows[0].day else []),
            *(["end"] if removed and removed[-1] > rows[-1].day else []),
        ]
        cut_text = f", or of the new {' or '.join(cut)} of the table" if cut else ""
        one = len(days) == 1
        which = f"({days[0]})" if one else f"from {days[0]} to {days[-1]}"
        lines.append(
            f"knock-on: {_count(len(days), 'day')} {which} with the same inputs and eligibility "
            f"{'has' if one else 'have'} another usual level or deviation (expected within "
            f"{config.DISAGREE_HALF_SPAN_DAYS} days of a new or revised day, or of one whose "
            f"eligibility changed{cut_text})"
        )
    lines += _window_lines(outcome, rows[-1].day, records, new_records)
    if not lines:
        # No cause was found. If the table differs all the same, say where.
        lines += _unexplained(current, rows)
    elif without_cause:
        lines.append(_without_cause_line(without_cause, current, new))
    moves = _pinned_moves(current, rows)
    if moves and not outcome.removed_days:
        # Not for a table that would lose days: what its tests need is the missing data,
        # which the last line of the report says how to fetch, and not new values. If such
        # a table is written all the same, the write says what moved (see compare).
        lines.append(
            _pinned_paragraph(moves, after=f"`{command} --write` and `uv run dfwload build`")
        )
    return lines


def _knock_on_by_cause(outcome: Outcome) -> tuple[list[date], list[date]]:
    """The knock-on days with a cause that the report names in reach, and those without one.

    A day that keeps its inputs and its eligibility gets another usual level, and with it
    another deviation, only when a day that its usual level draws on changes: one within
    DISAGREE_HALF_SPAN_DAYS of it that is new, removed or revised, or whose eligibility
    changed. The table that the rule made has no other knock-on day. One without such a
    day in reach holds a figure that the rule did not put there, and the report must not
    give it a cause that it does not have.
    """
    causes = sorted(
        {
            *outcome.new_days,
            *outcome.removed_days,
            *outcome.revised_days,
            *outcome.eligibility_changed,
        }
    )
    reach = _ONE_DAY * config.DISAGREE_HALF_SPAN_DAYS
    with_cause: list[date] = []
    without_cause: list[date] = []
    for day in outcome.knock_on:
        # The first cause that is not too early for this day: in reach unless it is too late.
        nearest = bisect.bisect_left(causes, day - reach)
        if nearest < len(causes) and causes[nearest] <= day + reach:
            with_cause.append(day)
        else:
            without_cause.append(day)
    return with_cause, without_cause


def _without_cause_line(
    days: Sequence[date], current: list[Written], new: Mapping[date, Day]
) -> str:
    """The line on the knock-on days that no cause explains, with the first of them as it is.

    For a report that names causes for other days. A report that names none says the same
    of the first line that differs, whatever differs in it (see _unexplained).
    """
    first = days[0]
    # The table has every day once and in order (read_table lets no other by), so the row of
    # a day is found by counting from the first one. Line 1 of the file is the header.
    row = (first - current[0].day).days
    one = len(days) == 1
    return (
        f"unexplained: {_count(len(days), 'day')} ({_days_text(days)}) "
        f"{'has' if one else 'have'} another usual level or deviation, and no new, removed or "
        "revised day, nor one whose eligibility changed, is within "
        f"{config.DISAGREE_HALF_SPAN_DAYS} days of {'it' if one else 'them'}. "
        f"{'It' if one else 'The first'} is line {row + 2} of reference/"
        f"{config.ARCHIVE_VS_OPERATIONAL_CSV.name}: {current[row].line()!r} in the file, "
        f"{new[first].line()!r} by the rule; the file may have been edited by hand"
    )


def _new_days_line(days: Sequence[date], current: list[Written], new: Mapping[date, Day]) -> str:
    """The line on the new days: how many, their median ratio, and what to set it against.

    A step in the ratio shows as a median away from the usual level before the new days.
    One that comes late among them hardly moves the median of them all, so the medians
    by month are given too, where the days are of more than one month.

    The ratio is known to step in December 2025, and a usual level from the other side of
    that step would show it as if it were new. So the level is the last one that the
    current table has on the side of the step on which the new days end, and where it has
    none there, the line says so and sets the median against nothing.
    """
    line = f"new days: {_count(len(days), 'day')}, {_span(days[0], days[-1])}"
    ratios = {day: Fraction(new[day].ratio_text) for day in days if new[day].ratio_text}
    if not ratios:
        return line
    line += f"; their median ratio is {round6(_median_of(list(ratios.values())))}"
    by_month: dict[str, list[Fraction]] = {}  # keyed by the month as YYYY-MM
    for day, ratio in ratios.items():
        by_month.setdefault(day.isoformat()[:7], []).append(ratio)
    if len(by_month) > 1:
        months = sorted(by_month)
        medians = ", ".join(
            f"{month} {round6(_median_of(by_month[month]))}" for month in months[-_SHOWN:]
        )
        last_few = f", the last {_SHOWN} of {len(months)}" if len(months) > _SHOWN else ""
        line += f" (by month{last_few}: {medians})"
    if not current:
        return line
    # The last day of the table has no usual level when fewer than 61 usable days are in its
    # reach (a suspect window near the end does that), so the last day that has one is taken.
    with_level = [row for row in current if row.usual]
    if not with_level:
        return f"{line}; the current table has no usual level to set it against"
    side = _side(days[-1])
    if side is None:
        # 3 or 4 December 2025: no day has a usual level there, by the rule itself.
        return (
            f"{line}; the last of them is on neither side of the step of December 2025, so the "
            "current table has no usual level to set it against"
        )
    on_side = [row for row in with_level if _side(row.day) == side]
    if not on_side:
        return (
            f"{line}; the current table has no usual level {side} the step of December 2025 to "
            "set it against"
        )
    last = on_side[-1]
    which = "the last day of the current table"
    if last is not with_level[-1]:
        # New days before the start of a table that runs across the step: the table has
        # later levels, but those are on the other side.
        which += " before the step of December 2025 that has one"
    elif last is not current[-1]:
        which += " that has one"
    return (
        f"{line}, against a usual level of {last.usual} on {last.day}, {which} (a new step in "
        "the ratio would show here)"
    )


def _revised_lines(
    days: Sequence[date],
    old: Mapping[date, Written],
    new: Mapping[date, Day],
    changed_on_disk: bool | None,
) -> list[str]:
    """The lines on the days whose paired hours or ratio differ: how many, examples, how far."""
    months = Counter(day.isoformat()[:7] for day in days)  # by the month as YYYY-MM
    by_month = ", ".join(f"{month} {count}" for month, count in sorted(months.items()))
    cause = "EIA or ERCOT revised their data"
    if changed_on_disk:
        cause = (
            f"files in data/raw changed on disk since they were fetched (named above), or {cause}"
        )
    elif changed_on_disk is None:
        # The lines above say why the manifest cannot tell: it cannot be read, or it does
        # not list every file.
        cause = (
            "files in data/raw may have changed on disk since they were fetched (that is not "
            f"known: see above), or {cause}"
        )
    lines = [
        f"revised data: {_count(len(days), 'day')} with other paired hours or another ratio "
        f"(by month: {by_month}): {cause}"
    ]
    for day in days[:_SHOWN]:
        lines.append(
            f"  {day}: {old[day].paired_hours} hours, ratio {old[day].ratio or 'none'} -> "
            f"{new[day].paired_hours} hours, ratio {new[day].ratio_text or 'none'}"
        )
    if len(days) > _SHOWN:
        lines.append(f"  and {len(days) - _SHOWN:,} more")
    # The days with a ratio before and after, each as (old, new).
    ratios = {
        day: (Fraction(old[day].ratio), Fraction(new[day].ratio_text))
        for day in days
        if old[day].ratio and new[day].ratio_text
    }
    if len(ratios) > 1:
        # A step in the ratio inside revised data shows here, as it does for new days.
        before = round6(_median_of([before for before, _ in ratios.values()]))
        after = round6(_median_of([after for _, after in ratios.values()]))
        lines.append(
            f"  median ratio of the revised days: {before} -> {after} "
            f"({_signed(Fraction(after) - Fraction(before))})"
        )
    if ratios:
        day = max(ratios, key=lambda day: (abs(ratios[day][1] - ratios[day][0]), day))
        lines.append(
            f"  largest ratio change: {day}, {old[day].ratio} -> {new[day].ratio_text} "
            f"({_signed(ratios[day][1] - ratios[day][0])})"
        )
    return lines


def _signed(change: Fraction) -> str:
    """A change with 6 decimals and its sign, such as +0.000861."""
    return f"{'+' if change > 0 else ''}{round6(change)}"


def _median_of(values: list[Fraction]) -> Fraction:
    """The exact median of fractions; of an even number of them, the mean of the middle two."""
    ordered = sorted(values)
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2


def _window_lines(
    outcome: Outcome, last: date, records: list[list[str]], new_records: list[list[str]]
) -> list[str]:
    """The windows added, removed or rewritten, each with how it lies to `last`, the new last day.

    A window that ends within DISAGREE_HALF_SPAN_DAYS of that day is provisional: the
    usual level of its days still draws on days to come. A window of the current file
    can also end after that day, when the new table is the shorter one.
    """
    changed = [*outcome.windows_added, *outcome.windows_removed, *outcome.windows_rewritten]
    if not changed:
        if new_records != records:
            return [
                "windows: the same sources_disagree windows, but in other places in the file "
                "or more than once; --write puts each one before the first hand-set row that "
                "starts later, or at the end of the file when none does"
            ]
        return []
    lines = [
        f"windows: {len(outcome.windows_added)} added, {len(outcome.windows_removed)} removed, "
        f"{len(outcome.windows_rewritten)} with the same days and another text"
    ]
    old_windows, new_windows = _windows(records), _windows(new_records)
    header = records[0]
    recent = _ONE_DAY * config.DISAGREE_HALF_SPAN_DAYS
    for kind, spans in (
        ("added", outcome.windows_added),
        ("removed", outcome.windows_removed),
        ("rewritten", outcome.windows_rewritten),
    ):
        for first, final in spans:
            detail = ""
            if kind == "rewritten":
                differing = [
                    name
                    for name, before, after in itertools.zip_longest(
                        header, old_windows[first, final], new_windows[first, final], fillvalue=""
                    )
                    if before != after
                ]
                detail = ": note only" if differing == ["note"] else f": {', '.join(differing)}"
            if first > last:
                where = " (after the new end of the table)"
            elif final > last:
                where = " (it ends after the new end of the table)"
            elif last - final <= recent:
                where = " (provisional)"
            else:
                where = ""
            lines.append(f"  {kind} {_span(first, final)}{detail}{where}")
    return lines


def _summary(outcome: Outcome) -> str:
    """The changes in one phrase, for the last line of the report."""
    windows = (
        len(outcome.windows_added) + len(outcome.windows_removed) + len(outcome.windows_rewritten)
    )
    parts = [
        _count(len(outcome.new_days), "new day"),
        _count(len(outcome.revised_days), "revised day"),
        _count(windows, "window") + " changed",
    ]
    if outcome.removed_days:
        parts.append(_count(len(outcome.removed_days), "day") + " removed")
    if outcome.eligibility_changed:
        parts.append(_count(len(outcome.eligibility_changed), "day") + " with another eligibility")
    if outcome.knock_on and not (
        outcome.new_days or outcome.revised_days or outcome.eligibility_changed
    ):
        parts.append(_count(len(outcome.knock_on), "day") + " with another usual level")
    return ", ".join(parts)


def _shorter_table(outcome: Outcome, rows: list[Day], ends: tuple[_End, _End]) -> tuple[str, str]:
    """How the new table would be shorter than the current one, and what to fetch against it.

    `ends` says why the comparison ends and why it starts where it does (see _ends). Only
    the input that falls short there is to be fetched again: a plain `download` leaves
    EIA's files alone, and `--only eia` the archive, so the other command of the two
    would change nothing. Both are named when both inputs stop, or when the comparison
    stops at a gap.
    """
    removed = outcome.removed_days
    ending, starting = ends
    happens, short = [], set()
    if removed[0] < rows[0].day:
        happens.append(f"start on {rows[0].day}, where {starting.reason}")
        short.update(starting.short)
    if removed[-1] > rows[-1].day:
        happens.append(f"end on {rows[-1].day}, where {ending.reason}")
        short.update(ending.short)
    fetch = " and ".join(text for name, text in _FETCH.items() if name in short)
    return " and ".join(happens), f"Fetch {fetch}, then run this again"


def _unexplained(current: list[Written], rows: list[Day]) -> list[str]:
    """The first line of the table that differs when the report has found no cause to name.

    Every difference that the inputs or the hand-set windows can make has its line in
    the report. A table that differs without one has the same days, hours and ratios as
    the new one, and other columns that do not go with them: a usual level or a flagged
    column that was edited by hand, for one. The line is shown as it is and as the rule
    gives it, so that it need not be looked for. No line, if the table does not differ at
    all.
    """
    # Line 1 is the header. The two tables have the same days, as none is new or removed.
    for number, (found, made) in enumerate(zip(current, rows, strict=False), start=2):
        if found.line() != made.line():
            return [
                f"reference/{config.ARCHIVE_VS_OPERATIONAL_CSV.name} is not what the rule "
                "makes of its own paired_hours and ratio columns, though no input and no "
                f"window differs. The first line that differs is line {number}: "
                f"{found.line()!r} in the file, {made.line()!r} by the rule; the file may "
                "have been edited by hand"
            ]
    return []


def _write(texts: dict[Path, str], *, command: str, log: Callable[[str], None]) -> tuple[str, str]:
    """Replace the reference files with `texts`, both or neither, and keep the pair replaced.

    1. The new texts go to <name>.partial next to their files, and the flags file is
       read back through the build's own check.
    2. The files in place are copied to data/reference_previous/<name>.partial. Nothing
       that folder holds under a file's own name is touched yet. A copy that an earlier
       write left there is never written again: one that holds what the file in place
       holds is used as it is, and any other stops the write, which would lose it.
    3. The new files move in, through the same all-or-nothing replacement as the
       build's (build._replace_all).
    4. Only then do the copies take their names in data/reference_previous/ (see
       _keep_previous).

    So a write that is refused, fails or is interrupted before the new files are in
    leaves both folders as they were: the .partial files it made are deleted, and so is
    a folder it had to make for the copies. A copy that it found there is not one it
    made, and stays as it is. A write that is interrupted once the new files are in
    still does step 4, and deletes what it moved aside in reference/.

    Returns what to say of the files that were replaced, and what is left for a person
    to do by hand although the new files are in ("" when nothing is). The caller raises
    the second as an error once it has reported the write.
    """
    partial = {path: path.with_name(path.name + ".partial") for path in texts}
    folder = config.REFERENCE_PREVIOUS_DIR
    made = [each for each in (folder, *folder.parents) if not each.exists()]  # the deepest first
    staged: dict[Path, Path] = {}
    copied: list[Path] = []  # the copies among them that this write made, and may delete
    old_left: list[str] = []
    moving = False
    try:
        for path, text in texts.items():
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                partial[path].write_bytes(text.encode("utf-8"))
            except OSError as exc:
                raise CompareError(
                    f"{partial[path].name} could not be written ({exc.strerror or exc}); "
                    "reference/ is unchanged."
                ) from exc
        flags = config.QUALITY_FLAGS_CSV
        if flags in partial:
            try:
                build.read_quality_flags(partial[flags])
            except build.BuildError as exc:
                if isinstance(exc.__cause__, OSError):
                    # Written a moment ago, but the system will not let it be read back:
                    # another program has opened it since. That says nothing of the rows.
                    raise CompareError(
                        f"{partial[flags].name} could not be read back for the build's check "
                        f"({exc.__cause__.strerror or exc.__cause__}); another program may have "
                        f"it open. Close it and run `{command}` again. reference/ is unchanged."
                    ) from exc
                raise CompareError(
                    f"the new flags file does not pass the build's check ({exc}); reference/ is "
                    "unchanged."
                ) from exc
        # Only a file that is there has a copy to keep: the table is not, the first time.
        for path in [path for path in texts if path.is_file()]:
            copy = folder / (path.name + ".partial")
            try:
                in_place = path.read_bytes()
                leftover = copy.exists()
                if leftover and copy.read_bytes() != in_place:
                    # Left by an earlier write whose copy could not take its name (see
                    # _keep_previous), and maybe all there is of the file as it was before
                    # that write: not for this one to overwrite, or to delete if it stops.
                    # A copy of a first write has no file of that name beside it.
                    instead = (
                        ", in place of the file of that name"
                        if (folder / path.name).exists()
                        else ""
                    )
                    raise CompareError(
                        f"data/reference_previous/{copy.name} is left from an earlier write, "
                        f"and it may be the only copy of {path.name} as it was before that "
                        f"write. Rename it to {path.name} in that folder{instead}, or delete it; "
                        f"then run `{command}` again. reference/ and data/reference_previous/ "
                        "are unchanged."
                    )
                staged[path] = copy
                if not leftover:
                    # Only a copy made here is deleted if the write stops. One that was
                    # found holds what this copy would, and is used as it is: an earlier
                    # message may have told the person to rename it.
                    copied.append(copy)  # noted before it is written, as Ctrl+C could come between
                    folder.mkdir(parents=True, exist_ok=True)
                    copy.write_bytes(in_place)
            except OSError as exc:
                raise CompareError(
                    f"{path.name} could not be copied to data/reference_previous/{copy.name} "
                    f"({exc.strerror or exc}); another program may have that file open, or the "
                    f"disk may be full. Run `{command}` again once that is put right. reference/ "
                    "and data/reference_previous/ are unchanged."
                ) from exc
        moving = True  # before the call, not after it: Ctrl+C as it returns must find this set
        build._replace_all(
            partial,
            what="reference/",
            command=command,
            error=CompareError,
            job="write",
            recover=(
                "In reference/, rename each file whose name ends in .old back to its name "
                "without .old, replacing the file of that name if there is one: the .old "
                f"files are the files as they were before this write. Then run `{command}` "
                "again."
            ),
            leftovers=old_left,
        )
        kept, not_kept = _keep_previous(staged, list(texts))
    except BaseException as exc:
        # First, whether the new files are in: no copy is deleted before that is known. A
        # new file that moved in has left its .partial name. That is read off the disk, not
        # off how _replace_all ended: Ctrl+C can stop it after its last move, while it
        # deletes the .old files, and the pair is replaced then all the same. And it is
        # read here, where every way out of the lines above leads. Read after the call, it
        # would be skipped by a Ctrl+C that came just as the call returned, and the copies
        # of the pair that was replaced would be deleted as if nothing had moved.
        replaced = moving and not any(new.exists() for new in partial.values())
        if replaced:
            # Stopped by Ctrl+C, but only once the new files were in: the copies take their
            # names all the same. One that already has, because step 4 was under way, is not
            # there to be moved a second time, and that changes nothing.
            _keep_previous(staged, list(texts))
            if not isinstance(exc, CompareError):
                # Nor does anything need the files that were moved aside, which _replace_all
                # may have been stopped from deleting. Its own error is another matter: the
                # moves could not be undone, and it says to rename those files back.
                aside = _delete((path.with_name(path.name + ".old") for path in texts), "")
                if aside:
                    log(f"warning: {build._left_behind(aside, 'write')}")
            raise
        left = [
            *_delete(partial.values(), "reference/"),
            *_delete(copied, "data/reference_previous/"),
        ]
        for each in made:
            with contextlib.suppress(OSError):  # not empty, if a copy in it could not be deleted
                each.rmdir()
        if left and isinstance(exc, CompareError):
            raise CompareError(f"{exc} Also, {_not_deleted(left)}") from exc
        if left:
            log(f"warning: {_not_deleted(left)}")  # Ctrl+C: the command line has its own words
        raise
    said = []
    if kept:
        previous = (
            "the previous pair is" if len(kept) == len(texts) else f"the previous {kept[0]} is"
        )
        said.append(f"{previous} in data/reference_previous/")
    absent = [path.name for path in texts if path not in staged]
    if absent:
        said.append(f"there was no {' or '.join(absent)} before this write")
    by_hand = []
    if not_kept:
        by_hand.append(
            "the new files are in reference/, but data/reference_previous/ could not be made to "
            f"hold just the files they replaced. {' '.join(not_kept)}"
        )
    if old_left:
        by_hand.append(build._left_behind(old_left, "write"))
    return "; ".join(said), " Besides, ".join(by_hand)


def _keep_previous(staged: dict[Path, Path], paths: list[Path]) -> tuple[list[str], list[str]]:
    """Step 4 of a write: the staged copies take their names in data/reference_previous/.

    `paths` are the files the write replaced or made, and `staged` holds the copy of each
    one that was there before it. A file that was not has no copy, and the copy that an
    earlier write kept under its name is deleted, so that the folder never holds files
    of two different writes. Every file is tried, even after one has failed. A copy that
    cannot take its name stays where it is: it is then the only copy of that file as it
    was before the write, and no later write overwrites it (step 2 of _write).

    Returns the names now kept, and for each of the others what is left to do by hand.
    """
    folder = config.REFERENCE_PREVIOUS_DIR
    kept, by_hand = [], []
    for path in paths:
        name = path.name
        try:
            if path in staged:
                os.replace(staged[path], folder / name)
                kept.append(name)
            else:
                (folder / name).unlink(missing_ok=True)
        except OSError as exc:
            reason = exc.strerror or exc
            if path in staged and not (folder / name).exists():
                # No file of that name is kept yet, so nothing stood in the way of the copy
                # but the copy itself: another program has it open.
                by_hand.append(
                    f"{staged[path].name} could not be renamed to {name} there ({reason}); "
                    "another program may have it open. It is the copy from before this write: "
                    f"once that program has closed it, rename it to {name}. A later write does "
                    "not overwrite that copy: it stops and says so."
                )
            elif path in staged:
                # The move fails when either file is held: the kept one or the copy itself.
                by_hand.append(
                    f"{name} could not be replaced there ({reason}); another program may have "
                    f"it or {staged[path].name} open, or it may be marked read-only. The copy "
                    f"from before this write is still {staged[path].name}: once that is put "
                    f"right, delete {name} there and rename {staged[path].name} to {name}. A "
                    "later write does not overwrite that copy: it stops and says so."
                )
            else:
                by_hand.append(
                    f"{name}, kept there by an earlier write, could not be deleted ({reason}), "
                    f"and there was no {name} before this write. Delete it by hand once no "
                    "program has it open, or the folder holds files of two different writes."
                )
    return kept, by_hand


def _delete(paths: Iterable[Path], where: str) -> list[str]:
    """Delete files a stopped write made or moved aside; return those that stay, with the reason.

    Nothing is raised here. The message must say why the write stopped, and a file that
    cannot be deleted (another program may have it open) is only added to it.
    """
    left = []
    for path in paths:
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            left.append(f"{where}{path.name} ({exc.strerror or exc})")
    return left


def _not_deleted(left: list[str]) -> str:
    """What to say of the .partial files in `left`, which a stopped write could not delete."""
    them = "it" if len(left) == 1 else "them"
    return (
        f"what is left of this write could not be deleted: {', '.join(left)}. Nothing needs "
        f"{them}: delete {them} by hand once no program has {them} open."
    )
