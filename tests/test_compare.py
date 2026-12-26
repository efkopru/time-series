# Copyright (c) 2026 Esad Kopru
# SPDX-License-Identifier: MIT
"""The comparison behind sources_disagree: the rule, the two reference files and `compare`.

The rule runs on made-up daily ratios with config's own constants. A ratio of
1.000000 on most days makes the usual level exactly 1, so the deviation of a day
is its ratio minus 1 and every expected figure can be checked in the head.
`compare` runs on made-up hourly series put in place of data/raw, in a project
folder of its own. The last tests need only the two files in reference/, which
come with the project: the rule remakes both of them from the table's own
paired_hours and ratio columns. They are taken as compare takes them, the table
line by line and the flags file record by record, so a copy that an editor
saved in its own style passes as it does there.

What is tested: src/dfwload/compare.py, and the `compare` command of
src/dfwload/cli.py. The rule and the reasons for its numbers are written out in
src/dfwload/config.py, under "data quality". DETAILS.md has the rule in "The rule
behind `sources_disagree`", the command and its report in "Extending the
comparison with EIA's data", and what a stopped write leaves behind in
"Interrupting a command".

What the tests read and write: nothing in the project's data/ folder, and
nothing on the network (tests/conftest.py makes any request fail). The fixture
`root` points config at the temporary folder that pytest makes for a test, and
every file that a test writes goes there. Six tests read the files in reference/
as they stand and write nothing there: the three under "the flags file" read the
flags file, and the three at the end read both. Two more read the text of
tests/test_data_integrity.py: the tests that the report of `compare` names must
be there, and the day up to which one of them counts must be compare's own.

How to run it: `uv run pytest tests/test_compare.py`, 264 tests when every
parametrized case is counted (add `--collect-only -q` to count them again). None
is skipped for want of data. Three are skipped where marking a file read-only
does not stop the user from writing to it (see marked_read_only).

Where the expected figures come from. The thresholds are config's DISAGREE_*
constants: 20 paired hours, 60 days either side, 61 usable days, 2 and 3
percent, and the step between 2 and 5 December 2025. The ratios, usual levels
and deviations are those of made-up series and are counted off by hand: the
comment beside a figure or at the head of its section says how, or the
docstring of the helper that makes the series (rule, Sources, series_over). A
few figures come from the real files instead (the files in reference/,
data/raw/manifest.json and data/processed/load_hourly.parquet): the comment
beside each says which, and where to find it again. The lines of the report
and the error messages are spelled out here a second time, so a change of
wording in compare.py fails a test, and the failure shows the new line. One
test draws random fractions, from a fixed seed. No test reads the clock, and
neither does compare.py, so the day on which the tests run changes nothing.
"""

from __future__ import annotations

import codecs
import contextlib
import decimal
import errno
import hashlib
import json
import os
import shutil
import stat
from collections.abc import Iterator
from datetime import date, timedelta
from decimal import ROUND_HALF_EVEN, Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dfwload import build, cli, compare, config, download, eia

# Any warning fails the test that triggers it.
pytestmark = pytest.mark.filterwarnings("error")

# The reference files as they come with the project, named before any test moves config.
REFERENCE_TABLE = config.ARCHIVE_VS_OPERATIONAL_CSV
REFERENCE_FLAGS = config.QUALITY_FLAGS_CSV
ONE_DAY = timedelta(days=1)
# The byte-order mark of UTF-8: the three bytes EF BB BF, which a spreadsheet program may put
# at the start of a file that it saves.
BOM = codecs.BOM_UTF8


def day(text: str) -> date:
    """The calendar day written as `text`, such as "2026-03-08"."""
    return date.fromisoformat(text)


def days_from(first: date, last: date) -> list[date]:
    """Every calendar day from `first` to `last`, both included, in order."""
    return [first + ONE_DAY * n for n in range((last - first).days + 1)]


def local_hours(first: str, last: str) -> pd.DatetimeIndex:
    """The UTC start of every hour of the local days `first` to `last`, both included."""
    after = (day(last) + ONE_DAY).isoformat()
    start, end = (
        pd.Timestamp(text, tz=config.LOCAL_TZ).tz_convert("UTC") for text in (first, after)
    )
    return pd.date_range(start, end, freq="h", inclusive="left")


def central(text: str) -> pd.Timestamp:
    """The instant, in UTC, of a time on the Central wall clock such as "2026-05-31 23:00"."""
    return pd.Timestamp(text, tz=config.LOCAL_TZ).tz_convert("UTC")


def normalised(path: Path) -> str:
    """A file's text as compare reads it: one byte-order mark dropped, CRLF made LF."""
    return path.read_bytes().removeprefix(BOM).decode("utf-8").replace("\r\n", "\n")


def as_compared(path: Path) -> str:
    """The daily table's text as compare compares it: `normalised`, with one line end after
    the last line, whatever the file has there (none, or empty lines as well)."""
    return normalised(path).rstrip("\n") + "\n"


# --- writing a figure ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (Fraction(1, 2_000_000), "0.000000"),  # 0.0000005, a tie: to the even 0
        (Fraction(3, 2_000_000), "0.000002"),  # 0.0000015, a tie: up to the even 2
        (Fraction(5, 2_000_000), "0.000002"),  # 0.0000025, a tie: down to the even 2
        (Fraction(1_999_999, 2_000_000), "1.000000"),  # 0.9999995, a tie: up to the even 1.000000
        (Fraction(1_997_485, 2_000_000), "0.998742"),  # 0.9987425, a tie: down to the even 2
        (Fraction(-3, 2_000_000), "-0.000002"),  # below zero a tie goes to the even one too
        (Fraction(-5, 2_000_000), "-0.000002"),
        (Fraction(-1, 2_000_000), "0.000000"),  # never "-0.000000"
        (Fraction(-1, 3_000_000), "0.000000"),
        (Fraction(0), "0.000000"),
        (Fraction(-7, 2), "-3.500000"),
        (Fraction(12_345_678_901, 1_000), "12345678.901000"),
    ],
)
def test_a_figure_is_written_with_6_decimals_and_a_tie_goes_to_the_even_one(value, text):
    assert compare.round6(value) == text


def test_writing_a_figure_is_exact_however_large_the_denominator():
    tie, tiny = Fraction(1, 2_000_000), Fraction(1, 10**80)
    assert compare.round6(tie + tiny) == "0.000001"
    assert compare.round6(tie - tiny) == "0.000000"
    assert compare.round6(-tie - tiny) == "-0.000001"
    assert compare.round6(-tie + tiny) == "0.000000"
    # A float is an exact binary fraction: 0.1 is a little above one tenth.
    assert Fraction(0.1) > Fraction(1, 10) and compare.round6(Fraction(0.1)) == "0.100000"


def test_writing_a_figure_agrees_with_decimal_arithmetic():
    # The seed is fixed, so every run draws the same 3,000 fractions, and a failure comes
    # back the same on the next run.
    rng = np.random.default_rng(2026)
    numerators = rng.integers(-(10**12), 10**12, size=3000).tolist()
    # The last 1,000 have the denominator 2,000,000, so each is a whole number of
    # half-millionths: with an odd numerator, as 499 of them have with this seed, it is a tie.
    denominators = [*rng.integers(1, 10**12, size=2000).tolist(), *[2_000_000] * 1000]
    # 80 significant digits leave no doubt at 6 decimals: a tie comes out exact, and any other
    # quotient lies more than 5e-19 away from one, as no denominator reaches 10**12.
    with decimal.localcontext(prec=80):
        for numerator, denominator in zip(numerators, denominators, strict=True):
            exact = Decimal(numerator) / Decimal(denominator)
            text = str(exact.quantize(Decimal("0.000001"), rounding=ROUND_HALF_EVEN))
            expected = "0.000000" if text == "-0.000000" else text
            assert compare.round6(Fraction(numerator, denominator)) == expected


# --- step 1: pairing the hours ---------------------------------------------------------------
# The steps are those of the rule as src/dfwload/config.py numbers them, under "data quality".
# Both series are made up, in MW by the UTC start of the hour: with the archive at 1,000,000
# MW, an operational value of 1,010,000 MW is a ratio of exactly 1.010000.


# The two days on which the Central clock changes: 8 March 2026 has 23 hours, and 2 November
# 2025 has 25.
@pytest.mark.parametrize(("middle", "hours"), [("2026-03-08", 23), ("2025-11-02", 25)])
def test_an_hour_belongs_to_the_local_day_on_which_it_starts(middle, hours):
    first, last = day(middle) - ONE_DAY, day(middle) + ONE_DAY
    index = local_hours(first.isoformat(), last.isoformat())
    archive = pd.Series(1_000_000.0, index=index)
    # 990,000 MW on the first local day, 991,000 on the second, 992,000 on the third: a day
    # that took an hour of its neighbour would not come out at a round thousandth.
    local_days = index.tz_convert(config.LOCAL_TZ).date
    operational = pd.Series([990_000.0 + 1_000 * (each - first).days for each in local_days])
    pairing = compare.pair_hours(archive, operational.set_axis(index))
    assert pairing.days == [first, day(middle), last]
    assert list(pairing.paired.values()) == [24, hours, 24]
    assert list(pairing.ratio_text.values()) == ["0.990000", "0.991000", "0.992000"]
    assert pairing.set_aside == []


def test_the_daily_ratio_is_the_exact_mean_of_the_hourly_ratios():
    index = local_hours("2026-04-01", "2026-04-02")
    archive = pd.Series([1_000_000.0] * 24 + [3.0] * 24, index=index)
    # 1 April: 12 hours at 0.999999 and 12 at 1, a mean of exactly 0.9999995, which is
    # written with the even neighbour. 2 April: 1 MW against 3 MW, a third.
    operational = pd.Series([999_999.0] * 12 + [1_000_000.0] * 12 + [1.0] * 24, index=index)
    pairing = compare.pair_hours(archive, operational)
    assert pairing.ratio_text == {day("2026-04-01"): "1.000000", day("2026-04-02"): "0.333333"}


def test_a_day_needs_20_paired_hours_for_a_ratio():
    index = local_hours("2026-04-01", "2026-04-03")
    archive = pd.Series(1_000_000.0, index=index)
    operational = pd.Series(1_010_000.0, index=index)
    operational.loc[local_hours("2026-04-02", "2026-04-02")[19:]] = np.nan  # 19 hours left
    operational.loc[local_hours("2026-04-03", "2026-04-03")[20:]] = np.nan  # 20 hours left
    pairing = compare.pair_hours(archive, operational)
    assert config.DISAGREE_MIN_PAIRED_HOURS == 20
    assert list(pairing.paired.values()) == [24, 19, 20]
    assert list(pairing.ratio_text.values()) == ["1.010000", "", "1.010000"]


def test_a_value_of_0_or_below_is_set_aside_and_an_empty_one_is_not_paired():
    index = local_hours("2026-04-01", "2026-04-01")
    archive = pd.Series(1_000_000.0, index=index)
    operational = pd.Series(1_010_000.0, index=index)
    archive.iloc[1] = 0.0
    operational.iloc[2] = -5.0
    operational.iloc[3] = 0.0
    archive.iloc[4] = np.nan
    operational.iloc[5] = np.nan
    archive.iloc[6], operational.iloc[6] = np.nan, -1.0  # nothing to pair with: not set aside
    pairing = compare.pair_hours(archive, operational)
    assert pairing.paired == {day("2026-04-01"): 18}
    assert pairing.ratio_text == {day("2026-04-01"): ""}  # 18 paired hours are too few
    assert pairing.set_aside == [
        (index[1], 0.0, 1_010_000.0),
        (index[2], 1_000_000.0, -5.0),
        (index[3], 1_000_000.0, 0.0),
    ]


def test_the_calendar_runs_from_the_first_paired_day_to_the_last_with_every_day_between():
    index = local_hours("2026-04-01", "2026-04-05")
    archive = pd.Series(1_000_000.0, index=index)
    operational = pd.Series(np.nan, index=index)
    operational.loc[local_hours("2026-04-02", "2026-04-02")] = 1_000_000.0
    operational.loc[local_hours("2026-04-04", "2026-04-04")[:3]] = 1_000_000.0
    pairing = compare.pair_hours(archive, operational)
    assert pairing.days == days_from(day("2026-04-02"), day("2026-04-04"))
    assert list(pairing.paired.values()) == [24, 0, 3]
    assert list(pairing.ratio_text.values()) == ["1.000000", "", ""]


def test_two_series_without_an_hour_in_common_are_refused():
    archive = pd.Series(1_000_000.0, index=local_hours("2026-04-01", "2026-04-01"))
    operational = pd.Series(1_000_000.0, index=local_hours("2026-04-02", "2026-04-02"))
    with pytest.raises(compare.CompareError, match="no hour in common"):
        compare.pair_hours(archive, operational)


# --- steps 2 to 5: usable days, usual level, deviation, windows ----------------------------------
# A row is pinned as the table writes it (compare.Day.line), with its fields in the order of
# the header: day,paired_hours,ratio,eligible,usual,deviation,flagged.

# 185 days up to 2 December 2025, the two days of the step, and 117 from 5 December on. When
# every day is usable, every day on a side has in its reach the 61 usable days that a usual
# level needs: the first and the last day of a side have exactly 61.
RULE_FIRST, RULE_LAST = date(2025, 6, 1), date(2026, 3, 31)  # 304 days, the step inside


def rule(
    ratios: dict[str, str] | None = None,
    blocked: tuple[str, ...] = (),
    first: date = RULE_FIRST,
    last: date = RULE_LAST,
) -> dict[date, compare.Day]:
    """rule_rows with a ratio of 1.000000 on every day from first to last, except those given.

    A day given "" has no ratio (it has 10 paired hours); the days in `blocked` are inside
    a suspect or load_shed window.
    """
    days = days_from(first, last)
    ratio_text = {each: "1.000000" for each in days}
    ratio_text.update({day(text): ratio for text, ratio in (ratios or {}).items()})
    paired = {each: 24 if ratio else 10 for each, ratio in ratio_text.items()}
    rows = compare.rule_rows(days, paired, ratio_text, {day(text) for text in blocked})
    return {row.day: row for row in rows}


def flagged_days(rows: dict[date, compare.Day]) -> list[date]:
    """The days that the rule flagged, in date order."""
    return [each for each, row in rows.items() if row.flagged]


def test_3_and_4_december_2025_lie_on_no_side_of_the_step_and_have_no_usual_level():
    rows = rule({"2025-12-03": "1.050000", "2025-12-04": "0.950000"})
    # Usable all the same: the step plays no part in that (see the docstring of
    # compare.rule_rows).
    assert rows[day("2025-12-03")].line() == "2025-12-03,24,1.050000,1,,,0"
    assert rows[day("2025-12-04")].line() == "2025-12-04,24,0.950000,1,,,0"
    assert rows[day("2025-12-02")].usual_text == rows[day("2025-12-05")].usual_text == "1.000000"


def test_a_day_without_a_usual_level_is_never_far_and_ends_a_run():
    rows = rule(
        {
            "2025-12-01": "1.030000",
            "2025-12-02": "1.025000",
            "2025-12-03": "1.050000",
            "2025-12-04": "1.050000",
            "2025-12-05": "1.025000",
        }
    )
    # Had 3 and 4 December a level, all five days would be one window. 5 December, at 2.5
    # percent, is a run of its own, and no day of it reaches 3 percent.
    assert flagged_days(rows) == [day("2025-12-01"), day("2025-12-02")]


def test_the_last_day_with_only_60_usable_days_in_reach_has_no_usual_level():
    # The last day reaches 60 days back and none forward: 61 days, one of them blocked.
    rows = rule({"2026-03-31": "1.050000"}, blocked=("2026-03-01",))
    assert rows[day("2026-03-31")].line() == "2026-03-31,24,1.050000,1,,,0"
    assert rows[day("2026-03-30")].usual_text == "1.000000"  # 62 days in reach, one blocked


def test_every_day_on_a_side_of_the_step_has_a_usual_level_whatever_its_own_ratio():
    rows = rule({"2026-02-10": ""}, blocked=("2026-02-11",))
    assert rows[day("2026-02-10")].line() == "2026-02-10,10,,0,1.000000,,0"
    assert rows[day("2026-02-11")].line() == "2026-02-11,24,1.000000,0,1.000000,0.000000,0"


def test_a_window_blocks_the_days_of_its_hours_on_the_wall_clock(tmp_path):
    path = tmp_path / "load_quality_flags.csv"
    path.write_bytes(
        b"start_local,end_local,quality,note,source\n"
        b"2026-03-08 02:00,2026-03-08 03:00,suspect,the hour the clock skips,test\n"
        b"2025-11-02 01:00,2025-11-02 02:00,load_shed,the hour the clock shows twice,test\n"
        b"2025-09-10 22:00,2025-09-11 02:00,suspect,across midnight,test\n"
        b"2025-09-20 00:00,2025-09-21 00:00,suspect,ends at midnight,test\n"
        b"2025-10-01 00:00,2025-10-03 00:00,sources_disagree,made by the rule,test\n"
    )
    blocked = compare.blocked_days(build.read_quality_flags(path))
    # The sources_disagree window blocks no day: step 2 of the rule takes only the suspect and
    # load_shed windows.
    assert sorted(blocked) == [
        day("2025-09-10"),
        day("2025-09-11"),
        day("2025-09-20"),
        day("2025-11-02"),
        day("2026-03-08"),
    ]
    rows = rule(blocked=tuple(each.isoformat() for each in blocked))
    assert [each for each, row in rows.items() if not row.eligible] == sorted(blocked)


# config.DISAGREE_START_AT is 3 percent: a ratio at it, above and below a usual level of 1, and
# one a millionth short of it either way.
@pytest.mark.parametrize(
    ("ratio", "window"),
    [("1.030000", True), ("0.970000", True), ("1.029999", False), ("0.970001", False)],
)
def test_a_window_needs_a_day_at_3_percent_or_more(ratio, window):
    row = rule({"2026-02-10": ratio})[day("2026-02-10")]
    assert row.deviation == Fraction(ratio) - 1  # the usual level is exactly 1
    assert row.flagged is window


# The same for config.DISAGREE_EXTEND_AT, 2 percent, on the day after a day at 3 percent.
@pytest.mark.parametrize(
    ("ratio", "joins"),
    [("1.020000", True), ("0.980000", True), ("1.019999", False), ("0.980001", False)],
)
def test_a_day_at_2_percent_or_more_joins_the_window_beside_it(ratio, joins):
    rows = rule({"2026-02-10": "1.030000", "2026-02-11": ratio})
    assert flagged_days(rows) == [day("2026-02-10"), day("2026-02-11")][: 1 + joins]


@pytest.mark.parametrize(
    ("low", "high", "written"),
    [("1.000000", "1.000001", "1.000000"), ("1.000001", "1.000002", "1.000002")],
)
def test_a_usual_level_halfway_between_two_millionths_is_written_with_the_even_one(
    low, high, written
):
    # 62 days, all in reach of one another but the first and the last, the first 31 at
    # `low` and the others at `high`. The median of an even count is the mean of the middle
    # two: exactly half a millionth above `low`.
    days = days_from(day("2026-01-01"), day("2026-03-03"))
    ratios = {each.isoformat(): low if n < 31 else high for n, each in enumerate(days)}
    middle = rule(ratios, first=days[0], last=days[-1])[days[30]]
    assert middle.usual == (Fraction(low) + Fraction(high)) / 2
    assert middle.usual_text == written
    assert middle.deviation == Fraction(low) / middle.usual - 1  # on the unrounded level


def test_days_at_2_percent_before_and_after_a_day_at_3_percent_belong_to_its_window():
    rows = rule(
        {
            "2026-02-10": "0.979000",
            "2026-02-11": "1.031000",
            "2026-02-12": "1.020000",
            "2026-02-13": "1.019000",
        }
    )
    assert flagged_days(rows) == days_from(day("2026-02-10"), day("2026-02-12"))


def test_a_run_without_a_day_at_3_percent_is_no_window():
    rows = rule({"2026-02-10": "1.025000", "2026-02-11": "0.971000", "2026-02-12": "1.029999"})
    assert flagged_days(rows) == []


@pytest.mark.parametrize("gap", ["blocked", "no ratio"])
def test_a_blocked_day_or_one_without_a_deviation_splits_a_run(gap):
    ratios = {"2026-02-10": "1.030000", "2026-02-11": "1.025000", "2026-02-12": "1.025000"}
    assert flagged_days(rule(ratios)) == days_from(day("2026-02-10"), day("2026-02-12"))
    if gap == "no ratio":
        ratios["2026-02-11"] = ""
    rows = rule(ratios, blocked=("2026-02-11",) if gap == "blocked" else ())
    # What is left after the gap has no day at 3 percent of its own.
    assert flagged_days(rows) == [day("2026-02-10")]


def test_the_rule_needs_consecutive_days():
    with pytest.raises(ValueError, match="consecutive calendar days"):
        compare.rule_rows([day("2026-01-01"), day("2026-01-03")], {}, {}, set())


def test_the_table_has_its_header_and_one_line_per_day():
    rows = list(rule({"2026-02-10": "1.030000"}).values())
    lines = compare.table_text(rows).split("\n")
    assert lines[0] == "day,paired_hours,ratio,eligible,usual,deviation,flagged"
    # The header, a line per day, and the empty text that split leaves after the last line end.
    assert lines[-1] == "" and len(lines) == len(rows) + 2
    assert "2026-02-10,24,1.030000,1,1.000000,0.030000,1" in lines


def test_a_window_runs_from_its_first_day_to_the_midnight_after_its_last():
    rows = rule({"2026-02-10": "1.030000", "2026-02-11": "1.020000", "2026-03-01": "0.960000"})
    disagree = compare.disagree_rows(list(rows.values()))
    assert [
        (row["start_local"], row["end_local"], row["quality"], row["source"]) for row in disagree
    ] == [
        ("2026-02-10 00:00", "2026-02-12 00:00", "sources_disagree", config.DISAGREE_SOURCE),
        ("2026-03-01 00:00", "2026-03-02 00:00", "sources_disagree", config.DISAGREE_SOURCE),
    ]


# --- the note of a window ----------------------------------------------------------------------

# The two fixed parts of a note, spelled out here a second time: a change of wording in
# compare.note shows in these tests.
SERIES = "ERCOT's operational series (EIA-930 sub-region NCEN) divided by the archive"
CLOSING = "It is not known which series is right."


def run_of(*figures: tuple[str, str, str]) -> list[compare.Day]:
    """Flagged days in a row from 10 February 2026, each given as (ratio, usual, deviation)."""
    return [
        compare.Day(
            day=day("2026-02-10") + ONE_DAY * n,
            paired_hours=24,
            ratio_text=ratio,
            eligible=True,
            usual=Fraction(usual),
            usual_text=usual,
            deviation=Fraction(deviation),
            deviation_text=deviation,
            flagged=True,
        )
        for n, (ratio, usual, deviation) in enumerate(figures)
    ]


@pytest.mark.parametrize(
    ("figures", "note"),
    [
        pytest.param(
            [("1.034567", "0.998765", "0.035845")],
            f"On this one day {SERIES} has a daily mean of 1.035, against a usual level of 0.999 "
            f"at the time. {CLOSING}",
            id="one day",
        ),
        pytest.param(
            [
                ("1.021000", "1.000100", "0.020898"),
                ("1.035400", "1.000400", "0.034986"),
                ("1.028000", "1.002300", "0.025641"),
            ],
            f"On these 3 days {SERIES} has daily means of 1.021 to 1.035, against a usual level "
            f"of 1.000 to 1.002 at the time. {CLOSING}",
            id="three days",
        ),
        pytest.param(
            [("1.035100", "1.000100", "0.034997"), ("1.034900", "1.000200", "0.034693")],
            f"On these 2 days {SERIES} has daily means of 1.035, against a usual level of 1.000 "
            f"at the time. {CLOSING}",
            id="figures equal to 3 decimals",
        ),
        pytest.param(
            [("0.969000", "1.000000", "-0.031000"), ("1.021000", "1.000000", "0.021000")],
            f"On these 2 days {SERIES} has daily means of 0.969 to 1.021, against a usual level "
            f"of 1.000 at the time; it is below that level on one day and above it on the other. "
            f"{CLOSING}",
            id="two days, one below",
        ),
        pytest.param(
            [
                ("0.969000", "1.000000", "-0.031000"),
                ("0.975000", "1.000000", "-0.025000"),
                ("1.021000", "1.000000", "0.021000"),
            ],
            f"On these 3 days {SERIES} has daily means of 0.969 to 1.021, against a usual level "
            f"of 1.000 at the time; it is below that level on 2 of the days and above it on 1. "
            f"{CLOSING}",
            id="three days, two below",
        ),
        pytest.param(
            # 0.9985, 1.0315 and 1.0005 are ties at 3 decimals, each written with its even
            # neighbour: 0.998, 1.032 and 1.000.
            [("0.998500", "1.031500", "-0.031992"), ("1.031500", "1.000500", "0.030985")],
            f"On these 2 days {SERIES} has daily means of 0.998 to 1.032, against a usual level "
            f"of 1.000 to 1.032 at the time; it is below that level on one day and above it on "
            f"the other. {CLOSING}",
            id="ties at 3 decimals",
        ),
    ],
)
def test_the_note_quotes_the_written_figures_to_3_decimals(figures, note):
    assert compare.note(run_of(*figures)) == note


# --- the flags file ------------------------------------------------------------------------------

# The header of reference/load_quality_flags.csv: the five columns that compare needs
# (compare.FLAG_COLUMNS), in the order in which that file has them.
FLAG_HEADER = ["start_local", "end_local", "quality", "note", "source"]


def window(start: str, end: str, note: str = "made up") -> dict[str, str]:
    """A sources_disagree row as disagree_rows gives it."""
    return {
        "start_local": f"{start} 00:00",
        "end_local": f"{end} 00:00",
        "quality": "sources_disagree",
        "note": note,
        "source": "test",
    }


def test_todays_flags_file_written_and_read_again_gives_the_same_records(tmp_path):
    # The records are what compare compares, whatever the style of the copy at hand (its
    # line ends, its quoting, an empty line at its end): written by the writer and read
    # again they must come back whole, so that nothing of a note is lost on the way.
    records = compare.read_flags(REFERENCE_FLAGS)
    path = tmp_path / "load_quality_flags.csv"
    path.write_bytes(compare.flags_text(records).encode("utf-8"))
    assert compare.read_flags(path) == records


def test_the_flags_file_is_written_with_minimal_quoting_and_lf_line_ends():
    # The writer's style, on records made up for it: a field is quoted only when it holds
    # a comma, a quote (which is doubled) or a line end; every line ends in LF, the last
    # one too and once only, and nothing stands before the header (no byte-order mark).
    records = [
        FLAG_HEADER,
        ["2026-01-10 00:00", "2026-01-11 00:00", "suspect", "Plain words; no comma.", "x"],
        ["2026-01-12 00:00", "2026-01-13 00:00", "suspect", "A comma, and no more.", "x y"],
        ["2026-01-14 00:00", "2026-01-15 00:00", "load_shed", 'A "quote" in it.', ""],
        ["2026-01-16 00:00", "2026-01-17 00:00", "suspect", "Two lines\nin one note.", "x"],
    ]
    assert compare.flags_text(records) == (
        "start_local,end_local,quality,note,source\n"
        "2026-01-10 00:00,2026-01-11 00:00,suspect,Plain words; no comma.,x\n"
        '2026-01-12 00:00,2026-01-13 00:00,suspect,"A comma, and no more.",x y\n'
        '2026-01-14 00:00,2026-01-15 00:00,load_shed,"A ""quote"" in it.",\n'
        '2026-01-16 00:00,2026-01-17 00:00,suspect,"Two lines\nin one note.",x\n'
    )


def test_new_windows_go_before_the_first_hand_set_row_that_starts_later():
    records = [
        FLAG_HEADER,
        ["2026-01-10 00:00", "2026-01-11 00:00", "suspect", "a", "x"],
        ["2026-01-15 00:00", "2026-01-17 00:00", "sources_disagree", "the old window", "y"],
        ["2026-01-20 00:00", "2026-01-21 00:00", "suspect", "the same start", "x"],
        ["2026-04-01 00:00", "2026-04-02 00:00", "load_shed", "b", "x"],
        ["2026-02-01 00:00", "2026-02-02 00:00", "suspect", "appended out of order", "x"],
    ]
    merged = compare.merge_flags(
        records,
        [window("2026-01-20", "2026-01-22", "D1"), window("2026-03-01", "2026-03-02", "D2")],
    )
    # Every hand-set row stays where it was, and the old window goes. D1 starts with "the
    # same start", not later, so it goes after it.
    assert [row[3] for row in merged[1:]] == [
        "a",
        "the same start",
        "D1",
        "D2",
        "b",
        "appended out of order",
    ]
    assert merged[0] == FLAG_HEADER


def test_columns_of_its_own_are_kept_and_the_new_rows_leave_them_empty():
    header = ["quality", "start_local", "end_local", "checked_by", "source", "note"]
    records = [header, ["suspect", "2026-01-10 00:00", "2026-01-11 00:00", "someone", "x", "a"]]
    merged = compare.merge_flags(records, [window("2026-03-01", "2026-03-02")])
    assert merged == [
        header,
        records[1],
        ["sources_disagree", "2026-03-01 00:00", "2026-03-02 00:00", "", "test", "made up"],
    ]


def test_a_flags_file_without_a_source_column_is_refused(tmp_path):
    path = tmp_path / "load_quality_flags.csv"
    path.write_bytes(b"start_local,end_local,quality,note\n2026-01-10 00:00,2026-01-11 00:00,x,a\n")
    with pytest.raises(
        compare.CompareError, match=r"^load_quality_flags.csv: columns \['source'\] are missing"
    ):
        compare.read_flags(path)


def test_the_merged_file_passes_the_builds_own_check(tmp_path):
    records = compare.read_flags(REFERENCE_FLAGS)
    note = 'A note with a comma, a "quote" and a semicolon; nothing else.'
    # A made-up window in 2027, after every row of the file, so it is the last row. It takes
    # the place of the file's own sources_disagree rows (23 of its 30 rows as shipped).
    merged = compare.merge_flags(records, [window("2027-01-01", "2027-01-03", note)])
    path = tmp_path / "load_quality_flags.csv"
    path.write_bytes(compare.flags_text(merged).encode())
    flags = build.read_quality_flags(path)
    assert flags["note"].iloc[-1] == note
    assert len(flags) == len(merged) - 1  # every row but the header
    assert (flags["quality"] == "sources_disagree").sum() == 1  # the old windows went


def test_a_copy_with_crlf_and_a_byte_order_mark_holds_the_same_records(tmp_path):
    path = tmp_path / "load_quality_flags.csv"
    path.write_bytes(BOM + normalised(REFERENCE_FLAGS).replace("\n", "\r\n").encode() + b"\r\n")
    assert compare.read_flags(path) == compare.read_flags(REFERENCE_FLAGS)


# --- compare: a project folder of its own --------------------------------------------------------
# From here on the hourly series are made up (see Sources) and so is the project folder (see
# root). Day n after START has the ratio 1 + n millionths: 1.000000 on 1 January 2026,
# 1.000139 on 20 May (day 139) and 1.000150 on 31 May (day 150). The median of days in a row
# is then the ratio of the middle day, or halfway between the middle two, so every usual
# level and deviation that a test expects can be counted off by hand. Three days stand apart:
# 1 and 2 March, which Sources sets high, and 10 February, which BASE_FLAGS blocks.

START, END = date(2026, 1, 1), date(2026, 5, 31)  # 151 days, all after the step
# Made up: with the archive at this value in every hour, EIA's value in MW is the ratio in
# millionths.
ARCHIVE_MW = 1_000_000.0
# The flags file that the made-up project starts with: two hand-set windows. The first has
# the times of the load_shed window of February 2021 in reference/load_quality_flags.csv,
# years before the series, and blocks none of its days. The second blocks 10 February 2026,
# and the comma in its note gives the file a quoted field.
BASE_FLAGS = (
    b"start_local,end_local,quality,note,source\n"
    b"2021-02-15 01:00,2021-02-19 11:00,load_shed,Made up for the test.,nobody\n"
    b'2026-02-10 10:00,2026-02-10 12:00,suspect,"Made up, for the test.",nobody\n'
)
# How the last line of a report of `uv run dfwload compare` (without --from-table) ends when
# something changed and a write would not be refused.
VERDICT = "`uv run dfwload compare --write` replaces both files"


@pytest.fixture
def root(tmp_path, monkeypatch) -> Path:
    """A project folder of its own, with an empty reference/ and no data/ yet."""
    data, reference = tmp_path / "data", tmp_path / "reference"
    paths = {
        "PROJECT_ROOT": tmp_path,
        "DATA_DIR": data,
        "RAW_DIR": data / "raw",
        "MANIFEST_JSON": data / "raw" / "manifest.json",
        "RAW_ERCOT_DIR": data / "raw" / "ercot",
        "RAW_EIA_DIR": data / "raw" / "eia",
        "REFERENCE_PREVIOUS_DIR": data / "reference_previous",
        "REFERENCE_DIR": reference,
        "QUALITY_FLAGS_CSV": reference / "load_quality_flags.csv",
        "ARCHIVE_VS_OPERATIONAL_CSV": reference / "archive_vs_operational_daily.csv",
    }
    # config works its paths out once, when it is imported, so each one is moved by name:
    # moving PROJECT_ROOT alone would leave the others in the real project. These are every
    # path that compare.py takes from config, and the folders that the tests look into.
    # monkeypatch puts them all back when the test ends.
    for name, path in paths.items():
        monkeypatch.setattr(config, name, path)
    reference.mkdir()
    return tmp_path


def ramp(first: str, last: str) -> pd.Series:
    """EIA's values on the local days first to last: 1,000,000 MW plus n on day n after START."""
    hours = local_hours(first, last)
    after_start = [(each - START).days for each in hours.tz_convert(config.LOCAL_TZ).date]
    return pd.Series(ARCHIVE_MW + np.array(after_start, dtype="float64"), index=hours)


class Sources:
    """Made-up hourly series in place of what compare reads from data/raw.

    The archive is 1,000,000 MW in every hour, so EIA's value in MW is the day's ratio in
    millionths. The ratio rises by one millionth a day from 1.000000 on START, so that a
    usual level moves whenever a ratio that counts towards it moves across it. 1 and 2
    March 2026 are 3.5 and 2.5 percent up: one window of sources_disagree.
    """

    def __init__(self, monkeypatch):
        self.archive = pd.Series(ARCHIVE_MW, index=local_hours(START.isoformat(), END.isoformat()))
        self.operational = ramp(START.isoformat(), END.isoformat())
        self.set_ratio("2026-03-01", "1.035000")
        self.set_ratio("2026-03-02", "1.025000")
        # compare gets its two series from these two calls and from nowhere else. The stand-ins
        # give the series as they are when compare asks, so a test can change them between runs.
        monkeypatch.setattr(eia, "read_operational", lambda folder=None: self.operational)
        monkeypatch.setattr(build, "build_load", self.load)

    def load(self, log=print) -> pd.DataFrame:
        """build.build_load, as far as compare reads it."""
        return pd.DataFrame({"ts_utc": self.archive.index, "north_central": self.archive.values})

    def set_ratio(self, first: str, text: str, last: str | None = None) -> None:
        """EIA's values from day `first` to day `last` (or `first`) at the ratio `text`."""
        # A whole number of MW, which a float holds exactly: over the archive's 1,000,000 MW
        # every hourly ratio of the day, and so their mean, is exactly `text`.
        self.operational.loc[local_hours(first, last or first)] = float(Decimal(text) * 10**6)

    def extend(self, last: str) -> None:
        """Both series go on, still rising, to the end of the day `last`."""
        first = (END + ONE_DAY).isoformat()
        more = pd.Series(ARCHIVE_MW, index=local_hours(first, last))
        self.archive = pd.concat([self.archive, more])
        self.operational = pd.concat([self.operational, ramp(first, last)])

    def cut(self, last_hour: str) -> None:
        """Both series stop after the hour that starts at `last_hour`, Central time."""
        self.archive = self.archive[self.archive.index <= central(last_hour)]
        self.operational = self.operational[self.operational.index <= central(last_hour)]


@pytest.fixture
def sources(root, monkeypatch) -> Sources:
    """The made-up series, and the two reference files that compare --write makes of them.

    reference/ then holds a table of 151 days and a flags file of three windows: the two
    of BASE_FLAGS and the one that the rule makes, 1 and 2 March 2026.
    """
    config.QUALITY_FLAGS_CSV.write_bytes(BASE_FLAGS)
    made = Sources(monkeypatch)
    compare.compare(write=True, log=lambda line: None)
    # That write kept the flags file it replaced. The folder goes, so that a test starts with
    # nothing kept; data/ itself stays, empty.
    shutil.rmtree(config.REFERENCE_PREVIOUS_DIR)
    return made


def run(**options) -> tuple[compare.Outcome, list[str]]:
    """compare.compare with `options`: what it found, and the lines of its report in order."""
    lines: list[str] = []
    outcome = compare.compare(log=lines.append, **options)
    return outcome, lines


def reference_files() -> dict[str, bytes]:
    """Every file in reference/, by name, with its bytes."""
    return {path.name: path.read_bytes() for path in config.REFERENCE_DIR.iterdir()}


# The first three lines of a report on the made-up series as Sources first has them: where
# each input comes from, and where the comparison ends. They say "no files found" because
# data/raw holds no file here: the series come from the stand-ins. What the report found
# comes after them, from lines[3] on (from lines[2] on with --from-table, which has two
# lines on its inputs).
INPUT_LINES = [
    "archive: data/raw/ercot, 2026-01-01 00:00 to 2026-05-31 23:00 Central; no files found",
    "operational: data/raw/eia, 2026-01-01 00:00 to 2026-05-31 23:00 Central; no files found",
    "the comparison runs from 2026-01-01 to 2026-05-31 (151 days); it ends where both series end",
]


def test_a_missing_table_is_made_whole_from_data_raw(root, monkeypatch):
    config.QUALITY_FLAGS_CSV.write_bytes(BASE_FLAGS)
    Sources(monkeypatch)
    outcome, lines = run()
    assert outcome.new_days == tuple(days_from(START, END))
    assert lines == [
        *INPUT_LINES,
        # 151 ratios: 1 and 2 March are high, so the median is 1 + 77 millionths. February
        # and April have an even number of days, so theirs ends on half a millionth.
        "new days: 151 days, 2026-01-01 to 2026-05-31; their median ratio is 1.000077 (by "
        "month: 2026-01 1.000015, 2026-02 1.000044, 2026-03 1.000076, 2026-04 1.000104, "
        "2026-05 1.000135)",
        "windows: 1 added, 0 removed, 0 with the same days and another text",
        "  added 2026-03-01 to 2026-03-02",
        f"151 new days, 0 revised days, 1 window changed: {VERDICT}",
    ]
    # Two days would be flagged that no table had flagged, but there was no table: nothing
    # that a test pins can be said to have moved.
    assert not outcome.pinned_moved
    assert not config.ARCHIVE_VS_OPERATIONAL_CSV.exists()

    outcome, lines = run(write=True)
    assert outcome.written
    # The line on the write is the fourth from the end: after it come what to run next and the
    # two lines on the inputs, said again.
    assert lines[-4] == (
        "wrote reference/archive_vs_operational_daily.csv and reference/load_quality_flags.csv "
        "(151 new days, 0 revised days, 1 window changed); the previous load_quality_flags.csv "
        "is in data/reference_previous/; there was no archive_vs_operational_daily.csv before "
        "this write"
    )
    kept = {path.name: path.read_bytes() for path in config.REFERENCE_PREVIOUS_DIR.iterdir()}
    assert kept == {"load_quality_flags.csv": BASE_FLAGS}
    written = config.QUALITY_FLAGS_CSV.read_bytes()
    assert written.startswith(BASE_FLAGS)
    assert compare.read_flags(config.QUALITY_FLAGS_CSV)[-1] == [
        "2026-03-01 00:00",
        "2026-03-03 00:00",
        "sources_disagree",
        f"On these 2 days {SERIES} has daily means of 1.025 to 1.035, against a usual level of "
        f"1.000 at the time. {CLOSING}",
        config.DISAGREE_SOURCE,
    ]
    table = config.ARCHIVE_VS_OPERATIONAL_CSV.read_bytes().decode()
    # 1 March: the median of 119 ratios, 1 January to 30 April less the blocked 10 February.
    assert "\n2026-03-01,24,1.035000,1,1.000062,0.034936,1\n" in table
    # 10 February: inside the suspect window. Its usual level, the mean of 1.000050 and
    # 1.000051, is written with the even neighbour.
    assert "\n2026-02-10,24,1.000040,0,1.000050,-0.000010,0\n" in table


def test_nothing_changed_is_up_to_date_and_a_write_writes_nothing(sources):
    before = reference_files()
    outcome, lines = run()
    assert outcome == compare.Outcome(up_to_date=True)
    assert lines == [*INPUT_LINES, "up to date"]
    outcome, lines = run(write=True)
    assert not outcome.written and lines == [*INPUT_LINES, "nothing to change; nothing was written"]
    assert reference_files() == before
    assert not config.REFERENCE_PREVIOUS_DIR.exists()


# Made-up files for data/raw, and what data/raw/manifest.json says of them. A file is named
# as the manifest names it, by its path under data/raw. The name of the ERCOT file and its
# Last-Modified date are those of ERCOT's real file of 2026 (posted on 6 November 2026), as
# data/raw/manifest.json records them for the copy fetched on 4 December 2026. The time at
# which EIA's file was fetched is made up, in the form in which the downloader writes it.
RAW_FILE = b"made up"
ERCOT_2026 = "ercot/2026/Native_Load_2026.zip"
ERCOT_ENTRY = {"last_modified": "Fri, 06 Nov 2026 19:50:00 GMT"}
EIA_ENTRY = {"fetched_at_utc": "2026-12-01T10:00:00Z"}
# What the downloader records of a file besides its dates: enough to tell another file.
AS_FETCHED = {"bytes": len(RAW_FILE), "sha256": hashlib.sha256(RAW_FILE).hexdigest()}


def eia_file(half: str) -> str:
    """How the manifest names EIA's file of a half-year such as 2026_Jan_Jun."""
    return f"eia/{half}/EIA930_SUBREGION_{half}.csv.gz"


def put_in_data_raw(files: dict[str, dict | None]) -> None:
    """Made-up files in data/raw, each with the manifest entry given, or with none for None.

    compare reads no series from them here (see Sources): only where they are, what the
    manifest says of them, and whether they are still the bytes it recorded.
    """
    for name in files:
        (config.RAW_DIR / name).parent.mkdir(parents=True, exist_ok=True)
        (config.RAW_DIR / name).write_bytes(RAW_FILE)
    entries = {name: entry for name, entry in files.items() if entry}
    config.MANIFEST_JSON.write_bytes(json.dumps(entries).encode())


def test_the_inputs_are_dated_from_the_manifest(sources):
    put_in_data_raw(
        {
            ERCOT_2026: ERCOT_ENTRY,
            "ercot/2011/before_the_first_year.zip": {
                "last_modified": "Mon, 02 Jan 2012 10:00:00 GMT"
            },
            eia_file("2026_Jan_Jun"): EIA_ENTRY,
            eia_file("2025_Jul_Dec"): None,  # not in the manifest
            "eia/notes/read_me.txt": None,  # not a half-year folder
        }
    )
    sources.extend("2026-06-05")
    sources.archive = sources.archive[sources.archive.index < central("2026-06-01 00:00")]
    _, lines = run()
    # The folder of 2011 is before config.FIRST_YEAR and the notes folder is no half-year, so
    # neither is dated or named. EIA's values go on to 5 June; the archive still ends with May.
    assert lines[:3] == [
        "archive: data/raw/ercot, 2026-01-01 00:00 to 2026-05-31 23:00 Central; ERCOT's files "
        "last modified 2026-11-06",
        "operational: data/raw/eia, 2026-01-01 00:00 to 2026-06-05 23:00 Central; fetched "
        "2026-12-01 10:00 UTC; no manifest entry for "
        "eia/2025_Jul_Dec/EIA930_SUBREGION_2025_Jul_Dec.csv.gz",
        "the comparison runs from 2026-01-01 to 2026-05-31 (151 days); it ends where the archive "
        "ends",
    ]


def test_a_manifest_that_cannot_be_read_is_said_once_on_a_line_of_its_own(sources):
    put_in_data_raw({ERCOT_2026: ERCOT_ENTRY, eia_file("2026_Jan_Jun"): EIA_ENTRY})
    config.MANIFEST_JSON.write_bytes(b"not JSON")
    sources.set_ratio("2026-05-20", "1.001000")
    outcome, lines = run(write=True)
    assert outcome.written
    # The two lines on the inputs do without their dates. The reason is given once, after
    # them, and without the downloader's advice to delete the manifest and fetch everything
    # again, which would stand between the reason and the two closing brackets.
    assert lines[:2] == [
        "archive: data/raw/ercot, 2026-01-01 00:00 to 2026-05-31 23:00 Central",
        "operational: data/raw/eia, 2026-01-01 00:00 to 2026-05-31 23:00 Central",
    ]
    assert lines[2].startswith(
        f"the manifest cannot be read ({config.MANIFEST_JSON}: not valid JSON (Expecting value"
    )
    assert lines[2].endswith(
        ")), so the dates of the files are not known, nor whether a file has changed since it "
        "was fetched"
    )
    assert [line for line in lines if "manifest" in line] == [lines[2]] * 2
    assert lines[-3:] == lines[:3]  # the inputs behind the files just written, said again


@pytest.mark.parametrize(
    ("entry", "on_disk", "changed"),
    [
        (AS_FETCHED, RAW_FILE, False),
        (AS_FETCHED, b"MADE UP", True),  # the same size: only the hash tells
        ({"bytes": len(RAW_FILE)}, b"made", True),  # an entry without a hash: the size tells
        ({"sha256": AS_FETCHED["sha256"]}, b"made", True),
        ({}, b"made", False),  # an entry that records neither says nothing
    ],
    ids=["as fetched", "other bytes", "another size", "another hash", "nothing recorded"],
)
def test_a_file_that_changed_on_disk_since_it_was_fetched_is_named(
    sources, entry, on_disk, changed
):
    name = eia_file("2026_Jan_Jun")
    put_in_data_raw(
        {
            ERCOT_2026: ERCOT_ENTRY | AS_FETCHED,
            eia_file("2025_Jul_Dec"): EIA_ENTRY | AS_FETCHED,
            name: EIA_ENTRY | entry,
        }
    )
    (config.RAW_DIR / name).write_bytes(on_disk)
    sources.set_ratio("2026-05-20", "1.001000")
    _, lines = run()
    said = f"; changed on disk since it was fetched: {name}" if changed else ""
    assert lines[:2] == [
        "archive: data/raw/ercot, 2026-01-01 00:00 to 2026-05-31 23:00 Central; ERCOT's files "
        "last modified 2026-11-06",
        "operational: data/raw/eia, 2026-01-01 00:00 to 2026-05-31 23:00 Central; fetched "
        f"2026-12-01 10:00 UTC{said}",
    ]
    # A day that differs is then not put down to EIA or ERCOT alone.
    cause = "EIA or ERCOT revised their data"
    if changed:
        cause = (
            f"files in data/raw changed on disk since they were fetched (named above), or {cause}"
        )
    assert lines[3] == (
        "revised data: 1 day with other paired hours or another ratio (by month: 2026-05 1): "
        f"{cause}"
    )


def test_a_changed_file_of_the_archive_counts_too_and_many_are_not_all_named(sources):
    halves = [f"{year}_{half}" for year in range(2022, 2026) for half in ("Jan_Jun", "Jul_Dec")]
    put_in_data_raw(
        {
            ERCOT_2026: ERCOT_ENTRY | AS_FETCHED,
            **{eia_file(half): EIA_ENTRY | AS_FETCHED for half in halves},
        }
    )
    (config.RAW_DIR / ERCOT_2026).write_bytes(b"cut short")
    for half in halves[:-1]:  # seven of the eight
        (config.RAW_DIR / eia_file(half)).write_bytes(b"edited!")
    sources.set_ratio("2026-05-20", "1.001000")
    _, lines = run()
    # One line of the report names five files at most (compare._SHOWN); the rest are counted.
    assert lines[0].endswith(
        f"; ERCOT's files last modified 2026-11-06; changed on disk since it was fetched: "
        f"{ERCOT_2026}"
    )
    assert lines[1].endswith(
        "; fetched 2026-12-01 10:00 UTC; changed on disk since they were fetched: "
        + ", ".join(eia_file(half) for half in halves[:5])
        + " and 2 more"
    )

    # The archive's file alone is enough for the line on the revised days to say so.
    for half in halves:
        (config.RAW_DIR / eia_file(half)).write_bytes(RAW_FILE)
    _, lines = run()
    assert lines[1].endswith("; fetched 2026-12-01 10:00 UTC")
    assert lines[3].endswith(
        ": files in data/raw changed on disk since they were fetched (named above), or EIA or "
        "ERCOT revised their data"
    )


# The cause of revised days when the manifest cannot tell whether a file changed on disk.
NOT_KNOWN = (
    "files in data/raw may have changed on disk since they were fetched (that is not known: see "
    "above), or EIA or ERCOT revised their data"
)


@pytest.mark.parametrize(
    ("manifest", "cause"),
    [
        ("not listing one file", NOT_KNOWN),
        ("not listing the archive's file", NOT_KNOWN),
        ("missing", NOT_KNOWN),
        ("not JSON", NOT_KNOWN),
        # A file that is known to have changed is named, whatever is not known of another.
        (
            "not listing one file, and another changed",
            "files in data/raw changed on disk since they were fetched (named above), or EIA or "
            "ERCOT revised their data",
        ),
    ],
)
def test_revised_days_are_not_put_down_to_eia_or_ercot_alone_when_the_manifest_cannot_tell(
    sources, manifest, cause
):
    entries = {
        ERCOT_2026: ERCOT_ENTRY | AS_FETCHED,
        eia_file("2025_Jul_Dec"): EIA_ENTRY | AS_FETCHED,
        eia_file("2026_Jan_Jun"): None,  # not in the manifest: put there by hand, say
    }
    if manifest == "not listing the archive's file":  # every one of EIA's files listed
        entries |= {ERCOT_2026: None, eia_file("2026_Jan_Jun"): EIA_ENTRY | AS_FETCHED}
    put_in_data_raw(entries)
    if manifest == "missing":
        config.MANIFEST_JSON.unlink()
    elif manifest == "not JSON":
        config.MANIFEST_JSON.write_bytes(b"not JSON")
    elif manifest.endswith("another changed"):
        (config.RAW_DIR / ERCOT_2026).write_bytes(b"cut short")
    sources.set_ratio("2026-05-20", "1.001000")
    _, lines = run()
    # The lines above it say why the manifest cannot tell, and the line on the revised day
    # sends the reader there.
    said = ("no manifest entry for", "the manifest cannot be read")
    assert any(text in line for text in said for line in lines[:3])
    assert [line for line in lines if line.startswith("revised data: ")] == [
        "revised data: 1 day with other paired hours or another ratio (by month: 2026-05 1): "
        + cause
    ]


def test_a_file_recorded_without_a_date_is_still_known_to_be_as_fetched(sources):
    # Its size and its hash are what tell whether it changed; the date only dates it.
    put_in_data_raw(
        {
            ERCOT_2026: ERCOT_ENTRY | AS_FETCHED,
            eia_file("2025_Jul_Dec"): EIA_ENTRY | AS_FETCHED,
            eia_file("2026_Jan_Jun"): AS_FETCHED,
        }
    )
    sources.set_ratio("2026-05-20", "1.001000")
    _, lines = run()
    assert lines[1].endswith(f"; no fetched_at_utc recorded for {eia_file('2026_Jan_Jun')}")
    assert lines[3] == (
        "revised data: 1 day with other paired hours or another ratio (by month: 2026-05 1): EIA "
        "or ERCOT revised their data"
    )


# The line on the days that keep their inputs and their eligibility and have another usual
# level because a day in their reach changed; {days} stands for how many and from when to when.
KNOCK_ON = (
    "knock-on: {days} with the same inputs and eligibility have another usual level or "
    "deviation (expected within 60 days of a new or revised day, or of one whose eligibility "
    "changed)"
)
# The same line for one such day, which {day} stands for.
KNOCK_ON_OF_ONE_DAY = (
    "knock-on: 1 day ({day}) with the same inputs and eligibility has another usual level or "
    "deviation (expected within 60 days of a new or revised day, or of one whose eligibility "
    "changed)"
)


def on_usual_levels(lines: list[str]) -> list[str]:
    """What a report says of the days that keep their inputs and have another usual level.

    Either that a day in their reach changed (the knock-on line), or that none did.
    """
    return [line for line in lines if line.startswith(("knock-on: ", "unexplained: "))]


def test_new_days_are_set_beside_the_last_usual_level_and_move_no_pinned_figure(sources):
    sources.extend("2026-06-10")
    outcome, lines = run()
    assert outcome.new_days == tuple(days_from(day("2026-06-01"), day("2026-06-10")))
    # Ten days of one month: the median of them all is the median by month too. They are days
    # 151 to 160, so it is 1.0001555, written with the even neighbour. The last day of the
    # table reaches back over days 90 to 150, and its usual level is the ratio of day 120.
    assert lines[3] == (
        "new days: 10 days, 2026-06-01 to 2026-06-10; their median ratio is 1.000156, against a "
        "usual level of 1.000120 on 2026-05-31, the last day of the current table (a new step in "
        "the ratio would show here)"
    )
    # The new days are in reach of the last 60 days of the table only, and they are the
    # cause that the report gives for the usual levels that move there.
    knock_on = outcome.knock_on
    assert knock_on and knock_on[0] >= day("2026-04-02")
    assert on_usual_levels(lines) == [
        KNOCK_ON.format(days=f"{len(knock_on)} days from {knock_on[0]} to 2026-05-31")
    ]
    assert not outcome.pinned_moved and not said_of_pinned_figures(lines)
    assert lines[-1] == f"10 new days, 0 revised days, 0 windows changed: {VERDICT}"


def test_the_medians_by_month_of_many_new_days_are_those_of_the_last_five_months(root, monkeypatch):
    config.QUALITY_FLAGS_CSV.write_bytes(BASE_FLAGS)
    Sources(monkeypatch).extend("2026-07-31")
    _, lines = run()
    # A step in the ratio late among the new days hardly moves the median of them all, but
    # it does move that of its month. June has 30 days: 1 + 165.5 millionths, written even.
    # Of all 212 ratios the middle two are 1.000107 and 1.000108, written even as well.
    assert lines[3] == (
        "new days: 212 days, 2026-01-01 to 2026-07-31; their median ratio is 1.000108 (by "
        "month, the last 5 of 7: 2026-03 1.000076, 2026-04 1.000104, 2026-05 1.000135, 2026-06 "
        "1.000166, 2026-07 1.000196)"
    )


def test_new_days_are_set_beside_the_last_usual_level_that_the_table_has(sources):
    # A suspect window 21 days before the end leaves the last day 60 usable days in its
    # reach, one too few for a usual level. The day before it reaches one day further: its
    # level is the middle one of the 61 ratios of days 89 to 150 less 10 May (day 129), the
    # ratio of day 119.
    with config.QUALITY_FLAGS_CSV.open("ab") as flags:
        flags.write(b"2026-05-10 00:00,2026-05-11 00:00,suspect,Made up as well.,nobody\n")
    assert run(from_table=True, write=True)[0].written
    table = normalised(config.ARCHIVE_VS_OPERATIONAL_CSV).splitlines()
    assert table[-1] == "2026-05-31,24,1.000150,1,,,0"
    assert table[-2].startswith("2026-05-30,24,1.000149,1,1.000119,")
    sources.extend("2026-06-10")
    _, lines = run()
    assert lines[3] == (
        "new days: 10 days, 2026-06-01 to 2026-06-10; their median ratio is 1.000156, against a "
        "usual level of 1.000119 on 2026-05-30, the last day of the current table that has one "
        "(a new step in the ratio would show here)"
    )


def test_new_days_beside_a_table_without_any_usual_level_say_so(sources):
    whole = sources.archive, sources.operational
    sources.cut("2026-02-15 23:00")
    assert run(write=True, force=True)[0].written  # 46 days: too few for any usual level
    sources.archive, sources.operational = whole
    _, lines = run()
    assert lines[3].startswith("new days: 105 days, 2026-02-16 to 2026-05-31; their median ratio ")
    assert lines[3].endswith("); the current table has no usual level to set it against")


def series_over(sources: Sources, first: str, last: str) -> None:
    """Put both made-up series on the days `first` to `last`, which may lie before START.

    The ratio still rises by one millionth a day and is 1.000000 on START, so 2 December
    2025, the last day before the step, is at 0.999970. No day is at 2 percent or more.
    """
    sources.archive = pd.Series(ARCHIVE_MW, index=local_hours(first, last))
    sources.operational = ramp(first, last)


# How the line on the new days ends when the table has a usual level to set them against.
NEW_STEP = " (a new step in the ratio would show here)"


def test_new_days_after_the_step_are_not_set_against_a_usual_level_from_before_it(sources):
    # The table is forced to end on 20 December 2025: its 16 days after the step are too
    # few for a usual level there, so the last day that has one is 2 December, before the
    # step. The ratio is known to step between that day and the days that come back.
    series_over(sources, "2025-09-01", "2026-05-31")
    assert run(write=True)[0].written
    sources.cut("2025-12-20 23:00")
    assert run(write=True, force=True)[0].written
    table = normalised(config.ARCHIVE_VS_OPERATIONAL_CSV).splitlines()
    assert table[-1] == "2025-12-20,24,0.999988,1,,,0"
    assert [row for row in table if row.split(",")[4]][-1].startswith("2025-12-02,24,0.999970,1,")
    series_over(sources, "2025-09-01", "2026-05-31")
    outcome, lines = run()
    assert outcome.new_days == tuple(days_from(day("2025-12-21"), END))
    # The 162 new ratios rise from 0.999989 to 1.000150, and the middle two are 1.000069 and
    # 1.000070. series_over sets no day high, so the median of March is the ratio of its
    # middle day, 1.000074, and not the 1.000076 of the tests above.
    assert lines[3] == (
        "new days: 162 days, 2025-12-21 to 2026-05-31; their median ratio is 1.000070 (by "
        "month, the last 5 of 6: 2026-01 1.000015, 2026-02 1.000044, 2026-03 1.000074, 2026-04 "
        "1.000104, 2026-05 1.000135); the current table has no usual level after the step of "
        "December 2025 to set it against"
    )


@pytest.mark.parametrize(
    ("table", "series", "ending"),
    [
        (
            # The table ends before the step and the new days go across it.
            ("2025-09-01", "2025-11-20"),
            ("2025-09-01", "2026-05-31"),
            "; the current table has no usual level after the step of December 2025 to set it "
            "against",
        ),
        (
            # New days before a table whose 13 days before the step have no usual level.
            ("2025-11-20", "2026-05-31"),
            ("2025-09-01", "2026-05-31"),
            "; the current table has no usual level before the step of December 2025 to set it "
            "against",
        ),
        (
            # New days before a table with usual levels on both sides of the step: the level
            # of 2 December, the median of 3 October to 2 December, is on their side.
            ("2025-09-01", "2026-05-31"),
            ("2025-08-01", "2026-05-31"),
            ", against a usual level of 0.999940 on 2025-12-02, the last day of the current "
            f"table before the step of December 2025 that has one{NEW_STEP}",
        ),
        (
            # The new days are the two days of the step, which lie on neither side of it.
            ("2025-09-01", "2025-12-02"),
            ("2025-09-01", "2025-12-04"),
            "; the last of them is on neither side of the step of December 2025, so the "
            "current table has no usual level to set it against",
        ),
        (
            # Table and new days before the step: as for a table that ends after it. The
            # level of 20 November is the median of 21 September to 20 November.
            ("2025-09-01", "2025-11-20"),
            ("2025-09-01", "2025-12-02"),
            ", against a usual level of 0.999928 on 2025-11-20, the last day of the current "
            f"table{NEW_STEP}",
        ),
    ],
    ids=[
        "across the step",
        "before a table without a level before the step",
        "before a table with levels on both sides",
        "the two days of the step",
        "before the step",
    ],
)
def test_new_days_are_set_against_a_usual_level_on_their_own_side_of_the_step(
    root, monkeypatch, table, series, ending
):
    config.QUALITY_FLAGS_CSV.write_bytes(BASE_FLAGS)
    made = Sources(monkeypatch)
    series_over(made, *table)
    assert run(write=True)[0].written
    series_over(made, *series)
    outcome, lines = run()
    assert outcome.new_days and not outcome.removed_days
    said = [line for line in lines if line.startswith("new days: ")]
    assert len(said) == 1 and said[0].endswith(ending)
    # Without a level on their side, the line does not speak of a new step either.
    assert said[0].endswith(NEW_STEP) is ending.endswith(NEW_STEP)


def test_a_revised_day_is_shown_with_its_old_and_new_figures(sources):
    sources.set_ratio("2026-05-20", "1.001000")  # above every usual level in its reach
    outcome, lines = run()
    assert outcome.revised_days == (day("2026-05-20"),)
    assert outcome.knock_on == () and not outcome.pinned_moved
    assert lines[3:] == [
        "revised data: 1 day with other paired hours or another ratio (by month: 2026-05 1): EIA "
        "or ERCOT revised their data",
        "  2026-05-20: 24 hours, ratio 1.000139 -> 24 hours, ratio 1.001000",
        "  largest ratio change: 2026-05-20, 1.000139 -> 1.001000 (+0.000861)",
        f"0 new days, 1 revised day, 0 windows changed: {VERDICT}",
    ]


def test_many_revised_days_are_counted_by_month_and_the_first_five_shown(sources):
    sources.set_ratio("2026-04-28", "1.000500", last="2026-05-03")
    outcome, lines = run()
    assert len(outcome.revised_days) == 6
    first = lines.index(
        "revised data: 6 days with other paired hours or another ratio (by month: 2026-04 3, "
        "2026-05 3): EIA or ERCOT revised their data"
    )
    assert lines[first + 1 : first + 9] == [
        "  2026-04-28: 24 hours, ratio 1.000117 -> 24 hours, ratio 1.000500",
        "  2026-04-29: 24 hours, ratio 1.000118 -> 24 hours, ratio 1.000500",
        "  2026-04-30: 24 hours, ratio 1.000119 -> 24 hours, ratio 1.000500",
        "  2026-05-01: 24 hours, ratio 1.000120 -> 24 hours, ratio 1.000500",
        "  2026-05-02: 24 hours, ratio 1.000121 -> 24 hours, ratio 1.000500",
        "  and 1 more",
        # All six count, not the five shown. The median of the old ratios is halfway between
        # 1.000119 and 1.000120, written with the even one; the change is that of the two
        # figures as written.
        "  median ratio of the revised days: 1.000120 -> 1.000500 (+0.000380)",
        "  largest ratio change: 2026-04-28, 1.000117 -> 1.000500 (+0.000383)",
    ]


def test_a_revision_that_lowers_the_ratios_shows_in_the_median_with_its_sign(sources):
    sources.set_ratio("2026-05-19", "0.999000", last="2026-05-20")
    sources.operational.loc[local_hours("2026-05-21", "2026-05-21")[4:]] = np.nan  # 4 hours left
    _, lines = run()
    # 21 May loses its ratio, so it has no part in the median or in the largest change.
    assert lines[4:9] == [
        "  2026-05-19: 24 hours, ratio 1.000138 -> 24 hours, ratio 0.999000",
        "  2026-05-20: 24 hours, ratio 1.000139 -> 24 hours, ratio 0.999000",
        "  2026-05-21: 24 hours, ratio 1.000140 -> 4 hours, ratio none",
        "  median ratio of the revised days: 1.000138 -> 0.999000 (-0.001138)",
        "  largest ratio change: 2026-05-20, 1.000139 -> 0.999000 (-0.001139)",
    ]


# --- the figures that tests/test_data_integrity.py pins ------------------------------------------
# Which days up to 1 September 2026 are flagged, and that this day itself is not far from
# its usual level. Every day of the series as Sources makes it is before it, so there any
# day that becomes flagged, or stops being so, moves a pinned figure; the tests that need
# later days extend the series to 30 November 2026.
# The day is compare._PINNED_UNTIL. It lies 60 days before 31 October 2026, the last day of
# the table as shipped, so days that come after that table are out of reach of every day up
# to it. DETAILS.md names the pinned figures under "reference/archive_vs_operational_daily.csv".

# The tests that the paragraph names and what each pins, as compare._PINNED_TESTS has them.
# A test below holds the two texts equal and looks for the three tests under those names.
# 2023-02-06 23:00 is the last hour of the sources_disagree window of 4 to 6 February 2023
# in reference/load_quality_flags.csv, and 2012-2025 are the finished years of the data.
PINNED_TESTS = (
    "test_the_flagged_days_and_windows_up_to_1_september_2026 (the flagged days and windows up "
    "to 2026-09-01), test_flagged_periods_carry_their_quality_code (the hour 2023-02-06 23:00) "
    "and test_hours_per_quality_code_in_the_finished_years (the hours per quality code in "
    "2012-2025)"
)


# How the paragraph says that 1 September 2026 starts or stops being far from its usual
# level. Both name both conditions, as the day can start or stop being usable as well.
FAR = "2026-09-01 would be usable and 2 percent or more from its usual level"
NOT_FAR = "2026-09-01 would no longer be both usable and 2 percent or more from its usual level"
# What the paragraph adds when the day becomes far: new values are then not all that the
# first of the tests needs.
ANOTHER_DAY = (
    " The first of them counts the days up to 2026-09-01 because that day is not far from its "
    "usual level: once it is, the test needs another day to count up to, and its failure "
    "message says so."
)


def pinned(
    moves: str,
    command: str = "uv run dfwload compare",
    *,
    another_day: bool = False,
    written: bool = False,
) -> str:
    """The paragraph of the report on the pinned figures that a write would move.

    With `another_day` it ends with the sentence for 1 September 2026 becoming far. With
    `written` it is the paragraph that a forced write of a shorter table logs once the
    files are in: only the build is then left to run before the tests.
    """
    after = "`uv run dfwload build`"
    if not written:
        after = f"`{command} --write` and {after}"
    return (
        f"Pinned figures move: {moves}. In tests/test_data_integrity.py, {PINNED_TESTS} pin "
        f"figures of those days: the ones that fail after {after} will need new values."
        f"{ANOTHER_DAY if another_day else ''}"
    )


def said_of_pinned_figures(lines: list[str]) -> list[str]:
    """The lines of a report that name tests/test_data_integrity.py.

    That is the paragraph on the pinned figures (see pinned) or, after a forced write of a
    shorter table, the line on the tests of the table as shipped (SHIPPED_TABLE_TESTS).
    """
    return [line for line in lines if "tests/test_data_integrity.py" in line]


def row_of(day_text: str) -> str:
    """The line that the daily table in reference/ has for one day."""
    rows = normalised(config.ARCHIVE_VS_OPERATIONAL_CSV).splitlines()
    return next(row for row in rows if row.startswith(f"{day_text},"))


def test_the_tests_that_compare_names_are_there_under_those_names():
    tests = Path(__file__).with_name("test_data_integrity.py").read_text(encoding="utf-8")
    assert compare._PINNED_TESTS == PINNED_TESTS
    for text in (compare._PINNED_TESTS, compare._WHOLE_TABLE_TESTS):
        named = [word.rstrip(",") for word in text.split() if word.startswith("test_")]
        missing = [name for name in named if f"\ndef {name}(" not in tests]
        assert len(named) == 3
        assert not missing, f"compare names tests that test_data_integrity.py lacks: {missing}"


def test_compare_takes_as_pinned_the_days_up_to_the_day_that_the_data_test_counts_to():
    # The test that counts the flagged days says, when its day no longer serves, what has
    # to change with it. This is the part of it that no failing test would show: compare
    # would go on reporting moves up to the old day.
    tests = Path(__file__).with_name("test_data_integrity.py").read_text(encoding="utf-8")
    assert tests.count(f'    cut = pd.Timestamp("{compare._PINNED_UNTIL}")\n') == 1
    assert f"up to {compare._PINNED_UNTIL})" in compare._PINNED_TESTS


def test_a_revision_and_its_knock_on_on_old_days_move_no_pinned_figure(sources):
    # More than 60 days before the end of the table: its own deviation changes with its
    # ratio, and so does the usual level of days around it, but no day is flagged or not
    # flagged for it.
    sources.set_ratio("2026-02-15", "0.999000")
    outcome, lines = run()
    assert outcome.revised_days == (day("2026-02-15"),) and outcome.knock_on
    assert not outcome.pinned_moved and not said_of_pinned_figures(lines)
    assert lines[-1] == f"0 new days, 1 revised day, 0 windows changed: {VERDICT}"


@pytest.mark.parametrize(
    ("change", "moves"),
    [
        (
            ("2026-02-20", "1.040000"),
            "1 day up to 2026-09-01 would change between flagged and not flagged (2026-02-20)",
        ),
        (
            # 1 March (day 59) set back to its place in the rising series, 1.000059: 2 March
            # alone, at 2.5 percent, is no window.
            ("2026-03-01", "1.000059"),
            "2 days up to 2026-09-01 would change between flagged and not flagged (2026-03-01 "
            "to 2026-03-02)",
        ),
    ],
    ids=["a window more", "a window less"],
)
def test_a_day_that_becomes_flagged_or_not_names_the_tests_that_pin_such_days(
    sources, change, moves
):
    sources.set_ratio(*change)
    outcome, lines = run()
    assert outcome.pinned_moved
    assert lines[-2] == pinned(moves)
    assert said_of_pinned_figures(lines) == [lines[-2]]


def test_the_paragraph_on_pinned_figures_names_the_command_that_was_run(sources):
    # 1 March is the day at 3 percent of its window. Blocked, it leaves 2 March alone at
    # 2.5 percent, which is no window.
    with config.QUALITY_FLAGS_CSV.open("ab") as flags:
        flags.write(b"2026-03-01 00:00,2026-03-02 00:00,suspect,Made up as well.,nobody\n")
    outcome, lines = run(from_table=True)
    assert outcome.pinned_moved and outcome.windows_removed
    assert lines[-2] == pinned(
        "2 days up to 2026-09-01 would change between flagged and not flagged (2026-03-01 to "
        "2026-03-02)",
        command="uv run dfwload compare --from-table",
    )
    assert lines[-1].endswith(": `uv run dfwload compare --from-table --write` replaces both files")


@pytest.mark.parametrize(
    ("row", "moves"),
    [
        (
            "2026-09-01,24,1.040000,1,1.000244,0.039746,1",
            "1 day up to 2026-09-01 would change between flagged and not flagged (2026-09-01); "
            f"{FAR}",
        ),
        ("2026-09-01,24,1.025000,1,1.000244,0.024750,0", FAR),
        # Far goes by the deviation as the table writes it, and 2 percent itself counts.
        ("2026-09-01,24,1.020249,1,1.000244,0.020000,0", FAR),
        ("2026-09-01,24,1.020248,1,1.000244,0.019999,0", None),
        ("2026-09-01,24,1.019000,1,1.000244,0.018751,0", None),  # as near as it was
        ("2026-09-02,24,1.040000,1,1.000245,0.039745,1", None),  # flagged: no test counts it
        ("2026-10-15,24,1.040000,1,1.000280,0.039709,1", None),
    ],
    ids=[
        "flagged",
        "far",
        "2 percent as written",
        "a millionth below 2 percent",
        "not far",
        "the day after",
        "later",
    ],
)
def test_after_1_september_2026_only_that_day_being_far_or_not_is_pinned(sources, row, moves):
    # `row` is the changed day as the table then writes it. 1 September is day 243 of the
    # series. Its usual level is the middle one of the 121 ratios in its reach, and with
    # its own ratio the highest of them, that is the ratio of the day after it, 1.000244.
    changed, _, ratio, *_ = row.split(",")
    sources.extend("2026-11-30")
    assert run(write=True)[0].written
    sources.set_ratio(changed, ratio)
    outcome, lines = run()
    assert not outcome.up_to_date
    assert outcome.pinned_moved is (moves is not None)
    # Every move here has the day become far, and then new values are not all that the
    # test of the flagged days needs: the paragraph ends by saying so.
    expected = [pinned(moves, another_day=True)] if moves else []
    assert said_of_pinned_figures(lines) == expected

    # Written, the day counts as it now stands: back at the level of the days around it,
    # it moves the other way, and no test needs another day for that.
    assert run(write=True)[0].written
    assert row_of(changed) == row
    sources.set_ratio(changed, "1.000243")
    _, lines = run()
    back = moves.replace(FAR, NOT_FAR) if moves else None
    assert said_of_pinned_figures(lines) == ([pinned(back)] if back else [])


def test_1_september_2026_stops_being_far_when_a_window_leaves_it_unusable(sources):
    sources.extend("2026-11-30")
    sources.set_ratio("2026-09-01", "1.025000")
    assert run(write=True)[0].written
    assert row_of("2026-09-01") == "2026-09-01,24,1.025000,1,1.000244,0.024750,0"
    flags = config.QUALITY_FLAGS_CSV.read_bytes()
    extra = b"2026-09-01 00:00,2026-09-02 00:00,suspect,Made up as well.,nobody\n"
    config.QUALITY_FLAGS_CSV.write_bytes(flags + extra)
    command = "uv run dfwload compare --from-table"
    outcome, lines = run(from_table=True)
    assert outcome.eligibility_changed == (day("2026-09-01"),) and outcome.pinned_moved
    assert said_of_pinned_figures(lines) == [pinned(NOT_FAR, command)]
    # The day is as far from its usual level as it was, which is now the middle of the
    # ratios of the day before it and the day after it. It is no longer usable, and that
    # alone is why no window could run across it.
    assert run(from_table=True, write=True)[0].written
    assert row_of("2026-09-01") == "2026-09-01,24,1.025000,0,1.000243,0.024751,0"

    # Without the window the day is usable again, and so it is far again.
    config.QUALITY_FLAGS_CSV.write_bytes(flags)
    _, lines = run(from_table=True)
    assert said_of_pinned_figures(lines) == [pinned(FAR, command, another_day=True)]


def test_another_hand_set_window_changes_eligibility_and_the_levels_around_it(sources):
    with config.QUALITY_FLAGS_CSV.open("ab") as flags:
        flags.write(b"2026-03-20 00:00,2026-03-21 00:00,suspect,Made up as well.,nobody\n")
    outcome, lines = run(from_table=True)
    assert outcome.eligibility_changed == (day("2026-03-20"),)
    assert outcome.revised_days == outcome.new_days == ()
    assert (
        "eligibility: 1 day changed (2026-03-20): the suspect or load_shed windows differ from "
        "those behind the table, or the eligible column of the table was edited by hand"
    ) in lines
    knock_on = outcome.knock_on
    # The days whose usual level moves lie within 60 days of 20 March, either way.
    assert knock_on and day("2026-01-19") <= knock_on[0] and knock_on[-1] <= day("2026-05-19")
    assert (
        f"knock-on: {len(knock_on)} days from {knock_on[0]} to {knock_on[-1]} with the same "
        "inputs and eligibility have another usual level or deviation (expected within 60 days "
        "of a new or revised day, or of one whose eligibility changed)"
    ) in lines
    # The day is not usable any more, and usual levels move around it, but it was not
    # flagged and no day becomes so.
    assert not outcome.pinned_moved and not said_of_pinned_figures(lines)
    assert lines[-1] == (
        "0 new days, 0 revised days, 0 windows changed, 1 day with another eligibility: "
        "`uv run dfwload compare --from-table --write` replaces both files"
    )
    assert run(from_table=True, write=True)[0].written
    assert "\n2026-03-20,24,1.000078,0," in normalised(config.ARCHIVE_VS_OPERATIONAL_CSV)
    assert run(from_table=True)[1][-1] == "up to date"
    assert run()[1][-1] == "up to date"  # and data/raw agrees


@pytest.mark.parametrize(
    ("change", "counts", "listed", "moved"),
    [
        (
            ("2026-04-20", "1.040000"),
            "1 added, 0 removed, 0",
            "  added 2026-04-20 (provisional)",
            True,
        ),
        (
            ("2026-03-01", "1.000059"),
            "0 added, 1 removed, 0",
            "  removed 2026-03-01 to 2026-03-02",
            True,
        ),
        (
            ("2026-03-02", "1.028000"),
            "0 added, 0 removed, 1",
            "  rewritten 2026-03-01 to 2026-03-02: note only",
            False,  # the same days are flagged, whatever their note quotes
        ),
    ],
    ids=["added", "removed", "rewritten"],
)
def test_windows_added_removed_and_rewritten_are_listed(sources, change, counts, listed, moved):
    sources.set_ratio(*change)
    outcome, lines = run()
    index = lines.index(listed)
    assert lines[index - 1] == f"windows: {counts} with the same days and another text"
    changed = outcome.windows_added + outcome.windows_removed + outcome.windows_rewritten
    assert len(changed) == 1
    assert outcome.pinned_moved is moved and len(said_of_pinned_figures(lines)) == moved
    assert lines[-1].endswith(f"1 window changed: {VERDICT}")


@pytest.mark.parametrize(
    ("only_day", "listed"),
    [("2026-04-01", "  added 2026-04-01 (provisional)"), ("2026-03-31", "  added 2026-03-31")],
    ids=["60 days before the last day", "61 days before the last day"],
)
def test_a_window_is_provisional_while_its_usual_level_draws_on_days_to_come(
    sources, only_day, listed
):
    sources.set_ratio(only_day, "1.040000")
    _, lines = run()
    assert [line for line in lines if line.startswith("  added ")] == [listed]


@pytest.mark.parametrize(
    ("last_hour", "where"),
    [
        ("2026-02-20 23:00", " (after the new end of the table)"),
        ("2026-03-01 23:00", " (it ends after the new end of the table)"),
        ("2026-03-02 23:00", " (provisional)"),
    ],
    ids=["after the new end", "across the new end", "up to the new end"],
)
def test_a_window_that_a_shorter_table_loses_is_placed_by_the_new_end(sources, last_hour, where):
    # A table of 61 days or fewer, one of them blocked, has no usual level and so no window.
    sources.cut(last_hour)
    outcome, lines = run()
    assert outcome.windows_removed == ((day("2026-03-01"), day("2026-03-02")),)
    assert f"  removed 2026-03-01 to 2026-03-02{where}" in lines


def test_hours_with_a_value_of_0_or_below_are_set_aside_and_listed(sources):
    sources.operational.loc[central("2026-05-20 03:00")] = 0.0
    # A value of the real archive, decimals and all: North Central in the hour that starts at
    # 10:00 Central on 20 March 2025 (north_central in data/processed/load_hourly.parquet).
    sources.archive.loc[central("2026-05-20 03:00")] = 13_020.890249  # as the archive gives it
    sources.archive.loc[central("2026-05-21 04:00")] = -1.0
    sources.operational.loc[central("2026-05-22 05:00")] = np.nan  # simply not paired
    outcome, lines = run()
    # The archive to one decimal and EIA's values in whole MW, not as a float prints.
    assert lines[3] == (
        "set aside: 2 hours in which a series gives 0 MW or less, left out of the pairing (step 1 "
        "of the rule in config), Central time: 2026-05-20 03:00 (archive 13,020.9 MW, "
        "operational 0 MW); 2026-05-21 04:00 (archive -1.0 MW, operational 1,000,140 MW)"
    )
    assert outcome.revised_days == (day("2026-05-20"), day("2026-05-21"), day("2026-05-22"))
    assert "  2026-05-20: 24 hours, ratio 1.000139 -> 23 hours, ratio 1.000139" in lines


def test_a_last_day_with_hours_still_to_come_is_warned_of(sources):
    sources.extend("2026-06-01")
    sources.cut("2026-06-01 10:00")
    _, lines = run()
    assert (
        "warning: the last day of the comparison, 2026-06-01, has 11 of its 24 hours in both "
        "series; its row, and the usual level of the days before it, will change when the rest "
        "arrive"
    ) in lines


@pytest.mark.parametrize(
    ("last_hour", "paired"), [("2026-03-08 23:00", 23), ("2026-03-08 22:00", 22)]
)
def test_the_day_of_the_spring_change_is_whole_with_23_hours(sources, last_hour, paired):
    sources.cut(last_hour)
    _, lines = run()
    warnings = [line for line in lines if line.startswith("warning:")]
    assert len(warnings) == 23 - paired
    assert all(
        line.startswith(
            f"warning: the last day of the comparison, 2026-03-08, has {paired} of its 23 hours in "
            "both series; "
        )
        for line in warnings
    )


def test_a_last_day_that_the_table_has_with_more_of_its_hours_is_warned_of(sources):
    sources.cut("2026-05-31 11:00")
    outcome, lines = run()
    assert lines[3] == (
        "warning: the last day of the comparison, 2026-05-31, has 12 of its 24 hours in both "
        "series; its row, and the usual level of the days before it, will change when the rest "
        "arrive. The current table has that day with 24 paired hours, so the inputs on disk stop "
        "earlier than those behind it, and --write would replace that fuller row"
    )
    # The day stays in the table, without a ratio: no day is removed, so the write that the
    # warning speaks of needs no --force.
    assert outcome.removed_days == () and outcome.revised_days == (END,)
    assert "  2026-05-31: 24 hours, ratio 1.000150 -> 12 hours, ratio none" in lines
    assert run(write=True)[0].written

    # Written, the table has the day as the inputs do, and only the first half is said.
    _, lines = run()
    assert lines[3].endswith("will change when the rest arrive") and lines[-1] == "up to date"


# --- a table that would lose days ----------------------------------------------------------------

# Parts of the last line of such a report, of the refusal and of a forced write, as compare
# words them. What to fetch is compare._FETCH. The span and the three tests in the last text
# are compare._SHIPPED and compare._WHOLE_TABLE_TESTS: 27 May 2019 and 31 October 2026 are the
# first and the last day of reference/archive_vs_operational_daily.csv as it comes with the
# project, the span that tests/test_data_integrity.py restates as SHIPPED.
REFUSES = "`uv run dfwload compare --write` refuses to drop days of the current table"
ANYWAY = "`uv run dfwload compare --write --force` writes the shorter table anyway"
FETCH_ARCHIVE = "every year with `uv run dfwload download` (without --years)"
FETCH_EIA = "EIA's files with `uv run dfwload download --only eia`"
SHIPPED_TABLE_TESTS = (
    "tests/test_data_integrity.py pins the table as shipped (2019-05-27 to 2026-10-31) and fails "
    "on this shorter one until the missing data is fetched and `uv run dfwload compare --write` "
    "is run again: see test_the_daily_table_has_one_row_for_every_day_of_the_comparison, "
    "test_the_flagged_days_and_windows_up_to_1_september_2026 and "
    "test_dfwload_applies_the_same_rule_as_this_file"
)


def stopped_before(series: pd.Series, hour: str) -> pd.Series:
    """The series up to, but without, the hour that starts at `hour`, Central time."""
    return series[series.index < central(hour)]


def test_a_write_that_would_drop_days_is_refused_unless_forced(sources):
    files = reference_files()
    sources.archive = stopped_before(sources.archive, "2026-05-27 00:00")
    outcome, lines = run()
    assert outcome.removed_days == tuple(days_from(day("2026-05-27"), END))
    assert (
        "removed days: 5 days of the current table would not be in the new one: 2026-05-27 to "
        "2026-05-31"
    ) in lines
    # The usual level of the last 60 days drew on the days that go.
    knock_on = outcome.knock_on
    assert knock_on and knock_on[0] >= day("2026-03-28") and knock_on[-1] == day("2026-05-26")
    assert (
        f"knock-on: {len(knock_on)} days from {knock_on[0]} to 2026-05-26 with the same inputs "
        "and eligibility have another usual level or deviation (expected within 60 days of a new "
        "or revised day, or of one whose eligibility changed, or of the new end of the table)"
    ) in lines
    # The last line does not promise a write that would be refused: it gives the fix, which
    # is the archive's alone here, in the words of the refusal.
    summary = (
        f"0 new days, 0 revised days, 0 windows changed, 5 days removed, {len(knock_on)} days "
        "with another usual level"
    )
    fix = f"Fetch {FETCH_ARCHIVE}, then run this again"
    assert lines[-1] == f"{summary}: {REFUSES}. {fix}; {ANYWAY}"
    message, _ = refused(write=True)
    assert message == (
        "the new table would lack 5 days of the current one (2026-05-27 to 2026-05-31): it would "
        f"end on 2026-05-26, where the archive ends. {fix}. Nothing was written; {ANYWAY}."
    )
    assert reference_files() == files
    assert not config.REFERENCE_PREVIOUS_DIR.exists()

    outcome, lines = run(write=True, force=True)
    assert outcome.written
    assert normalised(config.ARCHIVE_VS_OPERATIONAL_CSV).splitlines()[-1].startswith("2026-05-26,")
    # The tests that read the table as shipped fail for want of days, which new values
    # would not mend: the write says so, and what does.
    assert lines[-5:] == [
        f"wrote reference/{TABLE} and reference/{FLAGS} ({summary}); the previous pair is in "
        "data/reference_previous/",
        SHIPPED_TABLE_TESTS,
        "next: `uv run dfwload build`",
        "archive: data/raw/ercot, 2026-01-01 00:00 to 2026-05-26 23:00 Central; no files found",
        INPUT_LINES[1],
    ]


@pytest.mark.parametrize(
    ("shipped", "cut", "said"),
    [
        ((START, date(2026, 5, 26)), "end", False),  # still every day of the table as shipped
        ((START, date(2026, 5, 27)), "end", True),
        ((date(2026, 1, 3), END), "start", False),
        ((date(2026, 1, 2), END), "start", True),
    ],
    ids=["no shipped day lost", "the last one lost", "none lost at the start", "the first lost"],
)
def test_a_forced_write_names_the_tests_of_the_shipped_table_only_if_it_lost_days_of_it(
    sources, monkeypatch, shipped, cut, said
):
    # The made-up table never has the days of the one that comes with the project, so the
    # span that compare takes for it is made up here as well. The new table runs from 1
    # January to 26 May, or from 3 January to 31 May.
    monkeypatch.setattr(compare, "_SHIPPED", shipped)
    if cut == "end":
        sources.archive = stopped_before(sources.archive, "2026-05-27 00:00")
    else:
        sources.archive = sources.archive[sources.archive.index >= central("2026-01-03 00:00")]
    outcome, lines = run(write=True, force=True)
    assert outcome.written and len(outcome.removed_days) == (5 if cut == "end" else 2)
    span = f"({shipped[0]} to {shipped[1]})"
    assert said_of_pinned_figures(lines) == (
        [SHIPPED_TABLE_TESTS.replace("(2019-05-27 to 2026-10-31)", span)] if said else []
    )


def test_a_forced_write_that_loses_no_day_names_no_test_of_the_shipped_table(sources):
    sources.set_ratio("2026-05-20", "1.001000")
    outcome, lines = run(write=True, force=True)
    assert outcome.written and not said_of_pinned_figures(lines)


def test_a_write_that_loses_no_day_says_what_moves_in_its_report_and_not_again(sources):
    # 20 February becomes a window of its own. The paragraph on the pinned figures is in the
    # report, before the write; a write that loses no day does not say it again, with --force
    # or without.
    sources.set_ratio("2026-02-20", "1.040000")
    outcome, lines = run(write=True, force=True)
    assert outcome.written
    assert said_of_pinned_figures(lines) == [
        pinned("1 day up to 2026-09-01 would change between flagged and not flagged (2026-02-20)")
    ]


@pytest.mark.parametrize(
    ("change", "last_shipped", "said"),
    [
        (
            ("2026-02-20", "1.040000"),
            date(2026, 11, 25),
            pinned(
                "1 day up to 2026-09-01 would change between flagged and not flagged (2026-02-20)",
                written=True,
            ),
        ),
        (
            ("2026-09-01", "1.025000"),
            date(2026, 11, 25),
            pinned(FAR, another_day=True, written=True),
        ),
        (
            # With a day of the table as shipped gone, the tests need the days back first.
            ("2026-02-20", "1.040000"),
            date(2026, 11, 26),
            SHIPPED_TABLE_TESTS.replace("(2019-05-27 to 2026-10-31)", "(2026-01-01 to 2026-11-26)"),
        ),
    ],
    ids=["a day becomes flagged", "1 September becomes far", "a shipped day is lost as well"],
)
def test_a_forced_shorter_write_that_moves_a_pinned_figure_says_so_once_it_is_written(
    sources, monkeypatch, change, last_shipped, said
):
    # The table runs to 30 November and loses its last five days. While the table taken
    # as shipped ends on 25 November or before, no day goes that a test reads, so a test
    # that fails on the shorter table fails because a figure moved.
    sources.extend("2026-11-30")
    assert run(write=True)[0].written
    monkeypatch.setattr(compare, "_SHIPPED", (START, last_shipped))
    sources.set_ratio(*change)
    sources.archive = stopped_before(sources.archive, "2026-11-26 00:00")
    outcome, lines = run()
    assert len(outcome.removed_days) == 5 and outcome.pinned_moved
    # The report has the advice to fetch and no other: the days can still be had.
    assert not said_of_pinned_figures(lines)
    assert lines[-1].endswith(f": {REFUSES}. Fetch {FETCH_ARCHIVE}, then run this again; {ANYWAY}")

    outcome, lines = run(write=True, force=True)
    assert outcome.written
    assert normalised(config.ARCHIVE_VS_OPERATIONAL_CSV).splitlines()[-1].startswith("2026-11-25,")
    assert said_of_pinned_figures(lines) == [said]
    # Said where the write is reported, before what to run next: the build, and no write.
    assert lines[-5].startswith(f"wrote reference/{TABLE} and reference/{FLAGS} (")
    assert lines[-4:-2] == [said, "next: `uv run dfwload build`"]


@pytest.mark.parametrize(
    ("ending", "reason", "fetch"),
    [
        ("the archive", "the archive ends", FETCH_ARCHIVE),
        ("EIA", "EIA's values end", FETCH_EIA),
        ("both", "both series end", f"{FETCH_ARCHIVE} and {FETCH_EIA}"),
        (
            "a gap in EIA's values",
            "EIA's values are empty from 2026-05-27 00:00 to 2026-06-05 23:00 Central",
            f"{FETCH_ARCHIVE} and {FETCH_EIA}",
        ),
        (
            "a gap in the archive",
            "the archive is empty from 2026-05-27 00:00 to 2026-06-05 23:00 Central",
            f"{FETCH_ARCHIVE} and {FETCH_EIA}",
        ),
    ],
)
def test_what_to_fetch_goes_by_the_input_that_ends_the_comparison(sources, ending, reason, fetch):
    if ending == "the archive":
        sources.archive = stopped_before(sources.archive, "2026-05-27 00:00")
    elif ending == "EIA":
        sources.operational = stopped_before(sources.operational, "2026-05-27 00:00")
    elif ending == "both":
        sources.cut("2026-05-26 23:00")
    else:
        # One series has nothing for ten days and then goes on, after the other has stopped
        # at the end of May: where the two series end as such says nothing of that.
        sources.extend("2026-06-10")
        gap = local_hours("2026-05-27", "2026-06-05")
        if ending == "a gap in EIA's values":
            sources.archive = stopped_before(sources.archive, "2026-06-01 00:00")
            sources.operational.loc[gap] = np.nan
        else:
            sources.operational = stopped_before(sources.operational, "2026-06-01 00:00")
            sources.archive = sources.archive.drop(gap)
    outcome, lines = run()
    assert outcome.removed_days == tuple(days_from(day("2026-05-27"), END))
    assert lines[2] == (
        f"the comparison runs from 2026-01-01 to 2026-05-26 (146 days); it ends where {reason}"
    )
    fix = f"Fetch {fetch}, then run this again"
    assert lines[-1].endswith(f" with another usual level: {REFUSES}. {fix}; {ANYWAY}")
    message, _ = refused(write=True)
    assert message == (
        "the new table would lack 5 days of the current one (2026-05-27 to 2026-05-31): it would "
        f"end on 2026-05-26, where {reason}. {fix}. Nothing was written; {ANYWAY}."
    )


@pytest.mark.parametrize(
    ("starting", "reason", "fetch"),
    [
        ("the archive", "the archive starts", FETCH_ARCHIVE),
        ("EIA", "EIA's values start", FETCH_EIA),
        ("both", "both series start", f"{FETCH_ARCHIVE} and {FETCH_EIA}"),
        (
            "a gap in the archive",
            "the archive is empty from 2025-12-31 00:00 to 2026-01-02 23:00 Central",
            f"{FETCH_ARCHIVE} and {FETCH_EIA}",
        ),
    ],
)
def test_what_to_fetch_goes_by_the_input_that_starts_the_comparison(
    sources, starting, reason, fetch
):
    later = central("2026-01-03 00:00")
    if starting in ("the archive", "both", "a gap in the archive"):
        sources.archive = sources.archive[sources.archive.index >= later]
    if starting in ("EIA", "both"):
        sources.operational = sources.operational[sources.operational.index >= later]
    if starting == "a gap in the archive":
        # The archive has one day more, before EIA's first, and then nothing for three days.
        earlier = pd.Series(ARCHIVE_MW, index=local_hours("2025-12-30", "2025-12-30"))
        sources.archive = pd.concat([earlier, sources.archive])
    outcome, lines = run()
    assert outcome.removed_days == (START, day("2026-01-02"))
    assert lines[2] == (
        "the comparison runs from 2026-01-03 to 2026-05-31 (149 days); it ends where both series "
        "end"
    )
    knock_on = outcome.knock_on
    assert knock_on and knock_on[-1] <= day("2026-03-03")  # in reach of the two days that go
    assert (
        f"knock-on: {len(knock_on)} days from {knock_on[0]} to {knock_on[-1]} with the same "
        "inputs and eligibility have another usual level or deviation (expected within 60 days "
        "of a new or revised day, or of one whose eligibility changed, or of the new start of "
        "the table)"
    ) in lines
    fix = f"Fetch {fetch}, then run this again"
    assert lines[-1].endswith(f": {REFUSES}. {fix}; {ANYWAY}")
    message, _ = refused(write=True)
    assert message == (
        "the new table would lack 2 days of the current one (2026-01-01 to 2026-01-02): it would "
        f"start on 2026-01-03, where {reason}. {fix}. Nothing was written; {ANYWAY}."
    )


def test_a_table_cut_at_both_ends_says_so_and_names_what_each_end_needs(sources):
    sources.operational = sources.operational[sources.operational.index >= central("2026-01-03")]
    sources.archive = stopped_before(sources.archive, "2026-05-27 00:00")
    outcome, lines = run()
    assert len(outcome.removed_days) == 7
    cause = "or of one whose eligibility changed, or of the new start or end of the table)"
    assert [line.startswith("knock-on: ") for line in lines if line.endswith(cause)] == [True]
    message, _ = refused(write=True)
    assert message == (
        "the new table would lack 7 days of the current one (2026-01-01 to 2026-01-02, 2026-05-27 "
        "to 2026-05-31): it would start on 2026-01-03, where EIA's values start and end on "
        f"2026-05-26, where the archive ends. Fetch {FETCH_ARCHIVE} and {FETCH_EIA}, then run "
        f"this again. Nothing was written; {ANYWAY}."
    )


def test_one_empty_hour_at_which_the_comparison_ends_is_named_as_that_hour(sources):
    # The archive stops after the hour of 22:00, which EIA lacks; EIA has the hour after.
    sources.archive = stopped_before(sources.archive, "2026-05-31 23:00")
    sources.operational.loc[central("2026-05-31 22:00")] = np.nan
    _, lines = run()
    assert lines[2] == (
        "the comparison runs from 2026-01-01 to 2026-05-31 (151 days); it ends where EIA's values "
        "are empty at 2026-05-31 22:00 Central"
    )


def test_days_lost_before_1_september_2026_get_the_advice_to_fetch_and_no_other(sources):
    sources.extend("2026-11-30")
    assert run(write=True)[0].written
    sources.cut("2026-08-20 23:00")
    outcome, lines = run()
    # 1 September would not be in the table, so what is pinned does move. But the tests
    # then need the days back, not new values: the paragraph on those is left out.
    assert outcome.removed_days and outcome.pinned_moved
    assert not said_of_pinned_figures(lines)
    fix = f"Fetch {FETCH_ARCHIVE} and {FETCH_EIA}, then run this again"
    assert lines[-1].endswith(f": {REFUSES}. {fix}; {ANYWAY}")


def test_a_write_replaces_both_files_and_keeps_the_previous_pair(sources):
    before = reference_files()
    sources.set_ratio("2026-05-20", "1.001000")
    outcome, lines = run(write=True)
    assert outcome.written
    assert lines[-4:] == [
        "wrote reference/archive_vs_operational_daily.csv and reference/load_quality_flags.csv "
        "(0 new days, 1 revised day, 0 windows changed); the previous pair is in "
        "data/reference_previous/",
        "next: `uv run dfwload build`",
        *INPUT_LINES[:2],
    ]
    previous = {path.name: path.read_bytes() for path in config.REFERENCE_PREVIOUS_DIR.iterdir()}
    assert previous == before
    after = reference_files()
    assert sorted(after) == sorted(before)  # no .partial or .old file is left behind
    assert "\n2026-05-20,24,1.001000,1," in after["archive_vs_operational_daily.csv"].decode()
    for data in after.values():
        assert b"\r" not in data and not data.startswith(BOM)
    assert run()[1][-1] == "up to date"


def test_copies_with_crlf_and_a_byte_order_mark_are_up_to_date_and_written_back_plain(sources):
    for path in (config.ARCHIVE_VS_OPERATIONAL_CSV, config.QUALITY_FLAGS_CSV):
        path.write_bytes(BOM + path.read_bytes().replace(b"\n", b"\r\n"))
    outcome, lines = run(from_table=True)
    assert outcome.up_to_date
    assert lines[-2:] == [
        "reference/archive_vs_operational_daily.csv and reference/load_quality_flags.csv differ "
        "from what --write writes only in line ends, a byte-order mark, quoting or blank lines; "
        "that alone is not a change, and --write rewrites such a file only together with a real "
        "change",
        "up to date",
    ]
    assert run(write=True)[1][-1] == "nothing to change; nothing was written"
    sources.set_ratio("2026-05-20", "1.001000")
    assert run(write=True)[0].written
    for data in reference_files().values():
        assert b"\r" not in data and not data.startswith(BOM)


@pytest.mark.parametrize(
    ("damage", "said", "summary"),
    [
        (
            "deleted",
            [
                "windows: 1 added, 0 removed, 0 with the same days and another text",
                "  added 2026-03-01 to 2026-03-02",
            ],
            "0 new days, 0 revised days, 1 window changed",
        ),
        (
            "worded anew",
            [
                "windows: 0 added, 0 removed, 1 with the same days and another text",
                "  rewritten 2026-03-01 to 2026-03-02: note only",
            ],
            "0 new days, 0 revised days, 1 window changed",
        ),
        (
            "moved",
            [
                "windows: the same sources_disagree windows, but in other places in the file or "
                "more than once; --write puts each one before the first hand-set row that starts "
                "later, or at the end of the file when none does"
            ],
            "0 new days, 0 revised days, 0 windows changed",
        ),
    ],
)
def test_a_sources_disagree_row_changed_by_hand_is_reported_and_put_back(
    sources, damage, said, summary
):
    flags, table = config.QUALITY_FLAGS_CSV, config.ARCHIVE_VS_OPERATIONAL_CSV
    made = reference_files()
    header, *hand_set, window = flags.read_bytes().splitlines(keepends=True)
    assert len(hand_set) == 2 and b",sources_disagree," in window
    if damage == "deleted":
        flags.write_bytes(b"".join([header, *hand_set]))
    elif damage == "worded anew":
        flags.write_bytes(flags.read_bytes().replace(b" at the time. ", b" then. "))
    else:
        flags.write_bytes(b"".join([header, window, *hand_set]))
    assert flags.read_bytes() != made[FLAGS]
    for options in ({"from_table": True}, {}):
        outcome, lines = run(**options)
        # The table is what the rule makes of its ratios, and no day is flagged that was
        # not. The flags file is not what goes with it, and that alone is a change.
        assert not outcome.up_to_date and not outcome.pinned_moved
        command = "uv run dfwload compare" + (" --from-table" if options else "")
        assert lines[-len(said) - 1 :] == [
            *said,
            f"{summary}: `{command} --write` replaces both files",
        ]
    assert table.read_bytes() == made[TABLE]
    assert run(from_table=True, write=True)[0].written
    assert reference_files() == made  # the rows as the rule makes them, where it puts them
    assert run()[1][-1] == "up to date"


# --- compare --write: both files or neither, and the pair they replaced --------------------------
# The steps of a write that these tests stop one by one are numbered in the docstring of
# compare._write. DETAILS.md says what a stopped write leaves, under "Interrupting a command".

# The names of the two reference files. Tests further up use them as well: a name set outside
# any function is looked up when the test runs, so it may be set below the test.
TABLE, FLAGS = "archive_vs_operational_daily.csv", "load_quality_flags.csv"
# How compare reports the second write of a_second_write_waiting, up to what it says of
# the pair that the write replaced.
WROTE = (
    f"wrote reference/{TABLE} and reference/{FLAGS} (0 new days, 1 revised day, 1 window changed)"
)
# What compare says of {name}, either reference file: when it cannot be replaced; when the
# new files are in but its copy cannot take its name among the kept files; and when the new
# files are in but what was moved aside cannot be deleted (in the build's own words).
NOT_REPLACED = (
    "{name} could not be replaced (Access is denied); another program may have it open. Close "
    "it and run `uv run dfwload compare --write` again. reference/ is unchanged."
)
NOT_KEPT = (
    "the new files are in reference/, but data/reference_previous/ could not be made to hold "
    "just the files they replaced. {name} could not be replaced there (Access is denied); "
    "another program may have it or {name}.partial open, or it may be marked read-only. The copy "
    "from before this write is still {name}.partial: once that is put right, delete {name} there "
    "and rename {name}.partial to {name}. A later write does not overwrite that copy: it stops "
    "and says so."
)
LEFT_BEHIND = (
    "the new files are all in place, but what is left of the last write could not be deleted: "
    "{name}.old (Access is denied). Nothing needs it: delete it by hand once no program has it "
    "open."
)


def previous_files() -> dict[str, bytes]:
    """Every file in data/reference_previous/, by name, with its bytes; none without the folder."""
    folder = config.REFERENCE_PREVIOUS_DIR
    return {path.name: path.read_bytes() for path in folder.iterdir()} if folder.is_dir() else {}


def a_second_write_waiting(sources: Sources) -> tuple[dict[str, bytes], dict[str, bytes]]:
    """Write once, so that a pair is kept, then change the series for a second write.

    Each of the two changes adds a window, so each write changes both files, and a folder
    that holds files of two different writes cannot pass for one that holds a pair.
    Returns reference/ and data/reference_previous/ as the first write left them.
    """
    sources.set_ratio("2026-04-20", "1.040000")
    assert run(write=True)[0].written
    sources.set_ratio("2026-05-20", "1.040000")
    return reference_files(), previous_files()


def access_denied() -> PermissionError:
    """The error that stands in for a refusal by the system, as of a file held open elsewhere.

    Its words are those of Windows for its error 5, and the messages quote them in
    brackets. It is made here, so the tests expect the same words on every system.
    """
    return PermissionError(errno.EACCES, "Access is denied")


def stop_at(monkeypatch, function: str, file: str, error) -> list[Path]:
    """Make the first call that would write, fill or delete `file` raise `error()` instead.

    `function` is "write_bytes" or "unlink", of Path, or "replace", of os, which is stopped
    by the file it moves to. `file` is named from the project folder. The list returned
    holds the file once its call was stopped: while it is empty, no write got that far.
    """
    wanted = config.PROJECT_ROOT / file
    owner = os if function == "replace" else Path
    real = getattr(owner, function)
    stopped: list[Path] = []

    def stand_in(*args, **options):
        target = Path(args[1] if function == "replace" else args[0])
        if target == wanted and not stopped:
            stopped.append(target)
            raise error()
        return real(*args, **options)

    monkeypatch.setattr(owner, function, stand_in)
    return stopped


def refused(**options) -> tuple[str, list[str]]:
    """What compare says when it stops with an error, and the lines it logged before that."""
    lines: list[str] = []
    with pytest.raises(compare.CompareError) as caught:
        compare.compare(log=lines.append, **options)
    return str(caught.value), lines


@contextlib.contextmanager
def marked_read_only(path: Path) -> Iterator[None]:
    """`path` with the read-only setting, as the Properties box of Windows sets it."""
    path.chmod(stat.S_IREAD)
    try:
        # Where the setting does not stop this user (the root user on Linux, for one), the
        # test has nothing to show.
        if os.access(path, os.W_OK):
            pytest.skip("this user can write to a file marked read-only")
        yield
    finally:
        path.chmod(stat.S_IREAD | stat.S_IWRITE)


def test_each_write_keeps_just_the_pair_it_replaced(sources, monkeypatch):
    replaced, _ = a_second_write_waiting(sources)
    moves = []
    real = os.replace

    def replace(source, target):
        moves.append(Path(target).relative_to(config.PROJECT_ROOT).as_posix())
        real(source, target)

    monkeypatch.setattr(os, "replace", replace)
    outcome, lines = run(write=True)
    assert outcome.written
    assert lines[-4] == f"{WROTE}; the previous pair is in data/reference_previous/"
    assert previous_files() == replaced  # the two files this write replaced, and no other
    # The copies take their names last. Until both new files are in, the folder holds the
    # pair that the write before kept, whatever stops this one.
    assert moves == [
        f"reference/{TABLE}.old",
        f"reference/{FLAGS}.old",
        f"reference/{TABLE}",
        f"reference/{FLAGS}",
        f"data/reference_previous/{TABLE}",
        f"data/reference_previous/{FLAGS}",
    ]


@pytest.mark.parametrize("stop", ["access denied", "ctrl+c"])
@pytest.mark.parametrize("name", [TABLE, FLAGS])
@pytest.mark.parametrize(
    ("function", "file", "message"),
    [
        (
            "write_bytes",
            "reference/{name}.partial",
            "{name}.partial could not be written (Access is denied); reference/ is unchanged.",
        ),
        (
            "write_bytes",
            "data/reference_previous/{name}.partial",
            "{name} could not be copied to data/reference_previous/{name}.partial (Access is "
            "denied); another program may have that file open, or the disk may be full. Run `uv "
            "run dfwload compare --write` again once that is put right. reference/ and "
            "data/reference_previous/ are unchanged.",
        ),
        ("replace", "reference/{name}.old", NOT_REPLACED),
        ("replace", "reference/{name}", NOT_REPLACED),
    ],
    ids=[
        "writing the new file",
        "copying the file in place",
        "moving the file in place aside",
        "moving the new file in",
    ],
)
def test_a_write_stopped_before_the_new_files_are_in_changes_neither_folder(
    sources, monkeypatch, function, file, message, name, stop
):
    before = a_second_write_waiting(sources)
    error = KeyboardInterrupt if stop == "ctrl+c" else access_denied
    stopped = stop_at(monkeypatch, function, file.format(name=name), error)
    with pytest.raises(KeyboardInterrupt if stop == "ctrl+c" else compare.CompareError) as caught:
        run(write=True)
    assert stopped  # the write did get that far
    if stop == "access denied":
        assert str(caught.value) == message.format(name=name)
    # The same files, byte for byte, and no .partial or .old file beside them: the pair that
    # the write before kept is still the one in data/reference_previous/.
    assert (reference_files(), previous_files()) == before

    assert run(write=True)[0].written  # with nothing in its way, the same write goes through
    assert previous_files() == before[0]


@pytest.mark.parametrize("first", [False, True], ids=["a later write", "a first write"])
@pytest.mark.parametrize("name", [TABLE, FLAGS])
def test_ctrl_c_as_a_copy_is_written_leaves_neither_the_copy_nor_a_folder_made_for_it(
    sources, monkeypatch, name, first
):
    if first:
        shutil.rmtree(config.DATA_DIR)  # nothing has been kept yet, and there is no data/ at all
        sources.set_ratio("2026-05-20", "1.040000")
        before = reference_files(), previous_files()
    else:
        before = a_second_write_waiting(sources)
    copy = config.REFERENCE_PREVIOUS_DIR / f"{name}.partial"
    real = Path.write_bytes

    def written_then_stopped(self, data):
        count = real(self, data)
        if self == copy:
            raise KeyboardInterrupt  # as the write returns: the copy is whole on disk
        return count

    monkeypatch.setattr(Path, "write_bytes", written_then_stopped)
    with pytest.raises(KeyboardInterrupt):
        run(write=True)
    # The copy was this write's own, so it is deleted, and so are the folders made for it.
    assert (reference_files(), previous_files()) == before
    assert config.DATA_DIR.exists() is not first


@pytest.mark.parametrize("name", [TABLE, FLAGS])
def test_a_read_only_reference_file_is_not_replaced(sources, name):
    before = a_second_write_waiting(sources)
    with marked_read_only(config.REFERENCE_DIR / name):
        message, _ = refused(write=True)
    assert message == (
        f"{name} is read-only; clear the read-only setting and run `uv run dfwload compare "
        "--write` again. reference/ is unchanged."
    )
    assert (reference_files(), previous_files()) == before


def test_a_refused_write_makes_no_folder_for_a_pair_it_did_not_replace(sources):
    shutil.rmtree(config.DATA_DIR)  # nothing has been kept yet, and there is no data/ at all
    before = reference_files()
    sources.set_ratio("2026-05-20", "1.040000")
    with marked_read_only(config.ARCHIVE_VS_OPERATIONAL_CSV):
        message, _ = refused(write=True)
    assert message.startswith(f"{TABLE} is read-only; ")
    assert reference_files() == before
    assert not config.DATA_DIR.exists()


def test_new_rows_that_the_build_would_refuse_are_not_written(sources, monkeypatch):
    before = a_second_write_waiting(sources)
    rows = compare.disagree_rows

    def ending_on_no_day_of_the_calendar(days):
        made = rows(days)
        made[-1]["end_local"] = "2026-02-30 00:00"
        return made

    monkeypatch.setattr(compare, "disagree_rows", ending_on_no_day_of_the_calendar)
    message, _ = refused(write=True)
    # The new flags file is read back through the build's own check before anything moves.
    # It holds the header, the two hand-set rows and three windows: the last of them, the
    # window of 20 May, is on line 6, and the stand-in gave it an end on 30 February.
    assert message == (
        "the new flags file does not pass the build's check (load_quality_flags.csv.partial: "
        "line 6: times must look like 2021-02-15 01:00, not '2026-02-30 00:00'); reference/ is "
        "unchanged."
    )
    assert (reference_files(), previous_files()) == before


def test_a_new_flags_file_that_cannot_be_read_back_is_not_said_to_fail_the_check(
    sources, monkeypatch
):
    before = a_second_write_waiting(sources)
    new_flags = config.QUALITY_FLAGS_CSV.with_name(f"{FLAGS}.partial")
    real = Path.open

    def opened(self, mode="r", *args, **options):
        # Written whole, then opened by another program before it is read back.
        if self == new_flags and "r" in mode:
            raise PermissionError(errno.EACCES, "Permission denied", str(self))
        return real(self, mode, *args, **options)

    monkeypatch.setattr(Path, "open", opened)
    message, _ = refused(write=True)
    # Its rows were never read, so nothing is said of them.
    assert message == (
        f"{FLAGS}.partial could not be read back for the build's check (Permission denied); "
        "another program may have it open. Close it and run `uv run dfwload compare --write` "
        "again. reference/ is unchanged."
    )
    assert (reference_files(), previous_files()) == before


def test_a_kept_file_that_cannot_be_replaced_leaves_its_copy_and_the_write_says_where(
    sources, monkeypatch
):
    replaced, kept = a_second_write_waiting(sources)
    stopped = stop_at(monkeypatch, "replace", f"data/reference_previous/{TABLE}", access_denied)
    message, lines = refused(write=True)
    assert stopped
    # The write is reported first: the new files are in, whatever became of the old ones.
    assert lines[-4:] == [
        f"{WROTE}; the previous {FLAGS} is in data/reference_previous/",
        "next: `uv run dfwload build`",
        *INPUT_LINES[:2],
    ]
    assert message == NOT_KEPT.format(name=TABLE)
    assert previous_files() == {
        TABLE: kept[TABLE],  # still the one that the write before kept
        f"{TABLE}.partial": replaced[TABLE],  # the only copy of the table replaced: not deleted
        FLAGS: replaced[FLAGS],  # the other file is kept all the same
    }
    assert sorted(reference_files()) == [TABLE, FLAGS] and run()[1][-1] == "up to date"

    # A later write does not overwrite that copy with the table it replaces in its turn.
    sources.set_ratio("2026-05-21", "1.040000")
    before = reference_files(), previous_files()
    message, _ = refused(write=True)
    assert message == (
        f"data/reference_previous/{TABLE}.partial is left from an earlier write, and it may be "
        f"the only copy of {TABLE} as it was before that write. Rename it to {TABLE} in that "
        "folder, in place of the file of that name, or delete it; then run `uv run dfwload "
        "compare --write` again. reference/ and data/reference_previous/ are unchanged."
    )
    assert (reference_files(), previous_files()) == before

    folder = config.REFERENCE_PREVIOUS_DIR
    os.replace(folder / f"{TABLE}.partial", folder / TABLE)  # what both messages say to do
    assert previous_files() == replaced
    assert run(write=True)[0].written
    assert previous_files() == before[0]


def test_all_that_is_left_to_do_by_hand_is_said_at_once(sources, monkeypatch):
    a_second_write_waiting(sources)
    stop_at(monkeypatch, "replace", f"data/reference_previous/{FLAGS}", access_denied)
    stop_at(monkeypatch, "unlink", f"reference/{TABLE}.old", access_denied)
    message, lines = refused(write=True)
    assert lines[-4] == f"{WROTE}; the previous {TABLE} is in data/reference_previous/"
    assert message == f"{NOT_KEPT.format(name=FLAGS)} Besides, {LEFT_BEHIND.format(name=TABLE)}"


def test_a_first_copy_that_cannot_take_its_name_is_to_be_renamed_and_nothing_deleted(
    sources, monkeypatch
):
    # Nothing has been kept yet, so data/reference_previous/ has no file of that name in the
    # way: only the copy itself can be open elsewhere.
    replaced = reference_files()
    sources.set_ratio("2026-05-20", "1.040000")
    stopped = stop_at(monkeypatch, "replace", f"data/reference_previous/{TABLE}", access_denied)
    message, lines = refused(write=True)
    assert stopped
    assert lines[-4] == f"{WROTE}; the previous {FLAGS} is in data/reference_previous/"
    assert message == (
        "the new files are in reference/, but data/reference_previous/ could not be made to hold "
        f"just the files they replaced. {TABLE}.partial could not be renamed to {TABLE} there "
        "(Access is denied); another program may have it open. It is the copy from before this "
        f"write: once that program has closed it, rename it to {TABLE}. A later write does not "
        "overwrite that copy: it stops and says so."
    )
    assert previous_files() == {f"{TABLE}.partial": replaced[TABLE], FLAGS: replaced[FLAGS]}

    # A later write stops at that copy, as the message says, and has no kept file of that
    # name to speak of either.
    sources.set_ratio("2026-05-21", "1.040000")
    before = reference_files(), previous_files()
    message, _ = refused(write=True)
    assert message == (
        f"data/reference_previous/{TABLE}.partial is left from an earlier write, and it may be "
        f"the only copy of {TABLE} as it was before that write. Rename it to {TABLE} in that "
        "folder, or delete it; then run `uv run dfwload compare --write` again. reference/ and "
        "data/reference_previous/ are unchanged."
    )
    assert (reference_files(), previous_files()) == before

    folder = config.REFERENCE_PREVIOUS_DIR
    os.replace(folder / f"{TABLE}.partial", folder / TABLE)  # what the messages say to do
    assert previous_files() == replaced


def test_a_table_made_anew_leaves_no_older_table_among_the_kept_files(sources, monkeypatch):
    replaced, kept = a_second_write_waiting(sources)
    assert sorted(kept) == [TABLE, FLAGS]
    config.ARCHIVE_VS_OPERATIONAL_CSV.unlink()
    wrote = (
        f"wrote reference/{TABLE} and reference/{FLAGS} (151 new days, 0 revised days, 1 window "
        f"changed); the previous {FLAGS} is in data/reference_previous/; there was no {TABLE} "
        "before this write"
    )
    # First with the older table held open by another program, so that it stays.
    stop_at(monkeypatch, "unlink", f"data/reference_previous/{TABLE}", access_denied)
    message, lines = refused(write=True)
    assert lines[-4] == wrote
    assert message == (
        "the new files are in reference/, but data/reference_previous/ could not be made to hold "
        f"just the files they replaced. {TABLE}, kept there by an earlier write, could not be "
        f"deleted (Access is denied), and there was no {TABLE} before this write. Delete it by "
        "hand once no program has it open, or the folder holds files of two different writes."
    )
    assert previous_files() == {TABLE: kept[TABLE], FLAGS: replaced[FLAGS]}

    # Then the same write with nothing in its way: the older table goes, and the folder
    # holds the flags file alone, not a table and a flags file of two different writes.
    config.ARCHIVE_VS_OPERATIONAL_CSV.unlink()
    config.QUALITY_FLAGS_CSV.write_bytes(replaced[FLAGS])
    outcome, lines = run(write=True)
    assert outcome.written and lines[-4] == wrote
    assert previous_files() == {FLAGS: replaced[FLAGS]}


def test_a_copy_that_cannot_be_deleted_is_named_once_the_write_is_reported(
    sources, monkeypatch, capsys
):
    replaced, _ = a_second_write_waiting(sources)
    stopped = stop_at(monkeypatch, "unlink", f"reference/{TABLE}.old", access_denied)
    assert cli.main(["compare", "--write"]) == 1
    printed = capsys.readouterr()
    assert stopped
    assert printed.out.splitlines()[-4:] == [
        f"{WROTE}; the previous pair is in data/reference_previous/",
        "next: `uv run dfwload build`",
        *INPUT_LINES[:2],
    ]
    assert printed.err == f"error: {LEFT_BEHIND.format(name=TABLE)}\n"
    assert previous_files() == replaced  # kept all the same
    assert reference_files()[f"{TABLE}.old"] == replaced[TABLE]

    sources.set_ratio("2026-05-21", "1.040000")
    assert run(write=True)[0].written  # the copy left behind does not stop the next write
    assert sorted(reference_files()) == [TABLE, FLAGS]


def test_a_write_that_cannot_undo_its_moves_says_how_to_put_the_files_back(sources, monkeypatch):
    before = a_second_write_waiting(sources)
    real = os.replace
    failed = []

    def replace(source, target):
        # The new flags file cannot move in, and from then on nothing can be moved at all.
        if failed or Path(target) == config.QUALITY_FLAGS_CSV:
            failed.append(target)
            raise access_denied()
        real(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", replace)
        message, _ = refused(write=True)
    # Not "run it again", the build's advice: compare reads the files it replaces, and
    # reference/ now holds a new table, no flags file and both old files under .old names.
    assert message == (
        f"the write stopped while replacing {FLAGS}, and the files moved before it could not all "
        "be put back (Access is denied): reference/ may mix this write and the last one, and "
        "some files may be there only under a name ending in .old. In reference/, rename each "
        "file whose name ends in .old back to its name without .old, replacing the file of that "
        "name if there is one: the .old files are the files as they were before this write. Then "
        "run `uv run dfwload compare --write` again."
    )
    assert sorted(reference_files()) == [TABLE, f"{TABLE}.old", f"{FLAGS}.old"]
    assert previous_files() == before[1]

    for old in sorted(config.REFERENCE_DIR.glob("*.old")):
        os.replace(old, old.with_suffix(""))  # what the message says to do
    assert (reference_files(), previous_files()) == before
    assert run(write=True)[0].written
    assert previous_files() == before[0]


@pytest.mark.parametrize(
    "left", [f"reference/{FLAGS}.partial", f"data/reference_previous/{TABLE}.partial"]
)
def test_a_partial_file_that_cannot_be_deleted_does_not_hide_why_the_write_stopped(
    sources, monkeypatch, left
):
    before = a_second_write_waiting(sources)
    stop_at(monkeypatch, "replace", f"reference/{FLAGS}", access_denied)
    stop_at(monkeypatch, "unlink", left, access_denied)
    message, _ = refused(write=True)
    assert message == (
        f"{NOT_REPLACED.format(name=FLAGS)} Also, what is left of this write could not be "
        f"deleted: {left} (Access is denied). Nothing needs it: delete it by hand once no program "
        "has it open."
    )
    # Both folders are as they were, but for that one file.
    folder, name = left.rsplit("/", 1)
    reference, previous = reference_files(), previous_files()
    assert (reference if folder == "reference" else previous).pop(name)
    assert (reference, previous) == before

    assert run(write=True)[0].written  # the file left behind does not stop the next write
    assert sorted(reference_files()) == [TABLE, FLAGS] and previous_files() == before[0]


def test_ctrl_c_with_a_partial_file_that_cannot_be_deleted_ends_with_a_warning(
    sources, monkeypatch
):
    a_second_write_waiting(sources)
    stop_at(monkeypatch, "replace", f"reference/{FLAGS}", KeyboardInterrupt)
    stop_at(monkeypatch, "unlink", f"reference/{FLAGS}.partial", access_denied)
    lines: list[str] = []
    with pytest.raises(KeyboardInterrupt):  # still Ctrl+C, which the command line reports
        compare.compare(write=True, log=lines.append)
    assert lines[-1] == (
        f"warning: what is left of this write could not be deleted: reference/{FLAGS}.partial "
        "(Access is denied). Nothing needs it: delete it by hand once no program has it open."
    )


@pytest.mark.parametrize(
    ("function", "file"),
    [
        ("unlink", f"reference/{TABLE}.old"),
        ("replace", f"data/reference_previous/{TABLE}"),
        ("replace", f"data/reference_previous/{FLAGS}"),
    ],
    ids=["deleting what was moved aside", "keeping the table", "keeping the flags file"],
)
def test_ctrl_c_once_the_new_files_are_in_still_keeps_the_pair_they_replaced(
    sources, monkeypatch, function, file
):
    replaced, _ = a_second_write_waiting(sources)
    stopped = stop_at(monkeypatch, function, file, KeyboardInterrupt)
    with pytest.raises(KeyboardInterrupt):
        run(write=True)
    assert stopped
    assert previous_files() == replaced
    # Nor is anything left of what was moved aside, although its deletion was what stopped.
    assert sorted(reference_files()) == [TABLE, FLAGS]
    assert run()[1][-1] == "up to date"  # the new files are in


@pytest.mark.parametrize("arrives", ["as the moves return", "at the next call"])
def test_ctrl_c_between_the_moves_and_step_4_still_keeps_the_pair_they_replaced(
    sources, monkeypatch, arrives
):
    # Step 4 of compare._write is the one in which the copies of the pair that was replaced
    # take their names in data/reference_previous/.
    # The new files are in, and their copies have not taken their names yet. Python raises a
    # Ctrl+C that came during a call as that call returns, and one that is waiting at the
    # next call it gets to. Here that is the call that moves the files in, and then the first
    # call about a file that the write makes after it, whichever it is: a look at one, a
    # move or a deletion.
    replaced, _ = a_second_write_waiting(sources)
    moves = build._replace_all
    moved: list[bool] = []
    stopped: list[str] = []

    def moves_and_ctrl_c(*args, **options):
        moves(*args, **options)
        moved.append(True)
        if arrives == "as the moves return":
            stopped.append("the moves")
            raise KeyboardInterrupt

    def stopped_once(call, name):
        def stand_in(*args, **options):
            if moved and not stopped:
                stopped.append(name)
                raise KeyboardInterrupt
            return call(*args, **options)

        return stand_in

    monkeypatch.setattr(build, "_replace_all", moves_and_ctrl_c)
    for owner, name in ((Path, "exists"), (Path, "is_file"), (os, "replace"), (Path, "unlink")):
        monkeypatch.setattr(owner, name, stopped_once(getattr(owner, name), name))
    with pytest.raises(KeyboardInterrupt):
        run(write=True)
    assert stopped
    assert previous_files() == replaced
    assert sorted(reference_files()) == [TABLE, FLAGS] and run()[1][-1] == "up to date"


class Looks:
    """Path.exists and Path.is_file, counted while `on`, with one call stopped by Ctrl+C.

    Call number `at` raises KeyboardInterrupt, in its place or, with `after`, once it has
    returned: the two moments at which Python raises a Ctrl+C that came during the call.
    """

    def __init__(self, monkeypatch):
        self.on, self.count, self.at, self.after = False, 0, 0, False
        for name in ("exists", "is_file"):
            monkeypatch.setattr(Path, name, self.counted(getattr(Path, name)))

    def counted(self, look):
        def stand_in(path, **options):
            if not self.on:
                return look(path, **options)
            self.count += 1
            stop = self.count == self.at
            if stop and not self.after:
                raise KeyboardInterrupt
            found = look(path, **options)
            if stop:
                raise KeyboardInterrupt
            return found

        return stand_in


@pytest.mark.parametrize("first", [True, False], ids=["a first write", "a later write"])
def test_ctrl_c_at_any_look_at_a_file_leaves_whole_pairs_in_both_folders(
    sources, monkeypatch, first
):
    # A write asks many times whether a file or a folder is there, and Ctrl+C can come
    # during any of those calls. Each one is stopped in turn. Whatever the write had done by
    # then, either both folders are as they were, or reference/ holds the new pair and
    # data/reference_previous/ the pair that it replaced.
    if first:
        shutil.rmtree(config.DATA_DIR)  # nothing has been kept yet, and there is no data/
        sources.set_ratio("2026-05-20", "1.040000")
    else:
        a_second_write_waiting(sources)
    reference, previous = reference_files(), previous_files()

    def as_they_were() -> None:
        """Put both folders back as they were before the write, with no data/ if there was none."""
        shutil.rmtree(config.REFERENCE_DIR)
        shutil.rmtree(config.DATA_DIR, ignore_errors=True)
        for folder, files in (
            (config.REFERENCE_DIR, reference),
            (config.REFERENCE_PREVIOUS_DIR, previous),
        ):
            for name, content in files.items():
                folder.mkdir(parents=True, exist_ok=True)
                (folder / name).write_bytes(content)

    def folders() -> tuple[dict[str, bytes], dict[str, bytes], bool]:
        """reference/ and data/reference_previous/ as they are now, and whether data/ is there."""
        return reference_files(), previous_files(), config.DATA_DIR.exists()

    # What compare asks of _write is noted, so that the same write can be asked for again
    # without the comparison being worked out each time.
    write = compare._write
    asked = []

    def noted(texts, **how):
        asked.append((texts, how))
        return write(texts, **how)

    monkeypatch.setattr(compare, "_write", noted)
    assert run(write=True)[0].written
    [(texts, how)] = asked
    unchanged, written = (reference, previous, not first), (reference_files(), reference, True)
    assert folders() == written

    looks = Looks(monkeypatch)
    as_they_were()
    looks.on = True
    write(texts, **how)
    looks.on = False
    in_all = looks.count
    # The write looks at data/reference_previous/ and at every folder above it, so how many
    # looks there are depends on where pytest makes the temporary folder: no exact count.
    assert folders() == written and in_all >= 10  # the folders, and each file five times
    as_they_were()
    for at in range(1, in_all + 1):
        for after in (False, True):
            looks.count, looks.at, looks.after, looks.on = 0, at, after, True
            with pytest.raises(KeyboardInterrupt):
                write(texts, **how)
            looks.on = False
            left = folders()
            when = "just after" if after else "in place of"
            assert left in (unchanged, written), f"Ctrl+C {when} look {at} of {in_all}"
            if left != unchanged:
                as_they_were()


def test_ctrl_c_with_a_file_moved_aside_that_cannot_be_deleted_ends_with_a_warning(
    sources, monkeypatch
):
    replaced, _ = a_second_write_waiting(sources)
    # Ctrl+C the first time the file is to be deleted, and another program has it open when
    # the write tries again on its way out. (The stand-in set last is asked first.)
    stop_at(monkeypatch, "unlink", f"reference/{TABLE}.old", access_denied)
    stop_at(monkeypatch, "unlink", f"reference/{TABLE}.old", KeyboardInterrupt)
    lines: list[str] = []
    with pytest.raises(KeyboardInterrupt):  # still Ctrl+C, which the command line reports
        compare.compare(write=True, log=lines.append)
    assert lines[-1] == f"warning: {LEFT_BEHIND.format(name=TABLE)}"
    assert previous_files() == replaced
    # The other file that was moved aside is deleted all the same.
    assert reference_files()[f"{TABLE}.old"] == replaced[TABLE]
    assert sorted(reference_files()) == [TABLE, f"{TABLE}.old", FLAGS]


def test_a_last_move_that_cannot_be_undone_leaves_the_files_that_are_to_be_renamed(
    sources, monkeypatch
):
    # Ctrl+C just after the last move, and the new flags file cannot be moved back out: both
    # new files are in, and the message of the moves says to rename the .old files back. So
    # they are not deleted, as they are after a Ctrl+C alone.
    replaced, _ = a_second_write_waiting(sources)
    real = os.replace
    new_flags = config.REFERENCE_DIR / f"{FLAGS}.partial"

    def replace(source, target):
        if Path(target) == new_flags:
            raise access_denied()
        real(source, target)
        if Path(source) == new_flags:
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", replace)
        message, _ = refused(write=True)
    assert message.startswith(
        f"the write stopped while replacing {FLAGS}, and the files moved before it could not all "
        "be put back (Access is denied): "
    )
    assert "rename each file whose name ends in .old back to its name without .old" in message
    files = reference_files()
    assert sorted(files) == [TABLE, f"{TABLE}.old", FLAGS, f"{FLAGS}.old"]
    assert {name: files[f"{name}.old"] for name in (TABLE, FLAGS)} == replaced

    for old in sorted(config.REFERENCE_DIR.glob("*.old")):
        os.replace(old, old.with_suffix(""))  # what the message says to do
    assert reference_files() == replaced
    assert run(write=True)[0].written
    assert previous_files() == replaced


def test_a_file_left_aside_by_an_earlier_write_may_be_the_one_that_is_open(sources, monkeypatch):
    # The flags file is moved aside onto <name>.old. A file of that name left by a write
    # that crashed is replaced by that move, unless another program has it open: Windows
    # then refuses the move, and the message cannot tell which of the two files it is.
    reference, previous = a_second_write_waiting(sources)
    left = config.REFERENCE_DIR / f"{FLAGS}.old"
    left.write_bytes(b"left by a write that crashed")
    stopped = stop_at(monkeypatch, "replace", f"reference/{FLAGS}.old", access_denied)
    message, _ = refused(write=True)
    assert stopped
    assert message == (
        f"{FLAGS} could not be replaced (Access is denied); another program may have it open, or "
        f"have {FLAGS}.old open, a copy that an earlier write left behind. Close it and run `uv "
        "run dfwload compare --write` again. reference/ is unchanged."
    )
    assert reference_files() == {**reference, left.name: b"left by a write that crashed"}
    assert previous_files() == previous


def watch(monkeypatch, file: str) -> list[str]:
    """Note each time `file` is written (Path.write_bytes) or deleted (Path.unlink).

    Neither is stopped. `file` is named from the project folder; the list returned holds
    the names of the calls made on it, in order.
    """
    wanted = config.PROJECT_ROOT / file
    seen: list[str] = []

    def noted(call, name):
        def stand_in(path, *args, **options):
            if path == wanted:
                seen.append(name)
            return call(path, *args, **options)

        return stand_in

    for name in ("write_bytes", "unlink"):
        monkeypatch.setattr(Path, name, noted(getattr(Path, name), name))
    return seen


@pytest.mark.parametrize("stop", ["access denied", "ctrl+c"])
def test_a_copy_left_by_an_earlier_write_is_neither_written_again_nor_deleted(
    sources, monkeypatch, stop
):
    # Write 1 adds a window. Write 2 revises a day, which leaves the flags file as it is, and
    # cannot give the copy of that file its name: the copy stays as <name>.partial, and the
    # message says to rename it. It holds what the flags file in place still holds.
    oldest = reference_files()
    sources.set_ratio("2026-04-20", "1.040000")
    assert run(write=True)[0].written
    first = reference_files()
    sources.set_ratio("2026-05-20", "1.001000")
    with monkeypatch.context() as patch:
        stop_at(patch, "replace", f"data/reference_previous/{FLAGS}", access_denied)
        assert refused(write=True)[0] == NOT_KEPT.format(name=FLAGS)
    second, kept = reference_files(), previous_files()
    assert second[FLAGS] == first[FLAGS] and second[TABLE] != first[TABLE]
    assert kept == {TABLE: first[TABLE], FLAGS: oldest[FLAGS], f"{FLAGS}.partial": first[FLAGS]}

    # Write 3, another revision, is stopped before its new files are in. The copy is not one
    # that it made: it is still there, untouched, and the message has nothing to say of it.
    touched = watch(monkeypatch, f"data/reference_previous/{FLAGS}.partial")
    sources.set_ratio("2026-05-21", "1.001000")
    with monkeypatch.context() as patch:
        if stop == "ctrl+c":
            stop_at(patch, "replace", f"reference/{TABLE}.old", KeyboardInterrupt)
            with pytest.raises(KeyboardInterrupt):
                run(write=True)
        else:
            stop_at(patch, "replace", f"reference/{TABLE}.old", access_denied)
            assert refused(write=True)[0] == NOT_REPLACED.format(name=TABLE)
    assert (reference_files(), previous_files()) == (second, kept)
    assert not touched

    # The same write with nothing in its way uses the copy as it is, and gives it its name:
    # the folder holds the pair that this write replaced, and nothing else.
    assert run(write=True)[0].written
    assert previous_files() == second
    assert not touched


def test_from_table_reads_nothing_in_data_raw(sources, monkeypatch):
    def must_not_run(*args, **kwargs):
        raise AssertionError("compare --from-table read data/raw")

    shutil.rmtree(config.DATA_DIR)
    for module, name in (
        (eia, "read_operational"),
        (build, "build_load"),
        (download, "read_manifest"),
    ):
        monkeypatch.setattr(module, name, must_not_run)
    outcome, lines = run(from_table=True)
    assert outcome.up_to_date
    assert lines == [
        "inputs: the paired_hours and ratio columns of reference/archive_vs_operational_daily.csv "
        "and the suspect and load_shed windows of reference/load_quality_flags.csv; nothing in "
        "data/raw is read",
        "the comparison runs from 2026-01-01 to 2026-05-31 (151 days), as in the current table",
        "up to date",
    ]
    assert not config.DATA_DIR.exists()


def test_from_table_needs_a_table(root):
    config.QUALITY_FLAGS_CSV.write_bytes(BASE_FLAGS)
    with pytest.raises(compare.CompareError, match="there is no table to start from"):
        run(from_table=True)


def edit_line_5(text: str, field: int, value: str) -> str:
    """The table text with one field of line 5 (the row of 4 January 2026) replaced."""
    lines = text.split("\n")
    fields = lines[4].split(",")
    fields[field] = value
    lines[4] = ",".join(fields)
    return "\n".join(lines)


# Each case: which field of line 5 is replaced (counted from 0, in the order of the header),
# what is put there, and what compare then says. The examples in the messages are compare's
# own: 2019-05-27 and 0.995285 are the day and the ratio of the first row of the table as
# shipped, 0.997256 is the usual level of 13 of its days between 4 July and 1 September
# 2026, and -0.012345 is made up (no row of the table holds it).
@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        (6, "0,0", "line 5: expected 7 fields, found 8"),
        (0, "2026-1-04", "line 5: '2026-1-04' is not a day such as 2019-05-27"),
        (0, "2026-02-30", "line 5: '2026-02-30' is not a day of the calendar"),
        (
            0,
            "2026-01-05",
            "line 5: 2026-01-05 does not follow 2026-01-03; the table has every day of the "
            "comparison, each once and in order",
        ),
        (
            1,
            "24.0",
            "line 5: paired_hours '24.0' is not a whole number as the table writes it, such as 0 "
            "or 24",
        ),
        (
            1,
            "024",
            "line 5: paired_hours '024' is not a whole number as the table writes it, such as 0 "
            "or 24",
        ),
        (1, "26", "line 5: paired_hours is 26, but a day has 25 hours at most"),
        (1, "100", "line 5: paired_hours is 100, but a day has 25 hours at most"),
        (
            2,
            "1.00000",
            "line 5: ratio '1.00000' is neither empty nor a number as the table writes it, with 6 "
            "decimals, such as 0.995285",
        ),
        (
            2,
            "01.000003",
            "line 5: ratio '01.000003' is neither empty nor a number as the table writes it, with "
            "6 decimals, such as 0.995285",
        ),
        (
            2,
            "-1.000003",  # a sign is for a deviation: no ratio of two loads has one
            "line 5: ratio '-1.000003' is neither empty nor a number as the table writes it, with "
            "6 decimals, such as 0.995285",
        ),
        (2, "0.000000", "line 5: a ratio of 0 is not a ratio of two loads"),
        (
            1,
            "19",
            "line 5: a day with 19 paired hours has a ratio, but a day has one exactly when it has "
            "20 paired hours or more",
        ),
        (
            2,
            "",
            "line 5: a day with 24 paired hours lacks a ratio, but a day has one exactly when it "
            "has 20 paired hours or more",
        ),
        # The four columns that the rule fills are worked out again whatever they hold, but
        # only what the table can hold is read: a difference then has a cause to report.
        (3, "2", "line 5: eligible '2' is neither 0 nor 1"),
        (3, "", "line 5: eligible '' is neither 0 nor 1"),
        (6, "x", "line 5: flagged 'x' is neither 0 nor 1"),
        (6, "0\r\r", "line 5: flagged '0\\r' is neither 0 nor 1"),  # a line that ends CR CR LF
        (
            4,
            "abc",
            "line 5: usual 'abc' is neither empty nor a number as the table writes it, with 6 "
            "decimals, such as 0.997256",
        ),
        (
            4,
            "1.00005",
            "line 5: usual '1.00005' is neither empty nor a number as the table writes it, with 6 "
            "decimals, such as 0.997256",
        ),
        (
            4,
            "01.000000",
            "line 5: usual '01.000000' is neither empty nor a number as the table writes it, with "
            "6 decimals, such as 0.997256",
        ),
        (
            5,
            "01.000000",
            "line 5: deviation '01.000000' is neither empty nor a number as the table writes it, "
            "with 6 decimals, such as -0.012345",
        ),
        (
            5,
            "-0.000000",
            "line 5: deviation '-0.000000' is neither empty nor a number as the table writes it, "
            "with 6 decimals, such as -0.012345",
        ),
        (
            5,
            "+0.000047",
            "line 5: deviation '+0.000047' is neither empty nor a number as the table writes it, "
            "with 6 decimals, such as -0.012345",
        ),
    ],
)
def test_a_malformed_table_is_refused_with_its_line(sources, field, value, message):
    table = config.ARCHIVE_VS_OPERATIONAL_CSV
    table.write_bytes(edit_line_5(normalised(table), field, value).encode())
    for options in ({"from_table": True}, {}):
        with pytest.raises(compare.CompareError) as caught:
            run(**options)
        assert str(caught.value) == f"archive_vs_operational_daily.csv: {message}"


def test_a_day_that_is_flagged_but_not_usable_is_refused(sources):
    table = config.ARCHIVE_VS_OPERATIONAL_CSV
    text = edit_line_5(edit_line_5(normalised(table), 3, "0"), 6, "1")
    table.write_bytes(text.encode())
    message, _ = refused(from_table=True)
    assert message == (
        "archive_vs_operational_daily.csv: line 5: flagged is 1 and eligible is 0, but the rule "
        "flags no day that it does not use"
    )


def test_a_day_can_have_25_paired_hours(sources):
    # The day on which the clocks go back has 25; with --from-table the hours are the table's.
    table = config.ARCHIVE_VS_OPERATIONAL_CSV
    table.write_bytes(edit_line_5(normalised(table), 1, "25").encode())
    assert run(from_table=True)[0].up_to_date


@pytest.mark.parametrize(
    "restyle",
    [
        lambda data: data.removesuffix(b"\n"),
        lambda data: data + b"\n\n",
        lambda data: data.replace(b"\n", b"\r\n").removesuffix(b"\r\n"),
        lambda data: BOM + data.replace(b"\n", b"\r\n") + b"\r\n",
    ],
    ids=[
        "no line end after the last line",
        "empty lines at the end",
        "CRLF, none after the last line",
        "a byte-order mark, CRLF and an empty line at the end",
    ],
)
def test_a_table_that_differs_only_in_how_it_ends_is_up_to_date(sources, restyle):
    table = config.ARCHIVE_VS_OPERATIONAL_CSV
    plain = table.read_bytes()
    table.write_bytes(restyle(plain))
    files = reference_files()
    for options in ({"from_table": True}, {}):
        outcome, lines = run(**options)
        assert outcome.up_to_date
        assert lines[-2:] == [
            "reference/archive_vs_operational_daily.csv differs from what --write writes only in "
            "line ends, a byte-order mark, quoting or blank lines; that alone is not a change, "
            "and --write rewrites such a file only together with a real change",
            "up to date",
        ]
        assert run(write=True, **options)[1][-1] == "nothing to change; nothing was written"
    assert reference_files() == files and not config.REFERENCE_PREVIOUS_DIR.exists()
    # Read as the writer writes it, whatever the file ends with: by compare, and by the test
    # below of the table that comes with the project, which no --write would restyle either.
    assert compare.read_table(table)[0] == as_compared(table) == plain.decode()


def test_an_empty_line_inside_the_table_is_refused_as_such(sources):
    table = config.ARCHIVE_VS_OPERATIONAL_CSV
    lines = normalised(table).split("\n")
    table.write_bytes("\n".join([*lines[:5], "", *lines[5:]]).encode())
    for options in ({"from_table": True}, {}):
        message, _ = refused(**options)
        assert message == (
            "archive_vs_operational_daily.csv: line 6 is empty; the table has one line for every "
            "day and none between them, so delete that line"
        )


@pytest.mark.parametrize(
    ("line_end", "hint"),
    [
        (b"\r", "; the file has CR-only line ends, so save it with LF or CRLF line ends"),
        (b";", ""),  # one long first line for another reason
    ],
    ids=["CR-only line ends", "no line ends"],
)
def test_a_first_line_that_is_the_whole_file_is_quoted_by_its_start_only(sources, line_end, hint):
    table = config.ARCHIVE_VS_OPERATIONAL_CSV
    table.write_bytes(table.read_bytes().replace(b"\n", line_end))
    message, _ = refused(from_table=True)
    # 80 characters of the line: the header, the line end and 24 characters of the first row.
    start = compare.TABLE_HEADER + line_end.decode() + "2026-01-01,24,1.000000,1"
    assert len(start) == 80
    assert message == (
        f"archive_vs_operational_daily.csv: line 1: the header must be {compare.TABLE_HEADER!r}, "
        f"not {start + '...'!r}{hint}"
    )


def test_a_first_line_of_80_characters_is_quoted_whole(sources):
    # 80 is compare._QUOTED: a first line of that length is quoted whole, a longer one by
    # its first 80 characters.
    table = config.ARCHIVE_VS_OPERATIONAL_CSV
    first = compare.TABLE_HEADER.ljust(80, "x")
    table.write_bytes(table.read_bytes().replace(compare.TABLE_HEADER.encode(), first.encode()))
    message, _ = refused(from_table=True)
    assert message.endswith(f", not {first!r}")


def test_a_header_with_a_cr_before_its_line_end_is_not_taken_for_cr_only_line_ends(sources):
    # Line ends of CR CR LF, as a file gets that was turned to CRLF twice: every line is
    # there, the first with a CR left at its end, so the advice for CR-only is not given.
    table = config.ARCHIVE_VS_OPERATIONAL_CSV
    table.write_bytes(table.read_bytes().replace(b"\n", b"\r\r\n"))
    message, _ = refused(from_table=True)
    found = compare.TABLE_HEADER + "\r"
    assert message == (
        f"archive_vs_operational_daily.csv: line 1: the header must be {compare.TABLE_HEADER!r}, "
        f"not {found!r}"
    )


def test_a_difference_that_no_cause_explains_is_shown_by_its_first_line(sources):
    # Flagged by hand, on a day that is usable but nowhere near 2 percent: the columns that
    # the rule fills from the ratios do not go with them, and no input or window differs.
    table = config.ARCHIVE_VS_OPERATIONAL_CSV
    found = normalised(table).split("\n")[4]
    assert found.startswith("2026-01-04,24,1.000003,1,") and found.endswith(",0")
    edited = found.removesuffix("0") + "1"
    table.write_bytes(edit_line_5(normalised(table), 6, "1").encode())
    for options in ({"from_table": True}, {}):
        outcome, lines = run(**options)
        assert not outcome.up_to_date
        command = "uv run dfwload compare" + (" --from-table" if options else "")
        assert lines[-3:] == [
            "reference/archive_vs_operational_daily.csv is not what the rule makes of its own "
            "paired_hours and ratio columns, though no input and no window differs. The first "
            f"line that differs is line 5: {edited!r} in the file, {found!r} by the rule; the "
            "file may have been edited by hand",
            pinned(
                "1 day up to 2026-09-01 would change between flagged and not flagged (2026-01-04)",
                command=command,
            ),
            f"0 new days, 0 revised days, 0 windows changed: `{command} --write` replaces both "
            "files",
        ]
    assert run(from_table=True, write=True)[0].written
    assert normalised(table).split("\n")[4] == found


def test_a_cause_that_is_named_is_not_followed_by_the_first_line_that_differs(sources):
    table = config.ARCHIVE_VS_OPERATIONAL_CSV
    table.write_bytes(edit_line_5(normalised(table), 6, "1").encode())
    sources.set_ratio("2026-05-20", "1.001000")
    _, lines = run()
    assert any(line.startswith("revised data: 1 day") for line in lines)
    assert not any("the rule makes of its own" in line for line in lines)


def edit_row_of(day_text: str, field: int, value: str) -> tuple[int, str, str]:
    """Replace one field of a day's row in the daily table, as an edit by hand would.

    Gives the number of the line in the file, the row as the rule made it and the row as
    the file has it now.
    """
    table = config.ARCHIVE_VS_OPERATIONAL_CSV
    lines = normalised(table).split("\n")
    index = next(index for index, line in enumerate(lines) if line.startswith(f"{day_text},"))
    made = lines[index]
    fields = made.split(",")
    fields[field] = value
    lines[index] = ",".join(fields)
    table.write_bytes("\n".join(lines).encode())
    return index + 1, made, lines[index]


# The line on days whose usual level or deviation differs with no cause in reach, for one
# such day; {row} stands for the row as the file has it and as the rule makes it.
NO_CAUSE_IN_REACH = (
    "unexplained: 1 day ({day}) has another usual level or deviation, and no new, removed or "
    "revised day, nor one whose eligibility changed, is within 60 days of it. It is line "
    "{number} of reference/archive_vs_operational_daily.csv: {row}; the file may have been "
    "edited by hand"
)


def test_a_usual_level_edited_by_hand_is_shown_by_its_line_and_given_no_cause(sources):
    # 17 April is line 108 of the file. No input and no window differs, so no day in its
    # reach changed, and the report must not say that its usual level follows from one.
    # It is day 106 of the series, and the header is line 1. Its usual level as the rule made
    # it, 1.000100, is the middle one of the 105 ratios of days 46 to 150, two of them high.
    number, made, found = edit_row_of("2026-04-17", 4, "1.000000")
    assert number == 108 and made == "2026-04-17,24,1.000106,1,1.000100,0.000006,0"
    assert found == "2026-04-17,24,1.000106,1,1.000000,0.000006,0"
    for options in ({"from_table": True}, {}):
        outcome, lines = run(**options)
        assert outcome.knock_on == (day("2026-04-17"),) and not outcome.pinned_moved
        command = "uv run dfwload compare" + (" --from-table" if options else "")
        assert lines[2 if options else 3 :] == [
            "reference/archive_vs_operational_daily.csv is not what the rule makes of its own "
            "paired_hours and ratio columns, though no input and no window differs. The first "
            f"line that differs is line 108: {found!r} in the file, {made!r} by the rule; the "
            "file may have been edited by hand",
            "0 new days, 0 revised days, 0 windows changed, 1 day with another usual level: "
            f"`{command} --write` replaces both files",
        ]
    assert run(from_table=True, write=True)[0].written
    assert row_of("2026-04-17") == made


def test_a_usual_level_edited_by_hand_is_no_knock_on_of_a_window_worded_anew(sources):
    # The report has a line, on the window whose note was edited as well, but that names
    # no day that a usual level could follow from.
    number, made, found = edit_row_of("2026-04-17", 4, "1.000000")
    flags = config.QUALITY_FLAGS_CSV
    flags.write_bytes(flags.read_bytes().replace(b" at the time. ", b" then. "))
    outcome, lines = run()
    assert outcome.knock_on == (day("2026-04-17"),)
    assert lines[3:] == [
        "windows: 0 added, 0 removed, 1 with the same days and another text",
        "  rewritten 2026-03-01 to 2026-03-02: note only",
        NO_CAUSE_IN_REACH.format(
            day="2026-04-17", number=number, row=f"{found!r} in the file, {made!r} by the rule"
        ),
        f"0 new days, 0 revised days, 1 window changed, 1 day with another usual level: {VERDICT}",
    ]


@pytest.mark.parametrize(
    ("revised", "real", "edited", "with_it"),
    [
        (
            ("2026-02-15", "0.999000"),
            "30 days from 2026-01-02 to 2026-01-31",
            "2026-04-16",
            "31 days from 2026-01-02 to 2026-04-16",
        ),
        (("2026-02-15", "0.999000"), "30 days from 2026-01-02 to 2026-01-31", "2026-04-17", None),
        (("2026-05-20", "1.001000"), None, "2026-03-21", "one day"),
        (("2026-05-20", "1.001000"), None, "2026-03-20", None),
    ],
    ids=[
        "60 days after the revised day",
        "61 days after it",
        "60 days before the revised day",
        "61 days before it",
    ],
)
def test_a_usual_level_edited_by_hand_counts_as_knock_on_only_within_60_days_of_a_cause(
    sources, revised, real, edited, with_it
):
    # The real knock-on of the revised day first. 15 February drops below every other
    # ratio: it was in the upper half of the ratios in reach of 2 to 31 January, so the
    # usual level of those 30 days moves, and no other (1 January has none: 60 usable days
    # in its reach). 20 May rises above every usual level in its reach, and moves none.
    sources.set_ratio(*revised)
    _, lines = run()
    knock_on = [KNOCK_ON.format(days=real)] if real else []
    assert on_usual_levels(lines) == knock_on

    # A usual level edited by hand is one more day with the same inputs and another usual
    # level. Within 60 days of the revised day it cannot be told from the knock-on of that
    # day, and is counted with it. Further away, no usual level draws on the revised day.
    number, made, found = edit_row_of(edited, 4, "1.000000")
    outcome, lines = run()
    assert day(edited) in outcome.knock_on
    if with_it == "one day":
        # The edited day is the only one: the line names it and speaks of one day.
        assert on_usual_levels(lines) == [KNOCK_ON_OF_ONE_DAY.format(day=edited)]
    elif with_it:
        assert on_usual_levels(lines) == [KNOCK_ON.format(days=with_it)]
    else:
        unexplained = NO_CAUSE_IN_REACH.format(
            day=edited, number=number, row=f"{found!r} in the file, {made!r} by the rule"
        )
        assert on_usual_levels(lines) == [*knock_on, unexplained]
        assert lines[-2] == unexplained
    assert lines[-1] == f"0 new days, 1 revised day, 0 windows changed: {VERDICT}"


def test_days_without_a_cause_in_reach_are_counted_and_the_first_is_shown(sources):
    # A revision that moves no usual level, and three rows edited by hand far from it: the
    # usual level of two days in a row, and the deviation of a third.
    sources.set_ratio("2026-05-20", "1.001000")
    assert run()[0].knock_on == ()
    number, made, found = edit_row_of("2026-01-04", 4, "1.000000")
    edit_row_of("2026-01-05", 4, "1.000000")
    edit_row_of("2026-03-10", 5, "0.012345")
    outcome, lines = run()
    assert outcome.knock_on == (day("2026-01-04"), day("2026-01-05"), day("2026-03-10"))
    assert number == 5 and lines[-2:] == [
        "unexplained: 3 days (2026-01-04 to 2026-01-05, 2026-03-10) have another usual level or "
        "deviation, and no new, removed or revised day, nor one whose eligibility changed, is "
        "within 60 days of them. The first is line 5 of "
        f"reference/archive_vs_operational_daily.csv: {found!r} in the file, {made!r} by the "
        "rule; the file may have been edited by hand",
        f"0 new days, 1 revised day, 0 windows changed: {VERDICT}",
    ]
    assert not any(line.startswith("knock-on: ") for line in lines)


def test_causes_of_two_kinds_are_each_found_for_the_days_in_their_reach(sources):
    # New days after the end move the usual level of days near it, and a revised day in
    # February that of 30 days in January (see the test above). Each of those days has a
    # cause in reach, of one kind or the other, whatever order the kinds come in.
    sources.extend("2026-06-10")
    sources.set_ratio("2026-02-15", "0.999000")
    outcome, lines = run()
    knock_on = outcome.knock_on
    assert knock_on[0] == day("2026-01-02") and knock_on[-1] == END
    assert day("2026-01-31") in knock_on and day("2026-05-01") in knock_on
    assert on_usual_levels(lines) == [
        KNOCK_ON.format(days=f"{len(knock_on)} days from 2026-01-02 to {END}")
    ]


def test_causes_of_two_kinds_in_the_other_date_order_are_each_found_too(sources):
    # New days before the start of the table, and a revised day after them: the kinds come
    # in the other date order than in the test above.
    series_over(sources, "2026-02-01", "2026-05-31")
    assert run(write=True, force=True)[0].written
    series_over(sources, "2026-01-01", "2026-05-31")
    sources.set_ratio("2026-04-20", "0.999000")
    outcome, lines = run()
    assert outcome.new_days and outcome.revised_days == (day("2026-04-20"),)
    # Every day from 1 February to 10 May, 99 days, but 20 April itself, which is revised. The
    # new days of January are in reach of the days up to 1 April. 20 April drops below every
    # other ratio; it was already below the usual level of the days from 11 May on, so their
    # level stays where it was.
    assert on_usual_levels(lines) == [KNOCK_ON.format(days="98 days from 2026-02-01 to 2026-05-10")]


def test_the_line_of_a_day_without_a_cause_is_counted_in_the_file_as_it_is(sources):
    # New days before the start: the new table starts 31 days before the file does, and
    # the line that is quoted is the file's own.
    series_over(sources, "2026-02-01", "2026-05-31")
    assert run(write=True, force=True)[0].written
    series_over(sources, "2026-01-01", "2026-05-31")
    number, made, found = edit_row_of("2026-04-17", 4, "1.000000")  # 75 days after 1 February
    outcome, lines = run()
    assert outcome.new_days == tuple(days_from(START, day("2026-01-31")))
    assert number == 77 and lines[-2] == NO_CAUSE_IN_REACH.format(
        day="2026-04-17", number=77, row=f"{found!r} in the file, {made!r} by the rule"
    )


def test_an_eligible_column_edited_by_hand_cannot_be_told_from_a_window_that_changed(sources):
    # The table is the only record of the windows that it was made with, so the line names
    # both causes. No usual level moves: the rule takes the day as the windows have it.
    edit_row_of("2026-01-04", 3, "0")
    outcome, lines = run(from_table=True)
    assert outcome.eligibility_changed == (day("2026-01-04"),) and outcome.knock_on == ()
    assert lines[2:] == [
        "eligibility: 1 day changed (2026-01-04): the suspect or load_shed windows differ from "
        "those behind the table, or the eligible column of the table was edited by hand",
        "0 new days, 0 revised days, 0 windows changed, 1 day with another eligibility: "
        "`uv run dfwload compare --from-table --write` replaces both files",
    ]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"day,ratio\n2026-01-01,1.000000\n", "line 1: the header must be "),
        (b"day,paired_hours,ratio,eligible,usual,deviation,flagged\n", "the table has no days"),
        (b"\xff\xfe", "not UTF-8 text"),  # codecs.BOM_UTF16_LE: how a UTF-16 file can start
    ],
)
def test_a_table_without_rows_or_header_is_refused(sources, content, message):
    config.ARCHIVE_VS_OPERATIONAL_CSV.write_bytes(content)
    with pytest.raises(compare.CompareError, match=f"^archive_vs_operational_daily.csv: {message}"):
        run(from_table=True)


# What the readers of the two files add when the system will not let one be opened.
CLOSE_IT = "another program may have it open. Close it and run the same command again."


def held_unshared(monkeypatch, file: Path) -> None:
    """Make every opening of `file` fail, as on Windows while another program holds it open
    without sharing it: the error carries the whole path, as the system's does."""

    def refused_by_the_system(call):
        def stand_in(path, *args, **options):
            if path == file:
                raise PermissionError(errno.EACCES, "Permission denied", str(path))
            return call(path, *args, **options)

        return stand_in

    for name in ("open", "read_bytes"):
        monkeypatch.setattr(Path, name, refused_by_the_system(getattr(Path, name)))


def test_a_table_that_another_program_holds_unshared_is_to_be_closed_there(sources, monkeypatch):
    before = reference_files()
    with monkeypatch.context() as patch:
        held_unshared(patch, config.ARCHIVE_VS_OPERATIONAL_CSV)
        for options in ({"from_table": True}, {}, {"write": True}):
            message, _ = refused(**options)
            # The reason in the system's words, without its number or the path: the message
            # names the file already.
            assert message == f"{TABLE}: cannot be read (Permission denied); {CLOSE_IT}"
    assert reference_files() == before and not config.REFERENCE_PREVIOUS_DIR.exists()


def test_a_flags_file_that_another_program_holds_unshared_is_to_be_closed_there(
    sources, monkeypatch
):
    held_unshared(monkeypatch, config.QUALITY_FLAGS_CSV)
    said = f"{FLAGS}: cannot be read (Permission denied); {CLOSE_IT}"
    with pytest.raises(compare.CompareError) as caught:
        compare.read_flags(config.QUALITY_FLAGS_CSV)
    assert str(caught.value) == said
    # compare has the build read the windows of the same file first, and the build's reader
    # says the same of it.
    with pytest.raises(build.BuildError) as caught:
        run(from_table=True)
    assert str(caught.value) == said


def test_a_manifest_that_another_program_holds_unshared_is_said_without_what_to_do_then(
    sources, monkeypatch
):
    put_in_data_raw({ERCOT_2026: ERCOT_ENTRY, eia_file("2026_Jan_Jun"): EIA_ENTRY})
    held_unshared(monkeypatch, config.MANIFEST_JSON)
    # The downloader stops at such a manifest, and its message ends with a sentence on what
    # to do then. This command goes on without the dates, so the reason stands alone in the
    # brackets, once, and the report ends as it would with the manifest.
    said = (
        f"the manifest cannot be read ({config.MANIFEST_JSON}: Permission denied; another "
        "program may have it open), so the dates of the files are not known, nor whether a file "
        "has changed since it was fetched"
    )
    outcome, lines = run()
    assert outcome == compare.Outcome(up_to_date=True)
    assert lines == [
        "archive: data/raw/ercot, 2026-01-01 00:00 to 2026-05-31 23:00 Central",
        "operational: data/raw/eia, 2026-01-01 00:00 to 2026-05-31 23:00 Central",
        said,
        INPUT_LINES[2],
        "up to date",
    ]

    # The same of an error that the system raises before the downloader reads the file.
    def refused() -> dict[str, dict]:
        raise PermissionError(errno.EACCES, "Permission denied", str(config.MANIFEST_JSON))

    monkeypatch.setattr(download, "read_manifest", refused)
    assert run()[1][2] == said


@pytest.mark.parametrize(
    ("read", "name"),
    [(compare.read_flags, FLAGS), (compare.read_table, TABLE)],
    ids=["the flags file", "the table"],
)
def test_a_reference_file_that_is_not_there_is_not_said_to_be_open_elsewhere(root, read, name):
    with pytest.raises(compare.CompareError) as caught:
        read(config.REFERENCE_DIR / name)
    assert str(caught.value) == f"{name}: cannot be read ({os.strerror(errno.ENOENT)})"


def test_a_flags_file_that_is_not_utf_8_is_refused_with_the_byte_that_is_not(root):
    config.QUALITY_FLAGS_CSV.write_bytes(b"\xff\xfe")
    with pytest.raises(compare.CompareError) as caught:
        compare.read_flags(config.QUALITY_FLAGS_CSV)
    assert str(caught.value) == (
        f"{FLAGS}: cannot be read ('utf-8' codec can't decode byte 0xff in position 0: invalid "
        "start byte)"
    )


# --- the command line ----------------------------------------------------------------------------
# cli.main returns the exit code of the command: 0 done, 1 a problem it reported, 130
# interrupted with Ctrl+C. A command line that it cannot read ends in SystemExit with code 2.
# DETAILS.md gives the four codes under "When a site says no".


def test_compare_is_a_command_of_its_own(monkeypatch):
    calls = []
    monkeypatch.setattr(compare, "compare", lambda **options: calls.append(options))
    monkeypatch.setattr(build, "build_all", lambda: pytest.fail("compare ran the build"))
    monkeypatch.setattr(
        download, "download_all", lambda *args, **kwargs: pytest.fail("compare ran a download")
    )
    assert cli.main(["compare"]) == 0
    assert cli.main(["compare", "--from-table"]) == 0
    assert cli.main(["compare", "--write", "--force"]) == 0
    assert calls == [
        {"from_table": False, "write": False, "force": False},
        {"from_table": True, "write": False, "force": False},
        {"from_table": False, "write": True, "force": True},
    ]


@pytest.mark.parametrize(
    "argv",
    [
        ["compare"],
        ["compare", "--from-table"],
        ["compare", "--write"],
        ["compare", "--from-table", "--write"],
        ["compare", "--write", "--force"],
        ["compare", "--from-table", "--write", "--force"],
    ],
    ids=" ".join,
)
def test_compare_itself_runs_no_download_and_no_build(sources, monkeypatch, capsys, argv):
    # Not the stand-in of the test above: here the comparison is worked out and, with
    # --write, written. A change waits in the series and another in the flags file, so
    # that each way of running the command has something to report or to write.
    def must_not_run(what: str):
        return lambda *args, **kwargs: pytest.fail(f"compare ran {what}")

    monkeypatch.setattr(build, "build_all", must_not_run("the build"))
    monkeypatch.setattr(download, "download_all", must_not_run("a download"))
    monkeypatch.setattr(download, "download_eia", must_not_run("the download of EIA's files"))
    sources.set_ratio("2026-05-20", "1.040000")
    flags = config.QUALITY_FLAGS_CSV
    flags.write_bytes(
        flags.read_bytes() + b"2026-04-10 10:00,2026-04-10 12:00,suspect,Made up too.,nobody\n"
    )
    before = reference_files()

    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    from_table = "--from-table" in argv
    if "--write" in argv:
        assert "\nnext: `uv run dfwload build`\n" in out
        assert reference_files() != before and previous_files() == before
        assert run(from_table=from_table)[1][-1] == "up to date"
    else:
        command = "uv run dfwload compare" + (" --from-table" if from_table else "")
        assert out.endswith(f": `{command} --write` replaces both files\n")
        assert reference_files() == before and not config.REFERENCE_PREVIOUS_DIR.exists()


@pytest.mark.parametrize(
    "argv", [["compare", "--force"], ["compare", "--from-table", "--force"]], ids=" ".join
)
def test_force_without_write_is_a_usage_error(monkeypatch, capsys, argv):
    monkeypatch.setattr(compare, "compare", lambda **options: pytest.fail("compare ran"))
    with pytest.raises(SystemExit) as stopped:
        cli.main(argv)
    assert stopped.value.code == 2
    # The usage line is that of `compare`, which shows --write, and not the one that only
    # lists the three commands.
    err = capsys.readouterr().err
    assert err.startswith("usage: dfwload compare [-h] [--from-table] [--write] [--force]\n")
    assert err.endswith(
        "dfwload compare: error: --force goes with --write, to write a table shorter than the "
        "current one\n"
    )


@pytest.mark.parametrize(
    "error",
    [
        compare.CompareError("archive_vs_operational_daily.csv: line 5: made up"),
        eia.EIAError("no EIA files under data/raw/eia; made up"),
    ],
)
def test_a_refused_comparison_is_reported_without_a_traceback(monkeypatch, capsys, error):
    def refuse(**options):
        raise error

    monkeypatch.setattr(compare, "compare", refuse)
    assert cli.main(["compare"]) == 1
    assert capsys.readouterr().err == f"error: {error}\n"


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["compare"], "interrupted; nothing was written."),
        (["compare", "--from-table"], "interrupted; nothing was written."),
        (
            ["compare", "--write"],
            "interrupted; the two reference files were either both replaced or both left as they "
            "were. Run `uv run dfwload compare` to see which.",
        ),
        (
            ["compare", "--from-table", "--write"],
            "interrupted; the two reference files were either both replaced or both left as they "
            "were. Run `uv run dfwload compare --from-table` to see which.",
        ),
    ],
)
def test_ctrl_c_during_a_comparison_says_what_was_written(monkeypatch, capsys, argv, message):
    def interrupted(**options):
        raise KeyboardInterrupt

    monkeypatch.setattr(compare, "compare", interrupted)
    assert cli.main(argv) == 130
    assert capsys.readouterr().err == f"{message}\n"


# --- the two reference files, remade from the table's own columns --------------------------------
# These three read reference/archive_vs_operational_daily.csv and
# reference/load_quality_flags.csv as they stand in the project, and write nothing there.
# They hold the pair to the rule: the eligible, usual, deviation and flagged columns of the
# table and the sources_disagree rows of the flags file are what the rule makes of the
# table's own paired_hours and ratio columns and of the suspect and load_shed windows.
# Whether those two columns are what the files in data/raw give is not tested here:
# test_the_ratio_column_is_what_the_files_in_data_raw_give in tests/test_data_integrity.py
# does that, once EIA's files are there. If one of the three fails,
# `uv run dfwload compare --from-table` says what differs and writes nothing; DETAILS.md,
# "reference/archive_vs_operational_daily.csv", says how the table is made again.


def reference_rows() -> list[compare.Day]:
    """The rule applied to the paired_hours and ratio columns of the reference table.

    The suspect and load_shed windows of the reference flags file block their days, as
    they do in `compare --from-table`.
    """
    _, written = compare.read_table(REFERENCE_TABLE)
    return compare.rule_rows(
        [row.day for row in written],
        {row.day: row.paired_hours for row in written},
        {row.day: row.ratio for row in written},
        compare.blocked_days(build.read_quality_flags(REFERENCE_FLAGS)),
    )


def test_the_rule_remakes_the_reference_table_byte_for_byte():
    # Byte for byte as compare compares it: a copy that an editor saved in its own style is
    # the same table, and no `compare --write` would put it back in the writer's.
    assert compare.table_text(reference_rows()) == as_compared(REFERENCE_TABLE)


def test_the_rule_remakes_the_records_of_the_reference_flags_file():
    # Record for record, which is how compare compares the flags file: a copy without its
    # last line end, or with every field quoted, holds the same records, and no `compare
    # --write` would put it back in the writer's style. That style has a test of its own.
    disagree = compare.disagree_rows(reference_rows())
    records = compare.read_flags(REFERENCE_FLAGS)
    assert compare.merge_flags(records, disagree) == records
    # Placed afresh among the hand-set rows alone, each window lands where the file has it.
    quality = records[0].index("quality")
    hand_set = [record for record in records if record[quality] != compare.DISAGREE]
    assert len(hand_set) < len(records)
    assert compare.merge_flags(hand_set, disagree) == records


def test_the_reference_files_are_up_to_date_with_their_own_table(root, capsys):
    shutil.copyfile(REFERENCE_TABLE, config.ARCHIVE_VS_OPERATIONAL_CSV)
    shutil.copyfile(REFERENCE_FLAGS, config.QUALITY_FLAGS_CSV)
    outcome, lines = run(from_table=True)
    assert outcome.up_to_date and lines[-1] == "up to date"
    assert cli.main(["compare", "--from-table", "--write"]) == 0
    assert capsys.readouterr().out.endswith("\nnothing to change; nothing was written\n")
    assert config.ARCHIVE_VS_OPERATIONAL_CSV.read_bytes() == REFERENCE_TABLE.read_bytes()
    assert config.QUALITY_FLAGS_CSV.read_bytes() == REFERENCE_FLAGS.read_bytes()
    # Nothing was written, so no pair was kept and no data/ was made for one.
    assert not config.DATA_DIR.exists()
