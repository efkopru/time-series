# Copyright (c) 2026 Esad Kopru
# SPDX-License-Identifier: MIT
"""Checks on the real processed files, against figures from an independent profile of the sources.

Most of these tests read what `uv run dfwload download` and `uv run dfwload build`
produce. They are skipped until those files exist, and a test that needs hours
from years a partial build left out is skipped as well. They cover what unit
tests on synthetic sheets cannot: that the real archive files were read with the
right clock, that nothing was lost or shifted on the clock-change days, and that
the numbers agree with an independent reading of the same files. The tests of
the code sources_disagree need only the two tables in reference/, which come
with the project, so they always run: they check its windows against the rule
that config describes, applied to the daily table. The one that checks the
table's ratio column against EIA's files is skipped until `uv run dfwload
download --only eia` has put them in data/raw/eia.

The reference figures were taken in early December 2026. Figures for finished
years should never change; the counts per quality code follow the flags file.
The one for 2026 can, and its test says so.

Where a pinned figure can be read again. The load figures stand in
data/processed/load_hourly.parquet (config.LOAD_PARQUET): the column
north_central in MW, with ts_utc, the UTC start of the hour, and ts_local, the
same instant in US Central time. The build places every row of ERCOT's yearly
workbooks by its position, so the same values stand in data/raw/ercot/<year>/:
the header is sheet row 1, the first hour of the local year is on sheet row 2,
and hour number n on sheet row n + 1. The figures of the comparison stand in
the two tables in reference/, and the population figures in the two Census
files under data/raw/census. The comment at each figure says which rows or
cells it is, or how to work it out.

How to run: `uv run pytest tests/test_data_integrity.py` for this file alone.
The 56 tests that take the fixture load, hourly_weather, people or dataset are
the ones skipped without data/processed; the README counts them, with three of
tests/test_report.py, under "Getting started". DETAILS.md's sections "What is where",
"Time" and "Data quality" describe the files, the clock and the quality codes that are
checked here.
"""

from __future__ import annotations

import codecs
import re
from pathlib import Path

import pandas as pd
import pytest

from dfwload import build, compare, config, ercot

# The four files that `uv run dfwload build` writes. A test that reads one of them is skipped
# unless all four are there (see read_processed), and NOT_BUILT says why.
PROCESSED = (
    config.LOAD_PARQUET,
    config.WEATHER_PARQUET,
    config.POPULATION_PARQUET,
    config.DATASET_PARQUET,
)
NOT_BUILT = (
    f"no processed files in {config.PROCESSED_DIR}: "
    "run `uv run dfwload download` and then `uv run dfwload build`"
)

# Any warning fails the test that triggers it.
pytestmark = [pytest.mark.filterwarnings("error")]

ONE_HOUR = pd.Timedelta(hours=1)
ONE_DAY = pd.Timedelta(days=1)
TARGET = config.TARGET_ZONE  # "north_central", the column of the load file that is the target

# North Central load in whole MW: minimum, mean and maximum of each calendar year
# in Central time, from an independent profile of the same archive files.
# The profile gave the three figures for some years only; these are the seven of
# them from 2012 on. To work them out again from the load file: north_central
# grouped by ts_local.dt.year, then min(), mean() and max(), each rounded to a
# whole MW. That is what test_yearly_north_central_figures_match_the_research does.
YEARLY_FIGURES = {
    2015: (7_266, 13_065, 24_581),
    2020: (7_405, 13_268, 25_510),
    2021: (7_764, 13_421, 25_852),
    2022: (8_190, 14_693, 27_200),
    2023: (8_232, 14_580, 28_313),
    2024: (8_701, 14_737, 27_803),
    2025: (9_075, 15_307, 27_532),
}
# January to October 2026, from the file ERCOT posted on 6 November 2026.
# (For the copy fetched on 4 December 2026, data/raw/manifest.json gives that
# date as the last_modified of ercot/2026/Native_Load_2026.zip.) The same three
# figures, over the hours that start from 1 January 2026 00:00 to 31 October
# 2026 23:00 Central time.
JAN_OCT_2026 = (9_530, 16_865, 29_755)


def utc(text: str) -> pd.Timestamp:
    """The instant that `text`, such as "2021-05-17 05:00", names in UTC."""
    return pd.Timestamp(text, tz="UTC")


def central(text: str) -> pd.Timestamp:
    """The instant that `text` names on the wall clock of US Central time.

    pandas refuses a time that the clock skips in March or shows twice in November, so
    the tests that need such an hour name it in UTC.
    """
    return pd.Timestamp(text, tz=config.LOCAL_TZ)


def read_processed(path: Path) -> pd.DataFrame:
    """Read one processed file, or skip the test that needs it while the build has not run.

    The skip sits here and not on the whole module, so that the tests of the rule, which
    read only the reference tables, run without the processed files.
    """
    if not all(processed.is_file() for processed in PROCESSED):
        pytest.skip(NOT_BUILT)
    return pd.read_parquet(path)


def need_hours(load: pd.DataFrame, first: pd.Timestamp, last: pd.Timestamp) -> None:
    """Skip the test unless the load file runs from `first` to `last`.

    A build of some years only (after `dfwload download --years 2012-2015`, say) is valid,
    but it cannot show what happened in the years it leaves out.
    """
    if load["ts_utc"].iloc[0] > first or load["ts_utc"].iloc[-1] < last:
        pytest.skip(f"the load file does not run from {first} to {last}")


@pytest.fixture(scope="module")
def load() -> pd.DataFrame:
    """data/processed/load_hourly.parquet, read once for all the tests of this file."""
    return read_processed(config.LOAD_PARQUET)


@pytest.fixture(scope="module")
def hourly_weather() -> pd.DataFrame:
    """data/processed/weather_hourly.parquet: one row per hour and county, read once."""
    return read_processed(config.WEATHER_PARQUET)


@pytest.fixture(scope="module")
def people() -> pd.DataFrame:
    """data/processed/population_annual.parquet: one row per county and year, read once."""
    return read_processed(config.POPULATION_PARQUET)


@pytest.fixture(scope="module")
def dataset() -> pd.DataFrame:
    """data/processed/dataset_hourly.parquet, the table a model starts from, read once."""
    return read_processed(config.DATASET_PARQUET)


# --- the load file: shape and clock -------------------------------------------------------


def test_load_has_the_promised_columns_and_types(load):
    # The columns of DETAILS.md's table under "data/processed/load_hourly.parquet", in order.
    assert list(load.columns) == [
        "ts_utc",
        "ts_local",
        *config.ZONES,
        config.TOTAL,
        "quality",
        "quality_note",
    ]
    assert str(load["ts_utc"].dtype) == "datetime64[us, UTC]"
    assert str(load["ts_local"].dtype) == f"datetime64[us, {config.LOCAL_TZ}]"
    assert (load[[*config.ZONES, config.TOTAL]].dtypes == "float64").all()


def test_load_is_one_row_per_hour_with_no_gap_and_no_repeat(load):
    assert load["ts_utc"].is_unique
    assert (load["ts_utc"].diff().dropna() == ONE_HOUR).all()
    assert load["ts_local"].iloc[0] == central(f"{config.FIRST_YEAR}-01-01 00:00")
    assert (load["ts_local"] == load["ts_utc"].dt.tz_convert(config.LOCAL_TZ)).all()


def test_every_local_day_has_24_hours_except_the_two_clock_change_days(load):
    wall_clock = load["ts_local"].dt.tz_localize(None)
    per_day = wall_clock.groupby(wall_clock.dt.normalize()).size()
    newest = per_day.index[-1].year
    for year in range(config.FIRST_YEAR, newest + 1):
        days = per_day[per_day.index.year == year]
        # (month, hours) of each day that is not 24 hours long. The clock goes forward on a
        # Sunday in March, a day of 23 hours, and back on one in November, a day of 25.
        odd = [(day.month, hours) for day, hours in days.items() if hours != 24]
        if days.sum() == ercot.hours_in_local_year(year):
            assert odd == [(3, 23), (11, 25)], f"{year}: {odd}"
        else:
            # Only the newest year may be unfinished. Its last day is left out
            # of the check, in case the file ever stops in the middle of a day.
            assert year == newest, f"{year} is incomplete"
            unfinished = [
                (day.month, hours) for day, hours in days.iloc[:-1].items() if hours != 24
            ]
            assert unfinished in ([], [(3, 23)], [(3, 23), (11, 25)]), f"{year}: {unfinished}"


def test_the_repeated_hour_of_2_november_2025_is_in_file_order(load):
    # Rows of the 2025 file around the autumn change, hours ending 01:00, 02:00,
    # "02:00 DST" and 03:00. The marked row is the second 01:00-02:00, on standard
    # time. Had the two been swapped, or the hour skipped, these would not line up.
    # The values are column NCENT on sheet rows 7321 to 7324 of the workbook in
    # data/raw/ercot/2025, rounded to 0.1 MW. In UTC the four hours start at 05:00
    # (00:00 CDT) to 08:00 (02:00 CST).
    stamps = pd.date_range("2025-11-02 05:00", periods=4, freq="h", tz="UTC")
    need_hours(load, stamps[0], stamps[-1])
    hours = load.set_index("ts_utc").loc[stamps]
    assert hours[TARGET].round(1).tolist() == [10231.8, 9842.3, 9595.7, 9496.6]
    assert hours["ts_local"].dt.strftime("%H:%M %z").tolist() == [
        "00:00 -0500",
        "01:00 -0500",
        "01:00 -0600",
        "02:00 -0600",
    ]


@pytest.mark.parametrize(
    ("day", "north_central"),
    [
        # One spring day from each way of labelling the hours: the 2016 file labels these
        # four 01:00, 03:00, 04:00 and 05:00 (Excel times), the 2023 file 01:00, 02:00, 04:00
        # and 05:00 (text). The values, rounded to 0.1 MW, are column NORTH_C on sheet rows
        # 1730 to 1733 of the workbook in data/raw/ercot/2016, and column NCENT on sheet rows
        # 1682 to 1685 of the one in data/raw/ercot/2023.
        ("2016-03-13", [8219.6, 7792.6, 7564.3, 7504.4]),
        ("2023-03-12", [10284.7, 9658.7, 9213.1, 8956.8]),
    ],
)
def test_no_hour_is_lost_or_shifted_at_the_spring_change(load, day, north_central):
    # The clock jumps from 02:00 CST to 03:00 CDT, so the hours starting 00:00 CST, 01:00 CST,
    # 03:00 CDT and 04:00 CDT follow one another: 06:00 to 09:00 UTC. The values were read
    # from the raw files by position, one row per hour from 1 January. Had a row been
    # dropped or doubled at the jump, the values would not line up with these hours.
    stamps = pd.date_range(f"{day} 06:00", periods=4, freq="h", tz="UTC")
    need_hours(load, stamps[0], stamps[-1])
    hours = load.set_index("ts_utc").loc[stamps]
    assert hours[TARGET].round(1).tolist() == north_central
    assert hours["ts_local"].dt.strftime("%H:%M %z").tolist() == [
        "00:00 -0600",
        "01:00 -0600",
        "03:00 -0500",
        "04:00 -0500",
    ]


def test_the_collapse_of_february_2021_sits_on_the_right_hours(load):
    # Hour ending 19:00 on 14 Feb was the peak before the outages; hours ending
    # 01:00 and 03:00 on 15 Feb straddle the first load-shed order at 01:21.
    # The time of that order is in the note of the load_shed row of the flags file. The
    # three values, in whole MW, are column NCENT on sheet rows 1076, 1082 and 1084 of the
    # workbook in data/raw/ercot/2021; the first is also the maximum of 2021 in YEARLY_FIGURES.
    need_hours(load, central("2021-02-14 18:00"), central("2021-02-15 02:00"))
    hours = load.set_index("ts_local")[TARGET]
    assert round(hours[central("2021-02-14 18:00")]) == 25_852
    assert round(hours[central("2021-02-15 00:00")]) == 23_950
    assert round(hours[central("2021-02-15 02:00")]) == 19_596


# --- the load file: values --------------------------------------------------------------------


@pytest.mark.parametrize("year", YEARLY_FIGURES)
def test_yearly_north_central_figures_match_the_research(load, year):
    values = load.loc[load["ts_local"].dt.year == year, TARGET]
    if values.empty:
        pytest.skip(f"{year} is not in the load file")
    measured = (values.min(), values.mean(), values.max())
    assert tuple(round(value) for value in measured) == YEARLY_FIGURES[year]


def test_january_to_october_2026_matches_the_research_unless_ercot_revised_it(load):
    in_range = (load["ts_local"] >= central("2026-01-01")) & (
        load["ts_local"] < central("2026-11-01")
    )
    values = load.loc[in_range, TARGET]
    if len(values) < 7295:  # 304 days, less the hour lost in March
        pytest.skip("January to October 2026 is not completely in the load file")
    measured = tuple(round(value) for value in (values.min(), values.mean(), values.max()))
    if measured != JAN_OCT_2026:
        # ERCOT replaces the current year's file every month until early the
        # next year, so this is news about the source, not a fault in the build.
        pytest.xfail(
            f"January to October 2026 now reads {measured}, not {JAN_OCT_2026}: ERCOT has revised "
            "the 2026 file since 6 November 2026. Check the change, then update JAN_OCT_2026."
        )


def test_no_load_value_is_zero_or_negative(load):
    values = load[[*config.ZONES, config.TOTAL]]
    assert (values.min() > 0).all()


def test_the_only_empty_hour_in_the_finished_years_is_in_november_2016(load):
    # The finished years are those up to 2025; the 2026 file was still growing when the
    # figures were taken. In the workbook in data/raw/ercot/2016 the hour is sheet row 7465:
    # its label is the end of the hour, 00:00 on 7 November, and its nine load cells are empty.
    need_hours(load, utc("2016-11-07 05:00"), utc("2016-11-07 05:00"))
    finished = load[load["ts_local"].dt.year <= 2025]
    empty = finished.loc[finished[TARGET].isna(), "ts_utc"].tolist()
    assert empty == [utc("2016-11-07 05:00")]  # 23:00 to 24:00 on 6 November, Central time


def test_zones_add_up_to_the_total_except_on_17_and_18_may_2021(load):
    # ercot.zone_sum_gaps gives the hours in which the ERCOT column and the sum of the eight
    # zones differ by more than config.ZONE_SUM_TOLERANCE_MW, with the difference in MW. The
    # two local days run from 05:00 UTC on 17 May 2021 (00:00 CDT) to 04:00 UTC on 19 May
    # (23:00 CDT on the 18th), and 06:00 UTC on 1 January 2026 is 00:00 CST, where the
    # finished years end. The two gaps pinned below are the smallest and the largest of the
    # 48, rounded to 0.1 MW. In the workbook in data/raw/ercot/2021 the 48 hours are sheet
    # rows 3265 to 3312, and a gap is the ERCOT column less the sum of the eight zone columns.
    gaps = ercot.zone_sum_gaps(load)
    assert (load.loc[gaps.index, "quality"] == config.QUALITY_SUSPECT).all()

    need_hours(load, utc("2021-05-17 05:00"), utc("2021-05-19 04:00"))
    known = gaps[gaps["ts_utc"].between(utc("2021-05-17 05:00"), utc("2021-05-19 04:00"))]
    assert len(known) == 48  # every hour of the two local days
    assert known["gap_mw"].min().round(1) == 681.8  # ERCOT minus the sum of the zones
    assert known["gap_mw"].max().round(1) == 2359.8
    finished = gaps[gaps["ts_utc"] < utc("2026-01-01 06:00")]
    assert len(finished) == 48, "a zone gap outside May 2021 in a finished year"


# --- quality flags ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("hour", "quality"),
    [
        ("2016-11-06 23:00", "missing"),
        ("2018-05-15 11:00", "ok"),
        ("2018-05-15 12:00", "suspect"),
        ("2018-05-15 13:00", "ok"),
        ("2021-02-15 00:00", "ok"),
        ("2021-02-15 01:00", "load_shed"),
        ("2021-02-19 10:00", "load_shed"),
        ("2021-02-19 11:00", "suspect"),
        ("2021-02-24 23:00", "suspect"),
        ("2021-02-25 00:00", "ok"),
        ("2021-02-25 23:00", "ok"),
        ("2021-02-26 00:00", "suspect"),
        ("2021-03-14 03:00", "suspect"),
        ("2021-04-05 23:00", "suspect"),
        ("2021-04-06 00:00", "ok"),
        ("2021-05-16 23:00", "ok"),
        ("2021-05-17 00:00", "suspect"),
        ("2021-05-18 23:00", "suspect"),
        ("2021-05-19 00:00", "ok"),
        ("2023-02-06 23:00", "sources_disagree"),  # the last hour of a window of the rule
        ("2023-02-07 00:00", "suspect"),
        ("2023-02-08 08:00", "suspect"),
        ("2023-02-08 09:00", "ok"),
        ("2025-01-22 06:00", "ok"),
        ("2025-01-22 07:00", "suspect"),
        ("2025-01-22 08:00", "ok"),
    ],
)
def test_flagged_periods_carry_their_quality_code(load, hour, quality):
    # Each suspect and load_shed window is pinned by its first and last hour and by the
    # hour on either side. The windows of sources_disagree are checked against their rule
    # further down. Each `hour` is the local wall-clock start of an hour. In
    # reference/load_quality_flags.csv the first hour of a window is its start_local, and its
    # end_local is the first hour after it. Two of the hours pin something else: the
    # "missing" one is the empty cell of 2016, and 03:00 on 14 March 2021 is the hour after
    # the one that the clock skips, inside a window.
    if central(hour) > load["ts_local"].iloc[-1]:
        pytest.skip(f"{hour} is after the end of the load file")
    row = load[load["ts_local"] == central(hour)]
    assert row["quality"].tolist() == [quality]


def test_hours_per_quality_code_in_the_finished_years(load):
    if load["ts_local"].iloc[-1] < central("2025-12-31 23:00"):
        pytest.skip("the load file does not reach the end of 2025")
    # 2012 to 2025 hold 122,736 hours. The hand-set windows in those years cover
    # 106 hours of load shed and 1,151 suspect hours (1 + 133 + 935 + 48 + 33 + 1);
    # the rule for sources_disagree flags 60 whole days in them, 1,440 hours.
    # These follow the flags file: update them after a window in 2012-2025 is added or moved.
    # How the counts come about: 14 years of 8,760 hours and 4 leap days of 24. The load_shed
    # row runs from 01:00 on 15 February 2021 to 11:00 on 19 February. The suspect rows, in
    # file order: one hour on 15 May 2018; 11:00 on 19 February 2021 to the end of 24
    # February; 26 February to 5 April 2021, 39 days less the hour that the clock skips on 14
    # March; 17 and 18 May 2021; 7 February 2023 to 09:00 on 8 February; one hour on 22
    # January 2025. None of the 60 flagged days is a clock-change day, so each has 24 hours.
    # "ok" is what is left, less the one empty hour. To count them again, take
    # quality.value_counts() over the rows of the load file whose ts_local is in 2025 or
    # before, as this test does.
    finished = load[load["ts_local"].dt.year <= 2025]
    assert finished["quality"].value_counts().to_dict() == {
        "ok": 120_038,
        "suspect": 1_151,
        "sources_disagree": 1_440,
        "load_shed": 106,
        "missing": 1,
    }


def test_quality_codes_agree_with_the_values_and_the_notes(load):
    allowed = {config.QUALITY_OK, config.QUALITY_MISSING, *config.QUALITY_FLAGGED}
    assert set(load["quality"]) <= allowed
    assert ((load["quality"] == config.QUALITY_MISSING) == load[TARGET].isna()).all()
    assert ((load["quality_note"] == "") == (load["quality"] == config.QUALITY_OK)).all()


def test_the_load_file_is_in_step_with_the_flags_file(load):
    # Fails after an edit to reference/load_quality_flags.csv until the build is run again.
    flags = build.read_quality_flags(config.QUALITY_FLAGS_CSV)
    fresh = build.apply_quality_flags(load.drop(columns=["quality", "quality_note"]), flags)
    assert fresh["quality"].tolist() == load["quality"].tolist()
    assert fresh["quality_note"].tolist() == load["quality_note"].tolist()


# --- the rule behind sources_disagree ---------------------------------------------------------
# config describes the rule in words. Here it is written out again and applied to the ratio
# column of the daily table, so that the table and the flags file are checked against the
# rule itself and not against the code that made them (src/dfwload/compare.py). The table's
# usual and deviation columns were worked out from its ratio column as written, 6 decimals,
# so the table can be checked on its own. The ratio column comes from the archive and EIA's
# half-year files (config says which files are behind the table as shipped). `uv run dfwload
# compare` works both reference files out again from data/raw and says what changed; `uv run
# dfwload compare --from-table` does the same from the table's own paired_hours and ratio
# columns, which is all that a new or moved suspect or load_shed window needs.

# The quality code and the numbers of the rule, written out again rather than taken from
# config, as the lines above explain. DISAGREE is the third code of config.QUALITY_FLAGGED.
# The comment above each of the others names its counterpart in config, except TOLERANCE,
# which has none: dfwload works in exact fractions, which need no room for float error.
DISAGREE = "sources_disagree"
# A window needs a day at 3 percent or more; the days at 2 percent or more joined to it
# without a break, before it or after it, belong to it. In config, as exact fractions:
# DISAGREE_EXTEND_AT and DISAGREE_START_AT.
EXTEND_AT, START_AT = 0.02, 0.03
# A day exactly on a threshold counts, and a float can miss it: 1.026395 over a usual level
# of 0.9965 is 3 percent above it, but comes out as 0.029999999999999805. So a deviation is
# compared with a threshold less TOLERANCE. That lets no other day in: a ratio in millionths
# over a usual level in half millionths is either exactly on a threshold or about 5e-9 or
# more away from it, and a float is off by about 1e-16.
TOLERANCE = 1e-12
# The day itself and 60 days either side of it (config.DISAGREE_HALF_SPAN_DAYS). A day with
# fewer than 61 usable days among them has no usual level (config.DISAGREE_MIN_USABLE_DAYS).
SPAN_DAYS, MIN_USABLE_DAYS = 121, 61  # the usual level is a median over 121 calendar days
# A day has a daily ratio only if both series give a value above 0 in at least 20 of its
# hours (config.DISAGREE_MIN_PAIRED_HOURS).
MIN_PAIRED_HOURS = 20
# The two sides of the step of December 2025 in the level of the ratio. Each side has usual
# levels of its own, and 3 and 4 December 2025, for which the operational series has no
# values, are on neither (config.DISAGREE_LAST_DAY_BEFORE_STEP and
# DISAGREE_FIRST_DAY_AFTER_STEP; DETAILS.md, "Two official series, and a step").
LAST_DAY_BEFORE_STEP = pd.Timestamp("2025-12-02")
FIRST_DAY_AFTER_STEP = pd.Timestamp("2025-12-05")
# What the source column of every sources_disagree row says (config.DISAGREE_SOURCE).
DISAGREE_SOURCE = (
    "Comparison of the archive with EIA-930 sub-region NCEN; "
    "see reference/archive_vs_operational_daily.csv"
)


def apply_the_rule(ratio: pd.Series, windows: pd.DataFrame) -> pd.DataFrame:
    """Usable or not, usual level, deviation and flagged for every day, as config says.

    `ratio` holds the daily ratio with one row per calendar day, so that 121 rows are 121
    days; `windows` are the suspect and load_shed windows of the flags file.
    """
    # Step 2 of the rule in config: every date from that of start_local to that of the hour
    # before end_local is used for no usual level and is never flagged.
    blocked = [
        day
        for window in windows.itertuples()
        for day in pd.date_range(window.start_local.normalize(), window.end_local - ONE_HOUR)
    ]
    usable = ratio.where(~ratio.index.isin(blocked))
    # Step 3: a centred median of the usable ratios, taken on each side of the step by
    # itself. The two days between the sides are in neither, and reindex leaves them empty.
    usual = pd.concat(
        side.rolling(SPAN_DAYS, center=True, min_periods=MIN_USABLE_DAYS).median()
        for side in (usable.loc[:LAST_DAY_BEFORE_STEP], usable.loc[FIRST_DAY_AFTER_STEP:])
    ).reindex(ratio.index)
    deviation = ratio / usual - 1  # step 4
    # Step 5: a run of usable days at 2 percent or more is flagged as a whole if its largest
    # deviation, in either direction, reaches 3 percent.
    far = usable.notna() & (deviation.abs() >= EXTEND_AT - TOLERANCE)
    run = (far != far.shift(fill_value=False)).cumsum()  # a new number wherever `far` changes
    starts = deviation.abs().where(far).groupby(run).transform("max") >= START_AT - TOLERANCE
    return pd.DataFrame(
        {
            "eligible": usable.notna(),
            "usual": usual,
            "deviation": deviation,
            "flagged": far & starts,
        }
    )


@pytest.fixture(scope="module")
def daily() -> pd.DataFrame:
    """reference/archive_vs_operational_daily.csv, with its day column as the index."""
    return pd.read_csv(config.ARCHIVE_VS_OPERATIONAL_CSV, parse_dates=["day"], index_col="day")


@pytest.fixture(scope="module")
def flags() -> pd.DataFrame:
    """Every window of reference/load_quality_flags.csv, read as the build reads it."""
    return build.read_quality_flags(config.QUALITY_FLAGS_CSV)


@pytest.fixture(scope="module")
def rule(daily, flags) -> pd.DataFrame:
    """What apply_the_rule makes of the table's ratio column and the hand-set windows."""
    return apply_the_rule(daily["ratio"], flags[flags["quality"] != DISAGREE])


# The first and the last day of the table as it comes with the project: EIA's first North
# Central value, and the end of the archive file that ERCOT posted on 6 November 2026.
SHIPPED = ("2019-05-27", "2026-10-31")


def need_days(daily: pd.DataFrame, *days: str) -> None:
    """Fail in words, not with a KeyError, when the table lacks a day that a test reads.

    The tests below pin the table as shipped. `uv run dfwload compare --write` only ever
    takes it further; a table that lost days comes from `--write --force`, which says so.
    """
    missing = [day for day in days if pd.Timestamp(day) not in daily.index]
    if missing:
        pytest.fail(
            f"the daily table runs from {daily.index[0]:%Y-%m-%d} to {daily.index[-1]:%Y-%m-%d} "
            f"and has no row for {', '.join(missing)}. The tests of this file pin the table as "
            f"shipped ({SHIPPED[0]} to {SHIPPED[1]}) and fail on a shorter one until the missing "
            "data is fetched (`uv run dfwload download` for the archive, `uv run dfwload "
            "download --only eia` for EIA's files) and `uv run dfwload compare --write` is run "
            "again."
        )


def test_a_test_that_reads_a_day_fails_in_words_when_the_table_lacks_it():
    short = pd.DataFrame({"ratio": 1.0}, index=pd.date_range("2019-05-27", "2026-06-30"))
    need_days(short, "2019-05-27", "2026-06-30")  # both are there: nothing happens
    with pytest.raises(pytest.fail.Exception) as failure:
        need_days(short, "2026-06-30", "2026-09-01", "2026-10-15")
    assert str(failure.value).startswith(
        "the daily table runs from 2019-05-27 to 2026-06-30 and has no row for 2026-09-01, "
        "2026-10-15. The tests of this file pin the table as shipped (2019-05-27 to 2026-10-31) "
        "and fail on a shorter one until the missing data is fetched ("
    )
    assert str(failure.value).endswith("and `uv run dfwload compare --write` is run again.")


def as_readers_take_it(data: bytes) -> bytes:
    """A reference file's bytes without what every reader of it sets aside.

    Git for Windows may check a file out with CRLF line ends (the project's .gitattributes
    asks for LF), and a spreadsheet program or PowerShell may save it with a byte-order
    mark. The build and the tests read such a copy as they read the plain one, and `uv
    run dfwload compare` counts neither as a change, so neither is one here.
    """
    return data.removeprefix(codecs.BOM_UTF8).replace(b"\r\n", b"\n")


def test_a_byte_order_mark_and_crlf_line_ends_are_set_aside_before_a_file_is_checked():
    plain = b"day,ratio\n2019-05-27,0.995285\n"
    assert as_readers_take_it(plain) == plain
    assert as_readers_take_it(codecs.BOM_UTF8 + plain.replace(b"\n", b"\r\n")) == plain
    # Only that: a second mark, or a CR that is not part of a line end, is still there.
    assert as_readers_take_it(codecs.BOM_UTF8 * 2 + plain) == codecs.BOM_UTF8 + plain
    assert as_readers_take_it(b"day,ratio\r") == b"day,ratio\r"


def test_the_daily_table_has_one_row_for_every_day_of_the_comparison(daily):
    text = as_readers_take_it(config.ARCHIVE_VS_OPERATIONAL_CSV.read_bytes())
    assert text.isascii() and b"\r" not in text
    assert list(daily.columns) == [
        "paired_hours",
        "ratio",
        "eligible",
        "usual",
        "deviation",
        "flagged",
    ]
    days = daily.index.to_series()
    need_days(daily, *SHIPPED)
    assert days.iloc[0] == pd.Timestamp(SHIPPED[0])
    # `uv run dfwload compare --write` takes the table further as the archive and EIA's
    # files grow, so the last day is the one it was shipped with or a later one.
    assert days.iloc[-1] >= pd.Timestamp(SHIPPED[1])
    assert (days.diff().dropna() == ONE_DAY).all()  # no day missing and none twice
    assert (daily["ratio"].isna() == (daily["paired_hours"] < MIN_PAIRED_HOURS)).all()


def first_days(differs: pd.Series, shown: int = 5) -> str:
    """The first few days marked in `differs` and how many there are, for a message."""
    days = differs.index[differs.to_numpy()]
    listed = ", ".join(f"{day:%Y-%m-%d}" for day in days[:shown])
    return f"{listed}{', ...' if len(days) > shown else ''} ({len(days)} in all)"


def test_the_daily_table_is_what_the_rule_makes_of_its_ratio_column(daily, rule):
    # This fails after a suspect or load_shed window inside the comparison is added or moved,
    # until `uv run dfwload compare --from-table --write` has worked out the table and the
    # sources_disagree rows again and `uv run dfwload build` has carried them into the load
    # file. compare names the tests below whose figures may then need new values.
    differs = {
        column: daily[column] != rule[column].astype(int) for column in ("eligible", "flagged")
    }
    for column in ("usual", "deviation"):
        # The table writes 6 decimals, so it may differ from the rule by half a millionth.
        # The 1e-12 on top is room for float error in the difference.
        too_far = (daily[column] - rule[column]).abs() > 0.5e-6 + 1e-12
        differs[column] = (daily[column].isna() != rule[column].isna()) | too_far
    wrong = {column: first_days(days) for column, days in differs.items() if days.any()}
    assert not wrong, f"the daily table is not what the rule makes of it: {wrong}"


def test_each_run_of_flagged_days_is_one_sources_disagree_row(rule, flags):
    days = rule.index[rule["flagged"]].to_series()
    run = (days.diff() != ONE_DAY).cumsum()  # the first difference is NaT: a new run
    # A window covers whole days: from 00:00 on its first day to 00:00 after its last.
    windows = [(group.iloc[0], group.iloc[-1] + ONE_DAY) for _, group in days.groupby(run)]
    rows = flags[flags["quality"] == DISAGREE]
    assert list(rows[["start_local", "end_local"]].itertuples(index=False, name=None)) == windows
    assert set(rows["source"]) == {DISAGREE_SOURCE}
    assert rows["note"].str.endswith("It is not known which series is right.").all()


# What the test below says when the day it counts up to is far from its usual level. New
# counts are then not what it needs, and what it does need changes in four files.
ANOTHER_DAY_TO_COUNT_TO = (
    "{day} is usable and 2 percent or more from its usual level (its deviation is "
    "{deviation:.6f}), so a window could run across it, and the two counts of this test are no "
    "longer settled: the days after it can move them. New values would not mend that. Count up "
    "to another day, one that is not far from its usual level and 60 days or more before the "
    "last day of the table, and change with it: here, `cut`, the day given to need_days, the "
    "two counts, and the name and the comment of this test, and in the test after it its "
    "comment, the day of its table, the day that each of its texts starts with and every call "
    "of this test; in src/dfwload/compare.py, _PINNED_UNTIL and the comment above it, the name "
    "of this test and the day in _PINNED_TESTS, and the name in _WHOLE_TABLE_TESTS; in "
    "tests/test_compare.py, PINNED_TESTS, SHIPPED_TABLE_TESTS, the texts and test names that "
    "give the day, and the figures of the rows made up for it, which follow from its place in "
    "the made-up series as the comments beside them say; in DETAILS.md, the sentences that name "
    "the day or this test."
)


def test_the_flagged_days_and_windows_up_to_1_september_2026(daily, flags):
    # A tripwire: these numbers move only when EIA or ERCOT revise their data, or the rule or
    # the suspect and load_shed windows change. Then look at what moved before updating them.
    # They count the days up to 1 September 2026, 60 days before the end of the comparison
    # as shipped, which taking the comparison further cannot move: the usual level of such a
    # day draws on days up to 31 October 2026 at most, and no window can run across 1
    # September 2026 itself, which deviates by 0.000085. `uv run dfwload compare` says so in
    # its report when what it would write moves one of these figures.
    cut = pd.Timestamp("2026-09-01")
    need_days(daily, "2026-09-01")
    on_the_cut = daily.loc[cut]
    far = on_the_cut["eligible"] == 1 and abs(on_the_cut["deviation"]) >= EXTEND_AT - TOLERANCE
    # Not far, so a run of far days stops there, whatever the days after it do.
    assert not far, ANOTHER_DAY_TO_COUNT_TO.format(
        day=f"{cut:%Y-%m-%d}", deviation=on_the_cut["deviation"]
    )
    windows = flags[flags["quality"] == DISAGREE]
    # To count them again: the rows of reference/archive_vs_operational_daily.csv up to
    # 2026-09-01 that have flagged 1, and the sources_disagree rows of
    # reference/load_quality_flags.csv that start by then. In the files as shipped these
    # are all there are: the last window is 22 and 23 February 2026.
    counted = (int(daily.loc[:cut, "flagged"].sum()), int((windows["start_local"] <= cut).sum()))
    assert counted == (69, 23)  # flagged days, and the windows they make


def test_the_test_of_the_flagged_days_says_what_it_needs_once_its_day_is_far():
    # On a made-up table of one day, so that this runs whatever the table in reference/
    # holds: 1 September 2026, usable and 2.5 percent above its usual level. The test above
    # then fails before it counts, and says what has to change with the day.
    the_day = pd.DatetimeIndex(["2026-09-01"], name="day")
    far = pd.DataFrame({"eligible": 1, "deviation": 0.025113, "flagged": 0}, index=the_day)
    no_windows = pd.DataFrame({"start_local": pd.to_datetime([]), "quality": []})
    with pytest.raises(AssertionError) as failure:
        test_the_flagged_days_and_windows_up_to_1_september_2026(far, no_windows)
    message = str(failure.value)
    # Its first line; pytest may add lines of its own after it.
    assert message.partition("\n")[0] == (
        "2026-09-01 is usable and 2 percent or more from its usual level (its deviation is "
        "0.025113), so a window could run across it, and the two counts of this test are no "
        "longer settled: the days after it can move them. New values would not mend that. Count "
        "up to another day, one that is not far from its usual level and 60 days or more before "
        "the last day of the table, and change with it: here, `cut`, the day given to need_days, "
        "the two counts, and the name and the comment of this test, and in the test after it its "
        "comment, the day of its table, the day that each of its texts starts with and every "
        "call of this test; in src/dfwload/compare.py, _PINNED_UNTIL and the comment above it, "
        "the name of this test and the day in _PINNED_TESTS, and the name in _WHOLE_TABLE_TESTS; "
        "in tests/test_compare.py, PINNED_TESTS, SHIPPED_TABLE_TESTS, the texts and test names "
        "that give the day, and the figures of the rows made up for it, which follow from its "
        "place in the made-up series as the comments beside them say; in DETAILS.md, the "
        "sentences that name the day or this test."
    )
    # Far below its usual level too, by 2.1 percent: the deviation keeps its sign.
    with pytest.raises(AssertionError) as failure:
        test_the_flagged_days_and_windows_up_to_1_september_2026(
            far.assign(deviation=-0.021), no_windows
        )
    assert str(failure.value).startswith(
        "2026-09-01 is usable and 2 percent or more from its usual level (its deviation is "
        "-0.021000), so "
    )
    # What the message names is there under those names.
    for name in ("_PINNED_UNTIL", "_PINNED_TESTS", "_WHOLE_TABLE_TESTS"):
        assert name in message and hasattr(compare, name)
    tests_of_compare = Path(__file__).with_name("test_compare.py").read_text(encoding="utf-8")
    for name in ("PINNED_TESTS", "SHIPPED_TABLE_TESTS"):
        assert f" {name}," in message and f"\n{name} = (" in tests_of_compare

    # The same deviation on a day that is not usable: no window could run across it, so
    # the test goes on to its counts. A table of one day does not give those, and that is
    # then all the failure says.
    not_usable = far.assign(eligible=0)
    with pytest.raises(AssertionError) as failure:
        test_the_flagged_days_and_windows_up_to_1_september_2026(not_usable, no_windows)
    assert "usable and 2 percent or more" not in str(failure.value)


@pytest.mark.parametrize(
    "case",
    [
        "a suspect window on 15 October 2026",
        "ratios on 3 and 4 December 2025",
        "deviations of exactly 3 and 2 percent",
    ],
)
def test_dfwload_applies_the_same_rule_as_this_file(daily, flags, case):
    # The rule is applied twice: by apply_the_rule() above, in pandas, and by dfwload, in
    # exact fractions, which writes the table. They must agree on every day, here on three
    # inputs that the table as shipped does not hold: a blocked day near its end, whose
    # neighbours lose a ratio from their usual level; ratios on the two days of the step of
    # December 2025, which are usable but have no usual level; and two days exactly on the
    # thresholds, which count, and which a float puts just below them (see TOLERANCE).
    windows = flags[flags["quality"] != DISAGREE]
    paired, ratio = daily["paired_hours"].copy(), daily["ratio"].copy()
    if case.startswith("a suspect window"):
        need_days(daily, "2026-10-15")
        extra = pd.DataFrame(
            {
                "start_local": [pd.Timestamp("2026-10-15 00:00")],
                "end_local": [pd.Timestamp("2026-10-16 00:00")],
                "quality": [config.QUALITY_SUSPECT],
            }
        )
        windows = pd.concat([windows, extra], ignore_index=True)
    elif case.startswith("ratios"):
        need_days(daily, "2025-12-03", "2025-12-04")
        for day in ("2025-12-03", "2025-12-04"):
            paired[pd.Timestamp(day)], ratio[pd.Timestamp(day)] = 24, 1.0
    else:
        # 122 days at 0.9965, and no window that could block one of them: from 60 days before
        # 15 June 2024 to 60 days after 16 June, so that 0.9965 is the usual level of both.
        # Their own ratios are then set 3 and 2 percent above it, to the digit.
        need_days(daily, "2024-04-16", "2024-08-15")
        windows = windows.iloc[:0]
        stretch = slice("2024-04-16", "2024-08-15")
        paired.loc[stretch], ratio.loc[stretch] = 24, 0.9965
        ratio[pd.Timestamp("2024-06-15")], ratio[pd.Timestamp("2024-06-16")] = 1.026395, 1.016430
    here = apply_the_rule(ratio, windows)
    rows = compare.rule_rows(
        [stamp.date() for stamp in daily.index],
        {stamp.date(): int(hours) for stamp, hours in paired.items()},
        {stamp.date(): "" if pd.isna(value) else f"{value:.6f}" for stamp, value in ratio.items()},
        compare.blocked_days(windows),
    )
    package = pd.DataFrame(
        {
            "eligible": [row.eligible for row in rows],
            "usual": [float(row.usual_text or "nan") for row in rows],
            "deviation": [float(row.deviation_text or "nan") for row in rows],
            "flagged": [row.flagged for row in rows],
        },
        index=daily.index,
    )
    differs = {column: package[column] != here[column] for column in ("eligible", "flagged")}
    for column in ("usual", "deviation"):
        # dfwload writes 6 decimals, so it may differ from the rule here by half a millionth.
        too_far = (package[column] - here[column]).abs() > 0.5e-6 + 1e-12
        differs[column] = (package[column].isna() != here[column].isna()) | too_far
    wrong = {column: first_days(days) for column, days in differs.items() if days.any()}
    assert not wrong, f"dfwload and apply_the_rule() differ: {wrong}"
    if case.startswith("a suspect window"):
        assert not package.loc[pd.Timestamp("2026-10-15"), "eligible"]
    elif case.startswith("ratios"):
        step = package.loc[pd.Timestamp("2025-12-03")]
        assert step["eligible"] and pd.isna(step["usual"])
    else:
        # One window: the day at 3 percent starts it and the day at 2 percent belongs to it.
        on_3 = package.loc[pd.Timestamp("2024-06-15")]
        on_2 = package.loc[pd.Timestamp("2024-06-16")]
        assert (on_3["deviation"], on_2["deviation"]) == (0.03, 0.02)
        assert on_3["flagged"] and on_2["flagged"]


# --- the ratio column against data/raw --------------------------------------------------------

# A folder of data/raw/eia is named after the half-year that its file holds: 2023_Jul_Dec.
EIA_HALF_YEAR = re.compile(r"[0-9]{4}_(Jan_Jun|Jul_Dec)", re.ASCII)
# The four of the seven columns of EIA's files that are read. ERCOT is the balancing
# authority ERCO and North Central its sub-region NCEN (config.EIA_BALANCING_AUTHORITY and
# config.EIA_SUB_REGION); the demand is in MW, for the hour that ends at the UTC time.
EIA_COLUMNS = ["Balancing Authority", "Sub-Region", "Demand (MW)", "UTC Time at End of Hour"]


def read_north_central(path: Path) -> pd.Series:
    """North Central's demand in one of EIA's half-year files, read with pandas alone.

    MW by the UTC start of the hour; NaN where EIA gives no value, or a value of 0 or less.
    The times read like 01/01/2026 7:00:00 AM, the end of the hour, and are taken apart
    with a pattern, not with a format that depends on the locale.
    """
    # pandas undoes gzip by itself when the name ends in .gz.
    table = pd.read_csv(path, usecols=EIA_COLUMNS, dtype=str, keep_default_na=False)
    table = table[(table["Balancing Authority"] == "ERCO") & (table["Sub-Region"] == "NCEN")]
    parts = table["UTC Time at End of Hour"].str.extract(
        r"^([0-9]{2})/([0-9]{2})/([0-9]{4}) ([0-9]{1,2}):00:00 (AM|PM)$"
    )
    assert parts.notna().all(axis=None), f"{path.name}: a time that is not like 7:00:00 AM"
    clock = pd.DataFrame(
        {
            "year": parts[2].astype(int),
            "month": parts[0].astype(int),
            "day": parts[1].astype(int),
            "hour": parts[3].astype(int) % 12 + 12 * (parts[4] == "PM"),  # 12 AM is 0
        }
    )
    end = pd.DatetimeIndex(pd.to_datetime(clock)).tz_localize("UTC")
    demand = pd.to_numeric(table["Demand (MW)"].where(table["Demand (MW)"] != ""))
    values = pd.Series(demand.to_numpy(dtype="float64"), index=end - ONE_HOUR)
    return values.where(values > 0)


def the_one_file(folder: Path) -> Path:
    """The file in one half-year folder of data/raw/eia, which must hold it and no other.

    The downloader keeps one copy per half-year, named after the folder, with .gz added
    when EIA sent it gzip-compressed. A second copy would give every hour twice, and any
    other file would not read as one of EIA's. So the test stops here and says what is in
    the way; `uv run dfwload compare` refuses such a folder as well.
    """
    name = f"EIA930_SUBREGION_{folder.name}.csv"
    files = sorted(path.name for path in folder.iterdir() if path.is_file())
    if len(files) != 1 or files[0] not in (f"{name}.gz", name):
        pytest.fail(
            f"{folder} holds {', '.join(files) or 'no file'}, but must hold {name}.gz or {name} "
            "and no other file. Move out what does not belong there (of two copies, the one "
            "that data/raw/manifest.json does not list); if that leaves no file, run `uv run "
            f"dfwload download --only eia --years {folder.name[:4]}`."
        )
    return folder / files[0]


@pytest.mark.parametrize(
    ("files", "holds"),
    [
        ([], "no file"),
        (["notes.txt"], "notes.txt"),
        (["EIA930_SUBREGION_2023_Jan_Jun.csv.gz"], "EIA930_SUBREGION_2023_Jan_Jun.csv.gz"),
        (
            ["EIA930_SUBREGION_2023_Jul_Dec.csv.gz", "EIA930_SUBREGION_2023_Jul_Dec.csv"],
            "EIA930_SUBREGION_2023_Jul_Dec.csv, EIA930_SUBREGION_2023_Jul_Dec.csv.gz",
        ),
        (
            ["EIA930_SUBREGION_2023_Jul_Dec.csv.gz", "notes.txt"],
            "EIA930_SUBREGION_2023_Jul_Dec.csv.gz, notes.txt",
        ),
    ],
)
def test_a_half_year_folder_that_does_not_hold_its_one_file_is_named_with_the_fix(
    tmp_path, files, holds
):
    folder = tmp_path / "2023_Jul_Dec"
    folder.mkdir()
    for name in files:
        (folder / name).write_bytes(b"")
    with pytest.raises(pytest.fail.Exception) as failure:
        the_one_file(folder)
    assert str(failure.value) == (
        f"{folder} holds {holds}, but must hold EIA930_SUBREGION_2023_Jul_Dec.csv.gz or "
        "EIA930_SUBREGION_2023_Jul_Dec.csv and no other file. Move out what does not belong "
        "there (of two copies, the one that data/raw/manifest.json does not list); if that "
        "leaves no file, run `uv run dfwload download --only eia --years 2023`."
    )


@pytest.mark.parametrize(
    "name", ["EIA930_SUBREGION_2023_Jul_Dec.csv.gz", "EIA930_SUBREGION_2023_Jul_Dec.csv"]
)
def test_a_half_year_folder_gives_its_one_file_whatever_folders_lie_beside_it(tmp_path, name):
    folder = tmp_path / "2023_Jul_Dec"
    (folder / "kept by hand").mkdir(parents=True)  # a folder is not a file: it is left alone
    (folder / name).write_bytes(b"")
    assert the_one_file(folder) == folder / name


def no_longer_given(differs: pd.Series) -> str:
    """What the test below says of the days marked in `differs`, as an expected failure.

    It gives no cause: EIA and ERCOT revise their data, but a file in data/raw may also
    have changed on disk since it was fetched, and `uv run dfwload compare` says which.
    The test takes the archive from the load file that the build made of data/raw, which
    is older than data/raw when the archive was fetched again and the build not yet run:
    compare, which reads data/raw itself, then has nothing to list.
    """
    count = int(differs.sum())
    days = "1 day differs" if count == 1 else f"{count} days differ"
    return (
        f"{days} from what EIA's files in data/raw and the load file in data/processed give "
        "now; `uv run dfwload compare` lists them and says what changed, and if it says `up to "
        "date`, run `uv run dfwload build` first: the load file may be older than the archive in "
        "data/raw"
    )


def test_days_that_data_raw_no_longer_gives_are_counted_and_put_down_to_no_cause():
    one = pd.Series([False, True, False], index=pd.date_range("2023-09-14", periods=3))
    then = (
        "from what EIA's files in data/raw and the load file in data/processed give now; `uv run "
        "dfwload compare` lists them and says what changed, and if it says `up to date`, run `uv "
        "run dfwload build` first: the load file may be older than the archive in data/raw"
    )
    assert no_longer_given(one) == f"1 day differs {then}"
    assert no_longer_given(~one) == f"2 days differ {then}"


def test_the_ratio_column_is_what_the_files_in_data_raw_give(daily, load):
    eia_dir = config.RAW_EIA_DIR
    folders = sorted(eia_dir.iterdir()) if eia_dir.is_dir() else []
    folders = [folder for folder in folders if EIA_HALF_YEAR.fullmatch(folder.name)]
    if not folders:
        pytest.skip(f"no EIA files in {eia_dir}: run `uv run dfwload download --only eia`")
    # The half-years that hold the days of the table; a day belongs to its local date.
    needed = {f"{day.year}_{'Jan_Jun' if day.month <= 6 else 'Jul_Dec'}" for day in daily.index}
    missing = sorted(needed - {folder.name for folder in folders})
    if missing:
        pytest.skip(f"{eia_dir} lacks {', '.join(missing)}, which the table covers")
    first, last = daily.index[0], daily.index[-1]
    need_hours(load, central(f"{first:%Y-%m-%d} 00:00"), central(f"{last:%Y-%m-%d} 23:00"))

    operational = pd.concat(
        read_north_central(the_one_file(folder)) for folder in folders if folder.name in needed
    )
    assert operational.index.is_unique, "an hour is in two of EIA's half-year files"
    archive = load.set_index("ts_utc")[TARGET]
    # Step 1 of the rule in config, in floats: operational over archive in the hours in which
    # both give a value above 0, each hour counted to the local day on which it starts, and
    # the mean of a day that has at least 20 such hours. dfwload takes the same mean in exact
    # fractions and writes it with 6 decimals; the 1e-9 below is room for float error.
    hourly = (operational.reindex(archive.index) / archive.where(archive > 0)).dropna()
    local_day = hourly.index.tz_convert(config.LOCAL_TZ).tz_localize(None).normalize()
    per_day = hourly.groupby(local_day).agg(["size", "mean"]).reindex(daily.index)
    paired = per_day["size"].fillna(0).astype(int)
    ratio = per_day["mean"].where(paired >= MIN_PAIRED_HOURS)
    differs = (
        (paired != daily["paired_hours"])
        | (ratio.isna() != daily["ratio"].isna())
        | ((ratio - daily["ratio"]).abs() > 0.5e-6 + 1e-9)  # the table writes 6 decimals
    )
    if differs.any():
        pytest.xfail(no_longer_given(differs))


# --- weather ----------------------------------------------------------------------------------


def test_weather_has_four_counties_for_every_hour_and_no_empty_value(hourly_weather, load):
    assert list(hourly_weather.columns) == ["ts_utc", "county", *config.WEATHER_VARIABLES.values()]
    per_hour = hourly_weather.groupby("ts_utc")["county"].agg(["size", "nunique"])
    assert (per_hour == len(config.COUNTIES)).all(axis=None)
    assert set(hourly_weather["county"]) == set(config.COUNTY_KEYS)
    assert (per_hour.index.to_series().diff().dropna() == ONE_HOUR).all()
    assert hourly_weather.notna().all(axis=None)  # the unpublished tail is cut off
    assert hourly_weather["ts_utc"].min() <= load["ts_utc"].min()


def test_weather_values_are_in_the_units_the_column_names_promise(hourly_weather):
    # Bounds that a value in the promised unit stays inside, not pinned figures. For scale: the
    # file that ends on 28 November 2026 runs from -19.0 to 43.1 deg C, up to 13.98 m/s, from
    # 970.2 to 1026.1 hPa, up to 25.9 mm in an hour and up to 1035 W/m2 (`low` and `high`
    # below hold these). In Fahrenheit its warmest hour would read 109.6, and in km/h its
    # windiest 50.3: both outside their bounds.
    low, high = hourly_weather.min(numeric_only=True), hourly_weather.max(numeric_only=True)
    assert -30 < low["temp_c"] and high["temp_c"] < 50  # Celsius, not Fahrenheit
    assert 0 <= low["wind_speed_ms"] and high["wind_speed_ms"] < 40  # m/s, not km/h
    assert 930 < low["pressure_hpa"] and high["pressure_hpa"] < 1050  # at the surface, hPa
    assert 0 <= low["rel_humidity_pct"] and high["rel_humidity_pct"] <= 100
    assert 0 <= low["cloud_cover_pct"] and high["cloud_cover_pct"] <= 100
    assert 0 <= low["wind_dir_deg"] and high["wind_dir_deg"] <= 360
    assert 0 <= low["precip_mm"] and high["precip_mm"] < 150
    assert 0 <= low["shortwave_wm2"] and high["shortwave_wm2"] < 1200


# --- population --------------------------------------------------------------------------------


def test_population_covers_every_year_from_2010_for_the_four_counties(people):
    assert list(people.columns) == ["county", "fips", "year", "population", "source"]
    newest = people["year"].max()
    # 2010 is the first 1 July estimate of the intercensal file. 2025 is the newest year of
    # the vintage that config.CENSUS_COUNTY_2020S_URL names, co-est2025-alldata.csv; a later
    # vintage would add years.
    assert newest >= 2025
    for county in config.COUNTIES:
        rows = people[people["county"] == county.key]
        assert rows["year"].tolist() == list(range(2010, newest + 1))
        assert set(rows["fips"]) == {county.fips}
    assert len(people) == len(config.COUNTIES) * (newest - 2010 + 1)


def test_population_holds_the_census_bureau_estimates(people):
    count = people.set_index(["county", "year"])["population"]
    # Intercensal estimates for 1 July, final since the 2020 census.
    # In data/raw/census/county_2010s/cc-est2020int-agesex-48.csv they are the POPESTIMATE
    # of the row with COUNTY 439 and YEAR 2 (the code for 1 July 2010) and of the row with
    # COUNTY 121 and YEAR 11 (1 July 2019).
    assert count["tarrant", 2010] == 1_817_956
    assert count["denton", 2019] == 883_456
    # Vintage 2025. These two change when config names a newer vintage.
    # In data/raw/census/county_2020s/co-est2025-alldata.csv they are POPESTIMATE2020 of the
    # row with STATE 48 and COUNTY 113, and POPESTIMATE2025 of the row with STATE 48 and
    # COUNTY 085.
    assert count["dallas", 2020] == 2_610_802
    assert count["collin", 2025] == 1_297_179


# --- the dataset ---------------------------------------------------------------------------------

# The weather columns that the build averages over the four counties: every one of the
# weather file but wind_dir_deg. Then the four columns of temperature by county.
WEATHER_MEANS = list(build.MEAN_COLUMNS)
COUNTY_TEMPS = [f"temp_c_{key}" for key in config.COUNTY_KEYS]


def test_dataset_is_the_load_index_with_target_quality_and_weather(load, dataset):
    assert list(dataset.columns) == [
        "ts_utc",
        "ts_local",
        "load_mw",
        "quality",
        *COUNTY_TEMPS,
        *WEATHER_MEANS,
    ]
    assert "wind_dir_deg" not in dataset.columns
    assert dataset["ts_utc"].equals(load["ts_utc"])
    assert dataset["ts_local"].equals(load["ts_local"])
    assert dataset["load_mw"].equals(load[TARGET])
    assert dataset["quality"].equals(load["quality"])


def test_dataset_weather_is_complete_up_to_the_end_of_era5(dataset, hourly_weather):
    end = hourly_weather["ts_utc"].max()
    instant = [column for column in WEATHER_MEANS if column not in config.WEATHER_PRECEDING_HOUR]
    totals = list(config.WEATHER_PRECEDING_HOUR)

    assert dataset.loc[dataset["ts_utc"] <= end, [*COUNTY_TEMPS, *instant]].notna().all(axis=None)
    # A total over the hour is stamped at its end, so the last stamped hour has none yet.
    assert dataset.loc[dataset["ts_utc"] < end, totals].notna().all(axis=None)
    after = dataset.loc[dataset["ts_utc"] > end, [*COUNTY_TEMPS, *WEATHER_MEANS]]
    assert after.isna().all(axis=None)


def test_the_weighted_temperature_lies_between_the_coolest_and_warmest_county(dataset):
    have = dataset.dropna(subset=["temp_c"])
    coolest, warmest = have[COUNTY_TEMPS].min(axis=1), have[COUNTY_TEMPS].max(axis=1)
    # 1e-9 deg C of room: a weighted mean taken in floats can come out a rounding error
    # outside the values it is the mean of.
    assert ((have["temp_c"] >= coolest - 1e-9) & (have["temp_c"] <= warmest + 1e-9)).all()


def test_dataset_weather_can_be_worked_out_from_the_other_two_files(
    dataset, hourly_weather, people
):
    stamped = hourly_weather.set_index(["ts_utc", "county"]).sort_index()
    counts = people.pivot(index="year", columns="county", values="population")
    # Three hours with more than 100 W/m2 of sunshine: the first, the middle one and the
    # last. In the dark the radiation stamped at the start of an hour and at its end is 0
    # alike, and the check on it below could not tell the two stamps apart.
    sunny = dataset.index[dataset["shortwave_wm2"] > 100]
    for position in (sunny[0], sunny[len(sunny) // 2], sunny[-1]):
        row = dataset.loc[position]
        # A year after the newest estimate uses the shares of the newest one, as the build does.
        year = min(row["ts_local"].year, counts.index.max())
        share = counts.loc[year] / counts.loc[year].sum()
        at_start = stamped.loc[row["ts_utc"]]  # one row per county
        at_end = stamped.loc[row["ts_utc"] + ONE_HOUR]

        assert row["temp_c_collin"] == at_start.loc["collin", "temp_c"]
        assert row["temp_c"] == pytest.approx((at_start["temp_c"] * share).sum())
        assert row["wind_speed_ms"] == pytest.approx((at_start["wind_speed_ms"] * share).sum())
        assert row["shortwave_wm2"] == pytest.approx((at_end["shortwave_wm2"] * share).sum())
        assert row["precip_mm"] == pytest.approx((at_end["precip_mm"] * share).sum())
