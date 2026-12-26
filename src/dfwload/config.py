# Copyright (c) 2026 Esad Kopru
# SPDX-License-Identifier: MIT
"""Shared constants: paths, the four counties, zone names and source URLs.

Every module of the pipeline imports from here, and so does backtest.py, so this
is the one place to change the study window, the weather variables or where
files live.

Nothing is read or written here and no site is contacted. Importing the module
looks at one thing outside it, the environment variable DFWLOAD_ROOT (see
PROJECT_ROOT). No command runs this file: `uv run dfwload download`, `build` and
`compare` all work with the values set here.

DETAILS.md has the background: "What is where" for the folders and the tables,
"Time" for the time zone, "Data quality" for the quality codes and the rule
behind sources_disagree, "When a site says no" for the User-Agent and the
pauses, and "Sources, licences and attribution" for the sources and their terms.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from pathlib import Path

# --- credit ------------------------------------------------------------------
# Whose work this is and how it may be copied, for the graphs and the PDFs. CREDITS.md has
# the rules. The documents and the two maps in docs/ say the same, written by hand:
# tests/test_credits.py holds them all together.
AUTHOR = "Esad Kopru"
COPYRIGHT_YEAR = 2026
CONTENT_LICENCE = "CC BY 4.0"  # of the documents, graphs and maps; the code is under MIT
CONTENT_LICENCE_URL = "https://creativecommons.org/licenses/by/4.0/"
PROJECT_URL = "https://github.com/efkopru/time-series"

# --- paths -------------------------------------------------------------------
# The project root is found from this file (src/dfwload/config.py -> root), which
# is right for the editable install that `uv sync` makes. Set DFWLOAD_ROOT to
# point somewhere else. The variable is read once, when this module is first
# imported: a change after that has no effect. An empty value counts as not set.
PROJECT_ROOT = Path(os.environ.get("DFWLOAD_ROOT") or Path(__file__).resolve().parents[2])

# data/ is not in version control (.gitignore names it): `uv run dfwload download`
# fills data/raw, and `uv run dfwload build` makes data/processed from it.
# reference/ is in version control.
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REFERENCE_DIR = PROJECT_ROOT / "reference"

# One folder per source; "raw file layout" below says what each holds.
RAW_ERCOT_DIR = RAW_DIR / "ercot"
RAW_WEATHER_DIR = RAW_DIR / "openmeteo"
RAW_CENSUS_DIR = RAW_DIR / "census"
RAW_EIA_DIR = RAW_DIR / "eia"  # only `uv run dfwload download --only eia` fills it
# Where `uv run dfwload compare --write` keeps the two reference files it replaced.
REFERENCE_PREVIOUS_DIR = DATA_DIR / "reference_previous"

# The four tables that `uv run dfwload build` writes (build.py). DETAILS.md, "What
# is where", gives the columns of each, their units and what their times mean.
LOAD_PARQUET = PROCESSED_DIR / "load_hourly.parquet"
WEATHER_PARQUET = PROCESSED_DIR / "weather_hourly.parquet"
POPULATION_PARQUET = PROCESSED_DIR / "population_annual.parquet"
DATASET_PARQUET = PROCESSED_DIR / "dataset_hourly.parquet"

# The three reference tables. The build reads the windows of the flags file and
# sets the quality column from them; `uv run dfwload compare --write` replaces its
# sources_disagree rows. No module of the package reads the event table: the
# notebook does.
QUALITY_FLAGS_CSV = REFERENCE_DIR / "load_quality_flags.csv"
EVENTS_CSV = REFERENCE_DIR / "events.csv"
# Every day of the comparison behind the code sources_disagree (see "data quality").
# Its usual and deviation columns are worked out from its 6-decimal ratio column as
# written (the usual level is the median of the written ratios, a median exactly
# halfway between two millionths written to the even one, and the deviation is the
# written ratio over the unrounded median, minus 1), so the table can be checked on
# its own. As shipped, the operational values behind the ratio column are those of
# EIA's half-year files EIA930_SUBREGION_2019_Jan_Jun.csv to
# EIA930_SUBREGION_2026_Jul_Dec.csv, downloaded on 4 December 2026 between 05:08 and
# 05:10 UTC. `uv run dfwload compare --write` works the table out again from data/raw,
# and data/raw/manifest.json then records when the files behind it were fetched.
# The build reads only the day on its last line, to count the hours after it, which
# carry no sources_disagree code (build._after_the_comparison).
ARCHIVE_VS_OPERATIONAL_CSV = REFERENCE_DIR / "archive_vs_operational_daily.csv"

# What GitHub Pages serves, all of it in version control. docs/index.html, the map of
# the counties, is edited by hand. `uv run dfwload report` (report.py) writes the rest
# of what is named here: the files in docs/reports, and the data block, and nothing
# else, of the results map.
DOCS_DIR = PROJECT_ROOT / "docs"
COUNTY_MAP_HTML = DOCS_DIR / "index.html"
RESULTS_MAP_HTML = DOCS_DIR / "results.html"
REPORTS_DIR = DOCS_DIR / "reports"

# --- study window ------------------------------------------------------------
# US Central time, under its name in the IANA time-zone database: 6 hours behind
# UTC in winter and 5 in summer (daylight saving). ERCOT labels its hours in it.
# Here it gives ts_local, the local days of the comparison and of the backtest's
# folds, and the clock that the windows of the reference files are written in.
# Hours are stored, sorted and counted in UTC (ts_utc); see DETAILS.md, "Time".
LOCAL_TZ = "America/Chicago"

# ERCOT's files go back to 2002, but before 2012 the split of the system total
# between weather zones steps at midnight on many days, so North Central values
# from those years are not clean hourly measurements. From 2012 such steps are
# about 20 times rarer, but not absent. Measured as the change of North Central's
# share of the total at 00:00 minus the mean of its changes at 23:00 and 01:00,
# steps of 0.75 percentage points or more number 67 to 107 a year in 2002-2010, 31
# in 2011 and 0 to 11 a year from 2012. Before 27 May 2019, where the comparison
# under "data quality" starts, there is no second series to confirm or flag them;
# the 29 from 2012 up to then all fall on days labelled ok.
# The counts from 2012 on can be made again from load_hourly.parquet: the share
# is north_central / ercot, in percent, and a change at an hour is its share
# minus that of the hour before, with the hours read off ts_local. The counts for
# 2002 to 2011 cannot be made from data/raw: the downloader fetches no year
# before FIRST_YEAR, and the build ignores the folder of one (DETAILS.md, "Things
# that bite", under "Why 2012").
FIRST_YEAR = 2012


# --- the four counties -------------------------------------------------------
@dataclass(frozen=True)
class County:
    """One of the four counties: its names, its code and the point its weather is taken at."""

    key: str  # short name used in column names, e.g. "dallas"
    name: str  # the full name, for messages
    fips: str  # 5-digit state + county code
    lat: float  # 2020 Census centre of population
    lon: float
    # The 2020 Census count, from the same centre-of-population file. Kept for
    # reference only: the weather weights come from the yearly Census estimates.
    pop_2020: int


# lat, lon and pop_2020 are the columns LATITUDE, LONGITUDE and POPULATION of the
# Census Bureau's file of the 2020 centres of population of the Texas counties,
# copied here by hand, because the downloader does not fetch that file:
# https://www2.census.gov/geo/docs/reference/cenpop2020/county/CenPop2020_Mean_CO48.txt
# The point is in decimal degrees, north and east positive (so every lon here is
# negative), and the count is of 1 April 2020. fips is 48 for Texas, then the
# three digits of the county, as the same file and the population files have it.
#
# The order is part of the data. It is the order of the points in the request to
# Open-Meteo, so of the four locations in every weather file (weather.py), and of
# the temp_c_<county> columns of the dataset. A point that is moved, or a changed
# order, changes the address of the request, and the next download then fetches
# every weather year again. Open-Meteo answers for the ERA5 grid cell around each
# point, a quarter of a degree wide, and gives its position: in the files fetched
# on 4 December 2026 that is 32.75, -96.75 for Dallas, 32.75, -97.25 for Tarrant,
# 33.0, -96.75 for Collin and 33.0, -97.0 for Denton, in every year.
COUNTIES: tuple[County, ...] = (
    County("dallas", "Dallas County", "48113", 32.809819, -96.787649, 2_613_539),
    County("tarrant", "Tarrant County", "48439", 32.764453, -97.247663, 2_110_640),
    County("collin", "Collin County", "48085", 33.112899, -96.690642, 1_064_465),
    County("denton", "Denton County", "48121", 33.116408, -97.014655, 906_422),
)
COUNTY_KEYS: tuple[str, ...] = tuple(c.key for c in COUNTIES)

# --- ERCOT weather zones -----------------------------------------------------
# ERCOT's eight weather zones under the names this project gives them, in the
# order of the columns of the yearly archive files. With TOTAL, the whole ERCOT
# system, after them they are the load columns of load_hourly.parquet, in MW.
ZONES: tuple[str, ...] = (
    "coast",
    "east",
    "far_west",
    "north",
    "north_central",
    "south",
    "south_central",
    "west",
)
TOTAL = "ercot"
TARGET_ZONE = "north_central"  # the zone that contains all four counties

# Zone headers in ERCOT's yearly archive files -> canonical names. Where a zone
# has two spellings, the first of the pair is the one the 2002-2016 files use and
# the second the one the 2017+ files use. Every load header in the files of 2012
# to 2026 in data/raw is one of these. A file that lacks one of the nine columns,
# or has values under a header that is neither listed here nor its time column, is
# refused (ercot._named_columns), so a new spelling does not pass unseen.
ERCOT_COLUMN_ALIASES: dict[str, str] = {
    "COAST": "coast",
    "EAST": "east",
    "FAR_WEST": "far_west",
    "FWEST": "far_west",
    "NORTH": "north",
    "NORTH_C": "north_central",
    "NCENT": "north_central",
    "SOUTHERN": "south",
    "SOUTH": "south",
    "SOUTH_C": "south_central",
    "SCENT": "south_central",
    "WEST": "west",
    "ERCOT": "ercot",
}
# Spellings of the time column seen so far ("Hour_End" holds Excel datetimes,
# the other two hold text such as "01/01/2026 01:00"). In the files of 2012 to
# 2026: Hour_End up to 2016, "Hour Ending" in 2017 and from 2021, HourEnding in
# 2018 to 2020. Whatever the spelling, the label is the END of the hour in
# Central time (ercot.py).
ERCOT_TIME_HEADERS: tuple[str, ...] = ("Hour_End", "Hour Ending", "HourEnding")

# --- weather -----------------------------------------------------------------
# Open-Meteo variable name -> column name in the processed files. The names on
# the left are the `hourly` variables of Open-Meteo's historical weather API. The
# order is that of the request, and of the columns of weather_hourly.parquet.
# The units in the column names are the ones each answer states under
# hourly_units: deg C, percent, mm, W/m2, m/s, degrees and hPa. The request asks
# for Celsius, m/s and mm by name (download.weather_url), and weather.py checks
# those three in every answer. Adding, removing or moving a variable changes the
# address of the request, so the next download fetches every weather year again.
WEATHER_VARIABLES: dict[str, str] = {
    "temperature_2m": "temp_c",
    "dew_point_2m": "dew_point_c",
    "relative_humidity_2m": "rel_humidity_pct",
    "apparent_temperature": "apparent_temp_c",
    "precipitation": "precip_mm",
    "cloud_cover": "cloud_cover_pct",
    "shortwave_radiation": "shortwave_wm2",
    "wind_speed_10m": "wind_speed_ms",
    "wind_direction_10m": "wind_dir_deg",
    "surface_pressure": "pressure_hpa",
}
# Open-Meteo stamps these two at the END of the hour they describe (a sum or a
# mean over the preceding hour). Every other variable is an instantaneous value.
# weather.align_to_hour_start moves these two back by one hour for the dataset,
# so that every column of a row describes the hour that starts at ts_utc.
WEATHER_PRECEDING_HOUR: tuple[str, ...] = ("precip_mm", "shortwave_wm2")

# Pin one reanalysis. The API default ("best_match") silently switches model on
# 2017-01-01, which would put a break in the middle of the series.
# This is the value of the request's `models` parameter: ERA5, on a grid of a
# quarter of a degree.
OPEN_METEO_MODEL = "era5"

# --- sources -----------------------------------------------------------------
# None of them needs an account or a key. For every file that a download stores,
# data/raw/manifest.json records the address it came from, when it was fetched
# (UTC), its size and its SHA-256 hash. DETAILS.md, "What a full download
# fetches", lists what a full download asked for on 4 December 2026.
#
# The page that lists ERCOT's yearly "Native Load" files. The address of a file
# cannot be built, so each is read from the links on this page
# (download.find_archive_links).
ERCOT_ARCHIVE_PAGE = "https://www.ercot.com/gridinfo/load/load_hist"
# Open-Meteo's historical weather API. download.weather_url adds the parameters:
# the four points, the days of one year (up to the last that ERA5 has), the
# variables, the model, the units, the time format, and timezone=GMT, so that
# every stamp is UTC.
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
# A small JSON file whose data_end_time, in seconds since 1970-01-01 00:00 UTC, is
# the first hour that ERA5 does not have yet (download._era5_end reads it).
OPEN_METEO_ERA5_META_URL = (
    "https://archive-api.open-meteo.com/data/copernicus_era5/static/meta.json"
)
# The Census Bureau's Vintage 2025 county estimates, with a row for every county
# of the country: the population on 1 July of 2020 to 2025, one POPESTIMATE<year>
# column for each year. Every vintage estimates all of its years again, so this
# address pins one vintage; a newer one is taken by changing the address.
CENSUS_COUNTY_2020S_URL = (
    "https://www2.census.gov/programs-surveys/popest/datasets/2020-2025/"
    "counties/totals/co-est2025-alldata.csv"
)
# The 2010-2020 intercensal estimates for the counties of Texas (state code 48),
# by age and sex. Only the totals of 1 July 2010 to 2019 are used (population.py).
CENSUS_COUNTY_2010S_URL = (
    "https://www2.census.gov/programs-surveys/popest/datasets/2010-2020/"
    "intercensal/county/asrh/cc-est2020int-agesex-48.csv"
)

# EIA's half-year bulk files of the EIA-930 survey, the source of the operational
# series behind sources_disagree. Fetched only when asked for (`--only eia`): the
# build does not read them. The file list names every file; the ones used here are
# EIA930_SUBREGION_<year>_<Jan_Jun|Jul_Dec>.csv. No account or key is needed.
EIA_SIX_MONTH_FILES_URL = "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/"
EIA_FILE_LIST_URL = EIA_SIX_MONTH_FILES_URL + "EIA930_File_List_Meta.csv"
EIA_BALANCING_AUTHORITY = "ERCO"  # ERCOT's code in EIA-930
EIA_SUB_REGION = "NCEN"  # North Central, the same zone as TARGET_ZONE
# Sub-region values for North Central start on 27 May 2019; the 2018 Jul-Dec file
# has none, so no earlier file is fetched.
EIA_FIRST_YEAR = 2019

# Where the sources say on what terms their data may be used. The downloader names
# these pages before its first request to each site (the Census Bureau has none).
# It never fetches them. DETAILS.md, "Sources, licences and attribution", says
# what each asks for.
ERCOT_TERMS_URL = "https://www.ercot.com/help/terms"
OPEN_METEO_LICENCE_URL = "https://open-meteo.com/en/licence"
OPEN_METEO_TERMS_URL = "https://open-meteo.com/en/terms"
EIA_TERMS_URL = "https://www.eia.gov/about/copyrights_reuse.php"

# --- being a polite client ---------------------------------------------------
# DETAILS.md, "When a site says no", says how the downloader behaves.
#
# The User-Agent header of every request, so that a site can see what is asking.
# The 0.1 is written here by hand; it is not read from the package's version.
USER_AGENT = "dfwload-practice/0.1"
# In seconds. requests takes the one number as two limits: on the wait for a
# connection, and on each wait for more of the answer. It is not a limit on a
# whole download. A request that runs into it stops the run, and is not retried.
REQUEST_TIMEOUT_SECONDS = 180
# The four pauses are in seconds. A pause is the wait before a request to a site
# that the same run has already called, so the first request to a site does not
# wait (download.Client.get).
ERCOT_PAUSE_SECONDS = 2.0
# Open-Meteo's free tier allows 600 weighted calls a minute; one year of ten
# variables at four points costs about 104, so a pause keeps well under it.
# (15 seconds apart is at most four requests a minute, about 416.) The limit is on
# Open-Meteo's terms page (OPEN_METEO_TERMS_URL). Its pricing page
# (https://open-meteo.com/en/pricing) counts a request as one call per point for
# every 14 days and every 10 variables, with fractions kept, though fewer than 14
# days count as 14 and a point costs at least one call. So a year here costs
# 4 x 365 / 14.
OPEN_METEO_PAUSE_SECONDS = 15.0
CENSUS_PAUSE_SECONDS = 2.0
EIA_PAUSE_SECONDS = 5.0

# The real files were 0.9 to 2.3 MB each in the download of 4 December 2026, so
# anything far above that is not the file we asked for. The second limit is for a
# workbook unpacked from a zip (ercot.workbook_bytes); those were 0.9 to 1.1 MB.
# Both are in bytes. The first holds for every answer but EIA's half-year files:
# the pages and lists as well as the files. data/raw/manifest.json has the size
# of each file as stored.
MAX_DOWNLOAD_BYTES = 25_000_000
MAX_WORKBOOK_BYTES = 50_000_000
# EIA's half-year files are 24 to 27 MB of text, about 2.0 to 2.3 MB gzip-compressed
# as sent. The first limit is on the wire, the second after gzip is undone.
# Both are in bytes (download.download_eia and eia.py apply them).
EIA_MAX_DOWNLOAD_BYTES = 64_000_000
EIA_MAX_CSV_BYTES = 64_000_000

# --- raw file layout ---------------------------------------------------------
# data/raw/ercot/<year>/<file as served>, data/raw/openmeteo/<year>/era5.json,
# data/raw/census/<short name>/<file as served>, and, when fetched,
# data/raw/eia/<year>_<Jan_Jun|Jul_Dec>/<file as served>.csv.gz (or .csv if EIA sent
# it uncompressed); manifest.json lists them all.
MANIFEST_JSON = RAW_DIR / "manifest.json"
# An answer of Open-Meteo's API has no file name of its own, so every year's is
# stored under this one. The name is fixed: it does not follow OPEN_METEO_MODEL.
WEATHER_RAW_NAME = "era5.json"
# The <short name> folders above: one for the file of CENSUS_COUNTY_2020S_URL,
# one for that of CENSUS_COUNTY_2010S_URL (download.download_census).
RAW_CENSUS_2020S_DIR = RAW_CENSUS_DIR / "county_2020s"
RAW_CENSUS_2010S_DIR = RAW_CENSUS_DIR / "county_2010s"

# --- data quality ------------------------------------------------------------
# Values of the `quality` column in the load and dataset files. The build sets
# two of them itself: "ok", and "missing" for an hour whose cell is empty in the
# archive. The other three come from the windows in the flags file
# (QUALITY_FLAGS_CSV):
#   load_shed         ERCOT had ordered rotating outages (in Winter Storm Uri,
#                     until 00:42 on 18 February 2021), or service was still
#                     being restored after them (ERCOT returned to normal
#                     operations at 10:35 on 19 February), so the value is the
#                     load that was served and not the demand. Set by hand.
#   suspect           the archive value is known or very likely to be wrong.
#                     Set by hand; the note of each window gives the evidence.
#                     Not every fault has a window. Some faults of the archive
#                     alone are left ok: days on which its North Central share
#                     of the total steps at midnight by 0.8 to 1.6 percentage
#                     points more (or less) than the operational series' share.
#                     Examples, not a complete list: 4 Mar 2020, 28 Apr 2021,
#                     7 Jan 2022, 20 Jan 2022 to about 10:00 on 22 Jan, 9, 16
#                     and 17 Jan 2023 (on 16 Jan the operational share steps
#                     too), 1 and 17 Feb 2023, 6 Jan 2025 and 15 Oct 2026. They
#                     are worth 1.7 to 2.9 percent by daily deviation (step 4
#                     below) and up to about 6 percent against the operational
#                     series in single hours. A window can mark a smaller fault:
#                     the one hour of 22 Jan 2025 is 4.1 percent above the
#                     operational series, on a day that deviates by 0.68 percent.
#   sources_disagree  ERCOT's two official series for this zone differ markedly,
#                     and it is not known which of them is right. The two are
#                     the settled archive used here and the operational series
#                     that EIA publishes as EIA-930 sub-region NCEN. Set by the
#                     rule below.
#
# The rule for sources_disagree:
# 1. For every hour that has both series, divide the operational value by the
#    archive value. A series has a value for an hour when it gives a number above
#    0: the load of this zone is never 0 or below, so such a number is a fault,
#    and the hour is left out (`uv run dfwload compare` lists any). An hour belongs
#    to the local (Central time) day on which it starts. A day with at least 20
#    such hours gets the mean of their ratios, its daily ratio; a day with fewer
#    gets none.
# 2. Days with an hour inside a suspect or load_shed window are not used for any
#    usual level and are never flagged: their hours already carry a warning, and
#    their ratios would distort the usual level. Such days are read off the wall
#    clock: every date from that of start_local to that of the hour before
#    end_local, so a window on the hour skipped in spring still counts. The daily
#    table still shows their usual level and deviation, with eligible 0. Every
#    other day with a daily ratio is usable (eligible 1).
# 3. The usual level of a day is the median of the daily ratios of the usable
#    days among the 121 calendar days centred on it (60 either side), if there are
#    at least 61 of them; otherwise the day has none. The two series never agree
#    exactly, and the yearly median of the ratio ranges from 0.987 (2019) to 1.014
#    (2025), so a day is compared with what was usual at the time and not with 1.
# 4. Its deviation is daily ratio / usual level - 1; a day without a usual level
#    has none. Three days in four stay within 1 percent; 1.4826 times the median
#    absolute deviation, a measure of spread that a few wild days cannot move, is
#    0.8 percent.
# 5. A window is a run of consecutive usable days that all deviate by 2 percent
#    or more, in either direction, holding at least one day at 3 percent or
#    more: a window needs a day at 3 percent or more, and the days at 2 percent
#    or more joined to it without a break, before it or after it, belong to it.
#    A day without a deviation breaks a run. A window covers whole days, from
#    00:00 on its first day to 00:00 after its last.
# Two and three percent are a convention, a cut through a continuum.
# ARCHIVE_VS_OPERATIONAL_CSV lists every day of the comparison with its paired
# hours, daily ratio, whether it is usable, usual level, deviation and verdict,
# so the cut can be checked or moved; tests/test_data_integrity.py applies the
# rule to that table again. `uv run dfwload compare` works the table and the
# sources_disagree rows out again, from data/raw or (with --from-table) from the
# table's own ratio column, and with --write replaces them.
#
# Why 121 days: the comparison holds stretches of a month or more in which the
# daily ratio sits 1 to 2 percent off its level and then returns, most clearly
# from 17 December 2022 to 17 January 2023 and from 30 January to 5 March 2026.
# A median over 61 days follows such a stretch: inside those two, the 61-day
# level lies nearer the stretch than the 121-day level, by a median of 1.3 and
# 0.8 percent over the days of each stretch, and with 61 days the rule would
# flag none of the nine days of February 2026 that it flags with 121. Of the
# spans tried (61, 91, 121, 181 and 365 days), 121 is the shortest at which the
# usual level inside both stretches stays within 0.25 percent of the 365-day
# level (a median of about 0.1 percent). The shortest such span is taken
# because it follows the slow drift of the ratio most closely. A stretch still
# pulls its own 121-day level towards it, by 0.25 to 0.44 percent inside those
# two. A third, longer stretch shows the limit: from 8 April to 23 May 2020 (46
# days) the daily ratio sits a median of 1.2 percent above a 121-day level that
# leaves the stretch out, the stretch pulls its own 121-day level up by 0.27 to
# 0.90 percent, and that level lies 0.78 to 0.90 percent above the 365-day
# level there. Its worst day, 7 May 2020, deviates by 2.58 percent and is not
# flagged (3.03 against a level that leaves the stretch out); a 365-day span
# would flag 4 to 8 May 2020.
#
# The step of December 2025: the level of the ratio drops between 2 and 5
# December 2025. The median daily ratio is 1.0145 over the 365 days up to 2
# December and 0.998 from 5 December to the end of the comparison, and there
# are no operational values for 3 and 4 December. A median across the step
# would mix the two levels, so each side has its own: a day up to 2 December
# 2025 uses only days up to then, a day from 5 December on only days from then
# on. One explanation for the higher level before the step is the charging of
# batteries, counted in the operational series until then and apparently not in
# the archive; it is an inference from EIA's notes on the system total, not
# something documented for this zone.
#
# As shipped, the comparison covers 27 May 2019 to 31 October 2026: EIA's
# sub-region values for North Central start on the first date, and the archive
# files ended on the second when the table was made. An hour after its end carries
# no sources_disagree code until `uv run dfwload download --only eia` and
# `uv run dfwload compare --write` extend it and `uv run dfwload build` is run
# again. The last 60 days of the table, and any window among them, can still
# change when it is extended.
QUALITY_OK = "ok"
QUALITY_MISSING = "missing"
QUALITY_SUSPECT = "suspect"
# The three codes that a row of the flags file may carry; the build refuses any
# other. This is also what the examples in DETAILS.md give to score() and skill()
# as exclude_quality.
QUALITY_FLAGGED: tuple[str, ...] = ("load_shed", QUALITY_SUSPECT, "sources_disagree")

# The rule for sources_disagree in numbers (src/dfwload/compare.py applies it;
# tests/test_data_integrity.py keeps a copy of its own).
# The steps are those of the rule above. The two percentages are Fractions
# because compare.py applies the rule in exact arithmetic: a deviation is a
# Fraction too, and is set against them without rounding.
DISAGREE_MIN_PAIRED_HOURS = 20  # step 1: the paired hours a day needs for a daily ratio
DISAGREE_HALF_SPAN_DAYS = 60  # 121 calendar days centred on the day
DISAGREE_MIN_USABLE_DAYS = 61  # step 3: the usable days a usual level needs
DISAGREE_EXTEND_AT = Fraction(2, 100)  # step 5: 2 percent off the usual level, either way
DISAGREE_START_AT = Fraction(3, 100)  # step 5: 3 percent, which a window needs on one day
# The two sides of the step of December 2025 (above). Each date belongs to its
# side; 3 and 4 December 2025, between them, are on neither and get no usual level.
DISAGREE_LAST_DAY_BEFORE_STEP = date(2025, 12, 2)
DISAGREE_FIRST_DAY_AFTER_STEP = date(2025, 12, 5)
# The `source` column of every sources_disagree row that `uv run dfwload compare
# --write` puts in the flags file; tests/test_data_integrity.py checks the rows
# against a copy of this text.
DISAGREE_SOURCE = (
    "Comparison of the archive with EIA-930 sub-region NCEN; "
    "see reference/archive_vs_operational_daily.csv"
)

# Rounding noise in the archive is about 0.000003 MW; the one real defect
# (17 and 18 May 2021) is 681.8 MW or more.
# In MW: how far the ERCOT column may lie from the sum of the eight zones in one
# hour and still count as rounding. ercot.zone_sum_gaps applies it; on
# load_hourly.parquet it gives the 48 hours of those two days and no other.
ZONE_SUM_TOLERANCE_MW = 0.01
