# Copyright (c) 2026 Esad Kopru
# SPDX-License-Identifier: MIT
"""County population from two Census Bureau files.

The Census Bureau estimates the resident population of every county for 1 July
of each year. No single file covers 2010 to today:

* 2010 to 2019 come from the "intercensal" file, which was revised after the
  2020 census so that the decade agrees with the census at both ends;
* 2020 onward come from the newest "vintage" file. Every vintage re-estimates
  all years since 2020, which is why config pins one vintage by its URL.

The pipeline uses these numbers for one thing: weighting the weather of the
four counties into a single series. Annual values are plenty for that.

What is read and what is made. `uv run dfwload download` fetches the two files
from config.CENSUS_COUNTY_2010S_URL and config.CENSUS_COUNTY_2020S_URL and keeps
them as served, under the names the Census Bureau gives them (as config names
them now):

    data/raw/census/county_2010s/cc-est2020int-agesex-48.csv   the counties of Texas
    data/raw/census/county_2020s/co-est2025-alldata.csv        every US county and state

`uv run dfwload build` reads them (build.build_population), writes the table of
combine() to data/processed/population_annual.parquet (64 rows as built on
4 December 2026: four counties, 2010 to 2025) and turns it into weights with
county_shares (build.build_dataset). The downloader runs parse_intercensal on
the first file and parse_vintage on the second before it stores them. Nothing
here writes a file or contacts a site.

A `year` here is the year of a 1 July estimate. The build gives every hour the
shares of the local (Central time) calendar year in which it starts.

In DETAILS.md: "data/processed/population_annual.parquet" and "Sources, licences
and attribution".
"""

from __future__ import annotations

import io
import re
from collections.abc import Iterable

import pandas as pd

from dfwload import config

# The columns of the table that combine() returns, in the order in which
# population_annual.parquet has them. DETAILS.md says what each one holds.
COLUMNS: tuple[str, ...] = ("county", "fips", "year", "population", "source")
# The files keep the names the Census Bureau gives them, on disk and in `source`.
INTERCENSAL_FILE = config.CENSUS_COUNTY_2010S_URL.rsplit("/", 1)[-1]
VINTAGE_FILE = config.CENSUS_COUNTY_2020S_URL.rsplit("/", 1)[-1]

# In the intercensal file YEAR is a code, not a year: 1 is the April 2010 base,
# 2 to 11 are 1 July 2010 to 2019, and 12 is the April 2020 census count.
# The file fetched on 4 December 2026 has one row for each county and each code
# from 1 to 12. Only the ten July codes are read. A July code plus 2008 is its
# year: 2 gives 2010 and 11 gives 2019.
_FIRST_JULY_CODE, _LAST_JULY_CODE = 2, 11
_CODE_TO_YEAR = 2008
# The columns of the vintage file that hold a 1 July estimate, with the year in
# the name: POPESTIMATE2020 to POPESTIMATE2025 in the file fetched on 4 December
# 2026. No other column is read as a population (ESTIMATESBASE2020, for one, is not).
_VINTAGE_COLUMN = re.compile(r"POPESTIMATE(\d{4})")
# Five-digit state and county code -> county key ("48113" -> "dallas"), for the
# four counties of config.COUNTIES. Rows of any other county are not kept.
_KEY_BY_FIPS = {county.fips: county.key for county in config.COUNTIES}


class PopulationError(ValueError):
    """A Census file does not hold what the pipeline needs from it."""


def parse_intercensal(raw: bytes) -> pd.DataFrame:
    """1 July estimates for 2010 to 2019 (fips, year, population) for the four counties.

    `raw` is the file as served. It is long: one row per county and YEAR code,
    with the total population in POPESTIMATE. Its other value columns (that
    total by sex and by age group, and median ages) are not read.
    """
    rows = _county_rows(raw, ("YEAR", "POPESTIMATE"), "intercensal file")
    code = _whole_numbers(rows["YEAR"], "YEAR")
    july = code.between(_FIRST_JULY_CODE, _LAST_JULY_CODE)
    return pd.DataFrame(
        {
            "fips": rows.loc[july, "fips"],
            "year": code[july] + _CODE_TO_YEAR,
            "population": _whole_numbers(rows.loc[july, "POPESTIMATE"], "POPESTIMATE"),
        }
    ).reset_index(drop=True)


def parse_vintage(raw: bytes) -> pd.DataFrame:
    """1 July estimates for 2020 onward (fips, year, population) for the four counties.

    The file is wide, one POPESTIMATE<year> column per year, and gains a column
    with every vintage. The years are read from the header, not assumed.
    """
    rows = _county_rows(raw, (), "vintage file")
    year_columns = [c for c in rows.columns if _VINTAGE_COLUMN.fullmatch(c)]
    if not year_columns:
        raise PopulationError("vintage file: no POPESTIMATE<year> columns")
    long = rows.melt(id_vars="fips", value_vars=year_columns, value_name="population")
    return pd.DataFrame(
        {
            "fips": long["fips"],
            "year": _whole_numbers(long["variable"].str[-4:], "year in the header"),
            "population": _whole_numbers(long["population"], "POPESTIMATE"),
        }
    )


def combine(intercensal: pd.DataFrame, vintage: pd.DataFrame) -> pd.DataFrame:
    """Join the two periods into one table: county, fips, year, population, source.

    Checked before it is returned: every county has every year from the first
    (2010) to the newest estimate exactly once. A hole would silently turn into
    a wrong weight later.
    """
    table = pd.concat(
        [intercensal.assign(source=INTERCENSAL_FILE), vintage.assign(source=VINTAGE_FILE)],
        ignore_index=True,
    )
    table["county"] = table["fips"].map(_KEY_BY_FIPS)
    # The two files do not overlap: 2010 to 2019 from the first, 2020 on from the
    # second. The check below refuses a year with two estimates like a missing one.
    years = range(int(table["year"].min()), int(table["year"].max()) + 1)
    for county in config.COUNTIES:
        have = sorted(table.loc[table["fips"] == county.fips, "year"])
        if have != list(years):
            raise PopulationError(
                f"{county.name}: expected one estimate for each year {years.start} to "
                f"{years[-1]}, found {have}"
            )
    # Sorted by county key and year, so the rows come in the same order on every
    # run, whatever order the files list the counties in.
    return table.sort_values(["county", "year"], ignore_index=True)[list(COLUMNS)]


def county_shares(population: pd.DataFrame, years: Iterable[int]) -> pd.DataFrame:
    """Each county's share of the four-county population, one row per year asked for.

    Columns are the county keys and every row sums to 1. A year after the
    newest estimate reuses the newest one: the estimate for a year is only
    published the following spring, and the shares move by a fraction of a
    percentage point per year, so holding them is a small and honest error.

    The evidence, as of 4 December 2026: the Vintage 2025 file was last modified
    on 26 March 2026 (its Last-Modified header in data/raw/manifest.json), and in
    the table built that day no share moves by more than 0.67 percentage points
    from one year to the next (Dallas, 2020 to 2021). This function, given that
    table and the years 2010 to 2025, shows every share.
    """
    counts = population.pivot(index="year", columns="county", values="population")
    # In the order of config.COUNTY_KEYS, not the alphabetical order pivot gives:
    # build.build_dataset multiplies the shares with the county columns by position.
    counts = counts[list(config.COUNTY_KEYS)]
    shares = counts.div(counts.sum(axis=1), axis=0)
    wanted = sorted({int(year) for year in years})
    if wanted and wanted[0] < shares.index.min():
        raise PopulationError(
            f"no population estimate before {shares.index.min()}, but {wanted[0]} was asked for"
        )
    result = shares.loc[[min(year, shares.index.max()) for year in wanted]]
    result.index = pd.Index(wanted, name="year")
    return result


def _county_rows(raw: bytes, needed: tuple[str, ...], what: str) -> pd.DataFrame:
    """Rows of the four counties from a Census CSV, with a 5-digit `fips` column.

    Everything is read as text so that codes such as '085' keep their zeros.
    The vintage file is Latin-1 (it holds one accented county name), and the
    intercensal file is plain ASCII, which Latin-1 reads just as well.
    """
    try:
        table = pd.read_csv(io.BytesIO(raw), encoding="latin-1", dtype=str)
    except ValueError as exc:  # pandas reports an empty or malformed file as a ValueError
        raise PopulationError(f"{what}: not a readable CSV table ({exc})") from exc
    missing = [c for c in ("SUMLEV", "STATE", "COUNTY", *needed) if c not in table.columns]
    if missing:
        raise PopulationError(f"{what}: columns {missing} are missing")
    table = table[table["SUMLEV"] == "050"]  # 050 marks a county row (040 is a whole state)
    # STATE has two digits and COUNTY three: "48" and "113" make "48113", Dallas County.
    table = table.assign(fips=table["STATE"] + table["COUNTY"])
    table = table[table["fips"].isin(list(_KEY_BY_FIPS))]
    absent = sorted(set(_KEY_BY_FIPS) - set(table["fips"]))
    if absent:
        raise PopulationError(f"{what}: no rows for county codes {absent}")
    return table.reset_index(drop=True)


def _whole_numbers(text: pd.Series, what: str) -> pd.Series:
    """A column of text as int64; `what` names it in the error if a cell is not a whole number.

    A population with a decimal point, an empty cell or a word is refused, not
    rounded or skipped: the files give people as whole numbers.
    """
    try:
        return text.astype("int64")
    except (ValueError, TypeError) as exc:
        raise PopulationError(f"{what} holds something that is not a whole number") from exc
