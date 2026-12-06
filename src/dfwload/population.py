"""County population from two Census Bureau files.

The Census Bureau estimates the resident population of every county for 1 July
of each year. No single file covers 2010 to today:

* 2010 to 2019 come from the "intercensal" file, which was revised after the
  2020 census so that the decade agrees with the census at both ends;
* 2020 onward come from the newest "vintage" file. Every vintage re-estimates
  all years since 2020, which is why config pins one vintage by its URL.

The pipeline uses these numbers for one thing: weighting the weather of the
four counties into a single series. Annual values are plenty for that.
"""

from __future__ import annotations

import io
import re
from collections.abc import Iterable

import pandas as pd

from dfwload import config

COLUMNS: tuple[str, ...] = ("county", "fips", "year", "population", "source")
# The files keep the names the Census Bureau gives them, on disk and in `source`.
INTERCENSAL_FILE = config.CENSUS_COUNTY_2010S_URL.rsplit("/", 1)[-1]
VINTAGE_FILE = config.CENSUS_COUNTY_2020S_URL.rsplit("/", 1)[-1]

# In the intercensal file YEAR is a code, not a year: 1 is the April 2010 base,
# 2 to 11 are 1 July 2010 to 2019, and 12 is the April 2020 census count.
_FIRST_JULY_CODE, _LAST_JULY_CODE = 2, 11
_CODE_TO_YEAR = 2008
_VINTAGE_COLUMN = re.compile(r"POPESTIMATE(\d{4})")
_KEY_BY_FIPS = {county.fips: county.key for county in config.COUNTIES}


class PopulationError(ValueError):
    """A Census file does not hold what the pipeline needs from it."""


def parse_intercensal(raw: bytes) -> pd.DataFrame:
    """1 July estimates for 2010 to 2019 (fips, year, population) for the four counties."""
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
    years = range(int(table["year"].min()), int(table["year"].max()) + 1)
    for county in config.COUNTIES:
        have = sorted(table.loc[table["fips"] == county.fips, "year"])
        if have != list(years):
            raise PopulationError(
                f"{county.name}: expected one estimate for each year {years.start} to "
                f"{years[-1]}, found {have}"
            )
    return table.sort_values(["county", "year"], ignore_index=True)[list(COLUMNS)]


def county_shares(population: pd.DataFrame, years: Iterable[int]) -> pd.DataFrame:
    """Each county's share of the four-county population, one row per year asked for.

    Columns are the county keys and every row sums to 1. A year after the
    newest estimate reuses the newest one: the estimate for a year is only
    published the following spring, and the shares move by a fraction of a
    percentage point per year, so holding them is a small and honest error.
    """
    counts = population.pivot(index="year", columns="county", values="population")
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
    table = table.assign(fips=table["STATE"] + table["COUNTY"])
    table = table[table["fips"].isin(list(_KEY_BY_FIPS))]
    absent = sorted(set(_KEY_BY_FIPS) - set(table["fips"]))
    if absent:
        raise PopulationError(f"{what}: no rows for county codes {absent}")
    return table.reset_index(drop=True)


def _whole_numbers(text: pd.Series, what: str) -> pd.Series:
    try:
        return text.astype("int64")
    except (ValueError, TypeError) as exc:
        raise PopulationError(f"{what} holds something that is not a whole number") from exc
