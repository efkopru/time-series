# Copyright (c) 2026 Esad Kopru
# SPDX-License-Identifier: MIT
"""Score the two naive baselines in all eight of ERCOT's weather zones.

The build writes the hourly load of every weather zone, not only North Central's, so the
harness can put the same question to each: how far off is a forecast that only repeats
the past? This module asks it for the latest twelve complete months, and adds what helps
to read the answer: the mean and the highest load, and how far ERCOT's two official
series for the zone lie apart. `uv run dfwload report` (report.py) publishes the result.

What is scored. SeasonalNaive(24) and SeasonalNaive(168) from baselines.py, called
"yesterday" and "last_week" here, issued at 14:00 the day before (LEAD_HOURS) on one fold
per local day. That is the setting of DETAILS.md, "Yardsticks", so the North Central
figures are the ones given there.

What is compared. data/processed/load_hourly.parquet holds ERCOT's settled archive. EIA
republishes ERCOT's operational series for the same eight zones (EIA-930 sub-regions, in
data/raw/eia). The gap between the two is the mean of |operational - archive| / archive
over the hours in which both have a value above 0, in percent. It says how sure the
archive's figure for a zone is: a forecast error smaller than the gap means little.

No hour is left out. The quality codes of load_hourly.parquet describe North Central
alone (DETAILS.md, "Data quality"); nobody has checked the other zones hour by hour, and
the scores would not be comparable if one zone lost its doubtful hours and seven did not.

This module writes no file, reads no clock and draws no random number: the same tables
give the same scores. tests/test_report.py checks it on made-up series, and against the
published table where the data is there.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

from dfwload import config, eia
from dfwload.backtest import backtest, operating_day_folds
from dfwload.baselines import SeasonalNaive
from dfwload.metrics import score

# The forecast for a day is issued ten hours before it starts: 14:00 the day before.
LEAD_HOURS = 10
# The two baselines, by the name their columns carry: the season each repeats, in hours.
SEASONS: dict[str, int] = {"yesterday": 24, "last_week": 168}
# The period that stands for all twelve months. The others are months, such as "2026-01".
WHOLE_YEAR = "year"
# Days of history kept before the first day scored. The weekly baseline reaches back one
# week, and further only over hours without a value; three weeks leave room for that.
_HISTORY_DAYS = 21


@dataclass(frozen=True)
class Zone:
    """One weather zone: its column in load_hourly.parquet and its names elsewhere."""

    key: str  # the column of load_hourly.parquet, as in config.ZONES
    name: str  # as text and labels write it
    eia: str  # EIA-930's sub-region code
    code: str  # the code of the zone in the data of docs/index.html


ZONES: tuple[Zone, ...] = (
    Zone("coast", "Coast", "COAS", "COAST"),
    Zone("east", "East", "EAST", "EAST"),
    Zone("far_west", "Far West", "FWES", "FWEST"),
    Zone("north", "North", "NRTH", "NORTH"),
    Zone("north_central", "North Central", "NCEN", "NCENT"),
    Zone("south", "South", "SOUT", "SOUTH"),
    Zone("south_central", "South Central", "SCEN", "SCENT"),
    Zone("west", "West", "WEST", "WEST"),
)
ZONE_NAMES: dict[str, str] = {z.key: z.name for z in ZONES} | {config.TOTAL: "All eight zones"}

# The columns of the published table, in order, with the decimals each is written with.
# None marks a column that is not a number.
SCORE_COLUMNS: dict[str, int | None] = {
    "zone": None,
    "period": None,
    "hours": 0,
    "mean_mw": 1,
    "peak_mw": 1,
    "peak_local": None,  # the local start of the hour with the highest load
    "mae_yesterday_mw": 1,
    "mape_yesterday_pct": 3,
    "mae_last_week_mw": 1,
    "mape_last_week_pct": 3,
    "gap_hours": 0,
    "gap_pct": 3,
}

_EIA_TIME = r"(\d\d)/(\d\d)/(\d{4}) (\d{1,2}):00:00 (AM|PM)"


class ResultsError(ValueError):
    """The scores or the report's files cannot be made; the message says what is missing."""


def scored_year(load: pd.DataFrame) -> tuple[date, date]:
    """The first and the last day of the latest twelve complete local months in the data.

    The same rule as section 5 of notebooks/01_starter.ipynb. A month is complete when the
    data runs to its last hour.
    """
    last_hour = load["ts_local"].iloc[-1].tz_localize(None)
    last_month = (last_hour + pd.Timedelta(hours=1)).to_period("M") - 1
    return (last_month - 11).start_time.date(), last_month.end_time.date()


def zone_scores(
    load: pd.DataFrame, operational: pd.DataFrame, first_day: date, last_day: date
) -> pd.DataFrame:
    """One row per zone and period: the errors of both baselines, the load and the gap.

    `load` has the columns of load_hourly.parquet and `operational` is what
    read_operational_by_zone returns. The zones come in the order of config.ZONES with the
    ERCOT total last, and for each the whole year comes before its months. Figures are not
    rounded: published() does that. The columns are those of SCORE_COLUMNS.
    """
    folds = operating_day_folds(first_day, last_day, lead_hours=LEAD_HOURS)
    # A fold needs the hours just before its origin and no others, so the years before the
    # scored one are left out: with them each fold would search a table ten times as long.
    start = folds[0].test_start - pd.Timedelta(days=_HISTORY_DAYS)
    recent = load.loc[load["ts_utc"] >= start].reset_index(drop=True)
    inside = (recent["ts_utc"] >= folds[0].test_start) & (recent["ts_utc"] < folds[-1].test_end)
    year = recent.loc[inside]
    months = year["ts_local"].dt.strftime("%Y-%m")
    gaps = _gaps(year, operational)

    rows: list[dict[str, object]] = []
    for key in (*config.ZONES, config.TOTAL):
        errors = {}
        for name, season in SEASONS.items():
            model = SeasonalNaive(season_hours=season, target=key)
            run = backtest(recent, model, folds, target=key)
            by_month = score(run, by=["year", "month"])
            errors[name] = {WHOLE_YEAR: score(run).iloc[0]} | {
                f"{y}-{m:02d}": line for (y, m), line in by_month.iterrows()
            }
        for period in (WHOLE_YEAR, *months.unique()):
            hours = year if period == WHOLE_YEAR else year.loc[months == period]
            gap = gaps.loc[hours.index, key].dropna()
            peak = hours.loc[hours[key].idxmax()]
            row: dict[str, object] = {
                "zone": key,
                "period": period,
                "hours": int(errors["yesterday"][period]["n"]),
                "mean_mw": hours[key].mean(),
                "peak_mw": peak[key],
                "peak_local": f"{peak['ts_local']:%Y-%m-%d %H:%M}",
                "gap_hours": len(gap),
                "gap_pct": gap.mean(),
            }
            for name in SEASONS:
                row[f"mae_{name}_mw"] = errors[name][period]["mae"]
                row[f"mape_{name}_pct"] = errors[name][period]["mape_pct"]
            rows.append(row)
    return pd.DataFrame(rows)[list(SCORE_COLUMNS)]


def yearly_means(load: pd.DataFrame) -> pd.DataFrame:
    """Mean load of every zone and of the total in each calendar year, MW, with its hours.

    The last year is the part of it that the data covers; its count of hours shows that.
    """
    by_year = load.groupby(load["ts_local"].dt.year)
    means = by_year[[*config.ZONES, config.TOTAL]].mean()
    means.insert(0, "hours", by_year.size())
    return means.rename_axis("year").reset_index()


def published(scores: pd.DataFrame) -> pd.DataFrame:
    """The scores as the published table gives them: rounded, in the order of SCORE_COLUMNS."""
    decimals = {name: places for name, places in SCORE_COLUMNS.items() if places is not None}
    table = scores[list(SCORE_COLUMNS)].round(decimals)
    whole = [name for name, places in decimals.items() if places == 0]
    return table.astype(dict.fromkeys(whole, "int64"))


def percent(value: float) -> str:
    """A figure in percent to one decimal, rounded the way docs/results.html rounds it.

    JavaScript's toFixed rounds an exact half up and Python's format rounds it to the even
    neighbour, so 4.25 would read 4.3 on the page and 4.2 in the report.
    """
    return str(Decimal(value).quantize(Decimal("0.1"), ROUND_HALF_UP))


def whole(value: float) -> str:
    """A figure in MW: a whole number with its thousands marked, an exact half rounded up."""
    return f"{Decimal(value).quantize(Decimal(1), ROUND_HALF_UP):,}"


def read_operational_by_zone(
    first_day: date, last_day: date, folder: Path | None = None
) -> pd.DataFrame:
    """ERCOT's operational load of every zone, MW, by the UTC start of the hour.

    It reads the half-year files under `folder` (config.RAW_EIA_DIR unless given) that
    cover the local days asked for. NaN stands where EIA has no value. eia.py reads the
    same files for North Central alone and checks every row; here the check is that no
    zone has an hour twice, and tests/test_report.py holds North Central's column against
    eia.read_operational().
    """
    folder = config.RAW_EIA_DIR if folder is None else folder
    parts = []
    for year in range(first_day.year, last_day.year + 1):
        for half, (start, end) in {"Jan_Jun": (1, 6), "Jul_Dec": (7, 12)}.items():
            if (year, end) < (first_day.year, first_day.month):
                continue
            if (year, start) > (last_day.year, last_day.month):
                continue
            name = eia.file_name(year, half)
            found = sorted((folder / f"{year}_{half}").glob(f"{name}*"))
            if len(found) != 1:
                raise ResultsError(
                    f"no EIA file for {year} {half} under {folder}; run "
                    "`uv run dfwload download --only eia` first"
                )
            parts.append(_read_half_year(found[0]))
    table = pd.concat(parts)
    if table.duplicated(["ts_utc", "zone"]).any():
        raise ResultsError(f"the EIA files under {folder} give a zone the same hour twice")
    return table.pivot(index="ts_utc", columns="zone", values="mw")[list(config.ZONES)]


def _read_half_year(path: Path) -> pd.DataFrame:
    """The rows of ERCOT's zones in one EIA file: ts_utc (hour start), zone and mw."""
    text = eia.csv_text(path.read_bytes(), path.name)
    columns = ["Balancing Authority", "Sub-Region", "Demand (MW)", "UTC Time at End of Hour"]
    rows = pd.read_csv(io.StringIO(text), usecols=columns, dtype=str, keep_default_na=False)
    rows = rows.loc[rows["Balancing Authority"] == config.EIA_BALANCING_AUTHORITY]
    zones = rows["Sub-Region"].map({z.eia: z.key for z in ZONES})
    rows, zones = rows.loc[zones.notna()], zones.dropna()
    # Read with a fixed pattern, not a date parser: %p follows the computer's language.
    parts = rows["UTC Time at End of Hour"].str.extract(_EIA_TIME)
    if parts.isna().any(axis=None):
        raise ResultsError(f"{path.name}: a time is not written the way EIA writes it")
    clock = parts[3].astype(int) % 12 + 12 * (parts[4] == "PM")
    ends = pd.to_datetime(parts[2] + "-" + parts[0] + "-" + parts[1], format="%Y-%m-%d", utc=True)
    starts = ends + pd.to_timedelta(clock - 1, unit="h")
    demand = pd.to_numeric(rows["Demand (MW)"].str.replace(",", "").replace("", None))
    return pd.DataFrame({"ts_utc": starts.dt.as_unit("us"), "zone": zones, "mw": demand})


def _gaps(year: pd.DataFrame, operational: pd.DataFrame) -> pd.DataFrame:
    """|operational - archive| / archive in percent, by the rows of `year`; NaN without a pair.

    The total is compared with the sum of the eight operational values, where all are there.
    """
    other = operational.reindex(pd.DatetimeIndex(year["ts_utc"]))
    other[config.TOTAL] = other[list(config.ZONES)].sum(axis=1, min_count=len(config.ZONES))
    other.index = year.index
    archive = year[[*config.ZONES, config.TOTAL]]
    other = other[archive.columns]
    paired = (other > 0) & (archive > 0)
    return ((other - archive).abs() / archive * 100).where(paired)
