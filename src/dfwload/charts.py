# Copyright (c) 2026 Esad Kopru
# SPDX-License-Identifier: MIT
"""The graphs of the report, drawn with matplotlib.

Each function draws one figure and returns it; FIGURES names them in the order in which the
report shows them. `uv run dfwload report` (report.py) saves every one as a PNG in
docs/reports/figures, which the Markdown shows, and as an SVG for the PDF, where lines and
letters stay sharp at any size. No function reads a file: they get the tables of Tables.

One palette for all of them, that of notebooks/01_starter.ipynb and of the maps in docs/:
the actual load is blue, "repeat yesterday" orange and "repeat last week" aqua, always. A
value on a map or in a grid takes a step of one blue ramp, darker for more; the steps are
the same in every figure and in docs/results.html, so a colour means the same error
everywhere.

Weather data in the figures: Open-Meteo.com, CC BY 4.0. The report credits it under each
figure that shows weather.

A graph is often copied without its page, so with_credit writes under each one whose graph it
is, its licence and whose data it shows.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.font_manager import get_font_names
from matplotlib.patches import FancyArrowPatch, Patch, PathPatch, Rectangle
from matplotlib.path import Path as Outline
from matplotlib.patheffects import withStroke
from matplotlib.ticker import FuncFormatter, MultipleLocator
from matplotlib.transforms import Bbox

from dfwload import config
from dfwload.results import WHOLE_YEAR, ZONE_NAMES, percent, whole
from dfwload.zone_shapes import Line, Shapes

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
GREY = "#7a7a7a"  # what is neither the load nor one of the two baselines
PAPER, LAND = "#ffffff", "#f4f2ec"
FLAG_COLOURS = {"load_shed": "#dc3c3d", "suspect": "#fbb315"}

# The upper ends of the first five classes of an error in percent, and the six steps of the
# blue ramp. docs/results.html has the same numbers (ERROR_BREAKS and the --s1 to --s6 of its
# light theme); tests/test_report.py holds the two together.
ERROR_BREAKS = (4, 6, 8, 10, 14)
RAMP = ("#cce3fd", "#9dc8f7", "#6aabf1", "#257de0", "#1b64be", "#0e3d7e")
ON_RAMP = (INK, INK, INK, PAPER, PAPER, PAPER)  # the ink that reads on each step

YESTERDAY, LAST_WEEK = "Repeat yesterday", "Repeat last week"
TARGET = config.TARGET_ZONE

_FONTS = [name for name in ("Segoe UI", "DejaVu Sans") if name in get_font_names()]
STYLE: dict[str, object] = {
    "font.family": _FONTS or ["sans-serif"],
    "font.size": 9,
    "figure.facecolor": PAPER,
    "figure.constrained_layout.use": True,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": MUTED,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlecolor": INK,
    "axes.titlepad": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": MUTED,
    "ytick.labelcolor": MUTED,
    "lines.linewidth": 1.8,
    "lines.solid_capstyle": "round",
    "legend.frameon": False,
    "legend.fontsize": 9,
    "hatch.linewidth": 0.7,
    # The letters of an SVG as shapes, and its inner names from a fixed text, so that it
    # needs no font where it is shown and is the same on every run.
    "svg.fonttype": "path",
    "svg.hashsalt": "dfwload",
}
CREDIT = (
    f"\N{COPYRIGHT SIGN} {config.COPYRIGHT_YEAR} {config.AUTHOR}, {config.CONTENT_LICENCE}, "
    f"{config.PROJECT_URL.removeprefix('https://')}"
)
CREDIT_STRIP = 0.2  # inches, below each graph
_THOUSANDS = FuncFormatter(lambda value, _: f"{value / 1000:g}K" if value else "0")
_PERCENT = FuncFormatter(lambda value, _: f"{value:g}%")


@dataclass(frozen=True)
class Tables:
    """What the figures are drawn from."""

    scores: pd.DataFrame  # results.published()
    by_year: pd.DataFrame  # results.yearly_means()
    dataset: pd.DataFrame  # data/processed/dataset_hourly.parquet
    week: pd.DataFrame  # ts_local, y, yesterday and last_week of the sample week
    shapes: Shapes

    def year(self) -> pd.DataFrame:
        """The whole-year scores of the eight zones, by zone."""
        rows = self.scores[self.scores["period"] == WHOLE_YEAR].set_index("zone")
        return rows.loc[list(config.ZONES)]

    def by_month(self, column: str) -> pd.DataFrame:
        """One score of the eight zones by month: a row per zone, a column per month."""
        months = self.scores[self.scores["period"] != WHOLE_YEAR]
        return months.pivot(index="zone", columns="period", values=column).loc[list(config.ZONES)]


def with_credit(fig: Figure, name: str) -> Bbox:
    """Write the credit line below a graph; return the area to save, in inches.

    The line stands in a strip of its own under the figure, so nothing in the graph moves.
    """
    width, height = fig.get_size_inches()
    line = f"{CREDIT}. Data: {DATA_FROM[name]}" if DATA_FROM[name] else CREDIT
    fig.text(0.06 / width, -0.09 / height, line, size=6.5, color=MUTED, va="center")
    return Bbox.from_extents(0, -CREDIT_STRIP, width, height)


def error_class(value: float) -> int:
    """The step of RAMP for an error in percent: 0 under 4, ... 5 at 14 and over."""
    return bisect_right(ERROR_BREAKS, value)


def class_names(breaks: Sequence[float] = ERROR_BREAKS) -> list[str]:
    """The six classes in words, for a legend."""
    middle = [f"{low:g} to {high:g}" for low, high in zip(breaks, breaks[1:], strict=False)]
    return [f"under {breaks[0]:g}", *middle, f"{breaks[-1]:g} or more"]


def month_names(periods: Iterable[str]) -> list[str]:
    """ "2025-11" as "Nov", with the year under the first month and under each January."""
    names = []
    for i, period in enumerate(periods):
        stamp = pd.Timestamp(f"{period}-01")
        names.append(f"{stamp:%b}\n{stamp:%Y}" if i == 0 or stamp.month == 1 else f"{stamp:%b}")
    return names


# --- the maps ----------------------------------------------------------------


def zone_map(tables: Tables) -> Figure:
    """The day-ahead error of "repeat yesterday" in every zone, on a map of Texas."""
    fig = Figure(figsize=(7.2, 6.1))
    ax = fig.subplots()
    ax.set_title("How far off is a forecast that repeats yesterday?")
    _draw_map(ax, tables, name_size=9, value_size=13)
    _map_legend(ax)
    return fig


def link_preview(tables: Tables) -> Figure:
    """The card that a shared link to the results map shows: 1200 by 630 pixels at 100 dpi."""
    fig = Figure(figsize=(12, 6.3), layout="none", facecolor="#f9f9f9")
    ax = fig.add_axes((0.44, 0.02, 0.55, 0.96))
    _draw_map(ax, tables, name_size=12, value_size=18, note_size=11)
    ax.set_facecolor("#f9f9f9")
    year = tables.year()["mape_yesterday_pct"]
    fig.text(0.045, 0.79, "INTERACTIVE RESULTS MAP", color=MUTED, size=15, weight="bold")
    fig.text(
        0.045, 0.74, "How predictable is\nelectricity load\nacross Texas?", color=INK, size=36,
        weight="bold", va="top", linespacing=1.12,
    )  # fmt: skip
    fig.text(
        0.045, 0.40,
        "Repeating yesterday's load misses by\n"
        f"{percent(year['far_west'])}% in Far West and by {percent(year[TARGET])}% in\n"
        "North Central, around Dallas-Fort Worth.",
        color="#3a3a3a", size=19, va="top", linespacing=1.45,
    )  # fmt: skip
    fig.text(0.045, 0.075, CREDIT, color=MUTED, size=11.5)
    fig.text(0.045, 0.04, f"Data: {DATA_FROM['zone-map']}", color=MUTED, size=11.5)
    return fig


def _draw_map(
    ax: Axes, tables: Tables, *, name_size: float, value_size: float, note_size: float = 8
) -> None:
    shapes, errors = tables.shapes, tables.year()["mape_yesterday_pct"]
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-10, shapes.width + 10)
    ax.set_ylim(shapes.height + 10, -10)
    ax.add_patch(PathPatch(_outline(shapes.unlisted), fc=LAND, ec="#cfcabd", hatch="////", lw=0))
    for key in config.ZONES:
        fill = RAMP[error_class(errors[key])]
        ax.add_patch(PathPatch(_outline(shapes.zones[key]), fc=fill, ec=fill, lw=0.4))
    ax.add_patch(
        PathPatch(_outline(shapes.counties, closed=False), fc="none", ec=PAPER, lw=0.4, alpha=0.55)
    )
    for key in config.ZONES:
        ax.add_patch(PathPatch(_outline(shapes.zones[key]), fc="none", ec=PAPER, lw=1.8))
    ax.add_patch(PathPatch(_outline(shapes.texas), fc="none", ec="#5f5c55", lw=1.1))
    ax.add_patch(PathPatch(_outline(shapes.four), fc="none", ec=INK, lw=1.4))
    for key in config.ZONES:
        x, y = shapes.labels[key]
        # The four counties stand where North Central's name would: it goes below them.
        y += 34 if key == TARGET else 0
        step = error_class(errors[key])
        halo = [withStroke(linewidth=2.2, foreground=RAMP[step])]
        name = ZONE_NAMES[key].replace("South Central", "South\nCentral")
        ax.annotate(
            name, (x, y), xytext=(0, 1), textcoords="offset points", ha="center", va="bottom",
            size=name_size, color=ON_RAMP[step], linespacing=0.95, path_effects=halo,
        )  # fmt: skip
        ax.annotate(
            f"{percent(errors[key])}%", (x, y), xytext=(0, 0), textcoords="offset points",
            ha="center", va="top", size=value_size, weight="bold", color=ON_RAMP[step],
            path_effects=halo,
        )  # fmt: skip
    top = min((point for ring in shapes.four for point in ring), key=lambda point: point[1])
    ax.annotate(
        "Dallas, Tarrant,\nCollin, Denton", (top[0], top[1]), xytext=(905, 215),
        ha="left", va="bottom", size=note_size, color=INK, linespacing=1.15,
        arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8, "shrinkA": 1, "shrinkB": 0},
    )  # fmt: skip


def _map_legend(ax: Axes) -> None:
    steps = [
        Patch(fc=fill, ec="none", label=name)
        for fill, name in zip(RAMP, class_names(), strict=True)
    ]
    unlisted = Patch(fc=LAND, ec="#cfcabd", hatch="////", lw=0, label="not in ERCOT's table")
    legend = ax.legend(
        handles=[*steps, unlisted], loc="lower left", bbox_to_anchor=(0.0, 0.0),
        title="Mean miss, percent of the load", alignment="left", handlelength=1.5,
        handleheight=1.0, labelspacing=0.45, fontsize=8.5, title_fontsize=8.5,
    )  # fmt: skip
    legend.get_title().set_color(MUTED)
    for text in legend.get_texts():
        text.set_color(MUTED)


def _outline(lines: Iterable[Line], *, closed: bool = True) -> Outline:
    """Rings or lines as one matplotlib path."""
    points: list[tuple[float, float]] = []
    codes: list[int] = []
    for line in lines:
        points += line
        codes += [Outline.MOVETO, *[Outline.LINETO] * (len(line) - 1)]
        if closed:
            points.append(line[0])
            codes.append(Outline.CLOSEPOLY)
    return Outline(points, codes)


# --- the load ----------------------------------------------------------------


def load_since_2012(tables: Tables) -> Figure:
    """Daily means of North Central's load, with the mean of every calendar year."""
    hourly = tables.dataset.set_index("ts_local")["load_mw"]
    daily = hourly.resample("D").mean()
    fig = Figure(figsize=(7.2, 2.9))
    ax = fig.subplots()
    ax.grid(axis="y")
    ax.plot(_wall(daily.index), daily, color="#9dc8f7", lw=0.6)
    means = tables.by_year.set_index("year")[TARGET]
    last = _wall(tables.dataset["ts_local"])[-1] + pd.Timedelta(hours=1)
    for year, mean in means.items():
        start = pd.Timestamp(f"{year}-01-01")
        end = min(pd.Timestamp(f"{year + 1}-01-01"), last)
        ax.plot([start, end], [mean, mean], color="#0e3d7e", lw=2.4, solid_capstyle="butt")
    first, full, part = means.index[0], means.index[-2], means.index[-1]
    until = f"to {last - pd.Timedelta('1D'):%b}"
    for year, day, side, note in (
        (first, "01-20", "left", ""),
        (full, "10-15", "right", ""),
        (part, "02-10", "left", until),
    ):
        ax.annotate(
            f"{year} {note}\n{whole(means[year])}".replace(" \n", "\n"),
            (pd.Timestamp(f"{year}-{day}"), 26_600), ha=side, va="bottom", size=8.5,
            weight="bold", color=INK, linespacing=1.15,
        )  # fmt: skip
    ax.set_title("North Central's load, daily means and the mean of each year")
    ax.set_ylabel("MW")
    ax.yaxis.set_major_formatter(_THOUSANDS)
    ax.set_ylim(0, 30_000)
    ax.set_xlim(pd.Timestamp(f"{first}-01-01"), pd.Timestamp(f"{part + 1}-06-01"))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    return fig


def load_vs_temperature(tables: Tables) -> Figure:
    """One dot per day: load against temperature, in an early and in a late year."""
    ok = tables.dataset[tables.dataset["quality"] == config.QUALITY_OK].set_index("ts_local")
    days = ok[["load_mw", "temp_c"]].resample("D").mean()
    days = days[ok["load_mw"].resample("D").count() >= 20]
    fig = Figure(figsize=(5.4, 2.9))
    ax = fig.subplots()
    ax.grid(axis="y")
    for year, colour in ((2013, BLUE), (2025, ORANGE)):
        part = days[days.index.year == year]
        ax.scatter(part["temp_c"], part["load_mw"], s=16, color=colour, ec=PAPER, lw=0.5)
        hot = part.nlargest(12, "temp_c")
        ax.annotate(
            str(year), (hot["temp_c"].max(), hot["load_mw"].mean()), xytext=(7, 0),
            textcoords="offset points", va="center", size=9.5, weight="bold", color=INK,
        )  # fmt: skip
    ax.margins(x=0.09)
    ax.set_title("Heat and cold both raise the load")
    ax.set_xlabel("daily mean temperature, four-county average (\N{DEGREE SIGN}C)")
    ax.set_ylabel("daily mean load, MW")
    ax.yaxis.set_major_formatter(_THOUSANDS)
    return fig


def february_2021(tables: Tables) -> Figure:
    """Load and temperature around Winter Storm Uri, with the hours that carry a warning."""
    wall = _wall(tables.dataset["ts_local"])
    inside = (wall >= pd.Timestamp("2021-02-07")) & (wall < pd.Timestamp("2021-03-04"))
    part, wall = tables.dataset[inside], wall[inside]
    fig = Figure(figsize=(7.2, 3.05))
    top, bottom = fig.subplots(2, 1, sharex=True, height_ratios=(1.7, 1))
    top.plot(wall, part["load_mw"], color=BLUE)
    bottom.plot(wall, part["temp_c"], color=MUTED)
    names = {
        "load_shed": "load served,\nnot demand",
        "suspect": "value known or\nlikely to be wrong",
    }
    for ax in (top, bottom):
        ax.grid(axis="y")
        for code, colour in FLAG_COLOURS.items():
            for i, (start, end) in enumerate(_runs(wall, (part["quality"] == code).to_numpy())):
                ax.axvspan(start, end, color=colour, alpha=0.2, lw=0)
                if ax is top and i == 0:
                    ax.text(
                        start + pd.Timedelta(hours=4), 30_200, names[code], va="top", size=8.5,
                        color=INK, linespacing=1.2,
                    )  # fmt: skip
    top.set_ylim(top=31_000)
    top.set_title("February 2021: the outages of Winter Storm Uri")
    top.set_ylabel("load, MW")
    top.yaxis.set_major_formatter(_THOUSANDS)
    bottom.set_ylabel("temperature, \N{DEGREE SIGN}C")
    bottom.xaxis.set_major_locator(mdates.WeekdayLocator(mdates.SU))
    bottom.xaxis.set_major_formatter(_DAY)
    bottom.set_xlim(wall[0], wall[-1])
    return fig


# --- the test ----------------------------------------------------------------


def day_ahead_test(tables: Tables) -> Figure:
    """A drawing of one test day: what is known at 14:00, and which hours each baseline copies."""
    fig = Figure(figsize=(7.2, 2.55))
    ax = fig.subplots()
    ax.set_xlim(-24, 72.5)
    ax.set_ylim(-0.25, 4.1)
    ax.axis("off")
    ax.set_title("One test day: Tuesday, forecast on Monday at 14:00", x=0.0)
    for day, name in enumerate(("Sunday", "Monday", "Tuesday")):
        ax.text(day * 24 + 12, 3.68, name, ha="center", color=MUTED)
        ax.plot([day * 24] * 2, [0, 3.95], color=GRID, lw=0.9, zorder=0)
    ax.plot([72] * 2, [0, 3.95], color=GRID, lw=0.9, zorder=0)

    def bar(start: float, end: float, y: float, text: str, **style: object) -> None:
        colour = style.pop("ink", INK)
        ax.add_patch(Rectangle((start + 0.2, y), end - start - 0.4, 0.56, **style))
        ax.text((start + end) / 2, y + 0.27, text, ha="center", va="center", size=8, color=colour)

    def copies(start: float, end: float, y: float, bend: float) -> None:
        ax.add_patch(
            FancyArrowPatch(
                (start, y), (end, y), connectionstyle=f"arc3,rad={bend}", arrowstyle="-|>",
                mutation_scale=9, color=MUTED, lw=1, shrinkA=0, shrinkB=0,
            )
        )  # fmt: skip

    for y, text in ((2.65, "Load"), (1.42, YESTERDAY), (0.2, LAST_WEEK)):
        ax.text(-23.5, y + 0.27, text, va="center", weight="bold", size=9, color=INK)
    bar(0, 38, 2.65, "known when the forecast is made", fc=BLUE, ink=PAPER)
    bar(38, 48, 2.65, "not known yet", fc=LAND, ec="#cfcabd", hatch="////", lw=0)
    bar(48, 72, 2.65, "24 hours forecast and scored", fc=PAPER, ec=INK, lw=1.2)
    ax.plot([38, 38], [2.55, 3.45], color=INK, lw=1.4)
    ax.text(37.5, 3.33, "14:00", ha="right", va="center", size=8, weight="bold", color=INK)
    bar(24, 38, 1.42, "Mon 00-14", fc=ORANGE)
    bar(14, 24, 1.42, "Sun 14-24", fc="#f9b48d")
    bar(48, 62, 1.42, "Tue 00-14", fc=ORANGE)
    bar(62, 72, 1.42, "Tue 14-24", fc="#f9b48d")
    copies(31, 55, 2.0, -0.13)
    copies(19, 67, 1.4, 0.09)
    bar(0, 24, 0.2, "Tuesday of the week before", fc=AQUA)
    bar(48, 72, 0.2, "Tue 00-24", fc=AQUA)
    copies(24.4, 47.6, 0.47, 0)
    return fig


def sample_week(tables: Tables) -> Figure:
    """The actual load and both forecasts, hour by hour, over the sample week."""
    week, wall = tables.week, _wall(tables.week["ts_local"])
    fig = Figure(figsize=(7.2, 3.1))
    ax = fig.subplots()
    ax.grid(axis="y")
    ax.plot(wall, week["last_week"], color=AQUA, lw=1.5, label=LAST_WEEK)
    ax.plot(wall, week["yesterday"], color=ORANGE, lw=1.5, label=YESTERDAY)
    ax.plot(wall, week["y"], color=BLUE, lw=2.4, label="Actual load")
    ax.set_title(f"Both baselines against the actual load, {_span(wall[0], wall[-1])}")
    ax.set_ylabel("MW")
    ax.yaxis.set_major_formatter(_THOUSANDS)
    ax.yaxis.set_major_locator(MultipleLocator(5_000))
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{mdates.num2date(x):%a} "
                                               f"{mdates.num2date(x).day}"))  # fmt: skip
    ax.set_xlim(wall[0], wall[-1] + pd.Timedelta(hours=1))
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="upper center", bbox_to_anchor=(0.5, -0.09), ncols=3)
    return fig


# --- the scores --------------------------------------------------------------


def error_by_month(tables: Tables) -> Figure:
    """Both baselines in North Central, month by month."""
    fig = Figure(figsize=(7.2, 2.9))
    ax = fig.subplots()
    ax.grid(axis="y")
    ends = {}
    for name, column, colour in (
        (LAST_WEEK, "mape_last_week_pct", AQUA),
        (YESTERDAY, "mape_yesterday_pct", ORANGE),
    ):
        values = tables.by_month(column).loc[TARGET]
        ax.plot(range(len(values)), values, color=colour, marker="o", ms=6.5, mec=PAPER, mew=1.2)
        ends[name] = values.iloc[-1]
    for name, value in ends.items():
        ax.annotate(
            name, (len(values) - 1, value), xytext=(9, 0), textcoords="offset points",
            va="center", size=9, weight="bold", color=INK, annotation_clip=False,
        )  # fmt: skip
    ax.set_xticks(range(len(values)), month_names(values.index))
    ax.set_xlim(-0.4, len(values) + 1.1)
    ax.set_ylim(0)
    ax.yaxis.set_major_formatter(_PERCENT)
    ax.set_title("North Central: the mean miss in each month")
    return fig


def zones_ranked(tables: Tables) -> Figure:
    """Both baselines in all eight zones, the hardest zone first."""
    year = tables.year().sort_values("mape_yesterday_pct")
    fig = Figure(figsize=(7.2, 3.3))
    ax = fig.subplots()
    ax.grid(axis="x")
    for y, (_, row) in enumerate(year.iterrows()):
        low, high = row["mape_yesterday_pct"], row["mape_last_week_pct"]
        ax.plot([low, high], [y, y], color=AXIS, lw=2, zorder=1)
        ax.scatter([low], [y], s=62, color=ORANGE, ec=PAPER, lw=1.2, zorder=2)
        ax.scatter([high], [y], s=62, color=AQUA, ec=PAPER, lw=1.2, zorder=2)
        for value, side in ((low, "right"), (high, "left")):
            ax.annotate(
                percent(value), (value, y), xytext=(-8 if side == "right" else 8, 0),
                textcoords="offset points", ha=side, va="center", size=8.5, color=INK,
            )  # fmt: skip
    _zone_ticks(ax, year.index)
    ax.set_xlim(0, 14)
    ax.xaxis.set_major_formatter(_PERCENT)
    ax.set_title("The mean miss of both baselines in every zone")
    handles = [
        ax.scatter([], [], s=62, color=colour, label=name)
        for name, colour in ((YESTERDAY, ORANGE), (LAST_WEEK, AQUA))
    ]
    ax.legend(handles=handles, loc="lower right", borderaxespad=0.2)
    return fig


def zones_by_month(tables: Tables) -> Figure:
    """The error of "repeat yesterday" in every zone and month, as a grid."""
    order = tables.year().sort_values("mape_yesterday_pct", ascending=False).index
    grid = tables.by_month("mape_yesterday_pct").loc[order]
    year = tables.year().loc[order, "mape_yesterday_pct"]
    fig = Figure(figsize=(7.2, 3.35))
    ax = fig.subplots()
    columns = [*range(len(grid.columns)), len(grid.columns) + 0.35]
    for y, zone in enumerate(order):
        for x, value in zip(columns, [*grid.loc[zone], year[zone]], strict=True):
            step = error_class(value)
            ax.add_patch(Rectangle((x - 0.47, y - 0.455), 0.94, 0.91, fc=RAMP[step], lw=0))
            whole = x == columns[-1]
            ax.text(
                x, y, percent(value), ha="center", va="center", size=8, color=ON_RAMP[step],
                weight="bold" if whole else "normal",
            )  # fmt: skip
    ax.set_xlim(-0.5, columns[-1] + 0.5)
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xticks(columns, [*month_names(grid.columns), "Whole\nyear"])
    _zone_ticks(ax, order)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_title("Repeat yesterday: the mean miss by zone and month, percent")
    return fig


def swing_and_error(tables: Tables) -> Figure:
    """The more a zone's load swings, the harder it is to copy."""
    year = tables.year()
    swing = year["peak_mw"] / year["mean_mw"]
    fig = Figure(figsize=(5.4, 3.4))
    ax = fig.subplots()
    ax.grid(axis="y")
    beside: dict[str, tuple[str, tuple[int, int]]] = {
        "east": ("center", (0, 12)), "north_central": ("center", (4, -13)),
        "south_central": ("right", (-8, 0)), "south": ("right", (-8, 0)),
        "west": ("center", (0, -13)),
    }  # fmt: skip
    for zone in config.ZONES:
        x, y = swing[zone], year.loc[zone, "mape_yesterday_pct"]
        own = zone == TARGET
        ax.scatter([x], [y], s=64, color=BLUE if own else GREY, ec=PAPER, lw=1.2, zorder=2)
        side, shift = beside.get(zone, ("left", (8, 0)))
        ax.annotate(
            ZONE_NAMES[zone], (x, y), xytext=shift, textcoords="offset points", ha=side,
            va="center", size=9, weight="bold" if own else "normal", color=INK,
        )  # fmt: skip
    ax.set_ylim(0, 10)
    ax.set_xlim(1.05, 1.92)
    ax.yaxis.set_major_formatter(_PERCENT)
    ax.set_title("Load that swings more is harder to copy")
    ax.set_xlabel("highest hour of the year, as a multiple of the mean load")
    ax.set_ylabel("mean miss, repeat yesterday")
    return fig


def two_series_gap(tables: Tables) -> Figure:
    """How far ERCOT's two official series lie apart, beside the error of the baseline."""
    year = tables.year().sort_values("gap_pct")
    marks = (
        ("gap_pct", GREY, "Gap between the two series"),
        ("mape_yesterday_pct", ORANGE, "Mean miss, repeat yesterday"),
    )
    fig = Figure(figsize=(7.2, 3.3))
    ax = fig.subplots()
    ax.grid(axis="x")
    for y, (_, row) in enumerate(year.iterrows()):
        values = [row[column] for column, _, _ in marks]
        ax.plot(values, [y, y], color=AXIS, lw=2, zorder=1)
        for value, (_, colour, _) in zip(values, marks, strict=True):
            left = value == min(values)
            ax.scatter([value], [y], s=62, color=colour, ec=PAPER, lw=1.2, zorder=2)
            ax.annotate(
                percent(value), (value, y), xytext=(-8 if left else 8, 0), va="center",
                textcoords="offset points", ha="right" if left else "left", size=8.5, color=INK,
            )  # fmt: skip
    _zone_ticks(ax, year.index)
    ax.set_xlim(0, 17)
    ax.xaxis.set_major_formatter(_PERCENT)
    ax.set_title("How far ERCOT's two official series lie apart")
    handles = [ax.scatter([], [], s=62, color=colour, label=text) for _, colour, text in marks]
    ax.legend(handles=handles, loc="lower right", borderaxespad=0.2)
    return fig


# DETAILS.md, "Yardsticks": the gap between the two series for North Central in ordinary
# periods, and the mean over January to November 2025 of ERCOT's own forecast.
NOISE_FLOOR = (0.8, 1.8)
ERCOT_FORECAST = 3.9


def yardsticks(tables: Tables) -> Figure:
    """One line in percent: the noise floor, ERCOT's forecast and the two baselines."""
    row = tables.year().loc[TARGET]
    fig = Figure(figsize=(7.2, 1.6))
    ax = fig.subplots()
    ax.set_xlim(0, 14)
    ax.set_ylim(-0.12, 1.02)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_position(("data", 0))
    ax.spines["bottom"].set_color(MUTED)
    ax.set_yticks([])
    ax.set_xticks(range(0, 15, 2))
    ax.xaxis.set_major_formatter(_PERCENT)
    ax.plot(NOISE_FLOOR, [0, 0], color=GREY, lw=7, solid_capstyle="butt", zorder=3)
    low, high = NOISE_FLOOR
    ax.annotate(
        f"ERCOT's two series\ndiffer by {low} to {high}%", ((low + high) / 2, 0.42),
        ha="center", va="bottom", size=8.5, color=INK, linespacing=1.15,
    )  # fmt: skip
    ax.plot([(low + high) / 2] * 2, [0.12, 0.36], color=AXIS, lw=1)
    marks = (
        (ERCOT_FORECAST, f"ERCOT's own forecast\n{ERCOT_FORECAST}% in 2025", GREY),
        (row["mape_yesterday_pct"], f"{YESTERDAY}\n{percent(row['mape_yesterday_pct'])}%", ORANGE),
        (row["mape_last_week_pct"], f"{LAST_WEEK}\n{percent(row['mape_last_week_pct'])}%", AQUA),
    )
    for x, text, colour in marks:
        ax.scatter([x], [0], s=90, color=colour, ec=PAPER, lw=1.4, zorder=3, clip_on=False)
        ax.annotate(
            text, (x, 0.42), ha="center", va="bottom", size=8.5, color=INK, linespacing=1.15
        )
        ax.plot([x, x], [0.12, 0.36], color=AXIS, lw=1)
    ax.annotate(
        "", (ERCOT_FORECAST + 0.3, 0.2), xytext=(row["mape_yesterday_pct"] - 0.3, 0.2),
        arrowprops={"arrowstyle": "-|>", "color": MUTED, "lw": 1.1},
    )  # fmt: skip
    ax.text(
        (ERCOT_FORECAST + row["mape_yesterday_pct"]) / 2, 0.27, "room for a model",
        ha="center", va="bottom", size=8.5, color=MUTED, style="italic",
    )  # fmt: skip
    ax.set_title("What a forecasting model for North Central has to beat")
    return fig


def growth_by_zone(tables: Tables) -> Figure:
    """The mean load of every zone against its mean in the first year."""
    full = tables.by_year.iloc[:-1].set_index("year")  # the last year is not over
    index = full[list(config.ZONES)] / full[list(config.ZONES)].iloc[0] * 100
    fig = Figure(figsize=(7.2, 3.3))
    ax = fig.subplots()
    ax.grid(axis="y")
    for zone in config.ZONES:
        colour, width = {"far_west": ("#0e3d7e", 2.6), TARGET: (BLUE, 2.6)}.get(zone, (AXIS, 1.5))
        ax.plot(index.index, index[zone], color=colour, lw=width, zorder=3 if width > 2 else 2)
    last = index.iloc[-1]
    others = last.drop(["far_west", "north", TARGET])
    for text, y, bold in (
        (f"Far West: {last['far_west'] / 100:.1f} times", last["far_west"], True),
        (f"North: {last['north'] / 100:.1f} times", last["north"], False),
        (f"five others: {others.min() / 100:.1f} to {others.max() / 100:.1f}", 148, False),
        (f"North Central: {last[TARGET] / 100:.1f} times", 113, True),
    ):
        ax.annotate(
            text, (index.index[-1], y), xytext=(8, 0), textcoords="offset points", va="center",
            size=9, weight="bold" if bold else "normal", color=INK if bold else MUTED,
            annotation_clip=False,
        )  # fmt: skip
    ax.set_xlim(index.index[0], index.index[-1] + 3.6)
    ax.set_xticks(range(index.index[0], index.index[-1] + 1, 2))
    ax.set_ylim(0)
    ax.set_title(f"Mean load of each zone, {index.index[0]} = 100")
    return fig


FIGURES: dict[str, Callable[[Tables], Figure]] = {
    "zone-map": zone_map,
    "load-since-2012": load_since_2012,
    "load-vs-temperature": load_vs_temperature,
    "february-2021": february_2021,
    "day-ahead-test": day_ahead_test,
    "sample-week": sample_week,
    "error-by-month": error_by_month,
    "yardsticks": yardsticks,
    "zones-ranked": zones_ranked,
    "zones-by-month": zones_by_month,
    "swing-and-error": swing_and_error,
    "two-series-gap": two_series_gap,
    "growth-by-zone": growth_by_zone,
}

# Whose data each graph shows; the drawing of the test shows none.
_ERCOT, _EIA = "ERCOT", "U.S. Energy Information Administration"
_WEATHER = "Open-Meteo.com (CC BY 4.0)"
DATA_FROM: dict[str, str] = {
    "zone-map": f"{_ERCOT}, U.S. Census Bureau",
    "load-since-2012": _ERCOT,
    "load-vs-temperature": f"{_ERCOT}, {_WEATHER}",
    "february-2021": f"{_ERCOT}, {_WEATHER}",
    "day-ahead-test": "",
    "sample-week": _ERCOT,
    "error-by-month": _ERCOT,
    "yardsticks": f"{_ERCOT}, {_EIA}",
    "zones-ranked": _ERCOT,
    "zones-by-month": _ERCOT,
    "swing-and-error": _ERCOT,
    "two-series-gap": f"{_ERCOT}, {_EIA}",
    "growth-by-zone": _ERCOT,
}


# --- small helpers -----------------------------------------------------------


_DAY = FuncFormatter(lambda x, _: f"{mdates.num2date(x).day} {mdates.num2date(x):%b}")


def _wall(stamps: Iterable[pd.Timestamp]) -> pd.DatetimeIndex:
    """Local times with the zone dropped: matplotlib would label them in UTC."""
    return pd.DatetimeIndex(stamps).tz_localize(None)


def _span(first: pd.Timestamp, last: pd.Timestamp) -> str:
    """Two days of one month as "20 to 26 July 2026", or of two months with both named."""
    start = f"{first.day}" if first.month == last.month else f"{first.day} {first:%B}"
    return f"{start} to {last.day} {last:%B %Y}"


def _runs(wall: pd.DatetimeIndex, on: np.ndarray) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """The stretches of hours for which `on` holds, as start and end."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], on.astype(int), [0]))))
    hour = pd.Timedelta(hours=1)
    return [(wall[a], wall[b - 1] + hour) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def _zone_ticks(ax: Axes, zones: Iterable[str]) -> None:
    """The names of the zones down the left side, the project's own zone in bold."""
    zones = list(zones)
    ax.set_yticks(range(len(zones)), [ZONE_NAMES[zone] for zone in zones])
    ax.tick_params(axis="y", length=0)
    for label, zone in zip(ax.get_yticklabels(), zones, strict=True):
        label.set_color(INK)
        label.set_weight("bold" if zone == TARGET else "normal")
    ax.spines["left"].set_visible(False)
