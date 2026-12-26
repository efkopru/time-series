# Copyright (c) 2026 Esad Kopru
# SPDX-License-Identifier: MIT
"""The scores of every weather zone, and the report and the results map made from them.

Three kinds of tests:

- the arithmetic, on made-up series and shapes small enough to work out by hand (results.py,
  zone_shapes.py and report.py);
- the files in docs/, which come with the project: the table of scores, the figures that the
  reports, the results map, the README and DETAILS.md quote from it, and the PDFs must all say
  the same. These need no data, so they fail in any copy where a text was left behind;
- the scores worked out again from data/processed and data/raw/eia. These three take the
  fixture `load` or `dataset` and are skipped without the files.

How the files are made: `uv run dfwload report`. After a refresh of the data that moves the
scored year, run it, and then this file: the failures name each sentence that needs a new
figure. How to run: `uv run pytest tests/test_report.py`.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import re
import zlib
from datetime import date

import numpy as np
import pandas as pd
import pytest

from dfwload import charts, cli, config, eia, report, results, zone_shapes
from dfwload.metrics import score
from dfwload.results import WHOLE_YEAR, ResultsError, percent, whole

ALL_KEYS = [*config.ZONES, config.TOTAL]
UNCHECKED = "`uv run dfwload build` and `uv run dfwload download --only eia` make what this reads"


# --- the scores, by hand -----------------------------------------------------


def made_up_load(first: str, last: str) -> pd.DataFrame:
    """An hourly table like load_hourly.parquet. Every zone stands still but two.

    The coast rises by 10 MW at each local midnight and stays there all day; the south has
    100 MW, and 300 in the hour that starts at 17:00 on 5 January.
    """
    days = pd.date_range(first, last, freq="D", tz=config.LOCAL_TZ)
    local = pd.date_range(days[0], days[-1] + pd.Timedelta(days=1), freq="h", inclusive="left")
    table = pd.DataFrame({"ts_utc": local.tz_convert("UTC"), "ts_local": local})
    for zone in config.ZONES:
        table[zone] = 1000.0
    number = (local.tz_localize(None).normalize() - pd.Timestamp(first)).days
    table["coast"] = 1000.0 + 10 * number
    table["south"] = 100.0
    table.loc[local == pd.Timestamp("2026-01-05 17:00", tz=config.LOCAL_TZ), "south"] = 300.0
    table[config.TOTAL] = table[list(config.ZONES)].sum(axis=1)
    return table.assign(quality="ok")


def as_operational(load: pd.DataFrame) -> pd.DataFrame:
    return load.set_index("ts_utc")[list(config.ZONES)].rename_axis("ts_utc")


@pytest.fixture(scope="module")
def two_months() -> pd.DataFrame:
    """Scores of January and February 2026 on the made-up load; no clock changes in them."""
    load = made_up_load("2025-12-01", "2026-02-28")
    other = as_operational(load)
    other["coast"] *= 1.05  # 5 percent above the archive, every hour
    other.loc[other.index[-24:], "east"] = np.nan  # no value on the last day,
    other.loc[other.index[-48:-24], "east"] = 0  # and 0, which does not count either, before it
    scores = results.zone_scores(load, other, date(2026, 1, 1), date(2026, 2, 28))
    return scores.set_index(["zone", "period"])


def test_repeat_yesterday_copies_one_day_back_until_14_00_and_two_after(two_months):
    """14 hours that are 10 MW short and 10 that are 20 short: 340 / 24 MW a day."""
    row = two_months.loc["coast", WHOLE_YEAR]
    assert row["mae_yesterday_mw"] == pytest.approx(340 / 24)
    assert row["mae_last_week_mw"] == pytest.approx(70)
    assert row["hours"] == (31 + 28) * 24


def test_the_error_is_a_percentage_of_the_actual_load(two_months):
    """The one hour of 300 MW is missed by 200, and copied once by each forecast later on."""
    january = two_months.loc["south", "2026-01"]
    # 17:00 lies after 14:00, so "yesterday" copies it two days later; "last week" after seven.
    assert january["mape_yesterday_pct"] == pytest.approx((200 / 300 + 200 / 100) * 100 / 744)
    assert january["mape_last_week_pct"] == pytest.approx((200 / 300 + 200 / 100) * 100 / 744)
    assert two_months.loc["south", "2026-02"]["mape_yesterday_pct"] == 0


def test_a_zone_that_stands_still_is_forecast_exactly(two_months):
    still = two_months.loc["north_central"]
    assert (still[["mape_yesterday_pct", "mape_last_week_pct"]] == 0).all(axis=None)


def test_the_mean_and_the_highest_hour_are_those_of_the_period(two_months):
    january = two_months.loc["coast", "2026-01"]
    # 1 January is day 31 of the series, 31 January day 61.
    assert january["mean_mw"] == pytest.approx(1000 + 10 * (31 + 61) / 2)
    assert january["peak_mw"] == 1610
    assert january["peak_local"] == "2026-01-31 00:00"
    assert two_months.loc["south", WHOLE_YEAR]["peak_local"] == "2026-01-05 17:00"


def test_the_gap_counts_the_hours_in_which_both_series_have_a_value(two_months):
    assert two_months.loc["coast", WHOLE_YEAR]["gap_pct"] == pytest.approx(5)
    assert two_months.loc["east", WHOLE_YEAR]["gap_hours"] == (31 + 28 - 2) * 24
    assert two_months.loc["east", WHOLE_YEAR]["gap_pct"] == 0
    # The total is compared only where all eight zones have a value.
    assert two_months.loc[config.TOTAL, WHOLE_YEAR]["gap_hours"] == (31 + 28 - 1) * 24


def test_every_zone_has_the_whole_year_and_then_its_months(two_months):
    zones = list(dict.fromkeys(two_months.index.get_level_values("zone")))
    assert zones == ALL_KEYS
    assert list(two_months.loc["west"].index) == [WHOLE_YEAR, "2026-01", "2026-02"]


@pytest.mark.parametrize(
    ("last_hour", "first", "last"),
    [
        ("2026-10-31 23:00", date(2025, 11, 1), date(2026, 10, 31)),
        ("2026-10-31 22:00", date(2025, 10, 1), date(2026, 9, 30)),
        ("2027-01-15 08:00", date(2026, 1, 1), date(2026, 12, 31)),
    ],
)
def test_the_scored_year_is_the_latest_twelve_complete_months(last_hour, first, last):
    stamps = pd.DatetimeIndex([pd.Timestamp(last_hour, tz=config.LOCAL_TZ)])
    assert results.scored_year(pd.DataFrame({"ts_local": stamps})) == (first, last)


def test_the_mean_of_a_year_says_how_many_hours_it_covers():
    means = results.yearly_means(made_up_load("2025-12-01", "2026-02-28"))
    assert list(means["year"]) == [2025, 2026]
    assert list(means["hours"]) == [31 * 24, 59 * 24]
    assert means.loc[0, "coast"] == pytest.approx(1150)


def test_figures_round_an_exact_half_up_as_the_page_does():
    """Python's own formatting would give 4.2 and 9,182: it rounds a half to the even digit."""
    assert [percent(v) for v in (4.25, 8.033, 12.0, 0.04)] == ["4.3", "8.0", "12.0", "0.0"]
    assert [whole(v) for v in (9182.5, 1901.49, 58127.0)] == ["9,183", "1,901", "58,127"]


def test_the_published_table_is_rounded_and_counts_in_whole_hours(two_months):
    table = results.published(two_months.reset_index())
    assert list(table.columns) == list(results.SCORE_COLUMNS)
    assert table["hours"].dtype == "int64"
    assert table.loc[0, "mae_yesterday_mw"] == 14.2


# --- EIA's files for all zones -----------------------------------------------


def eia_file(folder, year, half, rows, *, packed=True):
    """A half-year file of EIA's with the columns that are read, and one that is not."""
    head = "Balancing Authority,Data Date,Sub-Region,Demand (MW),UTC Time at End of Hour\n"
    text = head + "".join(f"{ba},x,{zone},{mw},{end}\n" for ba, zone, mw, end in rows)
    place = folder / f"{year}_{half}"
    place.mkdir(parents=True)
    name = eia.file_name(year, half)
    if packed:
        (place / f"{name}.gz").write_bytes(gzip.compress(text.encode()))
    else:
        (place / name).write_bytes(text.encode())


def every_zone(end, mw="100"):
    return [("ERCO", zone.eia, mw, end) for zone in results.ZONES]


def test_an_hour_of_eia_is_named_by_its_start(tmp_path):
    rows = [
        *every_zone("11/01/2025 12:00:00 AM"),
        *every_zone("11/01/2025 1:00:00 AM", '"1,234"'),
        *every_zone("11/01/2025 12:00:00 PM", ""),
        ("PJM", "COAS", "9", "11/01/2025 1:00:00 AM"),
        ("ERCO", "ELSE", "9", "11/01/2025 1:00:00 AM"),
    ]
    eia_file(tmp_path, 2025, "Jul_Dec", rows)
    table = results.read_operational_by_zone(date(2025, 11, 1), date(2025, 12, 31), tmp_path)
    assert [f"{hour:%Y-%m-%d %H}" for hour in table.index] == [
        "2025-10-31 23",
        "2025-11-01 00",
        "2025-11-01 11",
    ]
    assert list(table.columns) == list(config.ZONES)
    assert list(table["west"].iloc[:2]) == [100, 1234]
    assert table["west"].isna().tolist() == [False, False, True]


def test_only_the_half_years_of_the_period_are_read(tmp_path):
    eia_file(tmp_path, 2025, "Jul_Dec", every_zone("11/01/2025 6:00:00 AM"))
    eia_file(tmp_path, 2026, "Jan_Jun", every_zone("2/01/2026 6:00:00 AM"), packed=False)
    with pytest.raises(ResultsError, match="a time is not written the way EIA writes it"):
        results.read_operational_by_zone(date(2025, 11, 1), date(2026, 3, 31), tmp_path)
    table = results.read_operational_by_zone(date(2025, 11, 1), date(2025, 12, 31), tmp_path)
    assert len(table) == 1


def test_a_missing_half_year_and_an_hour_given_twice_are_refused(tmp_path):
    eia_file(tmp_path, 2025, "Jul_Dec", every_zone("11/01/2025 6:00:00 AM") * 2)
    with pytest.raises(ResultsError, match="the same hour twice"):
        results.read_operational_by_zone(date(2025, 11, 1), date(2025, 12, 31), tmp_path)
    with pytest.raises(ResultsError, match="no EIA file for 2026 Jan_Jun .* download --only eia"):
        results.read_operational_by_zone(date(2025, 11, 1), date(2026, 3, 31), tmp_path)


# --- the shapes of the zones -------------------------------------------------


def square(x, y):
    """A unit square, clockwise as zone_shapes keeps its rings (y counts north)."""
    return [(x, y), (x, y + 1), (x + 1, y + 1), (x + 1, y)]


def area(ring):
    pairs = zip(ring, [*ring[1:], ring[0]], strict=True)
    return abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in pairs)) / 2


def test_neighbours_become_one_shape_without_the_border_between_them():
    [joined] = zone_shapes.dissolve([square(0, 0), square(1, 0)])
    assert area(joined) == 2
    assert len(joined) == 6


def test_shapes_that_meet_in_a_corner_or_not_at_all_keep_their_area():
    joined = zone_shapes.dissolve([square(0, 0), square(1, 1), square(5, 5)])
    assert sum(area(ring) for ring in joined) == 3


def test_a_border_between_neighbours_is_drawn_once():
    assert zone_shapes.shared_borders([square(0, 0), square(1, 0)]) == [[(1, 0), (1, 1)]]
    assert zone_shapes.shared_borders([square(0, 0), square(5, 5)]) == []


def test_the_projection_keeps_areas():
    """A cell of 0.01 degree covers cos(latitude) as much land as at the equator, here and there."""

    def cell(lon, lat):
        corners = [(lon, lat), (lon, lat + 0.01), (lon + 0.01, lat + 0.01), (lon + 0.01, lat)]
        return area([zone_shapes.albers(*corner) for corner in corners])

    shrink = np.cos(np.radians(36.005)) / np.cos(np.radians(26.005))
    assert cell(-94, 36) / cell(-106, 26) == pytest.approx(shrink, rel=1e-5)
    assert zone_shapes.albers(-100, 18) == pytest.approx((0, 0), abs=1e-9)


def test_the_zones_cover_texas_once():
    """The outlines in docs/index.html, joined: nothing lost and nothing counted twice."""
    shapes = zone_shapes.read_shapes()
    parts = [ring for rings in shapes.zones.values() for ring in rings] + shapes.unlisted
    assert sum(map(area, parts)) == pytest.approx(sum(map(area, shapes.texas)))
    assert sum(map(area, shapes.texas)) == pytest.approx(688_600, abs=500)  # km2
    assert shapes.counts["north_central"] == 35
    assert sum(shapes.counts.values()) == 254 - 34  # 34 counties are not in ERCOT's table
    assert area(shapes.four[0]) == pytest.approx(9_430, abs=60)  # the four counties, one shape
    for key, (x, y) in shapes.labels.items():
        xs, ys = zip(*(point for ring in shapes.zones[key] for point in ring), strict=True)
        assert min(xs) < x < max(xs) and min(ys) < y < max(ys), key


def test_a_page_without_map_data_is_refused(tmp_path):
    (tmp_path / "index.html").write_text("<p>no data</p>", encoding="utf-8")
    with pytest.raises(ResultsError, match="no map data"):
        zone_shapes.read_shapes(tmp_path / "index.html")


# --- making the files --------------------------------------------------------


def test_the_hourly_load_is_packed_as_steps():
    packed = report.pack(pd.Series([50_000.4, 50_010.6, 49_000.0], name="coast"))
    steps = np.frombuffer(base64.b64decode(packed["steps"]), dtype="<i2")
    assert packed["first"] == 50_000
    assert steps.tolist() == [11, -1011]
    with pytest.raises(ResultsError, match="coast: the load moves too far"):
        report.pack(pd.Series([0.0, 40_000.0], name="coast"))


def test_a_path_is_written_in_whole_quarter_kilometres():
    ring = [(0.0, 0.0), (0.0, 1.0), (0.01, 1.0), (1.0, 1.0)]
    assert report.svg_path([ring]) == "M0 0l0 4 4 0z"
    assert report.svg_path([ring[::-1]], closed=False) == "M4 4l-4 0 0-4"
    assert report.svg_path([[(0.0, 0.0), (0.01, 0.0), (0.0, 0.01)]]) == ""  # too small to draw


def test_the_table_goes_between_its_comments_and_nothing_else_changes():
    text = f"before\n{report.TABLE_START}\nold\n{report.TABLE_END}\nafter\n"
    made = report._with_table(text, "| new |", "a.md")
    assert made == f"before\n{report.TABLE_START}\n\n| new |\n\n{report.TABLE_END}\nafter\n"
    assert report._with_table(made, "| new |", "a.md") == made
    with pytest.raises(ResultsError, match="a.md has lost the comments"):
        report._with_table("no comments", "| new |", "a.md")


def test_the_page_gets_its_data_and_nothing_else_changes():
    page = '<p>1</p><script type="application/json" id="data">{"old":1}</script><p>2</p>'
    made = report.with_page_data(page, {"new": r"a\1b"})
    assert made == page.replace('{"old":1}', '{"new":"a\\\\1b"}')
    with pytest.raises(ResultsError, match="no data block"):
        report.with_page_data("<p></p>", {})


def test_the_printed_page_stands_on_its_own():
    text = (
        "# A title\n\nBy 8.0\npercent, see [the scores](zone-scores.csv) and [top](#A-title).\n\n"
        "![a map](figures/zone-map.png)\n\n*Figure 1. A [link](https://example.org/).*\n"
    )
    page = report.pdf_page("final-report", text, {"zone-map": b"<svg/>"})
    assert "<title>A title</title>" in page and '<body class="final-report">' in page
    assert "8.0&nbsp;percent" in page
    assert f'href="{report.REPORTS_URL}zone-scores.csv"' in page
    assert 'href="#A-title"' in page and 'href="https://example.org/"' in page
    svg = base64.b64encode(b"<svg/>").decode()
    assert f'<figure><img class="zone-map" src="data:image/svg+xml;base64,{svg}"' in page
    assert "<figcaption>Figure 1. A <a" in page
    assert "anchor-link" not in page and "file:" not in page


def test_a_doubled_bookmark_is_written_once_without_moving_a_byte():
    pdf = b"x /Title (2. The data2. The data) y /Title (In short) z /Title () /Title(aa)"
    made = report.with_single_bookmarks(pdf)
    assert made == b"x /Title (2. The data           ) y /Title (In short) z /Title () /Title(a )"
    assert len(made) == len(pdf)


@pytest.fixture
def reports_folder(tmp_path, monkeypatch):
    """docs/reports in an empty project: two reports of one line and one picture."""
    folder = tmp_path / "docs" / "reports"
    (folder / "figures").mkdir(parents=True)
    (folder / "figures" / "a.png").write_bytes(b"picture")
    for name in report.REPORTS:
        text = f"# {name}\n\n![a](figures/a.png)\n"
        (folder / f"{name}.md").write_text(text, encoding="utf-8", newline="\n")
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(config, "REPORTS_DIR", folder)
    monkeypatch.setattr(report, "MADE_JSON", folder / "made.json")
    return folder


def test_a_pdf_is_printed_again_only_when_what_it_shows_has_changed(reports_folder, monkeypatch):
    printed = []

    def fake(browser, page, name):
        printed.append(name)
        return b"%PDF-" + name.encode()

    monkeypatch.setattr(report, "_printed", fake)
    drawings = {"a": b"<svg/>"}
    report._print_pdfs(None, drawings)
    assert printed == ["final-report", "summary-report"]
    report._print_pdfs(None, drawings)
    assert len(printed) == 2  # nothing has changed

    summary = reports_folder / "summary-report.md"
    summary.write_text(summary.read_text(encoding="utf-8") + "\nmore\n", encoding="utf-8")
    report._print_pdfs(None, drawings)
    assert printed[2:] == ["summary-report"]

    (reports_folder / "figures" / "a.png").write_bytes(b"another picture")
    report._print_pdfs(None, drawings)
    assert printed[3:] == ["final-report", "summary-report"]

    (reports_folder / "final-report.pdf").write_bytes(b"put there by hand")
    report._print_pdfs(None, drawings)
    assert printed[5:] == ["final-report"]


def test_a_file_that_would_not_change_is_left_alone(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    path = tmp_path / "a.csv"
    report._write(path, "x\n")
    before = path.stat().st_mtime_ns
    report._write(path, "x\n")
    assert path.stat().st_mtime_ns == before
    assert capsys.readouterr().out == "written    a.csv\nunchanged  a.csv\n"


def test_the_browser_can_be_named(tmp_path, monkeypatch):
    browser = tmp_path / "browser.exe"
    browser.write_bytes(b"")
    monkeypatch.setenv("DFWLOAD_BROWSER", str(browser))
    assert report._browser() == browser
    monkeypatch.setenv("DFWLOAD_BROWSER", str(tmp_path / "none.exe"))
    with pytest.raises(ResultsError, match="DFWLOAD_BROWSER.*--no-pdf"):
        report._browser()


def test_without_the_processed_tables_the_report_says_what_to_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "LOAD_PARQUET", tmp_path / "load_hourly.parquet")
    assert cli.main(["report", "--no-pdf"]) == 1
    assert "run `uv run dfwload build` first" in capsys.readouterr().err


@pytest.mark.parametrize(("argv", "pdf"), [(["report"], True), (["report", "--no-pdf"], False)])
def test_the_command_makes_the_report(argv, pdf, monkeypatch):
    calls = []
    monkeypatch.setattr(report, "make_report", lambda **options: calls.append(options))
    assert cli.main(argv) == 0
    assert calls == [{"pdf": pdf}]


def test_an_interrupted_report_says_what_to_do(monkeypatch, capsys):
    def interrupted(**options):
        raise KeyboardInterrupt

    monkeypatch.setattr(report, "make_report", interrupted)
    assert cli.main(["report"]) == 130
    said = capsys.readouterr().err.strip()
    assert said == cli._INTERRUPTED["report"]
    details = (config.PROJECT_ROOT / "DETAILS.md").read_text(encoding="utf-8")
    assert said in " ".join(details.split())  # DETAILS.md quotes it word for word


# --- the published files agree with each other -------------------------------


@pytest.fixture(scope="module")
def scores() -> pd.DataFrame:
    return pd.read_csv(report.SCORES_CSV)


@pytest.fixture(scope="module")
def year(scores) -> pd.DataFrame:
    return scores[scores["period"] == WHOLE_YEAR].set_index("zone")


@pytest.fixture(scope="module")
def by_year() -> pd.DataFrame:
    return pd.read_csv(report.BY_YEAR_CSV).set_index("year")


@pytest.fixture(scope="module")
def page() -> dict:
    text = config.RESULTS_MAP_HTML.read_text(encoding="utf-8")
    return json.loads(report.PAGE_DATA.search(text)[0])


def words(path) -> str:
    """A text on one line, so that a sentence is found wherever it is wrapped."""
    return " ".join(path.read_text(encoding="utf-8").split())


def test_the_table_of_scores_is_complete(scores):
    assert list(scores.columns) == list(results.SCORE_COLUMNS)
    periods = list(scores["period"].unique())
    assert periods[0] == WHOLE_YEAR and len(periods) == 13 and periods[1:] == sorted(periods[1:])
    pairs = [(zone, period) for zone in ALL_KEYS for period in periods]
    assert list(zip(scores["zone"], scores["period"], strict=True)) == pairs
    assert not scores.isna().any(axis=None)


def test_the_map_shows_the_scores(page, scores, by_year):
    columns = {
        "yesterday": "mape_yesterday_pct",
        "last_week": "mape_last_week_pct",
        "mean": "mean_mw",
        "gap": "gap_pct",
        "mae_yesterday": "mae_yesterday_mw",
        "mae_last_week": "mae_last_week_mw",
        "peak": "peak_mw",
        "peak_at": "peak_local",
    }
    for zone in (*page["zones"], page["all"]):
        rows = scores[scores["zone"] == zone["key"]]
        assert page["periods"] == rows["period"].tolist()
        for name, column in columns.items():
            assert zone[name] == rows[column].tolist(), (zone["key"], name)
        assert zone["by_year"] == by_year[zone["key"]].tolist()
        assert zone["name"] == results.ZONE_NAMES[zone["key"]]
    assert [zone["key"] for zone in page["zones"]] == list(config.ZONES)
    assert page["years"] == by_year.index.tolist()


def test_the_map_holds_every_hour_it_needs(page):
    """The scored year and the week before it, with the two days on which the clocks change."""
    days = pd.date_range(page["load_from"], page["last"], freq="D")
    hours = sum(page["odd_days"].get(f"{day:%Y-%m-%d}", 24) for day in days)
    assert (pd.Timestamp(page["first"]) - days[0]).days == report.LEAD_IN_DAYS
    assert sorted(page["odd_days"].values()) == [23, 25]
    for zone in (*page["zones"], page["all"]):
        assert len(base64.b64decode(zone["load"]["steps"])) == 2 * (hours - 1)


def test_the_map_and_the_graphs_shade_an_error_alike():
    text = config.RESULTS_MAP_HTML.read_text(encoding="utf-8")
    breaks = re.search(r"var ERROR_BREAKS = \[([\d, ]+)\]", text)
    assert tuple(map(int, breaks[1].split(","))) == charts.ERROR_BREAKS
    ramp = re.search("; ".join(rf"--s{i}: (#\w{{6}})" for i in range(1, 7)), text)
    assert ramp.groups() == charts.RAMP  # the first theme in the page is the light one
    assert [charts.error_class(v) for v in (3.99, 4, 9.99, 10, 14, 99)] == [0, 1, 3, 4, 5, 5]


@pytest.mark.parametrize("name", report.REPORTS)
def test_the_table_in_a_report_is_that_of_the_scores(name, scores):
    text = (config.REPORTS_DIR / f"{name}.md").read_text(encoding="utf-8")
    assert report._with_table(text, report.zone_table(scores), name) == text


def test_what_the_reports_say_about_the_zones_holds(scores, year):
    """The sentences without a figure of their own, checked as statements."""
    zones = year.loc[list(config.ZONES)]
    yesterday, last_week = zones["mape_yesterday_pct"], zones["mape_last_week_pct"]
    hardest = {"north_central", "east"}
    assert set(yesterday.nlargest(2).index) == set(last_week.nlargest(2).index) == hardest
    assert zones["gap_pct"].idxmin() == "north_central"
    unsure = zones.index[(zones["gap_pct"] > yesterday) & (zones["gap_pct"] > last_week)]
    assert set(unsure) == {"north", "west"}
    assert set(zones.index[zones["gap_pct"] > yesterday]) == {"north", "west"}

    months = scores[(scores["period"] != WHOLE_YEAR) & (scores["zone"] != config.TOTAL)]
    grid = months.pivot(index="period", columns="zone", values="mape_yesterday_pct")
    assert set(grid.idxmin(axis=1)) == {"far_west"}  # the easiest zone in every month
    own = grid["north_central"]
    assert list(own.index[own < 5]) == ["2026-07", "2026-08", "2026-09"]
    assert list(own.index[own > 10]) == ["2025-12", "2026-01", "2026-04"]


def test_the_figures_in_the_texts_are_those_of_the_scores(scores, year, by_year):
    """Every figure that the texts quote from the scores, in the sentence that quotes it."""
    own, easy, hard = year.loc["north_central"], year.loc["far_west"], year.loc["east"]
    day, week, gap = "mape_yesterday_pct", "mape_last_week_pct", "gap_pct"
    first, full, part = by_year.index[0], by_year.index[-2], by_year.index[-1]
    swing = year["peak_mw"] / year["mean_mw"]
    worst = scores[(scores["zone"] == "north_central") & (scores["period"] != WHOLE_YEAR)]
    worst = worst.loc[worst[week].idxmax()]
    grown = (by_year.loc[full] / by_year.loc[first] - 1)[list(config.ZONES)] * 100
    assert worst["period"] == "2026-10" and grown.idxmin() == "north_central"
    expected = {
        "docs/reports/final-report.md": (
            f"The yardstick is {percent(own[day])} percent.",
            f"misses North Central's load by {percent(own[day])} percent on average.",
            f"Repeating last week's load misses by {percent(own[week])} percent.",
            f"by only {percent(easy[day])} percent in Far West, and by {percent(hard[day])} "
            "percent in East.",
            f"They differ by {percent(own[gap])} percent in North Central, but by "
            f"{percent(year.loc['west', gap])} percent in West and "
            f"{percent(year.loc['north', gap])} percent in North.",
            f'"repeat yesterday" misses by {percent(own[day])} percent, or '
            f'{whole(own["mae_yesterday_mw"])} MW on average, and "repeat last week" by '
            f"{percent(own[week])} percent, or {whole(own['mae_last_week_mw'])} MW.",
            f"at its worst in October 2026, at {percent(worst[week])} percent.",
            f"was {swing['far_west']:.1f} times its mean load, against "
            f"{swing['north_central']:.1f} times in North Central.",
            f"differ by only {percent(year.loc[config.TOTAL, gap])} percent on average",
            f"has the smallest gap, {percent(own[gap])} percent.",
            f"A useful model has to do better than {percent(own[day])} percent.",
            f"rose from {whole(by_year.loc[first, 'north_central'])} MW in {first} to "
            f"{whole(by_year.loc[full, 'north_central'])} MW in {full}.",
            f"October {part} averaged {whole(by_year.loc[part, 'north_central'])} MW",
            f"grew from {whole(by_year.loc[first, 'far_west'])} MW in {first} to "
            f"{whole(by_year.loc[full, 'far_west'])} MW in {full}, five times as much.",
            f"grew by {grown['north_central']:.0f} percent, the least of the eight.",
        ),
        "docs/reports/summary-report.md": (
            f"misses North Central's load by **{percent(own[day])} percent**, and repeating last "
            f"week misses by {percent(own[week])} percent.",
            f"by {percent(easy[day])} percent (Far West) to {percent(hard[day])} percent (East).",
            f"They differ least in North Central, by {percent(own[gap])} percent.",
        ),
        "docs/results.html": (
            f'<b id="d-easy">{percent(easy[day])}%</b> in Far West',
            f'<b id="d-own">{percent(own[day])}%</b> in North Central',
            f"differ by only {percent(year.loc[config.TOTAL, gap])}% on average",
            f"from {percent(easy[day])} percent in Far West to {percent(hard[day])} percent in "
            "East.",
        ),
        "README.md": (
            f"{percent(easy[day])} % in Far West to {percent(hard[day])} % in East",
            f"`SeasonalNaive(24)` {whole(own['mae_yesterday_mw'])} MW MAE and {own[day]:.2f} %",
            f"`SeasonalNaive(168)` {whole(own['mae_last_week_mw'])} MW and {own[week]:.2f} %",
        ),
    }
    assert round(by_year.loc[full, "far_west"] / by_year.loc[first, "far_west"], 1) == 5.0
    missing = [
        f"{name}: {sentence}"
        for name, sentences in expected.items()
        for sentence in sentences
        if sentence not in words(config.PROJECT_ROOT / name)
    ]
    assert not missing, "\n".join(missing)


def test_every_picture_and_every_link_beside_a_report_is_there():
    used = set()
    for name in report.REPORTS:
        text = (config.REPORTS_DIR / f"{name}.md").read_text(encoding="utf-8")
        used |= set(report._pictures(text))
        for target in re.findall(r"\]\(([^)#]+)\)", text):
            if not target.startswith("https://"):
                assert (config.REPORTS_DIR / target).is_file(), f"{name}: {target}"
    drawn = {f"figures/{name}.png" for name in charts.FIGURES}
    assert used == drawn == {f"figures/{p.name}" for p in report.FIGURES_DIR.iterdir()}


@pytest.mark.parametrize("name", report.REPORTS)
def test_a_pdf_is_the_print_of_the_report_as_it_stands(name):
    """If this fails, the text or a graph has changed since: run `uv run dfwload report`."""
    pdf = (config.REPORTS_DIR / f"{name}.pdf").read_bytes()
    made = json.loads(report.MADE_JSON.read_text(encoding="utf-8"))[name]
    assert pdf.startswith(b"%PDF-")
    assert made["pdf"] == hashlib.sha256(pdf).hexdigest()
    assert made["made_from"] == report.made_from(name)
    assert report.with_single_bookmarks(pdf) == pdf


@pytest.mark.parametrize("name", report.REPORTS)
def test_a_pdf_names_no_place_on_a_computer(name):
    """Its links are web addresses, and nothing in it tells where it was printed."""
    pdf = (config.REPORTS_DIR / f"{name}.pdf").read_bytes()
    parts = [pdf]
    for stream in re.findall(rb"stream\r?\n(.*?)\r?\nendstream", pdf, re.DOTALL):
        try:
            parts.append(zlib.decompress(stream))
        except zlib.error:
            continue  # not compressed, so already searched as it stands
    everything = b"\n".join(parts).lower()
    assert len(parts) > 10
    for trace in (b"file:", b"\\users\\", b"/users/", b"appdata", b"/home/"):
        assert trace not in everything
    assert b"https://efkopru.github.io/time-series/" in everything


def test_the_texts_and_the_page_are_plain_ascii_with_lf():
    for path in (*config.REPORTS_DIR.glob("*.md"), config.RESULTS_MAP_HTML):
        content = path.read_bytes()
        assert content.isascii() and b"\r" not in content, path.name


# --- the published scores against the data -----------------------------------


@pytest.fixture(scope="module")
def load() -> pd.DataFrame:
    if not config.LOAD_PARQUET.is_file() or not config.RAW_EIA_DIR.is_dir():
        pytest.skip(UNCHECKED)
    return pd.read_parquet(config.LOAD_PARQUET)


@pytest.fixture(scope="module")
def dataset(load) -> pd.DataFrame:
    if not config.DATASET_PARQUET.is_file():
        pytest.skip(UNCHECKED)
    return pd.read_parquet(config.DATASET_PARQUET)


def test_the_published_scores_are_those_of_the_data(load, scores, by_year, page):
    """Everything from the tables in data/ again; about ten seconds."""
    first, last = results.scored_year(load)
    assert (page["first"], page["last"]) == (f"{first}", f"{last}")
    operational = results.read_operational_by_zone(first, last)
    again = results.published(results.zone_scores(load, operational, first, last))
    pd.testing.assert_frame_equal(again, scores, check_dtype=False)
    means = results.yearly_means(load).round(1).set_index("year")
    pd.testing.assert_frame_equal(means, by_year, check_dtype=False)


def test_the_second_series_of_north_central_is_the_one_compare_reads(load):
    first, last = results.scored_year(load)
    mine = results.read_operational_by_zone(first, last)["north_central"].dropna()
    theirs = eia.read_operational().reindex(mine.index)
    assert len(mine) > 8_700
    assert (mine == theirs).all()


def test_what_the_report_says_about_the_quality_codes_holds(dataset, load):
    text = words(config.REPORTS_DIR / "final-report.md")
    counts = dataset["quality"].value_counts()
    assert f"It has {len(dataset):,} hours of load and weather" in text
    for code, hours in counts.items():
        assert f"| `{code}` | {hours:,} |" in text
    first, last = results.scored_year(load)
    folds = report.operating_day_folds(first, last, lead_hours=results.LEAD_HOURS)
    without = []
    for season in results.SEASONS.values():
        run = report.backtest(dataset, report.SeasonalNaive(season_hours=season), folds)
        kept = score(run, exclude_quality=config.QUALITY_FLAGGED).iloc[0]
        without.append(percent(kept["mape_pct"]))
        left_out = len(run) - int(kept["n"])
    assert f"Leaving out the {left_out} hours of that year" in text
    assert f"the figures are then {without[0]} and {without[1]} percent." in text
