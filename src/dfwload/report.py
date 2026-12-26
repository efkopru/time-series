# Copyright (c) 2026 Esad Kopru
# SPDX-License-Identifier: MIT
"""Make the report: the scores of every zone, the graphs, the PDFs and the results map's data.

`uv run dfwload report` calls make_report. It scores the two baselines in all eight weather
zones (results.py), draws the graphs (charts.py) and writes, all of it under docs/, which
GitHub Pages serves:

    reports/zone-scores.csv         the scores, one row per zone and period
    reports/zone-load-by-year.csv   the mean load of every zone in every year
    reports/figures/<name>.png      one file per graph
    reports/final-report.md         only its table of the zones, between two marker comments
    reports/summary-report.md       the same
    reports/final-report.pdf        printed from the Markdown by a browser
    reports/summary-report.pdf      the same
    reports/made.json               what each PDF was made from
    images/results.png              the picture that a shared link to the results map shows
    results.html                    only the JSON of its data block

The words of both reports and the page itself are written by hand. They quote figures, so
after a refresh of the data that moves the scored year they need a look:
tests/test_report.py names every figure in them that no longer matches the scores.

It reads data/processed (made by `uv run dfwload build`), EIA's files in data/raw/eia
(`uv run dfwload download --only eia`) and the county outlines in docs/index.html. It
contacts no site. A file whose content would not change is left alone, and a PDF is only
printed again when its Markdown, a graph in it or the print style has changed: a browser
writes the date into every PDF, so each print is a new file.

Every graph, every page of a PDF and the properties of both kinds of file name the author and
the licence (config.py, "credit"; CREDITS.md has the rules).

The PDFs need a Chromium browser: Microsoft Edge, Google Chrome or Chromium, found in the
usual places or named by the environment variable DFWLOAD_BROWSER. It runs without a
window, in a new, empty profile that is deleted afterwards. `--no-pdf` leaves them out.
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterable, Mapping
from datetime import date, timedelta
from io import BytesIO
from itertools import pairwise
from pathlib import Path
from urllib.parse import urljoin

import numpy as np
import pandas as pd
from matplotlib import rc_context
from nbconvert.filters import markdown2html

from dfwload import charts, config, results, zone_shapes
from dfwload.backtest import backtest, operating_day_folds
from dfwload.baselines import SeasonalNaive
from dfwload.results import WHOLE_YEAR, ZONE_NAMES, ResultsError, percent, whole

REPORTS = ("final-report", "summary-report")
FIGURES_DIR = config.REPORTS_DIR / "figures"
SCORES_CSV = config.REPORTS_DIR / "zone-scores.csv"
BY_YEAR_CSV = config.REPORTS_DIR / "zone-load-by-year.csv"
MADE_JSON = config.REPORTS_DIR / "made.json"
LINK_PICTURE = config.DOCS_DIR / "images" / "results.png"
# Where GitHub Pages serves docs/reports. A PDF is read away from the files beside it, so its
# links to them become full addresses.
REPORTS_URL = "https://efkopru.github.io/time-series/reports/"

TABLE_START = "<!-- the zones, written by `uv run dfwload report` -->"
TABLE_END = "<!-- end of the zones -->"
# The element of docs/results.html that holds its data, as JSON on one line.
PAGE_DATA = re.compile(
    r'(?<=<script type="application/json" id="data">).*?(?=</script>)', re.DOTALL
)
# The page's drawing units: a quarter of a kilometre, so that whole numbers are fine enough.
UNITS_PER_KM = 4
# The hourly load in the page starts a week early: "repeat last week" needs it.
LEAD_IN_DAYS = 7

# Edge signs a new profile in to the Windows user's Microsoft account by itself unless
# msImplicitSignin is off; the other switches keep the browser from asking or fetching anything.
_BROWSER_SWITCHES = (
    "--headless=new",
    "--disable-gpu",
    "--no-first-run",
    "--no-default-browser-check",
    "--disable-extensions",
    "--disable-sync",
    "--disable-background-networking",
    "--disable-component-update",
    "--disable-features=msImplicitSignin",
    "--no-pdf-header-footer",
    "--generate-pdf-document-outline",
)

PRINT_STYLE = """
@page { size: Letter; margin: 17mm 18mm 19mm;
  @bottom-left { content: "(credit). Hourly electricity load around Dallas-Fort Worth";
    font: 8pt "Segoe UI", Arial, sans-serif; color: #666666; }
  @bottom-right { content: counter(page) " / " counter(pages);
    font: 8pt "Segoe UI", Arial, sans-serif; color: #666666; } }
* { box-sizing: border-box; }
html { font: 10pt/1.5 "Segoe UI", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
  color: #191919; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { margin: 0; }
h1 { font-size: 21.5pt; line-height: 1.12; letter-spacing: -0.012em; margin: 0 0 3mm; }
h2 { font-size: 14pt; line-height: 1.25; margin: 8mm 0 2mm; break-after: avoid; }
h3 { font-size: 11pt; margin: 5mm 0 1.5mm; break-after: avoid; }
p { margin: 0 0 2.6mm; orphans: 3; widows: 3; }
p:has(+ table), p:has(+ pre) { break-after: avoid; }  /* a sentence stays with what it introduces */
ul, ol { margin: 0 0 3mm; padding-left: 5mm; }
li { margin-bottom: 1.3mm; orphans: 2; widows: 2; }
figure { margin: 4.5mm 0 5.5mm; break-inside: avoid; }
figure img { display: block; max-width: 100%; height: auto; }
figcaption { margin-top: 1.5mm; font-size: 8.7pt; line-height: 1.42; color: #555555; }
table { border-collapse: collapse; width: 100%; margin: 3.5mm 0 4.5mm; font-size: 9pt;
  line-height: 1.38; break-inside: avoid; font-variant-numeric: tabular-nums; }
th { text-align: left; vertical-align: bottom; font-weight: 600; color: #444444;
  padding: 1.1mm 2mm 1.1mm 0; border-bottom: 0.8pt solid #999999; }
td { vertical-align: top; padding: 1.1mm 2mm 1.1mm 0; border-bottom: 0.4pt solid #dddddd; }
th:last-child, td:last-child { padding-right: 0; }
th + th, td + td { padding-left: 2mm; }
code { font-family: Consolas, "SFMono-Regular", Menlo, monospace; font-size: 0.92em; }
blockquote { margin: 0 0 3mm; padding-left: 4mm; border-left: 2pt solid #c2c2c2;
  break-inside: avoid; }
blockquote p { margin: 0; }
pre { background: #f5f5f3; padding: 2.5mm 3mm; margin: 0 0 3mm; break-inside: avoid; }
a { color: #1757ac; text-decoration: none; overflow-wrap: anywhere; }
img.zone-map { width: 62%; margin: 0 auto; }
/* the summary: the same on two pages */
.summary-report h1 { font-size: 20pt; }
.summary-report p { margin-bottom: 2mm; }
.summary-report li { margin-bottom: 0.9mm; }
.summary-report figure { margin: 3mm 0 3.5mm; }
.summary-report table { margin: 0 0 3mm; }
.summary-report th, .summary-report td { padding-top: 0.75mm; padding-bottom: 0.75mm; }
.summary-report img.zones-by-month { width: 80%; margin: 0 auto; }
.summary-report img.yardsticks { width: 86%; margin: 0 auto; }
""".replace(
    # \a9 is the copyright sign in CSS; the first space after it only ends the code
    "(credit)",
    rf"\a9  {config.COPYRIGHT_YEAR} {config.AUTHOR}, {config.CONTENT_LICENCE}",
)

# The properties of every PNG. Nothing shows them, but they stay with the file.
PICTURE_PROPERTIES = {
    "Software": None,
    "Author": config.AUTHOR,
    "Copyright": f"Copyright (c) {config.COPYRIGHT_YEAR} {config.AUTHOR}. "
    f"{config.CONTENT_LICENCE}, {config.CONTENT_LICENCE_URL}",
    "Source": config.PROJECT_URL,
}


def make_report(*, pdf: bool = True) -> None:
    """Make every file named at the top of this module and print what happened to each."""
    browser = _browser() if pdf else None  # first: better to stop before the work than after it
    load, dataset = _table(config.LOAD_PARQUET), _table(config.DATASET_PARQUET)
    first_day, last_day = results.scored_year(load)
    operational = results.read_operational_by_zone(first_day, last_day)
    scores = results.published(results.zone_scores(load, operational, first_day, last_day))
    by_year = results.yearly_means(load)
    tables = charts.Tables(
        scores=scores,
        by_year=by_year,
        dataset=dataset,
        week=sample_week(load, first_day, last_day),
        shapes=zone_shapes.read_shapes(),
    )

    config.REPORTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)
    _write(SCORES_CSV, scores.to_csv(index=False, lineterminator="\n"))
    _write(BY_YEAR_CSV, by_year.round(1).to_csv(index=False, lineterminator="\n"))
    pictures = _draw(tables)
    for name in REPORTS:
        page = config.REPORTS_DIR / f"{name}.md"
        _write(page, _with_table(page.read_text(encoding="utf-8"), zone_table(scores), page.name))
    data = page_data(load, scores, by_year, tables.shapes, first_day, last_day)
    page = config.RESULTS_MAP_HTML
    _write(page, with_page_data(page.read_text(encoding="utf-8"), data))
    if browser is not None:
        _print_pdfs(browser, pictures)


def sample_week(load: pd.DataFrame, first_day: date, last_day: date) -> pd.DataFrame:
    """The project's own zone, hour by hour, in the last Monday-to-Sunday week of July.

    The week is found by the rule of section 5 of the notebook, so that it moves with the
    scored year. Columns: ts_local, y (the actual load) and one per baseline, all in MW.
    """
    july = first_day.year if first_day.month <= 7 else first_day.year + 1
    monday = max(day for day in (date(july, 7, d) for d in range(1, 26)) if day.weekday() == 0)
    folds = operating_day_folds(monday, monday + timedelta(days=6), lead_hours=results.LEAD_HOURS)
    start = folds[0].test_start - pd.Timedelta(days=21)
    recent = load.loc[load["ts_utc"] >= start].reset_index(drop=True)
    zone = config.TARGET_ZONE
    runs = {
        name: backtest(recent, SeasonalNaive(season_hours=hours, target=zone), folds, target=zone)
        for name, hours in results.SEASONS.items()
    }
    week = runs["yesterday"][["ts_local", "y"]]
    return week.assign(**{name: run["yhat"] for name, run in runs.items()})


# --- the table in the reports ------------------------------------------------


def zone_table(scores: pd.DataFrame) -> str:
    """The whole year's scores of the eight zones as a Markdown table, the largest miss first."""
    year = scores[scores["period"] == WHOLE_YEAR].set_index("zone")
    zones = year.loc[list(config.ZONES)].sort_values("mape_yesterday_pct", ascending=False)
    rows = [
        "| zone | repeat yesterday | repeat last week | gap between the two series "
        "| mean load, MW | highest hour, MW |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key in (*zones.index, config.TOTAL):
        row = year.loc[key]
        name = f"**{ZONE_NAMES[key]}**" if key == config.TARGET_ZONE else ZONE_NAMES[key]
        cells = (
            name,
            f"{percent(row['mape_yesterday_pct'])}%",
            f"{percent(row['mape_last_week_pct'])}%",
            f"{percent(row['gap_pct'])}%",
            whole(row["mean_mw"]),
            whole(row["peak_mw"]),
        )
        rows.append(f"| {' | '.join(cells)} |")
    return "\n".join(rows)


def _with_table(text: str, table: str, name: str) -> str:
    """The Markdown with what stands between its two marker comments replaced."""
    before, start, rest = text.partition(TABLE_START)
    _, end, after = rest.partition(TABLE_END)
    if not (start and end):
        raise ResultsError(f"{name} has lost the comments that say where its table goes")
    return f"{before}{start}\n\n{table}\n\n{end}{after}"


# --- the data of the results map ---------------------------------------------


def page_data(
    load: pd.DataFrame,
    scores: pd.DataFrame,
    by_year: pd.DataFrame,
    shapes: zone_shapes.Shapes,
    first_day: date,
    last_day: date,
) -> dict[str, object]:
    """Everything docs/results.html shows, ready for JSON.

    `periods` is the whole year and then its months, and every list of scores follows it.
    `load` is the hourly load from `load_from` on, in whole MW: the first value, then the
    step to each next one as 16-bit integers in base64. The page works both forecasts out
    from it for the week it draws, so `odd_days` tells it which local days do not have 24
    hours.
    """
    periods = list(scores["period"].unique())
    load_from = first_day - timedelta(days=LEAD_IN_DAYS)
    midnights = pd.date_range(load_from, last_day + timedelta(days=1), freq="D")
    midnights = midnights.tz_localize(config.LOCAL_TZ)
    lengths = [(end - start) // pd.Timedelta(hours=1) for start, end in pairwise(midnights)]
    odd = {f"{day:%Y-%m-%d}": n for day, n in zip(midnights, lengths, strict=False) if n != 24}
    hours = load[(load["ts_local"] >= midnights[0]) & (load["ts_local"] < midnights[-1])]
    if len(hours) != sum(lengths):
        raise ResultsError(f"the load table has gaps between {load_from} and {last_day}")

    def facts(key: str) -> dict[str, object]:
        rows = scores[scores["zone"] == key].set_index("period").loc[periods]
        return {
            "key": key,
            "name": ZONE_NAMES[key],
            "yesterday": rows["mape_yesterday_pct"].tolist(),
            "last_week": rows["mape_last_week_pct"].tolist(),
            "mean": rows["mean_mw"].tolist(),
            "gap": rows["gap_pct"].tolist(),
            "mae_yesterday": rows["mae_yesterday_mw"].tolist(),
            "mae_last_week": rows["mae_last_week_mw"].tolist(),
            "peak": rows["peak_mw"].tolist(),
            "peak_at": rows["peak_local"].tolist(),
            "by_year": by_year[key].round(1).tolist(),
            "load": pack(hours[key]),
        }

    def drawn(key: str) -> dict[str, object]:
        x, y = shapes.labels[key]
        return {
            "counties": shapes.counts[key],
            "label": [round(x * UNITS_PER_KM), round(y * UNITS_PER_KM)],
            "outline": svg_path(shapes.zones[key]),
        }

    return {
        "first": f"{first_day}",
        "last": f"{last_day}",
        "periods": periods,
        "years": by_year["year"].tolist(),
        "load_from": f"{load_from}",
        "odd_days": odd,
        "box": [round(shapes.width * UNITS_PER_KM), round(shapes.height * UNITS_PER_KM)],
        "texas": svg_path(shapes.texas),
        "counties": svg_path(shapes.counties, closed=False),
        "four": svg_path(shapes.four),
        "unlisted": svg_path(shapes.unlisted),
        "zones": [facts(key) | drawn(key) for key in config.ZONES],
        "all": facts(config.TOTAL),
    }


def with_page_data(page: str, data: Mapping[str, object]) -> str:
    """The results page with its data block replaced, and nothing else."""
    if len(PAGE_DATA.findall(page)) != 1:
        raise ResultsError(f"{config.RESULTS_MAP_HTML} has no data block to fill")
    block = json.dumps(data, separators=(",", ":"), allow_nan=False)
    return PAGE_DATA.sub(lambda _: block, page)


def pack(hourly: pd.Series) -> dict[str, object]:
    """Whole MW as the first value and the 16-bit steps after it."""
    values = hourly.round().astype("int64").to_numpy()
    steps = np.diff(values)
    if np.abs(steps).max() > np.iinfo("<i2").max:
        raise ResultsError(f"{hourly.name}: the load moves too far in an hour to be packed")
    return {
        "first": int(values[0]),
        "steps": base64.b64encode(steps.astype("<i2").tobytes()).decode("ascii"),
    }


def svg_path(lines: Iterable[zone_shapes.Line], *, closed: bool = True) -> str:
    """Rings or lines as the `d` of an SVG path, in whole drawing units."""
    parts = []
    for line in lines:
        points = [(round(x * UNITS_PER_KM), round(y * UNITS_PER_KM)) for x, y in line]
        steps = [(bx - ax, by - ay) for (ax, ay), (bx, by) in pairwise(points)]
        steps = [step for step in steps if step != (0, 0)]
        if len(steps) < (2 if closed else 1):
            continue  # smaller than a drawing unit
        moves = " ".join(f"{dx} {dy}" for dx, dy in steps).replace(" -", "-")
        parts.append(f"M{points[0][0]} {points[0][1]}l{moves}{'z' if closed else ''}")
    return "".join(parts)


# --- the graphs and the PDFs -------------------------------------------------


def _draw(tables: charts.Tables) -> dict[str, bytes]:
    """Save every graph as a PNG; return each as an SVG, by its name."""
    drawings = {}
    with rc_context(charts.STYLE):
        for name, draw in charts.FIGURES.items():
            figure = draw(tables)
            png, svg, area = BytesIO(), BytesIO(), charts.with_credit(figure, name)
            figure.savefig(
                png, format="png", dpi=200, bbox_inches=area, metadata=PICTURE_PROPERTIES
            )
            figure.savefig(
                svg, format="svg", bbox_inches=area, metadata={"Date": None, "Creator": None}
            )
            _write(FIGURES_DIR / f"{name}.png", png.getvalue())
            drawings[name] = svg.getvalue()
        card = BytesIO()
        charts.link_preview(tables).savefig(
            card, format="png", dpi=100, metadata=PICTURE_PROPERTIES
        )
        _write(LINK_PICTURE, card.getvalue())
    return drawings


def made_from(name: str) -> str:
    """A fingerprint of what a PDF shows: the Markdown, the graphs it names and the style."""
    text = (config.REPORTS_DIR / f"{name}.md").read_text(encoding="utf-8")
    digest = hashlib.sha256(f"{PRINT_STYLE}\n{text}".encode())
    for picture in _pictures(text):
        digest.update((config.REPORTS_DIR / picture).read_bytes())
    return digest.hexdigest()


def pdf_page(name: str, markdown: str, drawings: Mapping[str, bytes]) -> str:
    """One report as the web page that is printed: self-contained, with full addresses."""
    body = markdown2html(markdown)
    body = re.sub(r'<a class="anchor-link".*?</a>', "", body)
    body = re.sub(
        r"<p>(<img [^>]*>)</p>\s*<p><em>(.*?)</em></p>",
        r"<figure>\1<figcaption>\2</figcaption></figure>",
        body,
        flags=re.DOTALL,
    )

    def drawing(match: re.Match[str]) -> str:
        picture = Path(match[1]).stem
        svg = base64.b64encode(drawings[picture]).decode("ascii")
        return f'class="{picture}" src="data:image/svg+xml;base64,{svg}"'

    body = re.sub(r'src="([^"]+)"', drawing, body)
    body = re.sub(
        r'href="(?!#)([^"]+)"', lambda match: f'href="{urljoin(REPORTS_URL, match[1])}"', body
    )
    # A figure stays on one line with its unit, and EIA-930 is not cut at its hyphen.
    body = re.sub(r"(?<=\d)\s+(?=(?:percent|MW)\b)", "&nbsp;", body).replace(
        "EIA-930", "EIA&#8209;930"
    )
    title = re.search(r"^# (.+)$", markdown, re.MULTILINE)
    return (
        f'<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        f"<title>{html.escape(title[1] if title else 'Report')}</title>"
        f'<style>{PRINT_STYLE}</style></head>\n<body class="{name}">{body}</body></html>\n'
    )


def _print_pdfs(browser: Path, drawings: Mapping[str, bytes]) -> None:
    made = json.loads(MADE_JSON.read_text(encoding="utf-8")) if MADE_JSON.is_file() else {}
    for name in REPORTS:
        pdf, source = config.REPORTS_DIR / f"{name}.pdf", made_from(name)
        if pdf.is_file() and made.get(name) == {"made_from": source, "pdf": _sha256(pdf)}:
            print(f"unchanged  {_shown(pdf)}")
            continue
        text = (config.REPORTS_DIR / f"{name}.md").read_text(encoding="utf-8")
        _write(pdf, _printed(browser, pdf_page(name, text, drawings), name))
        made[name] = {"made_from": source, "pdf": _sha256(pdf)}
    _write(MADE_JSON, json.dumps(made, indent=2, sort_keys=True) + "\n")


def _printed(browser: Path, page: str, name: str) -> bytes:
    """Let the browser print a page, in a folder of its own that is deleted afterwards."""
    with tempfile.TemporaryDirectory(prefix="dfwload-pdf-", ignore_cleanup_errors=True) as folder:
        source, printed = Path(folder, f"{name}.html"), Path(folder, f"{name}.pdf")
        source.write_text(page, encoding="utf-8", newline="\n")
        command = [
            str(browser),
            *_BROWSER_SWITCHES,
            f"--user-data-dir={Path(folder, 'profile')}",
            f"--print-to-pdf={printed}",
            source.as_uri(),
        ]
        try:
            subprocess.run(command, capture_output=True, timeout=120, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ResultsError(f"{browser} could not print {name}.pdf ({exc})") from exc
        if not printed.is_file() or not printed.read_bytes().startswith(b"%PDF-"):
            raise ResultsError(f"{browser} printed no {name}.pdf; try DFWLOAD_BROWSER or --no-pdf")
        return with_author(with_single_bookmarks(printed.read_bytes()))


def with_single_bookmarks(pdf: bytes) -> bytes:
    """The PDF with each bookmark's text once.

    Chromium doubles the text of a heading that it had to move to the next page ("2. The
    data2. The data"). The second half is overwritten with spaces, so no byte moves and the
    offsets that a PDF keeps of its own parts still hold.
    """

    def once(match: re.Match[bytes]) -> bytes:
        text = match[2]
        half = len(text) // 2
        if not text or text[:half] != text[half:]:
            return match[0]
        return match[1] + text[:half] + b" " * half + b")"

    return re.sub(rb"(/Title ?\()((?:[^()\\]|\\.)*)\)", once, pdf)


def with_author(pdf: bytes) -> bytes:
    """The PDF with its author and licence among its properties.

    A browser cannot set them, but it leaves its own long name there as the creator. They go
    in its place, filled up with spaces, so again no byte moves.
    """
    properties = (
        f"/Author ({config.AUTHOR}) /Subject (Copyright {config.COPYRIGHT_YEAR} {config.AUTHOR}, "
        f"{config.CONTENT_LICENCE}, {config.PROJECT_URL})"
    ).encode("ascii")

    def credit(match: re.Match[bytes]) -> bytes:
        room = len(match[0])
        return properties.ljust(room) if len(properties) <= room else match[0]

    return re.sub(rb"/Creator \((?:[^()\\]|\\.)*\)", credit, pdf, count=1)


def _browser() -> Path:
    """The browser that prints the PDFs: the one DFWLOAD_BROWSER names, else the first found."""
    named = os.environ.get("DFWLOAD_BROWSER")
    if named:
        found = [named]
    else:
        windows = [os.environ.get(v) for v in ("ProgramFiles(x86)", "ProgramFiles", "LocalAppData")]
        programs = ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe")
        mac = ("Google Chrome", "Microsoft Edge", "Chromium")
        found = [
            *(f"{folder}/{program}" for program in programs for folder in windows if folder),
            *(f"/Applications/{app}.app/Contents/MacOS/{app}" for app in mac),
            *(shutil.which(n) or "" for n in ("google-chrome", "chromium", "microsoft-edge")),
        ]
    for candidate in found:
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    raise ResultsError(
        "no browser to print the PDFs with: set DFWLOAD_BROWSER to the program of Edge, Chrome "
        "or Chromium, or run `uv run dfwload report --no-pdf`"
    )


# --- small helpers -----------------------------------------------------------


def _pictures(markdown: str) -> list[str]:
    """The files of the pictures in a report, in order."""
    return re.findall(r"!\[[^\]]*\]\(([^)]+)\)", markdown)


def _table(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise ResultsError(f"{path} is missing; run `uv run dfwload build` first")
    return pd.read_parquet(path)


def _write(path: Path, content: str | bytes) -> None:
    """Write a file unless it already holds just that, and say which."""
    payload = content.encode("utf-8") if isinstance(content, str) else content
    if path.is_file() and path.read_bytes() == payload:
        print(f"unchanged  {_shown(path)}")
        return
    path.write_bytes(payload)
    print(f"written    {_shown(path)}")


def _shown(path: Path) -> str:
    return path.relative_to(config.PROJECT_ROOT).as_posix()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
