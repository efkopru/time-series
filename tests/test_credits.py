# Copyright (c) 2026 Esad Kopru
# SPDX-License-Identifier: MIT
"""Whose work this is: every file that can be copied on its own has to say so.

CREDITS.md has the rules. These tests hold the documents, the notebook, the two maps, the
graphs, the PDFs and the code to them, so that a credit cannot get lost in an edit. They
need no data and no browser.
"""

from __future__ import annotations

import json
import re
import tomllib

import pytest
from matplotlib.figure import Figure

import dfwload
from dfwload import charts, config, report

ROOT = config.PROJECT_ROOT
COPYRIGHT = f"Copyright (c) {config.COPYRIGHT_YEAR} {config.AUTHOR}"
PAGES = {
    "docs/results.html": "https://efkopru.github.io/time-series/results.html",
    "docs/index.html": "https://efkopru.github.io/time-series/",
}


def text(name: str) -> str:
    """A file on one line, so that a sentence is found wherever it is wrapped."""
    return " ".join((ROOT / name).read_text(encoding="utf-8").replace("\n> ", "\n").split())


def test_every_code_file_starts_with_the_copyright_line():
    files = [*ROOT.glob("src/**/*.py"), *ROOT.glob("tests/*.py"), *ROOT.glob(".github/**/*.yml")]
    assert len(files) > 30
    head = f"# {COPYRIGHT}\n# SPDX-License-Identifier: MIT\n"
    bare = [f.name for f in files if not f.read_text(encoding="utf-8").startswith(head)]
    assert not bare


def test_the_licence_and_the_package_name_the_author():
    assert COPYRIGHT in text("LICENSE")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["authors"] == [{"name": config.AUTHOR}]
    assert project["license"] == "MIT"
    assert project["urls"]["Repository"] == config.PROJECT_URL
    assert project["version"] == dfwload.__version__


def test_the_citation_file_has_the_same_facts():
    lines = (ROOT / "CITATION.cff").read_text(encoding="utf-8").splitlines()
    given, family = config.AUTHOR.split()
    for line in (
        f"  - family-names: {family}",
        f"    given-names: {given}",
        f"version: {dfwload.__version__}",
        f'repository-code: "{config.PROJECT_URL}"',
        "license: MIT",
    ):
        assert line in lines


@pytest.mark.parametrize(
    "name",
    [
        "README.md",
        "DETAILS.md",
        "CREDITS.md",
        "docs/reports/final-report.md",
        "docs/reports/summary-report.md",
        "notebooks/01_starter.ipynb",
    ],
)
def test_a_document_names_its_author_and_the_terms(name):
    """At its top the author; anywhere in it the licence and what a copy has to do."""
    if name.endswith(".ipynb"):
        notebook = json.loads((ROOT / name).read_text(encoding="utf-8"))
        assert notebook["metadata"]["authors"] == [{"name": config.AUTHOR}]
        said = " ".join("".join(notebook["cells"][0]["source"]).split())
    else:
        said = text(name)
    assert config.AUTHOR in said[:900]
    for part in (config.CONTENT_LICENCE_URL, config.PROJECT_URL, "you changed"):
        assert part in said or (part == "you changed" and "what was changed" in said), part


def test_a_reference_reads_the_same_wherever_it_stands():
    """The references of CREDITS.md, against the documents and the maps that repeat them."""
    credits = text("CREDITS.md")
    project = (
        "Kopru, Esad (2026). *Hourly electricity load around Dallas-Fort Worth*. "
        f"{config.PROJECT_URL}. Licensed CC BY 4.0."
    )
    folders = ("docs/reports/README.md", "reference/README.md")  # for the tables beside them
    for name in ("CREDITS.md", "README.md", "DETAILS.md", *folders):
        assert project in text(name), name
    final = re.search(
        r"Kopru, Esad \(2026\)\. \*[^*]+: final report\*\. \S+ Licensed [^>]+?0\.", credits
    )
    assert final[0] in text("docs/reports/final-report.md")
    for name, address in PAGES.items():
        shown = re.search(r'<span class="ref">(.*?)</span>', text(name))[1]
        assert re.sub(r"</?cite>", "*", shown) in credits, name
        assert f" {address}. Licensed" in shown


@pytest.mark.parametrize("name", PAGES)
def test_a_map_page_credits_its_author_where_it_is_seen(name):
    """In its properties, under the title, under the map and in a footer that is always open."""
    page = (ROOT / name).read_text(encoding="utf-8")
    assert COPYRIGHT in page[:2_000]
    assert f'<meta name="author" content="{config.AUTHOR}">' in page
    assert f'<link rel="license" href="{config.CONTENT_LICENCE_URL}">' in page
    byline = re.search(r'</h1>\s*<p class="by">By <a rel="author"[^>]*>([^<]+)</a></p>', page)
    assert byline[1] == config.AUTHOR
    under_the_map = re.search(r'<p class="map-credit">(.*?)</p>', page, re.DOTALL)[1]
    assert under_the_map.startswith(f"Map: {config.AUTHOR}, {config.CONTENT_LICENCE}. Data: ERCOT")
    footer = re.search(r"</details>\s*<footer class=\"credit\">(.*?)</footer>", page, re.DOTALL)[1]
    assert f"&copy; {config.COPYRIGHT_YEAR} {config.AUTHOR}" in footer
    assert COPYRIGHT in footer


def test_every_picture_in_docs_carries_its_author():
    pictures = [*ROOT.glob("docs/**/*.png")]
    assert len(pictures) == len(charts.FIGURES) + 2  # the graphs and the two link pictures
    for picture in pictures:
        content = picture.read_bytes()
        assert f"Author\0{config.AUTHOR}".encode() in content, picture.name
        assert f"Copyright\0{COPYRIGHT}".encode() in content, picture.name


def test_every_graph_says_whose_data_it_shows():
    assert list(charts.DATA_FROM) == list(charts.FIGURES)
    assert [name for name, source in charts.DATA_FROM.items() if not source] == ["day-ahead-test"]


def test_the_credit_line_goes_below_a_graph_and_moves_nothing():
    fig = Figure(figsize=(7.2, 3))
    ax = fig.subplots()
    before = ax.get_position().bounds
    area = charts.with_credit(fig, "zone-map")
    assert area.extents.tolist() == pytest.approx([0, -charts.CREDIT_STRIP, 7.2, 3])
    assert ax.get_position().bounds == before
    (line,) = fig.texts
    assert -charts.CREDIT_STRIP / 3 < line.get_position()[1] < 0
    assert line.get_text() == (
        "\N{COPYRIGHT SIGN} 2026 Esad Kopru, CC BY 4.0, github.com/efkopru/time-series. "
        "Data: ERCOT, U.S. Census Bureau"
    )


@pytest.mark.parametrize("name", report.REPORTS)
def test_a_pdf_names_its_author(name):
    pdf = (config.REPORTS_DIR / f"{name}.pdf").read_bytes()
    assert f"/Author ({config.AUTHOR})".encode() in pdf
    assert b"/Creator" not in pdf
    pages = len(re.findall(rb"/Type /Page\b(?!s)", pdf))
    assert pages == 2 if name == "summary-report" else pages > 2  # it is called a two-page summary


def test_the_author_takes_the_place_of_the_browser_without_moving_a_byte():
    browser = (
        rb"Mozilla/5.0 \(Windows NT 10.0; Win64; x64\) AppleWebKit/537.36 \(KHTML, like Gecko\)"
    )
    pdf = b"<</Title (A)\n/Creator (" + browser + b" HeadlessChrome/159.0.0.0)\n/Producer (Skia)>>"
    made = report.with_author(pdf)
    assert len(made) == len(pdf)
    assert made.startswith(
        b"<</Title (A)\n/Author (Esad Kopru) /Subject (Copyright 2026 Esad Kopru,"
    )
    assert made.endswith(b"\n/Producer (Skia)>>")
    assert b"Mozilla" not in made and b"HeadlessChrome" not in made
    short = b"<</Creator (x)>>"  # no room: better no author than a broken file
    assert report.with_author(short) == short


def test_the_foot_of_every_page_of_a_pdf_has_the_credit():
    foot = r'@bottom-left { content: "\a9  2026 Esad Kopru, CC BY 4.0. Hourly electricity load'
    assert foot in report.PRINT_STYLE
    assert "(credit)" not in report.PRINT_STYLE and "@page :first" not in report.PRINT_STYLE
