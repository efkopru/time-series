# Copyright (c) 2026 Esad Kopru
# SPDX-License-Identifier: MIT
"""Command line for the data pipeline.

    uv run dfwload download [--years 2012-2026] [--only ercot|weather|census|eia] [--force]
    uv run dfwload build
    uv run dfwload compare [--from-table] [--write [--force]]
    uv run dfwload report [--no-pdf]

`download` fills data/raw from the sources and `build` turns data/raw into the
parquet files in data/processed. They are separate steps on purpose: the build
is quick and can be repeated at will without asking anyone's server for
anything. EIA's files are fetched only when named (`--only eia`), because the
build does not read them.

`compare` works out the comparison behind the quality code sources_disagree
again, from data/raw (or, with --from-table, from the daily table's own ratio
column), and says how it differs from the two files in reference/. It contacts
no site either, and changes nothing unless --write is given.

`report` scores the two baselines in all eight weather zones and makes the
report in docs/reports, its PDFs and the data of the results map
(docs/results.html). It needs the output of `build` and EIA's files, and
contacts no site.

How it is run: pyproject.toml names `main` below as the script `dfwload`
([project.scripts]), so `uv run dfwload ...` calls it, and what it returns is
the exit code of the command. This module reads and writes no file itself. It
reads the command line, calls download.download_all, build.build_all,
compare.compare or report.make_report, whose module docstrings say what each
reads and writes, and turns the outcome into an exit code:

    0    the command did its work
    1    a problem that the command reported, in a message on stderr that
         starts with `error:`
    2    a command line that could not be read (argparse prints the usage and
         ends the program itself)
    130  interrupted with Ctrl+C

The one thing it takes from outside the command line is the clock: the current
year, in UTC, is the last year of a download without --years, and the latest
that --years accepts.

DETAILS.md describes the commands under "Getting and refreshing the data", the
exit codes under "When a site says no", and what an interrupted command leaves
behind under "Interrupting a command". The tests call `main` as a function:
tests/test_build.py for download and build, tests/test_weather.py for download,
tests/test_compare.py for compare and tests/test_report.py for report.
"""

from __future__ import annotations

import argparse
import io
import re
import sys
from collections.abc import Sequence
from datetime import UTC, datetime

from dfwload import build, compare, config, download, eia, ercot, population, results, weather

# Every way the pipeline says "this input is not what I expected". Each carries
# a message meant to be read, so the command prints it instead of a traceback.
_EXPECTED_ERRORS = (
    download.DownloadError,
    build.BuildError,
    ercot.ArchiveError,
    weather.WeatherError,
    population.PopulationError,
    eia.EIAError,
    compare.CompareError,
    results.ResultsError,
)
# What Ctrl+C leaves behind, and so what to do next, depends on the command.
# DETAILS.md, "Interrupting a command", quotes these lines word for word and says
# what each command leaves on disk.
_INTERRUPTED = {
    "download": "interrupted; every file saved so far is kept. Run the same command again "
    "to fetch the rest.",
    "build": "interrupted; run `uv run dfwload build` again before using data/processed.",
    "compare": "interrupted; nothing was written.",
    "report": "interrupted; run `uv run dfwload report` again before using the files in docs.",
}
# A write replaces both reference files or neither (see compare._write).
_INTERRUPTED_WRITE = (
    "interrupted; the two reference files were either both replaced or both left as they "
    "were. Run `uv run dfwload compare{}` to see which."
)
# Control characters other than tab and newline. A message can quote what a server
# sent, and printed raw such characters could act on the terminal (move the cursor,
# clear the screen, retitle the window).
# The ranges: U+0000 to U+001F without tab (09) and newline (0A), so carriage return
# and escape go too, then delete (7F) and the second set of controls, up to U+009F.
_CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command and return the exit code: 0 done, 1 a reported problem, 130 Ctrl+C.

    `argv` is the command line without the name of the program. None, which is how the
    `dfwload` script calls this function, means the words typed after `dfwload`
    (sys.argv[1:]). A command line that cannot be read does not return: argparse prints
    the usage line and the error to stderr and ends the program with exit code 2.
    """
    # A redirected stdout on Windows uses the ANSI code page, which lacks many characters
    # (a folder name can hold any of them): show those escaped instead of crashing midway.
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="backslashreplace")
    parser, compare_parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "compare" and args.force and not args.write:
        # Reported by the parser of `compare`, so that the usage line above the error is
        # that command's, with --write in it, and not the one of all the commands.
        compare_parser.error(
            "--force goes with --write, to write a table shorter than the current one"
        )
    try:
        if args.command == "download":
            # Without --years: every year from the first of the study window to the
            # current one, both included.
            years = args.years or range(config.FIRST_YEAR, _current_year() + 1)
            download.download_all(years, only=args.only, force=args.force)
        elif args.command == "build":
            build.build_all()
        elif args.command == "compare":
            compare.compare(from_table=args.from_table, write=args.write, force=args.force)
        elif args.command == "report":
            # Imported here: it draws with matplotlib, which the other commands need not load.
            from dfwload import report

            report.make_report(pdf=not args.no_pdf)
    except _EXPECTED_ERRORS as exc:
        # Any other exception is not one of the pipeline's own reports, so it is not
        # caught: it ends the command with a traceback, and Python itself gives exit code 1.
        print(_CONTROL_CHARACTERS.sub("", f"error: {exc}"), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        if args.command == "compare" and args.write:
            # The command it names is the interrupted one without --write and --force.
            message = _INTERRUPTED_WRITE.format(" --from-table" if args.from_table else "")
        else:
            message = _INTERRUPTED[args.command]
        print(message, file=sys.stderr)
        # 128 + 2: what a Unix shell reports for a program that the interrupt signal,
        # number 2, ended. This command returns it on Windows as well.
        return 130
    return 0


def _parser() -> tuple[argparse.ArgumentParser, argparse.ArgumentParser]:
    """The parser of the command line, and that of `compare` for an error in its options."""
    parser = argparse.ArgumentParser(
        prog="dfwload", description="Download and build the Dallas-Fort Worth hourly load dataset."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    get = commands.add_parser("download", help="fetch the raw files into data/raw")
    get.add_argument(
        "--years",
        type=_years,
        metavar="FIRST-LAST",
        help=f"years to fetch, such as 2015-2020 or 2026 (default: {config.FIRST_YEAR} to now)",
    )
    get.add_argument(
        "--only",
        choices=download.SOURCES,
        help="fetch from one source only; EIA's files are fetched only when named (--only eia)",
    )
    get.add_argument(
        "--force",
        action="store_true",
        help=(
            "fetch again even what is already on disk, and let an ERCOT or EIA file replace "
            "a longer copy of the same year or half-year"
        ),
    )

    commands.add_parser("build", help="turn data/raw into the parquet files in data/processed")

    check = commands.add_parser(
        "compare",
        help=(
            "recompute reference/archive_vs_operational_daily.csv and the sources_disagree rows "
            "of the flags file from data/raw (offline); --write replaces them"
        ),
    )
    check.add_argument(
        "--from-table",
        action="store_true",
        help=(
            "start from the table's own paired_hours and ratio columns instead of data/raw, "
            "as after a suspect or load_shed window was added or moved"
        ),
    )
    check.add_argument(
        "--write",
        action="store_true",
        help="replace both files (both or neither); the old pair goes to data/reference_previous/",
    )
    check.add_argument(
        "--force",
        action="store_true",
        help="with --write: write the new table even if it lacks days of the current one",
    )

    make = commands.add_parser(
        "report",
        help=(
            "score the baselines in all eight weather zones and make the report, its PDFs and "
            "the data of the results map in docs (offline)"
        ),
    )
    make.add_argument(
        "--no-pdf",
        action="store_true",
        help="leave the PDFs as they are; printing them needs Microsoft Edge, Chrome or Chromium",
    )
    return parser, check


def _years(text: str) -> range:
    """Read '2015-2020' or '2026' as a range of years inside the study window.

    Both years are included. The study window runs from config.FIRST_YEAR to the current
    year (UTC). For anything else argparse prints the usage line and the message raised
    here, and ends the program with exit code 2.
    """
    match = re.fullmatch(r"(\d{4})(?:-(\d{4}))?", text)
    if not match:
        raise argparse.ArgumentTypeError(f"{text!r} is not a year such as 2020, or FIRST-LAST")
    years = range(int(match[1]), int(match[2] or match[1]) + 1)
    if not years or years[0] < config.FIRST_YEAR or years[-1] > _current_year():
        raise argparse.ArgumentTypeError(
            f"{text!r} must lie between {config.FIRST_YEAR} and {_current_year()}, first year first"
        )
    return years


def _current_year() -> int:
    """The calendar year it is now, in UTC: the newest year that a download may ask for.

    A source that has nothing for the newest year yet is expected, in January for
    example: each downloader that goes by years skips such a year and says so.
    """
    return datetime.now(UTC).year
