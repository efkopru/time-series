# Copyright (c) 2026 Esad Kopru
# SPDX-License-Identifier: MIT
"""Fetch the raw files: ERCOT load archives, Open-Meteo weather, Census population, EIA-930.

Every file is stored as the server sent it, under data/raw:

    ercot/<year>/<file name as served>
    openmeteo/<year>/era5.json
    census/<short name>/<file name as served>
    eia/<year>_<Jan_Jun|Jul_Dec>/<file name as served>.csv[.gz]   (only when asked for)
    manifest.json    one entry per file: where it came from, when, size, hash
    .partial/        where a file is written before it takes its place (normally empty)

"As the server sent it" means the file, not the packing it travelled in. A
server may compress a file for the journey (the Content-Encoding of HTTP). Like
a browser, the client undoes that on arrival, and the files from ERCOT,
Open-Meteo and the Census Bureau are stored as they were before it. EIA's files
are the one deliberate exception: they are kept gzip-compressed exactly as EIA
sends them, about 2 MB each instead of 24 to 27 MB of text, under their own name
with .gz added, and their manifest entry says content_encoding gzip. (pandas
reads such a file as it is.) A file that EIA sends uncompressed is kept as it
came, under its own name.

Raw files are never edited or unpacked on disk, so data/processed can always be
rebuilt from them, and the manifest says where every byte came from.

EIA is a fourth, optional source. Its files hold ERCOT's operational series for
North Central, which the build does not read: `uv run dfwload compare` compares
it with the archive (config, "data quality"). So they are fetched only when
asked for by name, with `--only eia`, and never by a plain download.

The four sites are public and owe this project nothing, so the client here is
deliberately tame. It says who it is (config.USER_AGENT), waits between calls,
does not ask again for what it already holds, follows no redirects and never
retries. If a site answers with anything but the file (a refusal, a rate limit,
a "prove you are human" page), the run stops and says exactly what came back.
Waiting and trying again later is the only fix worth trying. Before its first
request to ERCOT, to Open-Meteo and to EIA, the run also says whose data it is
about to fetch and where the terms for using it are written down.

Whatever comes back is untrusted. It is checked for type and size and then read
in full by the parser that will read it later, all before it is stored. It is
only ever parsed as data, and nothing inside it is followed, with one exception:
the yearly file links on ERCOT's own archive page. (EIA's file list only says
which half-years exist; the address of each file is built here.)

How it is run: `uv run dfwload download [--years FIRST-LAST] [--only
ercot|weather|census|eia] [--force]`. The command line (cli.py) calls
download_all below, with the years from config.FIRST_YEAR to the current year
unless --years names others. Nothing else in the package contacts a site:
`uv run dfwload build` reads data/raw/ercot, openmeteo and census, and
`uv run dfwload compare` reads data/raw/ercot, eia and the manifest.

Where the addresses come from. The fixed ones are in config, under "sources",
and the others are read or built from them:

    ERCOT       config.ERCOT_ARCHIVE_PAGE lists the yearly files. The address of
                each file is read from that page on every run
                (find_archive_links), because it cannot be built.
    Open-Meteo  config.OPEN_METEO_ERA5_META_URL says how far ERA5 reaches;
                weather_url builds the request for one year on
                config.OPEN_METEO_ARCHIVE_URL.
    Census      config.CENSUS_COUNTY_2010S_URL and config.CENSUS_COUNTY_2020S_URL.
    EIA         config.EIA_FILE_LIST_URL names the files. A file's address is
                config.EIA_SIX_MONTH_FILES_URL plus the name eia.file_name gives.

The address that a file on disk came from is in its manifest entry.

manifest.json is one JSON object. A key is a file's path under data/raw, with
forward slashes, and its value has these fields (_store writes them):

    url               the address the file was asked for at, query included
    fetched_at_utc    when it was saved, by this computer's clock, in UTC
                      (such as 2026-12-04T16:40:55Z)
    bytes, sha256     the size and the SHA-256 hash of the file as it is on disk
                      (for a file kept compressed: of the compressed file)
    last_modified,    those two headers of the answer, as sent, if they were
    etag              sent. A later run that asks for an ERCOT or EIA file again,
                      at the same address and without --force, sends them back
                      to ask whether the file has changed, if the copy on disk
                      is still intact
    content_encoding  "gzip" for a file kept compressed; left out otherwise

On 4 and 5 December 2026 ERCOT and EIA sent both headers, the Census Bureau a
Last-Modified date only, and Open-Meteo neither.

What a second run gives. A run stores a file only when it has fetched one, and
rewrites the manifest only then: a file that is skipped, or that the server
calls unchanged, keeps its bytes and its manifest entry. The manifest is written
with sorted keys, so its bytes depend on its entries and not on the order of the
downloads. The files themselves are the servers' bytes, and those are not fixed:
ERCOT adds to the current year's file and has replaced older ones, EIA writes
every file anew each day, the newest months of ERA5 are preliminary, and every
Open-Meteo answer carries a field that changes from one answer to the next
(generationtime_ms), so two answers with the same weather need not be the same
bytes. Only the two Census files are fixed publications. The sha256 in the
manifest says which bytes were fetched. A plain download fetches a file that no
longer has them again. `uv run dfwload compare` names such a file among ERCOT's
and EIA's, next to the dates it takes from the manifest (last_modified for
ERCOT's files, fetched_at_utc for EIA's). The build does not read the manifest.

How each source tells the time is the business of its reader (ercot.py, eia.py,
weather.py, population.py). Here it only decides what is asked for: ERCOT's
files go by calendar year of Central time, Open-Meteo's by calendar year of UTC,
EIA's by half-year of Central time. The only clock read is this computer's, in
UTC: for the current year (cli.py), for the month in EIA's acknowledgment and
for fetched_at_utc.

In DETAILS.md: "Getting and refreshing the data" (with "What a full download
fetches", "Refreshing", "Extending the comparison with EIA's data", "When a site
says no" and "Interrupting a command"), "What is where", and "Sources, licences
and attribution" for the terms of each source.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import time
import zlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlencode, urljoin, urlsplit

import pandas as pd
import requests
import urllib3

from dfwload import config, eia, ercot, population, weather

# The sources `--only` can name. A plain download fetches the first three, which the
# build needs; EIA only when named.
SOURCES: tuple[str, ...] = ("ercot", "weather", "census", "eia")

# The visible text of the link to one year's file on ERCOT's archive page, such as
# "2026 ERCOT Hourly Load Data". The download of 4 December 2026 found the files of 2012
# to 2026 by it, and tests/test_ercot.py keeps anchors copied from the page.
_ARCHIVE_LINK_TEXT = re.compile(r"(\d{4}) ERCOT Hourly Load Data")
# The file names a link may end in: a letter or a digit, then letters, digits, dots,
# underscores and hyphens, ending in .zip or .xls in any letter case. The names served so
# far fit, from 2012_ercot_hourly_load_data.xls to Native_Load_2026.zip. The name becomes a
# file name under data/raw, so nothing that could point out of the year's folder is let
# through.
_ARCHIVE_FILE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\.(zip|xls)", re.IGNORECASE)
_PARTIAL = ".partial"  # the folder under data/raw where files are written first
# How read_manifest ends each message about a damaged manifest. compare.py cuts this ending
# off when it passes such a message on, so the two share the wording.
_START_AFRESH = "delete it; the next run fetches everything again"
_GZIP_MAGIC = b"\x1f\x8b"  # the two bytes every gzip file starts with
# The byte order mark: three bytes that some programs put at the start of UTF-8 text.
_UTF8_BOM = b"\xef\xbb\xbf"
_SNIFFED_BYTES = 4096  # how much of the start of a body is looked at for a web page
# EIA asks for a dated acknowledgment. The month is named from here: strftime's %b would
# follow the language settings of the computer.
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


class DownloadError(RuntimeError):
    """A request was refused, failed, or brought back something other than the file."""


@dataclass(frozen=True)
class Fetched:
    """The body of one successful answer and the headers worth keeping.

    content_encoding is the compression still applied to `body`: "gzip" when the
    body was asked for with keep_gzip and came gzip-compressed, otherwise None.

    url is the address as it was asked for. content_type, etag and last_modified
    are the answer's Content-Type, ETag and Last-Modified headers as sent: ""
    for a missing Content-Type, None for a missing one of the other two. _store
    writes url, etag, last_modified and content_encoding into the manifest.
    """

    url: str
    body: bytes
    content_type: str
    etag: str | None
    last_modified: str | None
    content_encoding: str | None = None


class Client:
    """A deliberately tame HTTP client: one identity, a pause between calls, no retries.

    What a request sends: the User-Agent config.USER_AGENT; with `known`, the
    two headers described under get; and what the requests library adds by
    itself (with the packages in uv.lock: Accept: */*, Connection: keep-alive
    and Accept-Encoding: gzip, deflate, which keep_gzip narrows to gzip). No
    account, key or password is sent.
    A cookie that a site sets is held in memory by the session and sent back
    to that site for the rest of the run; none is kept on disk.

    `session` and `sleep` are given by the tests (tests/test_weather.py,
    tests/test_download_eia.py): a session with a fake transport mounted on it,
    and the append of a list, which notes each pause instead of waiting. A run
    of the command uses one Client for all its requests.
    """

    def __init__(
        self,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._session = session or requests.Session()
        self._session.headers["User-Agent"] = config.USER_AGENT
        # Any auth, even this one that adds nothing, keeps requests from sending netrc passwords.
        self._session.auth = lambda request: request
        self._sleep = sleep
        # The host names already called in this run. A pause comes before every request to
        # a host except the first; the first request to another host goes out at once.
        self._visited: set[str] = set()

    def get(
        self,
        url: str,
        *,
        pause: float,
        known: dict | None = None,
        keep_gzip: bool = False,
        max_bytes: int | None = None,
    ) -> Fetched | None:
        """GET one URL, waiting `pause` seconds first if this site was already called.

        `known` is the manifest entry of a copy already on disk. Its ETag and
        Last-Modified are sent along, and a server that still has the same file
        answers 304 with no body. The result is then None.

        Like a browser, the client accepts a body compressed for the journey and
        undoes the compression as it reads. With `keep_gzip` it accepts gzip only
        and keeps the body as it came over the wire: gzip-compressed (and then
        content_encoding says "gzip"), or plain if the server did not compress it.
        Any other compression stops the run before the body is read. `max_bytes`
        limits the body while it is read (config.MAX_DOWNLOAD_BYTES unless
        given), counted as it is kept: as sent with keep_gzip, and without it
        after the compression is undone.

        `pause` is in seconds; config has one for each site (DETAILS.md, "When a
        site says no"). The Fetched that comes back names `url` as it was
        asked for, which is what the manifest records.
        """
        limit = config.MAX_DOWNLOAD_BYTES if max_bytes is None else max_bytes
        host = urlsplit(url).netloc
        if host in self._visited:
            self._sleep(pause)
        self._visited.add(host)

        # The copy's ETag goes back as If-None-Match and its Last-Modified date as
        # If-Modified-Since, each only if the manifest entry has it.
        validators = {}
        if known and known.get("etag"):
            validators["If-None-Match"] = known["etag"]
        if known and known.get("last_modified"):
            validators["If-Modified-Since"] = known["last_modified"]
        # Exactly gzip: the session would also offer deflate, which is not kept.
        headers = {**validators, "Accept-Encoding": "gzip"} if keep_gzip else validators
        coding = None
        # The timeout, in seconds, bounds each wait for the server (for the connection and
        # for the next piece of the answer), not the download as a whole. stream=True leaves
        # the body unread until it is asked for below, piece by piece, so that one that is
        # too large can be given up early. No redirect is followed: it is an answer other
        # than 200, and stops the run like any refusal.
        try:
            with self._session.get(
                url,
                headers=headers,
                timeout=config.REQUEST_TIMEOUT_SECONDS,
                stream=True,
                allow_redirects=False,
            ) as response:
                # 304: the copy on disk is still the server's. It is taken only as the answer
                # to a conditional request; unasked, it is refused below like any other status.
                if response.status_code == 304 and validators:
                    return None
                if response.status_code != 200:
                    raise DownloadError(_refusal(url, response))
                if keep_gzip:
                    coding = response.headers.get("Content-Encoding", "").strip().lower()
                    if coding not in ("", "identity", "gzip"):
                        raise DownloadError(
                            f"{url}: the server compressed the file as {coding[:40]!r}, but only "
                            "gzip, or no compression, is kept as sent. Stopped; nothing was "
                            "saved or retried."
                        )
                    # The bytes as they came: urllib3 undoes no compression on this path.
                    chunks = response.raw.stream(65536, decode_content=False)
                else:
                    chunks = response.iter_content(chunk_size=65536)
                # Either way the body is read piece by piece (65,536 bytes are asked for at
                # a time), and the reading stops once it is longer than `limit`.
                body = _read_capped(chunks, url, limit)
        except (requests.RequestException, urllib3.exceptions.HTTPError) as exc:
            # The second kind comes from reading response.raw, which requests does not wrap.
            raise DownloadError(f"{url}: the request failed ({exc}). Not retried.") from exc
        return Fetched(
            url=url,
            body=body,
            content_type=response.headers.get("Content-Type", ""),
            etag=response.headers.get("ETag"),
            last_modified=response.headers.get("Last-Modified"),
            content_encoding="gzip" if coding == "gzip" else None,
        )


def download_all(
    years: Iterable[int],
    *,
    only: str | None = None,
    force: bool = False,
    log: Callable[[str], None] = print,
) -> None:
    """Fetch what the build needs into data/raw: every source, or just the one named.

    EIA's files are not among what the build needs. They are fetched only when
    named (`only="eia"`), and then nothing else is. `force` fetches again even
    what is already on disk, and is the only way to let an ERCOT or EIA file
    replace a copy with more in it. The first refusal or unexpected answer
    raises DownloadError and nothing after it is requested.

    `years` are calendar years and are gone through in rising order: years of
    Central time for ERCOT, years of UTC for Open-Meteo, and for EIA the two
    half-years of each. The Census files do not go by `years`. `only` is None
    or one of SOURCES. `log` is given each line of the report; the command
    line prints them.
    """
    years = sorted(years)
    # One client for the whole run: it carries the identity and remembers which sites
    # were already called. The sources come in a fixed order: the Census files, ERCOT,
    # the weather (tests/test_download_eia.py holds the order of the calls).
    client = Client()
    if only in (None, "census"):
        download_census(force=force, client=client, log=log)
    if only in (None, "ercot"):
        download_ercot(years, force=force, client=client, log=log)
    if only in (None, "weather"):
        download_weather(years, force=force, client=client, log=log)
    if only == "eia":
        download_eia(years, force=force, client=client, log=log)


def download_ercot(
    years: Iterable[int], *, force: bool, client: Client, log: Callable[[str], None] = print
) -> None:
    """Fetch the yearly load files that are not on disk yet and re-check the two newest.

    ERCOT has replaced a year's file as late as early February of the next year,
    so the two newest years on the page are asked for on every run. That is
    cheap, because the request carries the ETag of the copy on disk and an
    unchanged file costs no download. An older year with an intact copy on disk
    is not asked for again, unless `force` is set: apart from the files for 2012
    to 2020, which all carry a Last-Modified date of 13 November 2021 (whether
    any values changed then is not known), no year's file has been replaced after
    early February of the next year. An older year that the page no longer lists
    keeps its intact copy on disk. (The dates are the Last-Modified headers that
    data/raw/manifest.json recorded on 4 December 2026: the files of 2021 to 2025
    were last modified between 7 January and 4 February of the next year.)

    Every file that arrives is read in full before it is stored (see
    _check_yearly_file). So a download cannot put a file into data/raw that the
    build would refuse, and cannot swap a year's file for a shorter one unless
    `force` is set. Once stored, a file takes the place of the copy that was
    in the year's folder, whatever name that copy had: the build reads the one
    file it finds there and refuses a folder that holds two.
    """
    log(
        "ercot: the load files come from www.ercot.com. ERCOT's Terms of Use "
        f"({config.ERCOT_TERMS_URL}) state that using the site constitutes acceptance of "
        "them; read them before relying on this download."
    )
    # The page is asked for on every run and never stored. It is the one answer that is
    # meant to be a web page, so it does not go through _fetch_file, which refuses those.
    # Only its links are used: a byte that is not UTF-8 is replaced, not held against it.
    page = client.get(config.ERCOT_ARCHIVE_PAGE, pause=config.ERCOT_PAUSE_SECONDS)
    links = find_archive_links(page.body.decode("utf-8", errors="replace"))
    if not links:
        raise DownloadError(
            f"{config.ERCOT_ARCHIVE_PAGE}: no yearly file links found. Either the page layout "
            "changed or the site sent a block or bot-check page instead. Stopped."
        )
    newest = max(links)
    log(f"ercot: the archive page lists yearly files up to {newest}")
    manifest = read_manifest()
    for year in years:
        if year > newest:
            log(f"ercot {year}: not published yet (the newest file on the page is {newest})")
            continue
        folder = config.RAW_ERCOT_DIR / str(year)
        intact = _cached(folder, manifest)
        if year not in links:
            # An intact copy of an older year is kept: apart from a re-post of 2012-2020 on
            # 13 November 2021, no year's file has been replaced after early February of the
            # next year. The two newest years must be on the page to be checked.
            if intact and year < newest - 1:
                log(f"ercot {year}: not on the archive page any more; keeping the copy on disk")
                continue
            raise DownloadError(f"ercot {year}: the archive page has no file for this year")
        url, name = links[year], _archive_file_name(links[year])
        cached = None if force else intact
        # Without `force`, an older year with an intact copy stops here. The two newest on
        # the page, `newest` and the year before it, go on to be asked for again.
        if cached and year < newest - 1:
            log(f"ercot {year}: already on disk ({cached[0].name})")
            continue
        # The copy the build would read. One the manifest cannot vouch for is
        # fetched again like a missing file, but without `force` it is still not
        # given up for a shorter one. The file that is stored takes its place.
        held = cached[0] if cached else _only_file(folder)
        # A file under the server's name is about to be overwritten even when other
        # files sit beside it, so it is not given up for a shorter one either.
        guarded = held or (folder / name if (folder / name).is_file() else None)
        # `complete`: every year but the newest on the page must hold all of its hours.
        # `known`: the request is conditional only if the intact copy came from this very
        # address, as the ETag of a file from another address says nothing about this one.
        fetched = _fetch_file(
            client,
            url,
            pause=config.ERCOT_PAUSE_SECONDS,
            check=functools.partial(
                _check_yearly_file,
                year=year,
                name=name,
                complete=year < newest,
                held=None if force else guarded,
            ),
            known=cached[1] if cached and cached[1].get("url") == url else None,
        )
        if fetched is None:
            log(f"ercot {year}: unchanged on the server ({cached[0].name})")
            continue
        _store(fetched, folder, name, manifest, replaces=held)
        renamed = f", in place of {held.name}" if held and held.name != name else ""
        log(f"ercot {year}: saved {name} ({len(fetched.body):,} bytes){renamed}")


def find_archive_links(html: str) -> dict[int, str]:
    """Year -> file URL, read from the links on ERCOT's archive page.

    The addresses cannot be guessed: each file sits in a folder named after the
    day it was first posted, and the naming changed several times. So they are
    read from the page, by the visible text of each link, and never built here.
    Only years from config.FIRST_YEAR on are looked at. The page also lists
    files from the 1990s in other formats, some of them under one shared title.
    """
    anchors = _Anchors()
    anchors.feed(html)
    links: dict[int, str] = {}
    for href, text in anchors.found:
        # Stripped first: the text of the 2022 link ends in a space. That link is also
        # written without the site (/files/docs/...), which urljoin completes from the
        # page's own address. tests/test_ercot.py keeps both as the page had them.
        match = _ARCHIVE_LINK_TEXT.fullmatch(text.strip())
        if not match or int(match[1]) < config.FIRST_YEAR:
            continue
        year, url = int(match[1]), urljoin(config.ERCOT_ARCHIVE_PAGE, href)
        # Called for its refusal only: a link that is not plainly a yearly file on ERCOT's
        # site stops the run here, before anything is asked of it.
        _archive_file_name(url)
        # The same link twice is one link; two different files for one year are refused.
        if links.setdefault(year, url) != url:
            raise DownloadError(f"the ERCOT archive page links two different files for {year}")
    return links


def download_weather(
    years: Iterable[int], *, force: bool, client: Client, log: Callable[[str], None] = print
) -> None:
    """Fetch one weather file per year, skipping years that are already complete on disk.

    Open-Meteo says in a small metadata file how far ERA5 reaches. A year that
    was fetched before ERA5 had all of it stops short of 31 December (the
    request ends on the last day ERA5 had), or ends in nulls, so it is fetched
    again on every run until it is whole. After that it is never asked for again,
    unless config now asks for something else (another model, a moved point, a
    new variable): then the year is fetched again, so that no year is left
    from another source than the others.
    """
    log(
        "weather: Weather data by Open-Meteo.com, licensed CC BY 4.0 "
        f"({config.OPEN_METEO_LICENCE_URL}); the free API is for non-commercial use "
        f"({config.OPEN_METEO_TERMS_URL})."
    )
    # The metadata is asked for on every run and never stored; only its data_end_time is
    # used. The hour before that end is the last one ERA5 has, and its day, in UTC, is the
    # last day to ask for.
    meta = client.get(config.OPEN_METEO_ERA5_META_URL, pause=config.OPEN_METEO_PAUSE_SECONDS)
    last_day = (_era5_end(meta.body) - timedelta(hours=1)).date()
    log(
        f"weather: ERA5 is published through {last_day}; one request per year, "
        f"{config.OPEN_METEO_PAUSE_SECONDS:.0f} s apart"
    )
    manifest = read_manifest()
    for year in years:
        if year > last_day.year:
            log(f"weather {year}: ERA5 has nothing for this year yet")
            continue
        folder = config.RAW_WEATHER_DIR / str(year)
        url = weather_url(year, last_day)
        cached = None if force else _cached(folder, manifest)
        if cached and weather.covers_whole_year(_read(cached[0]), year):
            # For a whole year the request never changes, unless config does.
            if cached[1].get("url") == url:
                log(f"weather {year}: already on disk and complete")
                continue
            log(
                f"weather {year}: the copy on disk was asked for with other settings than "
                "config gives now; fetching it again"
            )
        fetched = _fetch_file(
            client,
            url,
            pause=config.OPEN_METEO_PAUSE_SECONDS,
            check=lambda body, year=year: weather.parse_year(body, year, f"answer for {year}"),
        )
        _store(fetched, folder, config.WEATHER_RAW_NAME, manifest)
        through = min(date(year, 12, 31), last_day)
        log(f"weather {year}: saved through {through} ({len(fetched.body):,} bytes)")


def weather_url(year: int, last_day: date) -> str:
    """The one request that returns a year of hourly ERA5 for all four county points.

    Three parameters matter more than they look:
    models pins ERA5, because the default silently switches model in 2017;
    timezone=GMT gives UTC stamps, the only choice that survives daylight saving;
    the unit parameters match the units promised by the processed column names.
    The year stops at `last_day`, the last day ERA5 has anything for.

    start_date and end_date are days of UTC, as timezone=GMT makes them: the
    answer runs from 00:00 UTC on 1 January to 23:00 UTC on end_date.
    download_weather compares this address, as text, with the one in the
    manifest, so any change to it (a parameter, their order, the way a number
    is written) fetches every year again. safe=',' leaves the commas of the
    lists as they are, not written as %2C.
    """
    params = {
        "latitude": ",".join(str(county.lat) for county in config.COUNTIES),
        "longitude": ",".join(str(county.lon) for county in config.COUNTIES),
        "start_date": date(year, 1, 1).isoformat(),
        "end_date": min(date(year, 12, 31), last_day).isoformat(),
        "hourly": ",".join(config.WEATHER_VARIABLES),
        "models": config.OPEN_METEO_MODEL,
        "timezone": "GMT",
        "timeformat": "iso8601",
        "temperature_unit": "celsius",
        "wind_speed_unit": "ms",
        "precipitation_unit": "mm",
    }
    return f"{config.OPEN_METEO_ARCHIVE_URL}?{urlencode(params, safe=',')}"


def download_census(*, force: bool, client: Client, log: Callable[[str], None] = print) -> None:
    """Fetch the two county population files, unless they are already on disk.

    They are fixed publications: they only change when config names a newer vintage.
    A copy counts as on disk if it is intact (its bytes have the hash that the
    manifest recorded) and came from the address config gives now. It is then
    not asked for at all, not even with a conditional request. A new address in
    config fetches the file again, and the new file takes the place of the copy
    that the manifest lists in that folder (_store).
    """
    manifest = read_manifest()
    for url, folder, name, parse in (
        (
            config.CENSUS_COUNTY_2010S_URL,
            config.RAW_CENSUS_2010S_DIR,
            population.INTERCENSAL_FILE,
            population.parse_intercensal,
        ),
        (
            config.CENSUS_COUNTY_2020S_URL,
            config.RAW_CENSUS_2020S_DIR,
            population.VINTAGE_FILE,
            population.parse_vintage,
        ),
    ):
        cached = None if force else _cached(folder, manifest)
        if cached and cached[1].get("url") == url:
            log(f"census: already on disk ({name})")
            continue
        fetched = _fetch_file(client, url, pause=config.CENSUS_PAUSE_SECONDS, check=parse)
        _store(fetched, folder, name, manifest)
        log(f"census: saved {name} ({len(fetched.body):,} bytes)")


def download_eia(
    years: Iterable[int], *, force: bool, client: Client, log: Callable[[str], None] = print
) -> None:
    """Fetch EIA's half-year files of the operational series for the half-years of `years`.

    EIA writes every file anew each day, and fills in the newest days late, so the
    two newest half-years on its file list are asked for on every run (with the
    copy's ETag, which saves a download only if the file has not been rewritten
    since). An older half-year is not asked for again once its copy on disk is
    final: intact, from the same address, with a value in the half-year's last
    hour (23:00 Central time on 30 June or 31 December). A copy without one is
    fetched again. EIA's later revisions of a final half-year are fetched only
    with `force` (`--force --years YEAR`).

    Every file that arrives is read in full before it is stored (see
    _check_half_year): every half-year but the newest on the list must run to
    its last hour. While the one before the newest does not, the run stops there
    and says that EIA has not finished it, whether the file arrived or the server
    called the copy on disk unchanged.

    EIA serves only the current copy of each file, so values lost from data/raw
    could not be fetched again: unless `force` is set, a new copy never replaces
    one with more values, or with a later last value. The new copy takes the
    place of the one in the half-year's folder, under whichever of the two names
    that one had, as download_ercot does. Any other file in that folder is left
    alone, and the run says that it is there: `uv run dfwload compare` refuses a
    half-year folder that holds more than its one file.
    """
    years = sorted(year for year in years if year >= config.EIA_FIRST_YEAR)
    if not years:
        log(
            f"eia: EIA-930 has no North Central values before {config.EIA_FIRST_YEAR}; "
            "nothing to fetch"
        )
        return
    now = datetime.now(UTC)
    log(
        "eia: the operational series comes from www.eia.gov (EIA-930). EIA's data are in the "
        'public domain; EIA asks to be acknowledged with a date, such as "Source: U.S. Energy '
        f'Information Administration ({_MONTHS[now.month - 1]} {now.year})" '
        f"({config.EIA_TERMS_URL})."
    )
    # The list is asked for on every run and never stored: data/raw holds no copy of it.
    listing = _fetch_file(
        client, config.EIA_FILE_LIST_URL, pause=config.EIA_PAUSE_SECONDS, check=eia.parse_file_list
    )
    listed = eia.parse_file_list(listing.body)  # checked a moment ago, now used
    newest = listed[-1]
    newest_label = f"{newest[0]}_{newest[1]}"
    log(f"eia: EIA's file list names half-year files up to {newest_label}")
    manifest = read_manifest()
    for year in years:
        for half in eia.HALVES:
            label = f"eia {year}_{half}"
            if (year, half) > newest:
                log(f"{label}: not published yet (the newest file listed is {newest_label})")
                continue
            if (year, half) not in listed:
                raise DownloadError(f"{label}: EIA's file list has no file for this half-year")
            name = eia.file_name(year, half)
            folder = config.RAW_EIA_DIR / f"{year}_{half}"
            url = config.EIA_SIX_MONTH_FILES_URL + name  # never a name taken from the list
            cached = None if force else _cached(folder, manifest)
            same_url = bool(cached) and cached[1].get("url") == url
            if (
                same_url
                and (year, half) not in listed[-2:]
                and eia.covers_half_year(_read(cached[0]), year, half)
            ):
                log(f"{label}: already on disk and final ({cached[0].name})")
                _note_other_files(folder, cached[0].name, label, log)
                continue
            check = functools.partial(
                _check_half_year, year=year, half=half, name=name, listed=listed
            )
            fetched = _fetch_file(
                client,
                url,
                pause=config.EIA_PAUSE_SECONDS,
                check=check,
                known=cached[1] if same_url else None,
                keep_gzip=True,
                max_bytes=config.EIA_MAX_DOWNLOAD_BYTES,
            )
            if fetched is None:
                if (year, half) in listed[-2:-1]:
                    # EIA's copy is still the one on disk. That one may have been saved while
                    # this was the newest half-year, and so stop early. If it does, the run
                    # stops here as it does on a new copy that stops early (_check_half_year).
                    # Anything else the reader may refuse in the copy is for it to say.
                    try:
                        check(_read(cached[0]))
                    except eia.EIAError:
                        pass
                log(f"{label}: unchanged on the server ({cached[0].name})")
                _note_other_files(folder, cached[0].name, label, log)
                continue
            gzipped = fetched.body.startswith(_GZIP_MAGIC)
            if gzipped != (fetched.content_encoding == "gzip"):
                said = "does not say" if gzipped else "says"
                raise DownloadError(
                    f"{url}: the answer {said} it is gzip-compressed, but its body "
                    f"{'is' if gzipped else 'is not'}. Stopped; nothing was saved."
                )
            stored = name + ".gz" if gzipped else name
            # The copy in the folder: the one the manifest vouches for, else the only file
            # there, else one under either name (first the one about to be overwritten).
            held = cached[0] if cached else _only_file(folder)
            if held is None:
                named = [folder / stored, folder / (name if gzipped else name + ".gz")]
                held = next((path for path in named if path.is_file()), None)
            values = check(fetched.body)  # the same bytes passed the check a moment ago
            if held is not None and not force:
                _check_not_fewer(values, held, year=year, half=half, label=label)
            _store(fetched, folder, stored, manifest, replaces=held)
            renamed = f", in place of {held.name}" if held and held.name != stored else ""
            log(
                f"{label}: saved {stored} ({len(fetched.body):,} bytes as sent; "
                f"{_values_through(values)}){renamed}"
            )
            _note_other_files(folder, stored, label, log)


def read_manifest() -> dict[str, dict]:
    """What has been downloaded so far: {path under data/raw: details of that fetch}.

    A manifest that cannot be read stops the run instead of counting as empty: an
    empty one would quietly fetch every file again. A damaged one is to be deleted,
    and the message says so. One that the system will not let be read may be whole:
    it is read through _read, whose message says to close the program that has it
    open.
    """
    if not config.MANIFEST_JSON.is_file():
        return {}
    try:
        manifest = json.loads(_read(config.MANIFEST_JSON).decode("utf-8"))
    except ValueError as exc:  # bytes that are not UTF-8 raise one too
        raise DownloadError(
            f"{config.MANIFEST_JSON}: not valid JSON ({exc}); {_START_AFRESH}"
        ) from exc
    if not isinstance(manifest, dict):
        raise DownloadError(f"{config.MANIFEST_JSON}: expected one entry per file; {_START_AFRESH}")
    for key, entry in manifest.items():
        if not isinstance(entry, dict):
            raise DownloadError(
                f"{config.MANIFEST_JSON}: the entry for {key!r} is not an object; {_START_AFRESH}"
            )
    return manifest


class _Anchors(HTMLParser):
    """Collect the address and the visible text of every link on a page.

    The text of a link is all the text inside it, that of nested tags included,
    with character references such as &amp; already turned into characters. A
    link without an href is passed over.
    """

    def __init__(self) -> None:
        super().__init__()
        self.found: list[tuple[str, str]] = []
        self._href: str | None = None
        self._text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            self._href = dict(attrs).get("href")
            self._text = []

    def handle_data(self, data: str) -> None:
        if self._href is not None:
            self._text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._href is not None:
            self.found.append((self._href, "".join(self._text)))
            self._href = None


def _archive_file_name(url: str) -> str:
    """The name to store an ERCOT file under; refuses a link that is not plainly such a file.

    The link comes out of a web page, so before it is requested or used in a
    path it must be an https address on ERCOT's own site with an ordinary name.
    """
    link, home = urlsplit(url), urlsplit(config.ERCOT_ARCHIVE_PAGE)
    name = link.path.rsplit("/", 1)[-1]
    on_site = (link.scheme, link.netloc) == (home.scheme, home.netloc) and not link.query
    if not on_site or not _ARCHIVE_FILE_NAME.fullmatch(name):
        raise DownloadError(
            f"the ERCOT archive page links to {url!r}, which is not a yearly file on that site"
        )
    return name


def _check_yearly_file(
    payload: bytes, *, year: int, name: str, complete: bool, held: Path | None
) -> None:
    """Read a downloaded yearly file in full; raise if it should not be stored.

    The file is read by the parser and under the rule the build uses:
    `complete` is true for every year but the newest on the archive page, and
    such a year must hold all of its hours. A file the build would refuse
    raises an ArchiveError here, so it never reaches the disk.

    `held` is the copy of that year already on disk, if there is one. The file
    of the current year grows by a month at a time, so a new one with fewer
    hours than the copy on disk is not an update. The download then stops with
    a DownloadError and leaves the copy alone. So it does when the system will
    not let the copy be read: it may be whole, and the program that holds it
    may let go of it before the new file would take its place.
    """
    rows = len(ercot.parse_file(payload, year, name, complete=complete))
    if held is None:
        return
    on_disk = _read(held)
    try:
        rows_held = len(ercot.parse_file(on_disk, year, held.name, complete=False))
    except ercot.ArchiveError:
        return  # a copy that the parser refuses has nothing to lose
    if rows < rows_held:
        raise DownloadError(
            f"ercot {year}: the file on the server has {rows:,} hourly rows, but the copy on "
            f"disk ({held.name}) has {rows_held:,}. The local copy was kept. To take the "
            f"shorter file anyway, run `uv run dfwload download --only ercot --years {year} "
            "--force`."
        )


def _era5_end(meta: bytes) -> datetime:
    """The instant up to which ERA5 is published: the first hour that is NOT there yet.

    data_end_time is a number of seconds since 1 January 1970 00:00 UTC; the
    result is in UTC.
    """
    try:
        return datetime.fromtimestamp(json.loads(meta)["data_end_time"], tz=UTC)
    # Not JSON, or NaN (ValueError); no data_end_time (KeyError); not an object, or not a
    # number (TypeError); a time outside what this computer can hold (OverflowError, OSError).
    except (ValueError, KeyError, TypeError, OverflowError, OSError) as exc:
        raise DownloadError(
            f"{config.OPEN_METEO_ERA5_META_URL}: no usable data_end_time ({exc!r})"
        ) from exc


def _check_half_year(
    payload: bytes, *, year: int, half: str, name: str, listed: list[tuple[int, str]]
) -> pd.Series:
    """Read a downloaded half-year file in full; raise if it should not be stored.

    The file is read by the parser and under the rule that `uv run dfwload
    compare` uses: every half-year but the newest on EIA's list (`listed`) must
    run to its last hour. A file the reader would refuse raises an EIAError
    here, so it never reaches the disk. The result is North Central's series,
    as eia.parse_half_year gives it.

    One file that stops early is not wrong, only early. EIA fills in the newest
    days late, so its list may name a new half-year before the rows of the one
    before it have reached that half-year's last hour. That file is EIA's to
    finish: the download then stops with a DownloadError that says so, and to
    come back in a day or two. download_eia asks the same of the copy on disk
    when EIA's server says that the file has not changed since it was saved.
    """
    newest = listed[-1]
    try:
        return eia.parse_half_year(payload, year, half, name, complete=(year, half) < newest)
    except eia.EIAError:
        if (year, half) not in listed[-2:-1]:  # all but the one before the newest, if any
            raise
    # Read as the newest file is read, this one shows whether stopping early is all that is
    # wrong with it: anything else raises the EIAError again.
    rows = eia.parse_half_year(payload, year, half, name, complete=False)
    if rows.empty:
        reach = "it has no row for North Central"
    else:
        last = rows.index[-1].tz_convert(config.LOCAL_TZ)
        reach = f"North Central's rows stop at the hour starting {last:%Y-%m-%d %H:%M %Z}"
    raise DownloadError(
        f"eia {year}_{half}: EIA's file list already names {newest[0]}_{newest[1]}, but EIA "
        f"has not finished {year}_{half} yet: {reach}. Nothing was saved. Run the same command "
        "again in a day or two."
    )


def _check_not_fewer(values: pd.Series, held: Path, *, year: int, half: str, label: str) -> None:
    """Raise unless a new half-year file has as many values as the copy on disk, and as late.

    `values` is the new file as eia.parse_half_year reads it, and `held` the copy
    it would replace. A copy that cannot be parsed has nothing to lose. One that
    the system will not let be read may be whole, so it stops the run (see _read).
    """
    try:
        kept = eia.parse_half_year(_read(held), year, half, held.name, complete=False)
    except eia.EIAError:
        return
    new, old = values.dropna(), kept.dropna()
    if old.empty or (len(new) >= len(old) and new.index[-1] >= old.index[-1]):
        return
    raise DownloadError(
        f"{label}: the file on the server has {_values_and_last(new)}, but the copy on disk "
        f"({held.name}) has {_values_and_last(old)}. The local copy was kept. To take the file "
        f"anyway, run `uv run dfwload download --only eia --years {year} --force`."
    )


def _values_and_last(values: pd.Series) -> str:
    """How many values a series of North Central values holds, and the hour of the last."""
    if values.empty:
        return "no North Central value"
    last = values.index[-1].tz_convert(config.LOCAL_TZ)
    return (
        f"{len(values):,} North Central value{'s' if len(values) > 1 else ''}, the last for "
        f"the hour starting {last:%Y-%m-%d %H:%M %Z}"
    )


def _values_through(values: pd.Series) -> str:
    """The local day of the last North Central value in a half-year, for the log."""
    present = values.dropna()
    if present.empty:
        return "no North Central values yet"
    return f"North Central values through {present.index[-1].tz_convert(config.LOCAL_TZ):%Y-%m-%d}"


def _note_other_files(folder: Path, copy: str, label: str, log: Callable[[str], None]) -> None:
    """Say so when a half-year folder holds files besides its copy, the file named `copy`.

    The downloader leaves such files alone (see _store), and the reader refuses a
    folder that holds them. Without this line the download would end well and
    only the next `uv run dfwload compare` would say that something is wrong.

    On Windows a file is found whatever the capital letters in the name it is asked
    for by. So the copy may be in the folder as, say, ...CSV.GZ and still be the
    file that the manifest lists as ...csv.gz. That file is the copy, not a file
    beside it: the line then says to rename it, which is what the reader asks for,
    as the reader goes by the name exactly as it is written.
    """
    names = sorted(path.name for path in folder.iterdir() if path.is_file())
    found = None  # the copy under a name that differs from `copy` in capital letters only
    if copy not in names:
        found = next((name for name in names if name.lower() == copy.lower()), None)
    if found is not None:
        log(f"{label}: rename {found} to {copy} (the capital letters in its name matter)")
    others = [name for name in names if name not in (copy, found)]
    if not others:
        return
    named = ", ".join(others[:5]) + (f" and {len(others) - 5:,} more" if len(others) > 5 else "")
    log(
        f"{label}: {folder} also holds {named}; `uv run dfwload compare` refuses the folder "
        f"until only {copy} is left in it"
    )


def _fetch_file(
    client: Client,
    url: str,
    *,
    pause: float,
    check: Callable[[bytes], object],
    known: dict | None = None,
    keep_gzip: bool = False,
    max_bytes: int | None = None,
) -> Fetched | None:
    """GET a data file and make sure it is one before anything is stored.

    `check` is the parser that will read the file later. It raises a ValueError
    if the bytes are not what it expects, and then nothing is saved. A check
    that has a reason of its own to stop raises DownloadError, which is passed
    on as it is. `keep_gzip` and `max_bytes` go to Client.get; a body kept
    gzip-compressed is unpacked a little, in memory, to look for a web page.
    """
    # Passed on only when used, so that a stand-in for Client.get written for the
    # first three sources, which knows neither option, still serves them.
    options: dict = {"keep_gzip": True} if keep_gzip else {}
    if max_bytes is not None:
        options["max_bytes"] = max_bytes
    fetched = client.get(url, pause=pause, known=known, **options)
    if fetched is None:
        return None
    if fetched.content_encoding == "gzip":
        # wbits=31 reads the gzip format. At most 65,536 bytes of the body go in and at most
        # _SNIFFED_BYTES come out: the start of the file, not the whole of it.
        try:
            start = zlib.decompressobj(wbits=31).decompress(fetched.body[:65536], _SNIFFED_BYTES)
        except zlib.error as exc:
            raise DownloadError(
                f"{url}: the answer says it is gzip-compressed, but its body is not gzip "
                f"({exc}). Stopped; nothing was saved."
            ) from exc
    else:
        start = fetched.body[:_SNIFFED_BYTES]
    # A web page may start with a byte order mark, and with blank lines.
    start = start.removeprefix(_UTF8_BOM).lstrip().lower()
    if "html" in fetched.content_type.lower() or start.startswith((b"<!doctype html", b"<html")):
        raise DownloadError(
            f"{url}: the site sent a web page instead of the file. That usually means a block, "
            "a bot check or a regional restriction. Stopped; nothing was saved or retried."
        )
    try:
        check(fetched.body)
    except ValueError as exc:
        raise DownloadError(f"{url}: not the file expected ({exc}). Nothing was saved.") from exc
    return fetched


def _refusal(url: str, response: requests.Response) -> str:
    """Describe an answer that is not the file, in a form that is safe to print."""
    try:
        start = next(response.iter_content(300), b"").decode("ascii", errors="replace")
    except (requests.RequestException, urllib3.exceptions.HTTPError):
        # The body cannot be read: it says it is gzip-compressed and is not, say, or the
        # connection broke. The status still says what happened, so it is reported.
        said = "(a body that could not be read)"
    else:
        printable = "".join(ch if ch.isascii() and ch.isprintable() else " " for ch in start)
        said = repr(" ".join(printable.split()))
    location = response.headers.get("Location")
    redirect = f" It points to {location!r}; redirects are not followed." if location else ""
    return (
        f"{url}: HTTP {response.status_code} {response.reason}.{redirect} "
        f"Stopped without retrying. The server said: {said}"
    )


def _read_capped(chunks: Iterable[bytes], url: str, max_bytes: int) -> bytes:
    """Read the body, giving up once it is far larger than any file this project expects."""
    body = bytearray()
    for chunk in chunks:
        body += chunk
        if len(body) > max_bytes:
            raise DownloadError(f"{url}: more than {max_bytes:,} bytes, so not the file expected")
    return bytes(body)


def _key(path: Path) -> str:
    """How a raw file is named in the manifest: its path under data/raw, with forward slashes."""
    return path.relative_to(config.RAW_DIR).as_posix()


def _cached(folder: Path, manifest: dict[str, dict]) -> tuple[Path, dict] | None:
    """The file already held in `folder` with its manifest entry, if it is still intact.

    Intact means the bytes on disk still have the hash recorded when they were
    fetched. A file that was cut short, edited or put there by hand does not
    count, and is fetched again.
    """
    for key, entry in manifest.items():
        path = config.RAW_DIR / key
        if path.parent == folder and path.is_file():
            if hashlib.sha256(_read(path)).hexdigest() == entry.get("sha256"):
                return path, entry
    return None


def _read(path: Path) -> bytes:
    """The bytes of a copy in data/raw; one the system will not let be read stops the run.

    On Windows that is a file which another program holds open without sharing
    it. Such a copy may be whole, so it counts neither as missing nor as damaged.
    The manifest is read through here as well, for the same reason.
    """
    try:
        return path.read_bytes()
    except OSError as exc:
        raise DownloadError(
            f"{path} could not be read ({exc.strerror or exc}); another program may have it "
            "open. Close it and run the same command again."
        ) from exc


def _only_file(folder: Path) -> Path | None:
    """The file in `folder` if it holds exactly one, which is the copy the build would read.

    Unlike _cached this does not ask the manifest, so it also finds a file that
    was copied into data/raw by hand. A folder with several files gives None:
    which of them is the copy is not for the downloader to guess.
    """
    files = [path for path in folder.iterdir() if path.is_file()] if folder.is_dir() else []
    return files[0] if len(files) == 1 else None


def _store(
    fetched: Fetched,
    folder: Path,
    name: str,
    manifest: dict[str, dict],
    replaces: Path | None = None,
) -> None:
    """Save `fetched` as folder/name in place of the copy it supersedes, then update the manifest.

    The superseded copy is the earlier download into the same folder (the server
    may have renamed the file since) and `replaces`, the one file the caller
    found in the folder before it asked: the manifest may not list it (a copy
    put there by hand, or one whose manifest was lost), and left beside the new
    file under another name it would make the build refuse the folder. Other
    files in the folder are left alone, for a person to sort out.

    Nothing is ever half written. The new file takes its place in one step (see
    _replace), the superseded copy is deleted only after that, and the manifest
    is rewritten last, also in one step. So an interruption at any point leaves
    the old copy or the new one in the folder, and a readable manifest. In the
    instant between the first two steps both copies are there if their names
    differ, and the build then refuses the folder by name; it never finds the
    folder empty and quietly builds without that year. The manifest is written
    after every file, so an interrupted run loses nothing that was already saved.

    On Windows a file that another program has open can be neither replaced nor
    deleted. If the new file cannot take its place (or cannot be written at all,
    as on a full disk), the run stops and nothing has changed. If it can but a
    superseded copy cannot be deleted, the manifest is still rewritten, to list
    the new file, and then the run stops and names the copy to delete by hand.
    If it is the manifest that cannot be rewritten, for either reason, the run
    stops with the new file in place: the same command, run again, fetches that
    file once more and then lists it.
    """
    target = folder / name
    try:
        _replace(target, fetched.body)
    except OSError as exc:
        raise DownloadError(
            f"{target} could not be saved ({exc.strerror or exc}); another program may have it "
            "open, or the disk may be full. Close the program or free some space, and run the "
            "same command again. The copy on disk is unchanged."
        ) from exc
    superseded = []
    for key in [key for key in manifest if (config.RAW_DIR / key).parent == folder]:
        if config.RAW_DIR / key != target:
            superseded.append(config.RAW_DIR / key)
        del manifest[key]
    if replaces is not None and replaces != target and replaces not in superseded:
        superseded.append(replaces)
    left = []
    for path in superseded:
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            left.append(f"{path.name} ({exc.strerror or exc})")

    entry = {
        "url": fetched.url,
        "fetched_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bytes": len(fetched.body),
        "sha256": hashlib.sha256(fetched.body).hexdigest(),
    }
    if fetched.last_modified:
        entry["last_modified"] = fetched.last_modified
    if fetched.etag:
        entry["etag"] = fetched.etag
    if fetched.content_encoding:
        entry["content_encoding"] = fetched.content_encoding
    manifest[_key(target)] = entry
    try:
        _replace(
            config.MANIFEST_JSON, (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
        )
    except OSError as exc:
        raise DownloadError(
            f"{name} was saved, but {config.MANIFEST_JSON} could not be rewritten "
            f"({exc.strerror or exc}); another program may have it open, or the disk may be "
            "full. Close the program or free some space, and run the same command again."
        ) from exc
    if left:
        raise DownloadError(
            f"{name} was saved in {folder}, but the copy it replaces could not be deleted: "
            f"{', '.join(left)}. Another program may have it open. Close it and delete the copy "
            "by hand: a folder that holds two copies is refused when it is read."
        )


def _replace(path: Path, body: bytes) -> None:
    """Put `body` at `path` in one step: an interruption leaves the old file or the new one.

    The bytes are written to data/raw/.partial first, outside every year folder,
    so that neither the build nor the downloader ever counts a half-written file.
    os.replace then moves the finished file over `path`, which within one volume
    happens at once.
    """
    partial = config.RAW_DIR / _PARTIAL / path.name
    partial.parent.mkdir(parents=True, exist_ok=True)
    try:
        partial.write_bytes(body)
        path.parent.mkdir(parents=True, exist_ok=True)
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)
