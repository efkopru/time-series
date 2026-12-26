# Copyright (c) 2026 Esad Kopru
# SPDX-License-Identifier: MIT
"""Fetching EIA's half-year files: the client's gzip path, what is kept and what is refused.

Nothing here touches the network. The client runs on a fake site whose answers pass
through urllib3 as a real download's would, so Content-Encoding and Content-Length
are handled by the same code. The half-year files are synthetic and small, written
the way EIA writes them; North Central's value in hour number i is 10000 + i.

What is pinned, in dfwload.download: the HTTP client (Client.get), on the path that
keeps a body gzip-compressed as sent, which only EIA's half-year files take, with
its limits on size and its refusals; download_eia, from the file list to the
manifest entry: what it asks for on a first run and on later ones, what it keeps,
what it refuses, and what an interruption or a locked or full disk leaves behind;
read_manifest; and which sources download_all fetches. eia.read_operational then
reads what was saved, as `uv run dfwload compare` does. DETAILS.md gives the
background under "Extending the comparison with EIA's data", "When a site says no",
"Interrupting a command" and, for the notice about EIA's terms, "Sources, licences
and attribution".

Nothing in data/ is read or written. The fixture `raw` points config at pytest's
temporary folder, the fake site is mounted for https:// on the client's own
session, and tests/conftest.py fails any request that would reach the network. One
test is skipped where the file system tells names apart by their capital letters,
as most Linux file systems do; on Windows it runs. To run this file alone:

    uv run pytest tests/test_download_eia.py

Copied from EIA: the first line of a half-year file (HEADER), as every file in
data/raw/eia has it, and the form of its rows and times; the header of EIA's file
list (LIST_HEADER) and the form of its rows, as the list was on 4 December 2026;
and what EIA's server sent with a file that day: Content-Type
application/octet-stream, an ETag in its own form, Content-Encoding gzip for a
client that accepts it, and a Last-Modified date (LAST_MODIFIED). Made up: the
values, and that a file holds only ERCOT's Coast and North Central, where EIA's
hold every sub-region of eight to ten balancing authorities. The dates in the
expected lines follow from the hour counts: hour number i of a half-year starts i
hours after 00:00 Central time on 1 January or 1 July, so the 100 hours of
2026_Jul_Dec that usual() serves end with the hour starting 03:00 CDT on 5 July.
The sizes in them are those of the bytes the fake site sent.
"""

from __future__ import annotations

import errno
import functools
import gzip
import hashlib
import io
import itertools
import json
import os
import random
import re
import shutil
from datetime import UTC, datetime, time, timedelta
from pathlib import Path
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import pytest
import requests
import urllib3

from dfwload import config, download, eia

# Any warning fails the test that triggers it.
pytestmark = pytest.mark.filterwarnings("error")

# The Last-Modified date that EIA's server sent on 4 December 2026 with its file list and
# with EIA930_SUBREGION_2026_Jul_Dec.csv. data/raw/manifest.json no longer shows it: that
# file was fetched again on 5 December 2026 (Last-Modified Sat, 05 Dec 2026 15:42:19 GMT).
# The fake site sends it with every file; it only has to come back unchanged, in the
# test's manifest and as If-Modified-Since.
LAST_MODIFIED = "Thu, 03 Dec 2026 15:43:02 GMT"
# The words that HTTP puts after these status codes; the fake site says "Not OK" for others.
REASONS = {200: "OK", 304: "Not Modified", 403: "Forbidden"}


# --- a web site in place of the network --------------------------------------------------------


class Body(io.BytesIO):
    """A body on the wire that counts how often it was read."""

    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.reads = 0

    def read(self, *args):
        self.reads += 1
        return super().read(*args)

    def read1(self, *args):
        self.reads += 1
        return super().read1(*args)

    def readinto(self, buffer):
        self.reads += 1
        return super().readinto(buffer)


class Site(requests.adapters.BaseAdapter):
    """Answers by address, through urllib3, and keeps every request it was sent.

    An answer is (status, headers, body), the body exactly as it would travel.
    urllib3 gets it as it gets a real one, so its own code undoes or keeps the
    compression and checks Content-Length. Like EIA's server, the site answers
    304 with no body to a request that carries the ETag of the current answer.
    """

    def __init__(self, answers: dict[str, tuple[int, dict[str, str], bytes]]) -> None:
        super().__init__()
        self.answers = dict(answers)
        self.sent: list[requests.PreparedRequest] = []
        self.bodies: list[Body] = []

    def send(self, request, **kwargs):
        self.sent.append(request)
        if request.url not in self.answers:
            pytest.fail(f"the fake site was asked for an address it does not know: {request.url}")
        status, headers, body = self.answers[request.url]
        etag = headers.get("ETag")
        if status == 200 and etag and request.headers.get("If-None-Match") == etag:
            status, headers, body = 304, {"ETag": etag}, b""
        stream = Body(body)
        self.bodies.append(stream)
        raw = urllib3.response.HTTPResponse(
            body=stream,
            headers=headers,
            status=status,
            reason=REASONS.get(status, "Not OK"),
            preload_content=False,
            decode_content=False,
        )
        response = requests.Response()
        response.status_code = status
        response.reason = raw.reason
        response.headers.update(raw.headers)
        response.raw = raw
        response.url = request.url
        response.request = request
        return response

    def close(self):
        """Nothing to close: the fake site opens no connection."""
        pass

    def asked(self) -> list[tuple[str, str | None]]:
        """Every address asked for, with the ETag sent along (None when there was none)."""
        return [(request.url, request.headers.get("If-None-Match")) for request in self.sent]


def client_on(site: Site) -> tuple[download.Client, list[float]]:
    """A real download.Client on `site`, with a sleep that only notes how long it would wait."""
    session = requests.Session()
    session.mount("https://", site)
    waits: list[float] = []
    return download.Client(session=session, sleep=waits.append), waits


@functools.cache
def gz(data: bytes) -> bytes:
    """`data` gzip-compressed, with a time of 0 in the gzip header as in EIA's own files.

    So the same data gives the same bytes on every run. Cached, as the same half-year is
    compressed again and again.
    """
    return gzip.compress(data, mtime=0)


def answer(wire: bytes, coding: str | None = "gzip") -> tuple[int, dict[str, str], bytes]:
    """A 200 with the headers EIA sends along; `wire` is the body exactly as it travels.

    The ETag has the form of EIA's, hexadecimal digits and then :0 (see the etag entries
    in data/raw/manifest.json), and is made from the body, so that another body gets
    another ETag. `coding` is the Content-Encoding, or None for no such header.
    """
    headers = {
        "Content-Type": "application/octet-stream",
        "Last-Modified": LAST_MODIFIED,
        "ETag": f'"{hashlib.sha256(wire).hexdigest()[:14]}:0"',
        "Content-Length": str(len(wire)),
    }
    if coding is not None:
        headers["Content-Encoding"] = coding
    return 200, headers, wire


def gzipped(data: bytes) -> tuple[int, dict[str, str], bytes]:
    """A file as EIA sends it to a client that accepts gzip."""
    return answer(gz(data))


def plain(data: bytes) -> tuple[int, dict[str, str], bytes]:
    """A file sent without compression; the fake site sends EIA's file list this way.

    EIA's own server compresses the list for a client that accepts gzip, as the
    downloader's does, and the client undoes that on arrival (the first test of the
    client below), so the list reads the same either way.
    """
    return answer(data, coding=None)


# --- EIA's files, written here -----------------------------------------------------------------

# US Central time, the zone that config.LOCAL_TZ names. It is named here again, so that the
# times in the made-up files do not pass through the code under test.
CENTRAL = ZoneInfo("America/Chicago")
HOUR = timedelta(hours=1)
# The first line of every half-year file in data/raw/eia, copied from them.
HEADER = (
    '"Balancing Authority","Data Date","Hour Number","Sub-Region","Demand (MW)",'
    '"Local Time at End of Hour","UTC Time at End of Hour"'
)
# The first line of EIA's file list (config.EIA_FILE_LIST_URL), as it was on 4 December 2026.
LIST_HEADER = (
    '"#SURVEY","FILENAME","CONTENT_FILENAME","DESCRIPTION","YEAR","PERIOD","MONTHS",'
    '"LAST_UPDATED","LAST_REVISED"'
)
# The four half-years that usual() serves, oldest first. The fixture `raw` makes 2025 EIA's
# first year, so no earlier half-year is missing from the file list.
LISTED = [(2025, "Jan_Jun"), (2025, "Jul_Dec"), (2026, "Jan_Jun"), (2026, "Jul_Dec")]
# The name of the newest half-year's file; a copy kept gzip-compressed adds .gz to it.
NEWEST = eia.file_name(2026, "Jul_Dec")
OTHER = "EIA930_SUBREGION_2026_Jul_Dec (1).csv.gz"  # what a browser calls a second download


def clock(moment: datetime) -> str:
    """A time as EIA writes it: a 12-hour clock without a leading zero, AM or PM."""
    hour = moment.hour % 12 or 12
    return f"{moment:%m/%d/%Y} {hour}:00:00 {'AM' if moment.hour < 12 else 'PM'}"


def first_hour(year: int, half: str) -> datetime:
    """The UTC start of a half-year: 00:00 Central time on 1 January or 1 July."""
    return datetime(year, 1 if half == "Jan_Jun" else 7, 1, tzinfo=CENTRAL).astimezone(UTC)


def hours_in(year: int, half: str) -> int:
    """How many hours a half-year has, from midnight to midnight in Central time.

    January to June: 181 days of 24 hours less the hour that the clock skips in March,
    which is 4,343 (4,367 in a leap year). July to December: 184 days and the hour that
    comes twice in November, which is 4,417.
    """
    end = datetime(year, 7, 1) if half == "Jan_Jun" else datetime(year + 1, 1, 1)
    return (end.replace(tzinfo=CENTRAL).astimezone(UTC) - first_hour(year, half)) // HOUR


def row(sub_region: str, start: datetime, demand: str) -> str:
    """ERCOT's row for one sub-region in the hour that starts at `start` (UTC).

    As in EIA's files, the Data Date is the local day on which the hour starts, the
    Hour Number counts the hours of that day as they pass, and both times are those of
    the end of the hour, in Central time and in UTC.
    """
    end = start + HOUR
    local_start = start.astimezone(CENTRAL)
    midnight = datetime.combine(local_start.date(), time(0), tzinfo=CENTRAL)
    # Two times in different zones subtract as instants: the hours that really passed.
    number = (start - midnight) // HOUR + 1  # Hour 1 is 00:00 to 01:00 local
    fields = [f"{local_start:%m/%d/%Y}", str(number), sub_region, demand]
    return ",".join(["ERCO", *fields, clock(end.astimezone(CENTRAL)), clock(end)])


@functools.cache
def half_year(
    year: int, half: str, hours: int | None = None, blank: frozenset = frozenset()
) -> bytes:
    """A half-year file with North Central's first `hours` hours (all by default).

    North Central's value is empty in the hours of `blank`. Coast's rows come between.
    Only these two of ERCOT's sub-regions are there, Coast's row first in each hour as
    in EIA's files, so North Central's row for hour number i is on line 3 + 2 * i (the
    header is line 1). Cached: a whole half-year is almost 9,000 lines, and many tests
    ask for the same one.
    """
    start = first_hour(year, half)
    hours = hours_in(year, half) if hours is None else hours
    lines = [HEADER]
    for i in range(hours):
        lines.append(row("COAS", start + i * HOUR, "0"))
        lines.append(row("NCEN", start + i * HOUR, "" if i in blank else str(10000 + i)))
    return ("\n".join(lines) + "\n").encode()


def edited(data: bytes, hour: int, field: int, text: str) -> bytes:
    """A half-year file with one field of North Central's row for hour number `hour` changed.

    The fields of a row are, from 0: the balancing authority, the Data Date, the hour
    number, the sub-region, the demand, and the local and the UTC end of the hour.
    """
    lines = data.decode().split("\n")
    n = [n for n, line in enumerate(lines) if ",NCEN," in line][hour]
    fields = lines[n].split(",")
    fields[field] = text
    lines[n] = ",".join(fields)
    return "\n".join(lines).encode()


def file_list(halves) -> bytes:
    """EIA's file list: a quoted header, then the three kinds of file of every half-year.

    The rows have the form of those on EIA's list of 4 December 2026. Their two time
    stamps are the ones that list gave EIA930_SUBREGION_2019_Jan_Jun.csv, in US Eastern
    time (data/raw/manifest.json has the same instant as that file's Last-Modified). The
    downloader does not read them.
    """
    lines = [LIST_HEADER]
    for year, half in halves:
        for kind in ("BALANCE", "INTERCHANGE", "SUBREGION"):
            name = f"EIA930_{kind}_{year}_{half}.csv"
            period = "1" if half == "Jan_Jun" else "2"
            stamp = "12/03/2026 10:41:28"
            fields = [name, name, kind, str(year), period, half, f"{stamp}.000000", f"{stamp}.000"]
            lines.append(",".join(["EIA-930 OC", *fields]))
    return ("\n".join(lines) + "\n").encode()


def url_of(year: int, half: str) -> str:
    """The address of a half-year's file, built as download_eia builds it."""
    return config.EIA_SIX_MONTH_FILES_URL + eia.file_name(year, half)


def usual() -> dict:
    """The four half-years as EIA sends them: three whole ones, and 100 hours of the newest."""
    return {
        (2025, "Jan_Jun"): gzipped(half_year(2025, "Jan_Jun")),
        (2025, "Jul_Dec"): gzipped(half_year(2025, "Jul_Dec")),
        (2026, "Jan_Jun"): gzipped(half_year(2026, "Jan_Jun")),
        (2026, "Jul_Dec"): gzipped(half_year(2026, "Jul_Dec", 100)),
    }


def eia_site(files: dict) -> Site:
    """EIA's site: its file list, naming the half-years of `files`, and their answers."""
    answers = {config.EIA_FILE_LIST_URL: plain(file_list(sorted(files)))}
    answers.update({url_of(*when): reply for when, reply in files.items()})
    return Site(answers)


@pytest.fixture
def raw(tmp_path, monkeypatch):
    """data/raw in pytest's temporary folder, with EIA's first year moved to 2025.

    Moving the first year keeps the files few. The folder is not made here: the
    downloader makes it when it starts to save a file, so a run that stops before that
    leaves no folder at all.
    """
    folder = tmp_path / "raw"
    monkeypatch.setattr(config, "RAW_DIR", folder)
    monkeypatch.setattr(config, "RAW_EIA_DIR", folder / "eia")
    monkeypatch.setattr(config, "MANIFEST_JSON", folder / "manifest.json")
    monkeypatch.setattr(config, "EIA_FIRST_YEAR", 2025)
    return folder


def run(site: Site, years=(2025, 2026), *, force: bool = False) -> tuple[list[str], list[float]]:
    """download_eia with a real client on `site`: the lines it logged and the waits.

    When the years leave anything to fetch, the first two lines are the notice about
    EIA's terms and the line that says how far EIA's file list reaches.
    """
    client, waits = client_on(site)
    lines: list[str] = []
    download.download_eia(years, force=force, client=client, log=lines.append)
    return lines, waits


def manifest(raw: Path) -> dict:
    """data/raw/manifest.json as it stands, read as JSON."""
    return json.loads((raw / "manifest.json").read_text(encoding="utf-8"))


def key(year: int, half: str, suffix: str = ".gz") -> str:
    """The manifest's name for a half-year's copy: its path under data/raw.

    It ends in .gz, as a copy kept gzip-compressed does, unless `suffix` says otherwise.
    """
    return f"eia/{year}_{half}/{eia.file_name(year, half)}{suffix}"


def in_folder(raw: Path, year: int, half: str) -> list[str]:
    """The names of everything in a half-year's folder, sorted."""
    return sorted(path.name for path in (raw / "eia" / f"{year}_{half}").iterdir())


def put(raw: Path, year: int, half: str, data: bytes, name: str | None = None) -> Path:
    """Put a file into a half-year folder the way a person would: no manifest entry for it."""
    path = raw / "eia" / f"{year}_{half}" / (name or eia.file_name(year, half) + ".gz")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def saved(year: int, half: str, site: Site, through: str, suffix: str = ".gz") -> str:
    """The line logged for a half-year file saved from `site`."""
    size = len(site.answers[url_of(year, half)][2])
    return (
        f"eia {year}_{half}: saved {eia.file_name(year, half)}{suffix} ({size:,} bytes as sent; "
        f"North Central values through {through})"
    )


# --- the client --------------------------------------------------------------------------------

# An address under .example, a name that is kept for examples and that no real site has,
# and some 32 kB of text that compresses well. The client does not read what the text says.
URL = "https://a.example/EIA930_SUBREGION_2026_Jul_Dec.csv"
TEXT = b'"Balancing Authority","Data Date"\n' + b"ERCO,05/27/2019\n" * 2000


def test_the_default_path_still_undoes_gzip_for_the_other_sources():
    site = Site({URL: gzipped(TEXT)})
    client, _ = client_on(site)
    got = client.get(URL, pause=0)
    assert got.body == TEXT and got.content_encoding is None


# HTTP takes the name of a compression in any letter case, and the spaces around a
# header's value are not part of it.
@pytest.mark.parametrize("coding", ["gzip", " GZIP "])
def test_keep_gzip_asks_for_gzip_only_and_returns_the_bytes_as_they_came(coding):
    wire = gz(TEXT)
    site = Site({URL: answer(wire, coding)})
    client, _ = client_on(site)
    # What the manifest would hold for an older copy: made up, a day before LAST_MODIFIED.
    known = {"etag": '"older:0"', "last_modified": "Wed, 02 Dec 2026 15:43:02 GMT"}
    got = client.get(URL, pause=0, known=known, keep_gzip=True)
    assert got == download.Fetched(
        URL, wire, "application/octet-stream", site.answers[URL][1]["ETag"], LAST_MODIFIED, "gzip"
    )
    sent = site.sent[0].headers
    assert sent["Accept-Encoding"] == "gzip"  # not the session's "gzip, deflate"
    assert sent["If-None-Match"] == '"older:0"'
    assert sent["If-Modified-Since"] == "Wed, 02 Dec 2026 15:43:02 GMT"


@pytest.mark.parametrize("coding", [None, "identity", " Identity"])
def test_keep_gzip_takes_an_uncompressed_body_as_it_is(coding):
    site = Site({URL: answer(TEXT, coding)})
    client, _ = client_on(site)
    got = client.get(URL, pause=0, keep_gzip=True)
    assert got.body == TEXT and got.content_encoding is None


# Three other compressions of HTTP, and gzip applied twice.
@pytest.mark.parametrize("coding", ["br", "deflate", "gzip, gzip", "zstd"])
def test_keep_gzip_refuses_any_other_compression_before_reading_the_body(coding):
    site = Site({URL: answer(gz(TEXT), coding)})
    client, _ = client_on(site)
    with pytest.raises(download.DownloadError) as caught:
        client.get(URL, pause=0, keep_gzip=True)
    assert str(caught.value) == (
        f"{URL}: the server compressed the file as {coding!r}, but only gzip, or no compression, "
        "is kept as sent. Stopped; nothing was saved or retried."
    )
    assert site.bodies[0].reads == 0 and len(site.sent) == 1


@pytest.mark.parametrize("keep_gzip", [False, True])
def test_a_body_shorter_than_its_content_length_is_a_failed_request(keep_gzip):
    status, headers, wire = gzipped(TEXT)
    site = Site({URL: (status, {**headers, "Content-Length": str(len(wire) + 100)}, wire)})
    client, _ = client_on(site)
    # urllib3 raises this one itself, on either path: requests does not wrap it on the gzip path.
    failed = r"the request failed \(.*IncompleteRead.*\)\. Not retried\.$"
    with pytest.raises(download.DownloadError, match=failed):
        client.get(URL, pause=0, keep_gzip=keep_gzip)
    assert len(site.sent) == 1


def test_max_bytes_counts_the_bytes_on_the_wire(monkeypatch):
    noise = random.Random(0).randbytes(5000)  # does not compress; the seed fixes the bytes
    small = gz(bytes(100_000))  # about 130 bytes that unpack to 100 kB
    other = "https://a.example/small.csv"
    site = Site({URL: gzipped(noise), other: answer(small)})
    client, _ = client_on(site)
    with pytest.raises(download.DownloadError, match=f"^{re.escape(URL)}: more than 1,000 bytes"):
        client.get(URL, pause=0, keep_gzip=True, max_bytes=1000)
    got = client.get(other, pause=0, keep_gzip=True, max_bytes=1000)
    assert got.body == small and len(small) < 1000
    # Without max_bytes the general limit holds, read when the call is made.
    monkeypatch.setattr(config, "MAX_DOWNLOAD_BYTES", 1000)
    with pytest.raises(download.DownloadError, match="more than 1,000 bytes"):
        client.get(URL, pause=0, keep_gzip=True)


# --- download_eia: what is fetched and how it is kept ------------------------------------------


def test_every_half_year_is_kept_gzip_compressed_exactly_as_sent(raw):
    site = eia_site(usual())
    lines, waits = run(site)
    for year, half in LISTED:
        _, headers, wire = site.answers[url_of(year, half)]
        assert (raw / key(year, half)).read_bytes() == wire
        entry = manifest(raw)[key(year, half)]
        assert entry["url"] == url_of(year, half)
        assert entry["bytes"] == len(wire)
        assert entry["sha256"] == hashlib.sha256(wire).hexdigest()
        assert entry["etag"] == headers["ETag"] and entry["last_modified"] == LAST_MODIFIED
        assert entry["content_encoding"] == "gzip"
    assert list(manifest(raw)) == [key(*when) for when in LISTED]
    assert [request.url for request in site.sent] == [
        config.EIA_FILE_LIST_URL,
        *(url_of(*when) for when in LISTED),
    ]
    assert [request.headers["Accept-Encoding"] for request in site.sent[1:]] == ["gzip"] * 4
    assert config.EIA_PAUSE_SECONDS == 5 and waits == [5] * 4  # 5 s between requests
    assert lines[1:] == [
        "eia: EIA's file list names half-year files up to 2026_Jul_Dec",
        saved(2025, "Jan_Jun", site, "2025-06-30"),
        saved(2025, "Jul_Dec", site, "2025-12-31"),
        saved(2026, "Jan_Jun", site, "2026-06-30"),
        saved(2026, "Jul_Dec", site, "2026-07-05"),  # hour 99 starts at 03:00 on 5 July
    ]
    # The reader takes the files as they were saved.
    series = eia.read_operational(raw / "eia")
    whole = hours_in(2025, "Jan_Jun") + hours_in(2025, "Jul_Dec") + hours_in(2026, "Jan_Jun")
    assert len(series) == whole + 100 and series.notna().all()


@pytest.mark.parametrize("coding", [None, "identity"])
def test_a_file_sent_uncompressed_is_kept_as_it_came_without_gz(raw, coding):
    data = half_year(2026, "Jul_Dec", 100)
    site = eia_site({**usual(), (2026, "Jul_Dec"): answer(data, coding)})
    lines, _ = run(site, [2026])
    assert in_folder(raw, 2026, "Jul_Dec") == [NEWEST]
    assert (raw / key(2026, "Jul_Dec", "")).read_bytes() == data
    entry = manifest(raw)[key(2026, "Jul_Dec", "")]
    assert entry["bytes"] == len(data) and "content_encoding" not in entry
    assert lines[-1] == saved(2026, "Jul_Dec", site, "2026-07-05", suffix="")


def test_the_notice_comes_before_the_first_request_with_the_month_of_the_run(raw, monkeypatch):
    # The run's clock reads 3 February 2027 whatever the day, so the notice names Feb 2027.
    class February(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2027, 2, 3, 12, 0, tzinfo=tz)

    monkeypatch.setattr(download, "datetime", February)
    site = eia_site(usual())
    client, _ = client_on(site)
    seen: list[tuple[int, str]] = []

    def log(line: str) -> None:
        seen.append((len(site.sent), line))

    download.download_eia([2026], force=False, client=client, log=log)
    assert seen[0] == (
        0,
        "eia: the operational series comes from www.eia.gov (EIA-930). EIA's data are in the "
        'public domain; EIA asks to be acknowledged with a date, such as "Source: U.S. Energy '
        f'Information Administration (Feb 2027)" ({config.EIA_TERMS_URL}).',
    )
    assert seen[1] == (1, "eia: EIA's file list names half-year files up to 2026_Jul_Dec")
    assert sum("Source:" in line for _, line in seen) == 1


def test_years_before_2019_are_dropped_and_with_none_left_nothing_is_asked():
    assert config.EIA_FIRST_YEAR == 2019
    site = Site({})  # any request would fail the test
    lines, _ = run(site, [2017, 2018])
    assert lines == ["eia: EIA-930 has no North Central values before 2019; nothing to fetch"]
    assert site.sent == []


def test_only_the_half_years_of_the_years_asked_for_are_fetched(raw):
    site = eia_site(usual())
    lines, _ = run(site, [2027, 2024, 2026])  # 2024 is before the first year: left out
    assert [request.url for request in site.sent] == [
        config.EIA_FILE_LIST_URL,
        url_of(2026, "Jan_Jun"),
        url_of(2026, "Jul_Dec"),
    ]
    assert lines[-2:] == [
        "eia 2027_Jan_Jun: not published yet (the newest file listed is 2026_Jul_Dec)",
        "eia 2027_Jul_Dec: not published yet (the newest file listed is 2026_Jul_Dec)",
    ]
    assert sorted(path.name for path in (raw / "eia").iterdir()) == ["2026_Jan_Jun", "2026_Jul_Dec"]


def test_the_addresses_are_built_from_the_base_in_config_never_taken_from_the_list(
    raw, monkeypatch
):
    base = "https://mirror.example/eia/sixMonthFiles/"
    monkeypatch.setattr(config, "EIA_SIX_MONTH_FILES_URL", base)
    monkeypatch.setattr(config, "EIA_FILE_LIST_URL", base + "EIA930_File_List_Meta.csv")
    site = eia_site(usual())
    listing = site.answers[config.EIA_FILE_LIST_URL][2]
    # The list's CONTENT_FILENAME is not read: an address there is never asked for.
    name = b"EIA930_SUBREGION_2026_Jan_Jun.csv"
    elsewhere = listing.replace(b"," + name + b"," + name, b"," + name + b",https://x.example/f")
    assert elsewhere != listing
    site.answers[config.EIA_FILE_LIST_URL] = plain(elsewhere)
    run(site, [2026])
    assert [request.url for request in site.sent] == [
        base + "EIA930_File_List_Meta.csv",
        base + "EIA930_SUBREGION_2026_Jan_Jun.csv",
        base + "EIA930_SUBREGION_2026_Jul_Dec.csv",
    ]
    assert {entry["url"] for entry in manifest(raw).values()} == {
        base + "EIA930_SUBREGION_2026_Jan_Jun.csv",
        base + "EIA930_SUBREGION_2026_Jul_Dec.csv",
    }


# --- download_eia: what is refused -------------------------------------------------------------


def test_a_file_list_with_an_odd_name_is_refused_before_any_file_is_asked_for(raw):
    site = eia_site(usual())
    listing = site.answers[config.EIA_FILE_LIST_URL][2]
    name = b",EIA930_SUBREGION_2026_Jan_Jun.csv,"
    odd = listing.replace(name, b",../EIA930_SUBREGION_2026_Jan_Jun.csv,", 1)
    assert odd != listing
    site.answers[config.EIA_FILE_LIST_URL] = plain(odd)
    with pytest.raises(download.DownloadError) as caught:
        run(site)
    message = str(caught.value)
    assert message.startswith(f"{config.EIA_FILE_LIST_URL}: not the file expected (")
    assert "is not the name of a half-year file" in message
    assert len(site.sent) == 1 and not raw.exists()


def test_an_answer_whose_header_and_body_disagree_about_gzip_is_refused(raw):
    data = half_year(2026, "Jan_Jun")
    unlabelled = eia_site({**usual(), (2026, "Jan_Jun"): answer(gz(data), coding=None)})
    with pytest.raises(download.DownloadError) as caught:
        run(unlabelled, [2026])
    assert str(caught.value) == (
        f"{url_of(2026, 'Jan_Jun')}: the answer does not say it is gzip-compressed, but its body "
        "is. Stopped; nothing was saved."
    )
    mislabelled = eia_site({**usual(), (2026, "Jan_Jun"): answer(data, coding="gzip")})
    with pytest.raises(download.DownloadError) as caught:
        run(mislabelled, [2026])
    assert re.fullmatch(
        re.escape(url_of(2026, "Jan_Jun"))
        + r": the answer says it is gzip-compressed, but its body is not gzip \(.+\)\. "
        r"Stopped; nothing was saved\.",
        str(caught.value),
    )
    assert not raw.exists()


# The start of a page that a site may send in place of a file when it turns a client away.
PAGE = b"<!DOCTYPE html>\n<html><head><title>Access Denied</title></head></html>\n"


# What comes before the first tag stays inside the first 4,096 bytes of the body, once
# unpacked: all that the downloader looks at for a web page (download._SNIFFED_BYTES).
@pytest.mark.parametrize("compressed", [True, False], ids=["gzip", "as it is"])
@pytest.mark.parametrize(
    "before",
    [b"\n", b"\r\n" * 150, b"\xef\xbb\xbf", b"\xef\xbb\xbf\r\n\r\n"],
    ids=["a blank line", "300 bytes of blank lines", "a byte order mark", "both"],
)
def test_a_web_page_is_refused_as_one_whatever_comes_before_its_first_tag(raw, before, compressed):
    # Not labelled as a web page: only its first bytes, unpacked if need be, give it away.
    page = before + PAGE
    site = eia_site({**usual(), (2026, "Jan_Jun"): gzipped(page) if compressed else plain(page)})
    with pytest.raises(download.DownloadError) as caught:
        run(site, [2026])
    assert str(caught.value) == (
        f"{url_of(2026, 'Jan_Jun')}: the site sent a web page instead of the file. That usually "
        "means a block, a bot check or a regional restriction. Stopped; nothing was saved or "
        "retried."
    )
    assert not raw.exists()


def test_a_refusal_stops_the_run_without_asking_again(raw):
    refusal = (403, {"Content-Type": "text/html"}, b"<html><body>Access Denied</body></html>")
    site = eia_site({**usual(), (2026, "Jan_Jun"): refusal})
    with pytest.raises(download.DownloadError, match=r"HTTP 403 Forbidden\. Stopped without retr"):
        run(site, [2026])
    assert [request.url for request in site.sent] == [
        config.EIA_FILE_LIST_URL,
        url_of(2026, "Jan_Jun"),  # once, and 2026_Jul_Dec never
    ]
    assert not raw.exists()


@pytest.mark.parametrize("keep_gzip", [False, True])
def test_a_refusal_whose_body_cannot_be_read_still_says_its_status(keep_gzip):
    said = "<html><body>Access Denied</body></html>"
    site = Site({URL: (403, {"Content-Type": "text/html"}, said.encode())})
    client, _ = client_on(site)
    with pytest.raises(download.DownloadError) as caught:
        client.get(URL, pause=0, keep_gzip=keep_gzip)
    refused = f"{URL}: HTTP 403 Forbidden. Stopped without retrying. The server said: "
    assert str(caught.value) == refused + repr(said)
    # The same refusal with a body that says it is gzip-compressed and is not: reading it
    # fails, which must not hide that the answer was a 403.
    site = Site({URL: (403, {"Content-Encoding": "gzip"}, b"not gzip at all")})
    client, _ = client_on(site)
    with pytest.raises(download.DownloadError) as caught:
        client.get(URL, pause=0, keep_gzip=keep_gzip)
    assert str(caught.value) == refused + "(a body that could not be read)"
    assert len(site.sent) == 1


@pytest.mark.parametrize(
    ("field", "text", "problem"),
    [
        (6, "01/01/0001 12:00:00 AM", "'01/01/0001 12:00:00 AM' is not in 2026_Jan_Jun"),
        (4, "9" * 400, "...' is out of range: it must lie between -9,999,999 and 9,999,999 MW"),
    ],
    ids=["a time in the year 1", "a demand of 400 digits"],
)
def test_a_time_or_a_number_that_python_cannot_work_with_is_refused_like_any_other(
    raw, field, text, problem
):
    # Python has no date before the year 1, and reads 400 digits as infinity. Neither may
    # end the run in a traceback, or be stored for `dfwload compare` to fall over later.
    odd = edited(half_year(2026, "Jan_Jun"), 0, field, text)
    site = eia_site({**usual(), (2026, "Jan_Jun"): gzipped(odd)})
    with pytest.raises(download.DownloadError) as caught:
        run(site, [2026])
    message = str(caught.value)
    name = eia.file_name(2026, "Jan_Jun")
    assert message.startswith(f"{url_of(2026, 'Jan_Jun')}: not the file expected ({name}: line 3: ")
    assert message.endswith(f"{problem}). Nothing was saved.")
    assert not raw.exists()


def test_an_older_half_year_that_stops_early_is_refused_but_the_newest_may(raw):
    cut = gzipped(half_year(2025, "Jul_Dec", hours_in(2025, "Jul_Dec") - 24))  # no 31 December
    site = eia_site({**usual(), (2025, "Jul_Dec"): cut})
    with pytest.raises(download.DownloadError) as caught:
        run(site, [2025])
    message = str(caught.value)
    assert message.startswith(f"{url_of(2025, 'Jul_Dec')}: not the file expected (")
    assert message.endswith("and only the newest half-year may stop early). Nothing was saved.")
    assert not (raw / "eia" / "2025_Jul_Dec").exists()
    # When 2025_Jul_Dec is the newest on the list, the same file is taken.
    run(eia_site({(2025, "Jan_Jun"): gzipped(half_year(2025, "Jan_Jun")), (2025, "Jul_Dec"): cut}))
    assert in_folder(raw, 2025, "Jul_Dec") == [eia.file_name(2025, "Jul_Dec") + ".gz"]


def with_2027_listed(jul_dec_2026: bytes) -> Site:
    """EIA's site once its list names 2027_Jan_Jun, which has no row for North Central yet."""
    files = usual()
    files[2026, "Jul_Dec"] = gzipped(jul_dec_2026)
    files[2027, "Jan_Jun"] = gzipped(half_year(2027, "Jan_Jun", 0))
    return eia_site(files)


def test_a_half_year_that_eia_has_not_finished_when_it_lists_the_next_is_eias_to_finish(raw):
    run(eia_site(usual()))  # 2026_Jul_Dec is the newest then, and its 100 hours are taken
    path = raw / key(2026, "Jul_Dec")
    before = path.read_bytes(), manifest(raw)
    # Now the list names 2027_Jan_Jun too, while the rows of 2026_Jul_Dec stop after 120 hours.
    site = with_2027_listed(half_year(2026, "Jul_Dec", 120))
    with pytest.raises(download.DownloadError) as caught:
        run(site, [2026, 2027])
    assert str(caught.value) == (
        "eia 2026_Jul_Dec: EIA's file list already names 2027_Jan_Jun, but EIA has not finished "
        "2026_Jul_Dec yet: North Central's rows stop at the hour starting 2026-07-05 23:00 CDT. "
        "Nothing was saved. Run the same command again in a day or two."
    )
    assert (path.read_bytes(), manifest(raw)) == before
    # 2026_Jan_Jun is final by now, and 2027_Jan_Jun is not asked for after the stop.
    assert [request.url for request in site.sent] == [
        config.EIA_FILE_LIST_URL,
        url_of(2026, "Jul_Dec"),
    ]
    assert not (raw / "eia" / "2027_Jan_Jun").exists()


def test_only_a_file_that_just_stops_early_is_eias_to_finish(raw):
    # No row for North Central at all is stopping early too.
    with pytest.raises(download.DownloadError) as caught:
        run(with_2027_listed(half_year(2026, "Jul_Dec", 0)), [2026])
    assert str(caught.value) == (
        "eia 2026_Jul_Dec: EIA's file list already names 2027_Jan_Jun, but EIA has not finished "
        "2026_Jul_Dec yet: it has no row for North Central. Nothing was saved. Run the same "
        "command again in a day or two."
    )
    # A file that is wrong in another way as well is not the file expected, as ever.
    odd = edited(half_year(2026, "Jul_Dec", 120), 7, 4, "12.5")
    with pytest.raises(download.DownloadError) as caught:
        run(with_2027_listed(odd), [2026])
    message = str(caught.value)
    assert message.startswith(f"{url_of(2026, 'Jul_Dec')}: not the file expected (")
    assert message.endswith("Demand (MW) '12.5' is not a whole number). Nothing was saved.")
    assert not (raw / "eia" / "2026_Jul_Dec").exists()
    # And one that runs to its last hour is taken, and then the new half-year after it.
    site = with_2027_listed(half_year(2026, "Jul_Dec"))
    lines, _ = run(site, [2026, 2027])
    size = len(site.answers[url_of(2027, "Jan_Jun")][2])
    assert lines[-3:] == [
        saved(2026, "Jul_Dec", site, "2026-12-31"),
        f"eia 2027_Jan_Jun: saved {eia.file_name(2027, 'Jan_Jun')}.gz ({size:,} bytes as sent; "
        "no North Central values yet)",
        "eia 2027_Jul_Dec: not published yet (the newest file listed is 2027_Jan_Jun)",
    ]


def test_a_copy_that_eia_has_not_written_anew_is_eias_to_finish_all_the_same(raw):
    run(eia_site(usual()))  # 2026_Jul_Dec is the newest then, and its 100 hours are taken
    path = raw / key(2026, "Jul_Dec")
    before = path.read_bytes(), manifest(raw)
    etag = before[1][key(2026, "Jul_Dec")]["etag"]
    # Now the list names 2027_Jan_Jun too, and EIA still sends the same 100 hours: a 304.
    site = with_2027_listed(half_year(2026, "Jul_Dec", 100))
    with pytest.raises(download.DownloadError) as caught:
        run(site, [2026, 2027])
    assert str(caught.value) == (
        "eia 2026_Jul_Dec: EIA's file list already names 2027_Jan_Jun, but EIA has not finished "
        "2026_Jul_Dec yet: North Central's rows stop at the hour starting 2026-07-05 03:00 CDT. "
        "Nothing was saved. Run the same command again in a day or two."
    )
    assert (path.read_bytes(), manifest(raw)) == before
    # Going on would save 2027_Jan_Jun, and `dfwload compare` would then refuse 2026_Jul_Dec.
    assert site.asked() == [(config.EIA_FILE_LIST_URL, None), (url_of(2026, "Jul_Dec"), etag)]
    assert not (raw / "eia" / "2027_Jan_Jun").exists()


def test_an_unchanged_copy_that_is_wrong_in_another_way_is_left_for_the_reader_to_refuse(raw):
    run(eia_site(usual()))
    # The copy and its checksum in the manifest are changed by hand, to a file that the reader
    # refuses for more than stopping early. The server knows nothing of it and says 304.
    odd = gz(edited(half_year(2026, "Jul_Dec", 100), 7, 4, "12.5"))
    (raw / key(2026, "Jul_Dec")).write_bytes(odd)
    listed = manifest(raw)
    listed[key(2026, "Jul_Dec")]["sha256"] = hashlib.sha256(odd).hexdigest()
    (raw / "manifest.json").write_text(json.dumps(listed), encoding="utf-8")
    site = with_2027_listed(half_year(2026, "Jul_Dec", 100))
    lines, _ = run(site, [2026, 2027])
    assert lines[-3] == f"eia 2026_Jul_Dec: unchanged on the server ({NEWEST}.gz)"
    assert lines[-2].startswith("eia 2027_Jan_Jun: saved ")
    assert (raw / key(2026, "Jul_Dec")).read_bytes() == odd
    with pytest.raises(eia.EIAError, match=r"'12\.5' is not a whole number; fetch it again with"):
        eia.read_operational(raw / "eia")


def test_the_limits_hold_on_the_wire_and_after_unpacking(raw, monkeypatch):
    # config's two limits are 64,000,000 bytes each. Lower ones here make the small files
    # made here too large: a whole half-year is some 50 kB compressed, 630 kB unpacked.
    site = eia_site(usual())
    wire = site.answers[url_of(2026, "Jan_Jun")][2]
    assert len(wire) > 1000
    monkeypatch.setattr(config, "EIA_MAX_DOWNLOAD_BYTES", 1000)
    with pytest.raises(download.DownloadError, match="more than 1,000 bytes, so not the file"):
        run(site, [2026])
    monkeypatch.setattr(config, "EIA_MAX_DOWNLOAD_BYTES", len(wire))  # fits exactly
    monkeypatch.setattr(config, "EIA_MAX_CSV_BYTES", 100_000)
    with pytest.raises(download.DownloadError, match="unpacks to more than 100,000 bytes"):
        run(eia_site(usual()), [2026])
    assert not raw.exists()


def test_the_general_limit_does_not_apply_to_eias_files(raw, monkeypatch):
    # EIA's files are larger than any other source's when they come uncompressed.
    site = eia_site(usual())
    listing = site.answers[config.EIA_FILE_LIST_URL][2]
    monkeypatch.setattr(config, "MAX_DOWNLOAD_BYTES", len(listing))  # the file list still fits
    assert len(site.answers[url_of(2026, "Jan_Jun")][2]) > len(listing)
    run(site, [2026])
    assert in_folder(raw, 2026, "Jan_Jun") == [eia.file_name(2026, "Jan_Jun") + ".gz"]


# --- download_eia: what is asked for again -----------------------------------------------------


def test_a_final_half_year_is_not_asked_for_again_but_one_still_filling_in_is(raw):
    hours = hours_in(2025, "Jul_Dec")
    late = half_year(2025, "Jul_Dec", blank=frozenset(range(hours - 12, hours)))
    run(eia_site({**usual(), (2025, "Jul_Dec"): gzipped(late)}))  # its last 12 values not in yet
    before = manifest(raw)
    site = eia_site(usual())  # now 2025_Jul_Dec is whole, and the rest is as it was
    lines, _ = run(site)
    etag = {when: before[key(*when)]["etag"] for when in LISTED}
    # The two newest are asked for on every run, with the ETag of the copy on disk.
    assert site.asked() == [
        (config.EIA_FILE_LIST_URL, None),
        (url_of(2025, "Jul_Dec"), etag[2025, "Jul_Dec"]),
        (url_of(2026, "Jan_Jun"), etag[2026, "Jan_Jun"]),
        (url_of(2026, "Jul_Dec"), etag[2026, "Jul_Dec"]),
    ]
    assert {request.headers["If-Modified-Since"] for request in site.sent[1:]} == {LAST_MODIFIED}
    assert lines[2:] == [
        f"eia 2025_Jan_Jun: already on disk and final ({eia.file_name(2025, 'Jan_Jun')}.gz)",
        saved(2025, "Jul_Dec", site, "2025-12-31"),
        f"eia 2026_Jan_Jun: unchanged on the server ({eia.file_name(2026, 'Jan_Jun')}.gz)",
        f"eia 2026_Jul_Dec: unchanged on the server ({NEWEST}.gz)",
    ]
    after = manifest(raw)
    for when in [(2025, "Jan_Jun"), (2026, "Jan_Jun"), (2026, "Jul_Dec")]:
        assert after[key(*when)] == before[key(*when)]  # a 304 keeps the copy
    assert (raw / key(2025, "Jul_Dec")).read_bytes() == gz(half_year(2025, "Jul_Dec"))


def test_a_copy_from_another_address_is_asked_for_again_without_its_etag(raw, monkeypatch):
    run(eia_site(usual()))
    base = "https://mirror.example/eia/sixMonthFiles/"
    monkeypatch.setattr(config, "EIA_SIX_MONTH_FILES_URL", base)
    monkeypatch.setattr(config, "EIA_FILE_LIST_URL", base + "EIA930_File_List_Meta.csv")
    site = eia_site(usual())
    run(site)
    # No copy is final for the new address, and no validator of the old site is sent to it.
    assert site.asked() == [
        (config.EIA_FILE_LIST_URL, None),
        *((url_of(*when), None) for when in LISTED),
    ]
    assert not any("If-Modified-Since" in request.headers for request in site.sent)
    assert {entry["url"] for entry in manifest(raw).values()} == {url_of(*h) for h in LISTED}


def test_force_asks_for_every_half_year_afresh_and_takes_even_a_shorter_file(raw):
    run(eia_site(usual()))
    shorter = gzipped(half_year(2026, "Jul_Dec", 90))
    site = eia_site({**usual(), (2026, "Jul_Dec"): shorter})
    lines, _ = run(site, force=True)
    assert site.asked() == [
        (config.EIA_FILE_LIST_URL, None),
        *((url_of(*when), None) for when in LISTED),
    ]
    assert (raw / key(2026, "Jul_Dec")).read_bytes() == shorter[2]
    assert lines[-1] == saved(2026, "Jul_Dec", site, "2026-07-04")


# --- download_eia: the copy on disk is never given up for less ---------------------------------


def test_a_file_with_fewer_values_does_not_replace_the_copy_on_disk(raw):
    run(eia_site(usual()))
    path = raw / key(2026, "Jul_Dec")
    before = path.read_bytes(), manifest(raw)
    site = eia_site({**usual(), (2026, "Jul_Dec"): gzipped(half_year(2026, "Jul_Dec", 90))})
    with pytest.raises(download.DownloadError) as caught:
        run(site)
    assert str(caught.value) == (
        "eia 2026_Jul_Dec: the file on the server has 90 North Central values, the last for the "
        "hour starting 2026-07-04 17:00 CDT, but the copy on disk "
        "(EIA930_SUBREGION_2026_Jul_Dec.csv.gz) has 100 North Central values, the last for the "
        "hour starting 2026-07-05 03:00 CDT. The local copy was kept. To take the file anyway, "
        "run `uv run dfwload download --only eia --years 2026 --force`."
    )
    assert (path.read_bytes(), manifest(raw)) == before


def test_a_file_with_values_missing_inside_does_not_replace_the_copy_on_disk(raw):
    # Its last value is for the same hour as the copy's, so only the count gives it away.
    run(eia_site(usual()))
    path = raw / key(2026, "Jul_Dec")
    before = path.read_bytes(), manifest(raw)
    holed = half_year(2026, "Jul_Dec", 100, blank=frozenset({10, 20, 30}))
    with pytest.raises(download.DownloadError) as caught:
        run(eia_site({**usual(), (2026, "Jul_Dec"): gzipped(holed)}))
    assert str(caught.value) == (
        "eia 2026_Jul_Dec: the file on the server has 97 North Central values, the last for the "
        "hour starting 2026-07-05 03:00 CDT, but the copy on disk "
        "(EIA930_SUBREGION_2026_Jul_Dec.csv.gz) has 100 North Central values, the last for the "
        "hour starting 2026-07-05 03:00 CDT. The local copy was kept. To take the file anyway, "
        "run `uv run dfwload download --only eia --years 2026 --force`."
    )
    assert (path.read_bytes(), manifest(raw)) == before


def test_a_file_whose_last_value_is_earlier_does_not_replace_the_copy_on_disk(raw):
    held = half_year(2026, "Jul_Dec", 101, blank=frozenset({50}))  # 100 values, to hour 100
    run(eia_site({**usual(), (2026, "Jul_Dec"): gzipped(held)}))
    with pytest.raises(download.DownloadError) as caught:
        run(eia_site(usual()), [2026])  # 100 values, to hour 99
    assert (
        "has 100 North Central values, the last for the hour starting 2026-07-05 03:00 CDT, but "
        f"the copy on disk ({NEWEST}.gz) has 100 North Central values, the last for the hour "
        "starting 2026-07-05 04:00 CDT. The local copy was kept."
    ) in str(caught.value)
    assert (raw / key(2026, "Jul_Dec")).read_bytes() == gz(held)


def test_a_copy_on_disk_that_cannot_be_read_does_not_block_a_file_that_can(raw):
    path = put(raw, 2026, "Jul_Dec", b"\x1f\x8b and then not gzip at all")
    site = eia_site(usual())
    run(site, [2026])
    assert path.read_bytes() == site.answers[url_of(2026, "Jul_Dec")][2]


def refuse_to_read(monkeypatch, target: Path, *, after: int = 0) -> None:
    """Make reading `target` fail, as Windows does while another program holds the file.

    It fails whether the file is read as bytes or as text. The first `after` reads of it
    still succeed.
    """
    reads = 0

    def refusing(real):
        def read(self, *args, **kwargs):
            nonlocal reads
            if self == target:
                reads += 1
                if reads > after:
                    # 13 is the error number that goes with "Permission denied" (errno.EACCES).
                    raise PermissionError(13, "Permission denied", str(self))
            return real(self, *args, **kwargs)

        return read

    for name in ("read_bytes", "read_text"):
        monkeypatch.setattr(Path, name, refusing(getattr(Path, name)))


@pytest.mark.parametrize(
    ("half_year_held", "after"),
    [
        ((2026, "Jul_Dec"), 0),  # the copy the manifest lists cannot be checked against it
        ((2025, "Jan_Jun"), 1),  # nor, a moment later, be looked at for its last hour
    ],
    ids=["when it is checked", "when it is read for its last hour"],
)
def test_a_copy_that_the_system_will_not_let_be_read_stops_the_run(
    raw, monkeypatch, half_year_held, after
):
    run(eia_site(usual()))
    path = raw / key(*half_year_held)
    before = path.read_bytes(), manifest(raw)
    site = eia_site({**usual(), (2026, "Jul_Dec"): gzipped(half_year(2026, "Jul_Dec", 110))})
    with monkeypatch.context() as patch:
        refuse_to_read(patch, path, after=after)
        with pytest.raises(download.DownloadError) as caught:
            run(site)
    assert str(caught.value) == (
        f"{path} could not be read (Permission denied); another program may have it open. "
        "Close it and run the same command again."
    )
    # The copy may be whole: it is neither fetched again nor replaced.
    assert url_of(*half_year_held) not in [request.url for request in site.sent]
    assert (path.read_bytes(), manifest(raw)) == before


def test_a_copy_that_eia_says_is_unchanged_and_cannot_be_read_again_stops_the_run(raw, monkeypatch):
    # 2026_Jan_Jun is the half-year before the newest. After a 304 its copy is read once
    # more, to see whether it stops early (it may have been saved while it was the newest).
    run(eia_site(usual()))
    path = raw / key(2026, "Jan_Jun")
    before = path.read_bytes(), manifest(raw)
    site = eia_site(usual())
    with monkeypatch.context() as patch:
        refuse_to_read(patch, path, after=1)  # the read for its checksum still succeeds
        with pytest.raises(download.DownloadError) as caught:
            run(site)
    assert str(caught.value) == (
        f"{path} could not be read (Permission denied); another program may have it open. "
        "Close it and run the same command again."
    )
    etag = before[1][key(2026, "Jan_Jun")]["etag"]
    assert site.asked() == [(config.EIA_FILE_LIST_URL, None), (url_of(2026, "Jan_Jun"), etag)]
    assert (path.read_bytes(), manifest(raw)) == before


def test_a_copy_put_there_by_hand_that_cannot_be_read_is_not_replaced(raw, monkeypatch):
    path = put(raw, 2026, "Jul_Dec", gz(half_year(2026, "Jul_Dec", 100)))  # no manifest entry
    site = eia_site({**usual(), (2026, "Jul_Dec"): gzipped(half_year(2026, "Jul_Dec", 110))})
    with monkeypatch.context() as patch:
        refuse_to_read(patch, path)
        with pytest.raises(download.DownloadError) as caught:
            run(site, [2026])
    assert str(caught.value) == (
        f"{path} could not be read (Permission denied); another program may have it open. "
        "Close it and run the same command again."
    )
    # Whether the new file has as much as the copy could not be told, so the copy stays.
    assert path.read_bytes() == gz(half_year(2026, "Jul_Dec", 100))
    assert list(manifest(raw)) == [key(2026, "Jan_Jun")]
    assert list((raw / ".partial").iterdir()) == []


def everything_in(raw: Path) -> dict[str, bytes]:
    """Every file under data/raw, by its path there, with its bytes."""
    return {
        path.relative_to(raw).as_posix(): path.read_bytes()
        for path in raw.rglob("*")
        if path.is_file()
    }


def test_a_manifest_that_the_system_will_not_let_be_read_stops_the_run(raw, monkeypatch):
    run(eia_site(usual()))
    before = everything_in(raw)
    site = eia_site({**usual(), (2026, "Jul_Dec"): gzipped(half_year(2026, "Jul_Dec", 110))})
    client, _ = client_on(site)
    monkeypatch.setattr(download, "Client", lambda: client)
    with monkeypatch.context() as patch:
        refuse_to_read(patch, raw / "manifest.json")
        with pytest.raises(download.DownloadError) as caught:
            download.download_all([2025, 2026], only="eia", log=lambda line: None)
    # The message for a copy that cannot be read, not the one for a damaged manifest: this
    # manifest may be whole, and deleting it would have every file fetched again.
    assert str(caught.value) == (
        f"{raw / 'manifest.json'} could not be read (Permission denied); another program may "
        "have it open. Close it and run the same command again."
    )
    # What the manifest says of the copies is not known, so no file is asked for, or stored.
    assert [request.url for request in site.sent] == [config.EIA_FILE_LIST_URL]
    assert everything_in(raw) == before


def test_a_manifest_that_is_not_utf8_text_is_damaged_and_still_to_be_deleted(raw):
    raw.mkdir()
    # E9 is how Latin-1 writes an e with an acute accent; in UTF-8 it cannot stand there.
    (raw / "manifest.json").write_bytes(b'{"eia/2026_Jan_Jun/notes.txt": {"url": "caf\xe9"}}')
    with pytest.raises(download.DownloadError) as caught:
        download.read_manifest()
    message = str(caught.value)
    assert message.startswith(f"{raw / 'manifest.json'}: not valid JSON (")
    assert message.endswith("); delete it; the next run fetches everything again")


def test_a_copy_put_there_by_hand_is_guarded_and_then_replaced_under_the_new_name(raw):
    put(raw, 2026, "Jul_Dec", half_year(2026, "Jul_Dec", 100), name=NEWEST)  # uncompressed
    shorter = eia_site({**usual(), (2026, "Jul_Dec"): gzipped(half_year(2026, "Jul_Dec", 90))})
    with pytest.raises(download.DownloadError, match=rf"the copy on disk \({NEWEST}\) has 100 "):
        run(shorter, [2026])
    assert in_folder(raw, 2026, "Jul_Dec") == [NEWEST]
    longer = eia_site({**usual(), (2026, "Jul_Dec"): gzipped(half_year(2026, "Jul_Dec", 110))})
    lines, _ = run(longer, [2026])
    assert longer.asked()[-1] == (url_of(2026, "Jul_Dec"), None)  # no manifest entry, no ETag
    assert in_folder(raw, 2026, "Jul_Dec") == [NEWEST + ".gz"]
    assert lines[-1] == saved(2026, "Jul_Dec", longer, "2026-07-05") + f", in place of {NEWEST}"
    assert list(manifest(raw)) == [key(2026, "Jan_Jun"), key(2026, "Jul_Dec")]


def test_a_copy_under_another_name_does_not_stay_beside_the_new_file(raw):
    put(raw, 2026, "Jul_Dec", gz(half_year(2026, "Jul_Dec", 90)), name=OTHER)
    lines, _ = run(eia_site(usual()), [2026])
    assert in_folder(raw, 2026, "Jul_Dec") == [NEWEST + ".gz"]
    assert lines[-1].endswith(f", in place of {OTHER}")  # removing it is not silent


def test_several_files_in_a_half_year_folder_are_left_for_a_person_to_sort_out(raw):
    # With two files there the downloader cannot tell which one is the copy, so it removes
    # neither. The reader then refuses the folder by name, and the download says so.
    put(raw, 2026, "Jul_Dec", gz(half_year(2026, "Jul_Dec", 90)), name=OTHER)
    put(raw, 2026, "Jul_Dec", b"where the copy came from", name="notes.txt")
    # A folder inside a half-year folder is no file: the reader does not count it, so the
    # download has nothing to say about it.
    (raw / "eia" / "2026_Jan_Jun" / "older copies").mkdir(parents=True)
    site = eia_site(usual())
    lines, _ = run(site)
    assert in_folder(raw, 2026, "Jul_Dec") == [OTHER, NEWEST + ".gz", "notes.txt"]
    also = (
        f"eia 2026_Jul_Dec: {raw / 'eia' / '2026_Jul_Dec'} also holds {OTHER}, notes.txt; "
        f"`uv run dfwload compare` refuses the folder until only {NEWEST}.gz is left in it"
    )
    assert lines[-2:] == [saved(2026, "Jul_Dec", site, "2026-07-05"), also]
    assert sum("also holds" in line for line in lines) == 1  # of the other folders, nothing
    with pytest.raises(eia.EIAError) as caught:
        eia.read_operational(raw / "eia")
    assert str(caught.value) == (
        f"{raw / 'eia' / '2026_Jul_Dec'}: holds 3 files, but must hold only {NEWEST}.gz or "
        f"{NEWEST}; move {OTHER}, notes.txt out of it"
    )
    # It is said on every run, also when nothing new is saved: about the newest file, which
    # the server still has, and about an older one, which is not asked for again.
    for n in range(6):
        put(raw, 2025, "Jan_Jun", b"x", name=f"note {n}.txt")
    lines, _ = run(eia_site(usual()))
    assert lines[2:4] == [
        f"eia 2025_Jan_Jun: already on disk and final ({eia.file_name(2025, 'Jan_Jun')}.gz)",
        f"eia 2025_Jan_Jun: {raw / 'eia' / '2025_Jan_Jun'} also holds note 0.txt, note 1.txt, "
        "note 2.txt, note 3.txt, note 4.txt and 1 more; `uv run dfwload compare` refuses the "
        f"folder until only {eia.file_name(2025, 'Jan_Jun')}.gz is left in it",
    ]
    assert lines[-2:] == [f"eia 2026_Jul_Dec: unchanged on the server ({NEWEST}.gz)", also]
    assert sum("also holds" in line for line in lines) == 2


def in_capitals(name: str) -> str:
    """The name of a copy with its endings in capital letters: .csv.gz becomes .CSV.GZ."""
    assert name.endswith(".csv.gz")
    return name.removesuffix(".csv.gz") + ".CSV.GZ"


def test_a_copy_whose_name_differs_only_in_capital_letters_is_to_be_renamed(raw):
    run(eia_site(usual()))
    older, newest = eia.file_name(2025, "Jan_Jun") + ".gz", NEWEST + ".gz"
    # One copy that is final and one that EIA is still asked about, renamed by hand.
    for when in [(2025, "Jan_Jun"), (2026, "Jul_Dec")]:
        path = raw / key(*when)
        path.rename(path.with_name(in_capitals(path.name)))
        if not path.is_file():
            pytest.skip("this file system tells names apart by their capital letters")
    assert in_folder(raw, 2026, "Jul_Dec") == [in_capitals(newest)]
    # Windows still finds each under the name in the manifest, so the run takes it for the
    # copy it is. It is not a file beside the copy, and "also holds" would call it one.
    rename_older = (
        f"eia 2025_Jan_Jun: rename {in_capitals(older)} to {older} (the capital letters in its "
        "name matter)"
    )
    rename_newest = (
        f"eia 2026_Jul_Dec: rename {in_capitals(newest)} to {newest} (the capital letters in its "
        "name matter)"
    )
    lines, _ = run(eia_site(usual()))
    assert lines[2:] == [
        f"eia 2025_Jan_Jun: already on disk and final ({older})",
        rename_older,
        f"eia 2025_Jul_Dec: already on disk and final ({eia.file_name(2025, 'Jul_Dec')}.gz)",
        f"eia 2026_Jan_Jun: unchanged on the server ({eia.file_name(2026, 'Jan_Jun')}.gz)",
        f"eia 2026_Jul_Dec: unchanged on the server ({newest})",
        rename_newest,
    ]
    # The reader goes by the name as it is written, and asks for the same.
    with pytest.raises(eia.EIAError) as caught:
        eia.read_operational(raw / "eia")
    assert str(caught.value) == (
        f"{raw / 'eia' / '2025_Jan_Jun' / in_capitals(older)}: the file in this folder must be "
        f"named {older} (or {older.removesuffix('.gz')}, if it is not gzip-compressed); rename "
        "it, or delete it and run `uv run dfwload download --only eia --years 2025`"
    )
    # A file that is another one is still named, on a line of its own and without the copy.
    put(raw, 2026, "Jul_Dec", b"where the copy came from", name="notes.txt")
    lines, _ = run(eia_site(usual()))
    assert lines[-2:] == [
        rename_newest,
        f"eia 2026_Jul_Dec: {raw / 'eia' / '2026_Jul_Dec'} also holds notes.txt; `uv run dfwload "
        f"compare` refuses the folder until only {newest} is left in it",
    ]
    # With that done, nothing is left to say, and the reader reads.
    (raw / "eia" / "2026_Jul_Dec" / "notes.txt").unlink()
    for when in [(2025, "Jan_Jun"), (2026, "Jul_Dec")]:
        path = raw / key(*when)
        path.with_name(in_capitals(path.name)).rename(path)
    lines, _ = run(eia_site(usual()))
    assert not any("rename" in line or "also holds" in line for line in lines)
    whole = sum(hours_in(*when) for when in LISTED[:3])
    assert len(eia.read_operational(raw / "eia")) == whole + 100


@pytest.mark.parametrize("name", [NEWEST + ".gz", NEWEST])
def test_a_copy_under_either_name_among_several_files_is_not_given_up_for_less(raw, name):
    data = half_year(2026, "Jul_Dec", 100)
    path = put(raw, 2026, "Jul_Dec", gz(data) if name.endswith(".gz") else data, name=name)
    put(raw, 2026, "Jul_Dec", b"where the copy came from", name="notes.txt")
    site = eia_site({**usual(), (2026, "Jul_Dec"): gzipped(half_year(2026, "Jul_Dec", 90))})
    with pytest.raises(download.DownloadError, match=rf"copy on disk \({re.escape(name)}\) has 1"):
        run(site, [2026])
    assert in_folder(raw, 2026, "Jul_Dec") == sorted([name, "notes.txt"])
    assert path.read_bytes() == (gz(data) if name.endswith(".gz") else data)


# --- download_eia: saving ----------------------------------------------------------------------


class Interruption:
    """Turns the n-th call that changes the disk (a write, a rename, a delete) into Ctrl+C."""

    def __init__(self, monkeypatch, n: int) -> None:
        self.n, self.calls = n, 0
        for owner, name in ((Path, "write_bytes"), (Path, "unlink"), (os, "replace")):
            monkeypatch.setattr(owner, name, self.counted(getattr(owner, name)))

    def counted(self, real):
        def call(*args, **kwargs):
            self.calls += 1
            if self.calls == self.n:
                raise KeyboardInterrupt
            return real(*args, **kwargs)

        return call


def test_an_interrupted_save_under_a_new_name_leaves_a_copy_and_a_readable_manifest(
    raw, tmp_path, monkeypatch
):
    # The copy on disk came uncompressed, as .csv; the new file comes gzip-compressed, as
    # .csv.gz, so both can be there for a moment. Each step of the save that changes the disk
    # is interrupted in turn.
    monkeypatch.setattr(config, "EIA_FIRST_YEAR", 2026)
    run(eia_site({(2026, "Jan_Jun"): plain(half_year(2026, "Jan_Jun", 100))}), [2026])
    shutil.copytree(raw, tmp_path / "before")
    answers = eia_site({(2026, "Jan_Jun"): gzipped(half_year(2026, "Jan_Jun", 200))}).answers
    old, new = [eia.file_name(2026, "Jan_Jun")], [eia.file_name(2026, "Jan_Jun") + ".gz"]
    both = [*old, *new]
    left_behind = []
    for n in itertools.count(1):
        shutil.rmtree(raw)
        shutil.copytree(tmp_path / "before", raw)
        with monkeypatch.context() as patch:
            Interruption(patch, n)
            try:
                run(Site(answers), [2026])
            except KeyboardInterrupt:
                finished = False
            else:
                finished = True
        state = in_folder(raw, 2026, "Jan_Jun")
        left_behind.append(state)
        download.read_manifest()  # never half written
        if state == both:
            # Not a state that goes unnoticed: the reader refuses the folder by name.
            with pytest.raises(eia.EIAError, match="2026_Jan_Jun: holds 2 files, but must hold"):
                eia.read_operational(raw / "eia")
        else:
            assert len(eia.read_operational(raw / "eia")) in (100, 200)
        if finished:
            break
    # Never an empty folder, which would read as a half-year that is simply not there.
    assert {tuple(state) for state in left_behind} == {tuple(old), tuple(both), tuple(new)}
    assert list(download.read_manifest()) == [key(2026, "Jan_Jun")]


def refuse_to_replace(monkeypatch, target: Path) -> None:
    """Make os.replace fail onto `target`, as Windows does while another program has it open."""
    real = os.replace

    def replace(source, destination):
        if Path(destination) == target:
            raise PermissionError(13, "Access is denied")  # Windows' words for that error
        return real(source, destination)

    monkeypatch.setattr(os, "replace", replace)


def test_a_file_that_cannot_take_its_place_stops_the_run_and_changes_nothing(raw, monkeypatch):
    run(eia_site(usual()), [2026])
    path = raw / key(2026, "Jul_Dec")
    before = path.read_bytes(), manifest(raw)
    refuse_to_replace(monkeypatch, path)
    site = eia_site({**usual(), (2026, "Jul_Dec"): gzipped(half_year(2026, "Jul_Dec", 110))})
    with pytest.raises(download.DownloadError) as caught:
        run(site, [2026])
    assert str(caught.value) == (
        f"{path} could not be saved (Access is denied); another program may have it open, or "
        "the disk may be full. Close the program or free some space, and run the same command "
        "again. The copy on disk is unchanged."
    )
    assert (path.read_bytes(), manifest(raw)) == before
    assert list((raw / ".partial").iterdir()) == []


def test_a_file_that_cannot_be_written_for_want_of_space_is_not_blamed_on_a_program(
    raw, monkeypatch
):
    real = Path.write_bytes

    def write_bytes(self, data):
        if self.parent.name == ".partial":  # where a file is written before it takes its place
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(self, data)

    monkeypatch.setattr(Path, "write_bytes", write_bytes)
    with pytest.raises(download.DownloadError) as caught:
        run(eia_site(usual()), [2026])
    assert str(caught.value) == (
        f"{raw / key(2026, 'Jan_Jun')} could not be saved (No space left on device); another "
        "program may have it open, or the disk may be full. Close the program or free some "
        "space, and run the same command again. The copy on disk is unchanged."
    )
    assert not (raw / "eia").exists() and list((raw / ".partial").iterdir()) == []


def test_a_copy_that_cannot_be_deleted_is_named_once_the_manifest_is_written(raw, monkeypatch):
    old = put(raw, 2026, "Jul_Dec", half_year(2026, "Jul_Dec", 100), name=NEWEST)
    real = Path.unlink

    def unlink(self, missing_ok=False):
        if self == old:
            raise PermissionError(13, "Access is denied")
        return real(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink)
    with pytest.raises(download.DownloadError) as caught:
        run(eia_site(usual()), [2026])
    assert str(caught.value) == (
        f"{NEWEST}.gz was saved in {old.parent}, but the copy it replaces could not be deleted: "
        f"{NEWEST} (Access is denied). Another program may have it open. Close it and delete the "
        "copy by hand: a folder that holds two copies is refused when it is read."
    )
    assert in_folder(raw, 2026, "Jul_Dec") == [NEWEST, NEWEST + ".gz"]
    assert list(manifest(raw)) == [key(2026, "Jan_Jun"), key(2026, "Jul_Dec")]


def test_a_manifest_that_cannot_be_rewritten_stops_the_run(raw, monkeypatch):
    refuse_to_replace(monkeypatch, config.MANIFEST_JSON)
    with pytest.raises(download.DownloadError) as caught:
        run(eia_site(usual()), [2026])
    assert str(caught.value) == (
        f"{eia.file_name(2026, 'Jan_Jun')}.gz was saved, but {config.MANIFEST_JSON} could not be "
        "rewritten (Access is denied); another program may have it open, or the disk may be "
        "full. Close the program or free some space, and run the same command again."
    )
    assert in_folder(raw, 2026, "Jan_Jun") == [eia.file_name(2026, "Jan_Jun") + ".gz"]


def test_a_manifest_that_cannot_be_rewritten_for_want_of_space_is_put_right_by_the_next_run(
    raw, monkeypatch
):
    run(eia_site(usual()), [2026])
    before = manifest(raw)
    longer = gz(half_year(2026, "Jul_Dec", 110))
    real = Path.write_bytes

    def write_bytes(self, data):
        if self.parent.name == ".partial" and self.name == "manifest.json":
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(self, data)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_bytes", write_bytes)
        with pytest.raises(download.DownloadError) as caught:
            run(eia_site({**usual(), (2026, "Jul_Dec"): answer(longer)}), [2026])
    assert str(caught.value) == (
        f"{NEWEST}.gz was saved, but {config.MANIFEST_JSON} could not be rewritten (No space "
        "left on device); another program may have it open, or the disk may be full. Close the "
        "program or free some space, and run the same command again."
    )
    # The new file is in its place, and the manifest is whole but still describes the old one.
    assert (raw / key(2026, "Jul_Dec")).read_bytes() == longer
    assert manifest(raw) == before and list((raw / ".partial").iterdir()) == []
    # The same command, once there is space, asks for that file like one put there by hand,
    # and lists it.
    site = eia_site({**usual(), (2026, "Jul_Dec"): answer(longer)})
    run(site, [2026])
    assert site.asked()[-1] == (url_of(2026, "Jul_Dec"), None)
    assert manifest(raw)[key(2026, "Jul_Dec")]["sha256"] == hashlib.sha256(longer).hexdigest()


# --- download_all ------------------------------------------------------------------------------


def test_a_plain_download_never_fetches_eia_and_only_eia_fetches_nothing_else(monkeypatch):
    # Each source's download is replaced by a stand-in that notes its name; no client is made.
    called = []
    for name in ("download_census", "download_ercot", "download_weather", "download_eia"):
        monkeypatch.setattr(download, name, lambda *args, name=name, **kwargs: called.append(name))
    monkeypatch.setattr(download, "Client", lambda: None)
    download.download_all([2025, 2026], log=lambda line: None)
    assert called == ["download_census", "download_ercot", "download_weather"]
    called.clear()
    download.download_all([2025, 2026], only="eia", log=lambda line: None)
    assert called == ["download_eia"]
    assert download.SOURCES == ("ercot", "weather", "census", "eia")


def test_only_eia_contacts_eia_and_no_other_site(raw, monkeypatch):
    site = eia_site(usual())  # knows no ERCOT, Open-Meteo or Census address: asking would fail
    client, _ = client_on(site)
    monkeypatch.setattr(download, "Client", lambda: client)
    lines: list[str] = []
    download.download_all([2025, 2026], only="eia", log=lines.append)
    assert len(site.sent) == 5  # the file list and the four half-years
    assert {urlsplit(request.url).netloc for request in site.sent} == {"www.eia.gov"}
    # The notices about the other sites' terms belong to runs that contact those sites.
    others = ("ercot", "open-meteo", "census")
    assert not any(other in line.lower() for line in lines for other in others)
