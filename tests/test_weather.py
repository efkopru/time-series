"""Open-Meteo answers: parsing, the unpublished tail, the hour-start alignment, downloading.

The answers here are synthetic but shaped like the real ones: a list of four
locations in the order of config.COUNTIES, UTC time strings, nulls for hours
that ERA5 has not published yet.
"""

from __future__ import annotations

import dataclasses
import functools
import io
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

from dfwload import cli, config, download, weather

pytestmark = pytest.mark.filterwarnings("error")

UNITS = {
    "time": "iso8601",
    "temperature_2m": "\N{DEGREE SIGN}C",
    "dew_point_2m": "\N{DEGREE SIGN}C",
    "relative_humidity_2m": "%",
    "apparent_temperature": "\N{DEGREE SIGN}C",
    "precipitation": "mm",
    "cloud_cover": "%",
    "shortwave_radiation": "W/m\N{SUPERSCRIPT TWO}",
    "wind_speed_10m": "m/s",
    "wind_direction_10m": "\N{DEGREE SIGN}",
    "surface_pressure": "hPa",
}


def utc(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


def hours(first: str, count: int) -> pd.DatetimeIndex:
    return pd.date_range(first, periods=count, freq="h", tz="UTC")


def answer(times: pd.DatetimeIndex, published: int | None = None) -> list[dict]:
    """A four-location answer in which every value says where it belongs.

    The value of variable number v at county number c in hour number i is
    1000 v + 100 c + i. Hours from `published` on are null, as at the end of ERA5.
    """
    published = len(times) if published is None else published
    locations = []
    for c, county in enumerate(config.COUNTIES):
        hourly: dict[str, list] = {"time": list(times.strftime("%Y-%m-%dT%H:%M"))}
        for v, variable in enumerate(config.WEATHER_VARIABLES):
            values = [1000 * v + 100 * c + i for i in range(len(times))]
            hourly[variable] = [x if i < published else None for i, x in enumerate(values)]
        location = {
            "latitude": round(county.lat * 4) / 4,  # the ERA5 cell, not the point asked for
            "longitude": round(county.lon * 4) / 4,
            "generationtime_ms": 1.5,
            "utc_offset_seconds": 0,
            "timezone": "GMT",
            "timezone_abbreviation": "GMT",
            "elevation": 150.0,
            "hourly_units": UNITS,
            "hourly": hourly,
        }
        if c:
            location["location_id"] = c  # the real API numbers all but the first
        locations.append(location)
    return locations


def as_bytes(locations: list[dict]) -> bytes:
    return json.dumps(locations).encode()


# --- parsing ------------------------------------------------------------------------------


def test_parse_year_makes_one_row_per_hour_and_county():
    table = weather.parse_year(as_bytes(answer(hours("2021-01-01", 48))), 2021, "era5.json")

    assert list(table.columns) == ["ts_utc", "county", *config.WEATHER_VARIABLES.values()]
    assert len(table) == 48 * 4
    assert str(table["ts_utc"].dtype) == "datetime64[us, UTC]"
    assert (table.dtypes.iloc[2:] == "float64").all()  # whole numbers in the JSON included
    # Locations come in the order they were asked for, which is the order in config.
    assert list(table["county"].unique()) == ["dallas", "tarrant", "collin", "denton"]

    row = table[(table["county"] == "collin") & (table["ts_utc"] == utc("2021-01-01 05:00"))]
    assert row["temp_c"].item() == 0 * 1000 + 2 * 100 + 5  # stamped exactly as sent
    assert row["precip_mm"].item() == 4 * 1000 + 2 * 100 + 5


def test_nulls_become_nan():
    table = weather.parse_year(as_bytes(answer(hours("2021-01-01", 24), 20)), 2021, "era5.json")
    assert table["temp_c"].isna().sum() == 4 * 4
    assert table["temp_c"].notna().sum() == 20 * 4


def broken(change) -> bytes:
    locations = answer(hours("2021-01-01", 24))
    change(locations)
    return as_bytes(locations)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda locs: locs.pop(), "expected a list of 4 locations"),
        (lambda locs: locs.reverse(), "order is not as requested"),
        (lambda locs: locs[0].update(utc_offset_seconds=-21600), "times are not UTC"),
        (lambda locs: locs[1].update(latitude=40.0), "too far from the requested point"),
        (lambda locs: locs[0]["hourly"].pop("precipitation"), "precipitation is missing"),
        (lambda locs: locs[0]["hourly"]["cloud_cover"].pop(), "cloud_cover is missing or has"),
        (lambda locs: locs[0]["hourly"]["time"].__setitem__(3, "tomorrow"), "unreadable time"),
        (lambda locs: locs[0]["hourly"]["time"].__setitem__(3, "2022-01-01T03:00"), "not in 2021"),
        (lambda locs: locs[0].pop("hourly_units"), "no hourly values or no units"),
    ],
)
def test_an_answer_that_is_not_what_was_asked_for_is_refused(change, message):
    with pytest.raises(weather.WeatherError, match=message):
        weather.parse_year(broken(change), 2021, "era5.json")


def test_wind_in_the_api_default_unit_is_refused():
    # Without wind_speed_unit=ms the API answers in km/h, and the column is named _ms.
    locations = answer(hours("2021-01-01", 24))
    locations[0]["hourly_units"] = {**UNITS, "wind_speed_10m": "km/h"}
    with pytest.raises(weather.WeatherError, match="wind_speed_10m is in 'km/h'"):
        weather.parse_year(as_bytes(locations), 2021, "era5.json")


def test_an_error_message_from_the_api_is_not_weather():
    body = b'{"error":true,"reason":"Parameter \'start_date\' is out of allowed range"}'
    with pytest.raises(weather.WeatherError, match="expected a list of 4 locations"):
        weather.parse_year(body, 2021, "era5.json")
    with pytest.raises(weather.WeatherError, match="not valid JSON"):
        weather.parse_year(b"<html>Too many requests</html>", 2021, "era5.json")


# --- the end of ERA5 ----------------------------------------------------------------------


def test_the_unpublished_tail_is_cut_off():
    table = weather.parse_year(as_bytes(answer(hours("2021-01-01", 48), 30)), 2021, "era5.json")
    trimmed = weather.drop_unpublished_tail(table)
    assert len(trimmed) == 30 * 4
    assert trimmed["ts_utc"].max() == utc("2021-01-02 05:00")
    weather.check_complete(trimmed)  # nothing missing before the end


def test_a_hole_before_the_end_is_not_trimmed_away_but_reported():
    table = weather.parse_year(as_bytes(answer(hours("2021-01-01", 48))), 2021, "era5.json")
    hole = (table["county"] == "denton") & (table["ts_utc"] == utc("2021-01-01 10:00"))
    table.loc[hole, "temp_c"] = np.nan
    trimmed = weather.drop_unpublished_tail(table)
    assert len(trimmed) == len(table)
    with pytest.raises(weather.WeatherError, match="1 weather rows have empty values"):
        weather.check_complete(trimmed)


def test_a_missing_hour_or_a_repeated_one_is_reported():
    table = weather.parse_year(as_bytes(answer(hours("2021-01-01", 48))), 2021, "era5.json")
    with pytest.raises(weather.WeatherError, match="do not hold every hour"):
        weather.check_complete(table[table["ts_utc"] != utc("2021-01-01 10:00")])
    with pytest.raises(weather.WeatherError, match="same hour twice"):
        weather.check_complete(pd.concat([table, table.iloc[:1]]))


def test_a_year_counts_as_whole_only_with_values_in_its_last_hour():
    whole = hours("2021-01-01", 8760)
    assert weather.covers_whole_year(as_bytes(answer(whole)), 2021)
    assert not weather.covers_whole_year(as_bytes(answer(whole, 8700)), 2021)  # ends in nulls
    assert not weather.covers_whole_year(as_bytes(answer(whole[:8000])), 2021)  # stops early
    assert not weather.covers_whole_year(b"cut off in the mid", 2021)


# --- which hour a value describes ------------------------------------------------------------


# What each column describes, written out here and not read from config, so that a column
# put on the wrong list there makes the alignment test fail.
INSTANT = (
    "temp_c",
    "dew_point_c",
    "rel_humidity_pct",
    "apparent_temp_c",
    "cloud_cover_pct",
    "wind_speed_ms",
    "wind_dir_deg",
    "pressure_hpa",
)
PRECEDING_HOUR = ("precip_mm", "shortwave_wm2")


def test_alignment_keeps_instant_values_and_moves_hourly_totals_back_one_hour():
    table = weather.parse_year(as_bytes(answer(hours("2021-07-01", 6))), 2021, "era5.json")
    aligned = weather.align_to_hour_start(table)
    assert list(aligned.columns) == list(table.columns)
    assert len(aligned) == len(table)

    dallas = aligned[aligned["county"] == "dallas"].set_index("ts_utc")
    t = utc("2021-07-01 02:00")  # hour number 2
    number = {column: v for v, column in enumerate(config.WEATHER_VARIABLES.values())}
    assert sorted(INSTANT + PRECEDING_HOUR) == sorted(number)  # every column is checked
    # A temperature stamped 02:00 is the state at 02:00, the start of the hour 02:00 to 03:00.
    for column in INSTANT:
        assert dallas.loc[t, column] == number[column] * 1000 + 2, column
    # Rain and sunshine over 02:00 to 03:00 are the values stamped 03:00 (hour number 3).
    for column in PRECEDING_HOUR:
        assert dallas.loc[t, column] == number[column] * 1000 + 3, column


def test_alignment_leaves_the_last_hour_without_its_totals():
    table = weather.parse_year(as_bytes(answer(hours("2021-07-01", 6))), 2021, "era5.json")
    last = weather.align_to_hour_start(table).set_index("ts_utc").loc[utc("2021-07-01 05:00")]
    assert last[["precip_mm", "shortwave_wm2"]].isna().all(axis=None)
    assert last[["temp_c", "cloud_cover_pct", "pressure_hpa"]].notna().all(axis=None)


def test_alignment_never_mixes_counties():
    table = weather.parse_year(as_bytes(answer(hours("2021-07-01", 6))), 2021, "era5.json")
    aligned = weather.align_to_hour_start(table)
    denton = aligned[aligned["county"] == "denton"].set_index("ts_utc")
    assert denton.loc[utc("2021-07-01 00:00"), "precip_mm"] == 4 * 1000 + 3 * 100 + 1


# --- the request ------------------------------------------------------------------------------


def test_the_request_url_is_the_one_that_was_tried_by_hand():
    assert download.weather_url(2023, date(2026, 11, 28)) == (
        "https://archive-api.open-meteo.com/v1/archive"
        "?latitude=32.809819,32.764453,33.112899,33.116408"
        "&longitude=-96.787649,-97.247663,-96.690642,-97.014655"
        "&start_date=2023-01-01&end_date=2023-12-31"
        "&hourly=temperature_2m,dew_point_2m,relative_humidity_2m,apparent_temperature,"
        "precipitation,cloud_cover,shortwave_radiation,wind_speed_10m,wind_direction_10m,"
        "surface_pressure"
        "&models=era5&timezone=GMT&timeformat=iso8601"
        "&temperature_unit=celsius&wind_speed_unit=ms&precipitation_unit=mm"
    )


def test_the_newest_year_is_asked_for_only_up_to_the_end_of_era5():
    url = download.weather_url(2026, date(2026, 11, 28))
    assert "start_date=2026-01-01&end_date=2026-11-28&" in url


# --- downloading ------------------------------------------------------------------------------

META = b'{"data_end_time":1795910400,"temporal_resolution_seconds":3600}'  # 2026-11-29T00:00Z
LAST_DAY = date(2026, 11, 28)


class FakeClient:
    """Stands in for download.Client: answers from a dict and records what it was asked."""

    def __init__(self, answers: dict[str, bytes]):
        self.answers = {config.OPEN_METEO_ERA5_META_URL: META, **answers}
        self.asked: list[str] = []

    def get(self, url, *, pause, known=None):
        self.asked.append(url)
        return download.Fetched(url, self.answers[url], "application/json", None, None)


@pytest.fixture
def raw(tmp_path, monkeypatch):
    """Point the downloader at an empty raw folder."""
    folder = tmp_path / "raw"
    monkeypatch.setattr(config, "RAW_DIR", folder)
    monkeypatch.setattr(config, "RAW_WEATHER_DIR", folder / "openmeteo")
    monkeypatch.setattr(config, "MANIFEST_JSON", folder / "manifest.json")
    return folder


@functools.cache
def year_2025() -> bytes:
    return as_bytes(answer(hours("2025-01-01", 8760)))


@functools.cache
def year_2026(published_days: int) -> bytes:
    # Asked for up to 28 November: 332 days, of which the first `published_days` have values.
    return as_bytes(answer(hours("2026-01-01", 332 * 24), published_days * 24))


def test_weather_is_saved_per_year_and_recorded(raw):
    urls = {year: download.weather_url(year, LAST_DAY) for year in (2025, 2026)}
    client = FakeClient({urls[2025]: year_2025(), urls[2026]: year_2026(332)})
    lines: list[str] = []
    download.download_weather(range(2025, 2028), force=False, client=client, log=lines.append)

    assert client.asked == [config.OPEN_METEO_ERA5_META_URL, urls[2025], urls[2026]]
    assert (raw / "openmeteo" / "2025" / "era5.json").read_bytes() == year_2025()
    assert "weather 2027: ERA5 has nothing for this year yet" in lines
    manifest = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
    assert sorted(manifest) == ["openmeteo/2025/era5.json", "openmeteo/2026/era5.json"]
    entry = manifest["openmeteo/2026/era5.json"]
    assert entry["url"] == urls[2026]
    assert entry["bytes"] == len(year_2026(332))
    assert set(entry) == {"url", "fetched_at_utc", "bytes", "sha256"}  # no ETag was sent


def test_open_meteo_is_credited_before_the_first_request(raw):
    url = download.weather_url(2025, LAST_DAY)
    client = FakeClient({url: year_2025()})
    lines: list[tuple[int, str]] = []  # each line with the number of requests made before it
    download.download_weather(
        [2025],
        force=False,
        client=client,
        log=lambda line: lines.append((len(client.asked), line)),
    )
    requests_before, notice = lines[0]
    assert requests_before == 0
    assert "Weather data by Open-Meteo.com, licensed CC BY 4.0" in notice
    assert "the free API is for non-commercial use" in notice
    assert "https://open-meteo.com/en/licence" in notice
    assert "https://open-meteo.com/en/terms" in notice
    assert "\n" not in notice and sum("Open-Meteo.com" in line for _, line in lines) == 1


def test_a_whole_year_is_never_asked_for_again_but_an_unfinished_one_is(raw):
    urls = {year: download.weather_url(year, LAST_DAY) for year in (2025, 2026)}
    answers = {urls[2025]: year_2025(), urls[2026]: year_2026(332)}
    download.download_weather([2025, 2026], force=False, client=FakeClient(answers), log=print)

    client = FakeClient(answers)
    download.download_weather([2025, 2026], force=False, client=client, log=print)
    assert client.asked == [config.OPEN_METEO_ERA5_META_URL, urls[2026]]

    client = FakeClient(answers)
    download.download_weather([2025, 2026], force=True, client=client, log=print)
    assert client.asked == [config.OPEN_METEO_ERA5_META_URL, urls[2025], urls[2026]]


def test_a_whole_year_asked_for_with_other_settings_is_fetched_again(raw, monkeypatch):
    # Keeping it would leave the years on disk from two different sources.
    urls = {year: download.weather_url(year, LAST_DAY) for year in (2025, 2026)}
    answers = {urls[2025]: year_2025(), urls[2026]: year_2026(332)}
    download.download_weather([2025, 2026], force=False, client=FakeClient(answers), log=print)

    monkeypatch.setattr(config, "OPEN_METEO_MODEL", "era5_land")
    urls = {year: download.weather_url(year, LAST_DAY) for year in (2025, 2026)}
    client = FakeClient({urls[2025]: year_2025(), urls[2026]: year_2026(332)})
    lines: list[str] = []
    download.download_weather([2025, 2026], force=False, client=client, log=lines.append)
    assert client.asked == [config.OPEN_METEO_ERA5_META_URL, urls[2025], urls[2026]]
    assert (
        "weather 2025: the copy on disk was asked for with other settings than config gives "
        "now; fetching it again"
    ) in lines
    manifest = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["openmeteo/2025/era5.json"]["url"] == urls[2025]


def test_an_answer_that_is_not_weather_is_not_saved(raw):
    url = download.weather_url(2025, LAST_DAY)
    client = FakeClient({url: b'{"error":true,"reason":"Hourly API request limit exceeded."}'})
    with pytest.raises(download.DownloadError, match="not the file expected.*Nothing was saved"):
        download.download_weather([2025, 2026], force=False, client=client, log=print)
    assert client.asked == [config.OPEN_METEO_ERA5_META_URL, url]  # 2026 was never asked for
    assert not (raw / "openmeteo").exists()


def test_metadata_without_an_end_time_stops_the_run(raw):
    client = FakeClient({config.OPEN_METEO_ERA5_META_URL: b'{"status":"maintenance"}'})
    with pytest.raises(download.DownloadError, match="no usable data_end_time"):
        download.download_weather([2025], force=False, client=client, log=print)


@pytest.mark.parametrize(
    "readable",
    [0, 1],
    ids=["when it is checked", "when it is read to see whether the year is whole"],
)
def test_a_copy_that_the_system_will_not_let_be_read_stops_the_run(raw, monkeypatch, readable):
    url = download.weather_url(2025, LAST_DAY)
    download.download_weather([2025], force=False, client=FakeClient({url: year_2025()}), log=print)
    path = raw / "openmeteo" / "2025" / "era5.json"
    before = path.read_bytes(), (raw / "manifest.json").read_bytes()
    real = Path.read_bytes
    reads = 0

    def read_bytes(self):
        # As Windows does while another program holds the file. The copy is read twice,
        # and the first `readable` reads of it still succeed.
        nonlocal reads
        if self == path:
            reads += 1
            if reads > readable:
                raise PermissionError(13, "Permission denied", str(self))
        return real(self)

    client = FakeClient({url: year_2025()})
    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", read_bytes)
        with pytest.raises(download.DownloadError) as caught:
            download.download_weather([2025], force=False, client=client, log=print)
    assert str(caught.value) == (
        f"{path} could not be read (Permission denied); another program may have it open. "
        "Close it and run the same command again."
    )
    # The copy may be whole: the year is neither asked for again nor replaced.
    assert client.asked == [config.OPEN_METEO_ERA5_META_URL]
    assert (path.read_bytes(), (raw / "manifest.json").read_bytes()) == before


# --- the HTTP client itself, on a fake transport (nothing here touches the network) --------------


class FakeTransport(requests.adapters.BaseAdapter):
    """Hands out prepared answers in place of the network and keeps what was sent."""

    def __init__(self, *answers: tuple[int, dict[str, str], bytes]):
        super().__init__()
        self.answers = list(answers)
        self.sent: list[requests.PreparedRequest] = []
        self.options: list[dict] = []  # how each request was to be sent: timeout, stream, ...

    def send(self, request, **kwargs):
        self.sent.append(request)
        self.options.append(kwargs)
        status, headers, body = self.answers.pop(0)
        response = requests.Response()
        response.status_code = status
        response.reason = "OK" if status == 200 else "Not OK"
        response.headers.update(headers)
        response.raw = io.BytesIO(body)
        response.url = request.url
        response.request = request
        return response

    def close(self):
        pass


def client_on(*answers) -> tuple[download.Client, FakeTransport, list[float]]:
    transport = FakeTransport(*answers)
    session = requests.Session()
    session.mount("https://", transport)
    waits: list[float] = []
    return download.Client(session=session, sleep=waits.append), transport, waits


def test_client_names_itself_and_waits_between_calls_to_the_same_site():
    client, transport, waits = client_on((200, {}, b"one"), (200, {}, b"two"), (200, {}, b"three"))
    client.get("https://a.example/x", pause=15)
    assert waits == []  # nothing to wait for before the first call
    client.get("https://a.example/y", pause=15)
    client.get("https://b.example/z", pause=2)  # another site: no wait
    assert waits == [15]
    assert {request.headers["User-Agent"] for request in transport.sent} == {config.USER_AGENT}


def test_client_bounds_the_wait_and_reads_the_answer_as_it_comes():
    # Together they keep a stalled or endless answer from holding the run forever: the
    # timeout limits every wait for the server, and a streamed body can be cut off early.
    client, transport, _ = client_on((200, {}, b"body"))
    client.get("https://a.example/file.zip", pause=0)
    assert transport.options[0]["timeout"] == config.REQUEST_TIMEOUT_SECONDS
    assert transport.options[0]["stream"] is True


def test_client_sends_no_password_from_a_netrc_file(tmp_path, monkeypatch):
    # requests would otherwise send the "default" entry of a netrc file to every site.
    netrc = tmp_path / "netrc"
    netrc.write_text("default login someone password not-a-real-secret\n", encoding="ascii")
    monkeypatch.setenv("NETRC", str(netrc))
    client, transport, _ = client_on((200, {}, b"body"))
    client.get("https://a.example/file.zip", pause=0)
    assert "Authorization" not in transport.sent[0].headers


def test_client_returns_the_body_and_the_headers_worth_keeping():
    headers = {
        "ETag": '"abc"',
        "Last-Modified": "Fri, 06 Nov 2026 19:50:00 GMT",
        "Content-Type": "application/zip",
    }
    client, _, _ = client_on((200, headers, b"PK\x03\x04 bytes"))
    got = client.get("https://a.example/file.zip", pause=0)
    assert got == download.Fetched(
        "https://a.example/file.zip",
        b"PK\x03\x04 bytes",
        "application/zip",
        '"abc"',
        "Fri, 06 Nov 2026 19:50:00 GMT",
    )


@pytest.mark.parametrize("status", [403, 429, 500, 503])
def test_client_stops_on_a_refusal_and_does_not_try_again(status):
    body = b'{"error":true,"reason":"Minutely API request limit exceeded."}'
    client, transport, waits = client_on((status, {}, body), (200, {}, b"must never be asked for"))
    with pytest.raises(download.DownloadError) as caught:
        client.get("https://a.example/v1/archive", pause=15)
    message = str(caught.value)
    assert f"HTTP {status}" in message
    assert "Stopped without retrying" in message
    assert "request limit exceeded" in message  # what the server said is passed on
    assert len(transport.sent) == 1 and waits == []


def test_a_refusal_is_described_in_printable_ascii_only():
    body = b"\x1b]0;new title\x07<b>Forbidden</b>\x00 \xff\xfe caf\xc3\xa9"
    client, _, _ = client_on((403, {}, body))
    with pytest.raises(download.DownloadError) as caught:
        client.get("https://a.example/file.zip", pause=0)
    message = str(caught.value)
    assert message.isascii() and message.isprintable()
    assert "]0;new title <b>Forbidden</b>" in message


def test_control_characters_from_a_server_never_reach_the_terminal(monkeypatch, capsys):
    # http.client keeps an ESC or a BEL in the reason phrase, and printed raw they could
    # move the cursor, clear the screen or rename the window.
    class Hostile(FakeTransport):
        def send(self, request, **kwargs):
            response = super().send(request, **kwargs)
            response.reason = "Forbidden\x1b]0;new title\x07\x1b[2J"
            return response

    session = requests.Session()
    session.mount("https://", Hostile((403, {}, b"no")))

    def refused(years, *, only, force):
        download.Client(session=session).get("https://a.example/file.zip", pause=0)

    monkeypatch.setattr(download, "download_all", refused)
    assert cli.main(["download"]) == 1
    printed = capsys.readouterr().err
    assert "HTTP 403 Forbidden]0;new title[2J." in printed
    assert "\x1b" not in printed and "\x07" not in printed


def test_client_asks_conditionally_and_reports_an_unchanged_file_as_none():
    known = {"etag": '"abc"', "last_modified": "Fri, 06 Nov 2026 19:50:00 GMT"}
    client, transport, _ = client_on((304, {}, b""))
    assert client.get("https://a.example/file.zip", pause=0, known=known) is None
    assert transport.sent[0].headers["If-None-Match"] == '"abc"'
    assert transport.sent[0].headers["If-Modified-Since"] == "Fri, 06 Nov 2026 19:50:00 GMT"


def test_an_unchanged_answer_to_a_question_that_was_not_asked_is_refused():
    # A 304 means "the file you hold is current", which makes sense only after a conditional
    # request. Without one there is no file on disk to keep, so the run must stop.
    client, _, _ = client_on((304, {}, b""))
    with pytest.raises(download.DownloadError, match="HTTP 304"):
        client.get("https://a.example/file.zip", pause=0)


def test_an_answer_labelled_as_a_web_page_is_not_saved(raw):
    url = download.weather_url(2025, LAST_DAY)

    class WebPages(FakeClient):
        def get(self, url, *, pause, known=None):
            fetched = super().get(url, pause=pause, known=known)
            return dataclasses.replace(fetched, content_type="text/html; charset=utf-8")

    client = WebPages({url: year_2025()})  # good weather, but the server calls it a web page
    with pytest.raises(download.DownloadError, match="web page instead of the file"):
        download.download_weather([2025], force=False, client=client, log=print)
    assert not (raw / "openmeteo").exists()


def test_client_does_not_follow_redirects():
    client, transport, _ = client_on(
        (302, {"Location": "https://elsewhere.example/login"}, b""), (200, {}, b"a login page")
    )
    with pytest.raises(download.DownloadError, match="redirects are not followed"):
        client.get("https://a.example/file.zip", pause=0)
    assert len(transport.sent) == 1


def test_client_gives_up_on_a_body_far_larger_than_any_expected_file(monkeypatch):
    monkeypatch.setattr(config, "MAX_DOWNLOAD_BYTES", 1000)
    client, _, _ = client_on((200, {}, b"x" * 5000))
    with pytest.raises(download.DownloadError, match="more than 1,000 bytes"):
        client.get("https://a.example/file.zip", pause=0)


def test_client_reports_a_failed_connection_without_retrying():
    class Unreachable(FakeTransport):
        def send(self, request, **kwargs):
            self.sent.append(request)
            raise requests.ConnectionError("no route to host")

    transport = Unreachable()
    session = requests.Session()
    session.mount("https://", transport)
    with pytest.raises(download.DownloadError, match="the request failed.*Not retried"):
        download.Client(session=session).get("https://a.example/file.zip", pause=0)
    assert len(transport.sent) == 1
