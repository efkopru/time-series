# Copyright (c) 2026 Esad Kopru
# SPDX-License-Identifier: MIT
"""What every test runs under: no test may reach the network.

pytest reads a file of this name before the test files of its folder, without being told
to, and a fixture made here with autouse=True wraps every test, whether or not the test
names it. There is one such fixture, no_network.

The package reaches the network in one place only: the requests session inside
dfwload.download.Client. Closing that one door therefore covers all four sources.

This file reads nothing in data/ and skips no test: `uv run pytest` runs every test of
this folder under the fixture, and so does a run of one file, such as
`uv run pytest tests/test_weather.py`.
"""

from __future__ import annotations

import pytest
import requests


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Make every real HTTP request fail the test that sends it.

    The download code is tested through fake transports and fake clients. A test that
    forgets to mount one, or asks for an address its fake does not know, would otherwise
    reach the real sites: ERCOT, Open-Meteo, the Census Bureau and EIA owe this project
    nothing.
    pytest.fail stops the test even inside code that catches request errors.
    """

    def refuse(adapter, request, **kwargs):
        """Stand in for HTTPAdapter.send: name the request and fail, sending nothing."""
        # What pytest.fail raises is not an Exception (it derives from BaseException), so
        # the `except` in download.Client.get, which catches request errors, lets it pass.
        pytest.fail(f"a test tried to reach the network: {request.method} {request.url}")

    # HTTPAdapter.send is where a requests session hands over every http:// and https://
    # request, unless an adapter of another kind was mounted on the session. The fake
    # transports of the download tests (FakeTransport in test_weather.py, Site in
    # test_download_eia.py) are such adapters, so they still answer. monkeypatch puts the
    # real method back when the test ends.
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", refuse)
