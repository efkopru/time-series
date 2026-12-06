"""What every test runs under: no test may reach the network."""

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
        pytest.fail(f"a test tried to reach the network: {request.method} {request.url}")

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", refuse)
