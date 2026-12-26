# Copyright (c) 2026 Esad Kopru
# SPDX-License-Identifier: MIT
"""The outlines of the weather zones, for the results map and for the maps in the report.

docs/index.html, the map of the counties, carries the outline of every Texas county (the
Census Bureau's 2025 cartographic boundary file at 1:5,000,000) and the weather zone it is
drawn in: the zone where ERCOT's ZIP-code table puts most of its land. This module reads
both from there, so the two maps cannot disagree, and joins the counties of a zone into
one shape by dropping every edge that two of them share. "How this map is made" on that
page says how the zones were worked out and what the outlines leave out.

The projection is the Albers equal-area conic with the parameters of Texas Centric Albers
(EPSG:3083): a map that shades areas by a value should not make some of them look bigger
than they are. It is worked out on a sphere, which at this scale moves nothing by more
than a fraction of a line's width.

Coordinates come out in km, x to the east and y to the SOUTH (as SVG counts), from the
north-west corner of the box around Texas.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from dfwload import config, results

Point = tuple[int, int]  # longitude and latitude in thousandths of a degree
Ring = list[Point]  # closed: the last point joins the first, which is not repeated
Line = list[tuple[float, float]]  # km east and south

# Texas Centric Albers Equal Area, EPSG:3083: the two standard parallels, the origin and
# the central meridian, in degrees.
_PARALLELS, _ORIGIN, _MERIDIAN = (27.5, 35.0), 18.0, -100.0
_EARTH_RADIUS_KM = 6371.0088  # the mean radius
# The element of docs/index.html that holds its data, as JSON on one line.
_DATA = re.compile(r'<script type="application/json" id="data">(.*?)</script>', re.DOTALL)

FOUR_COUNTIES = ("Dallas", "Tarrant", "Collin", "Denton")


@dataclass(frozen=True)
class Shapes:
    """Everything the maps draw, in km on the projected plane."""

    width: float
    height: float
    zones: dict[str, list[Line]]  # zone key -> its outline: closed rings
    unlisted: list[Line]  # the counties that ERCOT's table leaves out, joined
    four: list[Line]  # the project's four counties, joined
    texas: list[Line]  # the outline of the state
    counties: list[Line]  # every border between two counties, once: open lines
    labels: dict[str, tuple[float, float]]  # zone key -> the middle of its name
    counts: dict[str, int]  # zone key -> how many counties are drawn in it


def read_shapes(page: Path | None = None) -> Shapes:
    """Read the counties from docs/index.html, project them and join them into zones."""
    page = config.COUNTY_MAP_HTML if page is None else page
    found = _DATA.search(page.read_text(encoding="utf-8"))
    if not found:
        raise results.ResultsError(f"{page} has no map data to read the outlines from")
    data = json.loads(found[1])
    keys = {zone.code: zone.key for zone in results.ZONES}

    rings: dict[str | None, list[Ring]] = defaultdict(list)
    counts: dict[str, int] = dict.fromkeys(config.ZONES, 0)
    four: list[Ring] = []
    for county in data["counties"]:
        parts = [_clockwise(_decode(shape)) for shape in county["shape"]]
        key = keys.get(county["zone"])  # None: not in ERCOT's table
        rings[key] += parts
        if key is not None:
            counts[key] += 1
        if county["name"] in FOUR_COUNTIES:
            four += parts
    everything = [ring for parts in rings.values() for ring in parts]
    texas = dissolve(everything)

    corners = [albers(x / 1000, y / 1000) for ring in texas for x, y in ring]
    west, east = min(x for x, _ in corners), max(x for x, _ in corners)
    south, north = min(y for _, y in corners), max(y for _, y in corners)

    def place(lon: float, lat: float) -> tuple[float, float]:
        x, y = albers(lon, lat)
        return x - west, north - y

    def placed(lines: Iterable[Ring]) -> list[Line]:
        return [[place(x / 1000, y / 1000) for x, y in line] for line in lines]

    return Shapes(
        width=east - west,
        height=north - south,
        zones={key: placed(dissolve(rings[key])) for key in config.ZONES},
        unlisted=placed(dissolve(rings[None])),
        four=placed(dissolve(four)),
        texas=placed(texas),
        counties=placed(shared_borders(everything)),
        labels={keys[z["code"]]: place(*z["label"]) for z in data["zones"] if z["code"] in keys},
        counts=counts,
    )


def albers(lon: float, lat: float) -> tuple[float, float]:
    """Km east of the central meridian and north of the origin's parallel."""
    first, second = (math.sin(math.radians(p)) for p in _PARALLELS)
    n = (first + second) / 2
    c = math.cos(math.radians(_PARALLELS[0])) ** 2 + 2 * n * first

    def radius(degrees: float) -> float:
        return _EARTH_RADIUS_KM * math.sqrt(c - 2 * n * math.sin(math.radians(degrees))) / n

    angle = n * math.radians(lon - _MERIDIAN)
    return radius(lat) * math.sin(angle), radius(_ORIGIN) - radius(lat) * math.cos(angle)


def dissolve(rings: Iterable[Ring]) -> list[Ring]:
    """Join shapes that touch: keep the edges that only one of them has.

    Neighbours in the file share their border point by point, and with every ring turned
    the same way round they run along it in opposite directions. So an edge whose reverse
    is there too lies inside the joined shape and goes; the rest closes into its outline.
    """
    edges = {edge for ring in rings for edge in _edges(ring)}
    onward: dict[Point, list[Point]] = defaultdict(list)
    for start, end in sorted(edges):  # sorted: the same shapes give the same rings
        if (end, start) not in edges:
            onward[start].append(end)
    joined: list[Ring] = []
    for first in sorted(onward):
        while onward[first]:
            ring, here = [first], onward[first].pop()
            while here != first:
                ring.append(here)
                here = onward[here].pop()
            joined.append(ring)
    return joined


def shared_borders(rings: Iterable[Ring]) -> list[Ring]:
    """The borders between neighbours, each once, as lines from one junction to the next."""
    edges = {edge for ring in rings for edge in _edges(ring)}
    # Each border is there in both directions; the one that starts at the smaller point stays.
    ends: dict[Point, set[Point]] = defaultdict(set)
    for start, end in edges:
        if (end, start) in edges:
            ends[start].add(end)
            ends[end].add(start)
    junctions = [point for point in sorted(ends) if len(ends[point]) != 2]
    lines: list[Ring] = []
    # From every junction first; what is left then are closed loops without one.
    for first in [*junctions, *sorted(ends)]:
        while ends[first]:
            line, here = [first], first
            while ends[here]:
                following = min(ends[here])
                ends[here].discard(following)
                ends[following].discard(here)
                line.append(following)
                here = following
                if here in junctions or here == first:
                    break
            lines.append(line)
    return lines


def _decode(shape: list[int]) -> Ring:
    """A ring as the page stores it: the first point, then the step to each next one."""
    x, y = shape[0], shape[1]
    ring = [(x, y)]
    for dx, dy in zip(shape[2::2], shape[3::2], strict=True):
        x, y = x + dx, y + dy
        if (x, y) != ring[-1]:
            ring.append((x, y))
    return ring[:-1] if len(ring) > 1 and ring[0] == ring[-1] else ring


def _clockwise(ring: Ring) -> Ring:
    """The ring turned so that the land lies on the right of the way it runs."""
    twice_area = sum(a[0] * b[1] - b[0] * a[1] for a, b in _edges(ring))
    return ring[::-1] if twice_area > 0 else ring


def _edges(ring: Ring) -> list[tuple[Point, Point]]:
    return list(zip(ring, [*ring[1:], ring[0]], strict=True))
