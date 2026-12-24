"""Fetch drivable OSM ways, and the railways and paths that cross them, from an Overpass server, cached on disk.

For development only. The public Overpass servers are a shared resource with
fair-use limits, so every response is cached and a repeated build never asks
twice. Production reads a local Geofabrik extract instead.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import httpx

from mapcreator.config import Settings
from mapcreator.providers import cache as cache_io

# Classes a car may be routed along. `service` and `track` are left out so a route between sparse waypoints doesn't
# wander through car parks or forestry tracks: the tracks and public service roads a route may use come from the
# service query (`route_way`), and cost five times as much (`graph.TRACK_FACTOR`).
DRIVABLE = (
    "motorway|trunk|primary|secondary|tertiary|unclassified|residential|living_street|road|"
    "motorway_link|trunk_link|primary_link|secondary_link|tertiary_link"
)
# The ways a query keeps, before its bounding box. ATTRIBUTION.txt quotes it when the roads came from Overpass.
ROADS_FILTER = f'way["highway"~"^({DRIVABLE})$"]'
# What can cross a road without being one: railways (in use, disused or abandoned) and paths. Never routed on. They
# are kept so a footbridge or rail bridge over the route, or a path or line under its bridge, can be found and drawn.
# Trams lie in the streets they run along: `core.railways` draws them, and no bridge is looked for on their account.
RAILWAYS = "rail|light_rail|narrow_gauge|disused|abandoned|tram"
PATHS = "footway|cycleway|path|pedestrian|steps|bridleway"
RAILWAYS_FILTER = f'way["railway"~"^({RAILWAYS})$"]'
PATHS_FILTER = f'way["highway"~"^({PATHS})$"]'
# Service roads (driveways among them) and tracks: never given a stub or taken for a crossing. They're kept so
# roadside furniture, guard rails and trees stay out of their mouths where they meet the route, and a route may use
# the tracks and the public service roads among them (`route_way`).
SERVICE = "service|track"
# Purpose-built circuits (`highway=raceway`). Asked for with the service roads, as a route may use them the same way:
# only where a point is on one (`route_way`).
RACEWAY = "raceway"
SERVICE_FILTER = f'way["highway"~"^({SERVICE}|{RACEWAY})$"]'
# What stands beside a raceway, asked for only round one the route drives (`roads.venue_for_bbox`): its barriers, its
# sand and gravel, and its buildings.
VENUE_BARRIERS = "wall|fence|guard_rail|jersey_barrier|tyres|retaining_wall|block"
VENUE_NATURAL = "sand|shingle|gravel"
VENUE_FILTERS = (f'way["barrier"~"^({VENUE_BARRIERS})$"]', f'way["natural"~"^({VENUE_NATURAL})$"]',
                 'way["building"]', 'way["building:part"]')

# The bus stops, and the relations that ban a turn: left, right or a U-turn.
BUS_STOPS_FILTER = 'node["highway"="bus_stop"]'
TURN_BANS = "no_left_turn|no_right_turn|no_u_turn"
TURN_BANS_FILTER = f'relation["type"="restriction"]["restriction"~"^({TURN_BANS})$"]'


def public_service(tags: dict) -> bool:
    """A public service road: `highway=service` with no `service=*` subtype, so not a driveway, a car park's aisle, an
    alley, a drive-through or an emergency access. A route may use one (the maintainer's decision of 11 Dec 2026),
    under the same access rules as a track (`graph.refusal`)."""
    return tags.get("highway") == "service" and not str(tags.get("service") or "").strip()


def route_way(tags: dict) -> bool:
    """Whether a service query's way is one a route may be found on, as well as the roads: a track, or a public service
    road (`public_service`), or a raceway. Its tags still decide whether a route may use it (`graph.refusal`)."""
    return tags.get("highway") in ("track", RACEWAY) or public_service(tags)


def _box(south: float, west: float, north: float, east: float) -> str:
    return f"({south:.6f},{west:.6f},{north:.6f},{east:.6f})"


def query_for_bbox(south: float, west: float, north: float, east: float) -> str:
    return (
        "[out:json][timeout:180];\n"
        f"{ROADS_FILTER}{_box(south, west, north, east)};\n"
        "(._;>;);\nout body;\n"
    )


def railways_and_paths_query_for_bbox(south: float, west: float, north: float, east: float) -> str:
    """The railways and paths in a box, with their nodes: the ways the local index keeps of them (`index.py`)."""
    box = _box(south, west, north, east)
    return (
        "[out:json][timeout:180];\n"
        f"({RAILWAYS_FILTER}{box};{PATHS_FILTER}{box};);\n"
        "(._;>;);\nout body;\n"
    )


def service_query_for_bbox(south: float, west: float, north: float, east: float) -> str:
    """The service roads, tracks and raceways in a box, with their nodes: the ways the local index keeps of them
    (`index.py`)."""
    return (
        "[out:json][timeout:180];\n"
        f"{SERVICE_FILTER}{_box(south, west, north, east)};\n"
        "(._;>;);\nout body;\n"
    )


def street_details_query_for_bbox(south: float, west: float, north: float, east: float) -> str:
    """The bus stops and turn bans in a box: what the local index keeps of them (`index.street_details`)."""
    box = _box(south, west, north, east)
    return f"[out:json][timeout:180];\n({BUS_STOPS_FILTER}{box};{TURN_BANS_FILTER}{box};);\nout body;\n"


def venue_query_for_bbox(south: float, west: float, north: float, east: float) -> str:
    """What stands beside a raceway in a box, with its nodes (`VENUE_FILTERS`)."""
    box = _box(south, west, north, east)
    return ("[out:json][timeout:180];\n"
            f"({''.join(f'{f}{box};' for f in VENUE_FILTERS)});\n"
            "(._;>;);\nout body;\n")


def fetch(query: str, settings: Settings, *, refresh: bool = False) -> dict:
    cache = settings.cache_dir / "osm" / (hashlib.sha256(query.encode()).hexdigest()[:24] + ".json")
    if not refresh:
        cached = cache_io.read_json(cache)
        if cached is not None:
            return cached
    data = _post(query, settings)
    # Overpass reports a timeout or memory limit as a normal answer with a "remark" and partial (or no)
    # elements. Use it, but don't keep it, or every later build in this box would see the partial roads.
    if not data.get("remark"):
        cache_io.write_json(cache, data)
    return data


def _post(query: str, settings: Settings) -> dict:
    headers = {"User-Agent": settings.user_agent}
    for attempt in range(4):
        try:
            r = httpx.post(settings.overpass_url, data={"data": query}, timeout=240, headers=headers)
            r.raise_for_status()
            return r.json()
        except httpx.HTTPError:
            if attempt == 3:
                raise
            time.sleep(10 * (attempt + 1))
    raise RuntimeError("unreachable")


def load_cached(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
