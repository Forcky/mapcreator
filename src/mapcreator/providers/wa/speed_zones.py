"""Western Australia's legal speed limits, read from a local mirror: Main Roads WA's "Legal Speed Limits".

**A speed zone is its own feature,** as the other states' are (`providers.nsw.speed_zones`): the zones say only what the
signs beside a road read. The road's centreline, tags and routing stay OpenStreetMap's alone, and OSM's `maxspeed`
still decides what is the road's own. The zones set only the speed signs and the limit a bend's curve markers are judged
against (`core.speed_zones`, `core.furniture`).

**The dataset:** layer 8 of Main Roads' open data service (`providers.wa.main_roads`): the limit on every public road
in its road information system, State and local. **Its licence** is CC BY 4.0 (`PORTAL`, read 26 Dec 2026).

**Only a limit given as a number is kept** (`limit_of`). The rest are the State's default limits, which apply because
no sign says otherwise: taking those would stand signs where there are none. OSM's `maxspeed` holds there.

A limit applies both ways: a divided road's carriageways are lines of their own, and `core.speed_zones` matches a route
to the nearest.

**Where it comes from.** A build never fetches it. An operator job (`scripts/mirror_speed_limits.py --state wa`,
outside the worker) pages the layer into one SQLite file in longitude and latitude (WA spans MGA zones 49 to 52), which
the worker reads by box (`wa_speed_limits` in the settings, `MAPCREATOR_WA_SPEED_LIMITS`). For development only, `live`
reads the layer itself, cached per box; never set it on a worker.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from mapcreator.providers import speed_zones as mirror
from mapcreator.providers.speed_zones import SpeedZones, Zone, chains
from mapcreator.providers.wa import main_roads

SOURCE = "wa_speed_zones"
LAYER = 8
PORTAL = f"{main_roads.CATALOGUE}mrwa-legal-speed-limits"
FIELDS = "OBJECTID,ROAD,ROAD_NAME,CWY,SPEED_LIMIT"
MIRROR_EPSG = 4326  # the mirror's lines are in longitude and latitude: WA spans four MGA zones
ATTRIBUTION = main_roads.attribution(
    "Legal Speed Limits", note="Used for the speed signs and curve markers only; default limits are left out.")


def limit_of(v) -> int | None:
    """The limit (km/h) where the layer gives a plain number ("60km/h"), None for a default limit's sentence."""
    m = re.fullmatch(r"\s*(\d{2,3})(?:\.0+)?\s*(?:km/?h)?\s*", str(v if v is not None else ""), re.IGNORECASE)
    return int(m.group(1)) if m else None


def zones_from(feature: dict, first_id: int) -> list[Zone]:
    """A feature's zones, a line each (ids from `first_id` up); none where it has no limit of its own, or no line."""
    a, g = feature.get("attributes") or {}, feature.get("geometry") or {}
    limit = limit_of(a.get("SPEED_LIMIT"))
    if limit is None:
        return []
    road, cway, name = (str(a.get(k) or "").strip() for k in ("ROAD", "CWY", "ROAD_NAME"))
    return [Zone(first_id + k, road, cway, name, limit, limit, line)
            for k, line in enumerate(chains(g.get("paths") or []))]


def read(path: str | Path, bbox: tuple[float, float, float, float], epsg: int) -> SpeedZones:
    """The mirror's zones meeting `bbox` (in `epsg`, the route's CRS), their lines in `epsg`."""
    return mirror.read(path, bbox, epsg)


def fetch(bbox: tuple[float, float, float, float] | None = None, epsg: int = MIRROR_EPSG,
          user_agent: str = "mapcreator mirror", progress=None) -> list[Zone]:
    """Every zone with a limit of its own, or those meeting `bbox` (in `epsg`), their lines in `epsg`."""
    out: list[Zone] = []
    for f in main_roads.features(LAYER, FIELDS, bbox=bbox, epsg=epsg, user_agent=user_agent, progress=progress):
        out += zones_from(f, len(out) + 1)
    return out


def write_mirror(path: str | Path, zones: list[Zone], meta: dict, *, epsg: int = MIRROR_EPSG) -> None:
    """Write the mirror at `path`: `zones` (lines in `epsg`) and `meta` (fetched, modified)."""
    mirror.write_mirror(path, zones, {"url": PORTAL, "licence": main_roads.LICENCE} | meta, epsg=epsg, source=SOURCE)


def live(bbox: tuple[float, float, float, float], epsg: int, cache_dir: Path, user_agent: str) -> SpeedZones:
    """Development only: the zones in a box straight from the layer, cached per box as a small mirror."""
    key = hashlib.sha256(repr([epsg] + [round(v) for v in bbox]).encode()).hexdigest()[:16]
    path = Path(cache_dir) / "wa_speed_zones" / f"zones_{key}.sqlite"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        write_mirror(path, fetch(bbox, epsg, user_agent), {}, epsg=epsg)
    return read(path, bbox, epsg)
