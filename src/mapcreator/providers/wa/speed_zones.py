"""Western Australia's legal speed limits, read from a local mirror: Main Roads WA's "Legal Speed Limits".

**A speed zone is its own feature,** as the other states' are (`providers.nsw.speed_zones`): the zones say only what the
signs beside a road read. The road's centreline, tags and routing stay OpenStreetMap's alone, and OSM's `maxspeed`
still decides what is the road's own. The zones set only the speed signs and the limit a bend's curve markers are judged
against (`core.speed_zones`, `core.furniture`).

**The dataset:** "Legal Speed Limits" (`providers.wa.main_roads`), CC BY 4.0 (`PORTAL`, read 26 Dec 2026): the limit on
every public road in Main Roads' road information system, State and local, refreshed weekly (69,849 lines, 24 Dec 2026).

**Only a limit given as a number is kept** (`limit_of`; 16,094 lines). The rest (53,755) read "50km/h applies in built up
areas or 110km/h outside built up areas": the State's default limits, which apply because no sign says otherwise. Taking
those would stand signs where there are none, so OSM's `maxspeed` holds there. School zones are a dataset of their own,
which isn't read.

A limit applies both ways: a divided road's carriageways are lines of their own, and `core.speed_zones` matches a route
to the nearest.

**Where it comes from.** A build never fetches it. An operator job (`scripts/mirror_speed_limits.py --state wa`, outside
the worker) downloads the file (77 MB) into one SQLite file in longitude and latitude (WA spans MGA zones 49 to 52),
which the worker reads by box (`wa_speed_limits` in the settings, `MAPCREATOR_WA_SPEED_LIMITS`). For development only,
`live` makes that file in the cache on first use; never set it on a worker.
"""

from __future__ import annotations

import re
from pathlib import Path

from mapcreator.providers import speed_zones as mirror
from mapcreator.providers.speed_zones import SpeedZones, Zone, chains
from mapcreator.providers.wa import main_roads

SOURCE = "wa_speed_zones"
DATASET = "mrwa-legal-speed-limits"
PORTAL = main_roads.page(DATASET)
MIRROR_EPSG = 4326  # the mirror's lines are in longitude and latitude: WA spans four MGA zones
ATTRIBUTION = main_roads.attribution(
    "Legal Speed Limits", note="Used for the speed signs and curve markers only; default limits are left out.")


def limit_of(v) -> int | None:
    """The limit (km/h) where the layer gives a plain number ("60km/h"), None for a default limit's sentence."""
    m = re.fullmatch(r"\s*(\d{2,3})(?:\.0+)?\s*(?:km/?h)?\s*", str(v if v is not None else ""), re.IGNORECASE)
    return int(m.group(1)) if m else None


def zones_from(feature: dict, first_id: int) -> list[Zone]:
    """A feature's zones, a line each (ids from `first_id` up); none where it has no limit of its own, or no line."""
    p, g = feature.get("properties") or {}, feature.get("geometry") or {}
    limit = limit_of(p.get("SPEED_LIMIT"))
    if limit is None:
        return []
    road, cway, name = (str(p.get(k) or "").strip() for k in ("ROAD", "CWY", "ROAD_NAME"))
    paths = {"LineString": lambda c: [c], "MultiLineString": lambda c: c}.get(g.get("type"), lambda c: [])(
        g.get("coordinates") or [])
    return [Zone(first_id + k, road, cway, name, limit, limit, line) for k, line in enumerate(chains(paths))]


def read(path: str | Path, bbox: tuple[float, float, float, float], epsg: int) -> SpeedZones:
    """The mirror's zones meeting `bbox` (in `epsg`, the route's CRS), their lines in `epsg`."""
    return mirror.read(path, bbox, epsg)


def fetch(user_agent: str = "mapcreator mirror", progress=None) -> tuple[list[Zone], str | None]:
    """Every zone with a limit of its own, its lines in longitude and latitude, and the dataset's date (ISO) or None."""
    out: list[Zone] = []
    modified, features = main_roads.download(DATASET, user_agent)
    for n, f in enumerate(features, 1):
        out += zones_from(f, len(out) + 1)
        if progress is not None:
            progress(n)
    return out, modified


def write_mirror(path: str | Path, zones: list[Zone], meta: dict) -> None:
    """Write the mirror at `path`: `zones` (lines in longitude and latitude) and `meta` (fetched, modified)."""
    mirror.write_mirror(path, zones, {"url": PORTAL, "licence": main_roads.LICENCE} | meta, epsg=MIRROR_EPSG,
                        source=SOURCE)


def live(bbox: tuple[float, float, float, float], epsg: int, cache_dir: Path, user_agent: str) -> SpeedZones:
    """Development only: the zones in a box from a mirror made in the cache on first use. A worker reads the
    operator's mirror."""
    path = Path(cache_dir) / "wa_speed_zones.sqlite"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        zones, modified = fetch(user_agent)
        write_mirror(path, zones, {"modified": modified})
    return read(path, bbox, epsg)
