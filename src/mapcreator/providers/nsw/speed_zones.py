"""New South Wales' posted speed zones, read from a local mirror: Transport for NSW's "Speed Zones".

**A speed zone is its own feature,** as Tasmania's and Victoria's are (`providers.vic.speed_zones`): the zones say only
what the signs beside a road read. The road's centreline, tags and routing stay OpenStreetMap's alone, and OSM's
`maxspeed` still decides what is the road's own. The zones set only the speed signs and the limit a bend's curve
markers are judged against (`core.speed_zones`, `core.furniture`).

**The dataset:** "Speed Zones" on Transport for NSW's Open Data Hub (`PORTAL`), refreshed daily and downloaded without a
login as GeoJSON in longitude and latitude (380 MB; 449,075 features, 22 Dec 2026). **Its licence** is CC BY
4.0: the dataset's own record says "Creative Commons Attribution" with no version, and the hub's data licence page,
which its terms (clause 4(b)) make the datasets' licence, says "Unless otherwise stated, the data on the Open Data Hub
is ... licensed under a Creative Commons Attribution 4.0 License", on the condition that Transport for NSW is
attributed as the source (`LICENCE_PAGE`, read 22 Dec 2026).

Each feature has a `Type`, a `Speed` ("50 km/h"), a `Direction` ("Both Directions" on all but 213) and a line, or
several (one 40 km/h area is one feature holding all its streets, joined into a line per chain: `speed_zones.chains`).

**Only limits that are signed at all hours are kept** (`KEPT`): ordinary permanent zones, local traffic areas, high
pedestrian activity areas and shared zones, about 16,000 features. Left out:
- "Default" (429,152 features, 140,000 km): the State's default limit, 50 km/h in a built-up area and 100 km/h
  elsewhere, which applies because no sign says otherwise. Taking it would stand a 100 sign on every gravel lane.
- School zones, school bus, wet weather, variable and toll plaza zones: part-time or changing limits. A school zone's
  or a variable zone's line lies over the road's ordinary zone, which is a feature of its own, so the usual limit
  still stands there.
OSM's `maxspeed` holds wherever no kept zone does.

A zone applies both ways. "One Way" marks a carriageway or a one-way street (207 features), and the file doesn't say
whether its line is drawn the way traffic goes, so its limit is given both ways too; `core.speed_zones` matches a route
to the nearest line, which on a divided road is its own carriageway's.

**Where it comes from.** A build never fetches it. An operator job (`scripts/mirror_speed_limits.py --state nsw`,
outside the worker) streams the file, keeping the posted zones, into one SQLite file in longitude and latitude (NSW
spans MGA zones 54 to 56), which the worker reads by box (`nsw_speed_limits` in the settings,
`MAPCREATOR_NSW_SPEED_LIMITS`). For development only, `live` downloads the file into the cache and reads it from there;
never set it on a worker.
"""

from __future__ import annotations

import codecs
import json
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

from mapcreator.providers import speed_zones as mirror
from mapcreator.providers.base import Attribution
from mapcreator.providers.speed_zones import SpeedZones, Zone, chains

SOURCE = "nsw_speed_zones"
PORTAL = "https://opendata.transport.nsw.gov.au/data/dataset/speed-zones"
LICENCE_PAGE = "https://opendata.transport.nsw.gov.au/datalicence"
HUB = "https://opendata.transport.nsw.gov.au/data/"
RECORD = f"{HUB}api/3/action/package_show?id=speed-zones"  # the dataset's record, which names its files' addresses
FORMAT = "geojson"  # the file taken, by a word of its name: "Speed Zones - GeoJSON Format"
LICENCE = "CC BY 4.0"
MIRROR_EPSG = 4326  # the mirror's lines are in longitude and latitude: NSW spans three MGA zones
KEPT = {"ordinary permanent": "", "local traffic": "local traffic area", "high pedestrian": "high pedestrian area",
        "shared": "shared zone"}  # a kept `Type`, and what a build's report calls it
EXISTING = "existing"  # `Status`: every feature's, 22 Dec 2026
ATTRIBUTION = Attribution(
    dataset='"Speed Zones" from Transport for NSW, via its Open Data Hub',
    holder="© State of New South Wales (Transport for NSW)",
    licence=LICENCE,
    licence_url="https://creativecommons.org/licenses/by/4.0/",
    note="Used for the speed signs and curve markers only; default, school and other part-time zones are left out.",
)


def _limit(v) -> int | None:
    m = re.match(r"\s*(\d+)", str(v or ""))
    return int(m.group(1)) or None if m else None


def zones_from(feature: dict, first_id: int) -> list[Zone]:
    """A GeoJSON feature's zones, a line each (ids from `first_id` up); none where it isn't a posted, all-hours zone
    (`KEPT`), or has no limit or line."""
    p, g = feature.get("properties") or {}, feature.get("geometry") or {}
    kind = str(p.get("Type") or "").strip().lower()
    limit = _limit(p.get("Speed"))
    if kind not in KEPT or limit is None or str(p.get("Status") or EXISTING).strip().lower() != EXISTING:
        return []
    paths = {"LineString": lambda c: [c], "MultiLineString": lambda c: c}.get(g.get("type"), lambda c: [])(
        g.get("coordinates") or [])
    return [Zone(first_id + k, "", "", KEPT[kind], limit, limit, line) for k, line in enumerate(chains(paths))]


def features(chunks: Iterable[bytes]) -> Iterator[dict]:
    """A GeoJSON FeatureCollection's features one at a time from its bytes, so the 380 MB file is never held whole.
    Raises ValueError where the file ends before its list of features does (a download cut short)."""
    decode, parse = codecs.getincrementaldecoder("utf-8-sig")().decode, json.JSONDecoder().raw_decode
    buf, started = "", False
    for chunk in chunks:
        buf += decode(chunk)
        if not started:
            m = re.search(r'"features"\s*:\s*\[', buf)
            if m is None:
                continue
            buf, started = buf[m.end():], True
        at = 0
        while True:
            m = re.compile(r"[\s,]*").match(buf, at)
            at = m.end()
            if buf[at:at + 1] == "]":
                return
            try:
                f, at = parse(buf, at)
            except ValueError:
                break  # the rest of this feature is in the next chunk
            yield f
        buf = buf[at:]
    raise ValueError("New South Wales' speed zones: the file ends before its features do")


# -- reading the mirror ------------------------------------------------------------------------------------------------

def read(path: str | Path, bbox: tuple[float, float, float, float], epsg: int) -> SpeedZones:
    """The mirror's zones meeting `bbox` (in `epsg`, the route's CRS), their lines in `epsg`."""
    return mirror.read(path, bbox, epsg)


# -- fetching (the mirror job, and development) ----------------------------------------------------------------------

def file_address(record: dict) -> tuple[str, str | None]:
    """The GeoJSON file's address in the dataset's record, and its date (ISO) or None. Only a file on the hub itself."""
    for r in (record.get("result") or {}).get("resources") or []:
        url = str(r.get("url") or "")
        if FORMAT in str(r.get("name") or "").lower() and url.startswith(HUB):
            return url, str(r.get("last_modified") or "")[:10] or None
    raise ValueError("New South Wales' speed zones: the dataset's record lists no GeoJSON file")


def fetch(user_agent: str = "mapcreator mirror", progress=None) -> tuple[list[Zone], str | None]:
    """Every posted zone in the file, its lines in longitude and latitude, and the file's date (ISO) or None."""
    import httpx

    out: list[Zone] = []
    with httpx.Client(timeout=120.0, headers={"User-Agent": user_agent}, follow_redirects=True) as client:
        url, modified = file_address(client.get(RECORD).raise_for_status().json())
        with client.stream("GET", url) as r:
            r.raise_for_status()
            for n, f in enumerate(features(r.iter_bytes(1 << 20)), 1):
                out += zones_from(f, len(out) + 1)
                if progress is not None:
                    progress(n)
    return out, modified


def write_mirror(path: str | Path, zones: list[Zone], meta: dict) -> None:
    """Write the mirror at `path`: `zones` (lines in longitude and latitude) and `meta` (fetched, modified)."""
    mirror.write_mirror(path, zones, {"url": PORTAL, "licence": LICENCE} | meta, epsg=MIRROR_EPSG, source=SOURCE)


def live(bbox: tuple[float, float, float, float], epsg: int, cache_dir: Path, user_agent: str) -> SpeedZones:
    """Development only: the zones in a box from a mirror made in the cache on first use (a 380 MB download; the file
    can't be asked for a box). A worker reads the operator's mirror."""
    path = Path(cache_dir) / "nsw_speed_zones.sqlite"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        zones, modified = fetch(user_agent)
        write_mirror(path, zones, {"modified": modified})
    return read(path, bbox, epsg)
