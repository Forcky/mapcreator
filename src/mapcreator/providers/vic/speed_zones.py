"""Victoria's speed zones, read from a local mirror: the Department of Transport and Planning's "Speed Zones", every
speed zone on every road in Victoria.

**A speed zone is its own feature,** as Tasmania's are (`providers.tas_list.speed_limits`): the zones say only what
the signs beside a road read. The road's centreline, tags and routing stay OpenStreetMap's alone, and OSM's
`maxspeed` still decides what is the road's own (town streets, a slip ramp's spacing). The zones set only the speed
signs and the limit a bend's curve markers are judged against (`core.speed_zones`, `core.furniture`).

**The dataset:** "Speed Zones", published by the Department of Transport and Planning on Transport Victoria's open
data portal (opendata.transport.vic.gov.au, dataset `speed-zones`; licence "Creative Commons Attribution 4.0",
CKAN `CC-BY-4.0`; updated monthly, a GeoJSON of about 450 MB). DTP serves the same zones as the `speed_zones_v2`
FeatureServer on ArcGIS Online (`LAYER`, owned by its network data account; about 472,000 polylines, Dec 2026),
which a box can be queried from, so the mirror reads that instead of the file. It is DTP's data, hosted on Esri's
platform; nothing in it is Esri's own content.

Each feature is one direction of travel: `speed_limit` (km/h), `direction` (the way traffic travels, an
eight-point compass word: North, NorthEast...; empty on a few hundred, which are taken to apply both ways),
`zone_conditions` (a list, mostly "Normal Operation") and `road_name` (nearly always empty). The two directions of a
road are usually two features on the same line, drawn the same way (west to east, or north-west to south-east,
whichever way the traffic goes: checked on the Eastern and Monash Freeways' carriageways, 14 Dec 2026). So the
drawing order says nothing about direction: each feature's `direction` is compared with its line's bearing to decide
which way it applies (`zone_from`). Two features on exactly the same line are joined into one zone with a limit each
way (`paired`); most pairs' ends are trimmed separately (5-20 m apart), and `core.speed_zones` takes the other
direction from the nearest one-way zone that gives it.

**Only "Normal Operation" zones are kept.** In the portal's words, a zone's value "is always the lowest value at any
point in time throughout the 24 hour period", so a school zone is published as a 40 zone at all hours. School,
shopping strip, seasonal and side-road-activated zones are dropped, and OSM's `maxspeed` holds where one was (OSM
tags a school zone's road with its usual limit): a part-time limit never becomes a permanent sign. The portal adds
that some signs may "not yet" be recorded, and makes no claim to the data's accuracy or currency.

**Where it comes from.** A build never fetches it. An operator job (`scripts/mirror_speed_limits.py --state vic`,
outside the worker) pages the whole layer into one SQLite file in longitude and latitude (Victoria spans MGA zones
54 and 55), which the worker reads by box (`vic_speed_limits` in the settings, `MAPCREATOR_VIC_SPEED_LIMITS`). For
development only, `live` reads the layer straight from its host instead (`live`), cached; never set it on a worker.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import shapely

from mapcreator.providers import speed_zones as mirror
from mapcreator.providers.base import Attribution
from mapcreator.providers.speed_zones import SpeedZones, Zone

SOURCE = "vic_speed_zones"
LAYER = "https://services-ap1.arcgis.com/sRWrfkKjSushj6ql/ArcGIS/rest/services/speed_zones_v2/FeatureServer/0"
PORTAL = "https://opendata.transport.vic.gov.au/dataset/speed-zones"
LICENCE = "CC BY 4.0"
PAGE = 2000  # the layer's maxRecordCount
FIELDS = "ObjectId,speed_limit,direction,zone_conditions,road_name"
MIRROR_EPSG = 4326  # the mirror's lines are in longitude and latitude: Victoria spans two MGA zones
NORMAL = "normal operation"
COMPASS = {"north": 0, "northeast": 45, "east": 90, "southeast": 135, "south": 180, "southwest": 225, "west": 270,
           "northwest": 315}
ATTRIBUTION = Attribution(
    dataset='"Speed Zones" from the Department of Transport and Planning, via Transport Victoria\'s open data portal',
    holder="© State of Victoria (Department of Transport and Planning)",
    licence=LICENCE,
    licence_url="https://creativecommons.org/licenses/by/4.0/",
    note="Used for the speed signs and curve markers only; school and other part-time zones are left out.",
)


def _limit(v) -> int | None:
    try:
        v = int(float(v))
    except (TypeError, ValueError):
        return None
    return v if v > 0 else None


def conditions(v) -> list[str]:
    """A feature's `zone_conditions` as lower-case words: the layer gives a list, a JSON list in a string, or a plain
    string (and a few lists of single letters, which are taken whole)."""
    if v is None:
        return []
    if isinstance(v, str):
        text = v.strip()
        if text.startswith("["):
            try:
                v = json.loads(text)
            except ValueError:
                v = [text.strip("[]")]
        else:
            v = [text]
    items = [str(x).strip().strip('"').lower() for x in v if str(x).strip()]
    if items and all(len(x) == 1 for x in items):
        items = ["".join(items)]
    return items


def normal(v) -> bool:
    """Whether a zone applies at all hours: its conditions are "Normal Operation" alone (or none given)."""
    got = conditions(v)
    return all(c == NORMAL for c in got)


def bearing(line: shapely.LineString, lonlat: bool) -> float | None:
    """The line's bearing from its start to its end, degrees clockwise from north (None for a closed line)."""
    (x0, y0), (x1, y1) = line.coords[0], line.coords[-1]
    dx, dy = x1 - x0, y1 - y0
    if lonlat:
        dx *= math.cos(math.radians((y0 + y1) / 2))
    if math.hypot(dx, dy) <= 0:
        return None
    return math.degrees(math.atan2(dx, dy)) % 360


def zone_from(attrs: dict, line: shapely.LineString, lonlat: bool, zone_id: int | None = None) -> Zone | None:
    """A zone from one feature (`FIELDS`), None where it has no limit or isn't a normal-operation zone. Its limit is
    `forward` where its `direction` is within 90 degrees of the line's bearing, `backward` where it isn't, and both
    where it has no direction (or the line is closed)."""
    limit = _limit(attrs.get("speed_limit"))
    if limit is None or not normal(attrs.get("zone_conditions")):
        return None
    heading = COMPASS.get(str(attrs.get("direction") or "").strip().lower().replace(" ", "").replace("-", ""))
    b = bearing(line, lonlat)
    if heading is None or b is None:
        forward = backward = limit
    elif math.cos(math.radians(heading - b)) >= 0:
        forward, backward = limit, None
    else:
        forward, backward = None, limit
    return Zone(int(zone_id if zone_id is not None else attrs["ObjectId"]), "", "",
                str(attrs.get("road_name") or "").strip(), forward, backward, line)


def paired(zones: list[Zone], digits: int = 7) -> list[Zone]:
    """Join the zones drawn on the same line (either way along it) into one with a limit each way: the two directions
    of a road. Where two give the same direction a limit, the lower stands. A zone whose line no other shares stays
    one-way (`core.speed_zones` gives it both ways)."""
    groups: dict[tuple, list[Zone]] = {}
    order = []
    for z in zones:
        key = tuple(tuple(round(c, digits) for c in xy) for xy in z.line.coords)
        rev = key[::-1]
        if key not in groups and rev in groups:
            z = Zone(z.id, z.road_no, z.carriageway, z.name, z.backward, z.forward, z.line.reverse())
            key = rev
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(z)
    out = []
    for key in order:
        group = groups[key]
        if len(group) == 1:
            out.append(group[0])
            continue
        fwd = [z.forward for z in group if z.forward is not None]
        back = [z.backward for z in group if z.backward is not None]
        first = min(group, key=lambda z: z.id)
        name = next((z.name for z in group if z.name), "")
        out.append(Zone(first.id, "", "", name, min(fwd) if fwd else None, min(back) if back else None, first.line))
    return out


def chains(paths: list) -> list[shapely.LineString]:
    """A feature's paths as lines: the layer cuts one zone's line into pieces at its vertices (up to 51), so the
    pieces are joined end to end where they meet, and a zone whose pieces don't all meet gives a line per chain."""
    lines = [shapely.LineString([p[:2] for p in path]) for path in paths if len(path) >= 2]
    lines = [ln for ln in lines if ln.length > 0]
    if len(lines) <= 1:
        return lines
    merged = shapely.line_merge(shapely.MultiLineString(lines))
    return list(getattr(merged, "geoms", [merged]))


# -- reading the mirror ------------------------------------------------------------------------------------------------

def read(path: str | Path, bbox: tuple[float, float, float, float], epsg: int) -> SpeedZones:
    """The mirror's zones meeting `bbox` (in `epsg`, the route's CRS), their lines in `epsg`."""
    return mirror.read(path, bbox, epsg)


# -- fetching (the mirror job, and development) ----------------------------------------------------------------------

def _get(url: str, params: dict, timeout: float = 120.0, user_agent: str = "mapcreator mirror"):
    import httpx

    for attempt in range(4):
        try:
            r = httpx.get(url, params=params, timeout=timeout, headers={"User-Agent": user_agent},
                          follow_redirects=True)
            r.raise_for_status()
            page = r.json()
            if "error" in page or "features" not in page:
                raise RuntimeError(f"Victoria's speed zones query failed: {str(page.get('error'))[:200]}")
            return page
        except (httpx.HTTPError, RuntimeError, ValueError):
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("unreachable")


def fetch(bbox: tuple[float, float, float, float] | None = None, epsg: int = MIRROR_EPSG,
          user_agent: str = "mapcreator mirror", progress=None) -> list[Zone]:
    """Every normal-operation zone, or those meeting `bbox` (in `epsg`), their lines in `epsg`, paired (`paired`):
    the layer's query, paged by PAGE. A feature's pieces are joined (`chains`); one whose pieces don't all meet gives a
zone per chain (ids from 10**9 up)."""
    out, offset, extra, lonlat = [], 0, 10 ** 9, epsg == MIRROR_EPSG
    while True:
        params = {"where": "1=1", "outFields": FIELDS, "returnGeometry": "true", "outSR": epsg, "f": "json",
                  "resultOffset": offset, "resultRecordCount": PAGE, "orderByFields": "ObjectId"}
        if bbox is not None:
            params |= {"geometry": json.dumps({"xmin": bbox[0], "ymin": bbox[1], "xmax": bbox[2], "ymax": bbox[3],
                                               "spatialReference": {"wkid": epsg}}),
                       "geometryType": "esriGeometryEnvelope", "inSR": epsg, "spatialRel": "esriSpatialRelIntersects"}
        page = _get(f"{LAYER}/query", params, user_agent=user_agent)
        for f in page["features"]:
            attrs = f.get("attributes") or {}
            for k, line in enumerate(chains((f.get("geometry") or {}).get("paths") or [])):
                zid = None
                if k:
                    extra += 1
                    zid = extra
                z = zone_from(attrs, line, lonlat, zid)
                if z is not None:
                    out.append(z)
        offset += len(page["features"])
        if progress is not None:
            progress(offset)
        if not page.get("exceededTransferLimit") or not page["features"]:
            return paired(out)


def modified(user_agent: str = "mapcreator mirror") -> str | None:
    """The layer's last edit (ISO date, from its `editingInfo`), or None where it gives none."""
    import datetime as dt

    import httpx

    try:
        info = httpx.get(LAYER, params={"f": "json"}, timeout=60.0, headers={"User-Agent": user_agent},
                         follow_redirects=True).json()
        stamp = (info.get("editingInfo") or {}).get("lastEditDate")
        return dt.datetime.fromtimestamp(stamp / 1000, dt.timezone.utc).date().isoformat() if stamp else None
    except (httpx.HTTPError, ValueError, TypeError):
        return None


def write_mirror(path: str | Path, zones: list[Zone], meta: dict) -> None:
    """Write the mirror at `path`: `zones` (lines in longitude and latitude) and `meta` (fetched, modified)."""
    mirror.write_mirror(path, zones, {"url": LAYER, "licence": LICENCE} | meta, epsg=MIRROR_EPSG, source=SOURCE)


def live(bbox: tuple[float, float, float, float], epsg: int, cache_dir: Path, user_agent: str) -> SpeedZones:
    """Development only: the zones in a box straight from the layer, cached per box. A worker reads the mirror."""
    folder = Path(cache_dir) / "vic_speed_zones"
    folder.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps([epsg] + [round(v) for v in bbox]).encode()).hexdigest()[:16]
    f = folder / f"zones_{key}.json"
    if f.exists():
        rows = json.loads(f.read_text())
    else:
        got = fetch(bbox, epsg, user_agent)
        rows = [[z.id, z.name, z.forward, z.backward, shapely.to_wkb(z.line, hex=True)] for z in got]
        tmp = f.with_suffix(".part")
        tmp.write_text(json.dumps(rows))
        tmp.replace(f)
    return SpeedZones([Zone(i, "", "", name, fwd, back, shapely.from_wkb(bytes.fromhex(h)))
                       for i, name, fwd, back, h in rows])
