"""Tasmania's speed limits on State roads, read from a local mirror: the speed zones Building Tasmania (formerly the
Department of State Growth) publishes for the State Government proclaimed road network.

**A speed zone is its own feature,** as a council's kerb line is (`providers.councils.kerb_lines`). These zones only
say what the signs beside a State road read; the road's centreline, tags and routing stay OpenStreetMap's alone, and
OSM's `maxspeed` still decides everything that is the road's own (which stretches are town streets, a slip ramp's
spacing). The zones set only the roadside furniture: the speed signs, and the limit a bend's curve markers are judged
against (`core.speed_zones`, `core.furniture`).

**The dataset:** "Speed Limits (on State Highways and Subsidiary Roads)", theLIST's metadata record of that name
(its catalogue at data.thelist.tas.gov.au; created 8 Jun 2018, published 21 May 2020, revised 21 May 2021). Its legal
constraints read "Creative Commons Attribution 3.0 Australia Licence". It is served as layer 1 of State Growth's
`PUBLIC/SPEEDLIMITS` FeatureServer (`LAYER`), polylines in EPSG:28355 with each zone's limit in the road's prescribed
direction (`PD`, the way the line is drawn) and against it (`CD`; 0 on a carriageway that only carries traffic one
way), its road number (`ROAD_NO`), carriageway (`CWAY_CODE`: `A`, `B` the second carriageway of a divided road, `R..`
a ramp) and road name (`DSG_NAME`). In the record's words, it "does not have any legal status, and it may not
correspond with the actual speed limit posted"; positions are within 50 m 90% of the time, and part-time limits
(40 km/h school zones, variable speed zones) aren't in it. It covers State roads only: about 1,800 zones, 4,000 km of
carriageway (Dec 2026). Building Tasmania took over State Growth's transport functions on 2 Jul 2026; the data is
still served from State Growth's host.

**Where it comes from.** A build never fetches it. An operator job (`scripts/mirror_speed_limits.py`, outside the
worker) downloads the whole layer into one SQLite file, which the worker reads by box (`speed_limits` in the
settings, `MAPCREATOR_SPEED_LIMITS`), as it reads the OSM index. For development only, `MAPCREATOR_SPEED_LIMITS=live`
reads the layer straight from its host instead (`live`), cached; never set it on a worker.

The mirror is the speed zones' common one (`providers.speed_zones`), its lines in EPSG:28355.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import time
from pathlib import Path

import shapely

from mapcreator.providers import speed_zones as mirror
from mapcreator.providers.base import Attribution
from mapcreator.providers.speed_zones import FORMAT_VERSION, SpeedZones, Zone

__all__ = ["FORMAT_VERSION", "SpeedZones", "Zone", "fetch", "live", "read", "write_mirror", "zone_from"]
EPSG = 28355
SOURCE = "state_roads"
LAYER = "https://data.stategrowth.tas.gov.au/ags/rest/services/PUBLIC/SPEEDLIMITS/FeatureServer/1"
LICENCE = "CC BY 3.0 AU"
PAGE = 2000  # the layer's maxRecordCount
FIELDS = "OBJECTID,ROAD_NO,CWAY_CODE,PD,CD,SPEED_LIMIT_PD,DSG_NAME,LAST_UPDATED"
ATTRIBUTION = Attribution(
    dataset='"Speed Limits (on State Highways and Subsidiary Roads)" from Building Tasmania (formerly the Department '
            "of State Growth), via theLIST",
    holder="© State of Tasmania",
    licence=LICENCE,
    licence_url="https://creativecommons.org/licenses/by/3.0/au/",
    note="Used for the speed signs and curve markers on State roads only; the dataset has no legal status.",
)


def _limit(v) -> int | None:
    """A limit as the layer gives it: a speed in km/h, or 0 or null for none that way."""
    try:
        v = int(v)
    except (TypeError, ValueError):
        return None
    return v if v > 0 else None


def zone_from(attrs: dict, line: shapely.LineString) -> Zone:
    """A zone from a feature's attributes (`FIELDS`). `PD` is the prescribed direction's limit; where it's missing the
    layer's `SPEED_LIMIT_PD` stands in."""
    forward = _limit(attrs.get("PD")) or _limit(attrs.get("SPEED_LIMIT_PD"))
    return Zone(int(attrs["OBJECTID"]), str(attrs.get("ROAD_NO") or ""), str(attrs.get("CWAY_CODE") or ""),
                str(attrs.get("DSG_NAME") or ""), forward, _limit(attrs.get("CD")), line)


# -- reading the mirror ------------------------------------------------------------------------------------------------

def read(path: str | Path, bbox: tuple[float, float, float, float]) -> SpeedZones:
    """The mirror's zones whose boxes meet `bbox` (MGA55). The file is opened read-only and immutable."""
    return mirror.read(path, bbox, EPSG)


# -- fetching (the mirror job, and development) ----------------------------------------------------------------------

def _get(url: str, params: dict | None = None, timeout: float = 120.0, user_agent: str = "mapcreator mirror"):
    import httpx

    for attempt in range(4):
        try:
            r = httpx.get(url, params=params, timeout=timeout, headers={"User-Agent": user_agent},
                          follow_redirects=True)
            r.raise_for_status()
            return r
        except httpx.HTTPError:
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("unreachable")


def fetch(bbox: tuple[float, float, float, float] | None = None,
          user_agent: str = "mapcreator mirror") -> tuple[list[Zone], str | None]:
    """Every zone, or those meeting `bbox` (MGA55), with the latest `LAST_UPDATED` among them (ISO date, or None):
    the layer's query, paged by PAGE, as Esri JSON in EPSG:28355. A zone drawn in several parts gives one Zone per
    part, sharing its id's limits (ids are then the part's own, from 10**7 up)."""
    out, offset, latest, extra = [], 0, None, 10 ** 7
    while True:
        params = {"where": "1=1", "outFields": FIELDS, "returnGeometry": "true", "outSR": EPSG, "f": "json",
                  "resultOffset": offset, "resultRecordCount": PAGE, "orderByFields": "OBJECTID"}
        if bbox is not None:
            params |= {"geometry": json.dumps({"xmin": bbox[0], "ymin": bbox[1], "xmax": bbox[2], "ymax": bbox[3],
                                               "spatialReference": {"wkid": EPSG}}),
                       "geometryType": "esriGeometryEnvelope", "inSR": EPSG, "spatialRel": "esriSpatialRelIntersects"}
        page = _get(f"{LAYER}/query", params, user_agent=user_agent).json()
        if "error" in page or "features" not in page:
            raise RuntimeError(f"the State roads' speed limits query failed: {str(page.get('error'))[:200]}")
        for f in page["features"]:
            attrs = f.get("attributes") or {}
            stamp = attrs.get("LAST_UPDATED")
            if stamp:
                day = dt.datetime.fromtimestamp(stamp / 1000, dt.timezone.utc).date().isoformat()
                latest = max(latest or day, day)
            paths = [p for p in (f.get("geometry") or {}).get("paths") or [] if len(p) >= 2]
            for k, path in enumerate(paths):
                z = zone_from(attrs, shapely.LineString([p[:2] for p in path]))
                if k:
                    extra += 1
                    z = Zone(extra, z.road_no, z.carriageway, z.name, z.forward, z.backward, z.line)
                if z.forward is not None or z.backward is not None:
                    out.append(z)
        if not page.get("exceededTransferLimit") or not page["features"]:
            return out, latest
        offset += len(page["features"])


def write_mirror(path: str | Path, zones: list[Zone], meta: dict) -> None:
    """Write the mirror at `path` (a new file, moved into place when complete): `zones` and `meta` (the source's url,
    licence, fetched and modified dates)."""
    mirror.write_mirror(path, zones, {"url": LAYER, "licence": LICENCE} | meta, epsg=EPSG, source=SOURCE)


def live(bbox: tuple[float, float, float, float], cache_dir: Path, user_agent: str) -> SpeedZones:
    """Development only: the zones in a box straight from the layer, cached per box. A worker reads the mirror."""
    folder = Path(cache_dir) / "speed_limits"
    folder.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps([round(v) for v in bbox]).encode()).hexdigest()[:16]
    f = folder / f"zones_{key}.json"
    if f.exists():
        rows = json.loads(f.read_text())
    else:
        got, _ = fetch(bbox, user_agent)
        rows = [[z.id, z.road_no, z.carriageway, z.name, z.forward, z.backward, shapely.to_wkb(z.line, hex=True)]
                for z in got]
        tmp = f.with_suffix(".part")
        tmp.write_text(json.dumps(rows))
        tmp.replace(f)
    return SpeedZones([Zone(i, road, cway, name, fwd, back, shapely.from_wkb(bytes.fromhex(h)))
                       for i, road, cway, name, fwd, back, h in rows])
