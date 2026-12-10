"""Where Tasmania's statewide 2 m DEM is LiDAR: theLIST's LiDAR Coverage Index - All Projects (CC BY 3.0 AU).

The statewide DEM's 2021 release (14 Aug 2021) is about 65% LiDAR. The rest is interpolated from photogrammetric
contours, spot heights and the coastline at about 10 m, then resampled onto the same 2 m grid, so the grid
alone doesn't say which is which. The index has each LiDAR project's footprint and completion date; a
project finished after a release was made isn't in it (`coverage(features, before=<the release>)`; the release comes
from the DEM's source, `dem.release`). On the Lyell Highway (Nov 2026) the index put LiDAR in the 2021 release at
57.8-63.0 km only (Forestry Tasmania 2014), and that is exactly where a hillshade shows the road's cuttings. The 2021
and 2023-24 projects there came too late for it; the 2026-08-07 release holds them.

Used only to decide how to treat the DEM; nothing from the index ships in a track.

`projects(..., detail=True)` also asks for each project's point density (PPM, "4 pls/m²") and stated vertical
accuracy (VER_ACC, "≤ 0.30m (95%)"), which `tas_list.elevation` ranks the newer project DEMs by. Those answers are
cached apart from the plain ones, so a cache written before the fields were asked for is never read as having none.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import time
from pathlib import Path

import httpx
import shapely
from shapely.errors import GEOSException

from mapcreator.providers import cache as cache_io

URL = "https://services.thelist.tas.gov.au/arcgis/rest/services/Public/Indexes/MapServer/97/query"
EPSG = 28355
PAGE = 1000
FIELDS = "PROJ_NAME,COMPLETED,STATUS"
DETAIL_FIELDS = FIELDS + ",AREA_NAME,PPM,VER_ACC,HOR_ACC"


class ServiceError(RuntimeError):
    """theLIST answered, but not with features."""


def _fetch(bbox, offset: int, user_agent: str, fields: str = FIELDS) -> dict:
    params = {
        "geometry": json.dumps({"xmin": bbox[0], "ymin": bbox[1], "xmax": bbox[2], "ymax": bbox[3],
                                "spatialReference": {"wkid": EPSG}}),
        "geometryType": "esriGeometryEnvelope", "inSR": EPSG, "spatialRel": "esriSpatialRelIntersects",
        "outFields": fields, "returnGeometry": "true", "outSR": EPSG,
        "maxAllowableOffset": 5, "f": "json", "resultOffset": offset, "resultRecordCount": PAGE,
    }
    for attempt in range(4):
        try:
            r = httpx.get(URL, params=params, timeout=90, headers={"User-Agent": user_agent})
            r.raise_for_status()
            page = r.json()
            if "error" in page or "features" not in page:  # ArcGIS reports a failed query as HTTP 200
                raise ServiceError(f"theLIST LiDAR index query failed: {str(page.get('error'))[:200]}")
            return page
        except (httpx.HTTPError, ServiceError, ValueError):
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("unreachable")


def projects(bbox: tuple[float, float, float, float], cache_dir: Path, user_agent: str, *,
             detail: bool = False) -> list[dict]:
    """LiDAR project footprints (MGA55, Esri JSON) intersecting the box, from cache when available. `detail` adds
    each project's density and accuracy fields (`survey_quality`)."""
    key = hashlib.sha256(json.dumps([round(v, -1) for v in bbox]).encode()).hexdigest()[:16]
    path = cache_dir / ("tas_lidar_index_detail" if detail else "tas_lidar_index") / f"{key}.json"
    features = cache_io.read_json(path)
    if features is None:
        features, offset = [], 0
        while True:
            page = _fetch(bbox, offset, user_agent, DETAIL_FIELDS) if detail else _fetch(bbox, offset, user_agent)
            got = page.get("features", [])
            features.extend(got)
            if not page.get("exceededTransferLimit") or not got:
                break
            offset += len(got)
        cache_io.write_json(path, features)  # only a complete answer is cached
    return features


def _ring(r) -> shapely.Geometry:
    # Generalised by the server (`maxAllowableOffset`), a ring can cross itself: repair it before any union.
    p = shapely.Polygon(r)
    return p if p.is_valid else shapely.make_valid(p)


def _shape(feature: dict) -> shapely.Geometry | None:
    """A project's footprint from its Esri rings (outer rings clockwise, holes counter-clockwise), or None."""
    rings = (feature.get("geometry") or {}).get("rings") or []
    outer = [_ring(r) for r in rings if len(r) >= 4 and not shapely.LinearRing(r).is_ccw]
    holes = [_ring(r) for r in rings if len(r) >= 4 and shapely.LinearRing(r).is_ccw]
    if not outer:
        return None
    try:
        shape = shapely.union_all(outer).buffer(0)  # buffer(0) keeps the areas of a repaired ring
        return shape.difference(shapely.union_all(holes).buffer(0)) if holes else shape
    except GEOSException:  # still beyond repair: leave this project out rather than fail the build
        return None


def completed(feature: dict) -> dt.date | None:
    """When a project was finished (the index's COMPLETED, UTC), or None if it doesn't say."""
    done = (feature.get("attributes") or {}).get("COMPLETED")
    return None if done is None else dt.datetime.fromtimestamp(done / 1000, dt.UTC).date()


def footprints(features: list[dict]) -> list[tuple[str, dt.date, shapely.Geometry]]:
    """Each completed project's name, completion date and footprint, oldest first."""
    out = []
    for f in features:
        done, shape = completed(f), _shape(f)
        if done is not None and shape is not None and not shape.is_empty:
            out.append((str((f.get("attributes") or {}).get("PROJ_NAME") or "").strip(), done, shape))
    return sorted(out, key=lambda p: (p[1], p[0]))


def coverage(features: list[dict], before: dt.date) -> shapely.Geometry:
    """The area of the projects completed before `before`: the LiDAR a DEM made then can hold."""
    polys = [shape for _, done, shape in footprints(features) if done < before]
    return shapely.union_all(polys) if polys else shapely.GeometryCollection()


# A stated accuracy at 68% (or 67%) confidence is one standard error; 95% is 1.96 of them.
Z95 = 1.96


def density(text) -> float | None:
    """Points a square metre from the index's PPM ("4 pls/m²"), or None if it doesn't say."""
    m = re.search(r"(\d+(?:\.\d+)?)", str(text or ""))
    return float(m.group(1)) if m else None


def vertical_95(text) -> float | None:
    """The stated vertical accuracy at 95% confidence, in metres, from the index's VER_ACC ("≤ 0.30m (95%)",
    "≤ 0.15m (68%)"), or None if it doesn't say. A 68% (one standard error) figure is scaled to 95%."""
    s = str(text or "")
    m = re.search(r"(\d+(?:\.\d+)?)\s*m", s)
    if not m:
        return None
    value = float(m.group(1))
    conf = re.search(r"\((\d+(?:\.\d+)?)\s*%\)", s)
    if conf and float(conf.group(1)) < 90:
        value *= Z95
    return round(value, 3)


def survey_quality(features: list[dict], name: str) -> dict | None:
    """What the index says of one project (by PROJ_NAME, compared without case, spaces or punctuation), or None if
    it isn't there: `{"name", "completed"` (ISO)`, "points_per_m2", "vertical_95_m"}`. A project listed in several
    areas takes its latest completion and its worst density and accuracy, so it's never ranked above what all of
    it can claim."""
    want = normalise(name)
    rows = [f for f in features if normalise((f.get("attributes") or {}).get("PROJ_NAME")) == want]
    if not rows:
        return None
    dates = [d for d in (completed(f) for f in rows) if d is not None]
    ppm = [d for d in (density((f.get("attributes") or {}).get("PPM")) for f in rows) if d is not None]
    acc = [a for a in (vertical_95((f.get("attributes") or {}).get("VER_ACC")) for f in rows) if a is not None]
    return {"name": str((rows[0].get("attributes") or {}).get("PROJ_NAME") or name).strip(),
            "completed": max(dates).isoformat() if dates else None,
            "points_per_m2": min(ppm) if ppm else None, "vertical_95_m": max(acc) if acc else None}


def normalise(name) -> str:
    """A project's name for matching: lower case, letters and digits only ("Hobart City 2023/24" and a folder
    called "hobart-city-2023-24" match)."""
    return re.sub(r"[^a-z0-9]", "", str(name or "").lower())
