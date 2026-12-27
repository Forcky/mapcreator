"""Councils' footpaths, each a line down its middle (`core.streets.Street`, as OSM's are), read from the kerb lines'
mirror: the City of Moreton Bay's.

**City of Moreton Bay "CMB Council Assets"** (ArcGIS Online, "Creative Commons Attribution 4.0 International License", the
`licenseInfo` of the item in the council's own account, read 27 Dec 2026): layer 3, Pathway, of
`services-ap1.arcgis.com/152ojN3Ts9H3cdtl/arcgis/rest/services/CMB_Council_Assets/FeatureServer`, 16,489 lines (2,271 km)
in EPSG:7856, updated daily, each a path's middle with its width (`WIDTH_M`, mostly 1.2 to 2.5 m) and surface
(`PATH_SURFACE_MATLDESCRIPTION`, 98% concrete).

**A side with no path in the record has none.** The council looks after the paths on its own land, and its list is nearly
whole: of 31,557 places along its residential streets, 66% have no path on either side in the record, and 67% none in
OpenStreetMap, drawn by others. So a street inside the council's boundary gets no made-up footpath where neither has one
(`Region.whole_paths`). The boundary is **Queensland's local government areas'** (`spatial-gis.information.qld.gov.au`,
Boundaries/AdministrativeBoundaries layer 1, CC BY 4.0 by the service's own item record, read 27 Dec 2026).

**OSM's fill in.** On main roads, where the State may have built the path, the record misses more (18% of places on
primary roads have one in OSM only). OSM's paths are kept where the council has none within SAME_M (`with_osm`), and a track
with both ships them as one list under OSM's licence (`core.combined`).

**Where they're placed.** Moved with OSM's roads as the council's street lights are (`street_lights.to_road_frame`).

**Where they come from.** Not fetched by a build: the kerb lines' mirror job (`scripts/mirror_kerb_lines.py`) writes them
into the same SQLite file (`kerb_lines` in the settings), in tables of their own (`footpath_lines`, `footpath_lines_rtree`
and `footpath_line_areas`, FORMAT_VERSION in `meta` as `footpath_lines_format_version`). A mirror written before them reads
as none.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sqlite3
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path

import numpy as np
import shapely

from mapcreator.core.streets import CONCRETE, PATH, SEALED, Street
from mapcreator.providers.base import Attribution
from mapcreator.providers.councils.street_lights import AREAS as LIGHT_AREAS
from mapcreator.providers.councils.street_lights import MORETON_BAY_LIGHTS, to_road_frame

FORMAT_VERSION = 1
MORETON_BAY_PATHS = "moreton_bay_paths"
_CC_BY = {"licence": "CC BY 4.0", "licence_url": "https://creativecommons.org/licenses/by/4.0/"}
ATTRIBUTIONS = {
    MORETON_BAY_PATHS: [
        Attribution(dataset='"CMB Council Assets" (Pathway) from the City of Moreton Bay', holder="City of Moreton Bay",
                    note="Footpaths beside the road only, moved about 3 m to where the roads are drawn.", **_CC_BY),
        Attribution(dataset='"Administrative boundaries" (Local government)',
                    holder="© State of Queensland (Department of Natural Resources and Mines, Manufacturing and Regional "
                           "and Rural Development) 2026",
                    note="Used only to tell where the council's footpaths are complete.", **_CC_BY),
    ],
}
MORETON_BAY_LAYER = ("https://services-ap1.arcgis.com/152ojN3Ts9H3cdtl/arcgis/rest/services/CMB_Council_Assets/"
                     "FeatureServer/3")
PAGE = 2000  # the layer's maxRecordCount
BOUNDARY_LAYER = ("https://spatial-gis.information.qld.gov.au/arcgis/rest/services/Boundaries/AdministrativeBoundaries/"
                  "MapServer/1")
BOUNDARY_SIMPLIFY_M = 2.0
# Each source's extent, (EPSG, box) in that CRS.
AREAS = {MORETON_BAY_PATHS: LIGHT_AREAS[MORETON_BAY_LIGHTS]}

NOT_PATHS = frozenset({"Channel", "Access Driveway", "Pedestrian Ramp"})  # SHORT_DESCR
ASPHALT = frozenset({"Asphalt", "Bitumen"})
UNSEALED = frozenset({"Gravel", "Earth"})  # drawn as neither, so left out
USUAL_WIDTH_M = 1.5  # where the record gives none (0.7%)
WIDTH_M = (0.9, 4.0)  # wider is a plaza's
SAME_M = 5.0  # OSM's path this near one of the council's is the same one, drawn from another picture
ALONG_M = 3 * SAME_M  # for at least this far; less is a path across it, or one that meets it
LEAST_M = 10.0  # and a shorter piece left of it, past the council's end, isn't kept


def with_osm(paths: list[Street], osm: list[Street]) -> list[Street]:
    """A council's `paths`, and `osm`'s where none of those runs along them within SAME_M; one that only crosses or meets
    one of the council's (ALONG_M) stays whole."""
    if not paths:
        return osm
    tree = shapely.STRtree([p.line for p in paths])
    out = list(paths)
    for street in osm:
        near = tree.query(street.line, "dwithin", distance=SAME_M)
        if not len(near):
            out.append(street)
            continue
        close = shapely.union_all([paths[k].line.buffer(SAME_M) for k in near])
        left = _lines(street.line.difference(close))
        if left:
            left += [part for part in _lines(street.line.intersection(close)) if part.length < ALONG_M]
            left = _lines(shapely.line_merge(shapely.MultiLineString(left)))
        out += [replace(street, line=part) for part in left if part.length >= LEAST_M]
    return out


def _lines(geometry: shapely.Geometry) -> list[shapely.LineString]:
    return [g for g in shapely.get_parts(geometry) if g.geom_type == "LineString" and g.length > 0]


def sources_for(bbox: tuple[float, float, float, float], epsg: int) -> list[str]:
    """The sources whose area a box (in `epsg`) reaches into."""
    x0, y0, x1, y1 = bbox
    return [k for k, (e, (a, b, c, d)) in AREAS.items() if e == epsg and x0 <= c and x1 >= a and y0 <= d and y1 >= b]


def paths_from(features: Iterable[dict]) -> list[tuple[shapely.LineString, float, bool]]:
    """The sealed paths among the layer's features, (line, width, concrete) each."""
    out = []
    for f in features:
        a = f.get("attributes") or {}
        surface = str(a.get("PATH_SURFACE_MATLDESCRIPTION") or "").strip()
        if a.get("SHORT_DESCR") in NOT_PATHS or surface in UNSEALED:
            continue
        width = float(a.get("WIDTH_M") or 0.0) or USUAL_WIDTH_M
        for path in (f.get("geometry") or {}).get("paths") or []:
            if len(path) >= 2:
                line = shapely.LineString(to_road_frame([p[:2] for p in path]))
                if line.length > 0:
                    out.append((line, float(np.clip(width, *WIDTH_M)), surface not in ASPHALT))
    return out


def boundary_from(features: Iterable[dict]) -> shapely.Geometry:
    """A local government area's boundary, from its rings (outer ones clockwise, holes the other way)."""
    out = shapely.Polygon()
    rings = [shapely.Polygon(r) for f in features for r in (f.get("geometry") or {}).get("rings") or [] if len(r) >= 4]
    for ring in rings:
        if not ring.exterior.is_ccw:
            out = shapely.union(out, ring.buffer(0))
    for ring in rings:
        if ring.exterior.is_ccw:
            out = shapely.difference(out, ring.buffer(0))
    return out


# -- fetching (the mirror job, and development) ------------------------------------------------------------------------

def _ask(url: str, params: dict, user_agent: str) -> dict:
    from mapcreator.providers.councils.kerb_lines import _get

    got = _get(url, params, user_agent=user_agent).json()
    if "error" in got:  # ArcGIS reports a failed query as HTTP 200
        raise RuntimeError(f"Moreton Bay's footpaths query failed: {str(got['error'])[:200]}")
    return got


def moreton_bay_boundary(user_agent: str = "mapcreator mirror") -> shapely.Geometry:
    """The City of Moreton Bay's boundary, in MGA56."""
    got = _ask(f"{BOUNDARY_LAYER}/query", {"where": "lga = 'Moreton Bay City'", "outFields": "lga", "f": "json",
                                           "outSR": AREAS[MORETON_BAY_PATHS][0], "geometryPrecision": 1,
                                           "maxAllowableOffset": BOUNDARY_SIMPLIFY_M}, user_agent)
    area = boundary_from(got.get("features") or [])
    if area.is_empty:
        raise RuntimeError("Moreton Bay's boundary: nothing came")
    return area


def moreton_bay_paths(bbox: tuple[float, float, float, float] | None = None, user_agent: str = "mapcreator mirror"
                      ) -> tuple[list[tuple], shapely.Geometry, str | None]:
    """Moreton Bay's footpaths, all of them or those meeting `bbox` (MGA56), its boundary, and the layer's last edit (ISO
    date) or None. Raises if fewer features come than the layer counts, so a short answer never replaces a good
    mirror."""
    asked = {"where": "1=1", "f": "json"}
    if bbox is not None:
        asked |= {"geometry": json.dumps({"xmin": bbox[0], "ymin": bbox[1], "xmax": bbox[2], "ymax": bbox[3],
                                          "spatialReference": {"wkid": AREAS[MORETON_BAY_PATHS][0]}}),
                  "geometryType": "esriGeometryEnvelope", "spatialRel": "esriSpatialRelIntersects"}
    count = int(_ask(f"{MORETON_BAY_LAYER}/query", asked | {"returnCountOnly": "true"}, user_agent)["count"])
    features: list[dict] = []
    for offset in range(0, count, PAGE):
        features += _ask(f"{MORETON_BAY_LAYER}/query", asked | {
            "outFields": "OBJECTID,SHORT_DESCR,WIDTH_M,PATH_SURFACE_MATLDESCRIPTION", "returnGeometry": "true",
            "geometryPrecision": 3, "orderByFields": "OBJECTID", "resultOffset": offset,
            "resultRecordCount": PAGE}, user_agent).get("features") or []
    if len(features) < count:
        raise RuntimeError(f"Moreton Bay's footpaths: {len(features)} features of {count}")
    stamp = (_ask(MORETON_BAY_LAYER, {"f": "json"}, user_agent).get("editingInfo") or {}).get("dataLastEditDate")
    modified = dt.datetime.fromtimestamp(stamp / 1000, dt.timezone.utc).date().isoformat() if stamp else None
    return paths_from(features), moreton_bay_boundary(user_agent), modified


# -- the mirror --------------------------------------------------------------------------------------------------------

def _gathered(rows: list[tuple], areas: list) -> tuple[list[Street], shapely.Geometry]:
    """`rows` are (source, line, width, concrete), `areas` a geometry each."""
    return ([Street(line, float(width), PATH, CONCRETE if concrete else SEALED, name) for name, line, width, concrete in rows],
            shapely.union_all(areas) if areas else shapely.Polygon())


def read(path: str | Path, bbox: tuple[float, float, float, float], epsg: int
         ) -> tuple[list[Street], shapely.Geometry] | None:
    """The mirror's footpaths whose boxes meet `bbox` (in `epsg`), and the area they're whole in; None where it has none
    (written before they were added). The file is opened read-only and immutable."""
    sources = sources_for(bbox, epsg)
    con = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro&immutable=1", uri=True)
    try:
        version = con.execute("SELECT value FROM meta WHERE key = 'footpath_lines_format_version'").fetchone()
        if version is None:
            return None
        if int(version[0]) != FORMAT_VERSION:
            raise ValueError(f"footpaths in {path}: format {version[0]} isn't {FORMAT_VERSION}; mirror again")
        rows = con.execute(
            "SELECT t.source, t.wkb, t.width_m, t.concrete FROM footpath_lines_rtree r JOIN footpath_lines t ON t.id = r.id "
            "WHERE r.maxx >= ? AND r.minx <= ? AND r.maxy >= ? AND r.miny <= ? ORDER BY t.id",
            (bbox[0], bbox[2], bbox[1], bbox[3])).fetchall()
        areas = con.execute("SELECT source, wkb FROM footpath_line_areas ORDER BY source").fetchall()
    finally:
        con.close()
    return _gathered([(s, shapely.from_wkb(wkb), w, c) for s, wkb, w, c in rows if s in sources],
                     [shapely.from_wkb(wkb) for s, wkb in areas if s in sources])


def write_tables(con: sqlite3.Connection, paths: dict[str, tuple[list[tuple], shapely.Geometry]],
                 meta: dict[str, dict]) -> None:
    """Add the footpaths' tables to a mirror being written (`kerb_lines.write_mirror`): `paths` is each source's rows
    and the area it's whole in, `meta` its url, licence and dates."""
    con.executescript("""
        CREATE TABLE footpath_lines (id INTEGER PRIMARY KEY, source TEXT, width_m REAL, concrete INTEGER, wkb BLOB);
        CREATE TABLE footpath_line_areas (source TEXT PRIMARY KEY, wkb BLOB);
        CREATE VIRTUAL TABLE footpath_lines_rtree USING rtree(id, minx, maxx, miny, maxy);
    """)
    con.execute("INSERT INTO meta VALUES ('footpath_lines_format_version', ?)", (str(FORMAT_VERSION),))
    k = 0
    for name, (rows, area) in paths.items():
        m = meta.get(name, {})
        con.execute("INSERT INTO sources VALUES (?, ?, ?, ?, ?, ?)",
                    (name, m.get("url"), m.get("licence"), m.get("fetched"), m.get("modified"), len(rows)))
        con.execute("INSERT INTO footpath_line_areas VALUES (?, ?)", (name, shapely.to_wkb(area)))
        for line, width, concrete in rows:
            k += 1
            x0, y0, x1, y1 = line.bounds
            con.execute("INSERT INTO footpath_lines VALUES (?, ?, ?, ?, ?)",
                        (k, name, width, int(concrete), shapely.to_wkb(line)))
            con.execute("INSERT INTO footpath_lines_rtree VALUES (?, ?, ?, ?, ?)", (k, x0, x1, y0, y1))


def live(bbox: tuple[float, float, float, float], cache_dir: Path, user_agent: str, epsg: int
         ) -> tuple[list[Street], shapely.Geometry]:
    """Development only (`MAPCREATOR_KERB_LINES=live`): the footpaths in a box straight from the council's host, cached
    per box. A worker reads the mirror."""
    if MORETON_BAY_PATHS not in sources_for(bbox, epsg):
        return [], shapely.Polygon()
    folder = Path(cache_dir) / "kerb_lines"
    folder.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps([round(v) for v in bbox]).encode()).hexdigest()[:16]
    f = folder / f"{MORETON_BAY_PATHS}_{key}.json"
    if not f.exists():
        rows, area, _ = moreton_bay_paths(bbox, user_agent)
        f.write_text(json.dumps({"area": shapely.to_wkb(area, hex=True),
                                 "rows": [(shapely.to_wkb(line, hex=True), w, c) for line, w, c in rows]}))
    got = json.loads(f.read_text())
    return _gathered([(MORETON_BAY_PATHS, shapely.from_wkb(wkb), w, c) for wkb, w, c in got["rows"]],
                     [shapely.from_wkb(got["area"])])
