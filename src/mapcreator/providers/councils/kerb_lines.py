"""Councils' own kerb lines (the kerbs and footpaths research's phase 2 data, pulled forward): the City of Hobart's
Road Formation, and the kerbs of Glenorchy, Launceston, the Gold Coast, the City of Perth and two Adelaide councils, read
from a local mirror.

**A kerb is its own feature** (the research's Q6). These lines only say where a kerb stands beside the road; the road's
centreline, profile, tags and routing stay OpenStreetMap's alone (`core.kerbs.council_faces`).

**Where they come from.** None is fetched by a build. An operator job (`scripts/mirror_kerb_lines.py`, outside the
worker) downloads them on a schedule into one SQLite file, which the worker reads by box (`kerb_lines` in the
settings, `MAPCREATOR_KERB_LINES`), as it reads the OSM index: the worker needs no new egress. ArcGIS Online's host
serves every one of its customers, so allowing it to the worker would open it to far more than Hobart's layer.
- **City of Hobart Road Formation** (ArcGIS Online, CC BY 4.0, the item's `licenseInfo`): layer 0 of
  `services1.arcgis.com/NHqdsnvwfSTg42I8/arcgis/rest/services/Road_Formation/FeatureServer`, lines typed `roatkb`
  (Top of Kerb) and `roaeof` (Edge of Formation, an unkerbed edge), in EPSG:28355.
- **Glenorchy City Council Kerbs** (data.gov.au `glenorchy-city-council-kerbs`, CC BY 3.0 AU), the GeoPackage in
  `maps.gcc.tas.gov.au/OpenData/gpkg/kerbs.zip`, EPSG:28355, kerb lines with no type (0.5 m accuracy for 92%).
- **City of Gold Coast Kerb and Channel** (ArcGIS Online, "Creative Commons Attribution 3.0 Unported License", the
  layer's own item record, credited "City of Gold Coast", read 26 Dec 2026): layer 0 of
  `services.arcgis.com/3vStCH7NDoBOZ5zn/arcgis/rest/services/Kerb_and_Channel/FeatureServer`, 45,421 lines in
  EPSG:28356. `ROAD_EDGE_TYPE` says what each is: barrier, semi-mountable and mountable kerbs are kerbs; a channel
  with no kerb and an edge restraint (a strip flush with the road) are unkerbed edges. Only the lines in service
  (`GIS_SYSTEM_STATUS` INST) are taken.
- **City of Launceston Kerb_Channel** (ArcGIS Online, item "RoadAssets", CC BY 4.0, credited "City of Launceston", read
  26 Dec 2026): layer 4 of `services.arcgis.com/yeXpdyjk3azbqItW/arcgis/rest/services/RoadAssets/FeatureServer`, 5,271
  kerbs in EPSG:28355, all of them kerbs of one material or another. Against OSM's roads inside the council's area, a
  kerb is found on both sides at 58% of places and on one at 92%, a median 9.0 m apart.
- **City of Perth** (ArcGIS Online, CC BY 4.0, credited "City of Perth", read 26 Dec 2026): `INF_RD_KERBLINES_PV`, 1,784
  lines, and `INF_RD_ROADSEAL_PV`, 1,000 polygons of road surface, both under
  `services7.arcgis.com/v8XBa2naYNQGOjlG`, asked for in EPSG:28350. The kerb lines leave out most medians and some whole
  streets, so the seal's own edge is a kerb too wherever no kerb line is within PERTH_SEAL_CLEAR_M of it (`seal_edges`):
  kerbs on both sides at 64% of places on the council's roads, not 49%, and a divided road's carriageway no longer reaches
  the far kerb of the other one. The city is the inner one alone: its neighbours' roads aren't in it.
- **Waverley Council's kerbs** (Sydney's Bondi; Transport for NSW's Open Data Hub, CC BY 4.0), in EPSG:28356, the lines
  of `providers.councils.waverley`, with no type.
- **The City of Adelaide's and Port Adelaide Enfield's** (Data.SA, CC BY 4.0), in EPSG:28354:
  `providers.councils.south_australia`.
- **The ACT's** come from a mirror of their own (`providers.act.assets`), read into the same `KerbLines`.
- Clarence publishes nothing: kerbs there come from the rules and the cadastre (`core.kerbs.plan`).

**Without the mirror** (not configured, or not reachable) kerbs come from the rules, as in phase 1, and a road inside
one of these councils' areas gets a warning. For development only, `MAPCREATOR_KERB_LINES=live` reads them straight
from their hosts instead (`live`), cached; never set it on a worker.

The mirror (`FORMAT_VERSION`): table `sources` (name, url, licence, fetched, modified, features), table `lines` (id,
source, kind: `kerb` or `edge`, its line as WKB in its source's CRS, `EPSGS`) and an R*Tree `lines_rtree` on their
boxes. A box is read in one CRS, from the sources in it: MGA zones reuse the same numbers. The same file holds the City
of Hobart's street trees (`street_trees`: tables `trees` and `trees_rtree`, their own format version), from the same
ArcGIS organisation, and its Road Kerb Use (`kerb_use`: tables `kerb_use` and `kerb_use_rtree`, their own format
version), and Brisbane City Council's parking lines (`parking_lines`: tables `parking_lines` and `parking_lines_rtree`,
their own format version, in EPSG:28356), and Waverley's parking (`waverley`: tables `waverley_bays` and
`waverley_bays_rtree`). A refresh writes a new file and moves it into
place, so no build reads a half-written one.
"""

from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import shapely

from mapcreator.providers.base import Attribution
from mapcreator.providers.councils import south_australia as sa
from mapcreator.providers.councils import waverley

FORMAT_VERSION = 1
EPSG = 28355
KERB, EDGE = "kerb", "edge"
# Where a source tells its kerbs apart (the ACT's, `providers.act.assets`): a road's own outer kerb, and one round a
# traffic island. A plain KERB may be either.
OUTER, ISLAND = "outer", "island"
OWN_KERBS = (KERB, OUTER)  # the kinds that say a road is the source's own

HOBART = "hobart"
GLENORCHY = "glenorchy"
GOLD_COAST = "gold_coast"
WAVERLEY = "waverley"
LAUNCESTON = "launceston"
PERTH = "perth"
ADELAIDE = "adelaide"
PORT_ADELAIDE = "port_adelaide_enfield"
ACT = "act"
# Each source's lines' CRS, in the mirror and here.
EPSGS = {HOBART: 28355, GLENORCHY: 28355, GOLD_COAST: 28356, WAVERLEY: 28356, LAUNCESTON: 28355,
         PERTH: 28350, ADELAIDE: sa.EPSG, PORT_ADELAIDE: sa.EPSG}
ATTRIBUTIONS = {
    HOBART: Attribution(
        dataset='"Road Formation" (Top of Kerb and Edge of Formation) from the City of Hobart',
        holder="© City of Hobart",
        licence="CC BY 4.0",
        licence_url="https://creativecommons.org/licenses/by/4.0/",
    ),
    GLENORCHY: Attribution(
        dataset='"Glenorchy City Council Kerbs"',
        holder="© Glenorchy City Council",
        licence="CC BY 3.0 AU",
        licence_url="https://creativecommons.org/licenses/by/3.0/au/",
    ),
    GOLD_COAST: Attribution(
        dataset='"Kerb and Channel" from the City of Gold Coast',
        holder="City of Gold Coast",
        licence="CC BY 3.0",
        licence_url="https://creativecommons.org/licenses/by/3.0/",
    ),
    LAUNCESTON: Attribution(
        dataset='"RoadAssets" (kerbs) from the City of Launceston',
        holder="City of Launceston",
        licence="CC BY 4.0",
        licence_url="https://creativecommons.org/licenses/by/4.0/",
    ),
    PERTH: Attribution(
        dataset='"Kerb Lines" and "Road Seal" from the City of Perth',
        holder="City of Perth",
        licence="CC BY 4.0",
        licence_url="https://creativecommons.org/licenses/by/4.0/",
    ),
    WAVERLEY: waverley.ATTRIBUTION,
    ADELAIDE: Attribution(
        dataset='"Kerb and Water Table Network" from the City of Adelaide',
        holder="© City of Adelaide",
        licence="CC BY 4.0",
        licence_url="https://creativecommons.org/licenses/by/4.0/",
    ),
    PORT_ADELAIDE: Attribution(
        dataset='"Kerbs in City of Port Adelaide Enfield"',
        holder="© City of Port Adelaide Enfield",
        licence="CC BY 4.0",
        licence_url="https://creativecommons.org/licenses/by/4.0/",
    ),
    ACT: Attribution(
        dataset='"ACTGOV Kerb Assets" and "ACTGOV Traffic Island Assets" from the ACT Government',
        holder="© Australian Capital Territory",
        licence="CC BY 4.0",
        licence_url="https://creativecommons.org/licenses/by/4.0/",
    ),
}
HOBART_LAYER = ("https://services1.arcgis.com/NHqdsnvwfSTg42I8/arcgis/rest/services/Road_Formation/FeatureServer/0")
HOBART_TYPES = {"roatkb": KERB, "roaeof": EDGE}
HOBART_PAGE = 1000  # the layer's maxRecordCount
GOLD_COAST_LAYER = "https://services.arcgis.com/3vStCH7NDoBOZ5zn/arcgis/rest/services/Kerb_and_Channel/FeatureServer/0"
GOLD_COAST_TYPES = {**{k: KERB for k in ("BARRIER KERB AND CHANNEL", "BARRIER KERB", "SEMI-MOUNTABLE KERB",
                                         "SEMI-MOUNTABLE KERB & CHANNEL", "MOUNTABLE KERB AND CHANNEL",
                                         "MOUNTABLE KERB")},
                    "CHANNEL": EDGE, "EDGE RESTRAINT": EDGE}
LAUNCESTON_ASSETS = "https://services.arcgis.com/yeXpdyjk3azbqItW/arcgis/rest/services/RoadAssets/FeatureServer"
LAUNCESTON_LAYER = f"{LAUNCESTON_ASSETS}/4"
PERTH_SERVICES = "https://services7.arcgis.com/v8XBa2naYNQGOjlG/arcgis/rest/services"
PERTH_LAYER = f"{PERTH_SERVICES}/INF_RD_KERBLINES_PV/FeatureServer/0"
PERTH_SEAL_LAYER = f"{PERTH_SERVICES}/INF_RD_ROADSEAL_PV/FeatureServer/0"
# The seal's edge this near a kerb line is that kerb (a gutter or a paved parking lane between them), not another.
PERTH_SEAL_CLEAR_M = 3.0
PERTH_SEAL_MIN_M = 5.0  # a shorter piece of edge is a crumb between two kerb lines
PERTH_SEAL_JOIN_M = 0.05  # polygons this near each other are one road surface, with no edge between them
# The mirror keeps each line simplified to this (metres): Hobart's lines carry a vertex every centimetre or so, 84 MB
# as they come; a return's arc is still drawn to within 2 cm.
MIRROR_SIMPLIFY_M = 0.02
GLENORCHY_ZIP = "https://maps.gcc.tas.gov.au/OpenData/gpkg/kerbs.zip"
# Each council's lines' extent (min x, min y, max x, max y in its CRS, `EPSGS`; Hobart's layer extent and Glenorchy's
# GeoPackage contents, 24 Nov 2026; the Gold Coast's, Launceston's and Perth's layers' and the Adelaide councils' lines',
# 26 Dec 2026) and 200 m more: a road inside one has kerb lines to expect, so going without them gets a warning, and a
# live read (`live`) asks only the councils whose area it reaches.
AREAS = {HOBART: (517800.0, 5245600.0, 529700.0, 5256500.0), GLENORCHY: (511200.0, 5254300.0, 526200.0, 5267100.0),
         GOLD_COAST: (517400.0, 6877000.0, 554300.0, 6935900.0), WAVERLEY: waverley.AREA,
         LAUNCESTON: (499500.0, 5405000.0, 519400.0, 5433800.0), PERTH: (387400.0, 6459800.0, 395100.0, 6465800.0),
         ADELAIDE: (278600.0, 6130500.0, 283100.0, 6135800.0),
         PORT_ADELAIDE: (269100.0, 6136300.0, 287100.0, 6150200.0)}


@dataclass
class KerbLines:
    """The councils' lines in a box: (source, kind, line) each, in the box's CRS, and the sources they came from."""
    lines: list = field(default_factory=list)
    sources: set = field(default_factory=set)

    def kind(self, kind: str) -> list:
        return [ln for _, k, ln in self.lines if k == kind]

    def attributions(self) -> list[Attribution]:
        return [ATTRIBUTIONS[s] for s in sorted(self.sources) if s in ATTRIBUTIONS]


def areas_for(bbox: tuple[float, float, float, float], epsg: int = EPSG) -> list[str]:
    """The councils whose area the box (in `epsg`) reaches into."""
    x0, y0, x1, y1 = bbox
    return [k for k, (a, b, c, d) in AREAS.items() if EPSGS[k] == epsg and x0 <= c and x1 >= a and y0 <= d and y1 >= b]


# -- reading the mirror ------------------------------------------------------------------------------------------------

def read(path: str | Path, bbox: tuple[float, float, float, float], epsg: int = EPSG) -> KerbLines:
    """The mirror's lines whose boxes meet `bbox` (in `epsg`), from the sources in that CRS. The file is
    opened read-only and immutable."""
    uri = f"file:{Path(path).as_posix()}?mode=ro&immutable=1"
    con = sqlite3.connect(uri, uri=True)
    try:
        version = con.execute("SELECT value FROM meta WHERE key = 'format_version'").fetchone()
        if version is None or int(version[0]) != FORMAT_VERSION:
            raise ValueError(f"kerb lines mirror {path}: format {version} isn't {FORMAT_VERSION}; build it again")
        rows = con.execute(
            "SELECT l.source, l.kind, l.wkb FROM lines_rtree r JOIN lines l ON l.id = r.id "
            "WHERE r.maxx >= ? AND r.minx <= ? AND r.maxy >= ? AND r.miny <= ?",
            (bbox[0], bbox[2], bbox[1], bbox[3])).fetchall()
    finally:
        con.close()
    out = KerbLines()
    for source, kind, wkb in rows:
        if EPSGS.get(source) != epsg:  # another MGA zone's, whose numbers only look alike
            continue
        out.lines.append((source, kind, shapely.from_wkb(wkb)))
        out.sources.add(source)
    return out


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


def layer_rows(layer: str, fields: str, where: str, epsg: int, page_size: int,
               bbox: tuple[float, float, float, float] | None, user_agent: str, what: str):
    """An ArcGIS layer's features, (attributes, geometry as Esri JSON) each, all of them or those meeting `bbox` (in
    `epsg`): its FeatureServer's query, paged, in `epsg`. `what` names it where it fails."""
    offset = 0
    while True:
        params = {"where": where, "outFields": fields, "returnGeometry": "true", "outSR": epsg,
                  "f": "json", "resultOffset": offset, "resultRecordCount": page_size, "orderByFields": "OBJECTID"}
        if bbox is not None:
            params |= {"geometry": json.dumps({"xmin": bbox[0], "ymin": bbox[1], "xmax": bbox[2], "ymax": bbox[3],
                                               "spatialReference": {"wkid": epsg}}),
                       "geometryType": "esriGeometryEnvelope", "inSR": epsg, "spatialRel": "esriSpatialRelIntersects"}
        page = _get(f"{layer}/query", params, user_agent=user_agent).json()
        if "error" in page or "features" not in page:
            raise RuntimeError(f"{what} query failed: {str(page.get('error'))[:200]}")
        for f in page["features"]:
            yield f.get("attributes") or {}, f.get("geometry") or {}
        if not page.get("exceededTransferLimit") or not page["features"]:
            return
        offset += len(page["features"])


def layer_features(layer: str, fields: str, where: str, epsg: int, page_size: int,
                   bbox: tuple[float, float, float, float] | None, user_agent: str, what: str):
    """An ArcGIS layer's lines (`layer_rows`), (attributes, line) each."""
    for attributes, geometry in layer_rows(layer, fields, where, epsg, page_size, bbox, user_agent, what):
        for path in geometry.get("paths") or []:
            if len(path) >= 2:
                yield attributes, shapely.LineString([p[:2] for p in path])


def polygon(geometry: dict):
    """An Esri JSON polygon, its holes cut out; None for one with no area."""
    out = None
    for ring in geometry.get("rings") or []:
        if len(ring) < 4:
            continue
        part = shapely.make_valid(shapely.Polygon([p[:2] for p in ring]))
        out = part if out is None else out.symmetric_difference(part)  # a hole lies inside its outer ring
    return out if out is not None and out.area > 0 else None


def _typed(features, field_name: str, types: dict) -> list:
    """(kind, line) of each feature `types` gives a kind for, by its `field_name`."""
    typed = ((types.get(str(a.get(field_name) or "").strip()), line) for a, line in features)
    return [(kind, line) for kind, line in typed if kind]


def hobart_lines(bbox: tuple[float, float, float, float] | None = None, user_agent: str = "mapcreator mirror"):
    """Hobart's Top of Kerb and Edge of Formation lines, (kind, line) each, all of them or those meeting `bbox`
    (MGA55)."""
    got = layer_features(HOBART_LAYER, "Type_Description", "Type_Description IN ('roatkb','roaeof')", EPSG, HOBART_PAGE,
                         bbox, user_agent, "Hobart's Road Formation")
    return _typed(got, "Type_Description", HOBART_TYPES)


def gold_coast_lines(bbox: tuple[float, float, float, float] | None = None, user_agent: str = "mapcreator mirror"):
    """The Gold Coast's kerbs and unkerbed edges, (kind, line) each, all of them or those meeting `bbox` (MGA56)."""
    got = layer_features(GOLD_COAST_LAYER, "ROAD_EDGE_TYPE", "GIS_SYSTEM_STATUS = 'INST'", EPSGS[GOLD_COAST],
                         HOBART_PAGE, bbox, user_agent, "The Gold Coast's Kerb and Channel")
    return _typed(got, "ROAD_EDGE_TYPE", GOLD_COAST_TYPES)


def launceston_lines(bbox: tuple[float, float, float, float] | None = None, user_agent: str = "mapcreator mirror"):
    """Launceston's kerbs, (KERB, line) each, all of them or those meeting `bbox` (MGA55)."""
    return [(KERB, line) for _, line in layer_features(LAUNCESTON_LAYER, "OBJECTID", "1=1", EPSGS[LAUNCESTON],
                                                       HOBART_PAGE, bbox, user_agent, "Launceston's kerbs")]


def perth_lines(bbox: tuple[float, float, float, float] | None = None, user_agent: str = "mapcreator mirror"):
    """The City of Perth's kerbs, (KERB, line) each, all of them or those meeting `bbox` (MGA50): its kerb lines, and its
    road seal's edges where it has none (`seal_edges`)."""
    epsg = EPSGS[PERTH]
    kerbs = [line for _, line in layer_features(PERTH_LAYER, "OBJECTID", "1=1", epsg, HOBART_PAGE, bbox, user_agent,
                                                "Perth's kerb lines")]
    seals = [polygon(g) for _, g in layer_rows(PERTH_SEAL_LAYER, "OBJECTID", "1=1", epsg, HOBART_PAGE, bbox, user_agent,
                                               "Perth's road seal")]
    return [(KERB, line) for line in kerbs + seal_edges([p for p in seals if p is not None], kerbs)]


def seal_edges(seals: list, kerbs: list) -> list:
    """The edges of a road's surface (`seals`, polygons) further than PERTH_SEAL_CLEAR_M from every one of `kerbs`, each
    PERTH_SEAL_MIN_M long or more."""
    if not seals:
        return []
    edge = shapely.union_all(seals).buffer(PERTH_SEAL_JOIN_M).buffer(-PERTH_SEAL_JOIN_M).boundary
    if kerbs:
        edge = edge.difference(shapely.union_all(kerbs).buffer(PERTH_SEAL_CLEAR_M))
    parts = shapely.get_parts(edge)
    parts = shapely.get_parts(shapely.line_merge(shapely.union_all(parts))) if len(parts) else parts
    return [p for p in parts if p.geom_type == "LineString" and p.length >= PERTH_SEAL_MIN_M]


def glenorchy_lines(data: bytes | None = None, user_agent: str = "mapcreator mirror"):
    """Glenorchy's kerb lines, (KERB, line) each, from its zipped GeoPackage (downloaded unless `data` is given)."""
    data = data if data is not None else _get(GLENORCHY_ZIP, user_agent=user_agent).content
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".gpkg"))
        gpkg = z.read(name)
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "kerbs.gpkg"
        p.write_bytes(gpkg)
        con = sqlite3.connect(p)
        try:
            table, column = con.execute(
                "SELECT table_name, column_name FROM gpkg_geometry_columns LIMIT 1").fetchone()
            blobs = [r[0] for r in con.execute(f'SELECT "{column}" FROM "{table}"')]
        finally:
            con.close()
    out = []
    for blob in blobs:
        if blob is None:
            continue
        g = shapely.from_wkb(_gpkg_wkb(bytes(blob)))
        for part in shapely.get_parts(g):
            if part.geom_type == "LineString" and len(part.coords) >= 2:
                out.append((KERB, shapely.force_2d(part)))
    return out


def _gpkg_wkb(blob: bytes) -> bytes:
    """A GeoPackage geometry blob's WKB: past its 8-byte header and the envelope its flags say it carries."""
    flags = blob[3]
    envelope = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(flags >> 1) & 7]
    return blob[8 + envelope:]


def write_mirror(path: str | Path, sources: dict[str, list], meta: dict[str, dict],
                 trees: dict[str, list] | None = None, kerb_use: dict[str, list] | None = None,
                 parking_lines: dict[str, list] | None = None, melbourne_bays: dict[str, tuple] | None = None,
                 sydney_bays: dict[str, list] | None = None, walls: dict[str, list] | None = None,
                 kerb_bays: dict[str, list] | None = None, lights: dict[str, list] | None = None,
                 footpaths: dict[str, list] | None = None, waverley_bays: list | None = None,
                 road_widths: dict[str, list] | None = None, footpath_lines: dict[str, tuple] | None = None) -> None:
    """Write the mirror at `path` (a new file, moved into place when complete): `sources` is each source's
    (kind, line) list, `meta` its url, licence and dates; `trees`, if given, each street-tree source's rows, and
    `kerb_use` each kerb restriction source's, `parking_lines` each parking line source's (in its own CRS), and
    `melbourne_bays` each bay source's (runs, plates), `sydney_bays` each accessible bay source's, `walls` each
    retaining wall source's, `kerb_bays` each source of bays as kerb lengths' (`kerb_bays`), `lights` each street
    light source's, `footpaths` each source of footpaths as areas, `waverley_bays` Waverley's parking, `road_widths` each
    road width source's and `footpath_lines` each source of footpaths as lines (its rows and area), into the same file (each module's `write_tables`)."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    try:
        con.executescript("""
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE sources (name TEXT PRIMARY KEY, url TEXT, licence TEXT, fetched TEXT, modified TEXT,
                                  features INTEGER);
            CREATE TABLE lines (id INTEGER PRIMARY KEY, source TEXT, kind TEXT, wkb BLOB);
            CREATE VIRTUAL TABLE lines_rtree USING rtree(id, minx, maxx, miny, maxy);
        """)
        con.execute("INSERT INTO meta VALUES ('format_version', ?)", (str(FORMAT_VERSION),))
        con.execute("INSERT INTO meta VALUES ('crs', ?)", (f"EPSG:{EPSG}",))
        k = 0
        for name, lines in sources.items():
            m = meta.get(name, {})
            con.execute("INSERT INTO sources VALUES (?, ?, ?, ?, ?, ?)",
                        (name, m.get("url"), m.get("licence"), m.get("fetched"), m.get("modified"), len(lines)))
            for kind, line in lines:
                line = shapely.simplify(line, MIRROR_SIMPLIFY_M, preserve_topology=False)
                if line.is_empty or line.length <= 0:
                    continue
                k += 1
                x0, y0, x1, y1 = line.bounds
                con.execute("INSERT INTO lines VALUES (?, ?, ?, ?)", (k, name, kind, shapely.to_wkb(line)))
                con.execute("INSERT INTO lines_rtree VALUES (?, ?, ?, ?, ?)", (k, x0, x1, y0, y1))
        if trees is not None:
            from mapcreator.providers.councils import street_trees

            street_trees.write_tables(con, trees, meta)
        if kerb_use is not None:
            from mapcreator.providers.councils import kerb_use as ku

            ku.write_tables(con, kerb_use, meta)
        if parking_lines is not None:
            from mapcreator.providers.councils import parking_lines as pl

            pl.write_tables(con, parking_lines, meta)
        if melbourne_bays is not None:
            from mapcreator.providers.councils import melbourne_bays as mb

            mb.write_tables(con, melbourne_bays, meta)
        if sydney_bays is not None:
            from mapcreator.providers.councils import sydney_bays as sb

            sb.write_tables(con, sydney_bays, meta)
        if walls is not None:
            from mapcreator.providers.councils import retaining_walls as rw

            rw.write_tables(con, walls, meta)
        if kerb_bays is not None:
            from mapcreator.providers.councils import kerb_bays as kb

            kb.write_tables(con, kerb_bays, meta)
        if lights is not None:
            from mapcreator.providers.councils import street_lights as sl

            sl.write_tables(con, lights, meta)
        if footpaths is not None:
            from mapcreator.providers.councils import footpaths as fp

            fp.write_tables(con, footpaths, meta)
        if waverley_bays is not None:
            waverley.write_tables(con, waverley_bays)
        if road_widths is not None:
            from mapcreator.providers.councils import road_widths as rwd

            rwd.write_tables(con, road_widths, meta)
        if footpath_lines is not None:
            from mapcreator.providers.councils import footpath_lines as fl

            fl.write_tables(con, footpath_lines, meta)
        con.commit()
    finally:
        con.close()
    tmp.replace(path)


def live(bbox: tuple[float, float, float, float], cache_dir: Path, user_agent: str, epsg: int = EPSG) -> KerbLines:
    """Development only: the councils' lines in a box (in `epsg`), straight from their hosts, cached per box, and
    whole for Glenorchy's and Waverley's zips. A worker reads the mirror."""
    out = KerbLines()
    areas = areas_for(bbox, epsg)
    if WAVERLEY in areas:
        got = waverley.live_kerbs(bbox, cache_dir, user_agent)
        out.lines += [(WAVERLEY, k, ln) for k, ln in got]
        if got:
            out.sources.add(WAVERLEY)
    folder = Path(cache_dir) / "kerb_lines"
    folder.mkdir(parents=True, exist_ok=True)
    for name, fetch in ((HOBART, hobart_lines), (GOLD_COAST, gold_coast_lines), (LAUNCESTON, launceston_lines),
                        (PERTH, perth_lines), (ADELAIDE, sa.adelaide_lines), (PORT_ADELAIDE, sa.port_adelaide_lines)):
        if name not in areas:
            continue
        key = hashlib.sha256(json.dumps([round(v) for v in bbox]).encode()).hexdigest()[:16]
        f = folder / f"{name}_{key}.wkb.json"
        if f.exists():
            got = [(k, shapely.from_wkb(bytes.fromhex(h))) for k, h in json.loads(f.read_text())]
        else:
            got = fetch(bbox, user_agent)
            f.write_text(json.dumps([(k, shapely.to_wkb(ln, hex=True)) for k, ln in got]))
        out.lines += [(name, k, ln) for k, ln in got]
        if got:
            out.sources.add(name)
    if GLENORCHY in areas:
        z = folder / "glenorchy_kerbs.zip"
        if not z.exists():
            z.write_bytes(_get(GLENORCHY_ZIP, user_agent=user_agent).content)
        box = shapely.box(*bbox)
        got = [(k, ln) for k, ln in glenorchy_lines(z.read_bytes()) if ln.intersects(box)]
        out.lines += [(GLENORCHY, k, ln) for k, ln in got]
        if got:
            out.sources.add(GLENORCHY)
    return out
