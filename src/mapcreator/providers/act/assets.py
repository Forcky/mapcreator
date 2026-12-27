"""The ACT Government's road and street data, read from one local mirror: speed zones, kerb lines, street trees,
street lights, safety barriers, road signs and blocks (land parcels).

**The datasets** (`LAYERS`), all hosted by the ACT Government on ArcGIS Online (its own data on Esri's platform; nothing
in it is Esri's own content), each item's `licenseInfo` "Creative Commons By Attribution 4.0 (Australian Capital
Territory)" and its credit "© Australian Capital Territory" (read 26 Dec 2026). The ACT's data terms
(https://www.actmapi.act.gov.au/terms-and-conditions) ask that the data be acknowledged whenever it's used, in a way
that doesn't suggest the ACT Government endorses the use. Counts are of 26 Dec 2026:
- **Speed zones** ("ACTGOV Road Network 2025 Speed Zones view", 45,447 lines): one line for each direction of travel
  (`CARRIAGEWAY` ASCENDING or DESCENDING) with `SPEED_ZONE`, a number or "SCHOOL ZONE" (`zones_from`). "Indicative
  only", in the ACT's words, and "may not reflect current or posted speed limits".
- **Kerbs** ("ACTGOV Kerb Assets", 41,727 lines, 7,200 km): every kerb with its type, and the edges of the sealed
  roads that have none (`KERB_KINDS`). The kerbs round traffic islands are among them, told apart by the islands' own
  outlines ("ACTGOV Traffic Island Assets", 8,596; `split_islands`).
- **Trees** ("ACTGOV Tree Assets", 786,582 points): the 454,846 street trees, with their species for about two in three.
  No heights.
- **Street lights** ("ACTGOV Streetlight Column Assets", 83,166 points): every column the ACT looks after, with its
  height and its arm's length (`lights_from`). The ones the National Capital Authority or a developer still looks after
  aren't there (State Circle's, say).
- **Safety barriers** ("ACTGOV Road Barrier Assets", 2,199 lines, 252 km on the map, 205 km on the ground): every
  guard rail, concrete barrier and wire rope Roads ACT looks after, where it stands (`barriers_from`). Those of other
  agencies "may not be included" in the ACT's words, so a road without one here isn't known to have none.
- **Road signs** ("ACTGOV Sign Group Assets", 76,831 posts): the codes of the signs on every post Roads ACT looks after
  (`act.road_signs`).
- **Blocks** ("ACTGOV BLOCK", 152,987 parcels): the registered and approved ones on the ground (not strata). Roads lie
  between them: 97% of the ACT's mapped roads are in none.

**A feature of its own,** as every government's data is here: the kerbs, trees and signs' limits stand beside the road,
and its centreline, tags and routing stay OpenStreetMap's alone.

**Where they're placed** (`to_road_frame`). The layers are in GDA2020 (EPSG:7855). The build reads OSM's longitudes and
latitudes as GDA2020 too (`providers.base.LONLAT_CRS`), but Canberra's roads in OSM sit as if drawn over GDA94
imagery, so as built they stand about 1.3 m south-south-west of the surveyed kerbs, and a 7 m street's centreline is
nearly on one of them. So the ACT's data is moved with them: its GDA94 longitudes and latitudes are read as OSM's are.
Measured on 4,000 roads, a residential street's middle is then 0.2 m from halfway between its kerbs, not 0.4 m, and
both kerbs are found where they should be on 60% of streets, not 37%. If `LONLAT_CRS` ever changes, this follows it.
The barriers' layer says EPSG:7855 like the others, but its coordinates are Web Mercator's (so their lengths there are
1.23 times the real ones), over GDA94: read so, they stand evenly either side of the surveyed kerbs, 0.7 m from them;
read over GDA2020 they're all off to the south-west. They're told apart by their size, so a corrected layer reads too.

**Where it comes from.** A build never fetches it. An operator job (`scripts/mirror_act.py`, outside the worker) pages
the layers into one SQLite file, which the worker reads by box (`act_assets` in the settings, `MAPCREATOR_ACT_ASSETS`):
ArcGIS Online's host serves every one of its customers, so the worker isn't given it. Without the mirror a road in
the ACT is built as anywhere else on the national data.

The mirror (FORMAT_VERSION, in EPSG:28355, the CRS of builds there): tables `meta` and `sources`, and `zones`, `kerbs`,
`trees`, `lights`, `barriers`, `signs` and `parcels`, each with an R*Tree on its boxes. A refresh writes a new file and moves it
into place, so no build reads a half-written one.
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import shapely

from mapcreator.core.road_survey import CONCRETE, RAIL, WIRE
from mapcreator.providers.base import LONLAT_CRS, Attribution
from mapcreator.providers.councils.kerb_lines import ACT, EDGE, ISLAND, MIRROR_SIMPLIFY_M, OUTER, KerbLines
from mapcreator.providers.councils.street_trees import ACT_TREES, StreetTrees
from mapcreator.providers.speed_zones import SpeedZones, Zone, chains, paired

FORMAT_VERSION = 4
EPSG = 28355  # the mirror's, and every build's in the ACT: GDA94 / MGA zone 55
LAYER_EPSG = 7855  # the layers' own: GDA2020 / MGA zone 55
_GDA94 = 4283
LICENCE = "CC BY 4.0"
_HOST = "https://services1.arcgis.com/E5n4f1VY84i0xSjy/arcgis/rest/services"
# Each layer: its address, the fields asked for, which features, and its maxRecordCount.
LAYERS = {
    "zones": (f"{_HOST}/ACTGOV_Road_Network_2025_Speed_Zones_view/FeatureServer/0",
              "OBJECTID,ROAD_NAME,SPEED_ZONE,CARRIAGEWAY", "1=1", 1000),
    "kerbs": (f"{_HOST}/ACTGOV_Kerb_Assets/FeatureServer/1", "OBJECTID,ASSET_SUB_TYPE,OPERATIONAL_STATE", "1=1", 2000),
    "islands": (f"{_HOST}/ACTGOV_Traffic_Island_Assets/FeatureServer/1", "OBJECTID", "1=1", 2000),
    "trees": (f"{_HOST}/ACTGOV_Tree_Assets/FeatureServer/0", "OBJECTID,ASSET_ID,BOTANICAL_NAME,GENUS",
              "ASSET_SUB_TYPE = 'STREET TREE' AND (OPERATIONAL_STATE = 'ACTIVE' OR OPERATIONAL_STATE IS NULL)", 2000),
    "lights": (f"{_HOST}/ACTGOV_Streetlight_Column_Assets/FeatureServer/1",
               "OBJECTID,COLUMN_TYPE,COLUMN_HEIGHT,OUTREACH_ARM_COUNT,OUTREACH_ARM_LENGTH",
               "OPERATIONAL_STATE = 'ACTIVE' OR OPERATIONAL_STATE IS NULL", 2000),
    "barriers": (f"{_HOST}/ACTGOV_Road_Barrier_Assets/FeatureServer/1", "OBJECTID,ASSET_SUB_TYPE", "1=1", 2000),
    "signs": (f"{_HOST}/ACTGOV_Sign_Group_Assets/FeatureServer/1",
              "OBJECTID,LOCATION,OPERATIONAL_STATE,SIGN_BLADE_CODES", "SIGN_BLADE_CODES IS NOT NULL", 2000),
    "parcels": (f"{_HOST}/ACTGOV_BLOCKS/FeatureServer/0", "OBJECTID",
                "CURRENT_LIFECYCLE_STAGE IN ('REGISTERED', 'APPROVED') AND STRATUM_DATUM_ID IS NULL", 1000),
}


def _attribution(dataset: str, note: str = "") -> Attribution:
    return Attribution(dataset=dataset, holder="© Australian Capital Territory", licence=LICENCE,
                       licence_url="https://creativecommons.org/licenses/by/4.0/", note=note)


# The kerbs' and the trees' are with the councils' (`councils.kerb_lines.ATTRIBUTIONS`, `street_trees.ATTRIBUTIONS`).
ZONES_ATTRIBUTION = _attribution('"ACTGOV Road Network 2025 Speed Zones" from the ACT Government',
                                 "Used for the speed signs and curve markers only; school zones are left out.")
LIGHTS_ATTRIBUTION = _attribution('"ACTGOV Streetlight Column Assets" from the ACT Government')
BARRIERS_ATTRIBUTION = _attribution('"ACTGOV Road Barrier Assets" from the ACT Government',
                                    "Used for safety barriers, beside the OpenStreetMap road and not merged with it.")
SIGNS_ATTRIBUTION = _attribution('"ACTGOV Sign Group Assets" from the ACT Government',
                                 "Signs stand on the road as built, at their recorded distance along it; which way each "
                                 "faces, and which way a curve sign bends, are worked out from the ACT's own road lines.")
PARCELS_ATTRIBUTION = _attribution('"ACTGOV BLOCK" (land parcels) from the ACT Government')

# What stands along each line of the kerbs layer: a kerb, or none (a sealed road's edge, a kerb level with the road,
# an open drain that a car drives over).
KERB_KINDS = {
    **dict.fromkeys((
        "KERB AND GUTTER", "MOUNTABLE KERB", "MODIFIED LAYBACK KERB", "KERB ONLY", "MOUNTABLE KERB AND GUTTER",
        "KERB ONLY ALTERNATIVE", "SPECIAL KERB TYPE K4A", "BARRIER KERB AND GUTTER", "CASTELLATED KERB",
        "CASTLEATED KERB", "MODIFIED MOUNTABLE KERB", "KERB AND GUTTER SPECIAL", "SPECIAL MODIFIED LAYBACK",
        "KERB AND GUTTER SPECIAL AT RAIN GARDENS", "PERMEABLE KERB", "SPECIAL KERB ONLY"), OUTER),
    **dict.fromkeys((
        "EDGE OF BITUMEN", "EDGE OF ROAD / PATH / TRACK / TRAIL", "FLUSH KERB", "SPECIAL FLUSH KERB",
        "OPEN CONCRETE INVERT", "REINFORCED OPEN CONCRETE INVERT"), EDGE),
}
ISLAND_NEAR_M = 0.3  # a kerb this near an island's outline all along (ISLAND_SHARE of it) is the island's
ISLAND_SHARE = 0.6
SPEEDS = frozenset(range(10, 120, 10))  # km/h; the layer's few 15 and 25 zones have no sign of ours


# -- the layers' features into the mirror's rows -----------------------------------------------------------------------

@lru_cache(maxsize=None)
def _transformers():
    from pyproj import Transformer

    return (Transformer.from_crs(LAYER_EPSG, _GDA94, always_xy=True),
            Transformer.from_crs(LONLAT_CRS, EPSG, always_xy=True))


MERCATOR_R_M = 6378137.0
MGA_MOST_M = 1e6  # an easting in MGA is under this; the ACT's in Web Mercator are 16.6 million


def to_road_frame(xy) -> np.ndarray:
    """The layers' coordinates (LAYER_EPSG; or Web Mercator over GDA94, as one layer's are) in EPSG, moved as OSM's are
    (module notes)."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    gda94, osm = _transformers()
    if len(xy) and xy[0, 0] > MGA_MOST_M:
        lon = np.degrees(xy[:, 0] / MERCATOR_R_M)
        lat = np.degrees(2.0 * np.arctan(np.exp(xy[:, 1] / MERCATOR_R_M)) - np.pi / 2.0)
        return np.column_stack(osm.transform(lon, lat))
    return np.column_stack(osm.transform(*gda94.transform(xy[:, 0], xy[:, 1])))


def _paths(feature: dict) -> list[np.ndarray]:
    return [to_road_frame([p[:2] for p in path]) for path in (feature.get("geometry") or {}).get("paths") or []
            if len(path) >= 2]


def zones_from(features: Iterable[dict]) -> list[Zone]:
    """The speed zones: a road's two directions, drawn as a line each, joined into one zone (`speed_zones.paired`). A
    DESCENDING line is drawn the way its traffic goes, against the ASCENDING one, except for a few drawn on the same line
    the same way, which are turned round here. School zones are left out (a part-time limit never becomes a permanent
    sign), and so is a line given two limits one way: it was cut into zones that the layer doesn't place along it."""
    lines, ascending = [], set()
    for f in features:
        a = f.get("attributes") or {}
        try:
            limit = int(str(a.get("SPEED_ZONE")).strip())
        except ValueError:
            continue
        if limit not in SPEEDS:
            continue
        for line in chains(_paths(f)):
            key = tuple(map(tuple, np.round(shapely.get_coordinates(line), 1)))
            descending = a.get("CARRIAGEWAY") == "DESCENDING"
            if not descending:
                ascending.add(key)
            lines.append((key, descending, limit, str(a.get("ROAD_NAME") or "").strip().title(), line))
    limits: dict[tuple, set] = {}
    placed = []
    for key, descending, limit, name, line in lines:
        if descending and key in ascending:
            key, line = key[::-1], line.reverse()
        limits.setdefault(key, set()).add(limit)
        placed.append((key, limit, name, line))
    kept = [Zone(k, "", "", name, limit, None, line)
            for k, (key, limit, name, line) in enumerate(placed, 1) if len(limits[key]) == 1]
    return paired(kept, digits=1)


def road_lines(features: Iterable[dict]) -> list[shapely.LineString]:
    """The lines of the ACT's roads, those the speed zones are drawn on: each once, whatever its zone."""
    out = {}
    for f in features:
        for line in chains(_paths(f)):
            key = tuple(map(tuple, np.round(shapely.get_coordinates(line), 1)))
            if key[::-1] not in out:
                out.setdefault(key, line)
    return list(out.values())


def split_islands(lines: list[tuple[str, shapely.LineString]], islands: list) -> list[tuple[str, shapely.LineString]]:
    """The kerbs, those that run round a traffic island (its outline, a line, in `islands`) as ISLAND: a kerb line within
    ISLAND_NEAR_M of island outlines for ISLAND_SHARE of its length."""
    if not islands:
        return lines
    tree, out = shapely.STRtree(islands), []
    for kind, line in lines:
        if kind == OUTER:
            near = tree.query(line, predicate="dwithin", distance=ISLAND_NEAR_M)
            if len(near):
                beside = shapely.union_all([islands[i].buffer(ISLAND_NEAR_M) for i in near])
                if line.intersection(beside).length >= ISLAND_SHARE * line.length:
                    kind = ISLAND
        out.append((kind, line))
    return out


def kerbs_from(features: Iterable[dict], islands: Iterable[dict] = ()) -> list[tuple[str, shapely.LineString]]:
    """The kerb lines, (kind, line) each: OUTER, ISLAND or EDGE."""
    lines = []
    for f in features:
        a = f.get("attributes") or {}
        kind = KERB_KINDS.get(str(a.get("ASSET_SUB_TYPE") or "").strip())
        if kind is None or a.get("OPERATIONAL_STATE") not in ("ACTIVE", None):
            continue
        lines += [(kind, shapely.LineString(p)) for p in _paths(f)]
    rings = [shapely.LineString(to_road_frame([p[:2] for p in ring])) for f in islands
             for ring in (f.get("geometry") or {}).get("rings") or [] if len(ring) >= 4]
    out = []
    for kind, line in split_islands(lines, rings):
        line = shapely.simplify(line, MIRROR_SIMPLIFY_M, preserve_topology=False)
        if not line.is_empty and line.length > 0:
            out.append((kind, line))
    return out


def trees_from(features: Iterable[dict]) -> list[tuple]:
    """The street trees, (asset, x, y, species) each: the botanical name, else the genus, else None."""
    rows = []
    for f in features:
        a, g = f.get("attributes") or {}, f.get("geometry") or {}
        if not isinstance(g.get("x"), (int, float)) or not isinstance(g.get("y"), (int, float)):
            continue
        names = (str(a.get(k) or "").strip() for k in ("BOTANICAL_NAME", "GENUS"))
        rows.append((a.get("ASSET_ID"), g["x"], g["y"],
                     next((n for n in names if n and n.lower() != "unknown"), None)))
    if not rows:
        return []
    xy = to_road_frame([(r[1], r[2]) for r in rows])
    return [(r[0], float(x), float(y), r[3]) for r, (x, y) in zip(rows, xy)]


# What a light of these types stands on isn't a column beside a road.
NOT_COLUMNS = frozenset({"UNDERPASS", "STRUCTURE", "BUS SHELTER", "IN GROUND", "BRIDGE", "BRICK WALL", "TOILET BLOCK",
                         "BOLLARD"})


def lights_from(features: Iterable[dict]) -> list[tuple[float, float, float, float]]:
    """The street light columns, (x, y, height, arm) each in metres, the arm 0 where it has none or none is given. One
    without a height is left out."""
    rows = []
    for f in features:
        a, g = f.get("attributes") or {}, f.get("geometry") or {}
        height = a.get("COLUMN_HEIGHT")
        if not all(isinstance(v, (int, float)) for v in (g.get("x"), g.get("y"), height)) or height <= 0:
            continue
        if str(a.get("COLUMN_TYPE") or "").strip() in NOT_COLUMNS:
            continue
        arm = a.get("OUTREACH_ARM_LENGTH") if a.get("OUTREACH_ARM_COUNT") != 0 else 0
        rows.append((g["x"], g["y"], float(height), float(arm or 0)))
    if not rows:
        return []
    xy = to_road_frame([r[:2] for r in rows])
    return [(float(x), float(y), r[2], r[3]) for r, (x, y) in zip(rows, xy)]


BARRIER_KINDS = {"CORRUGATED METAL GUARDRAIL": RAIL, "CONCRETE BARRIER": CONCRETE, "CABLE GUARDRAIL": WIRE}


def barriers_from(features: Iterable[dict]) -> list[tuple[str, shapely.LineString]]:
    """The safety barriers, (kind, line) each (`core.road_survey.KINDS`)."""
    out = []
    for f in features:
        kind = BARRIER_KINDS.get(str((f.get("attributes") or {}).get("ASSET_SUB_TYPE") or "").strip())
        if kind is not None:
            out += [(kind, line) for line in map(shapely.LineString, _paths(f)) if line.length > 0]
    return out


def parcels_from(features: Iterable[dict]) -> list[shapely.Polygon]:
    from mapcreator.providers.parcels import polygons
    from mapcreator.providers.tas_list.cadastre import esri_polygon

    out = []
    for f in features:
        rings = [to_road_frame([p[:2] for p in r]).tolist() for r in (f.get("geometry") or {}).get("rings") or []
                 if len(r) >= 4]
        if rings:
            out += polygons(esri_polygon(rings))
    return out


# -- the mirror --------------------------------------------------------------------------------------------------------

def write_mirror(path: str | Path, *, zones: list[Zone] = (), kerbs: list = (), trees: list = (), lights: list = (),
                 barriers: list = (), signs: list = (), parcels: list = (),
                 meta: dict[str, dict] | None = None) -> None:
    """Write the mirror at `path` (a new file, moved into place when complete), every line and point in EPSG. `meta`:
    each table's fetched and modified dates."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    try:
        con.executescript("""
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE sources (name TEXT PRIMARY KEY, url TEXT, licence TEXT, fetched TEXT, modified TEXT,
                                  features INTEGER);
            CREATE TABLE zones (id INTEGER PRIMARY KEY, name TEXT, forward INTEGER, backward INTEGER, wkb BLOB);
            CREATE TABLE kerbs (id INTEGER PRIMARY KEY, kind TEXT, wkb BLOB);
            CREATE TABLE trees (id INTEGER PRIMARY KEY, asset TEXT, species TEXT, x REAL, y REAL);
            CREATE TABLE lights (id INTEGER PRIMARY KEY, x REAL, y REAL, height REAL, arm REAL);
            CREATE TABLE barriers (id INTEGER PRIMARY KEY, kind TEXT, wkb BLOB);
            CREATE TABLE signs (id INTEGER PRIMARY KEY, sign TEXT, kind TEXT, value INTEGER, faces REAL, side TEXT,
                                post TEXT, text TEXT, x REAL, y REAL);
            CREATE TABLE parcels (id INTEGER PRIMARY KEY, wkb BLOB);
        """)
        con.execute("INSERT INTO meta VALUES ('format_version', ?)", (str(FORMAT_VERSION),))
        con.execute("INSERT INTO meta VALUES ('crs', ?)", (f"EPSG:{EPSG}",))
        wkb = shapely.to_wkb
        rows = {
            "zones": [(k, z.name, z.forward, z.backward, wkb(z.line)) for k, z in enumerate(zones, 1)],
            "kerbs": [(k, kind, wkb(line)) for k, (kind, line) in enumerate(kerbs, 1)],
            "trees": [(k, None if t[0] is None else str(t[0]), t[3], t[1], t[2]) for k, t in enumerate(trees, 1)],
            "lights": [(k, *r) for k, r in enumerate(lights, 1)],
            "barriers": [(k, kind, wkb(line)) for k, (kind, line) in enumerate(barriers, 1)],
            "signs": [(k, r.id, r.kind, r.value, r.faces, r.side, r.post, r.text, *r.xy) for k, r in enumerate(signs, 1)],
            "parcels": [(k, wkb(p)) for k, p in enumerate(parcels, 1)],
        }
        bounds = {
            "zones": [z.line.bounds for z in zones], "kerbs": [line.bounds for _, line in kerbs],
            "trees": [(t[1], t[2], t[1], t[2]) for t in trees],
            "lights": [(r[0], r[1], r[0], r[1]) for r in lights], "barriers": [line.bounds for _, line in barriers],
            "signs": [(*r.xy, *r.xy) for r in signs],
            "parcels": [p.bounds for p in parcels],
        }
        for table, got in rows.items():
            con.execute(f"CREATE VIRTUAL TABLE {table}_rtree USING rtree(id, minx, maxx, miny, maxy)")
            if got:
                con.executemany(f"INSERT INTO {table} VALUES ({','.join('?' * len(got[0]))})", got)
            con.executemany(f"INSERT INTO {table}_rtree VALUES (?, ?, ?, ?, ?)",
                            [(k, x0, x1, y0, y1) for k, (x0, y0, x1, y1) in enumerate(bounds[table], 1)])
            m = (meta or {}).get(table, {})
            con.execute("INSERT INTO sources VALUES (?, ?, ?, ?, ?, ?)",
                        (table, LAYERS[table][0], LICENCE, m.get("fetched"), m.get("modified"), len(got)))
        con.commit()
    finally:
        con.close()
    tmp.replace(path)


def _read(path: str | Path, table: str, columns: str, bbox) -> list[tuple]:
    """The rows of `table` whose boxes meet `bbox` (EPSG). The file is opened read-only and immutable."""
    con = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro&immutable=1", uri=True)
    try:
        version = con.execute("SELECT value FROM meta WHERE key = 'format_version'").fetchone()
        if version is None or int(version[0]) != FORMAT_VERSION:
            raise ValueError(f"ACT mirror {path}: format {version} isn't {FORMAT_VERSION}; build it again")
        return con.execute(
            f"SELECT {columns} FROM {table}_rtree r JOIN {table} t ON t.id = r.id "
            "WHERE r.maxx >= ? AND r.minx <= ? AND r.maxy >= ? AND r.miny <= ? ORDER BY t.id",
            (bbox[0], bbox[2], bbox[1], bbox[3])).fetchall()
    finally:
        con.close()


def _in_28355(epsg: int) -> None:
    if epsg != EPSG:
        raise ValueError(f"the ACT is in EPSG:{EPSG}, not EPSG:{epsg}")


def speed_zones(path: str | Path, bbox, epsg: int = EPSG) -> SpeedZones:
    """The speed zones in a box, their lines in `epsg`."""
    from mapcreator.providers import speed_zones as sz

    box = bbox if epsg == EPSG else sz._bounds(bbox, epsg, EPSG)
    rows = _read(path, "zones", "t.id, t.name, t.forward, t.backward, t.wkb", box)
    lines = [shapely.from_wkb(r[4]) for r in rows]
    if epsg != EPSG and lines:
        lines = list(sz.reproject(lines, EPSG, epsg))
    return SpeedZones([Zone(i, "", "", name, fwd, back, line)
                       for (i, name, fwd, back, _), line in zip(rows, lines)])


def kerb_lines(path: str | Path, bbox) -> KerbLines:
    rows = _read(path, "kerbs", "t.kind, t.wkb", bbox)
    return KerbLines([(ACT, kind, shapely.from_wkb(wkb)) for kind, wkb in rows], {ACT} if rows else set())


def street_trees(path: str | Path, bbox) -> StreetTrees:
    rows = _read(path, "trees", "t.id, t.x, t.y, t.species", bbox)
    return StreetTrees.of([(*r, None, None) for r in rows], {ACT_TREES} if rows else set())


def street_lights(path: str | Path, bbox) -> np.ndarray:
    """The street light columns in a box, a row each: x, y, height, arm."""
    return np.array(_read(path, "lights", "t.x, t.y, t.height, t.arm", bbox), float).reshape(-1, 4)


def barriers(path: str | Path, bbox) -> list[tuple[str, shapely.LineString]]:
    """The safety barriers in a box, (kind, line) each."""
    return [(kind, shapely.from_wkb(wkb)) for kind, wkb in _read(path, "barriers", "t.kind, t.wkb", bbox)]


def road_signs(path: str | Path, bbox) -> list[tuple]:
    """The road signs in a box, (id, kind, value, faces, side, post, text, x, y) each (`act.road_signs`)."""
    return _read(path, "signs", "t.sign, t.kind, t.value, t.faces, t.side, t.post, t.text, t.x, t.y", bbox)


def lots(bbox, epsg: int, settings) -> list[shapely.Polygon]:
    """The blocks beside a road reserve in a box (`providers.parcels.Cadastre`)."""
    _in_28355(epsg)
    return [shapely.from_wkb(wkb) for (wkb,) in _read(settings.act_assets, "parcels", "t.wkb", bbox)]


# -- fetching (the mirror job) -----------------------------------------------------------------------------------------

def _get(url: str, params: dict, user_agent: str = "mapcreator mirror") -> dict:
    import httpx

    for attempt in range(4):
        try:
            r = httpx.get(url, params=params, timeout=120.0, headers={"User-Agent": user_agent}, follow_redirects=True)
            r.raise_for_status()
            got = r.json()
            if "error" in got:  # ArcGIS reports a failed query as HTTP 200
                raise RuntimeError(f"{url} failed: {str(got['error'])[:200]}")
            return got
        except (httpx.HTTPError, RuntimeError, ValueError):
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("unreachable")


def fetch(name: str, get: Callable[..., dict] = _get, workers: int = 4) -> tuple[list[dict], str | None]:
    """Every feature of a layer (LAYERS) and its last edit (ISO date) or None: its query, a page at a time, a few pages
    at once. Raises if fewer come than the layer counts, so a short answer never replaces a good mirror."""
    import datetime as dt

    url, fields, where, page = LAYERS[name]
    count = int(get(f"{url}/query", {"where": where, "returnCountOnly": "true", "f": "json"})["count"])

    def one(offset: int) -> list[dict]:
        return get(f"{url}/query", {"where": where, "outFields": fields, "returnGeometry": "true",
                                    "geometryPrecision": 3, "f": "json", "resultOffset": offset,
                                    "resultRecordCount": page, "orderByFields": "OBJECTID"}).get("features") or []

    with ThreadPoolExecutor(workers) as pool:
        features = [f for batch in pool.map(one, range(0, count, page)) for f in batch]
    if len(features) < count:
        raise RuntimeError(f"{url}: {len(features)} features of {count}")
    stamp = (get(url, {"f": "json"}).get("editingInfo") or {}).get("dataLastEditDate")
    return features, dt.datetime.fromtimestamp(stamp / 1000, dt.timezone.utc).date().isoformat() if stamp else None


def cadastre():
    """The blocks as `providers.parcels` asks for them: only where the mirror is configured."""
    from mapcreator.providers.parcels import Cadastre

    return Cadastre("ACT blocks", "ACT", lots, PARCELS_ATTRIBUTION)
