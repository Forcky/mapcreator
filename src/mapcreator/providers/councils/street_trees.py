"""Councils' street trees, the City of Hobart's first (the kerbs and footpaths research's phase 2, Q12), read from the kerb lines' mirror.

**What the layer holds.** `TreesWithAssetID` (ArcGIS Online, CC BY 4.0, the item's `licenseInfo`): layer 0 of
`services1.arcgis.com/NHqdsnvwfSTg42I8/arcgis/rest/services/TreesWithAssetID/FeatureServer`, points in EPSG:28355
typed by `Type_Description`: road trees (`roatree`, 11,478 on 29 Nov 2026), park trees (`pkstree`, 7,604), private
trees (`pvtetree`, 217) and untyped ones (58). Only the road trees are mirrored: the trees in the road reserve, which
the council plants and keeps in nature strips and footpaths. The layer has no species, height or canopy width (its
fields are ids, the survey method and edit dates; the points were last edited in October 2018), so `core.street_trees`
gives each a species default and, where the canopy model measured a crown at it, that crown's height. If the council
adds any of SPECIES_FIELDS, HEIGHT_FIELDS or CROWN_FIELDS, the mirror job takes them.

**Where it comes from.** Not fetched by a build: the kerb lines' mirror job (`scripts/mirror_kerb_lines.py`, outside
the worker) writes the trees into the same SQLite file as the councils' kerb lines (`kerb_lines` in the settings,
`MAPCREATOR_KERB_LINES`), from the same ArcGIS organisation as Hobart's Road Formation. No new host, no new setting
and no worker egress. A mirror written before the trees were added has no `trees` table: it reads as no street trees,
and the build goes on as before (`read` returns None).

**The City of Melbourne's trees** (Q12's mainland follow-up). "Trees, with species and dimensions (Urban Forest)"
(`data.melbourne.vic.gov.au`, dataset `trees-with-species-and-dimensions-urban-forest`, explore API v2.1; licence "CC
BY", https://creativecommons.org/licenses/by/4.0/legalcode, the portal's own metadata read 14 Dec 2026, which names no
attribution wording, so it is credited as "© City of Melbourne"; last modified 22 Sep 2025): 82,064 points in WGS84,
each with `scientific_name`, `genus` (never empty), `common_name`, `diameter_breast_height` (cm), `age_description`,
`useful_life_expectency` (sic) and `located_in`: Street (33,802) or Park (48,262). Only the street trees are mirrored.
The layer has no height or crown width, so a Melbourne tree's height is its family's (`species.HEIGHT_M`); its species
is the layer's `scientific_name`, else its `genus` (`core.species.street_family`). Its points are in EPSG:28355 (MGA
zone 55, the Australia region's CRS there), from the portal's WGS84 taken as GDA2020 as OSM's is. The City of
Melbourne publishes no kerb lines: its kerbs are the rule's, and its trees apply where they are
(`core.street_trees.covered_near`).

**The City of Sydney's trees.** "Trees" (`data.cityofsydney.nsw.gov.au`; layer 0
of `services1.arcgis.com/cNVyNtjGVZybOQWZ/arcgis/rest/services/Trees/FeatureServer`; CC BY 4.0, the item's `licenseInfo`,
its credit line "City of Sydney", read 22 Dec 2026; Data.NSW's copy of the record gives no licence): 49,600 points in
EPSG:7856 (GDA2020), each a `TreeType` of Street Tree (35,411, all mirrored) or Park Tree, with `SpeciesName`,
`TreeHeight` and `TreeCanopyNS` (the crown's width, north to south), whole metres mostly. So a Sydney tree has its own
height; one over SYDNEY_TALLEST_M is a slip of the pen (114 and 812 m) and its family's height is drawn instead. Its
points are moved to EPSG:28356 (GDA94, 1.5 m away), the Australia region's CRS there. The city publishes no kerb lines,
so its trees apply as Melbourne's do. Its palms (about 700 street trees) have no family of their own yet and are drawn as
STREET, as an unknown species is.

**Brisbane.** Brisbane City Council publishes no per-tree inventory (its portal, searched 14 Dec 2026: only the street
tree landscape character precincts, a table of recommended species per precinct, the City Plan's significant landscape
tree overlay and one arboretum's 1,181 trees). Planting trees by rule from the precincts would be trees from rules, not
data, so Brisbane gets none here; its roads keep their generic trees.

**Which trees a region reads** (`AREAS`, `areas_for`): each source's extent in its own CRS. A box outside every one
reads nothing, and the mirror is read for the sources whose area the box reaches (`read`'s `sources`), so a box in one
CRS never meets another source's points.

The mirror's tables (TREES_FORMAT_VERSION, in `meta` as `trees_format_version`): `trees` (id, source, asset: the
council's id, x and y in the source's CRS (`AREAS`), species, height_m and crown_m, NULL where the layer has none) and
an R*Tree `trees_rtree` on their points; a row in `sources` per source (`hobart_trees`, `melbourne_trees`,
`sydney_trees`) with its url, licence and dates. A mirror written before a source was added reads as none there.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from mapcreator.providers.base import LONLAT_CRS, Attribution

TREES_FORMAT_VERSION = 1
EPSG = 28355
HOBART_TREES = "hobart_trees"
MELBOURNE_TREES = "melbourne_trees"
SYDNEY_TREES = "sydney_trees"
ACT_TREES = "act_trees"  # from a mirror of its own (`providers.act.assets`)
ATTRIBUTIONS = {
    HOBART_TREES: Attribution(
        dataset='"TreesWithAssetID" (road trees) from the City of Hobart',
        holder="© City of Hobart",
        licence="CC BY 4.0",
        licence_url="https://creativecommons.org/licenses/by/4.0/",
    ),
    MELBOURNE_TREES: Attribution(
        dataset='"Trees, with species and dimensions (Urban Forest)" (street trees) from the City of Melbourne',
        holder="© City of Melbourne",
        licence="CC BY 4.0",
        licence_url="https://creativecommons.org/licenses/by/4.0/",
    ),
    SYDNEY_TREES: Attribution(
        dataset='"Trees" (street trees) from the City of Sydney',
        holder="© City of Sydney",
        licence="CC BY 4.0",
        licence_url="https://creativecommons.org/licenses/by/4.0/",
    ),
    ACT_TREES: Attribution(
        dataset='"ACTGOV Tree Assets" (street trees) from the ACT Government',
        holder="© Australian Capital Territory",
        licence="CC BY 4.0",
        licence_url="https://creativecommons.org/licenses/by/4.0/",
    ),
}
# Each source's extent, (EPSG, box) in that CRS: Hobart's is its kerb lines' area (`kerb_lines.AREAS`), Melbourne's
# the portal's bbox (14 Dec 2026), Sydney's its street trees' (22 Dec 2026) and the ACT's its trees' (26 Dec 2026), each
# and 200 m more.
AREAS = {
    HOBART_TREES: (28355, (517800.0, 5245600.0, 529700.0, 5256500.0)),
    MELBOURNE_TREES: (28355, (314800.0, 5808400.0, 323500.0, 5817400.0)),
    SYDNEY_TREES: (28356, (331000.0, 6244600.0, 336800.0, 6252900.0)),
    ACT_TREES: (28355, (679200.0, 6062200.0, 705700.0, 6109700.0)),
}
# Sources whose trees stand beside the council's own kerb lines (`kerb_lines` source); the others' kerbs are the rule's.
# How far behind the kerb a source's street trees stand on a grass verge (`core.street_trees`): the ACT's verges are 6 m
# wide in the middle case, kerb to property boundary (measured at 20,000 of its trees, 26 Dec 2026).
VERGES_M = {ACT_TREES: 6.0}
OWN_KERBS = {HOBART_TREES: "hobart", ACT_TREES: "act"}
MELBOURNE_PORTAL = ("https://data.melbourne.vic.gov.au/api/explore/v2.1/catalog/datasets/"
                    "trees-with-species-and-dimensions-urban-forest")
MELBOURNE_EXPORT = f"{MELBOURNE_PORTAL}/exports/geojson"
MELBOURNE_FIELDS = ("com_id", "scientific_name", "genus", "located_in")
MELBOURNE_STREET = "Street"
SYDNEY_LAYER = "https://services1.arcgis.com/cNVyNtjGVZybOQWZ/arcgis/rest/services/Trees/FeatureServer/0"
SYDNEY_EPSG = 7856  # the layer's own: GDA2020 / MGA zone 56
SYDNEY_STREET = "Street Tree"
SYDNEY_PAGE = 2000  # its maxRecordCount
SYDNEY_TALLEST_M = 40.0  # a street tree listed taller is a slip (22 Dec 2026: 32 m, then 70, 114 and 812 m)
HOBART_TREES_LAYER = "https://services1.arcgis.com/NHqdsnvwfSTg42I8/arcgis/rest/services/TreesWithAssetID/FeatureServer/0"
ROAD_TREE = "roatree"
PAGE = 1000  # the layer's maxRecordCount
# Fields taken if the layer ever has them (it has none of them on 29 Nov 2026), the first found of each.
SPECIES_FIELDS = ("Species", "Botanical_Name", "BotanicalName", "Botanical", "Scientific_Name", "Genus_Species",
                  "Genus", "Common_Name", "CommonName")
HEIGHT_FIELDS = ("Height", "Tree_Height", "Height_m", "HEIGHT")
CROWN_FIELDS = ("Canopy_Width", "Crown_Width", "Canopy_Spread", "Spread", "Canopy_m")


@dataclass
class StreetTrees:
    """Street trees in a box: each one's mirror id, point (EPSG:28355), species (None where unknown), height and crown
    width (NaN where unknown), and the sources they came from."""
    ids: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    xy: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    species: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=object))
    height: np.ndarray = field(default_factory=lambda: np.zeros(0))
    crown: np.ndarray = field(default_factory=lambda: np.zeros(0))
    sources: set = field(default_factory=set)

    def __len__(self) -> int:
        return len(self.ids)

    def attributions(self) -> list[Attribution]:
        return [ATTRIBUTIONS[s] for s in sorted(self.sources) if s in ATTRIBUTIONS]

    @classmethod
    def of(cls, rows: list, sources: set) -> "StreetTrees":
        """From (id, x, y, species, height, crown) rows, each id once."""
        seen, keep = set(), []
        for r in rows:
            if r[0] not in seen:
                seen.add(r[0])
                keep.append(r)
        if not keep:
            return cls(sources=set())
        ids, x, y, sp, h, cr = zip(*keep)
        num = lambda v: np.array([np.nan if a is None else float(a) for a in v])  # noqa: E731
        return cls(np.array(ids, dtype=np.int64), np.column_stack([x, y]).astype(float),
                   np.array([s if s else None for s in sp], dtype=object), num(h), num(cr), set(sources))

    def merged(self, other: "StreetTrees") -> "StreetTrees":
        rows = self.rows() + other.rows()
        return StreetTrees.of(rows, self.sources | other.sources)

    def rows(self) -> list:
        return [(int(i), float(p[0]), float(p[1]), s, None if np.isnan(h) else float(h),
                 None if np.isnan(c) else float(c))
                for i, p, s, h, c in zip(self.ids, self.xy, self.species, self.height, self.crown)]


def areas_for(bbox: tuple[float, float, float, float], epsg: int = EPSG) -> list[str]:
    """The sources whose area a box (in `epsg`) reaches into."""
    x0, y0, x1, y1 = bbox
    return [k for k, (e, (a, b, c, d)) in AREAS.items() if e == epsg and x0 <= c and x1 >= a and y0 <= d and y1 >= b]


# -- reading the mirror ------------------------------------------------------------------------------------------------

def read(path: str | Path, bbox: tuple[float, float, float, float],
         sources: list[str] | None = None) -> StreetTrees | None:
    """The mirror's street trees in `bbox` (in their sources' CRS), from `sources` only where given, or None where the
    mirror has no trees (written before they were added). The file is opened read-only and immutable."""
    uri = f"file:{Path(path).as_posix()}?mode=ro&immutable=1"
    con = sqlite3.connect(uri, uri=True)
    try:
        version = con.execute("SELECT value FROM meta WHERE key = 'trees_format_version'").fetchone()
        if version is None:
            return None
        if int(version[0]) != TREES_FORMAT_VERSION:
            raise ValueError(f"street trees in {path}: format {version[0]} isn't {TREES_FORMAT_VERSION}; mirror again")
        only = "" if sources is None else f" AND t.source IN ({','.join('?' * len(sources))})"
        rows = con.execute(
            "SELECT t.id, t.x, t.y, t.species, t.height_m, t.crown_m, t.source FROM trees_rtree r "
            "JOIN trees t ON t.id = r.id WHERE r.maxx >= ? AND r.minx <= ? AND r.maxy >= ? AND r.miny <= ?" + only,
            (bbox[0], bbox[2], bbox[1], bbox[3], *(sources or ()))).fetchall()
    finally:
        con.close()
    return StreetTrees.of([r[:6] for r in rows], {r[6] for r in rows})


# -- writing (the mirror job) ------------------------------------------------------------------------------------------

def write_tables(con: sqlite3.Connection, trees: dict[str, list], meta: dict[str, dict]) -> None:
    """Add the trees' tables to a mirror being written (`kerb_lines.write_mirror`): `trees` is each source's list of
    (asset, x, y, species, height, crown), `meta` its url, licence and dates."""
    con.executescript("""
        CREATE TABLE trees (id INTEGER PRIMARY KEY, source TEXT, asset TEXT, x REAL, y REAL, species TEXT,
                            height_m REAL, crown_m REAL);
        CREATE VIRTUAL TABLE trees_rtree USING rtree(id, minx, maxx, miny, maxy);
    """)
    con.execute("INSERT INTO meta VALUES ('trees_format_version', ?)", (str(TREES_FORMAT_VERSION),))
    k = 0
    for name, rows in trees.items():
        m = meta.get(name, {})
        con.execute("INSERT INTO sources VALUES (?, ?, ?, ?, ?, ?)",
                    (name, m.get("url"), m.get("licence"), m.get("fetched"), m.get("modified"), len(rows)))
        for asset, x, y, sp, h, cr in rows:
            k += 1
            con.execute("INSERT INTO trees VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (k, name, None if asset is None else str(asset), float(x), float(y), sp or None, h, cr))
            con.execute("INSERT INTO trees_rtree VALUES (?, ?, ?, ?, ?)", (k, x, x, y, y))


# -- fetching (the mirror job, and development) ------------------------------------------------------------------------

def _first(names: tuple, present: set) -> str | None:
    return next((n for n in names if n in present), None)


def hobart_trees(bbox: tuple[float, float, float, float] | None = None, user_agent: str = "mapcreator mirror"):
    """Hobart's road trees, all of them or those in `bbox` (MGA55): (rows, modified), each row (asset, x, y, species,
    height, crown), and the latest edit among them (ISO date) or None. Its FeatureServer's query, paged by PAGE, as
    Esri JSON in EPSG:28355."""
    from mapcreator.providers.councils.kerb_lines import _get

    info = _get(HOBART_TREES_LAYER, {"f": "json"}, user_agent=user_agent).json()
    present = {f["name"] for f in info.get("fields") or []}
    sp_f, h_f, cr_f = _first(SPECIES_FIELDS, present), _first(HEIGHT_FIELDS, present), _first(CROWN_FIELDS, present)
    fields = ["Asset_ID", "last_edited_date"] + [f for f in (sp_f, h_f, cr_f) if f]
    out, offset, latest = [], 0, None
    while True:
        params = {"where": f"Type_Description = '{ROAD_TREE}'", "outFields": ",".join(fields),
                  "returnGeometry": "true", "outSR": EPSG, "f": "json", "resultOffset": offset,
                  "resultRecordCount": PAGE, "orderByFields": "OBJECTID"}
        if bbox is not None:
            params |= {"geometry": json.dumps({"xmin": bbox[0], "ymin": bbox[1], "xmax": bbox[2], "ymax": bbox[3],
                                               "spatialReference": {"wkid": EPSG}}),
                       "geometryType": "esriGeometryEnvelope", "inSR": EPSG, "spatialRel": "esriSpatialRelIntersects"}
        page = _get(f"{HOBART_TREES_LAYER}/query", params, user_agent=user_agent).json()
        if "error" in page or "features" not in page:
            raise RuntimeError(f"Hobart's street trees query failed: {str(page.get('error'))[:200]}")
        for f in page["features"]:
            a, g = f.get("attributes") or {}, f.get("geometry") or {}
            if g.get("x") is None or g.get("y") is None:
                continue
            edited = a.get("last_edited_date")
            if edited is not None:
                latest = edited if latest is None else max(latest, edited)
            out.append((a.get("Asset_ID"), float(g["x"]), float(g["y"]), _text(a.get(sp_f)) if sp_f else None,
                        _number(a.get(h_f)) if h_f else None, _number(a.get(cr_f)) if cr_f else None))
        if not page.get("exceededTransferLimit") or not page["features"]:
            break
        offset += len(page["features"])
    modified = (dt.datetime.fromtimestamp(latest / 1000, dt.timezone.utc).date().isoformat()
                if latest is not None else None)
    return out, modified


def melbourne_rows_from_geojson(collection: dict) -> list[tuple]:
    """The Melbourne portal's GeoJSON export as rows (asset, x, y, species, height, crown) in MGA55: its street trees
    only, each with its `scientific_name`, else its `genus`; no height or crown (the layer has none)."""
    from pyproj import Transformer

    to = Transformer.from_crs(LONLAT_CRS, 28355, always_xy=True)
    keep = []
    for f in collection.get("features") or []:
        p, g = f.get("properties") or {}, f.get("geometry") or {}
        if (p.get("located_in") or "").strip() != MELBOURNE_STREET or g.get("type") != "Point":
            continue
        c = g.get("coordinates") or ()
        if len(c) < 2 or c[0] is None or c[1] is None:
            continue
        keep.append((p.get("com_id"), float(c[0]), float(c[1]),
                     _text(p.get("scientific_name")) or _text(p.get("genus"))))
    if not keep:
        return []
    x, y = to.transform([k[1] for k in keep], [k[2] for k in keep])
    return [(None if a is None else str(a), float(xx), float(yy), sp, None, None)
            for (a, _, _, sp), xx, yy in zip(keep, x, y)]


def _melbourne_where(bbox: tuple[float, float, float, float] | None) -> str:
    where = f"located_in = '{MELBOURNE_STREET}'"
    if bbox is None:
        return where
    from pyproj import Transformer

    back = Transformer.from_crs(28355, LONLAT_CRS, always_xy=True)
    lon, lat = back.transform([bbox[0], bbox[2], bbox[0], bbox[2]], [bbox[1], bbox[1], bbox[3], bbox[3]])
    return f"{where} AND in_bbox(geolocation, {min(lat):.6f}, {min(lon):.6f}, {max(lat):.6f}, {max(lon):.6f})"


def melbourne_trees(bbox: tuple[float, float, float, float] | None = None, user_agent: str = "mapcreator mirror"):
    """The City of Melbourne's street trees, all of them or those in `bbox` (MGA55): (rows, modified), each row
    (asset, x, y, species, height, crown), and the dataset's last change (ISO date) or None. The portal's GeoJSON
    export in one request (about 34,000 points)."""
    from mapcreator.providers.councils.kerb_lines import _get

    info = _get(MELBOURNE_PORTAL, user_agent=user_agent).json()
    modified = (((info.get("metas") or {}).get("default") or {}).get("modified") or "")[:10] or None
    got = _get(MELBOURNE_EXPORT, {"select": ",".join(MELBOURNE_FIELDS), "where": _melbourne_where(bbox)},
               timeout=600.0, user_agent=user_agent).json()
    return melbourne_rows_from_geojson(got), modified


def sydney_trees(bbox: tuple[float, float, float, float] | None = None, user_agent: str = "mapcreator mirror"):
    """The City of Sydney's street trees, all of them or those in `bbox` (MGA56, GDA94): (rows, modified), each row
    (asset, x, y, species, height, crown), and the layer's last edit (ISO date) or None. Its FeatureServer's query, paged
    by SYDNEY_PAGE, as Esri JSON in the layer's own CRS."""
    from mapcreator.providers.councils.kerb_lines import _get

    info = _get(SYDNEY_LAYER, {"f": "json"}, user_agent=user_agent).json()
    stamp = (info.get("editingInfo") or {}).get("dataLastEditDate")
    feats, more = [], True
    while more:
        params = {"where": f"TreeType = '{SYDNEY_STREET}'", "returnGeometry": "true", "outSR": SYDNEY_EPSG, "f": "json",
                  "outFields": "asset_id,TreeType,SpeciesName,CommonName,TreeHeight,TreeCanopyNS",
                  "resultOffset": len(feats), "resultRecordCount": SYDNEY_PAGE, "orderByFields": "OBJECTID"}
        if bbox is not None:
            params |= {"geometry": ",".join(str(v) for v in bbox), "geometryType": "esriGeometryEnvelope",
                       "inSR": 28356, "spatialRel": "esriSpatialRelIntersects"}
        page = _get(f"{SYDNEY_LAYER}/query", params, user_agent=user_agent).json()
        if "error" in page or "features" not in page:
            raise RuntimeError(f"Sydney's street trees query failed: {str(page.get('error'))[:200]}")
        feats += page["features"]
        more = bool(page.get("exceededTransferLimit") and page["features"])
    modified = dt.datetime.fromtimestamp(stamp / 1000, dt.timezone.utc).date().isoformat() if stamp else None
    return sydney_rows(feats), modified


def sydney_rows(features: list[dict]) -> list[tuple]:
    """The layer's features (Esri JSON in SYDNEY_EPSG) as rows (asset, x, y, species, height, crown) in EPSG:28356: its
    street trees only, each with its `SpeciesName`, else its `CommonName`."""
    from pyproj import Transformer

    keep = [(f.get("attributes") or {}, f["geometry"]) for f in features
            if (f.get("attributes") or {}).get("TreeType") == SYDNEY_STREET
            and (f.get("geometry") or {}).get("x") is not None and f["geometry"].get("y") is not None]
    if not keep:
        return []
    x, y = Transformer.from_crs(SYDNEY_EPSG, 28356, always_xy=True).transform(
        [float(g["x"]) for _, g in keep], [float(g["y"]) for _, g in keep])

    def height(a):
        h = _number(a.get("TreeHeight"))
        return h if h is not None and h <= SYDNEY_TALLEST_M else None

    return [(_text(a.get("asset_id")), float(xx), float(yy), _text(a.get("SpeciesName")) or _text(a.get("CommonName")),
             height(a), _number(a.get("TreeCanopyNS"))) for (a, _), xx, yy in zip(keep, x, y)]


def _text(v) -> str | None:
    v = str(v).strip() if v is not None else ""
    return v or None


def _number(v) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) and x > 0 else None


def live(bbox: tuple[float, float, float, float], cache_dir: Path, user_agent: str,
         epsg: int = EPSG) -> StreetTrees:
    """Development only (`MAPCREATOR_KERB_LINES=live`): the street trees of every source whose area the box (in
    `epsg`) reaches, straight from the councils' servers, cached per source and box. A worker reads the mirror."""
    from mapcreator.providers.councils.kerb_lines import AREAS as KERB_AREAS
    from mapcreator.providers.councils.kerb_lines import HOBART, areas_for as kerb_areas_for

    fetch = {HOBART_TREES: hobart_trees, MELBOURNE_TREES: melbourne_trees, SYDNEY_TREES: sydney_trees}
    folder = Path(cache_dir) / "kerb_lines"
    out, sources = [], set()
    for name in areas_for(bbox, epsg):
        if name == HOBART_TREES and (HOBART not in kerb_areas_for(bbox) or not KERB_AREAS):
            continue
        folder.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha256(json.dumps([round(v) for v in bbox]).encode()).hexdigest()[:16]
        f = folder / f"{name.split('_')[0]}_trees_{key}.json"
        if f.exists():
            rows = json.loads(f.read_text())
        else:
            rows, _ = fetch[name](bbox, user_agent)
            f.write_text(json.dumps(rows))
        # Ids for the box only: a hash of the point, so the same tree from two boxes is one tree.
        got = [(int(hashlib.sha256(f"{x:.2f},{y:.2f}".encode()).hexdigest()[:12], 16), x, y, sp, h, cr)
               for _, x, y, sp, h, cr in rows]
        out += got
        if got:
            sources.add(name)
    return StreetTrees.of(out, sources)
