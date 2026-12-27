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

**The City of Gold Coast's trees.** "Urban Forest" (ArcGIS Online, "Creative Commons Attribution 3.0 License", the
layer's own item record, credited "City of Gold Coast", read 26 Dec 2026): layer 0 of
`services.arcgis.com/3vStCH7NDoBOZ5zn/arcgis/rest/services/Urban_Forest/FeatureServer`, 499,793 points in WGS84, last
edited 18 Aug 2021, so a tree planted, felled or grown since isn't as it stands now. `LOCATION` names a park tree (PARK,
PA) or a street tree (STREET, ST), but three quarters have no label, house numbers or a suburb there, and those beside a
kerb are street trees as much as the labelled ones (26 Dec 2026, Surfers Paradise and Robina: half of the unlabelled
within 4.5 m of a kerb in one, a tenth in the other). So every tree but the park ones is mirrored, and
`core.street_trees` places only those standing in the road reserve beside the council's own kerb lines. `GENUS` and
`SPECIES` name a third of them (the rest are drawn as evergreen broadleaves, GOLD_COAST_UNNAMED, as most named ones
are, not as `species.STREET`, which is mostly planes and elms), `TREE_HEIGHT` and `CANOPY_SPREAD_NORTH_TO_SOUTH` size a fifth (0 is a blank). Most were
placed from air photos to 2 m.

**Adelaide's, Burnside's and Prospect's trees** (Data.SA, CC BY 4.0), in EPSG:28354: `providers.councils.south_australia`.
Adelaide's stand beside its own kerb lines; the other two councils publish none, so theirs apply as Melbourne's do.

**The City of Perth's trees.** "Trees in the City" (ArcGIS Online, CC BY 4.0, credited "City of Perth - Data Custodian
PKS", read 26 Dec 2026): layer 0 of `services7.arcgis.com/v8XBa2naYNQGOjlG/arcgis/rest/services/PKS_AST_TREESMASTER_PV`,
17,116 points, asked for in EPSG:28350, nearly all with a `BOTANICAL_NAME`. Nothing says which are in parks, so all are
mirrored, and `core.street_trees` places those in the road reserve beside the city's own kerb lines (half of the
trees are within 5 m of one). `TREE_HEIGHT` is empty for most and the height at planting for nearly all the rest
(2 m, 1.5 m), so one under PERTH_GROWN_M isn't taken. Its palms (about 5%) are drawn as STREET, as Sydney's are.

**Geelong's, Latrobe City's and Wodonga's trees**, in MGA zone 55: `providers.councils.victoria_trees`. None of the three
councils publishes kerbs under an open licence, so their trees apply as Melbourne's do.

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
`sydney_trees`, `gold_coast_trees`, `perth_trees`, `geelong_trees`, `latrobe_trees`, `wodonga_trees`) with its url,
licence and dates. A mirror written before a source was added reads as none there.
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
from mapcreator.providers.councils import south_australia as sa
from mapcreator.providers.councils import victoria_trees as vt

TREES_FORMAT_VERSION = 1
EPSG = 28355
HOBART_TREES = "hobart_trees"
MELBOURNE_TREES = "melbourne_trees"
SYDNEY_TREES = "sydney_trees"
GOLD_COAST_TREES = "gold_coast_trees"
ADELAIDE_TREES = "adelaide_trees"
BURNSIDE_TREES = "burnside_trees"
PROSPECT_TREES = "prospect_trees"
PERTH_TREES = "perth_trees"
GEELONG_TREES = "geelong_trees"
LATROBE_TREES = "latrobe_trees"
WODONGA_TREES = "wodonga_trees"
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
    GOLD_COAST_TREES: Attribution(
        dataset='"Urban Forest" (street trees) from the City of Gold Coast',
        holder="City of Gold Coast",
        licence="CC BY 3.0",
        licence_url="https://creativecommons.org/licenses/by/3.0/",
    ),
    ADELAIDE_TREES: Attribution(
        dataset='"Street Trees" from the City of Adelaide',
        holder="© City of Adelaide",
        licence="CC BY 4.0",
        licence_url="https://creativecommons.org/licenses/by/4.0/",
    ),
    BURNSIDE_TREES: Attribution(
        dataset='"Burnside Street Trees"',
        holder="© City of Burnside",
        licence="CC BY 4.0",
        licence_url="https://creativecommons.org/licenses/by/4.0/",
    ),
    PROSPECT_TREES: Attribution(
        dataset='"City of Prospect Street Tree Species"',
        holder="© City of Prospect",
        licence="CC BY 4.0",
        licence_url="https://creativecommons.org/licenses/by/4.0/",
    ),
    PERTH_TREES: Attribution(
        dataset='"Trees in the City" (street trees) from the City of Perth',
        holder="City of Perth - Data Custodian PKS",
        licence="CC BY 4.0",
        licence_url="https://creativecommons.org/licenses/by/4.0/",
    ),
    GEELONG_TREES: Attribution(
        dataset='"Trees" (street trees) from the City of Greater Geelong',
        holder="© City of Greater Geelong",
        licence="CC BY 3.0",
        licence_url="https://creativecommons.org/licenses/by/3.0/",
    ),
    LATROBE_TREES: Attribution(
        dataset='"Tree Inventory" (trees outside parks) from Latrobe City Council',
        holder="© Latrobe City Council",
        licence="CC BY 4.0",
        licence_url="https://creativecommons.org/licenses/by/4.0/",
    ),
    WODONGA_TREES: Attribution(
        dataset='"Street and reserve trees" from the City of Wodonga',
        holder="© City of Wodonga",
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
# Each source's extent, (EPSG, box) in that CRS: Hobart's, the Gold Coast's and Perth's are their kerb lines' areas
# (`kerb_lines.AREAS`: a tree is placed only beside those), Melbourne's the portal's bbox (14 Dec 2026), Sydney's its
# street trees' (22 Dec 2026), and the ACT's and the Victorian and Adelaide councils' their trees' (26 and 27 Dec 2026),
# each and 200 m more.
AREAS = {
    HOBART_TREES: (28355, (517800.0, 5245600.0, 529700.0, 5256500.0)),
    MELBOURNE_TREES: (28355, (314800.0, 5808400.0, 323500.0, 5817400.0)),
    SYDNEY_TREES: (28356, (331000.0, 6244600.0, 336800.0, 6252900.0)),
    GOLD_COAST_TREES: (28356, (517400.0, 6877000.0, 554300.0, 6935900.0)),
    ADELAIDE_TREES: (sa.EPSG, (278600.0, 6130500.0, 283100.0, 6135800.0)),  # its kerbs'
    BURNSIDE_TREES: (sa.EPSG, (282100.0, 6127700.0, 289900.0, 6134400.0)),
    PROSPECT_TREES: (sa.EPSG, (278900.0, 6135300.0, 282700.0, 6139100.0)),
    PERTH_TREES: (28350, (387400.0, 6459800.0, 395100.0, 6465800.0)),
    GEELONG_TREES: (vt.EPSG, (258400.0, 5757700.0, 300400.0, 5800800.0)),
    LATROBE_TREES: (vt.EPSG, (432800.0, 5739500.0, 473600.0, 5791900.0)),
    WODONGA_TREES: (vt.EPSG, (471500.0, 5987600.0, 503500.0, 6012900.0)),
    ACT_TREES: (28355, (679200.0, 6062200.0, 705700.0, 6109700.0)),
}
# How far behind the kerb a source's street trees stand on a grass verge (`core.street_trees`): the ACT's verges are 6 m
# wide in the middle case, kerb to property boundary (measured at 20,000 of its trees, 26 Dec 2026). The Victorian
# councils' nature strips are the same shape, the middle case measured from Vicmap's parcels on their test streets (27 Dec
# 2026): 3.8 m on seven of Geelong's, 4.0 m on four of Latrobe's, 5.5 m on two of Wodonga's. With them, 610 of the 633
# trees beside those streets' kerbs are placed, against 470 of 570.
VERGES_M = {ACT_TREES: 6.0, GEELONG_TREES: 4.0, LATROBE_TREES: 4.0, WODONGA_TREES: 5.5}
# Sources whose trees stand beside the council's own kerb lines (`kerb_lines` source); the others' kerbs are the rule's.
OWN_KERBS = {HOBART_TREES: "hobart", GOLD_COAST_TREES: "gold_coast", PERTH_TREES: "perth",
             ADELAIDE_TREES: "adelaide", ACT_TREES: "act"}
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
GOLD_COAST_LAYER = "https://services.arcgis.com/3vStCH7NDoBOZ5zn/arcgis/rest/services/Urban_Forest/FeatureServer/0"
GOLD_COAST_PARK = ("PARK", "PA")
GOLD_COAST_UNNAMED = "evergreen, unnamed"
GOLD_COAST_NAMELESS = ("unknown", "not_tree", "_", "<null>")  # what GENUS says where it doesn't know
GOLD_COAST_TALLEST_M = 45.0  # one listed taller is a slip (26 Dec 2026: 40 m, and crowns 170 and 1,212 m wide)
GOLD_COAST_WIDEST_M = 35.0
PERTH_LAYER = "https://services7.arcgis.com/v8XBa2naYNQGOjlG/arcgis/rest/services/PKS_AST_TREESMASTER_PV/FeatureServer/0"
PERTH_GROWN_M = 5.0  # a height listed lower is mostly the one it was planted at
PERTH_NOT_TREES = ("xanthorrhoea", "dracaena", "plumbago", "bambusa", "dendrocalamus", "euphorbia", "jacksonia")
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


def gold_coast_trees(bbox: tuple[float, float, float, float] | None = None, user_agent: str = "mapcreator mirror"):
    """The City of Gold Coast's trees but the park ones, all of them or those in `bbox` (MGA56): (rows, modified), each
    row (asset, x, y, species, height, crown), and the layer's last edit (ISO date) or None. Its FeatureServer's query,
    PAGE at a time by the layer's object id (`OBJECTID_1`; its `OBJECTID` is a plain field), as Esri JSON in EPSG:28356:
    a page by offset takes the server longer the further it is into the half a million."""
    from mapcreator.providers.councils.kerb_lines import _get

    info = _get(GOLD_COAST_LAYER, {"f": "json"}, user_agent=user_agent).json()
    stamp = (info.get("editingInfo") or {}).get("dataLastEditDate")
    parks = ",".join(f"'{p}'" for p in GOLD_COAST_PARK)
    feats, last, more = [], 0, True
    while more:
        params = {"where": f"(LOCATION IS NULL OR LOCATION NOT IN ({parks})) AND OBJECTID_1 > {last}", "returnGeometry": "true",
                  "outSR": AREAS[GOLD_COAST_TREES][0], "f": "json",
                  "outFields": "OBJECTID_1,GENUS,SPECIES,COMMON_NAME,TREE_HEIGHT,CANOPY_SPREAD_NORTH_TO_SOUTH,LOCATION",
                  "resultRecordCount": PAGE, "orderByFields": "OBJECTID_1"}
        if bbox is not None:
            params |= {"geometry": ",".join(str(v) for v in bbox), "geometryType": "esriGeometryEnvelope",
                       "inSR": AREAS[GOLD_COAST_TREES][0], "spatialRel": "esriSpatialRelIntersects"}
        page = _get(f"{GOLD_COAST_LAYER}/query", params, user_agent=user_agent).json()
        if "error" in page or "features" not in page:
            raise RuntimeError(f"The Gold Coast's street trees query failed: {str(page.get('error'))[:200]}")
        feats += page["features"]
        last = page["features"][-1]["attributes"]["OBJECTID_1"] if page["features"] else last
        more = bool(page.get("exceededTransferLimit") and page["features"])
    modified = dt.datetime.fromtimestamp(stamp / 1000, dt.timezone.utc).date().isoformat() if stamp else None
    return gold_coast_rows(feats), modified


def gold_coast_rows(features: list[dict]) -> list[tuple]:
    """The layer's features (Esri JSON in EPSG:28356) as rows (asset, x, y, species, height, crown): all but the park
    trees, each with its genus and species, else its common name, else GOLD_COAST_UNNAMED, and its size where it's a likely one."""
    out = []
    for f in features:
        a, g = f.get("attributes") or {}, f.get("geometry") or {}
        genus = _text(a.get("GENUS"))
        if (_text(a.get("LOCATION")) or "").upper() in GOLD_COAST_PARK or (genus or "").lower() == "not_tree":
            continue
        if g.get("x") in (None, "NaN") or g.get("y") in (None, "NaN"):
            continue
        genus = None if (genus or "").lower() in GOLD_COAST_NAMELESS else genus
        name = " ".join(w for w in (genus, _text(a.get("SPECIES"))) if w) if genus else _text(a.get("COMMON_NAME"))
        name = None if (name or "").lower() in GOLD_COAST_NAMELESS else name
        h, w = _number(a.get("TREE_HEIGHT")), _number(a.get("CANOPY_SPREAD_NORTH_TO_SOUTH"))
        out.append((_text(a.get("OBJECTID_1")), float(g["x"]), float(g["y"]), name or GOLD_COAST_UNNAMED,
                    h if h is not None and h <= GOLD_COAST_TALLEST_M else None,
                    w if w is not None and w <= GOLD_COAST_WIDEST_M else None))
    return out


def perth_trees(bbox: tuple[float, float, float, float] | None = None, user_agent: str = "mapcreator mirror"):
    """The City of Perth's trees, all of them or those in `bbox` (MGA50): (rows, None), each row (asset, x, y, species,
    height, crown). The layer doesn't say when it was last edited in full."""
    from mapcreator.providers.councils.kerb_lines import layer_rows

    return perth_rows(layer_rows(PERTH_LAYER, "TREE_ID,BOTANICAL_NAME,COMMON_NAME,TREE_HEIGHT", "1=1",
                                 AREAS[PERTH_TREES][0], PAGE, bbox, user_agent, "Perth's trees")), None


def perth_rows(features) -> list[tuple]:
    """The layer's features, (attributes, Esri JSON point) each, as rows (asset, x, y, species, height, crown)."""
    out = []
    for a, g in features:
        if not isinstance(g.get("x"), (int, float)) or not isinstance(g.get("y"), (int, float)):
            continue
        name = _text(a.get("BOTANICAL_NAME")) or _text(a.get("COMMON_NAME"))
        if (name or "").lower().startswith(PERTH_NOT_TREES):
            continue
        h = _number(a.get("TREE_HEIGHT"))
        out.append((_text(a.get("TREE_ID")), float(g["x"]), float(g["y"]), name,
                    h if h is not None and h >= PERTH_GROWN_M else None, None))
    return out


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

    fetch = {HOBART_TREES: hobart_trees, MELBOURNE_TREES: melbourne_trees, SYDNEY_TREES: sydney_trees,
             GOLD_COAST_TREES: gold_coast_trees, GEELONG_TREES: vt.geelong_trees, LATROBE_TREES: vt.latrobe_trees,
             WODONGA_TREES: vt.wodonga_trees, PERTH_TREES: perth_trees, ADELAIDE_TREES: sa.adelaide_trees,
             BURNSIDE_TREES: sa.burnside_trees, PROSPECT_TREES: sa.prospect_trees}
    folder = Path(cache_dir) / "kerb_lines"
    out, sources = [], set()
    for name in areas_for(bbox, epsg):
        if name == HOBART_TREES and (HOBART not in kerb_areas_for(bbox) or not KERB_AREAS):
            continue
        folder.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha256(json.dumps([round(v) for v in bbox]).encode()).hexdigest()[:16]
        f = folder / f"{name}_{key}.json"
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
