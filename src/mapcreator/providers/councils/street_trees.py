"""The City of Hobart's street trees (the kerbs and footpaths research's phase 2, Q12), read from the kerb lines' mirror.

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

The mirror's tables (TREES_FORMAT_VERSION, in `meta` as `trees_format_version`): `trees` (id, source, asset: the
council's Asset_ID, x and y in EPSG:28355, species, height_m and crown_m, NULL where the layer has none) and an R*Tree
`trees_rtree` on their points; a row in `sources` (`hobart_trees`) with the layer's url, licence and dates.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from mapcreator.providers.base import Attribution

TREES_FORMAT_VERSION = 1
EPSG = 28355
HOBART_TREES = "hobart_trees"
ATTRIBUTIONS = {
    HOBART_TREES: Attribution(
        dataset='"TreesWithAssetID" (road trees) from the City of Hobart',
        holder="© City of Hobart",
        licence="CC BY 4.0",
        licence_url="https://creativecommons.org/licenses/by/4.0/",
    ),
}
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


# -- reading the mirror ------------------------------------------------------------------------------------------------

def read(path: str | Path, bbox: tuple[float, float, float, float]) -> StreetTrees | None:
    """The mirror's street trees in `bbox` (MGA55), or None where the mirror has no trees (written before they were
    added). The file is opened read-only and immutable."""
    uri = f"file:{Path(path).as_posix()}?mode=ro&immutable=1"
    con = sqlite3.connect(uri, uri=True)
    try:
        version = con.execute("SELECT value FROM meta WHERE key = 'trees_format_version'").fetchone()
        if version is None:
            return None
        if int(version[0]) != TREES_FORMAT_VERSION:
            raise ValueError(f"street trees in {path}: format {version[0]} isn't {TREES_FORMAT_VERSION}; mirror again")
        rows = con.execute(
            "SELECT t.id, t.x, t.y, t.species, t.height_m, t.crown_m, t.source FROM trees_rtree r "
            "JOIN trees t ON t.id = r.id WHERE r.maxx >= ? AND r.minx <= ? AND r.maxy >= ? AND r.miny <= ?",
            (bbox[0], bbox[2], bbox[1], bbox[3])).fetchall()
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


def _text(v) -> str | None:
    v = str(v).strip() if v is not None else ""
    return v or None


def _number(v) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) and x > 0 else None


def live(bbox: tuple[float, float, float, float], cache_dir: Path, user_agent: str) -> StreetTrees:
    """Development only (`MAPCREATOR_KERB_LINES=live`): Hobart's road trees in a box straight from ArcGIS Online, cached
    per box. A worker reads the mirror."""
    from mapcreator.providers.councils.kerb_lines import AREAS, HOBART, areas_for

    if HOBART not in areas_for(bbox) or not AREAS:
        return StreetTrees()
    folder = Path(cache_dir) / "kerb_lines"
    folder.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps([round(v) for v in bbox]).encode()).hexdigest()[:16]
    f = folder / f"hobart_trees_{key}.json"
    if f.exists():
        rows = json.loads(f.read_text())
    else:
        rows, _ = hobart_trees(bbox, user_agent)
        f.write_text(json.dumps(rows))
    # Ids for the box only: a hash of the point, so the same tree from two boxes is one tree.
    out = [(int(hashlib.sha256(f"{x:.2f},{y:.2f}".encode()).hexdigest()[:12], 16), x, y, sp, h, cr)
           for _, x, y, sp, h, cr in rows]
    return StreetTrees.of(out, {HOBART_TREES} if out else set())
