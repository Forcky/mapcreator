"""Councils' footpaths as areas (`core.kerbs.plan`'s `footways`), read from the kerb lines' mirror: the City of Hobart's.

**City of Hobart Base Road Assets** (ArcGIS Online, "Creative Commons Attribution
4.0 International License", credited "© City of Hobart", read 27 Dec 2026): layer 3, "Footpath Surface", of
`services1.arcgis.com/NHqdsnvwfSTg42I8/arcgis/rest/services/Base_Road_Assets/FeatureServer`, 4,122 polygons in
EPSG:28355, the ones in use having `Status` "Existing". `TypeDescription` says what each is made of (`SURFACES`). Beside
the council's kerb lines on four streets, an area's near edge is a median 0.0 m behind the kerb's face.

**Where it comes from.** Not fetched by a build: the kerb lines' mirror job (`scripts/mirror_kerb_lines.py`) writes the
areas into the same SQLite file (`kerb_lines` in the settings), in tables of their own (`footpaths` and
`footpaths_rtree`, FORMAT_VERSION in `meta` as `footpaths_format_version`). A mirror written before them reads as none,
and footpaths then follow the land parcels and the rules.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import shapely

from mapcreator.core.kerbs import Footways
from mapcreator.providers.base import Attribution
from mapcreator.providers.councils import kerb_lines as kl

FORMAT_VERSION = 1
HOBART_FOOTPATHS = "hobart_footpaths"
ATTRIBUTIONS = {
    HOBART_FOOTPATHS: Attribution(
        dataset='"Base Road Assets" (Footpath Surface) from the City of Hobart',
        holder="© City of Hobart",
        licence="CC BY 4.0",
        licence_url="https://creativecommons.org/licenses/by/4.0/",
    ),
}
HOBART_LAYER = "https://services1.arcgis.com/NHqdsnvwfSTg42I8/arcgis/rest/services/Base_Road_Assets/FeatureServer/3"
PAGE = 1000
EPSG = 28355
AREA = (514900.0, 5246400.0, 532200.0, 5256400.0)  # the layer's extent (27 Dec 2026) and 200 m more
SIMPLIFY_M = 0.05
# What a type begins with -> concrete or pavers (True), asphalt (False); any other (gravel, earth) isn't said (None).
SURFACES = (("concrete", True), ("stone paving", True), ("brick", True), ("paved", True), ("terrazzo", True),
            ("decorative", True), ("hotmix", False), ("chip seal", False))


def in_area(bbox: tuple[float, float, float, float]) -> bool:
    """Whether a box (MGA55) reaches into the council's."""
    x0, y0, x1, y1 = bbox
    a, b, c, d = AREA
    return x0 <= c and x1 >= a and y0 <= d and y1 >= b


def surface(description) -> bool | None:
    name = " ".join(str(description or "").lower().split())
    return next((s for words, s in SURFACES if name.startswith(words)), None)


def rows(features) -> list[tuple]:
    """(polygon, concrete) of each footpath in use, (attributes, Esri JSON polygon) each."""
    out = []
    for a, g in features:
        if str(a.get("Status") or "").strip().lower() != "existing":
            continue
        area = kl.polygon(g)
        if area is not None:
            out.append((area, surface(a.get("TypeDescription"))))
    return out


def hobart_footpaths(bbox: tuple[float, float, float, float] | None = None, user_agent: str = "mapcreator mirror"
                     ) -> list[tuple]:
    """Hobart's footpaths in use, all of them or those meeting `bbox` (MGA55)."""
    return rows(kl.layer_rows(HOBART_LAYER, "TypeDescription,Status", "1=1", EPSG, PAGE, bbox, user_agent,
                              "Hobart's Footpath Surface"))


def read(path: str | Path, bbox: tuple[float, float, float, float]) -> Footways | None:
    """The mirror's footpaths whose boxes meet `bbox` (MGA55), or None where it has none (written before they were
    added). The file is opened read-only and immutable."""
    con = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro&immutable=1", uri=True)
    try:
        version = con.execute("SELECT value FROM meta WHERE key = 'footpaths_format_version'").fetchone()
        if version is None:
            return None
        if int(version[0]) != FORMAT_VERSION:
            raise ValueError(f"footpaths in {path}: format {version[0]} isn't {FORMAT_VERSION}; mirror again")
        got = con.execute(
            "SELECT f.source, f.concrete, f.wkb FROM footpaths_rtree r JOIN footpaths f ON f.id = r.id "
            "WHERE r.maxx >= ? AND r.minx <= ? AND r.maxy >= ? AND r.miny <= ? ORDER BY f.id",
            (bbox[0], bbox[2], bbox[1], bbox[3])).fetchall()
    finally:
        con.close()
    return Footways([(shapely.from_wkb(wkb), None if c is None else bool(c)) for _, c, wkb in got],
                    {source for source, _, _ in got})


def write_tables(con: sqlite3.Connection, footpaths: dict[str, list], meta: dict[str, dict]) -> None:
    """Add the footpaths' tables to a mirror being written (`kerb_lines.write_mirror`): `footpaths` is each source's list
    of (polygon, concrete), `meta` its url, licence and dates."""
    con.executescript("""
        CREATE TABLE footpaths (id INTEGER PRIMARY KEY, source TEXT, concrete INTEGER, wkb BLOB);
        CREATE VIRTUAL TABLE footpaths_rtree USING rtree(id, minx, maxx, miny, maxy);
    """)
    con.execute("INSERT INTO meta VALUES ('footpaths_format_version', ?)", (str(FORMAT_VERSION),))
    k = 0
    for name, areas in footpaths.items():
        m = meta.get(name, {})
        con.execute("INSERT INTO sources VALUES (?, ?, ?, ?, ?, ?)",
                    (name, m.get("url"), m.get("licence"), m.get("fetched"), m.get("modified"), len(areas)))
        for area, concrete in areas:
            k += 1
            x0, y0, x1, y1 = area.bounds
            con.execute("INSERT INTO footpaths VALUES (?, ?, ?, ?)",
                        (k, name, None if concrete is None else int(concrete), shapely.to_wkb(area.simplify(SIMPLIFY_M))))
            con.execute("INSERT INTO footpaths_rtree VALUES (?, ?, ?, ?, ?)", (k, x0, x1, y0, y1))


def live(bbox: tuple[float, float, float, float], cache_dir: Path, user_agent: str) -> Footways:
    """Development only (`MAPCREATOR_KERB_LINES=live`): the footpaths in a box from the council's host, cached. A worker
    reads the mirror."""
    folder = Path(cache_dir) / "kerb_lines"
    folder.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps([round(v) for v in bbox]).encode()).hexdigest()[:16]
    f = folder / f"{HOBART_FOOTPATHS}_{key}.json"
    if f.exists():
        got = [(shapely.from_wkb(bytes.fromhex(wkb)), c) for c, wkb in json.loads(f.read_text())]
    else:
        got = hobart_footpaths(bbox, user_agent)
        f.write_text(json.dumps([(c, shapely.to_wkb(area, hex=True)) for area, c in got]))
    return Footways(got, {HOBART_FOOTPATHS} if got else set())
