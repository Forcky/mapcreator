"""Councils' retaining walls beside their roads (`core.retaining_walls`), read from the kerb lines' mirror: the City of
Gold Coast's.

**City of Gold Coast Retaining Wall** (ArcGIS Online, "Creative Commons Attribution 3.0 Unported License", the layer's own
item record, credited "City of Gold Coast", read 26 Dec 2026): layer 0 of
`services.arcgis.com/3vStCH7NDoBOZ5zn/arcgis/rest/services/Retaining_Wall/FeatureServer`, 3,713 lines in EPSG:28356, last
edited in January 2022, each with a use (`RETAINING_WALL_USE`: TERRESTRIAL 3,230, and the canals' and rivers' MARINE and
FRESHWATER, which aren't taken), a greatest height (`MAXIMUM_HEIGHT`, never blank, half of them 0.8 m or lower) and a
material (`RETAINING_WALL_MATERIAL`). Two fifths of their length stands within 6 m of a council road. Beside the roads
round Robina, where the ground rises behind one, the 5 m elevation model rises 1.4 m across it and the record says
1.25 m (medians).

**Where it comes from.** Not fetched by a build: the kerb lines' mirror job (`scripts/mirror_kerb_lines.py`) writes the
walls into the same SQLite file (`kerb_lines` in the settings), in tables of their own (`walls` and `walls_rtree`,
WALLS_FORMAT_VERSION in `meta` as `walls_format_version`). A mirror written before them reads as none.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import shapely

from mapcreator.core.retaining_walls import BLOCK, CONCRETE, ROCK, SLEEPER, Wall
from mapcreator.providers.base import Attribution

WALLS_FORMAT_VERSION = 1
GOLD_COAST_WALLS = "gold_coast_walls"
ATTRIBUTIONS = {
    GOLD_COAST_WALLS: Attribution(
        dataset='"Retaining Wall" from the City of Gold Coast',
        holder="City of Gold Coast",
        licence="CC BY 3.0",
        licence_url="https://creativecommons.org/licenses/by/3.0/",
    ),
}
GOLD_COAST_LAYER = "https://services.arcgis.com/3vStCH7NDoBOZ5zn/arcgis/rest/services/Retaining_Wall/FeatureServer/0"
PAGE = 1000  # the layer's maxRecordCount
TALLEST_M = 15.0  # one recorded taller is drawn to this (26 Dec 2026: 99% are 5 m or lower, the tallest 27.8 m)
# Each source's extent, (EPSG, box) in that CRS: the Gold Coast's is its kerb lines' (`kerb_lines.AREAS`).
AREAS = {GOLD_COAST_WALLS: (28356, (517400.0, 6877000.0, 554300.0, 6935900.0))}
GOLD_COAST_LOOKS = {"ROCK": ROCK, "ROCK AND MORTAR": ROCK, "GABION BASKET": ROCK, "INTERLOCKING BLOCKS": BLOCK,
                    "MASONRY": BLOCK, "TIMBER SLEEPER": SLEEPER, "CONCRETE": CONCRETE, "CONCRETE CRIB": CONCRETE}


def areas_for(bbox: tuple[float, float, float, float], epsg: int) -> list[str]:
    """The sources whose area a box (in `epsg`) reaches into."""
    x0, y0, x1, y1 = bbox
    return [k for k, (e, (a, b, c, d)) in AREAS.items() if e == epsg and x0 <= c and x1 >= a and y0 <= d and y1 >= b]


def gold_coast_walls(bbox: tuple[float, float, float, float] | None = None, user_agent: str = "mapcreator mirror"
                     ) -> list[Wall]:
    """The Gold Coast's retaining walls on land, all of them or those meeting `bbox` (MGA56)."""
    from mapcreator.providers.councils.kerb_lines import layer_features

    out = []
    for a, line in layer_features(GOLD_COAST_LAYER, "RETAINING_WALL_MATERIAL,MAXIMUM_HEIGHT",
                                  "RETAINING_WALL_USE = 'TERRESTRIAL' AND MAXIMUM_HEIGHT > 0",
                                  AREAS[GOLD_COAST_WALLS][0], PAGE, bbox, user_agent, "The Gold Coast's Retaining Wall"):
        look = GOLD_COAST_LOOKS.get(str(a.get("RETAINING_WALL_MATERIAL") or "").strip().upper())
        height = a.get("MAXIMUM_HEIGHT")
        if look and height:  # the few of clay or sandbags aren't walls to look at
            out.append(Wall(line, min(float(height), TALLEST_M), look))
    return out


def read(path: str | Path, bbox: tuple[float, float, float, float], epsg: int) -> tuple[list[Wall], set] | None:
    """The mirror's walls whose boxes meet `bbox` (in `epsg`), and their sources, or None where it has none (written
    before they were added). The file is opened read-only and immutable."""
    sources = areas_for(bbox, epsg)
    con = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro&immutable=1", uri=True)
    try:
        version = con.execute("SELECT value FROM meta WHERE key = 'walls_format_version'").fetchone()
        if version is None:
            return None
        if int(version[0]) != WALLS_FORMAT_VERSION:
            raise ValueError(f"retaining walls in {path}: format {version[0]} isn't {WALLS_FORMAT_VERSION}; mirror again")
        rows = con.execute(
            "SELECT w.source, w.height_m, w.look, w.wkb FROM walls_rtree r JOIN walls w ON w.id = r.id "
            "WHERE r.maxx >= ? AND r.minx <= ? AND r.maxy >= ? AND r.miny <= ?",
            (bbox[0], bbox[2], bbox[1], bbox[3])).fetchall()
    finally:
        con.close()
    rows = [r for r in rows if r[0] in sources]
    return [Wall(shapely.from_wkb(wkb), h, look) for _, h, look, wkb in rows], {r[0] for r in rows}


def write_tables(con: sqlite3.Connection, walls: dict[str, list[Wall]], meta: dict[str, dict]) -> None:
    """Add the walls' tables to a mirror being written (`kerb_lines.write_mirror`): `walls` is each source's, `meta` its
    url, licence and dates."""
    con.executescript("""
        CREATE TABLE walls (id INTEGER PRIMARY KEY, source TEXT, height_m REAL, look TEXT, wkb BLOB);
        CREATE VIRTUAL TABLE walls_rtree USING rtree(id, minx, maxx, miny, maxy);
    """)
    con.execute("INSERT INTO meta VALUES ('walls_format_version', ?)", (str(WALLS_FORMAT_VERSION),))
    k = 0
    for name, rows in walls.items():
        m = meta.get(name, {})
        con.execute("INSERT INTO sources VALUES (?, ?, ?, ?, ?, ?)",
                    (name, m.get("url"), m.get("licence"), m.get("fetched"), m.get("modified"), len(rows)))
        for w in rows:
            k += 1
            x0, y0, x1, y1 = w.line.bounds
            con.execute("INSERT INTO walls VALUES (?, ?, ?, ?, ?)", (k, name, w.height_m, w.look, shapely.to_wkb(w.line)))
            con.execute("INSERT INTO walls_rtree VALUES (?, ?, ?, ?, ?)", (k, x0, x1, y0, y1))


def live(bbox: tuple[float, float, float, float], cache_dir: Path, user_agent: str, epsg: int) -> tuple[list[Wall], set]:
    """Development only (`MAPCREATOR_KERB_LINES=live`): the walls in a box straight from the council's host, cached per
    box. A worker reads the mirror."""
    if GOLD_COAST_WALLS not in areas_for(bbox, epsg):
        return [], set()
    folder = Path(cache_dir) / "kerb_lines"
    folder.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps([round(v) for v in bbox]).encode()).hexdigest()[:16]
    f = folder / f"{GOLD_COAST_WALLS}_{key}.json"
    if f.exists():
        got = [Wall(shapely.from_wkb(bytes.fromhex(wkb)), h, look) for h, look, wkb in json.loads(f.read_text())]
    else:
        got = gold_coast_walls(bbox, user_agent)
        f.write_text(json.dumps([(w.height_m, w.look, shapely.to_wkb(w.line, hex=True)) for w in got]))
    return got, {GOLD_COAST_WALLS} if got else set()
