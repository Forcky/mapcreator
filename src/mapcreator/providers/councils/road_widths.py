"""How wide councils say their sealed streets are, read from the kerb lines' mirror: Sunshine Coast Council's, Logan
City Council's, Rockhampton Regional Council's and the City of Palmerston's. None of them publishes kerb lines, but each
publishes its roads as lines with a width, so a kerbed street there can be as wide as it is, not as wide as a typical
one (`core.kerbs.measured_widths`). Each record's licence was read 27 Dec 2026.

- **Sunshine Coast, "Transportation_ISO"** (ArcGIS Online, CC BY 3.0 AU), layer 4: 16,500 lengths of road, `SurfWdth`
  the seal's width to 0.1 m. It agrees with the council's own outlines of the seal (layer 21; 766 lengths compared: a
  median 0.07 m apart, 80% within 1 m). Taken: its own sealed roads, but not roundabouts, nor the widenings and parking
  strips beside State roads.
- **Logan, "Logan_City_RIP_Infrastructure"** (CC BY 3.0 AU), layer 9 "Road Blocks": 11,915 lengths, `Width_m` mostly to
  the metre. Taken: the sealed ones (`Surface` S).
- **Rockhampton, "Road Segments"** (CC BY 4.0): 10,287 lengths, `Rd_Width`. Taken: the sealed ones.
- **Palmerston, "CoP_PUBLIC_ROADS_SEGMENTS"** (CC BY 4.0), beside Darwin: 1,976 lengths, `WIDTH`, 0 where not known.

The records call it the width of the surface or of the road, so it's read as the seal between the channels' lips, which
is the road as drawn. Only the width is taken: the council's line isn't the road's, OpenStreetMap's is.

**Where it comes from.** Not fetched by a build: the kerb lines' mirror job (`scripts/mirror_kerb_lines.py`) writes the
widths into the same SQLite file (`kerb_lines` in the settings), in tables of their own (`road_widths` and
`road_widths_rtree`, WIDTHS_FORMAT_VERSION in `meta` as `road_widths_format_version`). A mirror written before them reads
as none.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import shapely

from mapcreator.providers.base import Attribution

WIDTHS_FORMAT_VERSION = 1
SUNSHINE_COAST, LOGAN = "sunshine_coast_widths", "logan_widths"
ROCKHAMPTON, PALMERSTON = "rockhampton_widths", "palmerston_widths"
_BY4 = "https://creativecommons.org/licenses/by/4.0/"
_BY3_AU = "https://creativecommons.org/licenses/by/3.0/au/"
ATTRIBUTIONS = {
    SUNSHINE_COAST: Attribution(dataset='"Transportation_ISO" (road widths) from Sunshine Coast Council',
                                holder="© Sunshine Coast Regional Council", licence="CC BY 3.0 AU", licence_url=_BY3_AU),
    LOGAN: Attribution(dataset='"Logan_City_RIP_Infrastructure" (road widths) from Logan City Council',
                       holder="© Logan City Council", licence="CC BY 3.0 AU", licence_url=_BY3_AU),
    ROCKHAMPTON: Attribution(dataset='"Road Segments" (road widths) from Rockhampton Regional Council',
                             holder="© Rockhampton Regional Council", licence="CC BY 4.0", licence_url=_BY4),
    PALMERSTON: Attribution(dataset='"CoP_PUBLIC_ROADS_SEGMENTS" (road widths) from the City of Palmerston',
                            holder="© City of Palmerston", licence="CC BY 4.0", licence_url=_BY4),
}


@dataclass(frozen=True)
class Source:
    """One council's layer: its address, the field with the width, which of its lengths are taken, its object id, the
    CRS its lines are kept in, and their extent there with 200 m more."""
    layer: str
    width: str
    where: str
    epsg: int
    area: tuple[float, float, float, float]
    oid: str = "OBJECTID"


_AP1 = "https://services-ap1.arcgis.com"
SOURCES = {
    SUNSHINE_COAST: Source(f"{_AP1}/YQyt7djuXN7rQyg4/arcgis/rest/services/Transportation_ISO/FeatureServer/4", "SurfWdth",
                           "Owner = 'CNL' AND SealUnseal = 'Sealed' AND CarDesc NOT IN "
                           "('RoundABout', 'Adjacent Widening/Parking to MRD', 'Not Valid')", 28356,
                           (465600.0, 7015300.0, 515200.0, 7076500.0)),
    LOGAN: Source("https://services5.arcgis.com/ZUCWDRj8F77Xo351/arcgis/rest/services/SmartCitiesOD/FeatureServer/9",
                  "Width_m", "Surface = 'S'", 28356, (489000.0, 6909400.0, 528600.0, 6948800.0)),
    ROCKHAMPTON: Source(f"{_AP1}/hx2J5p82likyGt5G/arcgis/rest/services/Road_Segments/FeatureServer/0", "Rd_Width",
                        "Sealed = 'Y'", 28356, (173200.0, 7362400.0, 281900.0, 7454200.0)),
    PALMERSTON: Source(f"{_AP1}/PjwIgmNDvkMlgeWY/arcgis/rest/services/Roads/FeatureServer/0", "WIDTH", "1=1", 28352,
                       (707100.0, 8612500.0, 719000.0, 8625800.0), "FID"),
}
PAGE = 1000  # the layers' maxRecordCount or less
SEALED_M = (3.0, 20.0)  # a width outside this is a slip, or a whole car park's
SIMPLIFY_M = 0.1  # the lines only find their road


@dataclass(frozen=True)
class Width:
    """A length of a council's road: its line and the width of its seal."""
    line: shapely.LineString
    width_m: float
    source: str


def areas_for(bbox: tuple[float, float, float, float], epsg: int) -> list[str]:
    """The sources whose area a box (in `epsg`) reaches into."""
    x0, y0, x1, y1 = bbox
    return [k for k, s in SOURCES.items()
            if s.epsg == epsg and x0 <= s.area[2] and x1 >= s.area[0] and y0 <= s.area[3] and y1 >= s.area[1]]


# -- fetching (the mirror job, and development) ------------------------------------------------------------------------

def fetch(source: str, bbox: tuple[float, float, float, float] | None = None, user_agent: str = "mapcreator mirror"
          ) -> list[Width]:
    """A council's road widths, all of them or those meeting `bbox` (in its CRS): its FeatureServer's query, PAGE at a
    time by its object id, as Esri JSON."""
    from mapcreator.providers.councils.kerb_lines import _get

    src = SOURCES[source]
    features, last, more = [], -1, True
    while more:
        params = {"where": f"({src.where}) AND {src.oid} > {last}", "outFields": f"{src.oid},{src.width}",
                  "returnGeometry": "true", "outSR": src.epsg, "f": "json", "resultRecordCount": PAGE,
                  "orderByFields": src.oid}
        if bbox is not None:
            params |= {"geometry": ",".join(str(v) for v in bbox), "geometryType": "esriGeometryEnvelope",
                       "inSR": src.epsg, "spatialRel": "esriSpatialRelIntersects"}
        page = _get(f"{src.layer}/query", params, user_agent=user_agent).json()
        if "error" in page or "features" not in page:
            raise RuntimeError(f"road widths query failed ({source}): {str(page.get('error'))[:200]}")
        features += page["features"]
        last = page["features"][-1]["attributes"][src.oid] if page["features"] else last
        more = bool(page.get("exceededTransferLimit") and page["features"])
    return widths(source, features)


def widths(source: str, features: list[dict]) -> list[Width]:
    """The layer's features (Esri JSON) with a likely width."""
    out = []
    for f in features:
        try:
            w = float((f.get("attributes") or {}).get(SOURCES[source].width) or 0)
        except ValueError:
            continue
        if SEALED_M[0] <= w <= SEALED_M[1]:
            out += [Width(shapely.LineString([p[:2] for p in path]), round(w, 2), source)
                    for path in (f.get("geometry") or {}).get("paths") or [] if len(path) >= 2]
    return [w for w in out if w.line.length > 0]


# -- the mirror --------------------------------------------------------------------------------------------------------

def write_tables(con: sqlite3.Connection, roads: dict[str, list[Width]], meta: dict[str, dict]) -> None:
    """Add the widths' tables to a mirror being written (`kerb_lines.write_mirror`): `roads` is each source's, `meta` its
    url, licence and dates."""
    con.executescript("""
        CREATE TABLE road_widths (id INTEGER PRIMARY KEY, source TEXT, width_m REAL, wkb BLOB);
        CREATE VIRTUAL TABLE road_widths_rtree USING rtree(id, minx, maxx, miny, maxy);
    """)
    con.execute("INSERT INTO meta VALUES ('road_widths_format_version', ?)", (str(WIDTHS_FORMAT_VERSION),))
    k = 0
    for name, rows in roads.items():
        m = meta.get(name, {})
        con.execute("INSERT INTO sources VALUES (?, ?, ?, ?, ?, ?)",
                    (name, m.get("url"), m.get("licence"), m.get("fetched"), m.get("modified"), len(rows)))
        for w in rows:
            k += 1
            line = shapely.simplify(w.line, SIMPLIFY_M)
            x0, y0, x1, y1 = line.bounds
            con.execute("INSERT INTO road_widths VALUES (?, ?, ?, ?)", (k, name, w.width_m, shapely.to_wkb(line)))
            con.execute("INSERT INTO road_widths_rtree VALUES (?, ?, ?, ?, ?)", (k, x0, x1, y0, y1))


def read(path: str | Path, bbox: tuple[float, float, float, float], epsg: int) -> list[Width] | None:
    """The mirror's road widths whose boxes meet `bbox` (in `epsg`), or None where it has none (written before they were
    added). The file is opened read-only and immutable."""
    sources = areas_for(bbox, epsg)
    con = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro&immutable=1", uri=True)
    try:
        version = con.execute("SELECT value FROM meta WHERE key = 'road_widths_format_version'").fetchone()
        if version is None:
            return None
        if int(version[0]) != WIDTHS_FORMAT_VERSION:
            raise ValueError(f"road widths in {path}: format {version[0]} isn't {WIDTHS_FORMAT_VERSION}; mirror again")
        rows = con.execute(
            "SELECT w.source, w.width_m, w.wkb FROM road_widths_rtree r JOIN road_widths w ON w.id = r.id "
            "WHERE r.maxx >= ? AND r.minx <= ? AND r.maxy >= ? AND r.miny <= ?",
            (bbox[0], bbox[2], bbox[1], bbox[3])).fetchall()
    finally:
        con.close()
    return [Width(shapely.from_wkb(wkb), w, source) for source, w, wkb in rows if source in sources]


def live(bbox: tuple[float, float, float, float], cache_dir: Path, user_agent: str, epsg: int) -> list[Width]:
    """Development only (`MAPCREATOR_KERB_LINES=live`): the widths in a box straight from the councils' hosts, cached per
    source and box. A worker reads the mirror."""
    folder = Path(cache_dir) / "kerb_lines"
    folder.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps([round(v) for v in bbox]).encode()).hexdigest()[:16]
    out = []
    for source in areas_for(bbox, epsg):
        f = folder / f"{source}_{key}.json"
        if f.exists():
            got = [Width(shapely.from_wkb(bytes.fromhex(wkb)), w, source) for w, wkb in json.loads(f.read_text())]
        else:
            got = fetch(source, bbox, user_agent)
            f.write_text(json.dumps([(w.width_m, shapely.to_wkb(w.line, hex=True)) for w in got]))
        out += got
    return out
