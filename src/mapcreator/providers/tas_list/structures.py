"""The State's bridge records: the Department of State Growth's Structures (Bridges) Tasmania and Tasmanian Low Bridge
Clearances, read from a local mirror. **Their licences are unconfirmed**, so the setting that reads them (`structures`,
`MAPCREATOR_STRUCTURES`) stays empty on a worker until they are.

**A record is its own feature** (the maintainer, 8 Dec 2026: government data is used as separate features, and OSM's
tags are never overwritten). The route stage matches each record to an OSM bridge by where it is
(`core.bridge_records`) and keeps what it says beside the OSM tags, as `bridge_record` in crossings.json and
crossing_lines.json; the road's centreline, tags and routing stay OpenStreetMap's.

**The sources** (both State Growth ArcGIS REST services in EPSG:28355; what each says about its licence, checked 8 Dec
2026, is in LICENCE_WORDING):
- **Structures (Bridges) Tasmania**, `STRUCTURES_TAS`: a point per structure (layer 0: bridges and culverts of 1.8 m
  or more, over- and underpasses), with its asset type, name and number, the road it's recorded on (`PRI_NAME`), its
  span type (`SPAN_TYPE`, empty for more than half), a `MAX_WIDTH` and its Transport Segment (`TRANSEG_ID`); and a
  line per structure (layer 1): the Transport Segment the structure carries, as far as it runs on it, which says which
  of two crossing roads is the one on the structure. A line joins its point by `TRANSEG_ID`.
- **Tasmanian Low Bridge Clearances**, `HVN/STRUCTURES_CLEARANCE` layer 1: a point per structure over a major road
  with a clearance of up to about 5 m under it, each lane's (`LANE1` to `LANE3`, `LANEUNDER`) and the least of them
  (`MINCLEAR`), in metres.

`MAX_WIDTH` is not a deck's width: it takes only the values 3.5, 4.0, 4.5, 5.0 and 5.5 (or -1), and a Midland Highway
bridge has 5.5, so it reads as the widest load allowed over the structure (the dataset feeds the heavy vehicle
network's maps). It is kept as `max_width_m`, and nothing is built from it.

**Where they come from.** A build doesn't ask the services. `scripts/mirror_structures.py`, outside the worker, writes
both into one SQLite file (`write_mirror`), which the worker reads by box (`read`). For development only,
`MAPCREATOR_STRUCTURES=live` asks the services by box instead (`live`), cached; never set it on a worker.

The mirror (`FORMAT_VERSION`): table `meta`, table `sources` (name, url, licence, fetched, modified, features), table
`records` (id, source, layer: `structure`, `structure_line` or `clearance`, the record's fields as JSON, its geometry
as WKB in EPSG:28355) and an R*Tree `records_rtree` on their boxes. A refresh writes a new file and moves it into
place, so no build reads a half-written one.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

import shapely

from mapcreator.providers.base import Attribution

FORMAT_VERSION = 1
EPSG = 28355
PAGE = 2000  # the services' maxRecordCount

STRUCTURES = "stategrowth_structures"
CLEARANCES = "stategrowth_clearances"
STRUCTURE, STRUCTURE_LINE, CLEARANCE = "structure", "structure_line", "clearance"

STRUCTURES_SERVICE = "https://data.stategrowth.tas.gov.au/ags/rest/services/PUBLIC/STRUCTURES_TAS/MapServer"
CLEARANCES_SERVICE = "https://data.stategrowth.tas.gov.au/ags/rest/services/HVN/STRUCTURES_CLEARANCE/MapServer"
# Each layer: (source, service layer URL, fields).
LAYERS = {
    STRUCTURE: (STRUCTURES, f"{STRUCTURES_SERVICE}/0",
                "OBJECTID,ASSET_TYPE,STR_NAME,STR_NUM,PRI_NAME,SPAN_TYPE,MAX_WIDTH,TRANSEG_ID,ASSET_OWN"),
    STRUCTURE_LINE: (STRUCTURES, f"{STRUCTURES_SERVICE}/1", "OBJECTID,TRANSEG_ID,PRI_NAME,FOREIGN_ID"),
    CLEARANCE: (CLEARANCES, f"{CLEARANCES_SERVICE}/1",
                "OBJECTID,ROAD_NAME,ASSET_NAME,ASSET_NUM,LANE1,LANE2,LANE3,LANEUNDER,MINCLEAR,DESCRIPTION"),
}

# What each source says about its licence, word for word (8 Dec 2026). Neither service states one.
LICENCE_WORDING = {
    STRUCTURES: ('The REST service\'s copyrightText is empty; its item information\'s licenseInfo reads "Dependency: '
                 'Layer is referenced in the external application, ListMap, as a direct connection to the DSG REST '
                 'Service." data.gov.au\'s "Structures (Bridges) Tasmania" (harvested from theLIST) gives the licence '
                 'as "notspecified".'),
    CLEARANCES: ('The REST service\'s copyrightText and licenseInfo are empty (its description reads "Dev"). '
                 'data.gov.au\'s "Tasmanian Low Bridge Clearances" (Department of State Growth (Tasmania)) gives '
                 '"Creative Commons Attribution 4.0 International" (cc-by-4.0).'),
}
UNCONFIRMED = "licence unconfirmed"
ATTRIBUTIONS = {
    STRUCTURES: Attribution(
        dataset='"Structures (Bridges) Tasmania" from the Department of State Growth',
        holder="© State of Tasmania",
        licence=UNCONFIRMED,
        licence_url=STRUCTURES_SERVICE,
        redistributable=False,
        note="Licence unconfirmed: not for a public build until it is.",
    ),
    CLEARANCES: Attribution(
        dataset='"Tasmanian Low Bridge Clearances" from the Department of State Growth',
        holder="© State of Tasmania",
        licence=UNCONFIRMED,
        licence_url="https://data.gov.au/data/dataset/tasmanian-low-bridge-clearances",
        redistributable=False,
        note="Licence unconfirmed: not for a public build until it is.",
    ),
}


@dataclass
class Records:
    """The records in a box, in EPSG:28355: each structure (`structures`: a dict with `xy`, its `line` or None, and
    its fields) and each clearance (`clearances`), and the sources they came from."""
    structures: list[dict] = field(default_factory=list)
    clearances: list[dict] = field(default_factory=list)
    sources: set = field(default_factory=set)

    def __len__(self) -> int:
        return len(self.structures) + len(self.clearances)

    def merged(self, other: Records) -> Records:
        """Both boxes' records, each once."""
        seen = {("s", r["id"]) for r in self.structures} | {("c", r["id"]) for r in self.clearances}
        out = Records(list(self.structures), list(self.clearances), self.sources | other.sources)
        out.structures += [r for r in other.structures if ("s", r["id"]) not in seen]
        out.clearances += [r for r in other.clearances if ("c", r["id"]) not in seen]
        return out

    def attributions(self, used: set | None = None) -> list[Attribution]:
        """The sources' credits: all of them, or those in `used`."""
        return [ATTRIBUTIONS[s] for s in sorted(self.sources) if s in ATTRIBUTIONS and (used is None or s in used)]


def _number(value) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if v > 0 else None  # the services' -1: none recorded


def _text(value) -> str | None:
    value = str(value).strip() if value is not None else ""
    return value or None


def structure(attrs: dict, point: shapely.Point, line: shapely.LineString | None = None) -> dict:
    """A structure's record from its point's fields (and its line, if one joins it)."""
    span = _text(attrs.get("SPAN_TYPE"))
    return {"id": int(attrs["OBJECTID"]), "xy": (round(point.x, 2), round(point.y, 2)), "line": line,
            "asset_type": _text(attrs.get("ASSET_TYPE")), "name": _text(attrs.get("STR_NAME")),
            "number": _text(attrs.get("STR_NUM")), "road": _text(attrs.get("PRI_NAME")),
            "span_type": None if span in (None, "TBA") else span, "max_width_m": _number(attrs.get("MAX_WIDTH")),
            "transeg_id": attrs.get("TRANSEG_ID"), "owner": _text(attrs.get("ASSET_OWN"))}


def clearance(attrs: dict, point: shapely.Point) -> dict | None:
    """A clearance's record: the least of its lanes' (`MINCLEAR`, else the least lane), or None without one."""
    lanes = [v for v in (_number(attrs.get(k)) for k in ("LANE1", "LANE2", "LANE3", "LANEUNDER")) if v is not None]
    least = _number(attrs.get("MINCLEAR"))
    least = least if least is not None else min(lanes, default=None)
    if least is None:
        return None
    return {"id": int(attrs["OBJECTID"]), "xy": (round(point.x, 2), round(point.y, 2)), "clearance_m": round(least, 2),
            "lanes_m": [round(v, 2) for v in lanes], "name": _text(attrs.get("ASSET_NAME")),
            "number": _text(attrs.get("ASSET_NUM")), "road": _text(attrs.get("ROAD_NAME")),
            "description": _text(attrs.get("DESCRIPTION"))}


def assemble(rows: list[tuple[str, str, dict, shapely.Geometry]]) -> Records:
    """Records from (source, layer, fields, geometry) rows: each structure's line joined to its point by its Transport
    Segment (the nearest line of that segment, where it has several)."""
    out = Records()
    lines: dict = {}
    for _, layer, attrs, geom in rows:
        if layer == STRUCTURE_LINE and attrs.get("TRANSEG_ID") is not None and not geom.is_empty:
            lines.setdefault(attrs["TRANSEG_ID"], []).append(shapely.line_merge(geom) if geom.geom_type ==
                                                              "MultiLineString" else geom)
    for source, layer, attrs, geom in rows:
        if geom.is_empty:
            continue
        if layer == STRUCTURE:
            near = lines.get(attrs.get("TRANSEG_ID")) or []
            line = min(near, key=lambda ln: ln.distance(geom)) if near else None
            if line is not None and line.geom_type != "LineString":
                line = None  # a segment's line that doesn't join up: matched by its point alone
            out.structures.append({**structure(attrs, geom, line), "source": source})
            out.sources.add(source)
        elif layer == CLEARANCE:
            rec = clearance(attrs, geom)
            if rec is not None:
                out.clearances.append({**rec, "source": source})
                out.sources.add(source)
    out.structures.sort(key=lambda r: r["id"])
    out.clearances.sort(key=lambda r: r["id"])
    return out


# -- reading the mirror ------------------------------------------------------------------------------------------------

def read(path: str | Path, bbox: tuple[float, float, float, float]) -> Records:
    """The mirror's records whose boxes meet `bbox` (MGA55), with every line of their Transport Segments. The file is
    opened read-only and immutable."""
    uri = f"file:{Path(path).as_posix()}?mode=ro&immutable=1"
    con = sqlite3.connect(uri, uri=True)
    try:
        version = con.execute("SELECT value FROM meta WHERE key = 'format_version'").fetchone()
        if version is None or int(version[0]) != FORMAT_VERSION:
            raise ValueError(f"structures mirror {path}: format {version} isn't {FORMAT_VERSION}; build it again")
        rows = con.execute(
            "SELECT r.source, r.layer, r.attrs, r.wkb FROM records_rtree t JOIN records r ON r.id = t.id "
            "WHERE t.maxx >= ? AND t.minx <= ? AND t.maxy >= ? AND t.miny <= ?",
            (bbox[0], bbox[2], bbox[1], bbox[3])).fetchall()
    finally:
        con.close()
    return assemble([(s, layer, json.loads(a), shapely.from_wkb(w)) for s, layer, a, w in rows])


def write_mirror(path: str | Path, layers: dict[str, list[tuple[dict, shapely.Geometry]]],
                 meta: dict[str, dict]) -> None:
    """Write the mirror at `path` (a new file, moved into place when complete): `layers` is each layer's (fields,
    geometry) list (STRUCTURE, STRUCTURE_LINE, CLEARANCE), `meta` each source's url, licence and dates."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    try:
        con.executescript("""
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE sources (name TEXT PRIMARY KEY, url TEXT, licence TEXT, fetched TEXT, modified TEXT,
                                  features INTEGER);
            CREATE TABLE records (id INTEGER PRIMARY KEY, source TEXT, layer TEXT, attrs TEXT, wkb BLOB);
            CREATE VIRTUAL TABLE records_rtree USING rtree(id, minx, maxx, miny, maxy);
        """)
        con.execute("INSERT INTO meta VALUES ('format_version', ?)", (str(FORMAT_VERSION),))
        con.execute("INSERT INTO meta VALUES ('crs', ?)", (f"EPSG:{EPSG}",))
        counts: dict[str, int] = {}
        k = 0
        for layer, items in layers.items():
            source = LAYERS[layer][0]
            for attrs, geom in items:
                if geom is None or geom.is_empty:
                    continue
                k += 1
                counts[source] = counts.get(source, 0) + 1
                x0, y0, x1, y1 = geom.bounds
                con.execute("INSERT INTO records VALUES (?, ?, ?, ?, ?)",
                            (k, source, layer, json.dumps(attrs, sort_keys=True), shapely.to_wkb(geom)))
                con.execute("INSERT INTO records_rtree VALUES (?, ?, ?, ?, ?)", (k, x0, x1, y0, y1))
        for source in sorted({LAYERS[layer][0] for layer in layers} | set(meta)):
            m = meta.get(source, {})
            con.execute("INSERT INTO sources VALUES (?, ?, ?, ?, ?, ?)",
                        (source, m.get("url"), m.get("licence"), m.get("fetched"), m.get("modified"),
                         counts.get(source, 0)))
        con.commit()
    finally:
        con.close()
    tmp.replace(path)


# -- fetching (the mirror job, and development) ----------------------------------------------------------------------

def _get(url: str, params: dict, user_agent: str, timeout: float = 120.0) -> dict:
    import httpx

    for attempt in range(4):
        try:
            r = httpx.get(url, params=params, timeout=timeout, headers={"User-Agent": user_agent},
                          follow_redirects=True)
            r.raise_for_status()
            page = r.json()
            if "error" in page or "features" not in page:
                raise RuntimeError(f"{url} query failed: {str(page.get('error'))[:200]}")
            return page
        except httpx.HTTPError:
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("unreachable")


def _geometry(g: dict | None) -> shapely.Geometry | None:
    if not g:
        return None
    if "x" in g:
        return shapely.Point(g["x"], g["y"])
    paths = [[p[:2] for p in path] for path in g.get("paths") or [] if len(path) >= 2]
    if not paths:
        return None
    return shapely.LineString(paths[0]) if len(paths) == 1 else shapely.MultiLineString(paths)


def fetch(layer: str, bbox: tuple[float, float, float, float] | None = None,
          user_agent: str = "mapcreator mirror") -> list[tuple[dict, shapely.Geometry]]:
    """One layer's records, (fields, geometry) each, all of them or those meeting `bbox` (MGA55), PAGE at a time, as
    Esri JSON in EPSG:28355."""
    _, url, fields = LAYERS[layer]
    out, offset = [], 0
    while True:
        params = {"where": "1=1", "outFields": fields, "returnGeometry": "true", "outSR": EPSG, "f": "json",
                  "resultOffset": offset, "resultRecordCount": PAGE, "orderByFields": "OBJECTID"}
        if bbox is not None:
            params |= {"geometry": json.dumps({"xmin": bbox[0], "ymin": bbox[1], "xmax": bbox[2], "ymax": bbox[3],
                                               "spatialReference": {"wkid": EPSG}}),
                       "geometryType": "esriGeometryEnvelope", "inSR": EPSG, "spatialRel": "esriSpatialRelIntersects"}
        page = _get(f"{url}/query", params, user_agent)
        for f in page["features"]:
            geom = _geometry(f.get("geometry"))
            if geom is not None:
                out.append((f.get("attributes") or {}, geom))
        if not page.get("exceededTransferLimit") or not page["features"]:
            return out
        offset += len(page["features"])


def live(bbox: tuple[float, float, float, float], cache_dir: Path, user_agent: str) -> Records:
    """Development only: the records in a box, straight from the services, cached per box. A worker reads the
    mirror."""
    folder = Path(cache_dir) / "tas_structures"
    folder.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps([round(v) for v in bbox]).encode()).hexdigest()[:16]
    rows = []
    for layer in LAYERS:
        f = folder / f"{layer}_{key}.json"
        if f.exists():
            got = [(a, shapely.from_wkb(bytes.fromhex(h))) for a, h in json.loads(f.read_text())]
        else:
            got = fetch(layer, bbox, user_agent)
            f.write_text(json.dumps([(a, shapely.to_wkb(g, hex=True)) for a, g in got]))
        rows += [(LAYERS[layer][0], layer, a, g) for a, g in got]
    return assemble(rows)
