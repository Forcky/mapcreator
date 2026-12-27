"""The City of Hobart's Road Kerb Use (phase 3b of the kerbs and footpaths research, Q4), read from the kerb lines' mirror.

**What the layer holds.** `Road_Kerb_Use` (ArcGIS Online, CC BY 4.0, the item's `licenseInfo`, read 2 Dec 2026): layer 0
of `services1.arcgis.com/NHqdsnvwfSTg42I8/arcgis/rest/services/Road_Kerb_Use/FeatureServer`, "Kerb Use", polylines in
EPSG:28355, about 11,300 of them: each a length of kerb and what may stop or park there. `Type_Description` is one of
16 coded values (`TYPES`); `Park_Time` ("2P", "60", ...), `Number_Spaces`, `Day_From`, `Day_To`, `Time_From`,
`Time_To` and `Notes` (free text: "Yellow Line", "2m Yellow Line", "Signed, no lines", "Area 2", ...) say the rest.
`Status` is nearly always empty; a line marked `Removed` isn't mirrored. The layer holds the restricted lengths, not
where the signs stand, and its geometry is often sketched (about half of it, the research measured): `core.parking`
projects each line onto the kerb as built, by station and side, and never draws it where it lies.

**Where it comes from.** Not fetched by a build: the kerb lines' mirror job (`scripts/mirror_kerb_lines.py`, outside
the worker) writes it into the same SQLite file as the councils' kerb lines (`kerb_lines` in the settings,
`MAPCREATOR_KERB_LINES`), from the same ArcGIS organisation and host as Hobart's Road Formation: no new host, no new
setting and no worker egress. A mirror written before it was added has no `kerb_use` table: it reads as none (`read`
returns None), and the build goes on with no parking restrictions, with a quiet line in its log.

The mirror's tables (KERB_USE_FORMAT_VERSION, in `meta` as `kerb_use_format_version`): `kerb_use` (id, source, type:
the coded value, park_time, spaces, day_from, day_to, time_from, time_to, notes, and the line as WKB in EPSG:28355) and
an R*Tree `kerb_use_rtree` on their boxes; a row in `sources` (`hobart_kerb_use`) with the layer's url and licence.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import shapely

from mapcreator.providers.base import Attribution

KERB_USE_FORMAT_VERSION = 1
EPSG = 28355
HOBART_KERB_USE = "hobart_kerb_use"
ATTRIBUTIONS = {
    HOBART_KERB_USE: Attribution(
        dataset='"Road Kerb Use" (parking restrictions) from the City of Hobart',
        holder="© City of Hobart",
        licence="CC BY 4.0",
        licence_url="https://creativecommons.org/licenses/by/4.0/",
    ),
}
HOBART_KERB_USE_LAYER = "https://services1.arcgis.com/NHqdsnvwfSTg42I8/arcgis/rest/services/Road_Kerb_Use/FeatureServer/0"
PAGE = 1000  # the layer's maxRecordCount
FIELDS = ("Type_Description", "Park_Time", "Number_Spaces", "Day_From", "Day_To", "Time_From", "Time_To", "Notes",
          "Status")
# The layer's coded values (`Type_Description`), as its schema names them (2 Dec 2026).
TYPES = {
    "roadrive": "Driveway", "roataxi": "Taxi Rank", "roanostd": "No Stopping", "roaothp": "Other Parking Restriction",
    "roaresp": "Residential Parking Zone", "roabuszon": "Bus Zone", "roameter": "Metered Space",
    "roaprohib": "Prohibition", "roadis": "Disabled Parking", "roaclwy": "Clearway", "roaldzn": "Loading Zone",
    "roanoprk": "No Parking", "roaptl": "Parking Time Limit", "roabus": "Bus Stop", "roamp": "Motorcycle Parking",
    "roamptl": "Motorcycle Parking Time Limit",
}
# Mirror simplification, as the kerb lines' (`kerb_lines.MIRROR_SIMPLIFY_M`).
MIRROR_SIMPLIFY_M = 0.02


@dataclass
class Restriction:
    """One line of the layer: its type (a `TYPES` code), what its fields say (None where empty) and its line (EPSG:28355).
    Another source's restrictions (`parking_lines`) are these too, in that region's CRS, and may say what is painted:
    `yellow`, `lined`, `signed` and `angle` (degrees from the kerb, for angle bays) override what `core.parking` would
    take from the type and notes; None leaves it to them."""
    id: int
    type: str
    park_time: str | None
    spaces: int | None
    day_from: str | None
    day_to: str | None
    time_from: str | None
    time_to: str | None
    notes: str | None
    line: shapely.LineString
    yellow: bool | None = None
    lined: bool | None = None
    signed: bool | None = None
    angle: float | None = None


@dataclass
class KerbUse:
    """The restrictions in a box, and the sources they came from."""
    restrictions: list = field(default_factory=list)
    sources: set = field(default_factory=set)

    def __len__(self) -> int:
        return len(self.restrictions)

    def attributions(self) -> list[Attribution]:
        from mapcreator.providers.councils import (launceston_bays, melbourne_bays, parking_lines, perth_bays,
                                                   sydney_bays, waverley)

        known = (ATTRIBUTIONS | parking_lines.ATTRIBUTIONS | melbourne_bays.ATTRIBUTIONS
                 | sydney_bays.ATTRIBUTIONS | launceston_bays.ATTRIBUTIONS | perth_bays.ATTRIBUTIONS
                 | waverley.ATTRIBUTIONS)
        return [known[s] for s in sorted(self.sources) if s in known]


def _text(v) -> str | None:
    v = str(v).strip() if v is not None else ""
    return v or None


def _spaces(v) -> int | None:
    try:
        n = int(v)
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


# -- reading the mirror ------------------------------------------------------------------------------------------------

def read(path: str | Path, bbox: tuple[float, float, float, float]) -> KerbUse | None:
    """The mirror's restrictions whose boxes meet `bbox` (MGA55), or None where the mirror has none (written before
    they were added). The file is opened read-only and immutable."""
    uri = f"file:{Path(path).as_posix()}?mode=ro&immutable=1"
    con = sqlite3.connect(uri, uri=True)
    try:
        version = con.execute("SELECT value FROM meta WHERE key = 'kerb_use_format_version'").fetchone()
        if version is None:
            return None
        if int(version[0]) != KERB_USE_FORMAT_VERSION:
            raise ValueError(f"kerb use in {path}: format {version[0]} isn't {KERB_USE_FORMAT_VERSION}; mirror again")
        rows = con.execute(
            "SELECT k.id, k.source, k.type, k.park_time, k.spaces, k.day_from, k.day_to, k.time_from, k.time_to, "
            "k.notes, k.wkb FROM kerb_use_rtree r JOIN kerb_use k ON k.id = r.id "
            "WHERE r.maxx >= ? AND r.minx <= ? AND r.maxy >= ? AND r.miny <= ?",
            (bbox[0], bbox[2], bbox[1], bbox[3])).fetchall()
    finally:
        con.close()
    out = KerbUse()
    for rid, source, kind, pt, sp, df, dt, tf, tt, notes, wkb in rows:
        out.restrictions.append(Restriction(int(rid), kind, pt, sp, df, dt, tf, tt, notes, shapely.from_wkb(wkb)))
        out.sources.add(source)
    return out


# -- writing (the mirror job) ------------------------------------------------------------------------------------------

def write_tables(con: sqlite3.Connection, kerb_use: dict[str, list], meta: dict[str, dict]) -> None:
    """Add the kerb use tables to a mirror being written (`kerb_lines.write_mirror`): `kerb_use` is each source's list of
    rows as `hobart_kerb_use` gives them (type, park_time, spaces, day_from, day_to, time_from, time_to, notes,
    line), `meta` its url, licence and dates."""
    con.executescript("""
        CREATE TABLE kerb_use (id INTEGER PRIMARY KEY, source TEXT, type TEXT, park_time TEXT, spaces INTEGER,
                               day_from TEXT, day_to TEXT, time_from TEXT, time_to TEXT, notes TEXT, wkb BLOB);
        CREATE VIRTUAL TABLE kerb_use_rtree USING rtree(id, minx, maxx, miny, maxy);
    """)
    con.execute("INSERT INTO meta VALUES ('kerb_use_format_version', ?)", (str(KERB_USE_FORMAT_VERSION),))
    k = 0
    for name, rows in kerb_use.items():
        m = meta.get(name, {})
        con.execute("INSERT INTO sources VALUES (?, ?, ?, ?, ?, ?)",
                    (name, m.get("url"), m.get("licence"), m.get("fetched"), m.get("modified"), len(rows)))
        for kind, pt, sp, df, dt, tf, tt, notes, line in rows:
            line = shapely.simplify(line, MIRROR_SIMPLIFY_M, preserve_topology=False)
            if line.is_empty or line.length <= 0:
                continue
            k += 1
            x0, y0, x1, y1 = line.bounds
            con.execute("INSERT INTO kerb_use VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (k, name, kind, pt, sp, df, dt, tf, tt, notes, shapely.to_wkb(line)))
            con.execute("INSERT INTO kerb_use_rtree VALUES (?, ?, ?, ?, ?)", (k, x0, x1, y0, y1))


# -- fetching (the mirror job, and development) ------------------------------------------------------------------------

def _row(attrs: dict, path) -> tuple | None:
    kind = _text(attrs.get("Type_Description"))
    if kind not in TYPES or (_text(attrs.get("Status")) or "").lower() == "removed" or len(path) < 2:
        return None
    return (kind, _text(attrs.get("Park_Time")), _spaces(attrs.get("Number_Spaces")), _text(attrs.get("Day_From")),
            _text(attrs.get("Day_To")), _text(attrs.get("Time_From")), _text(attrs.get("Time_To")),
            _text(attrs.get("Notes")), shapely.LineString([p[:2] for p in path]))


def hobart_kerb_use(bbox: tuple[float, float, float, float] | None = None, user_agent: str = "mapcreator mirror"):
    """Hobart's kerb restrictions, all of them or those meeting `bbox` (MGA55): (rows, modified), each row (type,
    park_time, spaces, day_from, day_to, time_from, time_to, notes, line) for a typed line that isn't removed (a
    multi-part line gives a row per part), and the layer's last data edit (ISO date) or None. Its FeatureServer's
    query, paged by PAGE, as Esri JSON in EPSG:28355. The council reloads the whole layer at once, so per-line edit
    dates mean nothing; the layer's own is the one kept."""
    from mapcreator.providers.councils.kerb_lines import _get

    info = _get(HOBART_KERB_USE_LAYER, {"f": "json"}, user_agent=user_agent).json()
    edited = (info.get("editingInfo") or {}).get("dataLastEditDate")
    out, offset = [], 0
    while True:
        params = {"where": "1=1", "outFields": ",".join(FIELDS), "returnGeometry": "true", "outSR": EPSG, "f": "json",
                  "resultOffset": offset, "resultRecordCount": PAGE, "orderByFields": "OBJECTID"}
        if bbox is not None:
            params |= {"geometry": json.dumps({"xmin": bbox[0], "ymin": bbox[1], "xmax": bbox[2], "ymax": bbox[3],
                                               "spatialReference": {"wkid": EPSG}}),
                       "geometryType": "esriGeometryEnvelope", "inSR": EPSG, "spatialRel": "esriSpatialRelIntersects"}
        page = _get(f"{HOBART_KERB_USE_LAYER}/query", params, user_agent=user_agent).json()
        if "error" in page or "features" not in page:
            raise RuntimeError(f"Hobart's Road Kerb Use query failed: {str(page.get('error'))[:200]}")
        for f in page["features"]:
            for path in (f.get("geometry") or {}).get("paths") or []:
                row = _row(f.get("attributes") or {}, path)
                if row is not None:
                    out.append(row)
        if not page.get("exceededTransferLimit") or not page["features"]:
            break
        offset += len(page["features"])
    import datetime as dt

    modified = (dt.datetime.fromtimestamp(edited / 1000, dt.timezone.utc).date().isoformat()
                if edited is not None else None)
    return out, modified


def live(bbox: tuple[float, float, float, float], cache_dir: Path, user_agent: str) -> KerbUse:
    """Development only (`MAPCREATOR_KERB_LINES=live`): Hobart's kerb restrictions in a box straight from ArcGIS Online,
    cached per box. A worker reads the mirror."""
    from mapcreator.providers.councils.kerb_lines import HOBART, areas_for

    if HOBART not in areas_for(bbox):
        return KerbUse()
    folder = Path(cache_dir) / "kerb_lines"
    folder.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps([round(v) for v in bbox]).encode()).hexdigest()[:16]
    f = folder / f"hobart_kerb_use_{key}.json"
    if f.exists():
        rows = json.loads(f.read_text())
    else:
        got, _ = hobart_kerb_use(bbox, user_agent)
        rows = [list(r[:8]) + [shapely.to_wkb(r[8], hex=True)] for r in got]
        f.write_text(json.dumps(rows))
    out = KerbUse()
    for r in rows:
        line = shapely.from_wkb(bytes.fromhex(r[8]))
        rid = int(hashlib.sha256(r[8].encode()).hexdigest()[:12], 16)
        out.restrictions.append(Restriction(rid, *r[:8], line))
    if out.restrictions:
        out.sources.add(HOBART_KERB_USE)
    return out
