"""Brisbane City Council's parking lines (the kerbs and footpaths research's Q12, after phase 3b), read from the kerb
lines' mirror: the painted no-stopping lines and parking bays along Brisbane's kerbs, as `kerb_use.Restriction`s for
`core.parking`.

**What the dataset holds.** "Parking — Line locations" (`data.brisbane.qld.gov.au`, dataset `parking-line-locations`,
CC BY 4.0, attribution "© Brisbane City Council", the portal's own metadata, read 13 Dec 2026; refreshed monthly,
last 19 Nov 2026): 53,829 lines city-wide, each a length of painted marking with `pavementmarkingsubtype` (19 values,
`MARKINGS`), `markingcolour` (Yellow, White), `parkingrestrictiontype`, `assetlifecycle` (In Service, Disposal
Complete, Preliminary) and `pavementlinelength`, in WGS84. It is the paint, not the signs: it says where a kerb is
yellow-lined or marked for bays, and nothing about time limits, days or hours. So no Brisbane zone gets a sign
(`signed` False): Q2's rule, from data and never from rules. Its `pavementlinelength` often differs from its geometry's
length (11.5 m against 2.7 m on one Adelaide Street line), so, as with Hobart's sketched layer, `core.parking`
projects each line onto the kerb as built by station and never draws it where it lies.

**The projection check** (Q12; `scripts/parking_lines_check.py`, 13 Dec 2026). Brisbane publishes no kerb lines, so
the kerb is the rule's (`core.kerbs.kerb_to_kerb`). In the CBD, Paddington and West End (2,053 lines of the
markings below, 53,821 one-metre samples, against OSM's roads of that day), 78% of samples lie 2.5-15 m out from an
OSM road running within 45 degrees, and of those 84.4% are within 3 m of the rule's kerb face (`parking.SNAP_M`;
Hobart's Road Kerb Use was 86.5% within 3 m of the council's own Top of Kerb) and 96.2% within 4 m. The lines lie a
median 1.0 m inside the rule's face: no-stopping lines 0.6 m (they're in the channel), parallel bays' corner marks
1.6 m (they're at the bays' outer edge). `docs/known-issues.md`, "Parking restrictions (phase 3b)".

**What becomes what** (`MARKINGS`): a yellow no-stopping line is a yellow-lined no-stopping zone; parallel bays
(corner marks or broken lines) are lined `parking` zones, as are the accessible and motorcycle bays (`roadis`,
`roamp`); angle bays are angle `parking` (45 degrees, an estimate), and the angled accessible bays 90 degrees (an
estimate); the angled motorcycle bays get parallel marks, as their parallel ones do (drawn 5 m deep at 90 degrees
they reached across the parking lane into the traffic lane on Given Terrace, in game 13 Dec 2026); loading zones, bus bays, taxi ranks, mail zones and special purpose zones are zones that keep
OSM's bays off their kerb but aren't drawn (their yellow marks' layout isn't known here). Edge and continuity lines
(road edges, not parking), unspecified zones and centre-of-road parking aren't kerb restrictions and aren't mirrored.

**Where it comes from.** Not fetched by a build: the kerb lines' mirror job (`scripts/mirror_kerb_lines.py`, outside
the worker) writes it into the same SQLite file as the councils' kerb lines (`kerb_lines` in the settings,
`MAPCREATOR_KERB_LINES`): no new setting and no worker egress, though the mirror job needs the portal's host. A mirror
written before it was added has no `parking_lines` table: it reads as none (`read` returns None).

The mirror's tables (FORMAT_VERSION, in `meta` as `parking_lines_format_version`): `parking_lines` (id, source,
marking: the subtype as the portal names it, colour, and the line as WKB in EPSG:28356, GDA94 / MGA zone 56, the
region's CRS) and an R*Tree `parking_lines_rtree` on their boxes; a row in `sources` (`brisbane_parking_lines`). The
mapping to restrictions is made when read, so changing it needs no new mirror.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import numpy as np
import shapely

from mapcreator.providers.base import LONLAT_CRS, Attribution
from mapcreator.providers.councils.kerb_use import KerbUse, Restriction

FORMAT_VERSION = 1
EPSG = 28356
BRISBANE_PARKING_LINES = "brisbane_parking_lines"
ATTRIBUTIONS = {
    BRISBANE_PARKING_LINES: Attribution(
        dataset='"Parking — Line locations" from Brisbane City Council',
        holder="© Brisbane City Council",
        licence="CC BY 4.0",
        licence_url="https://creativecommons.org/licenses/by/4.0/",
    ),
}
PORTAL = "https://data.brisbane.qld.gov.au/api/explore/v2.1/catalog/datasets/parking-line-locations"
EXPORT = f"{PORTAL}/exports/geojson"
FIELDS = ("objectid", "pavementmarkingsubtype", "markingcolour", "assetlifecycle")
IN_SERVICE = "In Service"
# The dataset's extent (the portal's bbox, 13 Dec 2026) in MGA56, and 200 m more.
AREA = (480700.0, 6940200.0, 519300.0, 6982000.0)
MIRROR_SIMPLIFY_M = 0.02  # as the kerb lines' (`kerb_lines.MIRROR_SIMPLIFY_M`)
ANGLE_DEG = 45.0  # angle bays' lines, degrees from the kerb (an estimate: the dataset doesn't say)
SQUARE_DEG = 90.0  # the angled accessible bays (an estimate)

# The portal's `pavementmarkingsubtype` (13 Dec 2026) -> (`core.parking` type, yellow, lined, angle). Not listed: not a
# kerb restriction (Continuous Edge Line, Continuity Line, Unspecified Zone, Centre Parking Bays - *), not mirrored.
MARKINGS = {
    "No Stopping Line": ("roanostd", None, False, None),  # yellow where its colour is
    "Parallel Parking Bays - Corner Marking": ("parking", False, True, None),
    "Parallel Parking Bays - Broken Lines": ("parking", False, True, None),
    "Angle Parking Bays": ("parking", False, True, ANGLE_DEG),
    "Accessible Parking Bays - Parallel": ("roadis", False, True, None),
    "Accessible Parking Bays - Angled": ("roadis", False, True, SQUARE_DEG),
    "Motorcycle Parking Bays - Parallel": ("roamp", False, True, None),
    "Motorcycle Parking Bays - Angled": ("roamp", False, True, None),  # parallel marks: car-deep lines reach the lane
    "Loading Zone": ("roaldzn", False, False, None),
    "Bus Bay - Edge Line": ("roabuszon", False, False, None),
    "Bus Bay - No Edge Line": ("roabuszon", False, False, None),
    "Taxi Rank": ("roataxi", False, False, None),
    "Mail Zone": ("roaothp", False, False, None),
    "Special Purpose Zone": ("roaothp", False, False, None),
}


def in_area(bbox: tuple[float, float, float, float]) -> bool:
    x0, y0, x1, y1 = bbox
    a, b, c, d = AREA
    return x0 <= c and x1 >= a and y0 <= d and y1 >= b


def restriction(rid: int, marking: str, colour: str | None, line: shapely.LineString) -> Restriction | None:
    """A mirrored line as a restriction (`MARKINGS`), or None where it isn't one. Never signed: the dataset is paint."""
    m = MARKINGS.get(marking)
    if m is None or line.is_empty or line.length <= 0:
        return None
    kind, yellow, lined, angle = m
    if yellow is None:
        yellow = (colour or "").strip().lower() == "yellow"
    return Restriction(int(rid), kind, None, None, None, None, None, None, f"{marking}, {colour or 'no colour'}", line,
                       yellow=yellow, lined=lined, signed=False, angle=angle)


# -- reading the mirror ------------------------------------------------------------------------------------------------

def read(path: str | Path, bbox: tuple[float, float, float, float]) -> KerbUse | None:
    """The mirror's parking lines whose boxes meet `bbox` (MGA56) as restrictions, or None where the mirror has none
    (written before they were added). The file is opened read-only and immutable."""
    uri = f"file:{Path(path).as_posix()}?mode=ro&immutable=1"
    con = sqlite3.connect(uri, uri=True)
    try:
        version = con.execute("SELECT value FROM meta WHERE key = 'parking_lines_format_version'").fetchone()
        if version is None:
            return None
        if int(version[0]) != FORMAT_VERSION:
            raise ValueError(f"parking lines in {path}: format {version[0]} isn't {FORMAT_VERSION}; mirror again")
        rows = con.execute(
            "SELECT p.id, p.source, p.marking, p.colour, p.wkb FROM parking_lines_rtree r "
            "JOIN parking_lines p ON p.id = r.id WHERE r.maxx >= ? AND r.minx <= ? AND r.maxy >= ? AND r.miny <= ?",
            (bbox[0], bbox[2], bbox[1], bbox[3])).fetchall()
    finally:
        con.close()
    out = KerbUse()
    for rid, source, marking, colour, wkb in rows:
        r = restriction(rid, marking, colour, shapely.from_wkb(wkb))
        if r is not None:
            out.restrictions.append(r)
            out.sources.add(source)
    return out


# -- writing (the mirror job) ------------------------------------------------------------------------------------------

def write_tables(con: sqlite3.Connection, lines: dict[str, list], meta: dict[str, dict]) -> None:
    """Add the parking lines' tables to a mirror being written (`kerb_lines.write_mirror`): `lines` is each source's
    list of (marking, colour, line in MGA56) rows as `brisbane_lines` gives them, `meta` its url, licence and dates."""
    con.executescript("""
        CREATE TABLE parking_lines (id INTEGER PRIMARY KEY, source TEXT, marking TEXT, colour TEXT, wkb BLOB);
        CREATE VIRTUAL TABLE parking_lines_rtree USING rtree(id, minx, maxx, miny, maxy);
    """)
    con.execute("INSERT INTO meta VALUES ('parking_lines_format_version', ?)", (str(FORMAT_VERSION),))
    con.execute("INSERT INTO meta VALUES ('parking_lines_crs', ?)", (f"EPSG:{EPSG}",))
    k = 0
    for name, rows in lines.items():
        m = meta.get(name, {})
        con.execute("INSERT INTO sources VALUES (?, ?, ?, ?, ?, ?)",
                    (name, m.get("url"), m.get("licence"), m.get("fetched"), m.get("modified"), len(rows)))
        for marking, colour, line in rows:
            if marking not in MARKINGS:
                continue
            line = shapely.simplify(line, MIRROR_SIMPLIFY_M, preserve_topology=False)
            if line.is_empty or line.length <= 0:
                continue
            k += 1
            x0, y0, x1, y1 = line.bounds
            con.execute("INSERT INTO parking_lines VALUES (?, ?, ?, ?, ?)",
                        (k, name, marking, colour, shapely.to_wkb(line)))
            con.execute("INSERT INTO parking_lines_rtree VALUES (?, ?, ?, ?, ?)", (k, x0, x1, y0, y1))


# -- fetching (the mirror job, and development) ------------------------------------------------------------------------

def _transformer(inverse: bool = False):
    from pyproj import Transformer

    return (Transformer.from_crs(EPSG, LONLAT_CRS, always_xy=True) if inverse
            else Transformer.from_crs(LONLAT_CRS, EPSG, always_xy=True))


def rows_from_geojson(collection: dict) -> list[tuple]:
    """The portal's GeoJSON export as rows (marking, colour, line in MGA56): in-service lines of a kerb marking
    (`MARKINGS`), a row per part of a multi-part line. The portal's WGS84 is taken as GDA2020 (`LONLAT_CRS`), as OSM's
    is, so the two meet as they do in a build."""
    to = _transformer()
    out = []
    for f in collection.get("features") or []:
        p, g = f.get("properties") or {}, f.get("geometry")
        marking = (p.get("pavementmarkingsubtype") or "").strip()
        if not g or marking not in MARKINGS:
            continue
        life = (p.get("assetlifecycle") or "").strip()
        if life and life != IN_SERVICE:
            continue
        for part in shapely.get_parts(shapely.from_geojson(json.dumps(g))):
            c = shapely.get_coordinates(part)
            if part.geom_type != "LineString" or len(c) < 2:
                continue
            x, y = to.transform(c[:, 0], c[:, 1])
            out.append((marking, (p.get("markingcolour") or "").strip() or None,
                        shapely.LineString(np.column_stack([x, y]))))
    return out


def _where(bbox: tuple[float, float, float, float] | None) -> str:
    where = f"assetlifecycle = '{IN_SERVICE}'"
    if bbox is None:
        return where
    lon, lat = _transformer(inverse=True).transform([bbox[0], bbox[2]], [bbox[1], bbox[3]])
    return f"{where} AND in_bbox(geo_point_2d, {min(lat):.6f}, {min(lon):.6f}, {max(lat):.6f}, {max(lon):.6f})"


def brisbane_lines(bbox: tuple[float, float, float, float] | None = None, user_agent: str = "mapcreator mirror"):
    """Brisbane's in-service kerb markings, all of them or those whose middle lies in `bbox` (MGA56): (rows,
    modified), each row (marking, colour, line in MGA56), and the dataset's last change (ISO date) or None. The
    portal's GeoJSON export in one request (about 50,000 lines)."""
    from mapcreator.providers.councils.kerb_lines import _get

    info = _get(PORTAL, user_agent=user_agent).json()
    modified = (((info.get("metas") or {}).get("default") or {}).get("modified") or "")[:10] or None
    got = _get(EXPORT, {"select": ",".join(FIELDS), "where": _where(bbox)}, timeout=600.0,
               user_agent=user_agent).json()
    return rows_from_geojson(got), modified


def live(bbox: tuple[float, float, float, float], cache_dir: Path, user_agent: str) -> KerbUse:
    """Development only (`MAPCREATOR_KERB_LINES=live`): Brisbane's parking lines in a box straight from the portal,
    cached per box. A worker reads the mirror."""
    out = KerbUse()
    if not in_area(bbox):
        return out
    folder = Path(cache_dir) / "kerb_lines"
    folder.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps([round(v) for v in bbox]).encode()).hexdigest()[:16]
    f = folder / f"brisbane_parking_lines_{key}.json"
    if f.exists():
        rows = json.loads(f.read_text())
    else:
        got, _ = brisbane_lines(bbox, user_agent)
        rows = [[m, c, shapely.to_wkb(ln, hex=True)] for m, c, ln in got]
        f.write_text(json.dumps(rows))
    for m, c, h in rows:
        rid = int(hashlib.sha256(h.encode()).hexdigest()[:12], 16)
        r = restriction(rid, m, c, shapely.from_wkb(bytes.fromhex(h)))
        if r is not None:
            out.restrictions.append(r)
    if out.restrictions:
        out.sources.add(BRISBANE_PARKING_LINES)
    return out
