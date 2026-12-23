"""The City of Sydney's accessible parking bays, read from the kerb lines' mirror as `kerb_use.Restriction`s for
`core.parking`: the one kind of on-street bay the city publishes one by one.

**What the dataset holds.** "Mobility parking" (`data.cityofsydney.nsw.gov.au`; layer 1 of
`services1.arcgis.com/cNVyNtjGVZybOQWZ/arcgis/rest/services/Mobility_parking/FeatureServer`; CC BY 4.0, the item's `licenseInfo`, its credit line "Copyright City of Sydney", read 22 Dec 2026): 365 points in EPSG:28356, each the
bays at one place, with the `Street`, the `SideOfStreet`, the `NumberParkingSpaces`, their size and angle and the sign's
words (`SignText`, empty on 160), audited from 2017 to 2026.

**What it doesn't.** The city publishes no other kerb restriction: its parking meters are an app without open data, and
its permit areas, ticket rates and free 15-minute areas are districts, which don't say what any length of kerb is. So a
Sydney street gets its accessible bays and nothing else (Q2: from data, never from rules).

**Points to lengths of kerb** (`bays`, the mirror job). A point has no direction, so each takes its street's from the
city's own "Road names" lines (layer 0 of `.../Road_names/FeatureServer`, CC BY 4.0, the same organisation): the nearest
point of the street of that name, within ROAD_M. The bays are a line through the point, along the street, as long as
they are: `ParkingSpaceLength` is one bay's on some rows and all of theirs on others, which its size tells apart
(`_along`). On 22 Dec 2026 the points lie a median 6.0 m from their street's line (a parking lane's middle), and 332 of
349 on the side the row says. A point on the other side, or whose street isn't found, isn't mirrored: one of the two is
wrong, and which isn't known.

**What becomes what** (`restriction`): a lined `roadis` zone (`core.parking`), signed as disabled parking, with a time
limit and hours where the sign's words are only those ("4P Mobility Parking Only 8am-10pm"); any wordier sign (a loading
zone by day, a rear-to-kerb rule) keeps the plain panel.

**Where it comes from.** Not fetched by a build: the kerb lines' mirror job (`scripts/mirror_kerb_lines.py`) writes it
into the same SQLite file as the councils' kerb lines (`kerb_lines` in the settings), from the ArcGIS host the job
already reads. A mirror written before it was added has no `sydney_bays` table: it reads as none (`read` returns None).

The mirror's tables (FORMAT_VERSION, in `meta` as `sydney_bays_format_version`): `sydney_bays` (id, source, spaces,
angle or NULL, the sign's words, and the line as WKB in EPSG:28356) and an R*Tree `sydney_bays_rtree`; a row in `sources`
(`sydney_bays`). The sign's words are read when a build reads them, so changing that needs no new mirror.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

import shapely

from mapcreator.providers.base import Attribution
from mapcreator.providers.councils.kerb_use import KerbUse, Restriction

FORMAT_VERSION = 1
EPSG = 28356
SYDNEY_BAYS = "sydney_bays"
ATTRIBUTIONS = {
    SYDNEY_BAYS: Attribution(
        dataset='"Mobility parking" and "Road names" from the City of Sydney',
        holder="© City of Sydney",
        licence="CC BY 4.0",
        licence_url="https://creativecommons.org/licenses/by/4.0/",
    ),
}
SERVICES = "https://services1.arcgis.com/cNVyNtjGVZybOQWZ/arcgis/rest/services"
BAYS = f"{SERVICES}/Mobility_parking/FeatureServer/1"
ROADS = f"{SERVICES}/Road_names/FeatureServer/0"
PAGE = 2000  # the layers' maxRecordCount
# The points' extent (22 Dec 2026) in MGA56, and 200 m more.
AREA = (331000.0, 6244800.0, 336700.0, 6252800.0)
ROAD_M = 20.0  # a point further than this from its street's line isn't placed (95% are within 11 m)
TANGENT_M = 2.0  # the street's direction is taken over this either side of the nearest point
LENGTH_M, LEAST_LENGTH_M = 6.0, 4.5  # a parallel bay's length where none is given, and the least one could be
WIDTH_M, LEAST_WIDTH_M = 2.6, 2.0  # and an angle bay's width
SIDES = {"east": (1, 0), "west": (-1, 0), "north": (0, 1), "south": (0, -1)}

PLAIN = re.compile(r"^(?:(\d+)\s*P\b\s*)?(?:mobility|disability)\s+parking(?:\s+space)?(?:\s+only)?\s*"
                   r"(?:(\d{1,2}(?:\.\d\d)?[ap]m)\s*(?:-|to)\s*(\d{1,2}(?:\.\d\d)?[ap]m))?$", re.I)


# -- points to lengths of kerb (the mirror job) ------------------------------------------------------------------------

def _angle(v) -> float | None:
    """A row's `ParkingSpaceAngle` ("Parallel", "90-degree", "60 rear to kerb") in degrees from the kerb, None for
    parallel bays."""
    m = re.match(r"\s*(\d+)", str(v or ""))
    return float(m.group(1)) if m and 0 < int(m.group(1)) <= 90 else None


def _along(spaces: int, size, usual: float, least: float) -> float:
    """How far `spaces` bays reach, from a row's `size`: all of theirs where each would still be `least` long, one's
    where not, and `usual` each where the row has none."""
    size = float(size or 0)
    if size < least:
        return spaces * usual
    return size if size / spaces >= least else spaces * size


def _side(v) -> tuple[int, int] | None:
    return SIDES.get(str(v or "").strip().lower().removesuffix("side"))


def bays(points: list[tuple], roads: list[tuple]) -> list[tuple]:
    """The bays as lengths of kerb (module notes): `points` each (attributes, x, y), `roads` each (name, line), in
    EPSG:28356. Rows (spaces, angle or None, sign text or None, line)."""
    named = defaultdict(list)
    for name, line in roads:
        named[str(name or "").strip().lower()].append(line)
    out = []
    for a, x, y in points:
        lines, side = named.get(str(a.get("Street") or "").strip().lower()), _side(a.get("SideOfStreet"))
        if not lines or side is None:
            continue
        p = shapely.Point(x, y)
        road = min(lines, key=p.distance)
        at = road.project(p)
        near = road.interpolate(at)
        if p.distance(near) > ROAD_M or (x - near.x) * side[0] + (y - near.y) * side[1] <= 0:
            continue
        b, c = road.interpolate(max(at - TANGENT_M, 0.0)), road.interpolate(min(at + TANGENT_M, road.length))
        norm = math.hypot(c.x - b.x, c.y - b.y)
        if norm <= 0:
            continue
        spaces, angle = max(int(a.get("NumberParkingSpaces") or 1), 1), _angle(a.get("ParkingSpaceAngle"))
        if angle is None:
            reach = _along(spaces, a.get("ParkingSpaceLength"), LENGTH_M, LEAST_LENGTH_M)
        else:
            reach = _along(spaces, a.get("ParkingSpaceWidth"), WIDTH_M, LEAST_WIDTH_M) / math.sin(math.radians(angle))
        dx, dy = (c.x - b.x) / norm * reach / 2, (c.y - b.y) / norm * reach / 2
        text = " ".join(str(a.get("SignText") or "").split()) or None
        out.append((spaces, angle, text, shapely.LineString([(x - dx, y - dy), (x + dx, y + dy)])))
    return out


def restriction(rid: int, spaces: int, angle: float | None, text: str | None, line: shapely.LineString) -> Restriction:
    """A mirrored row as a restriction (module notes)."""
    m = PLAIN.match(text or "")
    limit, start, finish = m.groups() if m else (None, None, None)
    return Restriction(int(rid), "roadis", f"{limit}P" if limit else None, int(spaces), None, None,
                       start.lower() if start else None, finish.lower() if finish else None, text, line,
                       yellow=False, lined=True, signed=True, angle=angle)


# -- reading the mirror ------------------------------------------------------------------------------------------------

def in_area(bbox: tuple[float, float, float, float]) -> bool:
    x0, y0, x1, y1 = bbox
    a, b, c, d = AREA
    return x0 <= c and x1 >= a and y0 <= d and y1 >= b


def read(path: str | Path, bbox: tuple[float, float, float, float]) -> KerbUse | None:
    """The mirror's bays whose boxes meet `bbox` (MGA56) as restrictions, or None where the mirror has none (written
    before they were added). The file is opened read-only and immutable."""
    uri = f"file:{Path(path).as_posix()}?mode=ro&immutable=1"
    con = sqlite3.connect(uri, uri=True)
    try:
        version = con.execute("SELECT value FROM meta WHERE key = 'sydney_bays_format_version'").fetchone()
        if version is None:
            return None
        if int(version[0]) != FORMAT_VERSION:
            raise ValueError(f"Sydney's bays in {path}: format {version[0]} isn't {FORMAT_VERSION}; mirror again")
        rows = con.execute(
            "SELECT b.id, b.source, b.spaces, b.angle, b.sign, b.wkb FROM sydney_bays_rtree r "
            "JOIN sydney_bays b ON b.id = r.id WHERE r.maxx >= ? AND r.minx <= ? AND r.maxy >= ? AND r.miny <= ?",
            (bbox[0], bbox[2], bbox[1], bbox[3])).fetchall()
    finally:
        con.close()
    out = KerbUse()
    for rid, source, spaces, angle, sign, wkb in rows:
        out.restrictions.append(restriction(rid, spaces, angle, sign, shapely.from_wkb(wkb)))
        out.sources.add(source)
    return out


# -- writing (the mirror job) ------------------------------------------------------------------------------------------

def write_tables(con: sqlite3.Connection, rows: dict[str, list], meta: dict[str, dict]) -> None:
    """Add the bays' tables to a mirror being written (`kerb_lines.write_mirror`): `rows` is each source's rows as
    `bays` gives them, `meta` its url, licence and dates."""
    con.executescript("""
        CREATE TABLE sydney_bays (id INTEGER PRIMARY KEY, source TEXT, spaces INTEGER, angle REAL, sign TEXT, wkb BLOB);
        CREATE VIRTUAL TABLE sydney_bays_rtree USING rtree(id, minx, maxx, miny, maxy);
    """)
    con.execute("INSERT INTO meta VALUES ('sydney_bays_format_version', ?)", (str(FORMAT_VERSION),))
    con.execute("INSERT INTO meta VALUES ('sydney_bays_crs', ?)", (f"EPSG:{EPSG}",))
    k = 0
    for name, items in rows.items():
        m = meta.get(name, {})
        con.execute("INSERT INTO sources VALUES (?, ?, ?, ?, ?, ?)",
                    (name, m.get("url"), m.get("licence"), m.get("fetched"), m.get("modified"), len(items)))
        for spaces, angle, sign, line in items:
            k += 1
            x0, y0, x1, y1 = line.bounds
            con.execute("INSERT INTO sydney_bays VALUES (?, ?, ?, ?, ?, ?)",
                        (k, name, spaces, angle, sign, shapely.to_wkb(line)))
            con.execute("INSERT INTO sydney_bays_rtree VALUES (?, ?, ?, ?, ?)", (k, x0, x1, y0, y1))


# -- fetching (the mirror job, and development) ------------------------------------------------------------------------

def _query(layer: str, fields: str, user_agent: str) -> list[dict]:
    """A layer's features as Esri JSON in EPSG:28356, all of them, paged by PAGE."""
    from mapcreator.providers.councils.kerb_lines import _get

    out: list[dict] = []
    while True:
        page = _get(f"{layer}/query", {
            "where": "1=1", "outFields": fields, "returnGeometry": "true", "outSR": EPSG, "f": "json",
            "resultOffset": len(out), "resultRecordCount": PAGE, "orderByFields": "OBJECTID"},
            user_agent=user_agent).json()
        if "error" in page or "features" not in page:
            raise RuntimeError(f"Sydney's {layer.split('/')[-3]} query failed: {str(page.get('error'))[:200]}")
        out += page["features"]
        if not page.get("exceededTransferLimit") or not page["features"]:
            return out


def sydney(user_agent: str = "mapcreator mirror"):
    """The city's accessible bays as lengths of kerb, and the layer's last edit: (rows, modified), rows as `bays` gives
    them, modified an ISO date or None."""
    from mapcreator.providers.councils.kerb_lines import _get

    stamp = (_get(BAYS, {"f": "json"}, user_agent=user_agent).json().get("editingInfo") or {}).get("dataLastEditDate")
    points = [(f["attributes"], float(f["geometry"]["x"]), float(f["geometry"]["y"]))
              for f in _query(BAYS, "Street,SideOfStreet,NumberParkingSpaces,ParkingSpaceWidth,ParkingSpaceLength,"
                                    "ParkingSpaceAngle,SignText", user_agent)
              if (f.get("geometry") or {}).get("x") is not None]
    roads = [((f.get("attributes") or {}).get("Name"), shapely.LineString(path))
             for f in _query(ROADS, "Name", user_agent) for path in (f.get("geometry") or {}).get("paths") or []
             if len(path) >= 2]
    modified = dt.datetime.fromtimestamp(stamp / 1000, dt.timezone.utc).date().isoformat() if stamp else None
    return bays(points, roads), modified


def live(bbox: tuple[float, float, float, float], cache_dir: Path, user_agent: str) -> KerbUse:
    """Development only (`MAPCREATOR_KERB_LINES=live`): the bays in a box from the city's layers, all of them fetched
    once and cached. A worker reads the mirror."""
    out = KerbUse()
    if not in_area(bbox):
        return out
    folder = Path(cache_dir) / "kerb_lines"
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / "sydney_bays.json"
    if f.exists():
        got = json.loads(f.read_text())
    else:
        got = [[n, a, t, shapely.to_wkb(ln, hex=True)] for n, a, t, ln in sydney(user_agent)[0]]
        f.write_text(json.dumps(got))
    box = shapely.box(*bbox)
    for k, (n, a, t, h) in enumerate(got, 1):
        line = shapely.from_wkb(bytes.fromhex(h))
        if line.intersects(box):
            out.restrictions.append(restriction(k, n, a, t, line))
    if out.restrictions:
        out.sources.add(SYDNEY_BAYS)
    return out
