"""The City of Melbourne's on-street parking bays and their restrictions (the kerbs and footpaths research's Q12, after
Brisbane's parking lines), read from the kerb lines' mirror as `kerb_use.Restriction`s for `core.parking`.

**What the datasets hold** (`data.melbourne.vic.gov.au`, Opendatasoft explore API v2.1, CC BY 4.0, "© City of
Melbourne"; the portal's own metadata, read 14 Dec 2026):
- "On-street Parking Bays" (`on-street-parking-bays`): 29,053 bays, each a point (a bay's middle) with its
  `roadsegmentid` and, for the 5,072 with an in-ground sensor, a `kerbsideid`. No outline, no type and no restriction.
- "On-street Parking Bay Sensors" (`on-street-parking-bay-sensors`): 6,324 sensors, each with its `kerbsideid` and
  the parking zone it's in (`zone_number`). Its live occupancy isn't used.
- "Sign plates located in each Parking zone" (`sign-plates-located-in-each-parking-zone`): 1,821 plates in 622 zones,
  each with its days ("Mon-Fri", "Sat-Sun", ...), start and finish times and a code (`restriction_display`: "MP2P"
  2 hours metered, "2P", "LZ30" loading zone 30 minutes, "QP" quarter hour, "FP1P" free 1 hour, "DP2P", "PP", "SP").
So a bay joins its restrictions bay -> sensor (`kerbsideid`) -> zone (`zone_number` is `parkingzone`) -> plates: 3,869
bays (13%) in 458 zones, almost all in the CBD, Carlton, North Melbourne and Southbank. The rest are bays whose
restriction isn't published: marked bays, never signed (Q2: from data, never from rules). The older "On-street Car
Park Bay Restrictions" (2022, by `bayid`, which no current dataset carries) isn't used.

**Bays to kerb runs** (`runs`, the mirror job). The bays are points, so the mirror chains them: bays of one road
segment within LINK_M of each other are one run along the kerb, in order along it, and the run's line passes through
their middles, half a bay past each end. The bays' spacing says how they lie (14 Dec 2026, all 29,053: the nearest
bay is 5.5-6.5 m away for 58% of them, the parallel bays, and 2.0-3.0 m for 18%, the angle bays): a run whose median
spacing is under ANGLE_SPACING_M is angle parking, at 90, 60 or 45 degrees from the kerb (`ANGLES`: a bay
BAY_ACROSS_M wide, an estimate, is that over the angle's sine along the kerb). Of the 27,054 bays in runs, 20,548
are parallel, 4,093 at 90 degrees, 1,654 at 60 and 759 at 45. A lone bay (no other within LINK_M: about 2,000) has
no direction and isn't mirrored.
Within a run, the bays of one zone are one restriction, `spaces` their count; bays with no zone take their run's
zone where all its zoned bays agree (sensors are in most, not all, of a zone's bays), and are plain marked bays where
they don't.

**The projection check** (`scripts/melbourne_bays_check.py`, 14 Dec 2026, against OSM's roads of that day). The
city publishes no kerb lines, so the kerb is the rule's (`core.kerbs.kerb_to_kerb`) and `core.parking` keeps a run's
metre within 3 m of it (`parking.SNAP_M`). In Carlton 78% of the runs' metres are (parallel 76%, angle 87%), in North
Melbourne 75%; in the CBD's grid 55% (angle 82%, parallel 52%). The CBD's misses are its wide streets that OSM maps
as one or two narrow carriageways (William, Elizabeth, La Trobe and Exhibition Streets: the bays lie 8-10 m beyond the
rule's kerb, which is itself too narrow there), so their bays aren't drawn. The parallel runs lie a median 0.7 m
inside the rule's face in the grid (their line is the bays' middles), the angle runs 0.2 m outside it.

**Plates to a restriction** (`restriction`, when read). A zone shows one panel (`core.parking` draws one per zone): of
its plates, the one that holds longest between 7 am and 7 pm on weekdays (`_primary`), a disabled plate only where
the zone has nothing else (a "DP2P" among a zone's metered plates is one bay in it, and which bay isn't said). Its
code is the type (`CODES`): metered, time-limited, loading or disabled parking, signed, its days and times on the
panel; codes the portal doesn't explain ("PP", "SP") are marked bays, unsigned. Every bay is lined (`lined`): they're
the city's marked bays.

**Where it comes from.** Not fetched by a build: the kerb lines' mirror job (`scripts/mirror_kerb_lines.py`, outside
the worker) writes it into the same SQLite file as the councils' kerb lines (`kerb_lines` in the settings,
`MAPCREATOR_KERB_LINES`): no new setting and no worker egress, though the mirror job needs the portal's host. A mirror
written before it was added has no `melbourne_bays` table: it reads as none (`read` returns None).

The mirror's tables (FORMAT_VERSION, in `meta` as `melbourne_bays_format_version`): `melbourne_bays` (id, source,
zone or NULL, spaces, angle or NULL, and the run's line as WKB in EPSG:28355, GDA94 / MGA zone 55, the region's CRS),
an R*Tree `melbourne_bays_rtree` on their boxes, and `melbourne_plates` (zone, days, start, finish, code); a row in
`sources` (`melbourne_bays`). The plates' mapping to restrictions is made when read, so changing it needs no new
mirror.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

import numpy as np
import shapely
from scipy.sparse import coo_matrix
from shapely.ops import substring
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from mapcreator.providers.base import LONLAT_CRS, Attribution
from mapcreator.providers.councils.kerb_use import KerbUse, Restriction

FORMAT_VERSION = 1
EPSG = 28355
MELBOURNE_BAYS = "melbourne_bays"
ATTRIBUTIONS = {
    MELBOURNE_BAYS: Attribution(
        dataset='"On-street Parking Bays", "On-street Parking Bay Sensors" and "Sign plates located in each Parking '
                'zone" from the City of Melbourne',
        holder="© City of Melbourne",
        licence="CC BY 4.0",
        licence_url="https://creativecommons.org/licenses/by/4.0/",
    ),
}
PORTAL = "https://data.melbourne.vic.gov.au/api/explore/v2.1/catalog/datasets"
BAYS = f"{PORTAL}/on-street-parking-bays"
SENSORS = f"{PORTAL}/on-street-parking-bay-sensors"
PLATES = f"{PORTAL}/sign-plates-located-in-each-parking-zone"
# The bays' extent (14 Dec 2026) in MGA55, and 200 m more.
AREA = (315000.0, 5808600.0, 323400.0, 5817300.0)
LINK_M = 8.0  # bays this near, on one road segment, are one run (parallel bays are 5.5-6.5 m apart)
ANGLE_SPACING_M = 4.5  # a run whose bays are closer than this is angle parking
BAY_ACROSS_M = 2.6  # an angle bay's width square to its lines (estimate; AS 2890.5's 2.4-2.6 m)
# Spacing to angle: a bay BAY_ACROSS_M wide is that over sin(angle) along the kerb (2.6 m at 90 degrees, 3.0 m at 60,
# 3.7 m at 45); the spacing is snapped to the nearest of the three, as a few centimetres in a bay's width would
# otherwise swing the angle by 15 degrees.
ANGLES = ((2.8, 90.0), (3.35, 60.0))
SPLIT_M = 12.0  # a gap this long in a run's order is two runs
MIRROR_SIMPLIFY_M = 0.02  # as the kerb lines' (`kerb_lines.MIRROR_SIMPLIFY_M`)
# Weekday daytime, for the zone's main plate (`_primary`), minutes.
DAY_FROM, DAY_TO = 7 * 60, 19 * 60
WEEKDAYS = ("mon", "tue", "wed", "thu", "fri")
DAY_ORDER = ("sun", "mon", "tue", "wed", "thu", "fri", "sat")


# -- bays to runs (the mirror job) -------------------------------------------------------------------------------------

def angle_of(spacing: float) -> float | None:
    """A run's angle from the kerb, degrees, from its bays' median spacing; None for parallel bays."""
    if spacing >= ANGLE_SPACING_M:
        return None
    for limit, angle in ANGLES:
        if spacing < limit:
            return angle
    return 45.0


def _order(xy: np.ndarray) -> np.ndarray:
    """A chain of bays in order along it: along its main axis, which a run along a kerb follows closely enough."""
    c = xy - xy.mean(axis=0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    return np.argsort(c @ vt[0])


def runs(bays: list[tuple], zone_of: dict) -> list[tuple]:
    """The bays as kerb runs (module notes): `bays` each (segment, kerbside id or None, x, y) in MGA55, `zone_of` a
    sensor's zone by kerbside id. Rows (zone or None, spaces, angle or None, line)."""
    groups = defaultdict(list)
    for seg, kid, x, y in bays:
        groups[seg].append((kid, float(x), float(y)))
    out = []
    for _, members in sorted(groups.items(), key=lambda kv: (kv[0] is None, kv[0] or 0)):
        xy = np.array([(x, y) for _, x, y in members], float)
        zones = [zone_of.get(str(k)) if k not in (None, "") else None for k, _, _ in members]
        if len(xy) < 2:
            continue
        pairs = cKDTree(xy).query_pairs(LINK_M, output_type="ndarray")
        if not len(pairs):
            continue
        g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(xy), len(xy)))
        _, label = connected_components(g, directed=False)
        for comp in np.unique(label):
            idx = np.flatnonzero(label == comp)
            if len(idx) < 2:
                continue
            idx = idx[_order(xy[idx])]
            steps = np.hypot(*np.diff(xy[idx], axis=0).T)
            for part in np.split(np.arange(len(idx)), np.flatnonzero(steps > SPLIT_M) + 1):
                if len(part) >= 2:
                    out += _run(xy[idx[part]], [zones[i] for i in idx[part]])
    return out


def _run(pts: np.ndarray, zones: list) -> list[tuple]:
    """One chain's restrictions: its line through the bays, half a bay past each end, cut where the zone changes."""
    steps = np.hypot(*np.diff(pts, axis=0).T)
    spacing = float(np.median(steps))
    angle = angle_of(spacing)
    known = {z for z in zones if z is not None}
    if len(known) == 1:
        zones = [next(iter(known))] * len(zones)
    a = pts[0] - (pts[1] - pts[0]) / max(steps[0], 1e-6) * spacing / 2
    b = pts[-1] + (pts[-1] - pts[-2]) / max(steps[-1], 1e-6) * spacing / 2
    line = shapely.LineString(np.vstack([a, pts, b]))
    at = np.concatenate([[spacing / 2], spacing / 2 + np.cumsum(steps)])  # each bay's middle along the line
    out, i = [], 0
    while i < len(zones):
        j = i
        while j < len(zones) and zones[j] == zones[i]:
            j += 1
        s0 = 0.0 if i == 0 else (at[i - 1] + at[i]) / 2
        s1 = float(line.length) if j == len(zones) else (at[j - 1] + at[j]) / 2
        piece = substring(line, s0, s1) if (s0 > 0 or s1 < line.length) else line
        if piece.geom_type == "LineString" and piece.length > 0:
            out.append((zones[i], j - i, angle, piece))
        i = j
    return out


# -- plates to a restriction (when read) -------------------------------------------------------------------------------

CODE = re.compile(r"^(MP|DP|FP)?(\d+(?:\.\d+)?)P$|^(LZ|FP)(\d+)$|^QP$")


def _code(code: str) -> tuple[str, str] | None:
    """A plate's code as (`core.parking` type, park time), or None where the portal doesn't say what it is."""
    c = (code or "").strip().upper()
    if c == "QP":
        return "roaptl", "1/4P"
    m = CODE.match(c)
    if not m:
        return None
    if m.group(2):
        kind = {"MP": "roameter", "DP": "roadis"}.get(m.group(1) or "", "roaptl")
        return kind, f"{m.group(2)}P"
    return ("roaldzn" if m.group(3) == "LZ" else "roaptl"), m.group(4)


def _days(days: str | None) -> list[str]:
    """"Mon-Fri" as ["mon", ..., "fri"]; a single day as itself."""
    parts = [p.strip().lower()[:3] for p in (days or "").split("-") if p.strip()]
    if not parts or any(p not in DAY_ORDER for p in parts):
        return []
    a, b = DAY_ORDER.index(parts[0]), DAY_ORDER.index(parts[-1])
    return [DAY_ORDER[(a + k) % 7] for k in range((b - a) % 7 + 1)]


def _minutes(t: str | None) -> int | None:
    m = re.match(r"^(\d{1,2}):(\d{2})", (t or "").strip())
    return int(m.group(1)) * 60 + int(m.group(2)) if m else None


def _clock(t: str | None) -> str | None:
    """"07:30:00" as a sign has it: "7.30am", "7pm", "12Midnight", "12Noon"."""
    v = _minutes(t)
    if v is None:
        return None
    v %= 24 * 60
    if v == 0:
        return "12Midnight"
    if v == 12 * 60:
        return "12Noon"
    h, m = divmod(v, 60)
    ap = "am" if h < 12 else "pm"
    h = h % 12 or 12
    return f"{h}{'.%02d' % m if m else ''}{ap}"


def _weekday_minutes(p: tuple) -> int:
    """How long a plate holds between DAY_FROM and DAY_TO on weekdays, all weekdays together."""
    days, start, finish, _ = p
    a, b = _minutes(start), _minutes(finish)
    if a is None or b is None:
        return 0
    if b <= a:
        b += 24 * 60
    per = max(0, min(b, DAY_TO) - max(a, DAY_FROM))
    return per * sum(d in WEEKDAYS for d in _days(days))


def _primary(plates: list[tuple]) -> tuple | None:
    """A zone's main plate (module notes): known codes only; disabled only where there's nothing else."""
    known = [p for p in plates if _code(p[3]) is not None]
    if not known:
        return None
    pool = [p for p in known if _code(p[3])[0] != "roadis"] or known
    return max(pool, key=lambda p: (_weekday_minutes(p), -(_minutes(p[1]) or 0), p[3]))


def restriction(rid: int, zone: int | None, spaces: int, angle: float | None, line: shapely.LineString,
                plates: dict) -> Restriction | None:
    """A mirrored run as a restriction: its zone's main plate where it has one (signed), else marked bays."""
    if line.is_empty or line.length <= 0:
        return None
    p = _primary(plates.get(zone, [])) if zone is not None else None
    common = {"yellow": False, "lined": True, "angle": angle}
    if p is None:
        return Restriction(int(rid), "parking", None, int(spaces), None, None, None, None,
                           f"zone {zone}" if zone is not None else None, line, signed=False, **common)
    days, start, finish, code = p
    kind, park = _code(code)
    d = _days(days)
    return Restriction(int(rid), kind, park, int(spaces), d[0].title() if d else None, d[-1].title() if d else None,
                       _clock(start), _clock(finish), f"zone {zone}, {code}", line, signed=True, **common)


# -- reading the mirror ------------------------------------------------------------------------------------------------

def in_area(bbox: tuple[float, float, float, float]) -> bool:
    x0, y0, x1, y1 = bbox
    a, b, c, d = AREA
    return x0 <= c and x1 >= a and y0 <= d and y1 >= b


def _plates(rows) -> dict:
    out = defaultdict(list)
    for zone, days, start, finish, code in rows:
        out[int(zone)].append((days, start, finish, code))
    return out


def read(path: str | Path, bbox: tuple[float, float, float, float]) -> KerbUse | None:
    """The mirror's bay runs whose boxes meet `bbox` (MGA55) as restrictions, or None where the mirror has none
    (written before they were added). The file is opened read-only and immutable."""
    uri = f"file:{Path(path).as_posix()}?mode=ro&immutable=1"
    con = sqlite3.connect(uri, uri=True)
    try:
        version = con.execute("SELECT value FROM meta WHERE key = 'melbourne_bays_format_version'").fetchone()
        if version is None:
            return None
        if int(version[0]) != FORMAT_VERSION:
            raise ValueError(f"Melbourne's bays in {path}: format {version[0]} isn't {FORMAT_VERSION}; mirror again")
        rows = con.execute(
            "SELECT b.id, b.source, b.zone, b.spaces, b.angle, b.wkb FROM melbourne_bays_rtree r "
            "JOIN melbourne_bays b ON b.id = r.id WHERE r.maxx >= ? AND r.minx <= ? AND r.maxy >= ? AND r.miny <= ?",
            (bbox[0], bbox[2], bbox[1], bbox[3])).fetchall()
        zones = sorted({int(z) for _, _, z, _, _, _ in rows if z is not None})
        marks = ",".join("?" * len(zones))
        plates = _plates(con.execute(
            f"SELECT zone, days, start, finish, code FROM melbourne_plates WHERE zone IN ({marks})",
            zones).fetchall()) if zones else {}
    finally:
        con.close()
    out = KerbUse()
    for rid, source, zone, spaces, angle, wkb in rows:
        r = restriction(rid, zone, spaces, angle, shapely.from_wkb(wkb), plates)
        if r is not None:
            out.restrictions.append(r)
            out.sources.add(source)
    return out


# -- writing (the mirror job) ------------------------------------------------------------------------------------------

def write_tables(con: sqlite3.Connection, bays: dict[str, tuple], meta: dict[str, dict]) -> None:
    """Add the bays' tables to a mirror being written (`kerb_lines.write_mirror`): `bays` is each source's (runs,
    plates) as `melbourne` gives them, `meta` its url, licence and dates."""
    con.executescript("""
        CREATE TABLE melbourne_bays (id INTEGER PRIMARY KEY, source TEXT, zone INTEGER, spaces INTEGER, angle REAL,
                                     wkb BLOB);
        CREATE VIRTUAL TABLE melbourne_bays_rtree USING rtree(id, minx, maxx, miny, maxy);
        CREATE TABLE melbourne_plates (zone INTEGER, days TEXT, start TEXT, finish TEXT, code TEXT);
        CREATE INDEX melbourne_plates_zone ON melbourne_plates (zone);
    """)
    con.execute("INSERT INTO meta VALUES ('melbourne_bays_format_version', ?)", (str(FORMAT_VERSION),))
    con.execute("INSERT INTO meta VALUES ('melbourne_bays_crs', ?)", (f"EPSG:{EPSG}",))
    k = 0
    for name, (rows, plates) in bays.items():
        m = meta.get(name, {})
        con.execute("INSERT INTO sources VALUES (?, ?, ?, ?, ?, ?)",
                    (name, m.get("url"), m.get("licence"), m.get("fetched"), m.get("modified"), len(rows)))
        for zone, spaces, angle, line in rows:
            line = shapely.simplify(line, MIRROR_SIMPLIFY_M, preserve_topology=False)
            if line.is_empty or line.length <= 0:
                continue
            k += 1
            x0, y0, x1, y1 = line.bounds
            con.execute("INSERT INTO melbourne_bays VALUES (?, ?, ?, ?, ?, ?)",
                        (k, name, zone, int(spaces), angle, shapely.to_wkb(line)))
            con.execute("INSERT INTO melbourne_bays_rtree VALUES (?, ?, ?, ?, ?)", (k, x0, x1, y0, y1))
        con.executemany("INSERT INTO melbourne_plates VALUES (?, ?, ?, ?, ?)",
                        [(int(z), d, s, f, c) for z, d, s, f, c in plates])


# -- fetching (the mirror job, and development) ------------------------------------------------------------------------

def _transformer():
    from pyproj import Transformer

    return Transformer.from_crs(LONLAT_CRS, EPSG, always_xy=True)


def bays_from_records(records: list[dict]) -> list[tuple]:
    """The bays export's records as (segment, kerbside id or None, x, y) in MGA55. The portal's WGS84 is taken as
    GDA2020 (`LONLAT_CRS`), as OSM's is, so the two meet as they do in a build."""
    keep = [r for r in records if r.get("latitude") is not None and r.get("longitude") is not None]
    if not keep:
        return []
    x, y = _transformer().transform([float(r["longitude"]) for r in keep], [float(r["latitude"]) for r in keep])
    return [(r.get("roadsegmentid"), (str(r["kerbsideid"]).strip() or None) if r.get("kerbsideid") else None,
             float(a), float(b)) for r, a, b in zip(keep, x, y)]


def zones_from_records(records: list[dict]) -> dict:
    """The sensors export's records as each kerbside id's zone."""
    out = {}
    for r in records:
        k, z = r.get("kerbsideid"), r.get("zone_number")
        if k not in (None, "") and z not in (None, ""):
            out[str(k).strip()] = int(z)
    return out


def plates_from_records(records: list[dict]) -> list[tuple]:
    """The plates export's records as (zone, days, start, finish, code)."""
    return [(int(r["parkingzone"]), r.get("restriction_days"), r.get("time_restrictions_start"),
             r.get("time_restrictions_finish"), (r.get("restriction_display") or "").strip())
            for r in records if r.get("parkingzone") not in (None, "")]


def melbourne(user_agent: str = "mapcreator mirror"):
    """The City of Melbourne's bays as runs, and its zones' plates: ((runs, plates), modified), each run (zone or None,
    spaces, angle or None, line in MGA55), and the latest of the three datasets' last change (ISO date) or None. Each
    dataset's JSON export in one request (about 29,000 bays)."""
    from mapcreator.providers.councils.kerb_lines import _get

    modified = []
    for url in (BAYS, SENSORS, PLATES):
        info = _get(url, user_agent=user_agent).json()
        m = (((info.get("metas") or {}).get("default") or {}).get("modified") or "")[:10]
        if m:
            modified.append(m)
    bays = bays_from_records(_get(f"{BAYS}/exports/json", {
        "select": "roadsegmentid,kerbsideid,latitude,longitude"}, timeout=600.0, user_agent=user_agent).json())
    zones = zones_from_records(_get(f"{SENSORS}/exports/json", {"select": "kerbsideid,zone_number"}, timeout=600.0,
                                    user_agent=user_agent).json())
    plates = plates_from_records(_get(f"{PLATES}/exports/json", timeout=600.0, user_agent=user_agent).json())
    return (runs(bays, zones), plates), (max(modified) if modified else None)


def live(bbox: tuple[float, float, float, float], cache_dir: Path, user_agent: str) -> KerbUse:
    """Development only (`MAPCREATOR_KERB_LINES=live`): Melbourne's bays in a box from the portal, all of them fetched
    once and cached (a run can't be made from a box's bays alone). A worker reads the mirror."""
    out = KerbUse()
    if not in_area(bbox):
        return out
    folder = Path(cache_dir) / "kerb_lines"
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / "melbourne_bays.json"
    if f.exists():
        got = json.loads(f.read_text())
    else:
        (rows, plates), _ = melbourne(user_agent)
        got = {"runs": [[z, n, a, shapely.to_wkb(ln, hex=True)] for z, n, a, ln in rows],
               "plates": [list(p) for p in plates]}
        f.write_text(json.dumps(got))
    plates = _plates(got["plates"])
    box = shapely.box(*bbox)
    for z, n, a, h in got["runs"]:
        line = shapely.from_wkb(bytes.fromhex(h))
        if not line.intersects(box):
            continue
        rid = int(hashlib.sha256(h.encode()).hexdigest()[:12], 16)
        r = restriction(rid, z, n, a, line, plates)
        if r is not None:
            out.restrictions.append(r)
    if out.restrictions:
        out.sources.add(MELBOURNE_BAYS)
    return out
