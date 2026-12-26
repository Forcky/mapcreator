"""Waverley Council's kerbs and parking (Bondi, Bronte, Tamarama, Bondi Junction), read from the kerb lines' mirror:
the kerb lines as `kerb_lines` for `core.kerbs`, and what may park along them as `kerb_use.Restriction`s for
`core.parking`.

**What the dataset holds.** "On street car parking bays v2" in "Waverley Council Data" on Transport for NSW's Open Data
Hub (release of 21 May 2021; the dataset's page says "Creative Commons Attribution", and the hub's licence page CC BY 4.0
unless stated otherwise, read 26 Dec 2026): a zipped shapefile of 9,996 lines in EPSG:28356 that follow the council's
kerbs end to end, 270 km of them. 2,373 are the lengths with parking (`ParkData` "available parking data"), each with its
signs' words (`Rules`: "P120 8am-10pm, allowed permit holders area 4"), and how many spaces it has by kind (`Paid`,
`PaidPermit`: at a meter). The rest are the kerb "in or outside of an intersection": their `Rules` all say "No parking",
which isn't a sign, so they're kerbs and nothing more.

**How good the lines are.** The council's 1,979 kerb ramps, surveyed as points in the same release, lie a median 0.68 m
from the nearest line (90% within 1.0 m), and 0.3% of the points along the lines in Bondi and Bronte fall inside a land
parcel (26 Dec 2026). The seven lines of parking down the middle of a road (`Side` "CENTRE") aren't a roadside kerb and
aren't mirrored.

**Words to a restriction** (`restriction`, when read). The words are the signs' panels one after another: of those with a
meaning here (`KINDS`), the one that holds longest between 7 am and 7 pm on weekdays is shown, the first of equals, as
Melbourne's plates are. Panels for permit holders and car share are exceptions, not restrictions. An "unrestricted"
length has no sign and gets nothing, as do a mail zone, coaches and words that say none of these. **Which bays are
marked isn't said**, so only the ones that nearly always are get lines: at a meter, accessible, and angle bays. A length
whose spaces are under ANGLE_SPACING_M apart is angle parking, at the angle that spacing makes (`melbourne_bays`'s rule).

**It's from May 2021.** Signs and kerbs changed since then are drawn as they were.

**Where it comes from.** Not fetched by a build: the kerb lines' mirror job (`scripts/mirror_kerb_lines.py`) writes it
into the councils' SQLite file (`kerb_lines` in the settings), the kerbs among the other councils' (`lines`), the
parking in `waverley_bays` (id, source, rules, spaces, paid, and the line as WKB in EPSG:28356) with an R*Tree. A
mirror from before it was added has neither: kerbs then come from the rule, and there's no parking.
"""

from __future__ import annotations

import io
import re
import sqlite3
import struct
import zipfile
from pathlib import Path

import shapely

from mapcreator.providers.base import Attribution
from mapcreator.providers.councils.kerb_use import KerbUse, Restriction
from mapcreator.providers.councils.melbourne_bays import ANGLE_SPACING_M, angle_of

FORMAT_VERSION = 1
EPSG = 28356
WAVERLEY = "waverley"
ATTRIBUTION = Attribution(
    dataset='"Waverley Council Data" (on-street parking bays and kerbs, May 2021)',
    holder="© Waverley Council",
    licence="CC BY 4.0",
    licence_url="https://creativecommons.org/licenses/by/4.0/",
)
ATTRIBUTIONS = {WAVERLEY: ATTRIBUTION}
PAGE = "https://opendata.transport.nsw.gov.au/data/dataset/waverley-council-data"
CATALOGUE = "https://opendata.transport.nsw.gov.au/data/api/3/action/package_show"  # CKAN's, with the zip's address
DATASET, RESOURCE = "waverley-council-data", "On street car parking bays v2"
RELEASED = "2021-05-21"
# The lines' extent in MGA56, and 200 m more.
AREA = (337100.0, 6246200.0, 341700.0, 6252600.0)
MAX_UNZIPPED = 100_000_000  # bytes: the shapefile is about 5 MB

# -- words to a restriction --------------------------------------------------------------------------------------------

# What a panel begins with, and its type (`kerb_use.TYPES`); a limit ("P120") is `_LIMIT`'s.
KINDS = (("no stopping", "roanostd"), ("no parking", "roanoprk"), ("loading zone", "roaldzn"), ("truck zone", "roaldzn"),
         ("bus zone", "roabuszon"), ("bus stop", "roabus"), ("taxi zone", "roataxi"), ("mobility parking", "roadis"),
         ("clearway", "roaclwy"))
_LIMIT = re.compile(r"^p(\d+)\b", re.I)
_AREA_NAME = re.compile(r"^[a-z ]*\bparking area\s+(?=p\d)", re.I)  # "bondi beach parking area P240 7am-7pm"
_MOTORBIKES = re.compile(r"\bmotor\s?(?:bikes?|cycles?)\s+only\b", re.I)
_HOURS = re.compile(r"(\d{1,2}(?:\.\d\d)?[ap]m)\s*-\s*(\d{1,2}(?:\.\d\d)?[ap]m)", re.I)
_DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
_DAY_SPAN = re.compile(rf"\b({'|'.join(_DAYS)})(?:-({'|'.join(_DAYS)}))?\b", re.I)
WORKING = (7.0, 19.0)  # the hours of a weekday a panel is judged by


def _hour(text: str) -> float:
    m = re.match(r"(\d{1,2})(?:\.(\d\d))?([ap])m", text.lower())
    return int(m.group(1)) % 12 + int(m.group(2) or 0) / 60 + (12 if m.group(3) == "p" else 0)


def _panel(text: str) -> dict | None:
    """One panel's words as a type, a limit, its first hours and its days; None where they aren't a restriction."""
    text = " ".join(text.split())
    limit, bikes = _LIMIT.match(text), _MOTORBIKES.search(text)
    kind = next((k for words, k in KINDS if text.lower().startswith(words)), None)
    if bikes and (limit or re.match(r"^p\b", text, re.I)):
        kind = "roamptl" if limit else "roamp"
    elif limit:
        kind = "roaptl"
    if kind is None:
        return None
    hours, days = _HOURS.search(text), _DAY_SPAN.search(text)
    start, finish = (hours.group(1).lower(), hours.group(2).lower()) if hours else (None, None)
    first, last = (days.group(1).lower(), (days.group(2) or days.group(1)).lower()) if days else (None, None)
    return {"type": kind, "park_time": limit.group(1) if limit else None, "time_from": start, "time_to": finish,
            "day_from": first, "day_to": last}


def _holds(p: dict) -> float:
    """How many hours a week a panel holds in WORKING on weekdays."""
    a, b = (_hour(p["time_from"]), _hour(p["time_to"])) if p["time_from"] else WORKING
    if b <= a:
        b += 24.0
    hours = max(min(b, WORKING[1]) - max(a, WORKING[0]), 0.0)
    if p["day_from"] is None:
        return 5 * hours
    first, last = _DAYS.index(p["day_from"]), _DAYS.index(p["day_to"])
    count = (last - first) % 7 + 1
    return hours * sum((first + k) % 7 < 5 for k in range(count))


def restriction(rid: int, rules: str, spaces: int, paid: int, line: shapely.LineString) -> Restriction | None:
    """A mirrored length of parking as a restriction, or None where its words say nothing to draw (module notes)."""
    panels = []
    for p in map(_panel, _AREA_NAME.sub("", rules or "").split(",")):
        # Words with no hours after a panel that has some are what's left of it ("..., loading zone, ticket"), or say
        # what holds at other times.
        if p is not None and (p["time_from"] or not any(q["time_from"] for q in panels)):
            panels.append(p)
    if not panels:
        return None
    p = max(panels, key=_holds)  # the first of equals
    kind = p["type"]
    if kind == "roaptl" and paid:
        kind = "roameter"
    angle = None
    if kind in ("roaptl", "roameter") and spaces >= 2 and line.length / spaces < ANGLE_SPACING_M:
        angle = angle_of(line.length / spaces)
    return Restriction(int(rid), kind, p["park_time"], spaces or None, p["day_from"], p["day_to"], p["time_from"],
                       p["time_to"], None, line, yellow=False,
                       lined=kind in ("roameter", "roadis") or angle is not None, signed=True, angle=angle)


# -- reading the mirror ------------------------------------------------------------------------------------------------

def in_area(bbox: tuple[float, float, float, float]) -> bool:
    x0, y0, x1, y1 = bbox
    a, b, c, d = AREA
    return x0 <= c and x1 >= a and y0 <= d and y1 >= b


def read(path: str | Path, bbox: tuple[float, float, float, float]) -> KerbUse | None:
    """The mirror's parking whose boxes meet `bbox` (MGA56), or None where the mirror has none (written before it was
    added). The file is opened read-only and immutable."""
    uri = f"file:{Path(path).as_posix()}?mode=ro&immutable=1"
    con = sqlite3.connect(uri, uri=True)
    try:
        version = con.execute("SELECT value FROM meta WHERE key = 'waverley_bays_format_version'").fetchone()
        if version is None:
            return None
        if int(version[0]) != FORMAT_VERSION:
            raise ValueError(f"Waverley's parking in {path}: format {version[0]} isn't {FORMAT_VERSION}; mirror again")
        rows = con.execute(
            "SELECT b.id, b.rules, b.spaces, b.paid, b.wkb FROM waverley_bays_rtree r "
            "JOIN waverley_bays b ON b.id = r.id WHERE r.maxx >= ? AND r.minx <= ? AND r.maxy >= ? AND r.miny <= ? "
            "ORDER BY b.id", (bbox[0], bbox[2], bbox[1], bbox[3])).fetchall()
    finally:
        con.close()
    return _use((rid, rules, spaces, paid, shapely.from_wkb(wkb)) for rid, rules, spaces, paid, wkb in rows)


def _use(rows) -> KerbUse:
    out = KerbUse()
    out.restrictions = [r for r in (restriction(*row) for row in rows) if r is not None]
    if out.restrictions:
        out.sources.add(WAVERLEY)
    return out


# -- writing (the mirror job) ------------------------------------------------------------------------------------------

def write_tables(con: sqlite3.Connection, rows: list[tuple]) -> None:
    """Add the parking's tables to a mirror being written (`kerb_lines.write_mirror`): `rows` as `split` gives them. Its
    kerbs, and its row in `sources`, are written with the other councils' lines."""
    con.executescript("""
        CREATE TABLE waverley_bays (id INTEGER PRIMARY KEY, source TEXT, rules TEXT, spaces INTEGER, paid INTEGER,
                                    wkb BLOB);
        CREATE VIRTUAL TABLE waverley_bays_rtree USING rtree(id, minx, maxx, miny, maxy);
    """)
    con.execute("INSERT INTO meta VALUES ('waverley_bays_format_version', ?)", (str(FORMAT_VERSION),))
    con.execute("INSERT INTO meta VALUES ('waverley_bays_crs', ?)", (f"EPSG:{EPSG}",))
    for k, (rules, spaces, paid, line) in enumerate(rows, 1):
        x0, y0, x1, y1 = line.bounds
        con.execute("INSERT INTO waverley_bays VALUES (?, ?, ?, ?, ?, ?)",
                    (k, WAVERLEY, rules, spaces, paid, shapely.to_wkb(line)))
        con.execute("INSERT INTO waverley_bays_rtree VALUES (?, ?, ?, ?, ?)", (k, x0, x1, y0, y1))


# -- fetching (the mirror job, and development) ------------------------------------------------------------------------

def _dbf(data: bytes) -> list[dict]:
    """A dBASE table's rows, each field as text ("" where empty)."""
    count, header, size = struct.unpack("<IHH", data[4:12])
    fields, at = [], 32
    while data[at] != 0x0D:
        fields.append((data[at:at + 11].split(b"\0")[0].decode("ascii"), data[at + 16]))
        at += 32
    rows = []
    for k in range(count):
        p = header + k * size + 1  # past the deletion flag
        row = {}
        for name, width in fields:
            row[name] = data[p:p + width].decode("utf-8", "replace").strip(" \0")
            p += width
        rows.append(row)
    return rows


def _polylines(data: bytes) -> list[list[list[tuple[float, float]]]]:
    """A shapefile's polylines (types 3, 13 and 23, their z and m left out): each record's parts, none for an empty one."""
    out, at = [], 100
    while at + 12 <= len(data):
        words, kind = struct.unpack(">i", data[at + 4:at + 8])[0], struct.unpack("<i", data[at + 8:at + 12])[0]
        parts = []
        if kind in (3, 13, 23):
            n, m = struct.unpack("<ii", data[at + 44:at + 52])
            starts = [*struct.unpack(f"<{n}i", data[at + 52:at + 52 + 4 * n]), m]
            flat = struct.unpack(f"<{2 * m}d", data[at + 52 + 4 * n:at + 52 + 4 * n + 16 * m])
            pts = list(zip(flat[::2], flat[1::2]))
            parts = [pts[a:b] for a, b in zip(starts, starts[1:]) if b - a >= 2]
        elif kind != 0:
            raise ValueError(f"Waverley's shapefile holds shapes of type {kind}, not lines")
        out.append(parts)
        at += 8 + 2 * words
    return out


def read_zip(blob: bytes) -> list[tuple[dict, list[shapely.LineString]]]:
    """The zipped shapefile's rows, each with its lines (EPSG:28356)."""
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        names = {Path(i.filename).suffix.lower(): i for i in z.infolist()}
        if sum(i.file_size for i in z.infolist()) > MAX_UNZIPPED:
            raise ValueError("Waverley's zip unpacks to more than expected")
        projection = z.read(names[".prj"]).decode("ascii", "replace")
        if "GDA_1994_MGA_Zone_56" not in projection:
            raise ValueError(f"Waverley's lines aren't in GDA94 / MGA zone 56: {projection[:80]}")
        rows, shapes = _dbf(z.read(names[".dbf"])), _polylines(z.read(names[".shp"]))
    if len(rows) != len(shapes):
        raise ValueError(f"Waverley's shapefile has {len(shapes)} shapes and {len(rows)} rows")
    return [(row, [shapely.LineString(p) for p in parts]) for row, parts in zip(rows, shapes)]


def _count(row: dict, *names: str) -> int:
    total = 0
    for name in names:
        try:
            total += int(float(row.get(name) or 0))
        except ValueError:  # "*****", dBASE's null number
            pass
    return total


def split(rows: list[tuple[dict, list[shapely.LineString]]]) -> tuple[list[tuple], list[tuple]]:
    """The rows as kerb lines, (kind, line) each as `kerb_lines` keeps them, and the lengths with parking, (rules,
    spaces, paid spaces, line) each."""
    from mapcreator.providers.councils.kerb_lines import KERB

    kerbs, parking = [], []
    for row, lines in rows:
        lines = [ln for ln in lines if ln.length > 0]
        if row.get("Side", "").upper() == "CENTRE" or not lines:
            continue
        kerbs += [(KERB, ln) for ln in lines]
        rules = " ".join(row.get("Rules", "").split())
        if not row.get("ParkData", "").startswith("available") or rules.lower() in ("", "unrestricted"):
            continue
        spaces = _count(row, "TimePermit", "Paid", "PaidPermit", "Unlimited", "Special", "Time")
        paid = _count(row, "Paid", "PaidPermit")
        total = sum(ln.length for ln in lines)
        for ln in lines:  # a length in two pieces shares its spaces between them
            share = ln.length / total
            parking.append((rules, round(spaces * share), round(paid * share), ln))
    return kerbs, parking


def zip_url(package: dict) -> str:
    """The shapefile's address in the hub's catalogue entry for the dataset."""
    urls = [r["url"] for r in package["result"]["resources"] if r.get("name") == RESOURCE]
    if len(urls) != 1 or not urls[0].startswith("https://opendata.transport.nsw.gov.au/"):
        raise RuntimeError(f"Waverley's \"{RESOURCE}\" isn't in the hub's catalogue as expected: {urls}")
    return urls[0]


def _download(user_agent: str) -> bytes:
    from mapcreator.providers.councils.kerb_lines import _get

    package = _get(CATALOGUE, {"id": DATASET}, user_agent=user_agent).json()
    return _get(zip_url(package), user_agent=user_agent).content


def waverley(user_agent: str = "mapcreator mirror") -> tuple[list[tuple], list[tuple]]:
    """The council's kerbs and parking from the hub (`split`)."""
    return split(read_zip(_download(user_agent)))


def _cached(cache_dir: Path, user_agent: str) -> tuple[list[tuple], list[tuple]]:
    f = Path(cache_dir) / "kerb_lines" / "waverley.zip"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(_download(user_agent))
    return split(read_zip(f.read_bytes()))


def live_kerbs(bbox: tuple[float, float, float, float], cache_dir: Path, user_agent: str) -> list[tuple]:
    """Development only (`MAPCREATOR_KERB_LINES=live`): the kerbs in a box, from the hub's zip, cached whole."""
    box = shapely.box(*bbox)
    return [(k, ln) for k, ln in _cached(cache_dir, user_agent)[0] if ln.intersects(box)] if in_area(bbox) else []


def live(bbox: tuple[float, float, float, float], cache_dir: Path, user_agent: str) -> KerbUse:
    """Development only: the parking in a box, as `live_kerbs`."""
    if not in_area(bbox):
        return KerbUse()
    box = shapely.box(*bbox)
    return _use((k, *row) for k, row in enumerate(_cached(cache_dir, user_agent)[1], 1) if row[-1].intersects(box))
