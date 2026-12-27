"""Councils' parking bays drawn as polygons, taken to the lengths of kerb they stand at: the City of Launceston's
(`launceston_bays`) and the City of Perth's (`perth_bays`), as `kerb_use.Restriction`s for `core.parking`.

**A bay to a length of kerb** (`kerb_length`, the mirror job). Both councils draw each bay's outline against their own
kerb line: the nearest side of a kerbside bay is a median 0.0 m from it in both cities (26 Dec 2026). So a bay further than
KERB_M from every kerb is in a car park, or in the middle of a road, and is left out. The bay's smallest rectangle
gives its angle from the kerb: along it (a parallel bay, as long as its long side), or at 45, 60 or 90 degrees, as long
on the kerb as its short side over the angle's sine. A parallel outline over DEEP_M deep is a row of 90 degree bays drawn as
one. Its middle on the kerb is where the bay's own middle is, or for an angle bay the middle of its end at the kerb.
Neighbouring bays of one restriction are one zone when they're taken to the road (`core.parking.project`), their
`spaces` added up.

**Words to a sign** (`hold`). Both councils give a restriction's hours in words ("3P 9:00am-5:30pm Mon-Fri 9:00am-4:00pm
Sat", "MOTOR VEHICLE 2 HOUR MON-SAT 8AM-6PM, SUN 12-6PM"). A sign shows the first days and hours of them. Where a bay
has several restrictions, each with its own outline, the one that holds longest between 7 am and 7 pm on weekdays is
taken (`main`), as Melbourne's plates are.

**Where it comes from.** Not fetched by a build: the kerb lines' mirror job (`scripts/mirror_kerb_lines.py`) writes it
into the councils' SQLite file (`kerb_lines` in the settings): table `kerb_bays` (id, source, kind: the council's own
name for the restriction, minutes: its time limit, words, spaces, angle, and the length of kerb as WKB in the source's
CRS) with an R*Tree `kerb_bays_rtree`, and a row in `sources`. The kinds become restrictions when read, so changing
that needs no new mirror. A mirror from before it was added has none, and there's no parking from it.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import shapely

from mapcreator.providers.councils.kerb_use import KerbUse, Restriction

FORMAT_VERSION = 1
KERB_M = 1.5  # a kerbside bay's outline is this near its council's kerb line
PARALLEL_DEG = 20.0  # a bay's long side within this of the kerb's direction is a parallel bay
ANGLES = ((52.5, 45.0), (75.0, 60.0), (90.1, 90.0))  # up to this from the kerb: an angle bay at that angle
DEEP_M = 4.0  # a parallel outline deeper than this is a row of 90 degree bays
ANGLE_BAY_M = 2.6  # each this wide (estimate, `core.parking.ANGLE_BAY_M`)
PARALLEL_BAY_M = 6.0  # an outline this many times longer than a bay is that many (estimate, `core.parking.BAY_M`)
TANGENT_M = 1.0  # the kerb's direction is taken over this either side
SAME_M = 1.0  # outlines whose middles are this near are one bay's


@dataclass(frozen=True)
class Bay:
    """One bay at a kerb: the council's kind of restriction, its limit in minutes and its words (None where not given),
    how many spaces it is, its angle from the kerb (None for parallel) and its length of kerb."""
    kind: str
    minutes: int | None
    words: str | None
    spaces: int
    angle: float | None
    line: shapely.LineString


# -- outlines to lengths of kerb (the mirror job) ----------------------------------------------------------------------

def kerb_length(outline: shapely.Polygon, kerbs: np.ndarray, tree: shapely.STRtree) -> tuple | None:
    """A bay's (spaces, angle or None, length of kerb), or None where it isn't at one of `kerbs` (lines, in `tree`)."""
    middle = outline.centroid
    near = tree.query(outline.buffer(KERB_M), predicate="intersects")
    if not len(near):
        return None
    kerb = min((kerbs[i] for i in near), key=lambda k: (round(k.distance(outline), 2), k.distance(middle)))
    corners = shapely.get_coordinates(shapely.minimum_rotated_rectangle(outline))[:4]
    if len(corners) < 4:
        return None
    sides = np.roll(corners, -1, axis=0) - corners
    size = np.hypot(*sides.T)
    k = int(np.argmax(size))
    long, short = float(size[k]), float(size.min())
    if short <= 0:
        return None

    def tangent(at: float) -> np.ndarray:
        a, b = kerb.interpolate(max(at - TANGENT_M, 0.0)), kerb.interpolate(min(at + TANGENT_M, kerb.length))
        d = np.array([b.x - a.x, b.y - a.y])
        return d / max(float(np.hypot(*d)), 1e-9)

    at = kerb.project(middle)
    along = tangent(at)
    off = math.degrees(math.acos(min(abs(float(along @ sides[k]) / long), 1.0)))
    angle, spaces = None, 1
    if off > PARALLEL_DEG:
        angle = next(a for limit, a in ANGLES if off < limit)
        reach = short / math.sin(math.radians(angle))
        ends = [shapely.Point((corners[i] + corners[(i + 1) % 4]) / 2) for i in ((k + 1) % 4, (k + 3) % 4)]
        at = kerb.project(min(ends, key=kerb.distance))
        along = tangent(at)
    else:
        reach = long
        if short > DEEP_M:
            angle, spaces = 90.0, max(round(long / ANGLE_BAY_M), 1)
        else:
            spaces = max(round(long / PARALLEL_BAY_M), 1)
    p = kerb.interpolate(at)
    half = along * reach / 2
    return spaces, angle, shapely.LineString([(p.x - half[0], p.y - half[1]), (p.x + half[0], p.y + half[1])])


def at_kerbs(rows: list[tuple], kerbs: list) -> list[Bay]:
    """The bays standing at a kerb: `rows` each (kind, minutes, words, outline), one kept of those on one place
    (`main`)."""
    if not rows or not kerbs:
        return []
    lines = np.asarray(kerbs, dtype=object)
    tree = shapely.STRtree(lines)
    found = []
    for kind, minutes, words, outline in rows:
        got = kerb_length(outline, lines, tree)
        if got is not None:
            found.append((outline.centroid, Bay(kind, minutes, words, *got)))
    if not found:
        return []
    middles = shapely.STRtree([m for m, _ in found])
    out, done = [], set()
    for i, (middle, _) in enumerate(found):
        if i in done:
            continue
        same = [int(j) for j in middles.query(middle, predicate="dwithin", distance=SAME_M) if int(j) not in done]
        done.update(same)
        out.append(main([found[j][1] for j in sorted(same)]))
    return out


# -- words -------------------------------------------------------------------------------------------------------------

_DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
_DAY = r"(?:mon|tues?|wed(?:nes)?|thu(?:rs?)?|fri?|sat(?:ur)?|sun)(?:days?)?"
_SPAN = re.compile(rf"(?:\b|(?<=P))({_DAY})\s*(?:-|to)\s*({_DAY})\b|\b(m)\s*-\s*(f)\b|\b(daily)\b|\b({_DAY})\b", re.I)
_CLOCK = r"(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm|noon)?"
_HOURS = re.compile(rf"(?<![\d.:]){_CLOCK}\s*-\s*(?:{_CLOCK}|(noon|midnight))(?![\d:])", re.I)
ALL_TIMES = re.compile(r"\bat all times\b", re.I)
OTHER_TIMES = re.compile(r"\bother times\b", re.I)
WORKING = (7 * 60, 19 * 60)  # the minutes of a weekday a restriction is judged by


@dataclass(frozen=True)
class Hold:
    """When a restriction holds: its first days and hours, as a sign has them, and how many minutes a week it holds in
    WORKING on weekdays."""
    day_from: str | None = None
    day_to: str | None = None
    time_from: str | None = None
    time_to: str | None = None
    minutes: int = 0


def _clock(minutes: int) -> str:
    if minutes % 1440 == 0:
        return "midnight"
    if minutes == 720:
        return "noon"
    h, m = divmod(minutes, 60)
    return f"{h % 12 or 12}{f'.{m:02d}' if m else ''}{'am' if h < 12 else 'pm'}"


def _spans(text: str):
    """The hours in the words, (start, finish) in minutes with their place in it. "8-4" is 8 am to 4 pm, and "9-11:30am"
    9 am: a finish with no am or pm is after noon, a start before it unless that's after the finish."""
    for m in _HOURS.finditer(text):
        h0, m0, ap0, h1, m1, ap1, word = m.groups()
        if int(h0) > 12 or (h1 and int(h1) > 12):
            continue
        if word:
            finish = 720 if word.lower() == "noon" else 1440
        else:
            pm = (ap1 or "pm").lower() != "am"
            finish = int(h1) % 12 * 60 + int(m1 or 0) + (720 if pm else 0)
            finish = finish or 1440  # "5pm-12am"
        start = int(h0) % 12 * 60 + int(m0 or 0)
        if ap0:
            start += 720 if ap0.lower() != "am" else 0
        elif int(h0) == 12 or start + 720 < finish and int(h0) < 6:
            start += 720
        yield m.start(), start, finish


def hold(words: str | None) -> Hold:
    """When a council's words say that a restriction holds (module notes)."""
    text = " ".join(str(words or "").split())
    everyday = (0, 6)
    if OTHER_TIMES.search(text):
        return Hold()
    days = []
    for m in _SPAN.finditer(text):
        a, b, short, _, daily, single = m.groups()
        span = (everyday if daily else (0, 4) if short else
                tuple(next(i for i, d in enumerate(_DAYS) if d.startswith(x[:3].lower())) for x in (a or single,
                                                                                                  b or single)))
        days.append((m.start(), m.end(), span))
    hours = list(_spans(text))
    if not hours:
        if days:
            first, last = days[0][2]
            per = WORKING[1] - WORKING[0]
            return Hold(_DAYS[first], _DAYS[last], None, None, per * _weekdays(first, last))
        return Hold(minutes=5 * (WORKING[1] - WORKING[0]))
    # Hours go with the days that touch them: "9am-5pm Mon-Fri 9am-4pm Sat" names them after, "MON-FRI 8AM-6PM, SAT 9AM-1PM"
    # before. Which way round is the first of them's.
    after = not days or hours[0][0] < days[0][0]
    total, shown = 0, None
    for i, (at, start, finish) in enumerate(hours):
        if not days:
            span = None
        elif after:
            span = next((s for a, _, s in days if a > at), days[-1][2])
        else:
            span = [s for a, _, s in days if a < at][-1]
        first, last = span or everyday
        end = finish if finish > start else finish + 1440
        total += max(min(end, WORKING[1]) - max(start, WORKING[0]), 0) * _weekdays(first, last)
        if shown is None:
            shown = (_DAYS[first] if span else None, _DAYS[last] if span else None, _clock(start), _clock(finish))
    return Hold(*shown, total)


def _weekdays(first: int, last: int) -> int:
    return sum((first + k) % 7 < 5 for k in range((last - first) % 7 + 1))


def main(bays: list[Bay]) -> Bay:
    """Of one bay's restrictions, the one that holds longest on weekdays by day; the first of equals."""
    return max(bays, key=lambda b: hold(b.words).minutes)


# -- a council's bays --------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Council:
    """One council's bays: its source's name, CRS and area (min x, min y, max x, max y), its `restriction` (a mirrored
    row's id and `Bay` to a `Restriction`, or None), and `fetch` (a box or None, and a user agent, to its `Bay`s)."""
    source: str
    epsg: int
    area: tuple[float, float, float, float]
    restriction: Callable[[int, Bay], Restriction | None]
    fetch: Callable[[tuple | None, str], list[Bay]]

    def in_area(self, bbox: tuple[float, float, float, float]) -> bool:
        x0, y0, x1, y1 = bbox
        a, b, c, d = self.area
        return x0 <= c and x1 >= a and y0 <= d and y1 >= b

    def _use(self, rows) -> KerbUse:
        out = KerbUse()
        out.restrictions = [r for r in (self.restriction(rid, bay) for rid, bay in rows) if r is not None]
        if out.restrictions:
            out.sources.add(self.source)
        return out

    def read(self, path: str | Path, bbox: tuple[float, float, float, float]) -> KerbUse | None:
        """The mirror's bays of this council whose boxes meet `bbox` (in its CRS), or None where the mirror has no bays
        (written before they were added). The file is opened read-only and immutable."""
        uri = f"file:{Path(path).as_posix()}?mode=ro&immutable=1"
        con = sqlite3.connect(uri, uri=True)
        try:
            version = con.execute("SELECT value FROM meta WHERE key = 'kerb_bays_format_version'").fetchone()
            if version is None:
                return None
            if int(version[0]) != FORMAT_VERSION:
                raise ValueError(f"kerb bays in {path}: format {version[0]} isn't {FORMAT_VERSION}; mirror again")
            rows = con.execute(
                "SELECT b.id, b.kind, b.minutes, b.words, b.spaces, b.angle, b.wkb FROM kerb_bays_rtree r "
                "JOIN kerb_bays b ON b.id = r.id WHERE b.source = ? AND r.maxx >= ? AND r.minx <= ? AND r.maxy >= ? "
                "AND r.miny <= ? ORDER BY b.id", (self.source, bbox[0], bbox[2], bbox[1], bbox[3])).fetchall()
        finally:
            con.close()
        return self._use((rid, Bay(kind, mins, words, spaces, angle, shapely.from_wkb(wkb)))
                         for rid, kind, mins, words, spaces, angle, wkb in rows)

    def live(self, bbox: tuple[float, float, float, float], cache_dir: Path, user_agent: str) -> KerbUse:
        """Development only (`MAPCREATOR_KERB_LINES=live`): the bays in a box from the council's server, cached. A worker
        reads the mirror."""
        if not self.in_area(bbox):
            return KerbUse()
        folder = Path(cache_dir) / "kerb_lines"
        folder.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha256(json.dumps([round(v) for v in bbox]).encode()).hexdigest()[:16]
        f = folder / f"{self.source}_{key}.json"
        if f.exists():
            rows = [Bay(*r[:-1], shapely.from_wkb(bytes.fromhex(r[-1]))) for r in json.loads(f.read_text())]
        else:
            rows = self.fetch(bbox, user_agent)
            f.write_text(json.dumps([[b.kind, b.minutes, b.words, b.spaces, b.angle, shapely.to_wkb(b.line, hex=True)]
                                     for b in rows]))
        # An id from the place and the kind, so a bay in two boxes is one.
        return self._use((int(hashlib.sha256(f"{b.kind} {b.line.wkt}".encode()).hexdigest()[:12], 16), b) for b in rows)


# -- writing (the mirror job) ------------------------------------------------------------------------------------------

def write_tables(con: sqlite3.Connection, bays: dict[str, list[Bay]], meta: dict[str, dict]) -> None:
    """Add the bays' tables to a mirror being written (`kerb_lines.write_mirror`): `bays` is each source's, `meta` its
    url, licence and dates."""
    con.executescript("""
        CREATE TABLE kerb_bays (id INTEGER PRIMARY KEY, source TEXT, kind TEXT, minutes INTEGER, words TEXT,
                                spaces INTEGER, angle REAL, wkb BLOB);
        CREATE VIRTUAL TABLE kerb_bays_rtree USING rtree(id, minx, maxx, miny, maxy);
    """)
    con.execute("INSERT INTO meta VALUES ('kerb_bays_format_version', ?)", (str(FORMAT_VERSION),))
    k = 0
    for name, rows in bays.items():
        m = meta.get(name, {})
        con.execute("INSERT INTO sources VALUES (?, ?, ?, ?, ?, ?)",
                    (name, m.get("url"), m.get("licence"), m.get("fetched"), m.get("modified"), len(rows)))
        for b in rows:
            k += 1
            x0, y0, x1, y1 = b.line.bounds
            con.execute("INSERT INTO kerb_bays VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (k, name, b.kind, b.minutes, b.words, b.spaces, b.angle, shapely.to_wkb(b.line)))
            con.execute("INSERT INTO kerb_bays_rtree VALUES (?, ?, ?, ?, ?)", (k, x0, x1, y0, y1))
