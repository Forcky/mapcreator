"""Western Australia's road signs, one by one: Main Roads WA's "Signs - Regulatory" and "Signs - Warning", read from a
local mirror.

**The datasets** (`providers.wa.main_roads`, CC BY 4.0, read 26 Dec 2026): the signs beside every road in Main Roads'
road information system, State and local, 114,554 regulatory and 39,014 warning. Each is a post at its place beside the
road, with up to four panels, front and back: a panel has a design code (AS 1742's, with a letter for its size:
`R4-1B`), the design's name with its size, and a comment that may hold what it reads. Every panel with a code is kept
(`signs_from`), a record each, its `kind` the plain code (`core.posted_signs.plain_code`) and its `post` the post's.

**The way a face points isn't recorded,** so it's worked out here (`Roads`), from the road's own line and limits in Main
Roads' "Legal Speed Limits", which name the road, its carriageway and the distance along it as the signs do:
- **On a divided road's carriageway** it faces that carriageway's traffic: the left one's runs with the road's distances,
  the right one's against them.
- **On any other road** it faces the traffic that has it on the left. On 922 curve and turn signs whose road bends within
  250 m ahead, 95% point the way of the bend when read so (26 Dec 2026).
- **A speed sign where the limit changes** faces the traffic for whom its limit begins there, whichever side it's on. WA
  stands these on both sides of the road, back to back, two panels of different values to a post: of 2,145 such posts at a
  change, 1,940 give one way's limit and the other's (26 Dec 2026).
- One within ON_LINE_M of its road's line is on neither side and has no way recorded.

**Speed signs:** the value is the number in the comment (`value_of`), and there's often none: the zone's limit is taken
instead when the sign is drawn. Left out: a panel that ends a limit, and one on a post with a time plate or a
school zone's, whose limit holds only at some hours.

**Where it comes from.** A build never fetches it. An operator job (`scripts/mirror_road_signs.py`, outside the worker)
downloads the three files (about 230 MB) into one SQLite file, which the worker reads by box (`wa_road_signs` in the
settings, `MAPCREATOR_WA_ROAD_SIGNS`).
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import shapely

from mapcreator.core.posted_signs import AREA, ON_LINE_M, SPEED, Sign, plain_code
from mapcreator.providers import posted_signs as mirror
from mapcreator.providers.wa import main_roads, speed_zones

SOURCE = "wa_road_signs"
DATASETS = ("mrwa-signs-regulatory", "mrwa-signs-warning")
PORTAL = main_roads.page(DATASETS[0])
MIRROR_EPSG = 4326  # WA spans four MGA zones
COMPLETE = COMPLETE_RULES = True  # every road in Main Roads' system, State and local
ATTRIBUTION = main_roads.attribution(
    "Signs - Regulatory", note='With "Signs - Warning". Signs stand on the road as built, at their recorded distance '
                               "along it; which way each faces is worked out from its side of the road.")
SPEED_CODES = {"R4-1": SPEED, "R4-10": AREA}
PART_TIME = ("R4-8", "R4-9", "R9-1", "MR-RS-7", "MR-RS-1", "MR-RS-2", "MR-RS-3")  # a school zone's, or a time plate
NEAR_CHANGE_KM = 0.06  # a speed sign this near a change of limit stands for it
FAR_M = 60.0  # a sign further than this from its own road's line says nothing of the way it faces
_SIZE = re.compile(r"\((\d{3,4}) ?X ?(\d{3,4})", re.IGNORECASE)
_HEIGHT = re.compile(r"\((\d{3,4}) (HEIGHT|DEEP|DIAMETER)", re.IGNORECASE)
_VALUE = re.compile(r"(?<!\d)(\d{2,3})\s*k(?:m|ph)|(?<![\w.:/-])(\d{2,3})(?=\s*(?:$|[^\w.:/-]|- ))", re.IGNORECASE)
M_PER_DEG = 111_195.0


def value_of(comment) -> int | None:
    """The limit a speed panel's comment gives ("60", "60 KM/H", "40 AREA"), or None."""
    found = {int(a or b) for a, b in _VALUE.findall(str(comment or ""))}
    found = {v for v in found if v % 10 == 0 and 10 <= v <= 110}
    return found.pop() if len(found) == 1 else None


def size_of(meaning) -> tuple[float, float] | None:
    """A panel's width and height in metres from its design's name ("GIVE WAY (900 HEIGHT)"), or None."""
    text = str(meaning or "")
    m = _SIZE.search(text)
    if m:
        return int(m[1]) / 1000.0, int(m[2]) / 1000.0
    m = _HEIGHT.search(text)
    if not m:
        return None
    h = int(m[1]) / 1000.0
    return {"HEIGHT": (h * 2 / math.sqrt(3), h), "DIAMETER": (h, h)}.get(m[2].upper())  # DEEP: as wide as its name


class Roads:
    """The roads' lines and limits, by road: which way a sign beside one faces."""

    def __init__(self, features: Iterable[dict]):
        self.lines = defaultdict(list)  # road -> [(carriageway, line)], drawn the way the road's distances run
        self.limits = defaultdict(list)  # road -> [(from, to (km), carriageway, limit)]
        for f in features:
            p, g = f.get("properties") or {}, f.get("geometry") or {}
            road, way = p.get("ROAD"), p.get("CWY")
            paths = {"LineString": lambda c: [c], "MultiLineString": lambda c: c}.get(g.get("type"), lambda c: [])(
                g.get("coordinates") or [])
            self.lines[road] += [(way, np.asarray(line, float)[:, :2]) for line in paths
                                 if len(line) > 1]
            limit = speed_zones.limit_of(p.get("SPEED_LIMIT"))
            if limit is not None and None not in (p.get("START_SLK"), p.get("END_SLK")):
                self.limits[road].append((float(p["START_SLK"]), float(p["END_SLK"]), way, limit))

    def _beside(self, road, way, at) -> tuple[float, float] | None:
        """The bearing the road's distances run along at the point, and how far left of the road it is (metres)."""
        lines = [line for w, line in self.lines.get(road, ()) if way not in ("Left", "Right") or w == way]
        if not lines:
            return None
        scale = np.array([math.cos(math.radians(at[1])), 1.0]) * M_PER_DEG
        local = [(line - np.asarray(at[:2], float)) * scale for line in lines]
        ls = [shapely.LineString(v) for v in local]
        far = shapely.distance(ls, shapely.Point(0.0, 0.0))
        k = int(np.argmin(far))
        if far[k] > FAR_M:
            return None
        a, b = local[k][:-1], local[k][1:]
        d = b - a
        n = np.maximum((d * d).sum(axis=1), 1e-12)
        t = np.clip(-(a * d).sum(axis=1) / n, 0.0, 1.0)
        foot = a + d * t[:, None]
        i = int(np.argmin(np.hypot(*foot.T)))
        u = d[i] / math.sqrt(n[i])
        return math.degrees(math.atan2(u[0], u[1])) % 360.0, float(u[1] * foot[i][0] - u[0] * foot[i][1])

    def _limit(self, road, at_km) -> int | None:
        found = {v for a, b, _, v in self.limits.get(road, ()) if a <= at_km <= b}
        return found.pop() if len(found) == 1 else None

    def travel(self, p: dict, at) -> tuple[float, float] | None:
        """The bearings of the traffic that reads a sign (the first), and of the other way's, or None if not known."""
        way = p.get("CWY")
        got = self._beside(p.get("ROAD"), way, at)
        if got is None or (way not in ("Left", "Right") and abs(got[1]) < ON_LINE_M):
            return None
        along, left = got
        back = (along + 180.0) % 360.0
        with_it = way == "Left" or (way != "Right" and left > 0)
        return (along, back) if with_it else (back, along)

    def begins(self, p: dict, value: int | None, at) -> float | None:
        """The bearing of the traffic for whom the limit `value` begins at the sign, or None where it changes for
        neither way, or could for both."""
        if value is None or p.get("CWY") in ("Left", "Right") or p.get("SLK") is None:
            return None
        got = self._beside(p.get("ROAD"), p.get("CWY"), at)
        if got is None:
            return None
        km = float(p["SLK"])
        after, before = (self._limit(p.get("ROAD"), km + d) for d in (NEAR_CHANGE_KM, -NEAR_CHANGE_KM))
        if after is None or before is None or after == before or value not in (after, before):
            return None
        return got[0] if value == after else (got[0] + 180.0) % 360.0


def signs_from(feature: dict, roads: Roads) -> list[Sign]:
    """A post's records, a panel each, in the order the post's panels are listed."""
    p, at = feature.get("properties") or {}, (feature.get("geometry") or {}).get("coordinates") or ()
    panels = [(k, plain_code(p.get(f"PANEL_0{k}_DESIGN")), p.get(f"PANEL_0{k}_DESIGN_MEANING"),
               str(p.get(f"PANEL_0{k}_COMMENT") or "").strip()) for k in range(1, 5)]
    panels = [q for q in panels if q[1]]
    if not panels or len(at) < 2 or None in at[:2]:
        return []
    part_time = any(_part_time(code) for _, code, *_ in panels)
    ways = roads.travel(p, at)
    post = f"{p.get('ROAD')}/{p.get('CWY')}/{p.get('SLK')}/{p.get('OBJECTID')}"
    speeds = [(k, value_of(text)) for k, code, _, text in panels if code in SPEED_CODES]
    pair = len({v for _, v in speeds if v is not None}) == 2 and len(speeds) == 2
    out = []
    for k, code, meaning, text in panels:
        travel, value, kind = ways[0] if ways else None, None, code
        if code in SPEED_CODES:
            if part_time or "END" in text.upper():
                continue
            kind, value = SPEED_CODES[code], value_of(text)
            begins = roads.begins(p, value, at)
            if begins is not None:
                travel = begins
            elif pair and ways:  # back to back: the other panel's traffic is the other way's
                other = roads.begins(p, next(v for j, v in speeds if j != k), at)
                travel = (other + 180.0) % 360.0 if other is not None else ways[0 if k == speeds[0][0] else 1]
        out.append(Sign(id=f"{post}/{k}", xy=(float(at[0]), float(at[1])), kind=kind, value=value,
                        faces=None if travel is None else round((travel + 180.0) % 360.0, 1), board=size_of(meaning),
                        post=post, text=text or None))
    return out


def _part_time(code: str) -> bool:
    return any(code == c or (code.startswith(c) and c.startswith(("MR-RS", "R9-1"))) for c in PART_TIME) and \
        code != "MR-RS-21"  # END SPEED LIMIT, at all hours


def read(path: str | Path, bbox: tuple[float, float, float, float], epsg: int, source: str = "") -> list[Sign]:
    """The mirror's signs in `bbox` (in `epsg`, the route's CRS)."""
    return mirror.read(path, bbox, epsg, source)


# -- the operator's job ------------------------------------------------------------------------------------------------

def all_signs(files: Iterable[Iterable[dict]], roads: Roads) -> Iterator[Sign]:
    for features in files:
        for f in features:
            yield from signs_from(f, roads)


def fetch_to(path: str | Path, fetched: str, user_agent: str = "mapcreator mirror") -> tuple[int, str | None]:
    """Write the mirror from the three datasets. Returns how many signs, and the older sign file's date (ISO)."""
    roads = Roads(main_roads.download(speed_zones.DATASET, user_agent)[1])
    got = [main_roads.download(name, user_agent) for name in DATASETS]
    modified = min((m for m, _ in got if m), default=None)
    n = mirror.write_mirror(path, all_signs((f for _, f in got), roads), {
        "url": PORTAL, "licence": main_roads.LICENCE, "fetched": fetched, "modified": modified},
        epsg=MIRROR_EPSG, source=SOURCE)
    return n, modified
