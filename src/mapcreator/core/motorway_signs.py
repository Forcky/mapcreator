"""The blue signs at a German motorway's exits and service areas, made from what OpenStreetMap says of each: its name and
number (`highway=motorway_junction`), and where it leads (`destination`, `destination:ref`, `destination:symbol`, or the
same by lane).

**Which, and where** (`plan`), by the StVO's annex 3 and the BASt's report on motorway signs (Kos 2001), read 1 Jan 2027.
Distances are to where the lane that leaves begins, as mapped, or else to the exit itself:
- an announcement of the exit at 1,000 m (sign 448): its number, its name and how far it is; at 2,000 m too where another
  motorway crosses or joins;
- the direction sign at 500 m (449): the way straight on, and where the exit leads;
- the boards with three, two and one stripes at 300, 200 and 100 m (450);
- the exit's own sign where its lane begins (332), with up to four places and an arrow;
- the sign "Ausfahrt" between the two roads once they're far enough apart for it (333).

**A service area** with fuel or food has its name and what it offers on blue at 1,000 m, the same boards with stripes, and a sign with
an arrow; a car park without either has the sign with a P at 500 m and one with an arrow. What is on theirs, and every
board's size, letters and colours, are estimates: the guideline with them (RWBA) is sold, not published. Every picture
is drawn here from a plain description.

They stand on the driver's own side, and only where the route is on the motorway already. Nothing is made up where the map
is silent: an exit with no name has the word "Ausfahrt" in its place, and no places where none are mapped."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Sequence

import numpy as np
import shapely
from PIL import Image, ImageDraw

from mapcreator.core import distance_signs, signs
from mapcreator.core.motorways import GERMANY, LEAVES, ONE_WAY, carriageway
from mapcreator.core.posted_signs import Placed, Sign

FORMAT_VERSION = 1
KIND = "DE-motorway"  # of a made-up sign (`Sign.kind`)
SOURCE = "motorway signs"
LINK = "motorway_link"
REST = re.compile(r"(?:Rast|Park|Tank|Autohof|PWC|WC)", re.IGNORECASE)
_PREFIX = re.compile(r"^(?:Tank- und Rastanlage|Rastanlage|Raststätte|Rasthof|Rastplatz|Parkplatz|PWC|Autobahnraststätte)\s+")
FUEL, FOOD, TOILETS = "fuel", "food", "toilets"
SYMBOLS = {"fuel": FUEL, "fuel_lpg": FUEL, "food": FOOD, "restaurant": FOOD, "toilets": TOILETS, "disabled_toilet": TOILETS}
CROSSING = re.compile(r"kreuz|dreieck", re.IGNORECASE)
NAME = re.compile(r"[^\W\d_][\w /.,()’'&-]{1,40}")
MOST = 4  # places on a sign
SHIFT_M = 80.0  # as far as one moves to stand clear of a mouth, back from the exit first...
BOARD_SHIFT_M = 25.0  # ...and a board with stripes
AFTER_M = 200.0  # past the exit, for the sign between the two roads
NOSE_CLEAR_M = 1.0  # from it to the other one's seal
LINK_HALF_M = 4.0  # an exit's, and its strip of seal: an estimate
APART_M = 20.0
OFFSET_M = 2.6  # the near post from the seal's edge: behind a guard rail
END_CLEAR_M = 20.0  # from the track's own ends
TOP_M = 9.0  # a post's, at most
PX_M = 80  # in the texture

BLUE, WHITE, YELLOW, BLACK = (0, 82, 148), signs.WHITE, (250, 200, 0), signs.BLACK  # by eye
LETTER_M = 0.32  # a capital's height
SMALL = 0.8  # of it: a distance, a road's number
LINE = 1.75  # from one line's foot to the next, in heights of a capital
EDGE = 0.9  # round the words
MOST_M = 7.0


# =====================================================================================================================
# Reading the map: the route stage
# =====================================================================================================================

def _split(value, lane: int | None = None) -> list[str]:
    """A tag's values; of one with a value for each lane, the lane's, counted as the map does, -1 the last."""
    parts = str(value or "").split("|")
    if lane is not None:
        parts = [parts[lane]]
    return [v for v in (p.strip() for p in parts[0].split(";")) if v and v != "none"]


def _leads(tags: dict, lane: int | None) -> dict:
    """Where a way leads: its places, roads' numbers and symbols. `lane`: of one of its lanes alone."""
    end = ":lanes" if lane is not None else ""
    return {"to": [v for v in _split(tags.get("destination" + end), lane) if NAME.fullmatch(v)],
            "refs": [v for v in _split(tags.get("destination:ref" + end), lane) if re.fullmatch(r"[AB] ?\d{1,3}[a-z]?", v)],
            "symbols": _split(tags.get("destination:symbol" + end), lane)}


def _merged(*found: dict) -> dict:
    """The first that says anything, by what it says."""
    return {k: next((f[k] for f in found if f[k]), []) for k in ("to", "refs", "symbols")}


def _leaving(tags: dict) -> bool:
    return bool(set(str(tags.get("turn:lanes") or "").split("|")[0].split(";")) & LEAVES)


def find(g, route, nodes: Sequence[dict], along: np.ndarray) -> list[dict]:
    """The exits of the motorways the route drives, for `01_route/motorway_exits.json`, in order. `g` is the road graph,
    `route` the route read against it, `nodes` the tagged nodes on the roads, `along` each route point's metres."""
    from scipy.spatial import cKDTree

    d, gi = cKDTree(np.asarray(g.xy, float)).query(np.asarray(route.xy, float))
    tagged = {int(n["id"]): n["tags"] for n in nodes if n["tags"].get("highway") == "motorway_junction"}
    out_of: dict[int, list[tuple[int, int]]] = {}
    for a, b, w, fwd in zip(g.seg_a.tolist(), g.seg_b.tolist(), g.seg_way.tolist(), g.seg_fwd.tolist()):
        if fwd:
            out_of.setdefault(a, []).append((b, w))
    tags = [w["tags"] or {} for w in route.ways]

    def one_way(w: int) -> bool:
        return tags[w].get("highway") == "motorway" and str(tags[w].get("oneway") or "yes") in ONE_WAY

    def link_leads(v: int, w: int) -> dict:
        """What the first ways of a link say, as far as it doesn't part."""
        said = _leads(tags[w], None)
        for _ in range(60):
            if said["to"] or said["refs"] or said["symbols"]:
                break
            on = [(b, x) for b, x in out_of.get(v, []) if tags[x].get("highway") == LINK]
            if len(on) != 1:
                break
            v, w = on[0]
            said = _leads(tags[w], None)
        return said

    def follow(v: int, w: int) -> list:
        """The line of the way `w` from `v`, and of what it goes on as, for AFTER_M."""
        line, gone = [np.asarray(g.xy[v], float)], 0.0
        while gone < AFTER_M and out_of.get(v):
            v, w = next(((b, x) for b, x in out_of[v] if x == w), out_of[v][0])
            line.append(np.asarray(g.xy[v], float))
            gone += float(np.hypot(*(line[-1] - line[-2])))
        return [[round(float(c), 2) for c in p] for p in line]

    found = []
    for k in range(1, len(route.xy) - 1):
        before, after = int(route.seg_way[k - 1]), int(route.seg_way[k])
        if d[k] > 0.01 or not one_way(before):
            continue
        node = int(gi[k])
        outs = out_of.get(node, [])
        links = [(b, w) for b, w in outs if tags[w].get("highway") == LINK]
        on = tagged.get(int(g.osm_node[node]))
        taken = not one_way(after)
        through = after if not taken else next((w for _, w in outs if one_way(w)), None)
        if through is None or not (links or on or before != after and _leaving(tags[before]) and not _leaving(tags[after])):
            continue
        by_lane = "destination:lanes" in tags[before] and _leaving(tags[before])
        said = _merged(*([link_leads(*links[0])] if links else []), *([_leads(tags[before], -1)] if by_lane else []),
                       {"to": [], "refs": [], "symbols": []})
        ahead = _merged(_leads(tags[through], None), *([_leads(tags[before], 0)] if by_lane else []),
                        {"to": [], "refs": _split(tags[through].get("ref")), "symbols": []})
        name = str((on or {}).get("name") or "")
        name = name if NAME.fullmatch(name) else ""
        symbols = sorted({SYMBOLS[v] for v in said["symbols"] if v in SYMBOLS}, key=(FUEL, FOOD, TOILETS).index)
        rest = not (on or {}).get("ref") and (bool(REST.match(name)) or "rest_area" in said["symbols"] or
                                              bool({FUEL, FOOD} & set(symbols)) or not links and bool(symbols))
        if rest and not name and said["to"]:
            name = said["to"][0]
        if not (links or rest or name):
            continue  # a node that says nothing
        starts = k
        while starts > 0 and one_way(int(route.seg_way[starts - 1])) and _leaving(tags[int(route.seg_way[starts - 1])]):
            starts -= 1
        kind = "rest" if rest else "crossing" if CROSSING.search(name) or any(
            r.startswith("A") and r not in _split(tags[before].get("ref")) for r in said["refs"]) else "exit"
        number = str((on or {}).get("ref") or "")
        if rest and re.match(r"(?:Rastst|Rasth|Rastan|Tank)", name) and not symbols:
            symbols = [FUEL, FOOD]
        beside = through if taken else links[0][1] if links else None
        its = carriageway(tags[beside], GERMANY) if taken else None
        found.append({"at_m": round(float(along[k]), 2), "starts_m": round(float(along[starts]), 2), "node": int(g.osm_node[node]),
                      "xy": [round(float(v), 2) for v in route.xy[k]], "kind": kind,
                      "name": _PREFIX.sub("", name) if rest else name, "number": number if re.fullmatch(r"\d{1,3}[a-z]?", number) else "",
                      "to": said["to"][:MOST] if not rest else [], "refs": said["refs"][:2], "symbols": symbols,
                      "ahead": ahead["to"][:3], "ahead_refs": ahead["refs"][:1], "taken": taken,
                      # The road that parts from the route here: its line, and how far its seal reaches towards the route.
                      "other": [] if beside is None else follow(node, beside),
                      "other_half_m": LINK_HALF_M if its is None else round(its.left + its.shoulder, 2)})
    return found


# =====================================================================================================================
# Which signs, and where: the mesh stage
# =====================================================================================================================

def _wanted(e: dict) -> list[tuple[float, dict]]:
    """An exit's signs: how far before its lane begins each stands (none: where the roads part), and what it says."""
    boards = [(float(m), {"sign": "board", "m": m}) for m in (300, 200, 100)]
    last = (None, {"sign": "part"})
    if e["kind"] == "rest":
        says = {"name": e["name"], "symbols": e["symbols"]}
        if set(e["symbols"]) & {FUEL, FOOD}:
            return [(1000.0, {"sign": "rest", "m": 1000, **says}), *boards, (0.0, {"sign": "rest", "m": 0, **says}), last]
        return [(500.0, {"sign": "park", "m": 500, **says}), (0.0, {"sign": "park", "m": 0, **says}), last]
    name = {"kind": e["kind"], "name": e["name"], "number": e["number"]}
    out = [(float(m), {"sign": "announce", "m": m, **name}) for m in ((2000, 1000) if e["kind"] == "crossing" else (1000,))]
    if e["to"] or e["refs"]:
        out.append((500.0, {"sign": "ways", "m": 500, "to": e["to"], "refs": e["refs"], "ahead": e["ahead"],
                            "ahead_refs": e["ahead_refs"]}))
    out += boards
    if e["to"]:
        out.append((0.0, {"sign": "exit", "to": e["to"], "refs": e["refs"]}))
    return [*out, last]


def _across_m(side: str, rows: np.ndarray, xy: np.ndarray, half_m: np.ndarray, wide: float) -> np.ndarray:
    """At each of `rows`, the line from the seal's edge to the far side of a board `wide` across (`core.sign_boards` has its
    near post OFFSET_M out, and the other 0.6 of its width on): (n, 2, 2)."""
    d = np.gradient(xy, axis=0)[rows]
    out = np.column_stack([-d[:, 1], d[:, 0]]) / np.hypot(*d.T)[:, None] * (1.0 if side == "L" else -1.0)
    return np.stack([xy[rows] + out * (half_m[rows] + m)[:, None] for m in (0.3, OFFSET_M + 0.8 * wide + 0.3)], axis=1)


def _between(e: dict, here: np.ndarray, lines: np.ndarray) -> np.ndarray:
    """Which of `lines` (`_across_m`, from the route's points `here`) end short of the road that parts from it, clear of its seal."""
    if len(e["other"]) < 2:
        return np.zeros(len(lines), bool)
    other, whole = shapely.LineString(e["other"]), shapely.linestrings(np.stack([here, lines[:, 1]], axis=1))
    return (shapely.distance(other, shapely.linestrings(lines)) >= e["other_half_m"] + NOSE_CLEAR_M) & ~shapely.intersects(whole, other)


def plan(exits: Sequence[dict], s, xy, on: np.ndarray, blocked: dict[str, np.ndarray] | None,
         half: dict[str, np.ndarray], walls: Sequence[shapely.Geometry] = ()) -> list[Placed]:
    """The signs along a route, as `core.sign_boards.named` takes them. `on`: the stations on a motorway; `blocked`, per side:
    those in a mouth or on a bridge, where none stands; `half`: how far the route's seal reaches on each side; `walls`: the lines of the
    fences and walls mapped beside it, which none stands in or behind."""
    s, xy, on = np.asarray(s, float), np.asarray(xy, float)[:, :2], np.asarray(on, bool)
    shut = {k: np.zeros(len(s), bool) if blocked is None else np.asarray(blocked[k], bool) for k in "LR"}
    inside = (s - s[0] >= END_CLEAR_M) & (s[-1] - s >= END_CLEAR_M)
    standing = shapely.multilinestrings([w for w in walls if w.geom_type == "LineString"]) if len(walls) else None
    out, stands = [], {"L": [], "R": []}
    for e in exits:
        at = int(np.argmin(np.hypot(*(xy - e["xy"]).T) + np.where(np.abs(s - e["at_m"]) < 60.0, 0.0, 1e6)))
        lane = s[at] - (e["at_m"] - e["starts_m"])
        for before, says in _wanted(e):
            side = "L"
            if before is None:
                side = "R" if e["taken"] else "L"
                rows = np.flatnonzero((s > s[at] + 5.0) & (s <= s[at] + AFTER_M))
            else:
                target = lane - before
                if target < s[0] + END_CLEAR_M:
                    continue
                rows = np.flatnonzero(on & (np.abs(s - target) <= (BOARD_SHIFT_M if says["sign"] == "board" else SHIFT_M)) & (s < s[at] - 5.0))
                rows = rows[np.argsort(np.abs(s[rows] - target) + np.where(s[rows] > target, 0.5, 0.0), kind="stable")]
            lines = _across_m(side, rows, xy, np.asarray(half[side], float), layout(json.dumps(says))[0][0])
            if before is None:
                rows, lines = (v[_between(e, xy[rows], lines)] for v in (rows, lines))
            if standing is not None:
                rows = rows[~shapely.intersects(shapely.linestrings(lines), standing)]
            i = next((int(j) for j in rows if inside[j] and not shut[side][j]
                      and all(abs(s[j] - t) >= APART_M for t in stands[side])), None)
            if i is None:
                continue
            stands[side].append(s[i])
            text = json.dumps(says, ensure_ascii=False, sort_keys=True)
            out.append(Placed(Sign(id=f"{KIND} {e['node']} {says['sign']} {says.get('m', '')}", xy=(float(xy[i, 0]), float(xy[i, 1])),
                                   kind=KIND, board=layout(text)[0], source=SOURCE, text=text), i, side, 1))
    return out


# =====================================================================================================================
# What's on them
# =====================================================================================================================

def _wide(text: str) -> float:
    """A text's width, in heights of a capital."""
    return distance_signs.font(200).getlength(text) / 200


class _Sheet:
    """A board as it's drawn: shapes and words in heights of a capital from its top left corner, y down."""

    def __init__(self, w: float, h: float):
        self.w, self.h, self.items = w, h, []

    def words(self, x: float, foot: float, text: str, tall: float = 1.0, colour=WHITE, end: str = "l"):
        self.items.append(("words", x, foot, text, tall, colour, end))

    def shape(self, points, colour=WHITE):
        self.items.append(("shape", [(float(x), float(y)) for x, y in points], colour))

    def box(self, x0, y0, x1, y1, colour=WHITE):
        self.shape([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], colour)

    def bar(self, points, wide: float, colour=WHITE):
        """A line through `points`, `wide` across."""
        self.shape(shapely.LineString(points).buffer(wide / 2, cap_style="flat", join_style="round").exterior.coords, colour)

    def arrow(self, points, wide: float = 0.45, head: float = 1.5):
        """A line through `points` with an arrow's head at the last."""
        (x0, y0), (x1, y1) = points[-2:]
        d = np.array([x1 - x0, y1 - y0]) / math.hypot(x1 - x0, y1 - y0)
        n, tip = np.array([-d[1], d[0]]), np.array([x1, y1], float)
        back = tip - d * head * 0.8
        self.bar([*points[:-1], tuple(back + d * 0.1)], wide)
        self.shape([tip, back + n * head / 2, back - n * head / 2])

    def number(self, x: float, foot: float, ref: str) -> float:
        """A road's number in its own frame, from `x`; its width."""
        said = ref[1:].strip()
        w, motorway = _wide(said) * SMALL + 0.8, ref.startswith("A")
        y0, y1 = foot - SMALL - 0.3, foot + 0.3
        ink, ground = (WHITE, BLUE) if motorway else (BLACK, YELLOW)
        cut = 0.3 if motorway else 0.0  # a motorway's has its corners cut

        def frame(by):
            a, b, c, e = x + by, y0 + by, x + w - by, y1 - by
            return [(a + cut, b), (c - cut, b), (c, b + cut), (c, e - cut), (c - cut, e), (a + cut, e), (a, e - cut), (a, b + cut)]

        self.shape(frame(0.0), ink)
        self.shape(frame(0.1), ground)
        self.words(x + w / 2, foot, said, SMALL, ink, "m")
        return w

    def draw(self, W: int, H: int) -> Image.Image:
        """The board's picture, a white line round it just inside its edge."""
        img = Image.new("RGB", (W, H), WHITE)
        d, k = ImageDraw.Draw(img), W / self.w
        r, t = 0.45 * k, 0.12 * k
        d.rectangle([0, 0, W, H], fill=BLUE)
        d.rounded_rectangle([t, t, W - 1 - t, H - 1 - t], radius=r, fill=WHITE)
        d.rounded_rectangle([2 * t, 2 * t, W - 1 - 2 * t, H - 1 - 2 * t], radius=max(r - t, 1), fill=BLUE)
        for item in self.items:
            if item[0] == "shape":
                d.polygon([(x * k, y * k) for x, y in item[1]], fill=item[2])
            else:
                _, x, foot, text, tall, colour, end = item
                d.text((x * k, foot * k), text, fill=colour, font=distance_signs.font(tall * k), anchor={"l": "ls", "r": "rs", "m": "ms"}[end])
        return img


def _places(sheet: _Sheet, x: float, foot: float, to: Sequence[str], refs: Sequence[str]) -> float:
    """Places under one another from a first line's foot, their roads' numbers over them; the last line's foot."""
    if refs:
        at = x
        for ref in refs:
            at += sheet.number(at, foot, ref) + 0.5
        foot += LINE
    for name in to:
        sheet.words(x, foot, name)
        foot += LINE
    return foot - LINE


def _across(to: Sequence[str], refs: Sequence[str]) -> float:
    return max([_wide(t) for t in to] + [sum(_wide(r[1:].strip()) * SMALL + 1.3 for r in refs)] + [0.0])


def _symbol(sheet: _Sheet, x: float, y: float, size: float, what: str) -> None:
    """A white square `size` across from its top left corner, with what a service area has in black, or a blue P."""
    sheet.box(x, y, x + size, y + size)

    def at(*points):
        return [(x + a * size, y + b * size) for a, b in points]

    if what == "P":
        sheet.words(x + size / 2, y + 0.84 * size, "P", 0.68 * size, BLUE, "m")
    elif what == TOILETS:
        sheet.words(x + size / 2, y + 0.72 * size, "WC", 0.42 * size, BLACK, "m")
    elif what == FUEL:
        sheet.shape(at((0.22, 0.14), (0.60, 0.14), (0.60, 0.86), (0.22, 0.86)), BLACK)
        sheet.shape(at((0.29, 0.22), (0.53, 0.22), (0.53, 0.42), (0.29, 0.42)), WHITE)
        sheet.bar(at((0.60, 0.52), (0.70, 0.52), (0.70, 0.76), (0.80, 0.76), (0.80, 0.32), (0.68, 0.20)), 0.05 * size, BLACK)
    else:  # a knife and a fork
        sheet.bar(at((0.34, 0.12), (0.34, 0.88)), 0.07 * size, BLACK)
        sheet.bar(at((0.24, 0.12), (0.24, 0.36), (0.44, 0.36), (0.44, 0.12)), 0.05 * size, BLACK)
        sheet.bar(at((0.66, 0.40), (0.66, 0.88)), 0.07 * size, BLACK)
        sheet.shape(at((0.62, 0.12), (0.76, 0.24), (0.76, 0.52), (0.62, 0.52)), BLACK)


def _mark(sheet: _Sheet, x: float, foot: float, crossing: bool) -> float:
    """The mark before an exit's number: a road leaving another, or two that cross; its width."""
    top = foot - 1.5
    if crossing:
        sheet.bar([(x + 0.75, top), (x + 0.75, foot)], 0.3)
        sheet.bar([(x, foot - 0.75), (x + 1.5, foot - 0.75)], 0.3)
        return 1.5
    sheet.bar([(x + 0.3, top), (x + 0.3, foot)], 0.3)
    sheet.bar([(x + 0.3, foot - 0.25), (x + 1.3, top + 0.15)], 0.3)
    return 1.4


def _sheet(says: dict) -> tuple[_Sheet, float]:
    """The board and how many metres a capital on it is high."""
    m, e = says.get("m"), EDGE
    far = f"{m} m" if m else ""
    if says["sign"] == "board":  # one stripe for each 100 m
        n, sheet = m // 100, _Sheet(4.0, 6.4)
        sheet.words(2.0, 1.6, far, 0.7, WHITE, "m")
        for k in range(n):
            y = 5.4 - 1.25 * k
            sheet.shape([(0.5, y), (3.5, y - 1.15), (3.5, y - 0.55), (0.5, y + 0.6)])
        return sheet, 0.25
    if says["sign"] == "part":
        w = _wide("Ausfahrt") + 2 * e + 2.6
        sheet = _Sheet(w, 2.6)
        sheet.words(e, 1.8, "Ausfahrt")
        sheet.arrow([(w - 2.5, 2.0), (w - 0.9, 0.6)], 0.4, 1.1)
        return sheet, 0.28
    if says["sign"] == "announce":
        name = says["name"] or "Ausfahrt"
        rows = ([says["number"]] if says["number"] else [])
        w = max(_wide(name), _wide(far), 4.0) + 2 * e
        sheet, foot = _Sheet(w, (2 + len(rows)) * LINE + 2 * e - LINE + 1.2), e + 1.1
        if rows:
            at = e + _mark(sheet, e, foot, says["kind"] == "crossing") + 0.6
            sheet.words(at, foot, rows[0])
            foot += LINE
        sheet.words(e, foot, name)
        sheet.words(e, foot + LINE, far)
        return sheet, LETTER_M
    if says["sign"] == "ways":
        across = max(_across(says["to"], says["refs"]), _across(says["ahead"], says["ahead_refs"]))
        up, off = (len(a) + bool(b) for a, b in ((says["ahead"], says["ahead_refs"]), (says["to"], says["refs"])))
        x, tall = e + 5.0, max(up, 1) * LINE + off * LINE + 2 * e + 1.2
        sheet = _Sheet(x + across + e, max(tall, 7.0))
        foot = sheet.h - e - 0.2
        first = foot - (off - 1) * LINE if off else foot
        _places(sheet, e + 2.6, e + 1.1, says["ahead"], says["ahead_refs"])
        _places(sheet, x, first, says["to"], says["refs"])
        sheet.arrow([(e + 0.9, sheet.h - e - 1.6), (e + 0.9, e)], 0.5, 1.7)
        mid = first + (foot - first) / 2 - 0.5
        sheet.arrow([(e + 0.9, mid + 1.6), (e + 1.9, mid + 0.4), (x - 0.6, mid - 0.4)], 0.5, 1.5)
        sheet.words(e, sheet.h - e, far, SMALL)
        return sheet, LETTER_M
    if says["sign"] == "exit":
        rows = len(says["to"]) + bool(says["refs"])
        w = _across(says["to"], says["refs"]) + 2 * e + 3.0
        sheet = _Sheet(w, max(rows * LINE + 2 * e - LINE + 1.2, 3.4))
        _places(sheet, e, e + 1.1, says["to"], says["refs"])
        sheet.arrow([(w - e - 2.0, sheet.h / 2 + 1.0), (w - e, sheet.h / 2 - 1.0)], 0.5, 1.4)
        return sheet, LETTER_M
    shown = ["P", *says["symbols"]]  # a service area or a car park
    name, size = says["name"], 2.4
    w = max(_wide(name), len(shown) * (size + 0.5) - 0.5 + (0 if m else 3.0), _wide(far)) + 2 * e
    sheet = _Sheet(w, 2 * e + size + (LINE if name else 0.0) + (LINE if m else 0.0))
    foot = e + 1.0
    if name:
        sheet.words(e, foot, name)
        foot += LINE
    for k, what in enumerate(shown):
        _symbol(sheet, e + k * (size + 0.5), foot - 0.85, size, what)
    if m:
        sheet.words(e, sheet.h - e, far)
    else:
        sheet.arrow([(w - e - 2.0, sheet.h - e - 0.2), (w - e, sheet.h - e - 2.2)], 0.5, 1.4)
    return sheet, LETTER_M


def layout(text: str) -> tuple[tuple[float, float], Callable[[int, int], Image.Image]]:
    """A board's width and height (m) from its text, and what draws it at a size in pixels."""
    sheet, capital = _sheet(json.loads(text))
    capital = min(capital, MOST_M / sheet.w)
    return (round(sheet.w * capital, 3), round(sheet.h * capital, 3)), sheet.draw
