"""A motorway as its own country builds one: how wide its lanes are, the hard shoulder beside them, where the mapped line
runs in it, and its own lines (`road_rules.RoadRules.motorway`). A country without these has a motorway drawn as any other
wide road is.

**Across** (`GERMANY`, from the guideline RAA's cross-sections RQ 31 and RQ 36 as others quote them, read 1 Jan 2027: a
report of the Bundestag's research service, WD 5-084/22; a lecture of the Karlsruhe Institute of Technology; a drawing of the
A 7 by the government of Lower Franconia). From the median out:
- two lanes of 3.75 m between strips of seal of 0.75 m, then a hard shoulder of 3 m;
- with three lanes or more, the one on the outside is 3.75 m and the others 3.5 m, the strip at the median 0.5 m, and the hard
  shoulder 2.5 m. Ours are all drawn equally wide, the middle of those.

**The line OpenStreetMap maps** is taken for the middle of the lanes, unless `placement` says which lane it runs in. A lane
that only leaves or joins (`turn:lanes`) lies outside the others, whose middle stays where it was. The shoulder is there
unless `shoulder` says it isn't.

**The cars keep to the lanes:** the shoulder is part of the sealed road, but the AI's line stays off it
(`layout.RoadModel.aside_left`).

**Lines** (`GERMANY`, from the guideline RMS, part 1, 1993): lanes are parted by dashes of 6 m and gaps of 12 m, 0.15 m wide. The
line at each edge is 0.3 m wide and unbroken. A lane that leaves or joins is parted from the others by dashes of 6 m and gaps
of 6 m, 0.3 m wide. `core.lane_marks` paints them all.

**The median has a barrier** (`medians`): where no barrier is mapped there, a guard rail stands along our own side of it. The
guideline RPS 2009 asks for one in every median of a road as fast as this; of which kind isn't known, so it's made up.

**Trees** stand CLEARED_M or more from either carriageway: that strip is kept clear of them. How wide it is varies, so ours is
an estimate.

Everything here is in metres left of the route, which on a road in a mirror (`core.keep_right`) is the driver's own side too."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import shapely

MEDIAN_M = 35.0  # the other carriageway's mapped line is no further from ours than this, or they're roads of their own
CLEARED_M = 9.0  # no tree this near the seal
ONE_WAY = ("yes", "true", "1")
LEAVES = frozenset({"left", "slight_left"})  # as `turn:lanes` has a lane on the driver's own side that leaves...
JOINS = "merge_to_right"  # ...and one that joins
TAGS = ("placement", "shoulder", "shoulder:both", "shoulder:left", "shoulder:right")
_PLACEMENT = re.compile(r"(left_of|middle_of|right_of):(\d+)")


@dataclass(frozen=True)
class MotorwayRules:
    two_m: float = 3.75  # each of two lanes
    outer_m: float = 3.75  # of three or more, the one on the outside...
    inner_m: float = 3.5  # ...and each of the others
    strip_m: tuple[float, float] = (0.75, 0.75)  # the seal between the lanes and the shoulder, and at the median
    strip_wide_m: tuple[float, float] = (0.75, 0.5)  # and with three lanes or more
    shoulder_m: tuple[float, float] = (3.0, 2.5)  # the hard shoulder beside two lanes, and beside more
    dash_m: tuple[float, float] = (6.0, 12.0)  # a dash between two lanes, and its gap
    block_m: tuple[float, float] = (6.0, 6.0)  # beside a lane that leaves or joins
    line_m: float = 0.15
    broad_m: float = 0.3  # the lines at the edges, and beside a lane that leaves or joins
    blue_signs: bool = False  # at exits and service areas (`core.motorway_signs`), as in Germany

    def strips(self, lanes: int) -> tuple[float, float]:
        return self.strip_m if lanes <= 2 else self.strip_wide_m

    def marking(self, c: Carriageway) -> dict:
        """What `core.lane_marks` needs to paint a carriageway's lines, for `03_section/lanes.json`."""
        return {"lane_m": round(c.lane_m, 4), "from_m": round(c.from_m, 4), "aside": c.aside, "strip_m": list(self.strips(c.lanes)),
                "dash_m": list(self.dash_m), "block_m": list(self.block_m), "line_m": self.line_m, "broad_m": self.broad_m}


GERMANY = MotorwayRules(blue_signs=True)


@dataclass(frozen=True)
class Carriageway:
    """One run's lanes: how many there are, how many of them, on the driver's own side, leave or join, how wide each is, and
    where their left edge is, left of the route. `left` and `right`: the seal's edges, the shoulder not counted."""
    lanes: int
    aside: int
    lane_m: float
    from_m: float
    left: float
    right: float
    shoulder: float


def carriageway(tags: dict, rules: MotorwayRules) -> Carriageway | None:
    """A run's, or None for a road that isn't a motorway's carriageway with two lanes or more."""
    lanes = str(tags.get("lanes") or "")
    if tags.get("highway") != "motorway" or str(tags.get("oneway") or "yes") not in ONE_WAY or not (
            lanes.isdigit() and 2 <= int(lanes) <= 7):
        return None
    n = int(lanes)
    turns = [set(t.split(";")) for t in str(tags.get("turn:lanes") or "").split("|")]
    aside = 0
    if len(turns) == n:
        while aside < n - 1 and turns[aside] and (turns[aside] <= LEAVES or JOINS in turns[aside]):
            aside += 1
    through = n - aside
    lane_m = rules.two_m if through <= 2 else (rules.outer_m + (through - 1) * rules.inner_m) / through
    at = _PLACEMENT.fullmatch(str(tags.get("placement") or ""))
    if at is not None and 1 <= int(at[2]) <= n:
        # From the lanes' left edge to the route's line.
        from_m = (int(at[2]) - {"left_of": 1.0, "middle_of": 0.5, "right_of": 0.0}[at[1]]) * lane_m
    else:
        from_m = (aside + through / 2) * lane_m
    strip = rules.strips(n)
    return Carriageway(n, aside, lane_m, from_m, from_m + strip[0], n * lane_m - from_m + strip[1],
                       rules.shoulder_m[0 if through <= 2 else 1] if _shoulder(tags) else 0.0)


def _shoulder(tags: dict) -> bool:
    """Whether there's a hard shoulder on the driver's own side: yes where nothing is mapped."""
    said = tags.get("shoulder:left") or tags.get("shoulder:both")
    return said != "no" if said else tags.get("shoulder") not in ("no", "none", "right")


@dataclass(frozen=True)
class Plan:
    """What `plan` finds: the stations on a motorway, what each half of the road gains over what it was, how much of the left
    one is the hard shoulder, and each run's lanes."""
    on: np.ndarray
    more_left: np.ndarray
    more_right: np.ndarray
    shoulder: np.ndarray
    runs: list[Carriageway | None]
    rules: MotorwayRules


def plan(run: np.ndarray, runs: Sequence[dict], half_m: np.ndarray, rules: MotorwayRules | None,
         eased: Callable[[np.ndarray], np.ndarray], unsealed: np.ndarray) -> Plan | None:
    """A route's motorways, or None without one. `run` is each station's run in `runs` (`runs.json`), `half_m` half the
    width each had before it was `eased` along the road."""
    found = [carriageway(r["tags"], rules) if rules is not None and not r.get("reversed") else None for r in runs]
    on = np.array([f is not None for f in found], bool)[run] & ~np.asarray(unsealed, bool)
    if not on.any():
        return None

    def each(name: str) -> np.ndarray:
        return np.array([0.0 if f is None else getattr(f, name) for f in found])[run]

    shoulder = np.where(on, each("shoulder"), 0.0)
    return Plan(on, eased(np.where(on, each("left") + shoulder - half_m, 0.0)),
                eased(np.where(on, each("right") - half_m, 0.0)), eased(shoulder), found, rules)


def medians(xy: np.ndarray, heading: np.ndarray, run: np.ndarray, runs: Sequence[dict], on: np.ndarray) -> np.ndarray:
    """The stations `on` a motorway with the other carriageway beside them across a median, on the driver's far side.
    `runs` have its lines (`other_carriageway`, `runs.json`)."""
    out = np.zeros(len(xy), bool)
    for k, r in enumerate(runs):
        rows = np.flatnonzero((run == k) & on)
        lines = [np.asarray(line, float) for line in r.get("other_carriageway") or [] if len(line) > 1]
        if not len(rows) or not lines:
            continue
        other = shapely.MultiLineString(lines)
        points = shapely.points(np.asarray(xy, float)[rows, :2])
        near = shapely.get_coordinates(shapely.line_interpolate_point(other, shapely.line_locate_point(other, points)))
        off = near - np.asarray(xy, float)[rows, :2]
        h = np.asarray(heading, float)[rows]
        out[rows] = (np.hypot(*off.T) <= MEDIAN_M) & (-np.sin(h) * off[:, 0] + np.cos(h) * off[:, 1] < 0)
    return out


def cleared(xy: np.ndarray, run: np.ndarray, runs: Sequence[dict], on: np.ndarray, half_m: float) -> shapely.Geometry | None:
    """The ground along the stations `on` a motorway, and along its other carriageway, where no tree stands; None without one.
    `half_m`: the widest half of the road."""
    rows = np.flatnonzero(on)
    parts = [shapely.LineString(np.asarray(xy, float)[p, :2]) for p in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)
             if len(p) > 1]
    other = [shapely.LineString(line) for k in np.unique(np.asarray(run)[rows]) for line in runs[k].get("other_carriageway") or []
             if len(line) > 1]
    return shapely.union_all([*parts, *other]).buffer(half_m + CLEARED_M) if parts else None


NEAR_ROWS = 10  # stations to either side whose width counts too, where a slip road parts from the motorway


def beside(xy: np.ndarray, half: np.ndarray, beyond_m: float) -> shapely.Geometry:
    """The ground within `beyond_m` of the road's edge, which a building may not reach, by how wide the road is there
    (`half`, the wider side's at each station). Along any other road its widest half does for the whole of it. A slip road
    through a service area is a third as wide as the motorway, and the roof over the fuel pumps stands right beside it."""
    xy, half = np.asarray(xy, float)[:, :2], np.asarray(half, float)
    n = len(xy)
    return shapely.union_all([shapely.LineString(xy[a:a + NEAR_ROWS + 1]).buffer(
        float(half[max(a - NEAR_ROWS, 0):a + 2 * NEAR_ROWS + 1].max()) + beyond_m) for a in range(0, n - 1, NEAR_ROWS)])
