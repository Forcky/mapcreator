"""Race tracks: what a purpose-built circuit has that a public road doesn't.

A job whose route runs mostly on `highway=raceway` is a race track. The road itself is built as any circuit's
(`core.circuit`); what stands on and beside it comes from one module per item in this package (`ORDER`). The pipeline
stages call each module that exists through the functions below, all of them optional, so an item is added by adding its
module and nothing else.

    patches(venue, ctx) -> list[Patch]        ground other than the road: a pit lane, a link road, a gravel trap
    plan(venue, ctx) -> list[dict]            what is built and where, as JSON records in the region's metres
    build(records, ctx) -> Built              the meshes of those records, on the ground as built
    layout(ctx, lay) -> Built                 what one layout has to itself: its paint, dummies, AI lines and data files

`plan` and `build` run in the mesh stage, in `ORDER`: each sees the ground the ones before it took (`Context.zones`).
`layout` runs in the track stage, once for each layout. What a module knows of the place comes from `Venue`
(`01_route/venue.json`): OpenStreetMap's ways near the raceway, and the facts kept for that venue
(`providers.venues`). Where neither says, a module follows a published standard and marks its records `estimated`.
"""

from __future__ import annotations

import importlib
import importlib.util
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import cached_property
from types import ModuleType

import numpy as np
import shapely
from PIL import Image

from mapcreator.core.ai_line import AiLine
from mapcreator.core.circuit import is_closed
from mapcreator.core.scene import Dummy, LocalFrame, Material, Mesh

FORMAT_VERSION = 1

# Every item, in the order it's planned and built. A name with no module yet is passed over.
ORDER = ("paddock", "run_off", "pit_lane", "layouts", "ripple_strips", "lips", "markings", "barriers", "pit_buildings",
         "stands", "footbridges", "marshal_posts", "start_lights", "cameras", "crowd",
         "rubber", "corner_names", "extras")

# A corner: the road turns this much one way, at least this tightly somewhere.
CORNER_MIN_DEG = 25.0
CORNER_RADIUS_M = 200.0
CORNER_EDGE_RADIUS_M = 400.0  # and it starts and ends where the road is straighter than this
CORNER_JOIN_M = 10.0  # two bends the same way with less than this between them are one corner


@dataclass(frozen=True)
class Venue:
    """`01_route/venue.json`: the place, in the region's metres.

    `ways`, `barriers`, `areas` (sand and gravel) and `buildings` (with any `building:part`s) are OSM's:
    {"id", "tags", "xy"}, a way with its `role` ("circuit", "pit_lane", "link", "raceway" or "service"; a paved area
    mapped as one has `area=yes`) and `meets`, [{"node", "at_m"}], where it shares a node with the route.
    `paths` are the footpaths near the route ({"id", "tags", "xy"}).
    `facts` are the venue's own (`providers.venues`), by name; each is a dict (or a list of them) with its `source`,
    `licence` and `estimated`, and its lon/lat turned into metres (`xy`). Among them the
    route stage puts `paths_over`, the paths over the route as `core.rail_and_paths` finds them: the footbridges."""

    raceway: int
    name: str | None
    ways: list[dict] = field(default_factory=list)
    barriers: list[dict] = field(default_factory=list)
    areas: list[dict] = field(default_factory=list)
    buildings: list[dict] = field(default_factory=list)
    facts: dict = field(default_factory=dict)
    paths: list[dict] = field(default_factory=list)

    @classmethod
    def from_json(cls, doc: dict) -> Venue:
        return cls(raceway=doc["raceway"], name=doc.get("name"), ways=doc.get("ways", []),
                   barriers=doc.get("barriers", []), areas=doc.get("areas", []),
                   buildings=doc.get("buildings", []), facts=doc.get("facts", {}),
                   paths=doc.get("paths", []))

    def role(self, role: str) -> list[dict]:
        return [w for w in self.ways if w["role"] == role]

    @property
    def karts(self) -> bool:
        """Whether karts race here rather than cars, by its facts (`karts`) or by OpenStreetMap's `sport` of the lap."""
        return bool(self.facts.get("karts")) or any("kart" in str(w["tags"].get("sport") or "").lower()
                                                    for w in self.role("circuit"))


@dataclass(frozen=True)
class Corner:
    number: int  # from 1, in the order the route drives them from the start line
    from_m: float  # along the route; `to_m` is past the lap's length where the corner runs over the join
    apex_m: float  # its tightest place
    to_m: float
    inside: str  # "L" or "R" of the route's direction
    radius_m: float  # at the apex
    turn_deg: float


OVERHEAD_M = 2.0  # the top of the ground this far over the road is another road's: a bridge over it, the lap's own at
# PF International


@dataclass
class Patch:
    """Ground other than the road, cut into the terrain and joined to the road's edge by the mesh stage."""

    id: str  # unique on the track; lowercase, digits and _
    outline: shapely.Polygon  # in the region's metres; what lies over the road is taken off it
    height: Callable[[np.ndarray, np.ndarray], np.ndarray]  # (e, n) -> metres
    key: str  # the surface's KEY (`core.package`), or "" for ground drawn only
    material: str
    drive_height: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None  # an unseen driven surface under it
    centreline: np.ndarray | None = None  # (n, 2), for a road: its texture runs along it, else it's laid flat
    half_width: float | np.ndarray | None = None
    repeat_m: float = 4.0  # its texture's repeat: both ways laid flat, along the line on a road
    folds: list | None = None  # the lines its surface is shaped along (LineStrings); without them a square grid's


@dataclass
class Built:
    """What an item made. `zones` is the ground it takes, which later items, trees and buildings keep off."""

    meshes: list[Mesh] = field(default_factory=list)
    materials: dict[str, Material] = field(default_factory=dict)
    textures: dict[str, Image.Image] = field(default_factory=dict)
    records: list[dict] = field(default_factory=list)
    zones: shapely.Geometry | None = None
    dummies: list[Dummy] = field(default_factory=list)  # `layout` only
    ai_lines: dict = field(default_factory=dict)  # `layout` only: file name in ai/ -> `ai_line.AiLine`
    data: dict[str, str] = field(default_factory=dict)  # `layout` only: file name in data/ -> its ASCII text
    # The faces with words on them in a texture's picture, in shares of it, for a country that drives on the right
    # (`core.keep_right.words`).
    words: dict[str, list[tuple[float, float, float, float]]] = field(default_factory=dict)


@dataclass
class Context:
    """The track as built so far. Stations are the route's, one every metre or so; left and right are the route's."""

    s: np.ndarray
    xy: np.ndarray
    z: np.ndarray
    heading: np.ndarray  # radians, east = 0, anticlockwise
    curvature: np.ndarray  # + turning left
    half_left: np.ndarray
    half_right: np.ndarray
    slope_left: np.ndarray  # fall from the centre to that edge
    slope_right: np.ndarray
    frame: LocalFrame
    ground: Callable[[np.ndarray, np.ndarray], np.ndarray]  # (e, n) -> the top of the ground and tarmac as built
    start_m: float  # the start/finish line, along the route; a hillclimb's start
    tarmac: shapely.Geometry  # the road and every sealed patch
    corners: list[Corner] = field(default_factory=list)
    patches: list[Patch] = field(default_factory=list)
    zones: dict[str, shapely.Geometry] = field(default_factory=dict)  # by item
    records: dict[str, list[dict]] = field(default_factory=dict)  # by item: what the ones before planned
    grid: list[tuple[float, float]] = field(default_factory=list)  # `layout` only: (metres along it, + = left)
    line: AiLine | None = None  # `layout` only: the racing line, as fast_lane.ai has it
    road: shapely.Geometry | None = None  # the road alone, before and after the patches are cut
    finish_m: float | None = None  # a hillclimb's finish line, along the route; None for a circuit
    crossing: shapely.Geometry | None = None  # the roads drawn under or over the track, and its bridges' kerbs
    bridge_kerbs: shapely.Geometry | None = None  # its own bridges' kerbs alone, with their walls on them
    bare: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None  # the elevation data's own heights, while the
    # patches are cut: `ground` far from the road is only as fine as the terrain's mesh
    sealed: shapely.Geometry | None = None  # the track stage only: the road and every sealed patch the mesh stage cut
    loop: Context | None = None  # along another of the track's layouts only: the main lap's own

    @property
    def closed(self) -> bool:
        """Whether the route is a lap, rather than a run from one end to the other."""
        return is_closed(self.xy)

    @property
    def length(self) -> float:
        return float(self.s[-1])

    @cached_property
    def _turned(self) -> np.ndarray:
        """The heading, on past half a turn: made once, as `at` is asked thousands of times."""
        return np.unwrap(self.heading)

    def at(self, d: float) -> dict:
        """The road at `d` metres along the route, round again past the end of a lap."""
        d = float(d) % self.length if is_closed(self.xy) else float(d)

        def f(a):
            return float(np.interp(d, self.s, a))

        return {"e": f(self.xy[:, 0]), "n": f(self.xy[:, 1]), "z": f(self.z),
                "heading": f(self._turned), "half_left": f(self.half_left),
                "half_right": f(self.half_right), "slope_left": f(self.slope_left),
                "slope_right": f(self.slope_right)}

    def beside(self, d: float, offset: float) -> tuple[float, float]:
        """(east, north) `offset` metres left of the centreline (negative: right) at `d`."""
        p = self.at(d)
        return p["e"] - np.sin(p["heading"]) * offset, p["n"] + np.cos(p["heading"]) * offset

    def station(self, e: float, n: float) -> tuple[float, float]:
        """The nearest place on the route to a point: (metres along it, metres left of the centreline)."""
        line = shapely.LineString(self.xy)
        d = float(line.project(shapely.Point(e, n)))
        p = self.at(d)
        return d, float(-np.sin(p["heading"]) * (e - p["e"]) + np.cos(p["heading"]) * (n - p["n"]))


def items() -> Iterator[tuple[str, ModuleType]]:
    """The modules of this package there are, in `ORDER`."""
    for name in ORDER:
        if importlib.util.find_spec(f"{__name__}.{name}") is not None:
            yield name, importlib.import_module(f"{__name__}.{name}")


def corners(s: np.ndarray, curvature: np.ndarray, start_m: float = 0.0, closed: bool = True) -> list[Corner]:
    """The road's corners in the order it drives them from the start line: each stretch turning one way, tighter than
    CORNER_EDGE_RADIUS_M all through and CORNER_RADIUS_M somewhere, by CORNER_MIN_DEG or more."""
    s, k = np.asarray(s, dtype=float), np.asarray(curvature, dtype=float)
    step = float(s[1] - s[0])
    n = len(s) - 1 if closed else len(s)
    order = np.arange(n)
    if closed:  # start on the straightest road, so no corner runs over the array's ends
        order = (order + int(np.argmin(np.abs(k[:n])))) % n
    side = np.where(np.abs(k[order]) >= 1 / CORNER_EDGE_RADIUS_M, np.sign(k[order]), 0).astype(int)
    runs: list[list[int]] = []  # first, last (inclusive), side
    for i in np.flatnonzero(side):
        if runs and side[i] == runs[-1][2] and (i - runs[-1][1]) * step <= CORNER_JOIN_M:
            runs[-1][1] = int(i)
        else:
            runs.append([int(i), int(i), int(side[i])])
    lap = n * step
    found = []
    for a, b, sgn in runs:
        part = k[order[a:b + 1]]
        turn = abs(float(np.degrees(part.sum() * step)))
        tight = int(np.argmax(np.abs(part)))
        radius = 1 / abs(float(part[tight]))
        if turn < CORNER_MIN_DEG or radius > CORNER_RADIUS_M:
            continue
        first = float(s[order[a]])
        found.append(Corner(0, first, first + tight * step, first + (b - a) * step, "L" if sgn > 0 else "R",
                            radius, turn))
    found.sort(key=lambda c: (c.apex_m - start_m) % lap if closed else c.apex_m)
    return [Corner(i + 1, c.from_m, c.apex_m, c.to_m, c.inside, c.radius_m, c.turn_deg)
            for i, c in enumerate(found)]
