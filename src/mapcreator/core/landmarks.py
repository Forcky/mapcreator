"""Tall landmarks seen from the road: silos, tanks, water towers, wind turbines, masts, lighthouses, windmills,
chimneys and the like, as KN5 meshes.

A provider hands over `Landmark`s where they're mapped: nothing is placed by rule. What the source doesn't say of one
(its height, its width, a turbine's rotor) is a typical size for its kind (`complete`), and `Landmark.estimated` names
it, so the build's report and ATTRIBUTION.txt can say so.

**Near and far.** One whose base stands on the track's own ground (`reach_m` from the centreline, as a power tower's
does) is built there. The tall kinds are seen from much further off (`view_m`), past where that ground ends. Those are
built only where some point of the road sees them over the hills between (`seen`), and stand on `core.far_ground`'s
coarse ground, which the scenery stage builds out to them, so none floats in the sky.

**Cheap.** The game's lodOut had no visible effect on a mesh (docs/ac-format.md, the paddock fences), so what's drawn is
kept small instead: a far lattice has fewer, thicker members than a near one, and everything but the rotors is packed
into a few meshes.

**Turning.** A turbine's rotor and a farm windmill's wheel are each a mesh with a `Mesh.pivot`: the KN5 writer hangs it
from a node of its own at its hub, which a track script (`script`) turns. Without Custom Shaders Patch, or if the script
doesn't run, they stand still. They all face the same way, `WIND_FROM_DEG`, an estimate.

**Collision.** An invisible prism (`COLLIDER`) round each one a car can reach. Nothing here is a physics mesh otherwise.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import shapely
from PIL import Image
from scipy.spatial import cKDTree

from mapcreator.core import power, reach, sprites
from mapcreator.core.scene import LocalFrame, Material, Mesh

TURBINE, MAST, WATER_TOWER, TANK, SILO = "wind_turbine", "mast", "water_tower", "tank", "silo"
LIGHTHOUSE, WINDPUMP, WINDMILL, CHIMNEY = "lighthouse", "windpump", "windmill", "chimney"
FIRE_TOWER, HEADFRAME, COOLING_TOWER, CITY_TOWER = "fire_tower", "headframe", "cooling_tower", "city_tower"
KINDS = (TURBINE, MAST, WATER_TOWER, TANK, SILO, LIGHTHOUSE, WINDPUMP, WINDMILL, CHIMNEY, FIRE_TOWER, HEADFRAME,
         COOLING_TOWER, CITY_TOWER)

# The kinds drawn past the track's own ground, and how far from the centreline at most. One is drawn as far off as
# VIEW_PER_M times its height, where it's still about a degree and a half tall. The rest are drawn only on that ground.
VIEW_M = {TURBINE: 6000.0, MAST: 3000.0, CHIMNEY: 3000.0, COOLING_TOWER: 5000.0, LIGHTHOUSE: 3000.0, SILO: 2000.0,
          WATER_TOWER: 2000.0, CITY_TOWER: 12000.0}
VIEW_PER_M = 40.0
CITY_VIEW_PER_M = 90.0  # a city's own tower stands out on its skyline: the one on kunanyi / Mount Wellington, 130 m, 7 km from Hobart's streets
# A wind turbine with this many buildings this near is one on a city roof, never a wind farm's (`out_of_town`).
TOWN_BUILDINGS, TOWN_M = 15, 250.0
MAX_FAR = 200  # past the track's own ground, the nearest this many
FAR_DETAIL_M = 900.0  # a lattice further than this from the road is drawn with fewer, thicker members

CLEAR_OF_EDGE_M = 1.0  # a landmark whose base would come this near the road's edge is misplaced: left out
COLLIDE_WITHIN_M = 20.0  # of the road's edge: a car leaving the road reaches no further (`scenery.TRUNK_REACH_M`)
COLLIDER = "1WALL_LANDMARK"
SINK_M = 2.5  # as a power tower's legs (`power.LEG_SINK_M`): the terrain mesh sits metres off the DEM on coarse cells
FAR_SINK_M = 12.0  # on the far ground, coarser still; and within EDGE_M of where the two meet, metres apart
EDGE_M = 50.0

ROTOR = "MC_ROTOR_"  # MC_ROTOR_<k>: the node a script turns (`Mesh.pivot`), and its mesh's name
SCRIPT_FILE = "landmarks.lua"
WIND_FROM_DEG = 270.0  # what every rotor faces: southern Australia's prevailing westerlies, an estimate
TIP_SPEED_MS = 75.0  # a large turbine's blade tips at work, about: 16 rpm at 90 m across, 10 rpm at 140 m
MAX_RPM = 120.0  # a small turbine really spins faster, which at the game's frame rate only flickers
WINDPUMP_RPM = 30.0

WHITE, STEEL, CONCRETE, BRICK, DARK, GOLD = "lm_white", "lm_steel", "lm_concrete", "lm_brick", "lm_dark", "lm_gold"
METAL, TIMBER, CABLE = power.METAL, power.TIMBER, power.CABLE
_MATTE = {"ksAmbient": 0.38, "ksDiffuse": 0.5, "ksSpecular": 0.03, "ksSpecularEXP": 12.0}
PROPERTIES = {WHITE: {"ksAmbient": 0.4, "ksDiffuse": 0.55, "ksSpecular": 0.08, "ksSpecularEXP": 25.0},
              STEEL: {"ksAmbient": 0.38, "ksDiffuse": 0.5, "ksSpecular": 0.25, "ksSpecularEXP": 30.0},
              CONCRETE: _MATTE, BRICK: _MATTE, GOLD: {"ksAmbient": 0.38, "ksDiffuse": 0.5, "ksSpecular": 0.25, "ksSpecularEXP": 30.0},
              DARK: {"ksAmbient": 0.35, "ksDiffuse": 0.4, "ksSpecular": 0.3, "ksSpecularEXP": 50.0}}

ATTRIBUTION_NOTE = ("The silos, tanks, towers, wind turbines and other landmarks stand where they're mapped. Where no "
                    "source gives one's size, it's a typical one for its kind: an estimate. Which way the turbines face "
                    "and how fast they turn are estimates too.")


@dataclass
class Landmark:
    kind: str
    xy: np.ndarray  # (2,) region CRS
    height: float | None = None  # metres above the ground to the top: a turbine's blade tip at its highest
    diameter: float | None = None  # its body's width
    hub: float | None = None  # a turbine's
    rotor: float | None = None  # a turbine's or windpump's rotor's diameter
    style: str = ""  # a mast's "lattice", "guyed" or "pole"; a silo's or tank's "steel" or "concrete"; a city tower's drum "gold"
    drums: tuple[tuple[float, float, float | None], ...] = ()  # a city tower's rooms round its shaft: from this height to that, so wide
    shaft: float | None = None  # and how high its concrete goes: a mast stands on that
    name: str = ""
    ref: str = ""  # the source's id
    source: str = ""  # which provider: its attribution's key
    also: set[str] = field(default_factory=set)  # the others that gave it a size (`merged`)
    footprint: shapely.Polygon | None = None
    estimated: set[str] = field(default_factory=set)
    published: set[str] = field(default_factory=set)  # sizes from what's written about it, not from the source

    def __post_init__(self) -> None:
        self.xy = np.asarray(self.xy, dtype=float).reshape(2)


# ----- what the sources say ----------------------------------------------------

ROUND = 0.78  # 4 pi A / P^2: a circle drawn with six sides or more is rounder than this


def roundness(p: shapely.Polygon) -> float:
    return float(4.0 * np.pi * p.area / max(p.length, 1e-6) ** 2)


def from_footprint(lm: Landmark, poly: shapely.Polygon) -> list[Landmark]:
    """`lm` standing on its mapped outline: one as wide as the outline where that's round, and a row of them along one
    that's long and narrow (a bank of silos drawn as one). [] for an outline that's neither: it's no single cylinder."""
    if poly.is_empty or poly.area < 0.5:
        return []
    if roundness(poly) >= ROUND:
        c = poly.centroid
        d = 2.0 * float(np.sqrt(poly.area / np.pi))
        return [replace(lm, xy=np.array([c.x, c.y]), diameter=lm.diameter or d, footprint=poly,
                        estimated=set(lm.estimated))]
    if lm.kind != SILO:
        return []
    box = poly.minimum_rotated_rectangle
    if box.geom_type != "Polygon" or poly.area < 0.7 * box.area:
        return []
    c = np.asarray(box.exterior.coords)[:4]
    a, b = c[1] - c[0], c[2] - c[1]
    along, across = (a, b) if np.hypot(*a) >= np.hypot(*b) else (b, a)
    length, width = float(np.hypot(*along)), float(np.hypot(*across))
    if width < 2.0 or length / width > 20:
        return []
    n = max(round(length / width), 1)
    mid, step = c.mean(axis=0), along / n
    return [replace(lm, xy=mid + (k - (n - 1) / 2) * step, diameter=min(width, length / n), footprint=poly,
                    ref=f"{lm.ref}#{k}" if n > 1 else lm.ref, estimated=set(lm.estimated)) for k in range(n)]


SAME_M = {TURBINE: 60.0, MAST: 60.0, SILO: 12.0, TANK: 12.0}  # two sources' landmarks this near are one
SAME_OTHER_M = 40.0
_LIKE = {TANK: WATER_TOWER, WINDMILL: WINDPUMP, FIRE_TOWER: MAST, CITY_TOWER: MAST}  # kinds the sources mix up


def merged(first: list[Landmark], second: list[Landmark]) -> list[Landmark]:
    """Both sources' landmarks, each once: one of `second` that `first` has too gives it only the sizes it lacks."""
    out = [replace(a, estimated=set(a.estimated), also=set(a.also)) for a in first]
    if not out:
        return out + list(second)
    tree = cKDTree([a.xy for a in out])
    extra = []
    for b in second:
        near = [(float(np.hypot(*(out[i].xy - b.xy))), i) for i in tree.query_ball_point(
            b.xy, SAME_M.get(b.kind, SAME_OTHER_M)) if _LIKE.get(out[i].kind, out[i].kind) == _LIKE.get(b.kind, b.kind)]
        if not near:
            extra.append(b)
            continue
        i = min(near)[1]
        a = out[i]
        if b.kind == CITY_TOWER != a.kind:  # the first has it as a mast
            out[i] = b
            continue
        for key in ("height", "diameter", "hub", "rotor", "style"):
            if not getattr(a, key) and getattr(b, key):
                setattr(a, key, getattr(b, key))
                if b.source != a.source:
                    a.also.add(b.source)
    return out + extra


# ----- typical sizes -------------------------------------------------------------

DIAMETER_M = {MAST: 1.5, WATER_TOWER: 9.0, TANK: 7.0, SILO: 5.0, LIGHTHOUSE: 6.0, WINDPUMP: 2.0, WINDMILL: 7.0,
              CHIMNEY: 3.0, FIRE_TOWER: 4.0, HEADFRAME: 6.0, COOLING_TOWER: 70.0, CITY_TOWER: 7.0}
HEIGHT_M = {MAST: 40.0, WATER_TOWER: 25.0, LIGHTHOUSE: 15.0, WINDPUMP: 9.0, WINDMILL: 15.0, CHIMNEY: 30.0,
            FIRE_TOWER: 18.0, HEADFRAME: 18.0, COOLING_TOWER: 110.0, CITY_TOWER: 190.0}
ROTOR_M = 100.0
MONOPOLE_M = 30.0
GUYED_M = 90.0  # a mast higher than this has guy wires, where the map doesn't say what it's like and it's not in a town
CELL_M = 1.35  # silos whose centres are within this many diameters stand side by side: a bank of them
# In a bank of three or more, cells this wide are taken for a railway's concrete elevator, not farm silos.
CONCRETE_CELL_M = (7.5, 12.5)
CONCRETE_SILO_M = 30.0
# A city tower: Auckland's Sky Tower is 328 m high on a shaft of 12 m, its rooms begin at 55% of that and its roof is at 72%.
SLENDER, DRUM_FROM, DRUM_TO, DRUM_WIDE = 27.0, 0.55, 0.65, 2.5
CONCRETE_TO, NO_DRUM_TO = 0.72, 0.9


def complete(found: Sequence[Landmark]) -> list[Landmark]:
    """Each landmark with every size its model needs, `estimated` naming those no source gave.

    A silo mapped as a point beside others is as wide as the gap to its neighbour allows: rows of silos all but touch."""
    out = [replace(a, estimated=set(a.estimated)) for a in found]

    def guess(a: Landmark, key: str, value) -> None:
        if not getattr(a, key):
            setattr(a, key, value)
            a.estimated.add(key)

    silos = [a for a in out if a.kind == SILO]
    xy = np.array([a.xy for a in silos]).reshape(-1, 2)
    gap = np.full(len(silos), np.inf)
    if len(silos) > 1:
        gap = cKDTree(xy).query(xy, k=2)[0][:, 1]
    for a, g in zip(silos, gap):
        guess(a, "diameter", float(np.clip(0.96 * g, 2.5, 16.0)) if g <= 17.0 else DIAMETER_M[SILO])
    for a, together in zip(silos, _banks(xy, np.array([a.diameter for a in silos]))):
        bank = together >= 3 and CONCRETE_CELL_M[0] <= a.diameter <= CONCRETE_CELL_M[1]
        guess(a, "style", "concrete" if bank or (a.height or 0) > 2.6 * a.diameter + 8 else "steel")
        guess(a, "height", CONCRETE_SILO_M if a.style == "concrete" and a.diameter >= CONCRETE_CELL_M[0]
              else float(np.clip(1.7 * a.diameter if a.diameter < 8 else 0.9 * a.diameter + 6, 4.0, 25.0)))
    for a in out:
        if a.kind == TURBINE:
            if not a.rotor and a.hub and a.height and a.height > a.hub:
                a.rotor = 2.0 * (a.height - a.hub)
            guess(a, "rotor", ROTOR_M)
            if not a.hub and a.height and a.height > 0.75 * a.rotor:
                a.hub = a.height - a.rotor / 2
            guess(a, "hub", float(np.clip(0.95 * a.rotor, 0.5 * a.rotor + 8.0, 140.0)))
            a.hub = max(a.hub, 0.5 * a.rotor + 3.0)  # the blades clear the ground
            a.height = a.hub + a.rotor / 2
            guess(a, "diameter", 0.045 * a.rotor)
            continue
        if a.kind == TANK:
            guess(a, "diameter", DIAMETER_M[TANK])
            guess(a, "height", float(np.clip(0.45 * a.diameter, 2.5, 9.0)))
        elif a.kind == MAST:
            guess(a, "style", "guyed" if (a.height or 0) > GUYED_M else "lattice")
            guess(a, "height", MONOPOLE_M if a.style == "pole" else HEIGHT_M[MAST])
            guess(a, "diameter", DIAMETER_M[MAST])
        elif a.kind == CITY_TOWER:
            guess(a, "height", HEIGHT_M[CITY_TOWER])
            guess(a, "diameter", max(a.height / SLENDER, 4.0))
            guess(a, "shaft", (CONCRETE_TO if a.drums else NO_DRUM_TO) * a.height)
            a.drums = tuple((lo, hi, wide or DRUM_WIDE * a.diameter) for lo, hi, wide in a.drums)
        elif a.kind != SILO:
            guess(a, "diameter", DIAMETER_M[a.kind] if a.kind != CHIMNEY or not a.height else a.height / 12.0)
            guess(a, "height", HEIGHT_M[a.kind])
        if a.kind == WINDPUMP:
            guess(a, "rotor", 0.33 * a.height)
        if a.kind == LIGHTHOUSE:  # a footprint can be its lantern's alone
            a.diameter = max(a.diameter, 0.2 * a.height)
    return out


def view_m(a: Landmark) -> float:
    """How far from the road it's drawn, past the track's own ground; 0 for a kind that isn't."""
    return min(VIEW_M.get(a.kind, 0.0), (CITY_VIEW_PER_M if a.kind == CITY_TOWER else VIEW_PER_M) * a.height)


def out_of_town(found: Sequence[Landmark], buildings: np.ndarray, town: Callable | None = None) -> list[Landmark]:
    """`found`, before `complete`, as they are among TOWN_BUILDINGS or more `buildings` (their middles) within TOWN_M, or
    where the country past them (`town`: easting, northing to whether there) is a town's. Less the wind turbines there that
    nothing says the size of, small ones on roofs: two of them in central Perth stood 145 m tall at a wind farm's typical
    size. And a tall mast there has no guy wires if the map doesn't say so: there's no room for them, and one's came down in a
    street in Melbourne."""
    tree = cKDTree(buildings) if len(buildings) else None

    def in_town(a: Landmark) -> bool:
        near = len(tree.query_ball_point(a.xy, TOWN_M)) if tree is not None else 0
        return near >= TOWN_BUILDINGS or (town is not None and bool(np.any(town(*a.xy))))

    out = []
    for a in found:
        if a.kind == TURBINE and not (a.rotor or a.hub or a.height) and in_town(a):
            continue
        tall = a.kind == MAST and not a.style and (a.height or 0) > GUYED_M
        out.append(replace(a, style="lattice", estimated=a.estimated | {"style"}) if tall and in_town(a) else a)
    return out


def once(found: Sequence[Landmark]) -> list[Landmark]:
    """`complete` landmarks less any standing where another does: a node inside its own outline, or one silo mapped as
    two things. The first is kept. A mast on a silo's or tower's own footprint is an aerial on its roof: left out."""
    out: list[Landmark] = []
    if not len(found):
        return out
    xy = np.array([a.xy for a in found])
    tree, gone = cKDTree(xy), np.zeros(len(found), bool)
    reach_m = max(max(a.diameter for a in found), 20.0)
    for i, a in enumerate(found):
        for j in tree.query_ball_point(xy[i], reach_m):
            b = found[j]
            if j == i or gone[j]:
                continue
            d = float(np.hypot(*(xy[i] - xy[j])))
            if a.kind == MAST and b.kind != MAST:
                gone[i] |= d < base_radius(b)
            elif j < i and not (b.kind == MAST and a.kind != MAST):
                gone[i] |= d < (20.0 if a.kind == b.kind == TURBINE else max(0.25 * min(a.diameter, b.diameter), 1.0))
    return [a for a, g in zip(found, gone) if not g]


def _banks(xy: np.ndarray, diameter: np.ndarray) -> np.ndarray:
    """How many silos stand side by side with each, itself among them."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(xy)
    if n < 2:
        return np.ones(n, int)
    a, b = cKDTree(xy).query_pairs(CELL_M * diameter.max() + 0.5, output_type="ndarray").T
    touch = np.hypot(*(xy[a] - xy[b]).T) <= CELL_M * np.minimum(diameter[a], diameter[b]) + 0.5
    label = connected_components(coo_matrix((np.ones(touch.sum()), (a[touch], b[touch])), shape=(n, n)), directed=False)[1]
    return np.bincount(label)[label]


def base_radius(a: Landmark) -> float:
    """How far its base reaches from its centre."""
    if a.kind == TURBINE:
        return a.diameter / 2
    if a.kind in (MAST, WINDPUMP):
        return a.diameter / 2 if a.kind == MAST and a.style != "lattice" else float(max(0.07 * a.height, 0.7) * np.sqrt(2))
    if a.kind == FIRE_TOWER:
        return 0.12 * a.height * np.sqrt(2)
    return a.diameter / 2


# ----- which to build ------------------------------------------------------------

@dataclass
class Plan:
    near: list[Landmark] = field(default_factory=list)  # on the track's own ground
    far: list[Landmark] = field(default_factory=list)  # past it
    near_edge: list[float] = field(default_factory=list)  # each near one's distance from the road's edge
    far_m: list[float] = field(default_factory=list)  # each far one's distance from the centreline
    on_road: int = 0  # left out: misplaced, on the road or a side road

    @property
    def everything(self) -> list[Landmark]:
        return self.near + self.far


def plan(found: Sequence[Landmark], centre_xy: np.ndarray, reach_m: float,
         edge: Callable[[np.ndarray], np.ndarray], blocked: shapely.Geometry | None = None) -> Plan:
    """Which landmarks to build, from `complete` ones: those whose base stands within `reach_m` of the centreline and off
    the road (`edge`: points' distance beyond its edge) and `blocked` ground, and past that the tall kinds, as far as
    `view_m` (still to be asked whether the road sees them, `seen`)."""
    out = Plan()
    if not len(found):
        return out
    xy = np.array([a.xy for a in found])
    d = shapely.distance(shapely.LineString(np.asarray(centre_xy)[:, :2]), shapely.points(xy))
    beyond = edge(xy)
    if blocked is not None:
        shapely.prepare(blocked)
    far = []
    for a, dist, e in zip(found, d, beyond):
        r = base_radius(a)
        if dist + r <= reach_m:
            if e < r + CLEAR_OF_EDGE_M or (blocked is not None and shapely.distance(blocked, shapely.Point(a.xy)) < r):
                out.on_road += 1
                continue
            out.near.append(a)
            out.near_edge.append(float(e))
        elif dist - r > reach_m and dist <= view_m(a):
            far.append((float(dist), len(far), a))
    for dist, _, a in sorted(far)[:MAX_FAR]:
        out.far.append(a)
        out.far_m.append(dist)
    return out


EYE_M = 1.2
SEEN_SHARE = 0.75  # seen where the sight line to this share of its height clears the ground between
SIGHT_STEP_M = 60.0
STATION_M = 150.0  # eyes along the road


def seen(landmarks: Sequence[Landmark], road: np.ndarray, ground: Callable) -> np.ndarray:
    """Whether some point of the road sees each landmark over the ground between (trees aren't counted). `road`: (n, 3)
    e, n, h along it, every metre or so; `ground(e, n)`: the heights, NaN where unknown (the sea), which hides nothing."""
    road = np.asarray(road, dtype=float)
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(road[:, :2], axis=0).T))]
    eyes = road[np.unique(np.searchsorted(s, np.arange(0.0, s[-1] + STATION_M, STATION_M)).clip(0, len(s) - 1))]
    eyes = eyes + [0.0, 0.0, EYE_M]
    out = np.zeros(len(landmarks), bool)
    for k, a in enumerate(landmarks):
        foot = float(np.nan_to_num(np.asarray(ground(a.xy[:1], a.xy[1:]), float)[0]))
        top = np.array([*a.xy, foot + SEEN_SHARE * a.height])
        way = top - eyes
        flat = np.hypot(way[:, 0], way[:, 1])
        near = np.flatnonzero(flat <= view_m(a) + STATION_M)
        if not len(near):
            continue
        n = max(int(flat[near].max() / SIGHT_STEP_M), 2)
        t = np.linspace(0.0, 1.0, n + 2)[1:-1]
        pts = eyes[near, None, :] + t[None, :, None] * way[near, None, :]
        g = np.asarray(ground(pts[..., 0].ravel(), pts[..., 1].ravel()), float).reshape(pts.shape[:2])
        clear = np.where(np.isfinite(g), pts[..., 2] - g, np.inf)
        # The first and last few metres are the road's own verge and the landmark's own foot.
        ends = (t[None, :] * flat[near, None] < 30.0) | ((1 - t[None, :]) * flat[near, None] < 30.0)
        out[k] = bool(np.where(ends, np.inf, clear).min(axis=1).max() > 0.0)
    return out


def standing_in(buildings: Sequence, landmarks: Sequence[Landmark]) -> np.ndarray:
    """Which buildings (`core.buildings.Building`s) are the landmarks themselves, so aren't drawn as buildings too: most
    of the footprint is under landmarks, or the landmark was mapped from that very outline."""
    out = np.zeros(len(buildings), bool)
    if not len(buildings) or not len(landmarks):
        return out
    discs = [a.footprint if a.footprint is not None else shapely.Point(a.xy).buffer(base_radius(a)) for a in landmarks]
    polys = [b.poly for b in buildings]
    tree = shapely.STRtree(discs)
    pairs = tree.query(polys, predicate="intersects")
    for i in np.unique(pairs[0]):
        over = shapely.union_all([discs[j] for j in pairs[1][pairs[0] == i]])
        out[i] = polys[i].intersection(over).area >= 0.5 * polys[i].area
    return out


def adopt_footprints(landmarks: Sequence[Landmark], buildings: Sequence) -> list[Landmark]:
    """Landmarks mapped as points with the round building each stands in, if any, for its outline: its width, and so
    that `standing_in` finds it."""
    out = list(landmarks)
    if not len(buildings):
        return out
    polys = [b.poly for b in buildings]
    tree = shapely.STRtree(polys)
    for k, a in enumerate(out):
        if a.footprint is not None or a.kind not in (SILO, TANK, WATER_TOWER, LIGHTHOUSE, CHIMNEY):
            continue
        for i in tree.query(shapely.Point(a.xy), predicate="intersects"):
            if polys[i].area < 1500.0 and roundness(polys[i]) >= 0.85:
                out[k] = from_footprint(a, polys[i])[0]
                break
    return out


# ----- models ----------------------------------------------------------------------

class _Parts:
    """Geometry by material, in the region's axes (e, n, h), as `power._meshes` packs it."""

    def __init__(self) -> None:
        self.parts: dict[tuple[str, bool], list] = {}

    def add(self, material: str, geometry, renderable: bool = True) -> None:
        self.parts.setdefault((material, renderable), []).append(geometry)

    def members(self, material: str, at: np.ndarray, p0, p1, radius, sides: int = 4) -> None:
        """Round members between points given from `at` (its foot)."""
        p0, p1 = np.atleast_2d(np.asarray(p0, float)), np.atleast_2d(np.asarray(p1, float))
        self.add(material, power._prisms(at + p0, at + p1, np.broadcast_to(np.asarray(radius, float), len(p0)), sides))

    def turned(self, material: str, at: np.ndarray, profile, sides: int = 16, tile_m: float = 4.0) -> None:
        self.add(material, _turned(at, profile, sides, tile_m))

    def box(self, material: str, at: np.ndarray, centre, along, up, half) -> None:
        """A box: `half` its half-sizes across, up and along; `along` and `up` unit vectors."""
        self.add(material, _box(at + np.asarray(centre, float), np.asarray(along, float), np.asarray(up, float), half))


def _turned(at: np.ndarray, profile, sides: int, tile_m: float):
    """A surface of revolution about the vertical at `at` (e, n, h): `profile` its (radius, height) up from the foot,
    each length shaded round but with a crease at every point of it. Textures repeat every `tile_m`."""
    prof = np.asarray(profile, dtype=float)
    ang = np.arange(sides + 1) * 2 * np.pi / sides
    ring = np.column_stack([np.cos(ang), np.sin(ang)])
    pos, nrm, uv, tri = [], [], [], []
    wrap = max(round(2 * np.pi * prof[:, 0].max() / tile_m), 1)
    along = np.r_[0.0, np.cumsum(np.hypot(*np.diff(prof, axis=0).T))] / tile_m
    for k in range(len(prof) - 1):
        (r0, h0), (r1, h1) = prof[k], prof[k + 1]
        length = np.hypot(r1 - r0, h1 - h0)
        if length < 1e-6:
            continue
        out, up = (h1 - h0) / length, (r0 - r1) / length
        base = sum(len(p) for p in pos)
        n = np.column_stack([ring * out, np.full(sides + 1, up)])
        for r, h, v in ((r0, h0, along[k]), (r1, h1, along[k + 1])):
            pos.append(np.column_stack([at[0] + ring[:, 0] * r, at[1] + ring[:, 1] * r, np.full(sides + 1, at[2] + h)]))
            nrm.append(n)
            uv.append(np.column_stack([ang / (2 * np.pi) * wrap, np.full(sides + 1, v)]))
        i = np.arange(sides)
        lo, hi = base + i, base + sides + 1 + i
        if r0 > 1e-6:
            tri.append(np.column_stack([lo, lo + 1, hi + 1]))
        if r1 > 1e-6:
            tri.append(np.column_stack([lo, hi + 1, hi]))
    return np.vstack(pos), np.vstack(nrm), np.vstack(uv), np.vstack(tri)


def _box(centre: np.ndarray, along: np.ndarray, up: np.ndarray, half):
    across = np.cross(along, up)
    pos, nrm, uv, tri = [], [], [], []
    axes = ((across, half[0]), (up, half[1]), (along, half[2]))
    for k in range(3):
        (n, h), (u, a), (v, b) = axes[k], axes[(k + 1) % 3], axes[(k + 2) % 3]
        for sign in (1.0, -1.0):
            i = len(pos) * 4
            pos.append(np.array([centre + sign * h * n + s * a * u + t * b * v for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))]))
            nrm.append(np.tile(sign * n, (4, 1)))
            uv.append(np.array([(0, 0), (a, 0), (a, b), (0, b)]) / 2.0)
            tri += [(i, i + 1, i + 2), (i, i + 2, i + 3)]
    return np.vstack(pos), np.vstack(nrm), np.vstack(uv), np.array(tri)


def _lattice(parts: _Parts, material: str, at: np.ndarray, height: float, base_half: float, top_half: float,
             sink: float, *, bays: int, leg: float, brace: float) -> None:
    """A square lattice tower: four legs and a cross of bracing on each face of each bay."""
    corners = np.array([(1, 1), (1, -1), (-1, -1), (-1, 1)], dtype=float)
    # Bays as tall as they're wide: closer together towards a tapering tower's top.
    share = np.linspace(0.0, 1.0, bays + 1) ** (1.0 if base_half < 1.5 * top_half else 0.8)
    rings = [np.column_stack([corners * (base_half + (top_half - base_half) * t), np.full(4, height * t)]) for t in share]
    rings[0][:, 2] = -sink
    p0, p1, r = [], [], []
    for lo, hi in zip(rings[:-1], rings[1:]):
        for c in range(4):
            d = (c + 1) % 4
            p0 += [lo[c], lo[c], lo[d], hi[c]]
            p1 += [hi[c], hi[d], hi[c], hi[d]]
            r += [leg, brace, brace, brace]
    parts.members(material, at, p0, p1, np.array(r), 3)


def _facing() -> tuple[np.ndarray, np.ndarray]:
    """The way every rotor faces, upwind, and the level direction to its right (region e, n, h)."""
    a = np.radians(WIND_FROM_DEG)
    return np.array([np.sin(a), np.cos(a), 0.0]), np.array([np.cos(a), -np.sin(a), 0.0])


@dataclass
class _Rotor:
    pivot: np.ndarray  # (3,) region e, n, h
    rpm: float
    material: str
    geometry: tuple


def _blades(hub: np.ndarray, radius: float, phase: float) -> tuple:
    """A turbine's three blades and its nose cone, seen from both sides."""
    ahead, right = _facing()
    up = np.array([0.0, 0.0, 1.0])
    # Along the blade: share of the radius, chord as a share of the radius, twist from the rotor's plane.
    stations = ((0.02, 0.045, 80.0), (0.08, 0.05, 40.0), (0.2, 0.085, 18.0), (0.45, 0.055, 8.0), (0.75, 0.035, 3.0),
                (0.96, 0.02, 0.0), (1.0, 0.006, 0.0))
    pos, nrm, uv, tri, count = [], [], [], [], 0
    for b in range(3):
        a = phase + b * 2 * np.pi / 3
        out = np.sin(a) * right + np.cos(a) * up
        side = np.cos(a) * right - np.sin(a) * up
        rings = []
        for share, chord, twist in stations:
            t = np.radians(twist)
            c = np.cos(t) * side + np.sin(t) * ahead  # the chord
            f = -np.sin(t) * side + np.cos(t) * ahead  # the blade's face
            mid, thick = hub + share * radius * out, 0.18 * chord * radius + 0.02
            half = chord * radius / 2
            rings.append((np.array([mid - half * 0.7 * c, mid + thick / 2 * f, mid + half * 1.3 * c, mid - thick / 2 * f]),
                          np.array([-c, f, c, -f])))
        k = len(rings)
        pos.append(np.vstack([p for p, _ in rings]))
        nrm.append(np.vstack([n for _, n in rings]))
        uv.append(np.column_stack([np.tile([0.0, 0.3, 0.6, 0.9], k), np.repeat([s[0] for s in stations], 4) * 4]))
        for i in range(k - 1):
            for j in range(4):
                p, q = count + 4 * i + j, count + 4 * i + (j + 1) % 4
                tri += [(p, q, q + 4), (p, q + 4, p + 4)]
        count += 4 * k
    # The nose: a cone about the axis.
    r, ang = 0.028 * radius + 0.3, np.arange(9) * 2 * np.pi / 8
    ring = hub + r * (np.cos(ang)[:, None] * right + np.sin(ang)[:, None] * up) - 0.5 * r * ahead
    tip = np.tile(hub + 1.4 * r * ahead, (9, 1))
    n = np.cos(ang)[:, None] * right + np.sin(ang)[:, None] * up + 0.5 * ahead
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    pos += [ring, tip]
    nrm += [n, n]
    uv.append(np.column_stack([np.r_[ang, ang] / (2 * np.pi), np.r_[np.zeros(9), np.ones(9)]]))
    tri += [(count + i, count + i + 1, count + 9 + i) for i in range(8)]
    return np.vstack(pos), np.vstack(nrm), np.vstack(uv), np.array(tri)


def _wheel(hub: np.ndarray, radius: float, vanes: int = 12) -> tuple:
    """A farm windmill's wheel: flat steel vanes, each with a front and a back."""
    ahead, right = _facing()
    up = np.array([0.0, 0.0, 1.0])
    pos, nrm, uv, tri = [], [], [], []
    for k in range(vanes):
        a = k * 2 * np.pi / vanes
        out, side = np.sin(a) * right + np.cos(a) * up, np.cos(a) * right - np.sin(a) * up
        c = np.cos(np.radians(30)) * side + np.sin(np.radians(30)) * ahead
        f = np.cross(out, c)
        w0, w1 = 0.05 * radius, 0.2 * radius
        quad = np.array([hub + 0.3 * radius * out - w0 * c, hub + 0.3 * radius * out + w0 * c,
                         hub + radius * out + w1 * c, hub + radius * out - w1 * c])
        for sign in (1.0, -1.0):
            i = 4 * len(pos)
            pos.append(quad + sign * 0.004 * f)
            nrm.append(np.tile(sign * f, (4, 1)))
            uv.append(np.array([(0, 0), (0.2, 0), (0.4, 1), (0, 1)], float))
            tri += [(i, i + 1, i + 2), (i, i + 2, i + 3)]
    return np.vstack(pos), np.vstack(nrm), np.vstack(uv), np.array(tri)


def _build(a: Landmark, at: np.ndarray, parts: _Parts, rotors: list[_Rotor], *, far: bool, sink: float,
           phase: float) -> None:
    """One landmark standing at `at` (region e, n, h)."""
    h, r = a.height, a.diameter / 2
    up = np.array([0.0, 0.0, 1.0])
    ahead, right = _facing()
    foot = -sink
    if a.kind == TURBINE:
        parts.turned(WHITE, at, [(r, foot), (r, 0.0), (0.55 * r, a.hub - 0.02 * a.rotor)], 10 if far else 20, 8.0)
        size = np.array([0.018, 0.018, 0.05]) * a.rotor + [0.3, 0.3, 0.3]
        parts.box(WHITE, at, a.hub * up - 0.02 * a.rotor * ahead, ahead, up, size)
        hub = at + a.hub * up + (0.03 * a.rotor + 0.3) * ahead + (0.02 * a.rotor) * ahead
        rpm = min(TIP_SPEED_MS * 60.0 / (np.pi * a.rotor), MAX_RPM)
        rotors.append(_Rotor(hub, rpm, WHITE, _blades(hub, a.rotor / 2, phase)))
    elif a.kind == MAST:
        if a.style == "pole":
            parts.turned(METAL, at, [(0.45, foot), (0.4, 0.0), (0.2, h), (0.0, h)], 8)
        elif a.style == "guyed":
            half = min(max(r, 0.4), 1.0)
            _lattice(parts, METAL, at, h, half, half, sink, bays=max(int(h / (30 if far else 6)), 2),
                     leg=0.14 if far else 0.06, brace=0.08 if far else 0.03)
            if not far:
                for level in np.linspace(h, 0.0, max(int(h / 40.0), 2), endpoint=False):
                    for k in range(3):
                        t = 2 * np.pi * k / 3 + 0.4
                        parts.members(CABLE, at, [0, 0, level], [0.6 * h * np.cos(t), 0.6 * h * np.sin(t), -0.5], 0.025, 3)
        else:
            _lattice(parts, METAL, at, h, max(0.07 * h, 0.7), 0.6, sink, bays=5 if far else max(int(h / 5), 4),
                     leg=0.16 if far else 0.09, brace=0.08 if far else 0.04)
        if a.style != "guyed" and not far:  # panel antennas round the head, and two dishes below them
            for k in range(3):
                t = 2 * np.pi * k / 3
                out = np.array([np.cos(t), np.sin(t), 0.0])
                for side in (-0.8, 0.8):
                    c = (h - 1.2) * up + 1.2 * out + side * np.cross(up, out)
                    parts.box(WHITE, at, c, out, up, (0.15, 1.1, 0.08))
                    parts.members(METAL, at, (h - 1.2) * up, c, 0.04, 3)
            for k, level in ((0, 0.8), (1, 0.7)):
                out = np.array([np.cos(2.1 * k + 0.5), np.sin(2.1 * k + 0.5), 0.0])
                c = level * h * up + (0.6 + 0.07 * h * (1 - level)) * out
                parts.members(WHITE, at, c, c + 0.35 * out, 0.8, 12)
                parts.add(WHITE, _disc(at + c + 0.35 * out, out, 0.8))
    elif a.kind == SILO:
        if a.style == "concrete":
            parts.turned(CONCRETE, at, [(r, foot), (r, h - 0.4), (r + 0.1, h - 0.4), (r + 0.1, h), (0.0, h)], 12 if far else 24)
        else:
            cone = min(0.45 * r, 3.0)
            parts.turned(STEEL, at, [(r, foot), (r, h - cone), (r + 0.08, h - cone), (0.25, h), (0.0, h + 0.1)],
                         12 if far else 20, 2.0)
    elif a.kind == TANK:
        wall = CONCRETE if a.style == "concrete" else STEEL
        rise = min(0.12 * r, 1.0)
        parts.turned(wall, at, [(r, foot), (r, h - rise), (r + 0.06, h - rise), (0.0, h)], 28, 2.0 if wall == STEEL else 4.0)
    elif a.kind == WATER_TOWER:
        depth = min(max(0.55 * a.diameter, 3.0), 0.45 * h)
        if a.style == "steel":  # a tank on a braced stand
            _lattice(parts, METAL, at, h - depth, 0.75 * r, 0.6 * r, sink, bays=3, leg=0.18, brace=0.07)
            parts.turned(STEEL, at, [(0.0, h - depth), (r, h - depth), (r, h - 0.3 * r), (0.0, h)], 20, 2.0)
        else:  # a concrete bowl on a shaft
            shaft = max(0.24 * a.diameter, 1.0)
            parts.turned(CONCRETE, at, [(shaft, foot), (shaft, h - 1.5 * depth), (r, h - depth), (r, h - 0.6),
                                        (r - 0.5, h - 0.2), (0.0, h)], 14 if far else 24)
    elif a.kind == LIGHTHOUSE:
        r = min(r, 0.3 * h)
        top, lamp = 0.62 * r, min(max(0.2 * h, 2.2), 4.5)
        deck = h - lamp
        parts.turned(WHITE, at, [(r, foot), (r, 0.0), (top, deck - 0.4), (1.35 * top, deck - 0.1), (1.35 * top, deck),
                                 (0.0, deck)], 20)
        parts.turned(DARK, at, [(0.7 * top, deck), (0.7 * top, h - 0.35 * lamp)], 12)
        parts.turned(WHITE, at, [(0.85 * top, h - 0.36 * lamp), (0.85 * top, h - 0.32 * lamp), (0.45 * top, h - 0.1 * lamp),
                                 (0.0, h)], 12)
    elif a.kind == WINDPUMP:
        axle = h - a.rotor / 2
        _lattice(parts, METAL, at, axle, max(0.1 * h, 0.6), 0.12, sink, bays=4, leg=0.04, brace=0.018)
        hub = at + axle * up + 0.35 * ahead
        rotors.append(_Rotor(hub, WINDPUMP_RPM, STEEL, _wheel(hub, a.rotor / 2)))
        parts.members(METAL, at, axle * up + 0.35 * ahead, axle * up - 0.55 * a.rotor * ahead, 0.03, 3)
        parts.box(STEEL, at, axle * up - 0.7 * a.rotor * ahead, ahead, up, (0.01, 0.17 * a.rotor, 0.2 * a.rotor))
    elif a.kind == WINDMILL:
        body = 0.83 * h
        parts.turned(WHITE, at, [(r, foot), (r, 0.0), (0.65 * r, body)], 20)
        parts.turned(DARK, at, [(0.72 * r, body - 0.2), (0.6 * r, body + 0.12 * h), (0.0, body + 0.17 * h)], 20)
        hub = at + (body + 0.05 * h) * up + (0.8 * r + 0.3) * ahead
        for k in range(4):  # its sails stand still, as a museum's mostly do
            t = np.pi / 4 + k * np.pi / 2
            out, side = np.sin(t) * right + np.cos(t) * up, np.cos(t) * right - np.sin(t) * up
            length = 0.72 * body
            parts.members(TIMBER, hub, 0 * up, length * out, 0.12, 4)
            for step in np.arange(0.25, 1.01, 0.15):
                parts.members(TIMBER, hub, step * length * out, step * length * out + 0.2 * length * side, 0.04, 3)
            parts.members(TIMBER, hub, 0.25 * length * out + 0.2 * length * side, length * out + 0.2 * length * side, 0.04, 3)
        parts.members(TIMBER, at, (body + 0.05 * h) * up, (body + 0.05 * h) * up + (0.8 * r + 0.3) * ahead, 0.2, 6)
    elif a.kind == CHIMNEY:
        wall = CONCRETE if a.style == "concrete" or (not a.style and h > 60) else METAL if a.style == "steel" else BRICK
        parts.turned(wall, at, [(r, foot), (r, 0.0), (0.65 * r, h - 0.03 * h), (0.72 * r, h - 0.03 * h), (0.72 * r, h)],
                     12 if far else 20)
        parts.turned(DARK, at, [(0.72 * r, h), (0.0, h - 0.05)], 12)
    elif a.kind == FIRE_TOWER:
        floor = h - 3.2
        _lattice(parts, TIMBER if a.style == "timber" else METAL, at, floor, 0.12 * h, 1.4, sink, bays=5, leg=0.1, brace=0.045)
        parts.box(WHITE, at, (floor + 0.5) * up, ahead, up, (1.7, 0.5, 1.7))
        parts.box(DARK, at, (floor + 1.6) * up, ahead, up, (1.6, 0.6, 1.6))
        parts.turned(METAL, at, [(2.7, floor + 2.2), (0.0, h)], 4)
        parts.turned(METAL, at, [(0.0, floor + 2.2), (2.7, floor + 2.2)], 4)
    elif a.kind == HEADFRAME:
        _lattice(parts, METAL, at, h, 0.35 * r + 0.8, 0.9, sink, bays=5, leg=0.16, brace=0.07)
        for side in (-1.2, 1.2):  # the raking legs that take the winder's pull
            parts.members(METAL, at, side * right + (h - 1.0) * up, side * 1.6 * right + 0.55 * h * ahead + foot * up, 0.18, 4)
        for side in (-0.5, 0.5):  # its sheave wheels
            rim = np.linspace(0, 2 * np.pi, 13)
            pts = (side * right + (h + 0.6) * up)[None] + 1.3 * (np.cos(rim)[:, None] * ahead + np.sin(rim)[:, None] * up)
            parts.members(METAL, at, pts[:-1], pts[1:], 0.08, 3)
            parts.members(METAL, at, pts[[0, 3]], pts[[6, 9]], 0.05, 3)
    elif a.kind == COOLING_TOWER:
        t = np.linspace(0.0, 1.0, 9)
        waist = 0.58 + 0.42 * ((0.75 - t) / 0.75) ** 2
        parts.turned(CONCRETE, at, [(r, foot), *zip(r * waist, h * t)], 24 if far else 36, 8.0)
        parts.turned(DARK, at, [(r * waist[-1], h), (0.0, h - 2.0)], 24)
    elif a.kind == CITY_TOWER:
        sides, wall = 16 if far else 28, GOLD if a.style == "gold" else CONCRETE
        parts.turned(CONCRETE, at, [(r, foot), (r, a.shaft), (0.0, a.shaft)], sides)
        for lo, hi, wide in a.drums:  # it widens to its windows and draws in over them
            out, deep = wide / 2, hi - lo
            parts.turned(wall, at, [(r, lo), (out, lo + 0.35 * deep)], sides)
            parts.turned(DARK, at, [(out, lo + 0.35 * deep), (out, lo + 0.75 * deep)], sides)
            parts.turned(wall, at, [(out, lo + 0.75 * deep), (0.8 * out, hi), (0.0, hi)], sides)
        base = max([a.shaft, *(hi for _, hi, _ in a.drums)])
        if h > base + 1.0:
            foot_r = min(0.3 * r, 0.06 * (h - base) + 0.3)
            parts.turned(METAL, at, [(foot_r, base), (0.55 * foot_r, (base + h) / 2), (0.55 * foot_r, (base + h) / 2), (0.15, h), (0.0, h)],
                         6 if far else 10)
    else:
        raise ValueError(f"no model for a {a.kind}")


def _disc(centre: np.ndarray, normal: np.ndarray, radius: float, sides: int = 12) -> tuple:
    u, v = power._frame_for(normal[None, :])
    ang = np.arange(sides) * 2 * np.pi / sides
    rim = centre + radius * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v)
    return (np.vstack([centre, rim]), np.tile(normal, (sides + 1, 1)),
            np.vstack([[0.5, 0.5], np.column_stack([np.cos(ang), np.sin(ang)]) / 2 + 0.5]),
            np.column_stack([np.zeros(sides, int), 1 + np.arange(sides), 1 + (np.arange(sides) + 1) % sides]))


@dataclass
class Built:
    meshes: list[Mesh] = field(default_factory=list)
    records: list[dict] = field(default_factory=list)
    unplaced: int = 0  # no ground known under them


def build(p: Plan, ground: Callable, far_ground: Callable | None, frame: LocalFrame,
          collider_ok: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None) -> Built:
    """The plan's landmarks as meshes: near ones on `ground(e, n)`, far ones on `far_ground(e, n)`. `collider_ok(xy,
    radius)`: whether a solid thing may stand there (clear of the spawns); one that may not is drawn without."""
    out = Built()
    parts, far_parts, rotors = _Parts(), _Parts(), []
    ok = np.ones(len(p.near), bool)
    if collider_ok is not None and p.near:
        ok = collider_ok(np.array([a.xy for a in p.near]), np.array([base_radius(a) + 0.1 for a in p.near]))
    groups = [(a, False, e, bool(k)) for a, e, k in zip(p.near, p.near_edge, ok)]
    groups += [(a, True, m, False) for a, m in zip(p.far, p.far_m)]
    for a, far, dist, solid in groups:
        z = _foot(a, far_ground if far else ground)
        if not np.isfinite(z):
            out.unplaced += 1
            continue
        at = np.array([*a.xy, z])
        # Each rotor stopped at an angle of its own, the same in every build.
        phase = (abs(a.xy[0]) * 0.7 + abs(a.xy[1]) * 1.3) % (2 * np.pi / 3)
        _build(a, at, far_parts if far else parts, rotors, far=far and dist > FAR_DETAIL_M,
               sink=FAR_SINK_M if far or dist > reach.TERRAIN_M - EDGE_M else SINK_M, phase=phase)
        collides = bool(solid and not far and dist - base_radius(a) <= COLLIDE_WITHIN_M)
        if collides:
            r = base_radius(a) + 0.05
            parts.add(METAL, power._prisms(at + [[0.0, 0.0, -1.0]], at + [[0.0, 0.0, 3.5]], np.array([r]), 12), False)
        out.records.append({"kind": a.kind, "e": round(float(a.xy[0]), 1), "n": round(float(a.xy[1]), 1),
                            "ground_m": round(z, 1), "height_m": round(a.height, 1), "diameter_m": round(a.diameter, 1),
                            **({"hub_m": round(a.hub, 1), "rotor_m": round(a.rotor, 1)} if a.kind == TURBINE else {}),
                            **({"style": a.style} if a.style else {}), **({"name": a.name} if a.name else {}),
                            "source": a.source, "ref": a.ref, "estimated": sorted(a.estimated),
                            **({"published": sorted(a.published)} if a.published else {}),
                            "far": far, ("from_road_m" if far else "from_edge_m"): round(dist, 1),
                            "collider": collides})
    for tag, group in (("LANDMARK_", parts), ("LANDMARK_FAR_", far_parts)):
        for (material, renderable), geoms in group.parts.items():
            name = f"{tag}{material.upper()}" if renderable else COLLIDER
            out.meshes += power._meshes(name, material, renderable, geoms, frame)
    if out.meshes:
        for m in out.meshes:
            if m.name.startswith("LANDMARK_FAR_"):
                m.cast_shadows = False
    for k, rot in enumerate(rotors):
        mesh = power._meshes(f"{ROTOR}{k}", rot.material, True, [rot.geometry], frame)[0]
        mesh.name = f"{ROTOR}{k}"
        mesh.pivot = tuple(float(v) for v in frame.to_ac(*rot.pivot))
        mesh.rpm = round(rot.rpm, 2)
        out.meshes.append(mesh)
    return out


def _foot(a: Landmark, ground: Callable | None) -> float:
    """The ground it stands on: the lowest under its base, so none hangs over a slope (its foot goes on down)."""
    if ground is None:
        return float("nan")
    ang = np.arange(8) * np.pi / 4
    r = base_radius(a)
    z = np.asarray(ground(np.r_[a.xy[0], a.xy[0] + r * np.cos(ang)], np.r_[a.xy[1], a.xy[1] + r * np.sin(ang)]), float)
    if not np.isfinite(z[0]):
        return float("nan")
    # The middle of a wide tank's level pad, not a dip at its rim.
    return float(max(np.nanmin(z), z[0] - 1.5))


def summary(p: Plan, built: Built) -> dict:
    kinds: dict[str, int] = {}
    for r in built.records:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    return {"placed": len(built.records), "by_kind": dict(sorted(kinds.items())),
            "far": sum(r["far"] for r in built.records),
            "farthest_m": round(max((r["from_road_m"] for r in built.records if r["far"]), default=0.0)),
            "size_estimated": sum(bool(r["estimated"]) for r in built.records),
            "colliders": sum(r["collider"] for r in built.records),
            **({"left_out_on_a_road": p.on_road} if p.on_road else {}),
            **({"unplaced": built.unplaced} if built.unplaced else {})}


# ----- textures and the script ------------------------------------------------------

COLOURS = {WHITE: (222, 223, 220), STEEL: (168, 173, 176), CONCRETE: (176, 172, 162), BRICK: (141, 84, 66),
           DARK: (52, 56, 60), GOLD: (186, 146, 62)}


def texture(material: str) -> Image.Image:
    if material in sprites.POWER_COLOURS:
        return sprites.plain(sprites.POWER_COLOURS[material])
    size = 128
    px = np.asarray(sprites.plain(COLOURS[material], size=size, noise=5.0 if material != WHITE else 2.5), float)
    y, x = np.mgrid[0:size, 0:size]
    if material == STEEL:  # corrugations round it, and a sheet's lap every metre
        px += 14.0 * np.sin(2 * np.pi * y / 8.0)[..., None]
        px[(y % 64) < 2] -= 28.0
    elif material == CONCRETE:  # the slipform's lifts
        px += 5.0 * np.sin(2 * np.pi * x / size)[..., None]
        px[(y % 32) == 0] -= 14.0
    elif material == BRICK:  # courses, four to a tile's 16 px: read from the road as a tint with lines in it
        px[(y % 8) == 0] += 26.0
        px[((x + 8 * ((y // 8) % 2)) % 16) == 0] += 18.0
    return Image.fromarray(np.clip(px, 0, 255).astype(np.uint8), "RGB")


def material(name: str) -> Material:
    return Material(name, name, properties=PROPERTIES.get(name))


def script(track: Sequence[Mesh]) -> str | None:
    """The track Lua script (`extension/landmarks.lua`) that turns the rotors, from the track's meshes; None without
    any. It calls only what CSP's library documents (acc-lua-sdk `lib_scene.lua` at `7cf60f5`): `ac.findNodes(name)` and
    `setRotation(axis, angleRad)`, "Replaces orientation of a node", which leaves the node where it is; and
    `script.update(dt)`, called as the sim updates. It moves nothing a car can touch."""
    rotors = sorted((int(m.name[len(ROTOR):]), m.rpm) for m in track if m.pivot is not None and m.name.startswith(ROTOR))
    if not rotors:
        return None
    a = np.radians(WIND_FROM_DEG)
    axis = LocalFrame(0.0, 0.0, 0.0).to_ac(np.sin(a), np.cos(a), 0.0) + 0.0
    rows = "\n".join(f"  {{ node = ac.findNodes('{ROTOR}{k}'), speed = {rpm * 2 * np.pi / 60:.3f} }}," for k, rpm in rotors)
    return f"""-- Wind turbines and farm windmills turning: generated by mapcreator (core/landmarks.py). Not hand-edited.
-- Loaded by ext_config.ini's [SCRIPT_...] section. For show: nothing here touches the physics.
local AXIS = vec3({axis[0]:.4f}, {axis[1]:.4f}, {axis[2]:.4f})
local ROTORS = {{
{rows}
}}
local TURN = 2 * math.pi
local time = 0

function script.update(dt)
  time = time + dt
  for i = 1, #ROTORS do
    local r = ROTORS[i]
    -- Clockwise as seen from upwind, as real ones turn.
    r.node:setRotation(AXIS, -((time * r.speed) % TURN))
  end
end
""".replace("\n", "\r\n")


# ----- reading sizes from tags --------------------------------------------------------

def metres(value) -> float | None:
    """A length in metres from a tag: "80", "80 m", "262 ft", "80;85" (the first); None for anything else."""
    m = re.match(r"\s*(\d+(?:[.,]\d+)?)\s*(m\b|metres?\b|meters?\b|ft\b|feet\b|')?\s*(?:;|$)", str(value or ""), flags=re.IGNORECASE)
    if not m:
        return None
    v = float(m[1].replace(",", "."))
    return v * 0.3048 if (m[2] or "").lower() in ("ft", "feet", "'") else v
