"""Driveways to the houses along a kerbed street, made up where the map has none.

OSM has a driveway for few houses: most suburban streets have none, so every house stood on an unbroken lawn behind an
unbroken kerb. Where nearly every driveway of a street is mapped (225 streets with 4,000 houses in Geelong, Casey, Canberra,
Logan and Fremantle, Dec 2026) they go one of two ways, and `plan` gives each house without one the like:

- **To the front wall,** where a garage is: its middle FRONT_IN_M in from the side of the house, in the middle case.
- **Past the house,** BESIDE_OUT_M out from its side wall and on by BESIDE_PAST_M, where there's room: with a gap of GAP_M or
  more to the next house, BESIDE_SHARE of them (three in four in Fremantle's older streets, a third in Logan's newer ones).
  With less, hardly any.

SHARE of the houses have one. Which way each goes, and at which end of the house, comes from the house's own place, so it's
the same from every road.

**Which houses:** those of HOUSE_M2 whose front is SETBACK_M behind the kerb with nothing between, on a kerbed stretch, with
every other street at least CORNER_M further from their middle. Of 249,000 addresses 10 to 30 m from a street in Geelong,
Logan and Adelaide, 96 to 98% are in it where no other street is near (on a primary road 75% in Logan, 84 to 96% elsewhere),
and 78% where another is 8 to 12 m further off (56% in Adelaide). Nearer than that it's about two in three, so a house on a
corner gets none. None is made up where the map has a driveway already, across a mapped fence or
wall, or within TREE_M of a listed tree; nor on a route where MAPPED_SHARE of the houses have theirs mapped, as the rest
then really have none.

**A car** stands on PARKED of them, clear of the footpath, where the driveway is long enough (`parked`, drawn as the car
parks' are).

It's a crossing in the kerb and footpath (`kerbs.crossovers`), as a mapped one gets, and concrete on the ground from there
(`core.paved.Roofs`). It drives like the grass it replaces.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import shapely
from scipy.spatial import cKDTree

from mapcreator.core import car_parks, parked_cars
from mapcreator.core import kerbs as kc
from mapcreator.core import streets as streets_core

FRONT_IN_M = 3.0
BESIDE_OUT_M = 2.0
BESIDE_PAST_M = 5.0
GAP_M = 4.0
BESIDE_SHARE = 0.45
SHARE = 0.85
WIDTH_M = 3.2  # an estimate, as is the garage's: nothing measures them
GARAGE_M, GARAGE_HOUSE_M = 5.0, 12.0  # as wide as a double garage at the wall of a house this wide
HOUSE_M2 = (60.0, 600.0)
HOUSE_WIDTH_M = 8.0  # a narrower one is a terrace or a shed
SETBACK_M = (4.0, 25.0)
CORNER_M = 8.0
TREE_M = 2.2  # from the driveway's middle line's edge: a trunk and a little room
OTHER_GAP_M = 0.3
MAPPED_SHARE = 0.7
MAPPED_NEAR_M = 2.0
PARKED = 0.4  # an estimate
CAR_M, CAR_GAP_M = 4.9, 0.6
KIND = "house_drive"
REACH_M = 60.0  # houses, streets, fences and trees further from the road than this don't matter here
CROSSING_M, STOP_M = 6.0, 10.0  # none this near a pedestrian crossing or a bus stop
FORMAT_VERSION = 1
NOTE = ("The driveways of houses that have none on the map are made up, and so are the cars on them.",)


@dataclass
class Drive:
    """One driveway: a mouth on the kerb, as `kerbs.crossovers` reads one, and the ground it covers."""

    side: str
    s0: float
    s1: float
    shape: shapely.Polygon
    beside: bool
    car: tuple | None = None  # the car on it: where (e, n), the way in (a unit vector), and four draws from 0 to 1
    junction: dict = field(default_factory=lambda: {"kind": KIND, "way_id": None})

    def record(self) -> dict:
        return {"side": self.side, "from_m": round(self.s0, 2), "to_m": round(self.s1, 2), "beside": self.beside,
                "car": None if self.car is None else [round(float(v), 4) for v in self.car],
                "ring": np.round(shapely.get_coordinates(self.shape), 2).tolist()}


def from_record(r: dict) -> Drive:
    return Drive(r["side"], r["from_m"], r["to_m"], shapely.Polygon(r["ring"]), r["beside"],
                 None if r["car"] is None else tuple(r["car"]))


def plan(s, xy, heading, half_l, half_r, kerbs: kc.Kerbs, buildings: list, ways: list = (), fences: list = (),
         trees=(), clear: dict | None = None) -> tuple[list[Drive], dict]:
    """The driveways made up along a route, and how many of its houses have one. `ways`: the streets and driveways mapped
    beside it (`streets.Street`s); `fences`: the fences and walls, as lines; `trees`: where single trees are listed.
    `clear`, per side: the stations none may cross the kerb at."""
    s, xy, heading = np.asarray(s, float), np.asarray(xy, float)[:, :2], np.asarray(heading, float)
    stats = {"houses": 0, "mapped": 0, "made_up": 0, "beside": 0, "cars": 0}
    buildings = [b for b in buildings if b.geom_type == "Polygon" and not b.is_empty]
    if len(s) < 2 or not buildings:
        return [], stats
    route = cKDTree(xy)
    away = np.column_stack([-np.sin(heading), np.cos(heading)])  # to the left
    face = {"L": np.asarray(half_l, float) + kc.CHANNEL_M, "R": np.asarray(half_r, float) + kc.CHANNEL_M}
    whole = {side: kerbs.k[side] >= 0.99 for side in "LR"}
    if clear is not None:
        whole = {side: whole[side] & ~np.asarray(clear[side], bool) for side in "LR"}
    along = np.column_stack([np.cos(heading), np.sin(heading)])
    streets = [p for w in ways if w.kind == streets_core.ROAD for p in streets_core.beside(w.line, route, along)]
    drives = [w.line for w in ways if w.kind != streets_core.ROAD]
    solid, line = shapely.STRtree(buildings), shapely.LineString(xy)
    streets, drives, fences = (shapely.STRtree(list(g)) for g in (streets, drives, fences))
    trunks = cKDTree(np.asarray(trees, float).reshape(-1, 2)) if len(trees) else None
    houses = []
    for n, b in enumerate(buildings):
        if not HOUSE_M2[0] <= b.area <= HOUSE_M2[1]:
            continue
        ring = shapely.get_coordinates(b.exterior)
        _, i = route.query(ring)
        out = ((ring - xy[i]) * away[i]).sum(axis=1)
        if out.min() < 0 < out.max():
            continue
        side, sign = ("L", 1.0) if out.min() >= 0 else ("R", -1.0)
        near = int(np.argmin(sign * out))
        setback = sign * out[near] - face[side][i[near]]
        a, e = int(i.min()), int(i.max())
        middle = b.centroid
        if (not SETBACK_M[0] <= setback <= SETBACK_M[1] or s[e] - s[a] < HOUSE_WIDTH_M or s[e] - s[a] > 45.0
                or a == 0 or e == len(s) - 1 or not (kerbs.k[side][a:e + 1] >= 0.99).all()
                or len(streets.query(middle, "dwithin", distance=line.distance(middle) + CORNER_M))):
            continue
        houses.append((n, b, side, sign, s[a], s[e], sign * out[near]))
    stats["houses"] = len(houses)
    has = [len(drives.query(h[1], "dwithin", distance=MAPPED_NEAR_M)) > 0 for h in houses]
    stats["mapped"] = int(sum(has))
    if not houses or stats["mapped"] >= MAPPED_SHARE * len(houses):
        return [], stats

    def quad(side: str, sign: float, at: float, far: float, wide: float) -> shapely.Polygon:
        """The ground from the kerb's back out to `far` metres from the road's line, at station `at`."""
        i = int(np.clip(np.searchsorted(s, at), 0, len(s) - 1))
        start, d = face[side][i] + kc.KC_WIDTH_M - kc.CHANNEL_M, along[i]
        base, o = xy[i] + d * (at - s[i]), sign * away[i]
        w = WIDTH_M / 2
        turn = min(start + 0.5 * (far - start), far - 0.1)
        return shapely.Polygon([base + o * start - d * w, base + o * start + d * w, base + o * turn + d * w,
                                base + o * far + d * wide / 2, base + o * far - d * wide / 2, base + o * turn - d * w])

    made: list[Drive] = []
    for (n, b, side, sign, lo, hi, front), mapped in zip(houses, has):
        if mapped:
            continue
        rng = np.random.default_rng([abs(int(v * 10)) for v in b.centroid.coords[0]])
        given, way, end, parked, *look = rng.random(8)
        if given >= SHARE:
            continue
        gaps = _gaps(b, n, buildings, solid, route, s, side, xy, away, lo, hi, front)
        ends = [(lo, -1.0, gaps[0]), (hi, 1.0, gaps[1])]
        # Which end comes first goes by the compass, not by the way the route runs.
        eastward = along[int(np.clip(np.searchsorted(s, lo), 0, len(s) - 1))] @ (1.0, 0.37) > 0
        first, second = ends if (end < 0.5) == eastward else ends[::-1]
        tries = [("front", *first), ("front", *second)]
        if max(gaps) >= GAP_M:
            wide = first if first[2] > second[2] - 0.5 else second
            tries.insert(0 if way < BESIDE_SHARE else 2, ("beside", *wide))
        for kind, wall, outward, _ in tries:
            beside = kind == "beside"
            at = wall + outward * BESIDE_OUT_M if beside else wall - outward * FRONT_IN_M
            i = int(np.clip(np.searchsorted(s, at), 0, len(s) - 1))
            cross = (s >= at - kc.CROSSOVER_M / 2 - kc.WING_M) & (s <= at + kc.CROSSOVER_M / 2 + kc.WING_M)
            if not cross.any() or not whole[side][cross].all():
                continue
            if beside:
                far, wide = front + BESIDE_PAST_M, WIDTH_M
            else:
                ray = shapely.LineString([xy[i] + sign * away[i] * face[side][i], xy[i] + sign * away[i] * (front + 30.0)])
                hit = ray.intersection(b)
                if hit.is_empty:
                    continue
                far = shapely.Point(xy[i]).distance(hit) + 0.2
                wide = GARAGE_M if hi - lo >= GARAGE_HOUSE_M else WIDTH_M
            shape = quad(side, sign, at, far, wide)
            others = [buildings[j] for j in solid.query(shape) if beside or j != n]
            if (any(shape.distance(o) < OTHER_GAP_M for o in others) or len(fences.query(shape, "intersects"))
                    or len(drives.query(shape, "dwithin", distance=2.0))
                    or len(streets.query(shape, "dwithin", distance=4.0))
                    or any(shape.distance(d.shape) < OTHER_GAP_M for d in made[-6:])
                    or (trunks is not None and _trunk_on(trunks, shape))):
                continue
            # The car stands behind the footpath, up to the wall or beside it.
            path = kerbs.path[side][i] + (0.0 if kerbs.paved[side][i] > 0 else kc.USUAL_PATH_M)
            first_at = face[side][i] + path + CAR_GAP_M + CAR_M / 2
            stands = front + CAR_GAP_M + 1.0 if beside else far - CAR_GAP_M - CAR_M / 2
            car = None
            if parked < PARKED and stands >= first_at:
                car = (*(xy[i] + along[i] * (at - s[i]) + sign * away[i] * stands), *(sign * away[i]), *look)
            made.append(Drive(side, at - kc.CROSSOVER_M / 2, at + kc.CROSSOVER_M / 2, shape, beside, car))
            break
    stats["made_up"], stats["beside"] = len(made), sum(d.beside for d in made)
    stats["cars"] = sum(d.car is not None for d in made)
    return made, stats


def parked(drives: list[Drive], centre_xy: np.ndarray) -> car_parks.Bays:
    """The cars on the driveways, as cars in unmarked bays (`car_parks.build`)."""
    cars = np.array([d.car for d in drives if d.car is not None], float).reshape(-1, 8)
    if not len(cars):
        return car_parks.none()
    at, into, u = cars[:, :2], cars[:, 2:4], cars[:, 4:]
    into = into / np.hypot(*into.T)[:, None]
    away = shapely.distance(shapely.points(at), shapely.LineString(np.asarray(centre_xy, float)[:, :2]))
    return car_parks.Bays(at, into, parked_cars.pick(u[:, 0], parked_cars.BODY_SHARES),
                          parked_cars.pick(u[:, 1], [share for _, share in parked_cars.COLOURS]),
                          into * np.where(u[:, 2] < car_parks.REVERSED, -1.0, 1.0)[:, None], away, np.zeros(len(at), bool))


def _gaps(b, n: int, buildings: list, solid: shapely.STRtree, route: cKDTree, s, side: str, xy, away, lo: float, hi: float,
          front: float) -> tuple[float, float]:
    """The free ground beside a house, before and after it along the road, to the next building level with its front."""
    before, after = np.inf, np.inf
    sign = 1.0 if side == "L" else -1.0
    for j in solid.query(b, "dwithin", distance=GAP_M + 6.0):
        if j == n:
            continue
        ring = shapely.get_coordinates(buildings[j].exterior)
        _, i = route.query(ring)
        out = sign * ((ring - xy[i]) * away[i]).sum(axis=1)
        if out.min() > front + BESIDE_PAST_M + 1.0:  # behind it: a shed, or the house in the next street
            continue
        a, e = s[i.min()], s[i.max()]
        if (a + e) / 2 <= (lo + hi) / 2:
            before = min(before, lo - e)
        else:
            after = min(after, a - hi)
    return before, after


def _trunk_on(trunks: cKDTree, shape: shapely.Polygon) -> bool:
    c = shape.centroid
    near = trunks.query_ball_point((c.x, c.y), np.hypot(*(np.subtract(shape.bounds[2:], shape.bounds[:2]))) / 2 + TREE_M)
    return any(shape.distance(shapely.Point(trunks.data[k])) < TREE_M - WIDTH_M / 2 + 0.5 for k in near)
