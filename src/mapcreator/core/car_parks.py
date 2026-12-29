"""Car parks beside the road: paved ground, painted bays and parked cars.

OpenStreetMap maps some 124,000 car parks in Australia as areas (`amenity=parking`, Dec 2026; a sixth of them bays along a
street, which `core.parking` is for). They were drawn as the grass or paddock the vegetation maps give. Now their ground is
paved (`core.paved.Roofs`, as a petrol station's is) or bare, and marked out in bays:

- **Along the aisles** where they're mapped (`service=parking_aisle`): a row of bays on each side, square to the aisle,
  where they fit inside the car park, clear of its other ways, of buildings and of each other.
- **In rows along its longer side** where none is: a row, an aisle and a row, as often as they fit; one row where it's
  narrow.

Some of the bays have a car in them (`core.parked_cars`), and those near the road are solid.

**Paved or bare:** four in five have no surface mapped. Of the 3,620 that do in central Victoria (Dec 2026), 82% are sealed
where an aisle is mapped or a building stands within BUILT_M, and 34% where neither is. So one with neither is taken as bare.

**What's estimated:** all of it but the car park's outline and its aisles, and its surface where it's mapped. A bay is
2.6 x 4.9 m off a 6.4 m aisle, the least for bays square to it in the City of Melton's Car Parking Guidelines (2015). How
full a car park is comes from its place, so it's the same in every build.

The scenery stage plans the bays (`plan`), and the track stage builds them on the ground as drawn (`build`).
"""

from __future__ import annotations

import zlib
from collections.abc import Callable
from dataclasses import dataclass, fields, replace

import numpy as np
import shapely
from PIL import Image

from mapcreator.core import parked_cars
from mapcreator.core.buildings import split
from mapcreator.core.mesh import orient_up
from mapcreator.core.scene import LocalFrame, Material, Mesh

BAY_W, BAY_L, AISLE_M = 2.6, 4.9, 6.4
WAY_HALF_M = 2.7  # kept clear either side of a way through it
EDGE_M = 0.4  # a bay may stick out over the mapped outline by this much
END_AISLE_M = 6.4  # between the rows' ends and the edge, where there are several rows and no way in is mapped
LEAST_M2 = 60.0
LEAST_RUN = 3
BUILT_M = 100.0
SEALED, CONCRETE, BARE, GRASS = "sealed", "concrete", "bare", "grass"  # SEALED: asphalt

CARS_REACH_M = 150.0  # from the road
LINES_REACH_M = 90.0
SOLID_REACH_M = 40.0
MAX_CARS = 1000  # the nearest
FAR_M = 70.0  # from here on, simpler cars
FULL = (0.25, 0.70)  # the share of bays with a car in them, from one car park to the next
FULL_UNSEALED = (0.05, 0.35)
REVERSED = 0.15
TREE_CLEAR_M = 0.6  # from a car's side to a trunk

CARS_LOD_M = 600.0
LINE_W, LINE_LIFT_M, LINE_LOD_M = 0.1, 0.02, 250.0
STEEPEST = 0.18
CHUNK_M = 200.0
PAINT = "carpark_paint"
CAR_MESH, LINE_MESH, COLLIDER_MESH = "CARPARK_CARS", "CARPARK_LINES", "1WALL_PARKED"

CARS_NOTE = ("The shares of the cars' colours and shapes are from \"Registered Vehicles by Colour\" at 30 June 2026,",
             "Department for Infrastructure and Transport, South Australia, CC BY 4.0",
             "(https://creativecommons.org/licenses/by/4.0/).")
NOTE = ("The car parks' outlines and aisles are OpenStreetMap's. Their bays, and which have a car in them, are an estimate.",
        *CARS_NOTE)


@dataclass(frozen=True)
class CarPark:
    shape: shapely.Geometry
    aisles: tuple = ()  # the aisles mapped through it, as lines
    ways: tuple = ()  # and every other way through it
    ground: str = ""  # SEALED, CONCRETE, BARE or GRASS; "" where the map doesn't say (`settled`)


@dataclass
class Bays:
    """Bays, and what's parked in them. `into`: from the aisle to the bay's end, a unit vector."""

    xy: np.ndarray
    into: np.ndarray
    car: np.ndarray  # a body's number, -1 for an empty bay
    colour: np.ndarray
    nose: np.ndarray  # the way the car faces, a unit vector
    away: np.ndarray  # from the road, m
    marked: np.ndarray  # whether the bay's lines are painted

    def __len__(self) -> int:
        return len(self.xy)

    def subset(self, keep: np.ndarray) -> Bays:
        return Bays(**{f.name: getattr(self, f.name)[keep] for f in fields(self)})


def none() -> Bays:
    two, no = np.zeros((0, 2)), np.zeros(0, bool)
    return Bays(two, two, np.zeros(0, int), np.zeros(0, int), two, np.zeros(0), no)


def settled(parks: list[CarPark], centre_xy: np.ndarray, footprints) -> list[CarPark]:
    """The car parks near the road, each one's ground as mapped, or else worked out from its aisles and the buildings by
    it."""
    road = shapely.LineString(np.asarray(centre_xy)[:, :2])
    shapely.prepare(road)
    near = [p for p in parks if road.dwithin(p.shape, CARS_REACH_M)]  # asked of the road, which is prepared
    built = shapely.STRtree([f for f in footprints if f is not None])

    def ground(p: CarPark) -> str:
        return p.ground or (SEALED if p.aisles or len(built.query(p.shape, "dwithin", BUILT_M)) else BARE)

    return [replace(p, ground=ground(p)) for p in near]


def grounds(parks: list[CarPark], ground: str) -> list:
    return [p.shape for p in parks if p.ground == ground]


# -- the bays ------------------------------------------------------------------------------------------------------------

def _rects(xy: np.ndarray, into: np.ndarray, width: float, length: float) -> np.ndarray:
    along = np.column_stack([-into[:, 1], into[:, 0]])
    a, b = along * width / 2, into * length / 2
    return shapely.polygons(np.stack([xy - a - b, xy + a - b, xy + a + b, xy - a + b], axis=1))


def _row(start: np.ndarray, end: np.ndarray, into: np.ndarray, offset: float) -> tuple[np.ndarray, np.ndarray]:
    """Bays along the line from `start` to `end`, their middles `offset` from it the way `into` points."""
    length = float(np.hypot(*(end - start)))
    n = int(length // BAY_W)
    if n < 1:
        return np.zeros((0, 2)), np.zeros((0, 2))
    along = (end - start) / length
    at = (length - n * BAY_W) / 2 + (np.arange(n) + 0.5) * BAY_W
    return start + at[:, None] * along + into * offset, np.tile(into, (n, 1))


def _beside(aisles) -> list[tuple[np.ndarray, np.ndarray]]:
    rows = []
    for line in aisles:
        c = shapely.get_coordinates(shapely.simplify(line, 0.4))
        for p, q in zip(c[:-1], c[1:]):
            d = q - p
            if (length := float(np.hypot(*d))) >= 2 * BAY_W:
                normal = np.array([-d[1], d[0]]) / length
                rows += [_row(p, q, side * normal, (AISLE_M + BAY_L) / 2) for side in (1.0, -1.0)]
    return rows


def _filled(shape, road: shapely.Geometry) -> list[tuple[np.ndarray, np.ndarray]]:
    """Rows along the car park's longer side, where no aisle is mapped."""
    c = np.array(shapely.minimum_rotated_rectangle(shape).exterior.coords)[:-1]
    if np.hypot(*(c[1] - c[0])) < np.hypot(*(c[2] - c[1])):
        c = np.roll(c, -1, axis=0)
    if shapely.Point((c[0] + c[1]) / 2).distance(road) < shapely.Point((c[2] + c[3]) / 2).distance(road):
        c = np.roll(c, 2, axis=0)  # a lone row stands on the side away from the road
    length, width = float(np.hypot(*(c[1] - c[0]))), float(np.hypot(*(c[3] - c[0])))
    if width < BAY_L or length < 2 * BAY_W:
        return []
    along, across = (c[1] - c[0]) / length, (c[3] - c[0]) / width
    module, half = 2 * BAY_L + AISLE_M, BAY_L + AISLE_M
    n = int((width + EDGE_M) // module)
    rest = width - n * module
    spare = rest - half if rest >= half else rest if n else 0.0
    at, rows = spare / 2 if n else 0.0, []
    for _ in range(n):
        rows += [(at + BAY_L / 2, -across), (at + BAY_L + AISLE_M + BAY_L / 2, across)]
        at += module
    if rest >= half or not n:
        rows.append((at + BAY_L / 2, -across))
    end = END_AISLE_M if len(rows) > 2 and length > 5 * END_AISLE_M else 0.0
    return [_row(c[0] + along * end + across * y, c[1] - along * end + across * y, into, 0.0) for y, into in rows]


def _apart(rects: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """`keep`, less every bay that overlaps one before it."""
    keep = keep.copy()
    small = shapely.buffer(rects, -0.2)
    a, b = shapely.STRtree(small).query(small, "intersects")
    order = np.lexsort((b, a))
    for i, j in zip(a[order].tolist(), b[order].tolist()):
        if i < j and keep[i]:
            keep[j] = False
    return keep


def bays(park: CarPark, road: shapely.Geometry, blocked: shapely.Geometry | None = None) -> tuple[np.ndarray, np.ndarray]:
    """A car park's bays: their middles and the way into each."""
    found = [np.zeros((0, 2))], [np.zeros((0, 2))]
    ways = [*park.aisles, *park.ways]
    corridor = shapely.union_all([shapely.buffer(w, WAY_HALF_M, cap_style="flat") for w in ways]) if ways else None
    for part in shapely.get_parts(park.shape):
        if part.area < LEAST_M2:
            continue
        mine = [g for a in park.aisles for g in shapely.get_parts(shapely.intersection(a, part))
                if g.geom_type == "LineString"]
        room = part.buffer(EDGE_M, join_style="mitre")
        shapely.prepare(room)
        for rows in ([_beside(mine)] if mine else []) + [_filled(part, road)]:
            xy, into = (np.concatenate([r[k] for r in rows]) if rows else np.zeros((0, 2)) for k in (0, 1))
            if not len(xy):
                continue
            row = np.repeat(np.arange(len(rows)), [len(r[0]) for r in rows])
            rects = _rects(xy, into, BAY_W, BAY_L)
            keep = shapely.contains(room, rects)
            for zone in (corridor, blocked):
                if zone is not None and not zone.is_empty:
                    keep &= ~shapely.intersects(zone, shapely.buffer(rects, -0.15))
            keep = _apart(rects, keep)
            # One or two by themselves, between things, aren't marked out.
            run = np.cumsum(~keep | np.r_[True, row[1:] != row[:-1]])
            keep &= np.bincount(run, weights=keep)[run] >= LEAST_RUN
            if keep.any():
                found[0].append(xy[keep])
                found[1].append(into[keep])
                break  # the rows down its sides are only for a car park whose aisles say nothing
    return np.concatenate(found[0]), np.concatenate(found[1])


def plan(parks: list[CarPark], centre_xy: np.ndarray, blocked: shapely.Geometry | None = None,
         trunks: np.ndarray | None = None) -> Bays:
    """The bays of the car parks (`settled`), and the cars in them, clear of `blocked` (the road and its side roads, the
    buildings) and of the trees' trunks."""
    road = shapely.LineString(np.asarray(centre_xy)[:, :2])
    shapely.prepare(road)
    if blocked is not None:
        shapely.prepare(blocked)  # a city's houses, asked of every car park
    parts = [none()]
    for park in parks:
        xy, into = bays(park, road, blocked)
        away = shapely.distance(shapely.points(xy), road)
        xy, into, away = (v[away <= CARS_REACH_M] for v in (xy, into, away))
        if not len(xy):
            continue
        x, y = park.shape.centroid.coords[0]
        rng = np.random.default_rng(zlib.crc32(f"{x:.0f},{y:.0f}".encode()))
        share = rng.uniform(*(FULL if park.ground in (SEALED, CONCRETE) else FULL_UNSEALED))
        u = rng.random((len(xy), 4))
        car = np.where(u[:, 0] < share, parked_cars.pick(u[:, 1], parked_cars.BODY_SHARES), -1)
        colour = parked_cars.pick(u[:, 2], [s for _, s in parked_cars.COLOURS])
        turn = rng.normal(0.0, 0.02, len(xy))
        nose = into * np.where(u[:, 3] < REVERSED, -1.0, 1.0)[:, None]
        nose = np.column_stack([nose[:, 0] * np.cos(turn) - nose[:, 1] * np.sin(turn),
                                nose[:, 0] * np.sin(turn) + nose[:, 1] * np.cos(turn)])
        parts.append(Bays(xy, into, car, colour, nose, away,
                          np.full(len(xy), park.ground in (SEALED, CONCRETE)) & (away <= LINES_REACH_M)))
    out = joined(*parts)
    if not len(out):
        return out
    # Two car parks mapped over each other would park two cars in one place.
    out = out.subset(_apart(_rects(out.xy, out.into, BAY_W, BAY_L), np.ones(len(out), bool)))
    if trunks is not None and len(trunks):
        rects = _rects(out.xy, out.into, 1.9 + 2 * TREE_CLEAR_M, BAY_L + TREE_CLEAR_M)
        out.car[np.unique(shapely.STRtree(rects).query(shapely.points(np.asarray(trunks)[:, :2]), "intersects")[1])] = -1
    cars = np.flatnonzero(out.car >= 0)
    if len(cars) > MAX_CARS:
        out.car[cars[np.argsort(out.away[cars], kind="stable")[MAX_CARS:]]] = -1
    return out.subset((out.car >= 0) | out.marked)


def joined(*parts: Bays) -> Bays:
    return Bays(**{f.name: np.concatenate([getattr(p, f.name) for p in parts]) for f in fields(Bays)})


def save(path, planned: Bays) -> None:
    np.savez_compressed(path, **{f.name: getattr(planned, f.name) for f in fields(planned)})


def load(path) -> Bays:
    with np.load(path) as p:
        return Bays(**{f.name: p[f.name] for f in fields(Bays)})


# -- building ------------------------------------------------------------------------------------------------------------

def build(planned: Bays, frame: LocalFrame, ground: Callable, water: Callable, paved: Callable) -> tuple[list[Mesh], dict]:
    """The cars, their colliders and the bays' lines on the ground as drawn (`ground(e, n)`: its height, NaN off it), none in
    the `water` and lines only where it's `paved` (the same)."""
    planned = planned.subset(~np.isfinite(np.asarray(water(*planned.xy.T), float)))
    cars, solids = _cars(planned, frame, ground)
    lines = _lines(planned, frame, paved)
    summary = {"bays": len(planned), "cars": sum(n for _, n in cars), "solid_cars": sum(n for _, n in solids),
               "lines": sum(n for _, n in lines)}
    return split([m for m, _ in cars + solids + lines]), summary


def cells(xy: np.ndarray, frame: LocalFrame) -> list[tuple[str, np.ndarray]]:
    """What's at `xy` by CHUNK_M cells, for a mesh each: the cell's name, and which are in it."""
    cell = np.floor((xy - (frame.e0, frame.n0)) / CHUNK_M).astype(int)
    out = []
    for k in np.unique(cell, axis=0):
        name = f"{'E' if k[0] >= 0 else 'W'}{abs(k[0])}{'N' if k[1] >= 0 else 'S'}{abs(k[1])}"
        out.append((name, np.flatnonzero((cell == k).all(axis=1))))
    return out


def _cars(planned: Bays, frame: LocalFrame, ground: Callable) -> tuple[list, list]:
    p = planned.subset(planned.car >= 0)
    if not len(p):
        return [], []
    right = np.column_stack([p.nose[:, 1], -p.nose[:, 0]])
    wheels = np.stack([p.xy + f * 1.35 * p.nose + r * 0.75 * right for f in (1, -1) for r in (1, -1)], axis=1)
    h = np.asarray(ground(wheels[..., 0], wheels[..., 1]), float).reshape(-1, 4)
    pitch, roll = (h[:, 0] + h[:, 1] - h[:, 2] - h[:, 3]) / (4 * 1.35), (h[:, 0] - h[:, 1] + h[:, 2] - h[:, 3]) / (4 * 0.75)
    twist = np.abs(h[:, 0] - h[:, 1] - h[:, 2] + h[:, 3]) / 4
    sits = np.isfinite(h).all(axis=1) & (np.hypot(pitch, roll) < STEEPEST) & (twist < 0.08)
    # The way each car's own axes go, in east, north and up.
    forward = np.column_stack([p.nose, pitch])
    forward /= np.linalg.norm(forward, axis=1, keepdims=True)
    side = np.column_stack([right, roll])
    up = np.cross(side, forward)
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    side = np.cross(forward, up)
    axes = np.stack([side, up, forward], axis=1)
    at = np.column_stack([p.xy, h.mean(axis=1)])
    cars, solids = [], []
    for name, here in cells(p.xy, frame):
        here = here[sits[here]]
        for made, chosen in ((cars, here), (solids, here[p.away[here] <= SOLID_REACH_M])):
            pos, nrm, uv, tri, count = [], [], [], [], 0
            for i in chosen.tolist():
                if made is solids:
                    q, t = parked_cars.collider(int(p.car[i]))
                    n, w = np.tile([0.0, 1.0, 0.0], (len(q), 1)), np.zeros((len(q), 2))
                else:
                    q, n, w, t = parked_cars.model(int(p.car[i]), int(p.colour[i]), bool(p.away[i] > FAR_M))
                pos.append(q @ axes[i] + at[i])
                nrm.append(n @ axes[i])
                uv.append(w)
                tri.append(t[:, ::-1] + count)  # its own frame is left-handed
                count += len(q)
            if not pos:
                continue
            e, n, z = np.concatenate(pos).T
            ne, nn, nz = np.concatenate(nrm).T
            stem, material = (COLLIDER_MESH, "walls") if made is solids else (CAR_MESH, parked_cars.MATERIAL)
            made.append((Mesh(f"{stem}_{name}", material, frame.to_ac(e, n, z), np.column_stack([ne, nz, -nn]),
                              np.concatenate(uv), np.concatenate(tri), renderable=made is not solids,
                              lod_out_m=0.0 if made is solids else CARS_LOD_M), len(chosen)))
    return cars, solids


def _lines(planned: Bays, frame: LocalFrame, ground: Callable) -> list:
    """The line down each side of each bay, one where two bays meet."""
    p = planned.subset(planned.marked)
    if not len(p):
        return []
    along = np.column_stack([-p.into[:, 1], p.into[:, 0]])
    middle = np.concatenate([p.xy + s * along * BAY_W / 2 for s in (-1, 1)])
    into = np.concatenate([p.into, p.into])
    _, first = np.unique(np.round(middle / 0.5).astype(int), axis=0, return_index=True)
    middle, into = middle[np.sort(first)], into[np.sort(first)]
    steps = np.linspace(-0.5, 0.5, 5) * BAY_L
    across = np.column_stack([-into[:, 1], into[:, 0]]) * LINE_W / 2
    q = middle[:, None, None] + steps[None, :, None, None] * into[:, None, None] + (
        np.array([-1.0, 1.0])[None, None, :, None] * across[:, None, None])  # line, step, side
    h = np.asarray(ground(q[..., 0], q[..., 1]), float)
    ok = np.isfinite(h).all(axis=(1, 2))
    q, h, middle = q[ok], h[ok] + LINE_LIFT_M, middle[ok]
    k = np.arange(4)[:, None] * 2
    one = np.concatenate([k + (0, 1, 3), k + (0, 3, 2)])
    out = []
    for name, here in cells(middle, frame):
        e, n = q[here].reshape(-1, 2).T
        pos = frame.to_ac(e, n, h[here].ravel())
        tri = orient_up(pos, (one[None] + 10 * np.arange(len(here))[:, None, None]).reshape(-1, 3))
        uv = np.tile(np.column_stack([np.tile([0.0, 1.0], 5), np.repeat(np.arange(5.0), 2)]), (len(here), 1))
        out.append((Mesh(f"{LINE_MESH}_{name}", PAINT, pos, np.tile([0.0, 1.0, 0.0], (len(pos), 1)), uv, tri,
                         lod_out_m=LINE_LOD_M, cast_shadows=False), len(here)))
    return out


def paint_texture() -> Image.Image:
    """Worn white paint."""
    rng = np.random.default_rng(12)
    v = 206 + rng.normal(0, 9, (64, 64))
    return Image.fromarray(np.clip(np.stack([v, v, v - 4], axis=-1), 0, 255).astype(np.uint8))


def materials() -> dict[str, tuple[Material, Image.Image]]:
    return {parked_cars.MATERIAL: (Material(parked_cars.MATERIAL, parked_cars.MATERIAL, properties=dict(parked_cars.PROPS)),
                                   parked_cars.texture()),
            PAINT: (Material(PAINT, PAINT), paint_texture())}
