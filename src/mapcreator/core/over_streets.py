"""Buildings with a street under them: a footbridge from one office to the next, flats over a lane, a shop over an arcade's
mouth. A map draws one as the ground it covers, like any other, and its walls would stand across the street."""

from __future__ import annotations

import numpy as np
import shapely

from mapcreator.core.streets import ROAD

ROOM_M = 4.9  # over a street: a truck is up to 4.3 m high (Australian Design Rule 43), and a sign says less where it's lower
DRIVE_ROOM_M = 3.4  # and over a driveway or a service road, which goes through a house or under a block of flats: an **estimate**
BESIDE_M = 1.0  # the way through is this much wider than the street, on either side
COVERED = 0.8  # of the street's width is under the building all the way through, or it's a corner that's drawn into the street
LEAST_M = 1.5  # shorter than this along the street, the two only touch
ENDS_M = 0.6  # a way through starts and ends this near the building's outline
FOOTBRIDGE_M = 12.0  # one no longer than this along the street, and no further out than SIDES_M past it, stands on nothing
SIDES_M = 7.0
TOUCHES_M = 0.6  # and it's on another building, or half as long again across the street as along it
# A street mapped through a small house is a house in the wrong place, or one that's gone, unless the map says there's a way through.
SMALL_M2, SMALL = 300.0, ("house", "shed", "unknown", "structure")


def mark(buildings: list, streets: list) -> int:
    """Find the `buildings` (`core.buildings.Building`) the `streets` (`core.streets.Street`) go through from one side to the
    other, and set how much of their ground is open (`Building.over`). One that's mapped as standing off the ground
    (`Building.over_m`) is open all over. An open roof (`core.canopies`) has no walls to begin with, and is told what of it lies
    over a road (`Building.road`). Returns how many have a street through them."""
    roads = np.array([shapely.buffer(s.line, s.width_m / 2, cap_style="flat") for s in streets if s.kind == ROAD], dtype=object)
    roofs = [b for b in buildings if b.kind == "canopy"]
    if len(roads) and roofs:
        near = shapely.STRtree(roads)
        for b in roofs:
            if len(on := near.query(b.poly, predicate="intersects")):
                b.road = shapely.union_all(roads[on])
    buildings = [b for b in buildings if b.kind != "canopy"]
    polys = np.array([b.poly for b in buildings], dtype=object)
    for b in buildings:
        if b.over_m is not None:
            b.over = b.poly
    lines = np.array([s.line for s in streets], dtype=object)
    tree = shapely.STRtree(polys)
    street, building = tree.query(lines, predicate="intersects") if len(polys) and len(lines) else np.zeros((2, 0), int)
    found: dict[int, list[int]] = {}
    for i, k in zip(street.tolist(), building.tolist()):
        found.setdefault(k, []).append(i)

    def on_another(k: int) -> bool:
        return len(tree.query(polys[k], predicate="dwithin", distance=TOUCHES_M)) > 1

    marked = 0
    for k, some in found.items():
        b = buildings[k]
        if ways := _through(b.poly, lines[some], np.array([streets[i].width_m for i in some])):
            marked += 1
            b.room_m = ROOM_M if any(streets[i].kind == ROAD for i in some) else DRIVE_ROOM_M
            if b.over is None and all(_footbridge(b.poly, *w, on_another(k)) for w in ways):
                b.over = b.poly
            elif b.over is None and b.kind in SMALL and b.poly.area < SMALL_M2 and not any(streets[i].covered for i in some):
                marked -= 1
            elif b.over is None:
                b.over = shapely.intersection(b.poly, shapely.union_all(
                    [shapely.buffer(_longer(line, width + BESIDE_M), width / 2 + BESIDE_M, cap_style="flat") for line, width in ways]))
    for b in buildings:
        if b.over is b.poly and b.kind == "unknown":  # not the iron shed that anything as small is on the ground
            b.kind, b.roof, b.levels = "commercial", b.roof or "flat", b.levels or (1 if b.height is None else None)
    return marked


def _through(poly: shapely.Polygon, lines: np.ndarray, width_m: np.ndarray) -> list[tuple[shapely.LineString, float]]:
    """The ways right through a building, each with its width."""
    inside = [shapely.intersection(poly, line) for line in lines]
    merged = shapely.line_merge(shapely.union_all([g for p in inside for g in shapely.get_parts(p) if g.geom_type == "LineString"]))
    out, edge = [], poly.exterior
    for way in shapely.get_parts(merged):
        if way.geom_type != "LineString" or way.length < LEAST_M or max(edge.distance(shapely.Point(way.coords[k])) for k in (0, -1)) > ENDS_M:
            continue
        width = float(max((w for w, p in zip(width_m, inside) if shapely.intersection(way, shapely.buffer(p, 0.05)).length > LEAST_M / 2), default=width_m.min()))
        under = shapely.buffer(way, width / 2, cap_style="flat")
        if shapely.intersection(under, poly).area >= COVERED * under.area:
            out.append((way, width))
    return out


def _footbridge(poly: shapely.Polygon, way: shapely.LineString, width: float, on_another: bool) -> bool:
    """Whether a building with a street under it is no more than what's over the street."""
    (x0, y0), (x1, y1) = way.coords[0], way.coords[-1]
    along = np.array([x1 - x0, y1 - y0]) / max(np.hypot(x1 - x0, y1 - y0), 1e-9)
    out = (shapely.get_coordinates(poly) - (x0, y0)) @ np.column_stack([along, (-along[1], along[0])])
    long, across = np.ptp(out, axis=0)
    return bool(long <= FOOTBRIDGE_M and abs(out[:, 1]).max() <= width / 2 + SIDES_M and (on_another or across >= 1.5 * long))


def _longer(line: shapely.LineString, by: float) -> shapely.LineString:
    """A line drawn on straight at either end, as an outline crosses a street at an angle."""
    c = shapely.get_coordinates(line)
    ends = [c[0] - c[1], c[-1] - c[-2]]
    first, last = (d / max(np.hypot(*d), 1e-9) * by for d in ends)
    return shapely.LineString(np.vstack([c[0] + first, c, c[-1] + last]))


def on_the_ground(buildings: list) -> np.ndarray:
    """What of each building stands on the ground."""
    return np.array([b.poly if b.over is None else shapely.difference(b.poly, shapely.buffer(b.over, 0.05)) for b in buildings], dtype=object)


def within(over: shapely.Geometry, poly: shapely.Polygon, drawn: shapely.Polygon) -> shapely.Geometry:
    """What's open under a building whose outline is `drawn` a little plainer than the map's `poly`."""
    return drawn if over is poly else shapely.intersection(drawn, over)


def parted(ring: np.ndarray, over: shapely.Geometry) -> tuple[list, list]:
    """A building's walls round `ring`, as (e0, n0, e1, n1, length): those that stand on the ground, and those `over` a street."""
    near, down, up = shapely.buffer(over, 0.02), [], []
    for a, b in zip(ring, np.roll(ring, -1, axis=0)):
        wall = shapely.LineString([a, b])
        for some, part in ((up, shapely.intersection(wall, near)), (down, shapely.difference(wall, near))):
            for g in shapely.get_parts(part):
                if g.geom_type == "LineString" and g.length >= 0.05:
                    c = shapely.get_coordinates(g)
                    c = c if (c[-1] - c[0]) @ (b - a) > 0 else c[::-1]
                    some.append((*c[0], *c[-1], g.length))
    return down, up


def sides(poly: shapely.Polygon, over: shapely.Geometry) -> list:
    """The walls beside the way through, as `parted` has a building's: seen from the street, which is on their right-hand side as
    the ground outside a building is on its walls'."""
    out = []
    for part in shapely.get_parts(over):
        if part.geom_type != "Polygon":
            continue
        c = shapely.get_coordinates(shapely.orient_polygons(part, exterior_cw=True).exterior)
        inside = shapely.buffer(poly.exterior, 0.05)
        for a, b in zip(c[:-1], c[1:]):
            for g in shapely.get_parts(shapely.difference(shapely.LineString([a, b]), inside)):
                if g.geom_type == "LineString" and g.length >= 0.05:
                    d = shapely.get_coordinates(g)
                    d = d if (d[-1] - d[0]) @ (b - a) > 0 else d[::-1]
                    out.append((*d[0], *d[-1], g.length))
    return out
