"""Garage doors: in the wall of a house or a shed that a driveway ends at.

Every wall had a window a bay, so a driveway ran up to a window. Where one ends at a wall, mapped (`core.streets`) or made
up (`core.house_drives`), that wall has a garage door now: DOUBLE_M or SINGLE_M wide and HEIGHT_M high, standing on the
ground outside it, with the wall plain round it (`core.buildings`).

A mapped driveway ends at a wall where it runs into one within AHEAD_M, or has just run through one. In Geelong, Casey,
Canberra, Logan, Fremantle and Adelaide 6,500 of 16,900 free ends have a building within 6 m ahead (Dec 2026), most of them
within 2 m, and 98 in 100 meet its wall square on.

The doors' sizes are the common ones sold; which house has a double one goes by its wall, and the colours are estimates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely

from mapcreator.core import streets

DOUBLE_M, SINGLE_M, HEIGHT_M = 4.8, 2.6, 2.15
LOWEST_M = 1.9  # no door where there's less wall than this over the ground
JAMB_M = 0.25  # the wall left either side of one, at least
OWN_FRONT_M = 8.0  # a wall no longer than this with room for a double door is a garage's own front
WIDE_HOUSE_M = 12.0  # and a longer one has a double door where the house is this wide
AHEAD_M, BACK_M = 4.0, 3.0
SQUARE = 0.7  # the driveway meets the wall within 45 degrees of square
SHIFT_M = 1.5  # a door moves this far along its wall to fit, no further
JOINS_M = 0.5  # an end this near another way isn't free: the driveway goes on
COLOURS = ((0.35, (228, 228, 222)), (0.25, (214, 204, 180)), (0.2, (150, 152, 152)), (0.2, (74, 76, 80)))  # estimates


@dataclass(frozen=True)
class End:
    """A driveway's end: where, the way it's heading (a unit vector), how far before it to look from, and whether it's for
    a double garage (None: by the wall)."""

    at: tuple[float, float]
    into: tuple[float, float]
    back: float = BACK_M
    double: bool | None = None


@dataclass(frozen=True)
class Door:
    """A door in a wall, in metres from the wall's first corner, and its colour (into COLOURS)."""

    a: float
    b: float
    colour: int


def mapped(ways: list) -> list[End]:
    """The free ends of the mapped driveways (`streets.Street`s)."""
    ways = [w for w in ways if w.line.length > 0]
    tree, out = shapely.STRtree([w.line for w in ways]), []
    for w in ways:
        if w.kind != streets.DRIVEWAY:
            continue
        c = shapely.get_coordinates(w.line)
        for end, before in ((c[0], c[1]), (c[-1], c[-2])):
            d = end - before
            run = float(np.hypot(*d))
            if run < 0.3 or len(tree.query(shapely.Point(end), "dwithin", distance=JOINS_M)) > 1:
                continue
            out.append(End(tuple(end), tuple(d / run), min(run, BACK_M)))
    return out


def made_up(drives: list) -> list[End]:
    """The ends of the made-up driveways that run to a wall (`house_drives.Drive`s)."""
    out = []
    for d in drives:
        if d.beside:
            continue
        ring = shapely.get_coordinates(d.shape)
        start, far = ring[:2].mean(axis=0), ring[3:5].mean(axis=0)
        into = (far - start) / np.hypot(*(far - start))
        out.append(End(tuple(far), tuple(into), BACK_M, bool(np.hypot(*(ring[3] - ring[4])) > (DOUBLE_M + SINGLE_M) / 2)))
    return out


def fit(ends: list[End], polys: list[shapely.Polygon]) -> dict[int, dict[tuple[float, float], Door]]:
    """The doors the ends call for: by building (its place in `polys`, whose outlines run anticlockwise), then by the corner
    its wall starts at. One a wall."""
    out: dict[int, dict[tuple[float, float], Door]] = {}
    tree = shapely.STRtree(polys)
    for end in ends:
        at, into = np.array(end.at), np.array(end.into)
        start = at - into * end.back
        ray = shapely.LineString([start, at + into * AHEAD_M])
        hits = [(float(((shapely.get_coordinates(x) - start) @ into).min()), int(k)) for k in tree.query(ray, "intersects")
                if not (x := ray.intersection(polys[k].exterior)).is_empty]
        if not hits:
            continue
        ahead, k = min(hits)
        ring = np.asarray(polys[k].exterior.coords)[:-1, :2]
        side = np.roll(ring, -1, axis=0) - ring
        length = np.hypot(*side.T)
        along = side / np.maximum(length, 1e-9)[:, None]
        to = start + into * ahead - ring
        t = (to * along).sum(axis=1)
        off = np.abs(to[:, 0] * along[:, 1] - to[:, 1] * along[:, 0])
        facing = -(along[:, 1] * into[0] - along[:, 0] * into[1])
        on = (off < 0.05) & (t > -0.05) & (t < length + 0.05) & (facing > SQUARE)
        if not on.any():
            continue
        n = int(np.argmax(on * length))
        across = ring @ along[n]
        double = end.double if end.double is not None else (length[n] <= OWN_FRONT_M or np.ptp(across) >= WIDE_HOUSE_M)
        for wide in (DOUBLE_M, SINGLE_M)[0 if double else 1:]:
            low, high = JAMB_M + wide / 2, length[n] - JAMB_M - wide / 2
            middle = float(np.clip(t[n], low, high)) if low <= high else np.inf
            if abs(middle - t[n]) <= SHIFT_M:
                u = np.random.default_rng([abs(int(v * 10)) for v in ring[n]]).random()
                colour = int(np.searchsorted(np.cumsum([share for share, _ in COLOURS]), u, side="right"))
                out.setdefault(k, {}).setdefault(tuple(ring[n].tolist()), Door(
                    middle - wide / 2, middle + wide / 2, min(colour, len(COLOURS) - 1)))
                break
    return out
