"""A circuit's pit boxes: places for a parked car beside the road, clear of it.

The game puts a car in its pit box when it has stood stuck in a race for half a minute or so, and leaves it there
(seen in game, 23 Dec 2026). On a road with two ends the boxes are the grid spots, and nobody comes past those again.
On a circuit the whole field does: one stuck car stopped a race for good, each lap adding the cars that met it. So a
circuit's boxes stand off the road, wherever the built ground has room: level enough, joined to the road without a
step, and with nothing standing on it.

It reads the built meshes, so whatever is there (a footpath, a paved side street behind its closure, a paddock's
verge) is judged as a car would find it.

Each box is on the side the AI line bends towards beside it (`bends`), however slightly. In practice an AI car leaves its
box only then; otherwise it turns to full lock and holds the brake for good. Moving a straight's line by 19 cm at most, so
that it bent the other way, swapped which of 8 cars left and which stayed (in game, 23 Dec 2026).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import shapely
from scipy.spatial import cKDTree

from mapcreator.core.ai_line import AiLine
from mapcreator.core.layout import GRID_MAX, SPAWN_HEIGHT_M, Dummy, RoadModel
from mapcreator.core.scene import LocalFrame, Mesh

HALF_LENGTH_M, HALF_WIDTH_M = 2.4, 1.0  # a car's
# From the road's edge to the box's middle, in the order tried: a car's width clear first, nearer where that's all
# there is. The nearest leaves 0.8 m between the edge and the car.
OFFSETS_M = (3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 2.4, 1.8)
STEP_M = 2.0  # between the places tried along the road
AHEAD_M = 10.0  # the first place tried is this far behind the start line
REACH_M = 1500.0  # and the last this far from it, each way
APART_M = 7.0  # between two boxes' middles
# A car pulls out forwards and across. One 10.2 m from the AI line ran into the car parked 6 m on and 4 m nearer the road
# (in game, 23 Dec 2026), so no box this close ahead, on the same side, is nearer the road by more than WAY_OUT_IN_M.
WAY_OUT_M = 20.0
WAY_OUT_IN_M = 0.5
SLOPE_MAX = 0.12  # of the ground under the car, along and across
# Along the car, the flattest places are taken first, however far off: on 9% a car with no brake on rolled out of its
# box and over the road (in game, 23 Dec 2026). Tyres hold about 1.5% by themselves. Across, they hold it anyway.
ROLLS = (0.015, 0.03, 0.05, 0.08, SLOPE_MAX)
# Past the first GRID_MAX, only places as level as the second of those: more cars aren't worth one that rolls into the lap.
MORE_ROLLS = 2
ROUGH_MAX_M = 0.08  # the ground's distance from level under the car, slope aside
RISE_MAX_M = 0.2  # between points PATH_STEP_M apart on the way to the road: a kerb is 0.15 m
PATH_STEP_M = 0.25
# And no bank on that way, up or down. At Marlborough's kart track three of ten AI cars never got over one that climbs 30 to
# 37% to 1.8 m above their boxes (in game, 30 Dec 2026). They drove out over 7 to 8% at Longford that
# day, so the limit is a guess between, over a car's length so that a kerb isn't taken for a bank.
BANK_MAX, BANK_OVER_M = 0.2, 2.5
# Nor anything solid. At Longford 18 of 26 boxes stood behind a barrier, and 12 of 16 AI cars drove up to it and stayed there
# (in game, 30 Dec 2026). A car pulls out forwards and turns in to the road: how far along the lap it is by the road's
# edge, from a box at the edge, more for each metre between them, and at the most; and how far it rolls straight on first.
# The 26 that got out in game were 3 to 4.8 m along from 2 m off the road, up to 7.5 m from 5 m off it and 12.8 m from 19 m,
# on a curve up to 0.9 m off the straight way (1.5 m from 19 m off; Longford and Whilton Mill).
COMES_OUT_M = (5.0, 0.5, 13.0)
ROLLS_ON_M = 2.0
ROAD_NEAR_M = 30.0  # of the lap, each way from beside a box: the road its car comes out to
BEND_RADIUS_M = 60.0  # no box beside a bend tighter than this: cars run wide there
BEND_NEAR_M = 25.0
# A race track with too few places by those rules takes some further from the road, and beside its bends too: more than
# half of a kart track's lap is tighter than BEND_RADIUS_M. A box is on the side the AI line bends to, so inside a bend, and
# these are at least 5 m from every part of the lap (an estimate).
FAR_OFFSETS_M = (5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0)
BENDS_MIN = 5e-5  # the AI line's turn beside a box, at least, in radians from point to point: more than rounding
SOLID_CLEAR_M = 3.2  # from the box's middle to a collider (validation asks 3 m)
SEEN_CLEAR_M = 0.3  # from the car's sides to anything drawn that stands on the ground
NOSE_CLEAR_M = 3.0  # and from its nose, to drive out
STANDS_M = (0.12, 2.2)  # what stands on the ground: reaching over the first height, starting under the second


def place(road: RoadModel, frame: LocalFrame, meshes: list[Mesh], line: AiLine, start_m: float,
          want: int) -> tuple[list[Dummy], list[Dummy]]:
    """Up to `want` boxes for a layout whose start line is `start_m` along, as AC_PIT_<k> dummies: those nearest the
    line of the flattest ones (`ROLLS`), behind it before ahead of it, on the side `line`, the layout's AI line, bends to,
    facing the layout's direction. A race track short of places looks further from the road and beside its bends
    (`FAR_OFFSETS_M`). `meshes`: every mesh of the built track.

    Then as many more as there's room for behind barriers, up to `want` in all. The game takes no more cars than boxes,
    and a race from the grid needs no way out of them, as on Canberra's streets, where walls stand all along the lap."""
    from mapcreator.core.validate import _Cover, is_ground_mesh  # validate reads this package's meshes back

    def plan(en: np.ndarray) -> np.ndarray:
        """Eastings and northings as AC's x and z."""
        return frame.to_ac(en[..., 0], en[..., 1], np.zeros(en.shape[:-1]))[..., [0, 2]]

    reach = min(REACH_M, road.length / 2)
    back = np.arange(AHEAD_M, reach, STEP_M)
    places = np.column_stack([-back, back]).ravel()  # behind, ahead, further behind...
    around = np.array([[road.at(start_m + d)[k] for k in ("e", "n")] for d in np.arange(-reach, reach + 20.0, 20.0)])
    near = cKDTree(plan(around))

    def close(m: Mesh) -> np.ndarray:
        """The mesh's triangles within reach of the stretch searched."""
        t = m.positions[m.triangles].astype(float)
        if not len(t):
            return t
        middle = t[:, :, [0, 2]].mean(axis=1)
        size = np.hypot(*(t[:, :, [0, 2]] - middle[:, None]).transpose(2, 0, 1)).max(axis=1)
        return t[near.query(middle)[0] <= size + 40.0]

    ground = np.concatenate([close(m) for m in meshes if is_ground_mesh(m.name)] or [np.zeros((0, 3, 3))])
    if not len(ground):
        return []
    cover = _Cover(ground)
    others = [(close(m), "WALL" in m.name) for m in meshes if not is_ground_mesh(m.name)]
    others = [(t, solid) for t, solid in others if len(t)]
    stands = np.concatenate([t for t, _ in others]) if others else np.zeros((0, 3, 3))
    solid = np.concatenate([np.full(len(t), w) for t, w in others]) if others else np.zeros(0, dtype=bool)
    # In plan an upright face is a line, so each triangle is taken as its outline.
    shapes = shapely.linestrings(stands[:, [0, 1, 2, 0]][:, :, [0, 2]]) if len(stands) else np.zeros(0, dtype=object)
    index = shapely.STRtree(shapes)
    low, high = (stands[:, :, 1].min(axis=1), stands[:, :, 1].max(axis=1)) if len(stands) else (np.zeros(0),) * 2
    middle_xy = np.column_stack([road.e, road.n])
    centre, half = cKDTree(middle_xy), np.maximum(road.half_left, road.half_right)
    step = float(road.d[1] - road.d[0])
    n = len(road.d) - 1
    bend = np.abs(road.curvature[:-1]) > 1.0 / BEND_RADIUS_M
    k = int(BEND_NEAR_M / step)
    bend = np.convolve(np.concatenate([bend[-k:], bend, bend[:k]]), np.ones(2 * k + 1), mode="valid") > 0
    line_xz = line.pos[:, [0, 2]]
    line_way = np.roll(line_xz, -1, axis=0) - np.roll(line_xz, 1, axis=0)
    line_points, turns = cKDTree(line_xz), bends(line)
    along, across = (a.ravel() for a in np.meshgrid(np.linspace(-HALF_LENGTH_M, HALF_LENGTH_M, 5),
                                                    np.linspace(-HALF_WIDTH_M, HALF_WIDTH_M, 4), indexing="ij"))
    level = np.column_stack([along, across, np.ones(len(along))])

    def stand(p: dict, side: float, offsets: tuple[float, ...]) -> list[tuple]:
        """The `offsets` where a box beside the road at `p` is clear of the road, by the least of them, and on the side the
        AI line bends to: each with its middle and the ground's height under the car and on the way to the road. The heights are asked for all at
        once: one place at a time took most of a hilly circuit's track stage (Dec 2026)."""
        way = np.array([np.cos(p["heading"]), np.sin(p["heading"])])
        out = side * np.array([-way[1], way[0]])
        edge = p["half_left"] if side > 0 else p["half_right"]
        found, asked = [], []
        for off in offsets:
            xy = np.array([p["e"], p["n"]]) + out * (edge + off)
            # Clear of the road everywhere, not only beside this place: the inside of a corner reaches its other leg.
            i = centre.query_ball_point(xy, float(half.max()) + min(offsets))
            if len(i) and (np.hypot(*(middle_xy[i] - xy).T) < half[i] + min(offsets) - 0.05).any():
                continue
            i = line_points.query(plan(xy))[1]
            towards = side * turns[[i - 1, i, (i + 1) % len(turns)]]  # and either side, should the game take the next one
            if towards[1] < BENDS_MIN or towards.min() <= 0:
                continue
            away = plan(xy) - line_xz[i]  # `beside`: inside a hairpin its other leg may be the nearer, on the other side
            if side * (away[0] * line_way[i, 1] - away[1] * line_way[i, 0]) <= 0:
                continue
            feet = xy + along[:, None] * way + across[:, None] * out
            path = xy - np.arange(0.0, off + 0.5, PATH_STEP_M)[:, None] * out
            # And the way validation takes, straight to the AI line's nearest point: inside a hairpin that's another one.
            direct, _, far = straight_out(line, plan(xy), i)
            direct = plan(xy) + np.arange(0.0, max(far, 0.0) + 0.5, PATH_STEP_M)[:, None] * direct
            found.append((off, xy, len(path)))
            asked.append(np.vstack([plan(feet), plan(path), direct]))
        if not found:
            return []
        h = cover.top(np.vstack(asked))
        return [(*f, own) for f, own in zip(found, np.split(h, np.cumsum([len(a) for a in asked])[:-1]), strict=True)]

    def fits(d: float, p: dict, side: float, off: float, xy: np.ndarray, steps: int, h: np.ndarray,
             shut_in: bool) -> tuple | None:
        """How flat the box is (its place in `ROLLS`), its middle, its ground's height, the road there, how far along it
        is and how far from the road's middle (+ left), where a car can stand `off` metres past the road's edge (one of
        `stand`'s places). Not behind something solid, unless `shut_in`."""
        way = np.array([np.cos(p["heading"]), np.sin(p["heading"])])
        out = side * np.array([-way[1], way[0]])
        edge = p["half_left"] if side > 0 else p["half_right"]
        if not np.isfinite(h).all():
            return None
        h, way_out, direct = np.split(h, [len(level), len(level) + steps])
        fit = np.linalg.lstsq(level, h, rcond=None)[0]
        if np.abs(fit[:2]).max() > SLOPE_MAX or np.abs(level @ fit - h).max() > ROUGH_MAX_M \
                or np.abs(np.diff(way_out)).max() > RISE_MAX_M or max(bank(way_out), bank(direct)) > BANK_MAX:
            return None
        at = plan(xy)
        if len(stands):
            corners = xy + np.array([[-HALF_LENGTH_M, -HALF_WIDTH_M], [HALF_LENGTH_M + NOSE_CLEAR_M, -HALF_WIDTH_M],
                                     [HALF_LENGTH_M + NOSE_CLEAR_M, HALF_WIDTH_M],
                                     [-HALF_LENGTH_M, HALF_WIDTH_M]]) @ np.array([way, out])
            car = shapely.Polygon(plan(corners))
            beside = index.query(car, predicate="dwithin", distance=SEEN_CLEAR_M)
            round_it = index.query(shapely.Point(at), predicate="dwithin", distance=SOLID_CLEAR_M)
            hit = np.concatenate([beside, round_it[solid[round_it]]])
            y = float(fit[2])
            if ((high[hit] > y + STANDS_M[0]) & (low[hit] < y + STANDS_M[1])).any():
                return None
            if not shut_in:
                across = way_out_of(line, at, int(line_points.query(at)[1]), HALF_WIDTH_M + SEEN_CLEAR_M)
                across = index.query(across, predicate="intersects")
                across = across[solid[across]]
                if len(across) and in_the_way(cover, stands[across], y):
                    return None
        return int(np.searchsorted(ROLLS, abs(fit[0]))), at, float(fit[2]), p, d, side * (edge + off)

    def spread(boxes: list[tuple], first: Sequence[tuple] = ()) -> list[tuple]:
        """`first`, and the first of the boxes, flattest first, that keep apart and out of each other's way out, up to
        `want` in all; on a street circuit, past GRID_MAX only level ones (`MORE_ROLLS`)."""

        def clash(a: tuple, b: tuple) -> bool:
            if np.hypot(*(a[1] - b[1])) < APART_M:
                return True
            ahead = (a[4] - b[4] + road.length / 2) % road.length - road.length / 2
            front, rear = (a, b) if ahead > 0 else (b, a)
            return a[5] * b[5] > 0 and abs(ahead) < WAY_OUT_M and abs(front[5]) < abs(rear[5]) - WAY_OUT_IN_M

        out = list(first)
        for box in sorted(boxes, key=lambda b: b[0]):  # a stable sort: the nearest first among equals
            if len(out) >= GRID_MAX and box[0] >= MORE_ROLLS and road.race_grid is None:
                break
            if len(out) < want and not any(clash(box, b) for b in out):
                out.append(box)
        return out

    def search(offsets: tuple[float, ...], by_bends: bool, first: Sequence[tuple] = (), shut_in: bool = False) -> list[tuple]:
        """`first` and as many more boxes as there's room for at these `offsets`, up to `want`."""
        boxes: list[tuple] = []
        for d in start_m + places:
            if not by_bends and bend[int(round((d % road.length) / step)) % n]:
                continue
            p, before = road.at(float(d)), len(boxes)
            for side in (1.0, -1.0):
                best = None
                for off, xy, steps, h in stand(p, side, offsets):
                    box = fits(float(d), p, side, off, xy, steps, h, shut_in)
                    if box is not None and (best is None or box[0] < best[0]):
                        best = box
                    if best is not None and best[0] == 0:
                        break
                if best is not None:
                    boxes.append(best)
            if any(b[0] == 0 for b in boxes[before:]) and len(spread([b for b in boxes if b[0] == 0], first)) >= want:
                break
        return spread(boxes, first)

    chosen = search(OFFSETS_M, False)
    if len(chosen) < want and road.race_grid is not None:
        chosen = search(FAR_OFFSETS_M, True, chosen)
    clear = len(chosen)
    for offsets, by_bends in ((OFFSETS_M, False), (FAR_OFFSETS_M, True))[:1 if road.race_grid is None else 2]:
        if len(chosen) < want and len(stands):
            chosen = search(offsets, by_bends, chosen, shut_in=True)
    found = []
    for k, (_, at, y, p, _, _) in enumerate(chosen):
        forward = [float(np.cos(p["heading"])), 0.0, float(-np.sin(p["heading"]))]
        found.append(Dummy(f"AC_PIT_{k}", [float(at[0]), y + SPAWN_HEIGHT_M, float(at[1])], forward))
    return found[:clear], found[clear:]


def straight_out(line: AiLine, at: np.ndarray, i: int) -> tuple[np.ndarray, np.ndarray, float]:
    """The way straight from a box at `at` (AC x, z) to the nearest point of the AI line, its `i`th, and the lap's own
    direction there, as unit vectors, and how far the road's edge is along the first."""
    to = line.pos[i, [0, 2]] - at
    gap = max(float(np.hypot(*to)), 1e-9)
    way = to / gap
    left = np.array([way[1], -way[0]])  # facing along `way`, x being east and z south
    ahead = line.pos[(i + 1) % len(line.pos), [0, 2]] - line.pos[i - 1, [0, 2]]
    on_left = left @ ahead > 0  # the box, seen from the road
    return way, left if on_left else -left, gap - float(line.extra[i, 5 if on_left else 6])


def way_out_of(line: AiLine, at: np.ndarray, i: int, half: float) -> shapely.Geometry:
    """The ground an AI car may drive over from a box at `at` to the road, in plan (AC x, z): between the way straight
    across and the way that comes out furthest along (`COMES_OUT_M`), and `half` to either side."""
    way, ahead, far = straight_out(line, at, i)
    far = max(far, 0.01)
    edge = at + way * far
    least, more, most = COMES_OUT_M
    area = shapely.Polygon([at, edge, edge + ahead * min(least + more * far, most), at + ahead * ROLLS_ON_M])
    area = area.buffer(half, quad_segs=2)
    # Less the road, and what's across it: in a hairpin the car meets the road before then.
    near = min(int(np.ceil(ROAD_NEAR_M / max(float(line.length[1] - line.length[0]), 0.1))), len(line.pos) // 3)
    k = np.arange(i - near, i + near + 1) % len(line.pos)
    middle = line.pos[k][:, [0, 2]]
    along = line.pos[(k + 1) % len(line.pos)][:, [0, 2]] - line.pos[k - 1][:, [0, 2]]
    along /= np.maximum(np.hypot(*along.T), 1e-9)[:, None]
    to_left = np.column_stack([along[:, 1], -along[:, 0]])
    sides = [middle + to_left * line.extra[k, 5:6], middle - to_left * line.extra[k, 6:7]]
    pieces = [shapely.Polygon([sides[0][j], sides[0][j + 1], sides[1][j + 1], sides[1][j]]) for j in range(len(k) - 1)]
    left = shapely.difference(area, shapely.union_all(shapely.make_valid(pieces)))
    parts = shapely.get_parts(left)
    return parts[shapely.distance(parts, shapely.Point(at)).argmin()] if len(parts) else area


def in_the_way(cover, solid: np.ndarray, y: float) -> bool:
    """Whether any of the triangles `solid` stands on the ground under it (`cover`'s; `y` where there's none), and not over a
    car's head or in the ground."""
    under = cover.top(solid[:, :, [0, 2]].mean(axis=1))
    under = np.where(np.isfinite(under), under, y)
    return bool(((solid[:, :, 1].max(axis=1) > under + STANDS_M[0]) & (solid[:, :, 1].min(axis=1) < under + STANDS_M[1])).any())


def bank(heights: np.ndarray) -> float:
    """The steepest slope over a car's length on the way out of a box, up or down: `heights` are the ground's every
    PATH_STEP_M. A way shorter than that is taken whole."""
    k = min(round(BANK_OVER_M / PATH_STEP_M), len(heights) - 1)
    return float(np.fmax.reduce(np.abs(heights[k:] - heights[:-k])) / (k * PATH_STEP_M)) if k > 0 else 0.0


def beside(line: AiLine, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For boxes at `boxes` (AC x, z): the nearest point of the AI line to each, and how far to its left (+) or right
    (-) the box is."""
    xz = line.pos[:, [0, 2]]
    i = cKDTree(xz).query(boxes)[1]
    ahead = xz[(i + 1) % len(xz)] - xz[i - 1]
    ahead /= np.maximum(np.hypot(*ahead.T), 1e-9)[:, None]
    away = boxes - xz[i]
    return i, away[:, 0] * ahead[:, 1] - away[:, 1] * ahead[:, 0]  # x is east and z south


def bends(line: AiLine) -> np.ndarray:
    """How far a circuit's AI line turns at each of its points, in radians, + to the left: from the points alone, as
    written to the file. The file's own direction and radius (extra fields 8 and 4) don't move the AI out of a box."""
    xz = line.pos[:, [0, 2]].astype(np.float32).astype(float)
    before, after = xz - np.roll(xz, 1, axis=0), np.roll(xz, -1, axis=0) - xz
    cross = before[:, 1] * after[:, 0] - before[:, 0] * after[:, 1]  # x is east and z south
    return np.arctan2(cross, (before * after).sum(axis=1))


def instead_of_grid(dummies: list[Dummy], boxes: list[Dummy], shut_in: Sequence[Dummy] = ()) -> list[Dummy]:
    """The layout's dummies with `boxes` for pit boxes, and those that are `shut_in` after them (`place`). The game takes as
    many cars as there are boxes, so where fewer were found than the grid has spots, the grid is cut to match; with under
    two there'd be nobody to race and no way onto the lap in practice, and the grid spots stay the boxes, the first
    GRID_MAX of them."""
    def number(d: Dummy) -> int:
        return int(d.name.rpartition("_")[2])

    on_grid = [d for d in dummies if d.name.startswith("AC_PIT_") and number(d) < GRID_MAX] if len(boxes) < 2 else []
    boxes = [] if on_grid else boxes
    first = len(on_grid) + len(boxes)
    room = sum(d.name.startswith("AC_START_") for d in dummies) - first
    more = [replace(d, name=f"AC_PIT_{k}") for k, d in enumerate(shut_in[:max(room, 0)], first)]
    kept = {d.name for d in on_grid} | {f"AC_START_{k}" for k in range(first + len(more))}
    return [d for d in dummies if not d.name.startswith(("AC_PIT_", "AC_START_")) or d.name in kept] + boxes + more
