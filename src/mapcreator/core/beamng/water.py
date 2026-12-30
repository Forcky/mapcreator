"""The level's ponds, rivers and sea as the game's own water: it's drawn with a depth, and a car floats, stalls and gets wet in it.

The game knows three kinds. A `WaterBlock` is a box with a level top, turned any way; the ground hides its edges, so it's seen only
where the land inside it is lower than its top. A `River` is a ribbon through points, each with a width. A `WaterPlane` is the sea:
level, and without an end.

A pond needs a box whose edge is under the ground all round (`ponds`). Where one box that holds the whole pond would also stand
over lower land, as below a dam's wall, it gets a level ribbon with its own outline instead, and where that doesn't fit either, a
few boxes. A river's ribbon follows the middle of its outline (`ribbons`), a little wider than it is, so that its edges lie in
the banks.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

from mapcreator.core.beamng import formats, ground

FLAT_M = 0.05  # a surface with no more than this between its highest and its lowest is level
OVER_M = 0.05  # land this little under a pond's top may lie in its box...
BESIDE_M, BESIDE_OVER_M = 2.5, 0.4  # ...or this little, this near the pond: its shore is mapped no more closely than that
CELL_M, CELLS = 1.0, 700  # a water is looked at in squares of this, or larger so that it has at most so many a side
BY_DEG = 7.5  # the turns a box is tried at
SLICE_M, SLICES, FINER = 3.0, 30, 100  # a pond's ribbon has a point every so many metres along it, but no more than so many...
LONG_M, ROOM = 1000.0, 0.12  # ...and one as long as this is tried with more points too, and seen with this share of its length past it...
STRAIGHTER = 0, 2, 5, 10  # tried with its middle smoothed over so many points...
SWEPT = 0.9, 0.02  # ...and is good enough if it holds this much of the pond, and lower land of no more than this much of its size
SMALL = 120  # for the cutting, squares a side
MOST_EACH, SHARE = 12, 0.985  # a pond is cut into at most so many boxes, until they hold this much of it
LAKE_SMALL, LAKE_EACH, LAKE_SHARE = 250, 48, 0.9999  # the same three for a lake (`LAKE_M2`), whose shore is many kilometres
LAKE_LEAST_M2 = 200.0  # none is made for less of it than this
LAKE_SWEPT = 0.98  # a ribbon that holds less of a lake than this is held against the boxes it could be
LEAST_M2 = 4.0
DEEPER_M = 1.5  # how far a box goes down past the ground's lowest point in it

ALONG_M = 12.0  # between a river's points...
BESIDE = 1.15, 1.0  # its ribbon is this much wider than the river: times, and metres more
LEAST_RIVER_M = 15.0  # a shorter one is left as a level pond


@dataclass(frozen=True)
class Block:
    x: float  # the middle of its top
    y: float
    top: float
    wide: float
    long: float
    deep: float
    turn: float  # degrees, anticlockwise from above


def around(tri: np.ndarray, most: int = CELLS) -> ground.Grid:
    """A grid of its own for the surface `tri`, or for any points, with some room round it: more for a long one, whose ribbon may
    stick out."""
    at = np.reshape(tri, (-1, np.shape(tri)[-1]))[:, :2]
    lo, hi = at.min(axis=0), at.max(axis=0)
    if (long := float((hi - lo).max())) >= LONG_M:
        lo, hi = lo - ROOM * long, hi + ROOM * long
    cell = max(CELL_M, float((hi - lo).max()) / (most - 12))
    size = int(np.ceil((hi - lo).max() / cell)) + 12
    x0, y0 = (lo + hi) / 2 - (size - 1) * cell / 2
    return ground.Grid(float(x0), float(y0), cell, size)


def _raster(tri: np.ndarray) -> tuple[ground.Grid, np.ndarray]:
    """The surface `tri` on its own grid, NaN where there's none."""
    grid = around(tri)
    return grid, ground.rasterise(grid, tri)[0]


def _turned(xy: np.ndarray, deg: float) -> np.ndarray:
    a = np.radians(deg)
    return xy @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])  # into the axes of a box turned by `deg`


def _back(xy: np.ndarray, deg: float) -> np.ndarray:
    return _turned(xy, -deg)


def _fullest(mask: np.ndarray, value: np.ndarray) -> tuple[int, int, int, int, int]:
    """The rectangle of True in `mask` with the most `value` in it: how much, and its first and last row and column (past the end)."""
    rows, cols = mask.shape
    to = np.pad(value, ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1).ravel()  # what's in it up to each corner
    # The widest that goes up from each square as far as it's open there: between which columns, and from which row.
    here, shut = np.arange(cols), ~mask
    left = np.maximum.accumulate(np.where(mask, 0, here + 1), axis=1)
    right = np.minimum.accumulate(np.where(mask, cols, here)[:, ::-1], axis=1)[:, ::-1].copy()
    left[shut], right[shut] = 0, cols
    for r in range(1, rows):
        np.maximum(left[r], left[r - 1], out=left[r], where=mask[r])
        np.minimum(right[r], right[r - 1], out=right[r], where=mask[r])
    down = np.arange(1, rows + 1)[:, None]
    above = np.maximum.accumulate(np.where(shut, down, 0), axis=0)
    a, b = above * (cols + 1), down * (cols + 1)
    held = np.where(mask, to[b + right] - to[b + left] - to[a + right] + to[a + left], 0)
    if not (most := int(held.max(initial=0))):
        return 0, 0, 0, 0, 0
    r, c = np.nonzero(held == most)
    k = np.lexsort((above[r, c], right[r, c], r))[0]
    r, c = r[k], c[k]
    return most, int(above[r, c]), int(r + 1), int(left[r, c]), int(right[r, c])


def _cut(need: np.ndarray, bad: np.ndarray, deg: float, small: int = SMALL, most: int = MOST_EACH,
         enough: float = SHARE, least: float = 1) -> tuple[list[tuple[float, float, float, float]], float]:
    """Boxes turned by `deg` that hold the points `need` and none of `bad`, as (u0, v0, u1, v1) in their own axes, and the
    share of `need` they hold, each at least so many points of it. They go on under land that's higher than the water, where nobody sees them, so that none ends
    short of the shore: two may share that, but no water."""
    p, b = _turned(need, deg), _turned(bad, deg)
    lo, hi = p.min(axis=0), p.max(axis=0)
    cell = max(0.5, float((hi - lo).max()) / small)
    lo = lo - 1.5 * cell
    shape = np.ceil((hi - lo) / cell).astype(int) + 2
    want, wrong = np.zeros(shape[::-1], int), np.zeros(shape[::-1], bool)
    i = np.floor((p - lo) / cell).astype(int)
    np.add.at(want, (i[:, 1], i[:, 0]), 1)
    i = np.floor((b - lo) / cell).astype(int)
    i = i[((i >= 0) & (i < shape)).all(axis=1)]
    wrong[i[:, 1], i[:, 0]] = True
    wet, open_, out, whole = want > 0, ~wrong, [], len(need)
    while len(out) < most and want.sum() > (1 - enough) * whole:
        n, r0, r1, c0, c1 = _fullest(open_, want)
        if n < least:
            break
        # No more of it than there's water for, and a square over the shore, whose line may be in the next one.
        rows, cols = (np.flatnonzero((want[r0:r1, c0:c1] > 0).any(axis=a)) for a in (1, 0))
        r0, r1, c0, c1 = max(r0, r0 + rows[0] - 1), min(r1, r0 + rows[-1] + 2), max(c0, c0 + cols[0] - 1), min(c1, c0 + cols[-1] + 2)
        if (r1 - r0) * (c1 - c0) * cell**2 < LEAST_M2:
            break
        out.append((lo[0] + c0 * cell, lo[1] + r0 * cell, lo[0] + c1 * cell, lo[1] + r1 * cell))
        open_[r0:r1, c0:c1] &= ~wet[r0:r1, c0:c1]
        want[r0:r1, c0:c1] = 0
    return out, 1 - want.sum() / whole


def _swept(need: np.ndarray, deg: float, cell: float) -> list[np.ndarray]:
    """Ribbons along `deg` as wide as the points `need` are at each place, as rows of x, y and width: one through their middle,
    and straighter ones, wider by as much as they leave it."""
    p = _turned(need, deg)
    ends = p[:, 0].min() - cell / 2, p[:, 0].max() + cell / 2
    return [r for most in (SLICES, FINER)[:1 + (ends[1] - ends[0] >= LONG_M)] for r in _sliced(p, ends, deg, cell, most)]


def _sliced(p: np.ndarray, ends: tuple[float, float], deg: float, cell: float, most: int) -> list[np.ndarray]:
    n = max(1, round((ends[1] - ends[0]) / max(SLICE_M, (ends[1] - ends[0]) / most)))
    of = np.minimum(((p[:, 0] - ends[0]) / (ends[1] - ends[0]) * n).astype(int), n - 1)
    lo, hi = np.full(n, np.inf), np.full(n, -np.inf)
    np.minimum.at(lo, of, p[:, 1] - cell / 2)
    np.maximum.at(hi, of, p[:, 1] + cell / 2)
    if not np.isfinite(lo).all():
        return []
    u = np.concatenate([[ends[0]], ends[0] + (np.arange(n) + 0.5) * (ends[1] - ends[0]) / n, [ends[1]]])
    out = []
    for smooth in STRAIGHTER:
        middle = ndimage.gaussian_filter1d((lo + hi) / 2, smooth, mode="nearest") if smooth else (lo + hi) / 2
        wide = 2 * np.maximum(hi - middle, middle - lo)
        middle, wide = (np.r_[a[0], a, a[-1]] for a in (middle, wide))
        out.append(np.column_stack([_back(np.column_stack([u, middle]), deg), wide]))
    return out


def outline(line: np.ndarray) -> np.ndarray:
    """The two edges of a ribbon (rows of x, y, any, and its width last), as (2, n, 2)."""
    along = np.gradient(line[:, :2], axis=0)
    along /= np.maximum(np.linalg.norm(along, axis=1), 1e-9)[:, None]
    across = np.column_stack([-along[:, 1], along[:, 0]]) * line[:, -1:] / 2
    return np.stack([line[:, :2] + across, line[:, :2] - across])


def _folds(line: np.ndarray) -> bool:
    """Whether an edge of a ribbon goes back on itself, as a wide one's does in a tight bend."""
    step = np.diff(line[:, :2], axis=0)
    return bool((np.einsum("enk,nk->en", np.diff(outline(line), axis=1), step) <= 0).any())


def _covered(grid: ground.Grid, line: np.ndarray) -> np.ndarray:
    """The squares of `grid` that a ribbon stands over."""
    a, b = (np.column_stack([e, np.zeros(len(e))]) for e in outline(line))
    tri = np.concatenate([np.stack([a[:-1], b[:-1], a[1:]], axis=1), np.stack([b[:-1], b[1:], a[1:]], axis=1)])
    return np.isfinite(ground.rasterise(grid, tri)[0])


def ponds(grid: ground.Grid, surface: np.ndarray, land: np.ndarray,
          roads: Callable[[np.ndarray], np.ndarray] | None = None) -> tuple[list[Block], list[np.ndarray], float]:
    """The boxes and the ribbons of a level water, and the share of it they hold. `surface`: its height at every post of
    `grid`, NaN where there's none; `land`: the ground's. No ribbon goes over a road that's lower than the water, in a cutting
    behind the shore, say: `roads` tells whether there's one at each of some places."""
    if not np.isfinite(surface).any():
        return [], [], 0.0
    at, top = np.stack(grid.points(), axis=-1), float(np.nanmean(surface))
    dry = ~np.isfinite(surface)
    beside = ndimage.distance_transform_edt(dry, sampling=grid.cell) <= BESIDE_M
    lower = dry & (land < top - np.where(beside, BESIDE_OVER_M, OVER_M))
    wet = np.isfinite(surface) & (land < top)
    out, ribbon, held, whole = [], [], 0.0, int(wet.sum())
    low_road = np.zeros(dry.shape, bool)
    if roads is not None and lower.any():
        low_road[lower] = roads(at[lower])
    names, _ = ndimage.label(wet, np.ones((3, 3)))
    for k, where in enumerate(ndimage.find_objects(names), 1):
        here = names[where] == k
        need = at[where][here]
        if len(need) * grid.cell**2 < LEAST_M2:
            continue
        # One box round it all, where nothing else as low is in it: the smallest there is.
        bad = at[lower]
        middle, reach = need.mean(axis=0), np.ptp(need, axis=0).sum()
        bad = bad[np.abs(bad - middle).max(axis=1) < reach]
        best = None
        for deg in np.arange(0, 90, BY_DEG):
            p, b = _turned(need, deg), _turned(bad, deg)
            lo, hi = p.min(axis=0) - grid.cell, p.max(axis=0) + grid.cell
            if not ((b > lo) & (b < hi)).all(axis=1).any() and (best is None or np.prod(hi - lo) < best[0]):
                best = float(np.prod(hi - lo)), deg, [(*lo, *hi)], 1.0
        if best is None:
            swept, mine = (0.0, 0.0, 0.0, None), names == k
            by = max(1, int(np.ceil(grid.size / SMALL)))  # looked at in squares this many posts across
            rough = ground.Grid(grid.x0, grid.y0, grid.cell * by, len(range(0, grid.size, by)))
            mine, wrongs = mine[::by, ::by], lower[::by, ::by]
            keep_off = ndimage.maximum_filter(low_road, by)[::by, ::by]
            for line in (r for deg in np.arange(0, 180, BY_DEG) for r in _swept(need, deg, grid.cell) if not _folds(r) and grid.inside(outline(r)).all()):
                on = _covered(rough, line)
                if (on & keep_off).any():
                    continue
                share, wrong = ((on & m).sum() / max(mine.sum(), 1) for m in (mine, wrongs))
                swept = max(swept, (share - 3 * wrong, share, wrong, line), key=lambda t: t[0])
            lake = len(need) * grid.cell**2 >= LAKE_M2
            fits = swept[1] >= SWEPT[0] and swept[2] <= SWEPT[1]
            if not fits or lake and swept[1] < LAKE_SWEPT:
                finer = (LAKE_SMALL, LAKE_EACH, LAKE_SHARE, LAKE_LEAST_M2 / grid.cell**2) if lake else (SMALL, MOST_EACH, SHARE)
                tried = [(deg, *_cut(need, bad, deg, *finer)) for deg in np.arange(0, 90, BY_DEG * 2)]
                best = 0.0, *max(tried, key=lambda t: (round(min(t[2], finer[2]), 3 if lake else 2), -len(t[1])))
            if fits and (best is None or best[3] <= swept[1]):
                line = swept[3]
                ribbon.append(np.column_stack([line[:, :2], np.full(len(line), top), line[:, 2]]))
                held += swept[1] * len(need)
                continue
        _, deg, cut, share = best
        held += share * len(need)
        p = _turned(need, deg)
        for u0, v0, u1, v1 in cut:
            x, y = _back(np.array([(u0 + u1) / 2, (v0 + v1) / 2]), deg)
            some = need[((p >= (u0, v0)) & (p <= (u1, v1))).all(axis=1)]
            low = float(grid.height(land, some).min()) if len(some) else top
            out.append(Block(float(x), float(y), top, float(u1 - u0), float(v1 - v0), top - low + DEEPER_M, float(deg)))
    return out, ribbon, held / whole if whole else 0.0


def ribbons(tri: np.ndarray) -> list[np.ndarray]:
    """A river's ribbons, given by the triangles of its surface (level axes): the points of each, going down, as rows of x, y,
    height and width. There's one for each arm where it forks or goes round an island."""
    grid, surface = _raster(tri)
    names, count = ndimage.label(np.isfinite(surface), np.ones((3, 3)))
    out = []
    for k in range(1, count + 1):
        out += _arms(grid, np.where(names == k, surface, np.nan))
    return out


def _arms(grid: ground.Grid, surface: np.ndarray) -> list[np.ndarray]:
    iy, ix = np.nonzero(np.isfinite(surface))
    n, z = len(iy), surface[iy, ix]
    if n * grid.cell**2 < LEAST_M2:
        return []
    # How far every square is along the water from the end that's farthest away.
    at = np.full(surface.shape, -1)
    at[iy, ix] = np.arange(n)
    pad = np.pad(at, 1, constant_values=-1)
    pairs = []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        to = pad[1 + dy:, 1 + dx:][:at.shape[0], :at.shape[1]] if dx >= 0 else pad[1 + dy:, :-2][:at.shape[0], :at.shape[1]]
        both = (at[:to.shape[0], :to.shape[1]] >= 0) & (to >= 0)
        a, b = at[:to.shape[0], :to.shape[1]][both], to[both]
        pairs.append((a, b, np.full(len(a), grid.cell * np.hypot(dy, dx))))
    a, b, d = (np.concatenate(p) for p in zip(*pairs))
    links = coo_matrix((d, (a, b)), shape=(n, n)).tocsr()
    start = int(np.argmax(z))
    for _ in range(2):  # twice: the first goes to one end, the second measures from it
        far = dijkstra(links, directed=False, indices=start)
        start = int(np.argmax(far))
    far = dijkstra(links, directed=False, indices=start)
    if far.max() < LEAST_RIVER_M:
        return []
    along = max(ALONG_M, 0.6 * n * grid.cell**2 / far.max())
    last = max(int(far.max() / along) - 1, 0)
    band = np.minimum((far / along).astype(int), last)
    # One point for each piece of water between two such distances, and which of them touch.
    same = band[a] == band[b]
    count, piece = connected_components(coo_matrix((np.ones(same.sum()), (a[same], b[same])), shape=(n, n)), directed=False)
    size = np.bincount(piece) * grid.cell**2
    middle = [np.bincount(piece, v) * grid.cell**2 / size for v in (grid.x0 + ix * grid.cell, grid.y0 + iy * grid.cell, z)]
    of = np.zeros(count, int)
    of[piece] = band
    points = np.column_stack([*middle, size / np.where(of == last, far.max() - last * along, along)])
    touch = np.column_stack([piece[a[~same]], piece[b[~same]]])
    touch = np.where((of[touch[:, 0]] < of[touch[:, 1]])[:, None], touch, touch[:, ::-1])
    after, before = {i: [] for i in range(count)}, {i: [] for i in range(count)}
    for i, j in np.unique(touch, axis=0).tolist():
        if size[i] >= LEAST_M2 and size[j] >= LEAST_M2:
            after[i].append(j)
            before[j].append(i)
    out = []
    for i in range(count):  # an arm goes from an end or a fork to the next
        if len(before[i]) == len(after[i]) == 1:
            continue
        for j in after[i]:
            arm = [i, j]
            while len(before[arm[-1]]) == len(after[arm[-1]]) == 1:
                arm += after[arm[-1]]
            p = points[arm]
            if not before[i]:  # out to the river's own ends
                p[0, :2] += (p[0, :2] - p[1, :2]) / 2
            if not after[arm[-1]]:
                p[-1, :2] += (p[-1, :2] - p[-2, :2]) / 2
            out.append(p if p[0, 2] >= p[-1, 2] else p[::-1])
    return out


# -- as the game's objects ---------------------------------------------------------------------

# The game's own pictures, by name: any level may use what's in its shared folders, and none of it is shipped.
CORE, SHARED = "/core/art/water", "/assets/materials/tileable/water"
POND, LAKE, RIVER, SEA = "pond", "lake", "river", "sea"
# What each looks like: its colour, how that changes with depth and down to how deep (m), how soon the bed can't be seen, and how
# high its ripples stand, and how much of a mirror it is.
LOOKS = {
    POND: ([92, 84, 58, 255], f"{SHARED}/depthcolor_ramp/depthcolor_ramp_mud1_b.png", 5, 1.2, 0.3, 0.7),
    LAKE: ([36, 64, 74, 255], f"{SHARED}/depthcolor_ramp/depthcolor_ramp_b.png", 10, 0.8, 0.5, 0.5),
    RIVER: ([84, 80, 60, 255], f"{SHARED}/depthcolor_ramp/river_depthcolor_ramp_b.png", 5, 0.9, 0.6, 0.4),
    SEA: ([10, 60, 84, 255], f"{SHARED}/depthcolor_ramp/depthcolor_ramp_b.png", 15, 0.5, 0.8, 0.5),
}
RIPPLES = (((0, 1), -0.015, 7.0), ((0.707, 0.707), 0.015, 13.0), ((0.5, 0.866), 0.01, 47.0))  # which way, how fast, how large (m)
LISTS = "Ripples (texture animation)", "Waves (vertex undulation)", "Foam"  # the game's own names for these fields
CURRENT = 1.5  # how hard a river pushes a car along its points: the least that the game's own rivers have
THROUGH_M = 5.0  # how deep a ribbon goes: under its bed, whatever that is
MOST_NODES = 40
MOST_WIDE_M = 1000.0  # the game makes a ribbon no wider than this
BESIDE_EACH_OTHER = 1.01  # so a wider lake has several side by side, each this much wider than its share
FINEST_M, COARSEST_M = 5.0, 50.0  # the length of a ribbon's pieces, a twentieth of its width between these two
LAKE_M2 = 50_000.0  # a pond is a lake from here


def _look(kind: str) -> dict:
    colour, ramp, deep, fog, ripple, mirror = LOOKS[kind]
    return {
        "baseColor": colour, "underwaterColor": colour, "depthGradientTex": ramp, "depthGradientMax": deep,
        "rippleTex": f"{CORE}/ripple_nm.normal.dds", "foamTex": f"{CORE}/foam_b.color.dds", "cubemap": "cubemap_ocean_reflection",
        "waterFogDensity": fog, "waterFogDensityOffset": 0.05, "wetDepth": 0.3, "wetDarkening": 0.3, "viscosity": 0.001,
        "fullReflect": False, "reflectivity": mirror, "specularPower": 200, "fresnelBias": 0.1, "fresnelPower": 8,
        "overallRippleMagnitude": ripple, "overallWaveMagnitude": 0, "overallFoamOpacity": 0, "foamMaxDepth": 0.5,
        LISTS[0]: [{"rippleDir": list(way), "rippleMagnitude": 0.5, "rippleSpeed": speed,
                                         "rippleTexScale": [size, size]} for way, speed, size in RIPPLES],
        LISTS[1]: [{"waveDir": list(way), "waveMagnitude": 0, "waveSpeed": 1} for way, *_ in RIPPLES],
        LISTS[2]: [{}, {}],
    }


def still(surface: np.ndarray, cell: float) -> str:
    """Whether a level water is a pond or a lake, by its size."""
    return LAKE if np.isfinite(surface).sum() * cell**2 >= LAKE_M2 else POND


def block(name: str, b: Block, kind: str = POND) -> dict:
    side = max(b.wide, b.long)
    return {"class": "WaterBlock", "name": name, "position": formats.rounded([b.x, b.y, b.top]),
            "rotationMatrix": formats.turned(b.turn), "scale": formats.rounded([b.wide, b.long, b.deep]),
            # Its surface is level and has no waves, so its squares can be large.
            "gridElementSize": round(float(min(max(1.0, side / 40), min(b.wide, b.long) / 2)), 2), **_look(kind)}


def _side_by_side(line: np.ndarray) -> list[np.ndarray]:
    """A ribbon as several beside each other, none wider than the game makes one: each holds what the whole has between two lines
    that follow its middle."""
    many = int(np.ceil(line[:, 3].max() * BESIDE_EACH_OTHER / MOST_WIDE_M))
    if many == 1:
        return [line]
    left, right = outline(line)
    across = (left - right) / np.maximum(line[:, 3:], 1e-9)
    out, half = [], line[:, 3] / 2
    for a, b in (half.max() * np.array([k, k + 2]) / many for k in range(-many, many, 2)):
        lo, hi = np.maximum(a, -half), np.minimum(b, half)
        there, _ = ndimage.label(hi - lo > 1.0)
        for (some,) in ndimage.find_objects(there):
            some = slice(max(some.start - 1, 0), some.stop + 1)  # down to nothing
            middle, wide = ((lo + hi) / 2)[some, None], np.maximum(hi - lo, 0.5)[some] * BESIDE_EACH_OTHER
            out.append(np.column_stack([line[some, :2] + across[some] * middle, line[some, 2], wide]))
    return out


def river(name: str, line: np.ndarray, kind: str) -> list[dict]:
    """The objects of one ribbon (rows of x, y, height and width, from its upper end): several, end to end, where it has many points,
    and side by side where it's wider than the game makes one."""
    flows = {"flowMagnitudePhysics": CURRENT, "reflectNormalUp": True} if kind == RIVER else {"reflectNormalUp": True}
    out = []
    for part in _side_by_side(line):
        ends = np.linspace(0, len(part) - 1, -(-(len(part) - 1) // (MOST_NODES - 1)) + 1).round().astype(int)
        piece = round(float(np.clip(part[:, 3].max() / 20, FINEST_M, COARSEST_M)), 1)
        for a, b in zip(ends[:-1], ends[1:]):
            some = part[a:b + 1]
            out.append({"class": "River", "name": f"{name}_{len(out)}", "position": formats.rounded(some[0, :3]),
                        "nodes": [[*formats.rounded(p), THROUGH_M, 0, 0, 1] for p in some],
                        "segmentLength": piece, "subdivideLength": piece, **flows, **_look(kind)})
    return out


def sea(name: str, top: float) -> dict:
    return {"class": "WaterPlane", "name": name, "position": [0, 0, round(top, 3)], "gridSize": 101, "gridElementSize": 20, **_look(SEA)}


def widened(line: np.ndarray) -> np.ndarray:
    """A river's ribbon with its edges in the banks."""
    line = line.copy()
    line[:, 3] = line[:, 3] * BESIDE[0] + BESIDE[1]
    return line


def problems(objects: list[dict]) -> list[str]:
    """What the game couldn't make of a level's water, and pictures it would have to bring itself."""
    found = []
    for o in (o for o in objects if o["class"] in ("WaterBlock", "River", "WaterPlane")):
        by = f"{o['class']} {o['name']}"
        found += [f"{by} has no list of {k}" for k in LISTS if not isinstance(o.get(k), list)]
        found += [f"{by} uses {v}, which isn't in the game's shared folders" for k, v in o.items()
                  if k.endswith("Tex") and isinstance(v, str) and not v.startswith(("/core/", "/assets/"))]
        if o["class"] == "WaterBlock" and (min(o["scale"]) <= 0 or o["gridElementSize"] >= min(o["scale"][:2])):
            found.append(f"{by} has no size, or squares as large as itself")
        if o["class"] == "River" and (len(o["nodes"]) < 2 or any(
                len(n) != 8 or min(n[3:5]) < 0.25 or n[3] > MOST_WIDE_M for n in o["nodes"])):
            found.append(f"{by} has too few points, or one that isn't a place, a width, a depth and a way up")
    return found
