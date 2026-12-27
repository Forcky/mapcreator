"""Wear on the route's own sealed road: darker wheel tracks, patches, sealed cracks and skid marks before the bends. Drawn
only: the road's surface, its grip and the AI line are as they were.

**Made up**, all of it but how much where OpenStreetMap says: no open record of each patch and crack is used, so
ATTRIBUTION.txt says so (`ATTRIBUTION_NOTE`). Every number here is our estimate unless a source is named.

**How much** (`amounts`) goes by the kind of road (`KINDS`): a motorway is kept up well, a country road is patched more,
and a town street has the most, with trenches dug across and along it for pipes and cables. OSM's `smoothness`, where a
stretch has it, scales that (`SMOOTHNESS`), by what its wiki says of paved roads: "excellent" is as new; "good" has
cracks under 1.5 cm and wider ones filled with tar; "intermediate" has patches and repairs; "bad" badly needs maintenance.
And it comes and goes along the road (`_tired`), as one length of road is older than the next.

**What, and where:**

- **Wheel tracks** down each lane: a soft pair TRACK_M either side of its middle, and a fainter line of drips between
  them, darker where cars brake for a bend. How dark varies slowly along the lane.
- **Patches**, square-cut and mostly darker than the road, some paler, along a wheel track or an edge or a whole lane
  wide; small round ones where a hole was filled; and on town streets trenches. None covers a painted centre line, and
  none overlaps another.
- **Sealed cracks**: black lines wandering across a lane or along it. Austroads' ATS 3472 (6.7) has the band of sealant 35
  to 50 mm wide; ours are about 55 mm, or they'd be lost from a driver's seat.
- **Skid marks** in the lane of the cars that brake, over the last metres before a bend that needs a good deal less speed
  than the road before it (`braking`). Traffic keeps left.

**Where none goes** (`clear`): on loose road, in a tunnel, on a timber bridge, on a speed hump, a level crossing or a
roundabout; on any other bridge only wheel tracks. Race tracks have their rubber instead (`core.race.rubber`).

**How it's drawn.** One see-through material and one texture (`core.wear_pictures`) for all of it. Every piece follows the
road's own faces LIFT_M over them, under the painted lines: it's cut where the road bends across, and at the road's rows
where leaving one out would put it FLAT_M off. A piece darkens the road rather than hiding it, so its grain shows through.
Wheel tracks lie lowest, then patches, cracks and skid marks, STEP_M apart; and `Material.depth_write` is off, so they
can't flicker where they cross.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d

from mapcreator.core import lane_marks
from mapcreator.core.scene import LocalFrame, Material, Mesh
from mapcreator.core.wear_pictures import (BORDER_M, BORDER_PX, CRACK_M, CRACK_REPEAT_M, CRACKS, HOLES, PATCHES, SIZE_PX,
                                           SKID_W_M, SKIDS, STRIP, STRIP_ENDS, STRIP_M, TRACK_M)

FORMAT_VERSION = 1
MATERIAL = TEXTURE = "road_wear"
MESH_PREFIX = "WEAR_"
ATTRIBUTION_NOTE = ("The wheel tracks, patches, sealed cracks and skid marks on the road are made up, in the way roads of "
                    "its kind wear. They don't show the real road's condition.")
PROPERTIES = {"ksAmbient": 0.35, "ksDiffuse": 0.42, "ksSpecular": 0.06, "ksSpecularEXP": 28.0}  # the road's own

LIFT_M, STEP_M = 0.010, 0.001  # the rubber's is 0.010, the lane paint's 0.015
FLAT_M = 0.002  # how far a piece may stray from the road's faces between its own rows
ASIDE_M = 0.03  # and from its line across the road
KEEP_ROWS = 40
CHUNK_M = 200.0  # a mesh for each of these, as the road's own (`mesh.CHUNK_M`)
LOD_M = 600.0

# For each kind of road, how many a kilometre of: patches, whole-lane patches, filled holes, trenches across, trenches
# along, cracks across, cracks along; then how dark its wheel tracks are, of 1.
KINDS = {"motorway": (2.0, 1.0, 0.0, 0.0, 0.0, 2.0, 2.5, 0.50),
         "main": (5.0, 1.2, 2.0, 0.0, 0.0, 3.0, 4.0, 0.50),
         "country": (9.0, 0.8, 4.0, 0.0, 0.0, 3.0, 4.0, 0.42),
         "town": (6.0, 1.0, 2.0, 3.0, 2.0, 9.0, 8.0, 0.45),
         "street": (8.0, 0.4, 3.0, 5.0, 2.5, 11.0, 8.0, 0.25)}
# These columns, in this order; and the order they're laid in, the largest first, as none may overlap another.
WHAT = ("patches", "lane_patches", "holes", "trenches_across", "trenches_along", "cracks_across", "cracks_along")
LAID = ("lane_patches", "trenches_along", "trenches_across", "patches", "holes", "cracks_along", "cracks_across")
# OSM's `smoothness`: what it multiplies the patches, the cracks and the wheel tracks by.
SMOOTHNESS = {"excellent": (0.0, 0.0, 0.4), "good": (0.3, 1.0, 0.9), "intermediate": (1.8, 1.8, 1.1),
              "bad": (2.5, 2.5, 1.2), "very_bad": (2.5, 2.5, 1.2), "horrible": (2.5, 2.5, 1.2)}
TIRED_M = (150.0, 900.0)  # the lengths over which the road is older and newer
TIRED_MOST = 2.5
MOST = 3.0  # and at most this many times KINDS' numbers, whatever both say
EDGE_CLEAR_M, EDGE_CLEAR = 0.35, 0.04  # a patch short of the road's edge and the line on it, or this share of its width
LINE_CLEAR_M = 0.15  # and of a painted line between two lanes
APART_M = 0.4
LANE_MOST_M = 3.4  # on a wider road traffic keeps to this much beside the middle

SPEEDS_KMH = {"motorway": 110.0, "main": 100.0, "country": 90.0, "town": 60.0, "street": 50.0}  # with no limit known
CORNER_MS2, BRAKE_MS2, PULL_MS2 = 4.5, 3.5, 1.5  # a quick driver's cornering, braking and pulling away
SKID_DROP_KMH = 20.0  # a bend that needs this much less speed than the road before it may have skid marks
SKID_CHANCE = 0.6
SKID_M = (6.0, 22.0)
FADE_M = 8.0  # over which the wheel tracks fade out where the wear stops
# How often each picture of a patch is used.
PATCH_SHARES = (0.2, 0.17, 0.12, 0.13, 0.12, 0.09, 0.07, 0.10)


def material() -> Material:
    return Material(MATERIAL, TEXTURE, kind="alpha_blend", properties=dict(PROPERTIES), depth_write=False)


# -- how much, by station ---------------------------------------------------------------------------------------------

def kind(tags: dict, kerbed: bool) -> str:
    """Which of KINDS a road is. Where it has kerbs it's in a town."""
    base = str(tags.get("highway") or "").removesuffix("_link")
    if base in ("motorway", "trunk"):
        return "motorway"
    if base in ("primary", "secondary"):
        return "town" if kerbed else "main"
    if not kerbed:
        return "country"
    return "town" if base == "tertiary" else "street"


def _tired(n: int, step: float, rng: np.random.Generator) -> np.ndarray:
    """How old the road is along it, from 0 to TIRED_MOST and about 1 on the whole. It joins up round a lap."""
    f = np.fft.rfftfreq(n, step)
    with np.errstate(divide="ignore"):
        wave = np.where(f > 0, 1 / np.maximum(f, 1e-12), np.inf)
    keep = (wave >= TIRED_M[0]) & (wave <= max(TIRED_M[1], n * step))
    if not keep.any():
        return np.ones(n)
    line = np.fft.irfft(np.fft.rfft(rng.normal(size=n)) * keep, n)
    return np.clip(1 + 0.75 * line / max(line.std(), 1e-9), 0.0, TIRED_MOST)


def amounts(runs: Sequence[dict], run: np.ndarray, kerbed: np.ndarray, tired: np.ndarray
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per station: how many a kilometre of each of WHAT (n, 7), how dark the wheel tracks are, and the index in KINDS."""
    run, names, table = np.asarray(run, int), list(KINDS), np.array(list(KINDS.values()))
    which = np.array([[names.index(kind(r["tags"], k)) for k in (False, True)] for r in runs])[run, np.asarray(kerbed, int)]
    patches, cracks, tracks = np.array([SMOOTHNESS.get(r["tags"].get("smoothness"), (1.0, 1.0, 1.0)) for r in runs])[run].T
    times = np.minimum(np.column_stack([patches] * 5 + [cracks] * 2) * tired[:, None], MOST)
    return table[which][:, :7] * times, table[which][:, 7] * tracks, which


def braking(s: np.ndarray, curvature: np.ndarray, top_ms: np.ndarray) -> list[tuple[float, float, float]]:
    """The stretches where a car driven quickly along the stations' way brakes for a bend: (from, to, m/s lost)."""
    step = float(s[1] - s[0])
    k = np.abs(gaussian_filter1d(np.asarray(curvature, float), 5.0 / step))
    bend = np.minimum(top_ms, np.sqrt(CORNER_MS2 / np.maximum(k, 1e-5)))
    v = (bend ** 2).tolist()
    for i in range(1, len(v)):
        v[i] = min(v[i], v[i - 1] + 2 * PULL_MS2 * step)
    free = list(v)
    for i in range(len(v) - 2, -1, -1):
        v[i] = min(v[i], v[i + 1] + 2 * BRAKE_MS2 * step)
    slows = np.sqrt(np.array(v))
    on = np.diff(slows) < -0.5 * BRAKE_MS2 * step / np.maximum(slows[:-1], 1.0)
    on &= np.asarray(free)[:-1] >= np.asarray(v)[:-1]
    return [(float(s[a]), float(s[b]), float(slows[a] - slows[b])) for a, b in _runs(on)]


def _runs(on: np.ndarray) -> list[tuple[int, int]]:
    """(first, last + 1) of each run of True."""
    d = np.diff(np.concatenate([[0], np.asarray(on, np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


# -- the lanes ----------------------------------------------------------------------------------------------------------

@dataclass
class Lane:
    """One lane over the rows `a` to `b` of the road: its middle (metres left of the centreline) and width at every row of
    the road, and whether its traffic runs with the stations (1), against them (-1) or both ways (0)."""
    a: int
    b: int
    middle: np.ndarray
    width: np.ndarray
    way: int
    lined: bool  # whether a line is painted between it and the next


def lanes(s: np.ndarray, left: np.ndarray, right: np.ndarray, on: np.ndarray, *, single: np.ndarray, oneway: np.ndarray,
          bare: np.ndarray, painted: Sequence[dict] = (), zones: Sequence[dict] = ()) -> list[Lane]:
    """The lanes along the stations `on`: those painted one by one (`lane_marks.plan`'s stretches), one down the middle
    where the road looks like one lane (`single`), and otherwise one either side of the middle."""
    out: list[Lane] = []
    rest = np.array(on, bool)
    for st in painted:
        for a, b in _runs((s >= st["from_m"] - 0.02) & (s <= st["to_m"] + 0.02) & rest):
            if b - a < 2:
                continue
            width, middle = lane_marks.block(st, zones, left, right, slice(a, b))
            n = len(st["lanes"])
            out += [Lane(a, b, middle + (n / 2 - k - 0.5) * width, width, way, True)
                    for k, (way, _) in enumerate(st["lanes"])]
            rest[a + 1:b - 1] = False
    wide_l, wide_r, both = (np.minimum(x, LANE_MOST_M) for x in (left, right, left + right))
    key = np.where(rest, 1 + np.asarray(single, int) + 2 * np.asarray(oneway, int) + 4 * np.asarray(bare, int), 0)
    cuts = np.flatnonzero(np.diff(key)) + 1
    for a, b in zip([0, *cuts.tolist()], [*cuts.tolist(), len(key)]):
        if not key[a]:
            continue
        b = b + 1 if b < len(key) and rest[b] else b  # up to the next stretch's first row
        if b - a < 2:
            continue
        if single[a]:
            out.append(Lane(a, b, (left - right) / 2, both, 1 if oneway[a] else 0, False))
        else:
            out += [Lane(a, b, wide_l / 2, wide_l, 1, not bare[a]),
                    Lane(a, b, -wide_r / 2, wide_r, 1 if oneway[a] else -1, not bare[a])]
    return out


# -- laying it ----------------------------------------------------------------------------------------------------------

def _kept(path: np.ndarray, tolerance: Sequence[float], roll: np.ndarray) -> np.ndarray:
    """The rows of `path` (rows, values) to keep so that straight lines between them stay within `tolerance` of every
    value at every row, at most KEEP_ROWS apart (Douglas and Peucker's way). Nor may any of `roll` (rows, how much each
    part of the piece rises across) change more between two than two flat triangles can follow to FLAT_M."""
    q = path / np.asarray(tolerance)
    keep = np.zeros(len(q), bool)
    keep[::KEEP_ROWS] = keep[-1] = True
    ends = np.flatnonzero(keep)
    stack = list(zip(ends[:-1].tolist(), ends[1:].tolist()))
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        t = (np.arange(a + 1, b) - a)[:, None] / (b - a)
        off = np.abs(q[a + 1:b] - q[a] - t * (q[b] - q[a])).max(axis=1)
        i = a + 1 + int(off.argmax())
        if off[i - a - 1] <= 1:
            if np.abs(roll[b] - roll[a]).max() <= 4 * FLAT_M:
                continue
            i = (a + b) // 2
        keep[i] = True
        stack += [(a, i), (i, b)]
    return np.flatnonzero(keep)


class _Sheet:
    """Pieces as they're laid, by the chunk of road each is on."""

    def __init__(self, surf: lane_marks._Surface):
        self.surf = surf
        self.held: dict[int, list] = {}
        # The road's columns between its edges, and how far the road bends at each: its crown, on most roads.
        off, h, k = surf.off, surf.p[:, :, 2], np.arange(1, surf.off.shape[1] - 1)
        share = (off[:, k] - off[:, k - 1]) / np.maximum(off[:, k + 1] - off[:, k - 1], 1e-9)
        self.columns, self.bend = k, np.abs(h[:, k] - h[:, k - 1] - share * (h[:, k + 1] - h[:, k - 1]))

    def column(self, k: int, ts: np.ndarray) -> np.ndarray:
        return np.interp(ts, self.surf.s, self.surf.off[:, k])

    def bent(self, ts: np.ndarray) -> list[int]:
        """The road's columns that a piece over the stations `ts` can't lie flat across."""
        s = self.surf.s
        a, b = np.searchsorted(s, ts[0], "right") - 1, np.searchsorted(s, ts[-1]) + 1
        return [int(k) for k, bend in zip(self.columns, self.bend[max(a, 0):b].max(axis=0)) if bend > FLAT_M / 2]

    def shape(self, ts: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, list[float], np.ndarray]:
        """What a piece between the offsets `lo` and `hi` has to follow at each of `ts`, how closely, and how much it rises
        across between the road's bends (`_kept`)."""
        sides = [self.surf.at(ts, lo), self.surf.at(ts, hi)]
        bends = [self.surf.at(ts, np.clip(self.column(k, ts), lo, hi))[:, 2] for k in self.bent(ts)]
        return (np.column_stack([*sides, *bends]), [ASIDE_M, ASIDE_M, FLAT_M] * 2 + [FLAT_M] * len(bends),
                np.diff(np.column_stack([sides[0][:, 2], *bends, sides[1][:, 2]]), axis=1))

    def rows(self, a: float, b: float, lo: Callable, hi: Callable, extra: Sequence[float] = ()) -> np.ndarray:
        """The stations to lay a piece from `a` to `b` at, between two lines along the road: its ends, `extra`, and the
        road's own rows between them that it can't do without."""
        s = self.surf.s
        ts = np.unique(np.concatenate([[a, b], s[(s > a + 0.05) & (s < b - 0.05)]]))
        ts = ts[_kept(*self.shape(ts, lo(ts), hi(ts)))]
        return np.unique(np.concatenate([ts, np.asarray(extra, float)])) if len(extra) else ts

    def lay(self, ts: np.ndarray, off: np.ndarray, u: np.ndarray, v: np.ndarray, order: int) -> None:
        """A grid of points at stations `ts` (n) and offsets `off` (n, m), from left to right, with its texture coordinates
        `u` and `v` (each (n, m)), cut along the road's columns where the road bends. Pieces with a higher `order` go over
        the rest."""
        rows = np.arange(len(ts))
        for k in self.bent(ts):
            at = np.clip(self.column(k, ts), off[:, -1], off[:, 0])
            if (off[:, 0] - at).max() < 0.01 or (at - off[:, -1]).max() < 0.01:
                continue
            m = off.shape[1]
            j = np.clip((off > at[:, None]).sum(axis=1), 1, m - 1)
            wide = off[rows, j - 1] - off[rows, j]
            f = np.where(wide > 1e-9, (off[rows, j - 1] - at) / np.maximum(wide, 1e-9), 0.0)
            off, u, v = (np.insert(x.ravel(), rows * m + j, x[rows, j - 1] * (1 - f) + x[rows, j] * f).reshape(-1, m + 1)
                         for x in (off, u, v))
        n, m = off.shape
        self.add(self.surf.at(np.repeat(ts, m), off.ravel()), u, v, order, (ts[0] + ts[-1]) / 2)

    def add(self, p: np.ndarray, u: np.ndarray, v: np.ndarray, order: int, at: float) -> None:
        """The points `p` of a grid as wide as `u`, as a piece round station `at`."""
        n, m = u.shape
        first = (np.arange(n - 1)[:, None] * m + np.arange(m - 1)).ravel()
        tri = np.concatenate([np.column_stack([first, first + 1, first + m + 1]),
                              np.column_stack([first, first + m + 1, first + m])])
        self.held.setdefault(int(at // CHUNK_M), []).append((order, p, np.column_stack([u.ravel(), v.ravel()]), tri))

    def meshes(self, frame: LocalFrame) -> list[Mesh]:
        from mapcreator.core.mesh import _mesh, compact

        out = []
        for chunk, pieces in sorted(self.held.items()):
            pieces.sort(key=lambda x: x[0])  # the game draws a mesh's triangles in order
            start = np.cumsum([0, *(len(p) for _, p, _, _ in pieces)])
            p = np.vstack([p for _, p, _, _ in pieces])
            uv = np.vstack([uv for _, _, uv, _ in pieces])
            tri = np.vstack([t + k for (*_, t), k in zip(pieces, start)])
            lift = np.repeat([LIFT_M + STEP_M * k for k, *_ in pieces], np.diff(start))
            pos = frame.to_ac(p[:, 0], p[:, 1], p[:, 2] + lift)
            q = pos[tri]
            flat = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
            tri = tri[np.abs(flat[:, 1]) > 1e-6]  # columns that meet have nothing between them
            if not len(tri):
                continue
            pos, uv, tri = compact(pos, uv, tri)
            m = _mesh(f"{MESH_PREFIX}{chunk:03d}", MATERIAL, pos, tri, uv)
            m.cast_shadows, m.lod_out_m = False, LOD_M
            out.append(m)
        return out


def _uv(box, u, v) -> tuple[np.ndarray, np.ndarray]:
    """Places in a picture (0 to 1 across and down it) as the texture's own, half a pixel inside its edges."""
    x0, y0, w, h = box
    return np.broadcast_arrays((x0 + 0.5 + np.asarray(u, float) * (w - 1)) / SIZE_PX,
                               (y0 + 0.5 + np.asarray(v, float) * (h - 1)) / SIZE_PX)


@dataclass
class Built:
    meshes: list[Mesh] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


Line = Callable[[np.ndarray], np.ndarray]  # metres left of the centreline, by station


class _Layer:
    """Lays each kind of wear on the road's `lanes`, wherever it's `allowed` (by row)."""

    def __init__(self, surf: lane_marks._Surface, road: list[Lane], allowed: np.ndarray, rng: np.random.Generator):
        self.sheet, self.s, self.road, self.allowed, self.rng = _Sheet(surf), surf.s, road, allowed, rng
        self.left, self.right = surf.off[:, -1], -surf.off[:, 0]
        self.taken: list[tuple] = []  # (from, to, lowest offset, highest) of all that's laid but the wheel tracks
        self.stats: dict[str, float] = {}

    # Where a piece may lie.

    def spots(self, much: np.ndarray) -> list[tuple[Lane, float]]:
        """A lane and a station for each piece, where there are `much` on each row on the whole."""
        many = np.cumsum(much)
        at = np.sort(self.rng.uniform(0, many[-1], self.rng.poisson(many[-1])))
        out = []
        for row in np.minimum(np.searchsorted(many, at), len(many) - 1).tolist():
            here = [lane for lane in self.road if lane.a <= row < lane.b]
            if here:
                out.append((here[int(self.rng.integers(len(here)))], float(self.s[row])))
        return out

    def fits(self, a: float, b: float, lane: Lane | None = None) -> bool:
        """Whether wear is allowed from `a` to `b`, all of it along `lane`."""
        s = self.s
        if a < s[0] + 1 or b > s[-1] - 1 or lane is not None and (a < s[lane.a] or b > s[lane.b - 1]):
            return False
        return bool(self.allowed[np.searchsorted(s, a, "right") - 1:np.searchsorted(s, b) + 1].all())

    def free(self, a: float, b: float, lo: Line, hi: Line) -> bool:
        """Whether nothing is laid within APART_M of the place between two lines along the road. It's taken from now on, if
        so."""
        ends = np.array([a, b])
        p, q = float(lo(ends).min()), float(hi(ends).max())
        if any(a < y + APART_M and b > x - APART_M and p < w + APART_M and q > v - APART_M for x, y, v, w in self.taken):
            return False
        self.taken.append((a, b, p, q))
        return True

    def line(self, off: np.ndarray, shift: float = 0.0) -> Line:
        """The line through `off`, an offset for each row, moved `shift` metres left."""
        return lambda t: np.interp(t, self.s, off) + shift

    def beside(self, lane: Lane, shift: float, wide: float) -> tuple[Line, Line]:
        """The two sides of a piece `wide` metres wide, `shift` metres left of a lane's middle."""
        return self.line(lane.middle, shift - wide / 2), self.line(lane.middle, shift + wide / 2)

    def across(self, lane: Lane | None) -> tuple[Line, Line]:
        """The two sides of a piece right across a lane, or across the road: short of the lines painted beside it."""
        edge = np.maximum(EDGE_CLEAR_M, EDGE_CLEAR * (self.left + self.right))
        lo, hi = edge - self.right, self.left - edge
        if lane is not None:
            clear = LINE_CLEAR_M if lane.lined else 0.05
            lo = np.maximum(lo, lane.middle - lane.width / 2 + clear)
            hi = np.minimum(hi, lane.middle + lane.width / 2 - clear)
        return self.line(lo), self.line(hi)

    # One piece of each of WHAT, on a lane at a station. Each returns whether it was laid.

    def lane_patches(self, lane: Lane, at: float) -> bool:
        """A whole lane, resurfaced for a length."""
        return self.patch(lane, at, self.rng.uniform(8, 35), *self.across(lane))

    def trenches_along(self, lane: Lane, at: float) -> bool:
        shift = self.rng.uniform(-0.28, 0.28) * lane.width[lane.a]
        return self.patch(lane, at, self.rng.uniform(9, 40), *self.beside(lane, shift, self.rng.uniform(0.5, 0.8)))

    def trenches_across(self, lane: Lane, at: float) -> bool:
        """Across the lane; and mostly the whole road, where there's no line down it to repaint."""
        whole = not lane.lined and self.rng.uniform() < 0.6
        return self.patch(lane, at, self.rng.uniform(0.5, 0.9), *self.across(None if whole else lane))

    def patches(self, lane: Lane, at: float) -> bool:
        """On a wheel track, or at the lane's outer edge, where a road's edge breaks up."""
        rng = self.rng
        wide, long = rng.uniform(0.6, 1.5), rng.uniform(0.8, 2.2) * rng.choice((1, 1, 2))
        lo, hi = (float(line(np.array([at]))[0]) - float(np.interp(at, self.s, lane.middle)) for line in self.across(lane))
        shift = rng.choice((-1, 1)) * TRACK_M + rng.uniform(-0.2, 0.2)
        if rng.uniform() < 0.3 and lane.way:
            shift = hi if lane.middle[lane.a] >= 0 else lo
        if hi - lo < wide:
            return False
        return self.patch(lane, at, long, *self.beside(lane, float(np.clip(shift, lo + wide / 2, hi - wide / 2)), wide))

    def patch(self, lane: Lane, at: float, long: float, lo: Line, hi: Line) -> bool:
        """A square-cut patch `long` metres long between two lines along the road, its edge BORDER_M wide all round."""
        a, b = at - long / 2, at + long / 2
        if not self.fits(a, b, lane) or not self.free(a, b, lo, hi):
            return False
        edge, share = min(BORDER_M, long / 2.2), BORDER_PX / PATCHES[0][2]
        ts = self.sheet.rows(a, b, lo, hi, extra=(a + edge, b - edge))
        v = np.interp(ts, [a, a + edge, b - edge, b], [0, share, 1 - share, 1])
        x0, x1 = lo(ts), hi(ts)
        rim = np.minimum(BORDER_M, (x1 - x0) / 2.2)
        off = np.column_stack([x1, x1 - rim, x0 + rim, x0])
        look = PATCHES[int(self.rng.choice(len(PATCHES), p=PATCH_SHARES))]
        self.sheet.lay(ts, off, *_uv(look, [0, share, 1 - share, 1], v[:, None]), 1)
        return True

    def holes(self, lane: Lane, at: float) -> bool:
        """Filled holes on the wheel tracks, now and then a few together."""
        rng, laid = self.rng, False
        for _ in range(int(rng.choice((1, 1, 2, 3)))):
            x, wide = at + rng.uniform(-4, 4), rng.uniform(0.35, 0.8)
            long = wide * rng.uniform(1.0, 1.5)
            a, b = x - long / 2, x + long / 2
            lo, hi = self.beside(lane, rng.choice((-1, 1)) * TRACK_M + rng.uniform(-0.3, 0.3), wide)
            if not self.fits(a, b, lane) or not self.free(a, b, lo, hi):
                continue
            ts = self.sheet.rows(a, b, lo, hi)
            u, v = np.array([0.0, 1.0])[::rng.choice((-1, 1))], ((ts - a) / long)[::rng.choice((-1, 1))]
            look = HOLES[int(rng.integers(len(HOLES)))]
            self.sheet.lay(ts, np.column_stack([hi(ts), lo(ts)]), *_uv(look, u, v[:, None]), 1)
            laid = True
        return laid

    def cracks_along(self, lane: Lane, at: float) -> bool:
        """Beside a wheel track."""
        half = self.rng.uniform(2, 11)
        a, b = at - half, at + half
        lo, hi = self.beside(lane, self.rng.choice((-1, 1)) * self.rng.uniform(0.75, 1.15), CRACK_M)
        if not self.fits(a, b, lane) or not self.free(a, b, lo, hi):
            return False
        ts = self.sheet.rows(a, b, lo, hi)
        self.sheet.lay(ts, np.column_stack([hi(ts), lo(ts)]), *self.crack(np.array([0.0, 1.0]), (ts - a)[:, None]), 2)
        return True

    def cracks_across(self, lane: Lane, at: float) -> bool:
        """Across the lane, or the whole road; one end a little further along than the other."""
        slant = self.rng.uniform(0.0, 0.8)
        ts = np.array([at - CRACK_M / 2, at + CRACK_M / 2])
        a, b = ts[0], ts[1] + slant
        lo, hi = self.across(None if self.rng.uniform() < 0.45 else lane)
        if not self.fits(a, b) or not self.free(a, b, lo, hi):
            return False
        lo, hi = float(lo(ts).max()), float(hi(ts).min())
        bends = [float(self.sheet.column(k, ts).mean()) for k in self.sheet.bent(np.array([a, b]))]
        off = np.sort([lo, hi, *(x for x in bends if lo + 0.05 < x < hi - 0.05)])[::-1]
        lean = slant * (hi - off) / (hi - lo)
        p = np.concatenate([self.sheet.surf.at(t + lean, off) for t in ts])
        self.sheet.add(p, *self.crack(np.array([[0.0], [1.0]]), np.tile(hi - off, (2, 1))), 2, at)
        return True

    def crack(self, across: np.ndarray, along: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The texture's places for a crack: 0 to 1 across it, and metres along it. The crack's picture repeats down the
        whole texture, so it may start anywhere on it."""
        rng = self.rng
        u, _ = _uv(CRACKS[int(rng.integers(len(CRACKS)))], across if rng.uniform() < 0.5 else 1 - across, 0.0)
        v = rng.uniform() + rng.choice((-1, 1)) * along / (CRACK_REPEAT_M * rng.uniform(0.75, 1.3))
        return np.broadcast_arrays(u, v)

    def skid_marks(self, lane: Lane, a: float, b: float) -> bool:
        """Where a car braked hard for the bend at the end of a stretch of braking (`braking`), a to b."""
        rng = self.rng
        long = min(rng.uniform(*SKID_M), 0.8 * (b - a))
        short = rng.uniform(0, 0.6) * (b - a - long)  # of where the braking ends
        a, b = (b - short - long, b - short) if lane.way > 0 else (a + short, a + short + long)
        if long < 0.7 * SKID_M[0] or not self.fits(a, b, lane):
            return False
        start, drift = rng.uniform(-0.3, 0.3), rng.uniform(-0.25, 0.25)

        def side(x: float) -> Line:
            return lambda t: np.interp(t, self.s, lane.middle) + start + drift * ((t - a) / long) ** 2 + x * SKID_W_M / 2

        ts, u = self.sheet.rows(a, b, side(-1), side(1)), np.array([0.0, 1.0])[::rng.choice((-1, 1))]
        v = (ts - a) / long if lane.way > 0 else (b - ts) / long
        self.sheet.lay(ts, np.column_stack([side(1)(ts), side(-1)(ts)]),
                       *_uv(SKIDS[int(rng.integers(len(SKIDS)))], u, v[:, None]), 3)
        return True

    def wheel_tracks(self, lane: Lane, dark: np.ndarray) -> float:
        """A lane's wheel tracks, `dark` (0 to 1) at every row of the road. Returns their length."""
        s, total = self.s, 0.0
        half = (np.minimum(STRIP_M, np.minimum(lane.width, LANE_MOST_M) - 0.1)) / 2
        for a, b in _runs(dark > 0):
            a, b = max(a - 1, 0), min(b + 1, len(s)) - 1
            cuts = np.unique([a, *(np.flatnonzero(np.diff(s[a:b] // CHUNK_M)) + 1 + a), b])
            for i, j in zip(cuts, cuts[1:]):
                own = np.arange(i, j + 1)
                lo, hi = lane.middle[own] - half[own], lane.middle[own] + half[own]
                shape, tolerance, roll = self.sheet.shape(s[own], lo, hi)
                k = _kept(np.column_stack([shape, dark[own]]), [*tolerance, 0.04], roll)
                v = STRIP_ENDS + (1 - 2 * STRIP_ENDS) * dark[own][k]
                self.sheet.lay(s[own][k], np.column_stack([hi, lo])[k], *_uv(STRIP, [0.0, 1.0], v[:, None]), 0)
                total += float(s[j] - s[i])
        return total


def build(rb, s, frame: LocalFrame, *, runs: Sequence[dict], run: np.ndarray, sealed: np.ndarray, single: np.ndarray,
          bare: np.ndarray, kerbed: np.ndarray, oneway: np.ndarray, curvature: np.ndarray, clear: np.ndarray,
          tracks_only: np.ndarray, limits: np.ndarray | None = None, limits_back: np.ndarray | None = None,
          painted: Sequence[dict] = (), zones: Sequence[dict] = (), seed: int = 0) -> Built:
    """The wear on the ribbon `rb`, whose rows are at stations `s`. By station: `run` is its index in `runs` (their OSM
    tags); `sealed`, `single` (drawn as one lane), `bare` (no painted lines), `kerbed` and `oneway` say what the road is;
    `clear` is where none goes and `tracks_only` where only wheel tracks do; `limits` and `limits_back` are the speed limits
    in km/h along the stations and against them (NaN for none known). `painted` and `zones` are the lanes painted one by
    one (`lane_marks.plan`'s stretches) and the parking zones. The same `seed` lays the same wear."""
    s = np.asarray(s, float)
    n, rows = len(s), np.arange(len(s))
    on = np.asarray(sealed, bool) & ~np.asarray(clear, bool)
    if n < 20 or not on.any():
        return Built()
    step, surf, rng = float(s[1] - s[0]), lane_marks._Surface(rb, s), np.random.default_rng([seed, 0x3EA7])
    much, dark, which = amounts(runs, run, kerbed, _tired(n, step, rng))
    road = lanes(s, surf.off[:, -1], -surf.off[:, 0], on, single=single, oneway=oneway, bare=bare, painted=painted,
                 zones=zones)
    layer = _Layer(surf, road, on & ~np.asarray(tracks_only, bool), rng)

    usual = np.array([SPEEDS_KMH[k] for k in KINDS])[which]
    slowing = {}  # where cars brake for a bend, each way
    for way, given in ((1, limits), (-1, limits_back)):
        top = usual if given is None else np.where(np.isfinite(given), given, usual)
        found = braking(s, np.asarray(curvature)[::way], np.asarray(top, float)[::way] / 3.6)
        slowing[way] = found if way > 0 else [(s[-1] + s[0] - b, s[-1] + s[0] - a, lost) for a, b, lost in found]
    slowing[0] = slowing[1] + slowing[-1]

    fade = np.clip(_from_edge(on) * step / FADE_M, 0, 1)
    older = [_tired(n, step, rng) for _ in range(3)]
    length = 0.0
    for k, lane in enumerate(road):
        level = dark * (0.55 + 0.45 * older[k % 3])
        for a, b, lost in slowing[lane.way]:
            level = level + 0.03 * min(lost, 10) * np.clip(1 - np.maximum(a - s, s - b) / 15.0, 0, 1)
        # Where the road's lanes change, one lane's tracks fade out as the next one's fade in.
        part = np.minimum((rows - lane.a) * step / FADE_M + 0.5 if lane.a and on[lane.a - 1] else rows >= lane.a,
                          (lane.b - 1 - rows) * step / FADE_M + 0.5 if lane.b < n and on[lane.b] else rows < lane.b)
        length += layer.wheel_tracks(lane, np.clip(level, 0, 1) * fade * np.clip(part, 0, 1))
    much = much * layer.allowed[:, None] * step / 1000.0
    count = {what: sum(getattr(layer, what)(lane, at) for lane, at in layer.spots(much[:, WHAT.index(what)]))
             for what in LAID}
    count["skid_marks"] = sum(layer.skid_marks(lane, a, b) for lane in road if lane.way for a, b, lost in slowing[lane.way]
                              if lost * 3.6 >= SKID_DROP_KMH and rng.uniform() < SKID_CHANCE
                              for _ in range(int(rng.choice((1, 1, 2)))))
    return Built(layer.sheet.meshes(frame), {"wheel_tracks_m": round(length, 1), **{k: v for k, v in count.items() if v}})


def _from_edge(on: np.ndarray) -> np.ndarray:
    """How many rows each row `on` is from the nearest that isn't; the road's own ends don't count."""
    if on.all():
        return np.full(len(on), len(on))
    return distance_transform_edt(on)
