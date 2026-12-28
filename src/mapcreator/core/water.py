"""Water beside the road (lakes, rivers, the sea) as flat surfaces the game draws as water.

Without this, a river beside the road is just terrain at whatever height the elevation model gives the water,
textured like the land. Here:

- `bodies` turns a land-cover classification (ESA WorldCover's permanent water, sampled on its own 10 m grid)
  into smoothed polygons inside the terrain corridor, clear of the road, each with a water level (`_level`): the low
  side of the elevations just inside its natural shoreline, and under the ground just outside it. Not the elevation
  under the middle, because some DEMs carry bathymetry (Tasmania's goes to -10 m in Port Esperance), and not where the
  corridor's edge cuts across open water, for the same reason.
- `lowered` wraps an elevation sampler so the terrain inside a body sits a little below its level, so the
  land never pokes through the surface. Near the shore the terrain keeps its own heights and meets the water.
- `sloped` brings the land down to the water where the elevation model is too coarse to show its shore.
- `mapped` takes rivers, lakes and dams from a survey's own map instead, where the region has one: narrow rivers, and
  those under trees, are in no 10 m satellite map. A lake lies level. A river's surface falls along it (`_river`): the
  elevation just inside its banks, smoothed along the river, never rising on the way down and kept under its banks.
  Its banks go into the terrain as points of their own (`banks`), as a lattice of 4 to 32 m would miss a 10 m river.
- `meshes` makes the surfaces, named WATER_* with the material "water". They have no collision: a car
  that drives in ends up on the lowered terrain underneath.

Custom Shaders Patch draws the "water" material with its water shader (see `package.ext_config_ini`); vanilla
AC shows it as a glossy blue-green surface.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import shapely

from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from mapcreator import cpus
from mapcreator.core import classmap, in_parts
from mapcreator.core.scene import MAX_VERTICES, LocalFrame, Mesh
from mapcreator.core.unique_rows import unique_rows

GRID_M = 10.0  # WorldCover's own cell size
SMOOTH_M = 6.0  # opening and closing radius: drops single-cell specks and rounds the 10 m staircase
MIN_AREA_M2 = 600.0
SHORE_M = 3.0  # the terrain is lowered only this far inside the shoreline
DEPTH_M = 0.6  # how far below the water level the lowered terrain sits
SHORE_SAMPLE_M = 5.0  # spacing of the shoreline samples
UV_M = 16.0
BLOCK_CELLS = 256
SEA_LEVEL_M = 1.5  # a large body at or below this is the sea (or an estuary) rather than a lake
SEA_AREA_M2 = 20_000.0

# Mapped water (`mapped`).
MIN_WIDTH_M = 1.5  # narrower pieces aren't drawn
MIN_MAPPED_M2 = 60.0
STEP_M = 5.0  # between a river's points along its banks
BANK_IN_M, BANK_OUT_M = 1.0, 1.0  # the terrain's points either side of a mapped shoreline...
BANK_STEP_M = 3.5  # between them along it: under twice the 2 m across, so no triangle spans the shoreline from bed to bed
BANK_FAR_M, BANK_FAR_STEP_M = 300.0, 8.0  # and this far from the road, further apart
BANK_LIP_M = 0.1  # ...the outer ones at least this far above the water...
LIP_RAISE_M = 1.0  # ...but raised no more than this,
BANK_UNDER_M = 1.5  # less than the 2 m verge, so never as far as a road
DAM_RAISE_M = 3.0  # or this beside a lake: the outline of a farm dam often runs a few metres down its wall
DAM_SHARE = 0.05  # a lake with more of its shore lower than that isn't where the DEM is, and isn't drawn
BANK_CLEAR_M = 1.5  # and none closer than this to the road's own ground
EDGE_M = 0.9  # drawn this far past its shoreline, in under the bank: the terrain comes up through it between the points
ROAD_EDGE_M = 4.0  # ...and this far where a road's bank is that near
ENCLOSED = 0.5  # satellite water with more of its shore than this beside mapped water is a bar or island there
SHORE_BAND_M = 6.0  # the water's level is read from the ground this far inside its shoreline: some DEMs hold depths
LEVEL_REACH_M = 10.0
LEVEL_SHARE = 0.25  # the low side of those heights: the rest is bank, where the map and the DEM differ by a metre
BANK_SHARE = 0.15
LAKE_BANK_SHARE = 0.10  # the same for a lake, level all round: this much of its bank may be lower, at a creek or a drain
OUTSIDE_M = 2.0  # how far outside its shoreline that bank's heights are read
SMOOTH_ALONG_M = 25.0
ACROSS_M, ACROSS_SHARE = 15.0, 0.1  # on a coarse DEM: a river's level is the low side of all this near along it
FALLS = ((6.0, 0.02), (0.0, 0.08))  # and there it falls at most this steeply where it's at least this wide
END_M = 40.0  # a river's end is where nothing this near is farther along it
SATELLITE_CLEAR_M = 12.0  # satellite water beside mapped water counts only where it's over twice this wide
CHANNEL_M = 8.0  # a river mapped as a line is drawn only where the ground this far to both sides is higher...
CHANNEL_DEEP_M = 0.3  # ...by this much
STEEP = 0.05  # on a coarse DEM, which sees no channel, a line is drawn where it falls less than this instead...
STEEP_OVER_M = 200.0  # ...over this far
LINE_CLEAR_M = 4.0  # a line that may lie off its river keeps this far from the road, bridges apart
TREE_BANK_M = 5.0  # how far from the shore a crown over the water may have its trunk
TREE_BACK_M = 0.7
TREE_ROAD_M = 25.0
JOIN_M = 3.0  # a river's end this near a lake takes its level...
JOIN_RAMP_M = 60.0
JOIN_STEP_M = 1.0  # ...unless they differ by more, as at a dam

# The land beside water on a coarse DEM (`sloped`).
SLOPE_PER_M = 3.0  # it comes down to the water over this many metres for each it would stand over it at the shore...
SLOPE_MAX_M = 80.0  # ...at most this far
SLOPE_HOLD_M = 1.0  # from what holds its ground, the road's own first of all
SLOPE_BANK_M = 0.6  # the bank left at the shore: without one, a narrow bar between two waters went under
SLOPE_NEIGHBOURS = 40  # places along the shore a point's drop is weighed from
SLOPE_NEAR_M = 2.0

Sampler = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass
class Mapped:
    """Water as a survey maps it: an area, or a line with an estimated width (`width_m`)."""

    shape: shapely.Geometry
    flowing: bool  # a river or canal, whose surface falls along it; otherwise it lies level
    width_m: float | None = None
    off_m: float = 0.0  # a line: how far off its river it may lie
    source: str = ""  # which map it's from, where a region has more than one (`WaterBody.sources`)


@dataclass
class WaterBody:
    polygon: shapely.Polygon
    level: float  # a river's is its middle one
    surface: np.ndarray | None = None  # a river's (n, 3): easting, northing and level along its banks
    mapped: bool = False  # from `mapped`: its shoreline is in the terrain (`banks`)
    estimated: bool = False  # its width is an estimate
    sources: frozenset[str] = frozenset()  # the maps it's from (`Mapped.source`), for their credits

    def level_at(self, x, y) -> np.ndarray:
        """The water's level at points: a river's between its three nearest bank points."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        if self.surface is None or not x.size:
            return np.full(x.shape, self.level)
        if self._tree is None:
            self._tree = cKDTree(self.surface[:, :2])
        d, i = self._tree.query(np.column_stack([x.ravel(), y.ravel()]), k=min(3, len(self.surface)))
        d, i = d.reshape(x.size, -1), i.reshape(x.size, -1)
        w = 1.0 / np.maximum(d, 1e-3) ** 2
        return ((w * self.surface[i, 2]).sum(axis=1) / w.sum(axis=1)).reshape(x.shape)

    def __post_init__(self):
        self._tree = None

    @property
    def kind(self) -> str:
        return "SEA" if self.level <= SEA_LEVEL_M and self.polygon.area >= SEA_AREA_M2 else "LAKE"


def mask_polygons(is_water: Callable[[np.ndarray, np.ndarray], np.ndarray], region) -> list[shapely.Polygon]:
    """Smoothed water polygons inside `region`, from a classifier sampled at GRID_M cell centres.

    Only cells inside the region are asked about, block by block, so a long diagonal road doesn't sample
    its whole bounding box.
    """
    from rasterio.features import shapes
    from rasterio.transform import from_origin

    minx, miny, maxx, maxy = region.bounds
    cols, rows = max(1, math.ceil((maxx - minx) / GRID_M)), max(1, math.ceil((maxy - miny) / GRID_M))
    mask = np.zeros((rows, cols), dtype=np.uint8)
    shapely.prepare(region)
    starts = [(r0, c0) for r0 in range(0, rows, BLOCK_CELLS) for c0 in range(0, cols, BLOCK_CELLS)]
    boxes = shapely.box(*np.array([(minx + c0 * GRID_M, maxy - min(rows, r0 + BLOCK_CELLS) * GRID_M,
                                    minx + min(cols, c0 + BLOCK_CELLS) * GRID_M, maxy - r0 * GRID_M)
                                   for r0, c0 in starts]).T)
    touched = shapely.intersects(region, boxes)  # one vectorised test, not one call per block
    for (r0, c0), hit in zip(starts, touched):
        if not hit:
            continue
        r1, c1 = min(rows, r0 + BLOCK_CELLS), min(cols, c0 + BLOCK_CELLS)
        cc, rr = np.meshgrid(np.arange(c0, c1), np.arange(r0, r1))
        x = minx + (cc + 0.5) * GRID_M
        y = maxy - (rr + 0.5) * GRID_M
        inside = shapely.contains_xy(region, x, y)
        if not inside.any():
            continue
        wet = np.zeros(x.shape, dtype=bool)
        wet[inside] = is_water(x[inside], y[inside])
        mask[rr[wet], cc[wet]] = 1
    if not mask.any():
        return []
    transform = from_origin(minx, maxy, GRID_M, GRID_M)
    raw = shapely.union_all([shapely.geometry.shape(g) for g, v in shapes(mask, mask=mask.astype(bool),
                                                                          transform=transform) if v == 1])
    smooth = raw.buffer(SMOOTH_M).buffer(-2 * SMOOTH_M).buffer(SMOOTH_M).simplify(1.0)
    smooth = smooth.intersection(region)
    parts = [p for p in getattr(smooth, "geoms", [smooth]) if isinstance(p, shapely.Polygon)]
    return [p for p in parts if p.area >= MIN_AREA_M2]


@functools.lru_cache(maxsize=2)
def _cut_edge(region) -> shapely.Geometry:
    """The strip along the corridor's own edge, where water is cut, not at a shore. Kept: a long road has hundreds of
    bodies of water, and a corridor's outline is slow to buffer."""
    edge = region.boundary.buffer(SHORE_M + GRID_M)
    shapely.prepare(edge)
    return edge


def _shore_points(poly, region) -> np.ndarray:
    """Points just inside the natural shoreline: the outline moved SHORE_M inwards, minus any stretch along the
    corridor's own edge (a cut across open water, not a shore)."""
    inner = poly.buffer(-SHORE_M)
    line = (inner if not inner.is_empty else poly).boundary
    cut = _cut_edge(region)
    natural = line.difference(cut) if cut.intersects(line) else line
    use = natural if natural.length >= 4 * SHORE_SAMPLE_M else line
    parts = [g for g in getattr(use, "geoms", [use]) if g.length > 0]
    pts = [shapely.line_interpolate_point(g, np.arange(0.0, g.length, SHORE_SAMPLE_M)) for g in parts]
    return shapely.get_coordinates(np.concatenate(pts)) if pts else shapely.get_coordinates(poly.representative_point())


def _level(poly, region, dem_sample: Sampler, other=None) -> tuple[float, float] | None:
    """Still water's level, and the median of the heights just inside its shoreline; None where the DEM has nothing
    there. A map's outline is a metre or a few off the DEM's, so some of those heights are bank: the level is their low
    side, and lower than the ground just outside, or the water would stand above the grass there. By the median, 57
    mapped lakes round Melbourne stood over 30% of their banks, and now stand over 2%. Not the sea: the ground outside a
    satellite's outline of it can be deep under water in the DEM. `other`: other water, whose heights aren't a bank's."""
    pts = _shore_points(poly, region)
    h = np.asarray(dem_sample(pts[:, 0], pts[:, 1]), dtype=float)
    h = h[np.isfinite(h)]
    if not h.size:
        return None
    middle, level = float(np.median(h)), float(np.quantile(h, LEVEL_SHARE))
    if level <= SEA_LEVEL_M and poly.area >= SEA_AREA_M2:
        return level, middle
    bank = shapely.get_coordinates(shapely.segmentize(poly.buffer(OUTSIDE_M).boundary, SHORE_SAMPLE_M))
    bank = bank[shapely.contains_xy(region, bank[:, 0], bank[:, 1])]
    if other is not None:
        bank = bank[~shapely.contains_xy(other, bank[:, 0], bank[:, 1])]
    g = np.asarray(dem_sample(bank[:, 0], bank[:, 1]), dtype=float) if len(bank) else np.zeros(0)
    g = g[np.isfinite(g)]
    if g.size:
        level = min(level, max(float(np.quantile(g, LAKE_BANK_SHARE)) - BANK_LIP_M, middle - DAM_RAISE_M))
    return level, middle


def bodies(is_water, region, dem_sample: Sampler, known: list[WaterBody] | None = None) -> list[WaterBody]:
    """The satellite's water. `known`: the mapped water (`mapped`), which it adds to only where it's more than a strip
    beside it, or a bar in it that was under water when the satellite passed."""
    out = []
    polygons = mask_polygons(is_water, region)
    around = shapely.union_all([b.polygon for b in known]) if known and polygons else None
    if around is not None:
        rest = shapely.union_all(polygons).difference(around)
        rest = rest.buffer(-SATELLITE_CLEAR_M).buffer(SATELLITE_CLEAR_M).intersection(rest)
        beside = around.buffer(SATELLITE_CLEAR_M)
        polygons = [p for p in _polygons(rest) if p.area >= MIN_AREA_M2
                    and p.boundary.intersection(beside).length <= ENCLOSED * p.length]
    for poly in polygons:
        found = _level(poly, region, dem_sample, around)
        if found is not None:
            out.append(WaterBody(poly, found[0]))
    return out


def _polygons(geom) -> list[shapely.Polygon]:
    return [p for p in shapely.get_parts(geom) if p.geom_type == "Polygon" and not p.is_empty]


def _channels(line, width: float, dem_sample: Sampler, off: float = 0.0, coarse: bool = False) -> list[shapely.Geometry]:
    """The stretches of a river's line that lie in a channel of the DEM, at `width`. A line a few metres off its river
    would otherwise lay water along the bank: with `off`, how far off it may be, it's first moved over to the middle
    of the lowest ground that near. A `coarse` DEM's 30 m cells don't show a channel at all (none of 21 km of the
    Kangaroo River), so there the line is taken as it is, less where it falls steeply: a sheet of water down a hillside
    looks wrong."""
    n = max(int(math.ceil(line.length / STEP_M)), 2)
    p = shapely.get_coordinates(shapely.line_interpolate_point(line, np.linspace(0.0, line.length, n + 1)))
    t = np.gradient(p, axis=0)
    t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
    across = np.column_stack([-t[:, 1], t[:, 0]])

    def height(offset):
        q = p + across * offset
        return np.asarray(dem_sample(q[:, 0], q[:, 1]), float)

    if coarse:
        z = gaussian_filter1d(height(0.0), 2.0, mode="nearest")
        k = max(int(round(STEEP_OVER_M / 2 / (line.length / n))), 1)
        i = np.arange(len(z))
        lo, hi = np.maximum(i - k, 0), np.minimum(i + k, len(z) - 1)
        return _runs(p, np.abs(z[hi] - z[lo]) / ((hi - lo) * line.length / n) < STEEP, width)
    if off:
        sides = np.arange(-off, off + 0.1, 2.0)
        ground = np.nan_to_num(np.array([height(o) for o in sides]), nan=np.inf)
        low = ground <= ground.min(axis=0) + CHANNEL_DEEP_M  # its middle: on flat ground, where the line is
        move = (low * sides[:, None]).sum(axis=0) / low.sum(axis=0)
        p = p + across * gaussian_filter1d(move, 3.0, mode="nearest")[:, None]
    bed = np.min([height(o) for o in (-width / 2, 0.0, width / 2)], axis=0)
    deep = np.minimum(height(-CHANNEL_M), height(CHANNEL_M)) - bed >= CHANNEL_DEEP_M
    # Whole stretches: the majority over about 50 m either way.
    k = np.ones(21)
    return _runs(p, np.convolve(deep, k, "same") / np.convolve(np.ones(len(deep)), k, "same") > 0.5, width)


def _runs(p: np.ndarray, keep: np.ndarray, width: float) -> list[shapely.Geometry]:
    """The stretches of the line through `p` whose points are in `keep`, at `width`."""
    out, start = [], None
    for i, d in enumerate([*keep, False]):
        if d and start is None:
            start = i
        elif not d and start is not None:
            if i - start > 1:
                out.append(shapely.LineString(p[start:i]).buffer(width / 2, quad_segs=2))
            start = None
    return out


def _lines(shapes: list[Mapped], corridor, dem_sample: Sampler, coarse: bool) -> list[shapely.Geometry]:
    """The water of the rivers mapped as lines (`_channels`)."""
    out, around = [], corridor.buffer(STEEP_OVER_M)
    lines = [m for m in shapes if m.width_m is not None]
    for width, off in sorted({(m.width_m, m.off_m) for m in lines}):
        # A survey cuts a river at every creek that joins it: whole again, it's judged and moved as one.
        whole = shapely.union_all([m.shape for m in lines if (m.width_m, m.off_m) == (width, off)]).intersection(around)
        for p in shapely.get_parts(shapely.line_merge(whole)):
            if p.geom_type == "LineString" and p.length > 0:
                out += _channels(p, width, dem_sample, off, coarse)
    return out


def mapped(shapes: list[Mapped], corridor, footprint, dem_sample: Sampler, coarse: bool = False) -> list[WaterBody]:
    """The mapped water in the corridor, clear of the road's `footprint`, with its levels. A river's are found on the
    whole of it, the part under an embankment too, so its two sides agree. `coarse`: the DEM is a 30 m one, whose heights
    along a river jump by metres (trees read as ground), so a river keeps to the low side of them (`_downhill`)."""
    def pieces(geoms):
        if not geoms:
            return []
        g = shapely.union_all(geoms).intersection(corridor)
        g = g.buffer(-MIN_WIDTH_M / 2).buffer(MIN_WIDTH_M / 2).simplify(0.3)
        return [p for p in _polygons(g) if p.area >= MIN_MAPPED_M2]

    shapely.prepare(corridor)
    meets = shapely.intersects(corridor, np.array([m.shape for m in shapes], dtype=object))
    near = [m for m, yes in zip(shapes, meets) if yes]
    lakes = pieces([m.shape for m in near if not m.flowing and m.width_m is None])
    areas = [m.shape for m in near if m.flowing and m.width_m is None]
    lines = _lines(near, corridor, dem_sample, coarse)
    loose = any(m.off_m for m in near)
    guessed = shapely.union_all(lines) if lines else None
    from_map = {s: shapely.union_all([m.shape for m in near if m.source == s]) for s in {m.source for m in near}}
    still = shapely.union_all(lakes) if lakes else None
    rivers = pieces([g.difference(still) if still is not None else g for g in areas + lines])
    # A little way in under the road's own banks, which rise from there: a bank's foot can stand just below the water.
    under = footprint.buffer(-BANK_UNDER_M)
    clear = footprint.buffer(LINE_CLEAR_M) if loose else under
    running = shapely.union_all(rivers) if rivers else None
    out = []

    def add(poly, level, surface=None, estimated=False):
        for p in _polygons(poly.difference(clear if estimated else under)):
            if p.area >= MIN_MAPPED_M2 / 4 and not p.buffer(-MIN_WIDTH_M / 2).is_empty:
                # A river moved to the lowest ground beside its line can miss the line: it's from the nearest map then.
                by = [s for s, g in from_map.items() if g.intersects(p)] or [
                    min(from_map, key=lambda s: from_map[s].distance(p))]
                out.append(WaterBody(p, level, surface, mapped=True, estimated=estimated, sources=frozenset(by)))

    level_lakes = []
    for poly in lakes:
        found = _level(poly, corridor, dem_sample, running)
        if found is None:
            continue
        level, middle = found
        rim = shapely.get_coordinates(shapely.segmentize(poly.buffer(BANK_OUT_M).boundary, STEP_M))
        rim = rim[shapely.contains_xy(corridor, rim[:, 0], rim[:, 1])]
        rim = rim[~shapely.contains_xy(running, rim[:, 0], rim[:, 1])] if running else rim
        if len(rim) and np.mean(middle - dem_sample(rim[:, 0], rim[:, 1]) > DAM_RAISE_M) > DAM_SHARE:
            continue
        level_lakes.append((poly, level))
        add(poly, level)
    for poly in rivers:
        surface = _river(poly, corridor, dem_sample, level_lakes, coarse)
        if surface is not None:
            add(poly, float(np.median(surface[:, 2])), surface,
                guessed is not None and poly.intersection(guessed).area > 0.5 * poly.area)
    return out


def outline(shapes: list[Mapped], corridor, dem_sample: Sampler, coarse: bool = False):
    """The ground the mapped water covers, for what must stay out of it; None where there is none. The arguments are
    `mapped`'s, so a river mapped as a line is where that draws it."""
    near = [m for m in shapes if m.shape.intersects(corridor)]
    parts = [m.shape for m in near if m.width_m is None] + _lines(near, corridor, dem_sample, coarse)
    return shapely.union_all(parts) if parts else None


def covered(outlined, xy: np.ndarray) -> np.ndarray:
    """Which points (n, 2) are in the water `outline` gives."""
    if outlined is None or not len(xy):
        return np.zeros(len(xy), bool)
    shapely.prepare(outlined)
    return shapely.contains_xy(outlined, xy[:, 0], xy[:, 1])


def onto_banks(outlined, xy: np.ndarray, road_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Trees (n, 2) kept out of the water: (their places, which to keep). A canopy map finds a crown where it's widest,
    out over a narrow river, but its trunk stands on the bank: one within TREE_BANK_M of the shore goes back to it,
    unless that brings it nearer the road. The rest go."""
    wet = np.flatnonzero(covered(outlined, xy))
    keep = np.ones(len(xy), bool)
    if not len(wet):
        return xy, keep
    out = np.array(xy, float, copy=True)
    pts = shapely.points(out[wet])
    shore = outlined.boundary
    shapely.prepare(shore)
    near = shapely.dwithin(shore, pts, TREE_BANK_M)
    lines = shapely.shortest_line(pts, shore)
    ends = shapely.get_coordinates(lines).reshape(-1, 2, 2)
    way = ends[:, 1] - ends[:, 0]
    far = np.maximum(np.hypot(*way.T), 1e-6)[:, None]
    moved = ends[:, 1] + way / far * TREE_BACK_M
    tree = cKDTree(road_xy)
    before, after = tree.query(out[wet])[0], tree.query(moved)[0]
    good = near & ~covered(outlined, moved) & ((after >= before) | (after > TREE_ROAD_M))
    out[wet[good]] = moved[good]
    keep[wet[~good]] = False
    return out, keep


def _quantiles(of: np.ndarray, values: np.ndarray, n: int, share: float) -> np.ndarray:
    """`np.quantile(values[of == k], share)` for each k below `n`, to the last bit; NaN where it has no values."""
    values = values[np.lexsort((values, of))]
    many = np.bincount(of, minlength=n)
    has = np.flatnonzero(many)
    first, last = (np.cumsum(many) - many)[has], many[has] - 1
    at = last * share
    below = np.floor(at).astype(np.int64)
    a, b, t = values[first + below], values[first + np.minimum(below + 1, last)], at - below
    out = np.full(n, np.nan)
    out[has] = np.where(t >= 0.5, b - (b - a) * (1 - t), a + (b - a) * t)
    return out


def _river(poly, corridor, dem_sample: Sampler, lakes, coarse: bool = False) -> np.ndarray | None:
    """A river's surface: points along its banks and their levels (n, 3), or None where the DEM has nothing there."""
    poly = shapely.segmentize(poly, STEP_M)
    tri = shapely.get_parts(shapely.constrained_delaunay_triangles(poly))
    corners = shapely.get_coordinates(tri).reshape(-1, 4, 2)[:, :3]
    xy, ids = np.unique(corners.reshape(-1, 2), axis=0, return_inverse=True)
    ids = ids.reshape(-1, 3)
    if len(xy) < 3:
        return None

    # What the DEM says beside each point: the low side of the ground just inside the bank, and of the bank itself.
    minx, miny, maxx, maxy = poly.bounds
    ring = shapely.get_coordinates(shapely.segmentize(poly.boundary, 2.0))
    offsets = np.arange(-SHORE_BAND_M, SHORE_BAND_M + 0.1, 2.0)
    ox, oy = np.meshgrid(offsets, offsets)
    near = (ring[:, None, :] + np.column_stack([ox.ravel(), oy.ravel()])[None]).reshape(-1, 2)
    near = unique_rows(np.round(near / 2.0).astype(np.int64)) * 2.0
    shapely.prepare(poly)
    inside = shapely.contains_xy(poly, near[:, 0], near[:, 1])
    wet = np.vstack([near[inside], xy])
    outer = shapely.get_coordinates(shapely.segmentize(poly.buffer(2.0).boundary, 3.0))
    shapely.prepare(corridor)
    outer = outer[shapely.contains_xy(corridor, outer[:, 0], outer[:, 1])]

    def low(pts, share):
        if not len(pts):
            return np.full(len(xy), np.nan)
        h = np.asarray(dem_sample(pts[:, 0], pts[:, 1]), float)
        pts, h = pts[np.isfinite(h)], h[np.isfinite(h)]
        if not len(pts):
            return np.full(len(xy), np.nan)
        at, hits = classmap._neighbours(cKDTree(pts), xy, LEVEL_REACH_M)
        return _quantiles(at, h[hits], len(xy), share)

    level = np.fmin(low(wet, LEVEL_SHARE), low(outer, BANK_SHARE) - BANK_LIP_M)
    known = np.isfinite(level)
    if not known.any():
        return None
    weight = known.astype(float)
    level = np.where(known, level, 0.0)
    for lake, at in lakes:  # where it runs into a lake
        if poly.distance(lake) <= JOIN_M:
            meets = shapely.distance(lake, shapely.points(xy)) <= JOIN_M
            meets &= np.abs(level - at) <= JOIN_STEP_M
            level[meets], weight[meets] = at, 50.0

    edges = np.unique(np.sort(np.vstack([ids[:, [0, 1]], ids[:, [1, 2]], ids[:, [2, 0]]]), axis=1), axis=0)
    a, b = edges.T
    length = np.maximum(np.hypot(*(xy[a] - xy[b]).T), 0.5)
    n = len(xy)

    def smooth(z, w, along):
        k = (along / length) ** 2
        off = coo_matrix((np.concatenate([k, k]), (np.concatenate([a, b]), np.concatenate([b, a]))), shape=(n, n))
        lap = diags(np.asarray(off.sum(axis=1)).ravel()) - off
        return spsolve(csr_matrix(diags(w + 1e-9) + lap).tocsc(), w * z)

    # On a coarse DEM the banks' heights aren't mixed first: `_downhill` takes the low one.
    level = smooth(level, weight, STEP_M if coarse else SMOOTH_ALONG_M)
    level = _downhill(level, csr_matrix((length, (a, b)), shape=(n, n)), xy, ids if coarse else None)
    level = smooth(level, np.ones(n), STEP_M)
    for lake, at in lakes:  # and what's left of a step there is spread along the river
        if poly.distance(lake) <= JOIN_M:
            away = shapely.distance(lake, shapely.points(xy))
            meets = away <= JOIN_M
            if meets.any() and abs(step := at - float(np.median(level[meets]))) <= JOIN_STEP_M:
                level = level + step * np.clip(1.0 - (away - JOIN_M) / JOIN_RAMP_M, 0.0, 1.0)
    return np.column_stack([xy, level])


def _downhill(level: np.ndarray, graph, xy: np.ndarray, across: np.ndarray | None = None) -> np.ndarray:
    """Levels that never rise on the way down the river: the middle of two such answers, the bumps cut through and the
    hollows filled. With `across`, the surface's triangles, it's one level across the river, the low side of what's
    there, with the bumps cut through alone: water far under its banks looks right, and over them, or higher at one bank
    than the other, it doesn't. The way down is the shortest one through the water to its lower end."""
    first = dijkstra(graph, directed=False, indices=int(np.argmin(level)))
    one = int(np.argmax(np.where(np.isfinite(first), first, -1.0)))
    d = dijkstra(graph, directed=False, indices=one)
    # Its ends, a creek's too: the points no other near them is farther from that one. The river leaves by the lowest.
    round_it = cKDTree(xy).query_ball_point(xy, END_M)
    ends = [one] + [i for i in np.flatnonzero(np.isfinite(d)) if d[i] >= max(d[j] for j in round_it[i] if np.isfinite(d[j]))]
    out = min(ends, key=lambda i: float(np.median(level[round_it[i]])))
    dist, back = dijkstra(graph, directed=False, indices=out, return_predecessors=True)
    if across is not None:
        return _across(level, dist, across, xy)
    order = [int(i) for i in np.argsort(dist) if np.isfinite(dist[i]) and back[i] >= 0]
    filled, cut = level.copy(), level.copy()
    for i in order:
        filled[i] = max(filled[i], filled[back[i]])
    for i in reversed(order):
        cut[back[i]] = min(cut[back[i]], cut[i])
    return (filled + cut) / 2


def _across(level: np.ndarray, dist: np.ndarray, tri: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """One level across a river at each distance from its lower end, `dist`: the low side of the heights within ACROSS_M
    along it, never up again on the way down. A creek that joins the river is its own stretch at the same distance
    (their triangles don't touch there), so it keeps its own height above the river's. And it's never steeper than FALLS
    allow: where the ground is low in one place, as it's carved under a bridge, the river comes down to that over some
    way, in a cutting."""
    n, out = len(level), level.copy()
    tri = tri[np.isfinite(dist[tri]).all(axis=1)]
    near, far = dist[tri].min(axis=1), dist[tri].max(axis=1)
    p, q, r = xy[tri].transpose(1, 0, 2)
    area = np.abs((q - p)[:, 0] * (r - p)[:, 1] - (q - p)[:, 1] * (r - p)[:, 0]) / 2
    at_a_time = []  # from the top down: the distance, and its stretches' points, levels and steepest fall
    above = np.full(n, np.inf)  # each point's level in the stretch just upstream
    for at in np.arange(0.0, dist[np.isfinite(dist)].max() + ACROSS_M, ACROSS_M)[::-1]:
        hits = (near <= at + ACROSS_M) & (far >= at - ACROSS_M)
        here = np.flatnonzero(np.abs(dist - at) <= ACROSS_M)
        if not len(here):
            continue
        t = tri[hits]
        a, b = np.concatenate([t[:, 0], t[:, 1]]), np.concatenate([t[:, 1], t[:, 2]])
        joined = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)[1]
        wide = np.bincount(joined[t[:, 0]], area[hits], minlength=n) / (2 * ACROSS_M)
        order = here[np.argsort(joined[here], kind="stable")]
        now, parts = np.full(n, np.inf), []
        for part in np.split(order, np.flatnonzero(np.diff(joined[order])) + 1):
            z = min(np.quantile(level[part], ACROSS_SHARE), above[part].min())
            now[part] = z
            parts.append((part, z, next(f for w, f in FALLS if wide[joined[part[0]]] >= w)))
        at_a_time.append((at, parts))
        above = now
    total, weight = np.zeros(n), np.zeros(n)
    below = np.full(n, np.inf)
    for at, parts in reversed(at_a_time):
        now = np.full(n, np.inf)
        for part, z, fall in parts:
            now[part] = z = min(z, below[part].min() + fall * ACROSS_M)
            share = 1.0 - np.abs(dist[part] - at) / ACROSS_M
            total[part] += share * z
            weight[part] += share
        below = now
    known = weight > 0
    out[known] = total[known] / weight[known]
    return out


def banks(water: list[WaterBody], corridor, footprint) -> np.ndarray:
    """Points (n, 2) for the terrain along the mapped shorelines, just inside and just outside, so the ground there
    falls into the water where the bank is; none on or beside the road's own ground, nor out in the water."""
    mine = [b.polygon for b in water if b.mapped]
    if not mine:
        return np.zeros((0, 2))
    every = shapely.union_all([b.polygon for b in water])
    close = footprint.buffer(BANK_FAR_M, quad_segs=2)
    shapely.prepare(close)
    mine = np.array(mine, dtype=object)
    lines = shapely.simplify(shapely.boundary(np.concatenate(
        [shapely.buffer(mine, by, quad_segs=16) for by in (-BANK_IN_M, BANK_OUT_M)])), 0.2)
    wide = np.tile(2 * shapely.area(mine) / shapely.length(mine), 2)
    near = shapely.intersects(close, lines)  # most of a long road's lines have no part near the road
    parts = np.concatenate([in_parts.in_parts(lambda some: shapely.intersection(some, close), lines[near], rows=4),
                            in_parts.in_parts(lambda some: shapely.difference(some, close), lines[near], rows=4),
                            lines[~near]])
    # Points no further apart than the river is wide.
    apart = np.concatenate([np.clip(wide[near], 2.5, BANK_STEP_M), np.clip(wide[near], 2.5, BANK_FAR_STEP_M),
                            np.clip(wide[~near], 2.5, BANK_FAR_STEP_M)])
    pts = np.unique(np.round(shapely.get_coordinates(shapely.segmentize(parts, apart)), 3), axis=0)
    clear = footprint.buffer(BANK_CLEAR_M)
    shapely.prepare(clear)
    shapely.prepare(corridor)
    pts = pts[shapely.contains_xy(corridor, pts[:, 0], pts[:, 1]) & ~shapely.contains_xy(clear, pts[:, 0], pts[:, 1])]
    # Buffers put points closer than they need be on the inside of a bend, and an outer one may lie on other water.
    shore = every.boundary
    shapely.prepare(shore)
    pts = pts[~shapely.dwithin(shore, shapely.points(pts), 0.5 * min(BANK_IN_M, BANK_OUT_M))]
    _, first = np.unique(np.round(pts / 1.0), axis=0, return_index=True)
    return pts[np.sort(first)]


def lowered(dem_sample: Sampler, water: list[WaterBody]) -> Sampler:
    """`dem_sample` with the terrain inside each body pushed DEPTH_M below its water level, and the ground just outside
    a mapped shoreline brought up to it where it's lower, so water never stands over its bank."""
    inners = [(b.polygon.buffer(-BANK_IN_M / 2 if b.mapped else -SHORE_M), b) for b in water]
    inners = [(p, b) for p, b in inners if not p.is_empty]
    every = shapely.union_all([b.polygon for b in water]) if water else None
    lips = [(b.polygon.buffer(BANK_OUT_M * 1.5).difference(every), b) for b in water if b.mapped]
    for p, _ in inners + lips:
        shapely.prepare(p)
    zones = inners + lips
    tree = shapely.STRtree([p for p, _ in zones]) if zones else None

    def sample(x, y):
        h = np.array(dem_sample(x, y), dtype=float, copy=True)
        x, y = np.asarray(x, float), np.asarray(y, float)
        if tree is None or not x.size:
            return h
        # Only the bodies near these points, and of the points those abreast of each: a long road has hundreds of the one
        # and a million of the other.
        found = np.sort(tree.query(shapely.box(np.min(x), np.min(y), np.max(x), np.max(y))))
        if not len(found):
            return h
        east, north = x.ravel(), y.ravel()
        order = np.argsort(east)
        for i in found:
            poly, b = zones[i]
            x0, y0, x1, y1 = poly.bounds
            first, end = np.searchsorted(east, (x0, np.nextafter(x1, np.inf)), sorter=order)
            near = np.sort(order[first:end])
            near = near[(north[near] >= y0) & (north[near] <= y1)]
            near = near[shapely.contains_xy(poly, east[near], north[near])]
            if not len(near):
                continue
            level, flat = b.level_at(east[near], north[near]), h.reshape(-1)
            if i < len(inners):
                flat[near] = np.fmin(flat[near], level - DEPTH_M)
            else:
                want = level + BANK_LIP_M
                short = want - flat[near]
                flat[near] = np.where((short > 0) & (short <= (LIP_RAISE_M if b.surface is not None else DAM_RAISE_M)), want, flat[near])
            h = flat.reshape(h.shape)
        return h

    return sample


def sloped(dem_sample: Sampler, water: list[WaterBody], region, footprint, stays=(), coarse=None) -> Sampler:
    """`dem_sample` with the land beside the water brought down to it, where the DEM is too coarse to show the shore. A
    30 m cell takes in both a reservoir's narrow arm and the hillsides over it, so along the arm's shoreline the ground
    stood up to 18 m over the water, as a cliff. That height is taken off at the shore, and less and less of it over
    SLOPE_PER_M times as far (SLOPE_MAX_M at most), or as far as there is to ground that stays where it is: the roads'
    own (`footprint`) and `stays` (houses, railways). A bank of SLOPE_BANK_M is left at the water. `region`: the terrain
    corridor, whose edge cuts water where there's no shore. `coarse(x, y)`: which places have such heights; None: all."""
    if not water:
        return dem_sample
    places, over, levels = [], [], []
    every = shapely.union_all([b.polygon for b in water])
    reach = every.buffer(SLOPE_MAX_M + SLOPE_HOLD_M, quad_segs=2)
    shapely.prepare(reach)
    stays = np.array([g for g in stays if g is not None], dtype=object)
    hold = shapely.union_all([footprint.intersection(reach), *(stays[shapely.intersects(reach, stays)] if len(stays) else ())])
    for g in (every, region, hold):
        shapely.prepare(g)
    for b in water:
        at = shapely.get_coordinates(shapely.segmentize(b.polygon.buffer(OUTSIDE_M).boundary, SHORE_SAMPLE_M))
        at = at[shapely.contains_xy(region, *at.T) & ~shapely.contains_xy(every, *at.T) & ~shapely.contains_xy(hold, *at.T)]
        if not len(at):
            continue
        level = b.level_at(*at.T) + SLOPE_BANK_M
        h = np.asarray(dem_sample(*at.T), float) - level
        if coarse is not None:
            h[~np.asarray(coarse(*at.T), bool)] = 0.0
        known = np.isfinite(h)
        places.append(at[known]), over.append(np.maximum(h[known], 0.0)), levels.append(level[known])
    if not places or not max((o.max(initial=0.0) for o in over)) > 0.0:
        return dem_sample
    over, levels = np.concatenate(over), np.concatenate(levels)
    tree = cKDTree(np.concatenate(places))
    shore, held = _edges(every), _edges(hold)
    n = min(SLOPE_NEIGHBOURS, len(over))

    def sample(x, y):
        h = np.array(dem_sample(x, y), dtype=float, copy=True)
        flat = h.reshape(-1)
        p = np.column_stack([np.broadcast_to(v, h.shape).ravel() for v in (x, y)]).astype(float)
        near = np.flatnonzero(tree.query(p, distance_upper_bound=SLOPE_MAX_M + OUTSIDE_M + SHORE_SAMPLE_M,
                                         workers=cpus.count())[0] < np.inf)
        for some in np.array_split(near, len(near) // 100_000 + 1):
            if not len(some):
                continue
            q = p[some]
            d, k = tree.query(q, k=n, workers=cpus.count())
            w = 1.0 / (d.reshape(len(q), n) + SLOPE_NEAR_M) ** 3
            w /= w.sum(axis=1, keepdims=True)
            drop, level = ((w * v[k.reshape(len(q), n)]).sum(axis=1) for v in (over, levels))
            points = shapely.points(q)
            out = np.where(shapely.contains_xy(every, *q.T), 0.0, _away(shore, points))
            room = np.where(shapely.contains_xy(hold, *q.T), 0.0, np.maximum(_away(held, points) - SLOPE_HOLD_M, 0.0))
            wide = np.minimum(np.minimum(drop * SLOPE_PER_M, SLOPE_MAX_M), out + room)
            share = np.where(room > 0.0, 1.0 - np.clip(out / np.maximum(wide, 1e-9), 0.0, 1.0), 0.0)
            flat[some] = np.fmin(flat[some], np.maximum(flat[some] - drop * share, level))
        return h

    return sample


def _edges(shape) -> shapely.STRtree:
    """The pieces of a shape's outline, each short enough for a tree of them to find the nearest soon."""
    lines = shapely.get_parts(shapely.segmentize(shape.boundary, 50.0))
    ends = [shapely.get_coordinates(g) for g in lines]
    pairs = [np.stack([e[:-1], e[1:]], axis=1) for e in ends if len(e) > 1]
    return shapely.STRtree(shapely.linestrings(np.concatenate(pairs)) if pairs else [])


def _away(edges: shapely.STRtree, points: np.ndarray) -> np.ndarray:
    """How far each point is from the nearest of `_edges`."""
    out = np.full(len(points), np.inf)
    if len(edges):
        (i, _), d = edges.query_nearest(points, return_distance=True, all_matches=False)
        out[i] = d
    return out


def _drawn(b: WaterBody, water: list[WaterBody], beside, under) -> list[shapely.Polygon]:
    """What's drawn of a body. The terrain rises from the bed to the bank across a mapped shoreline, so it's below the
    water right at it, and the surface goes on EDGE_M to where the ground has come up through it. Beside a road's bank,
    where the terrain has no points of its own (`banks`), it goes on to the bank and BANK_UNDER_M in under it. Not onto
    other water. `beside` and `under`: the road's own ground BANK_CLEAR_M wider, and BANK_UNDER_M in; None without."""
    if not b.mapped:
        return [b.polygon]
    wide = b.polygon.buffer(EDGE_M, quad_segs=2)
    if beside is not None:
        wide = wide.union(b.polygon.buffer(ROAD_EDGE_M, quad_segs=2).intersection(beside))
    others = [o.polygon for o in water if o is not b and o.polygon.intersects(wide)]
    if under is not None:
        others.extend(under[shapely.intersects(under, wide)])
    return _polygons(wide.difference(shapely.union_all(others)).simplify(0.05)) if others or under is not None else [wide]


def meshes(water: list[WaterBody], frame: LocalFrame, material: str = "water", footprint=None) -> list[Mesh]:
    """The surfaces, one or more meshes per body (split under the vertex limit), facing up. `footprint`: the road's own
    ground."""
    out: list[Mesh] = []
    if footprint is not None and water:  # only what's near the water: a long road's is large
        near = shapely.union_all([b.polygon.envelope.buffer(20) for b in water])
        footprint = footprint.intersection(near.buffer(0))
    beside = under = None
    if footprint is not None:
        beside, under = footprint.buffer(BANK_CLEAR_M, quad_segs=2), shapely.get_parts(footprint.buffer(-BANK_UNDER_M))
    for b in water:
        shape = shapely.MultiPolygon(_drawn(b, water, beside, under))
        tris = [np.asarray(t.exterior.coords)[:3] for t in shapely.constrained_delaunay_triangles(
            shape if b.surface is None else shapely.segmentize(shape, STEP_M)).geoms]
        if not tris:
            continue
        per = MAX_VERTICES // 3
        for start in range(0, len(tris), per):
            chunk = np.asarray(tris[start:start + per])  # (t, 3, 2) easting, northing
            e, n = chunk[..., 0].ravel(), chunk[..., 1].ravel()
            pos = frame.to_ac(e, n, b.level_at(e, n)).astype(np.float32)
            tri = np.arange(len(pos)).reshape(-1, 3)
            p = pos.astype(float)
            up = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])[:, 1]
            tri[up < 0] = tri[up < 0][:, ::-1]
            uv = np.column_stack([(e - frame.e0) / UV_M, (n - frame.n0) / UV_M]).astype(np.float32)
            nrm = np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (len(pos), 1))  # a river's fall is slight
            out.append(Mesh(f"WATER_{len(out)}", material, pos, nrm, uv, tri))
    return out


def summary(water: list[WaterBody]) -> dict:
    biggest = max(water, key=lambda b: b.polygon.area) if water else None
    return {
        "bodies": len(water),
        "area_m2": round(sum(b.polygon.area for b in water)),
        "levels_m": [round(b.level, 2) for b in water],
        **({"mapped": sum(b.mapped for b in water), "rivers": sum(b.surface is not None for b in water),
            "estimated_width": sum(b.estimated for b in water)} if any(b.mapped for b in water) else {}),
        "type": biggest.kind if biggest else None,
    }
