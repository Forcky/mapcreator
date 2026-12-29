"""Scenery: where the trees stand, and buildings as extruded footprints.

Trees and buildings stand within the scenery reach (`core.reach`).

Trees:
- Chosen here (positions and heights; made-up ones thinned with distance from the road and, near it, to a
  per-km budget). Their kind comes from a vegetation map where the region has one (`core.species`).
- Drawn by Custom Shaders Patch Tree FX as 3D models (see `treefx`). The KN5 has no trees of its own,
  so players without CSP see none.
- Tree FX has no physics. So each trunk a car can reach gets an invisible collider in the KN5
  (`trunk_colliders`): an eight-sided prism the size of the drawn trunk, in `1WALL_TRUNK_*` meshes.

Buildings are drawn by `core.buildings` (kinds, heights, hipped, gabled and flat roofs, facades); an invisible
physics `1WALL_BUILDINGS` mesh round each one's street storey stops cars at houses. Walls start below the lowest
ground point, so no building floats on a slope.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import shapely
from scipy.spatial import cKDTree

from mapcreator import cpus
from mapcreator.core import buildings, reach
from mapcreator.core.scene import MAX_VERTICES, LocalFrame, Mesh

# Trees and buildings stand within the scenery reach of the centreline (`core.reach`, 600 m).
# Made-up trees only (tree cover with no crowns, e.g. WorldCover): distance bands from the centreline,
# (up to metres, share of trees kept). Real crowns from a canopy model are all kept (`keep_trees`).
# The far band is sparse, a tree about every 20 m in full cover: far trees are many, and cost frame rate too.
NEAR_M = 250.0
TREE_BANDS = ((60.0, 1.0), (150.0, 0.55), (NEAR_M, 0.25), (reach.SCENERY_M, 0.12))
TREE_REACH_M = TREE_BANDS[-1][0]
COVER_SPACING_M = 7.0  # candidate spacing where only tree *cover* is known
CLEAR_OF_VERGE_M = 2.0
BUILDING_REACH_M = reach.SCENERY_M
BUILDING_CLEAR_M = 2.0  # a building reaching within this of the road's edge is left out
SINK_M = buildings.SINK_M
# Made-up trees within NEAR_M only: keeps their dense forest near the road, where the frame-rate cost is
# (docs/known-issues.md), within a budget (`keep_trees`). Beyond NEAR_M the far band's share is its own bound: at
# most 0.12 x 2 x 350 m x 1,000 m / (7 m x 7 m), about 1,700 trees per km, in unbroken forest both sides.
MAX_TREES_PER_KM = 2500
# A canopy-model crown's height is kept within these. Tasmania's wet-forest E. regnans passes 90 m, so the cap
# only stops artefacts, not tall trees (it was 45 m before vegetation maps typed the tall eucalypts). Where the
# region has a vegetation map, crowns outside forest are capped lower (`species.height_caps`).
CROWN_HEIGHT_M = (4.0, 90.0)
# A state's map of its trees (`with_mapped`; all three estimates). A made-up tree this near a mapped one is where the map
# has been. It stands between the mapped ones at a distance or more (in closed canopy, and elsewhere: the map finds under a
# third of the tree cover on open hills in the Dandenongs), this share of the nearest one's height.
MAPPED_M = 60.0
FILL_CLEAR_M = 4.0
FILL_GAP_M = 12.0
FILL_HEIGHT = (0.55, 1.0)
# Mapped trees are as many far off as near, and in forest taller than made-up ones, so they're thinned to what a made-up
# forest at their distance costs to draw (`as_a_forest`). A tree FOREST_TREE_M high, about a made-up one's height, counts as
# one; a taller one as more, by its height to LEAF_POWER: between its one trunk and its leaf area (an estimate).
FOREST_TREE_M = 17.0
LEAF_POWER = 1.5
THIN_CELL_M = 50.0
# The space over a road kept clear of the mapped trees' branches, above the road and out from its edge, and the
# narrowest a crown is drawn to keep out of it (estimates; a truck and its load may be 4.3 m high).
LANE_CLEAR_M = (4.6, 0.3)
CROWN_NARROWEST = 0.7
# Trunk colliders (`trunk_colliders`). The reach is from the road edge: in run-offs leaving the road at 5-30
# degrees, 80-90% of first hits on a trunk were within 20 m of the edge (Grasstree Hill, Esperance Coast Road,
# Dandenong Tourist Rd; 4 Nov 2026), and each 5 m beyond added about a quarter more colliders for 5-7% more.
TRUNK_REACH_M = 20.0
MIN_TRUNK_M = 0.10  # diameter: road-safety guidance counts a tree as a fixed-object hazard above 100 mm (FHWA)
TRUNK_SIDES = 8
TRUNK_COLLIDER = (-1.0, 3.0)  # metres from the tree's ground: below any terrain mesh there, above a bonnet
TRUNK_CHUNK_M = 400.0  # trunks are grouped into meshes by where they stand along the road, like the terrain
TRUNK_MESH = "1WALL_TRUNK"
MOVED_M = 0.5  # a trunk stood on the ground as built is counted as moved past this (`stand_trunks`)


@dataclass
class Trees:
    xy: np.ndarray  # (n, 2) region CRS
    height: np.ndarray  # (n,)
    measured: np.ndarray | None = None  # (n,) bool: whether its height was measured (`with_mapped`); None: not known

    def __len__(self) -> int:
        return len(self.height)

    def subset(self, mask: np.ndarray) -> "Trees":
        return Trees(self.xy[mask], self.height[mask], None if self.measured is None else self.measured[mask])

    def moved_to(self, xy: np.ndarray) -> "Trees":
        return replace(self, xy=xy)

    def with_heights(self, height: np.ndarray) -> "Trees":
        return replace(self, height=height)

    @property
    def is_measured(self) -> np.ndarray:
        return np.zeros(len(self), bool) if self.measured is None else self.measured


@dataclass
class MappedTrees:
    """A state's own map of its trees, one point each: `closed` marks those in closed canopy, where a map drawn from
    above misses the trees whose crowns run together."""
    xy: np.ndarray  # (n, 2) region CRS
    height: np.ndarray  # (n,)
    closed: np.ndarray  # (n,) bool

    def __len__(self) -> int:
        return len(self.height)

    def subset(self, mask: np.ndarray) -> "MappedTrees":
        return MappedTrees(self.xy[mask], self.height[mask], self.closed[mask])


def with_mapped(made_up: Trees, mapped: MappedTrees, rng: np.random.Generator) -> tuple[Trees, int]:
    """A state's mapped trees put in place of the made-up ones where it has mapped any, and how many made-up ones stay
    among them.

    A made-up tree stands where there's tree cover. Within MAPPED_M of a mapped one it goes, unless it's in a gap between
    them: FILL_CLEAR_M from any where the nearest stands in closed canopy, FILL_GAP_M elsewhere. There it fills in for the
    trees the map misses, at a share (FILL_HEIGHT) of the nearest one's height. Every mapped tree is kept, at its own
    height and after the others. A road the map doesn't reach keeps `made_up` as it was."""
    if not len(mapped):
        return made_up, 0
    share = rng.uniform(*FILL_HEIGHT, len(made_up))
    d, near = (cKDTree(mapped.xy).query(made_up.xy, workers=cpus.count()) if len(made_up)
               else (np.zeros(0), np.zeros(0, np.int64)))
    beyond = d > MAPPED_M
    fill = ~beyond & (d >= np.where(mapped.closed[near], FILL_CLEAR_M, FILL_GAP_M))
    height = np.where(fill, np.maximum(mapped.height[near] * share, CROWN_HEIGHT_M[0]), made_up.height)
    kept = Trees(made_up.xy, height, fill).subset(beyond | fill)
    return Trees(np.vstack([kept.xy, mapped.xy]), np.r_[kept.height, mapped.height],
                 np.r_[kept.measured, np.ones(len(mapped), bool)]), int(fill.sum())


def as_a_forest(trees: Trees, centre_xy: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Which measured trees to keep so that no THIN_CELL_M square costs more to draw than made-up forest does at its distance
    (TREE_BANDS), chosen at random. Every other tree is kept."""
    keep = np.ones(len(trees), bool)
    if not trees.is_measured.any():
        return keep
    d, _ = cKDTree(centre_xy).query(trees.xy, workers=cpus.count())
    of = np.flatnonzero(trees.is_measured)
    cell = np.floor(trees.xy[of] / THIN_CELL_M).astype(np.int64)
    _, cell = np.unique(cell, axis=0, return_inverse=True)
    order = np.lexsort((rng.random(len(of)), cell.ravel()))
    of, cell = of[order], cell.ravel()[order]
    # Its share of what its square may hold; the running total starts again in each square.
    leaf = np.maximum(1.0, (trees.height[of] / FOREST_TREE_M) ** LEAF_POWER)
    may = band_share(d[of]) * (THIN_CELL_M / COVER_SPACING_M) ** 2
    part = np.divide(leaf, may, out=np.full(len(of), np.inf), where=may > 0)
    before = np.r_[0.0, np.cumsum(part)[:-1]]
    first = np.r_[True, cell[1:] != cell[:-1]] if len(cell) else np.zeros(0, bool)
    before -= before[np.maximum.accumulate(np.where(first, np.arange(len(cell)), 0))]
    keep[of] = before + part / 2 <= 1.0
    return keep


COVER_BLOCK_M = 512.0  # candidate grid made in blocks this size

def candidates_from_cover(region: shapely.Geometry, rng: np.random.Generator,
                          spacing: float = COVER_SPACING_M) -> np.ndarray:
    """A jittered grid of candidate tree positions inside `region`.

    Made block by block, skipping blocks `region` doesn't touch, so memory follows the corridor's area
    rather than its bounding box's (which a long diagonal road makes huge and mostly empty).
    """
    minx, miny, maxx, maxy = region.bounds
    xs, ys = np.arange(minx, maxx, spacing), np.arange(miny, maxy, spacing)
    per = max(int(COVER_BLOCK_M // spacing), 1)
    shapely.prepare(region)
    out = []
    for i in range(0, len(xs), per):
        bx = xs[i:i + per]
        for j in range(0, len(ys), per):
            by = ys[j:j + per]
            block = shapely.box(bx[0] - spacing, by[0] - spacing, bx[-1] + spacing, by[-1] + spacing)
            if not region.intersects(block):
                continue
            gx, gy = np.meshgrid(bx, by)
            pts = np.column_stack([gx.ravel(), gy.ravel()]) + rng.uniform(-0.45, 0.45, (gx.size, 2)) * spacing
            out.append(pts[_in_region(region, pts, bx, by, spacing)])
    return np.vstack(out) if out else np.zeros((0, 2))


COVER_PATCH = 16  # a block's points are looked at this many by this many together first


def _in_region(region: shapely.Geometry, pts: np.ndarray, bx: np.ndarray, by: np.ndarray, spacing: float) -> np.ndarray:
    """Which of a block's points (a jittered grid, a row to each of `by`) are inside `region`, a prepared geometry. A
    patch of the grid all inside it, or all outside, is settled at once: along a road, most of a block's are."""
    x, y = bx[::COVER_PATCH] - spacing, by[::COVER_PATCH] - spacing
    gx, gy = np.meshgrid(x, y)
    reach = (COVER_PATCH + 1) * spacing
    patches = shapely.box(gx, gy, gx + reach, gy + reach)
    some = shapely.intersects(region, patches)
    every = some & shapely.contains_properly(region, patches)

    def spread(mask):  # each point's patch
        return np.repeat(np.repeat(mask, COVER_PATCH, axis=0), COVER_PATCH, axis=1)[:len(by), :len(bx)].ravel()

    inside, look = spread(every), np.flatnonzero(spread(some & ~every))
    inside[look] = shapely.contains_xy(region, pts[look, 0], pts[look, 1])
    return inside


def heights_for_cover(n: int, rng: np.random.Generator) -> np.ndarray:
    """Plausible dry-eucalypt heights where no canopy model exists."""
    return np.clip(rng.normal(18.0, 4.5, n), 8.0, 32.0)


def keep_trees(trees: Trees, centre_xy: np.ndarray, length_m: float, rng: np.random.Generator, *,
               real_crowns: bool, per_km: float = MAX_TREES_PER_KM) -> Trees:
    """The trees that go in the scene.

    Real crowns (a canopy model: each a tree that's there, at its own height) are all kept, so the forest is
    as close to real life as the data allows. Made-up positions (only tree cover is known) are thinned with
    distance from the road (`TREE_BANDS`), and those within NEAR_M capped at `per_km`.

    Each made-up tree gets one random draw and is kept if the draw is under its band's share. Over the cap, the
    trees within NEAR_M are kept nearest first, except that the cap never cuts a tree whose draw is under the far
    band's share. That floor runs all the way in, so a forest dense enough to meet the cap still thins out
    smoothly to the reach, rather than stopping short of NEAR_M and starting again beyond it (a 63 km road
    through forest kept no trees at all 150-250 m out).
    """
    if real_crowns:
        return trees
    d, _ = cKDTree(centre_xy).query(trees.xy, workers=cpus.count())
    draw = rng.random(len(trees))
    keep = draw < band_share(d)
    near = keep & (d <= NEAR_M)
    budget = int(per_km * length_m / 1000)
    if near.sum() > budget:
        floor = near & (draw < TREE_BANDS[-1][1])
        extra = np.flatnonzero(near & ~floor)
        order = extra[np.argsort(d[extra] + rng.uniform(0, 30, len(extra)))]  # by distance, mixed at band edges
        keep[order[max(budget - int(floor.sum()), 0):]] = False
    return trees.subset(keep)


def without_far_saplings(trees: Trees, centre_xy: np.ndarray) -> Trees:
    """Real crowns less those under CROWN_HEIGHT_M's least past NEAR_M: too small to see there, and as dear as any other.
    Only a canopy model of small trees (`Crowns.min_tree_m`) has any."""
    low = np.flatnonzero(trees.height < CROWN_HEIGHT_M[0])
    if not len(low):
        return trees
    keep = np.ones(len(trees), dtype=bool)
    keep[low] = cKDTree(centre_xy).query(trees.xy[low], workers=cpus.count())[0] <= NEAR_M
    return trees.subset(keep)


def band_share(d: np.ndarray) -> np.ndarray:
    """The share of made-up trees kept at each distance from the centreline (`TREE_BANDS`; none beyond them)."""
    share = np.zeros(np.shape(d))
    lower = -1.0
    for reach_m, s in TREE_BANDS:
        share[(d > lower) & (d <= reach_m)] = s
        lower = reach_m
    return share


ROAD_PAD_M = 5.0  # beyond its edge, the road is still under a wire whose points are up to 10 m apart


# -- trunk colliders ---------------------------------------------------------

def edge_distance(xy: np.ndarray, centre_xy: np.ndarray, heading: np.ndarray, half_left: np.ndarray,
                  half_right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each point's distance beyond the nearer road edge (negative on the road), and its nearest station."""
    if not len(xy):
        return np.zeros(0), np.zeros(0, dtype=np.int64)
    d, i = cKDTree(centre_xy).query(xy, workers=cpus.count())
    nrm = np.column_stack([-np.sin(heading[i]), np.cos(heading[i])])
    left = ((xy - centre_xy[i]) * nrm).sum(axis=1) > 0
    return d - np.where(left, half_left[i], half_right[i]), i


def road_heights(centre_xy: np.ndarray, z: np.ndarray, half_m: float):
    """The road's height at points (e, n), as a function: its nearest station's, within `half_m` of the centreline and
    ROAD_PAD_M, else NaN."""
    tree = cKDTree(centre_xy)

    def at(e, n):
        d, i = tree.query(np.column_stack([np.ravel(e), np.ravel(n)]), distance_upper_bound=half_m + ROAD_PAD_M)
        return np.where(np.isfinite(d), np.append(z, np.nan)[i], np.nan).reshape(np.shape(e))

    return at


def trunk_colliders(xy: np.ndarray, ground: np.ndarray, radius: np.ndarray, edge_m: np.ndarray,
                    station_m: np.ndarray, frame: LocalFrame, mesh: str = TRUNK_MESH) -> list[Mesh]:
    """Invisible walls for the trunks a car can reach: within TRUNK_REACH_M of the road edge, MIN_TRUNK_M thick
    or more.

    Each trunk is a TRUNK_SIDES-sided prism with its corners on the drawn trunk's circle (`radius`), from
    TRUNK_COLLIDER below to above the ground. Faces are wound outwards, as the house walls are (they stop cars
    one-sided); there are no caps, since a car meets a trunk from the side. Trunks are grouped by station into
    `1WALL_TRUNK_###` meshes, split under the vertex limit. The name makes them solid, like the other
    invisible walls.
    """
    keep = (edge_m <= TRUNK_REACH_M) & (2 * radius >= MIN_TRUNK_M) & np.isfinite(ground)
    xy, ground, radius = xy[keep], ground[keep], radius[keep]
    chunk = (np.asarray(station_m)[keep] // TRUNK_CHUNK_M).astype(int)
    per_mesh = MAX_VERTICES // (2 * TRUNK_SIDES)
    out = []
    for k in np.unique(chunk):
        idx = np.flatnonzero(chunk == k)
        starts = range(0, len(idx), per_mesh)
        for p, start in enumerate(starts):
            sel = idx[start:start + per_mesh]
            name = f"{mesh}_{k:03d}" + (f"_{p}" if len(starts) > 1 else "")
            out.append(_prisms(name, xy[sel], ground[sel], radius[sel], frame))
    return out


def stand_trunks(meshes: list[Mesh], ground) -> tuple[list[Mesh], int]:
    """`meshes` with each trunk's collider stood on the ground as built, and how many moved by over MOVED_M. `ground`:
    heights (AC y) at AC x/z points, NaN where there's none, whose trunks stay as they are. The scenery stage stands
    trees on the height data, and the mesh stage, which runs beside it, may raise a road's bank over that or cut into
    it: a trunk left where it was is buried, for a car to drive over, or hangs in the air."""
    out, moved = [], 0
    for m in meshes:
        if not m.name.startswith(TRUNK_MESH) or not len(m.triangles):
            out.append(m)
            continue
        pos = np.asarray(m.positions, float).reshape(-1, 2 * TRUNK_SIDES, 3)
        by = ground(pos[:, :, [0, 2]].mean(axis=1)) + TRUNK_COLLIDER[0] - pos[:, :, 1].min(axis=1)
        by = np.where(np.isfinite(by), by, 0.0)
        moved += int((np.abs(by) > MOVED_M).sum())
        pos = pos.copy()
        pos[:, :, 1] += by[:, None]
        out.append(replace(m, positions=pos.reshape(-1, 3).astype(np.asarray(m.positions).dtype)))
    return out, moved


def _prisms(name: str, xy: np.ndarray, ground: np.ndarray, radius: np.ndarray, frame: LocalFrame) -> Mesh:
    n, s = len(xy), TRUNK_SIDES
    theta = np.arange(s) * 2 * np.pi / s
    ring = np.column_stack([np.cos(theta), np.sin(theta)])  # east, north
    corner = xy[:, None, :] + radius[:, None, None] * ring[None]
    lo = np.repeat((ground + TRUNK_COLLIDER[0])[:, None], s, axis=1)
    hi = np.repeat((ground + TRUNK_COLLIDER[1])[:, None], s, axis=1)
    # Per trunk: the bottom ring, then the top ring.
    pos = np.concatenate([frame.to_ac(corner[..., 0], corner[..., 1], lo),
                          frame.to_ac(corner[..., 0], corner[..., 1], hi)], axis=1).reshape(-1, 3)
    out_dir = np.column_stack([ring[:, 0], np.zeros(s), -ring[:, 1]])  # horizontal, in AC axes
    nrm = np.tile(np.vstack([out_dir, out_dir]), (n, 1))
    uv = np.tile(np.column_stack([np.r_[theta, theta] / (2 * np.pi), np.r_[np.ones(s), np.zeros(s)]]), (n, 1))
    j = np.arange(s)
    j1 = (j + 1) % s
    sides = np.concatenate([np.column_stack([j, j1, s + j1]), np.column_stack([j, s + j1, s + j])])
    tri = (sides[None] + (np.arange(n) * 2 * s)[:, None, None]).reshape(-1, 3).astype(np.int64)
    p0, p1, p2 = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
    flip = (np.cross(p1 - p0, p2 - p0) * nrm[tri].mean(axis=1)).sum(axis=1) < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    return Mesh(name, "walls", pos.astype(np.float32), nrm.astype(np.float32), uv.astype(np.float32), tri,
                renderable=False)


# -- buildings ---------------------------------------------------------------
# Drawn by `core.buildings`; these keep the scenery's own names for them.

def select_buildings(polys: list, centre_xy: np.ndarray, road_clear: shapely.Geometry,
                     reach: float = BUILDING_REACH_M) -> list:
    """The footprints to draw (`buildings.select`): polygons in, polygons out; `buildings.Building`s in, `Building`s
    out, each with its block's coverage."""
    records = [p if isinstance(p, buildings.Building) else buildings.Building(p) for p in polys]
    kept = buildings.select(records, centre_xy, road_clear, reach)
    if polys and not isinstance(polys[0], buildings.Building):
        return [b.poly for b in kept]
    return kept


def building_meshes(polys: list, dem_sample, frame: LocalFrame, rng: np.random.Generator,
                    keep: np.ndarray | None = None, summary: dict | None = None,
                    centre_xy: np.ndarray | None = None, drawn_ground=None, boards: list | tuple = (),
                    doors: dict | None = None, solar: float = 0.0, style=None) -> list[Mesh]:
    """Walls, roofs and colliders for the footprints (`buildings.building_meshes`). Those `keep` marks False aren't
    built, but take their random draws all the same, so every other building (and everything drawn from `rng` after
    them) is exactly as it would be."""
    records = [p if isinstance(p, buildings.Building) else buildings.Building(p) for p in polys]
    return buildings.building_meshes(records, dem_sample, frame, rng, keep=keep, summary=summary,
                                     centre_xy=centre_xy, drawn_ground=drawn_ground, boards=boards, doors=doors, solar=solar,
                                     style=style)
