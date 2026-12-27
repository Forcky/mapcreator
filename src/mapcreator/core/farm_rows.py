"""Vineyards, orchards, berry farms and standing crops beside the road, in rows.

The maps say what a paddock grows (`kind_of`), never where its rows stand. So the rows are estimates, and
ATTRIBUTION.txt says so (`NOTE`):
- **Direction:** along the paddock's longest edges (`direction`), as rows usually run, to turn a tractor less often.
- **Spacing and height** (`SPECS`): published figures where there are some. Cherries at the Tasmanian Institute of
  Agriculture stand 0.9 to 1.8 m apart in rows 3.2 to 4.8 m apart (its 2022 training systems trial); intensive apple
  trees are 3 to 3.5 m tall (APAL). A vineyard's 2.25 x 1.5 m is from a trial in Richard Smart's pinot noir
  masterclass (AWRI). The rest are ordinary commercial spacings, taken as typical.
- **What a cropping paddock grows** (`_crop`): the map seldom says and it changes every year, so each paddock is ripe
  cereal, a green crop or stubble by a draw of its own, the same in every build.

**Three ways of drawing them, all cheap:**
- *Vines, berries and standing crops* are upright strips with cut-out textures, in the KN5 (`build`). A vine row near the
  road is five strips (its posts and trunks, a face each side and a top); past NEAR_M it's one. A crop has rows only
  within CROP_REACH_M: from there on, its ground's own colour carries it.
- *Orchard trees* are Tree FX models like every other tree within FRONT_M of the road (`trees`), the first rows or two.
  Behind them each row is a strip too, with cards across it up to CARDS_M so it shows end on. In game a whole orchard of
  Tree FX models, 2,700 a kilometre, cost 14% of the frame rate.
- *The ground* under a crop is a class of its own (`core.grass`: `crop`, `crop_green`).

**Kept clear:** the road by ROAD_CLEAR_M, all that the trees keep off (side roads, driveways, buildings), a headland
inside the paddock's edge, and, once they're built, water, every road, and the paddock fences: nothing stands on the
road's side of a fence (`beyond_fences`).

**Solid:** the orchard's trunks, as any tree's, and the strainer post at each end of a vine row where a car can reach
it. The vines, the wire, the thin posts along a row and the crops give way, as the paddock fences do.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from mapcreator.core import fences, scenery
from mapcreator.core.ferns import kilometre_budgets
from mapcreator.core.scene import MAX_VERTICES, LocalFrame, Material, Mesh
from mapcreator.core.sprites import solid_fill

NOTE = ("The rows of vines, fruit trees and crops are estimates: the map data above says what each paddock grows,",
        "not which way its rows run or how far apart they are. What a cropping paddock holds this year is made up.")

VINES, BERRIES, ORCHARD, OLIVES, NUTS, CITRUS = "vines", "berries", "orchard", "olives", "nuts", "citrus"
CEREAL, GREEN, STUBBLE = "cereal", "green_crop", "stubble"
CROPS = (CEREAL, GREEN, STUBBLE)


@dataclass(frozen=True)
class Spec:
    spacing_m: float  # between rows
    height_m: float
    headland_m: float  # bare inside the paddock's edge
    along_m: float = 0.0  # between trees in a row; 0 for a continuous one
    model: str = ""  # the Tree FX model of its trees


SPECS = {
    VINES: Spec(2.5, 1.9, 5.0),
    BERRIES: Spec(3.0, 1.6, 4.0),
    ORCHARD: Spec(4.5, 3.4, 5.0, 1.8, "orchard_tree"),
    OLIVES: Spec(7.0, 4.5, 5.0, 5.0, "tea_tree"),
    NUTS: Spec(8.0, 8.0, 5.0, 7.0, "deciduous_small"),
    CITRUS: Spec(6.0, 3.6, 5.0, 3.0, "orchard_evergreen"),
    CEREAL: Spec(1.2, 0.8, 2.0),
    GREEN: Spec(1.6, 0.55, 2.0),
}
TREES = tuple(k for k, s in SPECS.items() if s.along_m)
STRIPS = tuple(SPECS)

REACH_M = 300.0  # from the centreline: vines and orchards
CROP_REACH_M = 45.0
NEAR_M = 60.0  # a vine or berry row in full up to here
FRONT_M = 21.0  # an orchard's trees are Tree FX models up to here from the centreline, and strips from there on
CARDS_M = 60.0  # an orchard's strips have cards across them up to here
SPARSE_M = 120.0  # and from here on every second row is left out
MAX_TREES_PER_KM = 3000.0
ROAD_CLEAR_M = 6.0  # beyond the road's edge
MIN_AREA_M2 = 1500.0
MIN_ROW_M = 10.0
CELL_M = 6.0  # a strip's length: a texture's repeat, and a vine row's post spacing
TRUNK_CLEAR_M = 2.0  # from a tree that's really there
KEEP_OVER_M = {VINES: 5.0, BERRIES: 5.0}  # a mapped crown lower than this in the paddock is its own crop or netting
KEEP_TREES_OVER_M = 7.0  # the same in an orchard
FENCE_CLEAR_M = 2.5
FENCE_NEAR_M = 30.0
MAX_GRADE = 0.6  # along a strip
FOLLOW_M = 0.06  # a strip's middle to the ground; less than SINK_M, so no daylight shows
CUTS = 4  # in half at most, over a hollow or a hump
CHUNK_M = 250.0


def kind_of(alum: int, commodity: str = "", seed: int = 0) -> str | None:
    """What an ALUM version 8 code (and the commodity, where the map gives one) has growing in rows; None for the
    rest: hay and pasture, vegetables under glass, flowers, turf, strawberries on the ground, and hops, which climb
    5 m and look like none of these."""
    c = commodity.strip().lower()
    group, use = alum // 10, alum % 10
    if group in (34, 44):  # perennial horticulture
        if "grape" in c or (c in ("", "unknown") and use in (4, 9)):
            return VINES
        if "pineapple" in c or "prickly" in c:
            return None
        if "olive" in c:
            return OLIVES
        if any(w in c for w in ("walnut", "almond", "hazelnut", "pecan", "chestnut", "macadamia", "pistachio")):
            return NUTS
        if any(w in c for w in ("citrus", "orange", "lemon", "mandarin", "avocado", "mango", "lychee")):
            return CITRUS
        if any(w in c for w in ("blueberr", "raspberr", "blackberr", "currant")):
            return BERRIES
        if any(w in c for w in ("apple", "pear", "cherr", "apricot", "peach", "plum", "nectarine", "cider")):
            return ORCHARD
        if c not in ("", "unknown"):
            return None
        return {0: ORCHARD, 1: ORCHARD, 2: OLIVES, 3: NUTS, 5: BERRIES, 8: CITRUS}.get(use)
    if group in (33, 43):
        if use in (2, 3, 5, 6) or "lucerne" in c or "cattle" in c:  # hops and tea, hay, sugar, cotton
            return None
        if use == 1:
            return CEREAL
        if use in (4, 7, 8) or c == "pyrethrum":
            return GREEN
        return _crop(seed, irrigated=group == 43)
    if group in (35, 45) and (use == 3 or c in ("vegetables", "potatoes", "carrots")) and "truffle" not in c:
        return GREEN
    return None


def _crop(seed: int, irrigated: bool) -> str:
    """The made-up crop of a paddock the map calls only cropping. Tasmania's irrigated ones are mostly vegetables,
    poppies and pyrethrum in turn with cereals; the shares are guesses."""
    r = np.random.default_rng(abs(int(seed)) + 17).random()
    if irrigated:
        return GREEN if r < 0.5 else CEREAL if r < 0.8 else STUBBLE
    return CEREAL if r < 0.6 else STUBBLE


@dataclass
class Farm:
    polygon: shapely.Polygon
    kind: str
    credit: object = None  # the source's (`providers.base.Attribution`), where the map has more than one


@dataclass
class FarmMap:
    farms: list[Farm]
    attributions: tuple = ()


# -- the rows ----------------------------------------------------------------------------------------------------------

def direction(poly: shapely.Polygon) -> float:
    """The way its rows run, in radians from east, 0 to pi: along its longest edges. Each edge counts for its length, on
    the angle modulo a right angle, so a block's four sides agree; of the two ways that leaves, the longer."""
    d = np.diff(shapely.get_coordinates(shapely.simplify(poly.exterior, 5.0)), axis=0)
    length, a = np.hypot(*d.T), np.arctan2(d[:, 1], d[:, 0])
    a0 = float(np.angle((length ** 2 * np.exp(4j * a)).sum()) / 4)
    p = shapely.get_coordinates(poly.exterior)
    across = [np.ptp(p @ [np.cos(t), np.sin(t)]) for t in (a0, a0 + np.pi / 2)]
    return float((a0 if across[0] >= across[1] else a0 + np.pi / 2) % np.pi)


def _pieces(farm: Farm, region: shapely.Geometry, spacing: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The rows' straight pieces inside `region`: along and across unit vectors as a (2, 2) array, each piece's offset
    across, and its (from, to) along. The rows are laid out on the paddock itself, so what's cut out of it never moves
    them."""
    t = direction(farm.polygon)
    axes = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    corners = shapely.get_coordinates(farm.polygon.exterior) @ axes.T
    (lo_a, lo_b), (hi_a, hi_b) = corners.min(axis=0), corners.max(axis=0)
    offs = np.arange(lo_b + spacing / 2, hi_b, spacing)
    inside = shapely.get_coordinates(region) @ axes[1]
    offs = offs[(offs > inside.min()) & (offs < inside.max())]
    if not len(offs):
        return axes, np.zeros(0), np.zeros((0, 2))
    ends = np.stack([np.column_stack([np.full(len(offs), a), offs]) for a in (lo_a - 1, hi_a + 1)], axis=1) @ axes
    shapely.prepare(region)
    cut = shapely.intersection(shapely.linestrings(ends), region)
    parts, row = shapely.get_parts(cut, return_index=True)
    # A row that misses the region (one between the two halves of a split paddock) is an empty line, not nothing.
    line = (shapely.get_type_id(parts) == 1) & ~shapely.is_empty(parts)
    parts, row = parts[line], row[line]
    if not len(parts):
        return axes, np.zeros(0), np.zeros((0, 2))
    span = np.stack([shapely.get_coordinates(shapely.get_point(parts, k)) @ axes[0] for k in (0, -1)], axis=1)
    span.sort(axis=1)
    keep = np.diff(span, axis=1)[:, 0] >= MIN_ROW_M
    return axes, offs[row[keep]], span[keep]


@dataclass
class Rows:
    """The strips' lengths of one kind, before they're stood on the ground."""

    a: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # (n, 2) region CRS
    b: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    u: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # metres along the row at each
    near: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))

    def __len__(self) -> int:
        return len(self.near)

    def subset(self, keep: np.ndarray) -> Rows:
        return Rows(self.a[keep], self.b[keep], self.u[keep], self.near[keep])


def _join(parts: list[Rows]) -> Rows:
    return Rows(*(np.concatenate([getattr(p, k) for p in parts]) for k in ("a", "b", "u", "near"))) if parts else Rows()


def _region(farm: Farm, spec: Spec, reach: shapely.Geometry, blocked: shapely.Geometry | None) -> shapely.Geometry:
    region = shapely.intersection(farm.polygon.buffer(-spec.headland_m), reach)
    return shapely.difference(region, blocked) if blocked is not None and not region.is_empty else region


def within_reach(farms: list[Farm], centre_xy: np.ndarray) -> bool:
    """Whether any of them is large and near enough for `strips` or `trees` to draw something on, if nothing's in the
    way there."""
    line = shapely.LineString(centre_xy)
    return any(f.kind in SPECS and f.polygon.area >= MIN_AREA_M2 and shapely.dwithin(line, f.polygon, REACH_M)
               for f in farms)


def strips(farms: list[Farm], centre_xy: np.ndarray, blocked: shapely.Geometry | None,
           trunks_xy: np.ndarray) -> dict[str, Rows]:
    """The vine, berry and crop rows by kind, and the orchards' past FRONT_M, in lengths of CELL_M (twice that past
    NEAR_M), clear of `blocked` and of the trees really standing there (`trunks_xy`)."""
    line = shapely.LineString(centre_xy)
    reach = {k: line.buffer(CROP_REACH_M if k in CROPS else REACH_M) for k in STRIPS}
    road = cKDTree(centre_xy)
    trunks = cKDTree(trunks_xy) if len(trunks_xy) else None
    out: dict[str, list[Rows]] = {}
    for farm in farms:
        spec = SPECS.get(farm.kind)
        if spec is None or farm.polygon.area < MIN_AREA_M2:
            continue
        region = _region(farm, spec, reach[farm.kind], blocked)
        if region.is_empty:
            continue
        axes, off, span = _pieces(farm, region, spec.spacing_m)
        if not len(off):
            continue
        # Cut each piece at the multiples of CELL_M along the row, so the texture's posts stand in line across rows.
        first, last = np.floor(span[:, 0] / CELL_M + 1e-6), np.ceil(span[:, 1] / CELL_M - 1e-6)
        n = (last - first).astype(int)
        row = np.repeat(np.arange(len(off)), n)
        k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + first[row]
        t = np.column_stack([np.maximum(k * CELL_M, span[row, 0]), np.minimum((k + 1) * CELL_M, span[row, 1])])
        mid = np.column_stack([t.mean(axis=1), off[row]]) @ axes
        d = road.query(mid)[0]
        near = d <= (CARDS_M if spec.along_m else NEAR_M)
        ok = d > FRONT_M if spec.along_m else np.ones(len(t), bool)
        if trunks is not None:
            ok &= trunks.query(mid, distance_upper_bound=CELL_M / 2 + TRUNK_CLEAR_M)[0] > CELL_M / 2 + TRUNK_CLEAR_M
        # Past NEAR_M, or for a crop or an orchard, each even cell takes in the odd one after it.
        if spec.along_m:
            order = np.round((off[row] - off.min()) / spec.spacing_m).astype(int)
            ok &= (d <= SPARSE_M) | (order % 2 == 0)
        single = near & (farm.kind in FULL_NEAR)
        joins = np.zeros(len(t), bool)
        joins[:-1] = (ok & ~single)[:-1] & (ok & ~single)[1:] & (row[:-1] == row[1:]) & (k[:-1] % 2 == 0)
        t[:-1, 1] = np.where(joins[:-1], t[1:, 1], t[:-1, 1])
        ok[1:] &= ~joins[:-1]
        t, row, near = t[ok], row[ok], near[ok]
        ends = [np.column_stack([t[:, i], off[row]]) @ axes for i in (0, 1)]
        out.setdefault(farm.kind, []).append(Rows(ends[0], ends[1], t, near))
    return {k: _join(v) for k, v in out.items()}


@dataclass
class Orchard:
    xy: np.ndarray
    height: np.ndarray
    width: np.ndarray  # how much wider than its height gives it
    kind: np.ndarray

    def __len__(self) -> int:
        return len(self.height)

    def subset(self, keep: np.ndarray) -> Orchard:
        return Orchard(self.xy[keep], self.height[keep], self.width[keep], self.kind[keep])


def trees(farms: list[Farm], centre_xy: np.ndarray, s: np.ndarray, blocked: shapely.Geometry | None,
          trunks_xy: np.ndarray, rng: np.random.Generator) -> Orchard:
    """The orchards' trees within FRONT_M, in rows, with a few gaps, clear of `blocked` and of the trees really standing
    there. `strips` draws the rest of each row, from the same cut."""
    reach = shapely.LineString(centre_xy).buffer(FRONT_M + CELL_M)
    xy, height, width, kind = [np.zeros((0, 2))], [np.zeros(0)], [np.zeros(0)], [np.zeros(0, object)]
    road = cKDTree(centre_xy)
    for farm in farms:
        spec = SPECS.get(farm.kind)
        if spec is None or not spec.along_m or farm.polygon.area < MIN_AREA_M2:
            continue
        region = _region(farm, spec, reach, blocked)
        if region.is_empty:
            continue
        axes, off, span = _pieces(farm, region, spec.spacing_m)
        first = np.ceil(span[:, 0] / spec.along_m)
        n = np.maximum(np.floor(span[:, 1] / spec.along_m) - first + 1, 0).astype(int)
        row = np.repeat(np.arange(len(off)), n)
        k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + first[row]
        p = np.column_stack([k * spec.along_m, off[row]]) + rng.normal(0.0, 0.08, (len(k), 2))
        p = p @ axes
        cell = np.floor(k * spec.along_m / CELL_M + 1e-6) * CELL_M
        mid = np.column_stack([(np.maximum(cell, span[row, 0]) + np.minimum(cell + CELL_M, span[row, 1])) / 2, off[row]])
        front = road.query(mid @ axes)[0] <= FRONT_M if len(p) else np.zeros(0, bool)
        keep = (rng.random(len(p)) > 0.03) & front
        h = spec.height_m * np.clip(rng.normal(1.0, 0.08, len(p)), 0.75, 1.25)
        w = np.clip(rng.normal(1.0, 0.08, len(p)), 0.8, 1.2)
        xy.append(p[keep])
        height.append(h[keep])
        width.append(w[keep])
        kind.append(np.full(int(keep.sum()), farm.kind, dtype=object))
    out = Orchard(np.concatenate(xy), np.concatenate(height), np.concatenate(width), np.concatenate(kind))
    if len(out) and len(trunks_xy):
        out = out.subset(cKDTree(trunks_xy).query(out.xy)[0] > TRUNK_CLEAR_M)
    if not len(out):
        return out
    d = road.query(out.xy)[0]
    stays = np.ones(len(out), bool)
    for mine, budget in kilometre_budgets(out.xy, centre_xy, s, MAX_TREES_PER_KM):
        stays[mine[np.argsort(d[mine])[budget:]]] = False
    return out.subset(stays)


def own_crowns(farms: list[Farm], xy: np.ndarray, height: np.ndarray, real) -> np.ndarray:
    """Which of the trees already placed stand for a farm's own rows, so go: in a vineyard, berry farm or orchard, those
    too low to be anything else where they're `real` crowns, from a canopy model or a state's map of its trees, and all of
    them where they're only guesses from tree cover. `real` is one answer for them all, or one each."""
    out = np.zeros(len(xy), bool)
    planted = [f for f in farms if f.kind in SPECS and f.kind not in CROPS and f.polygon.area >= MIN_AREA_M2]
    if not planted or not len(xy):
        return out
    pt, fa = shapely.STRtree(shapely.points(xy)).query([f.polygon for f in planted], predicate="intersects")[::-1]
    limit = np.array([KEEP_OVER_M.get(f.kind, KEEP_TREES_OVER_M) for f in planted])
    out[pt[(height[pt] < limit[fa]) | ~np.broadcast_to(real, len(xy))[pt]]] = True
    return out


def beyond_fences(xy: np.ndarray, lines: list[np.ndarray], centre_xy: np.ndarray) -> np.ndarray:
    """Whether each point is clear of the paddock fences: not within FENCE_CLEAR_M of one, nor nearer the road than the
    fence beside it (within FENCE_NEAR_M), which would put it in the road reserve."""
    if not lines or not len(xy):
        return np.ones(len(xy), bool)
    tree = shapely.STRtree([shapely.LineString(v) for v in lines])
    pts = shapely.points(xy)
    (pi, li), d = tree.query_nearest(pts, max_distance=FENCE_NEAR_M, return_distance=True, all_matches=False)
    ok = np.ones(len(xy), bool)
    near = tree.geometries[li]
    foot = shapely.get_coordinates(shapely.line_interpolate_point(near, shapely.line_locate_point(near, pts[pi])))
    road = cKDTree(centre_xy)
    ok[pi] = (d > FENCE_CLEAR_M) & (road.query(xy[pi])[0] > road.query(foot)[0])
    return ok


# -- the strips ----------------------------------------------------------------------------------------------------------

ROW_MATERIAL, CROP_MATERIAL, POST_MATERIAL = "farm_rows", "farm_crops", "farm_posts"
ORCHARD_MATERIAL = "farm_orchards"
KN5_PROPERTIES = {"ksAmbient": 0.42, "ksDiffuse": 0.42, "ksSpecular": 0.0, "ksSpecularEXP": 1.0}
# Matched to the Tree FX models in front, whose crowns shade themselves: at 0.42 the rows were twice as bright in game.
ORCHARD_PROPERTIES = {"ksAmbient": 0.2, "ksDiffuse": 0.22, "ksSpecular": 0.0, "ksSpecularEXP": 1.0}
PREFIX = "FARM"  # FARM_VINES_###, ...; none is solid
POST_COLLIDER = f"{scenery.TRUNK_MESH}_V"
POST_TOP_M, POST_R = 1.75, 0.075
POST_REACH_M = 60.0  # end posts are drawn in the round up to here
PX = 1024
# Each texture's bands: (top, bottom) in pixels; a strip repeats every CELL_M along it.
ROW_PX, CROP_PX, ORCHARD_PX = 1024, 512, 512
BANDS = {"vine_row": (16, 416), "vine_face": (440, 660), "vine_top": (684, 764), "berry": (788, 1016),
         "cereal": (8, 248), "green": (272, 504), "orchard": (8, 504)}


@dataclass(frozen=True)
class Strip:
    band: str
    low_m: float
    high_m: float
    off_m: float = 0.0  # to the row's left; its face looks that way, and 0 shows both


FACE_M = 0.01
FULL = {
    VINES: (Strip("vine_row", 0.0, 1.9), Strip("vine_face", 0.75, 1.85, 0.22), Strip("vine_face", 0.75, 1.85, -0.22)),
    BERRIES: (Strip("berry", 0.0, 1.6), Strip("berry", 0.0, 1.45, 0.4), Strip("berry", 0.0, 1.45, -0.4)),
    CEREAL: (Strip("cereal", 0.0, 0.8),),
    GREEN: (Strip("green", 0.0, 0.55),),
    # A side each, so the one away from the sun is darker, as the trees are.
    **{k: (Strip("orchard", 0.0, SPECS[k].height_m, FACE_M), Strip("orchard", 0.0, SPECS[k].height_m, -FACE_M))
       for k in TREES},
}
FULL_NEAR = (VINES, BERRIES)  # drawn in full up to NEAR_M; the rest have one strip at any distance
ORCHARD_TREES = 3  # in the orchard texture's CELL_M
TOPS = {VINES: ("vine_top", 1.78, 0.3)}  # band, height, half width
SINK_M = 0.08  # below the ground at both ends, so a hollow between them shows no daylight


def _strip_geometry(rows: Rows, za: np.ndarray, zb: np.ndarray, across: np.ndarray, st: Strip, px: int):
    """One strip along every length of row, as (positions e/n/h, normals, uv, triangles)."""
    top, bottom = BANDS[st.band]
    n = len(rows)
    shift = across * st.off_m
    low = st.low_m - (SINK_M if st.low_m == 0 else 0.0)
    pos = np.stack([np.column_stack([xy + shift, z + h]) for xy, z, h in
                    ((rows.a, za, low), (rows.b, zb, low), (rows.b, zb, st.high_m), (rows.a, za, st.high_m))], axis=1)
    nrm = np.column_stack([across * np.sign(st.off_m), np.full(n, 0.7)])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    v = np.array([bottom, bottom, top, top]) / px
    u = rows.u[:, [0, 1, 1, 0]] / CELL_M
    u = u - np.floor(u[:, :1])
    uv = np.stack([u, np.broadcast_to(v, (n, 4))], axis=2)
    # Seen from the row's left (`across`), a, b runs right to left.
    left = np.array([[1, 0, 3], [1, 3, 2]])
    quad = left if st.off_m > 0 else left[:, ::-1] if st.off_m < 0 else np.vstack([left, left[:, ::-1]])
    return pos, np.repeat(nrm[:, None], 4, axis=1), uv, quad


def _top_geometry(rows: Rows, za, zb, across, band: str, height: float, half: float, px: int):
    top, bottom = BANDS[band]
    n = len(rows)
    pos = np.stack([np.column_stack([xy + across * o, z + height]) for xy, z, o in
                    ((rows.a, za, -half), (rows.b, zb, -half), (rows.b, zb, half), (rows.a, za, half))], axis=1)
    u = rows.u[:, [0, 1, 1, 0]] / CELL_M
    uv = np.stack([u - np.floor(u[:, :1]), np.broadcast_to(np.array([bottom, bottom, top, top]) / px, (n, 4))], axis=2)
    return pos, np.tile([0.0, 0.0, 1.0], (n, 4, 1)), uv, np.array([[0, 1, 2], [0, 2, 3]])


def _cards_across(rows: Rows, za, zb, along, kind: str, ground: Callable) -> list[tuple]:
    """A tree's own card across an orchard's row, at a quarter and three quarters of each length, each end on the
    ground (or level with its row, where there's none)."""
    height, half, out = SPECS[kind].height_m, CELL_M / ORCHARD_TREES / 2 * SPECS[kind].height_m / 3.4, []
    across = np.column_stack([-along[:, 1], along[:, 0]])
    for f in (0.25, 0.75):
        mid, z = rows.a + f * (rows.b - rows.a), za + f * (zb - za)
        card = Rows(mid - half * across, mid + half * across, np.tile([0.0, CELL_M / ORCHARD_TREES], (len(rows), 1)),
                    rows.near)
        ends = [np.asarray(ground(*p.T), float) for p in (card.a, card.b)]
        zl, zr = (np.where(np.abs(e - z) <= MAX_GRADE * half, e, z) for e in ends)
        out += [_strip_geometry(card, zl, zr, -along, Strip("orchard", 0.0, height, side), ORCHARD_PX)
                for side in (FACE_M, -FACE_M)]
    return out


def _meshes(name: str, material: str, parts: list, chunk: np.ndarray, frame: LocalFrame, shadows: bool) -> list[Mesh]:
    """Quads (n of each part, in the same order) as meshes, a CHUNK_M of road each, split under the vertex limit."""
    out = []
    per = MAX_VERTICES // (4 * len(parts))
    for k in np.unique(chunk):
        mine = np.flatnonzero(chunk == k)
        for piece, at in enumerate(range(0, len(mine), per)):
            sel = mine[at:at + per]
            pos = np.concatenate([p[0][sel].reshape(-1, 3) for p in parts])
            nrm = np.concatenate([p[1][sel].reshape(-1, 3) for p in parts])
            uv = np.concatenate([p[2][sel].reshape(-1, 2) for p in parts])
            tri = np.concatenate([(p[3][None] + 4 * (np.arange(len(sel)) + i * len(sel))[:, None, None]).reshape(-1, 3)
                                  for i, p in enumerate(parts)])
            ac = np.column_stack([nrm[:, 0], nrm[:, 2], -nrm[:, 1]])
            out.append(Mesh(f"{name}_{k:03d}" + (f"_{piece}" if piece else ""), material,
                            frame.to_ac(pos[:, 0], pos[:, 1], pos[:, 2]).astype(np.float32), ac.astype(np.float32),
                            uv.astype(np.float32), tri.astype(np.int64), cast_shadows=shadows))
    return out


@dataclass
class Built:
    meshes: list[Mesh]
    stats: dict

    @property
    def materials(self) -> dict[str, Material]:
        used = {m.material for m in self.meshes}
        every = {ROW_MATERIAL: Material(ROW_MATERIAL, ROW_MATERIAL, kind="alpha_test", properties=dict(KN5_PROPERTIES)),
                 CROP_MATERIAL: Material(CROP_MATERIAL, CROP_MATERIAL, kind="alpha_test",
                                         properties=dict(KN5_PROPERTIES)),
                 ORCHARD_MATERIAL: Material(ORCHARD_MATERIAL, ORCHARD_MATERIAL, kind="alpha_test",
                                            properties=dict(ORCHARD_PROPERTIES)),
                 POST_MATERIAL: Material(POST_MATERIAL, POST_MATERIAL, properties=dict(fences.KN5_PROPERTIES))}
        return {k: v for k, v in every.items() if k in used}

    @property
    def textures(self) -> dict[str, Image.Image]:
        draw = {ROW_MATERIAL: row_texture, CROP_MATERIAL: crop_texture, ORCHARD_MATERIAL: orchard_texture,
                POST_MATERIAL: fences.atlas}
        return {k: draw[k]() for k in self.materials}


def _follow(rows: Rows, ground: Callable) -> Rows:
    """`rows` with each length over a hollow or a hump cut in half, and again, until it's within FOLLOW_M of the ground at
    its middle and quarters, so none hangs or is buried. One that leaves the ground there is cut too, and `build` drops
    the half."""
    done = []
    for _ in range(CUTS):
        mid, za, zb = (rows.a + rows.b) / 2, ground(*rows.a.T), ground(*rows.b.T)
        off = np.zeros(len(rows), bool)
        for f in (0.25, 0.5, 0.75):
            off |= ~(np.abs(ground(*(rows.a + f * (rows.b - rows.a)).T) - (za + f * (zb - za))) <= FOLLOW_M)
        off &= np.isfinite(za + zb)
        done.append(rows.subset(~off))
        rows, mid = rows.subset(off), mid[off]
        if not len(rows):
            break
        u = rows.u.mean(axis=1)
        rows = _join([Rows(rows.a, mid, np.column_stack([rows.u[:, 0], u]), rows.near),
                      Rows(mid, rows.b, np.column_stack([u, rows.u[:, 1]]), rows.near)])
    return _join([*done, rows])


def build(planned: dict[str, Rows], c, sec, frame: LocalFrame, ground: Callable, *, clear: Callable | None = None,
          water: Callable | None = None) -> Built:
    """The strips on the ground as built (`ground`: its height at points, NaN on a road or where there's none), with the
    vine rows' end posts and their colliders. A length goes where either end is off the ground, in `water` (finite
    there) or not `clear` (`beyond_fences`)."""
    centre, s = np.asarray(c["xy"], float), np.asarray(c["s"], float)
    road = cKDTree(centre)
    meshes, stats = [], {}
    for kind in STRIPS:
        rows = planned.get(kind)
        if rows is None or not len(rows):
            continue
        rows = _follow(rows, ground)
        ends = np.concatenate([rows.a, rows.b])
        z = np.asarray(ground(ends[:, 0], ends[:, 1]), float)
        ok = np.isfinite(z)
        if clear is not None:
            ok &= clear(ends)
        if water is not None:
            ok &= ~np.isfinite(water(ends[:, 0], ends[:, 1]))
        za, zb = np.split(z, 2)
        length = np.hypot(*(rows.b - rows.a).T)
        ok = ok[:len(rows)] & ok[len(rows):]
        ok[ok] = np.abs(zb - za)[ok] <= MAX_GRADE * length[ok]
        rows, za, zb = rows.subset(ok), za[ok], zb[ok]
        if not len(rows):
            continue
        along = (rows.b - rows.a) / np.maximum(np.hypot(*(rows.b - rows.a).T), 1e-9)[:, None]
        across = np.column_stack([-along[:, 1], along[:, 0]])
        chunk = (s[road.query((rows.a + rows.b) / 2)[1]] // CHUNK_M).astype(int)
        material, px = ((CROP_MATERIAL, CROP_PX) if kind in CROPS else (ORCHARD_MATERIAL, ORCHARD_PX) if kind in TREES
                        else (ROW_MATERIAL, ROW_PX))
        before = len(meshes)
        for near in (True, False) if kind not in CROPS else (None,):
            mine = np.ones(len(rows), bool) if near is None else rows.near == near
            if not mine.any():
                continue
            r, a, b, x = rows.subset(mine), za[mine], zb[mine], across[mine]
            parts = [_strip_geometry(r, a, b, x, st, px) for st in (FULL[kind] if near or kind in TREES else FULL[kind][:1])]
            if near and kind in TREES:
                parts += _cards_across(r, a, b, along[mine], kind, ground)
            if near and kind in TOPS:
                parts.append(_top_geometry(r, a, b, x, *TOPS[kind], px))
            tag = f"{PREFIX}_{kind.upper()}" + ("" if near is not False else "_FAR")
            meshes += _meshes(tag, material, parts, chunk[mine], frame, shadows=bool(near) and kind in FULL_NEAR)
        stats[kind] = {"rows_km": round(float(np.hypot(*(rows.b - rows.a).T).sum()) / 1000, 2),
                       "triangles": int(sum(len(m.triangles) for m in meshes[before:]))}
        if kind == VINES:
            posts, solid = _end_posts(rows, za, zb, c, sec, frame)
            meshes += posts + solid
            stats[kind]["end_posts_solid"] = sum(len(m.positions) for m in solid) // (2 * scenery.TRUNK_SIDES)
    return Built(meshes, stats)


def _end_posts(rows: Rows, za, zb, c, sec, frame: LocalFrame) -> tuple[list[Mesh], list[Mesh]]:
    """The strainer post at each end of each vine row near the road, and the colliders of those a car can reach."""
    xy, z = np.concatenate([rows.a, rows.b]), np.concatenate([za, zb])
    joined = cKDTree(xy).query(xy, k=2)[0][:, 1] < 0.05 if len(xy) > 1 else np.zeros(len(xy), bool)
    xy, z = xy[~joined], z[~joined]
    edge, station = scenery.edge_distance(xy, c["xy"], c["heading"], sec["half_left"], sec["half_right"])
    keep = edge <= POST_REACH_M
    xy, z, edge, station = xy[keep], z[keep], edge[keep], station[keep]
    if not len(xy):
        return [], []
    at = np.asarray(c["s"], float)[station]
    chunk = (at // CHUNK_M).astype(int)
    drawn = []
    for k in np.unique(chunk):
        m = chunk == k
        geoms = fences._uprights(xy[m], z[m], POST_TOP_M, POST_R, 5, "timber", True)
        drawn += fences.power._meshes(f"{PREFIX}_POSTS_{k:03d}", POST_MATERIAL, True, geoms, frame)
    solid = scenery.trunk_colliders(xy, z, np.full(len(xy), POST_R), edge, at, frame, mesh=POST_COLLIDER)
    return drawn, solid


# -- the textures --------------------------------------------------------------------------------------------------------

def _leaves(img: Image.Image, rng, count: int, box: tuple[float, float, float, float], radius: tuple[float, float],
            colours, edge_px: float = 0.0) -> None:
    """`count` leaves over a box of the image, wrapped round its sides, darkest first. `edge_px`: the ragged top and
    bottom, where they thin out."""
    d = ImageDraw.Draw(img)
    w = img.size[0]
    x0, y0, x1, y1 = box
    shade = np.sort(rng.uniform(0.55, 1.25, count))
    for k in range(count):
        x, r = rng.uniform(x0, x1), rng.uniform(*radius)
        y = float(np.clip(rng.uniform(y0, y1) if not edge_px or rng.random() < 0.85
                          else rng.choice([y0, y1]) + rng.normal(0, edge_px), y0 + r, y1 - r))
        base = np.array(colours[int(rng.integers(len(colours)))]) * shade[k] * rng.uniform(0.93, 1.07, 3)
        colour = tuple(int(v) for v in np.clip(base, 0, 255)) + (255,)
        n = int(rng.integers(5, 8))
        a = np.sort(rng.uniform(0, 2 * np.pi, n))
        rr = r * rng.uniform(0.65, 1.1, n)
        px, py = x + rr * np.cos(a), y + rr * np.sin(a)
        for wrap in (0, -w, w):
            if -2 * r < x + wrap < w + 2 * r:
                d.polygon([(float(i + wrap), float(j)) for i, j in zip(px, py)], fill=colour)


VINE_GREENS = ((92, 118, 52), (78, 104, 46), (108, 130, 62))
BERRY_GREENS = ((74, 98, 58), (88, 108, 66), (64, 86, 50))
ORCHARD_GREENS = ((44, 76, 48), (36, 64, 41), (56, 90, 58))  # `sprites.MYRTLE_CELLS`, bluer to match them in game
CROP_GREENS = ((72, 104, 48), (88, 120, 58), (60, 90, 42))
STRAW = ((206, 178, 112), (190, 160, 96), (218, 194, 134))


def row_texture(seed: int = 41) -> Image.Image:
    """Vines and berries: a vine row's middle (posts, trunks, drip line, foliage), its face, its top, and a berry
    hedge."""
    rng = np.random.default_rng(seed)
    img = Image.new("RGBA", (PX, ROW_PX), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    along = PX / CELL_M
    top, bottom = BANDS["vine_row"]
    up = (bottom - top) / 1.9

    def y(h: float) -> float:
        return bottom - h * up

    for h in (0.5, 1.72):  # the drip line and the top wire
        d.line([(0, y(h)), (PX, y(h))], fill=(58, 56, 54, 255), width=3)
    d.rectangle([PX / 2 - 9, y(1.86), PX / 2 + 9, bottom], fill=(128, 116, 100, 255))
    for k in range(4):  # a vine every 1.5 m
        x = (k + 0.5) * 1.5 * along
        pts = [(x + rng.normal(0, 3.5), y(h)) for h in np.linspace(-0.05, 0.95, 7)]
        d.line(pts, fill=(74, 58, 46, 255), width=10, joint="curve")
    _leaves(img, rng, 1500, (0, y(1.9), PX, y(0.78)), (9, 17), VINE_GREENS, 16)
    t, b = BANDS["vine_face"]
    _leaves(img, rng, 1100, (0, t, PX, b), (9, 17), VINE_GREENS, 14)
    t, b = BANDS["vine_top"]
    _leaves(img, rng, 520, (0, t, PX, b), (9, 16), tuple(tuple(1.12 * v for v in g) for g in VINE_GREENS), 8)
    t, b = BANDS["berry"]
    d = ImageDraw.Draw(img)
    for x in rng.uniform(0, PX, 60):
        d.line([(x, b), (x + rng.normal(0, 26), b - 90)], fill=(96, 72, 56, 255), width=4)
    _leaves(img, rng, 1500, (0, t, PX, b - 26), (7, 13), BERRY_GREENS, 14)
    return solid_fill(img)


def crop_texture(seed: int = 43) -> Image.Image:
    """Standing crops: ripe cereal with its heads, and a low leafy green one."""
    rng = np.random.default_rng(seed)
    img = Image.new("RGBA", (PX, CROP_PX), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    t, b = BANDS["cereal"]
    for _ in range(1500):
        x, lean = rng.uniform(0, PX), rng.normal(0, 12)
        tip = t + 6 + abs(rng.normal(0, 26))
        colour = tuple(int(v) for v in np.clip(np.array(STRAW[int(rng.integers(3))]) * rng.uniform(0.7, 1.1), 0, 255))
        for wrap in (0, -PX, PX):
            d.line([(x + wrap, b), (x + lean + wrap, tip)], fill=colour + (255,), width=3)
            d.line([(x + lean + wrap, tip), (x + 1.25 * lean + wrap, tip + 26)], fill=colour + (255,), width=7)
    t, b = BANDS["green"]
    _leaves(img, rng, 1500, (0, t, PX, b), (9, 18), CROP_GREENS, 18)
    return solid_fill(img)


def orchard_texture(seed: int = 47) -> Image.Image:
    """A row of fruit trees seen from the side: ORCHARD_TREES of them, crowns nearly touching, each on its trunk."""
    rng = np.random.default_rng(seed)
    img = Image.new("RGBA", (PX, ORCHARD_PX), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    top, bottom = BANDS["orchard"]
    up, wide = (bottom - top) / 3.4, PX / ORCHARD_TREES
    for k in range(ORCHARD_TREES):
        x, tone = (k + 0.5) * wide, rng.uniform(0.85, 1.15)
        d.line([(x + rng.normal(0, 4), bottom - h * up) for h in np.linspace(-0.05, 1.7, 6)], fill=(140, 126, 112, 255),
               width=16, joint="curve")
        for h in rng.uniform(0.75, 3.3, 1100):  # a crown widest a third of the way up it, ragged at its edge
            reach = wide * 0.47 * np.interp(h, (0.75, 1.5, 2.4, 3.3), (0.55, 1.0, 0.85, 0.3)) * rng.uniform(0.85, 1.05)
            cx, cy = x + reach * rng.uniform(-1, 1), float(np.clip(bottom - h * up, top + 14, bottom))
            _leaves(img, rng, 1, (cx - 1, cy - 14, cx + 1, cy + 14), (7, 13),
                    np.array(ORCHARD_GREENS) * tone * np.interp(h, (0.75, 3.3), (0.65, 1.25)))  # darker under the crown
    return solid_fill(img)


# -- between the stages ----------------------------------------------------------------------------------------------------

def save(path, planned: dict[str, Rows]) -> None:
    """The rows as planned, for the track stage to build on the ground."""
    np.savez_compressed(path, **{f"{kind}_{k}": getattr(r, k) for kind, r in planned.items() for k in
                                 ("a", "b", "u", "near")})


def load(path) -> dict[str, Rows]:
    with np.load(path) as f:
        return {k: Rows(*(f[f"{k}_{x}"] for x in ("a", "b", "u", "near"))) for k in STRIPS if f"{k}_a" in f}
