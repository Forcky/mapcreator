"""Fences, walls and hedges where they're mapped: round yards, schools, sports grounds and railways, and noise walls
beside freeways.

**What each is** (`settled`). Few say (`providers.osm.barriers`), so the rest are drawn as what's most often there, from
the ones that do (seven cities, 14 Dec 2026). A line with homes beside it over HOME_SHARE of its length is a yard's: a
timber paling or a steel sheet fence, in the state's own share of the two (SHEET_SHARE), 1.8 m high, one look a
line. Elsewhere in a town it's chain link, and in the country post and wire (`core.fences`' own). A yard's fence along the
road with a house FRONT_M behind it is a front fence, and low: in Geelong 7 in 10 of those stand before a house whose
address is that road, against 2 to 4 in 10 nearer the house or further from it. Heights not mapped are the middle of
those that are (HEIGHT_M).

**Where they stand** (`placed`): where they're mapped, within REACH_M of the road's edge. One that runs along the road
nearer than the verge's or the footpath's outer edge is moved out to it, by up to PUSH_M; any other part of a fence there is
left out, as is what crosses a street, a driveway, a railway, water or a building.

**What's drawn** (`build`): a flat-sided fence following the ground, its boards, sheets, bricks or leaves painted on; chain
link, bars, pickets and rails are clear between the bars, seen from both sides. Meshes are cut every CHUNK_M of road and have
a distance past which the game needn't draw them. A car stops at one (`1WALL_FENCE_###`, unseen) within SOLID_M of the
road's edge, except at a post-and-rail fence or anything under SOLID_LEAST_M high. The colours and textures are our own.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import partial

import numpy as np
import shapely
from PIL import Image
from scipy.spatial import cKDTree

from mapcreator.core import decks, fences, scenery
from mapcreator.core.scene import LocalFrame, Material, Mesh
from mapcreator.core.textures import masonry, tileable_noise

FORMAT_VERSION = 1

TIMBER, METAL, SHEET, MESH = "timber", "metal", "sheet", "mesh"
BARS, PICKET, RAILS, WIRE = "bars", "picket", "rails", "wire"
BRICK, STONE, RENDER, NOISE, HEDGE, WALL = "brick", "stone", "render", "noise", "hedge", "wall"
# A field's wall of stones laid with no mortar, and a wall nobody has said more of in a country where most out of town are.
# The second is of a limestone that weathers to honey rather than grey.
DRYSTONE, DRYSTONE_BUFF, FIELD_WALL = "drystone", "drystone_buff", "field_wall"

# -- what they are
HOME_M, HOME_SHARE, HOME_M2 = 15.0, 0.4, (50.0, 600.0)
FRONT_M = (4.0, 12.0)  # behind a front fence, its house
FRONT_REACH_M, PAST_HOUSE_M = 30.0, 8.0  # from the road's middle; how far it goes on past the house it's in front of
ALONG_DEG = 35.0  # a fence nearer the road's own direction than this runs along it
SHEET_SHARE = {"vic": 0.6, "nsw": 0.62, "qld": 0.37, "sa": 0.7, "wa": 0.65, "tas": 0.3, "nt": 0.84, "act": 0.65}
HEIGHT_M = {TIMBER: 1.8, SHEET: 1.8, MESH: 2.0, BARS: 1.8, PICKET: 1.1, RAILS: 1.1, WIRE: 1.2, BRICK: 1.0, STONE: 1.0,
            RENDER: 1.0, NOISE: 4.0, HEDGE: 1.5, DRYSTONE: 1.2, DRYSTONE_BUFF: 1.2}
FRONT_HEIGHT_M = 1.2
LEAST_M, MOST_M = 0.4, 6.0  # a lower or taller one is a slip or not a fence

# -- where they go
REACH_M = 60.0
PUSH_M = 2.5
OUT_M = 0.15  # beyond the verge's or footpath's edge
# A sign stands at the verge's edge too, and a dry stone wall is half a metre thick: at Snake Pass one swallowed the lower
# half of a bend's arrow boards (Dec 2026). So beside a sign the fence goes round behind it, this clear of its edge: as
# far out as it needs within AWAY_M[0] along the road, and back to its own line by AWAY_M[1].
SIGN_CLEAR_M, AWAY_M = 0.08, (2.5, 7.0)
SHORTEST_M = 1.5
CUT_M = 0.4  # from a street's or driveway's edge
INTO_M = 0.3  # a fence ends this far inside a house's wall
INSTEAD_M = 8.0  # no paddock fence is made up this near a mapped one

# -- how they're drawn
STEP_M = 2.4
BEND_M = 0.04  # the ground may leave a straight stretch of fence by this much
MAX_GRADE = 0.8
SINK_M = 0.15
CHUNK_M = 250.0
LOD_M, OPEN_LOD_M = 700.0, 350.0
THICK_M = {TIMBER: 0.06, SHEET: 0.06, BRICK: 0.24, STONE: 0.4, RENDER: 0.2, NOISE: 0.2, HEDGE: 0.9, DRYSTONE: 0.5,
           DRYSTONE_BUFF: 0.5}
CLEAR_M = 0.05  # a fence's own side stands this clear of the ground it's cut at, and so of a kerb's ramp
SOLID_M, SOLID_LEAST_M, SOLID_TOP_M = 25.0, 0.6, 1.2
PREFIX, OPEN_PREFIX, COLLIDER = "FENCING", "FENCING_OPEN", "1WALL_FENCE"

# The materials, and their textures.
SHUT, OPEN, DRY, DRY_BUFF = "fencing", "fencing_open", "fencing_drystone", "fencing_drystone_buff"
KN5 = {SHUT: {"ksAmbient": 0.38, "ksDiffuse": 0.46, "ksSpecular": 0.03, "ksSpecularEXP": 12.0},
       OPEN: {"ksAmbient": 0.4, "ksDiffuse": 0.45, "ksSpecular": 0.05, "ksSpecularEXP": 15.0}}
KN5[DRY] = KN5[DRY_BUFF] = {**KN5[SHUT], "ksAmbient": 0.5}  # more of the sky's light: in game its shaded side was near black
NAMES = {SHUT: PREFIX, OPEN: OPEN_PREFIX, DRY: "FENCING_DRYSTONE", DRY_BUFF: "FENCING_DRYSTONE_BUFF"}  # their meshes'
DRY_LOOKS = {DRYSTONE: DRY, DRYSTONE_BUFF: DRY_BUFF}
TILE_M = 4.8  # one repeat of the textures along a fence
WIDE_PX = 1024
# Each texture is bands, one over another: (look, how many tones it has, pixels high).
BANDS = {SHUT: ((TIMBER, 3, 128), (SHEET, 4, 128), (BRICK, 2, 256), (STONE, 1, 256), (RENDER, 2, 64), (NOISE, 1, 128),
                (HEDGE, 1, 128)),
         OPEN: ((MESH, 1, 256), (BARS, 2, 128), (PICKET, 2, 128), (RAILS, 1, 128)),
         DRY: ((DRYSTONE, 1, 512),), DRY_BUFF: ((DRYSTONE_BUFF, 1, 512),)}
TALL_PX = {SHUT: 2048, OPEN: 1024, DRY: 512, DRY_BUFF: 512}
UPRIGHTS = (256 / 1024, 896 / 1024)  # the part of OPEN's height that's bars, pickets and posts, kept however far off
PAD_PX = 4
# Looks drawn to scale: how high their band is, and a taller one stretches it.
SCALED_M = {BRICK: 2.5, STONE: 2.5, HEDGE: 2.5, DRYSTONE: 2.0, DRYSTONE_BUFF: 2.0}


@dataclass(frozen=True)
class Mapped:
    line: shapely.LineString
    look: str = ""  # one of the above; "" where the map doesn't say
    height_m: float | None = None
    made_up: bool = False  # not on the map (`core.yard_fences`, `core.sports_grounds.fences`, `core.field_edges`)


@dataclass(frozen=True)
class Fence:
    xy: np.ndarray  # (n, 2) region CRS
    look: str
    height_m: float
    tone: int = 0
    s: float = 0.0  # the nearest station at its middle
    edge_m: float = 0.0  # how near it comes to the road's edge
    made_up: bool = False


@dataclass
class Built:
    meshes: list[Mesh] = field(default_factory=list)
    lines: list = field(default_factory=list)  # each mapped fence's, as [[x, y], ...]
    looks: list[str] = field(default_factory=list)  # and what it is
    fields: list = field(default_factory=list)  # the lines of those made up along fields (`core.field_edges`), as planned
    stats: dict = field(default_factory=dict)

    @property
    def materials(self) -> dict[str, Material]:
        used = {m.material for m in self.meshes}
        return {m: Material(m, m, kind="alpha_test" if m == OPEN else "opaque", properties=dict(KN5[m]),
                            uprights=UPRIGHTS if m == OPEN else None)
                for m in NAMES if m in used}

    @property
    def textures(self) -> dict[str, Image.Image]:
        return {m: texture(m) for m in self.materials}


def _middles(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The middle and the direction of each segment."""
    d = np.diff(xy, axis=0)
    return (xy[1:] + xy[:-1]) / 2, d / np.maximum(np.hypot(*d.T), 1e-9)[:, None]


def settled(found: list[Mapped], centre_xy: np.ndarray, footprints, state: str = "") -> list[Mapped]:
    """The mapped fences within REACH_M of the route, each with its look and height. A front fence comes apart from the
    rest of its line. `state`: the police car's code for the state the road is in (`police_car.jurisdiction_for`)."""
    if not found:
        return []
    centre = np.asarray(centre_xy, float)[:, :2]
    near = shapely.LineString(centre).buffer(REACH_M + 10.0)
    shapely.prepare(near)
    found = [f for f in found if near.intersects(f.line)]
    prints = np.array([p for p in footprints if p is not None and not p.is_empty], dtype=object)
    size = shapely.area(prints) if len(prints) else np.zeros(0)
    homes = prints[(size >= HOME_M2[0]) & (size <= HOME_M2[1])] if len(prints) else prints
    tree = shapely.STRtree(homes) if len(homes) else None
    town = cKDTree(shapely.get_coordinates(shapely.centroid(prints))) if len(prints) else None
    out = []
    for f in found:
        xy = shapely.get_coordinates(shapely.segmentize(shapely.simplify(f.line, 0.05), 4.0))
        mid, along = _middles(xy)
        length = np.hypot(*np.diff(xy, axis=0).T)
        by_home = np.zeros(len(mid), bool)
        if tree is not None:
            by_home[tree.query(shapely.points(mid), "dwithin", distance=HOME_M)[0]] = True
        yard = float(length[by_home].sum()) >= HOME_SHARE * max(float(length.sum()), 1e-9)
        in_town = town is not None and (
            len(town.query_ball_point(mid[len(mid) // 2], fences.TOWN_M)) >= fences.TOWN_BUILDINGS)
        look, height = _look(f, yard, in_town, state, xy[0])
        if not LEAST_M <= height <= MOST_M:
            continue
        whole = Mapped(f.line, look, height, f.made_up)
        if f.look or f.height_m or not yard:
            out.append(whole)
            continue
        front = _fronts(mid, along, centre, tree, homes)
        if not front.any():
            out.append(whole)
            continue
        low = (BARS, PICKET, BRICK, PICKET)[_pick(xy[0], 4, 5)]
        for a, b, is_front in _spans(front):
            line = shapely.LineString(xy[a:b + 1])
            out.append(Mapped(line, low, FRONT_HEIGHT_M if low != BRICK else HEIGHT_M[BRICK]) if is_front
                       else replace(whole, line=line))
    return out


def _look(f: Mapped, yard: bool, in_town: bool, state: str, at: np.ndarray) -> tuple[str, float]:
    look = f.look
    if look == TIMBER and not yard and (f.height_m or 0.0) <= HEIGHT_M[RAILS] + 0.2:
        look = RAILS
    elif look == METAL:
        look = SHEET if yard else BARS
    elif look == FIELD_WALL and not (yard or in_town):
        look = DRYSTONE
    elif look == FIELD_WALL:
        look = (BRICK, DRYSTONE)[_pick(at, 2, 3)]
    elif look == WALL:
        look = (BRICK, RENDER)[_pick(at, 2, 3)]
    elif not look:
        look = yard_look(at, state)[0] if yard else MESH if in_town else WIRE
    return look, f.height_m or HEIGHT_M[look]


def yard_look(at: np.ndarray, state: str) -> tuple[str, float]:
    """A yard's fence beginning at `at`, and how high it is: steel sheet or paling, in the state's share of the two."""
    look = SHEET if _pick(at, 100, 1) < 100 * SHEET_SHARE.get(state, 0.6) else TIMBER
    return look, HEIGHT_M[look]


def made_up(line: shapely.LineString, state: str) -> Mapped:
    """A yard's fence that isn't on the map (`core.yard_fences`)."""
    return Mapped(line, *yard_look(shapely.get_coordinates(line)[0], state), made_up=True)


def round_a_court(line: shapely.LineString, height_m: float) -> Mapped:
    """A tennis court's, which isn't either (`core.sports_grounds.fences`)."""
    return Mapped(line, MESH, height_m, made_up=True)


def _pick(at: np.ndarray, n: int, salt: int) -> int:
    """One of n, always the same for a place."""
    return int(np.random.default_rng([salt, *(int(abs(v) * 10) for v in at)]).integers(n))


def _spans(mask: np.ndarray) -> list[tuple[int, int, bool]]:
    cuts = np.r_[0, np.flatnonzero(np.diff(mask.astype(int))) + 1, len(mask)]
    return [(int(a), int(b), bool(mask[a])) for a, b in zip(cuts, cuts[1:])]


def _fronts(mid: np.ndarray, along: np.ndarray, centre: np.ndarray, tree: shapely.STRtree, homes: np.ndarray) -> np.ndarray:
    """Which segments of a yard's fence are a front fence's: along the road, with a house FRONT_M behind."""
    out = np.zeros(len(mid), bool)
    away, at = cKDTree(centre).query(mid)
    road = np.gradient(centre, axis=0)
    road /= np.maximum(np.hypot(*road.T), 1e-9)[:, None]
    beside = (np.abs((along * road[at]).sum(axis=1)) >= np.cos(np.radians(ALONG_DEG))) & (away <= FRONT_REACH_M)
    i = np.flatnonzero(beside)
    if not len(i):
        return out
    back = (mid[i] - centre[at[i]]) / np.maximum(away[i], 1e-9)[:, None]
    rays = shapely.linestrings(np.stack([mid[i], mid[i] + back * (FRONT_M[1] + 1.0)], axis=1))
    r, h = tree.query(rays, predicate="intersects")
    d = np.full(len(i), np.inf)
    np.minimum.at(d, r, shapely.distance(shapely.points(mid[i[r]]), homes[h]))
    out[i] = (d >= FRONT_M[0]) & (d <= FRONT_M[1])
    # Past the end of a house, and between two, it's the same fence.
    for a, b, is_front in _spans(out):
        ends = (a > 0) + (b < len(out))
        if not is_front and beside[a:b].all() and np.hypot(*np.diff(mid[a:b], axis=0).T).sum() <= ends * PAST_HOUSE_M:
            out[a:b] = True
    return out


class _Signs:
    """The signs beside a road (`placed`), and how far out each stands."""

    def __init__(self, signs: np.ndarray, centre: np.ndarray, heading: np.ndarray, sec):
        self.xy = signs[:, :2]
        edge, at = scenery.edge_distance(self.xy, centre, heading, sec["half_left"], sec["half_right"])
        self.behind = edge + signs[:, 2] + SIGN_CLEAR_M
        self.left = ((self.xy - centre[at]) * np.column_stack([-np.sin(heading[at]), np.cos(heading[at])])).sum(axis=1) > 0
        self.tree = shapely.STRtree(shapely.points(self.xy))

    def past(self, xy: np.ndarray, edge: np.ndarray, left: np.ndarray, thick: float) -> np.ndarray:
        """How much further from the road each point of a fence goes, to stand behind those near it. `edge`, `left`: how far
        out the fence is there, and on which side."""
        more = np.zeros(len(xy))
        for k in self.tree.query(shapely.linestrings(xy), predicate="dwithin", distance=AWAY_M[1]):
            away = np.hypot(*(xy - self.xy[k]).T)
            share = np.where(left == self.left[k], np.clip((AWAY_M[1] - away) / (AWAY_M[1] - AWAY_M[0]), 0.0, 1.0), 0.0)
            more = np.maximum(more, (self.behind[k] + thick / 2 - edge) * share)
        return more


def _grown(ground: np.ndarray, by: float) -> np.ndarray:
    """The pieces of ground, each reaching `by` further out. A town's roads and yards in one piece have tens of thousands of
    corners, and growing one of those can come back with an outline that crosses itself, which nothing can be cut with: a road
    through the middle of Edinburgh couldn't be built for it. Such an outline is put right first."""
    grown = shapely.buffer(ground, by)
    bad = ~shapely.is_valid(grown)
    grown[bad] = shapely.buffer(shapely.make_valid(grown[bad]), 0.0)
    return grown


def placed(found: list[Mapped], c, sec, verge: dict[str, np.ndarray], keep_out: shapely.Geometry | None = None,
           blocked: np.ndarray | None = None, signs: np.ndarray | None = None) -> tuple[list[Fence], dict]:
    """The settled fences where they can stand. `c`: the centreline (s, xy, heading); `sec` its half widths; `verge`: how far
    beyond the road's edge the verge or footpath reaches, per side ("L", "R") and station; `keep_out`: the ground no fence
    crosses; `blocked`: stations beside which none stands on the road's own ground (a bridge, a tunnel); `signs`: the signs
    beside the road (easting, northing, half their width), which a fence along it stands behind."""
    s, centre, heading = np.asarray(c["s"], float), np.asarray(c["xy"], float), np.asarray(c["heading"], float)
    stats = {"mapped": sum(not f.made_up for f in found), "moved_m": 0.0, "on_the_road_m": 0.0}
    out = []
    boards = _Signs(signs, centre, heading, sec) if signs is not None and len(signs) else None
    clear = {}  # the ground kept clear, for each thickness of fence
    if keep_out is not None:
        for thick in {THICK_M.get(f.look, 0.0) for f in found}:
            clear[thick] = shapely.STRtree(_grown(shapely.get_parts(keep_out), thick / 2 + CLEAR_M))

    def outside(run, tree):
        """The run less the kept ground, asked of the pieces of ground it touches: a city's has tens of thousands (its
        houses), which took 4 minutes all together for a 54 km road through London."""
        met = np.sort(tree.query(run, predicate="intersects"))
        return run.difference(shapely.union_all(tree.geometries[met])) if len(met) else run
    for f in found:
        line = shapely.segmentize(shapely.simplify(f.line, 0.05), 2.0)
        xy = shapely.get_coordinates(line)
        if len(xy) < 2:
            continue
        edge, at = scenery.edge_distance(xy, centre, heading, sec["half_left"], sec["half_right"])
        nrm = np.column_stack([-np.sin(heading[at]), np.cos(heading[at])])
        off = ((xy - centre[at]) * nrm).sum(axis=1)
        need = np.where(off > 0, np.asarray(verge["L"], float)[at], np.asarray(verge["R"], float)[at]) + OUT_M
        t = np.gradient(xy, axis=0)
        t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
        along = np.abs((t * nrm).sum(axis=1)) <= np.sin(np.radians(ALONG_DEG))
        ends = (at == 0) | (at == len(centre) - 1)  # beside the end, or past it
        near = edge < need
        move = near & along & ~ends & (edge > need - PUSH_M) & (np.abs(off) > 0.1)
        xy = xy + np.where(move[:, None], nrm * (np.sign(off) * (need - edge))[:, None], 0.0)
        if boards is not None:
            more = boards.past(xy, np.where(move, need, edge), off > 0, THICK_M.get(f.look, 0.0))
            xy = xy + np.where((along & ~ends & (~near | move))[:, None], nrm * (np.sign(off) * more)[:, None], 0.0)
        ok = (edge <= REACH_M) & (~near | move)
        if blocked is not None:
            ok &= ~(np.asarray(blocked, bool)[at] & (edge < need + 2.0))
        step = np.hypot(*np.diff(xy, axis=0).T)
        stats["moved_m"] += float(step[move[1:]].sum())
        stats["on_the_road_m"] += float(step[(near & ~move)[1:]].sum())
        # A post left on the far side of a bend from its neighbour, or bunched up on the inside of one.
        for a, b, good in _spans(ok):
            if not good or b - a < 2:
                continue
            run = shapely.LineString(xy[a:b])
            for part in shapely.get_parts(outside(run, clear[THICK_M.get(f.look, 0.0)]) if clear else run):
                if part.geom_type != "LineString" or part.length < SHORTEST_M:
                    continue
                q = shapely.get_coordinates(shapely.simplify(part, 0.03))
                k = int(at[a + (b - a) // 2])
                out.append(Fence(q, f.look, float(f.height_m), _pick(shapely.get_coordinates(f.line)[0], 12, 7),
                                 float(s[k]), float(edge[a:b].min()), f.made_up))
    stats |= {"moved_m": round(stats["moved_m"], 1), "on_the_road_m": round(stats["on_the_road_m"], 1)}
    return out, stats


def wires(placed_: list[Fence], c) -> list[fences.Run]:
    """The post-and-wire ones as `core.fences`' own runs, which it stands beside the paddock fences."""
    s, tree = np.asarray(c["s"], float), cKDTree(np.asarray(c["xy"], float))
    out = []
    for f in placed_:
        if f.look == WIRE:
            xy = shapely.get_coordinates(shapely.segmentize(shapely.LineString(f.xy), 5.0))
            out.append(fences.Run(xy, "", s[tree.query(xy)[1]]))
    return out


# -- drawing them ------------------------------------------------------------------------------------------------------

def _bands(material: str) -> dict[tuple[str, int], tuple[float, float]]:
    """Each look's and tone's place down its texture: v at a fence's top and at its foot."""
    out, y = {}, 0
    for look, tones, px in BANDS[material]:
        for k in range(tones):
            out[(look, k)] = ((y + PAD_PX) / TALL_PX[material], (y + px - PAD_PX) / TALL_PX[material])
            y += px
    return out


TONES = {look: tones for bands in BANDS.values() for look, tones, _ in bands}


def _stand(xy: np.ndarray, ground, thick: float = 0.0) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """A fence's line with the ground's height along it, cut where there's none or it's too steep, with only the points it
    needs to follow the ground; and the lowest ground under each: a hedge on a bank has less under its lower side."""
    q = decks.stations(xy, STEP_M / 2)
    z = np.asarray(ground(q[:, 0], q[:, 1]), float)
    gap = np.hypot(*np.diff(q, axis=0).T)
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(z[:-1]) & np.isfinite(z[1:]) & (np.abs(np.diff(z)) <= MAX_GRADE * np.maximum(gap, 0.3))
    out = []
    for a, b, good in _spans(ok):
        if not good or gap[a:b].sum() < SHORTEST_M:
            continue
        line = shapely.LineString(np.column_stack([np.r_[0.0, np.cumsum(gap[a:b])], z[a:b + 1]]))
        keep = np.isin(line.xy[0], shapely.get_coordinates(shapely.simplify(line, BEND_M))[:, 0])
        keep |= np.isin(np.round(q[a:b + 1], 6).view(complex).ravel(), np.round(xy, 6).view(complex).ravel())
        on, high = q[a:b + 1][keep], z[a:b + 1][keep]
        low = high
        if thick:
            _, left = decks.frames(on)
            for side in (0.5 * thick, -0.5 * thick):
                low = np.fmin(low, np.asarray(ground(*(on + left * side).T), float))
        out.append((on, high, np.maximum(low, high - MAX_GRADE * thick)))
    return out


def _faces(xy: np.ndarray, z: np.ndarray, low: np.ndarray, thick: float, top: float, v: tuple[float, float], scaled: float | None,
           leafy: bool = False) -> decks.Piece:
    """A fence `top` high on its line, down to the ground at `low`: two sides, a top and two ends; one side seen both ways where
    it has no thickness.
    `leafy`: its top is as its sides are, not a wall's capping."""
    n = len(xy)
    _, left = decks.frames(xy)
    u = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))] / TILE_M
    foot = v[1] if scaled is None or top >= scaled else v[0] + (v[1] - v[0]) * top / scaled
    i = np.arange(n - 1)
    quads = np.vstack([np.column_stack([i, i + 1, n + i + 1]), np.column_stack([i, n + i + 1, n + i])])
    pos, nrm, uv, tri = [], [], [], []

    def strip(a, za, b, zb, normal, va, vb, flip):
        base = sum(len(p) for p in pos)
        pos.append(np.vstack([np.column_stack([a, za]), np.column_stack([b, zb])]))
        nrm.append(np.vstack([normal, normal]))
        uv.append(np.column_stack([np.r_[u, u], np.r_[np.full(n, va), np.full(n, vb)]]))
        tri.append((quads[:, ::-1] if flip else quads) + base)

    side = np.column_stack([left / np.maximum(np.hypot(*left.T), 1e-9)[:, None], np.zeros(n)])
    for sign in (1.0, -1.0):
        a = xy + sign * left * thick / 2
        # Seen from its left, a line's quads (low, low, high) turn one way; from its right the other.
        strip(a, low - SINK_M, a, z + top, sign * side, foot, v[0], sign > 0)
    if thick:
        band = v[0] + (thick / scaled if leafy and scaled else 0.02) * (v[1] - v[0])
        up = np.tile([0.0, 0.0, 1.0], (n, 1))
        strip(xy + left * thick / 2, z + top, xy - left * thick / 2, z + top, up, v[0], band, True)
        for k, sign in ((0, -1.0), (n - 1, 1.0)):
            t = np.array([left[k][1], -left[k][0]]) * sign / max(np.hypot(*left[k]), 1e-9)
            c4 = np.array([[*(xy[k] + left[k] * thick / 2), low[k] - SINK_M], [*(xy[k] - left[k] * thick / 2), low[k] - SINK_M],
                           [*(xy[k] - left[k] * thick / 2), z[k] + top], [*(xy[k] + left[k] * thick / 2), z[k] + top]])
            two = np.array([[0, 1, 2], [0, 2, 3]])
            if np.cross(c4[1] - c4[0], c4[2] - c4[0]) @ np.r_[t, 0.0] < 0:
                two = two[:, ::-1]
            base = sum(len(p) for p in pos)
            pos.append(c4)
            nrm.append(np.tile(np.r_[t, 0.0], (4, 1)))
            uv.append(np.array([[0.0, foot], [thick / TILE_M, foot], [thick / TILE_M, v[0]], [0.0, v[0]]]))
            tri.append(two + base)
    return decks.Piece(np.vstack(pos), np.vstack(nrm), np.vstack(uv), np.vstack(tri))


def build(placed_: list[Fence], frame: LocalFrame, ground) -> Built:
    """The fences on the ground as built: `ground` gives its height at points, NaN where there's none."""
    bands = {m: _bands(m) for m in BANDS}
    parts: dict[tuple[str, int], list] = {}
    solid: dict[int, list] = {}
    out, metres, count, made = Built(), {}, 0, 0.0
    for f in placed_:
        if f.look == WIRE:
            continue
        material = DRY_LOOKS[f.look] if f.look in DRY_LOOKS else SHUT if f.look in THICK_M else OPEN
        chunk = int(f.s // CHUNK_M)
        for xy, z, low in _stand(f.xy, ground, THICK_M.get(f.look, 0.0)):
            count += 1
            metres[f.look] = metres.get(f.look, 0.0) + float(np.hypot(*np.diff(xy, axis=0).T).sum())
            if not f.made_up:
                out.lines.append(np.round(xy, 2).tolist())
                out.looks.append(f.look)
            else:
                made += float(np.hypot(*np.diff(xy, axis=0).T).sum())
            parts.setdefault((material, chunk), []).append(
                _faces(xy, z, low, THICK_M.get(f.look, 0.0), f.height_m, bands[material][(f.look, f.tone % TONES[f.look])],
                       SCALED_M.get(f.look), f.look == HEDGE))
            if f.edge_m <= SOLID_M and f.height_m >= SOLID_LEAST_M and f.look != RAILS:
                solid.setdefault(chunk, []).append(
                    _faces(xy, z, low, max(THICK_M.get(f.look, 0.0), 0.1), max(f.height_m, SOLID_TOP_M), (0.0, 1.0), None))
    for (material, chunk), pieces in sorted(parts.items()):
        for m in decks.meshes(f"{NAMES[material]}_{chunk:03d}", material, pieces, frame):
            m.lod_out_m = OPEN_LOD_M if material == OPEN else LOD_M
            m.cast_shadows = material != OPEN
            out.meshes.append(m)
    for chunk, pieces in sorted(solid.items()):
        out.meshes += decks.meshes(f"{COLLIDER}_{chunk:03d}", next(iter(sorted({m.material for m in out.meshes}))), pieces,
                                   frame, renderable=False)
    out.stats = {"built_m": round(sum(metres.values()), 1), "made_up_m": round(made, 1), "fences": count,
                 "looks_m": {k: round(v, 1) for k, v in sorted(metres.items())}, "meshes": len(out.meshes),
                 "triangles": int(sum(len(m.triangles) for m in out.meshes))}
    return out


# -- our own drawings --------------------------------------------------------------------------------------------------

TIMBERS = ((150.0, 132.0, 108.0), (128.0, 122.0, 114.0), (104.0, 80.0, 60.0))  # fairly new, weathered, stained
SHEETS = ((206.0, 198.0, 176.0), (120.0, 118.0, 112.0), (128.0, 142.0, 122.0), (150.0, 138.0, 118.0))
RENDERS = ((206.0, 200.0, 188.0), (160.0, 154.0, 144.0))
STEEL_GREY, DARK = (150.0, 154.0, 156.0), (38.0, 38.0, 40.0)


def texture(material: str) -> Image.Image:
    """A material's bands, one over another, each repeating along the fence."""
    clear = material == OPEN
    img = np.zeros((TALL_PX[material], WIDE_PX, 4 if clear else 3))
    y = 0
    for look, tones, px in BANDS[material]:
        for k in range(tones):
            img[y:y + px] = _DRAW[look](px, k)
            y += px
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGBA" if clear else "RGB")


def _columns(every_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Along the texture: which board each pixel is in, and how far across it (0 to 1)."""
    n = round(TILE_M / every_m)
    x = (np.arange(WIDE_PX) + 0.5) / WIDE_PX * n
    return x.astype(int) % n, x % 1.0


def _grain(px: int, seed: int, streak: float = 6.0) -> np.ndarray:
    """Noise drawn out down the fence, about 0."""
    tall = max(int(px / streak), 8)
    small = tileable_noise((tall, WIDE_PX), 0.7, seed)
    return small[(np.arange(px) * tall // px)] - 0.5


def _timber(px: int, tone: int) -> np.ndarray:
    """Palings butted side by side, with the shadow of each joint, a capping rail and a plinth board."""
    board, across = _columns(0.1)
    rng = np.random.default_rng(31 + tone)
    shade = 1.0 + 0.16 * rng.uniform(-1, 1, board.max() + 1)[board]
    shade = np.where((across < 0.09) | (across > 0.95), shade * 0.5, shade)
    img = np.array(TIMBERS[tone])[None, None] * (shade[None] * (1.0 + 0.5 * _grain(px, 32 + tone)))[..., None]
    y = np.arange(px) / px
    img[y < 0.045] = np.array(TIMBERS[tone]) * 1.08
    img[(y >= 0.045) & (y < 0.06)] *= 0.55
    img[y > 0.92] = np.array(TIMBERS[tone]) * 0.8
    return img * (1.0 - 0.18 * np.clip((y - 0.75) / 0.25, 0, 1))[:, None, None]


def _sheet(px: int, tone: int) -> np.ndarray:
    """Coloured steel sheet: ribs, a rail along the top and the foot, and a post at each panel's end."""
    _, across = _columns(0.2)
    rib = 0.93 + 0.1 * np.clip(np.sin(2 * np.pi * across) * 2.2, -1, 1)
    grain = 1.0 + 0.05 * _grain(px, 41 + tone, 1.0)
    img = np.array(SHEETS[tone])[None, None] * (rib[None] * grain)[..., None]
    y = np.arange(px) / px
    img[(y < 0.03) | (y > 0.965)] = np.array(SHEETS[tone]) * 0.96
    img[(y >= 0.03) & (y < 0.042)] *= 0.72
    _, panel = _columns(2.4)
    img[:, panel < 0.022] = np.array(SHEETS[tone]) * 0.9
    img[:, (panel >= 0.022) & (panel < 0.027)] *= 0.65
    return img


def _masonry(kind: str, px: int) -> np.ndarray:
    """`textures.masonry`'s wall at a band's scale: its 4 m tile, 2.5 m of it high and 4.8 m along."""
    tile = masonry(kind, 1024).resize((round(WIDE_PX * 4.0 / TILE_M) // 1, round(px * 4.0 / 2.5)), Image.Resampling.LANCZOS)
    a = np.asarray(tile, float)
    wide = np.concatenate([a, a], axis=1)[:, :WIDE_PX]
    fade = np.clip((np.arange(WIDE_PX) - (WIDE_PX - 48)) / 48, 0, 1)[None, :, None]  # it meets its own start
    return (wide * (1 - fade) + np.roll(np.concatenate([a, a], axis=1), WIDE_PX, axis=1)[:, :WIDE_PX] * fade)[:px]


def _brick(px: int, tone: int) -> np.ndarray:
    wall = _masonry("brick", px)
    return wall if tone == 0 else wall @ np.full((3, 3), 1 / 3) * np.array([1.62, 1.5, 1.26])


def _stone(px: int, _tone: int) -> np.ndarray:
    return _masonry("fieldrock", px)


def _drystone(px: int, _tone: int, look: str = DRYSTONE, cope_colour=(122.0, 120.0, 110.0)) -> np.ndarray:
    """Stones laid with no mortar in rough courses, the row along the top on edge (cope stones); lichen here and there."""
    high = SCALED_M[look]
    tile = masonry(look, 1024)
    a = np.asarray(tile.resize((round(WIDE_PX * 4.0 / TILE_M), round(px * 4.0 / high)), Image.Resampling.LANCZOS), float)
    wide = np.concatenate([a, a], axis=1)[:, :WIDE_PX]
    fade = np.clip((np.arange(WIDE_PX) - (WIDE_PX - 48)) / 48, 0, 1)[None, :, None]
    img = (wide * (1 - fade) + np.roll(np.concatenate([a, a], axis=1), WIDE_PX, axis=1)[:, :WIDE_PX] * fade)[:px].copy()
    cope = round(px * 0.22 / high)
    stone, across = _columns(0.12)
    tone = 1.0 + 0.3 * np.random.default_rng(95).uniform(-1, 1, stone.max() + 1)[stone]
    img[:cope] = np.array(cope_colour) * (np.where(across < 0.14, 0.4, tone)[None] *
                                                    (1.0 + 0.5 * (tileable_noise((cope, WIDE_PX), 0.8, 96) - 0.5)))[..., None]
    img[cope:cope + 2] *= 0.45
    lichen = np.clip((tileable_noise((px, WIDE_PX), 1.0, 97) - 0.66) * 6.0, 0.0, 0.6)[..., None]
    return img * (1 - lichen) + np.array([168.0, 170.0, 152.0]) * lichen


def _render(px: int, tone: int) -> np.ndarray:
    grain = tileable_noise((px, WIDE_PX), 1.4, 51 + tone) - 0.5
    img = np.array(RENDERS[tone])[None, None] * (1.0 + 0.1 * grain)[..., None]
    y = np.arange(px) / px
    img[(y > 0.08) & (y < 0.12)] *= 0.75
    return img


def _noise(px: int, _tone: int) -> np.ndarray:
    """A noise wall: ribbed concrete panels between posts, in three courses."""
    _, rib = _columns(0.15)
    _, panel = _columns(4.8)
    y = np.arange(px) / px
    grain = tileable_noise((px, WIDE_PX), 1.3, 61) - 0.5
    ribs = 0.9 + 0.1 * np.sin(2 * np.pi * rib)
    img = np.array([158.0, 152.0, 142.0])[None, None] * (ribs[None] * (1 + 0.22 * grain))[..., None]
    for joint in (1 / 3, 2 / 3):
        img[np.abs(y - joint) < 0.006] *= 0.55
    img[:, panel < 0.05] = np.array([140.0, 137.0, 130.0]) * (1 + 0.15 * grain[:, panel < 0.05, None])
    img[:, (panel >= 0.05) & (panel < 0.056)] *= 0.5
    img[y < 0.02] = (150.0, 146.0, 138.0)
    return img


def _hedge(px: int, _tone: int) -> np.ndarray:
    """Clipped leaves in clumps, darker low down."""
    wide = 4  # a band's pixels stand about four times as tall as they're wide
    fine, soft = (np.repeat(tileable_noise((px, WIDE_PX // wide), beta, seed), wide, axis=1)
                  for beta, seed in ((0.35, 71), (1.2, 72)))
    light = np.clip(0.72 + 1.1 * (fine - 0.5) + 0.8 * (soft - 0.5), 0.2, 1.3)
    return np.array([106.0, 126.0, 66.0])[None, None] * (light * np.linspace(1.12, 0.8, px)[:, None])[..., None]


def _clear(px: int, colour) -> np.ndarray:
    img = np.zeros((px, WIDE_PX, 4))
    img[..., :3] = colour
    return img


def _mesh(px: int, _tone: int) -> np.ndarray:
    """Chain link: wire in 60 mm diamonds, a pipe along the top and a post every 2.4 m."""
    img = _clear(px, STEEL_GREY)
    n = 80  # diamonds in TILE_M, a whole number, so it repeats
    x = np.arange(WIDE_PX)[None] / WIDE_PX * n
    y = np.arange(px)[:, None] / px * round(HEIGHT_M[MESH] / (TILE_M / n))
    wire = np.maximum(np.abs((x + y) % 1.0 - 0.5), np.abs((x - y) % 1.0 - 0.5)) > 0.5 - 0.085
    img[..., 3] = np.where(wire, 255.0, 0.0)
    _, post = _columns(2.4)
    img[:, post < 0.022, 3] = 255.0
    img[np.arange(px) / px < 0.024, :, 3] = 255.0
    return img


def _bars(px: int, tone: int) -> np.ndarray:
    """Upright steel bars 0.1 m apart between two rails, a post every 2.4 m."""
    img = _clear(px, DARK if tone == 0 else STEEL_GREY)
    y = np.arange(px) / px
    _, bar = _columns(0.12)
    _, post = _columns(2.4)
    img[:, (bar < 0.2) | (post < 0.022), 3] = 255.0
    img[y > 0.96, :, 3] = np.where(post < 0.022, 255.0, 0.0)[None]
    for rail in (0.1, 0.88):
        img[np.abs(y - rail) < 0.018, :, 3] = 255.0
    return img


def _picket(px: int, tone: int) -> np.ndarray:
    """Pickets with pointed tops on two rails."""
    colour = np.array([226.0, 224.0, 216.0] if tone == 0 else TIMBERS[1])
    board, across = _columns(0.12)
    y = np.arange(px)[:, None] / px
    shade = 1.0 + 0.06 * np.random.default_rng(81 + tone).uniform(-1, 1, board.max() + 1)[board]
    img = _clear(px, colour)
    img[..., :3] *= shade[None, :, None]
    on = (across < 0.6)[None] & (y > np.abs(across - 0.3)[None] * 0.22)
    rail = (np.abs(y - 0.24) < 0.04) | (np.abs(y - 0.78) < 0.04)
    img[..., :3] = np.where((rail & ~on)[..., None], img[..., :3] * 0.72, img[..., :3])
    img[..., 3] = np.where(on | rail, 255.0, 0.0)
    return img


def _rails(px: int, _tone: int) -> np.ndarray:
    """Two timber rails between posts."""
    img = _clear(px, TIMBERS[1])
    img[..., :3] *= (1.0 + 0.4 * _grain(px, 91, 1.0))[..., None]
    y = np.arange(px) / px
    _, post = _columns(2.4)
    img[(np.abs(y - 0.2) < 0.07) | (np.abs(y - 0.6) < 0.07), :, 3] = 255.0
    img[:, post < 0.05, 3] = 255.0
    return img


_DRAW = {TIMBER: _timber, SHEET: _sheet, BRICK: _brick, STONE: _stone, RENDER: _render, NOISE: _noise, HEDGE: _hedge,
         MESH: _mesh, BARS: _bars, PICKET: _picket, RAILS: _rails, DRYSTONE: _drystone,
         DRYSTONE_BUFF: partial(_drystone, look=DRYSTONE_BUFF, cope_colour=(152.0, 138.0, 108.0))}
