"""Flag marshal posts: small huts beside a race track, each with its number, where marshals see the track and drivers
see their flags.

**Where they stand**, the first of these that knows:
1. The venue's facts (`marshal_posts`), each a post's real place (`xy`), or with `on_road` the place on the road it
   belongs to (its corner's tightest place) where only that is known.
2. OpenStreetMap's buildings named as marshal posts ("Marshal Point 5.2").
3. A rule, whose records are marked `estimated`: one inside each corner, `ENTRY_M` before its tightest place, then more
   between any two that are over `SPACING_MAX_M` apart or can't see each other.

**The standards**: FIA Appendix H (2024), 2.4.2: posts at most 500 m apart, each in sight of the one before and the one
after. Motorsport Australia, Track Control and Flag Signalling (8.25, 2025), 3.1 and 3.3: marshals stay behind the first
line of protection; a sign 400 mm wide and 300 mm high, black on white, faces the approaching cars; posts are numbered
by their place between turns, 0.0 at the start line and 2.5 half way from turn 2 to turn 3.

**Our own choices.** The rule's places are fitted to one track, Baskerville Raceway in Tasmania: on theLIST's 2024
aerial photo (CC BY 3.0 AU, State of Tasmania) six of its seven huts are inside a corner, 14 to 57 m before its tightest
place, most of them 9 to 12 m from the middle of the road. Mount Panorama's 30-odd posts in OpenStreetMap agree on the
spacing (425 m at most) and the distance from the road, but most stand outside their corners, so the side is a guess.
There a post within about 35 m of a corner has the turn's whole number, hence `AT_TURN_M`. The hut's plan (2.4 m
square, white) is from the Baskerville photo; its height, its openings and the extinguishers are guesses.

**The marshals** are made up: `PEOPLE` figures from `core.spectators` stand in each hut, one looking up the track and
one down it. Appendix H, 2.5 keeps marshals out of the flags' colours, above all yellow and red, so they wear navy
overalls. How many a real post has varies, and two is our choice. The one looking up the track
waves the flags (`core.marshal_flags`).

**Collision:** each hut is solid, a box in one mesh (`1WALL_MARSHAL_k`).
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import shapely
from PIL import Image, ImageDraw

from mapcreator.core import closures, lettering, marshal_flags, spectators
from mapcreator.core.circuit import is_closed
from mapcreator.core.race import Built, Context, Venue, paddock
from mapcreator.core.scene import Z_SIGN, LocalFrame, Material, Mesh

FORMAT_VERSION = 1

# -- where ------------------------------------------------------------------------------------------------------------
SPACING_MAX_M = 500.0  # FIA Appendix H, 2.4.2
SPACING_MIN_M = 100.0  # the rule puts none nearer than this to the last
ENTRY_M = 35.0  # before a corner's tightest place
AT_TURN_M = 40.0  # a post this near a corner's tightest place has the turn's own number
BESIDE_M = 6.0  # the hut's middle beyond the road's edge
BESIDE_MAX_M = 25.0  # and at most, where a barrier or something else is in the way
STEP_M = 0.5
SHIFTS_M = (0.0, -10.0, 10.0, -20.0, 20.0, -30.0, 30.0)  # along the road, looking for a clear place
ROAD_CLEAR_M = 1.0  # between a hut and any tarmac
OTHER_CLEAR_M = 0.3  # and anything else built
WAY_HALF_M = 6.0  # a pit lane or service road OSM maps as a line: half its width, about
BARRIER_HALF_M = 0.3
FALL_MAX_M = 1.0  # under a hut: on a steeper bank it stands half buried, or on a tall slab
MOVE_MAX_M = 4.0  # a real post is moved off the tarmac by at most this
NUDGE_MAX_M = 1.5  # and clear of a barrier's own drawn width by at most this
EYE_M = 1.7  # a standing marshal's
OPAQUE = ("pit_buildings",)  # items a marshal can't see through; the ground is checked too
OSM_NAME = re.compile(r"\b(?:marshal\w*|flag)\s+(?:point|post)\b[\s:#-]*(.*)", re.IGNORECASE)

# -- what -------------------------------------------------------------------------------------------------------------
HUT_M = 2.4
WALL_M = 0.05
SILL_M = 1.0  # the walls stop here on the three sides marshals look out of
HEAD_M = 1.95
TOP_M = 2.3
ROOF_M = 0.08
EAVES_M = 0.12
DOOR_M = 0.8
SINK_M = 0.3  # the slab goes this far below the lowest ground under it
SIGN_W, SIGN_H = 0.4, 0.3  # Motorsport Australia 8.25, 3.3
SIGN_M = 0.01
EXTINGUISHER_R, EXTINGUISHER_H = 0.09, 0.55
COLLIDER_BELOW_M = 0.5
PEOPLE = ((-0.55, 0.65, -1.0), (0.55, 0.5, 1.0))  # each marshal: along the road, towards it, and which way they look
POSES = ("relaxed", "pockets", "folded")
FACE_BACK_M = 60.0  # the flags turn to face a driver this far before the post
FACE_TURN_MAX = math.radians(25)  # and no further: the pole passes through the front opening

MESH_PREFIX = "MARSHAL"
PEOPLE_PREFIX = "MARSHALS"
MATERIAL = "marshal_post"
TEXTURE = "marshal_post"
WHITE, GREY, CONCRETE, RED = (226, 227, 224), (150, 152, 150), (158, 156, 150), (176, 26, 30)
SWATCHES = {"wall": WHITE, "roof": (208, 210, 208), "slab": CONCRETE, "red": RED, "grey": GREY, "black": (28, 28, 28)}
CELL_W, CELL_H, COLUMNS = 128, 96, 8


# =====================================================================================================================
# Where
# =====================================================================================================================

@dataclass
class _Spot:
    e: float
    n: float
    d_m: float  # along the route
    side: str
    moved_m: float = 0.0


def _footprint(ctx: Context, e: float, n: float, d: float) -> shapely.Polygon:
    h = ctx.at(d)["heading"]
    along, out = np.array([math.cos(h), math.sin(h)]), np.array([-math.sin(h), math.cos(h)])
    r = HUT_M / 2
    return shapely.Polygon([(e, n) + a * r * along + b * r * out for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def _wrap(ctx: Context, d: float) -> float:
    return d % ctx.length if is_closed(ctx.xy) else min(max(d, 0.0), ctx.length)


def _past_start(ctx: Context, d: float) -> float:
    return (d - ctx.start_m) % ctx.length if is_closed(ctx.xy) else d - ctx.start_m


def _shapes(items: list[dict], half_m: float) -> list[shapely.Geometry]:
    """OSM's ways as ground: a closed area or building as it is, anything else `half_m` either side of its line."""
    out = []
    for w in items:
        xy = np.asarray(w["xy"], float).reshape(-1, 2)
        closed = len(xy) > 3 and np.allclose(xy[0], xy[-1])
        solid = closed and ("building" in w.get("tags", {}) or w.get("tags", {}).get("area") == "yes")
        if solid:
            out.append(shapely.make_valid(shapely.Polygon(xy)))
        elif len(xy) > 1:
            out.append(shapely.LineString(xy).buffer(half_m))
    return out


def _barriers(venue: Venue, ctx: Context) -> shapely.Geometry:
    """The barriers as built, or OSM's where none are."""
    built = ctx.zones.get("barriers")
    return built if built is not None else shapely.union_all(_shapes(venue.barriers, BARRIER_HALF_M))


def _taken(venue: Venue, ctx: Context, barriers: shapely.Geometry) -> shapely.Geometry:
    """What an estimated post keeps off: everything built so far, the roads that go under or over the track, and the ways
    and buildings OSM has, built or not. The lap's own ways may lead on past it, on a road that's built too
    (`paddock.raceways`): a car driven round there is left as much room as one on the lap."""
    ways = [w for w in venue.ways if w["role"] != "circuit"]
    return shapely.union_all([*(g for g in (*ctx.zones.values(), ctx.crossing) if g is not None), barriers,
                              *(g.buffer(BESIDE_M - HUT_M / 2) for g in paddock.raceways(ctx)),
                              *_shapes(ways, WAY_HALF_M), *_shapes(venue.buildings, 0.0)])


def _on_side(ctx: Context, d: float, side: str, taken: shapely.Geometry, barriers: shapely.Geometry) -> _Spot | None:
    """The nearest clear place to the road on one side at `d`, behind the first barrier there."""
    p, sign = ctx.at(d), 1.0 if side == "L" else -1.0
    half = p["half_left"] if side == "L" else p["half_right"]
    first = BESIDE_M
    if not barriers.is_empty:
        ray = shapely.LineString([ctx.beside(d, sign * half), ctx.beside(d, sign * (half + BESIDE_MAX_M))])
        met = shapely.intersection(ray, barriers)
        if not met.is_empty:
            edge = shapely.Point(ray.coords[0])
            pieces = sorted(shapely.get_parts(met), key=lambda g: g.distance(edge))
            behind = shapely.hausdorff_distance(edge, pieces[0])  # its far side
            first = max(first, behind + HUT_M / 2 + OTHER_CLEAR_M)
    for beyond in np.arange(first, BESIDE_MAX_M + 1e-9, STEP_M):
        e, n = ctx.beside(d, sign * (half + beyond))
        foot = _footprint(ctx, e, n, d)
        if foot.distance(ctx.tarmac) >= ROAD_CLEAR_M and (taken.is_empty or foot.distance(taken) >= OTHER_CLEAR_M):
            return _Spot(e, n, d, side)
    return None


def _spot(ctx: Context, d: float, side: str, taken: shapely.Geometry, barriers: shapely.Geometry) -> _Spot | None:
    """A clear place near `d`, on `side` if there is one within reach and else on the other: the nearest where the ground
    is fairly level, or the nearest of all where none is."""
    for s in (side, "R" if side == "L" else "L"):
        clear = [f for shift in SHIFTS_M if (f := _on_side(ctx, _wrap(ctx, d + shift), s, taken, barriers)) is not None]
        if clear:
            return next((f for f in clear if _fall(ctx, f) <= FALL_MAX_M), clear[0])
    return None


def _fall(ctx: Context, spot: _Spot) -> float:
    """How far the ground falls from the highest corner of a hut there to the lowest; 0 where it isn't known."""
    e, n = np.array(_footprint(ctx, spot.e, spot.n, spot.d_m).exterior.coords[:4]).T
    h = np.asarray(ctx.ground(e, n), float)
    return float(np.ptp(h)) if np.isfinite(h).all() else 0.0


def _real(ctx: Context, e: float, n: float) -> _Spot | None:
    """A mapped or measured place. Where the hut would stand in a barrier as built it's nudged clear, the least way it
    can be; where it would stand on the tarmac, straight away from the road."""
    d, left = ctx.station(e, n)
    h = ctx.at(d)["heading"]
    side, barriers = "L" if left >= 0 else "R", ctx.zones.get("barriers")

    def on_road(x: float, y: float) -> bool:
        return _footprint(ctx, x, y, d).distance(ctx.tarmac) < ROAD_CLEAR_M

    if barriers is not None:
        for move in np.arange(0.0, NUDGE_MAX_M + 1e-9, 0.1):
            for a in np.linspace(0.0, 2 * math.pi, 16, endpoint=False) if move else (0.0,):
                x, y = e + move * math.cos(a), n + move * math.sin(a)
                if not on_road(x, y) and not _footprint(ctx, x, y, d).intersects(barriers):
                    return _Spot(x, y, d, side, float(move))
    away = np.array([-math.sin(h), math.cos(h)]) * (1.0 if left >= 0 else -1.0)
    for move in np.arange(0.0, MOVE_MAX_M + 1e-9, 0.25):
        x, y = np.array([e, n]) + away * move
        if not on_road(x, y):
            return _Spot(float(x), float(y), d, side, float(move))
    return None


def sees(ctx: Context, a: tuple[float, float], b: tuple[float, float]) -> bool:
    """Whether a marshal at one place sees one at the other, over the ground and past the buildings."""
    line = shapely.LineString([a, b])
    for item in OPAQUE:
        if item in ctx.zones and line.intersects(ctx.zones[item]):
            return False
    t = np.linspace(0.0, 1.0, max(int(line.length / 3.0), 2) + 1)
    e, n = a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])
    h = np.asarray(ctx.ground(e, n), float)
    eyes = h[0] + EYE_M + t * (h[-1] - h[0])
    return not (h[1:-1] > eyes[1:-1]).any()  # False where there's no ground known


def _inside(ctx: Context, d: float) -> str:
    """The side the road bends to around `d`; the last corner's inside where it's straight."""
    near = np.abs(ctx.s - d) <= 40.0
    turn = float(ctx.curvature[near].sum()) if near.any() else 0.0
    return "L" if turn >= 0 else "R"


def number(ctx: Context, d: float) -> str:
    """A post's number by its place between turns: 0.0 at the start line, 2.0 at turn 2, 2.5 half way on to turn 3."""
    def off(c) -> float:
        away = abs(_wrap(ctx, c.apex_m) - d)
        return min(away, ctx.length - away) if is_closed(ctx.xy) else away

    at = min(ctx.corners, key=off, default=None)
    if at is not None and off(at) <= AT_TURN_M:
        return f"{at.number}.0"
    x = _past_start(ctx, d)
    marks = [0.0, *(_past_start(ctx, c.apex_m) for c in ctx.corners), ctx.length]
    i = int(np.clip(np.searchsorted(marks, x, side="right") - 1, 0, len(marks) - 2))
    tenths = int(10 * (x - marks[i]) / max(marks[i + 1] - marks[i], 1e-6) + 1e-6)
    return f"{i}.{min(max(tenths, 0), 9)}"


def _by_rule(ctx: Context, taken: shapely.Geometry, barriers: shapely.Geometry) -> list[_Spot]:
    closed = is_closed(ctx.xy)
    spots: list[_Spot] = []

    def add(d: float, side: str) -> _Spot | None:
        spot = _spot(ctx, _wrap(ctx, d), side, taken, barriers)
        if spot is not None:
            spots.append(spot)
            spots.sort(key=lambda s: _past_start(ctx, s.d_m))
        return spot

    def gap(a: _Spot, b: _Spot) -> float:
        g = (b.d_m - a.d_m) % ctx.length if closed else b.d_m - a.d_m
        return g or ctx.length  # one post on a lap: the whole lap

    for c in ctx.corners:
        d = _wrap(ctx, c.apex_m - ENTRY_M)
        apart = [min(abs(d - s.d_m), ctx.length - abs(d - s.d_m) if closed else math.inf) for s in spots]
        if min(apart, default=math.inf) >= SPACING_MIN_M:
            add(d, c.inside)
    if not spots:
        add(ctx.start_m, "L")
    done: set[tuple[float, float]] = set()
    while spots:
        pairs = list(zip(spots, spots[1:] + (spots[:1] if closed else [])))
        wanted = next(((a, b) for a, b in pairs if (a.d_m, b.d_m) not in done and gap(a, b) >= 2 * SPACING_MIN_M and
                       (gap(a, b) > SPACING_MAX_M or not sees(ctx, (a.e, a.n), (b.e, b.n)))), None)
        if wanted is None:
            return spots
        a, b = wanted
        done.add((a.d_m, b.d_m))  # once each: where nothing between them is clear, the gap stays
        add(a.d_m + gap(a, b) / 2, a.side)
    return spots


def plan(venue: Venue, ctx: Context) -> list[dict]:
    barriers = _barriers(venue, ctx)
    taken = _taken(venue, ctx, barriers)
    found: list[tuple[_Spot, dict]] = []
    facts = venue.facts.get("marshal_posts") or []
    named = [(a, m) for a in venue.buildings if (m := OSM_NAME.search(a.get("tags", {}).get("name", "")))]
    for f in facts:
        e, n = f["xy"]
        if f.get("on_road"):
            d = ctx.station(e, n)[0]
            spot = _spot(ctx, _wrap(ctx, d - ENTRY_M), _inside(ctx, d), taken, barriers)
        else:
            spot = _real(ctx, e, n)
        if spot is not None:
            found.append((spot, {"number": str(f["number"]), "from": "facts", "source": f.get("source"),
                                 "estimated": bool(f.get("estimated") or f.get("on_road"))}))
    if not facts:
        for area, m in named:
            c = shapely.MultiPoint(area["xy"]).centroid
            spot = _real(ctx, c.x, c.y)
            if spot is not None:
                found.append((spot, {"number": m.group(1).strip() or number(ctx, spot.d_m), "from": "osm",
                                     "osm": area["id"], "estimated": False}))
    if not facts and not named:
        found = [(s, {"number": number(ctx, s.d_m), "from": "rule", "estimated": True})
                 for s in _by_rule(ctx, taken, barriers)]
    found.sort(key=lambda x: _past_start(ctx, x[0].d_m))
    closed = is_closed(ctx.xy)
    out = []
    for i, (s, more) in enumerate(found):
        record = {**more, "e": round(s.e, 2), "n": round(s.n, 2), "d_m": round(s.d_m, 1), "side": s.side,
                  "moved_m": round(s.moved_m, 2)}
        if len(found) > 1 and (closed or i + 1 < len(found)):
            nxt = found[(i + 1) % len(found)][0]
            record["next_m"] = round((nxt.d_m - s.d_m) % ctx.length if closed else nxt.d_m - s.d_m, 1)
            record["sees_next"] = sees(ctx, (s.e, s.n), (nxt.e, nxt.n))
        out.append(record)
    return out


# =====================================================================================================================
# What
# =====================================================================================================================

def atlas(numbers: Sequence[str]) -> Image.Image:
    """The plain colours along the top, then a sign for each of `numbers`."""
    rows = 1 + math.ceil(len(numbers) / COLUMNS)
    size = (CELL_W * COLUMNS, 2 ** math.ceil(math.log2(rows * CELL_H)))
    img = Image.new("RGB", size, WHITE)
    d = ImageDraw.Draw(img)
    for i, colour in enumerate(SWATCHES.values()):
        d.rectangle([i * CELL_W, 0, (i + 1) * CELL_W - 1, CELL_H - 1], fill=colour)
    for k, text in enumerate(numbers):
        x, y = k % COLUMNS * CELL_W, (1 + k // COLUMNS) * CELL_H
        d.rectangle([x, y, x + CELL_W - 1, y + CELL_H - 1], fill=closures.SIGN_WHITE)
        font = lettering.fit(d, text, CELL_W * 0.84, CELL_H * 0.72)
        d.text((x + CELL_W / 2, y + CELL_H / 2), text, fill=closures.BLACK, font=font, anchor="mm")
    return img


def _share(i: int, height: int) -> tuple[float, float, float, float]:
    """An atlas cell in shares of the picture."""
    x, y = i % COLUMNS, i // COLUMNS * CELL_H
    return x / COLUMNS, y / height, (x + 1) / COLUMNS, (y + CELL_H) / height


def _cell(i: int, height: int, margin: float = 1.0) -> np.ndarray:
    """An atlas cell's corners: bottom left, bottom right, top right, top left as read."""
    x, y, w = i % COLUMNS * CELL_W, i // COLUMNS * CELL_H, CELL_W * COLUMNS
    u0, u1 = (x + margin) / w, (x + CELL_W - margin) / w
    v0, v1 = (y + margin) / height, (y + CELL_H - margin) / height
    return np.array([(u0, v1), (u1, v1), (u1, v0), (u0, v0)])


class _Hut:
    """One hut's faces in its own axes: x along the road the way it's driven, y towards the road, z up."""

    def __init__(self, height: int):
        self.height = height  # the atlas's
        self.quads: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def swatch(self, name: str) -> np.ndarray:
        return np.tile(_cell(list(SWATCHES).index(name), self.height).mean(axis=0), (4, 1))

    def quad(self, corners, normal, uv) -> None:
        self.quads.append((np.asarray(corners, float), np.asarray(normal, float), uv))

    def box(self, x0, x1, y0, y1, z0, z1, colour: str) -> None:
        uv = self.swatch(colour)
        self.quad([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], (0, -1, 0), uv)
        self.quad([(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)], (0, 1, 0), uv)
        self.quad([(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)], (-1, 0, 0), uv)
        self.quad([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)], (1, 0, 0), uv)
        self.quad([(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)], (0, 0, -1), uv)
        self.quad([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], (0, 0, 1), uv)

    def drum(self, x, y, z0, z1, r, colour: str, sides: int = 8) -> None:
        a = np.linspace(0, 2 * np.pi, sides + 1)
        px, py = x + r * np.cos(a), y + r * np.sin(a)
        uv = self.swatch(colour)
        for i in range(sides):
            j, mid = i + 1, (a[i] + a[i + 1]) / 2
            self.quad([(px[i], py[i], z0), (px[j], py[j], z0), (px[j], py[j], z1), (px[i], py[i], z1)],
                      (math.cos(mid), math.sin(mid), 0), uv)
            self.quad([(px[i], py[i], z1), (px[j], py[j], z1), (x, y, z1), (x, y, z1)], (0, 0, 1), uv)

    def mesh(self, at, along, road, frame: LocalFrame) -> Mesh:
        c = np.concatenate([q[0] for q in self.quads])
        n = np.repeat([q[1] for q in self.quads], 4, axis=0)
        e, north, z = at
        pos = frame.to_ac(e + c[:, 0] * along[0] + c[:, 1] * road[0], north + c[:, 0] * along[1] + c[:, 1] * road[1],
                          z + c[:, 2])
        nrm = np.column_stack([n[:, 0] * along[0] + n[:, 1] * road[0], n[:, 2],
                               Z_SIGN * (n[:, 0] * along[1] + n[:, 1] * road[1])])
        first = np.arange(0, len(c), 4)
        tri = np.concatenate([first[:, None] + [0, 1, 2], first[:, None] + [0, 2, 3]])
        p0, p1, p2 = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
        cross = np.cross(p1 - p0, p2 - p0)
        tri = np.where(((cross * nrm[tri[:, 0]]).sum(axis=1) >= 0)[:, None], tri, tri[:, [0, 2, 1]])
        tri = tri[np.linalg.norm(cross, axis=1) > 1e-9]  # a drum's top is triangles
        return Mesh("part", MATERIAL, pos.astype(np.float32), nrm.astype(np.float32),
                    np.concatenate([q[2] for q in self.quads]).astype(np.float32), tri.astype(np.int64))


def _hut(sign: int, height: int, slab_m: float, mirrored: bool) -> _Hut:
    """A hut on its slab. `mirrored`: the road is on its left as it's driven past, so seen from the front of the sign
    (from -x, looking along +x) y runs to the left and the sign's lettering is laid the other way round."""
    h, r, t = _Hut(height), HUT_M / 2, WALL_M
    h.box(-r, r, -r, r, -slab_m, 0.0, "slab")
    h.box(-r, r, r - t, r, 0.0, SILL_M, "wall")  # to the road
    h.box(-r, r, r - t, r, HEAD_M, TOP_M, "wall")
    for x0, x1 in ((-r, -r + t), (r - t, r)):
        h.box(x0, x1, -r + t, r - t, 0.0, SILL_M, "wall")
        h.box(x0, x1, -r + t, r - t, HEAD_M, TOP_M, "wall")
        h.box(x0, x1, r - 2 * t, r - t, SILL_M, HEAD_M, "grey")  # the posts at the front
        h.box(x0, x1, -r + t, -r + 6 * t, SILL_M, HEAD_M, "wall")
    d = DOOR_M / 2
    h.box(-r, -d, -r, -r + t, 0.0, TOP_M, "wall")  # the back, open at the doorway
    h.box(d, r, -r, -r + t, 0.0, TOP_M, "wall")
    h.box(-d, d, -r, -r + t, HEAD_M, TOP_M, "wall")
    h.box(-r - EAVES_M, r + EAVES_M, -r - EAVES_M, r + EAVES_M, TOP_M, TOP_M + ROOF_M, "roof")
    z = (HEAD_M + TOP_M) / 2
    x, w, k = -r - SIGN_M, SIGN_W / 2, -1.0 if mirrored else 1.0
    h.quad([(x, k * w, z - SIGN_H / 2), (x, -k * w, z - SIGN_H / 2), (x, -k * w, z + SIGN_H / 2),
            (x, k * w, z + SIGN_H / 2)], (-1, 0, 0), _cell(COLUMNS + sign, height))
    for dy in (0.0, 0.25):  # two extinguishers hung under the sign, by the back
        ex, ey = -r - EXTINGUISHER_R, -r + 0.25 + dy
        h.drum(ex, ey, 0.15, 0.15 + EXTINGUISHER_H, EXTINGUISHER_R, "red")
        h.drum(ex, ey, 0.15 + EXTINGUISHER_H, 0.23 + EXTINGUISHER_H, 0.03, "black", 6)
    return h


def _facing(ctx: Context, r: dict) -> float:
    """How far (radians, anticlockwise) to turn a post's flags from square across the road there, so they face the
    drivers coming to it round a bend."""
    d = r["d_m"] - FACE_BACK_M
    p = ctx.at(_wrap(ctx, d))
    turn = math.atan2(r["n"] - p["n"], r["e"] - p["e"]) - ctx.at(r["d_m"])["heading"]
    turn = (turn + math.pi) % (2 * math.pi) - math.pi
    return min(max(turn, -FACE_TURN_MAX), FACE_TURN_MAX)


def _marshals(at, along, road, post: int, seed: int, frame: LocalFrame, turn: float = 0.0) -> tuple[list[Mesh], list[Mesh]]:
    """The people in a hut whose floor's middle is `at`: those who only stand there, and the meshes the flags' script
    swaps: the one who waves the flags, at rest and waving, and the flags, turned by `turn` (`_facing`)."""
    def person(f, x, y, look) -> Mesh:
        e, n = np.array(at[:2]) + x * along + y * road
        pos, nrm, tri = spectators._to_ac(np.concatenate(f.pos), np.concatenate(f.nrm), np.concatenate(f.tri),
                                          (e, n, at[2]), math.atan2(look[1], look[0]), frame)
        return Mesh("part", spectators.MATERIAL, pos.astype(np.float32), nrm.astype(np.float32),
                    np.concatenate(f.uv).astype(np.float32), tri.astype(np.int64))

    standing, swapped = [], []
    for i, (x, y, way) in enumerate(PEOPLE):
        rng = np.random.default_rng([seed, i])
        pose = str(rng.choice(POSES))
        look = road + way * rng.uniform(0.6, 1.4) * along
        dressed = int(rng.integers(2 ** 31))  # the same person at rest and waving
        idle = person(spectators.figure(np.random.default_rng(dressed), pose, overalls=True), x, y, look)
        if i:
            standing.append(idle)
            continue
        idle.name = f"{marshal_flags.IDLE}{post}"
        f = spectators.figure(np.random.default_rng(dressed), "flag", overalls=True)
        heading = math.atan2(road[1], road[0]) + turn
        waver = person(f, x, y, (math.cos(heading), math.sin(heading)))
        waver.name, waver.visible = f"{marshal_flags.WAVER}{post}", False
        e, n = np.array(at[:2]) + x * along + y * road
        swapped += [idle, waver, *marshal_flags.meshes(post, (e, n, at[2]), heading, f.scale, frame)]
    return standing, swapped


def build(records: list[dict], ctx: Context) -> Built:
    if not records:
        return Built()
    numbers = list(dict.fromkeys(r["number"] for r in records))
    image = atlas(numbers)
    parts, people, flags, zones, out = [], [], [], [], []
    for r in records:
        p = ctx.at(r["d_m"])
        along = np.array([math.cos(p["heading"]), math.sin(p["heading"])])
        left = np.array([-along[1], along[0]])
        road = -left if r["side"] == "L" else left
        foot = _footprint(ctx, r["e"], r["n"], r["d_m"])
        under = np.array(foot.exterior.coords[:4])
        h = np.asarray(ctx.ground(under[:, 0], under[:, 1]), float)
        h = h[np.isfinite(h)]
        if not len(h):
            out.append({**r, "left_out": "no_ground"})
            continue
        floor, low = float(h.max()) + 0.05, float(h.min())
        at = (r["e"], r["n"], floor)
        # Read from the approach, looking along the road: the lettering starts on the left, the road's side of a hut
        # on the right of the road.
        hut = _hut(numbers.index(r["number"]), image.height, floor - low + SINK_M, mirrored=r["side"] == "L")
        parts.append(hut.mesh(at, along, road, ctx.frame))
        standing, swapped = _marshals(at, along, road, len(out), int(round(r["d_m"] * 10)), ctx.frame,
                                      _facing(ctx, r))
        people += standing
        flags += swapped
        box = _Hut(image.height)
        box.box(-HUT_M / 2, HUT_M / 2, -HUT_M / 2, HUT_M / 2, low - floor - COLLIDER_BELOW_M, TOP_M, "grey")
        solid = box.mesh(at, along, road, ctx.frame)
        solid.renderable = False
        parts.append(solid)
        zones.append(foot.buffer(EAVES_M + 0.5, join_style="mitre"))
        out.append({**r, "h": round(floor, 2), "people": len(PEOPLE)})
    material = Material(MATERIAL, TEXTURE, properties=dict(closures.KN5_PROPERTIES),
                        night_diffuse=closures.NIGHT_DIFFUSE[closures.MATERIAL])
    meshes = closures.merge(parts, prefix=MESH_PREFIX) + closures.merge(people, prefix=PEOPLE_PREFIX) + flags
    return Built(meshes=meshes, materials={MATERIAL: material, **spectators.materials(), **marshal_flags.materials()},
                 textures={TEXTURE: image, spectators.TEXTURE: spectators.atlas(),
                           marshal_flags.TEXTURE: marshal_flags.atlas()}, records=out,
                 zones=shapely.union_all(zones) if zones else None,
                 words={TEXTURE: [_share(COLUMNS + k, image.height) for k in range(len(numbers))]})
