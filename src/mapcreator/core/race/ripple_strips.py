"""Ripple strips: the painted concrete kerbs along the edges of a race track's corners.

Where they are comes from the venue's facts (`ripple_strips`, traced from open aerial photos). Without those they follow
a rule taken from Baskerville Raceway's own strips, as measured on theLIST's 2024 aerial photo (CC BY 3.0 AU), and their
records are marked `estimated`:

- one on the inside of each corner, INSIDE_M long about its tightest place; round a corner turning LONG_TURN_DEG or
  more, LONG_SHARE of the corner's length;
- one on the outside on the way out, from OUTSIDE_AFTER_M past the tightest place, OUTSIDE_M long. It stops
  BETWEEN_M short of the next strip on that side, and is left out if that makes it under SHORTEST_M;
- none on the way in, where Baskerville has none;
- neither at a corner the venue's facts say has none (`no_ripple_strips`), nor anywhere up a hillclimb, whose narrow road
  is nothing like Baskerville's, or round an oval (`oval`, or `banking`).

Where the rule is followed, a link road's own corners (`layouts`) have theirs too, wherever the link is a road of its
own and not the loop's or an earlier link's.

**Shape.** A strip starts level at the road's edge and rises evenly to its back, or as far as clears the ground there,
then slopes down to the verge. Where that ground is a bank it stops short. There's
no step anywhere a tyre can reach: the ends rise from nothing, and the front is tucked under the road's edge. The FIA's
circuit drawing format names kerbs rising 50 mm at the back for the inside of corners. For exits it names ones sinking
25 or 50 mm, which the verge under a strip here can't do, so an exit strip rises 25 mm instead. Real heights at either
Tasmanian track aren't known: every height is an estimate. What's drawn is what's driven (`1KERB_###`); the rumble is
the surface's own sound and vibration.
"""

from __future__ import annotations

import numpy as np
import shapely
from PIL import Image

from mapcreator.core.circuit import is_closed
from mapcreator.core.mesh import _grid_triangles, _mesh
from mapcreator.core.race import OVERHEAD_M, Built, Context, Venue, layouts
from mapcreator.core.scene import Material
from mapcreator.core.textures import tileable_noise

# -- where, with no facts (Baskerville: inside 14-34 m, and 82 m of a 125 m corner; outside 59-86 m, from 0-23 m past)
INSIDE_M = 22.0
LONG_TURN_DEG = 150.0
LONG_SHARE = 0.65
OUTSIDE_AFTER_M = 15.0
OUTSIDE_M = 70.0
BETWEEN_M = 5.0
SHORTEST_M = 10.0
BARE_WITHIN_M = 30.0  # a corner known to have none is this near the place the facts give, or this layout hasn't got it
SLIVER_M = 0.3  # a patch no wider than twice this along the road's edge is no mouth
ON_SEAL_M = 0.05
WALL_GAP_M = 0.5  # no nearer than this to a mapped barrier
RUN_OFF_KEYS = ("GRASS", "SAND", "RUNOFF")  # ground a strip may lie beside; any other patch is a road
# -- shape, by place: width (measured, +-0.2 m), rise at the back (estimate), how far each end takes to reach them, and
# the length of a painted block (measured: 1.7-3.4 m inside, 0.95 m outside)
SHAPES = {"inside": {"width_m": 1.0, "rise_m": 0.05, "taper_m": 2.0, "block_m": 2.5},
          "outside": {"width_m": 1.1, "rise_m": 0.025, "taper_m": 8.0, "block_m": 0.95}}
END_WIDTH = 0.15  # of the full width, at the very end
CLEAR_M = 0.01  # the painted face stands at least this far above the ground under it
FACE_BEND = 0.35  # the painted face may bend this far across it, where the ground beside the road's edge stands higher
BACK_MIN_M = 0.3
BACK_RUN = 5.0  # the back slope runs this many times its fall
BACK_REACH_M = 1.9  # and ends within the 2 m verge
SINK_M = 0.02  # its foot, below the verge
TUCK_M, TUCK_SINK_M = 0.03, 0.005  # the front reaches this far in under the road's edge, and this far below it
ROW_M = 0.5  # a row of points at least this often, so the grass beside a tight bend doesn't come up through the strip,
# nor where the verge soon tilts another way, just past a bridge (at 1 m it did at the Nürburgring, by 2 mm)
CLIMB = 0.04  # at its ends a strip's top climbs no faster than this along the road (at PF International, beside a verge
# 12 cm up, it stood 17 cm up a metre from its start, and a car on the road's edge took 1.3 g there)
BANK_RISE = 0.3  # where the ground climbs more steeply than this (a race track's verge climbs by 0.25), it's a bank, and
BANK_MIN_M = 0.4  # the strip narrows to stop short of it, to this at the least

COLOURS = {"white": (222, 220, 212), "red": (172, 44, 38), "blue": (104, 158, 204)}
DEFAULT_COLOURS = ("red", "white")
PAINTED = 0.75  # this much of the texture is the painted top; the rest, the back slope, is bare concrete
CONCRETE = (140, 134, 126)
# As a town road's concrete kerb's (`track_stage.MATERIAL_PROPS`): paint on concrete, a little sheen.
PAINT = {"ksAmbient": 0.35, "ksDiffuse": 0.42, "ksSpecular": 0.04, "ksSpecularEXP": 20.0}


def plan(venue: Venue, ctx: Context) -> list[dict]:
    facts = venue.facts.get("ripple_strips")
    ruled = ctx.closed and not {"banking", "oval"} & venue.facts.keys()
    records = [_from_fact(f, ctx) for f in facts] if facts else _by_rule(venue, ctx) if ruled else []
    found = [part for r in records for part in _clear(r, venue, ctx)]
    return found if facts or not ruled else found + _on_links(venue, ctx, found)


def _on_links(venue: Venue, ctx: Context, found: list[dict]) -> list[dict]:
    """The rule's strips along the link roads. `ctx` is the loop's from here on, so each carries its own `edge`: a row
    of (metres along its layout, east, north, height, the way out) for each of the strip's."""
    taken = [_middle(r, *_edge(r["side"], _rows(r, ctx), ctx)) for r in found]
    out = []
    for walk in layouts.walks(venue, ctx):
        if walk.swap is None:
            continue
        own, link = layouts.road(walk, ctx), layouts.line(walk, ctx).link
        for r in _by_rule(venue, own, link & ~layouts.on_oval(walk, own.xy)):
            for part in _clear(r, venue, own, taken):
                d = _rows(part, own)
                e, n, h, way = _edge(part["side"], d, own)
                tarmac = np.asarray(ctx.ground(e - way[:, 0] * TUCK_M, n - way[:, 1] * TUCK_M), dtype=float)
                h = np.where(np.isfinite(tarmac), tarmac, h)
                part["edge"] = np.round(np.column_stack([d, e, n, h, way]), 4).tolist()
                taken.append(_middle(part, e, n, h, way))
                out.append({**part, "layout": walk.key})
    return out


def _record(side: str, place: str, a: float, b: float, estimated: bool, **known) -> dict:
    r = {"side": side, "place": place, "from_m": a, "to_m": b, "colours": list(DEFAULT_COLOURS), **SHAPES[place],
         "estimated": estimated}
    return {**r, **{k: v for k, v in known.items() if v is not None}}


def _from_fact(fact: dict, ctx: Context) -> dict:
    """A traced strip: the side and stretch of the route its line lies beside, whichever way the route runs."""
    xy = np.asarray(fact["xy"], dtype=float)
    (a, _), (b, _) = ctx.station(*xy[0]), ctx.station(*xy[-1])
    _, off = ctx.station(*xy[len(xy) // 2])
    if is_closed(ctx.xy):
        if (b - a) % ctx.length > ctx.length / 2:
            a, b = b, a
        b = a + (b - a) % ctx.length
    else:
        a, b = min(a, b), max(a, b)
    return _record("L" if off > 0 else "R", fact["place"], a, b, bool(fact.get("estimated")),
                   **{k: fact.get(k) for k in ("width_m", "rise_m", "block_m", "colours")})


def _by_rule(venue: Venue, ctx: Context, where: np.ndarray | None = None) -> list[dict]:
    """The rule's strips; with `where`, a mask of the stations, only those of the corners whose tightest place it has."""
    closed = is_closed(ctx.xy)
    bare = {_nearest_corner(f["xy"], ctx) for f in venue.facts.get("no_ripple_strips", ())
            if shapely.LineString(ctx.xy).distance(shapely.Point(f["xy"])) <= BARE_WITHIN_M}
    inside, outside, wanted = [], [], []
    for i, c in enumerate(ctx.corners):
        if i in bare:
            continue
        if where is None or where[int(round((c.apex_m % ctx.length) / ctx.s[1])) % len(where)]:
            wanted += [len(inside)]
        if c.turn_deg >= LONG_TURN_DEG:
            half = max(INSIDE_M, LONG_SHARE * (c.to_m - c.from_m)) / 2
            mid = min(max(c.apex_m, c.from_m + half), max(c.to_m - half, c.from_m + half))
        else:
            half, mid = INSIDE_M / 2, c.apex_m
        inside.append(_record(c.inside, "inside", mid - half, mid + half, True))
        a = c.apex_m + OUTSIDE_AFTER_M
        outside.append(_record("R" if c.inside == "L" else "L", "outside", a, a + OUTSIDE_M, True))
    for r in outside:
        for other in inside + outside:
            if other is r or other["side"] != r["side"]:
                continue
            gap = other["from_m"] - r["from_m"]
            gap = gap % ctx.length if closed else gap
            if gap > 0:
                r["to_m"] = min(r["to_m"], r["from_m"] + gap - BETWEEN_M)
    found = [side[i] for side in (inside, outside) for i in wanted]
    if not closed:
        for r in found:
            r["from_m"], r["to_m"] = max(r["from_m"], float(ctx.s[0])), min(r["to_m"], float(ctx.s[-1]))
    return sorted((r for r in found if r["to_m"] - r["from_m"] >= SHORTEST_M), key=lambda r: r["from_m"])


def _nearest_corner(xy, ctx: Context) -> int | None:
    """Which of the corners has its tightest place nearest to `xy`, along the route."""
    at, _ = ctx.station(*xy)

    def away(c):
        d = abs(c.apex_m - at)
        return min(d, ctx.length - d) if is_closed(ctx.xy) else d

    return min(range(len(ctx.corners)), key=lambda i: away(ctx.corners[i]), default=None)


def _clear(r: dict, venue: Venue, ctx: Context, taken: list | None = None) -> list[dict]:
    """The strip less where a pit lane or a link road leaves the edge it lies on, or the road is on a bridge, whose kerb and
    wall stand there, and, for one put there by the rule, where a barrier OSM maps stands on it or right behind it. On a link, `taken` is the strips there are: it's kept off
    them and off the loop."""
    d = _rows(r, ctx)
    mid = r["width_m"] / 2
    edge = _edge(r["side"], d, ctx)
    points = shapely.points(shapely.get_coordinates(_middle(r, *edge)))
    others = [p.outline for p in ctx.patches if p.key and p.key not in RUN_OFF_KEYS]
    others += [ctx.road] if taken is not None and ctx.road is not None else []
    near = [g for g in others if shapely.dwithin(g, points, r["width_m"]).any()]
    roads = list(taken or [])
    if ctx.bridge_kerbs is not None and shapely.dwithin(ctx.bridge_kerbs, points, r["width_m"]).any():
        roads.append(ctx.bridge_kerbs)
    if near:
        # A patch's outline may run over the road, and a little out of its far side: only what's beside the road counts.
        own = shapely.LineString(ctx.xy).buffer(float(max(ctx.half_left.max(), ctx.half_right.max())))
        roads += [part for g in near for part in shapely.get_parts(g.difference(own))
                  if not part.buffer(-SLIVER_M).is_empty]
    walls = [shapely.LineString(b["xy"]) for b in venue.barriers if len(b["xy"]) > 1] if r["estimated"] else []
    if not near and not roads and not walls:
        return [r]
    free = (shapely.distance(shapely.union_all(roads), points) > r["width_m"]) if roads else np.ones(len(d), bool)
    if taken is not None:  # nor on seal they share, whose edge is another road's
        free &= ~shapely.intersects(shapely.union_all(others).buffer(-ON_SEAL_M), shapely.points(*edge[:2]))
    if walls:
        free &= shapely.distance(shapely.union_all(walls), points) > mid + WALL_GAP_M
    if free.all():
        return [r]
    edges = np.flatnonzero(np.diff(np.concatenate([[False], free, [False]]).astype(int)))
    runs = [(float(d[a]), float(d[b - 1])) for a, b in zip(edges[::2], edges[1::2], strict=True)]
    return [{**r, "from_m": a, "to_m": b} for a, b in runs if b - a >= SHORTEST_M]


def _middle(r: dict, e: np.ndarray, n: np.ndarray, _, out: np.ndarray) -> shapely.LineString:
    """The line along the middle of a strip whose front edge is `_edge`."""
    return shapely.LineString(np.column_stack([e, n]) + out * (r["width_m"] / 2))


def _rows(r: dict, ctx: Context) -> np.ndarray:
    """Where along the route the strip has a row of points: at its ends, and wherever the road has one."""
    a, b = r["from_m"], r["to_m"]
    s = ctx.s
    if is_closed(ctx.xy):
        s = np.unique(np.concatenate([ctx.s + k * ctx.length for k in range(int(np.floor(a / ctx.length)),
                                                                            int(np.floor(b / ctx.length)) + 1)]))
    return np.concatenate([[a], s[(s > a + 0.05) & (s < b - 0.05)], [b]])


def _edge(side: str, d: np.ndarray, ctx: Context) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The road's edge as built at `d`: east, north, height, and the way out from the road (a unit vector each)."""
    sign, half, slope = (1.0, ctx.half_left, ctx.slope_left) if side == "L" else (-1.0, ctx.half_right,
                                                                                 ctx.slope_right)
    out = sign * np.column_stack([-np.sin(ctx.heading), np.cos(ctx.heading)])
    at = np.mod(d, ctx.length) if is_closed(ctx.xy) else d

    def f(a):  # straight between stations, as the road's own edge is
        return np.interp(at, ctx.s, a)

    way = np.column_stack([f(out[:, 0]), f(out[:, 1])])
    return (f(ctx.xy[:, 0] + out[:, 0] * half), f(ctx.xy[:, 1] + out[:, 1] * half), f(ctx.z - slope * half),
            way / np.linalg.norm(way, axis=1, keepdims=True))


def _finer(d: np.ndarray, *lines: np.ndarray) -> tuple[np.ndarray, ...]:
    """`d` with rows between its own where they're more than ROW_M apart, and each of `lines` at them, straight between
    its own: the road's edge is too."""
    count = np.maximum(np.ceil(np.diff(d) / ROW_M - 1e-6).astype(int), 1)
    at = np.concatenate([a + np.arange(k) * (b - a) / k for a, b, k in zip(d[:-1], d[1:], count, strict=True)] + [d[-1:]])
    return at, *(np.interp(at, d, x) if x.ndim == 1 else np.column_stack([np.interp(at, d, c) for c in x.T])
                 for x in lines)


def _taper(along: np.ndarray, stands: np.ndarray, taper: float) -> np.ndarray:
    """The share of its full size a strip has at each row, growing from its start. `stands`: how high over the road's
    edge its top is at full size. Beside a verge that climbs that's far more than the strip's own rise, and it takes
    longer to get there, or a car running along the road's edge hits it as a step."""
    half = along[-1] / 2
    for _ in range(4):
        taper = max(taper, float(stands[along <= taper].max()) / CLIMB)
    return np.clip(along / min(taper, half), 0.0, 1.0)


def _strip(r: dict, name: str, ctx: Context):
    """One strip's mesh, and the ground it covers."""
    if "edge" in r:  # a link's
        d, e, n, h, *out = np.asarray(r["edge"], dtype=float).T
        out = np.column_stack(out)
    else:
        d = _rows(r, ctx)
        e, n, h, out = _edge(r["side"], d, ctx)
    d, e, n, h, out = _finer(d, e, n, h, out)
    along = d - d[0]

    def ground(off):
        g = np.asarray(ctx.ground(e + out[:, 0] * off, n + out[:, 1] * off), dtype=float)
        seen = np.isfinite(g)
        if seen.any():  # a row right on the seam between two pieces of ground sees neither: it goes by those beside it
            g = np.where(seen, g, h + np.interp(d, d[seen], (g - h)[seen]))
        return np.where(g < h + OVERHEAD_M, g, h)  # nor under a bridge, whose deck is the top there

    stands = np.minimum(np.maximum(ground(r["width_m"]) - h, 0.0), BANK_RISE * r["width_m"]) + r["rise_m"]
    run = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(e), np.diff(n)))])  # inside a hairpin, half the road's own
    back = _taper(run[-1] - run[::-1], stands[::-1], r["taper_m"])[::-1]
    full = np.minimum(_taper(run, stands, r["taper_m"]), back)
    width = r["width_m"] * (END_WIDTH + (1 - END_WIDTH) * full)
    top = h + r["rise_m"] * full

    for _ in range(6):
        bank = (width > BANK_MIN_M) & (ground(width) - h > BANK_RISE * width + r["rise_m"])
        width = np.where(bank, np.maximum(0.8 * width, BANK_MIN_M), width)
    # Sealed run-off, or a verge that climbs, can stand higher than the road's edge: the strip still shows above it.
    top = np.max([top, *(h + (ground(k * width) - h) / k + CLEAR_M * full for k in (0.6, 0.8)),
                  ground(width) + r["rise_m"] * full], axis=0)
    bend = np.maximum(h + FACE_BEND * (top - h), ground(FACE_BEND * width) + CLEAR_M * full)

    # The back slope runs out until it's as gentle as BACK_RUN over the ground there, which is falling too.
    back = np.full(len(d), BACK_MIN_M)
    for _ in range(6):
        back = np.clip(BACK_RUN * (top + SINK_M - ground(width + back)), BACK_MIN_M, BACK_REACH_M - width)
    foot = width + back
    offs = np.column_stack([np.full(len(d), -TUCK_M), np.zeros(len(d)), FACE_BEND * width, width, foot])
    hs = np.column_stack([h - TUCK_SINK_M, h, bend, top, np.minimum(ground(foot), top) - SINK_M])
    es, ns = e[:, None] + out[:, :1] * offs, n[:, None] + out[:, 1:] * offs

    pair = 2 * r["block_m"]
    pairs = max(1.0, round(2 * along[-1] / pair) / 2)  # whole blocks from end to end
    u = np.repeat(along / along[-1] * pairs, 5)
    v = np.tile([0.0, 0.0, FACE_BEND * PAINTED, PAINTED, 1.0], len(d))
    mesh = _mesh(name, _look(r), ctx.frame.to_ac(es, ns, hs).reshape(-1, 3), _grid_triangles(len(d), 5),
                 np.column_stack([u, v]))
    ring = np.concatenate([np.column_stack([es[:, 1], ns[:, 1]]), np.column_stack([es[:, 4], ns[:, 4]])[::-1]])
    return mesh, shapely.make_valid(shapely.Polygon(ring))


def _look(r: dict) -> str:
    return "ripple_" + "_".join(r["colours"])


def texture(colours: list[str], size: int = 256, seed: int = 131) -> Image.Image:
    """Two painted blocks side by side, worn and dusty: one pair of the strip's colours, above the bare back."""
    a = np.zeros((size, size, 3))
    a[:, :size // 2], a[:, size // 2:] = COLOURS[colours[0]], COLOURS[colours[1]]
    grain = tileable_noise(size, 0.4, seed)[..., None]
    worn = np.clip((tileable_noise(size, 1.2, seed + 1)[..., None] - 0.6) * 2.0, 0.0, 0.5)
    a[round(PAINTED * size):] = CONCRETE
    a = a * (0.88 + 0.16 * grain) * (1 - worn) + np.array(CONCRETE) * worn
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def build(records: list[dict], ctx: Context) -> Built:
    built = Built(records=records)
    zones = []
    for i, r in enumerate(records):
        mesh, zone = _strip(r, f"1KERB_{i + 1:03d}", ctx)
        built.meshes.append(mesh)
        zones.append(zone)
        look = _look(r)
        if look not in built.materials:
            built.materials[look] = Material(look, texture=look, properties=PAINT)
            built.textures[look] = texture(r["colours"])
    built.zones = shapely.union_all(zones) if zones else None
    return built
