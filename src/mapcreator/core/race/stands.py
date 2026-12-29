"""A race track's grandstands: rows of benches on a frame, on the footprints OpenStreetMap has (`building=grandstand`).

Only mapped stands are built, and the buildings a venue's facts say are ones (`stands`): some speedways' are mapped as
plain buildings. Its longer side nearest the track is the front. The rows climb away from it, ROW_M deep and RISE_M high
each, as many as fit the footprint's depth and no more than ROWS_MAX; where OSM has the stand's `height`, they climb to
that. It has a roof where OSM says so (`covered=yes`, a `roof:shape` or a `building:part=roof` over it). The rows, and
otherwise their height and the roof's, are estimates.

A stand that bends with the track (a speedway's is one outline up to 1.3 km long) is built in straight pieces along its
front, as seen from the road (`_along`), each as deep as the outline is there. Neighbours share an end, cut on the
mitre: `splay`, how far each end runs along the front for every metre back.

A stand is solid, and its footprint is this item's zone, so the ordinary building there is left out. Its record's `rows`
are where people may stand (`core.race.crowd`).
"""

from __future__ import annotations

import numpy as np
import shapely

from mapcreator.core import facades
from mapcreator.core.buildings import COLLIDER_M, _Builder, _number
from mapcreator.core.race import Built, Context, Venue
from mapcreator.core.scene import Material, in_pieces

ITEM = "stands"
REACH_M = 120.0  # a stand further from the road than this faces something else
ROW_M, RISE_M = 0.8, 0.4
RISES_M = (0.15, 0.8)  # what the rows may rise by, where OSM says how high the stand is: Daytona's has four levels, 0.7 m a row
ROWS_MAX = 60
FRONT_M = 0.9  # the first row's height over the ground
MIN_SIDE_M = 2.0
SINK_M = 0.5
ROOF_M = 3.2  # over the back row
ROOF_THICK_M = 0.25
POST_EVERY_M = 6.0
SQUARE = 0.85  # an outline that fills less of its box than this isn't a straight stand
LOOK_EVERY_M = 2.0  # along the road, at a stand that isn't
STEP_M = 4.0  # from one look to the next: the front steps in or out there, and a new piece starts
OFF_FRONT_M = 1.0  # as far as a piece's front may be from the outline's
PIECE_M = 60.0  # the longest piece, and
PIECE_MIN_M = 5.0  # the shortest
TOWER_LOOKS = 17  # looks at the outline its depth is the middle of: what sticks out behind for less is a stair tower
SAME_DEPTH = 0.15  # how much the depth may differ within a piece
MOST_OF_IT = 0.75  # of a stand's outline: what's seen of it from the road is enough
AISLE_M = 3.0  # a gap in the outline no wider than this isn't its back
FENCE_REACH_M = 25.0  # a barrier this near the road's edge is the track's, and
FENCE_ROOM_M = 1.5  # a stand's front is this far behind it, or
EDGE_ROOM_M = 4.0  # behind the road's edge where there's none
FRAME, BENCH = "stand_frame", "stand_bench"
PROPERTIES = {"ksAmbient": 0.38, "ksDiffuse": 0.5, "ksSpecular": 0.05, "ksSpecularEXP": 20.0}


def _covered(b: dict, venue: Venue) -> bool:
    tags = b["tags"]
    if tags.get("covered") == "yes" or tags.get("roof:shape"):
        return True
    own = shapely.make_valid(shapely.Polygon(b["xy"]))
    return any(p["tags"].get("building:part") == "roof" and shapely.make_valid(shapely.Polygon(p["xy"])).intersects(own)
               for p in venue.buildings if len(p["xy"]) > 3)


def plan(venue: Venue, ctx: Context) -> list[dict]:
    """A record for each stand, or piece of one: its front's two ends, left then right as seen from the track, how deep it
    is and how many rows it has."""
    route, taken, out = shapely.LineString(ctx.xy), [], {}
    named = {f["way"] for f in venue.facts.get("stands") or []}
    fences = [b["line"] for b in ctx.records.get("barriers", ()) if len(b.get("line", ())) > 1]
    trackside = shapely.MultiLineString([np.asarray(f, dtype=float)[:, :2] for f in fences]) if fences else None
    mapped = [(shapely.make_valid(shapely.Polygon(b["xy"])), b) for b in venue.buildings
              if (b["tags"].get("building") == "grandstand" or b["id"] in named) and len(b["xy"]) > 3]
    for outline, b in sorted(mapped, key=lambda m: m[0].distance(route)):  # the nearest first: the ones behind start there
        box = shapely.Polygon(b["xy"]).minimum_rotated_rectangle
        if box.geom_type != "Polygon" or outline.distance(route) > REACH_M:
            continue
        clear = not box.intersects(ctx.tarmac)
        parts = [] if clear and outline.area >= SQUARE * box.area else _along(
            outline.difference(shapely.union_all(taken)), ctx, route, trackside)
        if not parts and clear and box.distance(route) <= REACH_M:
            parts = _straight(box, route)
        roof, own = _covered(b, venue), []
        for k, part in enumerate(parts):
            (a, z), depth = part["front"], part["depth_m"]
            at, _ = ctx.station(*((a + z) / 2))
            taken.append(_area(part["front"], part.get("splay", (0.0, 0.0)), depth))
            rows = int(np.clip((depth + 0.01) // ROW_M, 1, ROWS_MAX))
            own.append({"item": ITEM, "way": b["id"], "front": [np.round(a, 3).tolist(), np.round(z, 3).tolist()],
                        "depth_m": round(depth, 2), "rows": rows, "roof": roof, "at_m": round(at, 1),
                        "source": "OpenStreetMap", "licence": "ODbL", "estimated": True}
                       | ({"piece": k, "splay": part["splay"]} if "splay" in part else {})
                       | _rise(b["tags"], rows, roof))
        out[b["id"]] = own
    return [r for _, b in mapped for r in out.get(b["id"], ())]


def _rise(tags: dict, rows: int, roof: bool) -> dict:
    """Its rows' own height, where OSM has the stand's, and it's one that people could sit on."""
    height = _number(tags.get("height")) if "ft" not in str(tags.get("height")) else None
    if height is None or rows < 2:
        return {}
    rise = (height - FRONT_M - (ROOF_M + ROOF_THICK_M if roof else 0.0)) / (rows - 1)
    return {"rise_m": round(rise, 3)} if RISES_M[0] <= rise <= RISES_M[1] else {}


def _straight(box: shapely.Polygon, route: shapely.LineString) -> list[dict]:
    """A straight stand, on its outline's box."""
    ring = np.asarray(shapely.geometry.polygon.orient(box).exterior.coords)
    sides = [(ring[i], ring[i + 1]) for i in range(4)]
    long = max(float(np.hypot(*(b1 - a1))) for a1, b1 in sides)
    # Of the longer sides (both pairs, where it's nearly square) the one whose middle is nearest the road.
    a, z = min((s for s in sides if np.hypot(*(s[1] - s[0])) >= 0.9 * long),
               key=lambda s: route.distance(shapely.Point((s[0] + s[1]) / 2)))
    depth = box.area / float(np.hypot(*(z - a)))
    return [{"front": (a, z), "depth_m": depth}] if depth >= MIN_SIDE_M else []


def _along(outline: shapely.Geometry, ctx: Context, route: shapely.LineString,
           trackside: shapely.Geometry | None) -> list[dict]:
    """A stand that bends, in straight pieces: where lines straight out from the road, one every LOOK_EVERY_M, first meet
    its outline and leave it. Looked at from one stretch of the road only, the one that sees most of it, or straight
    back from its own front where that shows far more: it stands at an angle to the road. A piece on the tarmac is left
    out."""
    def size(pieces):
        return sum(_area(p["front"], p["splay"], p["depth_m"]).area for p in pieces)

    best: list[dict] = []
    d = np.arange(0.0, ctx.length, LOOK_EVERY_M)
    heading = np.interp(d, ctx.s, np.unwrap(ctx.heading))
    at = np.column_stack([np.interp(d, ctx.s, ctx.xy[:, k]) for k in (0, 1)])
    near = shapely.distance(shapely.points(at), outline) <= REACH_M
    for side, half in ((1.0, ctx.half_left), (-1.0, ctx.half_right)):
        out = side * np.column_stack([-np.sin(heading), np.cos(heading)])
        edge = np.interp(d, ctx.s, half)
        seen = np.full((len(d), 2), np.nan)
        for i in np.flatnonzero(near):
            span = _seen(outline, at[i], out[i], edge[i] + EDGE_ROOM_M, trackside)
            if span is not None and not route.crosses(shapely.LineString([at[i] + out[i], at[i] + out[i] * span[0]])):
                seen[i] = span
        for run in _stretches(np.isfinite(seen[:, 0]), ctx.closed):
            best = max(best, _pieces(at[run], heading[run], out[run], seen[run], side), key=size)
    if size(best) < MOST_OF_IT * outline.area:
        box = outline.minimum_rotated_rectangle
        ring = np.asarray(shapely.geometry.polygon.orient(box).exterior.coords)
        long = int(np.hypot(*(ring[2] - ring[1])) > np.hypot(*(ring[1] - ring[0])))
        a, z = min((ring[k:k + 2] for k in (long, long + 2)), key=lambda e: route.distance(shapely.Point(e.mean(axis=0))))
        length = float(np.hypot(*(z - a)))
        way = (z - a) / length
        at = a + np.linspace(0.0, length, max(int(length / LOOK_EVERY_M), 2) + 1)[:, None] * way
        at[[0, -1]] += np.outer((0.05, -0.05), way)
        out = np.tile((-way[1], way[0]), (len(at), 1))
        seen = np.array([_seen(outline, p - o, o, 0.0, None) or (np.nan, np.nan) for p, o in zip(at, out)])
        for run in _stretches(np.isfinite(seen[:, 0]), False):
            own = _pieces(at[run] - out[run], np.full(len(run), np.arctan2(way[1], way[0])), out[run], seen[run], 1.0)
            if size(own) * MOST_OF_IT > size(best):
                best = own
    return [p for p in best if not _area(p["front"], p["splay"], p["depth_m"]).intersects(ctx.tarmac)]


def _seen(outline, at, out, least: float, trackside) -> tuple[float, float] | None:
    """How far out from `at` the outline starts and ends, on a line straight out from there: from `least` on, or from
    behind the track's own barrier, and past the gaps no wider than an aisle."""
    line = shapely.LineString([at, at + out * (REACH_M + ROWS_MAX * ROW_M)])
    parts = [p for p in shapely.get_parts(line.intersection(outline)) if p.geom_type == "LineString" and not p.is_empty]
    if not parts:
        return None
    ends = sorted(sorted(((np.asarray(p.coords) - at) @ out).tolist()) for p in parts)
    lo, hi = ends[0][0], ends[0][-1]
    for e in ends[1:]:
        if e[0] - hi > AISLE_M:
            break
        hi = max(hi, e[-1])
    lo = max(lo, least)
    if trackside is not None:
        crossed = shapely.get_coordinates(line.intersection(trackside)) - at
        reach = [x for x in crossed @ out if 0 < x - (least - EDGE_ROOM_M) <= FENCE_REACH_M]
        lo = max([lo, *(x + FENCE_ROOM_M for x in reach)])
    return (lo, hi) if lo <= REACH_M and hi - lo >= MIN_SIDE_M else None


def _stretches(seen: np.ndarray, closed: bool) -> list[np.ndarray]:
    """The runs of stations in a row that see the stand, round the join of a lap too."""
    k = np.flatnonzero(seen)
    if not len(k):
        return []
    runs = np.split(k, np.flatnonzero(np.diff(k) > 1) + 1)
    if closed and len(runs) > 1 and runs[0][0] == 0 and runs[-1][-1] == len(seen) - 1:
        runs = [np.concatenate([runs[-1], runs[0]]), *runs[1:-1]]
    return [r for r in runs if len(r) > 1]


def _pieces(at: np.ndarray, heading: np.ndarray, out: np.ndarray, seen: np.ndarray, side: float) -> list[dict]:
    """The straight pieces of what's `seen` of a stand from the points `at`, apart where its front steps in or out, or
    the road bends so tightly round it that it's seen backwards."""
    front, back = (at + out * seen[:, k, None] for k in (0, 1))
    along = np.einsum("ij,ij->i", np.diff(front, axis=0), np.column_stack([np.cos(heading), np.sin(heading)])[:-1])
    cut = np.flatnonzero((np.abs(np.diff(seen[:, 0])) > STEP_M) | (along <= 0)) + 1
    return [p for g in np.split(np.arange(len(at)), cut) if len(g) > 1 for p in _chords(front[g], back[g], out[g], side)]


def _chords(front: np.ndarray, back: np.ndarray, out: np.ndarray, side: float) -> list[dict]:
    """Straight pieces along a front that bends: each as long as it stays by the outline's front and as deep all along."""
    if side < 0:  # the stand is on the left of its front
        front, back, out = front[::-1], back[::-1], out[::-1]
    # Its depth without the stair towers behind it, and the gaps between them.
    depths = _smooth(np.hypot(*(back - front).T))
    back = front + out * depths[:, None]
    pieces, i = [], 0
    while i < len(front) - 1:
        found, j = None, i + 1
        while j < len(front):
            a, z = front[i], front[j]
            length = float(np.hypot(*(z - a)))
            if length < 1e-6 or found is not None and length > PIECE_M:
                break
            way = (z - a) / length
            in_ = np.array([-way[1], way[0]])
            off = np.abs((front[i:j + 1] - a) @ in_).max()
            deep = np.einsum("ij,ij->i", back[i:j + 1] - front[i:j + 1], np.broadcast_to(in_, (j + 1 - i, 2)))
            depth = float(np.median(deep))
            if found is not None and (off > OFF_FRONT_M or np.abs(deep - depth).max() > max(SAME_DEPTH * depth, 2 * ROW_M)):
                break
            found = j, {"front": (a, z), "depth_m": depth, "splay": [round(float(u @ way) / max(float(u @ in_), 0.2), 4)
                                                                    for u in (out[i], out[j])]}, length
            j += 1
        if found is None:
            break
        i, piece, length = found
        # As deep as its ends allow: they may meet behind a stand on the inside of a bend.
        shut = piece["splay"][0] - piece["splay"][1]
        if shut > 0:
            piece["depth_m"] = min(piece["depth_m"], (length - 1.0) / shut)
        if length >= PIECE_MIN_M and piece["depth_m"] >= MIN_SIDE_M:
            pieces.append(piece)
    return pieces


def _smooth(depths: np.ndarray) -> np.ndarray:
    """A running median, over TOWER_LOOKS of them."""
    half = TOWER_LOOKS // 2
    return np.median(np.lib.stride_tricks.sliding_window_view(np.pad(depths, half, mode="edge"), TOWER_LOOKS), axis=1)


def _area(front, splay, deep: float) -> shapely.Polygon:
    """The ground a piece stands on."""
    a, z = np.asarray(front, dtype=float)
    way = (z - a) / float(np.hypot(*(z - a)))
    back = np.array([-way[1], way[0]]) * deep
    return shapely.Polygon([a, z, z + back + way * splay[1] * deep, a + back + way * splay[0] * deep])


def _frame(r: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """The front's first end, the way along it, the way back from the track, and its length. The ring ran anticlockwise,
    so the stand is on the left of its front."""
    a, z = np.asarray(r["front"], dtype=float)
    length = float(np.hypot(*(z - a)))
    way = (z - a) / length
    return a, way, np.array([-way[1], way[0]]), length


def floor(r: dict, ctx: Context) -> float | None:
    """The height its first row is measured from: the highest ground along the front."""
    a, way, _, length = _frame(r)
    p = a + np.linspace(0, length, 9)[:, None] * way
    h = np.asarray(ctx.ground(p[:, 0], p[:, 1]), dtype=float)
    return float(np.nanmax(h)) if np.isfinite(h).any() else None


def places(r: dict, ctx: Context, apart_m: float) -> np.ndarray:
    """(n, 3): where people may stand, every `apart_m` along every row."""
    a, way, back, length = _frame(r)
    base, rows = floor(r, ctx), []
    if base is None:
        return np.zeros((0, 3))
    left, right = r.get("splay", (0.0, 0.0))
    for k in range(r["rows"]):
        deep = ROW_M * (k + 0.3)
        along = np.arange(0.6 + left * deep, length + right * deep - 0.5, apart_m)
        rows.append(np.column_stack([a + way * along[:, None] + back * deep,
                                     np.full(len(along), base + FRONT_M + k * r.get("rise_m", RISE_M))]))
    return np.vstack(rows)


def build(records: list[dict], ctx: Context) -> Built:
    parts, solid, zones, kept = {FRAME: _Builder(), BENCH: _Builder()}, _Builder(), [], []
    for r in records:
        base = floor(r, ctx)
        if base is None:
            continue
        kept.append(r)
        rise = r.get("rise_m", RISE_M)
        a, way, back, length = _frame(r)
        deep, splay = r["rows"] * ROW_M, r.get("splay", (0.0, 0.0))

        def ac(s, d, h, a=a, way=way, back=back, length=length, splay=splay):
            """`s` metres along the front, `d` back from it and `h` high: in proportion between the ends, cut as they are."""
            s = s + (splay[0] + (splay[1] - splay[0]) * s / length) * d
            return ctx.frame.to_ac(*(a + way * s + back * d), h)

        def turned(v):
            return np.array([v[0], 0.0, -v[1]])

        corners = [(0, 0), (length, 0), (length, deep), (0, deep)]
        zones.append(_area(r["front"], splay, max(deep, r["depth_m"])))
        left, right = (n / np.hypot(*n) for n in (back * splay[0] - way, way - back * splay[1]))  # out of its two ends
        ground = np.asarray(ctx.ground(*np.array(zones[-1].exterior.coords).T), dtype=float)
        foot = min(float(np.nanmin(ground)) if np.isfinite(ground).any() else base, base) - SINK_M
        wide = max(length / 4.0, 1.0)
        up = np.array([0.0, 1.0, 0.0])
        for k in range(r["rows"]):
            z0 = foot if k == 0 else base + FRONT_M + (k - 1) * rise
            z1, d0, d1 = base + FRONT_M + k * rise, k * ROW_M, (k + 1) * ROW_M
            parts[FRAME].quad(ac(0, d0, z0), ac(length, d0, z0), ac(length, d0, z1), ac(0, d0, z1), turned(-back),
                              [(0, 1), (wide, 1), (wide, 0.8), (0, 0.8)])
            parts[BENCH].quad(ac(0, d0, z1), ac(length, d0, z1), ac(length, d1, z1), ac(0, d1, z1), up,
                              [(0, 0), (wide, 0), (wide, 0.25), (0, 0.25)])
            for s, n in ((0.0, left), (length, right)):  # the ends, a strip a row
                parts[FRAME].quad(ac(s, d0, foot), ac(s, d1, foot), ac(s, d1, z1), ac(s, d0, z1), turned(n),
                                  [(0, 1), (0.2, 1), (0.2, 0), (0, 0)])
        top = base + FRONT_M + (r["rows"] - 1) * rise
        rail = top + 1.0  # the back wall, up to a rail behind the last row
        for low, n in ((foot, back), (top, -back)):
            parts[FRAME].quad(ac(0, deep, low), ac(length, deep, low), ac(length, deep, rail), ac(0, deep, rail),
                              turned(n), [(0, 1), (wide, 1), (wide, 0), (0, 0)])
        if r["roof"]:
            z0, z1 = top + ROOF_M, top + ROOF_M + ROOF_THICK_M
            uv = [(0, 0), (wide, 0), (wide, 1), (0, 1)]
            parts[FRAME].quad(*(ac(s, d, z1) for s, d in corners), up, uv)
            parts[FRAME].quad(*(ac(s, d, z0) for s, d in corners), -up, uv)
            for (s0, d0), (s1, d1), n in zip(corners, corners[1:] + corners[:1], (-back, right, back, left)):
                parts[FRAME].quad(ac(s0, d0, z0), ac(s1, d1, z0), ac(s1, d1, z1), ac(s0, d0, z1), turned(n),
                                  [(0, 0.1), (1, 0.1), (1, 0), (0, 0)])
            for s in np.linspace(0.1, length - 0.1, max(int(length / POST_EVERY_M), 1) + 1):
                for side, n in ((-0.06, -way), (0.06, way)):
                    parts[FRAME].quad(ac(s + side, deep - 0.12, top), ac(s + side, deep, top), ac(s + side, deep, z0),
                                      ac(s + side, deep - 0.12, z0), turned(n), [(0, 1), (0.05, 1), (0.05, 0), (0, 0)])
        for p, q, n in zip(corners, corners[1:] + corners[:1], (-back, right, back, left)):
            solid.quad(ac(*p, foot), ac(*q, foot), ac(*q, base + COLLIDER_M), ac(*p, base + COLLIDER_M), turned(n),
                       [(0, 1), (1, 1), (1, 0), (0, 0)])
    if not kept:
        return Built()
    meshes = [b.mesh(f"STAND_{m.removeprefix('stand_').upper()}", m) for m, b in parts.items() if b.count]
    meshes.append(solid.mesh("1WALL_STANDS", FRAME, renderable=False))
    return Built(in_pieces(meshes), {m: Material(m, m, properties=dict(PROPERTIES)) for m in parts},
                 {FRAME: facades.plain((150, 153, 156), 71), BENCH: facades.plain((176, 170, 158), 73)},
                 kept, shapely.union_all(zones))
