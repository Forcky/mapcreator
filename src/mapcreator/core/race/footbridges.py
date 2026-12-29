"""Footbridges over a race track: a level steel deck, stairs at its ends, posts clear of the cars, and a board each side.

A public road's footbridge (`core.rail_and_paths`) is a concrete deck placed from the ground at its ends or a signed
clearance, with ramps. Neither fits a circuit's: its stairs aren't in the bare-earth elevation data, a raceway carries
no `maxheight`, and both of the first two tracks looked at came out a metre *under* the road and were left out.

**What it reads** (`plan`)
- `venue.facts["paths_over"]`: the railways and paths crossing over the route, as `01_route/crossing_lines.json` has
  them (`core.rail_and_paths`), of which the bridges with `kind` "path" are drawn here.
- `venue.facts["footbridges"]`, optional: what OSM lacks, one dict per bridge by its OSM `way`: `clearance_m`,
  `width_m`, `colour` (a key of COLOURS), `board` (False for none) and `stairs`, [{"end": "start" or "end" of the way,
  "xy": its line from the deck to its foot}].
- `ctx.records["barriers"]`: the barrier lines (`line`), which a deck's ends must stand behind.

**The deck.** OSM often maps the stairs as part of the bridge way, turned from the deck: the way is split where it
bends by more than BEND_DEG, the leg over the track is the deck, and the legs beyond are its stairs. The deck is level,
its underside `clearance_m` over the highest tarmac under it, the pit lane included: the facts' figure, else the
signed one, else CLEARANCE_M. An end short of a barrier, or too near the tarmac, is carried on along the deck's own line
until it's clear, by at most EXTEND_MAX_M. No posts stand between the ends unless the deck is longer than MAX_SPAN_M,
and then only off the tarmac.

**Stairs** go down from a landing at each end: along the facts' line, else the way's own leg, else the way the mapped
path leaves, else straight on; and if that would come down on the tarmac or through a barrier, along the first of the
other three square directions that doesn't. Steps are within the National Construction Code's range for public stairs
(risers 115-190 mm, treads 250-355 mm, at most 18 risers to a flight).

An end that OSM maps inside a pit building of two storeys or more goes in upstairs: no posts, landing or stairs there.

Estimates, where nothing says otherwise: CLEARANCE_M (over the 4.5 m the FIA's Appendix O asks of structures over a
track, and the figure `core.validate` holds every deck to), the width, the deck's depth, the frame's sides and the
posts. Visual only, but for invisible walls round the posts and the feet of the stairs. The boards carry this
project's own name, never a real sponsor's.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import shapely
from PIL import Image, ImageDraw

from mapcreator.core import crossing_roads, crossings, decks, lettering
from mapcreator.core import rail_and_paths as paths
from mapcreator.core.centreline import cumulative
from mapcreator.core.race import Built, Context, Venue
from mapcreator.core.scene import Material, Mesh

CLEARANCE_M = paths.CLEARANCE_M
MARGIN_M = 0.03  # over that, for the road's slope between the points its height is sampled at
BEND_DEG = 40.0  # a turn in the way sharper than this is where its deck ends and its stairs start
WIDTH_M = 1.8  # walkway and sides (estimate)
WIDTH_RANGE_M = (1.2, 5.0)
DEPTH_M = 0.4  # the floor and its cross beams, under the walkway (estimate)
SIDE_M = 1.2  # the frame's height above the walkway, which is its railing too (estimate)
PANEL_M = 2.0  # a frame's upright every this many metres
CHORD_M = 0.12  # its top and bottom members, square
BRACE_M = 0.07  # its uprights and diagonals
MAX_SPAN_M = paths.FOOTBRIDGE.max_span_m
TARMAC_CLEAR_M = 1.5  # posts and stairs stand at least this far off any tarmac
KNOWN_CLEAR_M = 0.5  # but stairs whose place is mapped or measured only this far: that's where they are
BARRIER_CLEAR_M = 1.0  # and this far behind a barrier (Appendix O: structures 1 m behind the first line)
EXTEND_MAX_M = 6.0
EXTEND_STEP_M = 0.25

RISER_M = 0.175
TREAD_M = 0.28
FLIGHT = 18  # risers at most, then a landing
LANDING_M = 1.2
MIN_CLIMB_M = 0.3  # an end this close to the ground needs no stairs
TREAD_DEPTH_M = 0.05
RAIL_H = 1.0  # the handrail over the steps' nosings
STRINGER_M = 0.25

POST_M = 0.2
POST_SINK_M = 0.5
WALL_H = 3.0  # colliders reach this high above the ground
FOOT_CLEAR_M = 2.0  # a stair's foot is solid where it's less than this off the ground

BOARD_H = 1.1
BOARD_MAX_M = 10.0
BOARD_SHARE = 0.6  # of the track's width
BOARD_OUT_M = 0.06
BOARD_TEXT = "MAPCREATOR"

COLOURS = {"galvanised": (150, 154, 156), "dark": (62, 66, 70), "pale": (205, 202, 186)}
STEEL = "footbridge_steel_"  # + colour: material and texture
BOARD = "footbridge_board"
STEEL_PROPERTIES = {"ksAmbient": 0.35, "ksDiffuse": 0.4, "ksSpecular": 0.12, "ksSpecularEXP": 25.0}
BOARD_PROPERTIES = {"ksAmbient": 0.38, "ksDiffuse": 0.42, "ksSpecular": 0.03, "ksSpecularEXP": 12.0}


# -- the plan ----------------------------------------------------------------------------------------------------------

def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / max(float(np.hypot(*v)), 1e-9)


def _left(d: np.ndarray) -> np.ndarray:
    return np.array([-d[1], d[0]])


def _strip(a, b, width: float) -> shapely.Polygon:
    """The rectangle `width` across from a to b."""
    return shapely.LineString([a, b]).buffer(width / 2, cap_style="flat")


def _turn(u: np.ndarray, v: np.ndarray) -> float:
    return math.degrees(math.acos(min(max(float(_unit(u) @ _unit(v)), -1.0), 1.0)))


def legs(way: np.ndarray, at_m: float) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """A bridge way as (its deck, the leg off the deck's start, the leg off its end): split where it bends by more than
    BEND_DEG, the deck being the part `at_m` along it. Each leg runs away from the deck; None where there's none."""
    s = cumulative(way)
    cuts = [i for i in range(1, len(way) - 1) if _turn(way[i] - way[i - 1], way[i + 1] - way[i]) > BEND_DEG]
    lo = max([i for i in cuts if s[i] <= at_m], default=0)
    hi = min([i for i in cuts if s[i] > at_m], default=len(way) - 1)
    return way[lo:hi + 1], way[:lo + 1][::-1] if lo else None, way[hi:] if hi < len(way) - 1 else None


def _ground(ctx: Context, p) -> float:
    return float(np.asarray(ctx.ground(np.array([p[0]], float), np.array([p[1]], float)), float)[0])


def _highest(ctx: Context, area: shapely.Geometry) -> float:
    """The highest ground within `area`, sampled every half metre and at its corners (NaN for none)."""
    if area.is_empty:
        return math.nan
    x0, y0, x1, y1 = area.bounds
    x, y = (g.ravel() for g in np.meshgrid(np.arange(x0, x1 + 0.5, 0.5), np.arange(y0, y1 + 0.5, 0.5)))
    keep = shapely.contains_xy(area, x, y)
    corners = shapely.get_coordinates(area)
    h = np.asarray(ctx.ground(np.r_[x[keep], corners[:, 0]], np.r_[y[keep], corners[:, 1]]), float)
    return float(np.nanmax(h)) if np.isfinite(h).any() else math.nan


def _barriers(ctx: Context) -> shapely.Geometry:
    lines = [shapely.LineString(np.asarray(r["line"], float)[:, :2]) for r in ctx.records.get("barriers", [])
             if len(r.get("line") or []) >= 2]
    return shapely.union_all(lines) if lines else shapely.LineString()


def _extended(end: np.ndarray, out: np.ndarray, width: float, tarmac, barriers) -> tuple[np.ndarray, float] | None:
    """A deck's end carried on along `out` until its landing is off the tarmac and behind any barrier across its line;
    where a barrier is too far on for that, until it's off the tarmac and not on the barrier. None if the tarmac alone
    takes more than EXTEND_MAX_M."""
    reach = _strip(end - out * (width / 2 + BARRIER_CLEAR_M), end + out * (EXTEND_MAX_M + width), width)
    crossed = (shapely.get_coordinates(shapely.intersection(barriers, reach)) - end) @ out
    second = None
    for by in np.arange(0.0, EXTEND_MAX_M + 1e-9, EXTEND_STEP_M):
        p = end + out * by
        landing = _strip(p - out * width / 2, p + out * width / 2, width)
        if landing.distance(tarmac) < TARMAC_CLEAR_M - 1e-6:
            continue
        if not len(crossed) or crossed.max() <= by - width / 2 - BARRIER_CLEAR_M + 1e-6:
            return p, float(by)
        if second is None and not landing.intersects(barriers):
            second = p, float(by)
    return second


def _flights(risers: int) -> list[int]:
    """The risers of each flight, as even as they come: no more than FLIGHT, and never a flight of one step."""
    n = max(math.ceil(risers / FLIGHT), 1)
    return [risers // n + (i < risers % n) for i in range(n)]


def _run(climb: float) -> tuple[int, int, float]:
    """(risers, landings, length in plan) of stairs climbing `climb` metres."""
    risers = max(int(math.ceil(climb / RISER_M - 1e-9)), 1)
    landings = len(_flights(risers)) - 1
    return risers, landings, risers * TREAD_M + landings * LANDING_M


def _stairs(ctx: Context, top: float, corner: np.ndarray, out: np.ndarray, wanted: list[tuple[np.ndarray, str]],
            width: float, tarmac: shapely.Geometry, barriers: shapely.Geometry) -> dict | None:
    """The stairs down from the landing centred on `corner`, along the first of `wanted` that comes down clear;
    None if none does."""
    square = [(d, "rule") for d in (out, _left(out), -_left(out))]
    for d, source in wanted + square:
        start = corner + d * width / 2
        climb = top - _ground(ctx, start)
        for _ in range(6):  # the ground at the foot depends on how far the stairs run
            if not math.isfinite(climb):
                break
            risers, landings, length = _run(max(climb, 0.0))
            climb = top - _ground(ctx, start + d * length)
        if not math.isfinite(climb):
            continue
        if climb < MIN_CLIMB_M:
            return {"from": start.tolist(), "to": start.tolist(), "climb_m": 0.0, "risers": 0, "direction": source}
        risers, landings, length = _run(climb)
        foot = start + d * length
        strip = _strip(start, foot + d * 0.5, width)
        off = KNOWN_CLEAR_M if source in ("facts", "osm") else TARMAC_CLEAR_M
        if strip.distance(tarmac) < off or strip.intersects(barriers):
            continue
        return {"from": start.tolist(), "to": foot.tolist(), "climb_m": climb, "risers": risers,
                "direction": source}
    return None


def _facts(venue: Venue, way: int) -> dict:
    found = venue.facts.get("footbridges") or []
    return next((f for f in ([found] if isinstance(found, dict) else found) if f.get("way") == way), {})


def _clearance(cr: dict, facts: dict) -> tuple[float, str]:
    if facts.get("clearance_m"):
        return float(facts["clearance_m"]), "facts"
    signed, _ = crossings.signed_under(cr)
    if signed is not None and signed >= crossings.SIGNED_FLOOR_M:
        return float(signed), "maxheight"
    return CLEARANCE_M, "estimated"


def plan(venue: Venue, ctx: Context) -> list[dict]:
    """A record per footbridge over the track: drawn, or left out with its `reason`."""
    out, done = [], set()
    for cr in venue.facts.get("paths_over") or []:
        way = (cr.get("structure") or {}).get("deck")
        if cr.get("kind") != "path" or cr.get("relation") != "over" or not way:
            continue
        key = tuple(map(tuple, way))
        if key not in done:  # a bridge over the track twice, or split over it, is one
            done.add(key)
            out.append(_plan_one(venue, ctx, cr))
    return out


def _plan_one(venue: Venue, ctx: Context, cr: dict) -> dict:
    facts, st = _facts(venue, cr["way_id"]), cr["structure"]
    rec = {"id": cr["id"], "way_id": cr["way_id"], "name": cr.get("name"), "at_m": cr["at_m"], "drawn": False}
    deck, before, after = legs(np.asarray(st["deck"], float), float(st["deck_at_m"]))
    tagged = paths.section._parse_metres((cr.get("tags") or {}).get("width"))
    width = float(np.clip(facts.get("width_m") or tagged or WIDTH_M, *WIDTH_RANGE_M))
    colour = facts.get("colour") if facts.get("colour") in COLOURS else "galvanised"
    barriers = _barriers(ctx)
    indoors = [_indoors(ctx, p) for p in (deck[0], deck[-1])]
    ends = []
    for at_start in (True, False):
        end = deck[0] if at_start else deck[-1]
        if indoors[not at_start]:
            ends.append((end, 0.0))
            continue
        moved = _extended(end, paths._end_dir(deck, at_start), width, ctx.tarmac, barriers)
        if moved is None:
            return rec | {"reason": f"there's no room for its posts within {EXTEND_MAX_M:g} m of the deck's mapped end"}
        ends.append(moved)
    line = np.vstack([ends[0][0], deck[1:-1], ends[1][0]])
    under = shapely.intersection(shapely.LineString(line).buffer(width / 2, cap_style="flat"), ctx.tarmac)
    road = _highest(ctx, under)
    if not math.isfinite(road):
        return rec | {"reason": "it doesn't pass over the track as built"}
    clearance, source = _clearance(cr, facts)
    top = road + clearance + MARGIN_M + DEPTH_M

    approaches = st.get("approaches") or [[], []]
    stairs = []
    for i, (name, leg) in enumerate((("start", before), ("end", after))):
        if indoors[i]:
            stairs.append(None)
            continue
        outward = paths._end_dir(line, i == 0)
        given = next((s["xy"] for s in facts.get("stairs") or [] if s["end"] == name), None)
        path = approaches[i] if leg is None else []
        wanted = [(_unit(np.subtract(ln[1], ln[0])), src)
                  for ln, src in ((given, "facts"), (leg, "osm"), (path, "path"))
                  if ln is not None and len(ln) >= 2]
        # A path may double back under the deck: stairs can't.
        wanted = [(d, src) for d, src in wanted if float(d @ outward) > -0.5]
        got = _stairs(ctx, top, ends[i][0], outward, wanted, width, ctx.tarmac, barriers)
        if got is None:
            return rec | {"reason": f"there's no clear ground for the stairs at the {name} of its deck"}
        stairs.append(got)

    span = float(cumulative(line)[-1])
    tarmac_at = [(a - TARMAC_CLEAR_M - POST_M, b + TARMAC_CLEAR_M + POST_M) for a, b in _along(line, width, ctx.tarmac)]
    barrier_at = [(a - BARRIER_CLEAR_M, b + BARRIER_CLEAR_M) for a, b in _along(line, width, barriers)]
    piers = paths._piers(0.0, span, MAX_SPAN_M, tarmac_at + barrier_at)
    rec |= {"drawn": True, "deck": np.round(line, 3).tolist(), "deck_m": round(span, 1), "top": round(top, 3),
            "width_m": width, "depth_m": DEPTH_M, "clearance_m": clearance, "clearance_from": source,
            "colour": colour, "extended_m": [round(e[1], 2) for e in ends], "stairs": stairs,
            "piers": [round(x, 2) for x in piers], "estimated": source == "estimated"}
    if clearance < CLEARANCE_M:
        rec["maxheight_m"] = clearance  # a real low bridge: what the validator holds its deck to instead
    if facts.get("board", True):
        # Over the middle of the track itself, not the pit lane beside it.
        road_at = ctx.at(cr["at_m"])
        middle = shapely.LineString(line).project(shapely.Point(road_at["e"], road_at["n"]))
        length = min(BOARD_SHARE * (road_at["half_left"] + road_at["half_right"]), BOARD_MAX_M)
        rec["board"] = [round(middle, 2), round(length, 2)]
    if facts.get("source"):
        rec |= {"source": facts["source"], "licence": facts.get("licence")}
    return rec


def _indoors(ctx: Context, end: np.ndarray) -> bool:
    """Whether a deck's end is inside a pit building with an upper floor for it to lead to."""
    return any(r["from_storey"] == 0 and r["storeys"] >= 2 and shapely.Polygon(r["xy"]).contains(shapely.Point(end))
               for r in ctx.records.get("pit_buildings", []))


def _along(line: np.ndarray, width: float, shape: shapely.Geometry) -> list[tuple[float, float]]:
    """The stretches of a deck, by distance along it, that `shape` lies under."""
    ln = shapely.LineString(line)
    hit = shapely.intersection(ln.buffer(width / 2, cap_style="flat"), shape)
    out = []
    for part in shapely.get_parts(hit):
        at = [ln.project(shapely.Point(p)) for p in shapely.get_coordinates(part)]
        if at:
            out.append((min(at), max(at)))
    return sorted(out)


# -- the meshes --------------------------------------------------------------------------------------------------------

def _square(line, base, mid: float, z: float, size: float) -> decks.Piece:
    """A square bar along a line, its middle `mid` to the line's left and `z` over `base`."""
    h = size / 2
    return decks.sweep(line, base, ((mid - h, z - h), (mid + h, z - h), (mid + h, z + h), (mid - h, z + h)))


def _frame(line: np.ndarray, top: float, width: float, left: float) -> list[decks.Piece]:
    """One side of the deck, `left` +1 or -1: top and bottom members, uprights and alternating diagonals."""
    mid = left * (width - CHORD_M) / 2
    # The same panels both sides, each measured along its own side, as the inside of a bend is the shorter.
    edge = decks.offset(line, mid)
    panels = max(int(round(cumulative(line)[-1] / PANEL_M)), 1)
    pts = paths._points_at(edge, np.linspace(0.0, cumulative(edge)[-1], panels + 1))
    level = np.full(len(line), top)
    out = [_square(line, level, mid, z, CHORD_M) for z in (0.05, SIDE_M)]
    along = paths._end_dir(line, False)
    out += [decks.box(p, along, BRACE_M, BRACE_M, top, top + SIDE_M) for p in pts]
    for i in range(len(pts) - 1):
        lo, hi = top + 0.05, top + SIDE_M
        ends = np.array([lo, hi] if i % 2 else [hi, lo])
        out.append(_square(pts[i:i + 2], ends, 0.0, 0.0, BRACE_M))
    return out


def _posts(ctx: Context, p: np.ndarray, along: np.ndarray, width: float, under: float
           ) -> tuple[list[decks.Piece], list[decks.Piece]]:
    """A pair of posts across `along` with a beam over them, from the ground to `under`, and the walls round them."""
    side = _left(along)
    steel = [decks.box(p, along, POST_M, width, under - POST_M, under)]
    walls = []
    for sign in (1.0, -1.0):
        q = p + side * sign * (width - POST_M) / 2
        g = _ground(ctx, q)
        if not math.isfinite(g) or under - POST_M - g < 0.2:
            continue
        steel.append(decks.box(q, along, POST_M, POST_M, g - POST_SINK_M, under - POST_M))
        walls.append(decks.collider_box(q, along, POST_M, POST_M, g - 0.3, min(g + WALL_H, under)))
    return steel, walls


def _stair_pieces(ctx: Context, st: dict, top: float, width: float) -> tuple[list[decks.Piece], list[decks.Piece]]:
    """One stair's steps, landings, stringers, handrails and landing posts, and the wall round its foot."""
    a, b = np.asarray(st["from"], float), np.asarray(st["to"], float)
    n, d = st["risers"], _unit(b - a)
    rise = st["climb_m"] / n
    steel, walls = [], []
    # Its profile: (distance, height) at each flight's and landing's ends, down the steps' nosings.
    at, z = 0.0, top
    profile, left = [(at, z)], n
    for flight in _flights(n):
        for k in range(flight - (left == flight)):  # the last riser comes down to the ground itself
            mid = a + d * (at + (k + 0.5) * TREAD_M)
            h = z - (k + 1) * rise
            steel.append(decks.box(mid, d, TREAD_M, width - 2 * BRACE_M, h - TREAD_DEPTH_M, h))
        at, z, left = at + flight * TREAD_M, z - flight * rise, left - flight
        profile.append((at, z))
        if left:
            mid = a + d * (at + LANDING_M / 2)
            steel.append(decks.box(mid, d, LANDING_M, width, z - 0.1, z))
            s, w = _posts(ctx, mid, d, width, z - 0.1)
            steel, walls = steel + s, walls + w
            at += LANDING_M
            profile.append((at, z))
    x, h = np.array(profile).T
    line = a + d * x[:, None]
    for sign in (1.0, -1.0):
        mid = sign * (width - BRACE_M) / 2
        lo, hi = mid - BRACE_M / 2, mid + BRACE_M / 2
        steel.append(decks.sweep(line, h, ((lo, -STRINGER_M), (hi, -STRINGER_M), (hi, 0.05), (lo, 0.05))))
        steel += [_square(line, h, mid, z_, 0.05) for z_ in (RAIL_H / 2, RAIL_H)]
        for q in np.linspace(0.0, x[-1], max(int(round(x[-1] / 1.5)), 1) + 1):
            zq = float(np.interp(q, x, h))
            steel.append(decks.box(a + d * q + _left(d) * mid, d, 0.05, 0.05, zq, zq + RAIL_H))
    # Solid where a car would meet the steps themselves.
    q = np.arange(0.0, x[-1] + 0.25, 0.25)
    g = np.array([_ground(ctx, a + d * v) for v in q])
    low = q[np.interp(q, x, h) - STRINGER_M - g < FOOT_CLEAR_M]
    if len(low) and x[-1] - low[0] > 0.2:
        g0 = float(np.nanmin(g))
        walls.append(decks.collider_box(a + d * (low[0] + x[-1]) / 2, d, x[-1] - low[0], width, g0 - 0.3,
                                        g0 + WALL_H))
    return steel, walls


def _boards(rec: dict) -> list[decks.Piece]:
    """The board on each side of the deck, facing out: its bottom at the deck's underside, no lower."""
    line, (mid, length) = np.asarray(rec["deck"], float), rec["board"]
    z0 = rec["top"] - rec["depth_m"]
    p, q = paths._points_at(line, np.array([mid - length / 2, mid + length / 2]))
    out = []
    for sign in (1.0, -1.0):
        n = _left(_unit(q - p)) * sign
        a, b = (q, p) if sign > 0 else (p, q)  # its left and right ends, seen from in front
        a, b = (v + n * (rec["width_m"] / 2 + BOARD_OUT_M) for v in (a, b))
        pos = np.array([[*a, z0], [*b, z0], [*b, z0 + BOARD_H], [*a, z0 + BOARD_H]])
        out.append(decks.Piece(pos, np.tile([*n, 0.0], (4, 1)), np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float),
                               np.array([[0, 1, 2], [0, 2, 3]])))
    return out


@lru_cache(maxsize=1)
def board_texture() -> Image.Image:
    """The board: this project's name between chequers (shared: don't draw on it)."""
    w, h, sq = 1024, 128, 32
    im = Image.new("RGB", (w, h), (24, 74, 92))
    d = ImageDraw.Draw(im)
    for x in (*range(0, 4 * sq, sq), *range(w - 4 * sq, w, sq)):
        for y in range(0, h, sq):
            d.rectangle([x, y, x + sq - 1, y + sq - 1], fill=(230, 230, 224) if (x + y) // sq % 2 else (30, 30, 32))
    d.text((w / 2, h / 2), BOARD_TEXT, fill=(236, 236, 230), anchor="mm",
           font=lettering.fit(d, BOARD_TEXT, w - 10 * sq, h * 0.6))
    return im


def steel_texture(colour: str) -> Image.Image:
    """Painted steel: its colour, a little uneven."""
    noise = np.random.default_rng(7).normal(0.0, 5.0, (64, 64, 1))
    return Image.fromarray(np.clip(np.array(COLOURS[colour]) + noise, 0, 255).astype(np.uint8))


def build(records: list[dict], ctx: Context) -> Built:
    out, zones = Built(records=records), []
    for rec in records:
        if not rec["drawn"]:
            continue
        line, top, width = np.asarray(rec["deck"], float), rec["top"], rec["width_m"]
        name, steel_name = f"FOOTBRIDGE_{rec['id']}", STEEL + rec["colour"]
        under = top - rec["depth_m"]
        # The deck runs on over the landing at each end.
        ends = [paths._end_dir(line, True), paths._end_dir(line, False)]
        run = np.vstack([line[0] + ends[0] * width / 2, line[1:-1], line[-1] + ends[1] * width / 2])
        # Points all along it: the validator measures a deck's clearance at its vertices.
        run = decks.stations(run, paths.STEP_M)
        deck = [decks.deck(run, np.full(len(run), top), width, rec["depth_m"])]
        steel, walls, feet = [], [], []
        for sign in (1.0, -1.0):
            # Its sides stop at the landings, which the stairs leave from.
            steel += _frame(np.vstack([line[0] - ends[0] * width / 2, line[1:-1], line[-1] - ends[1] * width / 2]),
                            top, width, sign)
        for p, out_dir, st in zip((line[0], line[-1]), ends, rec["stairs"]):
            if st is None:  # it's in a building there
                continue
            for by in (-1.0, 1.0):
                s, w = _posts(ctx, p + out_dir * by * (width - POST_M) / 2, out_dir, width, under)
                steel, feet = steel + s, feet + w
            steel += _landing_rails(p, out_dir, st, top, width)
            zones.append(_strip(p - out_dir * width / 2, p + out_dir * width / 2, width))
            if st["risers"]:
                s, w = _stair_pieces(ctx, st, top, width)
                steel, walls = steel + s, walls + w
                zones.append(_strip(st["from"], st["to"], width))
        for x in rec["piers"]:
            p, h = paths._point_at(line, x), paths._heading_at(line, x)
            s, w = _posts(ctx, p, h, width, under)
            steel, feet = steel + s, feet + w
            zones.append(shapely.Point(p).buffer(width / 2))
        out.meshes += decks.meshes(f"{name}_DECK", steel_name, deck, ctx.frame)
        out.meshes += decks.meshes(f"{name}_STEEL", steel_name, steel, ctx.frame)
        out.meshes += _hidden(f"{crossing_roads.PIER_MESH}_FB{rec['id']}", steel_name, feet, ctx)
        out.meshes += _hidden(f"{crossing_roads.ABUTMENT_MESH}_FB{rec['id']}", steel_name, walls, ctx)
        out.materials[steel_name] = Material(steel_name, steel_name, properties=dict(STEEL_PROPERTIES))
        out.textures[steel_name] = steel_texture(rec["colour"])
        if rec.get("board"):
            out.meshes += decks.meshes(f"{name}_BOARD", BOARD, _boards(rec), ctx.frame)
            out.materials[BOARD] = Material(BOARD, BOARD, properties=dict(BOARD_PROPERTIES))
            out.textures[BOARD] = board_texture()
            out.words[BOARD] = [(0.0, 0.0, 1.0, 1.0)]
    if zones:
        out.zones = shapely.union_all(zones)
    return out


def _hidden(name: str, material: str, pieces: list[decks.Piece], ctx: Context) -> list[Mesh]:
    return decks.meshes(name, material, pieces, ctx.frame, renderable=False)


def _landing_rails(p: np.ndarray, out_dir: np.ndarray, st: dict, top: float, width: float) -> list[decks.Piece]:
    """Railings round a landing's three outer sides, but the one its stairs leave by."""
    away = _unit(np.subtract(st["from"], p))
    sides = [out_dir, _left(out_dir), -_left(out_dir)]
    gap = max(range(3), key=lambda i: float(sides[i] @ away))
    out = []
    for i, n in enumerate(sides):
        if i == gap:
            continue
        mid = p + n * (width - BRACE_M) / 2
        ends = np.array([mid - _left(n) * width / 2, mid + _left(n) * width / 2])
        level = np.full(2, top)
        out += [_square(ends, level, 0.0, z, BRACE_M) for z in (0.05, SIDE_M / 2, SIDE_M)]
        out += [decks.box(q, n, BRACE_M, BRACE_M, top, top + SIDE_M) for q in ends]
    return out
