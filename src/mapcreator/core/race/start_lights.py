"""The start lights: red lamps over the track just past the start line, which the game lights and puts out at the start.

**Where.** A venue's own fact (`start_lights`) where there is one: Baskerville's are on a mast on the pit wall, with an
arm out over the track. Anywhere else, and for a layout driven the other way round, they follow a rule and are marked
`estimated`: a gantry across the track, "20 to 30 m downstream of the Start Line" and "at least 4.5 m above the track"
(Motorsport Australia, Track Control and Flag Signalling 2025, 5.1). Its posts stand clear of all tarmac, the pit
lane's included, and of what the items before this one built. With room on one side only it's a mast there.

A hillclimb has none: its cars go one at a time, and there's no race for the game to start.

**How they work.** The game looks for meshes called `KS_START_LIGHT_0` to `_4` and a `data/startinglights.ini`, lights
them one after another before a race, and puts them all out at the start. That comes from modders' accounts, not from a
published format (overtake.gg, "How can i add working start lights to my track mod?"), and it worked in game on 23 Dec
2026, by day. In a replay the lamps stay dark. All five are always there, as every account has them. A gantry has five
lamps in a row. A mast has one red lamp, as a real signal does: it's the third light, and the other four are out of
sight inside the head. Each lamp has a material of its own, so that one can't light another.
"""

from __future__ import annotations

import math

import numpy as np
import shapely
from PIL import Image

from mapcreator.core import decks
from mapcreator.core.package import ini
from mapcreator.core.race import Built, Context, Venue
from mapcreator.core.scene import LocalFrame, Material, Mesh

LIGHT = "KS_START_LIGHT_"
LIGHTS = 5
MESH = "STARTLIGHT_"
COLLIDER = "1WALL_STARTLIGHT"

AFTER_LINE_M = (25.0, 22.5, 27.5, 20.0, 30.0)  # the rule's 20 to 30 m, its middle first
CLEARANCE_M = 5.0  # from the highest road under it to its lowest part; the rule's least is 4.5
POST_OUT_M = (1.5, 20.0)  # how far outside the road's edge a post may stand
POST_CLEAR_M = 0.6  # from tarmac, and from what else is built there
POST_W = 0.25
POST_SINK_M = 0.3
BEAM_M = 0.8  # deep, between its two chords' outer faces
CHORD_M = 0.12
BAY_M = 1.5
HEAD_W, HEAD_D = 0.5, 0.25
LAMP_R = 0.15
LAMP_GAP_M = 1.0  # between the gantry's lamps
SIDES = 12
MAST_ARM_M = 2.0  # by the rule

STEEL, BLACK, LENS, GREEN = "startlight_steel", "startlight_black", "startlight_lens", "startlight_green"
# Unlit, a lens is dark: the game adds the glow, and a pale one looks lit in the sun.
COLOURS = {STEEL: (150, 153, 156), BLACK: (24, 24, 26), LENS: (62, 20, 18), GREEN: (18, 44, 26)}
PROPERTIES = {"ksAmbient": 0.35, "ksDiffuse": 0.4, "ksSpecular": 0.05, "ksSpecularEXP": 20.0}
SETTINGS = {"EMISSIVE": "155,0,0,255", "INTENSITY": "1.1", "DIFFUSE": "0.2"}  # as the working example has them


def _travel(ctx: Context, after_m: float, reverse: bool) -> tuple[float, dict, np.ndarray, np.ndarray]:
    """The road `after_m` past the start line as driven: its station, and the ways on and to the left."""
    d = ctx.start_m + (-after_m if reverse else after_m)
    p = ctx.at(d)
    h = p["heading"] + (math.pi if reverse else 0.0)
    return d, p, np.array([math.cos(h), math.sin(h)]), np.array([-math.sin(h), math.cos(h)])


def _ground(ctx: Context, at: np.ndarray, otherwise: float) -> float:
    h = float(np.asarray(ctx.ground(np.array([at[0]]), np.array([at[1]]))).ravel()[0])
    return h if math.isfinite(h) else otherwise


def _post(ctx: Context, centre: np.ndarray, out: np.ndarray, half: float, taken) -> np.ndarray | None:
    """The nearest place for a post on one side of the road, or None."""
    for off in np.arange(POST_OUT_M[0], POST_OUT_M[1] + 1e-6, 0.5):
        at = centre + out * (half + off)
        if not shapely.dwithin(taken, shapely.Point(at), POST_CLEAR_M):
            return at
    return None


def _by_rule(ctx: Context, reverse: bool, taken) -> dict | None:
    best = None
    for after in AFTER_LINE_M:
        d, p, _, left = _travel(ctx, after, reverse)
        half_l, half_r = (p["half_right"], p["half_left"]) if reverse else (p["half_left"], p["half_right"])
        c = np.array([p["e"], p["n"]])
        posts = [_post(ctx, c, left, half_l, taken), _post(ctx, c, -left, half_r, taken)]
        there = [x for x in posts if x is not None]
        rec = {"after_line_m": after, "posts": [[round(float(v), 3) for v in x] for x in there]}
        if len(there) == 2:
            return rec | {"kind": "gantry"}
        if there and best is None:
            half = half_l if posts[0] is not None else half_r
            out = float(np.hypot(*(there[0] - c))) - half
            best = rec | {"kind": "mast", "arm_m": round(out + MAST_ARM_M, 2)}
    return best


def plan(venue: Venue, ctx: Context) -> list[dict]:
    """One record each way round the track; `layout` builds the one that's its own."""
    if not ctx.closed:
        return []
    taken = shapely.union_all([ctx.tarmac, *ctx.zones.values(),
                               *(shapely.Polygon(b["xy"]).buffer(0) for b in venue.buildings if len(b["xy"]) > 3)])
    fact, out = venue.facts.get("start_lights"), []
    for direction, reverse in (("forward", False), ("reverse", True)):
        if fact is not None and not reverse:
            at = fact["xy"]
            rec = {"kind": "mast", "posts": [list(at)], "arm_m": fact["arm_m"],
                   "after_line_m": round(ctx.station(*at)[0] - ctx.start_m, 2),
                   "source": fact["source"], "estimated": bool(fact["estimated"])}
        else:
            rec = _by_rule(ctx, reverse, taken)
            if rec is None:
                continue
            rec["estimated"] = True
        out.append({"direction": direction, **rec})
    return out


def build(records: list[dict], ctx: Context) -> Built:
    """Only the ground they stand on: the lights themselves are each layout's own."""
    posts = [shapely.Point(at).buffer(POST_W) for r in records for at in r["posts"]]
    return Built(zones=shapely.union_all(posts) if posts else None)


def _lamp(centre, on: np.ndarray, left: np.ndarray, face_m: float) -> decks.Piece:
    """A round lens at `centre` (e, n, height), `face_m` in front of it, facing the cars coming."""
    a = np.arange(SIDES) * 2 * np.pi / SIDES
    c = np.asarray(centre, float)
    c = c - np.array([*(on * face_m), 0.0])
    ring = c + LAMP_R * (np.cos(a)[:, None] * np.array([*left, 0.0]) + np.sin(a)[:, None] * np.array([0.0, 0.0, 1.0]))
    pos = np.vstack([c, ring])
    k = np.arange(SIDES)
    tri = np.column_stack([np.zeros(SIDES, int), 1 + k, 1 + (k + 1) % SIDES])
    n = np.array([*-on, 0.0])
    if np.cross(pos[tri[0, 1]] - pos[0], pos[tri[0, 2]] - pos[0]) @ n < 0:
        tri = tri[:, ::-1]
    uv = np.column_stack([np.append(0.5, 0.5 + 0.5 * np.cos(a)), np.append(0.5, 0.5 + 0.5 * np.sin(a))])
    return decks.Piece(pos, np.tile(n, (SIDES + 1, 1)), uv, tri.astype(np.int64))


class _Parts:
    def __init__(self):
        self.steel: list = []
        self.black: list = []
        self.green: list = []
        self.lamps: list[list] = [[] for _ in range(LIGHTS)]
        self.walls: list = []

    def post(self, at, on, ground: float, top: float) -> None:
        self.steel.append(decks.box(at, on, POST_W, POST_W, ground - POST_SINK_M, top))
        self.walls.append(decks.collider_box(at, on, POST_W, POST_W, ground - POST_SINK_M, min(top, ground + 3.0)))

    def meshes(self, frame: LocalFrame) -> list[Mesh]:
        out = decks.meshes(f"{MESH}STEEL", STEEL, self.steel, frame) + decks.meshes(f"{MESH}HEADS", BLACK, self.black, frame)
        out += decks.meshes(f"{MESH}GREEN", GREEN, self.green, frame)
        for k, lamps in enumerate(self.lamps):
            out += decks.meshes(f"{LIGHT}{k}", f"{LENS}_{k}", lamps, frame)
        return out + decks.meshes(COLLIDER, STEEL, self.walls, frame, renderable=False)


def _signal(parts: _Parts, at: np.ndarray, on, left, bottom: float) -> None:
    """A mast's head: a red lamp over a green one, which stays dark."""
    parts.black.append(decks.box(at, on, HEAD_D, HEAD_W, bottom, bottom + 1.0))
    parts.lamps[2].append(_lamp((*at, bottom + 0.75), on, left, HEAD_D / 2 + 0.02))
    parts.green.append(_lamp((*at, bottom + 0.27), on, left, HEAD_D / 2 + 0.02))


def _mast(parts: _Parts, rec: dict, ctx: Context, p: dict, on, left, road_top: float) -> None:
    at = np.array(rec["posts"][0], float)
    c = np.array([p["e"], p["n"]])
    inward = left if (c - at) @ left > 0 else -left
    ground = _ground(ctx, at, p["z"])
    bottom = road_top + CLEARANCE_M  # of the head on the arm's end, over the track
    arm = bottom + 1.0
    parts.post(at, on, ground, arm + CHORD_M)
    end = at + inward * rec["arm_m"]
    parts.steel.append(decks.box((at + end) / 2, inward, rec["arm_m"], CHORD_M, arm, arm + CHORD_M))
    _signal(parts, end, on, left, bottom)
    _signal(parts, at - on * (POST_W + HEAD_D) / 2, on, left, ground + 2.2)  # and a second at a driver's height
    for k in (0, 1, 3, 4):
        parts.lamps[k].append(_lamp((*end, bottom + 0.5), on, left, 0.0))


def _gantry(parts: _Parts, rec: dict, ctx: Context, p: dict, on, left, road_top: float) -> None:
    a, b = (np.array(x, float) for x in rec["posts"])
    across = (b - a) / np.hypot(*(b - a))
    span = float(np.hypot(*(b - a)))
    heads = road_top + CLEARANCE_M
    low = heads + 0.35  # the beam hangs its lamps' heads just below its middle
    top = low + BEAM_M
    for at in (a, b):
        parts.post(at, on, _ground(ctx, at, p["z"]), top)
    for z in (low, top - CHORD_M):
        parts.steel.append(decks.box((a + b) / 2, across, span, CHORD_M, z, z + CHORD_M))
    bays = max(int(round(span / BAY_M)), 2)
    for k in range(1, bays):
        parts.steel.append(decks.box(a + across * span * k / bays, across, CHORD_M / 2, CHORD_M / 2, low, top))
    middle = np.array([p["e"], p["n"]])
    for k in range(LIGHTS):
        # From the driver's left to the right, two lamps each: a spare for a dead one, as the rule asks.
        at = middle + left * LAMP_GAP_M * ((LIGHTS - 1) / 2 - k) - on * (CHORD_M + HEAD_D) / 2
        parts.black.append(decks.box(at, on, HEAD_D, HEAD_W, heads, heads + 1.0))
        for z in (0.27, 0.73):
            parts.lamps[k].append(_lamp((*at, heads + z), on, left, HEAD_D / 2 + 0.02))


def layout(ctx: Context, lay) -> Built:
    rec = next((r for r in ctx.records.get("start_lights", [])
                if r["direction"] == ("reverse" if lay.reverse else "forward")), None)
    if rec is None:
        return Built()
    _, p, on, left = _travel(ctx, rec["after_line_m"], lay.reverse)
    # Level over the highest of the tarmac under it, the pit lane's too where the gantry spans it.
    ends = [np.array(x, float) for x in rec["posts"]]
    far = np.array([p["e"], p["n"]])
    line = np.linspace(ends[0], ends[1] if len(ends) == 2 else far, 30)
    h = np.asarray(ctx.ground(line[:, 0], line[:, 1]), float)
    paved = shapely.contains_xy(ctx.tarmac, line[:, 0], line[:, 1]) & np.isfinite(h)
    road_top = max(p["z"], float(h[paved].max()) if paved.any() else p["z"])
    parts = _Parts()
    (_gantry if rec["kind"] == "gantry" else _mast)(parts, rec, ctx, p, on, left, road_top)
    materials = {m: Material(m, m, properties=dict(PROPERTIES)) for m in (STEEL, BLACK, GREEN)}
    materials |= {f"{LENS}_{k}": Material(f"{LENS}_{k}", LENS, properties=dict(PROPERTIES)) for k in range(LIGHTS)}
    return Built(parts.meshes(ctx.frame), materials,
                 {name: Image.new("RGB", (16, 16), colour) for name, colour in COLOURS.items()},
                 data={"startinglights.ini": ini([("SETTINGS", SETTINGS)])})
