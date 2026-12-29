"""Race tracks: guard rail, concrete, tyre walls and debris fences beside the tarmac.

**Where.** In this order:
1. The venue's own facts: `barriers`, lines read off open imagery or taken from documents, each with its `kind`; and
   `roadside_barriers`, round the outside of the corner at `at`, known only by how far their face stands from the
   road's edge (`from_edge_m`) and how far along the road they run before and after there.
2. OpenStreetMap's `barrier` ways near the raceway. A mapped wall rarely says what it's made of, so the facts may
   (`barrier_kinds`, by way id), then its own `material` (concrete, tyres, metal); a wall nobody describes is drawn as
   guard rail and marked `estimated`.
3. A rule, for the roadside where neither has anything within RULE_REACH_M, unless the facts say the venue's barriers
   are all there (`barriers_complete`). All of it is `estimated`: rail STRAIGHT_M beyond the tarmac on the straights
   and CORNER_M outside a corner, or BEHIND_TRAP_M behind whatever run-off the track has there, and nothing inside a
   corner. Tyres stand in front where a car leaving the road would meet it nearly head on (TYRE_ANGLE_DEG), and in
   front of a mapped rail, or a wall nobody describes, by the same rule: as many rows as there's room for. Round a
   kart track all of it stands KART_M from the tarmac, and none stands inside the lap, which is open grass.

FIA Safety Bulletin 41 asks for tyres wherever a car can hit at more than 20 degrees. At Baskerville, measured on open
imagery, bare rails are hit at about 28 degrees and tyre walls at 52 to 77, so the rule takes 45, between the two.

A barrier is cut wherever tarmac passes (a pit lane, a link road, another layout), and where there's no ground.

**What.** Lines run along the middle of the barrier; its face is the side nearest the tarmac.
- `rail`: three W-beams on posts, bare or in `paint`. Beams of 0.31 m with the 4 cm that FIA Appendix O (12.3) allows
  between them and under the lowest come to 1.05 m.
- `concrete`: a plain vertical wall, 1 m high (estimated).
- `tyre`: stacks five tyres high, `rows` deep, touching, every other row set half a tyre along. `backing` is the
  barrier behind them, if any. One stack is one drum with its tyres painted on: hundreds of metres of tyres are always
  drawn, so they have to be cheap. A stack between others shows only its top.
- `fence`: wire mesh on steel posts, for spectators.
- `fence_m` on a rail or a wall: a debris fence above it, its top turned towards the track (FIA standard 3502-2018: at
  least 3.5 m).

**Collision.** One unseen wall round each barrier (`1WALL_BARRIER_`), smooth along its face, so a car slides along it
instead of catching on a post or a stack. It's as high as what is drawn. Tyres are as hard as concrete: soft walls need
Custom Shaders Patch's extended track physics, which stops the original game from loading the track.
"""

from __future__ import annotations

import numpy as np
import shapely
import shapely.ops
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d
from scipy.spatial import cKDTree

from mapcreator.core import decks, power, textures
from mapcreator.core.layout import RACE_CAR_BACK_M
from mapcreator.core.race import Built, Context, Venue, layouts
from mapcreator.core.roadside import _strip
from mapcreator.core.scene import Material, Mesh

PREFIX = "RACE_BARRIER"
COLLIDER = "1WALL_BARRIER"

KINDS = ("rail", "concrete", "tyre", "fence")
MADE_OF = {"concrete": "concrete", "tyres": "tyre", "tires": "tyre", "metal": "rail", "steel": "rail"}  # by `material`
OSM_KINDS = {"guard_rail": "rail", "jersey_barrier": "concrete", "fence": "fence"}  # by `barrier`; `wall`: unknown

# The rule (estimates; Baskerville's own rails stand 6-15 m beyond the tarmac).
STRAIGHT_M = 8.0  # beyond the tarmac
CORNER_M = 25.0  # outside a corner with no run-off of its own
KART_M = 10.0  # "the usual requirement": Karting Australia, Circuit Regulations (November 2024), section B, 8(d)(vi)
KART_REACH_M = 25.0  # as RULE_REACH_M: a fence further off than this is the paddock's or the neighbour's
BEHIND_TRAP_M = 3.0  # behind a run-off area's far edge: the path FIM's 2024 circuit standard asks for
RULE_REACH_M = 60.0  # a barrier this near the tarmac on that side is that side's barrier
RULE_CLEAR_M = 3.0  # from any tarmac, another part of the lap's included
BLEND_M = 20.0  # how gradually the rail swings out to a corner or a trap
TYRE_ANGLE_DEG = 45.0
TYRE_ROWS = 3
RAY_M = 100.0
DROP_M, DROP_OVER_M = 1.0, 4.0  # ground falling this much over this far is a bank, and the rail stands at its top
BANK_CLEAR_M = 4.0  # but no closer to the tarmac than this
UP_BANK_M, UP_CLEAR_M = 5.0, 2.5  # then moved up to this far to the brow itself, and to this near the tarmac
UP_RISE_M, BROW_M = 0.3, 0.1  # where that lifts it this much; this far below the highest ground there is the brow
RAY_EVERY_M = 5.0
RAY_WINDOW_M = 25.0  # the angles are taken together over this much of the barrier
RAY_MIN = 3
TYRE_MIN_M = 10.0
TYRE_GAP_M = 25.0

BOX_CLEAR_M = 3.3  # from the middle of a pit box or a car on the grid: validation asks for 3 m of each
GRID_CLEAR_M = 3.05  # a barrier moved out round the grid is cut only where it's still nearer than this
LAP_M = 4.0  # the rule's barrier runs on this far behind the end of one close to the road
MIN_PIECE_M = 3.0
MIN_RULE_PIECE_M = 24.0
CURL_R_M = 4.0  # a rail's open end curls away from the track, so no square end faces a car (an estimate)
CURL_DEG = 75.0
CURL_NEAR_M = 6.0  # a mapped rail's only where it ends this close to the road
JOIN_M = 6.0  # the rule's rail ends where a mapped barrier this near does
EASE_M = 12.0  # coming to it over this much
TARMAC_GAP_M = 0.5  # between a barrier's face and the tarmac
NUDGE_M = 3.0  # a line drawn no further than this over the tarmac's edge is moved off it; further in, it's cut
SAMPLE_M = 4.0
STREET_FENCE_M = 2.0  # a mapped fence this near a street circuit's own wall makes way for it
SHARP_DEG = 40.0  # a traced line turning more than this at a point has a real corner there

BEAM_H, BEAM_GAP = 0.31, 0.04
BEAM_D = 0.08
RAIL_H = 3 * (BEAM_H + BEAM_GAP)
RAIL_D = 0.3  # beam and post
POST_M, POST_W = 2.0, 0.12
CONCRETE_H, CONCRETE_D = 1.0, 0.3
TYRE_D, TYRE_W, TYRES_HIGH = 0.63, 0.21, 5  # a touring car's tyre
TYRE_H = TYRE_W * TYRES_HIGH
TYRE_SIDES = 10
DEBRIS_H, DEBRIS_TOP = 3.5, 0.2  # the last 0.2 m leans 45 degrees over the track side
FENCE_H, FENCE_D = 1.8, 0.1
FENCE_POST_M, FENCE_POST_W = 4.0, 0.08
SINK_M = 0.15  # drawn this far into the ground, so a slope shows no gap
COLLIDER_SINK_M = 0.5
RUN_OFF_M = 60.0  # a tree this near the tarmac or nearer is in the run-off, where...
BACKED_M = 30.0  # ...a barrier stands this near behind it, seen from the track...
BACK_SLACK_M = 3.0  # ...or the line back to it passes a barrier's end by no more than this
UNGUARDED_M = 10.0  # with no barrier in front or behind, no tree stands nearer the tarmac than this
CHUNK_M = 100.0  # drawn in pieces about this long, so the game leaves out those off screen

RAIL, CONCRETE, TYRE, MESH = "barrier_rail", "barrier_concrete", "barrier_tyre", "barrier_mesh"
WHITE = "barrier_rail_white"
PAINTED = {"white": WHITE}  # what a painted rail looks like, by a record's `paint`
KN5 = {RAIL: {"ksAmbient": 0.4, "ksDiffuse": 0.55, "ksSpecular": 0.35, "ksSpecularEXP": 30.0},
       CONCRETE: {"ksAmbient": 0.38, "ksDiffuse": 0.5, "ksSpecular": 0.03, "ksSpecularEXP": 12.0},
       # More ambient than the rest: the side away from the sun read as one black block in game.
       TYRE: {"ksAmbient": 0.55, "ksDiffuse": 0.5, "ksSpecular": 0.05, "ksSpecularEXP": 12.0},
       WHITE: {"ksAmbient": 0.4, "ksDiffuse": 0.5, "ksSpecular": 0.1, "ksSpecularEXP": 15.0},
       MESH: {"ksAmbient": 0.4, "ksDiffuse": 0.5, "ksSpecular": 0.1, "ksSpecularEXP": 20.0}}
MESH_TILE_M = 0.8


# --- Where ------------------------------------------------------------------------------------------------------------

def plan(venue: Venue, ctx: Context) -> list[dict]:
    """Every barrier, as records: id, kind, rows, backing, height_m, fence_m, source, licence, estimated, line."""
    found = _known(venue, ctx, {str(r["barrier"]) for rs in ctx.records.values() for r in rs if "barrier" in r})
    street = venue.facts.get("street_walls")
    roads: dict[float, tuple] = {}
    if not (venue.facts.get("barriers_complete") or {}).get("value"):
        near = {str(f["id"]) for f in venue.facts.get("roadside_barriers", [])}
        # A park's own fence is no wall for a street circuit's cars: they get theirs in front of it, or in its place.
        own = [b for b in found if street and b["kind"] == "fence"]
        found = [b for b in found if not (street and b["kind"] == "fence")]
        ruled = _by_rule(ctx, [b["xy"] for b in found if b["id"] not in near],
                          [shapely.get_coordinates(g) for b in found if b["id"] in near for g in _clear(b, ctx, roads)],
                          street, _links_driven(venue, ctx), venue.karts)
        walls = shapely.union_all([shapely.LineString(r["xy"]).buffer(STREET_FENCE_M) for r in ruled])
        for b in own:
            left = shapely.get_parts(shapely.difference(shapely.LineString(b["xy"]), walls))
            found += [{**b, "id": b["id"] + (f"_{k}" if k else ""), "xy": shapely.get_coordinates(g)}
                      for k, g in enumerate(left) if g.length >= MIN_PIECE_M]
        found += ruled
    fences = [f["xy"] for f in venue.facts.get("debris_fences", [])]
    out = []
    for b, lines in _tyres_before_walls(venue, found, [_clear(b, ctx, roads) for b in found], ctx, roads):
        if b["kind"] == "rail" and _mapped(b):
            lines = _ends_turned(b, lines, [o["xy"] for o in found if o is not b], ctx)
        for part, (line, fenced) in enumerate(_split(lines, fences if b["kind"] != "fence" else [])):
            out.append({**{k: v for k, v in b.items() if k != "xy"},
                        "id": b["id"] + (f"_{part}" if part else ""), "height_m": height(b["kind"]),
                        "fence_m": DEBRIS_H if fenced or (street and b["source"] == "rule") else 0.0,
                        "length_m": round(shapely.length(line), 1),
                        "line": np.round(shapely.get_coordinates(line), 3).tolist()})
    return out


def _mapped(b: dict) -> bool:
    return b["source"].startswith("OpenStreetMap")


def _tyres_before_walls(venue: Venue, found: list[dict], lines: list[list[shapely.LineString]], ctx: Context,
                        roads: dict[float, tuple]) -> list[tuple[dict, list[shapely.LineString]]]:
    """Each barrier with its clear pieces (`lines`), and tyres in front of a mapped rail, or a wall nobody describes,
    where cars leaving the road would meet it nearly head on: OpenStreetMap seldom says that tyres stand there. As many
    rows as there's room for. None at a venue where a map or the facts do say where its tyres are."""
    told = {str(k["way"]) for k in venue.facts.get("barrier_kinds", [])}
    if any(b["kind"] == "tyre" and b["source"] != "rule" for b in found):
        return list(zip(found, lines))
    every = [(k, g) for k, got in enumerate(lines) for g in got]
    runs = _tyre_runs(ctx, [shapely.get_coordinates(g) for _, g in every], _links_driven(venue, ctx))
    road = ctx.tarmac if ctx.road is None else ctx.road
    out = []
    for k, b in enumerate(found):
        if b["kind"] != "rail" or not _mapped(b) or b["id"].removeprefix("w") in told:
            out.append((b, lines[k]))
            continue
        bare, tyres = [], []
        for (j, _), pieces in zip(every, runs):
            if j != k:
                continue
            left = None  # the rail so far, up to a run of tyres
            for xy, head_on in pieces:
                got = _in_front(b, xy, road, ctx, roads) if head_on else None
                if got is None:
                    left = xy if left is None else np.vstack([left, xy[1:]])
                    continue
                tyres.append(got)
                bare, left = bare + ([left] if left is not None else []), None
            bare += [left] if left is not None else []
        out.append((b, [shapely.LineString(xy) for xy in bare]))
        out += [({**t, "id": f"{b['id']}_tyres{i or ''}"}, [shapely.LineString(t["xy"])]) for i, t in enumerate(tyres)]
    return out


def _in_front(b: dict, xy: np.ndarray, road: shapely.Geometry, ctx: Context, roads: dict[float, tuple]
              ) -> dict | None:
    """A tyre wall along the track side of a stretch of rail, which stays where it is as the backing: as many rows, up
    to the rule's, as stand clear of the tarmac and the pits. None where not even one does."""
    line = _facing(xy, road)
    for rows in range(TYRE_ROWS, 0, -1):
        front = decks.offset(line, _tyres_deep(rows) / 2)
        t = _record(b["id"], "tyre", front, rows=rows, backing="rail", source=f"{b['source']}; tyres by rule",
                    licence=b["licence"], estimated=True)
        g = shapely.LineString(front)
        if (g.distance(ctx.tarmac) >= depth(t) / 2 + TARMAC_GAP_M - 0.01
                and sum(p.length for p in _clear(t, ctx, roads)) > g.length - 0.5):
            return t
    return None


def height(kind: str) -> float:
    return {"rail": RAIL_H, "concrete": CONCRETE_H, "tyre": TYRE_H, "fence": FENCE_H}[kind]


def depth(record: dict) -> float:
    """From the track-side face to the back."""
    if record["kind"] == "tyre":
        return _tyres_deep(record["rows"]) + ({"rail": RAIL_D, "concrete": CONCRETE_D}.get(record["backing"], 0.0))
    return {"rail": RAIL_D, "concrete": CONCRETE_D, "fence": FENCE_D}[record["kind"]]


def _tyres_deep(rows: int) -> float:
    return TYRE_D * (1 + (rows - 1) * np.sqrt(3) / 2)


def _record(id_, kind, xy, *, rows=1, backing=None, paint=None, source, licence, estimated) -> dict:
    if kind not in KINDS:
        raise ValueError(f"barrier {id_}: unknown kind {kind!r}")
    if paint not in (None, *PAINTED):
        raise ValueError(f"barrier {id_}: unknown paint {paint!r}")
    tyre = kind == "tyre"
    return {"id": str(id_), "kind": kind, "rows": int(rows) if tyre else 0, "backing": backing if tyre else None,
            "paint": paint,
            "source": source, "licence": licence, "estimated": bool(estimated), "xy": np.asarray(xy, float)}


def _known(venue: Venue, ctx: Context, taken: set[str]) -> list[dict]:
    """The facts' barriers and OSM's, but for those (`taken`) an earlier item builds itself, such as a pit wall, and the
    ways a fact's own barrier stands `instead_of`."""
    out = []
    taken = taken | {str(w) for f in venue.facts.get("barriers", []) for w in f.get("instead_of", ())}
    for f in venue.facts.get("barriers", []):
        if str(f["id"]) not in taken:
            out.append(_record(f["id"], f["kind"], _smooth(f["xy"]), rows=f.get("rows", 1), backing=f.get("backing"),
                               paint=f.get("paint"), source=f["source"], licence=f["licence"],
                               estimated=f.get("estimated", False)))
    for f in venue.facts.get("roadside_barriers", []):
        b = _record(f["id"], f["kind"], [(0.0, 0.0)], rows=f.get("rows", 1), backing=f.get("backing"),
                    paint=f.get("paint"), source=f["source"], licence=f["licence"], estimated=f["estimated"])
        out.append({**b, "xy": _beside(f, depth(b), ctx)})
    kinds = {str(k["way"]): k for k in venue.facts.get("barrier_kinds", [])}
    for w in venue.barriers:
        tags = w.get("tags") or {}
        tag, made = tags.get("barrier"), MADE_OF.get(tags.get("material"))
        if tag == "fence" and made != "tyre":
            made = None  # a metal fence is a fence
        if (str(w["id"]) in taken or len(w["xy"]) < 2
                or (tag not in ("wall", *OSM_KINDS) and not (tag == "retaining_wall" and made == "tyre"))):
            continue
        said = kinds.get(str(w["id"]))
        kind = said["kind"] if said else made or OSM_KINDS.get(tag, "rail")
        out.append(_record(f"w{w['id']}", kind, w["xy"],
                           rows=(said or {}).get("rows", 1), backing=(said or {}).get("backing"),
                           paint=(said or {}).get("paint"),
                           source="OpenStreetMap" + (f"; {said['source']}" if said else ""), licence="ODbL 1.0",
                           estimated=(said.get("estimated", False) if said
                                      else made is None and tag not in OSM_KINDS)))
    return out


def _beside(f: dict, deep: float, ctx: Context) -> np.ndarray:
    """The line of a barrier known by its distance from the road's edge, round the outside of the corner at `at`."""
    i = int(np.argmin(np.hypot(*(ctx.xy - np.asarray(f["xy"], float).reshape(2)).T)))
    side = "R" if ctx.curvature[i] > 0 else "L"
    d = np.linspace(ctx.s[i] - f["before_m"], ctx.s[i] + f["after_m"], max(int(f["before_m"] + f["after_m"]) // 2, 2))
    half = ctx.half_left if side == "L" else ctx.half_right
    offs = np.interp(np.mod(d, ctx.length), ctx.s, half) + f["from_edge_m"] + deep / 2
    return np.array([ctx.beside(x, o if side == "L" else -o) for x, o in zip(d, offs)], float)


def _smooth(xy, every_m: float = SAMPLE_M) -> np.ndarray:
    """A curve through a traced line's points, which are far apart on a long bend. A sharp corner stays one."""
    p = np.asarray(xy, float)
    p = p[np.r_[True, np.hypot(*np.diff(p, axis=0).T) > 1e-6]]
    if len(p) < 3:
        return p
    seg = np.diff(p, axis=0)
    length = np.hypot(*seg.T)
    unit = seg / length[:, None]
    # At a point the curve runs along the mean of its two sides, the shorter one counting for more.
    mean = (unit[:-1] * length[1:, None] + unit[1:] * length[:-1, None]) / (length[:-1] + length[1:])[:, None]
    sharp = np.degrees(np.arccos(np.clip((unit[:-1] * unit[1:]).sum(axis=1), -1, 1))) > SHARP_DEG
    out = [p[:1]]
    for i in range(len(seg)):
        t0 = unit[i] if i == 0 or sharp[i - 1] else mean[i - 1]
        t1 = unit[i] if i == len(seg) - 1 or sharp[i] else mean[i]
        u = np.linspace(0, 1, max(int(np.ceil(length[i] / every_m)), 1) + 1)[1:, None]
        out.append((2 * u**3 - 3 * u**2 + 1) * p[i] + (u**3 - 2 * u**2 + u) * length[i] * t0
                   + (-2 * u**3 + 3 * u**2) * p[i + 1] + (u**3 - u**2) * length[i] * t1)
    return np.vstack(out)


def _grid(ctx: Context) -> shapely.Geometry | None:
    """Each column of cars on the grid as a line through their middles, on past the start line to where a reversed
    layout has its own, so a barrier beside it moves out in one piece."""
    columns: dict[float, set[float]] = {}
    for r in ctx.records.get("markings", []):
        if r["kind"] == "car_box":
            d = r["behind_line_m"] + RACE_CAR_BACK_M
            columns.setdefault(r["offset_m"], set()).update((-d, d))
    return shapely.union_all([shapely.LineString([ctx.beside(ctx.start_m + d, off) for d in sorted(at)])
                              for off, at in columns.items()]) if columns else None


def _kept_off(ctx: Context, deep: float) -> tuple[shapely.Geometry, shapely.Geometry]:
    """The ground a barrier this deep keeps its middle off, all tarmac and the pit lane's, and the same drawn in a
    little, which its line is cut with."""
    taken = [ctx.tarmac] + [z for k, z in ctx.zones.items() if k == "pit_lane" and z is not None]
    # Nor so near a pit box that a car put down there stands against it.
    boxes = [shapely.Point(r["e"], r["n"]).buffer(BOX_CLEAR_M + deep / 2)
             for r in ctx.records.get("pit_lane", []) if r["item"] == "box"]
    road = shapely.union_all([shapely.buffer(shapely.union_all(taken), deep / 2 + TARMAC_GAP_M), *boxes])
    inner = shapely.buffer(road, -0.1)
    if cars := _grid(ctx):  # nor a car on the grid
        road = shapely.union(road, shapely.buffer(cars, BOX_CLEAR_M + deep / 2))
        inner = shapely.union(inner, shapely.buffer(cars, GRID_CLEAR_M + deep / 2))
    out = road, inner
    shapely.prepare(out)
    return out


def _clear(b: dict, ctx: Context, roads: dict[float, tuple]) -> list[shapely.LineString]:
    """The pieces of a barrier's line that stand clear of all tarmac and the pit lane's ground, on ground. None stands on a
    road that goes under the track, nor on the kerb of the bridge over it, where a fence on the map is often the
    bridge's own railing: the bridge has parapets of its own. `roads`: `_kept_off` by depth, filled in here, since it's
    the slow part on a track with many roads."""
    deep = depth(b)
    if deep not in roads:
        roads[deep] = _kept_off(ctx, deep)
    road, inner = roads[deep]
    line = shapely.LineString(_nudged(np.asarray(b["xy"], float), road))
    keep = shapely.difference(line, inner)
    if ctx.crossing is not None:
        keep = shapely.difference(keep, shapely.buffer(ctx.crossing, depth(b) / 2 + TARMAC_GAP_M))
    out = []
    for piece in shapely.get_parts(keep):
        xy = decks.stations(shapely.get_coordinates(piece), SAMPLE_M)
        ok = np.isfinite(np.asarray(ctx.ground(xy[:, 0], xy[:, 1]), float))
        for i, j in _runs(ok):
            if j > i:
                got = shapely.LineString(xy[i:j + 1])
                if got.length >= MIN_PIECE_M:
                    out.append(got)
    return out


def _curled(line: np.ndarray, keep_off: shapely.Geometry, ctx: Context, cuts=(0.0,)) -> np.ndarray:
    """The line with its last end curled away from the track, so a car meets the rail's side and not its square end: an
    arc of CURL_R_M through CURL_DEG on from the end, or from as little further back (`cuts`, metres) as clears
    `keep_off` and has ground. As it is with nowhere."""
    g = shapely.LineString(line)
    for cut in cuts:
        if g.length - cut < CURL_R_M:
            break
        kept = shapely.get_coordinates(shapely.ops.substring(g, 0.0, g.length - cut))
        end, before = kept[-1], shapely.get_coordinates(g.interpolate(g.length - cut - 1.0))[0]
        way = (end - before) / max(np.hypot(*(end - before)), 1e-9)
        away = np.array([-way[1], way[0]])
        middle = ctx.xy[np.argmin(np.hypot(*(ctx.xy - end).T))]
        away = away if (end - middle) @ away > 0 else -away
        a = np.radians(np.linspace(0.0, CURL_DEG, 7)[1:, None])
        arc = end + CURL_R_M * (way * np.sin(a) + away * (1 - np.cos(a)))
        if (not shapely.LineString(arc).intersects(keep_off)
                and np.isfinite(np.asarray(ctx.ground(*arc.T), float)).all()):
            return np.vstack([kept, arc])
    return line


def _ends_turned(b: dict, lines: list[shapely.LineString], others: list, ctx: Context) -> list[shapely.LineString]:
    """A mapped rail's pieces, each of its own ends within CURL_NEAR_M of the road's edge curled away from the track
    (`_curled`, our estimate) unless another barrier goes on from it. An opening cut for other tarmac stays square."""
    road = ctx.tarmac if ctx.road is None else ctx.road
    clear = shapely.buffer(ctx.tarmac, depth(b) / 2 + TARMAC_GAP_M - 0.1)
    mapped = np.asarray(b["xy"], float)[[0, -1]]
    if np.hypot(*(mapped[0] - mapped[1])) < JOIN_M:
        return lines
    out = []
    for g in lines:
        line = shapely.get_coordinates(g)
        for _ in range(2):
            at = shapely.Point(line[-1])
            if (np.hypot(*(mapped - line[-1]).T).min() < NUDGE_M and road.distance(at) < CURL_NEAR_M
                    and not any(shapely.LineString(o).distance(at) < JOIN_M for o in others if len(o) > 1)):
                line = _curled(line, clear, ctx, (0.0, 2.0, 4.0, 6.0))
            line = line[::-1]
        out.append(shapely.LineString(line))
    return out


def _nudged(xy: np.ndarray, road) -> np.ndarray:
    """The line with each stretch that strays a little over the road's edge moved back to it. A wall mapped beside
    the tarmac is often drawn a metre or two out; one that goes right across is left for `_clear` to open."""
    if not shapely.intersects(shapely.LineString(xy), road):
        return xy
    xy = decks.stations(xy, 2.0)
    p = shapely.points(xy)
    inside = shapely.contains(road, p)
    edge = shapely.boundary(road)
    for i, j in _runs(inside):
        if shapely.distance(p[i:j + 1], edge).max() <= NUDGE_M:
            xy[i:j + 1] = [shapely.get_coordinates(shapely.shortest_line(q, edge))[1] for q in p[i:j + 1]]
    return shapely.get_coordinates(shapely.simplify(shapely.LineString(xy), 0.1))  # no jogs where it was moved


def _split(lines: list[shapely.LineString], fences: list) -> list[tuple[shapely.LineString, bool]]:
    """Each line, cut where a debris fence starts and ends on top of it: (line, whether it carries one)."""
    if not fences:
        return [(line, False) for line in lines]
    near = shapely.buffer(shapely.union_all([shapely.LineString(f) for f in fences]), 1.5, cap_style="flat")
    out = []
    for line in lines:
        for part, fenced in ((shapely.intersection(line, near), True), (shapely.difference(line, near), False)):
            out += [(p, fenced) for p in shapely.get_parts(shapely.line_merge(part))
                    if p.geom_type == "LineString" and p.length > 0.5]
    return out


def _runs(mask) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[0, np.asarray(mask, int), 0]))
    return list(zip(edges[::2].tolist(), (edges[1::2] - 1).tolist()))


def _by_rule(ctx: Context, known: list, close: list = (), street: dict | None = None, links: list = (),
             karts: bool = False) -> list[dict]:
    """Rail, and tyres in front of it, along each side of the road that has no barrier of its own. One that stands close
    round a corner (`close`) guards only what's behind it: the rule goes on beside it, round a trap for one. A `street`
    circuit (the `street_walls` fact) has concrete walls instead, or rails where the fact's `kind` says so, close by on
    both sides and inside its corners too. One for `karts` has nothing inside the lap."""
    straight, corner = ((street["straight_m"], street["corner_m"]) if street else
                        (KART_M, KART_M) if karts else (STRAIGHT_M, CORNER_M))
    clear = min(RULE_CLEAR_M, straight / 2)
    reach_m = corner + RULE_CLEAR_M if street else KART_REACH_M if karts else RULE_REACH_M
    closed = bool(np.hypot(*(ctx.xy[0] - ctx.xy[-1])) < 1e-6)
    n = len(ctx.s) - 1 if closed else len(ctx.s)
    s, xy, head = ctx.s[:n], ctx.xy[:n], ctx.heading[:n]
    step = float(s[1] - s[0])
    left = np.column_stack([-np.sin(head), np.cos(head)])
    have = shapely.union_all([shapely.LineString(k) for k in known]) if known else None
    # A street circuit's walls stand between the road and whatever is beside it, car parks and paths included.
    traps = [] if street else [p.outline for p in ctx.patches if p.centreline is None]
    out = []
    road = shapely.union_all([shapely.buffer(ctx.tarmac, clear), *(shapely.buffer(t, 1.0) for t in traps)])
    behind = BEHIND_TRAP_M + (_tyres_deep(TYRE_ROWS) + RAIL_D) / 2
    stations = cKDTree(xy)
    lap = shapely.Polygon(xy).buffer(0) if karts and closed else None
    # Less a little at each end, so that the rule's line laps behind it.
    guarded = shapely.union_all([shapely.ops.substring(g, LAP_M, max(g.length - LAP_M, LAP_M))
                                 for g in map(shapely.LineString, close)])
    for side, sign, half in (("L", 1.0, ctx.half_left[:n]), ("R", -1.0, ctx.half_right[:n])):
        want, inside = np.full(n, straight), np.zeros(n, bool)
        for c in ctx.corners:
            on = ((s - c.from_m) % ctx.length <= c.to_m - c.from_m) if closed else (s >= c.from_m) & (s <= c.to_m)
            if c.inside == side:
                inside |= on & (street is None)
            else:
                want[on] = corner
        edge = xy + left * (sign * half)[:, None]
        want = _before_a_drop(_blur(want, BLEND_M / step, closed), edge, left * sign, ctx, closed)
        ok = ~inside
        if have is not None:
            # From a little inside the edge: a wall may be mapped just over it.
            reach = shapely.linestrings(np.stack([edge - left * sign * NUDGE_M, edge + left * sign * reach_m],
                                                 axis=1))
            ok &= ~shapely.intersects(reach, have)
        if not ok.any():
            continue
        # The ground to keep clear: a band along the road, and the traps that lie on this side of it. The barrier is
        # that ground's far edge, so it goes round behind a trap and comes back to the road where the trap ends.
        far = edge + left * (sign * want)[:, None]
        nxt = (np.arange(n) + 1) % n if closed else np.minimum(np.arange(n) + 1, n - 1)
        band = shapely.convex_hull(shapely.multipoints(np.stack([xy, xy[nxt], far[nxt], far], axis=1)))
        rays = shapely.linestrings(np.stack([edge, edge + left * sign * RAY_M], axis=1))[ok]
        beside = [shapely.buffer(t, behind) for t in traps if shapely.intersects(rays, t).any()]
        ground = shapely.union_all([*band, *beside])
        # Rounds the corners between the two. It also fills any gap narrower than twice this, and two stretches of a street
        # circuit may run closer together than that, each with walls of its own.
        ease = straight if street else BLEND_M
        ground = shapely.buffer(shapely.buffer(ground, ease), -ease)
        for part in shapely.get_parts(ground):
            for ring in (part.exterior, *part.interiors):
                m = max(int(ring.length / 2.0), 3)
                p = shapely.get_coordinates(shapely.line_interpolate_point(ring, np.arange(m) * ring.length / m))
                gap, at = stations.query(p)
                across = ((p - xy[at]) * left[at]).sum(axis=1) * sign
                keep = ok[at] & (across > 0) & (gap > half[at] + clear)
                if lap is not None:
                    keep &= ~shapely.contains_xy(lap, p)
                if len(close):
                    keep &= ~shapely.intersects(shapely.linestrings(np.stack([xy[at], p], axis=1)), guarded)
                if not closed:  # not across the road's ends
                    keep &= (at > 0) & (at < n - 1)
                turn = 0 if keep.all() else int(np.argmin(keep))  # so no run goes over the ring's join
                order = (np.arange(m) + turn) % m
                for i, j in _runs(keep[order]):
                    line = p[order[i:j + 1]]
                    if keep.all():
                        line = np.vstack([line, line[:1]])
                    if len(line) < 2:
                        continue
                    for piece in shapely.get_parts(shapely.difference(shapely.LineString(line), road)):
                        if piece.length >= MIN_RULE_PIECE_M:
                            got = _up_to_the_brow(shapely.get_coordinates(piece), ctx, traps, closed=keep.all())
                            out.append(shapely.get_coordinates(shapely.simplify(shapely.LineString(got), 0.05)))
    recs, wall = [], street.get("kind", "concrete") if street else "rail"
    common = {"source": "rule", "licence": None, "estimated": True}
    for k, (line, tyres) in enumerate(run for runs in _tyre_runs(ctx, out, links) for run in runs):
        recs.append(_record(f"rule{k:03d}", "tyre" if tyres else wall, line, rows=TYRE_ROWS, backing=wall,
                            **common))
    lines, mapped = [r["xy"] for r in recs], [np.asarray(k, float) for k in known]
    ended = [_finished(r["xy"], lines[:k] + lines[k + 1:], mapped, road, ctx) if r["kind"] == "rail" and not street
             else r["xy"] for k, r in enumerate(recs)]
    return [{**r, "xy": xy} for r, xy in zip(recs, ended)]


def _finished(line: np.ndarray, ruled: list[np.ndarray], mapped: list[np.ndarray], keep_off: shapely.Geometry,
              ctx: Context) -> np.ndarray:
    """A ruled rail's line with each open end curled away from the track (`_curled`), or brought to the end of a `mapped`
    barrier within JOIN_M, so no gap is left between the two. An end that runs on into another of the `ruled` ones or
    along a mapped one stays."""
    if np.hypot(*(line[0] - line[-1])) < 1e-6 or shapely.LineString(line).length < 2 * EASE_M:
        return line
    ends = np.array([p for m in mapped for p in (m[0], m[-1])]).reshape(-1, 2)
    for _ in range(2):  # the far end, then the near one
        gap = np.hypot(*(ends - line[-1]).T)
        if len(gap) and gap.min() < JOIN_M:
            g = shapely.LineString(line)
            start = g.length - EASE_M
            at = np.linspace(start, g.length, 7)
            p = shapely.get_coordinates(shapely.line_interpolate_point(g, at))
            p += (ends[np.argmin(gap)] - p[-1]) * (((at - start) / EASE_M) ** 2)[:, None]
            if not shapely.LineString(p).intersects(keep_off):
                line = np.vstack([shapely.get_coordinates(shapely.ops.substring(g, 0.0, start)), p[1:]])
        elif not any(shapely.LineString(o).distance(shapely.Point(line[-1])) < JOIN_M
                     for o in (*ruled, *mapped) if len(o) > 1):
            line = _curled(line, keep_off, ctx, (CURL_R_M, 2 * CURL_R_M))
        line = line[::-1]
    return line


def _before_a_drop(want: np.ndarray, edge: np.ndarray, out: np.ndarray, ctx: Context, closed: bool) -> np.ndarray:
    """How far out the rail stands, brought in to the top of any bank that falls away before it."""
    d = np.arange(0.0, want.max() + DROP_OVER_M + 0.5)
    at = edge[:, None] + out[:, None] * d[None, :, None]
    z = np.asarray(ctx.ground(at[..., 0].ravel(), at[..., 1].ravel()), float).reshape(len(edge), -1)
    over = int(DROP_OVER_M)
    falls = np.nan_to_num(z[:, :-over] - z[:, over:], nan=0.0) >= DROP_M  # no ground there: not a bank
    top = np.where(falls.any(axis=1), np.maximum(d[falls.argmax(axis=1)], BANK_CLEAR_M), np.inf)
    # Held for a blend's length each way, so that smoothing doesn't carry it back over the bank.
    per_m = 1 / float(ctx.s[1] - ctx.s[0])
    top = minimum_filter1d(np.minimum(top, want), 2 * int(BLEND_M * per_m) + 1, mode="wrap" if closed else "nearest")
    return np.minimum(want, _blur(top, BLEND_M / 2 * per_m, closed)) if falls.any() else want


def _up_to_the_brow(line: np.ndarray, ctx: Context, traps: list, closed: bool) -> np.ndarray:
    """The line moved in where the ground falls away between the tarmac or a trap and it. Down a bank a car would meet
    it in the air."""
    p = shapely.points(line)
    clear = {UP_CLEAR_M: ctx.tarmac}
    if traps:
        clear[1.0 + (_tyres_deep(TYRE_ROWS) + RAIL_D) / 2] = shapely.union_all(traps)
    room = np.column_stack([shapely.distance(p, g) - m for m, g in clear.items()])
    at = room.argmin(axis=1)
    near = np.array([shapely.get_coordinates(shapely.shortest_line(q, list(clear.values())[k]))[1]
                     for q, k in zip(p, at)])
    u = near - line
    u /= np.maximum(np.hypot(*u.T), 1e-9)[:, None]
    room = np.clip(room.min(axis=1), 0.0, UP_BANK_M)
    k = np.linspace(0, 1, 21)
    q = line[:, None] + u[:, None] * (room[:, None] * k)[..., None]
    z = np.asarray(ctx.ground(q[..., 0].ravel(), q[..., 1].ravel()), float).reshape(len(line), -1)
    top = np.nanmax(np.where(np.isfinite(z), z, -np.inf), axis=1)
    first = (z >= top[:, None] - BROW_M).argmax(axis=1)
    move = np.where(top - z[:, 0] >= UP_RISE_M, room * k[first], 0.0)
    mode = "wrap" if closed else "nearest"
    step = max(float(np.median(np.hypot(*np.diff(line, axis=0).T))), 0.1)
    held = maximum_filter1d(move, 2 * int(BLEND_M / 2 / step) + 1, mode=mode)
    move = np.minimum(gaussian_filter1d(held, BLEND_M / 4 / step, mode=mode), room)
    return line + u * move[:, None]


def _blur(a: np.ndarray, sigma: float, closed: bool) -> np.ndarray:
    return gaussian_filter1d(a, sigma, mode="wrap" if closed else "nearest")


def _links_driven(venue: Venue, ctx: Context) -> list[tuple]:
    """The piece of its own that each layout with a link drives: its middle line, headings and half widths."""
    out = []
    for walk in layouts.walks(venue, ctx):
        if walk.swap is None:
            continue
        at = layouts.line(walk, ctx)
        way = np.gradient(at.xy, axis=0)
        out.append((at.xy[at.link], np.arctan2(way[:, 1], way[:, 0])[at.link], at.half_left[at.link],
                    at.half_right[at.link]))
    return out


def _tyre_runs(ctx: Context, lines: list[np.ndarray], links=()) -> list[list[tuple[np.ndarray, bool]]]:
    """Each line cut, in its order, into the stretches that cars leaving the road, or one of the `links`, meet at
    TYRE_ANGLE_DEG or more, and the rest. A car leaves along the road's direction, from the middle or either side of it,
    and meets the first line."""
    if not lines:
        return []
    geoms = np.array([shapely.LineString(line) for line in lines])
    tree = shapely.STRtree(geoms)
    every = max(int(round(RAY_EVERY_M / (ctx.s[1] - ctx.s[0]))), 1)
    roads = [(ctx.xy, ctx.heading, ctx.half_left, ctx.half_right), *links]
    hits = list(zip(*(_hits(geoms, tree, *(v[::every] for v in road)) for road in roads)))
    out = []
    for g, by_road in zip(geoms, hits):
        at = np.linspace(0, g.length, max(int(g.length / 2), 1) + 1)
        tyres = np.zeros(len(at), bool)
        for h in by_road:
            if h:
                h = np.array(h)
                for i, d in enumerate(at):
                    near = h[np.abs(h[:, 0] - d) <= RAY_WINDOW_M / 2, 1]
                    tyres[i] |= len(near) >= RAY_MIN and np.median(near) >= TYRE_ANGLE_DEG
        if tyres.any():
            for i, j in _runs(~tyres):  # a short gap between two lengths of tyres is filled
                if 0 < i and j < len(at) - 1 and at[j] - at[i] < TYRE_GAP_M:
                    tyres[i:j + 1] = True
            for i, j in _runs(tyres):
                if at[j] - at[i] < TYRE_MIN_M:
                    tyres[i:j + 1] = False
        cuts = [0.0]
        for i, j in _runs(tyres):
            cuts += [at[i], at[j]]
        cuts.append(g.length)
        out.append([])
        for k, (a, b) in enumerate(zip(cuts, cuts[1:])):
            if b - a > 0.5:
                out[-1].append((shapely.get_coordinates(shapely.ops.substring(g, a, b)), k % 2 == 1))
    return out


def _hits(geoms: np.ndarray, tree: shapely.STRtree, xy, heading, half_left, half_right) -> list[list[tuple]]:
    """For each line, where along it a car leaving a road meets it first, and at what angle (degrees)."""
    hits: list[list[tuple[float, float]]] = [[] for _ in geoms]
    for p0, h, left, right in zip(xy, heading, half_left, half_right):
        u = np.array([np.cos(h), np.sin(h)])
        nrm = np.array([-u[1], u[0]])
        for off in (-right, 0.0, left):
            o = p0 + nrm * off
            ray, start = shapely.LineString([o, o + u * RAY_M]), shapely.Point(o)
            best = None
            for g in tree.query(ray, predicate="intersects"):
                for p in shapely.points(shapely.get_coordinates(shapely.intersection(ray, geoms[g]))):
                    if best is None or start.distance(p) < best[0]:
                        best = (start.distance(p), g, geoms[g].project(p))
            if best:
                g, at = geoms[best[1]], best[2]
                a, b = (np.array(g.interpolate(np.clip(at + d, 0, g.length)).coords[0]) for d in (-0.5, 0.5))
                along = abs(float((b - a) @ u)) / max(float(np.hypot(*(b - a))), 1e-9)
                hits[best[1]].append((at, float(np.degrees(np.arccos(min(along, 1.0))))))
    return hits


# --- What -------------------------------------------------------------------------------------------------------------

def build(records: list[dict], ctx: Context) -> Built:
    meshes: list[Mesh] = []
    zones = []
    for k, r in enumerate(records):
        line = _facing(np.asarray(r["line"], float), ctx.tarmac if ctx.road is None else ctx.road)
        zones.append(shapely.buffer(shapely.LineString(line), depth(r) / 2 + 0.5))
        length = shapely.LineString(line).length
        n = max(int(round(length / CHUNK_M)), 1)
        for c in range(n):
            piece = shapely.get_coordinates(shapely.ops.substring(shapely.LineString(line), length * c / n,
                                                                  length * (c + 1) / n))
            for material, pieces in _drawn(r, piece, ctx).items():
                material = PAINTED.get(r.get("paint"), material) if material == RAIL else material
                for m in decks.meshes(f"{PREFIX}_{k:03d}_{c:02d}_{material[8:].upper()}", material, pieces, ctx.frame):
                    m.cast_shadows = material != MESH
                    meshes.append(m)
        meshes.append(_collider(f"{COLLIDER}_{k:03d}", r, line, ctx))
    used = {m.material for m in meshes if m.renderable}
    images = {RAIL: textures.steel, WHITE: white_texture, CONCRETE: textures.kerb, TYRE: tyre_texture,
              MESH: mesh_texture}
    return Built(meshes=meshes,
                 materials={m: Material(m, m, kind="alpha_test" if m == MESH else "opaque", properties=dict(KN5[m]))
                            for m in KN5 if m in used or (m == RAIL and meshes)},
                 textures={m: images[m]() for m in KN5 if m in used or (m == RAIL and meshes)},
                 records=records, zones=shapely.union_all(zones) if zones else None)


def _facing(line: np.ndarray, tarmac) -> np.ndarray:
    """The line turned so that the race track is on its left: `tarmac` is the road alone, without a pit lane."""
    mid = np.linspace(0, len(line) - 2, min(len(line) - 1, 9)).astype(int)
    p = (line[mid] + line[mid + 1]) / 2
    d = line[mid + 1] - line[mid]
    nrm = np.column_stack([-d[:, 1], d[:, 0]]) / np.maximum(np.hypot(*d.T), 1e-9)[:, None]
    to_left = shapely.distance(shapely.points(p + nrm), tarmac) < shapely.distance(shapely.points(p - nrm), tarmac)
    return line if to_left.mean() >= 0.5 else line[::-1]


def _base(line: np.ndarray, ctx: Context) -> np.ndarray:
    """The ground along a line; beyond its edge, the nearest there is."""
    z = np.asarray(ctx.ground(line[:, 0], line[:, 1]), float)
    ok = np.isfinite(z)
    if not ok.any():
        raise ValueError("a barrier with no ground under it")
    return np.interp(np.arange(len(z)), np.flatnonzero(ok), z[ok])


def _drawn(r: dict, line: np.ndarray, ctx: Context) -> dict[str, list[decks.Piece]]:
    """One stretch of a barrier's pieces by material. The track is on the line's left."""
    face, out = depth(r) / 2, {}
    if r["kind"] == "tyre":
        deep = _tyres_deep(r["rows"])
        out[TYRE] = _stacks(line, face, r["rows"], ctx)
        if r["backing"]:
            _add(out, _solid(r["backing"], decks.offset(line, face - deep), ctx))
            face -= deep  # a debris fence stands on the backing
    elif r["kind"] == "fence":
        _add(out, _mesh_fence(line, 0.0, FENCE_H, 0.0, ctx))
    else:
        _add(out, _solid(r["kind"], decks.offset(line, face), ctx))
    if r["fence_m"]:
        under = (r["backing"] or "tyre") if r["kind"] == "tyre" else r["kind"]
        _add(out, _mesh_fence(decks.offset(line, face - RAIL_D / 2), height(under), r["fence_m"], DEBRIS_TOP, ctx))
    return out


def _add(to: dict, more: dict) -> None:
    for k, v in more.items():
        to.setdefault(k, []).extend(v)


def _solid(kind: str, face: np.ndarray, ctx: Context) -> dict[str, list[decks.Piece]]:
    """Guard rail or a concrete wall whose track-side face runs along `face`."""
    line = decks.stations(face, SAMPLE_M)
    base = _base(line, ctx)
    if kind == "concrete":
        return {CONCRETE: [decks.sweep(line, base, ((0.0, -SINK_M), (-CONCRETE_D, -SINK_M), (-CONCRETE_D, CONCRETE_H),
                                                    (0.0, CONCRETE_H)))]}
    out = []
    d, h = BEAM_D, BEAM_H
    for k in range(3):
        z = BEAM_GAP + k * (BEAM_H + BEAM_GAP)
        out.append(decks.sweep(line, base, ((-d, z), (0.0, z + 0.27 * h), (-0.3 * d, z + 0.5 * h),
                                            (0.0, z + 0.73 * h), (-d, z + h)), caps=False))
    posts = _along(decks.offset(face, -(BEAM_D + POST_W / 2)), POST_M)
    out.append(_uprights(posts, _base(posts, ctx), -SINK_M, RAIL_H - 0.05, POST_W, 4))
    return {RAIL: out}


def _mesh_fence(line: np.ndarray, lo: float, hi: float, lean: float, ctx: Context) -> dict[str, list[decks.Piece]]:
    """Wire mesh from `lo` to `hi` above the ground, its last `lean` metres leaning over the track side."""
    line = decks.stations(line, FENCE_POST_M)
    base = _base(line, ctx)
    along = np.r_[0.0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    rows = [(0.0, lo), (0.0, hi - lean)] + ([(lean, hi)] if lean else [])
    _, left = decks.frames(line)
    panels = []
    for (a, za), (b, zb) in zip(rows, rows[1:]):
        n = len(line)
        pos = np.vstack([np.column_stack([line + left * a, base + za]), np.column_stack([line + left * b, base + zb])])
        uv = np.column_stack([np.r_[along, along], np.r_[np.full(n, -za), np.full(n, -zb)]]) / MESH_TILE_M
        i = np.arange(n - 1)
        quads = np.vstack([np.column_stack([i, i + 1, n + i + 1]), np.column_stack([i, n + i + 1, n + i])])
        nrm = np.column_stack([left, np.zeros(n)])
        nrm = np.vstack([nrm, nrm]) / np.maximum(np.linalg.norm(np.vstack([nrm, nrm]), axis=1, keepdims=True), 1e-9)
        for s, tri in ((-1.0, quads), (1.0, quads[:, ::-1])):  # seen from both sides
            panels.append(decks.Piece(pos, nrm * s, uv, tri))
    posts = _along(line, FENCE_POST_M)
    return {MESH: panels, RAIL: [_uprights(posts, _base(posts, ctx), lo - SINK_M, hi - lean, FENCE_POST_W, 4)]}


def _along(line: np.ndarray, every_m: float) -> np.ndarray:
    """Points evenly along a line, about `every_m` apart, its ends included."""
    g = shapely.LineString(line)
    n = max(int(round(g.length / every_m)), 1)
    return shapely.get_coordinates(shapely.line_interpolate_point(g, np.linspace(0, g.length, n + 1)))


def _uprights(xy: np.ndarray, base: np.ndarray, lo: float, hi: float, width: float, sides: int) -> decks.Piece:
    pos, nrm, uv, tri = power._prisms(np.column_stack([xy, base + lo]), np.column_stack([xy, base + hi]),
                                      np.full(len(xy), width / np.sqrt(2)), sides)
    return decks.Piece(pos, nrm, uv, tri)


def _stacks(line: np.ndarray, face: float, rows: int, ctx: Context) -> list[decks.Piece]:
    """Tyre stacks, `rows` deep from the `face` (metres left of the line) back. Only the outer rows and the ends show
    their sides."""
    full, tops = [], []
    for row in range(rows):
        mid = shapely.LineString(decks.offset(line, face - TYRE_D / 2 - row * TYRE_D * np.sqrt(3) / 2))
        n = max(int(mid.length / TYRE_D), 1)
        at = (np.arange(n) + (0.5 if row % 2 == 0 else 1.0)) * TYRE_D
        xy = shapely.get_coordinates(shapely.line_interpolate_point(mid, at[at <= mid.length]))
        outer = np.zeros(len(xy), bool)
        outer[[0, -1]] = True
        if row in (0, rows - 1):
            outer[:] = True
        full.append(xy[outer])
        tops.append(xy)
    return [_drums(np.vstack(full), ctx), _lids(np.vstack(tops), ctx)]


def _drums(xy: np.ndarray, ctx: Context) -> decks.Piece:
    """The sides of the stacks at `xy`: round, with the tyres' tread and the gaps between them in the texture."""
    z = _base(xy, ctx)
    ang = np.linspace(0, 2 * np.pi, TYRE_SIDES + 1)
    ring = np.column_stack([np.cos(ang), np.sin(ang)])
    k, m = len(xy), TYRE_SIDES + 1
    plan_xy = (xy[:, None] + ring[None] * TYRE_D / 2).reshape(-1, 2)
    pos = np.vstack([np.column_stack([plan_xy, np.repeat(z, m)]),
                     np.column_stack([plan_xy, np.repeat(z + TYRE_H, m)])])
    nrm = np.tile(np.column_stack([ring, np.zeros(m)]), (2 * k, 1))
    u = np.tile(np.linspace(0, 1, m) * 0.5, 2 * k)
    v = np.r_[np.ones(k * m), np.zeros(k * m)]
    i = (np.arange(k)[:, None] * m + np.arange(TYRE_SIDES)).ravel()
    tri = np.vstack([np.column_stack([i, i + 1, i + 1 + k * m]), np.column_stack([i, i + 1 + k * m, i + k * m])])
    return decks.Piece(pos, nrm, np.column_stack([u, v]), tri)


def _lids(xy: np.ndarray, ctx: Context) -> decks.Piece:
    """The tops of the stacks at `xy`: the uppermost tyre seen from above."""
    z = _base(xy, ctx) + TYRE_H
    ang = np.arange(TYRE_SIDES) * 2 * np.pi / TYRE_SIDES
    ring = np.column_stack([np.cos(ang), np.sin(ang)])
    k, m = len(xy), TYRE_SIDES
    pos = np.column_stack([(xy[:, None] + ring[None] * TYRE_D / 2).reshape(-1, 2), np.repeat(z, m)])
    uv = np.tile(np.column_stack([0.75 + 0.25 * ring[:, 0], 0.5 + 0.5 * ring[:, 1]]), (k, 1))
    fan = np.column_stack([np.zeros(m - 2, int), np.arange(1, m - 1), np.arange(2, m)])
    tri = (fan[None] + (np.arange(k) * m)[:, None, None]).reshape(-1, 3)
    return decks.Piece(pos, np.tile([0.0, 0.0, 1.0], (k * m, 1)), uv, tri)


def _collider(name: str, r: dict, line: np.ndarray, ctx: Context) -> Mesh:
    """An unseen wall all round a barrier, from below the ground to the top of what's drawn."""
    line = decks.stations(line, SAMPLE_M)
    face = depth(r) / 2
    front, back = decks.offset(line, face), decks.offset(line, -face)
    ring = np.vstack([front, back[::-1], front[:1]])
    # On a slope each row of stacks stands on its own ground: from under the lowest to the top of the highest.
    z = np.array([_base(side, ctx) for side in (front, line, back)])
    lo, hi = z.min(axis=0) - COLLIDER_SINK_M, z.max(axis=0) + max(r["height_m"], r["fence_m"])
    lo, hi = (np.r_[h, h[::-1], h[:1]] for h in (lo, hi))
    pos, uv, tri = _strip(ring, lo, hi, ctx.frame, 4.0)
    t, _ = decks.frames(line)  # not the ring's own, which turns back on itself inside a tight bend
    out = np.vstack([np.column_stack([-t[:, 1], t[:, 0]]), np.column_stack([t[:, 1], -t[:, 0]])[::-1]])
    out = np.vstack([out, out[:1]])
    nrm = np.repeat(np.column_stack([out[:, 0], np.zeros(len(out)), -out[:, 1]]), 2, axis=0)
    return Mesh(name, RAIL, pos.astype(np.float32), nrm.astype(np.float32), uv.astype(np.float32), tri,
                renderable=False)


# --- Textures: our own drawings ---------------------------------------------------------------------------------------

def tyre_texture(size: int = 256) -> Image.Image:
    """Left half: a stack's side, five worn black tyres with their tread and the dark gaps between. Right half: a tyre
    from above, its sidewall round the dark hole."""
    rng = np.random.default_rng(71)
    img = np.zeros((size, 2 * size, 3))
    v = (np.arange(size) + 0.5) / size * TYRES_HIGH % 1.0
    # Bright across the tread, falling away into the gap between two tyres.
    shade = np.clip(np.sin(np.pi * v) * 1.8, 0.0, 1.0)[:, None]
    blocks = 0.86 + 0.14 * (np.sin(np.arange(size) / size * 2 * np.pi * 48)[None, :] > 0)
    blocks = np.where((np.abs(v - 0.5) < 0.3)[:, None], blocks, 0.95)
    img[:, :size] = (14 + 58 * shade * blocks)[..., None]  # old rubber weathers to grey
    y, x = (np.mgrid[:size, :size] + 0.5) / size * 2 - 1
    r = np.hypot(x, y)
    ring = np.where(r < 0.56, 9.0, 44 + 22 * np.sin(np.clip((r - 0.56) / 0.44, 0, 1) * np.pi))
    img[:, size:] = ring[..., None]
    grey = rng.normal(0.0, 3.0, (size, 2 * size, 1))
    dust = textures.tileable_noise((size, 2 * size), 1.4, 72)[..., None] * np.array([16.0, 13.0, 9.0])
    return Image.fromarray(np.clip(img + grey + dust, 0, 255).astype(np.uint8), "RGB")


def in_the_run_off(xy: np.ndarray, tarmac: shapely.Geometry, barriers: shapely.Geometry) -> np.ndarray:
    """Which trees at `xy` stand where a car would meet them before any barrier: between the tarmac and the barrier
    behind them, or close to the tarmac with none about. A circuit keeps its run-off clear, but the maps the trees come
    from are of crowns seen from above, a few metres out, and their edges don't know a rail."""
    out = np.zeros(len(xy), dtype=bool)
    at = shapely.points(xy)
    shapely.prepare(tarmac)
    near = np.flatnonzero(shapely.dwithin(tarmac, at, RUN_OFF_M))
    if not len(near):
        return out
    way = shapely.shortest_line(at[near], tarmac)
    ends = shapely.get_coordinates(way).reshape(-1, 2, 2)
    off = np.hypot(*(ends[:, 0] - ends[:, 1]).T)
    outward = (ends[:, 0] - ends[:, 1]) / np.maximum(off, 1e-6)[:, None]
    shapely.prepare(barriers)
    guarded = shapely.intersects(barriers, way)
    behind = shapely.linestrings(np.stack([ends[:, 0], ends[:, 0] + BACKED_M * outward], axis=1))
    backed = shapely.dwithin(barriers, behind, BACK_SLACK_M)
    out[near] = ~guarded & (backed | (off < UNGUARDED_M))
    return out


def white_texture(size: int = 256) -> Image.Image:
    """White paint on steel, a little grubby."""
    v = 0.7 * textures.tileable_noise(size, 1.4, 74) + 0.3 * textures.tileable_noise(size, 0.4, 75)
    return Image.fromarray(np.clip(np.array([226.0, 226.0, 222.0]) * (0.86 + 0.18 * v[..., None]), 0, 255)
                           .astype(np.uint8), "RGB")


def mesh_texture(size: int = 256) -> Image.Image:
    """Square wire mesh, clear between the wires."""
    img = Image.new("RGBA", (size, size), (150, 154, 156, 0))
    draw = ImageDraw.Draw(img)
    for k in range(16):  # a wire every 50 mm
        at = k * size // 16
        draw.line([(at, 0), (at, size)], fill=(150, 154, 156, 255), width=2)
        draw.line([(0, at), (size, at)], fill=(150, 154, 156, 255), width=2)
    return img
