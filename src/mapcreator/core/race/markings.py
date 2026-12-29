"""A race track's paint and brake boards: the start line, the grid's boxes, the broken lines at the pits' entry and exit,
and the pit lane's own lines.

The road's own texture has the white line down each edge; what's here is drawn over the road, with no surface of its
own. What a venue's facts give is painted as they say. The names read, all optional (`Venue.facts`):

- `start_line`: `xy` is its two ends, the driver's left first, so it also says which way the track is raced; `width_m`.
- `car_grid`: `rows` of two boxes side by side, `row_pitch_m` apart, `column_gap_m` between the two columns' middles, the
  first box's front `front_behind_line_m` behind the start line.
- `motorcycle_grid`: brackets by row, `behind_line_m` (each row's first) and `offsets_m` (+ = left, one list for each row
  in turn, used round again), each bracket `step_back_m` behind the one to its left.
- `edge_gaps`: where the road's edge line stops, a list of `xy` [from, to] in either order. Broken line is painted there
  instead: `dash_m` on, `gap_m` off.
- `pit_lines`: the lines painted along the pit lane, a list of `xy` and `width_m`.
- `brake_boards`: a list of `xy` [e, n] and `text`.

The speed limit's two lines across the pit lane are where `core.race.pit_lane` puts them, as the game's own pit surface
starts and stops there. With no `pit_lines`, its line between the fast lane and the working lane is painted too.

A link that only some layouts drive has a line down each edge, to where it meets the loop's own or another link's. They're
each layout's own, so that no other link's line crosses the road it drives.

**Where a venue's facts don't say** (records marked `estimated`), a plain start line and the grid measured at Baskerville
Raceway: 8 m of road a car, where the FIA asks for at least 6 (Appendix O 2025, 7.7). A venue with no `motorcycle_grid`
gets none. Its brake boards are 150, 100 and 50 m before each corner that comes after a long, fast piece of road
(`_boards_by_rule`); no published standard we found sets which corners have them, or their size.

**A hillclimb** (a race track with two ends) has a start line and a finish line, and no grid: its cars go one at a time.
No boards stand by rule before its corners, and none of what's below about which way it's raced applies.

**Direction.** The boxes and boards are for the way the track is really raced: from `start_line`, else from the way's
`oneway`, else the route's own. The layout driven the other way has the start line and the broken lines alone.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

import numpy as np
import shapely
from PIL import Image, ImageDraw

from mapcreator.core import lettering, start_line
from mapcreator.core.layout import RaceGrid
from mapcreator.core.race import Built, Context, Venue, layouts
from mapcreator.core.scene import Material, Mesh
from mapcreator.core.textures import EDGE_INSET_M, RACE_LINE_W_M

log = logging.getLogger(__name__)

LIFT_M = start_line.PAINT_LIFT_M
STEP_M = 1.0  # paint is cut at least this often, to lie on a road that bends under it

LINE_W_M = 0.3  # the start line's; measured at Baskerville, as are the sizes below
# A car's box: a line across its front, a short return back from each end and a tick back from its middle.
BOX_W_M = 2.7
BOX_RETURN_M = 0.4
BOX_TICK_M = 0.25
BOX_LINE_M = 0.15
BIKE_W_M = 1.0
BIKE_RETURN_M = 0.5
BIKE_LINE_M = 0.15
DASH_M, GAP_M = 2.0, 1.0
PIT_LINE_W_M = 0.1  # as FIM's Standards for Circuits have it
CLEAR_M = 0.1  # paint keeps this far inside the road's edge

# A corner has brake boards by rule when it's tighter than this, with at least this much road since the last one.
BOARD_RADIUS_M = 80.0
BOARD_ROAD_M = 250.0
BOARD_AT_M = (150, 100, 50)
BOARD_BEYOND_EDGE_M = 2.0  # from the road's edge to the board's middle, as at Baskerville
BOARD_W_M, BOARD_H_M, BOARD_BOTTOM_M = 0.6, 0.6, 0.5  # estimates
POST_M, POST_SINK_M = 0.06, 0.3
PLATE_M = 0.02

PAINT = "racepaint"
BOARD = "brakeboard"
PAINT_MESH = "RACEPAINT"
BOARD_MESH = "BRAKEBOARD"
BOARD_PROPERTIES = {"ksAmbient": 0.35, "ksDiffuse": 0.4, "ksSpecular": 0.0, "ksSpecularEXP": 1.0}
CELL_PX = 256


# -- planning ----------------------------------------------------------------------------------------------------------

def plan(venue: Venue, ctx: Context) -> list[dict]:
    raced = racing_direction(venue, ctx)
    line = venue.facts.get("start_line")
    out = [{"kind": "start_line", "width_m": (line or {}).get("width_m", LINE_W_M), "raced": raced} | _said(line)]
    if not ctx.closed:
        end = venue.facts.get("finish_line")
        out += [{"kind": "finish_line", "width_m": (end or {}).get("width_m", LINE_W_M)} | _said(end)]
        out += _dashes(venue.facts.get("edge_gaps") or [], ctx)
        return out + _boards_given(venue.facts.get("brake_boards") or [], ctx)
    out += _car_boxes(venue.facts.get("car_grid"))
    out += _bike_brackets(venue.facts.get("motorcycle_grid"))
    out += _dashes(venue.facts.get("edge_gaps") or [], ctx)
    out += _pit_lines(venue.facts.get("pit_lines"), ctx)
    out += _link_edges(venue, ctx)
    boards = venue.facts.get("brake_boards")
    out += _boards_by_rule(ctx, raced) if boards is None else _boards_given(boards, ctx)
    return out


def racing_direction(venue: Venue, ctx: Context) -> int:
    """1 where the track is raced the way the route runs, -1 where it's raced the other way."""
    line = venue.facts.get("start_line")
    if line:
        (le, ln), (re, rn) = line["xy"][0], line["xy"][-1]
        d, _ = ctx.station((le + re) / 2, (ln + rn) / 2)
        h = ctx.at(d)["heading"]
        return 1 if -(rn - ln) * np.cos(h) + (re - le) * np.sin(h) >= 0 else -1
    turns = 0.0
    for way in venue.role("circuit"):
        oneway = (way.get("tags") or {}).get("oneway")
        if oneway not in ("yes", "1", "true", "-1"):
            continue
        xy = np.asarray(way["xy"], dtype=float)
        for a, b in zip(xy[:-1], xy[1:]):
            h = ctx.at(ctx.station(*((a + b) / 2))[0])["heading"]
            turns += float((b - a) @ (np.cos(h), np.sin(h))) * (-1 if oneway == "-1" else 1)
    return -1 if turns < 0 else 1


def _said(fact: dict | None) -> dict:
    """A record's word on where it comes from."""
    if fact is None:
        return {"estimated": True}
    return {"estimated": bool(fact.get("estimated"))} | ({"source": fact["source"]} if fact.get("source") else {})


def _car_boxes(fact: dict | None) -> list[dict]:
    g = RaceGrid.from_fact(fact)
    return [{"kind": "car_box", "row": row + 1, "behind_line_m": g.front_m + row * g.row_m,
             "offset_m": side * g.column_m / 2} | _said(fact)
            for row in range(g.rows) for side in (1, -1)]


def _bike_brackets(fact: dict | None) -> list[dict]:
    if not fact:
        return []
    out = []
    for row, behind in enumerate(fact["behind_line_m"]):
        for k, offset in enumerate(fact["offsets_m"][row % len(fact["offsets_m"])]):
            out.append({"kind": "motorcycle_box", "row": row + 1,
                        "behind_line_m": behind + k * fact.get("step_back_m", 0.0), "offset_m": offset} | _said(fact))
    return out


def _dashes(gaps: list[dict], ctx: Context) -> list[dict]:
    out = []
    for gap in gaps:
        (a, side_a), (b, side_b) = (ctx.station(*p) for p in (gap["xy"][0], gap["xy"][-1]))
        side = "L" if side_a + side_b > 0 else "R"
        lap = ctx.length
        a, b = sorted((a, b))
        if b - a > lap / 2:  # it runs over the lap's join
            a, b = b, a + lap
        dash, space = gap.get("dash_m", DASH_M), gap.get("gap_m", GAP_M)
        # A gap at either end too, evened out so that the last dash is whole.
        n = max(int(round((b - a - space) / (dash + space))), 1)
        space = max((b - a - n * dash) / (n + 1), 0.0)
        out += [{"kind": "dash", "side": side, "from_m": a + space + k * (dash + space),
                 "to_m": min(a + space + k * (dash + space) + dash, b)} | _said(gap) for k in range(n)]
    return out


def _pit_lines(given: list[dict] | None, ctx: Context) -> list[dict]:
    """The pit lane's lines: those `pit_lane` planned, the ones along it only where the venue's own aren't known. None
    for a track whose pit lane isn't built."""
    planned = [r for r in ctx.records.get("pit_lane", []) if r.get("item") == "line"]
    if not planned:
        return []
    out = [{"kind": "pit_line", "line": r["kind"], "xy": r["xy"], "width_m": r["width_m"], "estimated": True}
           for r in planned if given is None or r["kind"] != "fast_lane"]
    return out + [{"kind": "pit_line", "line": "painted", "xy": r["xy"], "width_m": r.get("width_m", PIT_LINE_W_M)}
                  | _said(r) for r in given or []]


def _link_edges(venue: Venue, ctx: Context) -> list[dict]:
    """The edge lines of the roads only some layouts drive (`core.race.layouts`), whose own texture has none: for each
    layout its own link's whole, and the others' where they're clear of it."""
    found = layouts.walks(venue, ctx)
    links = [w for w in found if w.swap is not None]
    out = []
    for walk in found if links else []:
        first = [walk] if walk.swap is not None else []
        order = first + [w for w in links if w.key != walk.key]
        out += [{"kind": "edge_line", "layout": walk.key, "link": w.key, "xy": np.round(xy, 3).tolist(),
                 "width_m": RACE_LINE_W_M, "estimated": True}
                for k, w in enumerate(order) for xy in layouts.edges(w, order[:k], ctx)]
    return out


def _boards_given(boards: list[dict], ctx: Context) -> list[dict]:
    out = []
    for board in boards:
        d, offset = ctx.station(*np.ravel(board["xy"])[:2])
        out.append({"kind": "brake_board", "text": str(board["text"]), "at_m": d, "offset_m": offset} | _said(board))
    return out


def _boards_by_rule(ctx: Context, raced: int) -> list[dict]:
    """Boards on the outside of the road before every corner tighter than BOARD_RADIUS_M that follows BOARD_ROAD_M of
    road with no corner on it."""
    found = sorted(ctx.corners, key=lambda c: c.apex_m)
    lap = ctx.length
    out = []
    for k, c in enumerate(found):
        before = found[k - raced] if raced == 1 else found[(k + 1) % len(found)]
        enter = c.from_m if raced == 1 else c.to_m
        left = before.to_m if raced == 1 else before.from_m
        road = lap if len(found) == 1 else (raced * (enter - left)) % lap
        if c.radius_m > BOARD_RADIUS_M or road < BOARD_ROAD_M:
            continue
        for far in BOARD_AT_M:
            d = (enter - raced * far) % lap
            p = ctx.at(d)
            offset = (-(p["half_right"] + BOARD_BEYOND_EDGE_M) if c.inside == "L"
                      else p["half_left"] + BOARD_BEYOND_EDGE_M)
            out.append({"kind": "brake_board", "text": str(far), "at_m": d, "offset_m": offset, "corner": c.number,
                        "estimated": True})
    return out


# -- building ----------------------------------------------------------------------------------------------------------

def build(records: list[dict], ctx: Context) -> Built:
    """The paint every layout shares: the broken lines and the pit lane's. The boards' ground is taken here too, so
    what's built later keeps off it."""
    paint = _Paint(ctx)
    for r in records:
        if r["kind"] == "pit_line":
            paint.line(r["xy"], r["width_m"])
        if r["kind"] != "dash":
            continue
        cuts = _cuts(r["from_m"], r["to_m"])
        paint.strip(cuts, [_edge_line(ctx, d, r["side"]) for d in cuts])
    meshes = paint.mesh(f"{PAINT_MESH}_PITS")
    spots = [shapely.Point(*ctx.beside(r["at_m"], r["offset_m"])).buffer(BOARD_W_M) for r in _boards(records, ctx)]
    return Built(meshes, _paint_materials() if meshes else {}, _paint_textures() if meshes else {}, records,
                 shapely.unary_union(spots) if spots else None)


def layout(ctx: Context, lay) -> Built:
    """One layout's own: the start line at its timing gate, the edge lines of its link and the others and, driven the way the track is raced, the grid's boxes and
    the brake boards."""
    records = ctx.records.get("markings", [])
    paint = _Paint(ctx)
    line = next((r for r in records if r["kind"] == "start_line"), None)
    if line is None:
        return Built()
    end = next((r for r in records if r["kind"] == "finish_line"), None)
    for at, r in ((ctx.start_m, line), (ctx.finish_m, end)):
        if r is None or at is None:
            continue
        p, half = ctx.at(at), r["width_m"] / 2
        paint.strip([at - half, at + half], [(p["half_left"] - CLEAR_M, 0.0, -p["half_right"] + CLEAR_M)] * 2)
    meshes = paint.mesh(f"{PAINT_MESH}_LINE")
    edges = [r for r in records if r["kind"] == "edge_line" and r["layout"] == lay.key.removesuffix(layouts.REVERSE)]
    paint = _Paint(ctx)
    for r in edges:
        paint.line(r["xy"], r["width_m"])
    meshes += paint.mesh(f"{PAINT_MESH}_LINKS")
    raced = line["raced"]
    if raced != (-1 if lay.reverse else 1):
        return Built(meshes, _paint_materials(), _paint_textures(), [line, *([end] if end else []), *edges])

    boxes = [r for r in records if r["kind"] in ("car_box", "motorcycle_box")]
    paint, drawn = _Paint(ctx), []
    for r in boxes:
        car = r["kind"] == "car_box"
        size = (BOX_W_M, BOX_RETURN_M, BOX_LINE_M, BOX_TICK_M) if car else (BIKE_W_M, BIKE_RETURN_M, BIKE_LINE_M, 0.0)
        front = ctx.start_m - raced * r["behind_line_m"]
        if _box(paint, ctx, front, raced * r["offset_m"], raced, *size):
            drawn.append(r)
    if len(drawn) < len(boxes):
        log.info("%d of %d grid boxes left out: the road is too narrow for them", len(boxes) - len(drawn), len(boxes))
    _check_grid([r for r in drawn if r["kind"] == "car_box"], ctx, lay)
    meshes += paint.mesh(f"{PAINT_MESH}_GRID")

    boards = _boards(records, ctx)
    materials, textures, words = _paint_materials(), _paint_textures(), {}
    if boards:
        texts = sorted({r["text"] for r in boards})
        meshes.append(_board_mesh(boards, texts, ctx, raced))
        materials[BOARD] = Material(BOARD, BOARD, properties=dict(BOARD_PROPERTIES))
        textures[BOARD] = board_atlas(texts)
        share = CELL_PX / textures[BOARD].width
        words[BOARD] = [(k * share, 0.0, (k + 1) * share, 1.0) for k in range(len(texts))]
    return Built(meshes, materials, textures, [line, *([end] if end else []), *edges, *drawn, *boards],
                 words=words)


def _height(ctx: Context, e: float, n: float) -> float:
    """The built ground at a point, or the height of the road beside it where there's none."""
    h = float(np.ravel(ctx.ground(np.array([e]), np.array([n])))[0])
    return h if np.isfinite(h) else ctx.at(ctx.station(e, n)[0])["z"]


def _cuts(a: float, b: float) -> np.ndarray:
    return np.linspace(a, b, max(int(np.ceil((b - a) / STEP_M)), 1) + 1)


def _edge_line(ctx: Context, d: float, side: str) -> tuple[float, float]:
    """The two sides of the road's edge line at `d`, left first."""
    p = ctx.at(d)
    middle = p["half_left"] - EDGE_INSET_M if side == "L" else -p["half_right"] + EDGE_INSET_M
    return middle + RACE_LINE_W_M / 2, middle - RACE_LINE_W_M / 2


def _box(paint: _Paint, ctx: Context, front: float, middle: float, raced: int, width: float, back: float, line: float,
         tick: float) -> bool:
    """A box's front line, `front` metres along the route, with its returns and tick behind it. False, and nothing
    drawn, where the road is too narrow."""
    p = ctx.at(front)
    if middle + width / 2 > p["half_left"] - CLEAR_M or middle - width / 2 < -p["half_right"] + CLEAR_M:
        return False
    rear = front - raced * line

    def piece(a: float, b: float, left: float, right: float) -> None:
        paint.strip(sorted((a, b)), [(left, right)] * 2)

    piece(front, rear, middle + width / 2, middle - width / 2)
    piece(rear, front - raced * back, middle + width / 2, middle + width / 2 - line)
    piece(rear, front - raced * back, middle - width / 2 + line, middle - width / 2)
    if tick:
        piece(rear, rear - raced * tick, middle + line / 2, middle - line / 2)
    return True


def _check_grid(boxes: list[dict], ctx: Context, lay) -> None:
    """Say so where a car wouldn't start in a painted box."""
    if not ctx.grid or not boxes:
        return
    lap = ctx.length
    line = lap - ctx.start_m if lay.reverse else ctx.start_m
    at = np.array([(b["behind_line_m"], b["offset_m"]) for b in boxes])
    for k, (d, offset) in enumerate(ctx.grid):
        behind = (line - d) % lap
        into = behind - at[:, 0]
        if not ((into > 1.0) & (into < 6.0) & (np.abs(at[:, 1] - offset) < 0.5)).any():
            log.warning("grid spot %d, %.1f m behind the line and %.1f m left, isn't in a painted box", k, behind,
                        offset)


def _boards(records: list[dict], ctx: Context) -> list[dict]:
    """The boards with ground of their own: not on the road, the pit lane or anything else sealed."""
    out = []
    for r in records:
        if r["kind"] != "brake_board":
            continue
        spot = shapely.Point(*ctx.beside(r["at_m"], r["offset_m"])).buffer(BOARD_W_M / 2)
        if ctx.tarmac is not None and ctx.tarmac.intersects(spot):
            log.info("no %s m brake board at %.0f m: it would stand on the tarmac", r["text"], r["at_m"])
            continue
        out.append(r)
    return out


class _Paint:
    """Flat strips on the road, collected into one mesh."""

    def __init__(self, ctx: Context):
        self.ctx = ctx
        self.pos: list[np.ndarray] = []
        self.uv: list[tuple[float, float]] = []
        self.tri: list[tuple[int, int, int]] = []

    def strip(self, along: Iterable[float], offsets: list[tuple[float, ...]]) -> None:
        """A strip along the route: at each of `along`, points at its `offsets` (left first)."""
        self._rows([[(*self.ctx.beside(d, off), off, d) for off in row] for d, row in zip(along, offsets)])

    def line(self, xy, width: float) -> None:
        """A line `width` wide along `xy`, anywhere on the ground."""
        line = shapely.LineString(xy)
        if not line.length:
            return
        at = _cuts(0.0, line.length)
        p = shapely.get_coordinates(shapely.line_interpolate_point(line, at))
        way = np.gradient(p, axis=0)
        left = np.column_stack([-way[:, 1], way[:, 0]]) / np.hypot(*way.T)[:, None]
        self._rows([[(*(q + v * off), off, d) for off in (width / 2, -width / 2)] for q, v, d in zip(p, left, at)])

    def _rows(self, rows: list[list[tuple[float, float, float, float]]]) -> None:
        """Points as (east, north, across, along), row by row."""
        first, across = len(self.pos), len(rows[0])
        for row in rows:
            for e, n, off, d in row:
                self.pos.append(self.ctx.frame.to_ac(e, n, _height(self.ctx, e, n) + LIFT_M))
                self.uv.append((off, d))
        for r in range(len(rows) - 1):
            for c in range(across - 1):
                a = first + r * across + c
                self.tri += [(a, a + 1, a + across + 1), (a, a + across + 1, a + across)]

    def mesh(self, name: str) -> list[Mesh]:
        if not self.tri:
            return []
        pos = np.array(self.pos)
        up = np.tile([0.0, 1.0, 0.0], (len(pos), 1))
        tri = _facing(pos, np.array(self.tri, dtype=np.int64), up)
        return [Mesh(name, PAINT, pos.astype(np.float32), up.astype(np.float32), np.array(self.uv, np.float32), tri,
                     cast_shadows=False)]


def _facing(pos: np.ndarray, tri: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """`tri` wound so each triangle faces the way its first vertex's normal does."""
    p0, p1, p2 = (pos[tri[:, k]] for k in range(3))
    away = np.einsum("ij,ij->i", np.cross(p1 - p0, p2 - p0), normals[tri[:, 0]]) < 0
    tri = tri.copy()
    tri[away] = tri[away][:, ::-1]
    return tri


def _paint_materials() -> dict[str, Material]:
    return {PAINT: Material(PAINT, PAINT, properties=dict(start_line.PROPERTIES))}


def _paint_textures() -> dict[str, Image.Image]:
    return {PAINT: Image.new("RGB", (16, 16), start_line.WHITE)}


def board_atlas(texts: list[str]) -> Image.Image:
    """A row of square cells: a black number on white for each text, then plain grey for the backs and posts. Its width
    is a power of two."""
    cells = 1
    while cells < len(texts) + 1:
        cells *= 2
    im = Image.new("RGB", (cells * CELL_PX, CELL_PX), (120, 122, 124))
    draw = ImageDraw.Draw(im)
    for k, text in enumerate(texts):
        x = k * CELL_PX
        draw.rectangle((x, 0, x + CELL_PX - 1, CELL_PX - 1), fill=(232, 232, 228))
        f = lettering.fit(draw, text, CELL_PX * 0.84, CELL_PX * 0.6)
        x0, y0, x1, y1 = draw.textbbox((0, 0), text, font=f)
        draw.text((x + (CELL_PX - x0 - x1) / 2, (CELL_PX - y0 - y1) / 2), text, font=f, fill=(24, 24, 26))
    return im


def _board_mesh(boards: list[dict], texts: list[str], ctx: Context, raced: int) -> Mesh:
    """Every board on its post, its face to the cars coming at it."""
    width = board_atlas(texts).size[0] // CELL_PX
    grey = ((width - 0.5) / width, 0.5)
    pos, nrm, uv, tri = [], [], [], []

    def quad(corners, normal, uvs) -> None:
        a = len(pos)
        pos.extend(corners)
        nrm.extend([normal] * 4)
        uv.extend(uvs)
        tri.extend([(a, a + 1, a + 2), (a, a + 2, a + 3)])

    for r in boards:
        e, n = ctx.beside(r["at_m"], r["offset_m"])
        foot = ctx.frame.to_ac(e, n, _height(ctx, e, n))
        h = ctx.at(r["at_m"])["heading"] + (0.0 if raced == 1 else np.pi)
        ahead = np.array([np.cos(h), 0.0, -np.sin(h)])  # the way the cars go, in AC's axes
        right = np.array([np.sin(h), 0.0, np.cos(h)])  # and their right
        up = np.array([0.0, 1.0, 0.0])

        def box(half: float, low: float, high: float, near: float, far: float, face=None) -> None:
            """Upright, `half` either side of the post's middle, from `near` to `far` along the road."""
            def at(x, y, z):
                return foot + right * x + up * y + ahead * z

            plain = [grey] * 4
            quad([at(-half, low, near), at(half, low, near), at(half, high, near), at(-half, high, near)], -ahead,
                 face or plain)
            quad([at(-half, low, far), at(half, low, far), at(half, high, far), at(-half, high, far)], ahead, plain)
            for x in (-half, half):
                quad([at(x, low, near), at(x, low, far), at(x, high, far), at(x, high, near)], right * np.sign(x),
                     plain)
            quad([at(-half, high, near), at(half, high, near), at(half, high, far), at(-half, high, far)], up, plain)

        k = texts.index(r["text"])
        u0, u1 = (k + 0.01) / width, (k + 0.99) / width
        # The image's top is v = 0, as the stage boards'.
        box(BOARD_W_M / 2, BOARD_BOTTOM_M, BOARD_BOTTOM_M + BOARD_H_M, -PLATE_M, 0.0,
            [(u0, 0.99), (u1, 0.99), (u1, 0.01), (u0, 0.01)])
        box(POST_M / 2, -POST_SINK_M, BOARD_BOTTOM_M + BOARD_H_M, 0.0, POST_M)
    p, m = np.array(pos), np.array(nrm)
    return Mesh(BOARD_MESH, BOARD, p.astype(np.float32), m.astype(np.float32), np.array(uv, np.float32),
                _facing(p, np.array(tri, dtype=np.int64), m))
