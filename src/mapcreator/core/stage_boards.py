"""Rally stage boards at the timing gates (the forestry tracks research's phase 3, "start and finish boards").

Each layout gets its own set, at distances along that layout from its own timing gates as they stand (after
`layout.gate_distances` has moved them out of side roads' mouths and the like), so the forward layout's KN5 carries
only the forward boards and the reverse layout's only the reverse ones (the track stage appends them to that layout's
meshes alone).

**Which boards, and where** (Motorsport Australia, 2025 Rally Standing Regulations - Special Stage Rally (7.02),
https://motorsport.org.au/wpblob0fe832abcb/wp-content/uploads/2023/12/7.02-2025-Rally-Standing-Regulations-Special-Stage-Rally-V1.pdf;
FIA Regional Rally Sporting Regulations, Art. 2, for the control zone's beige board):
- **Special Stage Start** at the start gate: red, with a flag (5.1(a)).
- **End of Control Zone** `CONTROL_END_AFTER_M` after it: beige, three black transverse stripes (5.1(a): "positioned
  approximately 25m later"; FIA Art. 2: the control zone ends at the beige sign with three transverse stripes).
- **Flying Finish warning** `WARNING_BEFORE_M` before the finish gate: a chequered flag on yellow (5.2(b): "positioned
  approximately 100m prior to the Special Stage Flying Finish (Actual) sign"). Left out on a stage so short that it
  would stand within `WARNING_MIN_AFTER_START_M` of the start gate (or before it).
- **Flying Finish** at the finish gate: a chequered flag on red (5.2(b), (c)).
- **STOP** in the run-off, `STOP_AFTER_M` past the finish or half the run-off if that's less (5.2(h): visible from
  the flying finish; 5.2(m): the Stop Control, where cars must stop). It stands no later than where the run-off ramp
  would stop the AI, 60 m before the end of its line (`layout.AI_RUNOFF_RAMP`), and the AI stops at it
  (`ai_line.runoff_hints`'s `stop_board`: the stop starts `layout.AI_STOP_BEFORE_BOARD_M` before the board).

The artwork is drawn here from those written descriptions; MA's Attachment B draws the signs, but we couldn't view
it, so every face is **to confirm against Attachment B**. Sizes and heights are estimates (below).

**Where they stand:** one board each side of the road, its near edge `BEYOND_EDGE_M` beyond the road's edge, as the
regulatory signs stand (`signs.SIGN_OFFSET_M`), or beyond whatever drivable ground runs on past it where a timing gate
reaches further out (`wider`: a kerbed town stretch). Their posts stand on the built ground (`stub_closures.TopSurface`).
They face the layout's oncoming traffic, square across the road. A board due in a side road's, driveway's or slip
ramp's mouth, a roundabout, beside a pram ramp, on a bridge (its kerb strip and parapets) or in a tunnel's box moves
along the road to the nearest clear place, by at most `SHIFT_MAX_M` (`clear_spot`), or is left out, and its record says
why. A board that would still stand on the road as built is dropped (`build`'s `on_road`), as a safety net.

**Collision:** none. The boards are passable, as the closures' signs are.

**Night:** the faces are retroreflective (`RETRO_MATERIAL`), the posts and backs plain (`MATERIAL`), with the closure
props' values by day and at night (`closures.KN5_PROPERTIES`, `closures.NIGHT_DIFFUSE`): big flat faces square to the
beam, which burnt out at the furniture's 2.0. The red faces (start, flying finish, STOP) are on a material of their own
(`RED_RETRO_MATERIAL`) that comes down at night as the plain one does: at the closure faces' 0.9 their red clipped
in the beam and read pale pink (Blackfish Road, in game on 15 Dec).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

from mapcreator.core import closures, lettering, signs
from mapcreator.core.layout import (AI_END_SHORT_M, AI_RUNOFF_RAMP, CARS_MAX, GATE_FROM_END_M, GRID_LONG_SHARE, GRID_ROW_M,
                                    RoadModel, finish_distance)
from mapcreator.core.scene import Z_SIGN, LocalFrame, Material, Mesh

FORMAT_VERSION = 1

# -- where ------------------------------------------------------------------------------------------------------------
KINDS = ("start", "control_end", "finish_warning", "finish", "stop")
LABELS = {"start": "Special Stage Start", "control_end": "End of Control Zone",
          "finish_warning": "Flying Finish warning", "finish": "Flying Finish", "stop": "STOP"}
CONTROL_END_AFTER_M = 25.0  # MA 7.02 5.1(a): "approximately 25m later"
WARNING_BEFORE_M = 100.0  # MA 7.02 5.2(b): "approximately 100m prior to" the flying finish
WARNING_MIN_AFTER_START_M = 50.0  # on a stage shorter than this, the warning would crowd the start: left out
STOP_AFTER_M = 150.0  # past the finish gate (our choice: visible from it, 5.2(h)), or STOP_RUNOFF_SHARE of the run-off
STOP_RUNOFF_SHARE = 0.5
# Where the AI stops for good, from the road's end: its line stops AI_END_SHORT_M short and its pace is 0 over the
# line's last 60 m. The STOP board stays before it where the run-off allows.
AI_STOPPED_FROM_END_M = AI_END_SHORT_M + AI_RUNOFF_RAMP[1][0]
SHIFT_MAX_M = 20.0  # a board moves at most this far along the road to stand clear
CLEAR_M = 0.5  # past the end of what it keeps out of, as a timing gate (`layout.GATE_CLEAR_M`)
END_CLEAR_M = 10.0  # none nearer the road's ends: the end walls
MIN_GAP_M = 10.0  # between consecutive boards along the road
# A wide sign this near before a board covers it, and one this near past it is covered, for a driver who could read it from
# 100 m away. In game on 28 Dec 2026 a STOP board hid a sign 9 m past it until the car was 20 m away.
WIDE_SIGN_BEFORE_M, WIDE_SIGN_PAST_M = 20.0, 45.0
# Kept clear by more than its own interval: a bridge's parapets and abutments and a tunnel's portal walls stand at the
# interval's ends.
PAD_M = {"bridge": 3.0, "tunnel": 3.0}

# -- what (estimates: MA's sign sizes weren't available to us) ----------------------------------------------------------
BOARD_W = 0.9
BOARD_H = 0.9
BOTTOM_M = 1.0  # the board's lower edge above the ground under its post
PLATE_M = 0.02
POST_W = 0.06  # a square post, as the regulatory signs' (`signs.POST_D`)
POST_SINK_M = 0.3
BEYOND_EDGE_M = signs.SIGN_OFFSET_M  # the board's near edge beyond the road's edge
VERGE_FALL = 0.06  # where there's no built ground under a post: the verge falls this much a metre (`signals.VERGE_FALL`)

MESH_PREFIX = "STAGEBOARD"  # STAGEBOARD_k; not CLOSURE_ (checked to stand on a stub) nor SIGN_ (the signs' posts)
MATERIAL = "stageboard"
RETRO_MATERIAL = "stageboard_retro"
RED_RETRO_MATERIAL = "stageboard_retro_red"  # the faces on a red ground (`RED_KINDS`): their own night value
FACE_MATERIALS = (RETRO_MATERIAL, RED_RETRO_MATERIAL)  # one quad a board, on one or the other
RED_KINDS = ("start", "finish", "stop")
TEXTURE = "stageboard"
KN5_PROPERTIES = closures.KN5_PROPERTIES
# The red faces at night as the plain material: CSP's night exposure lifts a face square to the beam until its red
# clips and its green and blue follow it up, so at 0.9 a red face read pale pink.
NIGHT_DIFFUSE = {MATERIAL: closures.NIGHT_DIFFUSE[closures.MATERIAL],
                 RETRO_MATERIAL: closures.NIGHT_DIFFUSE[closures.RETRO_MATERIAL],
                 RED_RETRO_MATERIAL: closures.NIGHT_DIFFUSE[closures.MATERIAL]}


# =====================================================================================================================
# Where
# =====================================================================================================================

@dataclass
class Spot:
    kind: str
    planned_m: float  # its place from the gates, metres from the layout's start
    d_m: float | None  # where it stands, or None where it's left out
    left_out: str | None = None
    sides: list[str] = field(default_factory=list)  # "L", "R": the boards built (`build`)
    dropped: dict[str, str] = field(default_factory=dict)  # side -> why it wasn't built

    @property
    def shift_m(self) -> float:
        return 0.0 if self.d_m is None else self.d_m - self.planned_m

    def record(self) -> dict:
        out = {"kind": self.kind, "label": LABELS[self.kind], "planned_m": round(self.planned_m, 1)}
        if self.d_m is None:
            return out | {"left_out": self.left_out}
        out |= {"d_m": round(self.d_m, 1), "shift_m": round(self.shift_m, 1), "sides": list(self.sides)}
        return out | ({"dropped": dict(self.dropped)} if self.dropped else {})


def clear_spot(d: float, avoid: Sequence[tuple[float, float, str]], lo: float, hi: float,
               max_shift_m: float = SHIFT_MAX_M) -> tuple[float | None, str | None]:
    """Where a board due at `d` stands: `d`, or where that's in one of the `avoid` stretches ((from, to, why), metres
    from the layout's start), the nearest place within `max_shift_m` clear of all of them and between `lo` and `hi`.
    Returns (place, None), or (None, why) with nowhere clear: the stretch's `why`, or `no_room` outside lo..hi."""
    def blocking(x: float) -> str | None:
        return next((why for a, b, why in avoid if a <= x <= b), None)

    if lo > hi:
        return None, "no_room"
    why = blocking(d)
    if why is None and lo <= d <= hi:
        return float(d), None
    options = sorted({x for a, b, _ in avoid for x in (a - CLEAR_M, b + CLEAR_M)} | {lo, hi},
                     key=lambda x: (abs(x - d), x))
    for x in options:
        if abs(x - d) <= max_shift_m + 1e-9 and lo <= x <= hi and blocking(x) is None:
            return float(x), None
    return None, why or "no_room"


def padded(intervals: Sequence[tuple[float, float]], why: str) -> list[tuple[float, float, str]]:
    """(from, to) stretches as `avoid` entries, widened by `PAD_M` for their kind."""
    pad = PAD_M.get(why, 0.0)
    return [(float(a) - pad, float(b) + pad, why) for a, b in intervals]


def plan(length: float, start: float, finish: float, avoid: Sequence[tuple[float, float, str]] = (),
         queue_m: float = 0.0) -> list[Spot]:
    """The layout's boards, in driving order, from its timing gates (`start`, `finish`: metres from its start, as
    `layout.gate_distances` places them) on a layout `length` metres long. Each moved clear of `avoid` or left out.
    `queue_m`: the road the cars need to wait at the STOP board, short of the finish (`layout.queue_m`)."""
    runoff = length - finish
    stop_at = finish + min(STOP_AFTER_M, STOP_RUNOFF_SHARE * runoff)
    stop_at = max(stop_at, min(finish + queue_m, length - AI_STOPPED_FROM_END_M))
    stop_hi = length - AI_STOPPED_FROM_END_M if length - AI_STOPPED_FROM_END_M >= stop_at else length - END_CLEAR_M
    wanted = [("start", start, END_CLEAR_M, finish - MIN_GAP_M),
              ("control_end", start + CONTROL_END_AFTER_M, start + MIN_GAP_M, finish - MIN_GAP_M),
              ("finish_warning", finish - WARNING_BEFORE_M, start + WARNING_MIN_AFTER_START_M, finish - MIN_GAP_M),
              ("finish", finish, start + MIN_GAP_M, length - END_CLEAR_M),
              ("stop", stop_at, finish + MIN_GAP_M, stop_hi)]
    out: list[Spot] = []
    last = -math.inf
    for kind, d, lo, hi in wanted:
        d = float(d)
        if kind == "finish_warning" and d < start + WARNING_MIN_AFTER_START_M:
            out.append(Spot(kind, d, None, "too_near_start"))
            continue
        at, why = clear_spot(d, avoid, max(lo, last + MIN_GAP_M), hi)
        out.append(Spot(kind, d, at, why))
        if at is not None:
            last = at
    return out


def keeps_wide_signs_off(length: float) -> list[tuple[float, float]]:
    """The stretches, in metres from the start of a layout `length` metres long, where a wide sign on the verge would hide a
    board or stand hidden behind one. Known before the road's gates are placed (`layout.gate_distances`), so they cover the
    start gate's and the STOP board's furthest places."""
    first = GATE_FROM_END_M + min(GRID_LONG_SHARE * length, CARS_MAX / 2 * GRID_ROW_M)
    spots = {b.kind: b.planned_m for b in plan(length, GATE_FROM_END_M, finish_distance(length))}
    return [(spots["start"] - WIDE_SIGN_BEFORE_M, first + CONTROL_END_AFTER_M + WIDE_SIGN_PAST_M),
            *((spots[k] - WIDE_SIGN_BEFORE_M, spots[k] + WIDE_SIGN_PAST_M) for k in ("finish_warning", "finish")),
            (spots["stop"] - WIDE_SIGN_BEFORE_M, length)]


# =====================================================================================================================
# The faces
# =====================================================================================================================

ATLAS_SIZE = (1024, 512)
CELL_PX = 256
SCALE = 4  # drawn this much larger, then reduced: smooth edges
CELLS = {"start": (0, 0), "control_end": (1, 0), "finish_warning": (2, 0), "finish": (3, 0), "stop": (0, 1),
         "back": (1, 1), "post": (2, 1)}
# Colours to confirm against MA's Attachment B. The red, the yellow and the white kept off the top of the range: a
# retroreflective face square to the headlights clips at night (`closures.SIGN_WHITE`).
RED = (190, 24, 30)
YELLOW = (232, 190, 0)
BEIGE = (206, 186, 140)
WHITE = closures.SIGN_WHITE
BLACK = closures.BLACK
BACK_GREY = (140, 142, 140)  # a sheet's bare back
POST_GREY = (150, 152, 150)  # galvanised


def _flag(d: ImageDraw.ImageDraw, box, *, chequered: bool, fill=WHITE) -> None:
    """A flag on a pole within `box` (pixels): the pole up its left, the flag waving out to the right, plain `fill` or
    chequered black and white. Our own drawing."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    pole = 0.06 * w
    d.rectangle([x0, y0, x0 + pole, y1], fill=BLACK)
    d.ellipse([x0 - 0.02 * w, y0 - 0.06 * w, x0 + pole + 0.02 * w, y0 + 0.02 * w], fill=BLACK)
    fx0, fx1, fy0, fy1 = x0 + pole, x1, y0 + 0.02 * h, y0 + 0.58 * h

    def edge(t: float, y: float) -> tuple[float, float]:  # the flag's cloth, waving: t across, y down it
        return fx0 + t * (fx1 - fx0), y + 0.05 * h * math.sin(2 * math.pi * t)

    if not chequered:
        top = [edge(t, fy0) for t in np.linspace(0, 1, 24)]
        bottom = [edge(t, fy1) for t in np.linspace(1, 0, 24)]
        d.polygon(top + bottom, fill=fill, outline=BLACK, width=max(int(0.012 * w), 1))
        return
    cols, rows = 5, 4
    for i in range(cols):
        for j in range(rows):
            ta, tb = i / cols, (i + 1) / cols
            ya, yb = fy0 + j * (fy1 - fy0) / rows, fy0 + (j + 1) * (fy1 - fy0) / rows
            quad = [edge(t, ya) for t in np.linspace(ta, tb, 6)] + [edge(t, yb) for t in np.linspace(tb, ta, 6)]
            d.polygon(quad, fill=BLACK if (i + j) % 2 else WHITE)
    outline = [edge(t, fy0) for t in np.linspace(0, 1, 24)] + [edge(t, fy1) for t in np.linspace(1, 0, 24)]
    d.line(outline + outline[:1], fill=BLACK, width=max(int(0.012 * w), 1))


def _face(img: Image.Image, d: ImageDraw.ImageDraw, kind: str, box) -> None:
    x0, y0, x1, y1 = box
    w = x1 - x0
    inset = 0.04 * w

    def ground(colour) -> None:
        d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=colour)
        d.rectangle([x0 + inset, y0 + inset, x1 - inset, y1 - inset], outline=BLACK, width=max(int(0.025 * w), 1))

    art = (x0 + 0.24 * w, y0 + 0.2 * w, x1 - 0.18 * w, y1 - 0.14 * w)
    if kind == "start":
        ground(RED)
        _flag(d, art, chequered=False)
    elif kind == "control_end":
        ground(BEIGE)
        # Three black stripes across the board, falling from top left to bottom right, drawn on the cell alone.
        cell = Image.new("L", (int(x1 - x0), int(y1 - y0)), 0)
        cd = ImageDraw.Draw(cell)
        band, cw, ch = 0.075 * w, cell.size[0], cell.size[1]
        for k in (-1, 0, 1):
            c = k * 0.3 * w
            cd.polygon([(c - band, 0), (c + band, 0), (cw + c + band, ch), (cw + c - band, ch)], fill=255)
        img.paste(BLACK, (int(x0), int(y0), int(x1), int(y1)), cell)
        d.rectangle([x0 + inset, y0 + inset, x1 - inset, y1 - inset], outline=BLACK, width=max(int(0.025 * w), 1))
    elif kind in ("finish_warning", "finish"):
        ground(YELLOW if kind == "finish_warning" else RED)
        _flag(d, art, chequered=True)
    elif kind == "stop":
        ground(RED)
        font = lettering.fit(d, "STOP", 0.74 * w, 0.4 * w)
        d.text(((x0 + x1) / 2, (y0 + y1) / 2), "STOP", fill=WHITE, font=font, anchor="mm")
    elif kind in ("back", "post"):
        d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=BACK_GREY if kind == "back" else POST_GREY)
    else:
        raise ValueError(kind)


@lru_cache(maxsize=1)
def atlas() -> Image.Image:
    """Every board's face, its back and its post, in one texture (shared: don't draw on it)."""
    w, h = ATLAS_SIZE
    img = Image.new("RGB", (w * SCALE, h * SCALE), (128, 128, 128))
    d = ImageDraw.Draw(img)
    for kind, (i, j) in CELLS.items():
        c = CELL_PX * SCALE
        _face(img, d, kind, (i * c, j * c, (i + 1) * c, (j + 1) * c))
    return img.resize((w, h), Image.BOX)  # an area average: no ringing past the colours drawn


def shares() -> dict[str, tuple[float, float, float, float]]:
    """Where each face is in the atlas, in shares of it."""
    w, h = (CELL_PX / side for side in ATLAS_SIZE)
    return {kind: (i * w, j * h, (i + 1) * w, (j + 1) * h) for kind, (i, j) in CELLS.items()}


def materials() -> dict[str, Material]:
    """The scene materials, all on the one atlas (saved under `TEXTURE`), with their KN5 values and night values."""
    return {name: Material(name, TEXTURE, properties=dict(KN5_PROPERTIES), night_diffuse=NIGHT_DIFFUSE[name])
            for name in (MATERIAL, *FACE_MATERIALS)}


def _cell_uv(name: str, margin_px: float = 1.0) -> list[tuple[float, float]]:
    """A cell's corners, bottom left, bottom right, top right, top left (seen from the front), a pixel in."""
    i, j = CELLS[name]
    w, h = ATLAS_SIZE
    u0, u1 = (i * CELL_PX + margin_px) / w, ((i + 1) * CELL_PX - margin_px) / w
    v0, v1 = (j * CELL_PX + margin_px) / h, ((j + 1) * CELL_PX - margin_px) / h
    return [(u0, v1), (u1, v1), (u1, v0), (u0, v0)]


def _solid_uv(name: str) -> list[tuple[float, float]]:
    i, j = CELLS[name]
    c = ((i + 0.5) * CELL_PX / ATLAS_SIZE[0], (j + 0.5) * CELL_PX / ATLAS_SIZE[1])
    return [c] * 4


# =====================================================================================================================
# Building them
# =====================================================================================================================

@dataclass
class Built:
    meshes: list[Mesh]  # in AC axes: STAGEBOARD_k
    spots: list[Spot]
    stats: dict

    def records(self) -> list[dict]:
        return [s.record() for s in self.spots]


class _Parts:
    def __init__(self, frame: LocalFrame):
        self.frame = frame
        self.parts: dict[str, list[Mesh]] = {MATERIAL: [], RETRO_MATERIAL: [], RED_RETRO_MATERIAL: []}

    def quad(self, corners_enh, normal_en_y, uvs, material: str) -> None:
        """Four corners (easting, northing, height), bottom left first round the face seen from its front; its normal
        as (east, north, up)."""
        c = np.asarray(corners_enh, float)
        pos = self.frame.to_ac(c[:, 0], c[:, 1], c[:, 2])
        ne, nn, nu = normal_en_y
        nrm = np.array([ne, nu, Z_SIGN * nn], float)
        nrm /= np.linalg.norm(nrm)
        tri = np.array([[0, 1, 2], [0, 2, 3]])
        p0, p1, p2 = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
        outward = np.cross(p1 - p0, p2 - p0) @ nrm >= 0  # as `closures._to_ac` winds them
        tri = np.where(outward[:, None], tri, tri[:, [0, 2, 1]])
        self.parts[material].append(Mesh("part", material, pos.astype(np.float32),
                                         np.tile(nrm, (4, 1)).astype(np.float32),
                                         np.asarray(uvs, np.float32), tri.astype(np.int64)))

    def box(self, centre_en, fwd, left, z0, z1, half_f, half_l, uvs, material: str, faces=("f", "b", "l", "r")) -> None:
        """An upright box about `centre_en`, `half_f` along `fwd` and `half_l` along `left`, from z0 to z1."""
        c = np.asarray(centre_en, float)
        for face in faces:
            if face in ("f", "b"):
                s = -1.0 if face == "f" else 1.0  # the front faces -fwd
                n = s * fwd
                a, b = c + s * fwd * half_f + left * half_l * s, c + s * fwd * half_f - left * half_l * s
            else:
                s = 1.0 if face == "l" else -1.0
                n = s * left
                a, b = c + s * left * half_l - fwd * half_f * s, c + s * left * half_l + fwd * half_f * s
            self.quad([(*a, z0), (*b, z0), (*b, z1), (*a, z1)], (n[0], n[1], 0.0), uvs, material)


def build(spots: list[Spot], road: RoadModel, frame: LocalFrame, *,
          wider: Sequence[tuple[float, float, float]] = (), ground: Callable | None = None,
          on_road: Callable[[np.ndarray], np.ndarray] | None = None) -> Built:
    """The boards of `spots` (`plan`) as meshes in AC axes, both sides of the road (`road`, the layout's RoadModel).
    `wider`: (from, to, metres) where drivable ground runs on past the road's edge, as the timing gates have it;
    `ground(e, n)`: the built ground's height (NaN where there's none); `on_road(xz)`: whether each AC x/z point is over
    the road as built, for the safety net. Fills each spot's `sides` and `dropped`."""
    parts = _Parts(frame)
    for spot in spots:
        if spot.d_m is None:
            continue
        p = road.at(spot.d_m)
        hd = p["heading"]
        fwd = np.array([math.cos(hd), math.sin(hd)])
        left = np.array([-math.sin(hd), math.cos(hd)])
        extra = max([m for a, b, m in wider if a <= spot.d_m <= b], default=0.0)
        for side, sign in (("L", 1.0), ("R", -1.0)):
            half = p["half_left"] if side == "L" else p["half_right"]
            slope = p["slope_left"] if side == "L" else p["slope_right"]
            beyond = extra + BEYOND_EDGE_M + BOARD_W / 2
            centre = np.array([p["e"], p["n"]]) + sign * left * (half + beyond)
            post = centre + fwd * (PLATE_M + POST_W / 2)
            h = float(ground(post[0], post[1])) if ground is not None else math.nan
            if not math.isfinite(h):
                h = p["z"] - slope * half - beyond * VERGE_FALL
            # Its footprint, plate and post, against the road as built.
            foot = np.array([centre + left * BOARD_W / 2, centre - left * BOARD_W / 2,
                             centre + left * BOARD_W / 2 + fwd * (PLATE_M + POST_W),
                             centre - left * BOARD_W / 2 + fwd * (PLATE_M + POST_W), post])
            if on_road is not None:
                xz = frame.to_ac(foot[:, 0], foot[:, 1], np.zeros(len(foot)))[:, [0, 2]]
                if np.asarray(on_road(xz)).any():
                    spot.dropped[side] = "on_road"
                    continue
            bottom, top = h + BOTTOM_M, h + BOTTOM_M + BOARD_H
            bl, br = centre + left * BOARD_W / 2, centre - left * BOARD_W / 2  # seen from the front, facing -fwd
            back = fwd * PLATE_M
            parts.quad([(*bl, bottom), (*br, bottom), (*br, top), (*bl, top)], (-fwd[0], -fwd[1], 0.0),
                       _cell_uv(spot.kind), RED_RETRO_MATERIAL if spot.kind in RED_KINDS else RETRO_MATERIAL)
            grey = _solid_uv("back")
            parts.quad([(*(br + back), bottom), (*(bl + back), bottom), (*(bl + back), top), (*(br + back), top)],
                       (fwd[0], fwd[1], 0.0), grey, MATERIAL)
            # Its edges: top, bottom and the two ends.
            parts.quad([(*bl, top), (*br, top), (*(br + back), top), (*(bl + back), top)], (0.0, 0.0, 1.0), grey,
                       MATERIAL)
            parts.quad([(*(bl + back), bottom), (*(br + back), bottom), (*br, bottom), (*bl, bottom)],
                       (0.0, 0.0, -1.0), grey, MATERIAL)
            parts.quad([(*(bl + back), bottom), (*bl, bottom), (*bl, top), (*(bl + back), top)],
                       (left[0], left[1], 0.0), grey, MATERIAL)
            parts.quad([(*br, bottom), (*(br + back), bottom), (*(br + back), top), (*br, top)],
                       (-left[0], -left[1], 0.0), grey, MATERIAL)
            parts.box(post, fwd, left, h - POST_SINK_M, top - 0.05, POST_W / 2, POST_W / 2, _solid_uv("post"),
                      MATERIAL)
            spot.sides.append(side)
    pieces = [m for name in (MATERIAL, *FACE_MATERIALS) for m in parts.parts[name]]
    meshes = closures.merge(pieces, prefix=MESH_PREFIX) if pieces else []
    boards = sum(len(s.sides) for s in spots)
    stats = {"boards": boards, "kinds": [s.kind for s in spots if s.sides],
             "left_out": {s.kind: s.left_out for s in spots if s.d_m is None},
             "vertices": int(sum(len(m.positions) for m in meshes))}
    return Built(meshes, spots, stats)


def faces(meshes: Sequence[Mesh]) -> int:
    """How many boards `meshes` hold: one face quad each on a face material (`FACE_MATERIALS`)."""
    return sum(len(m.triangles) // 2 for m in meshes
               if m.name.startswith(MESH_PREFIX) and m.material in FACE_MATERIALS)
