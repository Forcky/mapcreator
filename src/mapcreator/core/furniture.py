"""Roadside furniture: guide posts, curve alignment markers and speed limit signs. Visual only.

Placed by rule, as Australian road authorities place them (`AS 1742.2`, through the public guides that
cite it), the way the road markings are:
- **Guide posts** on both sides: about 1 m tall, a red reflector facing the traffic they're on the left
  of and a white one facing the traffic they're on the right of. Spacing by curve radius, closer on the
  outside of a curve (`GUIDE_POST_SPACING`, Main Roads WA's "Design of Guide Posts", citing AS 1742.2-2009
  clause 4.2.4.4). None where a guard rail runs, and none on unsealed road.
- **Curve alignment markers** (CAMs, black chevrons on yellow) on the outside of a curve whose advisory
  speed is at least 15 km/h below the speed limit, at least three per curve so three are in view, boards
  back to back for both directions. Their spacing here is an approximation: the AS 1742.2 table isn't
  openly published. Where another bend follows close, each has only what fits short of the other. None on
  unsealed road: a bend partly on gravel counts only by its sealed part.
- **Speed limit signs** where the limit changes along the route, and once near each layout's start, on the left
  for each direction of travel. The limit is a State road's own speed zone where one covers the route, else
  OpenStreetMap's `maxspeed` (`core.speed_zones`); a zone may differ by direction (a buffer zone before a town),
  so each direction's signs follow its own limit. Where a road authority records its signs one by one, its own stand
  instead, at their real places and sizes (`core.posted_signs`).
- **Floodway signs** where a state records a stretch made to be flooded (`core.gates`): a yellow FLOODWAY diamond facing
  each way's traffic FLOODWAY_ADVANCE_M before it, and a depth gauge on each side of the road at the floodway, its zero
  at the road's lowest edge there. After Wingecarribee Shire Council's standard drawing SD160 (issue A, 2021, following
  AS 1742.2): the FLOODWAY sign 80 to 120 m ahead where the design speed is under 75 km/h and 120 to 180 m up to 90, and
  gauges marked every 0.2 m to 2 m at every floodway. The boards' sizes are estimates. Floodways close together share
  their signs.

That's Australia. Another country's posts and speed signs are `core.road_rules`' to say (`furniture`'s `rules`).

The textures are drawn here into one atlas: the numerals are in Overpass (`core.lettering`, SIL OFL 1.1), the sign
font the traffic lights research chose (Q7, 24 Nov 2026); they were in Pillow's built-in Aileron before.

The faces that are retroreflective on the real thing have materials of their own on the same atlas, with the same
values by day: `REFLECTOR_MATERIAL` for the guide post reflectors and `RETRO_MATERIAL` for CAM boards and speed sign
faces. CSP brightens them at night (`NIGHT_DIFFUSE`, through `package.ext_config_ini`), so they catch the headlights the
way real reflectors do; posts, poles and the backs of speed signs stay on `MATERIAL`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from mapcreator.core import kerbs as kerbs_core
from mapcreator.core import lettering, own_legs, posted_signs
from mapcreator.core.road_rules import AUSTRALIA, MILE_KM, RoadRules
from mapcreator.core.scene import MAX_VERTICES, Z_SIGN, LocalFrame, Mesh

# (radius up to, metres; spacing on the outside of the curve; on the inside). Straights: 150 m.
GUIDE_POST_SPACING = ((100, 6, 12), (200, 10, 20), (300, 15, 30), (400, 20, 40), (600, 40, 40), (800, 50, 50),
                      (1200, 60, 60), (2000, 90, 90), (np.inf, 150, 150))
GUIDE_POST_OFFSET_M = 0.8  # beyond the road's edge, on the verge
POST_BEHIND_SHOULDER_M = 0.2
GUIDE_POST_HEIGHT_M = 1.0
GUIDE_POST_W, GUIDE_POST_D = 0.10, 0.05
VERGE_FALL = 0.06  # the verge falls this much per metre from the road's edge (as `roadside` assumes)
VERGE_M = 2.0  # as `mesh.VERGE_M`
# Beside a steep bank or drop the ground isn't where the road's edge says: on the Furka Pass boards stood wholly inside the
# bank, others with their foot 2 m in the air (Dec 2026). A board or post then goes nearer the road, where the ground is.
LEVEL_M = 0.3  # ground this near the height the road's edge gives is level enough
UNEVEN_M = 0.5  # beside steep ground, the first place where it's this near will do
NEARER_M = (1.6, 1.2, 0.8)  # where a board may go instead, metres past the road's edge
POST_NEARER_M = (0.6, 0.45)  # and a guide post
TOO_HIGH_M = 1.0  # nothing stands on ground further than this over the road's edge
REACH_M = 3.0  # a sign's post reaches down to ground as far under it as this; further down, it's a bridge
CURVATURE_SMOOTH_M = 20.0

CAM_SPEED_DROP_KMH = 15.0  # a curve gets CAMs when its advisory speed is at least this far below the limit
CAM_SIDE_FRICTION = 0.35  # side friction for the advisory speed, v = sqrt(127 R (e + f)) in km/h
CAM_MIN = 3
CAM_MAX = 6  # per bend: spread evenly over the bend and its approach when the spacing would give more
CAM_MAX_ADVISORY_KMH = 60.0  # and only bends whose advisory speed is at most this get them
CAM_SPACING_FACTOR = 2.0  # CAMs at twice the outside guide post spacing for the curve's radius, 12-40 m apart
CAM_OFFSET_M = 2.0
CAM_BOARD = (0.45, 0.6)  # width, height
CAM_BOTTOM_M = 1.2
CAM_MIN_CURVE_M = 15.0  # shorter tight spots (a kink in the centreline) get none
DEFAULT_LIMIT_KMH = 80.0  # where no zone and no OSM tag gives a limit: the speed CAMs are judged against.
# Tasmania's rural default is 100 km/h, but winding back roads are mostly posted lower; at 100 a 20 km coast road got 723 CAMs (4 Nov).

SIGN_BOARD = (0.45, 0.6)
DISC_SIDES = 24  # a round speed sign's (`RoadRules.disc_m`)
DISC_BORDER = 0.1  # its red border's width, of the sign's (an estimate)
NATIONAL = 0  # in place of a number: the sign for the country's own limit (`RoadRules.national_limits`)
NATIONAL_STRIPE = 0.17  # its black stripe's width, of the sign's (an estimate)
FIVE_STRIPES, STRIPE_EVERY = 0.035, 0.075  # each of the five on the sign that ends every limit, and from one to the next
SIGN_BOTTOM_M = 1.5
SIGN_OFFSET_M = 2.0
NARROWS_M, NARROWS_MOST_M = 20.0, 1.0  # `narrowing` (estimates)
RAMP_SHIFT_M = 12.0  # a CAM or a speed sign due on a pram ramp moves along by at most this, or isn't put up
SIGN_FROM_START_M = 70.0  # the repeater near each layout's start: past the start gate (50 m)
FLOODWAY_ADVANCE_M = 120.0  # what the drawing's two lower speed bands share
FLOODWAY_SIDE_M = 0.75  # the diamond's side
FLOODWAY_BOTTOM_M = 1.2  # its lowest corner above the verge
GAUGE_BOARD = (0.3, 2.0)  # marked every GAUGE_STEP_M
GAUGE_STEP_M = 0.2
FLOODWAY_CELLS = 4  # the atlas rows its faces take
HUMP_SIDE_M = 0.6  # a road hump sign's side: size A in Transport for NSW's register of signs
HUMP_ADVISORY = (0.45, 0.45)  # its advisory speed's plate, an estimate
HUMP_ADVISORY_KMH = 25  # what Central Coast Council's SD0907 and SD0908 put on it
HUMP_MOVE_M = 12.0  # a hump's sign that can't stand within this of it isn't put up
HUMP_CELLS = 2  # the atlas rows its two faces take
SIGNS_APART_M = 6.0  # a floodway's sign keeps this far along the road from any other sign on its side
POST_R = 0.04
# A guide post's reflector, on each of its two faces (a separate quad for the reflective material): its width, its
# height and how far its top is below the post's top. The black band behind it runs 0.1-0.41 m below the top.
REFLECTOR_W, REFLECTOR_H, REFLECTOR_TOP_M = 0.04, 0.18, 0.16
# A marker post's sizes: across the road, along it, its reflector's width and height, and how far that is below the top.
POST = (GUIDE_POST_W, GUIDE_POST_D, REFLECTOR_W, REFLECTOR_H, REFLECTOR_TOP_M)
# France's bend posts (balise J1): 0.2 m thick with a reflecting band 0.2 m high, 0.3 m below the top, 8 m apart or more, two or three
# of them along the straight each side (its signs instruction, part 1). Which bends need them is an engineer's choice there: the
# radius here is ours.
BOLLARD = (0.2, 0.2, 0.2, 0.2, 0.3)
BOLLARD_GAP_M, BOLLARD_LEAD_M, BOLLARD_BEND_M = 10.0, 25.0, 150.0
REFLECTOR_GAP_M = 0.002  # in front of the face, so it never fights it for depth

MATERIAL = "furniture"
REFLECTOR_MATERIAL = "furniture_reflector"
YELLOW_REFLECTOR_MATERIAL = "furniture_reflector_yellow"
RETRO_MATERIAL = "furniture_retro"
# Every sign's face at night: these, the regulatory, parking and bus signs, the signals' boards and the street names.
# Its ksDiffuse, and a little light of its own (`package.ext_config_ini(night_glow=)`). In game at 22:00 with CSP 0.2.11
# (24 Dec 2026), white and red as medians:
# - ksDiffuse 2.0, as they had, burnt out: in full beam at 40 m a no-turn sign was 70% near white and its red pink
#   (255, 60, 106), and a street name under a lamp 54-74% near white;
# - 0.5 is at the edge of clipping there (white 244, 241, 234, red 230, 6, 16) and 0.35 dull grey under a lamp (48, 43,
#   39 against the road's 35), so it's between them;
# - no ksDiffuse makes a sign readable in dipped beams: they don't light one beside the road at all (white 3-19 of 255
#   at every value). The real sheeting throws back what little reaches it, which the diffuse term can't, hence the glow. At
#   0.0015 its white is 107 and its red 79, 1, 2, from 25 m to 100 m; at 0.0005 it's too dark (27) and at 0.008 it's a lit
#   box (252, red pinkish).
SIGN_FACE_NIGHT = 0.4
SIGN_FACE_GLOW = "255, 255, 255, 0.0015"  # ksEmissive, times the face's own colours
# ksDiffuse at night of the guide posts' reflectors (by day the KN5's value, 0.6), tuned in game at 22:00 with CSP 0.2.11
# (5 Nov 2026): small and one solid colour, at 12 one stands out in the beam at 25-80 m with a slight halo, as a real
# one does; at 24 it blooms like a lamp; at 6 or less it reads as paint.
# New Zealand's yellow one was plain white in the beam at 12 (28 Dec 2026) and at 7, 4 and 2, cream at 1.2 and pale amber
# at 0.8, so two things that added white to it are gone: the specular (as `closures.KN5_PROPERTIES`), and the white posts
# beside it on the atlas, which its small mips took in (`_marker_posts`). Since then 0.8, 1.2 and 2 are all clear yellow, and 1.2 looks best.
NIGHT_DIFFUSE = {REFLECTOR_MATERIAL: 12.0, YELLOW_REFLECTOR_MATERIAL: 1.2, RETRO_MATERIAL: SIGN_FACE_NIGHT}
# KN5 values by day where they aren't the walls' (`track_stage.MATERIAL_PROPS`).
KN5_PROPERTIES = {YELLOW_REFLECTOR_MATERIAL: {"ksAmbient": 0.4, "ksDiffuse": 0.6, "ksSpecular": 0.0,
                                              "ksSpecularEXP": 10.0}}
CELL = 128
COLS = 8


@dataclass
class Atlas:
    image: Image.Image
    cells: dict  # name -> (u0, v0, u1, v1)


def atlas(limits: list[int], floodways: bool = False, areas: list[int] = (), humps: bool = False,
          rules: RoadRules = AUSTRALIA) -> Atlas:
    """Every face the furniture needs, in one texture: guide post faces, CAM chevrons, speed signs (`areas`: the
    limits of those that read AREA), with `floodways` the FLOODWAY sign and the depth gauge, and with `humps` the road
    hump sign and its advisory speed."""
    faces = [(f"speed_{v}", v) for v in limits] + [(f"area_{v}", v) for v in areas]
    limit_rows = 1 + (len(faces) + COLS - 1) // COLS
    hump_row = limit_rows + (FLOODWAY_CELLS if floodways else 0)
    rows = hump_row + (HUMP_CELLS if humps else 0)
    img = Image.new("RGB", (COLS * CELL, rows * CELL), (240, 240, 236))
    d = ImageDraw.Draw(img)
    cells = {}

    def cell(name, col, row, w=1.0, h=1.0):
        x0, y0 = col * CELL, row * CELL
        x1, y1 = x0 + int(CELL * w), y0 + int(CELL * h)
        cells[name] = (x0 / img.width, y0 / img.height, x1 / img.width, y1 / img.height)
        return x0, y0, x1, y1

    x0, y0, x1, y1 = cell("post", 0, 0)
    d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(244, 244, 240))
    d.rectangle([x0, y0 + 10, x1 - 1, y0 + 40], fill=rules.post_band)  # near the top
    for name, col, colour in (("reflector_red", 1, (200, 24, 24)), ("reflector_white", 6, (250, 250, 250))):
        x0, y0, x1, y1 = cell(name, col, 0)
        d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=colour)
    x0, y0, x1, y1 = cell("white", 2, 0)
    d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(244, 244, 240))
    x0, y0, x1, y1 = cell("metal", 3, 0)
    d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(150, 152, 150))
    for col, (name, sign) in enumerate((("cam_left", -1), ("cam_right", 1)), start=4):
        x0, y0, x1, y1 = cell(name, col, 0, 0.75, 1.0)
        d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=rules.chevron[0])
        w, h, cx = x1 - x0, y1 - y0, (x0 + x1) / 2
        tip, back = cx + sign * 0.3 * w, cx - sign * 0.25 * w
        thick = 0.22 * w
        d.polygon([(back, y0 + 0.1 * h), (tip, y0 + 0.5 * h), (back, y0 + 0.9 * h), (back - sign * thick, y0 + 0.9 * h),
                   (tip - sign * thick, y0 + 0.5 * h), (back - sign * thick, y0 + 0.1 * h)], fill=rules.chevron[1])
    if rules.post_left[0] == "post_left":
        _marker_posts(d, cell)
    elif "reflector_yellow" in (rules.post_left[1], rules.post_right[1]):
        _yellow_reflector(d, cell)
    if "reflector_orange" in (rules.post_left[1], rules.post_right[1]):
        x0, y0, x1, y1 = cell("reflector_orange", 7, 0, 0.25)
        d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(244, 120, 16))
    elif "reflector_twin" in (rules.post_left[1], rules.post_right[1]):  # two round ones, one over the other
        x0, y0, x1, y1 = cell("reflector_twin", 7, 0, 0.25)
        d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(20, 20, 20))
        for low, high in ((0.04, 0.42), (0.58, 0.96)):
            d.ellipse([x0, y0 + low * CELL, x1 - 1, y0 + high * CELL], fill=(250, 250, 250))
    font = lettering.font(int(CELL * 0.36))
    for i, (name, limit) in enumerate(faces):
        area = name.startswith("area")
        if rules.disc_m and limit == NATIONAL:
            _national_disc(img, *cell(name, i % COLS, 1 + i // COLS), five=rules.no_limit)
            continue
        if rules.disc_m:
            x0, y0, x1, y1 = cell(name, i % COLS, 1 + i // COLS)
            d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(210, 20, 30))
            rim = CELL * DISC_BORDER
            d.ellipse([x0 + rim, y0 + rim, x1 - 1 - rim, y1 - 1 - rim], fill=(250, 250, 250))
            d.text(((x0 + x1) / 2, (y0 + y1) / 2), str(limit), fill=(15, 15, 15), anchor="mm",
                   font=lettering.fit(d, str(limit), CELL * 0.66, CELL * 0.44))
            continue
        if rules.limit_words:
            _worded_board(d, cell(name, i % COLS, 1 + i // COLS, rules.limit_board_m[0] / rules.limit_board_m[1], 1.0), limit,
                          rules.limit_words)
            continue
        x0, y0, x1, y1 = cell(name, i % COLS, 1 + i // COLS, 0.6 if area else 0.75, 1.0)
        d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(250, 250, 250), outline=(20, 20, 20), width=3)
        w = x1 - x0
        cx, cy, r = (x0 + x1) / 2, y0 + (y1 - y0) * (0.36 if area else 0.5), w * 0.44
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(210, 20, 30), width=int(w * 0.09))
        d.text((cx, cy), str(limit), fill=(15, 15, 15), anchor="mm",
               font=lettering.fit(d, str(limit), r * 1.3, r * 0.95) if area else font)
        if area:
            d.text((cx, y0 + (y1 - y0) * 0.84), "AREA", fill=(15, 15, 15), anchor="mm",
                   font=lettering.fit(d, "AREA", w * 0.8, (y1 - y0) * 0.16))
    if floodways:
        x0, y0, x1, y1 = cell("floodway", 0, limit_rows, 4.0, 4.0)
        d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(250, 210, 0))
        cx, cy, r = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2
        ring = r * 0.93
        d.polygon([(cx, cy + ring), (cx + ring, cy), (cx, cy - ring), (cx - ring, cy)], outline=(15, 15, 15), width=9)
        text = "FLOODWAY"
        d.text((cx, cy), text, fill=(15, 15, 15), font=lettering.fit(d, text, r * 1.45, r * 0.6), anchor="mm")
        x0, y0, x1, y1 = cell("gauge", 4, limit_rows, 0.6, 4.0)
        d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(250, 250, 250))
        per_m = (y1 - y0) / GAUGE_BOARD[1]
        for k in range(1, round(GAUGE_BOARD[1] / GAUGE_STEP_M) + 1):
            y = y1 - k * GAUGE_STEP_M * per_m
            d.rectangle([x0, y, x1 - 1, y + 3], fill=(15, 15, 15))
            label = f"{k * GAUGE_STEP_M:.1f}"
            d.text(((x0 + x1) / 2, y + GAUGE_STEP_M * per_m / 2 + 2), label, fill=(15, 15, 15), anchor="mm",
                   font=lettering.fit(d, label, (x1 - x0) * 0.8, GAUGE_STEP_M * per_m * 0.62))
    if humps:
        # The symbol is our own drawing of the usual one, a bump on a line: no drawing of the sign's face was to be had.
        x0, y0, x1, y1 = cell("hump", 0, hump_row, 2.0, 2.0)
        d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(250, 210, 0))
        cx, cy, r = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2
        ring = r * 0.93
        d.polygon([(cx, cy + ring), (cx + ring, cy), (cx, cy - ring), (cx - ring, cy)], outline=(15, 15, 15), width=5)
        base, wide, high = cy + r * 0.16, r * 0.58, r * 0.3
        d.rectangle([cx - wide, base, cx + wide, base + r * 0.1], fill=(15, 15, 15))
        d.pieslice([cx - r * 0.34, base - high, cx + r * 0.34, base + high], 180, 360, fill=(15, 15, 15))
        x0, y0, x1, y1 = cell("hump_speed", 2, hump_row, 2.0, 2.0)
        d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(250, 210, 0))
        d.rectangle([x0 + 8, y0 + 8, x1 - 9, y1 - 9], outline=(15, 15, 15), width=5)
        cx, w = (x0 + x1) / 2, x1 - x0
        for text, y, high in ((str(HUMP_ADVISORY_KMH), y0 + w * 0.4, 0.42), ("km/h", y0 + w * 0.76, 0.2)):
            d.text((cx, y), text, fill=(15, 15, 15), font=lettering.fit(d, text, w * 0.7, w * high), anchor="mm")
    return Atlas(img, cells)


def _worded_board(d: ImageDraw.ImageDraw, box, limit: int, words: tuple[str, ...]) -> None:
    """A limit's sign with words over the number and no ring, black on white with a black border (America's R2-1)."""
    x0, y0, x1, y1 = box
    w, h, cx = x1 - x0, y1 - y0, (x0 + x1) / 2
    d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(250, 250, 250))
    d.rectangle([x0 + 2, y0 + 2, x1 - 3, y1 - 3], outline=(15, 15, 15), width=2)
    for k, word in enumerate(words):
        d.text((cx, y0 + h * (0.17 + 0.2 * k)), word, fill=(15, 15, 15), anchor="mm", font=lettering.fit(d, word, w * 0.74, h * 0.15))
    d.text((cx, y0 + h * 0.69), str(limit), fill=(15, 15, 15), anchor="mm", font=lettering.fit(d, str(limit), w * 0.7, h * 0.4))


def _national_disc(img: Image.Image, x0: int, y0: int, x1: int, y1: int, five: bool = False) -> None:
    """The sign for the country's own limit: a black stripe from the lower left to the upper right of a white disc, or
    `five` thin ones."""
    side = x1 - x0
    face = Image.new("RGB", (side, side), (250, 250, 250))
    d = ImageDraw.Draw(face)
    for k in (-2, -1, 0, 1, 2) if five else (0,):
        wide, off = ((FIVE_STRIPES, k * STRIPE_EVERY * 2 ** 0.5) if five else (NATIONAL_STRIPE, 0.0))
        wide, off = side * wide / 2 ** 0.5, side * off
        d.polygon([(off - wide, side), (off + side - wide, 0), (off + side + wide, 0), (off + wide, side)], fill=(15, 15, 15))
    img.paste(face, (x0, y0))


def _marker_posts(d: ImageDraw.ImageDraw, cell) -> None:
    """New Zealand's edge marker post, the face on a driver's left and the one on the right, and the yellow reflector,
    in the first row's last cell (`core.road_rules`)."""
    white, red = (244, 244, 240), (196, 30, 34)
    for name, col, strips in (("post_left", 7, (0.0, 0.3, 0.7, 1.0)), ("post_right", 7.375, (0.0, 1.0))):
        x0, y0, x1, y1 = cell(name, col, 0, 0.375)
        d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=white)
        for a, b in zip(strips[::2], strips[1::2]):
            d.rectangle([x0 + a * (x1 - x0), y0 + 10, x0 + b * (x1 - x0) - 1, y0 + 40], fill=red)
    _yellow_reflector(d, cell)


def _yellow_reflector(d: ImageDraw.ImageDraw, cell) -> None:
    x0, y0, x1, y1 = cell("reflector_yellow", 7.75, 0, 0.25)
    d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(250, 180, 0))
    # Only its middle is drawn from: seen from 25 m the whole of it is two pixels wide, and a mip that small mixes in the
    # white beside it (and above it, where the texture wraps).
    cell("reflector_yellow", 7.75 + 12 / CELL, 48 / CELL, 8 / CELL, 32 / CELL)


def speed_limits(run: np.ndarray, runs: list[dict]) -> np.ndarray:
    """The posted limit (km/h) at each station from OSM's `maxspeed` on its way, NaN where it's missing."""
    per_run = []
    for r in runs:
        parts = str((r.get("tags") or {}).get("maxspeed") or "").split()
        # km/h is OSM's default unit; anything else but mph ("AU:rural", "signals") isn't a number for our signs.
        if len(parts) in (1, 2) and parts[0].isdigit() and parts[1:] in ([], ["km/h"], ["mph"]):
            per_run.append(float(parts[0]) * (MILE_KM if parts[1:] == ["mph"] else 1.0))
        else:
            per_run.append(np.nan)
    return np.asarray(per_run, dtype=float)[np.asarray(run, dtype=int)] if per_run else np.full(len(run), np.nan)


def no_limit(run: np.ndarray, runs: list[dict]) -> np.ndarray:
    """The stations on a road mapped as having no limit (`maxspeed=none`)."""
    return np.array([(r.get("tags") or {}).get("maxspeed") == "none" for r in runs], bool)[np.asarray(run, dtype=int)]


def signed(limit_kmh: float, rules: RoadRules) -> int:
    """The number on a limit's sign, or NATIONAL for the one that stands for the country's own limit, or for none."""
    if np.isinf(limit_kmh):
        return NATIONAL
    value = int(round(limit_kmh / MILE_KM)) if rules.mph else int(limit_kmh)
    return NATIONAL if value in rules.national_limits else value


def _spacing(radius: float, outside: bool, most: float = np.inf) -> float:
    for limit, out, inner in GUIDE_POST_SPACING:
        if radius < limit:
            return min(float(out if outside else inner), most)
    return min(150.0, most)


def _bollards(s: np.ndarray, k: np.ndarray) -> dict[str, np.ndarray]:
    """The stations where a country with posts in its bends alone (`road_rules.RoadRules.bollards`) has them: on the outside
    of each bend of BOLLARD_BEND_M or less, and a little way along the straight before and after it."""
    out = {}
    for side, turned in (("L", k < 0), ("R", k > 0)):  # turning left, the outside is on the right
        bend = turned & (np.abs(k) >= 1.0 / BOLLARD_BEND_M)
        out[side] = np.zeros(len(s), bool)
        for i0, i1 in _runs(bend):
            out[side] |= (s >= s[i0] - BOLLARD_LEAD_M) & (s <= s[i1] + BOLLARD_LEAD_M)
    return out


def narrowing(s, half) -> np.ndarray:
    """How much further from the middle the road's edge is at its furthest within NARROWS_M of each station, NARROWS_MOST_M
    at most: what a post stands back where the road narrows, out of the line of a car still at the wider road's edge."""
    s, half = np.asarray(s, float), np.asarray(half, float)
    if len(s) < 2:
        return np.zeros(len(s))
    near = 2 * int(round(NARROWS_M / max(float(np.median(np.diff(s))), 0.1))) + 1
    return np.minimum(maximum_filter1d(half, near, mode="nearest") - half, NARROWS_MOST_M)


def furniture(s, xy, z, heading, curvature, half_l, half_r, slope_l, slope_r, superelevation, limits,
              frame: LocalFrame, rail_l=None, rail_r=None, unsealed=None, mouth_l=None,
              mouth_r=None, no_cams=None, kerbs=None, limits_reverse=None, shoulder=None,
              floodways=(), posted=None, ramps=None, legs=None, humps=(), no_posts=None,
              rules: RoadRules = AUSTRALIA, ground=None, unlimited=None) -> tuple[list[Mesh], dict, Atlas]:
    """Guide posts, CAMs and speed signs along the road: meshes (in AC axes), a summary, and the texture atlas
    their material uses.

    `limits` is the posted speed at each station (NaN where unknown) for traffic going the way the stations run, and
    `limits_reverse` for traffic going the other way, where a zone differs by direction (`core.speed_zones`; None:
    the same both ways). A bend's CAMs are judged against the higher of the two. `rail_l`/`rail_r` where a guard
    rail runs on that side (no guide posts there), `unsealed` where the road is gravel (no guide posts or CAMs there; speed
    signs as mapped). `mouth_l`/`mouth_r` are side roads' mouths on that side (`core.junctions.masks`): nothing
    stands in one. A guide post due in a mouth goes up just past it, a CAM there is left out, and a speed sign moves
    to the nearest station clear of it. Left is left of the direction the stations run (the forward layout).
    `no_cams`: stations where no CAM stands on either side (counted as `cams_ruled_out`): a road with no centre line in
    some countries (`road_rules`), and the route's arc of a roundabout (`core.roundabouts`):
    nothing on a ring points the way to go. Guide posts there stand as anywhere.
    `kerbs` (`core.kerbs.Kerbs`): on a kerbed town stretch there are no guide posts (Q10), and CAMs and speed signs
    stand on the footpath, `kerbs.POST_BEHIND_M` behind the kerb face. `ramps`: the ground the pram ramps on those
    kerbs take (`core.pram_ramps.zone`): a CAM or a speed sign due on one moves along to the nearest station clear of it,
    by at most RAMP_SHIFT_M.
    `shoulder`: the sealed shoulders' widths per side (`core.shoulders`), which guide posts stand behind.
    `floodways`: the stations of the floodways on the road (`core.gates`), which get their signs and depth gauges.
    `posted`: the authority's own speed signs (`core.posted_signs.Board`s) and the stations where it has them all, which
    get no made-up ones; or None.
    `unlimited`: the stations with no limit at all (`no_limit`), or None: a sign ends the limit before them.
    `humps`: the stations of the speed humps with a sign (`core.speed_humps.signed`), one facing each way's traffic.
    `legs`: {"L", "R"}, half way to another leg of the route beside the road (`core.own_legs.half_way`), or None: in the
    narrow median between them everything stands short of half way, not on the other leg's road.
    `rules`: the country's own marker posts and speed signs. `no_posts`: the stations of roads that have no posts there.
    `ground`: the height of the ground as built at points (e, n), NaN where there's none, or None: guide posts, CAMs and
    speed signs then stand on it beside steep banks and drops (counted under `steep`), not at the height the road's edge
    gives.
    """
    n = len(s)
    step = float(s[1] - s[0]) if n > 1 else 1.0
    mouths = None if mouth_l is None and mouth_r is None else {
        "L": np.zeros(n, bool) if mouth_l is None else np.asarray(mouth_l, bool),
        "R": np.zeros(n, bool) if mouth_r is None else np.asarray(mouth_r, bool)}
    in_mouth = {"posts_moved": 0, "cams_left_out": 0, "signs_moved": 0}
    on_paths, kerb_posts = [0], [0]
    ruled_out = 0
    k = uniform_filter1d(np.asarray(curvature, dtype=float), max(int(CURVATURE_SMOOTH_M / step), 1), mode="nearest")
    radius = 1.0 / np.maximum(np.abs(k), 1e-6)
    tangent = np.column_stack([np.cos(heading), np.sin(heading)])
    left = np.column_stack([-np.sin(heading), np.cos(heading)])
    rails = {"L": np.zeros(n, bool) if rail_l is None else np.asarray(rail_l, bool),
             "R": np.zeros(n, bool) if rail_r is None else np.asarray(rail_r, bool)}
    gravel = np.zeros(n, bool) if unsealed is None else np.asarray(unsealed, bool)
    half = {"L": np.asarray(half_l, float), "R": np.asarray(half_r, float)}
    slope = {"L": np.asarray(slope_l, float), "R": np.asarray(slope_r, float)}
    sign = {"L": 1.0, "R": -1.0}
    limits = np.asarray(limits, dtype=float)
    back = limits if limits_reverse is None else np.asarray(limits_reverse, dtype=float)
    shown, shown_back = (v if unlimited is None else np.where(unlimited, np.inf, v) for v in (limits, back))
    known = sorted({signed(v, rules) for v in np.concatenate([shown, shown_back]) if not np.isnan(v)})
    floods = sorted(int(np.argmin(np.abs(np.asarray(s) - f))) for f in floodways)
    boards, complete = posted if posted is not None else ((), np.zeros(n, bool))
    tex = atlas(sorted({*known, *(b.value for b in boards if b.kind == posted_signs.SPEED)}), bool(floods),
                sorted({b.value for b in boards if b.kind == posted_signs.AREA}), len(humps) > 0, rules)
    builder = _Builder(tex)

    def kerbed(i, side) -> bool:
        return kerbs is not None and kerbs.k[side][i] > 0.5

    def post_offset(i, side) -> float:
        behind = 0.0 if shoulder is None else float(shoulder[side][i]) + POST_BEHIND_SHOULDER_M
        return float(np.clip(behind, GUIDE_POST_OFFSET_M, VERGE_M))

    aside = {side: narrowing(s, half[side]) for side in ("L", "R")}

    def point(i, side, beyond, aside=aside):
        """Region (e, n) and verge height `beyond` metres past the edge on `side`, at station i; on a kerbed stretch,
        on the footpath behind the kerb instead. Further out just past where the road narrows (`narrowing`)."""
        edge_h = z[i] - slope[side][i] * half[side][i]
        if aside is not None:
            beyond += aside[side][i]
        if kerbed(i, side):
            beyond = kerbs.offset(side, i, kerbs_core.POST_BEHIND_M) + (aside[side][i] if aside is not None else 0.0)
            h = edge_h + kerbs.rise(side, i, beyond)
            on_paths[0] += 1
        else:
            if legs is not None:
                beyond = float(own_legs.barrier_beyond(half[side][i], legs[side][i], beyond))
            h = edge_h - beyond * VERGE_FALL
        off = half[side][i] + beyond
        e, nn = xy[i] + left[i] * (sign[side] * off)
        return e, nn, h

    steep = {"nearer": 0, "left_out": 0}

    def stand(i, side, beyond, nearer, wide=0.0, clear=np.inf, aside=aside):
        """Region (e, n), height and foot of something `wide` metres across that's due `beyond` metres past the edge: where
        `point` says, or where the ground as built is steep, at the first of the places `nearer` the road where it isn't,
        else the least uneven one. It stands on ground that's higher than the road's edge gives, and keeps its height
        over ground that's lower (its foot is down there). `clear`: how far over its foot the ground beside it may reach.
        None where the ground is too high everywhere."""
        e, nn, h = point(i, side, beyond, aside)
        if ground is None or kerbed(i, side):
            return e, nn, h, h
        out = left[i] * sign[side]
        due, best, found = (e, nn, h, h), None, False
        for k, at in enumerate((beyond, *(b for b in nearer if b < beyond))):
            if k:
                e, nn, h = point(i, side, at, aside)
            under, beside = (float(v) for v in ground(*(np.array([e, nn]) + np.outer([0.0, wide / 2], out)).T))
            if not np.isfinite(under) or h - under > REACH_M:  # no ground, or a bridge's far below
                continue
            found = True
            off = under - h
            fits = not (np.isfinite(beside) and beside > max(under, h) + clear)
            if fits and abs(off) <= (UNEVEN_M if k else LEVEL_M):
                best = (abs(off), k, e, nn, h, under)
                break
            if fits and off <= TOO_HIGH_M and (best is None or abs(off) < best[0]):
                best = (abs(off), k, e, nn, h, under)
        if not found:
            return due
        if best is None:
            steep["left_out"] += 1
            return None
        off, k, e, nn, h, under = best
        steep["nearer"] += k > 0
        return (e, nn, h, h) if off <= LEVEL_M else (e, nn, max(h, under), under)

    ramp_moves = {"moved": 0, "left_out": 0}

    def off_ramps(i, side, taken=(), blocked=None) -> int | None:
        """The station nearest `i` where a board on `side` stands off the pram ramps, `i` itself if it does there; None
        with none within RAMP_SHIFT_M. A move keeps off `taken`, the stations of the bend's other boards, and `blocked`."""
        def on_one(j):
            if not kerbed(j, side):
                return False
            out = sign[side] * (half[side][j] + kerbs.offset(side, j, kerbs_core.POST_BEHIND_M) + aside[side][j])
            return shapely.distance(ramps, shapely.Point(xy[j] + left[j] * out)) <= SIGN_BOARD[0] / 2

        if ramps is None or not on_one(i):
            return i
        for d in range(1, int(RAMP_SHIFT_M / step) + 1):
            for j in (i - d, i + d):
                if (0 <= j < n and j not in taken and not (mouths is not None and mouths[side][j])
                        and not (blocked is not None and blocked[j]) and not on_one(j)):
                    ramp_moves["moved"] += 1
                    return j
        ramp_moves["left_out"] += 1
        return None

    # CAMs first: the outside of a qualifying curve has them instead of guide posts.
    either = np.fmax(limits, back)  # the higher of the two directions' limits, NaN only where both are
    limit = np.where(np.isfinite(either), either, DEFAULT_LIMIT_KMH)
    advisory = np.sqrt(127.0 * radius * (np.abs(superelevation) + CAM_SIDE_FRICTION))
    tight = (advisory <= limit - CAM_SPEED_DROP_KMH) & (advisory <= CAM_MAX_ADVISORY_KMH)
    cam_zone = {"L": np.zeros(n, bool), "R": np.zeros(n, bool)}
    cams = curves = 0
    # None on gravel: a bend partly on it counts only by its sealed part, which must qualify on its own (long
    # enough), and a marker whose place falls on the gravel isn't put up.
    tight &= ~gravel
    # Each bend on its own: an S-bend's two halves have their outsides on opposite sides.
    bends = [(i0, i1, True) for i0, i1 in _runs(tight & (k > 0))] + [(i0, i1, False) for i0, i1 in _runs(tight & (k < 0))]
    bends = [b for b in sorted(bends) if s[b[1]] - s[b[0]] >= CAM_MIN_CURVE_M]
    for bend, (i0, i1, turn_left) in enumerate(bends):
        side = "R" if turn_left else "L"  # turning left, the outside is on the right
        r_min = float(radius[i0:i1 + 1].min())
        gap = min(max(CAM_SPACING_FACTOR * _spacing(r_min, True), 12.0), 40.0)
        stations = _cam_stations(s, bends, bend, gap)
        idx = np.clip(np.searchsorted(s, stations), 0, n - 1)
        cam_zone[side][max(idx[0] - 1, 0):idx[-1] + 2] = True
        for i in np.unique(idx[~gravel[idx]]):
            if mouths is not None and mouths[side][i]:
                in_mouth["cams_left_out"] += 1
                continue
            if no_cams is not None and no_cams[i]:
                ruled_out += 1
                continue
            i = off_ramps(i, side, taken=idx, blocked=gravel | no_cams if no_cams is not None else gravel)
            if i is None:
                continue
            spot = stand(i, side, CAM_OFFSET_M, NEARER_M, CAM_BOARD[0], CAM_BOTTOM_M)
            if spot is None:
                continue
            e, nn, h, foot = spot
            builder.sign(e, nn, h, tangent[i], CAM_BOARD, CAM_BOTTOM_M,
                         front="cam_left" if turn_left else "cam_right",  # seen by forward traffic
                         back="cam_right" if turn_left else "cam_left",  # the same curve turns the other way
                         foot=foot)
            cams += 1
        curves += 1

    posts = {"L": 0, "R": 0}
    bollards = _bollards(s, k) if rules.bollards else None
    for side in ("L", "R") if rules.posts else ():
        # The spacing is checked at every station, so the posts close up as soon as a curve begins.
        last = s[0] + 5.0 - np.inf
        waiting = False
        for i in range(n):
            outside = (k[i] > 0) == (side == "R")
            if bollards is not None and not bollards[side][i]:
                continue
            apart = BOLLARD_GAP_M if bollards is not None else _spacing(float(radius[i]), outside, rules.post_straight_m)
            if s[i] < s[0] + 5.0 or s[i] - last < apart:
                continue
            if mouths is not None and mouths[side][i]:
                # Due in a side road's mouth: the post goes up at the first station past it.
                in_mouth["posts_moved"] += not waiting
                waiting = True
                continue
            waiting = False
            last = s[i]
            if rails[side][i] or cam_zone[side][i] or gravel[i] or (no_posts is not None and no_posts[i]):
                continue
            if kerbed(i, side):  # a kerbed town street has no guide posts
                kerb_posts[0] += 1
                continue
            spot = stand(i, side, post_offset(i, side), POST_NEARER_M, aside=None)
            if spot is None:
                continue
            e, nn, h, foot = spot
            h = foot if h - foot <= UNEVEN_M else h  # it goes down with the ground, not down a bridge's side
            # The forward traffic has a left-side post on its left (red) and a right-side one on its right (white).
            seen = (rules.post_left, rules.post_right)
            builder.guide_post(e, nn, h, tangent[i], *(seen if side == "L" else seen[::-1]), rules.post_height_m,
                               BOLLARD if rules.bollards else POST)
            posts[side] += 1

    signs = 0
    standing = {"L": [], "R": []}  # the stations of the signs put up on each side
    sign_posts = []  # (e, n) of each speed sign
    known_at, back_at = ~np.isnan(shown), ~np.isnan(shown_back)
    changes = [i for i in range(1, n) if known_at[i] and known_at[i - 1] and shown[i] != shown[i - 1]]
    back_changes = [i for i in range(1, n) if back_at[i] and back_at[i - 1] and shown_back[i] != shown_back[i - 1]]
    placements = [(i, "L", float(shown[i]), 1.0) for i in changes]  # forward traffic, entering the new zone
    placements += [(i - 1, "R", float(shown_back[i - 1]), -1.0) for i in back_changes]  # reverse traffic, the other way
    if rules.both_sides:
        placements += [(i, "R" if side == "L" else "L", value, facing) for i, side, value, facing in placements]
    first = int(np.searchsorted(s, s[0] + SIGN_FROM_START_M))
    last = int(np.searchsorted(s, s[-1] - SIGN_FROM_START_M))
    if 0 < first < n and np.isfinite(limits[first]):
        placements.append((first, "L", float(limits[first]), 1.0))
    if 0 < last < n and np.isfinite(back[last]):
        placements.append((last, "R", float(back[last]), -1.0))
    made_up = [(i, side, f"speed_{signed(value, rules)}", facing, rules.limit_board_m) for i, side, value, facing in placements
               if posted_signs.made_up_ok(i, int(facing), s, boards, complete)]
    real = [(b.station, b.side, f"{b.kind}_{b.value}", float(b.facing), b.size) for b in boards]
    for i, side, face, facing, board in made_up + real:
        if mouths is not None and mouths[side][i]:
            i = _clear_station(i, mouths[side])
            in_mouth["signs_moved"] += 1
        i = off_ramps(i, side)
        if i is None:
            continue
        standing[side].append(float(s[i]))
        spot = stand(i, side, SIGN_OFFSET_M, NEARER_M, rules.disc_m or board[0], SIGN_BOTTOM_M)
        e, nn, h, foot = spot if spot is not None else (*point(i, side, SIGN_OFFSET_M), None)
        sign_posts.append((float(e), float(nn)))
        if rules.disc_m:
            builder.disc(e, nn, h, tangent[i] * facing, rules.disc_m, SIGN_BOTTOM_M, face, foot=foot)
        else:
            builder.sign(e, nn, h, tangent[i] * facing, board, SIGN_BOTTOM_M, front=face,
                         back="metal", back_reflects=False, foot=foot)
        signs += 1
    flood_stats = _floodway_signs(floods, s, z, half, slope, tangent, mouths, standing, point, builder) if floods else None
    hump_signs = _hump_signs(humps, np.asarray(s, float), tangent, mouths, standing, point, builder)
    meshes = builder.meshes(frame)
    stats = {"guide_posts": posts, "cam_curves": curves, "cams": cams, "speed_signs": signs, "speed_limits": known,
             "sign_posts": sign_posts, "boards": builder.boards}
    if ground is not None:
        stats["steep"] = steep
    if posted is not None:
        stats["made_up_speed_signs"] = [(i, int(facing), int(face.removeprefix("speed_")))
                                        for i, _, face, facing, _ in made_up]
    if flood_stats is not None:
        stats["floodways"] = flood_stats
    if len(humps):
        stats["hump_signs"] = hump_signs
    if mouths is not None:
        stats["side_road_mouths"] = in_mouth
    if no_cams is not None:
        stats["cams_ruled_out"] = ruled_out
    if kerbs is not None:
        stats["kerbed"] = {"guide_posts_left_out": kerb_posts[0], "on_footpath": on_paths[0]}
    if ramps is not None:
        stats["off_pram_ramps"] = ramp_moves
    return meshes, stats, tex


def _floodway_signs(floods: list[int], s, z, half, slope, tangent, mouths, standing, point, builder) -> dict:
    """A depth gauge either side of the road at each floodway (station indices, in order), and a FLOODWAY sign ahead of
    each group of them for either way's traffic: those nearer each other than a sign's distance from both share one. A
    sign that would stand off the road's end is left out."""
    out = {"floodways": len(floods), "signs": 0, "gauges": 0}

    def put(i, side, facing, drawn, kind):
        clear = np.ones(len(s), bool) if mouths is None else ~mouths[side]
        for at in standing[side]:
            clear &= np.abs(s - at) >= SIGNS_APART_M
        if not clear.any():
            return
        i = _clear_station(i, ~clear)
        standing[side].append(float(s[i]))
        drawn(i, *point(i, side, SIGN_OFFSET_M), tangent[i] * facing)
        out[kind] += 1

    def gauge(i, e, n, h, along):
        low = min(z[i] - slope[side][i] * half[side][i] for side in "LR")
        builder.sign(e, n, h, along, GAUGE_BOARD, low - h, front="gauge", back="metal", back_reflects=False)

    def diamond(i, e, n, h, along):
        builder.diamond(e, n, h, along, FLOODWAY_SIDE_M, FLOODWAY_BOTTOM_M, "floodway")

    for i in floods:
        put(i, "L", 1.0, gauge, "gauges")
        put(i, "R", -1.0, gauge, "gauges")
    for k, i in enumerate(floods):
        if (k == 0 or s[i] - s[floods[k - 1]] > 2 * FLOODWAY_ADVANCE_M) and s[i] - s[0] >= FLOODWAY_ADVANCE_M:
            put(int(np.searchsorted(s, s[i] - FLOODWAY_ADVANCE_M)), "L", 1.0, diamond, "signs")
        if (k == len(floods) - 1 or s[floods[k + 1]] - s[i] > 2 * FLOODWAY_ADVANCE_M) and (
                s[-1] - s[i] >= FLOODWAY_ADVANCE_M):
            put(int(np.searchsorted(s, s[i] + FLOODWAY_ADVANCE_M)), "R", -1.0, diamond, "signs")
    return out


def _hump_signs(humps, s, tangent, mouths, standing, point, builder) -> int:
    """The road hump sign, with its advisory speed under it, at each of the stations `humps`, for either way's traffic on
    its left; how many. One moves along the road off a mouth or away from another sign, HUMP_MOVE_M at most, or is left
    out."""
    count = 0
    for at in humps:
        for side, facing in (("L", 1.0), ("R", -1.0)):
            clear = np.abs(s - at) <= HUMP_MOVE_M
            if mouths is not None:
                clear &= ~mouths[side]
            for other in standing[side]:
                clear &= np.abs(s - other) >= SIGNS_APART_M
            if not clear.any():
                continue
            i = _clear_station(int(np.argmin(np.abs(s - at))), ~clear)
            standing[side].append(float(s[i]))
            e, n, h = point(i, side, SIGN_OFFSET_M)
            along = tangent[i] * facing
            builder.sign(e, n, h, along, HUMP_ADVISORY, SIGN_BOTTOM_M, front="hump_speed", back="metal",
                         back_reflects=False)
            builder.diamond(e, n, h, along, HUMP_SIDE_M, SIGN_BOTTOM_M + HUMP_ADVISORY[1] + 0.02, "hump")
            count += 1
    return count


def _cam_stations(s: np.ndarray, bends: list[tuple[int, int, bool]], bend: int, gap: float) -> np.ndarray:
    """Where along the road the markers of one of the `bends` (first and last station, and whether it turns left) go, `gap`
    metres apart: one before and one after the curve itself as well, so three are in view on the way in. Where the next
    bend is near, they end half a gap short of the middle between the two. Else each bend's stood among the other's: on
    the other side of the road and pointing the other way where it turns the other way (Schauinsland and Trollstigen, Dec
    2026), or a metre or two apart where it doesn't."""
    i0, i1, _ = bends[bend]
    start, end = s[i0] - gap, s[i1] + gap
    if bend:
        start = max(start, (s[bends[bend - 1][1]] + s[i0] + gap) / 2)
    if bend + 1 < len(bends):
        end = min(end, (s[i1] + s[bends[bend + 1][0]] - gap) / 2)
    if end - start < s[i1] - s[i0] + 2 * gap - 1e-6:  # no room for all
        fit = int(max(end - start, 0.0) / gap) + 1
        return np.linspace(start, end, min(fit, CAM_MAX)) if fit > 1 else np.array([(start + end) / 2])
    stations = np.arange(start, end + 0.1, gap)
    return stations if CAM_MIN <= len(stations) <= CAM_MAX else np.linspace(start, end, min(max(len(stations), CAM_MIN), CAM_MAX))


def _clear_station(i: int, blocked: np.ndarray) -> int:
    """The station nearest `i` that isn't `blocked` (`i` itself if nothing is clear)."""
    clear = np.flatnonzero(~blocked)
    return int(clear[np.argmin(np.abs(clear - i))]) if len(clear) else i


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    return list(zip(edges[::2], edges[1::2] - 1))


class _Builder:
    """Boxes and boards in region coordinates (e, n, h), packed into meshes under the vertex limit, one set of
    meshes per material."""

    def __init__(self, tex: Atlas):
        self.tex = tex
        self.boards = []  # (e, n, half its width) of each board, for what must stand clear of them
        # positions, normals, uvs, triangles
        self.parts = {m: ([], [], [], []) for m in (MATERIAL, REFLECTOR_MATERIAL, YELLOW_REFLECTOR_MATERIAL,
                                                RETRO_MATERIAL)}

    def _quad(self, corners, normal, cell, material=MATERIAL, *, diamond=False):
        """A quad over an atlas cell; `diamond`: over the square that stands on its corner in the cell, its corners
        given from the bottom one."""
        u0, v0, u1, v1 = self.tex.cells[cell]
        um, vm = (u0 + u1) / 2, (v0 + v1) / 2
        pos, nrm, uv, tri = self.parts[material]
        i = len(pos)
        pos.extend(corners)
        nrm.extend([normal] * 4)
        # Bottom left, bottom right, top right, top left; or the bottom, right, top and left corners.
        uv.extend([(um, v1), (u1, vm), (um, v0), (u0, vm)] if diamond else [(u0, v1), (u1, v1), (u1, v0), (u0, v0)])
        tri.extend([(i, i + 1, i + 2), (i, i + 2, i + 3)])

    def _box(self, e, n, h0, h1, along, w, d, faces, materials=(MATERIAL, MATERIAL)):
        """A box standing on (e, n) from h0 to h1, `w` across the road and `d` along it. `faces` are atlas cells:
        (the side seen by traffic travelling along `along`, the side seen by traffic travelling against it, the
        other two sides); `materials` are the first two faces' materials (the other two sides are `MATERIAL`)."""
        a = np.array([along[0], along[1], 0.0])
        x = np.array([-along[1], along[0], 0.0])  # across
        c = np.array([e, n, 0.0])
        lo, hi = np.array([0, 0, h0]), np.array([0, 0, h1])
        hw, hd = x * w / 2, a * d / 2
        seen_along, seen_against, side_cell = faces
        # Traffic travelling along `along` sees the face that points back at it (-along), and vice versa.
        self._quad([c - hd + hw + lo, c - hd - hw + lo, c - hd - hw + hi, c - hd + hw + hi], -a, seen_along,
                   materials[0])
        self._quad([c + hd - hw + lo, c + hd + hw + lo, c + hd + hw + hi, c + hd - hw + hi], a, seen_against,
                   materials[1])
        self._quad([c - hd - hw + lo, c + hd - hw + lo, c + hd - hw + hi, c - hd - hw + hi], -x, side_cell)
        self._quad([c + hd + hw + lo, c - hd + hw + lo, c - hd + hw + hi, c + hd + hw + hi], x, side_cell)

    def guide_post(self, e, n, h, along, front, back, height=GUIDE_POST_HEIGHT_M, sizes=POST):
        """A post with a reflector on each face: `front` (the face's atlas cell and its reflector's) seen by the traffic
        coming along `along`, `back` by the other way. `sizes`: POST or BOLLARD."""
        across, deep, wide, tall, below = sizes
        self._box(e, n, h - 0.3, h + height, along, across, deep, (front[0], back[0], "white"))
        a = np.array([along[0], along[1], 0.0])
        x = np.array([-along[1], along[0], 0.0]) * wide / 2
        top = h + height - below
        lo, hi = np.array([0, 0, top - tall]), np.array([0, 0, top])
        for facing, (_, cell) in ((-1.0, front), (1.0, back)):
            c = np.array([e, n, 0.0]) + a * facing * (deep / 2 + REFLECTOR_GAP_M)
            sx = x * -facing  # bottom left first, seen from the side the face points to (as _box's faces)
            self._quad([c + sx + lo, c - sx + lo, c - sx + hi, c + sx + hi], a * facing, cell,
                       YELLOW_REFLECTOR_MATERIAL if cell == "reflector_yellow" else REFLECTOR_MATERIAL)

    def sign(self, e, n, h, along, board, bottom, front, back, back_reflects=True, foot=None):
        """A board on a post, its face towards the traffic coming along `along`, and `back` behind it. The face is
        retroreflective, and so is the back when it's a face too (a CAM's): then that's a second board, on the post's other
        side. One board alone had the post in front of its back, over half the arrow (Dec 2026). `foot`: the ground under
        it, where that's lower than `h`."""
        w, hgt = board
        self.boards.append((float(e), float(n), w / 2))
        self._box(e, n, min(h, h if foot is None else foot) - 0.4, h + bottom + hgt * 0.5, along, POST_R * 2, POST_R * 2, ("metal", "metal", "metal"))
        self._box(e - along[0] * 0.05, n - along[1] * 0.05, h + bottom, h + bottom + hgt, along, w, 0.02,
                  (front, "metal" if back_reflects else back, "metal"), (RETRO_MATERIAL, MATERIAL))
        if back_reflects:
            self._box(e + along[0] * 0.05, n + along[1] * 0.05, h + bottom, h + bottom + hgt, along, w, 0.02,
                      ("metal", back, "metal"), (MATERIAL, RETRO_MATERIAL))

    def diamond(self, e, n, h, along, side, bottom, front):
        """A square board on its corner, on a post, its face towards the traffic coming along `along`."""
        r = side / np.sqrt(2.0)
        self._box(e, n, h - 0.4, h + bottom + r, along, POST_R * 2, POST_R * 2, ("metal", "metal", "metal"))
        a = np.array([along[0], along[1], 0.0])
        x = np.array([-along[1], along[0], 0.0]) * r  # to the left of the traffic that reads it
        up = np.array([0.0, 0.0, r])
        for facing, cell, material in ((-1.0, front, RETRO_MATERIAL), (1.0, "metal", MATERIAL)):
            c = np.array([e, n, h + bottom + r]) + a * (facing * 0.005 - POST_R - 0.01)
            right = x * facing
            self._quad([c - up, c + right, c + up, c - right], a * facing, cell, material, diamond=True)

    def disc(self, e, n, h, along, across, bottom, front, foot=None):
        """A round board on a post, its face towards the traffic coming along `along`: DISC_SIDES sides, cut into quads
        across it, over the round face that fills its atlas cell. `foot` as in `sign`."""
        r = across / 2
        self.boards.append((float(e), float(n), r))
        self._box(e, n, min(h, h if foot is None else foot) - 0.4, h + bottom + r, along, POST_R * 2, POST_R * 2, ("metal", "metal", "metal"))
        a = np.array([along[0], along[1], 0.0])
        x = np.array([-along[1], along[0], 0.0])  # to the left of the traffic that reads it
        turn = np.arange(DISC_SIDES) * 2 * np.pi / DISC_SIDES
        flat = np.column_stack([np.cos(turn), np.sin(turn)])  # as its reader sees it: right, up
        for facing, cell, material in ((-1.0, front, RETRO_MATERIAL), (1.0, "metal", MATERIAL)):
            c = np.array([e, n, h + bottom + r]) + a * (facing * 0.005 - POST_R - 0.01)
            u0, v0, u1, v1 = self.tex.cells[cell]
            pos, nrm, uv, tri = self.parts[material]
            for k in range(DISC_SIDES // 2 - 1):
                i = len(pos)
                for right, up in flat[[k, k + 1, DISC_SIDES - 2 - k, DISC_SIDES - 1 - k]]:
                    pos.append(c + x * (facing * right * r) + np.array([0.0, 0.0, up * r]))
                    uv.append(((u0 + u1) / 2 + right * (u1 - u0) / 2, (v0 + v1) / 2 - up * (v1 - v0) / 2))
                nrm.extend([a * facing] * 4)
                tri.extend([(i, i + 1, i + 2), (i, i + 2, i + 3)])

    def meshes(self, frame: LocalFrame) -> list[Mesh]:
        out = []
        for material, (pos, nrm, uv, tri) in self.parts.items():
            if not pos:
                continue
            pos = np.array(pos, dtype=float)
            nrm = np.array(nrm, dtype=float)
            uv = np.array(uv, dtype=float)
            tri = np.array(tri, dtype=np.int64)
            ac = frame.to_ac(pos[:, 0], pos[:, 1], pos[:, 2])
            ac_n = np.column_stack([nrm[:, 0], nrm[:, 2], Z_SIGN * nrm[:, 1]])
            p0, p1, p2 = ac[tri[:, 0]], ac[tri[:, 1]], ac[tri[:, 2]]
            outward = (np.cross(p1 - p0, p2 - p0) * ac_n[tri].mean(axis=1)).sum(axis=1) >= 0
            tri = np.where(outward[:, None], tri, tri[:, [0, 2, 1]])
            per = (MAX_VERTICES // 4) * 4  # quads never straddle two meshes
            for start in range(0, len(ac), per):
                sel = slice(start, start + per)
                t = tri[(tri[:, 0] >= start) & (tri[:, 0] < start + per)] - start
                out.append(Mesh(f"FURNITURE_{len(out)}", material, ac[sel].astype(np.float32),
                                ac_n[sel].astype(np.float32), uv[sel].astype(np.float32), t))
        return out
