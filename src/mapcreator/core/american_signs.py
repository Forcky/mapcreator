"""The United States' and Canada's regulatory signs (`core.signs` has Australia's, and puts any of them up).

Australia's are close to them, so only what differs is drawn here, after the federal manual, the Manual on Uniform Traffic
Control Devices (MUTCD; tables 2B-1 of the 2009 edition and 2C-1 of the 11th, read 29 Dec 2026), at its sizes for a road
with one lane each way:
- **STOP** (R1-1), 0.76 m, and **ONE WAY** (R6-1), 0.91 by 0.3 m, as Australia's.
- **YIELD** (R1-2): a triangle, point down, 0.91 m a side, white with a wide red border and YIELD in red.
- **DO NOT ENTER** (R5-1): a red disc with a white bar on a white board, 0.76 m square, its words above and below the bar.
- **No left turn, no right turn, no U-turn** (R3-2, R3-1, R3-4): Australia's boards, 0.61 m.
- **Pedestrian crossing** (W11-2): a yellow diamond with a black border and a black figure, 0.76 m a side. The manual allows
  a greener yellow as well.
- **A railway ahead** (W10-1): a yellow disc with a black border, a black cross and an R either side, 0.91 m. At the
  crossing, RAILROAD CROSSING on a white cross.

**Canada's** (its own manual, the MUTCDC, isn't free to read; from Québec's page of regulatory signs, 29 Dec 2026, and memory)
say as much without words, for its two languages:
- **STOP** (RA-1) alone has one, and in Québec it's ARRÊT.
- **Yield** (RA-2), **no entry** (RB-23) and **one way** (RB-21), 0.9 by 0.3 m, have none.
- **Pedestrian crossing** (RA-4): Australia's, a black figure on a white board, 0.6 by 0.75 m.
- **Railways:** a white cross with a red edge, and Australia's yellow diamond before it.

The artwork is ours, from what the manuals say.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

AMERICAN, CANADIAN, QUEBEC = "american", "canadian", "quebec"  # `road_rules.RoadRules.signs`
YELLOW = (250, 206, 0)
RAILROAD_M = 0.91  # across the disc that warns of a railway

# As `signs.FACES`; its cells are Australia's.
FACES = {
    "stop": ("stop", 0.76, 0.76, "octagon"),
    "give_way": ("give_way", 0.91, 0.91 * math.sqrt(3) / 2, "triangle"),
    "one_way": ("one_way_R", 0.91, 0.3, "rect"),
    "no_entry": ("no_entry", 0.76, 0.76, "rect"),
    "pedestrian_crossing": ("pedestrian_crossing", 0.76 * math.sqrt(2), 0.76 * math.sqrt(2), "diamond"),
    "no_left_turn": ("no_left_turn", 0.61, 0.61, "rect"),
    "no_right_turn": ("no_right_turn", 0.61, 0.61, "rect"),
    "no_u_turn": ("no_u_turn", 0.61, 0.61, "rect"),
}

CANADA = FACES | {
    "one_way": ("one_way_R", 0.9, 0.3, "rect"),
    "pedestrian_crossing": ("pedestrian_crossing", 0.6, 0.75, "rect"),
    "no_left_turn": ("no_left_turn", 0.6, 0.6, "rect"),
    "no_right_turn": ("no_right_turn", 0.6, 0.6, "rect"),
    "no_u_turn": ("no_u_turn", 0.6, 0.6, "rect"),
}


def is_one(look: str) -> bool:
    """Whether a country's signs are these."""
    return look in (AMERICAN, CANADIAN, QUEBEC)


def faces(look: str) -> dict:
    return FACES if look == AMERICAN else CANADA


def diamond(w: float, h: float) -> np.ndarray:
    return np.array([[0.0, -h / 2], [w / 2, 0.0], [0.0, h / 2], [-w / 2, 0.0]])


def draw(image: Image.Image, box, look: str = AMERICAN) -> None:
    """These faces onto `core.signs`' atlas, over Australia's. `box(name)`: where a face's cell is, in pixels."""
    from mapcreator.core import signals, signs

    d = ImageDraw.Draw(image)
    x0, y0, x1, y1 = box("give_way")
    w, h = x1 - x0, y1 - y0
    d.polygon([(x0 + 0.17 * w, y0 + 0.1 * h), (x1 - 0.17 * w, y0 + 0.1 * h), (x0 + 0.5 * w, y0 + 0.76 * h)], fill=signs.WHITE)
    if look == AMERICAN:
        signs._text(d, (x0 + 0.29 * w, y0 + 0.17 * h, x1 - 0.29 * w, y0 + 0.33 * h), "YIELD", signs.RED)

    x0, y0, x1, y1 = box("no_entry")
    w, h = x1 - x0, y1 - y0
    d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=signs.WHITE)
    cx, cy, r = (x0 + x1) / 2, (y0 + y1) / 2, 0.47 * w
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=signs.RED)
    d.rectangle([cx - 0.78 * r, cy - 0.17 * r, cx + 0.78 * r, cy + 0.17 * r], fill=signs.WHITE)
    if look != AMERICAN:
        _canadian(d, box, look)
        return
    signs._text(d, (cx - 0.58 * r, cy - 0.66 * r, cx + 0.58 * r, cy - 0.32 * r), "DO NOT", signs.WHITE)
    signs._text(d, (cx - 0.5 * r, cy + 0.32 * r, cx + 0.5 * r, cy + 0.66 * r), "ENTER", signs.WHITE)

    x0, y0, x1, y1 = box("pedestrian_crossing")
    w, h = x1 - x0, y1 - y0
    d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=YELLOW)
    for inset, colour in ((0.045, signs.BLACK), (0.075, YELLOW)):
        d.polygon([(x0 + w / 2 + x * w * (1 - 2 * inset), y0 + h / 2 + y * h * (1 - 2 * inset))
                   for x, y in ((0, -0.5), (0.5, 0), (0, 0.5), (-0.5, 0))], fill=colour)
    signals._figure(d, (x0 + 0.33 * w, y0 + 0.2 * h, x1 - 0.33 * w, y0 + 0.8 * h), True, signs.BLACK)


def _canadian(d: ImageDraw.ImageDraw, box, look: str) -> None:
    from mapcreator.core import signs

    for name, right in (("one_way_R", 1.0), ("one_way_L", -1.0)):
        x0, y0, x1, y1 = box(name)
        w, h, cx, cy = x1 - x0, y1 - y0, (x0 + x1) / 2, (y0 + y1) / 2
        d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=signs.BLACK)
        d.polygon([(cx + right * x * w, cy + y * h) for x, y in (
            (-0.42, -0.1), (0.2, -0.1), (0.2, -0.32), (0.43, 0.0), (0.2, 0.32), (0.2, 0.1), (-0.42, 0.1))], fill=signs.WHITE)
    if look == QUEBEC:
        x0, y0, x1, y1 = box("stop")
        w, h = x1 - x0, y1 - y0
        d.rectangle([x0 + 0.08 * w, y0 + 0.3 * h, x1 - 0.08 * w, y1 - 0.3 * h], fill=signs.RED)
        signs._text(d, (x0 + 0.1 * w, y0 + 0.31 * h, x1 - 0.1 * w, y0 + 0.65 * h), "ARRÊT", signs.WHITE)


def railroad_face(d: ImageDraw.ImageDraw, cell) -> None:
    from mapcreator.core import signs

    x0, y0, x1, y1 = cell
    w, cx, cy = x1 - x0, (x0 + x1) / 2, (y0 + y1) / 2
    d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=YELLOW)
    d.ellipse([x0 + 0.02 * w, y0 + 0.02 * w, x1 - 0.02 * w, y1 - 0.02 * w], outline=signs.BLACK, width=max(round(0.025 * w), 1))
    q, thick = 0.47 * math.sqrt(0.5) * w, 0.045 * w
    for turn in (1, -1):
        d.polygon([(cx + (x * q + a * thick) * turn, cy + x * q - a * thick) for x, a in ((-1, 1), (1, 1), (1, -1), (-1, -1))],
                  fill=signs.BLACK)
    for side in (-1, 1):
        signs._text(d, (cx + side * 0.29 * w - 0.1 * w, cy - 0.12 * w, cx + side * 0.29 * w + 0.1 * w, cy + 0.12 * w), "R",
                    signs.BLACK)
