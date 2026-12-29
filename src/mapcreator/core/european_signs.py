"""The regulatory signs of Europe (`core.signs` has Australia's, and puts either up).

They follow the Vienna Convention on Road Signs and Signals of 1968, annex 1, as nearly every country there does, each with
its own shade and lettering:
- **Give way** (B,1): a triangle, point down, white with a red border. British ones have GIVE WAY on them.
- **Stop** (B,2a): the same red octagon as anywhere.
- **No entry** (C,1a): a red disc with a white bar. **No left turn, no right turn, no U-turn** (C,11 and C,12): white discs
  in a red ring, with a black arrow and a red bar. None has a board behind it, or words.
- **One way** (E,3a): blue, with a white arrow the way the traffic goes.
- **Pedestrian crossing** (E,12a): blue, with a dark figure on a white triangle. Britain has none; its zebra crossings have
  a yellow globe on a banded post (`core.zebra_marks`).
- **A railway ahead** (A,25 and A,26): a white triangle, point up, with a red border and a black gate, or an engine where
  the crossing has none. At the crossing, a white cross with red edges (A,28).

0.6 m is the usual size of a disc on an ordinary road in Switzerland, Austria and Britain; the others are to match it. The
artwork is ours, from what the Convention says and shows.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

BRITISH, EUROPEAN = "british", "european"  # `road_rules.RoadRules.signs`
BLUE = (0, 84, 160)
DISC_SIDES = 24
WARNING_M = 0.9  # a warning triangle's side

# As `signs.FACES` and `signs.CELLS`.
FACES = {
    "stop": ("stop", 0.75, 0.75, "octagon"),
    "give_way": ("give_way", 0.9, 0.9 * math.sqrt(3) / 2, "triangle"),
    "one_way": ("one_way_R", 0.9, 0.3, "rect"),
    "no_entry": ("no_entry", 0.6, 0.6, "disc"),
    "pedestrian_crossing": ("pedestrian_crossing", 0.6, 0.6, "rect"),
    "no_left_turn": ("no_left_turn", 0.6, 0.6, "disc"),
    "no_right_turn": ("no_right_turn", 0.6, 0.6, "disc"),
    "no_u_turn": ("no_u_turn", 0.6, 0.6, "disc"),
}
CELLS = {
    "galv": (0, 0, 64, 64), "back": (64, 0, 64, 64), "paint": (128, 0, 64, 64), "black": (192, 0, 64, 64),
    "stop": (0, 64, 128, 128), "give_way": (128, 64, 128, 111), "pedestrian_crossing": (256, 64, 128, 128),
    "no_entry": (384, 64, 128, 128), "one_way_R": (0, 192, 384, 128), "one_way_L": (0, 320, 384, 128),
    "no_left_turn": (384, 192, 128, 128), "no_right_turn": (384, 320, 128, 128), "no_u_turn": (256, 0, 64, 64),
}


def is_one(look: str) -> bool:
    """Whether a country's signs (`road_rules.RoadRules.signs`) are these."""
    return look in (BRITISH, EUROPEAN)


def disc(w: float, h: float) -> np.ndarray:
    a = 2 * np.pi * (np.arange(DISC_SIDES) + 0.5) / DISC_SIDES
    return np.column_stack([w / 2 * np.cos(a), h / 2 * np.sin(a)])


def draw(image: Image.Image, scale: int) -> None:
    """These faces onto `core.signs`' atlas, in place of its own there, at `scale` times its size. STOP, the triangle and
    the plain cells are that atlas's."""
    from mapcreator.core import signals, signs

    d = ImageDraw.Draw(image)

    def box(name):
        x, y, w, h = CELLS[name]
        return x * scale, y * scale, (x + w) * scale, (y + h) * scale

    # NO ENTRY: a red disc with a white bar, and a thin white rim.
    x0, y0, x1, y1 = box("no_entry")
    w = x1 - x0
    d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=signs.WHITE)
    m = 0.02 * w
    d.ellipse([x0 + m, y0 + m, x1 - m, y1 - m], fill=signs.RED)
    d.rectangle([x0 + 0.15 * w, y0 + 0.4 * w, x1 - 0.15 * w, y1 - 0.4 * w], fill=signs.WHITE)
    # A pedestrian crossing: blue, our own walking figure on a white triangle over black stripes.
    x0, y0, x1, y1 = box("pedestrian_crossing")
    w = x1 - x0
    d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=signs.WHITE)
    m = 0.02 * w
    d.rectangle([x0 + m, y0 + m, x1 - 1 - m, y1 - 1 - m], fill=BLUE)
    d.polygon([(x0 + 0.5 * w, y0 + 0.1 * w), (x0 + 0.92 * w, y0 + 0.86 * w), (x0 + 0.08 * w, y0 + 0.86 * w)], fill=signs.WHITE)
    for k in range(5):
        sx = x0 + (0.19 + 0.135 * k) * w
        d.rectangle([sx, y0 + 0.77 * w, sx + 0.075 * w, y0 + 0.83 * w], fill=signs.BLACK)
    signals._figure(d, (x0 + 0.37 * w, y0 + 0.28 * w, x1 - 0.37 * w, y0 + 0.76 * w), True, signs.BLACK)
    # ONE WAY: blue, a white arrow; one each way.
    for name, right in (("one_way_R", True), ("one_way_L", False)):
        x0, y0, x1, y1 = box(name)
        w, h = x1 - x0, y1 - y0
        d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=signs.WHITE)
        m = 0.03 * h
        d.rectangle([x0 + m, y0 + m, x1 - 1 - m, y1 - 1 - m], fill=BLUE)
        arrow = [(0.08, 0.4), (0.7, 0.4), (0.7, 0.16), (0.93, 0.5), (0.7, 0.84), (0.7, 0.6), (0.08, 0.6)]
        d.polygon([(x0 + (u if right else 1 - u) * w, y0 + v * h) for u, v in arrow], fill=signs.WHITE)
    for name in signs.BAN_KINDS:
        signs.ban_face(d, box(name), name, board=False)


def warning() -> np.ndarray:
    """A warning sign's outline: a triangle, point up."""
    h = WARNING_M * math.sqrt(3) / 2
    return np.array([[-WARNING_M / 2, -h / 2], [WARNING_M / 2, -h / 2], [0.0, h / 2]])


def ahead_face(d: ImageDraw.ImageDraw, cell, gates: bool) -> None:
    """The warning of a railway crossing, with gates or without, over the whole of a cell as wide and tall as it is."""
    from mapcreator.core import signs

    x0, y0, x1, y1 = cell
    w, h = x1 - x0, y1 - y0
    d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=signs.RED)
    cx, cy = x0 + 0.5 * w, y0 + 2 * h / 3
    d.polygon([(cx, cy - 0.44 * h), (cx + 0.33 * w, cy + 0.22 * h), (cx - 0.33 * w, cy + 0.22 * h)], fill=signs.WHITE)

    def part(a, b, u, v):  # a black block, in shares of the width from the middle of the triangle's foot
        foot = y0 + 0.83 * h
        d.rectangle([cx + a * w, foot - v * w, cx + b * w, foot - u * w], fill=signs.BLACK)

    if gates:
        for k in range(4):
            part(-0.165 + 0.1 * k, -0.135 + 0.1 * k, 0.0, 0.2)
        for low in (0.05, 0.13):
            part(-0.19, 0.19, low, low + 0.025)
        return
    part(-0.17, 0.08, 0.05, 0.13)  # the boiler, the cab, its roof, the funnel and the wheels
    part(0.06, 0.17, 0.05, 0.2)
    part(0.045, 0.185, 0.2, 0.22)
    part(-0.14, -0.105, 0.12, 0.18)
    for at, r in ((-0.12, 0.03), (-0.045, 0.03), (0.1, 0.045)):
        d.ellipse([cx + (at - r) * w, y0 + 0.83 * h - 2 * r * w, cx + (at + r) * w, y0 + 0.83 * h], fill=signs.BLACK)
