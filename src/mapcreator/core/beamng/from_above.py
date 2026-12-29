"""The land round a road, drawn as it looks from above: the picture BeamNG.drive's navigation lays under its roads, and those its
menus have of a level and of what there is to do in it.

It's made of the level itself: the ground in the mean colours of its materials, shaded by its heights with the sun in the
north-west as maps have it, then water, roads, roofs and trees. North is up.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy import ndimage

from mapcreator.core.beamng import ground

WATER = 70, 104, 128
SEALED, GRAVEL = (142, 143, 146), (178, 160, 132)
AMBER, CASING, START, FINISH = (255, 196, 40), (24, 24, 26), (46, 204, 90), (226, 58, 48)
TREE, SHADE = (54, 76, 42), (30, 40, 28)
SUN = np.array([-1, 1, 1.4]) / np.linalg.norm([-1, 1, 1.4])
RISE = 1.6  # the hills are shaded as if they were so many times as high
TREE_M = 2.6  # a tree's crown, from its middle, for one of ordinary size
LEAST_PX = 1.4  # the narrowest road
FINER = 2  # it's drawn so many times as large as it's wanted
NOTHING, FADE = (34, 38, 42), 0.04  # what's past the edge of the land, and how much of the land's width fades into that


@dataclass
class Land:
    grid: ground.Grid
    z: np.ndarray  # the height of what's seen, at every post
    layers: np.ndarray  # and what it's covered in, as an index into `colours`
    colours: np.ndarray  # red, green and blue, as they look on level ground
    roads: list[tuple[np.ndarray, float, bool]] = field(default_factory=list)  # x and y along it, its width, whether it's sealed
    trees: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # x, y and size
    roofs: np.ndarray = field(default_factory=lambda: np.zeros((0, 3, 3)))  # triangles
    roof_colours: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # one each


@dataclass
class Window:
    """What a picture shows: a piece of the land, as wide for its height as the picture is."""
    west: float
    south: float
    metres: float  # to one of the picture's dots
    size: tuple[int, int]  # in dots

    def dots(self, xy: np.ndarray, finer: int = 1) -> np.ndarray:
        """Where places are in the picture, in dots from its top left."""
        d = (np.asarray(xy, float)[..., :2] - (self.west, self.south)) / self.metres
        return np.stack([d[..., 0], self.size[1] - d[..., 1]], axis=-1) * finer


def around(xy: np.ndarray, size: tuple[int, int], least_m: float = 400.0, margin: float = 0.1, within: ground.Grid | None = None) -> Window:
    """A window with all of some places in it, at least `least_m` high, and as much of it as can be `within` the land."""
    lo, hi = np.asarray(xy)[:, :2].min(axis=0), np.asarray(xy)[:, :2].max(axis=0)
    metres = max(*((hi - lo) * (1 + 2 * margin) / size), least_m / size[1])
    corner, wide = (lo + hi) / 2 - np.array(size) * metres / 2, np.array(size) * metres
    if within is not None:
        first, last = np.array([within.x0, within.y0]), np.array([within.x0, within.y0]) + within.side - wide
        corner = np.where(last >= first, np.clip(corner, first, np.maximum(first, last)), corner)
    west, south = corner
    return Window(float(west), float(south), float(metres), size)


def whole(grid: ground.Grid, px: int) -> Window:
    return Window(grid.x0, grid.y0, grid.side / px, (px, px))


def drawn(land: Land, window: Window) -> Image.Image:
    """The land in a window, `FINER` times its size."""
    (w, h), m = window.size, window.metres
    x, y = window.west + (np.arange(w) + 0.5) * m, window.south + (np.arange(h) + 0.5) * m
    at = [np.clip(((v - v0) / land.grid.cell).astype(int), 0, land.grid.size - 1) for v, v0 in ((y, land.grid.y0), (x, land.grid.x0))]
    colour = land.colours[land.layers[np.ix_(*at)]]
    colour = np.stack([ndimage.uniform_filter(colour[..., k], 3) for k in range(3)], axis=-1)
    skip = max(1, int(m / land.grid.cell))  # a picture far coarser than the ground has the mean height of each of its dots
    z = ndimage.uniform_filter(land.z, skip) if skip > 1 else land.z
    rows, cols = np.meshgrid((y - land.grid.y0) / land.grid.cell, (x - land.grid.x0) / land.grid.cell, indexing="ij")
    z = ndimage.map_coordinates(z, [rows, cols], order=1, mode="nearest")
    dy, dx = np.gradient(z, m) if min(z.shape) > 1 else (np.zeros_like(z),) * 2
    up = np.stack([-dx * RISE, -dy * RISE, np.ones_like(dx)], axis=-1)
    lit = np.clip(up @ SUN / np.linalg.norm(up, axis=-1), 0, 1) / SUN[2]
    wet = (land.colours == WATER).all(axis=1)[land.layers[np.ix_(*at)]]
    colour = np.where(wet[..., None], colour, colour * (0.35 + 0.65 * lit[..., None]))
    im = Image.fromarray(np.clip(colour, 0, 255).astype(np.uint8)[::-1]).resize((w * FINER, h * FINER), Image.Resampling.BICUBIC)
    draw = ImageDraw.Draw(im)
    box = shapely.box(window.west, window.south, window.west + w * m, window.south + h * m)
    for sealed in (False, True):
        for xy, wide, _ in (r for r in land.roads if r[2] == sealed and shapely.intersects(shapely.LineString(r[0][:, :2]), box)):
            _line(draw, window.dots(xy, FINER), max(wide / m, LEAST_PX) * FINER, SEALED if sealed else GRAVEL)
    dots = window.dots(land.roofs, FINER)
    seen = ((dots.max(axis=1) > 0) & (dots.min(axis=1) < np.array(window.size) * FINER)).all(axis=1)
    for tri, rgb in zip(dots[seen], land.roof_colours[seen]):
        draw.polygon([tuple(p) for p in tri], fill=tuple(int(v) for v in rgb))
    if len(land.trees):
        dots, r = window.dots(land.trees, FINER), np.maximum(land.trees[:, 2] * TREE_M / m, 0.4) * FINER
        seen = ((dots > -r[:, None]) & (dots < np.array(window.size) * FINER + r[:, None])).all(axis=1)
        off = np.minimum(r, 0.35 * r + 0.5)
        for (px, py), rad, o in zip(dots[seen], r[seen], off[seen]):
            draw.ellipse((px - rad + o, py - rad + o, px + rad + o, py + rad + o), fill=SHADE)
        for (px, py), rad in zip(dots[seen], r[seen]):
            draw.ellipse((px - rad, py - rad, px + rad, py + rad), fill=TREE)
    off_x, off_y = (np.minimum(v - v0, v0 + land.grid.side - v) / (FADE * land.grid.side) for v, v0 in ((x, land.grid.x0), (y, land.grid.y0)))
    if min(off_x[0], off_x[-1], off_y[0], off_y[-1]) < -m / land.grid.side:
        there = Image.fromarray((np.clip(np.minimum(*np.meshgrid(off_x, off_y[::-1])), 0, 1) * 255).astype(np.uint8))
        im = Image.composite(im, Image.new("RGB", im.size, NOTHING), there.resize(im.size, Image.Resampling.BILINEAR))
    return im


def _line(draw: ImageDraw.ImageDraw, dots: np.ndarray, wide: float, colour) -> None:
    keep = np.concatenate([[True], np.hypot(*np.diff(dots, axis=0).T) > 0.5]) if len(dots) > 2 else np.ones(len(dots), bool)
    keep[-1] = True
    draw.line([tuple(p) for p in dots[keep]], fill=colour, width=max(1, round(wide)), joint="curve")


def marked(im: Image.Image, window: Window, lines: Sequence[np.ndarray] = (), start=None, finish=None, faces=None) -> Image.Image:
    """The picture of a `window` (`drawn`) with the roads to look at in amber, and a dot at a `start` and at a `finish`; or, for a
    place to start that `faces` a way, an arrow there. At the size it's wanted."""
    im, scale = im.copy(), window.size[1] / 600 * FINER
    ways = [shapely.LineString(window.dots(xy, FINER)).simplify(0.5) for xy in lines]
    for wide, colour in ((8, CASING), (5, AMBER)):
        over = Image.new("L", im.size)
        draw = ImageDraw.Draw(over)
        for part in shapely.get_parts(shapely.union_all([w.buffer(wide * scale / 2) for w in ways])):
            draw.polygon([tuple(p) for p in part.exterior.coords], fill=255)
            for hole in part.interiors:
                draw.polygon([tuple(p) for p in hole.coords], fill=0)
        im.paste(colour, (0, 0), over)
    draw = ImageDraw.Draw(im)
    for at, colour in ((finish, FINISH), (start, START)):
        if at is not None:
            (x, y), r = window.dots(at, FINER), 9 * scale
            if faces is None:
                draw.ellipse((x - r, y - r, x + r, y + r), fill=colour, outline="white", width=round(2.5 * scale))
            else:
                d = np.array([faces[0], -faces[1]]) / np.hypot(*np.asarray(faces)[:2])
                across = np.array([-d[1], d[0]])
                tip = [np.array([x, y]) + k * r * d + j * r * across for k, j in ((2.4, 0), (-1.6, 1.5), (-0.9, 0), (-1.6, -1.5))]
                draw.polygon([tuple(p) for p in tip], fill=colour, outline="white", width=round(2 * scale))
    return im.resize(window.size, Image.Resampling.LANCZOS)
