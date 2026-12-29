"""The season a BeamNG.drive level is made in.

The game has no seasons: the only thing of the kind that a player sees or picks is a level's date, which moves its sun. So a level
is drawn in one season, and carries that season's date. What changes is what the ordinary track changes by the game's date, from
the same rules: the colour of the grass (`core.grass_year`), the snow on high ground, roofs and hills (`core.snow`), and the
leaves of the trees that turn (`treefx.DECIDUOUS`), which stand bare in winter here. The snow lies as high as in that month, with
one edge between two states of it at each height, and the road is cleared, as on the ordinary track.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import date
from enum import StrEnum

import numpy as np
from PIL import Image, ImageDraw

from mapcreator.core import snow, sprites, street_models, textures, treefx
from mapcreator.core.beamng import formats, from_ac
from mapcreator.core.scene import Mesh


class Season(StrEnum):
    SUMMER, AUTUMN, WINTER, SPRING = "summer", "autumn", "winter", "spring"


# The day each is drawn as: midsummer, as every track is built; the days when the leaves have turned (`treefx.AUTUMN_LUT`); one
# of the two months with the most snow; and green again.
DAYS = {Season.SUMMER: date(2026, 1, 15), Season.AUTUMN: date(2026, 5, 1), Season.WINTER: date(2026, 7, 15),
        Season.SPRING: date(2026, 10, 15)}
NORTH = {Season.SUMMER: date(2026, 7, 15), Season.AUTUMN: date(2026, 11, 5), Season.WINTER: date(2026, 1, 15),
         Season.SPRING: date(2026, 5, 20)}  # north of the equator
# When the level starts, as the game counts a day: 0 at noon, so 0.9 is a bit past half past nine. Later in the short days.
STARTS = {Season.SUMMER: 0.9, Season.AUTUMN: 0.93, Season.WINTER: 0.95, Season.SPRING: 0.91}
TURNED, BARE, SNOWY = "turned", "bare", "snowy"  # what a tree's leaves can be, other than green
LEAVES = {Season.AUTUMN: TURNED, Season.WINTER: BARE}  # of the trees that turn


@dataclass(frozen=True)
class Look:
    """How a level looks in its season. `snow`: the height (m above the datum) each state of the ground starts from, with the
    ground's wander in it; none without snow. `h0`: the height of the level's own zero."""

    season: Season
    h0: float = 0.0
    snow: Mapping[int, int] = field(default_factory=dict)
    snowy_trees_m: float | None = None  # the height from which trees show some snow
    snowfall: bool = False  # what falls when a player asks for rain, and how cold it is
    north: bool = False  # of the equator

    @property
    def day(self) -> date:
        return (NORTH if self.north else DAYS)[self.season]

    def leaves(self, kind: str, at: np.ndarray) -> np.ndarray:
        """What the leaves of the trees of a kind are, by where they stand in the level; "" for green."""
        if kind in treefx.DECIDUOUS or self.snowy_trees_m is None:
            return np.full(len(at), LEAVES.get(self.season, "") if kind in treefx.DECIDUOUS else "")
        return np.where(at[:, 2] + self.h0 + snow.wander(at[:, 0], -at[:, 1]) >= self.snowy_trees_m, SNOWY, "")


def look(season: Season, line: snow.Line | None, h0: float, road: float, top: float, north: bool = False) -> Look:
    """A level's look in `season`: `line` is its snow line, `road` and `top` how high above the datum its road lies and
    its ground goes, and `north` whether it's north of the equator."""
    month = (NORTH if north else DAYS)[season].month - 1
    if line is None or line.heights[month] is None:
        return Look(season, h0, north=north)
    feet: dict[int, int] = {}
    for foot, states in sorted(line.bands(top + 3 * snow.WANDER_M).items()):
        if states[month] != (feet[max(feet)] if feet else snow.BARE):
            feet[foot] = states[month]
    trees_m, months = snow.tree_line(line)
    return Look(season, h0, feet, trees_m if months[month] else None, bool(feet) and road >= min(feet), north)


# -- the snow ------------------------------------------------------------------------------------

def states(at: Look, x: np.ndarray, y: np.ndarray, z: np.ndarray, slope: np.ndarray) -> np.ndarray:
    """The state of the ground (`snow.BARE` and on) on a grid of the level: at heights `z`, with a row for each of `y` and a
    column for each of `x`, and a `slope` that climbs that many metres in one."""
    feet = sorted(at.snow)
    if not feet or z.max() + at.h0 < feet[0] - 4 * snow.WANDER_M:
        return np.zeros(z.shape, np.uint8)
    band = np.searchsorted(feet, z + at.h0 + snow.wander_grid(x, -y), side="right")
    state = np.array([snow.BARE, *(at.snow[f] for f in feet)], np.uint8)[band]
    state[1 / np.hypot(1, slope) < snow.STEEP] = snow.BARE
    return state


def lying(at: Look, part: formats.Part, material: str, *, far: bool = False) -> list[tuple[formats.Part, int]]:
    """A part of a mesh as one piece for each state of the snow on it, and that state. `material`: our own name of what it's
    made of, which says if it takes any. `far`: cut along the snow's edges, its triangles being large, and not whole."""
    shares = snow.shares(material)
    if not at.snow or shares is None or not len(part.tri):
        return [(part, snow.BARE)]
    bands = {foot: (state,) for foot, state in at.snow.items()}
    ac = Mesh("", material, *(np.column_stack([v[:, 0], v[:, 2], -v[:, 1]]) for v in (part.pos, part.nrm)), part.uv, part.tri)
    out = []
    for m in (snow.split_far if far else snow.split_ground)(ac, at.h0, bands):
        foot = m.material.removeprefix(material).removeprefix(snow.SUFFIX)
        state = at.snow[int(foot)] if foot else snow.BARE
        out.append((replace(part, pos=from_ac(m.positions), nrm=from_ac(m.normals), uv=np.asarray(m.uvs, float), tri=np.asarray(m.triangles)),
                    state if shows(material, state) else snow.BARE))
    return out


def shows(material: str, state: int) -> bool:
    """Does snow in this state show on a material?"""
    shares = snow.shares(material)
    return state != snow.BARE and shares is not None and shares.get(state) != 0


def snowed(picture: Image.Image, material: str, state: int) -> Image.Image:
    """A material's picture with the snow of a state on it."""
    shares = snow.shares(material)
    if state not in shares:
        return snow.full()
    return snow.over(picture.convert("RGB"), shares[state], snow.AMBIENT, snow.DIFFUSE, fine=shares is snow.FOREST_SHARE)


# -- the leaves ----------------------------------------------------------------------------------

GOLD, RUSSET = (184.0, 148.0, 62.0), (146.0, 94.0, 52.0)  # planes, elms and poplars; oaks
TURN = 0.88  # how far a leaf has turned
TWIG = (96, 84, 74, 255)
SNOW_ON_LEAVES = 0.3  # how white the leaves of the trees above the snow line are


def leaves(name: str, picture: Image.Image, how: str) -> Image.Image:
    """The picture `name` of the trees' leaves (`plants.PICTURES`) as its trees have them: turned, gone, or under some snow."""
    if how == BARE:
        return _twigs(name, picture.size)
    rgba = np.asarray(picture.convert("RGBA"), float)
    rgb, light = rgba[..., :3], rgba[..., :3].mean(axis=-1, keepdims=True)
    if how == SNOWY:
        rgb = rgb + SNOW_ON_LEAVES * (np.array([232.0, 236.0, 242.0]) - rgb)
    else:
        green = rgb[..., 1] > rgb[..., 0]  # leaves are, and twigs aren't (`sprites.MIN_LEAF_GREEN`)
        h, w = green.shape
        mix = textures.tileable_noise((h, w), 1.0, 71)[..., None]
        to = np.array(GOLD) * mix + np.array(RUSSET) * (1 - mix)
        usual = np.ones_like(light)  # each cell's own mean: a dark green leaf turns as light as any
        for (x0, y0, x1, y1), _ in _cells(name):
            cell = slice(y0, y1), slice(x0, x1)
            mine = light[cell][green[cell] & (rgba[cell][..., 3] > 127)]
            usual[cell] = mine.mean() if len(mine) else 1.0
        turned = to * light / usual
        rgb = np.where(green[..., None], rgb + TURN * (turned - rgb), rgb)
    return Image.fromarray(np.dstack([np.clip(rgb, 0, 255), rgba[..., 3]]).round().astype(np.uint8), "RGBA")


def _cells(name: str) -> list[tuple[tuple[int, int, int, int], bool]]:
    """The cells of a picture of leaves, and whether each hangs from its top, or is a clump round its middle."""
    if name == "leaves":
        c = sprites.LEAF_CELL
        return [((x * c, y * c, (x + 1) * c, (y + 1) * c), True) for y in range(sprites.LEAF_GRID) for x in range(sprites.LEAF_GRID)]
    return [(box, False) for box in street_models.CELLS.values()]


def _twigs(name: str, size: tuple[int, int], seed: int = 73) -> Image.Image:
    """The same picture with nothing on its twigs, which fork as they go."""
    rng, ss = np.random.default_rng(seed), sprites.SUPERSAMPLE
    out = Image.new("RGBA", size, (0, 0, 0, 0))
    for (x0, y0, x1, y1), hanging in _cells(name):
        w, h = (x1 - x0) * ss, (y1 - y0) * ss
        im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d, reach = ImageDraw.Draw(im), min(w, h) * (0.62 if hanging else 0.36)

        def grow(x: float, y: float, way: float, long: float, thick: float, left: int) -> None:
            for _ in range(4):
                way += rng.normal(0, 0.16)
                nx, ny = x + math.cos(way) * long / 4, y + math.sin(way) * long / 4
                if not (0.03 * w < nx < 0.97 * w and 0.0 <= ny < 0.97 * h):
                    return
                shade = rng.uniform(0.85, 1.15)
                d.line([(x, y), (nx, ny)], fill=(*(int(v * shade) for v in TWIG[:3]), 255), width=max(round(thick * ss), 2))
                x, y = nx, ny
                if left:
                    grow(x, y, way + rng.choice([-1, 1]) * rng.uniform(0.35, 0.8), long * rng.uniform(0.45, 0.65), thick * 0.7, left - 1)

        for k in range(5 if hanging else 9):
            if hanging:
                grow(w * rng.uniform(0.42, 0.58), h * 0.02, math.pi / 2 + (k - 2) * 0.5 + rng.normal(0, 0.12), reach, 2.8, 2)
            else:
                grow(w / 2, h / 2, k * 2 * math.pi / 9 + rng.normal(0, 0.15), reach, 2.8, 2)
        out.paste(sprites._downsample(im, (x1 - x0, y1 - y0)), (x0, y0))
    return sprites.solid_fill(out)
