"""What's heard in a level when no engine is running: wind in the trees, a background, rivers, waves, and a town's hum.

None of it is a file of ours. The game has its sounds in banks that are loaded for every level, and a level only names them:
- `dynamicAudioEmitters/forestData.audioSFX.json`: the wind, which the game plays from the level's own trees near a listener, and the
  background that's heard everywhere. There's one of each for a kind of country (`country`).
- `dynamicAudioEmitters/ribbonData.audioSFX.json`: rivers, each as its two banks, point by point, and the sea's shore as such a
  river (`shores`). The game plays the two that are nearest, so a shore is as few as can be, and only where the route can hear it.
- `SFXSpace` objects: boxes over the built-up part of a town, in which the game plays distant traffic (`towns`).

The names were read in the game's own levels. Which country sounds like which is a choice by what they're called: Australia's dry
eucalypt woodland is taken for the Mediterranean's, and its wet forest and northern Europe's for a mixed forest.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import shapely
from scipy import ndimage

from mapcreator.core.beamng import formats, ground, persistent_id, water

FOLDER = "dynamicAudioEmitters"
FOREST, RIVERS = f"{FOLDER}/forestData.audioSFX.json", f"{FOLDER}/ribbonData.audioSFX.json"
WIND, BACKGROUND = "event:>Ambient>Wind>Wind_", "event:>Ambient>Roomtones>Roomtone_"
RIVER, WAVES = "event:>Ambient>Water>River", "event:>Ambient>Water>Waves"
TROPICAL, DESERT, DRY_WOODS, WET_WOODS, OPEN = "Tropical", "Desert_01", "Mediterranean_01", "ConiferousDeciduous_01", "ConiferousDeciduous_02"
BY_LOOK = (("savanna", TROPICAL), ("arid", DESERT), ("red_rock", DESERT))  # what a look of the ground's name begins with
DRY_TREES = ("euc_tall", "euc_spread", "euc_young", "euc_tall_rough", "euc_spread_rough", "wattle", "tea_tree", "she_oak_tree")
WET_SHARE = 0.25  # of the trees that are other than those, from which it's a wet forest
OPEN_PER_HA = 2.0  # fewer trees than this on each hectare beside the road is open country

TOWN = "Amb_WC_City"  # one the game always has
TOWN_CELL_M, TOWN_ROOFS, TOWN_LEAST = 200.0, 0.22, 3  # squares with so much of them under roofs, and so many side by side
TOWN_HIGH_M = 1000.0
_BANKS_M = 11.0  # the most between two pairs of a river's points
HEARD_M = 400.0  # the game plays nothing from further away
OPEN_SEA_M = 250.0  # there are waves where the water is twice as wide as this: not in a dock or a creek
SHORE_CELL_M, SHORE_WIDE_M, SHORE_LEAST_M = 8.0, 15.0, 100.0
COVE_M, ISLAND_M2 = 100.0, 20_000.0  # a shore is heard this far into a cove, and round an island of this size, not a rock
JOIN_M = 100.0  # and on past a creek's mouth as wide as this


def country(look: str, trees: Mapping[str, int], hectares: float) -> str:
    """The kind of country it sounds like, by the look of its ground and its `trees`, of each kind, on so many hectares."""
    for start, kind in BY_LOOK:
        if look.startswith(start):
            return kind
    count = sum(trees.values())
    if count < OPEN_PER_HA * hectares:
        return OPEN
    return WET_WOODS if sum(n for k, n in trees.items() if k not in DRY_TREES) >= WET_SHARE * count else DRY_WOODS


def forest(kind: str) -> str:
    return formats.lines([{
        "type": "meta", "version": 1, "mainEvent": WIND + kind, "nodeVisDrawRadius": 10, "nodeVisSphereRadius": 0.5, "showNodes": 0,
        "selectedRow": 0, "roomtoneEnabled": 1, "roomtoneEvent": BACKGROUND + kind, "roomtoneZ": 0}])


def shores(grid: ground.Grid, top: np.ndarray, sea: float, near: shapely.Geometry) -> list[np.ndarray]:
    """The lines where the ground (`top`, its height at each post) comes out of the open sea, in `near`."""
    skip = max(round(SHORE_CELL_M / grid.cell), 1)
    cell, edge = skip * grid.cell, int(np.ceil(2 * OPEN_SEA_M / (skip * grid.cell)))
    wet = np.pad(top[::skip, ::skip] < sea, edge, mode="edge")  # it goes on past the edge of the terrain
    steps = np.diff(np.pad(wet, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    (row, west), (_, east) = np.nonzero(steps > 0), np.nonzero(steps < 0)
    if not len(row):
        return []
    at = np.column_stack([west, row, east, row + 1]) - edge - 0.5
    x0, y0, x1, y1 = (at * cell + (grid.x0, grid.y0) * 2).T
    water_s = shapely.union_all(shapely.box(x0, y0, x1, y1))
    water_s = shapely.union_all([shapely.Polygon(p.exterior, [r for r in p.interiors if shapely.Polygon(r).area >= ISLAND_M2])
                                 for p in shapely.get_parts(water_s)])
    side = (len(top) - 1) * grid.cell
    where = shapely.intersection_all([near, water_s.buffer(-OPEN_SEA_M).buffer(OPEN_SEA_M + COVE_M),
                                      shapely.box(grid.x0, grid.y0, grid.x0 + side, grid.y0 + side)])
    lines = shapely.line_merge(shapely.intersection(shapely.boundary(water_s), where))
    joined = _joined([shapely.get_coordinates(line) for line in shapely.get_parts(shapely.simplify(lines, cell))])
    return [line for line in joined if np.hypot(*np.diff(line, axis=0).T).sum() >= SHORE_LEAST_M]


def _joined(lines: list[np.ndarray]) -> list[np.ndarray]:
    """Lines whose ends are near each other as one, the nearest first."""
    lines = [line for line in lines if len(line) > 1]
    while len(lines) > 1:
        ends = np.array([line[[0, -1]] for line in lines]).reshape(-1, 2)
        apart = np.hypot(*(ends[:, None] - ends[None]).transpose(2, 0, 1))
        of = np.arange(len(ends)) // 2
        apart[of[:, None] == of[None]] = np.inf
        a, b = np.unravel_index(apart.argmin(), apart.shape)
        if apart[a, b] > JOIN_M:
            break
        first, then = lines[a // 2], lines[b // 2]
        first, then = first if a % 2 else first[::-1], then[::-1] if b % 2 else then
        lines = [line for k, line in enumerate(lines) if k not in (a // 2, b // 2)] + [np.concatenate([first, then[int(apart[a, b] == 0):]])]
    return lines


def _ribbon(level: str, kind: str, name: str, line: np.ndarray, every: float, sound: str) -> dict:
    """A line of water (rows of x, y, z and its width) as the game has it: its two banks, in pairs of points."""
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line[:, :2], axis=0).T))])
    at = np.linspace(0, s[-1], max(int(np.ceil(s[-1] / every)), 1) + 1)
    line = np.column_stack([np.interp(at, s, line[:, k]) for k in range(4)])
    banks = water.outline(line).transpose(1, 0, 2).reshape(-1, 2)
    return {
        "persistantId": persistent_id(level, kind, name), "name": name,  # spelled as the game does
        "isEnabled": 1, "isAmbient": 0, "isUpRibbon": 1, "isTopActive": 1, "isQuadAndVolume": 0, "speed": 1,
        **{f"eventName{side}": sound for side in "AFBRL"},
        "nodes": [{"x": round(float(x), 2), "y": round(float(y), 2), "z": round(float(z), 2), "depth": 10}
                  for (x, y), z in zip(banks, np.repeat(line[:, 2], 2))]}


def waters(level: str, objects: Sequence[dict], shore: Sequence[np.ndarray] = (), sea: float = 0.0) -> str:
    """The rivers among a level's `objects` and the `shore` of its sea, a line each: a pond is quiet."""
    out = []
    for o in objects:
        if o["class"] != "River" or "flowMagnitudePhysics" not in o:
            continue
        out.append(_ribbon(level, "river", o["name"], np.array(o["nodes"], float), _BANKS_M, RIVER))
    out += [_ribbon(level, "shore", f"shore_{k + 1}", np.column_stack([xy, np.full((len(xy), 2), (sea, SHORE_WIDE_M))]), SHORE_WIDE_M, WAVES)
            for k, xy in enumerate(shore)]
    return formats.lines(out)


def towns(roofs: np.ndarray) -> list[dict]:
    """The boxes over a town's built-up part, from its `roofs`' triangles in level axes."""
    if not len(roofs):
        return []
    a, b, c = np.asarray(roofs, float)[:, :, :2].transpose(1, 0, 2)
    size = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]) / 2
    at = np.floor((a + b + c) / 3 / TOWN_CELL_M).astype(int)
    lo = at.min(axis=0)
    share = np.zeros(at.max(axis=0) - lo + 1)
    np.add.at(share, tuple((at - lo).T), size / TOWN_CELL_M**2)
    names, _ = ndimage.label(share >= TOWN_ROOFS)
    full, out = (names > 0) & (np.bincount(names.ravel())[names] >= TOWN_LEAST), []
    for i, row in enumerate(full):  # each run of them along y is one box
        ends = np.flatnonzero(np.diff(np.concatenate([[0], row.astype(int), [0]]))).reshape(-1, 2)
        for j, k in ends:
            middle = (np.array([i + 0.5, (j + k) / 2]) + lo) * TOWN_CELL_M
            out.append({"class": "SFXSpace", "name": f"town_{len(out) + 1}", "position": formats.rounded([*middle, 0.0]),
                        "rotationMatrix": formats.turned(0), "scale": [TOWN_CELL_M, float((k - j) * TOWN_CELL_M), TOWN_HIGH_M],
                        "soundAmbience": TOWN})
    return out

