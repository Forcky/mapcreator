"""What's heard in a level when no engine is running: wind in the trees, a background, rivers, and a town's hum.

None of it is a file of ours. The game has its sounds in banks that are loaded for every level, and a level only names them:
- `dynamicAudioEmitters/forestData.audioSFX.json`: the wind, which the game plays from the level's own trees near a listener, and the
  background that's heard everywhere. There's one of each for a kind of country (`country`).
- `dynamicAudioEmitters/ribbonData.audioSFX.json`: rivers, each as its two banks, point by point (`rivers`).
- `SFXSpace` objects: boxes over the built-up part of a town, in which the game plays distant traffic (`towns`).

The names were read in the game's own levels. Which country sounds like which is a choice by what they're called: Australia's dry
eucalypt woodland is taken for the Mediterranean's, and its wet forest and northern Europe's for a mixed forest.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from scipy import ndimage

from mapcreator.core.beamng import formats, persistent_id, water

FOLDER = "dynamicAudioEmitters"
FOREST, RIVERS = f"{FOLDER}/forestData.audioSFX.json", f"{FOLDER}/ribbonData.audioSFX.json"
WIND, BACKGROUND, RIVER = "event:>Ambient>Wind>Wind_", "event:>Ambient>Roomtones>Roomtone_", "event:>Ambient>Water>River"
TROPICAL, DESERT, DRY_WOODS, WET_WOODS, OPEN = "Tropical", "Desert_01", "Mediterranean_01", "ConiferousDeciduous_01", "ConiferousDeciduous_02"
BY_LOOK = (("savanna", TROPICAL), ("arid", DESERT), ("red_rock", DESERT))  # what a look of the ground's name begins with
DRY_TREES = ("euc_tall", "euc_spread", "euc_young", "euc_tall_rough", "euc_spread_rough", "wattle", "tea_tree", "she_oak_tree")
WET_SHARE = 0.25  # of the trees that are other than those, from which it's a wet forest
OPEN_PER_HA = 2.0  # fewer trees than this on each hectare beside the road is open country

TOWN = "Amb_WC_City"  # one the game always has
TOWN_CELL_M, TOWN_ROOFS, TOWN_LEAST = 200.0, 0.22, 3  # squares with so much of them under roofs, and so many side by side
TOWN_HIGH_M = 1000.0
_BANKS_M = 11.0  # the most between two pairs of a river's points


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


def rivers(level: str, objects: Sequence[dict]) -> str:
    """The rivers among a level's `objects`, a line each: a pond is quiet."""
    out = []
    for o in objects:
        if o["class"] != "River" or "flowMagnitudePhysics" not in o:
            continue
        n = np.array(o["nodes"], float)
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(n[:, :2], axis=0).T))])
        at = np.linspace(0, s[-1], max(int(np.ceil(s[-1] / _BANKS_M)), 1) + 1)
        line = np.column_stack([np.interp(at, s, n[:, k]) for k in range(4)])
        banks = water.outline(line).transpose(1, 0, 2).reshape(-1, 2)
        out.append({
            "persistantId": persistent_id(level, "river", o["name"]), "name": o["name"],  # spelled as the game does
            "isEnabled": 1, "isAmbient": 0, "isUpRibbon": 1, "isTopActive": 1, "isQuadAndVolume": 0, "speed": 1,
            **{f"eventName{side}": RIVER for side in "AFBRL"},
            "nodes": [{"x": round(float(x), 2), "y": round(float(y), 2), "z": round(float(z), 2), "depth": 10}
                      for (x, y), z in zip(banks, np.repeat(line[:, 2], 2))]})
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

