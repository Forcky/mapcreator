"""A BeamNG.drive level turned over, left for right, for a country that drives on the right.

Such a road is built as one that's driven on the left, in a mirror (`core.keep_right`), and an ordinary track's files are turned
over when it's finished (`core.turn_over`). Here each of the level's files is, as it's written (`turned`). Doing it twice changes
nothing. With x the level's easting:
- **Objects, trees and missions** (JSON): x of every place and of every way something faces; a turn R becomes S R S, S being the
  mirror. A list of numbers under a name that isn't known here is refused, so a new kind of object can't slip through as it is.
- **Roads** (`DecalRoad`): the lanes to the left and to the right change places, and the game is told that cars keep right.
- **Shapes** (Collada): x of every place and normal, and each triangle's corners the other way round, or it would face away.
- **The terrain:** each row of its posts the other way round, and of its squares, which are one fewer.

A tree's shape and its far pictures stay as they are: turned the other way about its trunk, it's as good as the one in the mirror.
What has words on it was drawn turned over already, and so were the pictures from above.
"""

from __future__ import annotations

import json
import re

import numpy as np

from mapcreator.core.beamng import formats

PLACES = {"position", "pos", "normal", "dir", "nodes", "vertices", "nmls", "rippleDir", "waveDir", "texDirection", "startDir",
          "playerTransformPos", "suspectTransformPos", "hideoutPos", "fleeTriggerPos", "targetPos"}  # x comes first
TURNS = {"rot", "playerTransformRot", "suspectTransformRot", "hideoutRot", "fleeTriggerRot", "targetRot"}  # quaternions, the real part last
RIVER_NODE, RIVER_UP = 8, 5  # a river's node has a way up too, from here
POST = (0, 3)  # a wire fence's post (`wire_fences.listed`): where its place begins, and the way the ground there faces
# Lists of numbers that aren't places.
PLAIN = {"scale", "scl", "size", "color", "baseColor", "underwaterColor", "billboardUVs", "distanceFade", "startEndFade", "sidePadding",
         "widths", "controllerIds", "rippleTexScale", "playerTransformScl", "suspectTransformScl",
         "wires", "tall", "bays"}
AS_THEY_ARE = re.compile(r"^art/(shapes/trees|forest)/|\.materials\.json$|\.terrain\.json$|\.geojson$|signalControllerDefinitions\.json$")
_NUMBERS = re.compile(r'(<float_array id="g\d+-[pn]-a"[^>]*>)([^<]*)')
_CORNERS = re.compile(r"(<p>)([^<]*)")
_MIRROR = np.outer([-1, 1, 1], [-1, 1, 1]).ravel()  # S R S, by columns or by rows


def turned(path: str, data: bytes | str, across: float = 0.0) -> bytes | str:
    """The file of a level that goes to `path`, turned over. `across`: from the terrain's first post to its last (m)."""
    if AS_THEY_ARE.search(path):
        return data
    if path.endswith(".dae"):
        return _CORNERS.sub(lambda m: m[1] + _swapped(m[2]), _NUMBERS.sub(lambda m: m[1] + _negated(m[2]), data))
    if path.endswith(".ter"):
        heights, layers, names = formats.read_ter(data)
        layers = np.column_stack([layers[:, -2::-1], layers[:, -1]])
        return formats.ter(heights[:, ::-1], layers, names)
    if path.endswith(".json"):
        text = data.decode("utf-8") if isinstance(data, bytes) else data
        if path.endswith((".level.json", ".forest4.json", ".audioSFX.json", ".prefab.json")):
            return formats.lines(_over(json.loads(line), across) for line in text.splitlines())
        return formats.as_json(_over(json.loads(text), across), indent=1)
    return data


def _over(o, across: float, key: str = ""):
    if isinstance(o, dict):
        o = {k: _over(v, across, k) for k, v in o.items()}
        if o.keys() in ({"x", "y", "z"}, {"x", "y", "z", "depth"}):  # the second is a point on a river's bank, for its sound
            o["x"] = _minus(o["x"])
        elif o.keys() == {"x", "y", "z", "w"}:  # a turn of w degrees about the vertical
            if o["x"] or o["y"]:
                raise ValueError(f"a level turned over: {key!r} isn't about the vertical")
            o["w"] = round(-o["w"] % 360, 3)
        if o.get("class") == "TerrainBlock":  # its place is its south-west corner's
            o["position"][0] -= across
        if "lanesLeft" in o:
            o["lanesLeft"], o["lanesRight"] = o["lanesRight"], o["lanesLeft"]
        if "rightHandDrive" in o:
            o["rightHandDrive"] = not o["rightHandDrive"]
        return o
    if not isinstance(o, list) or not o:
        return o
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in o):
        o = [_over(v, across, key) for v in o]
        return o[::-1] if key == "vertices" else o  # an outline goes on round the same way
    if key in PLACES:
        return [_minus(v) if i == 0 or (len(o) == RIVER_NODE and i == RIVER_UP) else v for i, v in enumerate(o)]
    if key == "posts":
        return [_minus(v) if i in POST else v for i, v in enumerate(o)]
    if key == "rotationMatrix":
        return [_minus(v) if s < 0 else v for v, s in zip(o, _MIRROR, strict=True)]
    if key in TURNS:
        x, y, z, w = o
        return [x, _minus(y), _minus(z), w]
    if key in PLAIN or key.startswith("instanceColor"):
        return o
    raise ValueError(f"a level turned over: is {key!r} a place? {o[:9]}")


def _minus(v: float) -> float:
    return -v if v else v


def _negated(numbers: str) -> str:
    """Rows of three numbers, the first of each with its sign changed."""
    n = numbers.split()
    n[::3] = [v[1:] if v[0] == "-" else f"-{v}" for v in n[::3]]
    return " ".join(n)


def _swapped(corners: str) -> str:
    """Triangles' corners, the second and third of each the other way round."""
    n = corners.split()
    n[1::3], n[2::3] = n[2::3], n[1::3]
    return " ".join(n)
