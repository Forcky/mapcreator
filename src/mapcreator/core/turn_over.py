"""A finished track turned over, left for right, in every file the game reads (`core.keep_right` says why).

Doing it twice changes nothing, which is how the check of a finished track reads one (`pipeline.validate_stage`). With x
the game's easting:
- **Models** (KN5): x of every place, normal and tangent, and each triangle's corners the other way round, or it would
  face away from the driver. A dummy keeps three axes at right angles, right-handed (S M S). The game names the ends of a
  timing gate by the driver's left and right (`AC_TIME_0_L`), so those two change names.
- **AI lines:** x, the room to the left and right edge, and which way each bend turns.
- **The map, its outline and the preview** are pictures: flipped, with the map's own offset.
- **Trees, replay cameras, the road guide and the scripts:** x, and a tree's turn about its trunk.
- **The lists beside the track:** which side a thing is on. Their places are longitudes and latitudes.
"""

from __future__ import annotations

import json
import re
import shutil
import struct
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image

from mapcreator.core import ai_line, keep_right, kn5, landmarks, marshal_flags, road_cameras, road_guide

FLIP = np.array([-1.0, 1.0, 1.0], np.float32)
_TURNED = np.outer([-1, 1, 1, 1], [-1, 1, 1, 1]).astype(np.float32)  # S M S, with the translation in the fourth row
_ENDS = re.compile(rb"^AC_\w+_[LR]$")
_NUMBER = r"-?\d+(?:\.\d+)?"


def track(track_dir: Path) -> None:
    """Turns a finished track over, in place."""
    for path in sorted(track_dir.rglob("*.kn5")):
        path.write_bytes(model(path.read_bytes()))
    for path in sorted(track_dir.rglob("*.ai")):
        ai_line.write(path, line(ai_line.read(path)))
    for path in sorted([*track_dir.rglob("map.png"), *track_dir.rglob("outline.png"), *track_dir.rglob("preview.png")]):
        with Image.open(path) as image:
            image.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(path)
    for name, turned in _TEXTS.items():
        for path in sorted(track_dir.rglob(name)):
            path.write_bytes(turned(path.read_bytes().decode("utf-8")).encode("utf-8"))


@contextmanager
def as_built(track_dir: Path, right: bool) -> Iterator[Path]:
    """A finished track's folder as it was before it was turned over, for what was planned to be held against; the folder
    itself where it never was (not `right`)."""
    if not right:
        yield track_dir
        return
    with tempfile.TemporaryDirectory() as there:
        folder = Path(shutil.copytree(track_dir, Path(there) / track_dir.name))
        track(folder)
        yield folder


def model(data: bytes) -> bytes:
    """A KN5 file's bytes, turned over (`core.kn5` has the layout)."""
    if data[:len(kn5.MAGIC)] != kn5.MAGIC:
        raise ValueError("not a KN5 file")
    out, at = bytearray(data), len(kn5.MAGIC)

    def number() -> int:
        nonlocal at
        at += 4
        return struct.unpack_from("<i", out, at - 4)[0]

    def text() -> bytes:
        nonlocal at
        n = number()
        at += n
        return bytes(out[at - n:at])

    def floats(count: int) -> np.ndarray:  # on the file's own bytes
        nonlocal at
        at += 4 * count
        return np.frombuffer(out, "<f4", count, at - 4 * count)

    if number() > 5:
        number()
    for _ in range(number()):  # textures
        number()
        text()
        size = number()
        at += size
    for _ in range(number()):  # materials
        text(), text()
        at += 6
        for _ in range(number()):
            text()
            at += 40
        for _ in range(number()):
            text(), number(), text()
    waiting = 1
    while waiting:
        waiting -= 1
        kind, name, end = number(), text(), at
        waiting += number()
        at += 1
        if kind == 1:
            if _ENDS.match(name):
                out[end - 1] = ord("R") if name.endswith(b"L") else ord("L")
            _set(floats(16), _TURNED.ravel())
        elif kind == 2:
            at += 3
            n = number()
            corners = np.frombuffer(out, kn5.VERTEX_DTYPE, n, at)
            for part in ("pos", "normal", "tangent"):
                _set(corners[part][:, 0], -1.0)
            at += n * kn5.VERTEX_DTYPE.itemsize
            n = number()
            triangles = np.frombuffer(out, "<u2", n, at).reshape(-1, 3)
            triangles[:, 1:] = triangles[:, :0:-1].copy()
            at += 2 * n + 16  # past the material, the layer and how far off it's drawn
            _set(floats(4)[:1], -1.0)  # the middle of the sphere round it
            at += 1
        else:
            raise ValueError(f"unknown node class {kind}")
    if at != len(out):
        raise ValueError(f"{len(out) - at} trailing bytes after the node tree")
    return bytes(out)


def _set(part: np.ndarray, times) -> None:
    part *= times
    part += 0.0  # no minus zeros


def line(way: ai_line.AiLine) -> ai_line.AiLine:
    extra = way.extra.copy()
    extra[:, [5, 6]] = extra[:, [6, 5]]  # the room to the left edge and the right
    extra[:, [8, 9, 13]] *= -1.0  # which way it turns, and the normal's and the direction's x
    return ai_line.AiLine(pos=way.pos * FLIP, length=way.length, extra=extra + 0.0)


def _less(number: str) -> str:
    """The number with its other sign, written as it was."""
    return number[1:] if number.startswith("-") else number if not float(number) else f"-{number}"


def _vectors(pattern: str):
    """Turns over the first number that follows `pattern`, wherever it stands."""
    found = re.compile(rf"({pattern})({_NUMBER})", re.M)
    return lambda text: found.sub(lambda m: m[1] + _less(m[2]), text)


def _map(text: str) -> str:
    """The picture is flipped about its own middle: `X_OFFSET` is what's added to an x, in metres, before the scale."""
    said = {k: float(re.search(rf"^{k}=({_NUMBER})", text, re.M)[1]) for k in ("WIDTH", "SCALE_FACTOR", "X_OFFSET")}
    x = said["WIDTH"] * said["SCALE_FACTOR"] - said["X_OFFSET"]
    return re.sub(rf"^X_OFFSET={_NUMBER}", f"X_OFFSET={x:.4f}", text, flags=re.M)


def _trees(text: str) -> str:
    text = _vectors(r"^tree: [^;]+; pos=")(text)
    return re.sub(r"(?<=; angle = )(\d+)", lambda m: str(-int(m[1]) % 360), text)


def _guide(text: str) -> str:
    doc = json.loads(text)
    doc["line"] = [[-p[0] + 0.0, *p[1:]] for p in doc["line"]]
    return json.dumps(doc, ensure_ascii=False, separators=(",", ":"))


def _lists(text: str) -> str:
    """The lists beside a track (`centreline.geojson`): which side of the road a thing is on, and how the road is banked,
    left edge up. Their places are longitudes and latitudes."""
    text = re.sub(r'(?<="side": ")(left|right)(?=")', lambda m: keep_right.OTHER[m[1]], text)
    return re.sub(r'(?<="superelevation": \[)[^\]]*', lambda m: re.sub(_NUMBER, lambda n: _less(n[0]), m[0]), text)


_TEXTS = {"map.ini": _map, "trees.txt": _trees, road_cameras.FILE: _vectors(r"^(?:POSITION|FORWARD|UP)="),
          landmarks.SCRIPT_FILE: _vectors(r"vec3\("), marshal_flags.SCRIPT_FILE: _vectors(r"vec3\("), road_guide.FILE: _guide,
          "centreline.geojson": _lists, "combined_data.geojson": _lists}
