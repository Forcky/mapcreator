"""What every track shares, drawn once and kept in the cache folder: the procedural textures, the Grass FX atlases and
the Tree FX models.

They're the same for every track the same code builds, whatever the road, and drawing them took about 20 s of every
build, half of a short road's (Dec 2026). Each is kept under `buildinfo.version()` and the versions of the libraries
that draw it, so a change to either draws them again, and a track never carries one drawn by other code.

A cache never costs a build: one that can't be read, or whose contents don't match the checksum written with them, is
drawn again, and one that can't be written (a full disk) is only logged.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import version as installed
from pathlib import Path

from mapcreator import buildinfo
from mapcreator.config import Settings
from mapcreator.core import treefx
from mapcreator.providers import cache

log = logging.getLogger(__name__)

FOLDER = "drawn"
KEEP_VERSIONS = 2  # folders kept in the cache, the newest first: 20 MB each for most uses, 100 MB with every texture
CHECKSUM = 32  # bytes of SHA-256 before the data
LIBRARIES = ("numpy", "scipy", "pillow")


@functools.cache
def _version() -> str:
    parts = [buildinfo.version(), *(f"{name} {installed(name)}" for name in LIBRARIES)]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


_version()  # read now, while the sources on disk are the ones just loaded: someone may edit them during a build


def kept(settings: Settings | None, name: str, draw: Callable[[], bytes]) -> bytes:
    """`draw()`'s bytes, from the cache where this code has drawn `name` before. `name` must say all that the drawing
    depends on but the code. Without settings (a test calling a stage's part) it's drawn each time."""
    if settings is None:
        return draw()
    path = settings.cache_dir / FOLDER / _version() / name
    try:
        held = path.read_bytes()
        if hashlib.sha256(held[CHECKSUM:]).digest() == held[:CHECKSUM]:
            return held[CHECKSUM:]
        log.warning("%s in the cache is damaged; drawing it again", name)
    except OSError:
        pass  # not drawn yet, or unreadable
    data = draw()
    try:
        if not path.parent.exists():
            _drop_old(path.parent)
        cache.write_bytes(path, hashlib.sha256(data).digest() + data)
    except OSError as e:
        log.warning("%s not kept in the cache (%s)", name, e)
    return data


def _drop_old(new: Path) -> None:
    """Make room for a new version's folder: only the newest KEEP_VERSIONS - 1 of the others stay. Another worker still
    on one that goes draws it again."""
    if not new.parent.exists():
        return
    others = sorted((p for p in new.parent.iterdir() if p.is_dir() and p != new), key=lambda p: p.stat().st_mtime,
                    reverse=True)
    for old in others[KEEP_VERSIONS - 1:]:
        shutil.rmtree(old, ignore_errors=True)


@dataclass(frozen=True)
class Tree:
    """A Tree FX model as it's placed and written: `box` and `trunk_radius` as `treefx.TreeModel.box` and
    `treefx.trunk_radius` give them, and its `.bin`."""

    name: str
    box: tuple[float, float]
    trunk_radius: float
    data: bytes


def tree(settings: Settings | None, name: str, north: bool = False) -> Tree:
    """The Tree FX model `name` (`treefx.model`), with the textures it uses. `north`: for a track north of the equator, where
    some are lighter (`treefx.NORTH_BRIGHTNESS`)."""
    north = north and name in treefx.NORTH_BRIGHTNESS
    model = functools.cache(lambda: treefx.model(name))

    def sizes() -> bytes:
        return json.dumps({"box": model().box, "trunk_radius": treefx.trunk_radius(model())}).encode()

    own = (treefx.fern_textures if name == treefx.TREE_FERN else treefx.bush_textures if name == treefx.MANUKA_SHRUB
           else treefx.shrub_textures if name in treefx.SHRUBS
           else treefx.street_textures if name in treefx.STREET_MODELS else dict)
    size = json.loads(kept(settings, f"tree_{name}.json", sizes))
    data = kept(settings, f"tree_{name}{'_north' if north else ''}.bin",
                lambda: treefx.model_bin(model(), _tree_textures() | own(), north))
    return Tree(name, tuple(size["box"]), size["trunk_radius"], data)


@functools.lru_cache(maxsize=1)
def _tree_textures() -> dict[str, bytes]:
    """The atlases every tree carries, held while a build draws its trees."""
    return treefx.texture_files()
