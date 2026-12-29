"""The pictures of a BeamNG.drive level in the game's menus and on its navigation screen, drawn from above
(`core.beamng.from_above`): the whole level, each way its roads are driven, and each place to start."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

from mapcreator.core.beamng import formats, from_above

LEVEL_PX, RUN_PX, START_PX, SMALL_PX = (1200, 900), (1280, 720), (800, 600), (200, 200)
MAP_PX = 2048  # the navigation's, a side: as most of the game's own have
START_M = 330.0  # how much of the land a start's picture shows, from its top to its foot
DARK, GREY = 0.42, 0.6  # that one's brightness and colour: the game draws white and sand-coloured roads over it, on dark grey
SHADES = 256  # of colour in the navigation's picture: a third of the size, and no difference to see


class Pictures:
    """The pictures, as files. `lines`: the middle of each of the level's roads. `mirrored`: whether the land is turned over, so
    that its pictures have to be turned back. `given`: a picture to have in every place but the navigation's."""

    def __init__(self, land: from_above.Land, lines: Sequence[np.ndarray], mirrored: bool = False, given: Image.Image | None = None):
        self.land, self.lines, self.given = land, lines, given
        self.turned = ImageOps.mirror if mirrored else lambda im: im
        self.drawn = lru_cache(4)(lambda *w: from_above.drawn(land, from_above.Window(*w)))

    def level(self) -> bytes:
        return self._made(np.concatenate([line[:, :2] for line in self.lines]), LEVEL_PX, self.lines)

    def run(self, line: np.ndarray, start=None, finish=None) -> dict[str, bytes]:
        """The two pictures that the menu has of a mission along a `line`, with where it starts and where it ends."""
        made = self._picture(line, RUN_PX, [line], start, finish)
        return {"preview.jpg": formats.jpeg(made), "thumbnail.jpg": formats.jpeg(ImageOps.fit(made, SMALL_PX, Image.Resampling.LANCZOS))}

    def start(self, at: np.ndarray, faces: np.ndarray) -> bytes:
        return self._made(np.asarray(at)[None], START_PX, (), at, faces=faces)

    def navigation(self) -> bytes:
        window = from_above.whole(self.land.grid, MAP_PX)
        im = self.turned(from_above.marked(from_above.drawn(self.land, window), window))
        im = ImageEnhance.Brightness(ImageEnhance.Color(im).enhance(GREY)).enhance(DARK)
        return formats.png(im.quantize(SHADES, dither=Image.Dither.NONE))

    def _made(self, *a, **k) -> bytes:
        return formats.jpeg(self._picture(*a, **k))

    def _picture(self, about: np.ndarray, size: tuple[int, int], lines=(), start=None, finish=None, faces=None) -> Image.Image:
        if self.given is not None:
            return ImageOps.fit(self.given.convert("RGB"), size, Image.Resampling.LANCZOS)
        window = from_above.around(about, size, START_M, within=self.land.grid)
        return self.turned(from_above.marked(self.drawn(window.west, window.south, window.metres, window.size), window, lines, start, finish, faces))
