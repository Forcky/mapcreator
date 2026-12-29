"""Procedural textures for buildings' walls and roofs (`core.buildings`).

Drawn in code, like the rest of the scenery's textures, so there's no licensing question.

A wall texture is one storey high and one window bay wide (`buildings.BAY_M`): its top row is the storey's ceiling
and its bottom row the floor, so it repeats up a building storey by storey and along a wall bay by bay. Every wall
texture keeps:
- a plain band across its top (`buildings.GABLE_V`), which a gable end and a parapet use, but those of brick, boards,
  render or sandstone: they have the same texture with no window (`buildings.PLAIN`);
- a plain band across its bottom (`buildings.PLINTH_V`), which a shop's or an office's part below the floor uses
  where it's low, and a shed's or a factory's (the rest stand on brick, `base`);
- a plain margin at each side, which a wall too short for a window uses, but where it has a texture with none.
Roof textures are ROOF_TILE_M square, with the fall down the image: a sheet's ribs and a tile's courses run that way.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from mapcreator.core import garage_doors, houses
from mapcreator.core.textures import masonry, tileable_noise

SIZE = 256


def _canvas(colour, noise: float = 0.06, seed: int = 1, size=(SIZE, SIZE)) -> np.ndarray:
    n = tileable_noise(size[0], 2.0, seed)[..., None] if size[0] == size[1] else 0.0
    return np.asarray(colour, dtype=float)[None, None, :] * (1.0 + noise * (n - 0.5) * 2) * np.ones((*size, 1))


def _px(m: float, span_m: float) -> int:
    return int(round(m / span_m * SIZE))


def _rect(img: np.ndarray, x0, y0, x1, y1, colour) -> None:
    img[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = colour


def _window(img: np.ndarray, bay_m: float, storey_m: float, width_m: float, sill_m: float, head_m: float,
            frame=(235, 235, 230), glass=(52, 62, 72), frame_m: float = 0.07, bars: int = 1, lintel=None) -> None:
    """A window centred in the bay, from `sill_m` to `head_m` above the floor (the image's bottom)."""
    x0 = _px((bay_m - width_m) / 2, bay_m)
    x1 = _px((bay_m + width_m) / 2, bay_m)
    y1 = SIZE - _px(sill_m, storey_m)
    y0 = SIZE - _px(head_m, storey_m)
    f = max(2, _px(frame_m, bay_m))
    if lintel is not None:
        _rect(img, x0 - f, y0 - 2 * f, x1 + f, y0, lintel)
    _rect(img, x0, y0, x1, y1, frame)
    gx0, gy0, gx1, gy1 = x0 + f, y0 + f, x1 - f, y1 - f
    if gx1 > gx0 and gy1 > gy0:
        # Glass: darker at the top (the eaves' shade), a sky reflection low down.
        t = np.linspace(0, 1, gy1 - gy0)[:, None, None]
        g = np.asarray(glass, float)[None, None, :] * (0.8 + 0.45 * t)
        img[gy0:gy1, gx0:gx1] = g
        for k in range(1, bars + 1):  # glazing bars
            bx = gx0 + (gx1 - gx0) * k // (bars + 1)
            _rect(img, bx - f // 2, gy0, bx + f // 2 + 1, gy1, frame)
    _rect(img, x0 - f, y1, x1 + f, y1 + f, tuple(c * 0.85 for c in frame))  # sill


def _finish(img: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).convert("RGB")


def _weatherboard_base(colour, storey_m: float, seed: int) -> np.ndarray:
    img = _canvas(colour, 0.05, seed)
    board = max(4, _px(0.18, storey_m))
    y = np.arange(SIZE)[:, None]
    img *= (0.86 + 0.14 * ((y % board) / board))[..., None]
    return img


def _brick_base(colour, mortar, storey_m: float, bay_m: float, seed: int) -> np.ndarray:
    img = _canvas(colour, 0.0, seed)
    rng = np.random.default_rng(seed)
    course = SIZE / round(storey_m / 0.086)
    brick = SIZE / round(bay_m / 0.24)
    rows = int(round(SIZE / course))
    cols = int(round(SIZE / brick))
    for r in range(rows):
        y0, y1 = int(r * course), int((r + 1) * course)
        shift = brick / 2 if r % 2 else 0.0
        for c in range(-1, cols + 1):
            x0, x1 = int(c * brick + shift), int((c + 1) * brick + shift)
            tint = rng.normal(1.0, 0.06)
            _rect(img, x0, y0, min(x1, SIZE), y1, np.asarray(colour) * tint)
            _rect(img, x0, y0, min(x0 + 1, SIZE), y1, mortar)
        _rect(img, 0, y0, SIZE, y0 + 1, mortar)
    return img


# The part of a shop's, an office's or a shed's wall below its floor on a slope is the storey's foot drawn out
# (`buildings.PLINTH_V`), so that much of their textures is plain: bricks there became streaks. The rest stand on
# brick (`base`).
FOOT_M = 0.18


def house(material: str, bay_m: float = 4.5, storey_m: float = 3.0, window: bool = True) -> Image.Image:
    if material == "weatherboard":
        img = _weatherboard_base((226, 220, 204), storey_m, 11)
    elif material == "brick_red":
        img = _brick_base((150, 72, 52), (190, 182, 170), storey_m, bay_m, 12)
    elif material == "brick_cream":
        img = _brick_base((206, 186, 150), (220, 214, 200), storey_m, bay_m, 13)
    else:  # render
        img = _canvas((222, 218, 208), 0.04, 14)
    if window:
        _window(img, bay_m, storey_m, 1.8, 0.95, 2.15, frame=(238, 238, 234), bars=1)
    return _finish(img)


# Other countries' walls (`core.houses`): the brick's colour and its mortar's, or the stone of `textures.MASONRY`, or a
# coat's colour and how rough it is.
WALLS = {"brick_orange": ((164, 92, 62), (188, 176, 158)), "brick_brown": ((122, 78, 60), (160, 148, 132)),
         "stone_buff": "stone_buff", "stone_grey": "stone_grey", "harling": ((226, 223, 214), 0.05),
         "pebbledash": ((176, 166, 148), 0.16), "render_cream": ((228, 208, 168), 0.05), "timber_dark": ((112, 78, 52), 0.1),
         "timber_white": ((232, 230, 222), 0.03), "timber_red": ((136, 42, 34), 0.05), "timber_ochre": ((208, 164, 88), 0.04),
         "half_timbered": ((230, 224, 208), 0.05)}
BEAMS = (74, 50, 36)  # a timber frame's


def _frame(img: np.ndarray, bay_m: float, storey_m: float, window: bool) -> None:
    """A timber frame's beams over the plaster between them: a post at each end of the bay, two by the window (or one in the
    middle), a rail at its foot and its head, and a brace either side."""
    beams = Image.new("L", (SIZE, SIZE))
    draw = ImageDraw.Draw(beams)
    x, y = (lambda m: m / bay_m * SIZE), (lambda m: SIZE - m / storey_m * SIZE)
    sill, head, half = 0.76, 2.14, 0.72
    inner = (bay_m / 2 - half, bay_m / 2 + half) if window else (bay_m / 2,)
    for at, thick in ((0.0, 0.2), (bay_m, 0.2), *((p, 0.15) for p in inner)):
        draw.rectangle((x(at - thick / 2), 0, x(at + thick / 2), SIZE), 255)
    for at in (0.0, sill, head, storey_m):
        draw.rectangle((0, y(at + 0.09), SIZE, y(at - 0.09)), 255)
    for foot, top in ((0.05, inner[0]), (bay_m - 0.05, inner[-1])):
        draw.line((x(foot), y(0.05), x(top), y(head)), 255, int(x(0.15)))
    grain = 0.9 + 0.2 * tileable_noise(SIZE, 0.6, 69)
    on = np.asarray(beams) > 127
    img[on] = np.asarray(BEAMS, float) * grain[on][:, None]


def wall(look: str, bay_m: float, storey_m: float, window: bool = True) -> Image.Image:
    """A storey of a house: a pair of casements in white frames, with a stone or brick lintel over them."""
    what = WALLS[look]
    if isinstance(what, str):
        img = np.asarray(masonry(what, 1024).resize((SIZE, SIZE), Image.Resampling.LANCZOS), float).copy()
        lintel = tuple(img.mean(axis=(0, 1)) * 1.1)
    elif isinstance(what[1], tuple):
        img, lintel = _brick_base(*what, storey_m, bay_m, 61), tuple(np.array(what[0]) * 0.8)
    else:
        img, lintel = _canvas(what[0], what[1], 67), None
        if look.startswith("timber"):  # boards: painted, or browned by the sun
            img *= (0.8 + 0.2 * ((np.arange(SIZE)[:, None] % max(4, _px(0.2, storey_m))) / max(4, _px(0.2, storey_m))))[..., None]
        if look == "half_timbered":
            _frame(img, bay_m, storey_m, window)
        if look == "pebbledash":
            img *= 1.0 + 0.16 * (tileable_noise(SIZE, 0.1, 68)[..., None] - 0.5)
    if window:
        _window(img, bay_m, storey_m, 1.2, 0.85, 2.05, frame=(240, 240, 238), bars=1, frame_m=0.06, lintel=lintel)
    return _finish(img)


def base(bay_m: float) -> Image.Image:
    """The brick a building on a slope stands on, below its floor: 24 courses of it, with no window."""
    return _finish(_brick_base((116, 84, 68), (146, 138, 126), 24 * 0.086, bay_m, 15))


def shed(colour, bay_m: float = 4.0) -> Image.Image:
    x = np.arange(SIZE)[None, :]
    period = SIZE / round(bay_m / 0.19)
    ribs = 0.86 + 0.14 * (0.5 + 0.5 * np.cos(2 * np.pi * x / period))
    img = _canvas(colour, 0.05, 17) * ribs[..., None]
    return _finish(img)


def tiltpanel(bay_m: float = 6.0, storey_m: float = 6.0) -> Image.Image:
    img = _canvas((176, 174, 168), 0.06, 19)
    for k in range(3):
        x = _px(k * 3.0, bay_m)
        _rect(img, x, 0, x + 2, SIZE, (120, 118, 114))
    return _finish(img)


def office(material: str, bay_m: float, storey_m: float = 3.6, window: bool = True) -> Image.Image:
    if material == "office_glass":
        img = _canvas((70, 92, 108), 0.03, 23)
        t = np.linspace(0, 1, SIZE)[:, None, None]
        img = img * (0.75 + 0.5 * t)
        _rect(img, 0, 0, SIZE, _px(0.9, storey_m), (150, 156, 160))  # spandrel at the storey's top
        mull = max(2, _px(0.08, bay_m))
        for k in range(2):
            x = _px(k * bay_m / 2, bay_m)
            _rect(img, x - mull // 2, 0, x + mull // 2 + 1, SIZE, (160, 164, 168))
        _rect(img, 0, SIZE - _px(FOOT_M, storey_m), SIZE, SIZE, (150, 156, 160))
        return _finish(img)
    if material == "office_brick":
        img = _brick_base((140, 70, 50), (185, 175, 160), storey_m, bay_m, 29)
        if window:
            _window(img, bay_m, storey_m, 1.4, 0.8, 2.7, frame=(226, 222, 210), bars=1, lintel=(205, 196, 176))
            _rect(img, 0, SIZE - _px(FOOT_M, storey_m), SIZE, SIZE, (168, 162, 150))  # the floor slab's edge
    elif material == "office_sandstone":
        img = _canvas((198, 172, 128), 0.08, 31)
        course = SIZE // round(storey_m / 0.45)
        for y in range(0, SIZE, course):
            _rect(img, 0, y, SIZE, y + 1, (160, 138, 100))
        if window:
            _window(img, bay_m, storey_m, 1.3, 0.85, 2.8, frame=(232, 226, 212), bars=1, lintel=(178, 154, 112))
    else:  # office_render
        img = _canvas((214, 208, 196), 0.04, 37)
        if window:
            _window(img, bay_m, storey_m, 2.2, 0.9, 2.6, frame=(90, 94, 98), bars=1)
    return _finish(img)


def shopfront(bay_m: float = 5.0, storey_m: float = 4.4) -> Image.Image:
    img = _canvas((196, 190, 180), 0.04, 41)
    pier = _px(0.35, bay_m)
    top = SIZE - _px(3.1, storey_m)
    bottom = SIZE - _px(0.35, storey_m)
    _rect(img, pier, top, SIZE - pier, bottom, (70, 74, 76))  # frame
    t = np.linspace(0, 1, bottom - top - 6)[:, None, None]
    img[top + 3:bottom - 3, pier + 3:SIZE - pier - 3] = np.asarray((60, 72, 80), float) * (0.8 + 0.5 * t)
    door = _px(1.0, bay_m)
    _rect(img, SIZE // 2 + door // 2, top + 3, SIZE // 2 + door // 2 + 3, bottom, (70, 74, 76))
    _rect(img, 0, top - _px(0.7, storey_m), SIZE, top, (58, 60, 64))  # the signboard and awning's fascia
    _rect(img, 0, top - _px(0.7, storey_m), SIZE, top - _px(0.62, storey_m), (200, 200, 196))
    return _finish(img)


def garage_door(colours) -> Image.Image:
    """Sectional garage doors, a colour each side by side: four panels high in a frame, a dark seal along the ground."""
    img = _canvas((255, 255, 255), 0.03, 19)
    for k, colour in enumerate(colours):
        x0, x1 = SIZE * k // len(colours), SIZE * (k + 1) // len(colours)
        img[:, x0:x1] *= np.asarray(colour, float) / 255.0
        for panel in range(4):
            y0, y1 = SIZE * panel // 4, SIZE * (panel + 1) // 4
            img[y0:y0 + 3, x0:x1] *= 0.6
            img[y0 + 3:y0 + 8, x0:x1] *= 1.05
            for y in range(y0 + 20, y1 - 8, 15):  # the pressed ribs across it
                img[y:y + 2, x0:x1] *= 0.88
        img[:6, x0:x1] *= 0.55  # the lintel's shade
    img[-5:] = (52, 52, 54)
    return _finish(img)


def carpark(bay_m: float = 8.0, storey_m: float = 2.9, window: bool = True) -> Image.Image:
    """A storey of a multi-storey car park: a concrete wall to a bonnet's height, and the dark, open deck above it
    between columns."""
    img = _canvas((184, 180, 172), 0.06, 43)
    if window:
        top, bottom = SIZE - _px(2.5, storey_m), SIZE - _px(1.1, storey_m)
        t = np.linspace(0, 1, bottom - top)[:, None, None]
        img[top:bottom] = np.asarray((44, 46, 48), float) * (0.7 + 0.6 * t)  # darkest under the slab
        pier = _px(0.2, bay_m)
        _rect(img, 0, top, pier, bottom, (164, 160, 152))
        _rect(img, SIZE - pier, top, SIZE, bottom, (164, 160, 152))
        _rect(img, 0, bottom, SIZE, bottom + 2, (206, 202, 194))
        _rect(img, 0, SIZE - _px(FOOT_M, storey_m), SIZE, SIZE, (168, 164, 156))  # the slab's edge
    return _finish(img)


def roof_sheet(colour) -> Image.Image:
    x = np.arange(SIZE)[None, :]
    ribs = 0.85 + 0.15 * (0.5 + 0.5 * np.cos(2 * np.pi * x / 16.0))
    weather = tileable_noise(SIZE, 1.5, 13)[..., None] * 0.1 + 0.95
    img = np.asarray(colour, dtype=float) * ribs[..., None] * weather
    return _finish(np.broadcast_to(img, (SIZE, SIZE, 3)).copy())


def roof_tiles(colour) -> Image.Image:
    """Concrete or terracotta tiles: courses across the fall, each tile's roll along it."""
    rows, cols = 12, 13
    y = (np.arange(SIZE)[:, None] % (SIZE / rows)) / (SIZE / rows)
    x = np.arange(SIZE)[None, :]
    shade = 0.75 + 0.25 * y  # each course darker under the one above
    roll = 0.88 + 0.12 * np.cos(2 * np.pi * x * cols / SIZE)
    img = np.asarray(colour, float)[None, None, :] * (shade * roll)[..., None]
    img *= (tileable_noise(SIZE, 2.0, 43)[..., None] * 0.12 + 0.94)
    return _finish(img)


def roof_slates(colour, vary: float, wide: int, courses: int) -> Image.Image:
    """Flat slates or plain tiles: courses across the fall, each lapped half a slate along from the one above, and each slate
    its own shade."""
    rng = np.random.default_rng(71)
    y = np.arange(SIZE) * courses / SIZE
    row, down = y.astype(int), y % 1.0
    x = (np.arange(SIZE)[None, :] * wide / SIZE + 0.5 * (row[:, None] % 2)) % wide
    tone = 1.0 + vary * rng.uniform(-1, 1, (courses, wide))[row[:, None], x.astype(int)]
    tone = np.where(x % 1.0 < 1.2 * wide / SIZE, tone * 0.72, tone) * np.where(down < 0.14, 0.7, 1.0)[:, None]
    img = np.asarray(colour, float)[None, None, :] * tone[..., None]
    img *= tileable_noise(SIZE, 2.0, 72)[..., None] * 0.2 + 0.9
    return _finish(img)


def membrane() -> Image.Image:
    img = _canvas((150, 150, 146), 0.10, 47)
    return _finish(img)


def plain(colour, seed: int = 53) -> Image.Image:
    return _finish(_canvas(colour, 0.03, seed))


ROOF_SHEETS = {"zincalume": (176, 180, 182), "red": (128, 52, 44), "green": (66, 92, 70), "charcoal": (64, 66, 70)}
ROOF_TILES = {"tiles_terracotta": (164, 82, 56), "tiles_charcoal": (78, 78, 80)}
# Colour, how much one slate differs from the next, slates across a tile of the texture (4 m), and courses down it: an even
# number, so it repeats.
ROOF_SLATES = {"slate": ((84, 89, 98), 0.16, 13, 18), "stone_slate": ((132, 122, 102), 0.18, 10, 16),
               "tiles_plain": ((134, 80, 62), 0.16, 16, 24), "tiles_brown": ((98, 80, 70), 0.1, 12, 14)}
SHED_WALLS = {"shed_zincalume": (178, 182, 184), "shed_green": (82, 106, 84), "shed_cream": (216, 208, 186)}


def draw(material: str, bay_m: float) -> Image.Image:
    """The texture for one of `buildings`' materials."""
    look, window = material.removeprefix("plain_"), not material.startswith("plain_")
    if look in ("weatherboard", "brick_red", "brick_cream", "render"):
        return house(look, bay_m, window=window)
    if look in WALLS:
        return wall(look, bay_m, houses.STOREY_M, window)
    if material == "base_brick":
        return base(bay_m)
    if material == "base_render":
        return _finish(_canvas((166, 163, 156), 0.05, 59))
    if material in SHED_WALLS:
        return shed(SHED_WALLS[material], bay_m)
    if material == "tiltpanel":
        return tiltpanel(bay_m)
    if look.startswith("office_"):
        return office(look, bay_m, window=window)
    if material == "garage_door":
        return garage_door([colour for _, colour in garage_doors.COLOURS])
    if material == "shopfront":
        return shopfront(bay_m)
    if look == "carpark":
        return carpark(bay_m, window=window)
    if material in ROOF_SHEETS:
        return roof_sheet(ROOF_SHEETS[material])
    if material in ROOF_SLATES:
        return roof_slates(*ROOF_SLATES[material])
    if material in ROOF_TILES:
        return roof_tiles(ROOF_TILES[material])
    if material == "membrane":
        return membrane()
    if material == "soffit":
        return plain((214, 212, 204))
    if material == "parapet":
        return plain((168, 166, 160))
    raise KeyError(material)
