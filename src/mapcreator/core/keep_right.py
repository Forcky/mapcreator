"""Countries that drive on the right.

The builder knows how to make a road that's driven on the left. One that's driven on the right is such a road in a mirror,
so it's built as one: the region's plan has its eastings the other way round (`plan`), every stage builds what it always
does, and when the track is finished every file of it is turned over (`core.turn_over`). That puts each thing back where it
is in the world, and the cars on the right-hand side.

Two things have to be told:
- What a map says of a road's own left and right (`sidewalk:left`, `turn:lanes`) is read in the same mirror (`tags`).
- Pictures on the models come out in a mirror too. That's right for an arrow, which turns with the bend it's for, and
  wrong for words, so `faces` turns those over as they're drawn.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Iterable, Mapping

from PIL import Image

AXES = "+axis=wnu"  # in PROJ's words: a plan whose first axis runs west


def plan(epsg: int) -> str:
    """A UTM zone's plan with its eastings the other way round, as PROJ and pyproj take it anywhere they take a code."""
    from pyproj import CRS

    crs = CRS.from_epsg(epsg)
    if crs.utm_zone is None:
        raise ValueError(f"EPSG:{epsg} isn't a UTM zone")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # that PROJ's own words leave out the area it's for
        return crs.to_proj4().replace("+no_defs", AXES)


def is_plan(crs) -> bool:
    """Whether a plan is one of those, by its code, PROJ's words or pyproj's own `CRS`, whose words leave the axes out."""
    axes = getattr(crs, "axis_info", None)
    return axes[0].direction == "west" if axes else AXES in str(crs)


# -- pictures with words -------------------------------------------------------------------------------------------------

# By texture, how the names begin of the cells that have words in them, or a bar that always falls the same way.
WORDED = {"furniture": ("speed_", "area_", "floodway", "gauge", "hump_speed"),
          "signals": ("blade:",), "sign_boards": ("motorway:",),
          "signs": ("stop", "give_way", "no_entry", "one_way_", "no_left_turn", "no_right_turn", "no_u_turn"),
          "level_crossing": ("railway", "crossing", "stop", "give_way", "red_signal", "tracks"),
          "bus_stop": ("blade",), "closure": ("road_closed", "tag_"), "stageboard": ("control_end", "stop"),
          "canopy": ("board_", "pump_")}


def faces(texture: str, image: Image.Image, cells: Mapping[str, tuple[float, float, float, float]]) -> Image.Image:
    """A texture's picture with the faces that have words turned over, so they read the right way once the track is. A
    face that comes as two, one for the left and one for the right, changes places with the other. `cells`: where each
    is, in shares of the picture."""
    (w, h), out = image.size, image.copy()
    box = {name: (round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h)) for name, (x0, y0, x1, y1) in cells.items()
           if str(name).startswith(WORDED.get(texture, ()))}
    for name, at in box.items():
        to = box.get(_partner(name), at)
        face = image.crop(at).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        out.paste(face.resize((to[2] - to[0], to[3] - to[1]), Image.Resampling.LANCZOS) if face.size != (
            to[2] - to[0], to[3] - to[1]) else face, to[:2])
    return out


def drawn(region, texture: str, image: Image.Image, cells: Mapping) -> Image.Image:
    """A texture's picture as a region needs it: as it is, or with `faces` in a mirror (`regions.Region.mirrored`)."""
    return faces(texture, image, cells) if getattr(region, "mirrored", False) else image


def words(region, image: Image.Image, boxes: Iterable[tuple[float, float, float, float]]) -> Image.Image:
    """`drawn` for a picture made for one track, as a race track's boards are (`core.race.Built.words`): `boxes` are the
    faces with words in them, in shares of the picture. Each is turned over where it is."""
    if not getattr(region, "mirrored", False):
        return image
    (w, h), out = image.size, image.copy()
    for x0, y0, x1, y1 in boxes:
        at = (round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h))
        out.paste(image.crop(at).transpose(Image.Transpose.FLIP_LEFT_RIGHT), at[:2])
    return out


def _partner(name: str) -> str:
    if name.endswith(("_L", "_R")):
        return name[:-1] + ("R" if name.endswith("L") else "L")
    return _swapped(name)


# -- what a map says of left and right -----------------------------------------------------------------------------------

OTHER = {"left": "right", "right": "left"}
_TURN = {**OTHER, "clockwise": "anticlockwise", "anticlockwise": "clockwise", "counterclockwise": "clockwise"}
_SIDES = re.compile(r"(?<![a-z])(?:left|right)(?![a-z])")
_LANE = re.compile(r"(left_of|middle_of|right_of):(\d+)")  # `placement`
_COMPASS = str.maketrans("EW", "WE")
WORDS = ("name", "ref", "destination", "operator", "brand", "description", "note", "inscription", "addr")  # people's own


def read(data: dict, crs) -> dict:
    """An answer of OpenStreetMap's (`providers.osm.roads`), its tags changed over where `crs` is a plan in a mirror."""
    if not is_plan(crs):
        return data
    return {**data, "elements": [{**e, "tags": tags(e["tags"])} if e.get("tags") else e for e in data["elements"]]}


def _swapped(text: str) -> str:
    return _SIDES.sub(lambda m: OTHER[m[0]], text)


def tags(of: Mapping[str, str]) -> dict[str, str]:
    """OpenStreetMap's tags of a thing as it is in a mirror: `sidewalk:left` is its right, the lanes of `turn:lanes` are
    counted from the other edge, and what faces east faces west. Twice gives them back."""
    out = {(k if k.split(":")[0] in WORDS else _swapped(k)): _said(k, v) for k, v in of.items()}
    at, lanes = _LANE.fullmatch(out.get("placement", "")), str(of.get("lanes") or "")
    if at is not None and lanes.isdigit():  # the lane its line runs in, counted from the other edge
        out["placement"] = f"{at[1]}:{int(lanes) + 1 - int(at[2])}"
    return out


def _said(key: str, value: str) -> str:
    parts = key.split(":")
    if parts[0] in WORDS or not isinstance(value, str):
        return value
    if parts[-1] == "direction" or key == "direction":
        return _faces(value)
    if "lanes" in parts and "|" in value:
        value = "|".join(reversed(value.split("|")))
    return _swapped(value)


def _faces(value: str) -> str:
    """A `direction`: degrees from north, a point of the compass, or a way round; two, from one to the other."""
    if value in _TURN:
        return _TURN[value]
    ends = value.split("-")
    if all(re.fullmatch(r"\d+(?:\.\d+)?", e) for e in ends):
        ends = [f"{-float(e) % 360:g}" for e in ends]
    elif all(re.fullmatch(r"[NESW]{1,3}", e) for e in ends):
        ends = [e.translate(_COMPASS) for e in ends]
    else:
        return value
    return "-".join(reversed(ends))
