"""The number plates that a level's cars wear in BeamNG.drive, in the style of the state or country its road is in.

A car with no plate of its own, as all the game's traffic is and most of a player's cars, takes the design that goes by the level's
name: `vehicles/common/licenseplates/<level>/licensePlate-default.sktemplate.json`, beside the level in its zip. Without one the game
uses its own, and says in its log that it found none. The game draws the plate itself from that one file, with no picture
(documentation.beamng.com, "Skia Template Reference" and "Generating Plate Text", read 30 December 2026).

There are two plates to draw, the only ones its cars have: 305 x 152 mm, and the long one, 520 x 110 mm. None has Australia's
372 x 134 mm, so what's on a real plate is laid out again to fill each.

- **The letters and digits** follow the pattern of each place's ordinary plate today, and so do their colours. The numbers are made
  up. After the first letter there are only consonants, so that none spells a word.
- **The words** are the name of the state. There's no slogan, badge or crest: those are the makers' own.
- **Elsewhere** it's a plain white plate with black letters.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from mapcreator.core.beamng import formats

BESIDE = "vehicles/common/licenseplates/{}/licensePlate-default.sktemplate.json"
SIZES = {"30-15": (512, 256), "52-11": (1024, 196)}  # pixels; the game's names for its two plates
MOST = 8  # characters a player may type for their own
FONT = "plate"  # one of the game's built-in ones
CONSONANTS = "BCDFGHJKLMNPRSTVWXYZ"
WHITE, BLACK, BLUE = "#f4f4f0", "#141414", "#12306e"


@dataclass(frozen=True)
class Design:
    """`patterns`: one is picked for each car, those listed twice twice as often. {c} is a consonant, {d} a digit, and the rest are
    in `sets`: a string has one character picked from it, a tuple one of its strings."""
    patterns: tuple[str, ...]
    sets: dict[str, str | tuple[str, ...]] = field(default_factory=dict)
    ink: str = BLACK
    ground: str = WHITE
    words: str = ""


PLAIN = Design(("{c}{c} {d}{d}{d}{d}",))
DESIGNS = {
    "Tasmania": Design(("{a} {d}{d} {c}{c}",), {"a": "ABCDEFHJKLMN"}, BLUE, words="TASMANIA"),
    "New South Wales": Design(("{a}{c} {d}{d} {c}{c}",), {"a": "BCD"}, ground="#f2c81e", words="NEW SOUTH WALES"),
    "Victoria": Design(("1{c}{c} {d}{c}{c}", "2{a}{c} {d}{c}{c}"), {"a": "BCDFG"}, BLUE, words="VICTORIA"),
    "Queensland": Design(("{d}{d}{d} {a}{c}{d}", "{d}{d}{d} {c}{c}{c}"), {"a": "BCDFGHJKLMNPRS"}, "#6b1a32", words="QUEENSLAND"),
    "South Australia": Design(("S{d}{d}{d} {a}{c}{c}",), {"a": "BCD"}, words="SOUTH AUSTRALIA"),
    "Western Australia": Design(("1{a}{c}{c} {d}{d}{d}",), {"a": "BCDFGHJ"}, BLUE, words="WESTERN AUSTRALIA"),
    "Northern Territory": Design(("C{a} {d}{d} {c}{c}",), {"a": "BCDFG"}, "#a8481c", words="NORTHERN TERRITORY"),
    "Australian Capital Territory": Design(("Y{a}{c} {d}{d}{c}",), {"a": "BCDFGHJKLMNPR"}, BLUE, words="CANBERRA"),
    "New Zealand": Design(("{a}{b}{b}{d}{d}{d}",), {"a": "BCDFGHJKLMNP", "b": "BCDFGHJKLMNPRSTWYZ"}),
    # The front one, as a car has one design for both. The digits say when it was new: from March (16) or from September (66).
    "Britain": Design(("{b}{b}{age} {b}{b}{b}",), {"b": "BCDFGHJKLMNPRSTVWXY", "age": tuple(f"{y:02d}" for y in (*range(9, 27), *range(59, 77)))}),
}


def design(place: str) -> Design:
    """The plate of a state or country, by its name (`core.police_car.state_name`)."""
    return DESIGNS.get(place, PLAIN)


def _sheet(size: tuple[int, int], d: Design) -> dict:
    """How one size of it is drawn: a plate with round corners and a line inside its edge, the characters, and the words at its foot."""
    wide, high = size
    edge, foot = round(high * 0.035), round(high * 0.19) if d.words else 0

    def text(name: str, what: str, px: int, top: int, tall: int, spaced: float) -> dict:
        side = 4 * edge
        return {"name": name, "type": "text", "text": what, "font": FONT, "fontSize": px, "fit": "shrink", "color": d.ink, "letterSpacing": spaced,
                "style": {"position": "absolute", "left": side, "top": top, "width": wide - 2 * side, "height": tall}}

    room = high - 4 * edge - foot
    face = {"name": "face", "type": "box", "color": d.ground, "stroke": d.ink, "strokeWidth": max(edge // 2, 3), "radius": round(high * 0.09),
            "style": {"position": "absolute", "left": edge, "top": edge, "width": wide - 2 * edge, "height": high - 2 * edge}}
    drawn = [face, text("number", "{plate}", round(room * (0.8 if wide < 3 * high else 1.0)), 2 * edge, room, 2)]
    if d.words:
        drawn.append(text("words", d.words, round(foot * 0.72), high - 2 * edge - foot, foot, 3))
    return {"size": list(size), "background": d.ground, "emboss": 1, "root": {"type": "group", "style": {"width": wide, "height": high}, "children": drawn}}


def sheet(place: str) -> str:
    """The file for a level in `place`."""
    d = design(place)
    return formats.as_json({
        "name": f"mapcreator: {place}", "type": "licenseplate", "version": 3,
        "vars": {"plate": {"type": "string", "minLength": 0, "maxLength": MOST, "default": list(d.patterns),
                           "charsets": {"c": CONSONANTS, "d": "0123456789", **{k: v if isinstance(v, str) else list(v) for k, v in d.sets.items()}}}},
        "format": {name: _sheet(size, d) for name, size in SIZES.items()}}, indent=1)
