"""The green signs with the towns ahead and how far each is (reassurance direction signs, G4-1 in the Australian standard
AS 1742.15), on numbered roads.

**South Australia's own** come from its published list of road signs, with the words they really have, and stand where the
list has them (`core.posted_signs`, `core.sign_boards`); none is made up on a road in that list. **Elsewhere** they're put
up by a rule. The towns, the road's number and the distances along it are OpenStreetMap's (`providers.osm.ahead`):

- **where:** on a road with a number and a limit of LIMIT_MIN km/h or more, PAST_LIMIT_M after the speed limit rises to
  that on the way out of a town, or PAST_JUNCTION_M after a junction with another numbered road. In that list half of
  them stand within 180 m of a sign of 80 km/h or more, and half of those past a numbered road's junction within 380 m;
- **moved** by up to SHIFT_M on, or else BACK_M back, to level ground where none of the track's own boards hides it
  (`core.stage_boards.keeps_wide_signs_off`), or left out;
- **which towns** (`chosen`): the next village, town or city, then the towns after it as far as the first city, four at
  most (the first two and the last are kept), up to REACH_KM away.

**How often that's right:** from 405 of South Australia's signs on numbered roads, 72 in 100 of the names the rule gives are
on the real sign, and it gives 83 in 100 of the real sign's names that are on that road; half of the distances agree
within 700 m, and 9 in 10 within 2.3 km. 85 in 100 of the State's towns on a numbered road have such a sign within 4 km,
and 66 in 100 of its villages (27 Dec 2026).

**The sign:** white on green, the number in yellow, the nearest town at the top, names to the left and distances to the
right (the ACT's Municipal Infrastructure Standards 12). Letters LETTER_M high, and the border, the corners and the gap
before the distances, are Main Roads Western Australia's for a major road (Directional Signs, Sign Face Layout Design
Guidelines, 3.1); the space round the words and between the lines is the ACT's.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from mapcreator.core import lettering, posted_signs
from mapcreator.core.posted_signs import Placed, Sign

ATTRIBUTION_NOTE = ("The green signs with towns and distances have real towns, road numbers and distances along the road, "
                    "but where the signs stand and which towns they name is estimated.")
KIND = "G4-1"
SOURCE = "distance signs"  # of a made-up sign (`Sign.source`)

LIMIT_MIN = 80
PAST_LIMIT_M = 180.0
PAST_JUNCTION_M = 400.0
APART_M = 4000.0  # between two for the same traffic
SHIFT_M = 300.0  # as far on as it's put to find level ground, clear of the track's own boards
BACK_M = 100.0  # and as far back, where there's none further on
REACH_KM = 250.0
NEAR_KM = 2.0  # a town nearer than this isn't named
MOST = 4
MOST_LISTED = 6  # lines of a recorded sign

LETTER_M = 0.20  # a capital's height
LINE_GAP = 0.6  # of a capital's height, as the rest are
EDGE = (0.75, 0.5)  # beside the words, and above and below them
BEFORE_KM = 1.5
BORDER = 0.15
MOST_M = 5.0

NUMBER = re.compile(r"[A-Z]{0,2}\d{1,3}")  # a road's number as a sign has it
LETTERED = re.compile(r"[ABCDM]\d{1,3}")  # one shown without a shield, as letter and number
_NAME = re.compile(r"[^\W\d_][\w '’.&-]{1,27}")
_LISTED = re.compile(r"(\()?\s*([A-Z][A-Z.'’\- /]*?[A-Z.])\s*(\d{1,4})\s*(?:KM)?\s*(\))?(?=[\s,;/(]|$)")


@dataclass(frozen=True)
class Ahead:
    """A place on the road ahead: its name, whether it's a city, town or village, and how far along the road."""

    name: str
    kind: str
    km: float


def number_on(ref) -> str | None:
    """The first of a road's numbers that a sign would have (`ref`: OSM's, "A1;M1")."""
    return next((r for r in (p.strip().upper() for p in re.split("[;/,]", str(ref or ""))) if NUMBER.fullmatch(r)), None)


def chosen(ahead: Sequence[Ahead]) -> list[Ahead]:
    """The places a sign names, nearest first."""
    seen, out = set(), []
    for a in sorted(ahead, key=lambda a: a.km):
        if NEAR_KM <= a.km <= REACH_KM and _NAME.fullmatch(a.name) and a.name not in seen:
            seen.add(a.name)
            if not out or a.kind in ("town", "city"):
                out.append(a)
            if a.kind == "city":
                break
    return out if len(out) <= MOST else out[:MOST - 1] + out[-1:]


def words(number: str | None, places: Sequence[tuple[str, int]]) -> str:
    """A sign's text, a line each, as `lines` reads it."""
    return "|".join(([number] if number and LETTERED.fullmatch(number) else []) + [f"{name}\t{km}" for name, km in places])


def lines(text: str) -> list[tuple[str, str]]:
    """A sign's lines from its text: the words on its left, and the distance on its right ("" beside the number)."""
    return [tuple((*line.split("\t"), "")[:2]) for line in str(text).split("|")]


def listed(message) -> str | None:
    """The text of a sign from a list's own record of it, "B12 [MALLEE HWY] PARILLA 19 (LOXTON 110)"; None where that
    isn't plain. A place in brackets is off the road, and stays so."""
    said = " ".join(re.sub(r"\[[^\]]*\]|^\s*REASS\w*", " ", str(message or "").upper()).split())
    route = re.match(r"\(?(?:N?([ABCMR]\d{1,3}))\)?(?=[\s,;/(]|$)", said)
    said = said[route.end():] if route else said
    found = list(_LISTED.finditer(said))
    left = said
    for m in found:
        left = left.replace(m.group(0), " ", 1)
    if not 1 <= len(found) <= MOST_LISTED or re.search(r"\w", left) or re.search(r"\b[ABCMR]\d", said):
        return None
    out = []
    for m in found:
        name = re.sub(r"[^\W\d_]+", lambda w: w[0].capitalize(), m[2].strip(" .-/"))
        name = re.sub(r"\bMc([a-z])", lambda w: f"Mc{w[1].upper()}", name)
        if not _NAME.fullmatch(name) or bool(m[1]) != bool(m[4]):
            return None
        out.append((f"({name}" if m[1] else name, f"{m[3]})" if m[1] else m[3]))
    return "|".join(([route[1]] if route else []) + [f"{a}\t{b}" for a, b in out])


def font(capital: float):
    """The signs' font with capitals `capital` pixels high."""
    _, y0, _, y1 = lettering.font(1000).getbbox("H")
    return lettering.font(round(1000 * capital / (y1 - y0)))


def _wide(text: str) -> float:
    """A text's width, in heights of a capital."""
    return font(200).getlength(text) / 200


def layout(text: str) -> tuple[tuple[float, float], list[tuple[float, float, str, str, str]]]:
    """The width and height of a sign's board (m), and what's on it: (x, y, words, "l" or "r", colour) each, x and y
    those of the words' left or right end on their line's foot, from the board's top left corner (m, y down)."""
    rows = lines(text)
    left, right = max(_wide(a) for a, _ in rows), max((_wide(b) for _, b in rows if b), default=0.0)
    w = left + (BEFORE_KM + right if right else 0.0) + 2 * EDGE[0]
    h = len(rows) + (len(rows) - 1) * LINE_GAP + 2 * EDGE[1]
    put = []
    for k, (a, b) in enumerate(rows):
        foot = EDGE[1] + 1.0 + k * (1.0 + LINE_GAP)
        put.append((EDGE[0], foot, a, "l", "white" if b else "yellow"))
        if b:
            put.append((w - EDGE[0], foot, b, "r", "white"))
    size = LETTER_M
    return (min(w * size, MOST_M), h * size), [(x * size, y * size, t, end, colour) for x, y, t, end, colour in put]


def _spots(s, limits, numbers, crossed, order) -> list[int]:
    """The stations one way's traffic would have a sign at, in the order it comes to them."""
    s = np.asarray(s, float)
    lim = np.asarray(limits, float)[order]
    way = 1 if order[0] <= order[-1] else -1
    at = [(k, PAST_LIMIT_M) for k in np.flatnonzero((lim[1:] >= LIMIT_MIN) & (lim[:-1] < LIMIT_MIN)) + 1]
    where = {int(i): k for k, i in enumerate(order)}
    at += [(where[i], PAST_JUNCTION_M) for i in crossed]
    out = []
    for k, past in sorted(at):
        target = s[order[k]] + way * past
        i = int(np.clip(np.searchsorted(s, target), 0, len(s) - 1))
        if abs(s[i] - target) <= 5.0 and limits[i] >= LIMIT_MIN and numbers[i] and (
                not out or abs(s[i] - s[out[-1]]) >= APART_M):
            out.append(i)
    return out


def _near(s, i: int, facing: int) -> Iterator[int]:
    """Station `i`, then those up to SHIFT_M on for that traffic, then those up to BACK_M back."""
    for way, most in ((facing, SHIFT_M), (-facing, BACK_M)):
        j = i
        while 0 <= j < len(s) and abs(s[j] - s[i]) <= most:
            yield j
            j += way


def plan(ahead: Callable[[int, int, str], Sequence[Ahead]], s, xy, limits, limits_back=None, *, numbers, crossed=(),
         oneway=None, room: Callable[[int, str, float], bool] | None = None,
         seen: Callable[[int, int], bool] | None = None) -> list[Placed]:
    """The made-up signs along a route: a record each, as if the authority had it. `ahead(station, facing, number)`: the
    places ahead on that road (`providers.osm.ahead`); `limits` per station (km/h), `limits_back` those of the traffic
    against the stations' way; `numbers`: the road's number at each station, None without; `crossed`: the stations where
    another numbered road meets it; `oneway`: the stations with no traffic the other way; `room(station, side, width)`:
    whether the ground beside the road there is level enough for a board that wide; `seen(station, facing)`: whether none
    of the track's own boards is in its way."""
    s, xy = np.asarray(s, float), np.asarray(xy, float)[:, :2]
    out = []
    for facing, lim in ((1, limits), (-1, limits if limits_back is None else limits_back)):
        side = "L" if facing > 0 else "R"
        for i in _spots(s, lim, numbers, crossed, np.arange(len(s))[::facing]):
            if facing < 0 and oneway is not None and oneway[i]:
                continue
            named = chosen(ahead(i, facing, numbers[i]))
            if not named:
                continue
            text = words(numbers[i], [(a.name, max(int(round(a.km)), 1)) for a in named])
            size, _ = layout(text)
            i = next((j for j in _near(s, i, facing) if min(s[j] - s[0], s[-1] - s[j]) >= posted_signs.END_CLEAR_M
                      and (seen is None or seen(j, facing)) and (room is None or room(j, side, size[0]))), None)
            if i is None:
                continue
            out.append(Placed(Sign(id=f"{KIND} {i} {side}", xy=(float(xy[i, 0]), float(xy[i, 1])), kind=KIND, board=size,
                                   source=SOURCE, text=text), i, side, facing))
    return out
