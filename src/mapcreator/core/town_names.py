"""The signs with a town's or a creek's name (G6-1 and G6-2 in the Australian standard AS 1742).

**South Australia's own** come from its published list of road signs, with the names they really have, and stand where the
list has them (`core.posted_signs`, `core.sign_boards`); none is made up on a road in that list. **Elsewhere a town's**
is put up by a rule, with the town's real name from OpenStreetMap:

- where the speed limit on the way in falls to LIMIT_MAX km/h or less, for the traffic coming in, just before the speed
  sign. In that list 6 in 10 of the towns' signs are on the speed sign's own post;
- where a town, village or hamlet is ahead, REACH_M away at most: they stand 600 m from its middle in the middle case,
  and 9 in 10 within 1,540 m;
- one for each way in, at the first such place;
- up to BACK_M further out where one of the track's own boards would hide it (`core.stage_boards.keeps_wide_signs_off`),
  or left out.

**How often that's right:** of 230 South Australian towns, villages and hamlets on a main road with a speed limit of their
own, 64 to 75 in 100 have a sign with their name (27 Dec 2026). A creek's isn't made up: there, 13 to 39 in 100 of the
bridges over a named creek on the main roads have one.

**The sign:** black on white, one line (the ACT's Municipal Infrastructure Standards 12, whose letters are 240 mm high
on main roads); on a road that was no faster than SMALL_KMH, 260 mm high in all, as Transport for NSW lists G6-1.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from mapcreator.core import posted_signs
from mapcreator.core.posted_signs import Placed, Sign

ATTRIBUTION_NOTE = ("The signs with a town's name have its real name, but where they stand is estimated: where the "
                    "town's speed limit begins.")
TOWN, CREEK = "G6-1", "G6-2"
KINDS = (TOWN, CREEK)
SOURCE = "town names"  # of a made-up sign (`Sign.source`)

LIMIT_MAX = 80
REACH_M = (100.0, 2000.0)
AHEAD_DEG = 60.0
BEFORE_M = 2.0  # the speed sign
BACK_M = 100.0  # and as far before it as it's put to be seen past the track's own boards

SMALL_KMH = 80
BOARD_M = {"large": 0.44, "small": 0.26}  # its height
LETTER = {"large": 0.24 / 0.44, "small": 0.16 / 0.26}  # the letters' share of it
WIDE_EM = 0.72  # a capital with its space, over its height
MOST_M = 3.6

_NOT = re.compile(r"\b(NAME|SIGN|UNKNOWN|BOUNDAR|COUNCIL|DISTRICT|STATION|ROAD|RD|PLATE|KM|DOUBLE|SIDED|MISSING|BRIDGE|"
                  r"TUNNEL)|[\d<>\[\](){}=]", re.IGNORECASE)
_NAME = re.compile(r"[^\W\d_][\w '’.&-]{2,27}")


@dataclass(frozen=True)
class Place:
    """A town, village or hamlet: its name, the point the map has for it, and which it is."""

    name: str
    xy: tuple[float, float]
    kind: str = "town"


def name_on(text) -> str | None:
    """The name a sign's record gives, as the sign has it; None where the record says something else."""
    said = " ".join(str(text or "").split())
    return said.upper() if _NAME.fullmatch(said) and not _NOT.search(said) else None


def board(name: str, size: str) -> tuple[float, float]:
    """The width and height of a name's board."""
    h = BOARD_M[size]
    letter = h * LETTER[size]
    return min(max(len(name) * WIDE_EM * letter + 1.2 * letter, 2.5 * h), MOST_M), h


def _falls(limits: np.ndarray) -> list[tuple[int, float]]:
    """Where the limit falls to LIMIT_MAX or less in the way of travel: the first station with the new one, and the old."""
    limits = np.asarray(limits, float)
    at = np.flatnonzero((np.diff(limits) < 0) & (limits[1:] <= LIMIT_MAX)) + 1
    return [(int(i), float(limits[i - 1])) for i in at]


def plan(places: Sequence[Place], s, xy, heading, limits, limits_back=None, oneway=None,
         seen: Callable[[int, int], bool] | None = None) -> list[Placed]:
    """The made-up signs along a route: a record each, as if the authority had it. `limits` per station (km/h), and
    `limits_back` those of the traffic against the stations' way where they differ; `oneway`: the stations with none;
    `seen(station, facing)`: whether none of the track's own boards is in a sign's way."""
    if not places:
        return []
    s, xy = np.asarray(s, float), np.asarray(xy, float)[:, :2]
    at = np.array([p.xy for p in places], float)
    out = []
    for facing, lim in ((1, limits), (-1, limits if limits_back is None else limits_back)):
        order = np.arange(len(s))[::facing]
        done = set()
        for k, before in _falls(np.asarray(lim, float)[order]):
            i = int(order[k])
            if facing < 0 and oneway is not None and oneway[i]:
                continue
            way = np.array([np.cos(heading[i]), np.sin(heading[i])]) * facing
            to = at - xy[i]
            far = np.hypot(*to.T)
            ahead = (far >= REACH_M[0]) & (far <= REACH_M[1]) & (to @ way >= np.cos(np.radians(AHEAD_DEG)) * far)
            if not ahead.any():
                continue
            name = name_on(places[int(np.where(ahead, far, np.inf).argmin())].name)
            if name is None or name in done:
                continue
            back = np.arange(BEFORE_M, BEFORE_M + BACK_M + 1.0) if seen is not None else (BEFORE_M,)
            i = next((j for j in (int(np.clip(np.searchsorted(s, s[i] - facing * m), 0, len(s) - 1)) for m in back)
                      if min(s[j] - s[0], s[-1] - s[j]) >= posted_signs.END_CLEAR_M and (seen is None or seen(j, facing))),
                     None)
            if i is None:
                continue
            done.add(name)
            sign = Sign(id=f"{name} {'forward' if facing > 0 else 'backward'}", xy=(float(xy[i, 0]), float(xy[i, 1])),
                        kind=TOWN, board=board(name, "small" if before <= SMALL_KMH else "large"), source=SOURCE,
                        text=name)
            out.append(Placed(sign, i, "L" if facing > 0 else "R", facing))
    return out
