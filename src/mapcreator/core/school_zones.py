"""The signs at school zones: where one begins, with its limit and hours, and where it ends.

**The zones** are OpenStreetMap's: a road with a limit for some hours of the school day (`maxspeed:conditional`, as in
`40 @ (Mo-Fr 08:00-09:30,14:30-16:00; PH off; SH off)`). 10,200 stretches of road in Australia have one, 1,200 km of
them (14 Dec 2026), and 1 in 3 of New South Wales' schools, 1 in 6 of Queensland's and South Australia's and 1 in 11 of
Victoria's have one within 250 m. A school whose zone isn't mapped gets no signs.

**The signs**, for each way of the traffic, on its left:

- where the zone begins, SCHOOL ZONE with the limit in its red ring and the hours;
- where it ends, END SCHOOL ZONE with the usual limit in New South Wales (its R4-231n), and elsewhere the usual limit's
  own sign, as Queensland's MUTCD (Part 4, clause 3.1.9) has it, unless a speed sign stands there already.

**Their looks:** Transport for NSW's R4-230-1n is black on fluorescent yellow-green above and black on white below, with a
red ring, 900 x 850 mm in its smallest size and 1200 x 1135 in the next, which stands here on roads of 70 km/h or more. How
the words are laid out on it is our own, and the same in every state: an estimate. The triangles painted on the road in New
South Wales (dragon's teeth) aren't drawn: no open source found gives their size.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from mapcreator.core import posted_signs
from mapcreator.core.posted_signs import Placed, Sign

TAG = "maxspeed:conditional"
ATTRIBUTION_NOTE = ("The school zones, their limits and their hours are OpenStreetMap's. That a sign stands at each end, and "
                    "how it looks, is estimated.")
BEGIN, END, LIMIT = KINDS = ("SCHOOL ZONE", "END SCHOOL ZONE", "LIMIT AFTER SCHOOL ZONE")
SOURCE = "school zones"  # of these signs (`Sign.source`)

SMALL_M, LARGE_M, LIMIT_M, BARE_M = (0.9, 0.85), (1.2, 1.135), (0.6, 0.8), (0.9, 0.45)  # the last with no limit on it
LARGE_KMH = 70.0
SPEEDS = (25, 80)  # km/h a school zone's limit is within
STARTS, ENDS = (7.0, 9.5), (14.5, 17.5)  # hours: when a school day's first begins and its last ends
CLOSE_M = 30.0  # a gap in a zone, at a junction mapped as a short way of its own
MIN_M = 60.0
PAST_M = 10.0  # where the limit after a zone is read
SPEED_SIGN_M = 40.0  # no sign for the usual limit with a speed sign this near

_RANGE = re.compile(r"(\d\d?):(\d\d)-(\d\d?):(\d\d)")
_LIMIT = re.compile(r"(\d{2,3})\s*(?:km/h)?\s*@\s*\((.*)\)")


@dataclass(frozen=True)
class Hours:
    """A school zone's limit (km/h) and its hours of the day, from and to."""

    limit: int
    hours: tuple[tuple[float, float], ...]

    @property
    def lines(self) -> list[str]:
        return [_span(a, b) for a, b in self.hours]


def _span(a: float, b: float) -> str:
    def at(h):
        m = round(h * 60) % 60
        return f"{(int(h) - 1) % 12 + 1}" + (f":{m:02d}" if m else "")
    one, two = ("AM" if h < 12 else "PM" for h in (a, b))
    return f"{at(a)}-{at(b)} {two}" if one == two else f"{at(a)} {one}-{at(b)} {two}"


def read(tag) -> Hours | None:
    """The school zone a way's `maxspeed:conditional` gives; None where it's for something else (a shopping street, the
    snow season, the night) or isn't plain."""
    found = _LIMIT.fullmatch(str(tag or "").strip())
    if not found or not SPEEDS[0] <= int(found[1]) <= SPEEDS[1]:
        return None
    days, *rest = (p.strip() for p in found[2].split(";"))
    if not re.match(r"Mo-Fr\b", days) or re.search(r"\b(Sa|Su|PH|SH)\b", days) or any(
            not re.fullmatch(r"(PH|SH)(,\s*(PH|SH))*\s+off", p) for p in rest if p):
        return None
    if re.sub(r"[\s,]", "", _RANGE.sub("", days.removeprefix("Mo-Fr"))):
        return None
    hours = tuple((int(a) + int(b) / 60, int(c) + int(d) / 60) for a, b, c, d in _RANGE.findall(days))
    if len(hours) not in (1, 2) or any(a >= b for a, b in hours) or len(hours) == 2 and hours[0][1] >= hours[1][0]:
        return None
    if not (STARTS[0] <= hours[0][0] <= STARTS[1] and ENDS[0] <= hours[-1][1] <= ENDS[1]):
        return None
    return Hours(int(found[1]), hours)


def zones(runs: Sequence[dict], run, s) -> list[tuple[int, int, Hours]]:
    """The school zones along the route: the first and last station of each, and its limit and hours. `run`: which of
    `runs` (the route's ways, with their tags) each station is on."""
    s, run = np.asarray(s, float), np.asarray(run, int)
    of = [read((r.get("tags") or {}).get(TAG)) for r in runs]
    out: list[tuple[int, int, Hours]] = []
    edges = np.flatnonzero(np.diff(run)) + 1
    for i, j in zip(np.r_[0, edges], np.r_[edges, len(run)]):
        got = of[run[i]]
        if got is None:
            continue
        if out and out[-1][2] == got and s[i] - s[out[-1][1]] <= CLOSE_M:
            out[-1] = (out[-1][0], int(j) - 1, got)
        else:
            out.append((int(i), int(j) - 1, got))
    return [z for z in out if s[z[1]] - s[z[0]] >= MIN_M]


def plan(runs: Sequence[dict], run, s, xy, limits, limits_back=None, oneway=None, speed: Sequence[tuple[int, str]] = (),
         end_signs=None) -> list[Placed]:
    """The signs along the route, as records (`core.posted_signs`) for `core.sign_boards` to put up. `limits` per station
    (km/h) for the traffic going as the stations run and `limits_back` for the other; `oneway`: the stations with none of
    the other; `speed`: the station and side of each speed sign; `end_signs(xy)`: whether a zone there ends with END
    SCHOOL ZONE."""
    s, xy = np.asarray(s, float), np.asarray(xy, float)[:, :2]
    limits = np.asarray(limits, float)
    back = limits if limits_back is None else np.asarray(limits_back, float)
    out = []
    for first, last, z in zones(runs, run, s):
        for facing, lim, begin, end in ((1, limits, first, last), (-1, back, last, first)):
            if facing < 0 and oneway is not None and (oneway[first] or oneway[last]):
                continue
            side = "L" if facing > 0 else "R"

            def put(i, kind, size, value=None, text=None):
                if min(s[i] - s[0], s[-1] - s[i]) >= posted_signs.END_CLEAR_M:
                    out.append(Placed(Sign(f"{kind} {i} {side}", (float(xy[i, 0]), float(xy[i, 1])), kind, value=value,
                                           board=size, source=SOURCE, text=text), i, side, facing))

            beyond = int(np.clip(np.searchsorted(s, s[end] + facing * PAST_M), 0, len(s) - 1))
            usual = [int(v) if np.isfinite(v) else None
                     for v in (lim[begin], lim[beyond] if np.isfinite(lim[beyond]) else lim[end])]
            size = LARGE_M if (usual[0] or 0) >= LARGE_KMH else SMALL_M
            put(begin, BEGIN, size, z.limit, "|".join(z.lines))
            if end_signs is not None and end_signs(xy[end]):
                put(end, END, BARE_M if usual[1] is None else size, usual[1])
            elif usual[1] is not None and not any(sd == side and abs(s[i] - s[end]) < SPEED_SIGN_M for i, sd in speed):
                put(end, LIMIT, LIMIT_M, usual[1])
    return out
