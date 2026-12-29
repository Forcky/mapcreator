"""What a country's own rules change beside the road: its marker posts, its speed signs and which made-up signs stand.

AUSTRALIA is what every module drew before there was a second country, so it changes nothing. NEW_ZEALAND's figures are
from the NZ Transport Agency Waka Kotahi's own documents, read 27 Dec 2026:
- Edge marker posts (Traffic Control Devices Manual, part 5): the top 0.9 m above the edge of the lane, pairs 100 m apart
  on a straight, at most 3 m from the lane. A driver sees white on the left and yellow on the right; a training site
  for drivers, not the Agency, describes the faces: red strips either side of the white, a red band behind the yellow.
  The Agency's table of spacing in curves couldn't be read, so a curve's posts close up as Australia's do.
- Speed limit signs (R1-1): round, white with a red border and black figures. The gazetted sign for a variable limit is
  0.75 m across, taken for the fixed one too. At a change they stand on both sides, which the manual asks for over 500
  vehicles a day; no open record gives a road's traffic everywhere, so ours always do.
- Curve chevrons are black on yellow, and warranted where the advisory speed is 15 km/h or more under the speed driven:
  the same as Australia's.

Whose stop, give way, no entry and one way signs a country has (`signs`) is drawn by `core.signs`, and Europe's by
`core.european_signs`.

BRITAIN's are from the Department for Transport's own documents, read 29 Dec 2026, and the Highway Code:
- Speed limit signs in miles an hour, round, 0.6 m across for the usual ones, on both sides where a limit starts. The
  national limit's is white with a black stripe: 60 mph, and 70 on a dual carriageway. Curve chevrons are white on black.
  There are no marker posts along ordinary roads.
- Lines (Traffic Signs Manual, chapter 5): dashes and gaps come to 6 m at 40 mph or less and 9 m over it (2.4.3). The
  centre line's are a third dash, and the warning line's two thirds, painted where a driver sees less than table 2-4's
  distances. Two lines, one or both unbroken, where they see less than its shorter ones, and not on a road narrower than
  6.1 m (3.1.4). None on a rural road narrower than 5.5 m (2.2.6).
- A give way line is two rows of 0.6 m dashes, 0.3 m apart (diagram 1003 of the Traffic Signs Regulations and General
  Directions 2016), at the mouth of every side road.

CYPRUS marks and signs its roads as Britain does, in kilometres an hour: 50 in towns, 80 outside and 100 on motorways
(europa.eu, "Road rules and safety: Cyprus", read 29 Dec 2026). Its signs are the Vienna Convention's, red round white,
which it joined in 2016. Its own manual of line lengths isn't published, so they're Britain's.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from mapcreator.core import usual_roads
from mapcreator.core.usual_roads import MILE_KM as MILE_KM
from mapcreator.core.usual_roads import UsualRoads


@dataclass(frozen=True)
class GiveWay:
    """A country's give way line (`core.hold_lines`), metres. `everywhere`: at the mouth of every public side road, not only
    where a sign is mapped."""

    width_m: float = 0.3
    segment_m: float = 0.6
    gap_m: float = 0.6
    rows: int = 1
    apart_m: float = 0.0  # between two rows
    everywhere: bool = False
    # A row of triangles, `segment_m` across their feet and `width_m` tall, their points to the driver who gives way.
    triangles: bool = False
    # With `everywhere`: only where the side road is of a lower class. Elsewhere the car from the right goes first.
    lower_only: bool = False


@dataclass(frozen=True)
class LineRules:
    """A country's centre lines (`core.centre_lines`): marks and gaps in metres at 40 mph or less and over it, and how far
    drivers must see, by speed."""

    slow_to_kmh: float
    ordinary: tuple[tuple[float, float], tuple[float, float]]
    warning: tuple[tuple[float, float], tuple[float, float]]
    lane: tuple[tuple[float, float], tuple[float, float]]
    warn_m: tuple[tuple[float, float], ...]  # (up to km/h, metres), slowest first
    solid_m: tuple[tuple[float, float], ...]
    solid_from_m: float  # the narrowest road with two lines
    solid_from_kmh: float
    width_m: float = 0.10
    apart_m: float = 0.10  # half the way between the two lines' middles


@dataclass(frozen=True)
class RoadRules:
    post_height_m: float = 1.0
    post_straight_m: float = 150.0  # the furthest apart guide posts stand
    # What the driver sees on the left's posts and on the right's: the post's face and its reflector (`furniture.atlas`).
    post_left: tuple[str, str] = ("post", "reflector_red")
    post_right: tuple[str, str] = ("post", "reflector_white")
    disc_m: float = 0.0  # across a round speed sign; 0: the limit is a ring on a rectangular board
    both_sides: bool = False  # whether a new limit's sign stands on the right as well
    posts: bool = True  # whether marker posts stand along a road at all
    mph: bool = False  # whether limits are in miles an hour
    # Limits (as signed) that the sign for the country's own limit stands for, a white disc with a black stripe, unless the
    # map says a road was given that number.
    national_limits: tuple[int, ...] = ()
    chevron: tuple[tuple[int, int, int], tuple[int, int, int]] = ((250, 210, 0), (15, 15, 15))  # its board, its arrow
    # The made-up signs that are drawn to Australian standards (`core.town_names`, `core.distance_signs`,
    # `core.school_zones`, `core.bus_stops`, `core.police_car`) and stand in Australia only.
    australian_signs: bool = True
    # How wide its roads usually are and which lines they have, where that isn't Australia's (`core.usual_roads`).
    usual: UsualRoads | None = None
    centre: LineRules | None = None  # its own centre lines (`core.centre_lines`)
    give_way: GiveWay = GiveWay()
    signs: str = ""  # whose stop, give way, no entry and one way signs: "" Australia's (`core.signs`, `core.european_signs`)
    channels: bool = True  # whether a kerb has a concrete channel along its foot
    chevrons_unlined: bool = True  # whether curve markers stand on a road with no centre line
    # Whether they drive on the right. Such a road is built in a mirror (`core.keep_right`), where they drive on the left, so
    # everything else here is as it is in the mirror: `post_left` is the post on the driver's own side.
    right: bool = False


AUSTRALIA = RoadRules()
NEW_ZEALAND = RoadRules(post_height_m=0.9, post_straight_m=100.0, post_left=("post_left", "reflector_white"),
                        post_right=("post_right", "reflector_yellow"), disc_m=0.75, both_sides=True,
                        australian_signs=False)
BRITAIN = RoadRules(posts=False, disc_m=0.6, both_sides=True, mph=True, national_limits=(60, 70),
                    chevron=((15, 15, 15), (250, 250, 250)), australian_signs=False, usual=usual_roads.BRITAIN,
                    centre=LineRules(
                        slow_to_kmh=65.0, ordinary=((2.0, 4.0), (3.0, 6.0)), warning=((4.0, 2.0), (6.0, 3.0)),
                        lane=((1.0, 5.0), (2.0, 7.0)),
                        warn_m=((49.0, 115.0), (65.0, 160.0), (81.0, 195.0), (97.0, 240.0), (999.0, 275.0)),
                        solid_m=((49.0, 75.0), (65.0, 95.0), (81.0, 120.0), (97.0, 150.0), (999.0, 175.0)),
                        solid_from_m=6.1, solid_from_kmh=80.0),
                    give_way=GiveWay(0.2, 0.6, 0.3, 2, 0.3, True), signs="british", channels=False,
                    chevrons_unlined=False)
CYPRUS = replace(BRITAIN, mph=False, national_limits=(), usual=usual_roads.CYPRUS)
