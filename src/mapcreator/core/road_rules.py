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
"""

from __future__ import annotations

from dataclasses import dataclass

MILE_KM = 1.609344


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


AUSTRALIA = RoadRules()
NEW_ZEALAND = RoadRules(post_height_m=0.9, post_straight_m=100.0, post_left=("post_left", "reflector_white"),
                        post_right=("post_right", "reflector_yellow"), disc_m=0.75, both_sides=True,
                        australian_signs=False)
BRITAIN = RoadRules(posts=False, disc_m=0.6, both_sides=True, mph=True, national_limits=(60, 70),
                    chevron=((15, 15, 15), (250, 250, 250)), australian_signs=False)
