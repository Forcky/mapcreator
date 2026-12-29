"""How wide a country's roads usually are, and which lines are painted on them, where the map doesn't say.

`core.section` has Australia's, by the road's class. Another country's are `UsualRoads`, one of its `core.road_rules`: the
route stage reads each road's tags through `with_usual`, which adds what's usual under names of our own (`WIDTH`,
`LINES`), and everything that draws a road from its tags, the route's or a side road's, finds it there. They're never
written out as OpenStreetMap's.

`BRITAIN`'s, for a road with no `width`:
- **Widths** by class, as mapped where somebody measured (OpenStreetMap, 21 Dec 2026, 45,000 widths; the lower quarter and
  the middle of rural roads with two lanes): A roads 6.4 to 9 m, B roads 6 to 8, minor roads 4.5 to 5, and with one lane
  2.8 to 3; streets 5.5. Many of the higher ones are a round 10 m, so these are nearer the lower. The Highways standard for
  a new trunk road is 7.3 m (Design Manual for Roads and Bridges, CD 127).
- **Lines:** no centre line on a rural road narrower than 5.5 m (Traffic Signs Manual, chapter 5, 2.2.6), nor on a
  residential street. Edge lines on A roads and wider B roads out of town: the chapter has them for unlit roads and
  leaves to each council which ones.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

WIDTH = "mapcreator:width"  # metres, as `width` would be
LINES = "mapcreator:lines"  # NONE, CENTRE or EDGED
TAGS = (WIDTH, LINES)
NONE, CENTRE, EDGED = "none", "centre", "edged"
KINDS = ("", NONE, CENTRE, EDGED)  # in section.npz, by number; "": the road's texture has its lines
MILE_KM = 1.609344
ONE_WAY = ("yes", "true", "1", "-1")
LOCAL = ("residential", "living_street", "road")


@dataclass(frozen=True)
class UsualRoads:
    lane_m: Mapping[str, float]  # by class: one lane, where the map counts them (two or more)
    single_m: Mapping[str, float]  # a road mapped with one lane
    unsaid_m: Mapping[str, float]  # and one that says nothing
    line_from_m: float = 5.5  # the narrowest road with a centre line
    edged: tuple[str, ...] = ("motorway", "trunk", "primary", "secondary")  # with edge lines out of town...
    edged_from_m: float = 6.0  # ...from this wide

    def width(self, tags: Mapping[str, str]) -> float:
        base = tags.get("highway", "").removesuffix("_link")
        lane, lanes = self.lane_m[base], str(tags.get("lanes") or "")
        if lanes.isdigit() and 1 <= int(lanes) <= 6:
            return int(lanes) * lane if int(lanes) > 1 else self.single_m[base]
        if tags.get("oneway") in ONE_WAY:
            return lane * (1 if tags["highway"].endswith("_link") else 2) + (0.5 if tags["highway"].endswith("_link") else 0.0)
        return self.unsaid_m[base]

    def lines(self, tags: Mapping[str, str], width_m: float) -> str:
        base, said = tags.get("highway", "").removesuffix("_link"), tags.get("lane_markings")
        if said == "no" or str(tags.get("lanes") or "") == "1" and tags.get("oneway") not in ONE_WAY:
            return NONE
        if said is None and (base in LOCAL or width_m < self.line_from_m):
            return NONE
        return EDGED if base in self.edged and width_m >= self.edged_from_m and out_of_town(tags) else CENTRE


def out_of_town(tags: Mapping[str, str]) -> bool:
    """By the speed limit, over 40 mph; with none mapped, by there being no street lights or footpaths."""
    limit = limit_kmh(tags)
    if limit is not None:
        return limit > 65.0
    return tags.get("lit") != "yes" and not any(k.startswith("sidewalk") and v not in ("no", "none") for k, v in tags.items())


def limit_kmh(tags: Mapping[str, str]) -> float | None:
    parts = str(tags.get("maxspeed") or "").split()
    if len(parts) in (1, 2) and parts[0].isdigit() and parts[1:] in ([], ["km/h"], ["mph"]):
        return float(parts[0]) * (MILE_KM if parts[1:] == ["mph"] else 1.0)
    return None


def with_usual(tags: dict[str, str], usual: UsualRoads | None) -> dict[str, str]:
    """A road's tags, with what's usual there added. A track, a driveway, a race track and an unsealed road keep the
    builder's own rules."""
    from mapcreator.core import section

    if usual is None or tags.get("highway", "").removesuffix("_link") not in usual.lane_m:
        return tags
    if section.loose(section.surface_class(tags)):
        return tags
    mapped = section._parse_metres(tags.get("width"))
    ok = mapped is not None and 0 < mapped <= section.MAX_WIDTH
    width = max(mapped if ok else usual.width(tags), section.MIN_WIDTH)
    return {**tags, **({} if ok else {WIDTH: f"{width:g}"}), LINES: usual.lines(tags, width)}


def on(data: dict, usual: UsualRoads | None) -> dict:
    """`with_usual` on every way of an answer in Overpass's form."""
    if usual is None:
        return data
    return {**data, "elements": [{**e, "tags": with_usual(e["tags"], usual)} if e.get("type") == "way" and e.get("tags")
                                 else e for e in data["elements"]]}


BRITAIN = UsualRoads(
    lane_m={"motorway": 3.65, "trunk": 3.65, "primary": 3.35, "secondary": 3.1, "tertiary": 2.8, "unclassified": 2.75,
            "residential": 2.75, "living_street": 2.5, "road": 2.75},
    single_m={"motorway": 4.5, "trunk": 4.5, "primary": 4.0, "secondary": 3.6, "tertiary": 3.2, "unclassified": 3.0,
              "residential": 3.6, "living_street": 3.2, "road": 3.0},
    unsaid_m={"motorway": 7.3, "trunk": 7.3, "primary": 6.7, "secondary": 6.1, "tertiary": 5.0, "unclassified": 3.5,
              "residential": 5.5, "living_street": 5.0, "road": 3.5})
# Few Cypriot roads have a width mapped (560, 21 Dec 2026): streets 6 to 8 m, the middle of two-lane ones 6, minor roads 4 to 5.
# The B and E roads', most of which are mapped with two lanes, are estimates.
CYPRUS = UsualRoads(
    lane_m={**BRITAIN.lane_m, "primary": 3.5, "tertiary": 2.75}, single_m=BRITAIN.single_m,
    unsaid_m={"motorway": 7.3, "trunk": 7.3, "primary": 7.0, "secondary": 6.2, "tertiary": 5.5, "unclassified": 4.5,
              "residential": 6.5, "living_street": 5.0, "road": 4.5})
