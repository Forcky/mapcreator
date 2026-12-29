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
from dataclasses import dataclass, replace

WIDTH = "mapcreator:width"  # metres, as `width` would be
LINES = "mapcreator:lines"  # NONE, CENTRE, EDGED or BROKEN
PAVING = "mapcreator:paving"  # one of `cobbles.KINDS`, where a country's `surface` means something else by it
TAGS = (WIDTH, LINES, PAVING)
NONE, CENTRE, EDGED = "none", "centre", "edged"
BROKEN = "broken"  # broken edge lines and nothing down the middle, as on narrow roads in Norway and Slovakia
KINDS = ("", NONE, CENTRE, EDGED, BROKEN)  # in section.npz, by number; "": the road's texture has its lines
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
    # A two-way road mapped with one lane, where mappers mean there's no line down its middle, not that one car fits.
    shared_m: Mapping[str, float] | None = None
    # Roads out of town with BROKEN edge lines where they're too narrow for a centre line, from this wide.
    broken: tuple[str, ...] = ()
    broken_from_m: float = 0.0
    # A road whose `lane_markings` say it has no lines, by class, where mappers say it of the narrower ones. With one of these a
    # road that has lines is taken for two lanes too, whether or not they're counted.
    unlined_m: Mapping[str, float] | None = None
    # Where the lines say what the limit is, as in the Netherlands: what holds instead on a road signed at 60 km/h, an
    # `open_road`, which has broken edge lines or none; and up to which limit no road has any.
    slow: UsualRoads | None = None
    open_road: bool = False
    bare_to_kmh: float = 0.0
    stones: str = ""  # what its `paving_stones` are, of `cobbles.KINDS`: "" for the blocks they are elsewhere

    def at(self, tags: Mapping[str, str]) -> UsualRoads:
        limit = limit_kmh(tags) if self.slow is not None else None
        return self.slow if limit is not None and 55.0 < limit < 65.0 else self

    def width(self, tags: Mapping[str, str]) -> float:
        base = tags.get("highway", "").removesuffix("_link")
        lane, lanes = self.lane_m[base], str(tags.get("lanes") or "")
        if lanes.isdigit() and 1 <= int(lanes) <= 6:
            if int(lanes) > 1:
                return int(lanes) * lane
            return (self.single_m if self.shared_m is None or tags.get("oneway") in ONE_WAY else self.shared_m)[base]
        said = tags.get("lane_markings") if self.unlined_m is not None and tags.get("oneway") not in ONE_WAY else None
        if said == "yes":
            return 2 * lane
        if said == "no" and base in self.unlined_m:
            return self.unlined_m[base]
        if tags.get("oneway") in ONE_WAY:
            return lane * (1 if tags["highway"].endswith("_link") else 2) + (0.5 if tags["highway"].endswith("_link") else 0.0)
        # A minor road people pay to drive, as the Grossglockner's is, was built for coaches full of visitors. An estimate. A
        # forest road with a toll has a lower class.
        return self.unsaid_m["secondary" if base == "tertiary" and tags.get("toll") == "yes" else base]

    def lines(self, tags: Mapping[str, str], width_m: float) -> str:
        base, said = tags.get("highway", "").removesuffix("_link"), tags.get("lane_markings")
        narrow = str(tags.get("lanes") or "") == "1" and tags.get("oneway") not in ONE_WAY
        if self.bare_to_kmh and (limit_kmh(tags) or 1e3) <= self.bare_to_kmh and said != "yes":
            return NONE
        if self.open_road:
            return BROKEN if base in self.broken and said != "no" and width_m >= self.broken_from_m else NONE
        outside = out_of_town(tags)
        if said == "no" or narrow or said is None and (base in LOCAL or width_m < self.line_from_m):
            return BROKEN if base in self.broken and width_m >= self.broken_from_m and outside else NONE
        return EDGED if base in self.edged and width_m >= self.edged_from_m and outside else CENTRE


def out_of_town(tags: Mapping[str, str]) -> bool:
    """By the speed limit, over 40 mph; with none mapped, or 60 km/h, by there being no street lights or footpaths."""
    limit = limit_kmh(tags)
    if limit is not None and not (55.0 < limit < 65.0 and "mph" not in tags["maxspeed"]):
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
    usual, stones = usual.at(tags), usual.stones
    mapped = section._parse_metres(tags.get("width"))
    ok = mapped is not None and 0 < mapped <= section.MAX_WIDTH
    width = max(mapped if ok else usual.width(tags), section.MIN_WIDTH)
    paved = str(tags.get("surface") or "").partition(":")[0] == "paving_stones" and stones
    return {**tags, **({} if ok else {WIDTH: f"{width:g}"}), LINES: usual.lines(tags, width), **({PAVING: stones} if paved else {})}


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
# The Alps': the middle of what's mapped in Switzerland (21 Dec 2026, 16,000 widths; rural and town together): two lanes 7 m on
# a main road, 6.5 on a secondary one and 6 on a tertiary one, nothing said 5.5 for a tertiary road, 3.5 for a lesser one and
# 4.7 for a street. A main road mapped with one lane is 7 m wide there too: it has a lane down its middle for cars both ways
# between two for bicycles. A centre line is painted from 6 m, and at 5.8 where there's no room for that (canton of Lucerne).
ALPS = UsualRoads(
    lane_m={"motorway": 3.75, "trunk": 3.6, "primary": 3.5, "secondary": 3.25, "tertiary": 3.0, "unclassified": 2.6,
            "residential": 2.9, "living_street": 2.5, "road": 2.6},
    single_m={"motorway": 4.5, "trunk": 4.5, "primary": 4.5, "secondary": 4.5, "tertiary": 4.0, "unclassified": 3.0,
              "residential": 4.0, "living_street": 3.5, "road": 3.0},
    unsaid_m={"motorway": 7.5, "trunk": 7.3, "primary": 7.0, "secondary": 6.0, "tertiary": 5.5, "unclassified": 3.5,
              "residential": 4.7, "living_street": 4.5, "road": 3.5}, line_from_m=5.8,
    shared_m={"motorway": 7.0, "trunk": 7.0, "primary": 7.0, "secondary": 6.5, "tertiary": 5.5, "unclassified": 3.0,
              "residential": 4.0, "living_street": 4.0, "road": 3.0})
# Austria's (40,000 mapped widths, tracks among them) are as wide on its main roads, and narrower below them.
AUSTRIA = UsualRoads(
    lane_m={**ALPS.lane_m, "secondary": 3.0, "tertiary": 2.7, "unclassified": 2.5, "residential": 2.5, "road": 2.5},
    single_m=ALPS.single_m,
    unsaid_m={**ALPS.unsaid_m, "tertiary": 5.0, "residential": 4.2, "living_street": 5.0}, line_from_m=5.5,
    shared_m={**ALPS.shared_m, "secondary": 5.0, "tertiary": 4.0, "residential": 3.0, "living_street": 3.0})
# Slovenia's are narrower (4,000 mapped widths): 5 m for a secondary road with two lanes, 4 to 4.5 for a tertiary one.
SLOVENIA = UsualRoads(
    lane_m={**ALPS.lane_m, "secondary": 2.75, "tertiary": 2.5, "unclassified": 2.2, "residential": 2.4, "road": 2.2},
    single_m={**ALPS.single_m, "tertiary": 3.5, "residential": 3.5},
    unsaid_m={**ALPS.unsaid_m, "secondary": 5.5, "tertiary": 4.5, "unclassified": 3.2, "residential": 3.7, "road": 3.2},
    line_from_m=5.5)
# Norway's (3,900 mapped widths, 21 Dec 2026): a main road with two lanes 7 m wide, a county road 5 to 5.5 m, a municipal one
# 3 to 5. Mappers there say of a road whether it has lines, and it's the ones under 6 m that don't have one down the middle.
NORWAY = UsualRoads(
    lane_m={"motorway": 3.75, "trunk": 3.5, "primary": 3.4, "secondary": 3.2, "tertiary": 3.0, "unclassified": 2.6,
            "residential": 2.8, "living_street": 2.5, "road": 2.6},
    single_m={"motorway": 4.5, "trunk": 4.5, "primary": 4.2, "secondary": 4.0, "tertiary": 3.7, "unclassified": 3.2,
              "residential": 3.8, "living_street": 3.5, "road": 3.2},
    unsaid_m={"motorway": 7.5, "trunk": 7.0, "primary": 5.6, "secondary": 5.0, "tertiary": 4.8, "unclassified": 3.7,
              "residential": 4.6, "living_street": 4.5, "road": 3.7}, line_from_m=6.0,
    shared_m={"motorway": 7.0, "trunk": 4.2, "primary": 4.0, "secondary": 3.8, "tertiary": 3.7, "unclassified": 3.2,
              "residential": 3.8, "living_street": 3.5, "road": 3.2},
    broken=("trunk", "primary", "secondary", "tertiary"), broken_from_m=3.5,
    unlined_m={"trunk": 5.8, "primary": 5.4, "secondary": 5.0, "tertiary": 4.8})
# Belgium's (24,000 mapped widths, many of them rounded to a metre): a main road 6 to 7 m, a tertiary one 5, a lane between
# fields 3, a street 4 to 5.6. A centre line needs lanes of 2.75 m.
BELGIUM = UsualRoads(
    lane_m={"motorway": 3.75, "trunk": 3.5, "primary": 3.3, "secondary": 2.95, "tertiary": 2.75, "unclassified": 2.4,
            "residential": 2.7, "living_street": 2.5, "road": 2.4},
    single_m={"motorway": 4.5, "trunk": 4.5, "primary": 4.0, "secondary": 3.8, "tertiary": 3.6, "unclassified": 3.0,
              "residential": 3.8, "living_street": 3.5, "road": 3.0},
    unsaid_m={"motorway": 7.5, "trunk": 7.0, "primary": 6.6, "secondary": 5.8, "tertiary": 5.2, "unclassified": 3.2,
              "residential": 5.0, "living_street": 4.5, "road": 3.2}, line_from_m=5.5,
    shared_m={"motorway": 7.0, "trunk": 6.0, "primary": 5.5, "secondary": 4.5, "tertiary": 4.2, "unclassified": 3.0,
              "residential": 4.0, "living_street": 3.8, "road": 3.0})
# Luxembourg has 900 mapped widths, of its lesser roads, as wide as Belgium's. Its main roads' are estimates.
LUXEMBOURG = UsualRoads(
    lane_m={**BELGIUM.lane_m, "primary": 3.4}, single_m=BELGIUM.single_m,
    unsaid_m={**BELGIUM.unsaid_m, "primary": 6.8, "tertiary": 5.0, "residential": 4.8}, line_from_m=5.5,
    shared_m=BELGIUM.shared_m)
# Slovakia's (2,700 mapped widths, most of them streets'): its tertiary roads 5 to 6 m. The two classes above are by its
# standard road widths, as an estimate.
SLOVAKIA = UsualRoads(
    lane_m={"motorway": 3.75, "trunk": 3.5, "primary": 3.5, "secondary": 3.25, "tertiary": 3.0, "unclassified": 2.5,
            "residential": 2.7, "living_street": 2.5, "road": 2.5},
    single_m={"motorway": 4.5, "trunk": 4.5, "primary": 4.2, "secondary": 4.0, "tertiary": 3.5, "unclassified": 3.0,
              "residential": 3.7, "living_street": 3.5, "road": 3.0},
    unsaid_m={"motorway": 7.5, "trunk": 7.5, "primary": 7.2, "secondary": 6.5, "tertiary": 5.5, "unclassified": 3.4,
              "residential": 4.5, "living_street": 4.8, "road": 3.4}, line_from_m=6.0,
    edged=("motorway", "trunk", "primary", "secondary", "tertiary"),
    shared_m={"motorway": 7.0, "trunk": 5.5, "primary": 5.0, "secondary": 4.5, "tertiary": 4.0, "unclassified": 3.0,
              "residential": 3.8, "living_street": 3.8, "road": 3.0},
    broken=("trunk", "primary", "secondary", "tertiary"), broken_from_m=5.0)
# Germany's (47,000 mapped widths in seven areas, 21 Dec 2026, the parking along streets in many): main roads out of town 7.5 to
# 8 m, the asphalt outside their edge lines too, state roads 6 to 8 where lanes are counted and 6 where they aren't, district roads 6 and 5.
# Mappers say of a third of the state and district roads that they have no lines, most of them with no lanes counted either, so
# those have a line from 6 m up.
GERMANY = UsualRoads(
    lane_m={"motorway": 3.75, "trunk": 3.5, "primary": 3.5, "secondary": 3.2, "tertiary": 3.0, "unclassified": 2.6,
            "residential": 2.9, "living_street": 2.5, "road": 2.6},
    single_m={"motorway": 4.5, "trunk": 4.5, "primary": 4.2, "secondary": 4.0, "tertiary": 3.7, "unclassified": 3.2,
              "residential": 3.8, "living_street": 3.5, "road": 3.2},
    unsaid_m={"motorway": 7.5, "trunk": 7.5, "primary": 6.5, "secondary": 5.9, "tertiary": 5.3, "unclassified": 3.6,
              "residential": 5.0, "living_street": 4.6, "road": 3.6}, line_from_m=6.0,
    edged=("motorway", "trunk", "primary", "secondary", "tertiary"),
    shared_m={"motorway": 7.0, "trunk": 6.0, "primary": 5.8, "secondary": 5.0, "tertiary": 4.4, "unclassified": 3.2,
              "residential": 4.0, "living_street": 3.8, "road": 3.2},
    unlined_m={"primary": 6.2, "secondary": 5.8, "tertiary": 5.3, "unclassified": 3.6, "residential": 5.0})
# France's (seven areas, 21 Dec 2026: 5,000 mapped widths, most of them of narrow roads, so main roads' are estimates). Two
# lanes are counted, or `lane_markings=no` said, of enough roads to tell how many have a centre line: nine in ten national and
# main departmental roads, four in five of the next class, three in five of the third and three in ten of the rest.
FRANCE = UsualRoads(
    lane_m={"motorway": 3.5, "trunk": 3.5, "primary": 3.2, "secondary": 3.0, "tertiary": 2.7, "unclassified": 2.6,
            "residential": 2.7, "living_street": 2.5, "road": 2.6},
    single_m={"motorway": 4.5, "trunk": 4.2, "primary": 4.0, "secondary": 3.8, "tertiary": 3.6, "unclassified": 3.0,
              "residential": 3.6, "living_street": 3.5, "road": 3.0},
    unsaid_m={"motorway": 7.0, "trunk": 7.0, "primary": 6.4, "secondary": 5.8, "tertiary": 5.2, "unclassified": 3.6,
              "residential": 4.8, "living_street": 4.5, "road": 3.6}, line_from_m=5.2,
    edged=("motorway", "trunk", "primary"),
    shared_m={"motorway": 7.0, "trunk": 5.8, "primary": 5.0, "secondary": 4.6, "tertiary": 4.2, "unclassified": 3.2,
              "residential": 3.8, "living_street": 3.8, "road": 3.2},
    unlined_m={"primary": 5.6, "secondary": 5.0, "tertiary": 4.6, "unclassified": 3.6, "residential": 4.8})
# Portugal's (12,000 mapped widths, 21 Dec 2026): two lanes 6.5 m on national roads and 5 to 5.5 on municipal ones, a lane
# between fields 4, streets 4. Mappers say of three in ten of the third class that it has no lines.
PORTUGAL = UsualRoads(
    lane_m={"motorway": 3.75, "trunk": 3.5, "primary": 3.25, "secondary": 3.15, "tertiary": 2.75, "unclassified": 2.5,
            "residential": 2.9, "living_street": 2.5, "road": 2.5},
    single_m={"motorway": 4.5, "trunk": 4.2, "primary": 4.0, "secondary": 3.8, "tertiary": 3.6, "unclassified": 3.2,
              "residential": 3.6, "living_street": 3.2, "road": 3.2},
    unsaid_m={"motorway": 7.5, "trunk": 7.0, "primary": 6.4, "secondary": 5.8, "tertiary": 5.0, "unclassified": 3.8,
              "residential": 4.2, "living_street": 3.4, "road": 3.8}, line_from_m=5.5,
    shared_m={"motorway": 7.0, "trunk": 5.8, "primary": 5.0, "secondary": 4.6, "tertiary": 4.2, "unclassified": 3.6,
              "residential": 4.0, "living_street": 3.4, "road": 3.6},
    unlined_m={"primary": 5.6, "secondary": 5.2, "tertiary": 4.8, "unclassified": 3.8, "residential": 4.2})
# Denmark's (6,000 mapped widths, few of main roads): numbered roads 7 to 8 m, two lanes of the third class 6 and those with none
# counted 5, lanes 3.5. No line down the middle under 5.6 m, two lanes of 2.8. Narrower ones out of town have broken edge lines.
DENMARK = UsualRoads(
    lane_m={"motorway": 3.75, "trunk": 3.6, "primary": 3.6, "secondary": 3.5, "tertiary": 3.0, "unclassified": 2.6,
            "residential": 2.9, "living_street": 2.7, "road": 2.6},
    single_m={"motorway": 4.5, "trunk": 4.2, "primary": 4.2, "secondary": 4.0, "tertiary": 3.6, "unclassified": 3.2,
              "residential": 3.8, "living_street": 3.8, "road": 3.2},
    unsaid_m={"motorway": 7.5, "trunk": 7.5, "primary": 7.2, "secondary": 6.6, "tertiary": 5.3, "unclassified": 3.6,
              "residential": 5.2, "living_street": 5.0, "road": 3.6}, line_from_m=5.6,
    shared_m={"motorway": 7.0, "trunk": 6.0, "primary": 5.8, "secondary": 5.4, "tertiary": 4.8, "unclassified": 3.5,
              "residential": 4.2, "living_street": 4.2, "road": 3.5},
    broken=("primary", "secondary", "tertiary"), broken_from_m=4.5,
    unlined_m={"primary": 6.0, "secondary": 5.8, "tertiary": 5.0, "unclassified": 3.6, "residential": 5.2})
# Sweden's (54,000 mapped widths, shoulders and all): 8 m on national roads and 7 on the counties' main ones, 6 on the third
# class and 3.5 on those of its roads, gravel for the most part, mapped with one lane; lanes 4, streets 6. Mappers say of
# half the third class's two-lane roads that they have no line down the middle, so one starts at 6 m, not the rules' 5.5.
SWEDEN = UsualRoads(
    lane_m={"motorway": 3.75, "trunk": 3.9, "primary": 3.8, "secondary": 3.5, "tertiary": 3.0, "unclassified": 2.7,
            "residential": 3.2, "living_street": 2.8, "road": 2.7},
    single_m={"motorway": 5.0, "trunk": 5.2, "primary": 5.0, "secondary": 4.6, "tertiary": 3.5, "unclassified": 3.2,
              "residential": 4.0, "living_street": 3.8, "road": 3.2},
    unsaid_m={"motorway": 8.0, "trunk": 7.5, "primary": 7.4, "secondary": 6.6, "tertiary": 5.8, "unclassified": 4.0,
              "residential": 5.6, "living_street": 5.0, "road": 4.0}, line_from_m=6.0,
    edged=("motorway", "trunk", "primary", "secondary", "tertiary"),
    shared_m={"motorway": 7.5, "trunk": 6.5, "primary": 6.0, "secondary": 5.0, "tertiary": 3.5, "unclassified": 3.2,
              "residential": 4.2, "living_street": 3.8, "road": 3.2},
    broken=("trunk", "primary", "secondary", "tertiary"), broken_from_m=5.5,
    unlined_m={"trunk": 6.4, "primary": 6.2, "secondary": 6.0, "tertiary": 5.5, "unclassified": 4.0, "residential": 5.6})
# Estonia has few mapped widths (700, most of them streets'), so its State roads' are estimates: a line down the middle starts at
# 7 m, and narrower main and support roads have edge lines alone. Many of the lesser ones are gravel.
ESTONIA = UsualRoads(
    lane_m={**SWEDEN.lane_m, "trunk": 3.75, "primary": 3.6, "secondary": 3.5, "tertiary": 3.2}, single_m=SWEDEN.single_m,
    unsaid_m={**SWEDEN.unsaid_m, "trunk": 7.5, "primary": 7.2, "secondary": 7.0, "tertiary": 6.0, "unclassified": 4.2},
    line_from_m=7.0, edged=("motorway", "trunk", "primary", "secondary"),
    shared_m={**SWEDEN.shared_m, "secondary": 5.5, "tertiary": 4.8}, broken=("trunk", "primary", "secondary"), broken_from_m=5.5,
    unlined_m={"trunk": 6.8, "primary": 6.6, "secondary": 6.4, "tertiary": 6.0, "unclassified": 4.2, "residential": 5.6})
# Poland's (24,000 mapped widths, 21 Dec 2026): national roads 7 to 8 m, the counties' 6 to 7, districts' two-lane ones 6 and those with
# no lanes counted 5 to 5.5, lanes 3 to 4, streets 3.5 to 5. Mappers say of half the districts' two-lane roads that they have no
# lines.
POLAND = UsualRoads(
    lane_m={"motorway": 3.75, "trunk": 3.5, "primary": 3.5, "secondary": 3.1, "tertiary": 2.9, "unclassified": 2.6,
            "residential": 2.75, "living_street": 2.5, "road": 2.6},
    single_m={"motorway": 4.5, "trunk": 4.5, "primary": 4.2, "secondary": 4.0, "tertiary": 3.6, "unclassified": 3.2,
              "residential": 3.8, "living_street": 3.8, "road": 3.2},
    unsaid_m={"motorway": 7.5, "trunk": 7.0, "primary": 7.0, "secondary": 6.1, "tertiary": 5.3, "unclassified": 3.8,
              "residential": 4.7, "living_street": 4.7, "road": 3.8}, line_from_m=5.8,
    edged=("motorway", "trunk", "primary", "secondary"),
    shared_m={"motorway": 7.0, "trunk": 6.0, "primary": 5.5, "secondary": 5.0, "tertiary": 4.4, "unclassified": 3.6,
              "residential": 4.0, "living_street": 4.0, "road": 3.6},
    unlined_m={"primary": 6.0, "secondary": 5.6, "tertiary": 5.2, "unclassified": 3.8, "residential": 4.7})
# The United States' say next to nothing: hardly a road there has a width mapped (seventeen areas, 21 Dec 2026). These are within the
# ranges its designers work to: a lane of 11 to 12 ft on main roads, 10 to 12 on collectors and 9 to 12 on local ones (AASHTO's
# Green Book, in the Federal Highway Administration's "Mitigation Strategies for Design Exceptions", 2007, table 3), and a
# street wide enough to park on. Paved roads under 5.5 m have no line here, though the manual allows one from 4.9.
USA = UsualRoads(
    lane_m={"motorway": 3.66, "trunk": 3.6, "primary": 3.5, "secondary": 3.35, "tertiary": 3.05, "unclassified": 2.9,
            "residential": 3.6, "living_street": 2.9, "road": 2.9},
    single_m={"motorway": 4.9, "trunk": 4.9, "primary": 4.6, "secondary": 4.3, "tertiary": 4.0, "unclassified": 3.4,
              "residential": 3.8, "living_street": 3.6, "road": 3.4},
    unsaid_m={"motorway": 7.3, "trunk": 7.2, "primary": 7.0, "secondary": 6.7, "tertiary": 6.1, "unclassified": 5.2,
              "residential": 7.2, "living_street": 5.4, "road": 5.2}, line_from_m=5.5,
    edged=("motorway", "trunk", "primary", "secondary", "tertiary"))
# Canada's say as little (nineteen areas, 21 Dec 2026: 800, nearly all of town streets, 7.3 to 10 m wide). A lane is 3.6 m on
# British Columbia's main roads and 3.25 to 3.6 on its quiet ones; in Québec 3.3 to 3.7 on national roads, 3.0 to 3.5 on regional
# ones and 3.0 to 3.3 on the rest, the first of each under 500 vehicles a day (both provinces' design guides). Those are for new
# roads, so these are a little under them. Country roads there are often mapped as `residential`, from the government's own map.
CANADA = replace(
    USA, line_from_m=5.9, edged=("motorway", "trunk", "primary", "secondary"),
    lane_m={**USA.lane_m, "motorway": 3.7, "secondary": 3.4, "tertiary": 3.15, "residential": 3.4},
    unsaid_m={**USA.unsaid_m, "secondary": 6.8, "tertiary": 6.3, "residential": 6.8})
QUEBEC = replace(
    CANADA, lane_m={**CANADA.lane_m, "primary": 3.4, "secondary": 3.2, "tertiary": 3.0},
    unsaid_m={**CANADA.unsaid_m, "primary": 6.8, "secondary": 6.4, "tertiary": 6.0})
# The Netherlands' lines go by the limit, which the map has nearly everywhere. A main road out of town is signed at 80 and has 7 to 7.5 m,
# with two lines down the middle; one at 60 has none, and broken lines along its edges from 4.5 m; and so has none a street signed at 30.
# Hardly a width is mapped: these are from its designers' tables (Delft's, Noord-Brabant's, Rheden's). Streets are of brick.
NETHERLANDS = UsualRoads(
    lane_m={"motorway": 3.5, "trunk": 3.6, "primary": 3.6, "secondary": 3.5, "tertiary": 3.2, "unclassified": 2.8,
            "residential": 2.6, "living_street": 2.5, "road": 2.6},
    single_m={"motorway": 4.2, "trunk": 4.2, "primary": 4.0, "secondary": 3.8, "tertiary": 3.6, "unclassified": 3.2,
              "residential": 3.6, "living_street": 3.4, "road": 3.2},
    unsaid_m={"motorway": 7.5, "trunk": 7.3, "primary": 7.2, "secondary": 7.0, "tertiary": 6.2, "unclassified": 5.0,
              "residential": 5.0, "living_street": 4.8, "road": 4.5}, line_from_m=5.8,
    edged=("motorway", "trunk", "primary", "secondary", "tertiary", "unclassified"), bare_to_kmh=30.0, stones="bricks",
    slow=UsualRoads(
        lane_m={"motorway": 3.5, "trunk": 3.1, "primary": 3.1, "secondary": 3.0, "tertiary": 2.9, "unclassified": 2.6,
                "residential": 2.5, "living_street": 2.4, "road": 2.4},
        single_m={"motorway": 4.2, "trunk": 4.0, "primary": 3.8, "secondary": 3.6, "tertiary": 3.4, "unclassified": 3.0,
                  "residential": 3.0, "living_street": 3.0, "road": 3.0},
        unsaid_m={"motorway": 7.0, "trunk": 6.2, "primary": 6.2, "secondary": 6.0, "tertiary": 5.6, "unclassified": 3.6,
                  "residential": 3.6, "living_street": 3.6, "road": 3.5},
        broken=("trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "road"), broken_from_m=4.5, open_road=True))
