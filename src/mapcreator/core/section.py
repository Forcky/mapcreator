"""Road cross-section: surface, carriageway width and the slope of each half.

**Surface.** Each OSM run is sealed, unsealed (gravel) or dirt by its `surface` tag (`surface_class`); an untagged
track is unsealed, or dirt when it's graded 4 or 5 (`track_surface`). Runs with no tag, or a value outside the
lists, take the class of the longer stretch beside them. Then any stretch shorter than
`MIN_SURFACE_RUN_M` takes its longer neighbour's class (`settle`), so a 10 m concrete culvert on a gravel road
stays gravel. Bridges get no exception. Tasmania tags surfaces well: 98-100% of drivable ways in the Derwent
Valley and the Huon carry one.

**Width.** The `width` tag (raised to `MIN_WIDTH` if under it), else `lanes` x a lane width, else `narrow=yes`,
else a default for the road class, narrower for unsealed roads. Tag coverage is patchy: on C324 the longest
8.5 km way has no `lanes` tag, and about 98% of unsealed ways carry neither `lanes` nor `width`, so the defaults
decide. Changes in width are eased over `WIDTH_EASE_M` so a run boundary never makes a step in the road edge.

Another country's usual widths and lines come with the tags (`core.usual_roads`).

**Slopes** are "fall from the centre to that edge" (positive = edge lower). A straight road keeps a crown on
both halves: `CROWN` on a seal and `CROWN_UNSEALED` on gravel, eased over `WIDTH_EASE_M` across a change. Where
the DEM shows the road banked (superelevation `e`, positive = left edge higher), the high side's slope ramps
from +crown to -crown as |e| reaches the crown. Beyond that, both halves form one plane with slope |e|. This is
the usual way of removing adverse crown in a curve, and every shape along the way is continuous.

**Narrow roads** get less camber: at most 4% under 5 m wide, rising to the full 7% at 6.4 m (`camber_limit`),
and they always keep a little crown (`crown_kept`), so a single-lane road never becomes one tilted plane.

**Motorways** keep to their design rules: at most 3% on a straight and 6% in a bend, changing slowly
(`motorway_camber`).

**Where the mapped line is on the bank beside the road**, the bank's slope isn't taken for camber (`not_the_road`).

**The camber changes slowly** along the road, by the speed it's driven at (`steady_camber`).

**Race tracks** bank more than public roads: up to 18% (`RACE_SUPERELEVATION`), and on a DEM of 2 m or finer they're
read as it has them; on a coarser one the bank beside the road is left out as on any road (`RACE_READ_AS_IS_M`). A 1 m
DEM is read right across the road (`middle_fall`), and the camber changes slowly there too. Its crown is read there as
well (`middle_crown`) and kept at any camber: with CROWN's in place of the road's own, one half turns up to twice as
fast as the camber does where the camber changes over, and Mount Panorama turned a car 12 degrees a second there.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation, uniform_filter1d

from mapcreator.core import cobbles, usual_roads

CROWN = 0.025
# NATSPEC AUS-SPEC 0052 (geometric rural road design, unsealed): "Minimum cross-fall: More than 4%".
CROWN_UNSEALED = 0.045
MAX_SUPERELEVATION = 0.07
# A race track's own limit. The 2 m LiDAR reads up to 15% at Baskerville and 17% at Symmons Plains, always leaning into
# the bend and within 1 cm of a plane across 7 m, so it's the road that is banked and not the ground beside it.
RACE_SUPERELEVATION = 0.18
# A race track is read just as the DEM has it only where the DEM's cells are this small. In 5 m cells the bank beside a
# hillside circuit is under both of the road's edges (`section_stage`).
RACE_READ_AS_IS_M = 2.0
# On cells this small there are enough heights across the road to leave out the foot of a wall or a bank under one edge
# (`middle_fall`). Read off the two edges alone, 4% of Mount Panorama's lap leant 5 points or more the wrong amount on
# NSW's 1 m LiDAR, against the flattest 5 m of road there; read this way none of it does, and the worst is 4.
RACE_READ_ACROSS_M = 1.0
RACE_ACROSS = 9  # heights read across
# Where the mapped line runs along the bank beside the road, the slope the DEM shows across it is the bank's. It isn't
# read as the road's camber (`not_the_road`) where it's steeper than any road, or where it leans at all and isn't flat
# across. Queensland's Road Planning and Design Manual, chapter 11, allows up to 10% (table 11.2, note 1); the other 2%
# is for the DEM's noise. On 470 km of Tasmania's sealed highways and main roads (2 m LiDAR), a camber of 4-11% leaning
# into a bend, as built, is typically within 12-30 mm (RMS) of flat across 6 m, and one leaning out of it 50-85 mm.
ROAD_STEEPEST = 0.12
# Leaning into a bend and flat across, a steeper reading is still the road's: there, 673 m of 12-14% lean into the bend
# and 41 m out of it, and 119 m and 28 m of 14-16%. Banks lean either way.
ROAD_STEEPEST_IN_BEND = 0.16
ROAD_BEND_RADIUS_M = 500.0
ROAD_FLAT_RMS_M = 0.05
ROAD_FLAT_CAMBER = 0.04  # a lesser camber is taken as it's read: a crown, a rut or a kerb isn't flat either
ROAD_READ_PAD_M = 5.0  # the readings this near a bank are part bank
ROAD_READ_GAP_M = 60.0  # a longer stretch without a reading gets a crown only; a shorter one, its ends' camber
ROAD_READ_ACROSS = 7  # heights read across the road
# Where the line is on the bank in a bend, the road is looked for beside it, and its banking read there (`road_beside`):
# the flattest strip as wide as the road within BESIDE_REACH_M, if it leans into the bend. Without it the rule above
# takes over 2 points off 29 of 541 banked bends on those Tasmanian roads; with it, off 14. A strip leaning any other
# way isn't used: on 5 m heights and minor roads it's too often a terrace or a flat piece of the bank.
BESIDE_REACH_M = 4.0
BESIDE_STEP_M = 0.5
BESIDE_RMS_M = 0.025  # flatter than ROAD_FLAT_RMS_M: a strip beside the line has more to prove
BESIDE_EVERY_M = 5.0  # the strip is chosen this often along the road
# What the choice weighs, in metres of RMS: a strip further from the line, one that jumps sideways from the last, and
# having none at all.
BESIDE_FAR = 0.0025
BESIDE_JUMP = 0.02
BESIDE_NONE_M = 0.12
# On cells coarser than COARSE_CELL_M a road is hardly wider than one of them, so the verge and the bank beside it are in
# every height across it, and smooth enough to pass for a road. Set beside the flattest strip near the line in
# Queensland's 1 m heights (390 km of sealed roads at ten places, read in GA's 5 m ones, Dec 2026), a lean out of a bend
# says next to nothing: where it reads 3% or more, the road leans 1% into the bend at the median. Into a bend, and on the
# straight, the road's lean grows with the reading only so far, the further the tighter the bend. So it's read no further
# than that (`coarse_camber`): the mean error goes from 3.0 to 2.5 points and the worst twentieth's from 8.8 to 6.3. A
# wide main road gains too: read over 9 m, 2.5 to 2.2 and 7.3 to 5.6. On Mount Panorama's lap, in NSW's 5 m heights and
# against its 1 m ones, the camber it changes by over a point was 3.6 points off and is 1.6.
# A race track that isn't a public road is read right: it's wider, and mapped along its middle. Morgan Park's camber is
# 0.7 points off in GA's heights, Queensland Raceway's 1.1, and on 75 km of circuits 8 m wide or wider their own 1 m
# heights, averaged over 5 m cells, give it within half a point at any radius.
COARSE_CELL_M = 2.0
COARSE_TRACK_M = (6.0, 8.0)  # such a track is held in full up to the one width, and not at all from the other
COARSE_BEND_M = 30.0  # the bend's radius is read over this length
COARSE_INTO = ((0.0, 0.001, 0.0025, 0.004, 0.006, 0.011, 0.022),  # curvature, and the most a road leans into the bend
               (0.030, 0.034, 0.045, 0.050, 0.060, 0.070, 0.085))
COARSE_OUT = ((0.0, 1.0 / 1500.0, 1.0 / ROAD_BEND_RADIUS_M), (0.030, 0.025, 0.0))  # and the most out of it
GUESS_EASE_M = 40.0  # a camber carried on from its neighbours is let go over this where it would lean out of a bend
GUESS_ISLAND_M = 60.0  # and with it, one that is read over less than this between two that aren't
# A motorway is built to its design rules, and the DEM's camber isn't: noise at one edge tilted a nearly straight stretch
# of the Bruce Highway 7%, and let it go within 12 m, which a car at 100 km/h felt as a bump. So its camber is held to
# the rules (`motorway_camber`). From Queensland's Road Planning and Design Manual, chapter 11: at most 6% on a rural
# road over 70 km/h (table 11.2), 3% on a straight (11.4.3), adverse camber of 3% at most and only on a radius of 3,000 m
# or more at 110 km/h (2,000 m at 100, table 11.3A), and a pavement turning at most 0.025 rad/s
# (11.4.6). The full 6% from 1,000 m is an estimate.
MOTORWAY_CAMBER = 0.06
MOTORWAY_STRAIGHT_CAMBER = 0.03
MOTORWAY_STRAIGHT_RADIUS_M = 3000.0
MOTORWAY_NO_ADVERSE_RADIUS_M = 2000.0  # a bend this tight or tighter never leans outwards; eased in from 3,000 m
MOTORWAY_FULL_RADIUS_M = 1000.0
MOTORWAY_TURN = 0.025 / (110.0 / 3.6)  # camber change per metre
MOTORWAY_BEND_M = 100.0  # the bend's radius is read over this length
MOTORWAY_ROUND_M = 20.0  # and where the camber starts or stops changing is rounded over this
# A circuit that isn't built yet will be levelled, so the slope of the ground it's to lie on isn't its camber. FIA
# Appendix O (2025), 7.5: 3% at most between the edges of a straight, 10% leaning into a bend, and adverse camber only for
# special reasons. Old streets that it takes in are left up to the 3% either way in bends too.
PLANNED_STRAIGHT_CAMBER = 0.03
PLANNED_BEND_CAMBER = 0.10
# Any other road's camber changes at most twice as fast as the same manual turns a pavement: 0.025 rad/s at 80 km/h or
# more, 0.035 at 70 and 0.04 under 60 (11.4.6). Twice, because old hill roads weren't built to it: on the Tasmanian
# roads above, once takes over 2 points off 30 more of the 541 banked bends, and twice off none. Without it a car
# lurched in the game, at 10 degrees a second, where the camber turned over in the middle of a bend.
TURN_KMH = (60.0, 70.0, 80.0)
TURN_RAD_S = (0.04, 0.035, 0.025)
TURN_TIMES = 2.0
TURN_SLOWEST_MS = 8.0
# Nor faster than 7 points in 20 m, however slow the road: cars take a hill road faster than its planned speed, and
# Springbrook Road, Queensland, rolled them at 10.8 degrees a second in the game where one half turned 8.7 points.
TURN_MOST = 0.07 / 20.0  # per metre
# The camber limit by carriageway width: NARROW_CAMBER at or under NARROW_CAMBER_WIDTH_M, MAX_SUPERELEVATION at or
# over FULL_CAMBER_WIDTH_M, straight between (`camber_limit`). On a 4 m road the DEM's two camber samples are 3 m
# apart and catch the hillside and the cut and fill beside the road: over a third of Lower Swamp Road read 7% or
# more, and nearly two thirds of it was one tilted plane with no crown. 4% sits under the gravel crown (4.5%), so
# narrow gravel keeps its crown at any camber; 6.4 m is the widest two-lane class default, so roads that wide or
# wider are as they were.
NARROW_CAMBER = 0.04
NARROW_CAMBER_WIDTH_M = 5.0
FULL_CAMBER_WIDTH_M = 6.4
# A narrow road keeps at least this fall either side of its centre at any camber (`half_slopes`' `keep`), fading
# to none at FULL_CAMBER_WIDTH_M: a single-lane seal (crown 2.5%) under the 4% limit keeps a crown rather than
# becoming one tilted plane. At the limit it then has the same section as narrow gravel: 4.5% and -3.5%.
NARROW_CROWN_KEPT = 0.005
WIDTH_EASE_M = 60.0
MIN_WIDTH, MAX_WIDTH = 3.0, 20.0

# Lane width (m) by OSM highway class; two-way roads default to 2 lanes.
LANE_WIDTH = {
    "motorway": 3.5, "trunk": 3.5, "primary": 3.4, "secondary": 3.2, "tertiary": 3.0,
    "unclassified": 2.9, "residential": 2.9, "road": 2.9, "living_street": 2.6,
}

SEALED, UNSEALED, DIRT = "sealed", "unsealed", "dirt"
# Both loose classes: unsealed road, drawn and driven as gravel (1GRAVEL_###) or as dirt (1DIRT_###).
LOOSE = frozenset({UNSEALED, DIRT})
# OSM `surface` values by class. Anything else (`wood` on a bridge, say) counts as untagged and inherits.
SEALED_SURFACES = frozenset({"asphalt", "paved", "concrete", "chipseal", "sealed", "paving_stones", "sett", "metal"})
UNSEALED_SURFACES = frozenset({"unpaved", "gravel", "fine_gravel", "compacted", "pebblestone", "rock", "grass",
                               "woodchips"})
# The looser of the two unsealed surfaces, DIRT (the forestry tracks research's phase 2, Q6, 29 Nov 2026).
DIRT_SURFACES = frozenset({"dirt", "earth", "ground", "mud", "sand"})
# Tracks this soft are dirt when their `surface` doesn't say otherwise (OSM's wiki: grade4 "Mostly soft", grade5
# "Soft. An unimproved track lacking hard materials").
SOFT_GRADES = frozenset({"grade4", "grade5"})
MIN_SURFACE_RUN_M = 50.0

# Unsealed carriageway (the running surface, not the formation) by class, with no `width` or `lanes` tag.
# NATSPEC AUS-SPEC 0052 asks for at least a 6.0 m formation, verges included, for a single-lane unsealed road and
# 7.5 m for two lanes; our ribbon adds 2 m of grass verge outside the carriageway on each side.
UNSEALED_WIDTH = {"motorway": 6.5, "trunk": 6.5, "primary": 6.5, "secondary": 6.0, "tertiary": 5.5,
                  "unclassified": 5.0, "residential": 5.0, "road": 5.0, "track": 4.0}
UNSEALED_DEFAULT_M = 5.0
# A track (`highway=track`) with no `width`, `lanes` or `narrow`, sealed or not: 4.0 m, the top of the Forest Practices
# Code 2020's spur pavements (Table 1: 3.7-4.0 m), and 3.7 m for grade3, the Code's narrower spur (the forestry tracks
# research's Q5, 29 Nov 2026). Always one lane, with the grass strip (`single_lane`). Grade4 and grade5, the soft
# tracks, are 3.2 m (phase 2), inside the Code's access-track pavements (3.0-3.7 m): 0.7 m a side for a car.
TRACK_WIDTH = {"grade3": 3.7, "grade4": 3.2, "grade5": 3.2}
TRACK_DEFAULT_M = 4.0
UNSEALED_LANE_M = 3.0  # per tagged lane on gravel: lanes=2 makes 6.0 m
# `narrow=yes` with no width. OSM's lanes page gives as its example "a narrow two-way road without marked lanes
# and with an estimated width of four metres".
NARROW_M = 4.5
# A circuit (`highway=raceway`) with no `width`: an estimate, as neither OSM nor the circuits' owners often say. It lies
# between Baskerville's 10 m, measured, and the 12 m the FIA asks of a new circuit. A kart track is 8 m, inside the
# 7-8 m or more karting's rules ask for.
RACEWAY_M, KART_TRACK_M = 10.0, 8.0
MIN_LANES_WIDTH_M = 4.0  # a single lane, even a one-way slip, is still wider than a painted lane
# Gravel narrower than this, as mapped, with no `lanes` tag, is one lane: a pair of wheel paths and a grass strip.
SINGLE_LANE_BELOW_M = 5.5

# The road's look, by section style code: the material its mesh uses (`mesh.ROAD_TEXTURE` gives the texture).
# Codes 2 to 5 are unsealed: 2 and 3 gravel, whose meshes are 1GRAVEL_###, and 4 and 5 dirt, 1DIRT_###. The sealed
# codes' meshes are 1ROAD_###.
STYLES = ("road", "road_plain", "gravel", "gravel_narrow", "dirt", "dirt_narrow")


def style_code(unsealed: bool, single_lane: bool, dirt: bool = False) -> int:
    """The style code of a road: sealed, gravel or (with `dirt`, which is unsealed too) dirt; one lane or not."""
    return (4 if dirt else 2 * int(unsealed)) + int(single_lane)


def is_unsealed(code):
    """Whether a style code (or an array of them) is unsealed: gravel or dirt."""
    return np.asarray(code) >= 2


def is_dirt(code):
    """Whether a style code (or an array of them) is dirt."""
    return np.asarray(code) >= 4


def loose(surface: str | None) -> bool:
    """Whether a surface class is unsealed, gravel or dirt: its width, crown and lanes follow the unsealed rules."""
    return surface in LOOSE


def surface_of_style(code) -> str:
    """The surface class a style code is drawn as."""
    return DIRT if is_dirt(code) else UNSEALED if is_unsealed(code) else SEALED


def style_for(surface: str | None, single_lane: bool) -> int:
    """The style code of a road of this surface class, one lane or not."""
    return style_code(loose(surface), single_lane, surface == DIRT)


def mesh_key(code) -> str:
    """What a road mesh of this style code is named for (`1ROAD_###`, `1GRAVEL_###` or `1DIRT_###`): its surface's KEY
    in `surfaces.ini` (`core.package`), after AC's "1"."""
    return "1DIRT" if is_dirt(code) else "1GRAVEL" if is_unsealed(code) else "1ROAD"


def surface_key(surface: str | None) -> str:
    """`mesh_key` for a surface class."""
    return "1DIRT" if surface == DIRT else "1GRAVEL" if surface == UNSEALED else "1ROAD"


def tile_m(surface: str | None, road_tile_m: float, loose_tile_m: float) -> float:
    """One texture repeat along a road of this surface class: the seal's, or the gravel's and dirt's."""
    return loose_tile_m if loose(surface) else road_tile_m


def _parse_metres(value: str | None) -> float | None:
    if not value:
        return None
    m = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(m|metres?|meters?)?\s*$", value)
    return float(m.group(1)) if m else None


def width_from_tags(tags: dict, unsealed: bool = False) -> tuple[float, str]:
    """Carriageway width in metres, and where it came from.

    A `width` under MIN_WIDTH is raised to it (`width=2` is mapped on a gravel road in southern Tasmania).
    Ignoring it, as before, made the road the class default: wider than one mapped as 3 m. One over MAX_WIDTH is
    implausible and is ignored.
    """
    w = _parse_metres(tags.get("width"))
    if w is not None and 0 < w <= MAX_WIDTH:
        return (w, "width") if w >= MIN_WIDTH else (MIN_WIDTH, "width_clamped")
    usual = _parse_metres(tags.get(usual_roads.WIDTH))
    if usual is not None and not unsealed:
        return usual, "class"
    hw = tags.get("highway", "")
    base = hw.removesuffix("_link")
    if base == "raceway":  # its lanes, if any are tagged, aren't a road's
        return (KART_TRACK_M if "kart" in str(tags.get("sport") or "").lower() else RACEWAY_M), "class"
    lane_w = UNSEALED_LANE_M if unsealed else LANE_WIDTH.get(base, 3.0)
    lanes = tags.get("lanes")
    if lanes and lanes.isdigit() and 1 <= int(lanes) <= 6:
        return max(int(lanes) * lane_w, MIN_LANES_WIDTH_M), "lanes"
    if tags.get("narrow") == "yes":
        return NARROW_M, "narrow"
    if base == "track":
        grade = str(tags.get("tracktype") or "").strip().lower()
        return TRACK_WIDTH.get(grade, TRACK_DEFAULT_M), "class"
    oneway = tags.get("oneway") in ("yes", "true", "1", "-1")
    if oneway and hw.endswith("_link"):
        return max(lane_w, MIN_LANES_WIDTH_M), "class"
    if unsealed:
        return UNSEALED_WIDTH.get(base, UNSEALED_DEFAULT_M), "class"
    return max(2 * lane_w, MIN_LANES_WIDTH_M), "class"


def lane_width(tags: dict, source: str, unsealed: bool) -> float:
    """How wide `width_from_tags` took one lane to be, NaN where the road's width isn't made of our own lane widths (a
    tagged `width`, a track, a raceway, loose surfaces): the part of a sealed road's width that a road authority's
    survey may set (`core.road_survey`)."""
    base = tags.get("highway", "").removesuffix("_link")
    if unsealed or source not in ("lanes", "class") or base in ("track", "raceway") or usual_roads.WIDTH in tags:
        return float("nan")
    return LANE_WIDTH.get(base, 3.0)


def surface_class(tags: dict) -> str | None:
    """SEALED, UNSEALED or DIRT from OSM's `surface`, or None when it's missing or a value outside the lists."""
    v = str(tags.get("surface") or "").strip().lower()
    if v in SEALED_SURFACES or v.startswith("concrete:") or cobbles.kind(tags):
        return SEALED
    if v in UNSEALED_SURFACES:
        return UNSEALED
    if v in DIRT_SURFACES:
        return DIRT
    return None


def track_surface(tags: dict) -> str:
    """The surface class of an untagged track (`highway=track`): DIRT when it's graded 4 or 5 (`SOFT_GRADES`), else
    UNSEALED."""
    return DIRT if str(tags.get("tracktype") or "").strip().lower() in SOFT_GRADES else UNSEALED


def _stretches(labels: list, lengths: list[float]) -> list[list]:
    """[label, first run, end run (exclusive), metres] for each stretch of consecutive runs with one label."""
    out: list[list] = []
    for i, (label, m) in enumerate(zip(labels, lengths)):
        if out and out[-1][0] == label:
            out[-1][2] = i + 1
            out[-1][3] += float(m)
        else:
            out.append([label, i, i + 1, float(m)])
    return out


def settle(labels: list, lengths: list[float], fallback: list, min_run_m: float = MIN_SURFACE_RUN_M) -> list:
    """Per-run labels with the gaps filled and the short stretches absorbed.

    1. A stretch of runs labelled None takes the label of the longer stretch beside it. With nothing labelled
       anywhere, each run takes its `fallback`.
    2. Then, shortest first, a stretch under `min_run_m` takes the label of the longer stretch beside it, until
       none is left. With two labels both sides always agree, so the stretch joins them into one.
    """
    out = list(labels)
    st = _stretches(out, lengths)
    if all(s[0] is None for s in st):
        return list(fallback)
    for k, (label, a, b, _) in enumerate(st):
        if label is None:
            beside = [st[j] for j in (k - 1, k + 1) if 0 <= j < len(st)]
            out[a:b] = [max(beside, key=lambda s: s[3])[0]] * (b - a)
    while True:
        st = _stretches(out, lengths)
        short = [k for k, s in enumerate(st) if s[3] < min_run_m]
        if len(st) < 2 or not short:
            return out
        k = min(short, key=lambda j: st[j][3])
        beside = [st[j] for j in (k - 1, k + 1) if 0 <= j < len(st)]
        out[st[k][1]:st[k][2]] = [max(beside, key=lambda s: s[3])[0]] * (st[k][2] - st[k][1])


# The roads that have no painted lines unless something mapped says so (`unmarked_street`).
LOCAL_STREETS = ("residential", "living_street", "unclassified")


def unmarked_street(tags: dict) -> bool:
    """Whether a sealed road is a local street with no painted lines, down its middle or along its edges:
    `lane_markings=no`, or nothing mapped that says it has any.

    Where OpenStreetMap says either way, 5,030 of 5,056 km of residential streets with no `lanes` tag have no lane
    markings, and 525 of 538 km of unclassified roads, much the same in every state. With `lanes=2` it's 2,159 of 2,386
    km of residential streets, but only 150 of 235 km of unclassified roads, so those keep their line. (Dec 2026, the
    sealed roads round random places in every state.) Edge lines aren't mapped: that such a street has none is an
    estimate.
    """
    if usual_roads.LINES in tags:  # another country's own rule
        return tags[usual_roads.LINES] in (usual_roads.NONE, usual_roads.BROKEN)  # no lines of the texture's
    if tags.get("highway") not in LOCAL_STREETS:
        return False
    if tags.get("lane_markings"):
        return tags["lane_markings"] == "no"
    if any(tags.get(k) for k in tags if k.startswith(("turn:lanes", "lanes:"))):
        return False
    return str(tags.get("lanes") or "") in ("", "1") + (("2",) if tags["highway"] != "unclassified" else ())


def single_lane(tags: dict, width_m: float, unsealed: bool) -> bool:
    """Whether a run looks like one lane.

    - On a seal that means no centre line: `lanes=1`, or `lane_markings=no` on a road that isn't a local street
      (`unmarked_street`: as wide as two lanes, and drawn as such with no lines). The edge lines stay. Nor has a one-way
      service road one, as through a motorway's service area, unless its lanes are counted.
    - On gravel it means one pair of wheel paths with a grass strip between them: `lanes=1`, `narrow=yes`, or no
      `lanes` tag and narrower than SINGLE_LANE_BELOW_M as mapped (the unclassified default, 5.0 m, is; tertiary,
      5.5 m, isn't). OSM's lanes page likewise assumes one lane for unclassified roads and tracks.
    """
    lanes = str(tags.get("lanes") or "")
    if tags.get("highway") == "track" and not lanes.isdigit():
        return True  # a track is one lane, sealed or not (the forestry tracks research's Q5)
    if tags.get("highway") == "raceway":
        return not unsealed  # no centre line on a sealed one; on dirt no pair of wheel paths either
    if not unsealed and usual_roads.LINES in tags:
        return False  # its own lines, or none at all (`unmarked_street`)
    if not unsealed:
        return lanes == "1" or tags.get("lane_markings") == "no" and tags.get("highway") not in LOCAL_STREETS or (
            tags.get("highway") == "service" and tags.get("oneway") in usual_roads.ONE_WAY and not lanes)
    if lanes.isdigit():
        return int(lanes) == 1
    return tags.get("narrow") == "yes" or width_m < SINGLE_LANE_BELOW_M


@dataclass(frozen=True)
class RunSection:
    surface: str  # SEALED, UNSEALED or DIRT, settled
    tagged: bool  # whether the run's own `surface` tag gave it a class (before settling)
    width_m: float  # as mapped, before the job's width option
    width_source: str
    style: int  # index into STYLES
    bare: bool = False  # sealed, with no painted lines at all (`unmarked_street`)
    # A country's own lines, where it has rules for them (`usual_roads.LINES`); "" where the road's texture has them.
    lines: str = ""
    paving: str = ""  # setts, blocks or bricks (`cobbles.KINDS`), which have no painted lines; "" for any other surface


def _own_lines(tags: dict, bare: bool, paved: bool) -> str:
    """A sealed run's `RunSection.lines`, once it's settled whether it's `bare`."""
    own = tags.get(usual_roads.LINES, "")
    return usual_roads.NONE if own and bare and (paved or own != usual_roads.BROKEN) else own


def run_sections(tags: list[dict], lengths: list[float]) -> list[RunSection]:
    """Surface, width and look for each OSM run, given the metres of road each one covers.

    Untagged runs with nothing tagged anywhere are unsealed on `highway=track` (dirt on a soft track,
    `track_surface`) and sealed otherwise. Whether a
    run looks like one lane is settled the same way as the surface (stretches under MIN_SURFACE_RUN_M join their
    neighbours), but only within a stretch of one surface, so it never changes a run's surface.
    """
    lengths = [float(m) for m in lengths]
    own = [surface_class(t) for t in tags]
    # An untagged track is unsealed in its own right, not whatever the road beside it is: a forest spur off a sealed
    # road is gravel. It still counts as untagged (`RunSection.tagged`). With nothing tagged at all, the fallback below
    # decides every run, as before.
    labels = ([track_surface(t) if o is None and t.get("highway") == "track" else o for o, t in zip(own, tags)]
              if any(o is not None for o in own) else own)
    fallback = [track_surface(t) if t.get("highway") == "track" else SEALED for t in tags]
    surface = settle(labels, lengths, fallback)
    widths = [width_from_tags(t, loose(s)) for t, s in zip(tags, surface)]
    single = [single_lane(t, w, loose(s)) for t, (w, _), s in zip(tags, widths, surface)]
    bare = [unmarked_street(t) for t in tags]
    paving = [cobbles.kind(t) if o is not None else None for o, t in zip(own, tags)]
    for _, a, b, _ in _stretches(surface, lengths):
        single[a:b] = settle(single[a:b], lengths[a:b], single[a:b])
        bare[a:b] = settle(bare[a:b], lengths[a:b], bare[a:b])
        paving[a:b] = settle(paving[a:b], lengths[a:b], [""] * (b - a), cobbles.MIN_RUN_M)
    bare = [none or bool(p) for none, p in zip(bare, paving)]
    return [RunSection(s, o is not None, w, src, style_for(s, one), none and not loose(s),
                       "" if loose(s) else _own_lines(t, none, bool(p)), "" if loose(s) else p)
            for s, o, (w, src), one, none, p, t in zip(surface, own, widths, single, bare, paving, tags)]


def run_lengths(s: np.ndarray, run: np.ndarray, n_runs: int) -> np.ndarray:
    """Metres of centreline on each run, given each station's run: the surface merge measures the road as built."""
    return np.bincount(np.asarray(run)[:-1], weights=np.diff(s), minlength=n_runs)


def mapped_width(tags: list[dict], s: np.ndarray, run: np.ndarray) -> np.ndarray:
    """Each station's carriageway width as mapped (before the job's width option), from its run's tags."""
    per_run = run_sections(tags, run_lengths(s, run, len(tags)).tolist())
    return np.array([r.width_m for r in per_run])[np.asarray(run)]


def eased(s: np.ndarray, values: np.ndarray, ease_m: float = WIDTH_EASE_M) -> np.ndarray:
    step = s[1] - s[0] if len(s) > 1 else 1.0
    size = max(int(round(ease_m / step)), 1)
    return uniform_filter1d(values.astype(float), size=size, mode="nearest")


def leaning_on(s: np.ndarray, e: np.ndarray, over: np.ndarray, closed: bool) -> np.ndarray:
    """The camber `e` with the stations in `over`, where it can't be read, going evenly from what it is before them to what
    it is after them, over the start line too on a lap."""
    if over.all() or not over.any():
        return e
    return np.where(over, np.interp(s, s[~over], e[~over], period=s[-1] if closed else None), e)


def planned_camber(s: np.ndarray, e: np.ndarray, curvature: np.ndarray) -> np.ndarray:
    """The camber `e` (+ = left edge higher) read off the ground a circuit is to be built on, no steeper than the circuit
    may be (PLANNED_STRAIGHT_CAMBER; into a bend, as far as PLANNED_BEND_CAMBER from ROAD_BEND_RADIUS_M down)."""
    bend = eased(s, curvature) * ROAD_BEND_RADIUS_M
    more = PLANNED_BEND_CAMBER - PLANNED_STRAIGHT_CAMBER
    return np.clip(e, -PLANNED_STRAIGHT_CAMBER - more * np.clip(bend, 0.0, 1.0),
                   PLANNED_STRAIGHT_CAMBER + more * np.clip(-bend, 0.0, 1.0))


def off_ground_factor(s: np.ndarray, mask: np.ndarray, ease_m: float = WIDTH_EASE_M) -> np.ndarray:
    """0 on every station of `mask`, 1 from `ease_m` away, eased between: what the DEM's camber is multiplied by where
    the DEM beside the road isn't the road (a bridge deck, a tunnel, a hump bridged under a crossing road). The mask
    is widened by half the ease before easing, so a short bridge carries no camber at all, not a reduced one."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return np.ones(len(mask))
    step = s[1] - s[0] if len(s) > 1 else 1.0
    half = max(int(round(ease_m / 2 / step)), 1)
    wide = binary_dilation(mask, structure=np.ones(2 * half + 1, dtype=bool))
    return np.clip(eased(s, (~wide).astype(float), ease_m), 0.0, 1.0)


def not_the_road(s: np.ndarray, across: np.ndarray, heights: np.ndarray, curvature: np.ndarray) -> np.ndarray:
    """The stations where the DEM's heights across the mapped line aren't a road's (ROAD_STEEPEST, ROAD_FLAT_RMS_M).
    `across`: each height's distance from the line, metres, + to the left, one row per station as `heights` has them;
    `curvature` is + to the left too."""
    fall, rms = _plane(across, heights)
    bend = eased(s, curvature)
    banked = (fall * bend < 0) & (np.abs(bend) > 1.0 / ROAD_BEND_RADIUS_M) & (rms <= ROAD_FLAT_RMS_M)
    bank = np.abs(fall) > np.where(banked, ROAD_STEEPEST_IN_BEND, ROAD_STEEPEST)
    bank |= (np.abs(fall) > ROAD_FLAT_CAMBER) & (rms > ROAD_FLAT_RMS_M)
    pad = int(round(ROAD_READ_PAD_M / float(s[1] - s[0]))) if len(s) > 1 else 0
    return binary_dilation(bank, structure=np.ones(2 * pad + 1, dtype=bool)) if bank.any() else bank


def road_beside(s: np.ndarray, stations: np.ndarray, probe: np.ndarray, bend: np.ndarray, sample_across) -> np.ndarray:
    """The road's cross-fall (+ = left edge higher) at each station of the mask `stations`, read off the flattest strip
    near the mapped line; NaN where none leans into a bend, and off the mask. `probe`: half the width read, metres;
    `bend`: the curvature, eased, + to the left.
    `sample_across(rows, offsets)` gives the DEM's heights at those rows' offsets from the line (+ = left)."""
    out = np.full(len(s), np.nan)
    centres = np.arange(-BESIDE_REACH_M, BESIDE_REACH_M + BESIDE_STEP_M / 2, BESIDE_STEP_M)
    every = max(int(round(BESIDE_EVERY_M / float(s[1] - s[0]))), 1) if len(s) > 1 else 1
    jump = BESIDE_JUMP * np.abs(centres[:, None] - centres[None])
    edges = np.flatnonzero(np.diff(np.r_[False, np.asarray(stations, bool), False].astype(np.int8)))
    for a, b in zip(edges[::2], edges[1::2]):
        picks = np.unique(np.r_[np.arange(a, b, every), b - 1])
        cost = np.full((len(centres), len(picks)), BESIDE_NONE_M)
        for j, centre in enumerate(centres):
            fall, rms = _fall_across(picks, np.full(len(picks), centre), probe, sample_across)
            good = (np.abs(fall) <= ROAD_STEEPEST) & (rms <= BESIDE_RMS_M)
            cost[j, good] = rms[good] + BESIDE_FAR * abs(centre)
        # The cheapest way along the stretch, strip to strip.
        total, came = cost[:, 0], []
        for k in range(1, len(picks)):
            ways = total[None] + jump
            best = ways.argmin(axis=1)
            came.append(best)
            total = ways[np.arange(len(centres)), best] + cost[:, k]
        way = [int(total.argmin())]
        for best in reversed(came):
            way.append(int(best[way[-1]]))
        rows = np.arange(a, b)
        at = np.interp(rows, picks, centres[way[::-1]])
        fall, rms = _fall_across(rows, at, probe, sample_across)
        out[a:b] = np.where((np.abs(fall) <= ROAD_STEEPEST) & (rms <= BESIDE_RMS_M), fall, np.nan)
    return np.where((out * bend < 0) & (np.abs(bend) > 1.0 / ROAD_BEND_RADIUS_M), out, np.nan)


def no_outward_guess(s: np.ndarray, e: np.ndarray, unread: np.ndarray, bend: np.ndarray) -> np.ndarray:
    """`e` with none of the camber that's only carried on from its neighbours (`unread`) leaning out of a bend: one
    bend's banking would otherwise run on into the next one, which turns the other way. `bend`: as in `road_beside`."""
    # A short reading between two banks is most likely bank as well; kept, it'd be a hump of tilt between two level bits.
    island = ~unread & ~longer_than(s, ~unread, GUESS_ISLAND_M)
    island[:np.argmax(unread)] = False  # what's before the first bank, or after the last, isn't between two
    island[len(island) - np.argmax(unread[::-1]):] = False
    wrong = (unread | island) & (e * bend > 0) & (np.abs(bend) > 1.0 / ROAD_BEND_RADIUS_M)
    return e * off_ground_factor(s, wrong, GUESS_EASE_M) if wrong.any() else e


def _fall_across(rows, centre, probe, sample_across) -> tuple[np.ndarray, np.ndarray]:
    across = probe[rows][:, None] * np.linspace(-1.0, 1.0, ROAD_READ_ACROSS)
    return _plane(across, sample_across(rows, across + centre[:, None]))


def _plane(across: np.ndarray, heights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each row's cross-fall, and how far (RMS) its heights are from flat."""
    x = across - across.mean(axis=1, keepdims=True)
    h = heights - heights.mean(axis=1, keepdims=True)
    fall = (x * h).sum(axis=1) / (x ** 2).sum(axis=1)
    return fall, np.sqrt(((h - fall[:, None] * x) ** 2).mean(axis=1))


def middle_fall(across: np.ndarray, heights: np.ndarray) -> np.ndarray:
    """Each row's cross-fall as the median slope between every two of its heights (Theil and Sen's): a wall's foot under
    one edge doesn't tip it, as it would a plane or the difference between the edges. Arrays as in `not_the_road`; NaN
    where a height is missing."""
    i, j = np.triu_indices(across.shape[1], 1)
    return np.median((heights[:, j] - heights[:, i]) / (across[:, j] - across[:, i]), axis=1)


def middle_crown(across: np.ndarray, heights: np.ndarray, fall: np.ndarray) -> np.ndarray:
    """How far each row's two halves fall away from its middle, as a fraction, on top of its cross-fall `fall`
    (`middle_fall`): the median slope between every two of its heights by their distance from the middle, so again a
    wall's foot under one edge doesn't count. From 0 to CROWN; CROWN where a height is missing."""
    out = np.abs(across)
    level = heights - fall[:, None] * across
    i, j = np.triu_indices(across.shape[1], 1)
    apart = out[:, j] - out[:, i]
    with np.errstate(divide="ignore", invalid="ignore"):
        drop = np.where(np.abs(apart) > 1e-6, (level[:, i] - level[:, j]) / apart, np.nan)
    known = np.isfinite(level).all(axis=1)
    crown = np.full(len(across), CROWN)
    crown[known] = np.clip(np.nanmedian(drop[known], axis=1), 0.0, CROWN)
    return crown


def longer_than(s: np.ndarray, mask: np.ndarray, length_m: float) -> np.ndarray:
    """`mask` without its stretches of `length_m` or less."""
    out = np.zeros(len(mask), dtype=bool)
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    for a, b in zip(edges[::2], edges[1::2]):
        out[a:b] = s[b - 1] - s[a] > length_m
    return out


def narrowness(width) -> np.ndarray:
    """1 at or under NARROW_CAMBER_WIDTH_M, 0 at or over FULL_CAMBER_WIDTH_M, straight between."""
    return np.clip((FULL_CAMBER_WIDTH_M - np.asarray(width, float)) / (FULL_CAMBER_WIDTH_M - NARROW_CAMBER_WIDTH_M),
                   0.0, 1.0)


def camber_limit(width, most: float = MAX_SUPERELEVATION) -> np.ndarray:
    """The largest camber (superelevation) a road this wide gets: 4% under 5 m, rising to `most` at 6.4 m."""
    return most - (most - NARROW_CAMBER) * narrowness(width)


def coarse_camber(s: np.ndarray, e: np.ndarray, curvature: np.ndarray, width: np.ndarray, raceway: bool) -> np.ndarray:
    """The camber `e` (+ = left edge higher) read off cells coarser than COARSE_CELL_M, held to what such heights can tell
    of a road, or of a narrow race track that isn't a public road (`raceway`). `curvature` is + to the left."""
    bend = eased(s, curvature, COARSE_BEND_M)
    into, out = (np.interp(np.abs(bend), *limits) for limits in (COARSE_INTO, COARSE_OUT))
    held = np.clip(e, np.where(bend > 0, -into, -out), np.where(bend > 0, out, into))
    return e + (np.interp(width, COARSE_TRACK_M, (1.0, 0.0)) if raceway else 1.0) * (held - e)


def motorway_camber(s: np.ndarray, e: np.ndarray, curvature: np.ndarray, motorway: np.ndarray) -> np.ndarray:
    """The camber `e` (+ = left edge higher) held to a motorway's design rules on the stations of `motorway`, eased into
    the rest: no more into a bend than its radius calls for, never out of any but the gentlest, and changing no faster
    than MOTORWAY_TURN. `curvature` is + to the left. Away from motorways `e` is returned as it was."""
    motorway = np.asarray(motorway, dtype=bool)
    if not motorway.any():
        return e
    bend = eased(s, curvature, MOTORWAY_BEND_M)
    lo, hi = 1.0 / MOTORWAY_STRAIGHT_RADIUS_M, 1.0 / MOTORWAY_FULL_RADIUS_M
    inward = MOTORWAY_STRAIGHT_CAMBER + (MOTORWAY_CAMBER - MOTORWAY_STRAIGHT_CAMBER) * np.clip(
        (np.abs(bend) - lo) / (hi - lo), 0.0, 1.0)
    tight = 1.0 / MOTORWAY_NO_ADVERSE_RADIUS_M
    outward = MOTORWAY_STRAIGHT_CAMBER * np.clip((tight - np.abs(bend)) / (tight - lo), 0.0, 1.0)
    # Into a left-hand bend the right edge is the higher one.
    held = np.clip(e, np.where(bend > 0, -inward, -outward),
                   np.where(bend < 0, inward, outward))
    held = eased(s, _changing_slowly(held, MOTORWAY_TURN * np.asarray(s, dtype=float)), MOTORWAY_ROUND_M)
    share = eased(s, motorway.astype(float))
    return e + share * (held - e)


def _changing_slowly(e: np.ndarray, ramp: np.ndarray) -> np.ndarray:
    """`e` changing no faster than `ramp`, a rising line, does. Half way between the nearest camber above and below that
    changes slowly enough changes slowly enough too."""
    up, down = e + ramp, e - ramp
    under = np.minimum(np.minimum.accumulate(down) + ramp, np.minimum.accumulate(up[::-1])[::-1] - ramp)
    over = np.maximum(np.maximum.accumulate(up) - ramp, np.maximum.accumulate(down[::-1])[::-1] + ramp)
    return (under + over) / 2


def steady_camber(s: np.ndarray, e: np.ndarray, speed: np.ndarray) -> np.ndarray:
    """The camber `e` changing no faster than a car at `speed` (m/s, per station) can be turned about its length
    (TURN_RAD_S, TURN_TIMES), and rounded where it starts and stops changing."""
    return eased(s, _changing_slowly(e, _ramp(s, _turning(speed))), MOTORWAY_ROUND_M)


def _turning(speed: np.ndarray) -> np.ndarray:
    """The fastest the camber may change, per metre, at `speed` (m/s, per station)."""
    speed = np.asarray(speed, dtype=float)
    return np.minimum(TURN_TIMES * np.interp(speed * 3.6, TURN_KMH, TURN_RAD_S) / np.maximum(speed, TURN_SLOWEST_MS),
                      TURN_MOST)


def _ramp(s: np.ndarray, rate: np.ndarray) -> np.ndarray:
    """What `rate` (per metre, per station) adds up to along `s`."""
    return np.r_[0.0, np.cumsum((rate[1:] + rate[:-1]) / 2 * np.diff(s))]


def steady_crown(s: np.ndarray, e: np.ndarray, crown: np.ndarray, speed: np.ndarray) -> np.ndarray:
    """The crown to give `half_slopes` with the camber `e`, so that neither half of the road turns faster than a car at
    `speed` can be turned (`steady_camber`).

    Each half turns by the camber's change and the crown's together. So the crown may only change by what the camber
    leaves over: where the road goes quickly from leaning one way to leaning the other, it goes over as one plane, as
    a road between two opposite bends does, and the crown comes back where the camber is steady."""
    lean = np.abs(e)
    left_over = np.maximum(_turning(speed) - np.abs(np.gradient(e, s)), 0.0)
    ramp = _ramp(s, left_over)
    shape = np.maximum(crown - lean, 0.0)  # how far the halves fall below one plane (`half_slopes`)
    ahead = np.minimum.accumulate(shape - ramp) + ramp
    behind = np.minimum.accumulate((shape + ramp)[::-1])[::-1] - ramp
    # Where the road is one plane already, `crown` as it was.
    return np.where(lean < crown, np.minimum(ahead, behind) + lean, crown)


def crown_kept(width) -> np.ndarray:
    """The fall a road this wide keeps either side of its centre at any camber (`half_slopes`' `keep`)."""
    return NARROW_CROWN_KEPT * narrowness(width)


def half_slopes(e: np.ndarray, crown=CROWN, keep=0.0, most: float = MAX_SUPERELEVATION) -> tuple[np.ndarray, np.ndarray]:
    """Fall from centre to the left and right edges, given superelevation e (+ = left edge higher). `crown` and
    `keep` are one number or one per station; `most` is the largest camber taken.

    The two halves meet at a break of 2 x crown on a straight. As |e| grows the high side turns, and the break
    shrinks to nothing at |e| = crown: one plane from there on. With `keep` the break never falls under
    2 x keep, so the road keeps a crown; the extra tilt then goes on both sides, about the centre.
    """
    e = np.clip(e, -most, most)
    a = np.abs(e)
    half_break = np.maximum(crown - a, keep)  # how far the two halves' falls sit above a plane tilted by |e|
    high = half_break - a
    low = half_break + a
    left = np.where(e >= 0, high, low)
    right = np.where(e >= 0, low, high)
    return left, right
