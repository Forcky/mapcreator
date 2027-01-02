"""Kerbs and footpaths on town roads, phase 1: from rules, OSM's `sidewalk` tags and the land parcels beside the road.

The kerbs and footpaths research (24 Nov 2026; every question answered "as proposed") measured Hobart's and Glenorchy's
town roads against the councils' own kerb lines. This module draws what it proposed for phase 1, and takes phase 2's
data where it's mirrored: the councils' kerb lines (`council_sides`) set where a kerb stands, and the City of Hobart's
street trees stand beside its own kerbs (`core.street_trees`). Phase 3's pram ramps are cut into the kerb here
(`core.pram_ramps` says where); its parking bays, yellow lines and parking signs stand along it (`core.parking`).

**A kerb is its own feature.** The road's centreline, profile, tags and routing stay OpenStreetMap's alone; a kerb and
its footpath are drawn beside the road, like the buildings, and only set where the road's edge is drawn. Nothing here
moves the centreline or merges another road dataset into it.

**Which stretches** (`plan`, the section stage; Q1). Every 5 m, a station is a town road where `maxspeed` is 60 km/h
or less, or untagged, and at least TOWN_BUILDINGS building footprints have their centroid within TOWN_RADIUS_M. The
research found that rule right 94% of the time and finding 85% of the kerbed road in five boxes, and on three rural
routes kerbing only towns (Risdon Vale's edge, Richmond, Dover). Gaps under MAX_GAP_M are closed, and longer ones, to
LONG_GAP_M, where the road still looks like a town street (`LONG_GAP_SHARE`), then stretches under MIN_STRETCH_M
dropped. Never kerbed: unsealed road, motorways, trunk roads signed 80 km/h or more, the route's bridges,
tunnels and the humps under crossing roads (they keep their own kerb strip or none) and roundabouts, each with
BLOCK_MARGIN_M either side (a town roundabout's gap is filled once the ring is planned, its kerb carried round the ring:
`core.roundabouts.kerb_fill`). Both sides of a kerbed stretch get a kerb, but for the side a slip ramp or a shallow side
road leaves by, along its taper (`gores`). The job's `kerbs: none`
draws none.

**Where a road authority's survey says which sides have a kerb** (`core.road_survey`, `surveyed`; Western Australia's
State roads), it decides instead of the rule: no kerb on a side surveyed without one, and one on a side surveyed with
one, buildings or not, up to SURVEYED_SPEED_KMH: past that they're short lengths at turning lanes and islands. A council's own
kerb line comes before it. Away from the rule's town streets such a kerb gets a footpath only where OSM's `sidewalk` tag
says there is one, and a grass strip elsewhere.

**Width** (Q5): kerb face to kerb face, where the run has no `width` tag, its class's median as measured against the
councils' kerb lines (25 Nov 2026, Hobart's and Glenorchy's town roads): 8.0 m on local roads, 10.0 m tertiary,
12.8 m secondary, primary and trunk, 7.3 m on a one-way local street, and 8.3 m on one carriageway of a divided road
whatever its class (outer kerb to the median's, 28 Nov 2026; `divided`, the route stage's, by the ONE WAY signs' own
test, `core.signs.divided_carriageway`); at least 11.0 m on a two-way road with `lanes` tagged (marked lanes: LGAT's
collector, and what those measured); 2.3 m less for each side OSM's `parking:*` says has no on-street parking; where
it's CBD-dense (`cbd_dense`: buildings standing on the reserve's edge), at least 12.5 m (the CBD's measured median),
but not on a divided road's carriageway. The section stage logs the plan's summary in one line (`summary_line`).
Never narrower than the road as it was plus its two channels: a multi-lane road's `lanes` x the lane width (as
`core.section` sets it) is its floor, and adds nothing more (`kerb_to_kerb`). The widening eases in over WIDTH_EASE_M
from each end of a stretch; outside a stretch nothing changes. The road drawn as road (`half_left` and `half_right` in
section.npz, and the ribbon) reaches the channel's lip, CHANNEL_M inside the kerb face: the 450 mm channel is drivable,
part of kerb to kerb. Where the council publishes how wide its streets are but not where their kerbs stand
(`measured_widths`), a stretch the rule kerbs is that wide, its seal from lip to lip, evenly about the road's line: the
width is the council's, and that there's a kerb is still the rule's. A road with OSM's `width` keeps it.

**The kerb** (Q2): Tasmania's type KC (LGAT TSD-R14-v3), drawn from its dimensions: a 450 mm channel, a 150 mm face
battered 40 mm and a 110 mm top falling 1 in 30, 600 mm overall, in grey concrete. No drawing is copied.

**Physics** (Q3, Q4): AC finds each tyre's ground with one vertical ray, so a true 150 mm face is a one-step spike
(the roundabout island's 150 mm over 0.3 m gave 0.7 g in game, 11 Nov). So the drawn kerb (`KERB_*`) isn't physical;
under it a hidden ramp (`1ROAD_KB*`, ROAD, not drawn) rises RAMP_RISE_M over RAMP_M from the channel's lip to the back
of the kerb. The footpath (`1FOOTWAY_*`) has ROAD's grip but its own surface KEY, FOOTWAY, which isn't valid track
(`core.package`): running on it counts as off the track, as grass does. Each piece shares the road's edge vertices
and the ribbon's outer column exactly, as the bridges' kerb strip does, so there's no seam.

**The footpath** (Q7): from the kerb face to the land parcels' boundary (the road reserve's edge), where that's
PATH_MIN_M to PATH_MAX_M behind the face (PATH_CBD_MAX_M where CBD-dense: there the buildings stand at the boundary, so
a wider reserve is footpath, not grass, as on Melbourne's Collins Street with OSM's narrow carriageways), pulled in to a building standing over the boundary (unless that leaves less
than PATH_MIN_M: an awning mapped as a building, or a footprint off its place); else PATH_CBD_M where
it's CBD-dense and PATH_DEFAULT_M elsewhere. Wider than WIDE_VERGE_M outside the CBD, it's a PATH_DEFAULT_M path at the
kerb and mown grass behind (LGAT TSD-R06's first arrangement). It starts level with the kerb's top and rises
PATH_FALL away from the road (TSD-R11). Concrete, but asphalt outside the CBD in Tasmania (Hobart's commonest), or as OSM's
`sidewalk:surface` says. On both sides, unless OSM's `sidewalk` says `left`, `right` or `no`; a side without one is a
grass strip at kerb height.

Where OSM has the footpath itself (`core.streets.alongside`), it's built where that is. With its near edge more than
NATURE_STRIP_MIN_M behind the kerb's face there's a nature strip in front of it: the ground at the kerb is grass, no wider
than that, and the footpath is drawn behind (`core.streets.paths`). Nearer, it's the footpath at the kerb, in the mapped
one's material. Where shops stand on it (walls within SHOP_M of its back edge along most of SHOP_RUN_M) there's no strip:
all the ground from the kerb is footpath. A side with none mapped is given the commonest of these kinds (`usual_strip`):
outside Tasmania a nature strip as wide as the mapped ones' on that side, or USUAL_STRIP_M, with a USUAL_PATH_M footpath
behind it (`Plan.walk`), where there's room for both before the reserve's edge and SHOP_M off the buildings; else, and where
CBD-dense, a footpath at the kerb.

**Where a council maps its footpaths as areas** (`Footways`; Hobart's), theirs set the paved width, measured across the
area that starts within FOOTWAY_NEAR_M of the kerb's face, and whether it's concrete or asphalt (`council_paths`); the
strip is drawn at the kerb even where the real one has grass before it, unless OSM has the footpath behind a nature strip
too: then it's built there, as above. Where the council's starts at the kerb and OSM's line doesn't, it's at the kerb. A
side the council has none on for FOOTWAY_NONE_M or more, where it has one across the road, has no footpath, unless OSM
says that it does.

**Junctions** (Q8): where a side road leaves a kerbed stretch its stub's flares follow a kerb return of RETURN_M (or
RETURN_MAJOR_M where either road is secondary or above), the kerb runs round it and STUB_KERB_M up the stub's edges,
and the footpath ends at the return.

**Driveways** (Q9): each driveway, service road, track or private road OSM maps leaving a kerbed stretch gets a KC
vehicular crossing: CROSSOVER_M wide (or the way's own width, if wider) with WING_M transitions, the kerb's face sloped
over CROSSOVER_KC_M from a 20 mm lip and its ramp lower and longer, the footpath across it concrete. Wings are joined
where less than CROSSOVER_JOIN_M of kerb would be left between two. None is inferred from the parcels; the
houses' made-up ones (`core.house_drives`) get the same.

**Pram ramps** (phase 3, Q8): LGAT TSD-R18's type A, a third weight `p` along the kerb beside the crossover's `x`. Where
it's 1 the face drops flush with the channel and the kerb's back moves out to PRAM_RAMP_M behind the face, so the ramp
rises RAMP_RISE_M at 1 in 10 (steeper, to 1 in 8 at PRAM_MIN_RAMP_M, where the footpath is too narrow for that and a
PRAM_LANDING_M landing); it falls to 0 over PRAM_WING_M either side, the 45-degree wings. That ramp is gentle enough to
drive, so where `p` is 1 the drawn ramp is the physics as well (`1ROAD_<tag>KP###`, ROAD, drawn in the kerb's concrete)
and no hidden ramp lies under it; over the wings the hidden ramp runs as at a kerb, lower and longer. Warning TGSIs
(`TGSI_<tag>###`, drawn only) lie across the ramp TGSI_DEPTH_M deep, TGSI_SETBACK_M back from the face, as wide as it,
in yellow (`textures.tgsi`, our own).

**Furniture and scenery** (Q10): signal posts, blades and signs stand POST_BEHIND_M behind the kerb face on the
footpath; no guide posts; trees TREE_BEHIND_M or more behind the kerb face and none further than TREE_INTO_PATH_M into
the footpath; buildings kept off the footpath rather than BUILDING_CLEAR_M off the road; timing gates GATE_BEHIND_M
behind the kerb face. The AI line's margin is from the kerb face, plus AI_EXTRA_M (Q11).
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field, fields, replace

import numpy as np
import shapely
from scipy.ndimage import binary_dilation, maximum_filter1d, minimum_filter1d, uniform_filter1d
from scipy.spatial import cKDTree

from mapcreator.core import section as sec
from mapcreator.core import streets, usual_roads

FORMAT_VERSION = 1

# -- the KC profile (TSD-R14-v3), metres ----------------------------------------------------------------------------
CHANNEL_M = 0.45  # the channel, from its lip (the road's edge as drawn) to the kerb's face
FACE_BATTER_M = 0.04  # the face's batter, in plan
KERB_TOP_M = 0.11  # the kerb's flat top
KC_WIDTH_M = CHANNEL_M + FACE_BATTER_M + KERB_TOP_M  # 0.6 m overall
TOP_FALL = 1.0 / 30.0  # the top falls to the road
CHANNEL_DIP_M = 0.01  # the channel's invert below its lip (drawn only; the physics runs flat to the lip)
# -- physics -------------------------------------------------------------------------------------------------------
RAMP_M = KC_WIDTH_M  # the hidden ramp, from the channel's lip to the kerb's back: 1 in 4
RAMP_RISE_M = 0.15  # the kerb's top above the lip: the footpath starts here
KERB_TAPER_M = 2.0  # a kerb rises from nothing to full height over this at each end
# -- footpaths ------------------------------------------------------------------------------------------------------
PATH_FALL = 0.02  # rising away from the road (TSD-R11 note 3, [B] p. 27)
PATH_MIN_M = 1.2  # TSD-R11 note 2: "Min width 1.2m"
PATH_MAX_M = 6.0  # a reserve edge further than this behind the kerb isn't the footpath's
PATH_CBD_MAX_M = 10.0  # where CBD-dense: Collins Street east's reserve is 5.5-7.5 m behind the kerb (in game, 21 Dec 2026)
PATH_DEFAULT_M = 1.5  # TSD-R11: "Generally 'W' = 1.5m when footpath is adjacent to kerb"
PATH_CBD_M = 2.4  # commercial footpaths, preferably ([B] 3.6)
# A footpath mapped with its near edge this far behind the kerb's face has a nature strip in front of it; nearer, it's the
# footpath at the kerb, as OSM's lines are a metre or so out. Further than the most, it isn't the street's.
NATURE_STRIP_MIN_M, NATURE_STRIP_MAX_M = 1.0, 9.0
# A made-up nature strip and the footpath behind it: in seven cities (Dec 2026) 69 to 90% of main roads' mapped footpaths
# stand behind one, 2.7 to 4.1 m wide in the middle case; footpaths are 1.2 m wide in the middle case.
USUAL_STRIP_M, USUAL_PATH_M = 3.2, 1.2
STRIP_RUN_M = 40.0  # room for one over less than this along the road isn't used
SHOP_M, SHOP_RUN_M = 2.5, 40.0
WIDE_VERGE_M = 3.0  # wider than this outside the CBD: a PATH_DEFAULT_M path and grass behind
RAY_START_M = 0.3  # rays for the reserve's edge start this far out from the centreline (the research's)
RAY_REACH_M = 30.0
PATH_SAMPLE_M = 2.0  # the reserve's edge is measured this often
FOOTWAY_NEAR_M = 4.0  # a council's footpath starting further than this behind the kerb isn't the street's own
FOOTWAY_SEAM_M = 0.3  # two areas this near each other, across the footpath, are one (a paved strip beside asphalt)
FOOTWAY_NONE_M = 40.0  # a shorter gap in a council's footpaths is a side road's mouth
PATH_COUNCIL, PATH_TAGS = 1, 2  # `Plan.path_by`: a council's footpaths, OSM's `sidewalk` tags
PATH_WINDOW = 9  # samples in the running median that settles it
PATH_SMOOTH_M = 6.0
PATH_STEADY_M = 20.0  # a suburb's paved footpath keeps a width for this far or doesn't take it (`_paved`)
CONCRETE_SURFACES = frozenset({"concrete", "concrete:plates", "concrete:lanes", "paving_stones", "sett", "paved",
                               "bricks", "cobblestone"})
ASPHALT_SURFACES = frozenset({"asphalt", "chipseal"})
# -- which stretches ------------------------------------------------------------------------------------------------
TOWN_SPEED_KMH = 65.0  # 60 km/h, and 40 miles an hour
SURVEYED_SPEED_KMH = 80.0  # a kerb a road authority surveyed is drawn on a road signed this or less
TOWN_BUILDINGS = 8
TOWN_RADIUS_M = 80.0
# CBD-dense (`cbd_dense`): building walls on the reserve's edge, as half the CBD's are (estimate).
CBD_SETBACK_M = 1.0
CBD_WINDOW = 13  # samples, PATH_SAMPLE_M apart: about 25 m
CBD_SHARE = 0.5
RULE_STEP_M = 5.0
MIN_STRETCH_M = 150.0  # estimate (the research's Q1)
MAX_GAP_M = 100.0  # estimate
# A longer gap in a town street is a park, a school or a waterfront, still kerbed. Measured against the councils' own
# kerb lines (27 Dec 2026, Launceston and Hobart, 27 gaps of 100 to 340 m along one street between two town stretches):
# where at least LONG_GAP_SHARE of the gap has GAP_BUILDINGS or more buildings in reach, 21 of 24 were kerbed all along
# and the rest for 29 to 45% of it. The one with no kerb at all had fewer buildings.
LONG_GAP_M = 400.0
LONG_GAP_SHARE = 0.85
GAP_BUILDINGS = 2
GAP_LANES = 3  # or this many lanes one way: a city street whatever stands beside it (estimate)
MIN_PIECE_M = 25.0  # a town stretch cut in two by a roundabout or a bridge keeps a piece no shorter than this
CBD_MIN_M = 50.0  # a CBD-dense stretch shorter than this is the town's, and gaps shorter than this are closed
BLOCK_MARGIN_M = 10.0  # either side of a bridge, tunnel, roundabout or slip ramp, no kerb
RAMP_BLOCK_M = 100.0  # from where a slip ramp leaves the route, the way it goes: its taper runs along the road
NEVER_CLASSES = frozenset({"motorway", "motorway_link", "raceway"})
FAST_TRUNK_KMH = 80.0
# -- width ----------------------------------------------------------------------------------------------------------
# -- the councils' own kerb lines (`providers.councils.kerb_lines`) -----------------------------------------------
COUNCIL_NEAR_M = 2.5  # a kerb line nearer the centreline than this is an island's or a median's, not the edge's
COUNCIL_OUTER_NEAR_M = 1.5  # unless the source says that it's the road's own outer kerb: a narrow street's may be
COUNCIL_REACH_M = 15.0  # and further than this, another road's
COUNCIL_PARALLEL_DEG = 45.0
COUNCIL_CENTRE_M = 1.2  # a road this far or less off the middle of its two outer kerbs is centred between them
# A road further off the middle than this isn't between its own two kerbs: one is another carriageway's or a car park's.
COUNCIL_PAIR_M = 3.0
COUNCIL_CENTRE_HOLD_M = 150.0  # ...and by as much where only one of them is found, this near to where both are
# A side whose kerb line stops and starts again within this (the mouth of a side street, a crossing) runs straight on
# across: 77 to 100% of the breaks in five councils' lines are at most 40 m (27 Dec 2026, 30 random routes).
COUNCIL_BRIDGE_M = 60.0
COUNCIL_MIN_HALF_M = 2.0
COUNCIL_LANE_M = 3.0  # a lane left narrower than this between the road's line and a council's kerb is the line's error
COUNCIL_SPARE_M = 3.5  # a divided road's carriageway this much wider than its lanes has the other one's kerb: a lane more
COUNCIL_TAPER = 0.4  # and a side moves out or in no faster than this, metres a metre: a build-out's own corner
COUNCIL_EASE_M = 6.0  # a council's kerb follows the street's own changes of width (build-outs), smoothed this much
# -- the councils' own road widths (`providers.councils.road_widths`), where they publish no kerb lines -------------
# 27 Dec 2026, OSM's streets against four councils' lines: 95% of the lines are within 4.2 m of the street's.
WIDTH_REACH_M = 6.0  # a council's road line this near the centreline may be this road's
WIDTH_OFF_M = 1.0  # and no further off it than half its own width and this: else it's another road's
WIDTH_ONE_WAY_SHARE = 0.25  # on a one-way road, this share of its width: else it's the line of both carriageways
WIDTH_PARALLEL_DEG = 25.0
WIDTH_LANE_M = 2.5  # a width with less than this for each of OSM's `lanes` isn't this road's (one carriageway's, or a slip)
WIDTH_HOLD_M = 40.0  # held this far where none is found (a junction, a line that ends short)
# -- kerb to kerb from the rule (`kerb_to_kerb`): calibrated 25 Nov 2026 against the councils' kerb lines on Hobart's
# and Glenorchy's town roads (docs/known-issues.md, "Kerbs and footpaths"): each the median measured on a random 70%
# of the streets, to 0.1 m, and tested on the other 30%
LOCAL_KERB_TO_KERB_M = 8.0  # residential, unclassified, living_street, road (LGAT's new local road is 8.9)
CLASS_KERB_TO_KERB_M = {"tertiary": 10.0, "secondary": 12.8, "primary": 12.8,
                        "trunk": 12.8}  # secondary 12.76, primary 12.84; trunk as primary (none two-way in town)
MARKED_KERB_TO_KERB_M = 11.0  # two-way with `lanes` tagged (marked lanes): LGAT TSD-R06-v3's collector, measured 11.0
PARKING_LANE_M = 2.3  # off kerb to kerb for each side OSM's `parking:*` says has no on-street parking (estimate)
NO_PARKING_VALUES = ("no", "separate")
CBD_KERB_TO_KERB_M = 12.5  # at least this where CBD-dense: the CBD's measured median
# Calibrated 28 Nov 2026 on the same streets and the same 70/30 split (docs/known-issues.md, "Kerbs and footpaths"):
DIVIDED_KERB_TO_KERB_M = 8.3  # one carriageway of a divided road, outer kerb to the median's (`divided`), any class
ONE_WAY_LOCAL_KERB_TO_KERB_M = 7.3  # a one-way local street (not a divided road's carriageway)
WIDTH_EASE_M = 30.0
# The inside of a tight bend: everything out to the footpath's back edge stays within this share of the bend's radius, or
# the cross-sections cross over one another there and the paving folds into steps. Evened over BEND_EASE_M.
BEND_SHARE = 0.8  # as the ground's beyond it (`mesh.FOLD_FRACTION`)
BEND_EASE_M = 12.0
FOLDED_WITHIN_M = 80.0  # where they cross all the same (`folded`), they're no further apart than this along one corner (estimate)
BEND_FLARE = 1 / 6  # and on its way in to a bend the kerb nears the road by no more than this, metre for metre (estimate)
BEND_BULGE_M = 24.0  # and a stretch beside one that's wider for less than this isn't drawn wider (estimate)
# -- junctions and driveways ---------------------------------------------------------------------------------------
RETURN_M = 5.0  # LGAT 2026 [B] 3.4.7: "a minimum kerb radii of 5m"
RETURN_MAJOR_M = 8.0  # where either road is secondary or above
RETURN_MAJOR_CLASSES = frozenset({"secondary", "primary", "trunk", "motorway"})
STUB_KERB_M = 10.0  # the kerb runs this far up a side road's stub past its return, then tapers off
CROSSOVER_M = 3.6  # TSD-R09-v3, typical and minimum
WING_M = 1.0
CROSSOVER_JOIN_M = 0.5  # wings dropped where less kerb than this would be left between two crossings
CROSSOVER_KC_M = 0.9  # the KC vehicular crossing: 900 wide overall, its face sloped from a 20 mm lip
CROSSOVER_LIP_M = 0.02
CROSSOVER_CLEAR_M = 3.0  # no crossover this near a side road's mouth (the return's kerb meets the road's there)
# -- pram ramps (TSD-R18-v3 type A; AS 1428.1 and AS/NZS 1428.4.1 as council drawings quote them) -----------------
PRAM_W_M = 1.5  # the ramp's width along the kerb ("1.5 m wide"); drawn to whole rows (`pram_weights`)
PRAM_WING_M = 1.5  # each wing along the kerb: the 45-degree flare from the ramp's back to the kerb's
PRAM_RAMP_M = 1.5  # the ramp behind the face: RAMP_RISE_M over it is 1 in 10
PRAM_MIN_RAMP_M = 1.2  # and no shorter: 1 in 8, AS 1428.1's limit
PRAM_LANDING_M = 0.5  # the footpath left level behind a full-length ramp, or the ramp shortens
PRAM_KERB_GAP_M = 0.6  # TSD-R18: "Kerb upstand between adjacent ramps at intersections to be 0.6m (min)"
TGSI_SETBACK_M = 0.3  # warning TGSIs 300 mm back from the kerb's face (AS/NZS 1428.4.1 via City of Sydney C27)
TGSI_DEPTH_M = 0.6  # and 600 mm deep
TGSI_LIFT_M = 0.008  # a drawn decal this far above the ramp, which it follows
TGSI_TILE_M = 0.6  # its texture's repeat
TGSI_MATERIAL = "tgsi"
# -- what stands beside a kerbed road -------------------------------------------------------------------------------
POST_BEHIND_M = 0.6  # signal posts, blades and signs, behind the kerb face (Spec 730: at least 0.5 m)
TREE_BEHIND_M = 0.8
TREE_INTO_PATH_M = 1.0
BUILDING_SLACK_M = 0.1  # a building may stand this much over the footpath's back edge before it's left out
GATE_BEHIND_M = 0.5
AI_EXTRA_M = 0.3  # the AI line's margin is measured from the kerb face, plus this (Q11)
RAIL_BEHIND_M = 0.3  # a guard rail stands this far behind the footpath
# -- meshes ---------------------------------------------------------------------------------------------------------
WINDOW_M = 400.0  # packed by material per this much of the road, as the stubs' meshes are
KERB_TILE_M = 1.0
PATH_TILE_M = 3.0
# The grass behind a kerb is the ground behind it, not the mown verge: a town's ground (`core.grass`'s pasture and urban
# class, and the one material of a track without a vegetation map), its texture laid as the terrain's is (`ground_uv`),
# so the two run into each other. As mown verge it was a lime band with a hard edge at the reserve's edge (in game, New
# Town, Dec 2026).
GRASS_MATERIAL = "terrain"
GRASS_TILE_M = 16.0
KERB_MATERIAL = "kerb"  # the roundabout island's concrete (`core.roundabouts`)
PATH_MATERIALS = {False: "footpath_asphalt", True: "footpath_concrete"}
PATH_TEXTURES = {"footpath_asphalt": "asphalt", "footpath_concrete": "kerb"}
VISUAL = "KERB_"
FOOTWAY = "1FOOTWAY_"
# The hidden ramps: 1ROAD_KB### along the route, 1ROAD_<tag>KB### along a side road's stub and returns (tag J...: a
# stub's, so the checks count it as the stub's road, not the route's).
RAMP_NAME = re.compile(r"^1ROAD_\w*?KB\d{3}")
# A pram ramp's drawn and physical surface: 1ROAD_KP### along the route, 1ROAD_<tag>KP### on a return.
PRAM_NAME = re.compile(r"^1ROAD_\w*?KP\d{3}")
# The grass from a kerb's back, or its footpath's, to the reserve's edge: 1GRASS_K### along the route, 1GRASS_<tag>K###.
GRASS_NAME = re.compile(r"^1GRASS_\w*?K\d{3}")
TGSI = "TGSI_"


def is_ramp(name: str) -> bool:
    """A kerb's hidden ramp mesh (`meshes`)."""
    return bool(RAMP_NAME.match(name))


def is_pram(name: str) -> bool:
    """A pram ramp's surface mesh (`meshes`): drawn, and road."""
    return bool(PRAM_NAME.match(name))


def is_grass(name: str) -> bool:
    """A kerb's strip of grass (`meshes`), whose points are the kerb's own rows."""
    return bool(GRASS_NAME.match(name))


# -- which stretches --------------------------------------------------------------------------------------------------

def maxspeed_kmh(tags: dict) -> float | None:
    """The posted speed (km/h) from `maxspeed`, or None where it's missing or can't be read. `AU:urban` is 50 and
    `AU:rural` 100 (Australia's defaults)."""
    v = str(tags.get("maxspeed") or "").strip().lower()
    if v.endswith(":urban"):
        return 50.0
    if v.endswith(":rural"):
        return 100.0
    m = re.match(r"^(\d+(?:\.\d+)?)\s*(mph|km/h|kmh|kph)?$", v)
    if not m:
        return None
    x = float(m.group(1))
    return x * 1.609344 if m.group(2) == "mph" else x


def _base_class(tags: dict) -> str:
    return str(tags.get("highway") or "").removesuffix("_link")


def never_kerbed(tags: dict) -> bool:
    """A run no kerb is drawn on, whatever's beside it: a motorway, a race track, or a trunk road signed FAST_TRUNK_KMH
    or more."""
    hw = str(tags.get("highway") or "")
    if hw in NEVER_CLASSES:
        return True
    v = maxspeed_kmh(tags)
    return _base_class(tags) == "trunk" and v is not None and v >= FAST_TRUNK_KMH


def town_speed(tags: dict) -> bool:
    """`maxspeed` at TOWN_SPEED_KMH or under, or untagged."""
    v = maxspeed_kmh(tags)
    return v is None or v <= TOWN_SPEED_KMH


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(first, last + 1) of each run of True."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]]).astype(np.int8)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def gores(s: np.ndarray, ramps: list) -> dict:
    """Per side ("L", "R"), the stations with a slip ramp or a shallow side road running beside the road, where that side
    has no kerb: RAMP_BLOCK_M the way it goes from where they meet, and BLOCK_MARGIN_M at both ends. `ramps`: (station,
    "left" or "right", "ahead" or "back"), or None for a way that isn't known, which takes both. Less than MIN_PIECE_M
    between two has none either."""
    s = np.asarray(s, float)
    out = {side: np.zeros(len(s), bool) for side in "LR"}
    for at, side, along in ramps:
        back = BLOCK_MARGIN_M + (0.0 if along == "ahead" else RAMP_BLOCK_M)
        ahead = BLOCK_MARGIN_M + (0.0 if along == "back" else RAMP_BLOCK_M)
        out[side[0].upper()] |= (s >= at - back) & (s <= at + ahead)
    for on in out.values():
        for (_, a), (b, _) in itertools.pairwise(_runs(on)):
            if s[b] - s[a - 1] < MIN_PIECE_M:
                on[a:b] = True
    return out


def stretches(mask: np.ndarray, s: np.ndarray, min_m: float = MIN_STRETCH_M, gap_m: float = MAX_GAP_M,
              hard: np.ndarray | None = None, street: np.ndarray | None = None) -> np.ndarray:
    """`mask` with its gaps under `gap_m` closed (between two True stretches, never at the road's ends), then its
    stretches under `min_m` dropped, then any station of `hard` taken out again, and what that leaves under MIN_PIECE_M
    (or `min_m`, if less). So a roundabout or a bridge in a town street doesn't make two short streets of it. `street`:
    the stations that look like a town street's though they aren't in `mask`: a gap up to LONG_GAP_M with that for
    LONG_GAP_SHARE of it is closed too."""
    s = np.asarray(s, float)
    out = np.asarray(mask, bool).copy()
    runs = _runs(out)
    for (_, b), (a, _) in zip(runs, runs[1:]):  # the gap between two stretches: stations b .. a-1
        gap = s[a] - s[b - 1]
        if gap <= gap_m or (street is not None and gap <= LONG_GAP_M and street[b:a].mean() >= LONG_GAP_SHARE):
            out[b:a] = True

    def drop(least: float) -> None:
        for a, b in _runs(out):
            if s[b - 1] - s[a] < least:
                out[a:b] = False

    drop(min_m)
    if hard is not None:
        out &= ~np.asarray(hard, bool)
        drop(min(min_m, MIN_PIECE_M))
    return out


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def ramp_in(mask: np.ndarray, s: np.ndarray, metres: float) -> np.ndarray:
    """0 outside `mask`, rising smoothly to 1 over `metres` in from each end of each of its stretches."""
    s = np.asarray(s, float)
    out = np.zeros(len(s))
    for a, b in _runs(mask):
        d = np.minimum(s[a:b] - s[a], s[b - 1] - s[a:b])
        out[a:b] = _smoothstep(d / metres) if metres > 0 else 1.0
    return out


def _paved(width: np.ndarray, cbd: np.ndarray, step: float) -> np.ndarray:
    """How much of each station's footpath, `width` from the kerb face to the reserve's edge (0 where there's none), is
    paved: all of it in a CBD, and in a suburb where the reserve is no more than WIDE_VERGE_M deep; else the standard
    path, and grass behind. In a suburb it widens, or narrows again, only for PATH_STEADY_M or more. Where the
    reserve's depth changes, from a standard path to a wide verge say, it passes through the depths between in a few
    metres, and the paving bulged out there and back by up to 1.5 m: 535 places in 95 km of town kerbs (Dec 2026)."""
    width = np.asarray(width, float)
    out = width.copy()
    steady = 2 * int(round(PATH_STEADY_M / step / 2)) + 1
    smooth = max(int(round(PATH_SMOOTH_M / step)), 1)
    for a, b in _runs(~cbd & (width > 0)):
        w = width[a:b]
        pv = np.where(w > WIDE_VERGE_M, PATH_DEFAULT_M, w)
        pv = maximum_filter1d(minimum_filter1d(pv, steady, mode="nearest"), steady, mode="nearest")
        pv = minimum_filter1d(maximum_filter1d(pv, steady, mode="nearest"), steady, mode="nearest")
        out[a:b] = np.minimum(uniform_filter1d(np.minimum(pv, w), smooth, mode="nearest"), w)
    return out


def bend_reach(heading: np.ndarray, step: float) -> dict[str, np.ndarray]:
    """Per side, how far from the centreline the road's surface may reach at each station: BEND_SHARE of the radius on
    the inside of a bend, no limit elsewhere (a very large number)."""
    heading = np.unwrap(np.asarray(heading, float))
    bend = np.gradient(heading, step) if len(heading) > 1 else np.zeros(len(heading))
    size = 2 * int(round(BEND_EASE_M / step / 2)) + 1
    out = {}
    for side, inward in (("L", bend), ("R", -bend)):
        reach = BEND_SHARE / np.maximum(inward, 1e-4)
        # The least within the window, then its mean: smooth, and never more than the bend allows.
        out[side] = uniform_filter1d(minimum_filter1d(np.minimum(reach, 2 * COUNCIL_REACH_M), size, mode="nearest"),
                                     size, mode="nearest")
    return out


def folded(s: np.ndarray, xy: np.ndarray, heading: np.ndarray, reach: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Per side, the stations whose cross-section crosses another's within its `reach` (from the centreline to a footpath's back
    edge): inside a corner tighter than the road itself is wide there, where the route turns at a junction. `bend_reach` can't
    keep the kerb out of it, as the road is as wide as mapped."""
    s, xy, heading = np.asarray(s, float), np.asarray(xy, float), np.asarray(heading, float)
    out = {}
    for side, sign in (("L", 1.0), ("R", -1.0)):
        to = xy + sign * np.column_stack([-np.sin(heading), np.cos(heading)]) * np.asarray(reach[side], float)[:, None]
        rows = shapely.linestrings(np.stack([xy, to], axis=1))
        i, j = shapely.STRtree(rows).query(rows, predicate="intersects")
        out[side] = np.zeros(len(s), bool)
        out[side][i[(i != j) & (np.abs(s[i] - s[j]) < FOLDED_WITHIN_M)]] = True  # and not where the route comes by again
    return out


def flared(half: np.ndarray, cap: np.ndarray, step: float) -> np.ndarray:
    """`half`, a side's half width, held within `cap` where that's less, and brought down to it along the road either
    side at BEND_FLARE. A kerb that only turned in at the bend itself stood out into the corner as a nose, where the
    kerbs before and after it were wider. A bulge shorter than BEND_BULGE_M in what's left beside the bend, where the real
    corner's kerb swings wide, is levelled too."""
    half, cap = np.asarray(half, float), np.asarray(cap, float)
    limit = np.where(cap < half, cap, np.inf)
    if not np.isfinite(limit).any():
        return half
    rise = np.arange(len(half)) * step * BEND_FLARE
    ahead = np.minimum.accumulate(limit - rise) + rise
    behind = (np.minimum.accumulate((limit + rise)[::-1]) - rise[::-1])[::-1]
    out = np.minimum(half, np.minimum(ahead, behind))
    size = 2 * int(round(BEND_BULGE_M / step / 2)) + 1
    level = maximum_filter1d(minimum_filter1d(out, size, mode="nearest"), size, mode="nearest")
    beside = maximum_filter1d(np.isfinite(limit).astype(np.uint8), size, mode="nearest") > 0
    for a, b in _runs(level < out - 1e-6):
        if beside[a:b].any():
            out[a:b] = level[a:b]
    return out


def _dilate(mask: np.ndarray, s: np.ndarray, metres: float) -> np.ndarray:
    mask = np.asarray(mask, bool)
    if not mask.any() or metres <= 0:
        return mask
    step = float(s[1] - s[0]) if len(s) > 1 else 1.0
    k = max(int(round(metres / step)), 1)
    return binary_dilation(mask, structure=np.ones(2 * k + 1, bool))


def building_counts(xy: np.ndarray, s: np.ndarray, centroids: np.ndarray, radius: float = TOWN_RADIUS_M,
                    step_m: float = RULE_STEP_M) -> np.ndarray:
    """The number of building centroids within `radius` of each station, counted every `step_m` and held between."""
    xy, s = np.asarray(xy, float), np.asarray(s, float)
    n = len(s)
    if not len(centroids) or not n:
        return np.zeros(n, int)
    step = float(s[1] - s[0]) if n > 1 else 1.0
    every = max(int(round(step_m / step)), 1)
    idx = np.arange(0, n, every)
    counts = cKDTree(np.asarray(centroids, float)).query_ball_point(xy[idx], r=radius, return_length=True)
    nearest = np.clip(np.round(np.arange(n) / every).astype(int), 0, len(idx) - 1)
    return np.asarray(counts, int)[nearest]


# -- width -------------------------------------------------------------------------------------------------------------

def _lanes(tags: dict) -> int:
    """`lanes` as `section.width_from_tags` reads it (1 to 6), or 0 where it's missing or can't be read."""
    v = str(tags.get("lanes") or "").strip()
    return int(v) if v.isdigit() and 1 <= int(v) <= 6 else 0


def _oneway(tags: dict) -> bool:
    return str(tags.get("oneway") or "") in ("yes", "true", "1", "-1")


def no_parking_sides(tags: dict) -> int:
    """How many sides OSM says have no on-street parking: `parking:both`, `parking:left`, `parking:right` (or the
    older `parking:lane:*`) set to `no` or `separate` (parking off the street)."""
    def v(side):
        return str(tags.get(f"parking:{side}") or tags.get(f"parking:lane:{side}") or "").strip().lower()
    if v("both") in NO_PARKING_VALUES:
        return 2
    return sum(v(side) in NO_PARKING_VALUES for side in ("left", "right"))


def kerb_to_kerb(tags: dict, today_m: float, cbd: bool, divided: bool = False) -> float:
    """A kerbed run's width, kerb face to kerb face (Q5), calibrated against the councils' kerb lines (the constants'
    notes). Its `width` tag where it has one; else its class's measured median (CLASS_KERB_TO_KERB_M on tertiary
    roads and above, LOCAL_KERB_TO_KERB_M on the rest; ONE_WAY_LOCAL_KERB_TO_KERB_M on a one-way local street), at
    least MARKED_KERB_TO_KERB_M on a two-way road with `lanes` tagged, less PARKING_LANE_M for each side tagged with no
    on-street parking; at least CBD_KERB_TO_KERB_M where it's CBD-dense. On one carriageway of a divided road
    (`divided`: `core.signs.divided_carriageway`, found by the route stage) DIVIDED_KERB_TO_KERB_M whatever its class,
    and no CBD floor: the carriageway, outer kerb to the median's, not the road. Never under `today_m` (the road as it
    was, with the job's width option: on a multi-lane road, its `lanes` x the lane width) plus two channels, nor over
    `section.MAX_WIDTH`. A road's extra lanes add nothing more: the lanes tagged on Hobart's multi-lane streets take
    the room of the lanes by the kerb (fitted, an extra lane added 0 m over the road's own width).

    Where a country has its own usual widths (`core.usual_roads`), a road is as wide in town as out of it: those
    medians, with their parking lanes, are of Australian streets."""
    if usual_roads.LINES in tags:
        return float(min(today_m + 2 * CHANNEL_M, sec.MAX_WIDTH))
    w = sec._parse_metres(tags.get("width"))
    if w is not None and 0 < w <= sec.MAX_WIDTH:
        kk = w
    else:
        lanes = _lanes(tags)
        cls = _base_class(tags)
        if divided:
            kk = DIVIDED_KERB_TO_KERB_M
        elif _oneway(tags) and cls not in CLASS_KERB_TO_KERB_M:
            kk = ONE_WAY_LOCAL_KERB_TO_KERB_M
        else:
            kk = CLASS_KERB_TO_KERB_M.get(cls, LOCAL_KERB_TO_KERB_M)
        if lanes >= 2 and not _oneway(tags):
            kk = max(kk, MARKED_KERB_TO_KERB_M)
        kk -= no_parking_sides(tags) * PARKING_LANE_M
    if cbd and not divided:
        kk = max(kk, CBD_KERB_TO_KERB_M)
    return float(min(max(kk, today_m + 2 * CHANNEL_M), sec.MAX_WIDTH))


# -- footpaths ---------------------------------------------------------------------------------------------------------

NO_VALUES = ("no", "none")
YES_VALUES = ("yes", "both", "separate")


def footpath_sides(tags: dict, reversed_: bool = False) -> tuple[bool, bool]:
    """Whether the route's left and right sides have a footpath: both, unless `sidewalk` (or `sidewalk:both`,
    `sidewalk:left`, `sidewalk:right`) says otherwise. A footpath mapped as its own way (`separate`) is one. Left and
    right are the way's; `reversed_` turns them round for a route driving it the other way."""
    left = right = True
    v = str(tags.get("sidewalk") or "").strip().lower()
    if v in NO_VALUES:
        left = right = False
    elif v == "left":
        right = False
    elif v == "right":
        left = False
    both = str(tags.get("sidewalk:both") or "").strip().lower()
    if both in NO_VALUES:
        left = right = False
    elif both in YES_VALUES:
        left = right = True
    for key, side in (("sidewalk:left", "L"), ("sidewalk:right", "R")):
        x = str(tags.get(key) or "").strip().lower()
        if x in NO_VALUES or x in YES_VALUES:
            if side == "L":
                left = x not in NO_VALUES
            else:
                right = x not in NO_VALUES
    return (right, left) if reversed_ else (left, right)


def footpath_on(tags: dict, side: str, reversed_: bool = False) -> bool:
    """Whether OSM's `sidewalk` tags themselves say that the route's `side` ("L", "R") has a footpath, not only that they
    don't say otherwise."""
    return footpath_tagged(tags) and footpath_sides(tags, reversed_)["LR".index(side)]


def footpath_tagged(tags: dict) -> bool:
    """Whether OSM says anything of a footpath, so that `footpath_sides` isn't only its default."""
    return any(str(tags.get(k) or "").strip() for k in ("sidewalk", "sidewalk:both", "sidewalk:left", "sidewalk:right"))


def footpath_surface(tags: dict, side: str, reversed_: bool = False) -> bool | None:
    """True for concrete (or pavers), False for asphalt, from OSM's `sidewalk:<side>:surface`, `sidewalk:both:surface`
    or `sidewalk:surface` on the route's `side` ("L", "R"); None where none says."""
    way_side = {"L": "left", "R": "right"}[side]
    if reversed_:
        way_side = "right" if way_side == "left" else "left"
    for key in (f"sidewalk:{way_side}:surface", "sidewalk:both:surface", "sidewalk:surface"):
        v = str(tags.get(key) or "").strip().lower()
        if v in CONCRETE_SURFACES:
            return True
        if v in ASPHALT_SURFACES:
            return False
    return None


def first_hits(origin: np.ndarray, direction: np.ndarray, geoms: list, start: float = RAY_START_M,
               reach: float = RAY_REACH_M) -> np.ndarray:
    """The distance from each origin, along its direction, to the first boundary of any of `geoms` between `start`
    and `reach`; NaN where there's none."""
    origin, direction = np.asarray(origin, float), np.asarray(direction, float)
    out = np.full(len(origin), np.nan)
    if not len(origin) or not geoms:
        return out
    rays = shapely.linestrings(np.stack([origin + direction * start, origin + direction * reach], axis=1))
    geoms = np.asarray(geoms, dtype=object)
    polygonal = np.isin(shapely.get_type_id(geoms), (3, 6))  # a polygon's edge is its boundary; a line is its own
    edges = np.where(polygonal, shapely.boundary(geoms), geoms)
    tree = shapely.STRtree(edges)
    ri, gi = tree.query(rays, predicate="intersects")
    if not len(ri):
        return out
    hits = shapely.intersection(rays[ri], edges[gi])
    pts, which = shapely.get_coordinates(hits, return_index=True)
    if not len(pts):
        return out
    ray = ri[which]
    d = np.hypot(*(pts[:, :2] - origin[ray]).T)
    np.fmin.at(out, ray, d)
    return out


def _settled(values: np.ndarray, valid: np.ndarray, window: int = PATH_WINDOW) -> tuple[np.ndarray, np.ndarray]:
    """A running median of `values` over `window` samples, of the valid ones only, and whether at least half the
    window was valid (else the value isn't used)."""
    n = len(values)
    half = window // 2
    v = np.where(valid, values, np.nan)
    padded = np.concatenate([np.full(half, np.nan), v, np.full(half, np.nan)])
    win = np.lib.stride_tricks.sliding_window_view(padded, window)
    count = np.isfinite(win).sum(axis=1)
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(win, axis=1)
    ok = count >= max(window // 2, 1)
    return np.where(ok, med, np.nan)[:n], ok[:n]


@dataclass
class Footways:
    """A council's footpaths: (polygon, whether it's concrete or pavers: None where that isn't said) each, and the
    sources they came from."""
    areas: list = field(default_factory=list)
    sources: set = field(default_factory=set)


def council_paths(origin: np.ndarray, direction: np.ndarray, face: np.ndarray, footways: Footways
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each origin's footpath along its direction, from a kerb's face `face` metres out: its width, whether it's
    concrete (1 or 0) and how far behind the face it starts, NaN where the council has none there or doesn't say. Bands that touch are one footpath, made of
    the widest's."""
    n = len(origin)
    width, concrete, starts = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    if not n or not footways.areas:
        return width, concrete, starts
    start = np.maximum(face - 0.5, 0.0)[:, None]
    reach = (face + PATH_CBD_MAX_M)[:, None]
    rays = shapely.linestrings(np.stack([origin + direction * start, origin + direction * reach], axis=1))
    areas = np.array([a for a, _ in footways.areas], dtype=object)
    ri, ai = shapely.STRtree(areas).query(rays, predicate="intersects")
    bands: dict[int, list] = {}
    for r, a, part in zip(ri, ai, shapely.intersection(rays[ri], areas[ai])):
        for piece in shapely.get_parts(part):
            if piece.length > 0.1:
                d = (shapely.get_coordinates(piece) - origin[r]) @ direction[r] - face[r]
                bands.setdefault(int(r), []).append((float(d.min()), float(d.max()), footways.areas[a][1]))
    for r, found in bands.items():
        found.sort(key=lambda b: b[:2])
        first, last, _ = found[0]
        if first > FOOTWAY_NEAR_M:
            continue
        used = []
        for a, b, made in found:
            if a > last + FOOTWAY_SEAM_M:
                break
            last = max(last, b)
            used.append((b - a, made))
        width[r], starts[r] = last - max(first, 0.0), max(first, 0.0)
        made = max(used, key=lambda u: u[0])[1]
        if made is not None:
            concrete[r] = float(made)
    return width, concrete, starts


# -- the plan ----------------------------------------------------------------------------------------------------------

@dataclass
class Plan:
    """Kerbs and footpaths station by station (section.npz's `kerb_*` arrays), and how the road's halves change."""
    kerb: dict  # side ("L", "R") -> 0..1: 1 kerbed, 0 not, between at a kerb's tapered ends
    path: dict  # side -> metres from the kerb face to the footpath's back edge (the reserve's edge), paved or not
    paved: dict  # side -> metres from the kerb face that are paved (the rest is grass)
    concrete: dict  # side -> whether the paved footpath is concrete (else asphalt)
    half: dict  # side -> the road's half width to the channel's lip, as drawn (the section's, widened)
    cbd: np.ndarray  # CBD-dense stations
    summary: dict
    council: set = field(default_factory=set)  # the councils whose kerb lines were used (`providers.councils`)
    council_kerb: dict = field(default_factory=dict)  # side -> the stations whose kerb is a council's; {} without any
    survey_kerb: dict = field(default_factory=dict)  # side -> those a road authority's survey says have one; {} without
    # The road's width without the councils' road widths, for centreline.geojson, or None where none was used: those
    # come from another road dataset, which isn't merged with OpenStreetMap's (`docs/data-sources.md`).
    unsurveyed_width: np.ndarray | None = None
    strip: dict = field(default_factory=dict)  # side -> where `path` is a nature strip before a mapped footpath
    walk: dict = field(default_factory=dict)  # side -> metres of made-up footpath from `path` outwards; {} without any
    path_by: dict = field(default_factory=dict)  # side -> what said how the footpath is, PATH_COUNCIL | PATH_TAGS (0:
    # only the rules and the parcels); empty where no council's footpaths were read

    def any(self) -> bool:
        return bool(self.kerb["L"].any() or self.kerb["R"].any())


def usual_strip(s: np.ndarray, free: np.ndarray, room: np.ndarray, usual: float) -> np.ndarray:
    """How wide a made-up nature strip is at each station, 0 for none: `usual`, or as wide as there's `room` for, over at
    least NATURE_STRIP_MIN_M and only on `free` stations. It never comes and goes within STRIP_RUN_M."""
    step = float(s[1] - s[0]) if len(s) > 1 else 1.0
    m = max(int(round(STRIP_RUN_M / step)), 1)
    fits = free & (room >= NATURE_STRIP_MIN_M)
    for a, b in _runs(free & ~fits):  # a lack of room, with the metres either side
        fits[max(a - m // 2, 0):b + m // 2] = False
    for a, b in _runs(fits):
        if b - a < m:
            fits[a:b] = False
    return np.where(fits, np.minimum(room, usual), 0.0)


def none_plan(half_l: np.ndarray, half_r: np.ndarray, summary: dict | None = None) -> Plan:
    n = len(half_l)
    z = np.zeros(n)
    return Plan({"L": z, "R": z}, {"L": z, "R": z}, {"L": z, "R": z}, {"L": np.zeros(n, bool), "R": np.zeros(n, bool)},
                {"L": np.asarray(half_l, float), "R": np.asarray(half_r, float)}, np.zeros(n, bool),
                summary or {"kerbed_m": 0.0})


def plan(s, xy, heading, run, run_tags: list[dict], half_l, half_r, *, unsealed=None, blocked=None,
         centroids=(), buildings=(), parcels=None, reversed_runs=None, council=None, divided_runs=None, widths=None,
         no_kerb=None, gores=None, footpaths=None, footways=None, concrete_paths: bool = False,
         strips: bool = False, surveyed=None, whole=None) -> Plan:
    """Kerbs and footpaths along the route (module notes). `run` is each station's OSM run, `run_tags` each run's
    tags, `reversed_runs` whether the route drives each against its drawn direction (for its sides) and `divided_runs`
    whether each is one carriageway of a divided road (for its width, `kerb_to_kerb`). `half_l`,
    `half_r`: the road's half widths as they'd be without kerbs (the section's, eased, with the job's width option).
    `unsealed`: unsealed stations; `blocked`: stations never kerbed (bridges, tunnels, roundabouts: widened here by
    BLOCK_MARGIN_M). `centroids`: building footprints' centroids; `buildings` their polygons (a footpath stops
    at one standing over the reserve's edge); `parcels` the land parcels beside the road reserve, or None (footpaths
    then take PATH_CBD_M or PATH_DEFAULT_M). `council`: a callable giving the councils' kerb lines for a list of boxes
    (`providers.councils.kerb_lines.KerbLines`, or None where there are none to be had): where it has a kerb beside a
    station, the station is kerbed and the kerb stands there; where it marks an edge unkerbed, that side isn't;
    elsewhere the rule decides (`council_sides`). `widths`: a callable giving the councils' own road widths for a list of
    boxes (`providers.councils.road_widths.Width`s, or None): a stretch the rule kerbs, with no kerb line of a council's
    on either side, is that wide (`measured_widths`). `no_kerb`: per side, the stations with no room for a kerb there
    (`own_legs.no_kerb`), or None; `gores`: per side, the stations a slip ramp runs beside (`gores`), or None.
    `footpaths`: a callable giving the footpaths mapped in a list of boxes (`core.streets.Street`s), or None;
    `concrete_paths`: whether a footpath nobody says the surface of is concrete; `strips`: whether one nobody has mapped
    stands behind a nature strip. `whole`: a callable giving the stations where every footpath is mapped, so a side with
    none there has none unless OSM's `sidewalk` tags say it does, or None.
    `footways`: a callable giving the councils' footpaths as areas for a list of boxes (`Footways`, or None where there
    are none to be had).
    `surveyed`: per side, 1 where a road authority's survey has a kerb, 0 where it has none and NaN where it doesn't say
    (`road_survey.Along.kerb`), or None."""
    s, xy, heading = np.asarray(s, float), np.asarray(xy, float), np.asarray(heading, float)
    run = np.asarray(run, int)
    n = len(s)
    half_l, half_r = np.asarray(half_l, float), np.asarray(half_r, float)
    reversed_runs = list(reversed_runs) if reversed_runs is not None else [False] * len(run_tags)
    divided_runs = [bool(v) for v in divided_runs] if divided_runs is not None else [False] * len(run_tags)
    step = float(s[1] - s[0]) if n > 1 else 1.0
    speed_ok = np.array([town_speed(t) for t in run_tags], bool)[run]
    never = np.array([never_kerbed(t) for t in run_tags], bool)[run]
    if surveyed is not None:  # a trunk road signed 80 km/h has kerbs where they were surveyed
        there = (np.asarray(surveyed["L"]) == 1) | (np.asarray(surveyed["R"]) == 1)
        allowed = np.array([_base_class(t) not in NEVER_CLASSES and (maxspeed_kmh(t) or 0.0) <= SURVEYED_SPEED_KMH
                            for t in run_tags], bool)[run]
        never &= ~(there & allowed)
    hard = never.copy()
    if unsealed is not None:
        hard |= np.asarray(unsealed, bool)
    if blocked is not None:
        hard |= _dilate(np.asarray(blocked, bool), s, BLOCK_MARGIN_M)
    count = building_counts(xy, s, np.asarray(centroids, float).reshape(-1, 2))
    town = speed_ok & ~hard & (count >= TOWN_BUILDINGS)
    rule_m = round(float(town.sum() * step), 1)
    # The councils' own kerb lines, where there are any (phase 2's data): they say, and the rule fills in.
    one_way = np.array([_oneway(t) for t in run_tags], bool)[run]
    divided = np.array(divided_runs, bool)[run] if len(run_tags) else np.zeros(n, bool)
    faces, bare, council_sources, moved_l = _council(s, xy, heading, speed_ok & ~hard, council, one_way, divided,
                                                     half_l + half_r)
    for side, on in (gores or {}).items():
        faces[side] = np.where(on, np.nan, faces[side])  # the council's kerb there is the slip ramp's own
    said = np.isfinite(faces["L"]) | np.isfinite(faces["R"])
    unkerbed = bare["L"] & bare["R"]
    # Then a road authority's survey of which sides have one, where no council line says.
    walkable = town | said
    if surveyed is not None:
        speeds = [maxspeed_kmh(t) for t in run_tags]
        slow = np.array([v is None or v <= SURVEYED_SPEED_KMH for v in speeds], bool)[run] & ~hard
        for side in "LR":
            bare[side] = bare[side] | (~np.isfinite(faces[side]) & (np.asarray(surveyed[side]) == 0))
        unkerbed = bare["L"] & bare["R"]
        said = said | (slow & there)
    town = (town & ~unkerbed) | said
    street = None
    if not council_sources:  # where a council has kerb lines, one of a street it has none beside isn't guessed at
        city = np.array([_oneway(t) and _lanes(t) >= GAP_LANES for t in run_tags], bool)[run]
        street = speed_ok & (hard | city | (count >= GAP_BUILDINGS))
    kerbed = stretches(town, s, hard=hard, street=street)
    if not kerbed.any():
        return none_plan(half_l, half_r, {"kerbed_m": 0.0, "rule_m": rule_m})
    # How wide the council says the road is, where it doesn't say where its kerbs stand.
    lined = bool(council_sources)  # by its kerb lines, not its widths
    width_ease_m = COUNCIL_EASE_M if lined else WIDTH_EASE_M
    kept = np.array([_width_tagged(t) for t in run_tags], bool)[run] | divided
    least_m = np.array([_lanes(t) * WIDTH_LANE_M for t in run_tags], float)[run]
    measured, width_sources = measured_widths(s, xy, heading, kerbed & ~said & ~kept, widths, one_way, least_m)
    kerb_lines = dict(faces)  # the councils' kerb lines alone
    if width_sources:
        for side in "LR":
            faces[side] = np.where(np.isfinite(measured), measured / 2 + CHANNEL_M, faces[side])
        council_sources = council_sources | width_sources
    if callable(parcels):  # fetched only now, for the kerbed stretches alone (None if they can't be had)
        parcels = parcels(stretch_boxes(xy, kerbed))
    # The reserve's edge and the first building wall out from the centreline, each side, every PATH_SAMPLE_M.
    nrm = np.column_stack([-np.sin(heading), np.cos(heading)])
    every = max(int(round(PATH_SAMPLE_M / step)), 1)
    idx = np.flatnonzero(kerbed)[::every]
    if len(idx) and np.flatnonzero(kerbed)[-1] != idx[-1]:
        idx = np.append(idx, np.flatnonzero(kerbed)[-1])
    rays = {}
    for side, sign in (("L", 1.0), ("R", -1.0)):
        bound = wall = np.full(len(idx), np.nan)
        if parcels is not None and len(idx):
            bound = first_hits(xy[idx], sign * nrm[idx], list(parcels))
        if len(buildings) and len(idx):
            wall = first_hits(xy[idx], sign * nrm[idx], list(buildings))
        rays[side] = (bound, wall)
    cbd = cbd_dense(s, idx, rays, kerbed)
    # A side the council marks unkerbed (an Edge of Formation, no kerb) gets none.
    # Nor does a side with no room for one.
    no_kerb = {side: sum((np.asarray(v[side], bool) for v in (no_kerb, gores) if v is not None), np.zeros(n, bool))
               for side in "LR"}
    k = {side: ramp_in(kerbed & ~bare[side] & ~no_kerb[side], s, KERB_TAPER_M) for side in "LR"}
    ease = ramp_in(kerbed, s, WIDTH_EASE_M)
    # Kerb to kerb, per run, plain and CBD-dense, then per station.
    today = half_l + half_r
    kk = np.zeros(n)
    for r in np.unique(run[kerbed]):
        on = kerbed & (run == r)
        for dense in (False, True):
            sel = on & (cbd == dense)
            if sel.any():
                kk[sel] = [kerb_to_kerb(run_tags[r], float(t), dense, divided_runs[r]) for t in today[sel]]
    kk = np.where(kerbed, kk, today + 2 * CHANNEL_M)
    # Each half as drawn (to the lip): the same share of the new width as of the old, never narrower than it was.
    share_l = np.where(today > 0, half_l / np.maximum(today, 1e-9), 0.5)
    target_l = np.maximum(share_l * kk - CHANNEL_M, half_l)
    target_r = np.maximum((1 - share_l) * kk - CHANNEL_M, half_r)
    for side, target, half in (("L", target_l, half_l), ("R", target_r, half_r)):
        if gores is not None and np.any(gores[side]):
            # No wider than mapped where a slip ramp leaves: from a kerbed street's edge, its island had no room.
            on = _dilate(np.asarray(gores[side], bool), s, WIDTH_EASE_M / 2)
            target[on] = half[on]
    reach = bend_reach(heading, step)

    def drawn(faces: dict, ease_m: float) -> tuple[np.ndarray, np.ndarray]:
        """The road's halves as drawn, to the channels' lips, with the councils' kerb `faces`."""
        # Where the council has the kerb, the road reaches its channel's lip, each side its own (Q6: the kerb sets where
        # the road's edge is drawn; the centreline stays OSM's), never under COUNCIL_MIN_HALF_M. On a divided road with a
        # council's kerb on one side alone, the other is a carriageway's width from it.
        has_kerb = {side: np.isfinite(faces[side]) for side in "LR"}
        targets = {}
        for side, other, half, target in (("L", "R", half_l, target_l), ("R", "L", half_r, target_r)):
            target = np.where(divided & has_kerb[other], np.maximum(kk - faces[other] - CHANNEL_M, half), target)
            targets[side] = np.where(has_kerb[side], np.maximum(faces[side] - CHANNEL_M, COUNCIL_MIN_HALF_M), target)
        if lined:
            moved = _laned(targets["L"], targets["R"], has_kerb["L"] & divided, has_kerb["R"] & divided)
            targets = {side: _tapered(target, COUNCIL_TAPER * step) for side, target in zip("LR", moved)}
        out = []
        for side, half in (("L", half_l), ("R", half_r)):
            theirs, target = has_kerb[side], targets[side]
            # A change of width within a stretch (from one OSM way to the next) eased over WIDTH_EASE_M too, as the
            # road's own changes are (`section.eased`), so the kerb never steps; never narrower than the road was,
            # except that a council's kerb may stand inside the road as mapped.
            new = half + (np.maximum(sec.eased(s, target, ease_m), np.where(theirs, 0.0, half)) - half) * ease
            # Inside a tight bend the kerb stands no further out than leaves the bend's middle clear of it and a footpath,
            # and comes in to that gently, but never inside the road as mapped: a real corner's wide apron there can't be
            # drawn as the road's own width.
            least = np.minimum(half, new)
            out.append(np.maximum(flared(new, np.maximum(reach[side] - KC_WIDTH_M - PATH_DEFAULT_M, least), step), least))
        return out[0], out[1]

    new_l, new_r = drawn(faces, width_ease_m)

    # Footpaths.
    sides = [footpath_sides(t, rv) for t, rv in zip(run_tags, reversed_runs)]
    has = {"L": np.array([a for a, _ in sides], bool)[run], "R": np.array([b for _, b in sides], bool)[run]}
    if surveyed is not None:  # a kerb away from the town streets has a footpath only where OSM says so
        walkable = stretches(walkable, s, min_m=0.0) | np.array([footpath_tagged(t) for t in run_tags], bool)[run]
        has = {side: v & walkable for side, v in has.items()}
    tagged = {side: np.array([footpath_surface(t, side, rv) for t, rv in zip(run_tags, reversed_runs)],
                             dtype=object)[run] for side in "LR"}
    tagged_yes = {side: np.array([footpath_on(t, side, rv) for t, rv in zip(run_tags, reversed_runs)], bool)[run]
                  for side in "LR"}
    spoken = np.array([footpath_tagged(t) for t in run_tags], bool)[run]
    path, paved, concrete, path_by = {}, {}, {}, {}
    paving = {}  # side -> each sample's (width, concrete, whether the council has a footpath there, and at the kerb)
    if callable(footways):
        footways = footways(stretch_boxes(xy, kerbed))
    if footways is not None and footways.areas and len(idx):
        for side, sign, half in (("L", 1.0, new_l), ("R", -1.0, new_r)):
            # From the council's own kerb, where the road was moved to the middle of its kerbs (`_centred`).
            theirs = (half + CHANNEL_M + sign * moved_l)[idx]
            wide, made, starts = council_paths(xy[idx], sign * nrm[idx], theirs, footways)
            wide, there = _settled(wide, np.isfinite(wide))
            made, said_so = _settled(made, np.isfinite(made))
            starts, _ = _settled(starts, np.isfinite(starts))
            paving[side] = (wide, np.where(said_so, made, np.nan), there, there & (starts <= NATURE_STRIP_MIN_M))
    council_path_m, council_none_m = {"L": 0.0, "R": 0.0}, {"L": 0.0, "R": 0.0}
    sources = {"parcels": 0.0, "standard": 0.0}
    mapped = streets.alongside(footpaths(stretch_boxes(xy, kerbed)) if footpaths is not None else [], xy, heading, s,
                               {"L": new_l + CHANNEL_M + NATURE_STRIP_MAX_M, "R": new_r + CHANNEL_M + NATURE_STRIP_MAX_M})
    everywhere = whole() if whole is not None else None  # after the mapped ones, which may not be read
    if everywhere is not None:
        for side in "LR":
            told = np.array([footpath_tagged(t) and footpath_sides(t, rv)["LR".index(side)]
                             for t, rv in zip(run_tags, reversed_runs)], bool)[run]
            has[side] = has[side] & (~np.asarray(everywhere, bool) | told | cbd | np.isfinite(mapped[side][0]))
    strip, walk = {}, {}
    for side, half in (("L", new_l), ("R", new_r)):
        face = half + CHANNEL_M
        bound, wall = rays[side]
        verge = np.full(len(idx), np.nan)
        if parcels is not None and len(idx):
            # The reserve's edge, or a building standing over it, nearer; but not one that leaves less than
            # PATH_MIN_M of footpath where the edge leaves enough: that's an awning mapped as a building, or a
            # footprint off its place (Paddington's shopfronts in OSM, 4-5 m inside the DCDB's reserve).
            edge = np.where(np.isfinite(bound), bound, np.nan) - face[idx]
            walled = np.where(np.isfinite(bound), np.fmin(bound, wall), np.nan) - face[idx]
            verge = np.where(walled >= PATH_MIN_M, walled, edge)
        cap = np.where(cbd[idx], PATH_CBD_MAX_M, PATH_MAX_M)
        found = np.isfinite(verge) & (verge >= PATH_MIN_M) & (verge <= cap)
        settled, ok = _settled(verge, found)
        default = np.where(cbd[idx], PATH_CBD_M, PATH_DEFAULT_M)
        sample = np.where(ok, np.clip(settled, PATH_MIN_M, cap), default)
        there = np.zeros(len(idx), bool)
        if paving:
            wide, surface, there, at_kerb = paving[side]
            room = np.where(np.isfinite(wall) & (wall - face[idx] >= PATH_MIN_M), wall - face[idx], np.inf)
            wide = np.minimum(np.clip(wide, PATH_MIN_M, PATH_CBD_MAX_M), room)
            sample = np.where(there, np.where(ok, np.maximum(sample, wide), wide), sample)
            missing = ~there & paving["R" if side == "L" else "L"][2]
            for a, b in _runs(missing):
                if (b - a) * every * step < FOOTWAY_NONE_M:
                    missing[a:b] = False
            missing &= ~tagged_yes[side][idx]
            council_path_m[side] = round(float(there.sum()) * every * step, 1)
            council_none_m[side] = round(float(missing.sum()) * every * step, 1)
        sources["parcels"] += float((ok & ~there).sum()) * every * step
        sources["standard"] += float((~ok & ~there).sum()) * every * step
        width = np.full(n, PATH_DEFAULT_M)
        if len(idx):
            width = np.interp(s, s[idx], sample)
            width = uniform_filter1d(width, max(int(round(PATH_SMOOTH_M / step)), 1), mode="nearest")
        # A footpath mapped behind a nature strip is drawn there, on the ground (`core.streets.paths`): here its strip alone.
        near, made = mapped[side]
        behind = kerbed & ~cbd & (near - face > NATURE_STRIP_MIN_M)
        if paving:  # the council's survey of where the footpath is, over OSM's line along it
            nearest = np.clip(np.round(np.interp(np.arange(n), idx, np.arange(len(idx)))).astype(int), 0, len(idx) - 1)
            behind &= ~at_kerb[nearest]
        shops, walk[side] = np.zeros(n, bool), np.zeros(n)
        most = np.where(behind, np.maximum(near - face, PATH_MIN_M), PATH_CBD_MAX_M)
        if len(idx):
            walls = np.interp(s, s[idx], np.nan_to_num(wall, nan=RAY_REACH_M))
        if behind.any():
            close = (walls - near < USUAL_PATH_M + SHOP_M).astype(float)
            shops = behind & (uniform_filter1d(close, max(int(round(SHOP_RUN_M / step)), 1), mode="nearest") > 0.5)
            width = np.where(shops, np.maximum(np.minimum(near + USUAL_PATH_M, walls) - face, PATH_MIN_M), width)
            most = np.where(shops, PATH_CBD_MAX_M, most)
        strip[side] = behind & ~shops
        if strips and len(idx):
            edge = np.interp(s, s[idx], np.nan_to_num(bound, nan=RAY_REACH_M))
            room = np.minimum(np.minimum(edge, walls - SHOP_M), reach[side]) - face - USUAL_PATH_M
            usual = float(np.median((near - face)[strip[side]])) if strip[side].any() else USUAL_STRIP_M
            up = usual_strip(s, kerbed & ~cbd & has[side] & ~np.isfinite(near), room, usual)
            width, most = (np.where(up > 0, up, w) for w in (width, most))
            walk[side] = np.where(up > 0, USUAL_PATH_M, 0.0)
            strip[side] |= up > 0
        width = np.minimum(width, np.maximum(reach[side] - KC_WIDTH_M - half, PATH_MIN_M))
        if strip[side].any():
            m = max(int(round(PATH_SMOOTH_M / step)), 1)
            width = np.minimum(width, uniform_filter1d(minimum_filter1d(most, m, mode="nearest"), m, mode="nearest"))
        width = np.where(kerbed, width, 0.0)
        # Along a nature strip none is paved here, and in front of shops all of it is.
        pv = _paved(np.where(strip[side], 0.0, width), cbd | shops, step)
        pv = np.where(has[side], pv, 0.0)
        mat = np.array([t if t is not None else None for t in tagged[side]], dtype=object)
        unsaid = np.where(np.isfinite(near), made, concrete_paths | cbd)
        conc = np.where(mat == None, unsaid, mat == True).astype(bool)  # noqa: E711 - an object array's None
        if paving:
            # The council's paving at the kerb, except where both have the footpath behind a nature strip.
            pave = np.where(there, wide, np.where(missing, 0.0, pv[idx]))
            pave = uniform_filter1d(np.interp(s, s[idx], pave), max(int(round(PATH_SMOOTH_M / step)), 1), mode="nearest")
            pv = np.where(strip[side] | (pave < 0.05), 0.0, np.minimum(pave, width))
            ours, laid = (there | missing)[nearest] & ~strip[side], surface[nearest]
            conc = np.where(np.isfinite(laid), laid >= 0.5, conc)
            has[side] = (pv > 0) | strip[side]
            tags_say = (spoken & ~ours) | (((mat != None) | np.isfinite(near)) & ~np.isfinite(laid))  # noqa: E711
            path_by[side] = np.where(kerbed & ~strip[side], ours * PATH_COUNCIL + tags_say * PATH_TAGS, 0).astype(np.uint8)
        path[side], paved[side], concrete[side] = width, np.where(kerbed, pv, 0.0), conc & kerbed

    # No kerb where it would fold over itself: one leg's footpath lay over the other's channel (Queen Street in Auckland).
    folds = folded(s, xy, heading, {side: half + KC_WIDTH_M + path[side] for side, half in (("L", new_l), ("R", new_r))})
    k = {side: np.minimum(k[side], ramp_in(~folds[side], s, KERB_TAPER_M)) if (folds[side] & kerbed).any() else k[side] for side in "LR"}

    kerbed_m = float(kerbed.sum() * step)
    summary = {
        "kerbed_m": round(kerbed_m, 1),
        "rule_m": round(float(town.sum() * step), 1),
        "cbd_m": round(float(cbd.sum() * step), 1),
        "stretches": [[round(float(s[a] - s[0]), 1), round(float(s[b - 1] - s[0]), 1)] for a, b in _runs(kerbed)],
        "kerb_to_kerb_m": _stats((new_l + new_r + 2 * CHANNEL_M)[kerbed]),  # as drawn, face to face
        "before_m": _stats(today[kerbed]),
        "wider_m": _stats(((new_l + new_r + 2 * CHANNEL_M) - today)[kerbed]),
        "footpath_m": {side: _stats(path[side][kerbed]) for side in "LR"},
        "footpath_source_m": {k_: round(v, 1) for k_, v in sources.items()},
        "no_footpath_m": {side: round(float((kerbed & ~has[side]).sum() * step), 1) for side in "LR"},
        "nature_strip_m": {side: round(float(strip[side].sum() * step), 1) for side in "LR"},
        "made_up_strip_m": {side: round(float((walk[side] > 0).sum() * step), 1) for side in "LR"},
        "concrete_m": {side: round(float((concrete[side] & (paved[side] > 0)).sum() * step), 1) for side in "LR"},
    }
    if paving:
        summary["council_footpath_m"], summary["council_no_footpath_m"] = council_path_m, council_none_m
    on_divided = kerbed & divided
    if on_divided.any():  # kerbed on one carriageway of a divided road (DIVIDED_KERB_TO_KERB_M)
        summary["divided_m"] = round(float(on_divided.sum() * step), 1)
    if surveyed is not None:
        summary["surveyed_m"] = {name: {side: round(float((np.asarray(surveyed[side]) == v).sum() * step), 1)
                                        for side in "LR"} for name, v in (("kerb", 1), ("none", 0))}
    if council_sources:
        summary["council"] = sorted(council_sources)
        summary["council_m"] = {side: round(float((kerbed & np.isfinite(faces[side])).sum() * step), 1)
                                for side in "LR"}
        if width_sources:
            summary["measured_width_m"] = round(float((kerbed & np.isfinite(measured)).sum() * step), 1)
        summary["council_bare_m"] = {side: round(float((kerbed & bare[side]).sum() * step), 1) for side in "LR"}
    return Plan(k, path, paved, concrete, {"L": new_l, "R": new_r}, cbd, summary, council_sources,
                {side: np.isfinite(faces[side]) for side in "LR"} if council_sources else {},
                {side: np.asarray(surveyed[side]) == 1 for side in "LR"} if surveyed is not None else {},
                sum(drawn(kerb_lines, width_ease_m)) if width_sources else None,
                {side: strip[side] & (walk[side] <= 0) for side in "LR"},
                walk if any(w.any() for w in walk.values()) else {}, path_by)


def _council(s, xy, heading, candidates: np.ndarray, council, one_way: np.ndarray, divided: np.ndarray,
             today: np.ndarray) -> tuple[dict, dict, set, np.ndarray]:
    """The councils' kerb faces (distance from the centreline, NaN where none) and unkerbed edges per side and station,
    settled over PATH_WINDOW samples as the footpaths are, along `candidates` (the stations a kerb may stand on); and
    the councils they came from; and how far to the left of a kerb's place here the council's own line is (`_centred`).
    Nothing (all NaN, none bare) without council lines. A `divided` road's other carriageway
    has its own (`_own_carriageway`; `today`: the road's width, lip to lip), the road is centred between those left
    (`_centred`) and short breaks are bridged (`_bridged`). Where a source tells its islands' kerbs apart, they count on a
    one-way road alone (`one_way`: the median beside a divided road's carriageway): in the middle of a two-way road an
    island isn't its edge."""
    n = len(s)
    faces = {side: np.full(n, np.nan) for side in "LR"}
    bare = {side: np.zeros(n, bool) for side in "LR"}
    moved = np.zeros(n)
    if council is None or not candidates.any():
        return faces, bare, set(), moved
    got = council(stretch_boxes(xy, candidates))
    if got is None or not got.lines:
        return faces, bare, set(), moved
    step = float(s[1] - s[0]) if n > 1 else 1.0
    every = max(int(round(PATH_SAMPLE_M / step)), 1)
    idx = np.flatnonzero(candidates)[::every]
    sides = council_sides(xy, heading, idx, got.kind("kerb"), got.kind("edge"), got.kind("outer"),
                          got.kind("island"), one_way[idx])
    own = _own_carriageway({side: face for side, (face, _) in sides.items()}, divided[idx], today[idx])
    sides = _centred({side: (own[side], edge) for side, (_, edge) in sides.items()}, idx * step)
    off = np.where(np.isfinite(own["L"]), own["L"] - sides["L"][0], sides["R"][0] - own["R"])
    if np.isfinite(off).any():
        at = np.flatnonzero(np.isfinite(off))
        moved = np.where(candidates, np.interp(np.arange(n), idx[at], off[at]), 0.0)
    for side, (face, edge) in sides.items():
        settled, ok = _settled(face, np.isfinite(face))
        sample = _bridged(np.where(ok, settled, np.nan), edge, idx * step)
        bare_share = uniform_filter1d(edge.astype(float), PATH_WINDOW, mode="nearest")
        near = np.clip(np.round(np.interp(np.arange(n), idx, np.arange(len(idx)))).astype(int), 0, len(idx) - 1)
        within = np.abs(idx[near] - np.arange(n)) <= every  # held only between samples, not past a candidate's end
        faces[side] = np.where(candidates & within, sample[near], np.nan)
        bare[side] = candidates & within & (bare_share[near] >= 0.5) & ~np.isfinite(faces[side])
    return faces, bare, set(got.sources), moved


def _own_carriageway(faces: dict, divided: np.ndarray, today: np.ndarray) -> dict:
    """`council_sides`' faces without those of a divided road's other carriageway. Where a council has no kerb round the
    median (Launceston's), the first one out on that side is across it, and the road was drawn over both. So where a
    carriageway comes out more than COUNCIL_SPARE_M wider than its lanes (`today`, lip to lip) or than
    DIVIDED_KERB_TO_KERB_M, the further kerb isn't its own; one found alone counts as if the other were the nearest it
    could be."""
    most = np.maximum(DIVIDED_KERB_TO_KERB_M, today + 2 * CHANNEL_M) + COUNCIL_SPARE_M
    left, right = (np.nan_to_num(faces[side], nan=COUNCIL_NEAR_M) for side in "LR")
    over = divided & (left + right > most)
    return {"L": np.where(over & (left >= right), np.nan, faces["L"]),
            "R": np.where(over & (right > left), np.nan, faces["R"])}


def _laned(left: np.ndarray, right: np.ndarray, has_l: np.ndarray, has_r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The halves moved over, both alike, where a council's kerb (`has_l`, `has_r`: on a divided road's carriageway, whose
    lanes are all its own) would leave a lane under COUNCIL_LANE_M: the map's line is good to about a metre (`_centred`).
    Elsewhere a kerb that may be an island's stays where it is. By no more than it takes, than reaches the middle, or than
    COUNCIL_CENTRE_M."""
    room = np.minimum(np.abs(right - left) / 2, COUNCIL_CENTRE_M)
    out_l = np.where(has_l & (left < right), np.clip(COUNCIL_LANE_M - left, 0.0, room), 0.0)
    out_r = np.where(has_r & (right < left), np.clip(COUNCIL_LANE_M - right, 0.0, room), 0.0)
    return left + out_l - out_r, right + out_r - out_l


def _tapered(half: np.ndarray, rate: float) -> np.ndarray:
    """`half` brought in where it would change by more than `rate` from one station to the next: a road opens out and
    closes in along its length, not at once where another kerb is the first one found."""
    rise = np.arange(len(half)) * rate
    ahead = np.minimum.accumulate(half - rise) + rise
    behind = (np.minimum.accumulate((half + rise)[::-1]) - rise[::-1])[::-1]
    return np.minimum(ahead, behind)


def _width_tagged(tags: dict) -> bool:
    w = sec._parse_metres(tags.get("width"))
    return w is not None and 0 < w <= sec.MAX_WIDTH


def measured_widths(s, xy, heading, candidates: np.ndarray, widths, one_way: np.ndarray, least_m: np.ndarray
                    ) -> tuple[np.ndarray, set]:
    """How wide a council says the road's seal is at each of the stations `candidates`, NaN where it doesn't, and the
    sources used. The council's line of the road is the nearest within WIDTH_REACH_M that runs the road's way
    (WIDTH_PARALLEL_DEG) and has the centreline on its own width (WIDTH_OFF_M; near its middle on a `one_way` road,
    WIDTH_ONE_WAY_SHARE), if it's at least `least_m` wide there (what OSM's `lanes` need). Settled over PATH_WINDOW
    samples, as the footpaths are, and held WIDTH_HOLD_M past where it's found."""
    n = len(s)
    out = np.full(n, np.nan)
    got = widths(stretch_boxes(xy, candidates)) if widths is not None and candidates.any() else None
    if not got:
        return out, set()
    step = float(s[1] - s[0]) if n > 1 else 1.0
    idx = np.flatnonzero(candidates)[::max(int(round(PATH_SAMPLE_M / step)), 1)]
    lines = np.array([w.line for w in got], dtype=object)
    at = shapely.points(xy[idx])
    i, j = shapely.STRtree(lines).query(at, predicate="dwithin", distance=WIDTH_REACH_M)
    along = shapely.line_locate_point(lines[j], at[i])
    d = (shapely.get_coordinates(shapely.line_interpolate_point(lines[j], along + 1.0))
         - shapely.get_coordinates(shapely.line_interpolate_point(lines[j], np.maximum(along - 1.0, 0.0))))
    h = heading[idx[i]]
    share = np.abs(d[:, 0] * np.cos(h) + d[:, 1] * np.sin(h)) / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)
    off, wide = shapely.distance(at[i], lines[j]), np.array([w.width_m for w in got])[j]
    reach = np.where(one_way[idx[i]], wide * WIDTH_ONE_WAY_SHARE, wide / 2 + WIDTH_OFF_M)
    own = np.flatnonzero((share >= np.cos(np.radians(WIDTH_PARALLEL_DEG))) & (off <= reach))
    own = own[np.lexsort((off[own], i[own]))]
    own = own[np.r_[True, np.diff(i[own]) > 0]] if len(own) else own  # each sample's nearest
    own = own[wide[own] >= least_m[idx[i[own]]]]
    sample = np.full(len(idx), np.nan)
    sample[i[own]] = wide[own]
    settled, found = _settled(sample, np.isfinite(sample))
    if not found.any():
        return out, set()
    known = idx[found]
    before = np.clip(np.searchsorted(known, np.arange(n), side="right") - 1, 0, len(known) - 1)
    after = np.minimum(before + 1, len(known) - 1)
    near = np.where(np.abs(known[after] - np.arange(n)) < np.abs(known[before] - np.arange(n)), after, before)
    held = candidates & (np.abs(known[near] - np.arange(n)) * step <= WIDTH_HOLD_M)
    out[held] = settled[found][near[held]]
    return out, {got[k].source for k in np.unique(j[own])}


def _centred(sides: dict, at: np.ndarray) -> dict:
    """`council_sides`' faces with the road in the middle of them, as far as COUNCIL_CENTRE_M, where both sides are found:
    the width is the council's. The map's line is good to about a metre and wanders, and on a 7 m street a metre leaves
    one lane 2 m wide and the other 4 m; what's left over (a parking lane, a widening, an island on one side) is the
    road's own. Where one side alone is found (at a junction, say), or two too unlike to be one road's, it moves as at
    the nearest place along the road (`at`, metres) where both are, within COUNCIL_CENTRE_HOLD_M."""
    left, right = sides["L"][0], sides["R"][0]
    off = (left - right) / 2
    both = np.flatnonzero(np.abs(np.where(np.isfinite(off), off, np.inf)) <= COUNCIL_PAIR_M)
    if not len(both):
        return sides
    known = np.clip(off[both], -COUNCIL_CENTRE_M, COUNCIL_CENTRE_M)
    gap = np.abs(at[:, None] - at[both])
    nearest = gap.argmin(axis=1)
    move = np.where(gap[np.arange(len(at)), nearest] <= COUNCIL_CENTRE_HOLD_M, known[nearest], 0.0)
    return {"L": (left - move, sides["L"][1]), "R": (right + move, sides["R"][1])}


def _bridged(face: np.ndarray, edge: np.ndarray, at: np.ndarray) -> np.ndarray:
    """One side's faces with its breaks of up to COUNCIL_BRIDGE_M (`at`: metres along the road) filled straight across from
    kerb to kerb: the road doesn't change its width for the mouth of a side street. Not where the council marks an edge
    without a kerb in between (`edge`)."""
    found = np.flatnonzero(np.isfinite(face))
    out = face.copy()
    for a, b in zip(found[:-1], found[1:]):
        if b - a > 1 and at[b] - at[a] <= COUNCIL_BRIDGE_M and not edge[a + 1:b].any():
            out[a + 1:b] = np.interp(at[a + 1:b], [at[a], at[b]], [face[a], face[b]])
    return out


def council_sides(xy: np.ndarray, heading: np.ndarray, idx: np.ndarray, kerb_lines: list,
                  edge_lines: list, outer_lines: list = (), island_lines: list = (), one_way=None) -> dict:
    """Per side ("L", "R"), at stations `idx`: the distance from the centreline to a council's kerb face (the first
    Top of Kerb line out, from COUNCIL_NEAR_M to COUNCIL_REACH_M, running within COUNCIL_PARALLEL_DEG of the road: a
    kerb across it is a crossing's or an island's end, not its edge), NaN where none; and whether the council marks
    that edge unkerbed instead (an Edge of Formation line found, nearer than any kerb). `outer_lines`: kerbs known to be a
    road's own outer ones, looked for from COUNCIL_OUTER_NEAR_M; `island_lines`: those known to be islands', counted
    only at the stations of `idx` that are `one_way`, from as near."""
    xy, heading = np.asarray(xy, float), np.asarray(heading, float)
    idx = np.asarray(idx, int)
    nrm = np.column_stack([-np.sin(heading), np.cos(heading)])
    out = {}
    for side, sign in (("L", 1.0), ("R", -1.0)):
        at = (xy[idx], sign * nrm[idx], heading[idx])
        face = np.fmin(_parallel_hits(*at, kerb_lines), _parallel_hits(*at, outer_lines, COUNCIL_OUTER_NEAR_M))
        if one_way is not None and np.any(one_way):
            face = np.fmin(face, np.where(one_way, _parallel_hits(*at, island_lines, COUNCIL_OUTER_NEAR_M),
                                          np.nan))
        edge = _parallel_hits(*at, edge_lines)
        out[side] = (face, np.isfinite(edge) & ~(face < edge))
    return out


def _parallel_hits(origin: np.ndarray, direction: np.ndarray, heading: np.ndarray, lines: list,
                   near_m: float | None = None) -> np.ndarray:
    """`first_hits` on lines, counting only a line running within COUNCIL_PARALLEL_DEG of the road where it's hit, from
    `near_m` out (COUNCIL_NEAR_M)."""
    out = np.full(len(origin), np.nan)
    if not len(origin) or not len(lines):
        return out
    near_m = COUNCIL_NEAR_M if near_m is None else near_m
    lines = np.asarray(lines, dtype=object)
    rays = shapely.linestrings(np.stack([origin + direction * near_m, origin + direction * COUNCIL_REACH_M],
                                        axis=1))
    ri, gi = shapely.STRtree(lines).query(rays, predicate="intersects")
    if not len(ri):
        return out
    pts, which = shapely.get_coordinates(shapely.intersection(rays[ri], lines[gi]), return_index=True)
    if not len(pts):
        return out
    ray, line = ri[which], lines[gi[which]]
    at = shapely.line_locate_point(line, shapely.points(pts))
    a = shapely.get_coordinates(shapely.line_interpolate_point(line, np.maximum(at - 0.5, 0.0)))
    b = shapely.get_coordinates(shapely.line_interpolate_point(line, at + 0.5))
    d = b - a
    along = np.abs(d[:, 0] * np.cos(heading[ray]) + d[:, 1] * np.sin(heading[ray])) / np.maximum(np.hypot(*d.T), 1e-9)
    keep = along >= np.cos(np.radians(COUNCIL_PARALLEL_DEG))
    dist = np.hypot(*(pts[:, :2] - origin[ray]).T)
    np.fmin.at(out, ray[keep], dist[keep])
    return out


def stretch_boxes(xy: np.ndarray, mask: np.ndarray, chunk_m: float = 600.0,
                  margin_m: float = RAY_REACH_M + 10.0) -> list[tuple[float, float, float, float]]:
    """Boxes (min x, min y, max x, max y) covering the stations of `mask` (about a metre apart) and `margin_m` round
    them, a box per `chunk_m` of each stretch: what's fetched for the footpaths, not the whole route's box."""
    xy = np.asarray(xy, float)
    out = []
    every = max(int(chunk_m), 1)
    for a, b in _runs(mask):
        for c0 in range(a, b, every):
            p = xy[c0:min(c0 + every + 1, b)]
            lo, hi = p.min(axis=0) - margin_m, p.max(axis=0) + margin_m
            out.append((float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])))
    return out


def cbd_dense(s: np.ndarray, idx: np.ndarray, rays: dict, kerbed: np.ndarray) -> np.ndarray:
    """CBD-dense stations: where on either side, at least CBD_SHARE of the samples within CBD_WINDOW have a building's
    wall within CBD_SETBACK_M of the reserve's edge (or over it), for CBD_MIN_M or more. The research measured half the
    CBD's frontages within 0.5 m of the boundary, and a median setback of 5.5-5.8 m in the suburbs (its section 1c).
    It proposed a count of buildings instead (30 within 80 m), but theLIST's footprints have it backwards: the CBD's
    large buildings make 5-23 within 80 m of its streets, and a suburb's houses and sheds 24-39."""
    s = np.asarray(s, float)
    n = len(s)
    out = np.zeros(n, bool)
    if not len(idx):
        return out
    near = np.zeros(len(idx), bool)
    for bound, wall in rays.values():
        setback = wall - bound
        on = np.isfinite(setback) & (setback <= CBD_SETBACK_M)
        share = uniform_filter1d(on.astype(float), CBD_WINDOW, mode="nearest")
        near |= share >= CBD_SHARE
    hit = np.zeros(n, bool)
    hit[idx[near]] = True
    step = float(s[1] - s[0]) if n > 1 else 1.0
    gap = max(int(round(PATH_SAMPLE_M / step)), 1)
    hit = binary_dilation(hit, structure=np.ones(2 * gap + 1, bool)) & kerbed
    return stretches(hit, s, CBD_MIN_M, CBD_MIN_M) & kerbed


def summary_line(summary: dict) -> str:
    """The kerb plan's summary (kerbs.json) as one line for the build's log, e.g. "kerbs: kerbed 2287 m, kerb to kerb
    median 15.8 m (p10 12.1, p90 18.9), council hobart (ok), bare L 104 m / R 0 m, footpath sides from parcels 2724 m,
    standard widths 1056 m (parcels ok)". A track with none says why: "kerbs: kerbed 0 m (off: job)", or "(no town
    stretch)" where the rule found none."""
    kerbed = float(summary.get("kerbed_m") or 0.0)
    if kerbed <= 0:
        return f"kerbs: kerbed 0 m ({'off: ' + str(summary['off']) if summary.get('off') else 'no town stretch'})"
    parts = [f"kerbs: kerbed {kerbed:.0f} m"]
    kk = summary.get("kerb_to_kerb_m") or {}
    if kk:
        parts.append(f"kerb to kerb median {kk['median']:.1f} m (p10 {kk['p10']:.1f}, p90 {kk['p90']:.1f})")
    if summary.get("divided_m"):
        parts.append(f"divided carriageways {summary['divided_m']:.0f} m")
    parts.append(f"council {', '.join(summary.get('council') or ['none'])} ({summary.get('council_lines', 'none')})")
    if summary.get("measured_width_m"):
        parts.append(f"as wide as the council measured {summary['measured_width_m']:.0f} m")
    bare = summary.get("council_bare_m")
    if bare:
        parts.append(f"bare L {bare.get('L', 0.0):.0f} m / R {bare.get('R', 0.0):.0f} m")
    src = summary.get("footpath_source_m") or {}
    parts.append(f"footpath sides from parcels {src.get('parcels', 0.0):.0f} m, standard widths "
                 f"{src.get('standard', 0.0):.0f} m (parcels {summary.get('parcels', 'none')})")
    if summary.get("council_footpath_m"):
        parts.append(f"footpath sides from the council {sum(summary['council_footpath_m'].values()):.0f} m, none on "
                     f"{sum(summary['council_no_footpath_m'].values()):.0f} m")
    return ", ".join(parts)


def _stats(a: np.ndarray) -> dict:
    a = np.asarray(a, float)
    if not len(a):
        return {}
    return {"median": round(float(np.median(a)), 2), "p10": round(float(np.percentile(a, 10)), 2),
            "p90": round(float(np.percentile(a, 90)), 2)}


# -- section.npz -------------------------------------------------------------------------------------------------------

KEYS = ("kerb_left", "kerb_right", "path_left", "path_right", "paved_left", "paved_right", "concrete_left",
        "concrete_right", "walk_left", "walk_right")


# The summary's lengths of road (its other values are widths).
SUMMARY_LENGTHS = ("rule_m", "footpath_source_m", "no_footpath_m", "nature_strip_m", "made_up_strip_m",
                   "concrete_m", "divided_m", "council_m", "council_bare_m", "measured_width_m",
                   "council_footpath_m", "council_no_footpath_m")


def unwrapped(p: Plan, wrap) -> Plan:
    """A plan made on a circuit's line wrapped past both ends (`circuit.Wrap`), cut back to the circuit. The summary's
    kerbed lengths are the circuit's own; the other lengths are shared out by them."""
    def back(sides: dict) -> dict:
        return {side: wrap.back(np.asarray(v)) for side, v in sides.items()}

    out = Plan(back(p.kerb), back(p.path), back(p.paved), back(p.concrete), back(p.half), wrap.back(np.asarray(p.cbd)),
               dict(p.summary), p.council, back(p.council_kerb), back(p.survey_kerb),
               None if p.unsurveyed_width is None else wrap.back(p.unsurveyed_width), back(p.strip), back(p.walk),
               back(p.path_by))
    on = (out.kerb["L"][:-1] > 0) | (out.kerb["R"][:-1] > 0)  # the last station is the first again
    kerbed_m = round(float(on.sum() * wrap.step), 1)
    share = kerbed_m / max(float(p.summary.get("kerbed_m", 0.0)), 1e-9)
    for key in SUMMARY_LENGTHS:
        if key in out.summary:
            v = out.summary[key]
            out.summary[key] = ({k: round(x * share, 1) for k, x in v.items()} if isinstance(v, dict)
                                else round(v * share, 1))
    out.summary["kerbed_m"] = kerbed_m
    if "cbd_m" in out.summary:
        out.summary["cbd_m"] = round(float(out.cbd[:-1].sum() * wrap.step), 1)
        out.summary["stretches"] = [[round(a * wrap.step, 1), round((b - 1) * wrap.step, 1)] for a, b in _runs(on)]
    return out


def arrays(p: Plan) -> dict[str, np.ndarray]:
    """The plan's arrays as section.npz keeps them."""
    return {"kerb_left": p.kerb["L"], "kerb_right": p.kerb["R"], "path_left": p.path["L"], "path_right": p.path["R"],
            "paved_left": p.paved["L"], "paved_right": p.paved["R"], "concrete_left": p.concrete["L"],
            "concrete_right": p.concrete["R"], **({"walk_left": p.walk["L"], "walk_right": p.walk["R"]} if p.walk else {})}


@dataclass
class Kerbs:
    """Kerbs as the later stages read them from section.npz: per side ("L", "R"), each station's weight (0..1), the
    footpath's width from the kerb face, its paved part and whether that's concrete."""
    k: dict
    path: dict
    paved: dict
    concrete: dict
    placed: set = field(default_factory=set)  # (side, station) of each post put on a footpath (`signals._Road.place`)

    @classmethod
    def from_section(cls, section) -> "Kerbs | None":
        """None for a section without kerbs (built before them, with `kerbs: none`, or with no town stretch)."""
        if "kerb_left" not in section:
            return None
        k = {"L": np.asarray(section["kerb_left"], float), "R": np.asarray(section["kerb_right"], float)}
        if not (k["L"].any() or k["R"].any()):
            return None
        return cls(k, {"L": np.asarray(section["path_left"], float), "R": np.asarray(section["path_right"], float)},
                   {"L": np.asarray(section["paved_left"], float), "R": np.asarray(section["paved_right"], float)},
                   {"L": np.asarray(section["concrete_left"], bool), "R": np.asarray(section["concrete_right"], bool)})

    def kerbed(self, side: str, at: float = 0.5) -> np.ndarray:
        return self.k[side] > at

    def face(self, side: str) -> np.ndarray:
        """Metres from the road's edge as drawn (the lip) to the kerb face, per station: CHANNEL_M where kerbed."""
        return CHANNEL_M * self.k[side]

    def without(self, blocked: dict | None, s: np.ndarray) -> "Kerbs":
        """These kerbs with none on `blocked` stations (per side), tapering off over KERB_TAPER_M either side."""
        if blocked is None:
            return self
        s = np.asarray(s, float)
        k = {}
        for side in "LR":
            b = np.asarray(blocked[side], bool)
            if not b.any():
                k[side] = self.k[side]
                continue
            free = ~_dilate(b, s, KERB_TAPER_M / 2)
            k[side] = np.minimum(self.k[side], ramp_in(free, s, KERB_TAPER_M) if free.any() else 0.0)
            k[side] = np.where(free, k[side], 0.0)
        return Kerbs(k, self.path, self.paved, self.concrete, self.placed)

    def ribbon(self) -> dict:
        """`mesh.build_ribbon`'s `path_l`/`path_r`: where kerbed, the ribbon's outer verge column stands at the
        footpath's back edge (from the lip: the channel and the footpath) and that much above the lip; NaN elsewhere.
        Between a kerb's ends and full height it's blended with the plain verge's 2 m at its fall. The kerb's weight
        goes with them, for how far the skirt behind is eased to the back edge (`mesh._ease_to_path`)."""
        from mapcreator.core import mesh

        out = {}
        for side in "LR":
            k = self.k[side]
            full_w = CHANNEL_M + self.path[side]
            full_h = RAMP_RISE_M + PATH_FALL * np.maximum(self.path[side] - (KC_WIDTH_M - CHANNEL_M), 0.0)
            width = k * full_w + (1 - k) * mesh.VERGE_M
            rise = k * full_h - (1 - k) * mesh.VERGE_M * mesh.VERGE_FALL
            use = k > 0
            out[f"path_{side.lower()}"] = (np.where(use, width, np.nan), np.where(use, rise, np.nan),
                                           np.where(use, k, 0.0))
        return out

    def rail_offsets(self) -> dict:
        """`roadside.guard_rails(behind=)`: where kerbed, a rail stands RAIL_BEHIND_M behind the footpath, on its back
        edge's height, as (metres beyond the road's edge, height above it) per side; blended with a verge's rail
        (`roadside.RAIL_OFFSET_M` out, on the verge's fall) where a kerb tapers; NaN elsewhere."""
        from mapcreator.core import mesh, roadside

        out = {}
        for side in "LR":
            k = self.k[side]
            back = CHANNEL_M + self.path[side]
            full_h = RAMP_RISE_M + PATH_FALL * np.maximum(self.path[side] - (KC_WIDTH_M - CHANNEL_M), 0.0)
            off = k * (back + RAIL_BEHIND_M) + (1 - k) * roadside.RAIL_OFFSET_M
            h = k * full_h - (1 - k) * roadside.RAIL_OFFSET_M * mesh.VERGE_FALL
            out[side] = (np.where(k > 0, off, np.nan), np.where(k > 0, h, np.nan))
        return out

    def quads(self, side: str) -> np.ndarray:
        """The ribbon's quads (between rows i and i + 1) a kerb runs along on `side`."""
        k = self.k[side]
        return (k[:-1] > 0) | (k[1:] > 0)

    def offset(self, side: str, i: int, behind: float) -> float | None:
        """Where a post `behind` the kerb face stands at station i, in metres beyond the lip; None where not kerbed."""
        if self.k[side][i] <= 0.5:
            return None
        return CHANNEL_M + behind

    def rise(self, side: str, i: int, beyond_lip: float) -> float:
        """The footpath's height above the lip, `beyond_lip` metres out, at station i (kerbed)."""
        return RAMP_RISE_M + PATH_FALL * max(beyond_lip - KC_WIDTH_M, 0.0)

    def intervals(self, s: np.ndarray, reverse: bool) -> list[tuple[float, float]]:
        """The kerbed stretches (either side) as (from, to) metres from a layout's start."""
        s = np.asarray(s, float)
        on = (self.k["L"] > 0) | (self.k["R"] > 0)
        out = []
        for a, b in _runs(on):
            lo, hi = float(s[a] - s[0]), float(s[b - 1] - s[0])
            total = float(s[-1] - s[0])
            out.append((total - hi, total - lo) if reverse else (lo, hi))
        return sorted(out)


# -- driveways ---------------------------------------------------------------------------------------------------------

def crossovers(s: np.ndarray, mouths: list, kerbs: Kerbs, clear: dict | None = None) -> tuple[dict, list[dict]]:
    """Each station's crossover weight per side (1 across a KC vehicular crossing, falling to 0 over its wings), for
    the driveways' mouths (`core.junctions.Mouth`s found with no margin) on kerbed stations, and a record of each.
    `clear`, per side: stations no crossover reaches (CROSSOVER_CLEAR_M either side of a side road's mouth)."""
    s = np.asarray(s, float)
    n = len(s)
    x = {"L": np.zeros(n), "R": np.zeros(n)}
    spans: dict = {"L": [], "R": []}
    records = []
    for m in mouths:
        side = m.side
        centre = (m.s0 + m.s1) / 2
        i = int(np.clip(np.searchsorted(s, centre), 0, n - 1))
        if kerbs.k[side][i] < 0.99:
            continue
        width = max(CROSSOVER_M, float(m.s1 - m.s0))
        lo, hi = centre - width / 2, centre + width / 2
        span = (s >= lo - WING_M) & (s <= hi + WING_M)
        if clear is not None and (np.asarray(clear[side], bool) & span).any():
            continue
        if (kerbs.k[side][span] < 0.99).any():
            continue
        spans[side].append((lo, hi))
        records.append({"side": side, "station_m": round(centre, 1), "width_m": round(width, 2),
                        "kind": m.junction.get("kind"), "way_id": m.junction.get("way_id")})
    for side in "LR":
        ordered = sorted(spans[side])
        if not ordered:
            continue
        merged = [list(ordered[0])]
        for lo, hi in ordered[1:]:  # wings dropped where too little kerb is left between two
            if lo - merged[-1][1] < 2 * WING_M + CROSSOVER_JOIN_M:
                merged[-1][1] = max(merged[-1][1], hi)
            else:
                merged.append([lo, hi])
        # 1 on each crossing, falling linearly to 0 over WING_M either side, on full-height kerb only.
        w = np.zeros(n)
        for lo, hi in merged:
            d = np.maximum(np.maximum(lo - s, s - hi), 0.0)
            w = np.maximum(w, np.clip(1.0 - d / WING_M, 0.0, 1.0))
        x[side] = w * (kerbs.k[side] >= 0.99)
    return x, records


# -- pram ramps --------------------------------------------------------------------------------------------------------

def pram_weights(d: np.ndarray, centres) -> np.ndarray:
    """The pram-ramp weight row by row along a kerb (`d`: each row's distance along it, increasing): for each ramp,
    centred on row `c` of `centres`, 1 from row c - 1 to row c + 1 (PRAM_W_M, drawn to whole rows: the rows are about
    a metre apart, so the ramp's level foot is 1.5 to 2 m wide), falling linearly to 0 over PRAM_WING_M either side."""
    d = np.asarray(d, float)
    n = len(d)
    p = np.zeros(n)
    for c in centres:
        c = int(c)
        lo, hi = d[max(c - 1, 0)], d[min(c + 1, n - 1)]
        if hi - lo < PRAM_W_M - 1e-6:  # rows closer than a metre: the foot reaches PRAM_W_M all the same
            mid = d[c]
            lo, hi = min(lo, mid - PRAM_W_M / 2), max(hi, mid + PRAM_W_M / 2)
        gap = np.maximum(np.maximum(lo - d, d - hi), 0.0)
        p = np.maximum(p, np.clip(1.0 - gap / PRAM_WING_M, 0.0, 1.0))
    return p


def pram_span(d: np.ndarray, c: int) -> tuple[float, float]:
    """The stretch of kerb (from, to along `d`) a ramp centred on row c changes, its wings included."""
    p = pram_weights(d, [c])
    on = np.flatnonzero(p > 0)
    d = np.asarray(d, float)
    lo = d[max(on[0] - 1, 0)] if len(on) else d[c]
    hi = d[min(on[-1] + 1, len(d) - 1)] if len(on) else d[c]
    return float(lo), float(hi)


def full_quads(p: np.ndarray) -> np.ndarray:
    """The quads (between rows i and i + 1) wholly on a ramp's level foot: both rows' weight 1."""
    p = np.asarray(p, float)
    return (p[:-1] >= 0.999) & (p[1:] >= 0.999)


# -- meshes ------------------------------------------------------------------------------------------------------------

@dataclass
class Columns:
    """A kerb's cross-section row by row, in region coordinates (e, n, h), from the road's edge (the channel's lip)
    out to the ribbon's outer column: lip, the channel's invert at the face's toe, the face's top, the kerb's back
    (where the ramp meets the footpath), the paved footpath's edge and the outer column (the reserve's edge)."""
    lip: np.ndarray
    toe: np.ndarray
    top: np.ndarray
    back: np.ndarray
    paved: np.ndarray
    out: np.ndarray

    def part(self, rows: slice) -> "Columns":
        """These rows alone."""
        return Columns(*(getattr(self, f.name)[rows] for f in fields(self)))


def pram_back(length: np.ndarray) -> np.ndarray:
    """A pram ramp's back, from the lip, where the kerb's columns span `length` (lip to the footpath's back edge):
    PRAM_RAMP_M behind the face, shortened to leave a PRAM_LANDING_M landing, but never under PRAM_MIN_RAMP_M."""
    path = np.asarray(length, float) - CHANNEL_M
    return CHANNEL_M + np.clip(path - PRAM_LANDING_M, PRAM_MIN_RAMP_M, PRAM_RAMP_M)


def columns(lip: np.ndarray, out: np.ndarray, k: np.ndarray, x: np.ndarray, paved: np.ndarray,
            p: np.ndarray | None = None) -> Columns:
    """The kerb's columns between `lip` and `out` (rows, 3: e, n, h), with weight `k` (0..1), crossover weight `x`,
    pram-ramp weight `p` (none where not given; never both `x` and `p` on one row) and the paved footpath's width from
    the face (`paved`), per row. Each lies on the line from lip to out in plan; at k = 0 they're on that line in height
    too (the plain verge's plane), so a kerb's tapered end meets a verge with no step. Computed element by element, so
    two pieces given the same row get the same vertices. Where `p` is 1 the toe and the face's top are one point, flush
    with the lip, and the top-to-back strip is the ramp."""
    lip, out = np.asarray(lip, float), np.asarray(out, float)
    k, x, paved = (np.asarray(a, float) for a in (k, x, paved))
    p = np.zeros(len(lip)) if p is None else np.asarray(p, float)
    dx, dy = out[:, 0] - lip[:, 0], out[:, 1] - lip[:, 1]
    length = np.sqrt(dx * dx + dy * dy)
    ux, uy = dx / np.maximum(length, 1e-9), dy / np.maximum(length, 1e-9)
    plane = (out[:, 2] - lip[:, 2]) / np.maximum(length, 1e-9)
    room = np.maximum(length - 0.05, 0.0)
    back_off = np.minimum(RAMP_M + (CROSSOVER_KC_M - RAMP_M) * x + (pram_back(length) - RAMP_M) * p, room)
    toe_off = np.minimum(CHANNEL_M, back_off)
    top_off = np.minimum((1 - x - p) * (CHANNEL_M + FACE_BATTER_M) + x * back_off + p * CHANNEL_M, back_off)
    toe_rel = (1 - x - p) * -CHANNEL_DIP_M + x * CROSSOVER_LIP_M
    top_rel = (1 - p) * (RAMP_RISE_M - (1 - x) * KERB_TOP_M * TOP_FALL)

    def at(off, rel):
        h = lip[:, 2] + k * rel + (1 - k) * plane * off
        return np.column_stack([lip[:, 0] + ux * off, lip[:, 1] + uy * off, h])

    back = at(back_off, RAMP_RISE_M)
    pe_off = np.clip(CHANNEL_M + paved, back_off, length)
    # A footpath only millimetres wide would be dropped as a sliver (`_area_ok`), leaving a gap between the ramp's back
    # and the grass behind it, so there's none there: the grass starts at the back. Over a pram ramp, whose back moves
    # out, and where a footpath narrows to nothing (Dec 2026: a 7 mm gap failed a build in Melbourne).
    pe_off = np.where(pe_off - back_off < 0.02, back_off, pe_off)
    # Nor is there grass only millimetres wide behind the footpath: the footpath runs on to the outer edge. Where a side
    # road's verge narrows to about the channel's width (Dec 2026: a 5 mm gap failed a build in Hobart).
    pe_off = np.where(length - pe_off < 0.02, length, pe_off)
    frac = (pe_off - back_off) / np.maximum(length - back_off, 1e-9)
    pe = np.column_stack([lip[:, 0] + ux * pe_off, lip[:, 1] + uy * pe_off,
                          back[:, 2] + (out[:, 2] - back[:, 2]) * frac])
    pe[pe_off >= length] = out[pe_off >= length]
    return Columns(lip.copy(), at(toe_off, toe_rel), at(top_off, top_rel), back, pe, out.copy())


def _strip(a: np.ndarray, b: np.ndarray, quads: np.ndarray, along: np.ndarray, tile: float,
           planar: bool = False) -> tuple[np.ndarray, np.ndarray | None, np.ndarray] | None:
    """Quads between two columns (rows, 3) for the rows' quads selected: (positions, uvs, triangles), or None. A
    `planar` strip's uvs are None: `meshes` lays them out on the ground, where the frame's origin is known."""
    from mapcreator.core import mesh

    rows = len(a)
    if rows < 2 or not np.asarray(quads, bool).any():
        return None
    pos = np.stack([a, b], axis=1).reshape(-1, 3)
    tri = mesh._grid_triangles(rows, 2)
    keep = np.asarray(quads, bool)
    tri = tri[np.concatenate([keep, keep])]
    uv = None
    if not planar:
        across = np.hypot(np.hypot(b[:, 0] - a[:, 0], b[:, 1] - a[:, 1]), b[:, 2] - a[:, 2])
        uv = np.column_stack([np.stack([np.zeros(rows), across], axis=1).ravel(), np.repeat(along, 2)]) / tile
    return pos, uv, tri


def _area_ok(a: np.ndarray, b: np.ndarray, quads: np.ndarray, min_m: float = 0.01) -> np.ndarray:
    """The quads whose width (between the two columns) is at least `min_m` at either row."""
    w = np.hypot(b[:, 0] - a[:, 0], b[:, 1] - a[:, 1])
    return np.asarray(quads, bool) & ((w[:-1] >= min_m) | (w[1:] >= min_m))


@dataclass
class Pieces:
    """Kerb pieces by mesh kind and window, before packing: (positions in region e/n/h, uvs, triangles) lists."""
    visual: dict
    ramp: dict
    paths: dict  # (material, window) -> pieces
    grass: dict
    count: dict
    pram: dict = field(default_factory=dict)  # a pram ramp's level foot, drawn and physical
    tgsi: dict = field(default_factory=dict)  # its TGSIs, drawn only

    @classmethod
    def empty(cls) -> "Pieces":
        return cls({}, {}, {}, {}, {"rows": 0})


def _along_row(cols: Columns, off: np.ndarray) -> np.ndarray:
    """Points on the ramp's surface (the face's top to the kerb's back) `off` metres from the lip, row by row."""
    a, b = cols.top, cols.back
    da = np.hypot(a[:, 0] - cols.lip[:, 0], a[:, 1] - cols.lip[:, 1])
    db = np.hypot(b[:, 0] - cols.lip[:, 0], b[:, 1] - cols.lip[:, 1])
    t = np.clip((off - da) / np.maximum(db - da, 1e-9), 0.0, 1.0)[:, None]
    return a + (b - a) * t


def tgsi_columns(cols: Columns) -> tuple[np.ndarray, np.ndarray]:
    """The TGSIs' two edges across a ramp, row by row: TGSI_SETBACK_M and TGSI_SETBACK_M + TGSI_DEPTH_M behind the
    face (each kept on the ramp), on its surface, TGSI_LIFT_M above it."""
    back = np.hypot(cols.back[:, 0] - cols.lip[:, 0], cols.back[:, 1] - cols.lip[:, 1])
    near = np.minimum(CHANNEL_M + TGSI_SETBACK_M, back - 0.1)
    far = np.minimum(near + TGSI_DEPTH_M, back - 0.05)
    lift = np.array([0.0, 0.0, TGSI_LIFT_M])
    return _along_row(cols, near) + lift, _along_row(cols, far) + lift


def add_strip(pieces: Pieces, cols: Columns, quads: np.ndarray, along: np.ndarray, window: np.ndarray,
              concrete: np.ndarray, p: np.ndarray | None = None) -> None:
    """One side of one ribbon's (or flare's) kerb, its quads `quads` (rows - 1), into `pieces`: the drawn kerb (its
    channel, face and top as three strips, so the face's edges stay hard), the hidden ramp, the paved footpath by
    material (`concrete` per quad) and the grass behind it. `along`: each row's distance along, for texture
    coordinates; `window`: each quad's window number. `p`: the pram-ramp weight row by row (`columns`' own): on a
    ramp's level foot (`full_quads`) the kerb's three strips are drawn as physical road instead (`pram`), with no
    hidden ramp under them, and its TGSIs on top."""
    quads = np.asarray(quads, bool)
    if not quads.any():
        return
    window, along, concrete = np.asarray(window, int), np.asarray(along, float), np.asarray(concrete, bool)
    foot = full_quads(p) & quads if p is not None else np.zeros(len(quads), bool)
    whole, all_along = cols, along
    for w in np.unique(window[quads]):
        # Only the window's own rows: given the whole road's, every piece held them all, and a long street's pieces
        # together took memory by the square of its length (54 km of London, Dec 2026: over 5 GB).
        q = quads & (window == w)
        first, last = np.flatnonzero(q)[[0, -1]]
        here, rows = slice(first, last + 1), slice(first, last + 2)
        q, on, conc_here = q[here], (foot & q)[here], concrete[here]
        cols, along = whole.part(rows), all_along[rows]
        edges = tgsi_columns(cols) if on.any() else None
        for a, b in ((cols.lip, cols.toe), (cols.toe, cols.top), (cols.top, cols.back)):
            piece = _strip(a, b, q & ~on, along, KERB_TILE_M)
            if piece is not None:
                pieces.visual.setdefault(int(w), []).append(piece)
            piece = _strip(a, b, _area_ok(a, b, on, 0.005), along, KERB_TILE_M)
            if piece is not None:
                pieces.pram.setdefault(int(w), []).append(piece)
        piece = _strip(cols.lip, cols.back, q & ~on, along, KERB_TILE_M)
        if piece is not None:
            pieces.ramp.setdefault(int(w), []).append(piece)
        if edges is not None:
            piece = _strip(edges[0], edges[1], on, along, TGSI_TILE_M)
            if piece is not None:
                pieces.tgsi.setdefault(int(w), []).append(piece)
        for conc in (False, True):
            qq = _area_ok(cols.back, cols.paved, q & (conc_here == conc))
            piece = _strip(cols.back, cols.paved, qq, along, PATH_TILE_M, planar=True)
            if piece is not None:
                pieces.paths.setdefault((PATH_MATERIALS[conc], int(w)), []).append(piece)
        qq = _area_ok(cols.paved, cols.out, q)
        piece = _strip(cols.paved, cols.out, qq, along, GRASS_TILE_M, planar=True)
        if piece is not None:
            pieces.grass.setdefault(int(w), []).append(piece)
    pieces.count["rows"] = pieces.count.get("rows", 0) + int(quads.sum())


def ribbon_columns(rb, side: str, k: np.ndarray, x: np.ndarray, paved: np.ndarray,
                   p: np.ndarray | None = None) -> Columns:
    """`columns` along a ribbon (`mesh.Ribbon`) on `side`: its road edge and its verge column (the footpath's back
    edge where kerbed)."""
    if side == "L":
        edge, outer = rb.road_cols.start, rb.road_cols.start - 1
    else:
        edge, outer = rb.road_cols.stop - 1, rb.road_cols.stop
    lip = np.column_stack([rb.e[:, edge], rb.n[:, edge], rb.h[:, edge]])
    out = np.column_stack([rb.e[:, outer], rb.n[:, outer], rb.h[:, outer]])
    return columns(lip, out, k, x, paved, p)


def ground_uv(parts: list, frame) -> list:
    """`parts` (points, texture coordinates, triangles) with the coordinates the town's ground has there."""
    from mapcreator.core import mesh

    out = []
    for p, _, t in parts:
        at = frame.to_ac(p[:, 0], p[:, 1], p[:, 2])
        out.append((p, mesh.warped_uv(at[:, 0], at[:, 2], GRASS_TILE_M), t))
    return out


def meshes(pieces: Pieces, frame, tag: str = "") -> list:
    """The kerb pieces as meshes, packed by kind and material per window: `KERB_<tag>###` (drawn, not physical),
    `1ROAD_<tag>KB###` (the hidden ramp), `1FOOTWAY_<tag>###A` or `C` (asphalt or concrete), `1GRASS_<tag>K###`, and
    at pram ramps `1ROAD_<tag>KP###` (drawn and physical) and `TGSI_<tag>###` (drawn only). The hidden ramp's texture
    coordinates and material are the kerb's, though it's never drawn.

    The footpaths and the grass take their texture coordinates from AC's x and z, as the ground does, never from eastings
    and northings: a northing over a 6 m tile is about 880,000, where a 32-bit float (the KN5's) steps by 1/16 of the
    texture, so a strip showed a few texels smeared into flat bands (until Dec 2026)."""
    from mapcreator.core import mesh

    def laid(ps, tile):
        return [(p, frame.to_ac(p[:, 0], p[:, 1], p[:, 2])[:, [0, 2]] / tile, t) for p, _, t in ps]

    out = []
    for w, ps in sorted(pieces.visual.items()):
        out += mesh.soup_meshes(f"{VISUAL}{tag}{w:03d}", KERB_MATERIAL, ps, frame)
    for w, ps in sorted(pieces.ramp.items()):
        for m in mesh.soup_meshes(f"1ROAD_{tag}KB{w:03d}", KERB_MATERIAL, ps, frame):
            m.renderable = False
            out.append(m)
    for w, ps in sorted(pieces.pram.items()):
        out += mesh.soup_meshes(f"1ROAD_{tag}KP{w:03d}", KERB_MATERIAL, ps, frame)
    for w, ps in sorted(pieces.tgsi.items()):
        out += mesh.soup_meshes(f"{TGSI}{tag}{w:03d}", TGSI_MATERIAL, ps, frame)
    for (material, w), ps in sorted(pieces.paths.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        out += mesh.soup_meshes(f"{FOOTWAY}{tag}{w:03d}{'C' if material.endswith('concrete') else 'A'}", material,
                                laid(ps, PATH_TILE_M), frame)
    for w, ps in sorted(pieces.grass.items()):
        out += mesh.soup_meshes(f"1GRASS_{tag}K{w:03d}", GRASS_MATERIAL, ground_uv(ps, frame), frame)
    return out


def without_channels(found: list) -> list:
    """The meshes with the concrete channel of every drawn kerb as asphalt, for a country whose kerbs stand straight up
    from the road. The channel is the strip CHANNEL_M wide of `add_strip`'s, told by its texture coordinates."""
    from mapcreator.core import mesh

    out = []
    for m in found:
        across = m.uvs[m.triangles][:, :, 0] * KERB_TILE_M if m.name.startswith(VISUAL) else np.zeros((0, 3))
        channel = np.abs(across.max(axis=1, initial=0.0) - CHANNEL_M) < 0.012 if len(across) else np.zeros(0, bool)
        if not channel.any():
            out.append(m)
            continue
        for part, name, material, scale in ((~channel, m.name, m.material, 1.0),
                                            (channel, f"{m.name}_C", PATH_MATERIALS[False], KERB_TILE_M / PATH_TILE_M)):
            if part.any():
                used, tri = np.unique(m.triangles[part], return_inverse=True)
                out.append(replace(m, name=name, material=material, positions=m.positions[used], normals=m.normals[used],
                                   uvs=m.uvs[used] * np.float32(scale), triangles=tri.reshape(-1, 3)))
    return out


def windows(s: np.ndarray) -> np.ndarray:
    """Each quad's window (between rows i and i + 1), by its first row's station."""
    s = np.asarray(s, float)
    return (s[:-1] // WINDOW_M).astype(int)


# -- returns -----------------------------------------------------------------------------------------------------------

def return_radius(main_tags: dict, side_tags: dict) -> float:
    """A kerbed junction's kerb return (Q8): RETURN_MAJOR_M where either road is secondary or above, else RETURN_M."""
    major = _base_class(main_tags) in RETURN_MAJOR_CLASSES or _base_class(side_tags) in RETURN_MAJOR_CLASSES
    return RETURN_MAJOR_M if major else RETURN_M


def stub_weights(d: np.ndarray, kerbed: bool, rising: bool = False, runs_on: bool = False) -> np.ndarray:
    """A side road's stub's kerb weight row by row (`d`: metres along its ribbon from its first row): 1 for its first
    STUB_KERB_M, tapering to 0 over KERB_TAPER_M (and by its last row, on a short one), where the junction's on a
    kerbed stretch; none elsewhere. `rising`: from 0 at its first row, over KERB_TAPER_M too, where no return leads to
    it. `runs_on`: to its last row, where another road of a network carries the kerb on (`pipeline.joins`)."""
    d = np.asarray(d, float)
    if not kerbed or not len(d):
        return np.zeros(len(d))
    if runs_on:
        return np.ones(len(d))
    k = 1.0 - _smoothstep((d - min(STUB_KERB_M, d[-1] - KERB_TAPER_M)) / KERB_TAPER_M)
    return k * _smoothstep(d / KERB_TAPER_M) if rising else k


def stub_ribbon(k: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`mesh.build_ribbon`'s path override for a kerbed stub's rows: the verge column 2 m out (the kerb, and grass at
    the kerb's height behind it), blended with the plain verge where the kerb tapers off; NaN where it's not kerbed.
    And the kerb's weight, for how far the skirt behind is eased to it."""
    from mapcreator.core import mesh

    k = np.asarray(k, float)
    full_h = RAMP_RISE_M + PATH_FALL * (mesh.VERGE_M - KC_WIDTH_M)
    width = np.full(len(k), mesh.VERGE_M)
    rise = k * full_h - (1 - k) * mesh.VERGE_M * mesh.VERGE_FALL
    use = k > 0
    return np.where(use, width, np.nan), np.where(use, rise, np.nan), np.where(use, k, 0.0)



# -- scenery -----------------------------------------------------------------------------------------------------------

def band(xy: np.ndarray, heading: np.ndarray, rows: np.ndarray, side: str, lo: np.ndarray,
         hi: np.ndarray) -> shapely.Geometry:
    """The ground between offsets `lo` and `hi` (per station, metres from the centreline) on `side`, along each run of
    `rows`."""
    xy, heading = np.asarray(xy, float), np.asarray(heading, float)
    nrm = np.column_stack([-np.sin(heading), np.cos(heading)]) * (1.0 if side == "L" else -1.0)
    parts = []
    for a, b in _runs(rows):
        b = min(b + 1, len(xy))  # through the next station, so neighbouring pieces overlap
        if b - a < 2:
            continue
        inner = xy[a:b] + nrm[a:b] * np.asarray(lo, float)[a:b, None]
        outer = xy[a:b] + nrm[a:b] * np.asarray(hi, float)[a:b, None]
        parts.append(shapely.Polygon(np.vstack([inner, outer[::-1]])).buffer(0))
    return shapely.union_all(parts) if parts else shapely.Polygon()


def clear_zones(xy, heading, half_l, half_r, kerbs: Kerbs, tree_beyond: float,
                building_beyond: float) -> tuple[shapely.Geometry, shapely.Geometry]:
    """(where no tree stands, where no building may reach) along a road with kerbed stretches. Off them, as without
    kerbs: the road's widest half there plus `tree_beyond` or `building_beyond`, round the centreline. On them, per
    side: trees TREE_BEHIND_M or more behind the kerb face, and none from TREE_INTO_PATH_M behind it to the footpath's
    back edge (a street tree stands at the kerb, and the footpath stays walkable), but anywhere on a nature strip;
    buildings off the footpath, give or take BUILDING_SLACK_M (in the CBD half the walls stand on the reserve's edge).
    A side with no kerb where the other side has one (a council's Edge of Formation, a taper) is kept clear as a plain
    road's is, from its own edge: that edge is the one drawn, which a council's kerb line or the kerb-to-kerb width may
    have moved well past the plain stretches' widest."""
    xy, heading = np.asarray(xy, float), np.asarray(heading, float)
    half = {"L": np.asarray(half_l, float), "R": np.asarray(half_r, float)}
    kerbed = (kerbs.k["L"] > 0.5) | (kerbs.k["R"] > 0.5)
    plain = ~kerbed
    trees, buildings = [], []
    if plain.any():
        widest = float(max(half["L"][plain].max(), half["R"][plain].max()))
        for a, b in _runs(plain):
            piece = xy[max(a - 1, 0):min(b + 1, len(xy))]
            if len(piece) < 2:
                piece = np.vstack([piece, piece + 1e-3])
            line = shapely.LineString(piece)
            trees.append(line.buffer(widest + tree_beyond))
            buildings.append(line.buffer(widest + building_beyond))
    zero = np.zeros(len(xy))
    for side in "LR":
        on = kerbs.k[side] > 0.5
        face = half[side] + CHANNEL_M
        back = face + kerbs.path[side]
        trees.append(band(xy, heading, on, side, zero, face + TREE_BEHIND_M))
        trees.append(band(xy, heading, on & (kerbs.paved[side] > 0), side, face + TREE_INTO_PATH_M,
                          np.maximum(back, face + TREE_INTO_PATH_M)))
        buildings.append(band(xy, heading, on, side, zero, back - BUILDING_SLACK_M))
        bare = kerbed & ~on  # this side unkerbed, the other kerbed: the plain clearance, from this side's own edge
        trees.append(band(xy, heading, bare, side, zero, half[side] + tree_beyond))
        buildings.append(band(xy, heading, bare, side, zero, half[side] + building_beyond))
    return shapely.union_all(trees), shapely.union_all(buildings)
