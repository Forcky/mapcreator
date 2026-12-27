"""Street lights on town roads: a column, an outreach arm and an LED lantern every so often along the kerb, lit at night.

**Where a government or council maps its columns** (`region.street_lights`: the ACT's, Launceston's, Perth's, Moreton Bay's),
those beside the road stand at their own places, at their own heights and with their own arms (`with_columns`), whether or
not the rule would light the road; one whose height or arm isn't known gets its road's class's. The rule below lights
only what's further than COVER_M along the road from any of them.

**Where OpenStreetMap has a road's lights one by one** (`region.traced_lights`), they stand at their own places too
(`with_traced`). Mappers trace a suburb here and a crossing there, so its lights count only where TRACED_RUN of them or more
follow each other along the road, none further than TRACED_GAP_M from the next; the rule lights the road from TRACED_EDGE_M past
such a run. Where a council's own stand, OSM's aren't used.

**On timber poles.** A mapped light may be on the power company's pole. Where one is drawn within POLE_REACH_M of it
(`core.power`), the lantern hangs from that pole on its arm, with no column of its own; where none is, it has a timber
pole, POLE_OVER_M taller than its lantern.

**Elsewhere, where they stand is an estimate.** They are put up by a spacing rule, not where the real ones are. What
OpenStreetMap does say is followed (`lit_sides`):
- a way tagged `lit=no` (or `disused`) is dark, whatever stands beside it;
- a way tagged `lit` with anything else (`yes`, `24/7`, `automatic`, `limited`, ...) is lit on both sides, with or
  without kerbs: a lit highway or bypass has its columns on the verge;
- a way without the tag is lit only beside a kerb of ours (`core.kerbs`: the town-road rule), and through a break in
  the kerbs of up to GAP_M between two lit stretches (a roundabout, a short stretch without kerbs), which would be a
  dark hole in a lit street. So a country road stays dark unless the data says otherwise, and a job with
  `kerbs: none` has only the lights OSM's tags give.

**The rule** (`place`), in two classes (`main_road`), a column's height and arm from the sizes the ACT's MIS 14 lists
for public lighting (columns of 6.5, 9, 10.5 and 12 m; outreach arms of 1.5, 3 and 4.5 m; local roads "typically"
6.5 m with 1.5 m), the spacings and which roads count as main our own estimates:
- **main** roads (OSM's `tertiary` and above, or MAIN_WIDTH_M or more between the edges): 10.5 m columns with 3 m arms
  every 40 m, on alternate sides where both may have them;
- **local** streets: 6.5 m columns with 1.5 m arms every 50 m, all on one side where they fit.
A column stands where the traffic signals' posts do (`signals._Road.place`): `kerbs.POST_BEHIND_M` behind the kerb
face, or VERGE_OFFSET_M beyond the edge of a road without kerbs.

**Where cars run wide or cut in** (`runs_wide`) it stands further back: SET_BACK_M behind the kerb face, past a usual
footpath, or VERGE_BACK_M beyond the edge of a road without kerbs, with the next longer arms that bring its lantern back
over the road. That's both sides of each bend whose advisory speed is WIDE_SHARE of the limit or less, the outer edge of a
roundabout's arc, RUN_OUT_M past either end on the outside and CUT_IN_M on the inside. Queensland's road design manual
(the supplement to Austroads' Guide to Road Design Part 6B, 4.1.3) has no poles that don't give way beside just such
bends, whichever side, and has those in kerbed streets as far behind the kerb as they'll go, on the property side of the
footpath for choice. Beside the kerb, one after a roundabout stopped most of a race's cars, and one inside a street corner
was brushed by a third of them. A mapped column stays at its own place.

**Keeping clear.** The mesh stage says which stations are free on each side (`Plan`): off side roads', roundabouts'
and slip ramps' mouths, driveways and their crossings, pram ramps, bridges and tunnels, and BLOCK_MARGIN_M either side
of each (Geelong's Engineering Design Note 14 keeps a pole 1 m from a driveway), and off guard rails where there's no
kerb. The track stage then places them, last, when everything else beside the road is known: CLEAR_M from every sign,
signal, blade, parking, stage-board and power post, TREE_CLEAR_M from every trunk, SPAWN_CLEAR_M from every spawn,
never under a bridge over the road, never in a building where it's set back, and never on the road as built, kerbs'
ramps included (at a sharp bend or a junction, the footpath beside one stretch can be the road of another). A column
due somewhere taken moves along the road by up to MAX_SHIFT_M, then tries the other side, and is left out if neither
has room. So a real street tree never gives way to an estimated column.

**A mapped column on a bridge** stands on the parapet, at the deck's height: the ground at its place is the river's, far
below. One further than COLUMN_NUDGE_M from the parapet lights whatever passes under. And one at the foot of a bank, whose
lantern would hang over the road less than LANTERN_CLEAR_M up, moves out until it's off the road, or is left out.

**Roundabouts** (`rings_for`, `core.roundabouts`): one whose arc the route drives is lit (its `lit` tag, a kerb, or a
lit street either side) has lights of its own about every RING_SPACING_M, at least one due on each part, all on its
outer edge: along the route's arc, and along the rest of the ring. They take the place of the street's own lights on
the arc, and of any within RING_APART_M of the arc's. The street's next light either way is due RING_NEXT_M from the
arc's at most, and its spacings on the way to a ring are shortened to fit (`due`). On the arc
a column may stand right up to a side road's mouth as paved (`mesh_stage.up_to_mouths_on_arcs`); on the rest of the ring
they keep off the exits' and the splitters' mouths. There's no light on the island.

**Light.** The lanterns' lenses are materials of their own, one per class (`LENS`), and Custom Shaders Patch makes one
downward light of each (`light_series`) under NIGHT_SMOOTH, the condition CSP's own configs switch street lights by: on
from about sunset, off by day. They have no shadows (CSP has few shadow slots, and shadows cost the most), and fade
out FADE_AT_M away; CSP's wiki says the cost is how many pixels each light's box
covers, so small boxes are what keeps the frame rate. Without CSP the columns stand unlit.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, binary_opening, uniform_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from mapcreator.core import bridges, furniture, kerbs, roundabouts, signals
from mapcreator.core.scene import LocalFrame, Material, Mesh

FORMAT_VERSION = 1

UNLIT = frozenset({"no", "disused"})  # `lit` values that keep a road dark
MAIN_CLASSES = frozenset({"motorway", "trunk", "primary", "secondary", "tertiary"})  # and their _link roads
MAIN_WIDTH_M = 12.5  # a wider street than this between its edges is lit as a main road (estimate)


@dataclass(frozen=True)
class Kind:
    """One class of light: the column, its arm and lantern, their spacing, and the light CSP makes of it."""
    key: str
    height_m: float  # the lantern above the ground at the column's foot
    arm_m: float
    column_d: float
    spacing_m: float  # along the road, from one light to the next whichever side it's on (estimate)
    alternate: bool  # on alternate sides
    lantern: tuple[float, float, float]  # along the arm, across it, deep (estimate)
    range_m: float
    colour: str  # CSP's COLOR: red, green, blue, strength (tuned in game, below)


MAIN = Kind("main", 10.5, 3.0, 0.18, 40.0, True, (0.70, 0.32, 0.10), 28.0, "1, 0.94, 0.84, 5")
LOCAL = Kind("local", 6.5, 1.5, 0.114, 50.0, False, (0.50, 0.24, 0.08), 20.0, "1, 0.94, 0.84, 4")
KINDS = {k.key: k for k in (MAIN, LOCAL)}

GAP_M = 250.0  # an unkerbed break this long or shorter in a lit street is lit too (estimate)
VERGE_OFFSET_M = 1.5  # beyond the road's edge without a kerb: behind the guide posts, on the 2 m verge
BLOCK_MARGIN_M = 1.0
# Where cars run wide or cut in (`runs_wide`).
WIDE_SHARE = 0.8  # of the limit, TMR's; the bend's speed is the furniture's advisory speed (`furniture.CAM_SIDE_FRICTION`)
WIDE_LIMIT_KMH = 50.0  # where nothing gives a limit: a town street's
WIDE_SMOOTH_M = 10.0
WIDE_MIN_M = 8.0  # a shorter tight spot is a kink in the centreline
RUN_OUT_M = 20.0  # a car still runs wide this far past a bend, whichever way it's driven (estimate)
CUT_IN_M = 10.0  # and on the inside it cuts in from this far before it (estimate)
SET_BACK_M = 2.0  # behind the kerb face: a usual footpath is 1.5 m (`kerbs.PATH_DEFAULT_M`)
VERGE_BACK_M = 3.0
ARMS_M = (1.5, 3.0, 4.5)  # MIS 14's outreach arms
ARM_SHORT_M = 0.5  # an arm this much short of bringing the lantern back to its usual place will do
MAX_SHIFT_M = 12.0
CLEAR_M = 1.5
TREE_CLEAR_M = 1.5  # between the column's and the trunk's middles
SPAWN_CLEAR_M = 3.5  # the validator's 3 m, and slack for the collider's half width
ARM_D = 0.08
ARM_RISE_M = 0.3  # the arm climbs this much from the column's top to the lantern
LENS_DEPTH_M = 0.05  # the lens stands proud of the lantern, so it's seen glowing from along the road
LENS_INSET_M = 0.04
COLLIDER_OVER_M = 0.04
ROAD_CLEAR_M = 0.05  # between a column's collider and the road or a kerb's ramp

MATERIAL = "street_light"
TEXTURE = "street_light"
LENS = {k: f"street_light_{k}" for k in KINDS}
MESH_PREFIX = "STREETLIGHT"  # STREETLIGHT_k; the columns' colliders 1WALL_STREETLIGHT_k
_MATT = {"ksAmbient": 0.4, "ksDiffuse": 0.6, "ksSpecular": 0.0, "ksSpecularEXP": 10.0}
NIGHT_DIFFUSE = {MATERIAL: 0.35}  # as the closures' plain grey, which the headlights washed out at 0.6

# What's already standing beside the road, by mesh name, for `obstacles`; paint lies on the road.
STANDING = ("FURNITURE_", "SIGNAL_", "SIGN_", "PARKING_", "STAGEBOARD_", "CLOSURE_", "POLICE_", "TRACKTAPE_", "GATE",
            "POWER_POLES", "POWER_TOWERS", "TRAMWIRE_POLES", "BUSSTOP_", "SPECTATORS_")
PAINT = ("parking_paint", "sign_paint")

# -- mapped columns ----------------------------------------------------------------------------------------------------
COLUMN_REACH_M = 9.0  # behind the road's edge: Canberra's wide verges have them up to 8 m or so back
COLUMN_INSIDE_M = 1.5  # and inside it, where the road's drawn wider than it is: moved out to the verge
COVER_M = 120.0  # a stretch this near along the road to a mapped column has the mapped ones alone
TRACED_RUN = 4  # OSM's lights count where this many follow each other along the road
TRACED_GAP_M = 90.0  # and no two in a row are further apart: a main road's are about 40-60 m, both sides counted
TRACED_EDGE_M = 25.0  # the rule takes over this far past a run's ends: half a spacing
TRACED_INSIDE_M = 3.0  # inside the road's edge: a street without kerb lines may be drawn this much wider than it is
COLUMN_NUDGE_M = 3.0  # a mapped column moves this far at most to clear what's drawn beside the road
LANTERN_CLEAR_M = 4.6  # a mapped column's lantern is no lower than this over the road: as high as a car carrier is
LANTERN_OVER_M = 0.5  # further past the road's edge than this is over it
MAIN_HEIGHT_M = 8.5  # a column this high or higher lights as a main road's
POST_TOP_ARM_M = 0.2  # a lantern on top of its column
POLE_REACH_M = 4.0  # from a timber light's mapped place to the power pole it hangs from (the two maps' errors)
POLE_D = 0.28  # a timber pole, as `core.power` draws them
POLE_OVER_M = 1.5
POLE_CLEAR_M = 1.5  # a lantern hangs at least this far below the top of a power pole, under its crossarm
POLE_ARM_M = 1.3  # further than a power pole's crossarm reaches, nearer than the next pole
TIMBER_RGB = (104, 86, 66)  # as the power poles' (`sprites`)
HEIGHTS_M = (3.0, 15.0)  # lower are path bollards, higher the masts at interchanges and ovals

# -- roundabouts (estimates) -------------------------------------------------------------------------------------------
RING_SPACING_M = 25.0
RING_APART_M = 15.0  # nearest a street's own light is due to one on a ring's arc
RING_NEXT_M = 36.0  # and furthest: a local street's 50 m left a dark patch between the bright ring and its next light
FIT_SLACK = 0.1  # a stretch up to an arc may have spacings this share of one too long in all before it gets another light
RING_LIGHTS_M = 10.0  # and nearest a light on the rest of the ring stands to any other
PAVED_CLEAR_M = 0.6  # a column on the rest of the ring keeps this far from its exits' and splitters' paving

# -- CSP ("Tracks - Lights", acc-extension-config wiki) ----------------------------------------------------------------
CONDITION = "NIGHT_SMOOTH"  # CSP's common/conditions.ini: on with the sun 88 degrees from the zenith or lower
EMISSIVE = "255, 240, 214, 0.04"
# Tuned in game at 10 PM (CSP on, headlights off, 2560x1440): at strength 14 and a 20 m range the road under a main
# road's light was burnt out (247 of 255) and near black (17 or less) 20 m along. As now it's
# about 175 and 13-20. Reaching 36 m (24 m on other streets) over 160 degrees gave 160 and 25-29, for 12% of the frame
# rate on a CBD drive against 8%.
SPOT_DEG = 150
FADE_AT_M = 250.0
FADE_SMOOTH_M = 50.0
CLUSTER_M = 2.0  # CSP's grouping distance: a lens's vertices are one light, and no two lenses are this close


# =====================================================================================================================
# The plan: the mesh stage
# =====================================================================================================================

def lit_tag(tags: dict) -> bool | None:
    """Whether OSM says a way is lit; None where it doesn't say."""
    v = str(tags.get("lit") or "").strip().lower()
    return None if not v else v not in UNLIT


def main_road(tags: dict) -> bool:
    return str(tags.get("highway") or "").removesuffix("_link") in MAIN_CLASSES


@dataclass
class Plan:
    """Per station: on each side whether a column may stand there and how much of a kerb it has, and whether the road
    is lit as a main one."""
    free: dict
    main: np.ndarray
    kerb: dict
    lit: np.ndarray  # lit at all, whether or not a column may stand just there
    # The mapped columns beside the road, a row each: station, side (1 left, -1 right), e, n, height, arm, timber (0, 1).
    columns: np.ndarray = field(default_factory=lambda: np.zeros((0, 7)))
    wide: dict | None = None  # on each side, where cars run wide or cut in (`runs_wide`)

    def arrays(self) -> dict[str, np.ndarray]:
        return {"free_left": self.free["L"], "free_right": self.free["R"], "main": self.main, "lit": self.lit,
                "kerb_left": self.kerb["L"], "kerb_right": self.kerb["R"], "columns": self.columns,
                **({"wide_left": self.wide["L"], "wide_right": self.wide["R"]} if self.wide is not None else {})}

    @classmethod
    def from_arrays(cls, a) -> "Plan":
        return cls({"L": a["free_left"], "R": a["free_right"]}, a["main"],
                   {"L": a["kerb_left"], "R": a["kerb_right"]}, a["lit"],
                   np.asarray(a.get("columns", np.zeros((0, 7))), float).reshape(-1, 7),
                   {"L": a["wide_left"], "R": a["wide_right"]} if "wide_left" in a else None)


def lit_sides(s, run, run_tags: Sequence[dict], kerbed: dict) -> dict:
    """Per side, the lit stations (module notes): the way's `lit` tag where it has one, else beside a kerb, or on both
    sides through a break of up to GAP_M between two lit stretches."""
    says = [lit_tag(t) for t in run_tags]
    run = np.asarray(run, int)
    yes = np.array([v is True for v in says], bool)[run]
    no = np.array([v is False for v in says], bool)[run]
    out = {side: ~no & (yes | np.asarray(kerbed[side], bool)) for side in "LR"}
    on = np.flatnonzero(out["L"] | out["R"])
    for a, b in zip(on, on[1:]):
        if b - a > 1 and s[b] - s[a] <= GAP_M:
            for side in "LR":
                out[side][a + 1:b] = ~no[a + 1:b]
    return out


def runs_wide(s, curvature, superelevation, limits=None, arcs: Sequence[tuple[str, int, int]] = ()) -> dict:
    """Per side, the stations where a car running wide, or cutting a tight bend, reaches the kerb or the verge (module
    notes). `curvature`: left turns positive; `limits`: km/h, the higher of the two directions', NaN where nothing gives
    one; `arcs`: the roundabouts' arcs, (outer side, first station, last)."""
    s, k = np.asarray(s, float), np.asarray(curvature, float)
    step = float(s[1] - s[0]) if len(s) > 1 else 1.0
    k = uniform_filter1d(k, max(int(round(WIDE_SMOOTH_M / step)), 1), mode="nearest")
    radius = 1.0 / np.maximum(np.abs(k), 1e-6)
    speed = np.sqrt(127.0 * radius * (np.abs(np.asarray(superelevation, float)) + furniture.CAM_SIDE_FRICTION))
    limit = np.full(len(s), np.nan) if limits is None else np.asarray(limits, float)
    tight = speed <= WIDE_SHARE * np.where(np.isfinite(limit), limit, WIDE_LIMIT_KMH)

    def past(on: np.ndarray, by_m: float) -> np.ndarray:
        return binary_dilation(on, iterations=max(int(round(by_m / step)), 1)) if on.any() else on

    # The bends that turn towards each side: it's their inside, and the other side their outside.
    bends = {side: binary_opening(tight & turn, np.ones(max(int(round(WIDE_MIN_M / step)), 1), bool))
             for side, turn in (("L", k > 0), ("R", k < 0))}
    out = {}
    for side, other in (("L", "R"), ("R", "L")):
        outside = bends[other].copy()
        for outer, a, b in arcs:
            if outer == side:
                outside[a:b + 1] = True
        out[side] = past(outside, RUN_OUT_M) | past(bends[side], CUT_IN_M)
    return out


def plan(s, run, run_tags: Sequence[dict], half_l, half_r, kerb: dict | None, *, blocked: dict | None = None,
         rails: dict | None = None, wide: dict | None = None) -> Plan | None:
    """The stations a column may stand at, or None where the whole route is dark. `kerb`: the kerbs' weights per side as
    built; `blocked`: where nothing may stand; `rails`: guard rails, which stand behind a footpath but on a verge;
    `wide`: where cars run wide or cut in (`runs_wide`)."""
    s = np.asarray(s, float)
    n = len(s)
    kerb = kerb if kerb is not None else {side: np.zeros(n) for side in "LR"}
    kerbed = {side: np.asarray(kerb[side], float) > 0.5 for side in "LR"}
    sides = lit_sides(s, run, run_tags, kerbed)
    if not (sides["L"].any() or sides["R"].any()):
        return None
    step = float(s[1] - s[0]) if n > 1 else 1.0
    margin = np.ones(2 * int(math.ceil(BLOCK_MARGIN_M / step)) + 1, bool)
    free = {}
    for side in "LR":
        no = np.zeros(n, bool) if blocked is None else np.asarray(blocked[side], bool).copy()
        if rails is not None:
            no |= np.asarray(rails[side], bool) & ~kerbed[side]
        # Where a kerb starts or ends the ground is part footpath, part verge.
        no |= (np.asarray(kerb[side], float) > 0) & (np.asarray(kerb[side], float) < 0.99)
        free[side] = sides[side] & ~binary_dilation(no, structure=margin)
    main = np.array([main_road(t) for t in run_tags], bool)[np.asarray(run, int)]
    main |= np.asarray(half_l, float) + np.asarray(half_r, float) >= MAIN_WIDTH_M
    return Plan(free, main, {side: np.asarray(kerb[side], float) for side in "LR"}, sides["L"] | sides["R"],
                wide=wide)


def with_columns(p: Plan | None, s, xy, heading, half_l, half_r, columns) -> Plan | None:
    """The plan with the mapped `columns` beside the road ((e, n, height, arm) each, then 1 for one on a timber pole
    where the map says), and the rule's lights left only where none is within COVER_M along it; `p` as it is where none stands beside the road. A height or arm that's NaN
    isn't known: it's MAIN's or LOCAL's, by the road there."""
    s = np.asarray(s, float)
    rows = _beside(p, xy, heading, half_l, half_r, columns, COLUMN_INSIDE_M)
    if not len(rows):
        return p
    p = _unlit(len(s)) if p is None else p
    covered = np.abs(s[:, None] - s[rows[:, 0].astype(int)][None]).min(axis=1) <= COVER_M
    return replace(p, lit=p.lit & ~covered, columns=rows)


def with_traced(p: Plan | None, s, xy, heading, half_l, half_r, columns) -> Plan | None:
    """The plan with OpenStreetMap's lights ((e, n, height, arm) each) added after the columns it has, in the runs
    along the road that count (TRACED_RUN and TRACED_GAP_M, both sides together) and further than COVER_M from any it
    has; and the rule's left only TRACED_EDGE_M or more past each run. `p` as it is where there's no such run."""
    s = np.asarray(s, float)
    rows = _beside(p, xy, heading, half_l, half_r, columns, TRACED_INSIDE_M)
    at = s[rows[:, 0].astype(int)]
    if p is not None and len(p.columns) and len(rows):
        far = np.abs(at[:, None] - s[p.columns[:, 0].astype(int)][None]).min(axis=1) > COVER_M
        rows, at = rows[far], at[far]
    runs = [r for r in np.split(np.arange(len(at)), np.flatnonzero(np.diff(at) > TRACED_GAP_M) + 1) if len(r) >= TRACED_RUN]
    if not runs:
        return p
    p = _unlit(len(s)) if p is None else p
    lit = p.lit.copy()
    for r in runs:
        lit[(s >= at[r[0]] - TRACED_EDGE_M) & (s <= at[r[-1]] + TRACED_EDGE_M)] = False
    return replace(p, lit=lit, columns=np.vstack([p.columns, rows[np.concatenate(runs)]]))


def _unlit(n: int) -> Plan:
    """A plan for a road the rule doesn't light."""
    dark, none = np.zeros(n, bool), np.zeros(n)
    return Plan({"L": dark, "R": dark}, dark, {"L": none, "R": none}, dark)


def _beside(p: Plan | None, xy, heading, half_l, half_r, columns, inside_m: float) -> np.ndarray:
    """The rows of `Plan.columns` for those of `columns` (as `with_columns` has them) that stand beside the road, no more
    than `inside_m` within its edge, in order along it."""
    columns = np.array(columns, float)
    columns = columns.reshape(-1, columns.shape[-1] if columns.ndim == 2 else 4)
    if columns.shape[1] == 4:
        columns = np.column_stack([columns, np.zeros(len(columns))])
    xy, heading = np.asarray(xy, float), np.asarray(heading, float)
    columns = columns[~((columns[:, 2] < HEIGHTS_M[0]) | (columns[:, 2] > HEIGHTS_M[1]))]
    if not len(columns):
        return np.zeros((0, 7))
    i = cKDTree(xy).query(columns[:, :2])[1]
    main = p.main if p is not None else np.asarray(half_l, float) + np.asarray(half_r, float) >= MAIN_WIDTH_M
    for col, own in ((2, (MAIN.height_m, LOCAL.height_m)), (3, (MAIN.arm_m, LOCAL.arm_m))):
        columns[:, col] = np.where(np.isnan(columns[:, col]), np.where(main[i], *own), columns[:, col])
    d = columns[:, :2] - xy[i]
    along = d[:, 0] * np.cos(heading[i]) + d[:, 1] * np.sin(heading[i])
    out = d[:, 1] * np.cos(heading[i]) - d[:, 0] * np.sin(heading[i])
    behind = np.abs(out) - np.where(out > 0, np.asarray(half_l, float)[i], np.asarray(half_r, float)[i])
    near = (behind <= COLUMN_REACH_M) & (behind >= -inside_m) & (np.abs(along) <= 2.0)  # not past the road's ends
    order = np.flatnonzero(near)[np.argsort(i[near], kind="stable")]
    return np.column_stack([i[order], np.where(out[order] > 0, 1.0, -1.0), columns[order]])


# =====================================================================================================================
# Placing and drawing: the track stage
# =====================================================================================================================

@dataclass
class Light:
    kind: Kind
    side: str
    i: int  # its station
    e: float
    n: float
    h: float  # the ground at its foot
    inward: np.ndarray  # unit, from the column over the road
    shift_m: float = 0.0
    ring: int | None = None  # the roundabout whose own ribbon it stands on, `i` then a row of that
    ring_m: float = 0.0  # and how far round it, from where the route leaves the ring
    set_back: bool = False  # further from the road, where cars run wide or cut in
    mapped: bool = False  # a real column, at its own place
    timber: bool = False  # on a timber pole
    on_power_pole: bool = False  # that `core.power` draws, so only the arm and the lantern are drawn here


@dataclass
class Built:
    meshes: list[Mesh] = field(default_factory=list)
    lights: list[Light] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def records(self, s) -> list[dict]:
        return [{"kind": p.kind.key, "side": p.side,
                 **({"station_m": round(float(s[p.i]), 1)} if p.ring is None else
                    {"ring": p.ring, "ring_m": round(p.ring_m, 1)}),
                 "e": round(p.e, 2), "n": round(p.n, 2), "shift_m": round(p.shift_m, 1),
                 **({"set_back": True} if p.set_back else {}),
                 **({"mapped": True, "height_m": p.kind.height_m} if p.mapped else {}),
                 **({"pole": "power" if p.on_power_pole else "timber"} if p.timber else {})} for p in self.lights]


@dataclass
class Ring:
    """A lit roundabout: the route's arc of it, and the rest of the ring as a road of its own."""
    id: int
    side: str  # its outer side, along the route's arc and along the rest of the ring alike
    arc: tuple[int, int]  # the route's stations on it, first and last
    kind: Kind  # of the rest of the ring
    road: signals._Road
    free: np.ndarray  # by the ring's rows: where a column may stand on its outer side


def _evenly(length: float) -> np.ndarray:
    """Where the lights are due along a part of a ring this long: RING_SPACING_M apart or so, the ends' gaps half."""
    n = max(int(round(length / RING_SPACING_M)), 1)
    return (np.arange(n) + 0.5) * length / n


def rings_for(records: Sequence[dict], p: Plan) -> list[Ring]:
    """The roundabouts to light (module notes), from their records as built (`core.roundabouts`)."""
    out = []
    for r in records:
        a, b = (int(v) for v in r["mouth"]["rows"])
        if p.lit[a:b + 1].mean() <= 0.5:
            continue
        c, sec = roundabouts.ribbon_arrays(r)
        n = len(c["s"])
        road = signals._Road(c["s"], c["xy"], c["z"], c["heading"], sec["half_left"], sec["half_right"],
                             sec["slope_left"], sec["slope_right"], roundabouts.ring_kerbs(r, n))
        side = "R" if r["island_side"] == "left" else "L"
        mouth = np.zeros(n, bool)
        mouth[[0, -1]] = True  # the corners where it meets the route
        for st in r.get("exits") or []:
            i, j = (int(v) for v in st["mouth"]["rows"])
            mouth[i:j + 1] = True
        # Its outer edge is a splitter's from that end to the far side of the splitter's carriageway.
        for sp in r.get("splitters") or []:
            far = max(sp["ring_rows"]) if sp["end"] == "leaving" else min(sp["ring_rows"])
            mouth[slice(0, int(far) + 1) if sp["end"] == "leaving" else slice(int(far), n)] = True
        step = float(c["s"][1] - c["s"][0])
        free = ~binary_dilation(mouth, iterations=int(math.ceil(BLOCK_MARGIN_M / step)))
        paving = [shapely.Polygon(st["outline"]).buffer(PAVED_CLEAR_M) for st in r.get("exits") or []]
        paving += [shapely.Polygon(sp["paved"]).buffer(PAVED_CLEAR_M) for sp in r.get("splitters") or []]
        if paving:
            at = np.array([road.place(i, side, VERGE_OFFSET_M)[:2] for i in range(n)])
            free &= ~shapely.contains_xy(shapely.union_all(paving), at[:, 0], at[:, 1])
        wide = float(2 * np.median(road.half[side])) >= MAIN_WIDTH_M
        kind = MAIN if wide or main_road({"highway": r.get("highway")}) else LOCAL
        out.append(Ring(int(r["id"]), side, (a, b), kind, road, free))
    return out


def due(s, p: Plan, rings: Sequence[Ring] = ()) -> list[tuple[float, Kind, str | None]]:
    """Where a light is due along the route, and the one side it may stand on, if it's to be one. On a ring's arc, as
    `_evenly` has them. Along each lit stretch between, every spacing of the road's class there, the first half of one
    in from a dark end and RING_NEXT_M at most from an arc's light; a stretch that runs up to an arc has its spacings
    shortened to fit, so none is left long."""
    s = np.asarray(s, float)
    arcs, on_arc = {}, np.zeros(len(s), bool)
    for ring in rings:
        a, b = ring.arc
        on_arc[a:b + 1] = True
        for d in _evenly(float(s[b] - s[a])):
            i = int(np.searchsorted(s, s[a] + d))
            if p.lit[i]:
                arcs[i] = ring.side
    out = [(float(s[i]), MAIN if p.main[i] else LOCAL, side) for i, side in arcs.items()]
    spacing = np.where(p.main, MAIN.spacing_m, LOCAL.spacing_m)
    near = np.array([s[i] for i in arcs], float)
    if len(near):
        close = np.abs(s[:, None] - near[None]).min(axis=1) <= RING_NEXT_M
        spacing = np.where(close, np.minimum(spacing, RING_NEXT_M), spacing)
    # How many spacings along the route each station is.
    count = np.concatenate([[0.0], np.cumsum(np.diff(s) / ((spacing[1:] + spacing[:-1]) / 2))])
    # Each lit stretch is cut at the arcs' lights: (first station, last, whether each is an arc's light).
    lit = np.concatenate([[False], p.lit, [False]])
    starts, ends = np.flatnonzero(lit[1:] & ~lit[:-1]), np.flatnonzero(lit[:-1] & ~lit[1:]) - 1
    for start, end in zip(starts, ends):
        cuts = [start, *(i for i in sorted(arcs) if start < i < end), end]
        for i, j in zip(cuts, cuts[1:]):
            first = 1.0 if i in arcs else 0.5
            total = float(count[j] - count[i])
            fit = 1.0
            if j in arcs:
                whole = first + max(math.ceil(total - first - FIT_SLACK), 0)
                fit = total / whole
            at = np.arange(first, total / fit - (0.5 if j in arcs else -1e-6)) * fit + count[i]
            for d in np.interp(at, count, s):
                k = min(int(np.searchsorted(s, d - 1e-6)), len(s) - 1)
                if not on_arc[k] and (not len(near) or np.abs(near - d).min() >= RING_APART_M):
                    out.append((float(s[k]), MAIN if p.main[k] else LOCAL, None))
    return sorted(out, key=lambda q: q[0])


def obstacles(meshes: Sequence[Mesh], frame: LocalFrame, prefixes: tuple = STANDING) -> np.ndarray:
    """The plan places (e, n) of everything standing beside the road (`prefixes`): its meshes' vertices."""
    pts = [np.asarray(m.positions, float) for m in meshes
           if m.renderable and m.name.startswith(prefixes) and m.material not in PAINT]
    if not pts:
        return np.zeros((0, 2))
    e, n, _ = frame.from_ac(np.concatenate(pts))
    return np.column_stack([e, n])


def power_poles(meshes: Sequence[Mesh], frame: LocalFrame) -> np.ndarray:
    """The timber power poles as drawn (`core.power`), a row each: the middle's e and n, and the top's height."""
    pts = [np.asarray(m.positions, float) for m in meshes if m.renderable and m.name.startswith("POWER_POLES")]
    if not pts:
        return np.zeros((0, 3))
    en = np.column_stack(frame.from_ac(np.concatenate(pts)))
    pairs = cKDTree(en[:, :2]).query_pairs(POLE_ARM_M, output_type="ndarray")
    count, label = connected_components(coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(en), len(en))),
                                        directed=False)
    out = []
    for k in range(count):
        own = en[label == k]
        foot = own[own[:, 2] <= own[:, 2].min() + 0.01]  # the shaft's lowest ring: the crossarm isn't in it
        out.append((*((foot[:, :2].min(axis=0) + foot[:, :2].max(axis=0)) / 2), own[:, 2].max()))
    return np.array(out)


def place(p: Plan, road: signals._Road, *, rings: Sequence[Ring] = (), standing=(), trunks=(), spawns=(),
          under=None, on_road=None, ground=None, mouths=None, indoors=None, parapets=None,
          poles=()) -> tuple[list[Light], int]:
    """The lights (module notes), and how many had no clear place. `rings`: the roundabouts to light
    (`rings_for`). `standing`, `trunks` and `spawns`: places (e, n) to keep CLEAR_M, TREE_CLEAR_M and SPAWN_CLEAR_M
    from; `under(e, n)`: whether a bridge stands over a place; `on_road(en)`: whether each of those places is on the
    road as built, any level of it; `ground(e, n)`: the built ground's height there, NaN off it; `mouths`: the
    ground of the side roads' and slip ramps' mouths, nose islands included, which the validator wants clear of columns
    (`junctions.mouth_area`, `ramps.mouth_area`): a real one may stand on a gore the road as built doesn't cover;
    `indoors(en)`: whether each of those places is in a building, where no column set back from the road goes;
    `parapets`: the stations where a bridge's parapet stands on each side ("L", "R": `bridges.masks`);
    `poles`: the power poles as drawn (`power_poles`)."""
    s = road.s
    if mouths is not None:
        shapely.prepare(mouths)
    keep = [(cKDTree(np.asarray(pts, float).reshape(-1, 2)), gap)
            for pts, gap in ((standing, CLEAR_M), (trunks, TREE_CLEAR_M), (spawns, SPAWN_CLEAR_M)) if len(pts)]
    poles = np.asarray(poles, float).reshape(-1, 3)
    pole_at = cKDTree(poles[:, :2]) if len(poles) else None
    out: list[Light] = []
    missed, turn = 0, "L"

    def about(e: float, n: float, r: float) -> np.ndarray:
        """The column's foot, `r` to each side of its middle."""
        return np.array([[e + a * r, n + b * r] for a in (-1, 0, 1) for b in (-1, 0, 1)])

    def at(on: signals._Road, i: int, side: str, kind: Kind, own=None) -> Light | None:
        e, n, h = on.place(i, side, VERGE_OFFSET_M) if own is None else own
        if any(tree.query((e, n))[0] < gap for tree, gap in keep):
            return None
        r = (kind.column_d + COLLIDER_OVER_M) / 2 + ROAD_CLEAR_M
        if on_road is not None and np.any(on_road(about(e, n, r))):
            return None
        if mouths is not None and shapely.dwithin(mouths, shapely.Point(e, n), r * math.sqrt(2.0)):
            return None
        return hung(on, i, side, kind, (e, n, h))

    def hung(on: signals._Road, i: int, side: str, kind: Kind, own) -> Light | None:
        """A light with its foot at `own`, unless a bridge stands over it."""
        e, n, h = own
        inward = on.left(i) * (-1.0 if side == "L" else 1.0)
        reach_m = kind.arm_m + kind.lantern[0]
        if under is not None and any(under(e + inward[0] * d, n + inward[1] * d) for d in (0.0, reach_m / 2, reach_m)):
            return None
        return Light(kind, side, i, e, n, h, inward)

    def on_ground(i: int, side: str, e: float, n: float) -> tuple[float, float, float]:
        h = float(ground(e, n)) if ground is not None else math.nan
        return float(e), float(n), h if math.isfinite(h) else road.place(i, side, VERGE_OFFSET_M)[2]

    def over_clear(i: int, side: str, kind: Kind, e: float, n: float, h: float) -> bool:
        """Whether a light's lantern, `h` the ground's height at its foot, is clear of what drives under it."""
        edge_m = road.half[side][i]
        outward = road.left(i) * (1.0 if side == "L" else -1.0)
        out_m = float((np.array([e, n]) - road.xy[i]) @ outward) - (kind.arm_m + kind.lantern[0])
        return (out_m > edge_m - LANTERN_OVER_M
                or h + kind.height_m - (road.z[i] - road.slope[side][i] * edge_m) >= LANTERN_CLEAR_M)

    def on_pole(row, kind: Kind) -> Light | None:
        """A mapped light on the power pole nearest its place, if one is drawn there on its side of the road."""
        if pole_at is None:
            return None
        far, k = pole_at.query(row[2:4])
        i, side = int(row[0]), "L" if row[1] > 0 else "R"
        if far > POLE_REACH_M or float(np.dot(poles[k, :2] - road.xy[i], road.left(i))) * row[1] <= 0:
            return None
        own = on_ground(i, side, *poles[k, :2])
        lower = replace(kind, height_m=min(kind.height_m, float(poles[k, 2]) - POLE_CLEAR_M - own[2]))
        if lower.height_m < HEIGHTS_M[0] or not over_clear(i, side, lower, *own):
            return None
        got = hung(road, i, side, lower, own)
        if got is not None:
            got.mapped = got.timber = got.on_power_pole = True
            got.shift_m = float(far)
        return got

    def back(on: signals._Road, i: int, side: str, kind: Kind) -> Light | None:
        """A light set back from where cars run wide or cut in: on the ground as built, its arm long enough for that."""
        e, n, h = on.place(i, side, VERGE_BACK_M, SET_BACK_M)
        if indoors is not None and np.any(indoors(about(e, n, (kind.column_d + COLLIDER_OVER_M) / 2 + ROAD_CLEAR_M))):
            return None
        built = float(ground(e, n)) if ground is not None else math.nan
        kerbed = on.kerbs is not None and on.kerbs.offset(side, i, 0.0) is not None
        arm = kind.arm_m + (SET_BACK_M - kerbs.POST_BEHIND_M if kerbed else VERGE_BACK_M - VERGE_OFFSET_M)
        longer = replace(kind, arm_m=next((a for a in ARMS_M if a >= arm - ARM_SHORT_M), ARMS_M[-1]))
        got = at(on, i, side, longer, (e, n, built if math.isfinite(built) else h))
        if got is not None:
            got.set_back = True
        return got

    def nearest(on: signals._Road, station: float, side: str, kind: Kind, free) -> Light | None:
        """The light nearest `station` on `side` where `free(i)`, up to MAX_SHIFT_M along."""
        i0, step = on.index(station), float(on.s[1] - on.s[0]) if len(on.s) > 1 else 1.0
        reach = int(MAX_SHIFT_M / step)
        for k in sorted(range(-reach, reach + 1), key=lambda k: (abs(k), k)):
            if 0 <= i0 + k < len(on.s) and free(i0 + k):
                wide = on is road and p.wide is not None and p.wide[side][i0 + k]
                got = (back if wide else at)(on, i0 + k, side, kind)
                if got is not None:
                    got.shift_m = k * step
                    return got
        return None

    def real(row) -> Light | None:
        """A mapped column at its own place, or as near it as is clear, up to COLUMN_NUDGE_M."""
        i, side = int(row[0]), "L" if row[1] > 0 else "R"
        height, arm = float(row[4]), max(float(row[5]), POST_TOP_ARM_M)
        kind = replace(MAIN if height >= MAIN_HEIGHT_M else LOCAL, height_m=height, arm_m=arm)
        timber = bool(row[6])
        if timber:
            got = on_pole(row, kind)
            if got is not None:
                return got
            kind = replace(kind, column_d=POLE_D)
        outward = road.left(i) * row[1]
        edge_m, edge_h = road.half[side][i], road.z[i] - road.slope[side][i] * road.half[side][i]

        if parapets is not None and parapets[side][i]:
            # Its foot, whichever way it's turned, clear of the kerb strip, which is drivable.
            foot = ((kind.column_d + COLLIDER_OVER_M) / 2 + ROAD_CLEAR_M) * math.sqrt(2.0)
            e, n = road.xy[i] + outward * (edge_m + bridges.KERB_M + max(bridges.PARAPET_W / 2, foot + 0.02))
            far, h = float(np.hypot(*(row[2:4] - (e, n)))), float(edge_h + bridges.KERB_RISE_M)
            got = at(road, i, side, kind, (float(e), float(n), h)) \
                if far <= COLUMN_NUDGE_M and over_clear(i, side, kind, e, n, h) else None
            if got is not None:
                got.mapped, got.timber, got.shift_m = True, timber, far
            return got
        steps = np.arange(-COLUMN_NUDGE_M, COLUMN_NUDGE_M + 0.1, 0.5)
        moves = sorted(((float(np.hypot(a, b)), a, b) for a in steps for b in steps if b >= 0), key=lambda m: m[0])
        for far, a, b in moves:
            if far > COLUMN_NUDGE_M:
                return None
            e, n = row[2:4] + road.tangent(i) * a + outward * b
            own = on_ground(i, side, e, n)
            got = at(road, i, side, kind, own) if over_clear(i, side, kind, *own) else None
            if got is not None:
                got.mapped, got.timber, got.shift_m = True, timber, far
                return got
        return None

    for row in p.columns:
        got = real(row)
        if got is None:
            missed += 1
        elif not out or min(math.hypot(q.e - got.e, q.n - got.n) for q in out) >= CLUSTER_M:
            out.append(got)
    for station, kind, only in due(s, p, rings):
        got = None
        for side in (only,) if only else (turn, "R" if turn == "L" else "L"):
            got = nearest(road, station, side, kind,
                          lambda i, side=side: p.free[side][i] and bool(p.main[i]) == (kind is MAIN))
            if got is not None:
                break
        if got is None:
            missed += 1
        else:
            out.append(got)
        if kind.alternate and only is None:
            turn = "R" if turn == "L" else "L"
    for ring in rings:
        rs = ring.road.s
        for d in _evenly(float(rs[-1] - rs[0])):
            others = np.array([(q.e, q.n) for q in out], float).reshape(-1, 2)

            def free(i: int) -> bool:
                here = ring.road.place(i, ring.side, VERGE_OFFSET_M)[:2]
                return ring.free[i] and (not len(others) or np.hypot(*(others - here).T).min() >= RING_LIGHTS_M)

            got = nearest(ring.road, float(rs[0] + d), ring.side, ring.kind, free)
            if got is None:
                missed += 1
                continue
            got.ring, got.ring_m = ring.id, float(rs[got.i] - rs[0])
            out.append(got)
    return out, missed


def atlas() -> signals.Atlas:
    """Galvanised steel, the lens (near white, so it reads as glass by day) and a weathered timber pole."""
    img = Image.new("RGB", (128, 32), (150, 154, 153))
    draw = ImageDraw.Draw(img)
    draw.rectangle([32, 0, 63, 31], fill=(226, 228, 222))
    draw.rectangle([64, 0, 127, 31], fill=TIMBER_RGB)
    return signals.Atlas(img, {"galv": (0.025, 0.1, 0.225, 0.9), "lens": (0.275, 0.1, 0.475, 0.9),
                               "timber": (0.55, 0.1, 0.95, 0.9)}, {})


def materials() -> dict[str, Material]:
    return {name: Material(name, TEXTURE, properties=dict(_MATT), night_diffuse=NIGHT_DIFFUSE.get(name))
            for name in (MATERIAL, *LENS.values())}


def build(lights: Sequence[Light], missed: int, frame: LocalFrame) -> Built:
    """The columns, arms, lanterns and lenses, and an invisible collider on each column."""
    b = signals._Builder(atlas(), (MATERIAL, *LENS.values()))
    for p in lights:
        k = p.kind
        length, width, depth = k.lantern
        inward = np.array([*p.inward, 0.0])
        top = p.h + k.height_m
        foot = np.array([p.e, p.n, top - ARM_RISE_M])
        if p.timber and not p.on_power_pole:
            b.prism(p.e, p.n, p.h - 0.3, top + POLE_OVER_M, k.column_d, cell="timber")
        elif not p.timber:
            b.prism(p.e, p.n, p.h - 0.3, top - ARM_RISE_M + ARM_D / 2, k.column_d)
        head = np.array([p.e, p.n, top]) + inward * k.arm_m
        b.beam(foot, head, ARM_D)
        middle = head + inward * length / 2
        b.box(middle, p.inward, width, depth, length, ("galv",) * 5)
        lens = middle - np.array([0.0, 0.0, (depth + LENS_DEPTH_M) / 2])
        b.box(lens, p.inward, width - 2 * LENS_INSET_M, LENS_DEPTH_M, length - 2 * LENS_INSET_M,
              ("lens", "lens", "lens", None, "lens"), (LENS[k.key],) * 6)
        if not p.on_power_pole:  # the power pole has its own
            b.collider(p.e, p.n, p.h - signals.COLLIDER_BELOW_M, p.h + signals.COLLIDER_TOP_M,
                       k.column_d + COLLIDER_OVER_M)
    meshes = b.meshes(frame, MESH_PREFIX) if lights else []
    stats = {"lights": len(lights), "no_clear_place": missed,
             **{key: sum(p.kind.key == key for p in lights) for key in KINDS},
             "moved": sum(p.shift_m != 0 for p in lights), "on_rings": sum(p.ring is not None for p in lights),
             "set_back": sum(p.set_back for p in lights),
             "mapped": sum(p.mapped for p in lights), "on_power_poles": sum(p.on_power_pole for p in lights),
             "on_timber_poles": sum(p.timber and not p.on_power_pole for p in lights),
             "vertices": int(sum(len(m.positions) for m in meshes))}
    return Built(meshes, list(lights), stats)


# =====================================================================================================================
# CSP
# =====================================================================================================================

def kinds_lit(names) -> list[Kind]:
    """The classes whose lens material is among `names`."""
    return [k for key, k in KINDS.items() if LENS[key] in names]


def light_series(kind: Kind) -> dict[str, str]:
    """The `[LIGHT_SERIES_...]` keys for one class: a downward spot per lens, at night only, without shadows."""
    return {"ACTIVE": "1", "DESCRIPTION": f"street lights, {kind.key} roads", "MATERIALS": LENS[kind.key],
            "CLUSTER_THRESHOLD": f"{CLUSTER_M:g}", "OFFSET": "0, -0.1, 0", "DIRECTION": "0, -1, 0",
            "SPOT": f"{SPOT_DEG}", "SPOT_SHARPNESS": "0.1", "RANGE": f"{kind.range_m:g}",
            "RANGE_GRADIENT_OFFSET": "0.1", "COLOR": kind.colour, "CONDITION": CONDITION,
            "FADE_AT": f"{FADE_AT_M:g}", "FADE_SMOOTH": f"{FADE_SMOOTH_M:g}", "SHADOWS": "0"}
