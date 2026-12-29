"""Traffic signals and street-name blades: phase 1 of the traffic lights research (answered 24 Nov 2026).

**Where the signals come from** (`find`, the route stage): OpenStreetMap's tagged nodes on the roads (the OSM index's
`road_nodes`, layout 4; the roads query's own nodes from Overpass in development). A node with
`highway=traffic_signals`, `crossing=traffic_signals` or `crossing:signals=yes` is a signal node. Those within
`SITE_GROUP_M` of each other are one site, as the research grouped them.
- A site is **at a junction** of the route when a route node where three or more road segments meet is within
  `JUNCTION_REACH_M` of one of its nodes: the one nearest the site's middle. Hobart maps a site two ways, a node per
  approach (with `traffic_signals:direction`) or one node at the junction, and both end up there.
- Otherwise it's **mid-block** (a pedestrian crossing) when one of its nodes is on the route itself.
- Left out (`skipped`): a site off the route (at the next junction along a side road), one on a roundabout, and one
  within `END_CLEAR_M` of the route's first or last point, where the grid, the pits and the end walls are.
- **Legs:** every road segment leaving the site's node, each with which way it runs (`heading`, outwards), whether
  traffic may drive in along it (`inbound`, from `oneway`), its lanes in that direction (`lanes`: `lanes`, or
  `lanes:forward`/`lanes:backward`, or half of `lanes` on a two-way road), whether it's the route before or after the
  site or a side road on the left or right, and whether a crossing is mapped on it (a crossing node within
  `LEG_CROSSING_M` of the site, within `LEG_ANGLE_DEG` of its line).

**What's drawn** (`build`, the mesh stage), after Tasmania's Specification 730 and standard drawings, adapted from
VicRoads, and Austroads' AGTM Part 10 (the research's 4a):
- **Corner posts:** "2T" posts, 114 mm galvanised tubes 3.5 m tall, `POST_OFFSET_M` beyond the road's edge on the
  verge (Spec 730: at least 0.5 m behind the kerb), or on a kerbed town stretch on the footpath, `kerbs.POST_BEHIND_M`
  behind the kerb face (`_Road.place`, `core.kerbs`). A junction has a post at each of its four
  corners: on each side of the route, just before and just after the side roads' mouths (`core.junctions.mouths`). A T
  junction's far side has its two posts opposite the side road's mouth. Every post keeps out of side roads', ramps',
  roundabouts' and driveways' mouths and off the route's bridges, as the furniture does: one due in one moves away from
  the junction to the first clear station, by at most `MAX_SHIFT_M`, or isn't put up.
- **Vehicle faces:** each approach (a leg traffic may drive in along) gets three: the primary on the near left post,
  the secondary on the far right and the tertiary on the far left (AGTM10 8.4.1-8.4.3), sharing posts as real sites
  do. Each is a three-aspect 200 mm lantern (red over amber over green) with type 3 visors on a black target board with
  a white border, its top `LANTERN_TOP_M` up (SD-101-202), facing back along the approach.
- **Mast arms** where an approach has `MAST_LANES` or more lanes (the research's Q4): its primary post is a
  `MAST_HEIGHT_M` column with an outreach from `MAST_ARMS_M` reaching over the second lane from the kerb, carrying a
  fourth face whose lantern clears the road by `MAST_CLEARANCE_M`.
- **Pedestrian lanterns and push buttons** on every leg (Q3): at both ends of a crosswalk across each leg, a
  two-aspect lantern (a red standing figure over a green walking one, our own simple figures) aimed at the far end,
  and a button at `BUTTON_M` on the side of the post away from the road (Spec 730 cl 730.14(h)). Where a site has
  crossings mapped, only the legs that have one; where it has none mapped, all of them.
- **Display** (Q1): out of normal service, as Australian signals show when they aren't controlling traffic: every
  vehicle face's amber flashes at 1 Hz, all in step, and the pedestrian lanterns are dark. The amber lenses are a
  material of their own, `AMBER_MATERIAL`, and `package.ext_config_ini` flashes it (`FLASH_*`). Red and green stay
  unlit.
- **Cycling lights** (phase 3, Q2), only for a job with `signals: cycling`: each junction's legs fall in two phase
  groups (`phase_groups`) that take turns, green, amber, all red (`cycle_state`), and the pedestrian lanterns walk
  with the traffic beside them. Every lens and figure goes in a lens mesh of its start slot, group and colour
  (`lens_key`, on `LENS_MATERIAL`), and a track Lua script lights them (`cycle_script`). The posts, faces and
  everything else are as in the flashing build.
- **Collision:** every signal post is solid (Q5), an invisible box round it from a metre below the verge to
  `COLLIDER_TOP_M` (`1WALL_SIGNAL_k`). Lanterns, boards, arms and blades are visual only, and so is a blade's own post:
  it's a thin tube that a real car knocks over, but as a solid box it stopped cars dead (docs/ac-format.md).

**Street-name blades** at every junction of two differently named roads (`blades_for`), from `junctions.json` and the
route's own names either side: black lettering on white, both faces, one blade per name, each along the road it
names, on two corner posts. Diagonal corners at a crossroads, the side road's two corners at a T, and where the route
turns (`TURN_DEG`) the corner on the outside of the turn. At a signalised junction they go on top of the signal post
at that corner. The names are OSM's, the street type abbreviated as blades have it (`abbreviate`), in `BLADE_CASE`.
The lettering is Overpass (`core.lettering`), drawn here into the atlas; nothing is traced from a standard's drawing.

**Materials** (one atlas, `atlas`): `MATERIAL` for the posts, housings, visors, buttons, the boards' backs and the
unlit lenses and figures; `RETRO_MATERIAL` for the boards' faces and the blades, which CSP brightens at night as it
does the speed signs (`NIGHT_DIFFUSE`); `AMBER_MATERIAL` for the amber lenses. None has specular on its lettered or
bordered faces (`KN5_PROPERTIES`): the night washout lesson of the closures' signs.

Sizes the sources don't give are marked as estimates.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from mapcreator.core import kerbs as kerbs_core
from mapcreator.core import furniture, lettering
from mapcreator.core.centreline import cumulative
from mapcreator.core.scene import MAX_VERTICES, Z_SIGN, LocalFrame, Mesh

FORMAT_VERSION = 1

# -- finding the sites (route stage) --------------------------------------------------------------------------------
SITE_GROUP_M = 40.0  # signal nodes this near each other are one site (the research's `analyse.py`)
JUNCTION_REACH_M = 45.0  # a site is at a junction whose node is this near one of its signal nodes (likewise)
ON_ROUTE_M = 1.0  # a mid-block site's node is on the route
END_CLEAR_M = 70.0  # no site, and no blade, this near the route's ends: the grid, pits and hot-lap start, the end walls
LEG_CROSSING_M = 30.0  # a crossing node this near the site's node, along a leg, is that leg's crossing
LEG_ANGLE_DEG = 35.0
STOP_LINE_M = 40.0  # a signal node on an inbound leg this near the site's node is that approach's stop line

# -- drawing (mesh stage) --------------------------------------------------------------------------------------------
POST_OFFSET_M = 0.75  # beyond the road's edge: Spec 730's "at least 500 mm behind the kerb face"; Austroads 0.6-1 m
POST_GAP_M = 0.5  # beyond the side road's mouth
MAX_SHIFT_M = 15.0  # how far a post may move away from the junction to stand clear of another mouth
CORNER_REACH_M = 25.0  # a corner is never further than this from its junction, before such a move
# A driveway's or service way's mouth longer than this along the route is a way running beside it (a lay-by, a bus
# lane), not a mouth: it doesn't keep a junction's corner posts away (the mesh stage leaves it out of their mask).
ALONGSIDE_MOUTH_M = 30.0
JUNCTION_HALF_M = 10.0  # a junction with no side road in junctions.json: its corners this far either side (estimate)
CROSSWALK_HALF_M = 3.0  # a mid-block crossing's posts stand this far either side of its node (estimate)
POST_D = 0.114  # 100 NB tube (Spec 730 cl 730.04)
POST_TOP_M = 3.5  # a 2T post's top above the footpath (3.38 m plus its cap; estimate from SD-101-005)
POST_SIDES = 8
# A vehicle lantern: three 200 mm aspects (below 80 km/h, so every one in a town) in a housing, on a target board.
LANTERN_TOP_M = 3.40  # read off SD-101-202
LANTERN = (0.30, 0.80, 0.22)  # housing width, height, depth (estimate)
BOARD = (0.56, 0.96, 0.02)  # target board width, height, thickness (estimate)
BOARD_GAP_M = 0.005
ASPECT_M = 0.20
VISOR_M = 0.16  # how far a type 3 visor reaches forward (estimate)
BRACKET_M = 0.20  # a lantern's back stands this far from the post's axis
PED_TOP_M = 3.12  # a pedestrian lantern's top (SD-101-202)
PED = (0.30, 0.56, 0.18)
BUTTON_M = 0.9  # the push button's centre above the footpath (Spec 730 cl 730.14(h))
BUTTON = (0.09, 0.17, 0.07)
MAST_LANES = 3  # an approach with this many lanes or more gets a mast arm (Q4)
MAST_HEIGHT_M = 6.6  # the column (estimate: the lantern under the arm clears the road by MAST_CLEARANCE_M)
MAST_D = 0.22
MAST_ARMS_M = (2.5, 3.7, 5.5)  # the outreaches SD-101-010 and SD-101-011 give
MAST_CLEARANCE_M = 5.5
LANE_W_M = 3.2  # to reach over the second lane from the kerb (AGTM10 8.4.6)
ARM_D = 0.14
COLLIDER_W = 0.16  # each post's box collider, square (a mast's: MAST_D + 0.04)
COLLIDER_TOP_M = 2.5
COLLIDER_BELOW_M = 1.0
VERGE_FALL = 0.06  # as `furniture`

# -- street-name blades --------------------------------------------------------------------------------------------
BLADE_H = 0.15  # one name on a 150 mm blade (the ACT's MIS 12, Table 12-5)
BLADE_LETTER_M = 0.10  # its letters
BLADE_MIN_M, BLADE_MAX_M = 0.5, 1.2  # MIS 12: Series C where D would take a blade over 1.2 m
BLADE_THICK = 0.02
BLADE_POST_D = 0.06
BLADE_OFFSET_M = 1.0  # a blade post's place beyond the road's edge, where there's no signal post
BLADE_TOPS_M = (2.95, 2.75, 2.55)  # the blades' tops on their own post, the first name's highest
SIGNAL_BLADE_TOPS_M = (3.95, 3.75, 3.55)  # on a signal post, carried up above its lanterns
TURN_DEG = 30.0  # the route turns at a junction by this much or more
# A side road leaving closer than this to the road ahead or behind (`off_mainline_deg`) gives no blade: a divided
# road's other carriageway, or a lane beside it (Hobart's "Macquarie Street Bus Contra-Lane").
BLADE_MIN_ANGLE_DEG = 35.0
BLADE_SAME_M = 40.0  # two named junctions this close with the same names (a divided side road's two arms): blades once
# The blades' case: "mixed" (as OSM writes the name, "Macquarie St") or "upper" ("MACQUARIE ST"). Mixed until the
# maintainer's own photos of Hobart's blades confirm it (Q6).
BLADE_CASE = "mixed"
# Street types abbreviated on the blades, as Australia Post and AS 4819 abbreviate them (an estimate of what Hobart's
# blades carry: Q6). Only the last word, and never the name's only word or one after "The".
ABBREVIATIONS = {
    "Street": "St", "Road": "Rd", "Avenue": "Ave", "Highway": "Hwy", "Drive": "Dr", "Place": "Pl", "Court": "Ct",
    "Crescent": "Cres", "Parade": "Pde", "Terrace": "Tce", "Close": "Cl", "Grove": "Gr", "Circuit": "Cct",
    "Boulevard": "Bvd", "Esplanade": "Esp", "Square": "Sq",
}

MATERIAL = "signal"
RETRO_MATERIAL = "signal_retro"
AMBER_MATERIAL = "signal_amber"
# Cycling lights only (`signals: cycling`): every lens and pedestrian figure, each lens mesh given its own copy of it in
# game by the track script (`cycle_script`).
LENS_MATERIAL = "signal_lens"
TEXTURE = "signals"
# The KN5's values by day. No specular on the boards' faces and the blades (their border and lettering), nor on the
# housings: AC adds the specular term on top of the texture, so the headlights lit black legends grey (the closures'
# lesson, `closures.KN5_PROPERTIES`).
KN5_PROPERTIES = {
    MATERIAL: {"ksAmbient": 0.4, "ksDiffuse": 0.6, "ksSpecular": 0.0, "ksSpecularEXP": 10.0},
    RETRO_MATERIAL: {"ksAmbient": 0.4, "ksDiffuse": 0.6, "ksSpecular": 0.0, "ksSpecularEXP": 10.0},
    AMBER_MATERIAL: {"ksAmbient": 0.4, "ksDiffuse": 0.6, "ksSpecular": 0.0, "ksSpecularEXP": 10.0},
    LENS_MATERIAL: {"ksAmbient": 0.4, "ksDiffuse": 0.6, "ksSpecular": 0.0, "ksSpecularEXP": 10.0},
}
# ksDiffuse at night: the boards' white border and the blades as the speed signs' faces (`furniture.NIGHT_DIFFUSE`).
NIGHT_DIFFUSE = {RETRO_MATERIAL: furniture.SIGN_FACE_NIGHT}
# The flashing amber (Q1): Austroads' "flashing yellow at a rate of 1 hertz with equal 'on' and 'off' times" (AGTM10
# 8.3.9), as CSP's own track configs flash "blinking yellow traffic lights" (`config/tracks/leipzig_stadtpark.ini`,
# CONDITION_2 TRAFFICLIGHTSOFF, and `pudsey.ini`, in acc-extension-config): a condition of INPUT=ONE with FLASHING_*
# keys, and a material adjustment of ksEmissive under it. Synced, so every junction flashes in step (a phase offset
# exists only for lights, not material adjustments). The colour and strength are an estimate, to tune in game:
# pudsey's yellow is 250, 250, 0 at 0.025.
FLASH_CONDITION = "SIGNALS_FLASHING"
FLASH_FREQUENCY_HZ = 1.0
FLASH_SMOOTHNESS = 0.1
FLASH_EMISSIVE = "255, 150, 0, 0.025"


def flash_condition() -> dict[str, str]:
    """The flashing condition's keys for `package.ext_config_ini` (as leipzig_stadtpark.ini's CONDITION_2 has them)."""
    return {"NAME": FLASH_CONDITION, "INPUT": "ONE", "FLASHING_FREQUENCY": f"{FLASH_FREQUENCY_HZ:g}",
            "FLASHING_SMOOTHNESS": f"{FLASH_SMOOTHNESS:g}", "FLASHING_SKIP_OFF_STATE": "0",
            "FLASHING_NOISE_AMPLITUDE": "0", "FLASHING_MIN_VALUE": "0.0", "FLASHING_SYNCED": "1"}


# -- cycling lights (phase 3, the job's `signals: cycling`) -----------------------------------------------------------
# Each junction's legs fall in two phase groups (`phase_groups`), and a track Lua script (`cycle_script`) runs them in
# turn: group A green, amber, all red, then group B the same (the research's phase 3; the timings are generic
# estimates, not a real controller's). AC's AI doesn't see them and drives through a red.
CYCLE_GREEN_S = 30.0
CYCLE_AMBER_S = 4.0
CYCLE_ALL_RED_S = 2.0
CYCLE_PHASE_S = CYCLE_GREEN_S + CYCLE_AMBER_S + CYCLE_ALL_RED_S
CYCLE_S = 2 * CYCLE_PHASE_S
# The pedestrian lanterns walk with the vehicles moving beside them (the group not crossing their crosswalk): the green
# figure for the first part of that green, then the red figure flashing at 1 Hz until the amber (the clearance, about
# a 15 m crossing at 1.2 m/s: estimate), and steady red the rest of the cycle.
PED_CLEAR_S = 12.0
PED_WALK_S = CYCLE_GREEN_S - PED_CLEAR_S
# A leg within this of the route's own line through a junction goes in group A, the rest in B (`phase_groups`).
GROUP_AXIS_DEG = 20.0
# Each junction's cycle starts when traffic leaving the previous one on a green would arrive at this speed (a green
# wave for the forward layout), rounded to one of CYCLE_SLOTS starts: the junctions that start together share their
# lens meshes, so the draw calls stay at most CYCLE_SLOTS x 2 groups x 5 colours however long the route.
GREEN_WAVE_KMH = 50.0
CYCLE_SLOTS = 6
CYCLE_SLOT_S = CYCLE_S / CYCLE_SLOTS
LENS_PREFIX = "SIGNAL_LENS_"
# The colours a lens mesh can be, and each one's ksEmissive when lit: the flashing amber's (FLASH_EMISSIVE, 0.025 of
# 255) for amber, and red and green at the same strength. CM's re-implementation of ksPerPixel multiplies ksEmissive
# by the texture (`ac-format.md`, "Specular, added untextured"); if CSP does too, the lenses' colours in the atlas set
# the hue as well. Estimates, to tune in game (`docs/known-issues.md`).
LENS_COLOURS = ("RED", "AMBER", "GREEN", "PED_RED", "PED_GREEN")
CYCLE_EMISSIVE = {"RED": (6.375, 0.5, 0.0), "AMBER": (6.375, 3.75, 0.0), "GREEN": (0.25, 6.375, 4.25),
                  "PED_RED": (6.375, 0.5, 0.0), "PED_GREEN": (0.25, 6.375, 4.25)}
SCRIPT_FILE = "signals.lua"  # next to ext_config.ini, loaded by its `[SCRIPT_...]` section
LENS_KEY = "lens:"  # a `_Builder` part that is a cycling lens mesh, not a material


def lens_key(slot: int, group: str, colour: str) -> str:
    """The `_Builder` part of the lenses of one colour in one group of the junctions starting in `slot`; its meshes
    are `SIGNAL_LENS_<slot><group>_<colour>_<k>` (`_Builder.meshes`)."""
    return f"{LENS_KEY}{slot}{group}_{colour}"


def cycle_slot(station_m: float) -> int:
    """The start slot of a junction `station_m` along the route (GREEN_WAVE_KMH)."""
    return int(round(station_m / (GREEN_WAVE_KMH / 3.6) / CYCLE_SLOT_S)) % CYCLE_SLOTS


def cycle_state(t: float, group: str) -> tuple[str, float]:
    """What a group shows `t` seconds into its junction's cycle: ("GREEN" | "AMBER" | "RED", seconds into its own
    phase). Group A's green starts at 0, B's at CYCLE_PHASE_S. `cycle_script`'s Lua does the same."""
    x = (t - (0.0 if group == "A" else CYCLE_PHASE_S)) % CYCLE_S
    if x < CYCLE_GREEN_S:
        return "GREEN", x
    if x < CYCLE_GREEN_S + CYCLE_AMBER_S:
        return "AMBER", x
    return "RED", x


def lens_lit(colour: str, t: float, group: str) -> bool:
    """Whether a lens of `colour` in `group` is lit `t` seconds into its junction's cycle (the Lua's `lit`)."""
    state, x = cycle_state(t, group)
    if colour in ("RED", "AMBER", "GREEN"):
        return state == colour
    walking = state == "GREEN" and x < PED_WALK_S
    if colour == "PED_GREEN":
        return walking
    if walking:
        return False
    return (x % 1.0) < 0.5 if state == "GREEN" else True  # flashing in the clearance, steady after


# =====================================================================================================================
# Finding the sites
# =====================================================================================================================

def is_signal(tags: dict) -> bool:
    return (tags.get("highway") == "traffic_signals" or tags.get("crossing") == "traffic_signals"
            or tags.get("crossing:signals") == "yes")


def is_crossing(tags: dict) -> bool:
    return tags.get("highway") == "crossing" or tags.get("crossing") not in (None, "no")


def _int(value) -> int | None:
    try:
        n = int(str(value).split(";")[0].strip())
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def is_one_way(tags: dict) -> bool:
    return tags.get("oneway") in ("yes", "true", "1", "-1") or tags.get("junction") in ("roundabout", "circular")


def lanes_in(tags: dict, along_way: bool) -> int | None:
    """Lanes for traffic driving along the way (`along_way`) or against it, from `lanes`, `lanes:forward` and
    `lanes:backward`: all of `lanes` on a one-way road, half of them on a two-way one."""
    if is_one_way(tags):
        return _int(tags.get("lanes"))
    own = _int(tags.get("lanes:forward" if along_way else "lanes:backward"))
    if own is not None:
        return own
    total = _int(tags.get("lanes"))
    return max(total // 2, 1) if total is not None else None


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    n = float(np.hypot(*v))
    return v / n if n > 1e-9 else np.array([1.0, 0.0])


def _angle(a, b) -> float:
    """The angle between two directions, degrees."""
    a, b = _unit(a), _unit(b)
    return math.degrees(math.acos(float(np.clip(a @ b, -1.0, 1.0))))


def find(g, route_xy: np.ndarray, nodes: Sequence[dict], *, to_lonlat=None) -> dict:
    """The signal sites along the route, from the graph it was routed on (`osm_graph.RoadGraph`), its polyline and the
    tagged road nodes (each `{"id", "xy", "tags"}`, xy in the graph's CRS). Returns `{"version", "rule", "sites",
    "skipped"}` for `signals.json` (docs/ac-format.md)."""
    route_xy = np.asarray(route_xy, float)
    s_route = cumulative(route_xy)
    length = float(s_route[-1])
    line = shapely.LineString(route_xy)
    rule = {"site_group_m": SITE_GROUP_M, "junction_reach_m": JUNCTION_REACH_M, "end_clear_m": END_CLEAR_M,
            "leg_crossing_m": LEG_CROSSING_M, "leg_angle_deg": LEG_ANGLE_DEG, "stop_line_m": STOP_LINE_M}
    out = {"version": FORMAT_VERSION, "rule": rule, "sites": [], "skipped": []}
    by_id = {int(n["id"]): n for n in nodes}
    signals = [n for n in nodes if is_signal(n.get("tags") or {})]
    if not signals or len(route_xy) < 2:
        return out
    sxy = np.array([n["xy"] for n in signals], float)
    near = shapely.distance(line, shapely.points(sxy)) <= JUNCTION_REACH_M
    signals, sxy = [n for n, k in zip(signals, near) if k], sxy[near]
    if not signals:
        return out
    # Groups: single linkage within SITE_GROUP_M.
    pairs = cKDTree(sxy).query_pairs(SITE_GROUP_M, output_type="ndarray")
    n = len(signals)
    adj = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)) if len(pairs) else \
        coo_matrix((n, n))
    _, label = connected_components(adj, directed=False)

    # The route's nodes: its vertices that are graph nodes (a spliced waypoint isn't one), and where three or more road
    # segments meet.
    tree = cKDTree(g.xy)
    d, gi = tree.query(route_xy)
    on_node = d < 0.01
    degree = np.bincount(np.concatenate([g.seg_a, g.seg_b]), minlength=len(g.xy))
    ring_nodes = {int(x) for w, a, b in zip(g.seg_way, g.seg_a, g.seg_b)
                  if (g.ways[w]["tags"] or {}).get("junction") in ("roundabout", "circular") for x in (a, b)}
    route_k = np.flatnonzero(on_node)
    junction_k = route_k[degree[gi[route_k]] >= 3]

    crossings = [m for m in nodes if is_crossing(m.get("tags") or {})]
    cxy = np.array([m["xy"] for m in crossings], float).reshape(-1, 2)
    used: dict[int, dict] = {}
    for grp in range(int(label.max()) + 1):
        members = [signals[i] for i in np.flatnonzero(label == grp)]
        mxy = np.array([m["xy"] for m in members], float)
        ids = sorted(int(m["id"]) for m in members)
        centre = mxy.mean(axis=0)
        k, kind = None, None
        if len(junction_k):
            jd = np.min(np.hypot(*(route_xy[junction_k][:, None, :] - mxy[None]).transpose(2, 0, 1)), axis=1)
            ok = junction_k[jd <= JUNCTION_REACH_M]
            if len(ok):
                k = int(ok[np.argmin(np.hypot(*(route_xy[ok] - centre).T))])
                kind = "junction"
        if k is None:
            # Mid-block: a signal node that is one of the route's own nodes.
            ids_on = [int(m["id"]) for m in members]
            on_route = [kk for kk in route_k if int(g.osm_node[gi[kk]]) in ids_on]
            if on_route:
                k, kind = int(on_route[0]), "mid_block"
        if k is None:
            out["skipped"].append({"signals": ids, "reason": "off_route"})
            continue
        node = int(gi[k])
        at = float(s_route[k])
        if node in ring_nodes:
            out["skipped"].append({"signals": ids, "node": int(g.osm_node[node]), "reason": "roundabout"})
            continue
        if at < END_CLEAR_M or length - at < END_CLEAR_M:
            out["skipped"].append({"signals": ids, "node": int(g.osm_node[node]), "reason": "route_end"})
            continue
        if node in used:  # two groups at one junction (a divided road's): one site
            used[node]["signals"] = sorted(set(used[node]["signals"]) | set(ids))
            continue
        site = {"node": int(g.osm_node[node]), "kind": kind, "at_m": round(at, 2),
                "xy": [round(float(v), 2) for v in g.xy[node]], "signals": ids}
        if to_lonlat is not None:
            lon, lat = to_lonlat.transform(*g.xy[node])
            site["lonlat"] = [round(float(lon), 7), round(float(lat), 7)]
        site["legs"] = _legs(g, node, route_xy, k)
        _crossings_on_legs(site, g.xy[node], crossings, cxy)
        _stop_lines(site, g.xy[node], members, by_id)
        used[node] = site
    out["sites"] = sorted(used.values(), key=lambda st: st["at_m"])
    for i, st in enumerate(out["sites"]):
        st["id"] = i
    return out


def _legs(g, node: int, route_xy: np.ndarray, k: int) -> list[dict]:
    """Every road segment leaving `node`, as a leg (module docstring)."""
    here = g.xy[node]
    before = _unit(route_xy[k - 1] - route_xy[k]) if k > 0 else None
    after = _unit(route_xy[k + 1] - route_xy[k]) if k + 1 < len(route_xy) else None
    ahead = _unit((after if after is not None else -before) - (before if before is not None else -after))
    legs = []
    for j in np.flatnonzero((g.seg_a == node) | (g.seg_b == node)):
        out_end = int(g.seg_b[j]) if int(g.seg_a[j]) == node else int(g.seg_a[j])
        vec = _unit(g.xy[out_end] - here)
        inbound_along_way = int(g.seg_b[j]) == node  # driving in along the way's own direction
        inbound = bool(g.seg_fwd[j]) if inbound_along_way else bool(g.seg_rev[j])
        tags = g.ways[int(g.seg_way[j])]["tags"] or {}
        route = None
        if before is not None and _angle(vec, before) < 2.0:
            route = "before"
        elif after is not None and _angle(vec, after) < 2.0:
            route = "after"
        side = None
        if route is None:
            side = "L" if ahead[0] * vec[1] - ahead[1] * vec[0] > 0 else "R"
        legs.append({"way_id": int(g.ways[int(g.seg_way[j])]["id"]), "highway": tags.get("highway"),
                     "name": tags.get("name"), "route": route, "side": side,
                     "heading": round(math.atan2(vec[1], vec[0]), 4), "inbound": inbound,
                     "outbound": bool(g.seg_rev[j]) if inbound_along_way else bool(g.seg_fwd[j]),
                     "lanes": lanes_in(tags, inbound_along_way), "crossing": False, "crossing_m": None,
                     "stop_m": None})
    return legs


def _leg_for(site: dict, v: np.ndarray) -> dict | None:
    best, angle = None, LEG_ANGLE_DEG
    for leg in site["legs"]:
        a = _angle(v, (math.cos(leg["heading"]), math.sin(leg["heading"])))
        if a < angle:
            best, angle = leg, a
    return best


def _crossings_on_legs(site: dict, here: np.ndarray, crossings: list[dict], cxy: np.ndarray) -> None:
    site["crossings"] = []
    if not len(cxy):
        site["crossings_mapped"] = False
        return
    d = np.hypot(*(cxy - here).T)
    for m, dist, p in zip(crossings, d, cxy):
        if dist > LEG_CROSSING_M or dist < 0.5:
            continue
        leg = _leg_for(site, p - here)
        if leg is not None:
            leg["crossing"] = True
            if leg["crossing_m"] is None or dist < leg["crossing_m"]:
                leg["crossing_m"] = round(float(dist), 2)
            site["crossings"].append(int(m["id"]))
    site["crossings"].sort()
    site["crossings_mapped"] = bool(site["crossings"])


def _stop_lines(site: dict, here: np.ndarray, members: list[dict], by_id: dict) -> None:
    """Each inbound leg's stop line: the nearest signal node on it within STOP_LINE_M of the site's node."""
    for m in members:
        p = np.asarray(m["xy"], float)
        dist = float(np.hypot(*(p - here)))
        if dist < 0.5 or dist > STOP_LINE_M:
            continue
        leg = _leg_for(site, p - here)
        if leg is not None and leg["inbound"] and (leg["stop_m"] is None or dist < leg["stop_m"]):
            leg["stop_m"] = round(dist, 2)


def pedestrian_legs(site: dict) -> list[dict]:
    """The legs that get pedestrian lanterns and buttons (Q3): those with a crossing mapped, where the site has any
    mapped; every leg where it has none."""
    if site.get("crossings_mapped"):
        return [leg for leg in site["legs"] if leg.get("crossing")]
    return list(site["legs"])


def phase_groups(site: dict) -> list[str]:
    """Each leg's phase group for cycling lights, "A" or "B", in the order of `site["legs"]`, from the junction's own
    geometry (the legs' headings): the route's road through the site is A, everything crossing or joining it B.
    - The line is the route's own approach from before the site (the forward layout's; its leg after, if it has none
      before). Every leg within GROUP_AXIS_DEG of that line, either way, is A: the opposite approach on the same road,
      and a divided road's other carriageway beside it. The rest are B. A crossroads: the route's road A, the side
      road B, so opposite approaches share a group. A T: the road through it A and the stem B, or the stem A and the
      road across B where the route comes up the stem.
    - Measured against the route's own line, not the junction's most nearly opposite pair of legs: in a fork, or where
      one road merges into another at a shallow angle (Campbell Street into Davey Street in Hobart, 28 degrees), the
      most opposite pair can be two different streets, and traffic crossing the route's would show green with it.
    - A fifth or sixth leg is A only if it runs within GROUP_AXIS_DEG of the route's line, otherwise B with the side
      roads. A real five-way site gives it a third phase; two phases are the simplification, so B's approaches can
      cross each other (they never cross A's).
    - A mid-block crossing's legs are all A: B is the pedestrians' phase, with every vehicle face red."""
    legs = site["legs"]
    if site.get("kind") == "mid_block" or len(legs) < 2:
        return ["A"] * len(legs)
    ref = next((leg for leg in legs if leg.get("route") == "before"),
               next((leg for leg in legs if leg.get("route") == "after"), legs[0]))
    line = (math.cos(float(ref["heading"])), math.sin(float(ref["heading"])))
    groups = []
    for leg in legs:
        a = _angle((math.cos(float(leg["heading"])), math.sin(float(leg["heading"]))), line)
        groups.append("A" if min(a, 180.0 - a) <= GROUP_AXIS_DEG + 1e-9 else "B")
    return groups


# =====================================================================================================================
# Street-name blades
# =====================================================================================================================

def abbreviate(name: str) -> str:
    """A name as a blade carries it: its street type abbreviated (`ABBREVIATIONS`), in `BLADE_CASE`."""
    words = name.split()
    if len(words) >= 2 and words[-1] in ABBREVIATIONS and words[-2] != "The":
        words[-1] = ABBREVIATIONS[words[-1]]
    text = " ".join(words)
    return text.upper() if BLADE_CASE == "upper" else text


@dataclass
class BladeSite:
    """A junction whose roads have two names or more: where, which names, which way each runs, and its corners."""

    node: int
    station_m: float
    names: list[tuple[str, float]]  # (name as OSM has it, its road's heading at the junction, radians)
    corners: list[tuple[str, str]]  # (side, "before" or "after")


def blades_for(junctions: Sequence[dict], s: np.ndarray, xy: np.ndarray, heading: np.ndarray,
               run_index: np.ndarray, runs: Sequence[dict], station_of) -> list[BladeSite]:
    """The named junctions along the route (module docstring): each junction node with two names or more among the
    route's own either side of it and its side roads'. `station_of(j)` is a junction's station on the centreline."""
    s = np.asarray(s, float)
    groups: dict[int, list[dict]] = {}
    for j in junctions:
        groups.setdefault(int(j["node"]), []).append(j)
    out = []
    for node, js in groups.items():
        at = float(np.mean([station_of(j) for j in js]))
        if at < float(s[0]) + END_CLEAR_M or float(s[-1]) - at < END_CLEAR_M:
            continue
        i0 = int(np.clip(np.searchsorted(s, at - 15.0), 0, len(s) - 1))
        i1 = int(np.clip(np.searchsorted(s, at + 15.0), 0, len(s) - 1))
        names: list[tuple[str, float]] = []

        def add(name, h):
            if name and name not in [n for n, _ in names]:
                names.append((name, float(h)))

        add((runs[int(run_index[i0])].get("tags") or {}).get("name"), heading[i0])
        add((runs[int(run_index[i1])].get("tags") or {}).get("name"), heading[i1])
        ia = int(np.clip(np.searchsorted(s, at), 0, len(s) - 1))
        for j in js:
            if float(j.get("off_mainline_deg", 90.0)) >= BLADE_MIN_ANGLE_DEG:
                add(j.get("name"), heading[ia] + math.radians(float(j.get("angle_deg") or 90.0)))
        if len(names) < 2:
            continue
        if any(abs(o.station_m - at) <= BLADE_SAME_M and {n for n, _ in o.names} == {n for n, _ in names} for o in out):
            continue
        sides = sorted({"L" if j["side"] == "left" else "R" for j in js})
        if len(sides) == 2:
            corners = [("L", "before"), ("R", "after")]
        else:
            corners = [(sides[0], "before"), (sides[0], "after")]
        turn = float(np.mean([float(j.get("route_turn_deg") or 0.0) for j in js]))
        if abs(turn) >= TURN_DEG:
            outside = "R" if turn > 0 else "L"  # turning left, the outside is on the right
            if (outside, "after") not in corners:
                corners = [(outside, "after"), corners[0] if corners[0][0] != outside else corners[1]]
        out.append(BladeSite(node, at, names, corners))
    return sorted(out, key=lambda b: b.station_m)


# =====================================================================================================================
# The texture
# =====================================================================================================================

CELL = 64
ATLAS_W = 512
BLADE_CELL = (ATLAS_W, CELL)  # one name per row, its ink from the left
BLACK, WHITE = (12, 12, 12), (246, 246, 242)


@dataclass
class Atlas:
    image: Image.Image
    cells: dict  # name -> (u0, v0, u1, v1)
    blade_m: dict  # blade text -> its blade's length, metres


def _figure(d: ImageDraw.ImageDraw, box, walking: bool, colour) -> None:
    """Our own simple pedestrian figure: a head and a body, standing (arms at the side) or striding."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    cx = (x0 + x1) / 2
    r = 0.09 * h
    d.ellipse([cx - r, y0 + 0.08 * h, cx + r, y0 + 0.08 * h + 2 * r], fill=colour)
    t = max(int(0.09 * w), 2)
    top, hip, foot = y0 + 0.3 * h, y0 + 0.62 * h, y0 + 0.92 * h
    if walking:
        d.line([(cx, top), (cx - 0.02 * w, hip)], fill=colour, width=t + 2)
        d.line([(cx - 0.02 * w, hip), (cx - 0.2 * w, foot)], fill=colour, width=t)
        d.line([(cx - 0.02 * w, hip), (cx + 0.2 * w, foot)], fill=colour, width=t)
        d.line([(cx, top + 0.04 * h), (cx - 0.18 * w, hip - 0.04 * h)], fill=colour, width=t)
        d.line([(cx, top + 0.04 * h), (cx + 0.18 * w, hip - 0.08 * h)], fill=colour, width=t)
    else:
        d.rectangle([cx - 0.1 * w, top, cx + 0.1 * w, hip], fill=colour)
        d.line([(cx - 0.05 * w, hip), (cx - 0.07 * w, foot)], fill=colour, width=t)
        d.line([(cx + 0.05 * w, hip), (cx + 0.07 * w, foot)], fill=colour, width=t)
        d.line([(cx - 0.12 * w, top + 0.02 * h), (cx - 0.16 * w, hip)], fill=colour, width=t)
        d.line([(cx + 0.12 * w, top + 0.02 * h), (cx + 0.16 * w, hip)], fill=colour, width=t)


def atlas(blade_texts: Sequence[str], blade=(WHITE, BLACK)) -> Atlas:
    """Every face the signals and blades need, in one texture: galvanised steel, the black housing, the target board
    (black with a white border), the lenses (dark: unlit), the pedestrian figures, the button and one row per blade. `blade`: a blade's
    colour and its letters'."""
    texts = list(dict.fromkeys(blade_texts))
    rows = 2 + len(texts)
    img = Image.new("RGB", (ATLAS_W, rows * CELL), (40, 40, 40))
    d = ImageDraw.Draw(img)
    cells: dict = {}

    def cell(name, col, row, w=1, h=1):
        x0, y0 = col * CELL, row * CELL
        x1, y1 = x0 + w * CELL, y0 + h * CELL
        cells[name] = (x0 / img.width, y0 / img.height, x1 / img.width, y1 / img.height)
        return x0, y0, x1, y1

    x0, y0, x1, y1 = cell("galv", 0, 0)
    d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(156, 160, 158))
    x0, y0, x1, y1 = cell("black", 1, 0)
    d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(22, 22, 22))
    x0, y0, x1, y1 = cell("board", 2, 0, 1, 2)  # 0.56 x 0.96 m: a cell's width, two tall
    d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=WHITE)
    border = max(int(0.07 / BOARD[0] * CELL), 3)  # a white border of about 70 mm (estimate)
    d.rectangle([x0 + border, y0 + border, x1 - 1 - border, y1 - 1 - border], fill=BLACK)
    x0, y0, x1, y1 = cell("board_back", 3, 0)
    d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(120, 122, 120))
    for name, col, colour in (("lens_red", 4, (70, 8, 8)), ("lens_green", 5, (6, 52, 34)),
                              ("lens_amber", 6, (96, 58, 4))):
        x0, y0, x1, y1 = cell(name, col, 0)
        d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(22, 22, 22))
        m = 3
        d.ellipse([x0 + m, y0 + m, x1 - 1 - m, y1 - 1 - m], fill=colour)
    x0, y0, x1, y1 = cell("button", 7, 0)
    d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(58, 60, 60))
    cx, cy = (x0 + x1) / 2, y0 + 0.62 * CELL
    d.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], fill=(176, 178, 176))
    d.polygon([(cx - 8, cy + 3), (cx + 6, cy + 3), (cx + 6, cy + 7), (cx + 12, cy), (cx + 6, cy - 7), (cx + 6, cy - 3),
               (cx - 8, cy - 3)], fill=(40, 40, 40))  # the tactile arrow, pointing the way to walk
    for name, col, walking, colour in (("ped_red", 4, False, (92, 14, 14)), ("ped_green", 5, True, (10, 70, 48))):
        x0, y0, x1, y1 = cell(name, col, 1)
        d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(18, 18, 18))
        _figure(d, (x0 + 8, y0 + 4, x1 - 8, y1 - 4), walking, colour)
    blade_m = {}
    for i, text in enumerate(texts):
        x0, y0 = 0, (2 + i) * CELL
        x1, y1 = ATLAS_W, y0 + CELL
        d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=blade[0])
        letter_px = BLADE_LETTER_M / BLADE_H * CELL  # the letters' height on the blade, in pixels
        f = lettering.fit(d, "H", 10_000, letter_px)  # sized by a capital's height
        bx0, by0, bx1, by1 = d.textbbox((0, 0), text, font=f)
        margin = 0.5 * letter_px
        width_px = (bx1 - bx0) + 2 * margin
        if width_px > ATLAS_W:  # longer than the row holds: narrower letters, as Series C on a long blade
            scale = (ATLAS_W - 2 * margin) / (bx1 - bx0)
            f = lettering.font(max(int(f.size * scale), 6))
            bx0, by0, bx1, by1 = d.textbbox((0, 0), text, font=f)
            width_px = ATLAS_W
        width_px = min(max(width_px, BLADE_MIN_M / BLADE_H * CELL), ATLAS_W)
        # Centred from the capitals' tops to the descenders' feet, so a "y" or "q" stays inside the border.
        hx0, hy0, hx1, hy1 = d.textbbox((0, 0), "Hgy", font=f)
        y_text = y0 + (CELL - (hy1 - hy0)) / 2 - hy0
        d.text((x0 + (width_px - (bx1 - bx0)) / 2 - bx0, y_text), text, fill=blade[1], font=f)
        b = 2
        d.rectangle([x0 + b, y0 + b, int(x0 + width_px) - 1 - b, y1 - 1 - b], outline=blade[1], width=2)
        cells[f"blade:{text}"] = (x0 / img.width, y0 / img.height, (x0 + width_px) / img.width, y1 / img.height)
        blade_m[text] = round(float(min(max(width_px / CELL * BLADE_H, BLADE_MIN_M), BLADE_MAX_M)), 3)
    return Atlas(img, cells, blade_m)


# =====================================================================================================================
# Geometry
# =====================================================================================================================

_UP = np.array([0.0, 0.0, 1.0])


def _right(facing) -> np.ndarray:
    """The right hand of someone looking at a face that points along `facing` (2D): (-f_y, f_x), in 3D."""
    f = _unit(facing)
    return np.array([-f[1], f[0], 0.0])


class _Builder:
    """Quads, prisms and boxes in region coordinates (e, n, h), one part per material, and invisible collider boxes."""

    def __init__(self, tex: Atlas, materials: Sequence[str] = (MATERIAL, RETRO_MATERIAL, AMBER_MATERIAL)):
        self.tex = tex
        self.parts = {m: ([], [], [], []) for m in materials}
        self.material = materials[0]  # the plain one: prisms, beams and the colliders take it
        self.colliders: list[tuple] = []  # (e, n, h0, h1, half length, half width, the length's direction (2D))

    def part(self, material: str | None) -> tuple:
        """A material's part, or a cycling lens mesh's (`lens_key`), which is added the first time it's used."""
        return self.parts.setdefault(material or self.material, ([], [], [], []))

    def quad(self, c, right, up, w, h, normal, cell, material=None, flip_u=False):
        """A rectangle centred on `c` (3D), `w` along `right` and `h` along `up`, seen from the side `normal` points
        to, with an atlas cell on it."""
        u0, v0, u1, v1 = self.tex.cells[cell]
        if flip_u:
            u0, u1 = u1, u0
        r, u = np.asarray(right, float) * w / 2, np.asarray(up, float) * h / 2
        c = np.asarray(c, float)
        pos, nrm, uv, tri = self.part(material)
        i = len(pos)
        pos.extend([c - r - u, c + r - u, c + r + u, c - r + u])
        nrm.extend([np.asarray(normal, float)] * 4)
        uv.extend([(u0, v1), (u1, v1), (u1, v0), (u0, v0)])
        tri.extend([(i, i + 1, i + 2), (i, i + 2, i + 3)])

    def disc(self, c, right, up, radius, normal, cell, material=None, sides=12):
        """A round face (a lens) centred on `c`, a fan of `sides` triangles, its texture the circle inscribed in the
        atlas cell. Round, so a lens lit by ksEmissive glows round: CSP adds the emissive colour over the whole
        face, whatever the texture."""
        u0, v0, u1, v1 = self.tex.cells[cell]
        uc, vc, ur, vr = (u0 + u1) / 2, (v0 + v1) / 2, (u1 - u0) / 2 * 0.9, (v1 - v0) / 2 * 0.9
        right, up, c = np.asarray(right, float), np.asarray(up, float), np.asarray(c, float)
        pos, nrm, uv, tri = self.part(material)
        i = len(pos)
        pos.append(c)
        nrm.append(np.asarray(normal, float))
        uv.append((uc, vc))
        for k in range(sides):
            a = 2 * math.pi * k / sides
            pos.append(c + (right * math.cos(a) + up * math.sin(a)) * radius)
            nrm.append(np.asarray(normal, float))
            uv.append((uc + ur * math.cos(a), vc - vr * math.sin(a)))
        for k in range(sides):
            tri.append((i, i + 1 + k, i + 1 + (k + 1) % sides))

    def polygon(self, c, right, up, outline, normal, cell, material=None):
        """A flat convex face (an octagon, a triangle) centred on `c`: `outline`'s points, (x, y) metres along `right`
        and `up`, as a fan from their middle. The atlas cell holds the outline's bounding box."""
        pts = np.asarray(outline, float)
        u0, v0, u1, v1 = self.tex.cells[cell]
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        span = np.where(hi - lo > 1e-9, hi - lo, 1.0)
        fx = (pts[:, 0] - lo[0]) / span[0]
        fy = (pts[:, 1] - lo[1]) / span[1]
        right, up, c = np.asarray(right, float), np.asarray(up, float), np.asarray(c, float)
        pos, nrm, uv, tri = self.part(material)
        i = len(pos)
        mid = pts.mean(axis=0)
        pos.append(c + right * mid[0] + up * mid[1])
        nrm.append(np.asarray(normal, float))
        uv.append((u0 + (u1 - u0) * (mid[0] - lo[0]) / span[0], v1 - (v1 - v0) * (mid[1] - lo[1]) / span[1]))
        for (x, y), a, b in zip(pts, fx, fy):
            pos.append(c + right * x + up * y)
            nrm.append(np.asarray(normal, float))
            uv.append((u0 + (u1 - u0) * a, v1 - (v1 - v0) * b))
        k = len(pts)
        for j in range(k):
            tri.append((i, i + 1 + j, i + 1 + (j + 1) % k))

    def box(self, c, facing, w, h, depth, cells, materials=None):
        """A box centred on `c` (3D), its front facing `facing` (2D), `w` wide, `h` tall and `depth` deep. `cells`:
        front, back, sides (left and right), top and bottom; `materials` likewise (default `MATERIAL`)."""
        f = np.array([*_unit(facing), 0.0])
        r = _right(facing)
        mats = materials or (self.material,) * 6
        c = np.asarray(c, float)
        front, back, side, top, bottom = cells
        self.quad(c + f * depth / 2, r, _UP, w, h, f, front, mats[0])
        self.quad(c - f * depth / 2, -r, _UP, w, h, -f, back, mats[1])
        self.quad(c + r * w / 2, -f, _UP, depth, h, r, side, mats[2])
        self.quad(c - r * w / 2, f, _UP, depth, h, -r, side, mats[3])
        if top is not None:
            self.quad(c + _UP * h / 2, r, -f, w, depth, _UP, top, mats[4])
        if bottom is not None:
            self.quad(c - _UP * h / 2, r, f, w, depth, -_UP, bottom, mats[5])

    def prism(self, e, n, h0, h1, d, cell="galv", sides=POST_SIDES, cap=True):
        """An upright round post as a prism of `sides` faces, smooth shaded, with a flat cap."""
        u0, v0, u1, v1 = self.tex.cells[cell]
        pos, nrm, uv, tri = self.parts[self.material]
        a = np.linspace(0.0, 2 * math.pi, sides + 1)
        ring = np.column_stack([np.cos(a), np.sin(a)])
        i = len(pos)
        for k, (cx, cy) in enumerate(ring):
            for hh, vv in ((h0, v1), (h1, v0)):
                pos.append(np.array([e + cx * d / 2, n + cy * d / 2, hh]))
                nrm.append(np.array([cx, cy, 0.0]))
                uv.append((u0 + (u1 - u0) * k / sides, vv))
        for k in range(sides):
            a0, a1 = i + 2 * k, i + 2 * (k + 1)
            tri.extend([(a0, a1, a1 + 1), (a0, a1 + 1, a0 + 1)])
        if cap:
            j = len(pos)
            pos.append(np.array([e, n, h1]))
            nrm.append(_UP.copy())
            uv.append(((u0 + u1) / 2, (v0 + v1) / 2))
            for k in range(sides):
                pos.append(np.array([e + ring[k, 0] * d / 2, n + ring[k, 1] * d / 2, h1]))
                nrm.append(_UP.copy())
                uv.append(((u0 + u1) / 2, (v0 + v1) / 2))
            for k in range(sides):
                tri.append((j, j + 1 + k, j + 1 + (k + 1) % sides))

    def beam(self, p0, p1, d, cell="galv"):
        """A horizontal-ish square tube from p0 to p1 (3D), `d` across: four long faces."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        axis = p1 - p0
        length = float(np.linalg.norm(axis))
        ax = axis / length
        side = np.cross(ax, _UP)
        if float(np.linalg.norm(side)) < 1e-6:  # an upright tube (a hanger): any horizontal side will do
            side = np.array([1.0, 0.0, 0.0])
        side /= float(np.linalg.norm(side))
        up = np.cross(side, ax)
        mid = (p0 + p1) / 2
        for nv in (side, -side, up, -up):
            other = np.cross(nv, ax)
            self.quad(mid + nv * d / 2, ax, other, length, d, nv, cell)

    def collider(self, e, n, h0, h1, w):
        self.colliders.append((e, n, h0, h1, w / 2, w / 2, (1.0, 0.0)))

    def wall(self, p, q, h0, h1, w):
        """An invisible collider along the line from p to q (2D), `w` thick."""
        p, q = np.asarray(p, float), np.asarray(q, float)
        e, n = (p + q) / 2
        self.colliders.append((float(e), float(n), h0, h1, float(np.hypot(*(q - p))) / 2, w / 2, tuple(_unit(q - p))))

    def meshes(self, frame: LocalFrame, prefix: str = "SIGNAL") -> list[Mesh]:
        out = []
        for material, (pos, nrm, uv, tri) in self.parts.items():
            if pos and not material.startswith(LENS_KEY):
                out += _pack(frame, f"{prefix}_", material, np.array(pos, float), np.array(nrm, float),
                             np.array(uv, float), np.array(tri, dtype=np.int64), start=len(out))
        # Cycling lights' lenses: a mesh (or more, past the vertex limit) per start slot, group and colour, each named
        # for them (`LENS_PREFIX`), which the track script finds by name.
        for key, (pos, nrm, uv, tri) in self.parts.items():
            if pos and key.startswith(LENS_KEY):
                out += _pack(frame, f"{LENS_PREFIX}{key[len(LENS_KEY):]}_", LENS_MATERIAL, np.array(pos, float),
                             np.array(nrm, float), np.array(uv, float), np.array(tri, dtype=np.int64), start=0)
        if self.colliders:
            pos, nrm, uv, tri = [], [], [], []
            for e, n, h0, h1, hl, hd, (ax, ay) in self.colliders:
                c = np.array([e, n, 0.0])
                along, over = np.array([ax, ay, 0.0]), np.array([-ay, ax, 0.0])
                for nv, off, hw in ((along, hl, hd), (-along, hl, hd), (over, hd, hl), (-over, hd, hl)):
                    right = np.array([-nv[1], nv[0], 0.0])
                    base = c + nv * off
                    i = len(pos)
                    pos += [base - right * hw + _UP * h0, base + right * hw + _UP * h0,
                            base + right * hw + _UP * h1, base - right * hw + _UP * h1]
                    nrm += [nv] * 4
                    uv += [(0, 0)] * 4
                    tri += [(i, i + 1, i + 2), (i, i + 2, i + 3)]
                i = len(pos)
                pos += [c + along * x + over * y + _UP * h1 for x, y in ((-hl, -hd), (hl, -hd), (hl, hd), (-hl, hd))]
                nrm += [_UP] * 4
                uv += [(0, 0)] * 4
                tri += [(i, i + 1, i + 2), (i, i + 2, i + 3)]
            packed = _pack(frame, f"1WALL_{prefix}_", self.material, np.array(pos, float), np.array(nrm, float),
                           np.array(uv, float), np.array(tri, dtype=np.int64), start=0)
            for m in packed:
                m.renderable = False
            out += packed
        return out


def _pack(frame: LocalFrame, prefix: str, material: str, pos, nrm, uv, tri, start: int) -> list[Mesh]:
    """Region-coordinate geometry in AC axes, wound to its normals, split under the vertex limit at quad boundaries
    (a part never straddles two meshes: every part here is built of whole quads or whole prisms, each under the
    limit)."""
    ac = frame.to_ac(pos[:, 0], pos[:, 1], pos[:, 2])
    ac_n = np.column_stack([nrm[:, 0], nrm[:, 2], Z_SIGN * nrm[:, 1]])
    p0, p1, p2 = ac[tri[:, 0]], ac[tri[:, 1]], ac[tri[:, 2]]
    outward = (np.cross(p1 - p0, p2 - p0) * ac_n[tri].mean(axis=1)).sum(axis=1) >= 0
    tri = np.where(outward[:, None], tri, tri[:, [0, 2, 1]])
    out = []
    lo = 0
    owner = tri.min(axis=1)
    while lo < len(ac):
        hi = min(lo + MAX_VERTICES, len(ac))
        if hi < len(ac):
            # Cut where no triangle spans the cut.
            spans = (tri.min(axis=1) < hi) & (tri.max(axis=1) >= hi)
            while spans.any():
                hi = int(tri[spans].min(axis=1).min())
                spans = (tri.min(axis=1) < hi) & (tri.max(axis=1) >= hi)
        sel = (owner >= lo) & (owner < hi)
        out.append(Mesh(f"{prefix}{start + len(out)}", material, ac[lo:hi].astype(np.float32),
                        ac_n[lo:hi].astype(np.float32), uv[lo:hi].astype(np.float32), tri[sel] - lo))
        lo = hi
    return out


# =====================================================================================================================
# Placing and drawing
# =====================================================================================================================

@dataclass
class Post:
    side: str  # "L" or "R"
    end: str  # "before" or "after" the junction, along the stations
    i: int  # its station
    e: float
    n: float
    h: float  # the verge under it
    top: float = POST_TOP_M
    mast: bool = False
    faces: int = 0
    blades: list = field(default_factory=list)


@dataclass
class Built:
    meshes: list[Mesh]
    atlas: Atlas | None
    stats: dict
    records: list = field(default_factory=list)  # each site and named junction as drawn (`04_mesh/signals.json`)
    # Every post drawn, signal, mast or blade post, as (e, n, the ground under it): the regulatory signs
    # (`core.signs`) go on one where theirs would stand beside it.
    posts: list = field(default_factory=list)


class _Road:
    """The centreline's stations and what a post needs from them."""

    def __init__(self, s, xy, z, heading, half_l, half_r, slope_l, slope_r, kerbs=None, clear=None):
        self.s, self.xy, self.z = np.asarray(s, float), np.asarray(xy, float), np.asarray(z, float)
        self.heading = np.asarray(heading, float)
        self.half = {"L": np.asarray(half_l, float), "R": np.asarray(half_r, float)}
        self.slope = {"L": np.asarray(slope_l, float), "R": np.asarray(slope_r, float)}
        # Kerbed town stretches (`core.kerbs.Kerbs`), or None: there every post stands on the footpath,
        # `kerbs.POST_BEHIND_M` behind the kerb face, whatever it would stand at on a verge.
        self.kerbs = kerbs
        # How far beyond the road's edge a post stands on the verge at the least, per side and station, or None: behind
        # a sealed shoulder (`shoulders.posts`).
        self.clear = clear
        # And how much further just past where the road narrows (`furniture.narrowing`).
        self.back = {side: furniture.narrowing(self.s, half) for side, half in self.half.items()}

    def index(self, station: float) -> int:
        return int(np.clip(np.searchsorted(self.s, station), 0, len(self.s) - 1))

    def tangent(self, i: int) -> np.ndarray:
        return np.array([math.cos(self.heading[i]), math.sin(self.heading[i])])

    def left(self, i: int) -> np.ndarray:
        return np.array([-math.sin(self.heading[i]), math.cos(self.heading[i])])

    def verge(self, i: int, side: str, beyond: float) -> float:
        """How far beyond the road's edge a post meant to stand `beyond` it stands on the verge at station i."""
        return beyond if self.clear is None else max(beyond, float(self.clear[side][i]))

    def place(self, i: int, side: str, beyond: float,
              behind: float = kerbs_core.POST_BEHIND_M) -> tuple[float, float, float]:
        """A post's place `beyond` the road's edge on the verge at station i (`verge`), and the ground's height there; on
        a kerbed stretch, on the footpath `behind` the kerb face instead (Q10). Further out just past where the road
        narrows: a street name post in Adelaide stood in the way of cars along the wider road's edge."""
        sign = 1.0 if side == "L" else -1.0
        edge_h = self.z[i] - self.slope[side][i] * self.half[side][i]
        kerbed = self.kerbs.offset(side, i, behind) if self.kerbs is not None else None
        if kerbed is not None:
            beyond = kerbed + float(self.back[side][i])
            self.kerbs.placed.add((side, int(i)))
            h = edge_h + self.kerbs.rise(side, i, beyond)
        else:
            beyond = self.verge(i, side, beyond) + float(self.back[side][i])
            h = edge_h - beyond * VERGE_FALL
        off = self.half[side][i] + beyond
        e, n = self.xy[i] + self.left(i) * sign * off
        return float(e), float(n), float(h)


def corner_stations(station: float, mouths_here: dict, half_default: float) -> dict:
    """The stations of a site's four corners, before any move off a mouth: {(side, end): station}. `mouths_here`: the
    mouths (s0, s1) of its side roads per side, where it has any. A side with none takes the other side's (a T's far
    side faces the side road's mouth), and with none on either, `half_default` either side."""
    out = {}
    for side in ("L", "R"):
        span = mouths_here.get(side) or mouths_here.get("R" if side == "L" else "L")
        if span is None:
            span = (station - half_default, station + half_default)
        # A fork or a road running beside the route has a mouth far along it: the corner stays near the junction, and
        # a post that falls in that mouth moves off it or isn't put up (`clear_station`).
        span = (max(span[0], station - CORNER_REACH_M), min(span[1], station + CORNER_REACH_M))
        out[(side, "before")] = span[0] - POST_GAP_M
        out[(side, "after")] = span[1] + POST_GAP_M
    return out


def junction_spans(mouths: Sequence) -> dict[int, dict]:
    """Each junction node's mouths, per side, as one stretch (s0, s1): its side roads' own, and any other side road's
    on the same side that overlaps them (a divided side road's other carriageway, leaving at a node of its own)."""
    out: dict[int, dict] = {}
    for m in mouths:
        span = out.setdefault(int(m.junction["node"]), {})
        lo, hi = span.get(m.side, (m.s0, m.s1))
        span[m.side] = (min(lo, m.s0), max(hi, m.s1))
    stations = {int(m.junction["node"]): m.station_m for m in mouths}
    for node, spans in out.items():
        for side, (lo, hi) in list(spans.items()):
            for m in mouths:
                if m.side == side and abs(m.station_m - stations[node]) <= CORNER_REACH_M and m.s0 <= hi and m.s1 >= lo:
                    lo, hi = min(lo, m.s0), max(hi, m.s1)
            spans[side] = (lo, hi)
    return out


def clear_station(road: _Road, station: float, side: str, end: str, blocked: dict | None) -> int | None:
    """The station index nearest `station` moving away from the junction (`end`), clear of every mouth on `side`, by
    at most MAX_SHIFT_M; None where there's none, or it's off the road's ends."""
    s = road.s
    if station < s[0] or station > s[-1]:
        return None
    # The station on the corner's own side of `station`: never one step into the mouth it stands beside.
    i = int(np.searchsorted(s, station, side="right")) - 1 if end == "before" else road.index(station)
    i = int(np.clip(i, 0, len(s) - 1))
    if blocked is None:
        return i
    mask = blocked[side]
    step = -1 if end == "before" else 1
    while 0 <= i < len(s) and abs(s[i] - station) <= MAX_SHIFT_M:
        if not mask[i]:
            return i
        i += step
    return None


# The faces each approach gets: (which post, in its role) for an approach from the route before the site, after it,
# or a side road on the left or right (module docstring).
FACE_POSTS = {
    ("route", "before"): (("L", "before"), ("R", "after"), ("L", "after")),
    ("route", "after"): (("R", "after"), ("L", "before"), ("R", "before")),
    ("side", "L"): (("L", "after"), ("R", "before"), ("R", "after")),
    ("side", "R"): (("R", "before"), ("L", "after"), ("L", "before")),
}
ROLES = ("primary", "secondary", "tertiary")


def approaches(site: dict) -> list[tuple[tuple[str, str], dict]]:
    """The site's approaches: its inbound legs, one per route side and per side road side (the widest)."""
    out: dict = {}
    for leg in site["legs"]:
        if not leg.get("inbound"):
            continue
        key = ("route", leg["route"]) if leg.get("route") else ("side", leg["side"])
        if key not in out or (leg.get("lanes") or 0) > (out[key].get("lanes") or 0):
            out[key] = leg
    return sorted(out.items())


def face_plan(site: dict, tangent: np.ndarray) -> list[tuple[tuple[str, str], np.ndarray, str, int]]:
    """Every vehicle face a site's approaches get (module docstring): (its post, as (side, "before" or "after"), the
    way it faces (2D, back along its approach), its role, the approach's lanes). `tangent`: the route's direction at
    the site. A route approach faces back along the route; a side road's faces out along that road."""
    return [face[:4] for face in _faces(site, tangent)]


def _faces(site: dict, tangent: np.ndarray) -> list[tuple[tuple[str, str], np.ndarray, str, int, int]]:
    """`face_plan`'s faces, each with the index of its approach's leg in `site["legs"]` last."""
    tangent = _unit(tangent)
    index = {id(leg): k for k, leg in enumerate(site["legs"])}
    out = []
    for (kind, which), leg in approaches(site):
        if kind == "route":
            facing = -tangent if which == "before" else tangent
        else:
            facing = np.array([math.cos(leg["heading"]), math.sin(leg["heading"])])
        for role, key in zip(ROLES, FACE_POSTS[(kind, which)]):
            out.append((key, facing, role, int(leg.get("lanes") or 0), index[id(leg)]))
    return out


def arm_length(lanes: int) -> float:
    """The shortest standard outreach reaching over the second lane from the kerb (estimate: lanes LANE_W_M wide)."""
    need = POST_OFFSET_M + 1.5 * LANE_W_M
    for arm in MAST_ARMS_M:
        if arm >= need:
            return arm
    return MAST_ARMS_M[-1]


def build(sites: Sequence[dict], blade_sites: Sequence[BladeSite], road: _Road, frame: LocalFrame, *,
          mouths: Sequence = (), blocked: dict | None = None, station_of=None, cycling: bool = False,
          blade=(WHITE, BLACK)) -> Built:
    """The signals and blades as meshes in AC axes, their atlas and a summary. `mouths`: the side roads' mouths
    (`core.junctions.Mouth`), whose ends set the corners; `blocked`: per side, the stations no post stands at (the
    furniture's mouths: side roads', ramps', roundabouts' and driveways', and the route's bridges). `station_of(site)`
    finds a site's station on the centreline. `cycling` (the job's `signals: cycling`): every lens and pedestrian figure
    goes in a lens mesh of its junction's start slot, phase group and colour (`lens_key`), for the track script to
    light, instead of the flashing amber's material; nothing else changes. `blade`: as `atlas`."""
    texts = sorted({abbreviate(name) for b in blade_sites for name, _ in b.names})
    tex = atlas(texts, blade)
    b = _Builder(tex)
    stats = {"sites": 0, "junction_sites": 0, "mid_block_sites": 0, "posts": 0, "mast_arms": 0, "vehicle_faces": 0,
             "pedestrian_lanterns": 0, "buttons": 0, "posts_left_out": 0, "faces_left_out": 0,
             "blade_junctions": 0, "blade_posts": 0, "blades": 0, "blades_on_signal_posts": 0}
    by_node = junction_spans(mouths)
    signal_posts: dict[int, dict] = {}  # node -> {(side, end): Post}
    blade_posts: list[tuple] = []  # (e, n, h): drawn, not solid
    records = []
    for site in sites:
        at = station_of(site) if station_of is not None else float(site["at_m"])
        half = CROSSWALK_HALF_M if site["kind"] == "mid_block" else JUNCTION_HALF_M
        stations = corner_stations(at, by_node.get(int(site["node"]), {}), half)
        posts: dict = {}
        for (side, end), st in stations.items():
            i = clear_station(road, st, side, end, blocked)
            if i is None:
                stats["posts_left_out"] += 1
                continue
            e, n, h = road.place(i, side, POST_OFFSET_M)
            posts[(side, end)] = Post(side, end, i, e, n, h)
        faces = []  # (post key, facing (2D), role, lanes, its approach's leg)
        for key, facing, role, lanes, leg_k in _faces(site, road.tangent(road.index(at))):
            if key not in posts:
                stats["faces_left_out"] += 1
                continue
            faces.append((key, facing, role, lanes, leg_k))
        groups = phase_groups(site) if cycling else None
        slot = cycle_slot(at) if cycling else None
        if not posts:
            continue
        stats["sites"] += 1
        stats[f"{site['kind']}_sites"] += 1
        for key, facing, role, lanes, leg_k in faces:
            p = posts[key]
            lens = (slot, groups[leg_k]) if cycling else None
            if role == "primary" and lanes >= MAST_LANES and not p.mast:
                p.mast = True
                _mast(b, p, facing, arm_length(lanes), lens)
                stats["mast_arms"] += 1
                stats["vehicle_faces"] += 1
            _vehicle_face(b, p, facing, lens)
            p.faces += 1
            stats["vehicle_faces"] += 1
        # Pedestrian lanterns and buttons: a crosswalk across each leg that has one, a lantern and a button at each end.
        # Cycling, a crosswalk across the route's own legs walks with B: the route's traffic (A) drives in along one
        # and out along the other, even where the route turns and its way out is B. One across a side road walks with
        # the group the side road isn't in (A, unless it runs on the route's line). A mid-block crossing's walks with
        # B, the pedestrians' own phase.
        walks = set()
        walk_group: dict = {}
        if site["kind"] == "mid_block":  # one crosswalk, between the two approaches' primary posts
            walks.add((("L", "before"), ("R", "after")))
            walk_group[(("L", "before"), ("R", "after"))] = "B"
        for leg in pedestrian_legs(site) if site["kind"] == "junction" else ():
            if leg.get("route"):
                walk = (("L", leg["route"]), ("R", leg["route"]))
            else:
                walk = ((leg["side"], "before"), (leg["side"], "after"))
            walks.add(walk)
            if cycling and walk not in walk_group:
                own = groups[next(k for k, x in enumerate(site["legs"]) if x is leg)]
                walk_group[walk] = "B" if leg.get("route") or own == "A" else "A"
        for a_key, b_key in sorted(walks):
            if a_key not in posts or b_key not in posts:
                continue
            for near, far in ((a_key, b_key), (b_key, a_key)):
                p, q = posts[near], posts[far]
                toward = np.array([q.e - p.e, q.n - p.n])
                if float(np.hypot(*toward)) < 0.5:
                    continue
                _pedestrian(b, p, toward, road, (slot, walk_group[(a_key, b_key)]) if cycling else None)
                stats["pedestrian_lanterns"] += 1
                stats["buttons"] += 1
        for p in posts.values():
            _post(b, p)
            stats["posts"] += 1
        signal_posts[int(site["node"])] = posts
        records.append({"site": site["id"], "node": site["node"], "kind": site["kind"], "station_m": round(at, 2),
                        "posts": {f"{side}_{end}": (round(float(road.s[posts[(side, end)].i]), 2)
                                                    if (side, end) in posts else None)
                                  for side, end in sorted(stations)},
                        "mast_arms": sorted(f"{p.side}_{p.end}" for p in posts.values() if p.mast),
                        "vehicle_faces": len(faces) + sum(p.mast for p in posts.values()),
                        "crosswalks": len(walks)})
        if cycling:
            records[-1]["cycle"] = {"slot": slot, "groups": groups,
                                    "crosswalk_groups": {f"{a[0]}_{a[1]}-{c[0]}_{c[1]}": g
                                                         for (a, c), g in sorted(walk_group.items())}}
    for bs in blade_sites:
        stats["blade_junctions"] += 1
        record = {"node": bs.node, "station_m": round(bs.station_m, 2), "names": [n for n, _ in bs.names],
                  "blades": [abbreviate(n) for n, _ in bs.names[:len(BLADE_TOPS_M)]], "posts": []}
        records.append(record)
        on_signals = signal_posts.get(bs.node, {})
        stations = corner_stations(bs.station_m, by_node.get(bs.node, {}), JUNCTION_HALF_M)
        for side, end in bs.corners:
            p = on_signals.get((side, end))
            if p is None:
                i = clear_station(road, stations[(side, end)], side, end, blocked)
                if i is None:
                    record["posts"].append({"corner": f"{side}_{end}", "left_out": "no clear station"})
                    continue
                e, n, h = road.place(i, side, BLADE_OFFSET_M)
                p = Post(side, end, i, e, n, h)
                blade_posts.append((e, n, h))
                stats["blade_posts"] += 1
                tops = BLADE_TOPS_M
            else:
                stats["blades_on_signal_posts"] += 1
                tops = SIGNAL_BLADE_TOPS_M
            tops = tops[:len(bs.names)]
            if not p.mast:
                # The post (a blade post's own, or a 2T post carried up) reaches the lowest blade, and a spigot joins
                # each blade to the one above, so no post runs across a name. A mast's column already reaches past
                # them, and its blades stand beside it.
                foot = p.h + p.top if (side, end) in on_signals else p.h - 0.4
                b.prism(p.e, p.n, foot, p.h + tops[-1] - BLADE_H, BLADE_POST_D)
                for upper, lower in zip(tops, tops[1:]):
                    b.prism(p.e, p.n, p.h + lower, p.h + upper - BLADE_H, BLADE_POST_D * 0.6, cap=False)
            record["posts"].append({"corner": f"{side}_{end}", "station_m": round(float(road.s[p.i]), 2),
                                    "on_signal_post": tops is SIGNAL_BLADE_TOPS_M})
            for (name, h_road), top in zip(bs.names, tops):
                _blade(b, p, abbreviate(name), h_road, top, tex)
                stats["blades"] += 1
    meshes = b.meshes(frame)
    if cycling:
        lens_meshes = [m for m in meshes if m.name.startswith(LENS_PREFIX)]
        stats["cycling"] = {"lens_meshes": len(lens_meshes),
                            "slots": len({_lens_parts(m.name)[0] for m in lens_meshes}),
                            "lens_vertices": int(sum(len(m.positions) for m in lens_meshes))}
    return Built(meshes, tex if (b.parts[MATERIAL][0] or b.parts[RETRO_MATERIAL][0]) else None, stats,
                 records, [*((e, n, h0 + COLLIDER_BELOW_M) for e, n, h0, *_ in b.colliders), *blade_posts])


# =====================================================================================================================
# Cycling lights: the track script
# =====================================================================================================================

_LENS_NAME = re.compile(rf"^{LENS_PREFIX}(\d+)([AB])_({'|'.join(LENS_COLOURS)})_(\d+)$")


def _lens_parts(name: str) -> tuple[int, str, str] | None:
    """A lens mesh's (start slot, group, colour), from its name; None for any other mesh."""
    m = _LENS_NAME.match(name)
    return (int(m.group(1)), m.group(2), m.group(3)) if m else None


def _lua_rgb(v: tuple[float, float, float]) -> str:
    return "rgb(" + ", ".join(f"{x:g}" for x in v) + ")"


def cycle_script(mesh_names: Sequence[str]) -> str | None:
    """The track Lua script that cycles the lights (`extension/signals.lua`), from the track's mesh names: one entry
    per lens set (start slot, group, colour) and its meshes, found by name. None when there are no lens meshes (a
    flashing build, or no signals).

    What it calls is CSP's documented track-script API (acc-lua-sdk): `ac.findMeshes(filter)` for each mesh by name
    (`lib_scene.lua`), `ac.SceneReference:ensureUniqueMaterials()` once, so setting one set's ksEmissive doesn't set
    every mesh sharing `signal_lens` ("ensures all materials are unique, allowing to alter their textures and material
    properties without affecting the rest of the scene"), then `setMaterialProperty('ksEmissive', rgb(...))` as CSP's
    own example animates a semaphore (acc-lua-examples, `tracks/README.md`), and `script.update(dt)`, which a
    `[SCRIPT_...]` section's script has called as the sim updates (`ac_track_script.lua`). A property is set only when
    its set turns on or off, not every frame. The schedule is `lens_lit`'s."""
    sets: dict[tuple[int, str, str], list[str]] = {}
    for name in mesh_names:
        parts = _lens_parts(name)
        if parts is not None:
            sets.setdefault(parts, []).append(name)
    if not sets:
        return None
    lights = []
    for (slot, group, colour), names in sorted(sets.items()):
        meshes = ", ".join(f"'{n}'" for n in sorted(names, key=lambda n: int(n.rsplit("_", 1)[1])))
        lights.append(f"  {{ slot = {slot}, group = '{group}', colour = '{colour}', meshes = {{ {meshes} }} }},")
    emissive = "\n".join(f"  {c} = {_lua_rgb(CYCLE_EMISSIVE[c])}," for c in LENS_COLOURS)
    text = f"""-- Traffic signals, cycling: generated by mapcreator (core/signals.py, cycle_script). Not hand-edited.
-- Loaded by ext_config.ini's [SCRIPT_...] section. Each junction's two phase groups take turns: green, amber, all
-- red, then the other group. The pedestrian lanterns walk with the group beside them. AC's AI ignores the lights.
local GREEN, AMBER, ALL_RED = {CYCLE_GREEN_S:g}, {CYCLE_AMBER_S:g}, {CYCLE_ALL_RED_S:g}
local PHASE = GREEN + AMBER + ALL_RED
local CYCLE = 2 * PHASE
local WALK = {PED_WALK_S:g}
local SLOT = {CYCLE_SLOT_S:g}
local ON = {{
{emissive}
}}
local OFF = rgb(0, 0, 0)

local LIGHTS = {{
{chr(10).join(lights)}
}}

for _, light in ipairs(LIGHTS) do
  light.refs = {{}}
  for _, name in ipairs(light.meshes) do
    local ref = ac.findMeshes(name)
    if #ref > 0 then
      ref:ensureUniqueMaterials()
      table.insert(light.refs, ref)
    end
  end
end

-- What a group shows t seconds into its junction's cycle, and how far into its own phase.
local function state(t, group)
  local x = (t - (group == 'A' and 0 or PHASE)) % CYCLE
  if x < GREEN then return 'GREEN', x end
  if x < GREEN + AMBER then return 'AMBER', x end
  return 'RED', x
end

local function lit(colour, t, group)
  local s, x = state(t, group)
  if colour == 'RED' or colour == 'AMBER' or colour == 'GREEN' then return s == colour end
  local walking = s == 'GREEN' and x < WALK
  if colour == 'PED_GREEN' then return walking end
  if walking then return false end
  if s == 'GREEN' then return x % 1 < 0.5 end
  return true
end

local time = 0

function script.update(dt)
  time = (time + dt) % CYCLE
  for _, light in ipairs(LIGHTS) do
    local on = lit(light.colour, (time - light.slot * SLOT) % CYCLE, light.group)
    if on ~= light.on then
      light.on = on
      for _, ref in ipairs(light.refs) do
        ref:setMaterialProperty('ksEmissive', on and ON[light.colour] or OFF)
      end
    end
  end
end
"""
    return text.replace("\n", "\r\n")


def _post(b: _Builder, p: Post) -> None:
    if p.mast:
        b.collider(p.e, p.n, p.h - COLLIDER_BELOW_M, p.h + COLLIDER_TOP_M, MAST_D + 0.04)
        return  # the column is drawn with its arm
    b.prism(p.e, p.n, p.h - 0.3, p.h + p.top, POST_D)
    b.collider(p.e, p.n, p.h - COLLIDER_BELOW_M, p.h + COLLIDER_TOP_M, COLLIDER_W)


def _lantern(b: _Builder, centre: np.ndarray, facing: np.ndarray, lens: tuple[int, str] | None = None) -> None:
    """A vehicle lantern on its target board: the board, the housing, three visors and three lenses (red, amber,
    green from the top). `lens` (start slot, phase group), cycling: the lenses go in their lens meshes."""
    f = np.array([*_unit(facing), 0.0])
    r = _right(facing)
    w, h, dep = LANTERN
    bw, bh, bt = BOARD
    b.box(centre - f * (dep / 2 + bt / 2 + BOARD_GAP_M), facing, bw, bh, bt,
          ("board", "board_back", "black", "black", "black"),
          (RETRO_MATERIAL, MATERIAL, MATERIAL, MATERIAL, MATERIAL, MATERIAL))
    b.box(centre, facing, w, h, dep, ("black", "black", "black", "black", "black"))
    front = centre + f * (dep / 2 + 0.003)
    for k, (cell, material, colour) in enumerate((("lens_red", MATERIAL, "RED"), ("lens_amber", AMBER_MATERIAL, "AMBER"),
                                                 ("lens_green", MATERIAL, "GREEN"))):
        c = front + _UP * (ASPECT_M * (1 - k)) * 1.25
        b.disc(c, r, _UP, ASPECT_M / 2, f, cell, material if lens is None else lens_key(*lens, colour))
        # The visor: its underside and its two sides, reaching VISOR_M forward over the top of the lens.
        top = c + _UP * (ASPECT_M / 2 + 0.01)
        b.quad(top + f * VISOR_M / 2, r, f, ASPECT_M + 0.02, VISOR_M, -_UP, "black")
        for sgn in (1.0, -1.0):
            b.quad(c + r * sgn * (ASPECT_M / 2 + 0.01) + f * VISOR_M / 2 + _UP * 0.02, f * -sgn, _UP,
                   VISOR_M, ASPECT_M * 0.8, r * sgn, "black")


def _vehicle_face(b: _Builder, p: Post, facing: np.ndarray, lens: tuple[int, str] | None = None) -> None:
    """A face on a post: the lantern's back BRACKET_M from the post's axis on the side it faces, its top at
    LANTERN_TOP_M."""
    f = np.array([*_unit(facing), 0.0])
    centre = np.array([p.e, p.n, p.h + LANTERN_TOP_M - LANTERN[1] / 2]) + f * (BRACKET_M + LANTERN[2] / 2)
    _lantern(b, centre, facing, lens)
    b.beam(np.array([p.e, p.n, p.h + LANTERN_TOP_M - LANTERN[1] / 2]),
           centre - f * (LANTERN[2] / 2 + BOARD[2] + BOARD_GAP_M), 0.06)


def _mast(b: _Builder, p: Post, facing: np.ndarray, arm: float, lens: tuple[int, str] | None = None) -> None:
    """The primary post as a mast arm: the column, its outreach over the lanes (to the right of the traffic it faces)
    and the overhead face at the outreach's end."""
    f = _unit(facing)
    # Traffic drives along -f. Its right is -f turned clockwise: (-f_y, f_x).
    right_of_traffic = np.array([-f[1], f[0]])
    b.prism(p.e, p.n, p.h - 0.3, p.h + MAST_HEIGHT_M, MAST_D)
    rise = 0.15  # the outreach rises a little towards its end (SD-101-010)
    base = np.array([p.e, p.n, p.h + MAST_HEIGHT_M - 0.25])
    tip = base + np.array([*(right_of_traffic * arm), rise])
    b.beam(base, tip, ARM_D)
    centre = tip - np.array([*(right_of_traffic * 0.4), 0.0])
    centre[2] = p.h + MAST_CLEARANCE_M + LANTERN[1] / 2 + 0.1
    _lantern(b, centre + np.array([*(_unit(facing) * 0.05), 0.0]), facing, lens)
    b.beam(np.array([centre[0], centre[1], tip[2] - 0.02]), np.array([centre[0], centre[1], centre[2] + LANTERN[1] / 2]),
           0.05)


def _pedestrian(b: _Builder, p: Post, toward: np.ndarray, road: _Road, lens: tuple[int, str] | None = None) -> None:
    """A pedestrian lantern on the post, aimed along the crosswalk at its far end, and the push button below it on
    the side away from the road. `lens` (start slot, the group it walks with), cycling: its figures go in their lens
    meshes."""
    f = _unit(toward)
    f3 = np.array([*f, 0.0])
    w, h, dep = PED
    centre = np.array([p.e, p.n, p.h + PED_TOP_M - h / 2]) + f3 * (BRACKET_M * 0.7 + dep / 2)
    b.box(centre, f, w, h, dep, ("black", "black", "black", "black", "black"))
    r = _right(f)
    front = centre + f3 * (dep / 2 + 0.003)
    b.quad(front + _UP * h / 4, r, _UP, w * 0.8, h / 2 * 0.85, f3, "ped_red",
           None if lens is None else lens_key(*lens, "PED_RED"))
    b.quad(front - _UP * h / 4, r, _UP, w * 0.8, h / 2 * 0.85, f3, "ped_green",
           None if lens is None else lens_key(*lens, "PED_GREEN"))
    b.beam(np.array([p.e, p.n, centre[2]]), centre - f3 * dep / 2, 0.05)
    # The button: on the side of the post away from the road, facing the footpath where the pedestrian waits, a
    # little towards the crosswalk it serves (a post at two crosswalks has two side by side).
    away = road.left(p.i) * (1.0 if p.side == "L" else -1.0)
    c = np.array([p.e, p.n, p.h + BUTTON_M]) + np.array([*away, 0.0]) * (POST_D / 2 + BUTTON[2] / 2)
    c = c + f3 * BUTTON[0] * 0.6
    b.box(c, away, BUTTON[0], BUTTON[1], BUTTON[2], ("button", "black", "black", "black", "black"))


def _blade(b: _Builder, p: Post, text: str, heading: float, top: float, tex: Atlas) -> None:
    """A blade on top of a post, along the road it names, lettered on both faces."""
    along = np.array([math.cos(heading), math.sin(heading), 0.0])
    normal = np.array([-along[1], along[0], 0.0])
    length = tex.blade_m[text]
    centre = np.array([p.e, p.n, p.h + top - BLADE_H / 2])
    if p.mast:  # a mast's column runs on up past them: each blade is carried to one side of it, on its own axis
        centre = centre + along * (length / 2 + MAST_D / 2 + 0.03)
    cell = f"blade:{text}"
    # Each face reads left to right from its own side.
    b.quad(centre + normal * BLADE_THICK / 2, -along, _UP, length, BLADE_H, normal, cell, RETRO_MATERIAL)
    b.quad(centre - normal * BLADE_THICK / 2, along, _UP, length, BLADE_H, -normal, cell, RETRO_MATERIAL)
    for sgn in (1.0, -1.0):
        b.quad(centre + along * sgn * length / 2, normal, _UP, BLADE_THICK, BLADE_H, along * sgn, "board_back")
    b.quad(centre + _UP * BLADE_H / 2, along, normal, length, BLADE_THICK, _UP, "board_back")
